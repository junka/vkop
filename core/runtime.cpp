// junka @ 2025
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <deque>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <sstream>
#include <thread>
#include <unordered_set>

#include "core/Bf16Gate.hpp"
#include "core/CudaBridge.hpp"
#include "core/DType.hpp"
#include "core/ShaderKeys.hpp"
#include "core/runtime.hpp"
#include "model/load.hpp"
#include "ops/OperatorFactory.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/DescriptorWriteProf.hpp"
#include "vulkan/PipelineCreateProf.hpp"
#include "vulkan/Renderdoc.hpp"
#include "vulkan/VulkanCommandBuffer.hpp"
#include "vulkan/VulkanDevice.hpp"

namespace vkop {
std::shared_ptr<VulkanBuffer> ops::Operator::dummy_buffer_ = nullptr;
std::shared_ptr<VulkanBufferView> ops::Operator::dummy_bufferview_ = nullptr;
std::atomic<int> ops::Operator::instance_count_{0};
std::atomic<long> ops::Operator::replay_total_hits_{0};
namespace core {

// The half-width family a tensor's storage stands for: 1 for fp16, 2 for bf16,
// 0 for anything else. Both occupy uint16_t storage, so `dtype()` alone cannot
// tell them apart -- elem_kind() is the discriminator, and it is what the
// loader sets from the file's dtype string.
//
// This is the ACTIVATION-side query and is orthogonal to core::bf16_weight_slot
// (core/Bf16Gate.hpp), which whitelists the weight slots that decode bf16
// bytes. A graph may carry bf16 activations (--act bf16) only through the ops
// core::bf16_activation_op allows; LoadModel's check_bf16_activation refuses
// every other bf16 edge by name.
int half_width_kind(const ITensor *t) {
    if (t == nullptr || t->dtype() != typeid(uint16_t)) {
        return 0;
    }
    return t->elem_kind() == core::ElemKind::kBFloat16 ? 2 : 1;
}

int op_shader_fp16(ops::OpType type, const ITensor *data_input,
                   const ITensor *output, int precision) {
    if (data_input == nullptr) {
        return precision;
    }
    // bf16 shows up in two roles and they resolve differently:
    //
    //  * as a WEIGHT -- Gather's embedding table, a MatMul/Gemm's B. The
    //    storage is bf16 but it is not the activation width, so the build
    //    follows the OUTPUT's dtype: an fp16/fp32 build that decodes the
    //    table itself (gather.comp's -DBF16_TABLE, para_.bf16).
    //  * as an ACTIVATION (--act bf16). Then the output is bf16
    //    too, and the build is the _bf16 module (2).
    //
    // half_width_kind(output) says both: 1/0 for the weight role exactly as
    // before (a loader-created activation output defaults to kFloat16), and 2
    // only when the output really is a bf16 activation.
    if (data_input->elem_kind() == ElemKind::kBFloat16 && output != nullptr) {
        return half_width_kind(output);
    }
    // Gather is the one table op whose output may be a bf16 activation while
    // its table is fp16/fp32 (gather.comp -DBF16_OUT): the build follows the
    // output there too.
    if (type == ops::OpType::GATHER && half_width_kind(output) == 2) {
        return 2;
    }
    switch (type) {
    case ops::OpType::MATMUL:
        // The int8 x int8 DP4A route reads a byte A but writes a float result,
        // so the kernel build (and the plan's f.fp16 gate) follows the OUTPUT
        // for that one combination. Every float-A MatMul keeps following the
        // data input.
        if (data_input->dtype() == typeid(int8_t) && output != nullptr) {
            return output->dtype() == typeid(uint16_t) ? 1 : 0;
        }
        return half_width_kind(data_input);
    case ops::OpType::ADD:
    case ops::OpType::SUB:
    case ops::OpType::MUL:
    case ops::OpType::DIV:
    case ops::OpType::POW:
    case ops::OpType::SQRT:
    case ops::OpType::REDUCE:
    case ops::OpType::SIGMOID:
    case ops::OpType::TANH:
    case ops::OpType::ATAN:
    case ops::OpType::SOFTPLUS:
    case ops::OpType::PRELU:
    case ops::OpType::SOFTMAX:
    case ops::OpType::SIN:
    case ops::OpType::COS:
    case ops::OpType::NEG:
    case ops::OpType::ERF:
    case ops::OpType::FLOOR:
    case ops::OpType::RELU:
    case ops::OpType::CLIP:
    case ops::OpType::TRANSPOSE:
    case ops::OpType::CONCAT:
    case ops::OpType::CONV2D:
    case ops::OpType::CONVTRANSPOSE:
    case ops::OpType::ROTARY_EMBEDDING:
    case ops::OpType::GATHER:
    case ops::OpType::EXPAND:
    case ops::OpType::RESHAPE:
    case ops::OpType::SLICE:
    case ops::OpType::SPLIT:
    case ops::OpType::RESIZE:
    case ops::OpType::SCATTER_ELEMENTS:
    case ops::OpType::SCATTER_ROWS_ADD:
    case ops::OpType::RMSNORM:
    case ops::OpType::LAYERNORM:
    case ops::OpType::REDUCEMEAN:
    case ops::OpType::MIN:
    case ops::OpType::MAX:
    case ops::OpType::MAXPOOL2D:
    case ops::OpType::MOD:
    case ops::OpType::NMS:
    case ops::OpType::TOPK:
    case ops::OpType::GLOBALAVERAGEPOOL:
    case ops::OpType::CUMSUM:
    case ops::OpType::CONV1D:
    case ops::OpType::LINEAR_ATTENTION:
    case ops::OpType::ARGMAX_EMBED:
    case ops::OpType::KV_COMPACT:
    case ops::OpType::MOE_GATE_UP:
    case ops::OpType::MOE_DOWN:
    case ops::OpType::PAD:
    case ops::OpType::INSTANCENORM:
    case ops::OpType::QUANTIZE_LINEAR:
    case ops::OpType::DEQUANTIZE_LINEAR:
        // TopK's k-even padding, unpacking and value packing are keyed on true
        // fp16 data (para_.fp16), while the MoE router runs fp32 softmax
        // probabilities through it. GlobalAveragePool packs two halfs per word
        // in its fp16 build and one word per element in fp32, and its push
        // constant's thread count follows the same choice, so a precision_ that
        // disagrees with the tensor is an out-of-bounds write, not just bad
        // numbers.
        return half_width_kind(data_input);
    case ops::OpType::ATTENTION:
        // Q/K/V share one dtype (fp16 on the LLM path, fp32 in tests); the
        // build follows input[0] (Q) like RMSNorm -- EXCEPT for the fp8a8
        // operand set, where Q is one E4M3 byte per element. There
        // half_width_kind(Q) is 0 by construction, and what the build actually
        // has to match is the 16-bit half of the node: the ADDITIVE MASK's
        // element type and the Y packing (the fp8 kernel's -DMASK_BF16 build
        // decodes bf16 masks and packs bf16 Y). Both follow the output, so a
        // byte Q takes the MATMUL DP4A arm's rule and reads the output instead
        // -- without this an fp8 Attention under --act bf16 selected the fp16
        // build and reinterpreted every bf16 mask word as an fp16 one.
        if (data_input->dtype() == typeid(int8_t) && output != nullptr) {
            return half_width_kind(output);
        }
        return half_width_kind(data_input);
    case ops::OpType::FUSED_ELEMWISE:
        // Fusion across Cast: the chain's leaf inputs may be mixed fp16/fp32
        // (a Cast crosses dtype inside the chain). The build dtype follows the
        // OUTPUT (terminal) dtype, not input[0], so the output packing matches
        // the terminal.
        return half_width_kind(output);
    case ops::OpType::SINCOS:
        // Dual-output SinCos: table mode reads int64 positions as input 0
        // (half_width_kind would say 0), and phase mode's output width equals
        // its input's, so the output is authoritative in both modes.
        return half_width_kind(output);
    case ops::OpType::VISUAL_GRID_EMBED:
        // Host-only, dual output: output 0 carries the graph width (fp16,
        // bf16 or fp32) and output 1 is always fp32.
        return half_width_kind(output);
    default:
        return precision;
    }
}

Runtime::Runtime(const std::shared_ptr<VulkanCommandPool> &cmdpool,
                 std::string model_path, int precision, std::string cache_dir)
    : precision_(precision), m_cmdpool_(std::move(cmdpool)),
      model_path_(std::move(model_path)), cache_dir_(std::move(cache_dir)) {}

Runtime::Runtime(const std::shared_ptr<VulkanCommandPool> &cmdpool,
                 std::string model_path, std::string cache_dir)
    : m_cmdpool_(std::move(cmdpool)), model_path_(std::move(model_path)),
      cache_dir_(std::move(cache_dir)) {}

Runtime::~Runtime() {
    // Every command buffer / DGC execution set the Runtime owns must be idle
    // before members (graph_cmds_, node_ops_ with their DGC batches) are
    // destroyed. Without this the last round's commands could still be pending.
    if (m_cmdpool_) {
        auto dev = m_cmdpool_->getVulkanDevice();
        if (dev) {
            dev->wait_all_done();
        }
    }
    // The per-round weight-residency report is emitted here, on destruction,
    // rather than inside Run(): a real driver (llm_chat) re-enters Run() once
    // per token, and printing 2800 rows after every round would drown the
    // output. The counts themselves are folded per round
    // (weight_prof_finish_round), so by the time the Runtime goes away the
    // totals cover the whole session.
    weight_prof_report();
    if (pipeline_prof_enabled()) {
        // Whole-session view: the LoadModel report only covers the load, and
        // lazily built pipelines land here instead.
        pipeline_prof_report("session");
    }
    ds_prof_report("session"); // per-round lines reset it; this is the residue
    if (pipeline_cache_ != VK_NULL_HANDLE) {
        auto device = m_cmdpool_->getVulkanDevice()->getLogicalDevice();
        vkDestroyPipelineCache(device, pipeline_cache_, nullptr);
        pipeline_cache_ = VK_NULL_HANDLE;
    }
}

// --- Vulkan pipeline cache (VK_PIPELINE_CACHE=1) --------------------------
// Gate: the env var must be set to "1". The cache file lives alongside the
// model: `<model_path>.pcache`. The first LoadModel on a given GPU creates
// the cache file; subsequent loads on the same GPU + driver combo hit it and
// skip per-shader driver compilation (vkCreateComputePipelines consults the
// cache automatically when a non-null VkPipelineCache is passed).

// What the pipeline-create probe needs to label a run: whether a .pcache was
// on disk when the cache was opened, and how many bytes it contributed. These
// are process-level because the probe report is process-level; a second
// Runtime in the same process overwrites them, which only ever happens in
// unit fixtures that do not read the report.
namespace {
bool g_pcache_file_present = false;
size_t g_pcache_initial_bytes = 0;
} // namespace

namespace {
// Completion handle for a submission that carries several recordings and is
// waited on immediately -- the per-level submit of the diagnostic paths
// (run_nan_scan, run_level_stat). None of those recordings owns a fence, so
// without this their wait() would fall back to vkDeviceWaitIdle, which stalls
// every queue on the device instead of the submission that was just made. Only
// created on a device without timeline semaphores: with them the recordings
// signal their own values and nothing here is needed.
struct ScratchFence {
    VkDevice device = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    ~ScratchFence() {
        if (fence != VK_NULL_HANDLE) {
            vkDestroyFence(device, fence, nullptr);
        }
    }
    ScratchFence() = default;
    ScratchFence(const ScratchFence &) = delete;
    ScratchFence &operator=(const ScratchFence &) = delete;

    // The fence for the next submit, or VK_NULL_HANDLE when this device needs
    // none. Waits the previous submission first: a fence may not be reset while
    // the submission it belongs to is pending.
    VkFence next() {
        if (device == VK_NULL_HANDLE) return VK_NULL_HANDLE;
        if (fence == VK_NULL_HANDLE) {
            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) {
                throw std::runtime_error("Failed to create scratch fence!");
            }
            return fence;
        }
        if (vkResetFences(device, 1, &fence) != VK_SUCCESS) {
            throw std::runtime_error("Failed to reset scratch fence!");
        }
        return fence;
    }

    bool armed() const { return fence != VK_NULL_HANDLE; }

    void wait() {
        if (fence == VK_NULL_HANDLE) return;
        VkResult res = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        if (res != VK_SUCCESS) {
            std::fprintf(stderr, "[scratch-fence] ret %d\n",
                         static_cast<int>(res));
            throw std::runtime_error("Failed to wait for scratch fence!");
        }
    }
};
} // namespace

void Runtime::LoadPipelineCache() {
    const char *env = std::getenv("VK_PIPELINE_CACHE");
    if (!env || env[0] != '1') {
        // No on-disk cache, but still hand every op an in-process one: ops
        // that build the same module many times (each MatMul instance builds
        // its own split-K / fold pipelines) then share the driver-side
        // compile instead of repeating it. On MoltenVK that is the SPIR-V ->
        // MSL conversion + Metal compile, ~2 ms per pipeline. Not saved.
        auto device = m_cmdpool_->getVulkanDevice()->getLogicalDevice();
        VkPipelineCacheCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        if (vkCreatePipelineCache(device, &ci, nullptr, &pipeline_cache_) !=
            VK_SUCCESS) {
            pipeline_cache_ = VK_NULL_HANDLE;
        }
        return;
    }
    pipeline_cache_enabled_ = true;
    pipeline_cache_path_ = model_path_ + ".pcache";

    auto device = m_cmdpool_->getVulkanDevice()->getLogicalDevice();

    std::vector<char> data;
    {
        std::ifstream f(pipeline_cache_path_, std::ios::binary);
        g_pcache_file_present = static_cast<bool>(f);
        if (f) {
            f.seekg(0, std::ios::end);
            auto sz = f.tellg();
            if (sz > 0) {
                data.resize(static_cast<size_t>(sz));
                f.seekg(0, std::ios::beg);
                f.read(data.data(), sz);
            }
        }
    }

    g_pcache_initial_bytes = data.size();

    VkPipelineCacheCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    if (!data.empty()) {
        ci.initialDataSize = data.size();
        ci.pInitialData = data.data();
    }
    if (vkCreatePipelineCache(device, &ci, nullptr, &pipeline_cache_) !=
        VK_SUCCESS) {
        pipeline_cache_ = VK_NULL_HANDLE;
        pipeline_cache_enabled_ = false;
    } else if (std::getenv("VK_PIPELINE_CACHE_DEBUG")) {
        std::fprintf(stderr, "[pcache] opened %s, loaded %zu initial bytes\n",
                     pipeline_cache_path_.c_str(), data.size());
    }
}

void Runtime::SavePipelineCache() {
    if (!pipeline_cache_enabled_ || pipeline_cache_ == VK_NULL_HANDLE) {
        return;
    }
    auto device = m_cmdpool_->getVulkanDevice()->getLogicalDevice();
    size_t size = 0;
    if (vkGetPipelineCacheData(device, pipeline_cache_, &size, nullptr) !=
            VK_SUCCESS ||
        size == 0) {
        return;
    }
    std::vector<char> data(size);
    if (vkGetPipelineCacheData(device, pipeline_cache_, &size, data.data()) !=
        VK_SUCCESS) {
        return;
    }
    data.resize(size);
    std::ofstream f(pipeline_cache_path_, std::ios::binary | std::ios::trunc);
    if (f) {
        f.write(data.data(), static_cast<std::streamsize>(size));
    }
    if (std::getenv("VK_PIPELINE_CACHE_DEBUG")) {
        std::fprintf(stderr, "[pcache] wrote %zu bytes to %s\n", size,
                     pipeline_cache_path_.c_str());
    }
}

// Kept as a forward-compatible stub (the model-level cache hook). The pipeline
// cache lives in LoadPipelineCache/SavePipelineCache.
void Runtime::LoadCache() {}

namespace {
// The initializer's recorded byte count is authoritative, so cross-check it
// against dims x the declared element width instead of deriving one from the
// other. Two reasons it has to be a check and not a derivation: a packed format
// (int4/fp4) holds several elements per byte, so byte count is not a function
// of the element count the storage type implies; and a file whose dims, dtype
// or offset disagree with its payload would otherwise be read as a differently
// shaped tensor and produce numbers that look plausible. Every model the
// converter writes satisfies this today, so a mismatch means the file did not
// come from this pipeline — or was edited after it left.
void check_initializer_payload(const load::Initializer &init, ElemKind kind,
                               size_t offset, size_t blob_size) {
    size_t elements = 1;
    for (uint32_t d : init.dims) {
        elements *= d;
    }
    const size_t expected = elem_bytes(kind, elements);
    if (init.size != expected) {
        std::string dims;
        for (uint32_t d : init.dims) {
            dims += (dims.empty() ? "" : "x") + std::to_string(d);
        }
        throw std::runtime_error(
            "vkop: initializer " + init.name + " is recorded as " +
            std::to_string(init.size) + " bytes but " + init.dtype + " [" +
            dims + "] is " + std::to_string(expected));
    }
    if (offset + expected > blob_size) {
        throw std::runtime_error("vkop: initializer " + init.name +
                                 " payload at offset " +
                                 std::to_string(offset) + " runs " +
                                 std::to_string(offset + expected - blob_size) +
                                 " bytes past the initializer blob");
    }
}

// ONNX TensorProto DataType -> the name Cast's `to` attribute carries, for
// diagnostics only. Kept next to check_initializer_payload because both exist
// to turn a file whose contents disagree with its own metadata into a message
// that names the offending value.
const char *onnx_type_name(int t) {
    switch (t) {
    case 1:
        return "FLOAT";
    case 2:
        return "UINT8";
    case 3:
        return "INT8";
    case 4:
        return "UINT16";
    case 5:
        return "INT16";
    case 6:
        return "INT32";
    case 7:
        return "INT64";
    case 9:
        return "BOOL";
    case 10:
        return "FLOAT16";
    case 11:
        return "DOUBLE";
    case 12:
        return "UINT32";
    case 13:
        return "UINT64";
    case 16:
        return "BFLOAT16";
    case 17:
        return "FLOAT8E4M3FN";
    case 19:
        return "FLOAT8E5M2";
    case 22:
        return "INT4";
    case 23:
        return "FLOAT4E2M1";
    default:
        return nullptr;
    }
}

// VKOP_DUMP_NODE=<substr>: print one line per bound tensor whose name contains
// the substring, immediately after that node executes.
//
// This exists because a post-Run walk of the tensor pool is NOT a valid way to
// read an intermediate: the shape pool recycles tensor objects, so by the time
// Run returns a name may map to a buffer some later node has already written.
// Measured on the 27B, the post-Run dump reported a Sigmoid whose values were
// outside [0,1] and a Reshape peaking at 8e7 -- those were recycled buffers,
// not that node's output. Dumping from inside the level loop is the only point
// where the bytes still belong to the op that just wrote them.
void dump_node_tensors(
    const std::string &node_name,
    const std::vector<std::shared_ptr<core::ITensor>> &outs,
    const std::shared_ptr<VulkanCommandPool> &cmdpool) {
    for (const auto &t : outs) {
        if (!t || !t->gpu_resource()) continue;
        if (t->elem_kind() == core::ElemKind::kFloat16 ||
            t->dtype() == typeid(uint16_t)) {
            auto g = core::as_tensor<uint16_t>(t);
            if (!g) continue;
            g->copyToCPU(cmdpool);
            const auto &d = g->data();
            double s = 0.0;
            float mn = 1e30f, mx = -1e30f;
            // bf16 shares the uint16_t container, so the decode has to follow
            // elem_kind -- an fp16 read of bf16 bits reports plausible garbage
            // and sent two debugging rounds after defects that were not there.
            const bool bf = t->elem_kind() == core::ElemKind::kBFloat16;
            for (auto raw : d) {
                const float v = bf ? core::bf16_to_float(raw)
                                   : core::ITensor::fp16_to_fp32(raw);
                s += v;
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            std::printf("[node] %-34s %s n=%zu min=%.5g max=%.5g mean=%.5g\n",
                        node_name.c_str(), bf ? "bf16" : "fp16", d.size(), mn,
                        mx, d.empty() ? 0.0 : s / d.size());
        } else if (t->dtype() == typeid(float)) {
            auto g = core::as_tensor<float>(t);
            if (!g) continue;
            g->copyToCPU(cmdpool);
            const auto &d = g->data();
            double s = 0.0;
            float mn = 1e30f, mx = -1e30f;
            for (float v : d) {
                s += v;
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            std::printf("[node] %-34s fp32 n=%zu min=%.5g max=%.5g mean=%.5g\n",
                        node_name.c_str(), d.size(), mn, mx,
                        d.empty() ? 0.0 : s / d.size());
        }
    }
}

// VKOP_ATTN_CAPTURE: raw bytes of an Attention node's Q/K/V inputs and Y
// output, one .bin per tensor plus a one-line "[attncap] name tag dims" on
// stdout. Diagnostic only; a file that already exists is skipped so the first
// round's bytes win (the inputs move every denoising step).
void capture_attn_tensors(
    const std::string &dir, const std::string &node_name,
    const std::vector<std::shared_ptr<core::ITensor>> &ins,
    const std::vector<std::shared_ptr<core::ITensor>> &outs,
    const std::shared_ptr<VulkanCommandPool> &cmdpool) {
    if (dir.empty() || ins.size() < 3) return;
    static bool made_dir = false;
    if (!made_dir) {
        std::string cmd = "mkdir -p '" + dir + "'";
        (void)!std::system(cmd.c_str());
        made_dir = true;
    }
    auto one = [&](const std::shared_ptr<core::ITensor> &t, const char *tag,
                   size_t k) {
        if (!t) return;
        if (t->elem_kind() != core::ElemKind::kBFloat16) return;
        auto g = core::as_tensor<uint16_t>(t);
        if (!g) return;
        const std::string path =
            dir + "/" + node_name + "_" + tag + std::to_string(k) + ".bin";
        {
            std::ifstream ex(path, std::ios::binary);
            if (ex.good()) return;
        }
        g->copyToCPU(cmdpool);
        const auto &d = g->data();
        std::ofstream os(path, std::ios::binary);
        if (os) {
            os.write(reinterpret_cast<const char *>(d.data()),
                     static_cast<std::streamsize>(d.size() * sizeof(uint16_t)));
        }
        std::string shape;
        for (int dim : t->getShape()) {
            if (!shape.empty()) shape += "x";
            shape += std::to_string(dim);
        }
        std::printf("[attncap] %s %s%zu shape=%s bytes=%zu\n",
                    node_name.c_str(), tag, k, shape.c_str(),
                    d.size() * sizeof(uint16_t));
        // copyToCPU toCPU()s the tensor (converted_=false); restore the
        // GPU-resident flag and release the host copy so the next round does
        // not re-upload or keep 1 GiB per tensor of host RAM.
        g->toGPU();
        std::vector<uint16_t>().swap(g->data());
    };
    for (size_t k = 0; k < 3; ++k) one(ins[k], "in", k);
    one(outs.empty() ? nullptr : outs[0], "out", 0);
}
} // namespace

// The *_sg build of a primary key. Norm/softmax/attention compile a second
// module of the same source with -DSUBGROUP, which folds the workgroup reduce
// with subgroupAdd/Max instead of the 256-slot shared tree; it is only legal
// where the device advertises VK_SUBGROUP_FEATURE_ARITHMETIC_BIT. A missing
// key (an older .vkopbin subset, or an op with no _sg module) or a missing
// feature keeps the base key -- the variant is an optimization, never a
// requirement, so this cannot fail a load.
static std::string
subgroup_variant_key(const vkop::core::ShaderArchive &archive,
                     const vkop::VulkanDevice &dev, const std::string &key) {
    if (key.empty() || !dev.supportsSubgroupArithmetic()) {
        return key;
    }
    const std::string sg = key + "_sg";
    return archive.lookup(sg).first != nullptr ? sg : key;
}

// Which archive key this node's op should be looked up under. The .vkopbin
// records the converter's answer (Model.kernel_plans, Node.plan) and that is
// what we read: the embedded archive was built from the same rows by
// shader_map.shader_keys_for_model, so "the key we ask for" and "the bytes we
// shipped" come from one decision instead of two independent derivations of
// it. A file without the field (every model converted before it existed) falls
// back to the built-in OpType table, unchanged.
std::string
Runtime::kernel_key_for_node(const load::Node &n, vkop::ops::OpType type,
                             int op_fp16,
                             const vkop::core::KernelPlan **plan) const {
    *plan = nullptr;
    if (n.plan_index >= 0 &&
        n.plan_index < static_cast<int>(kernel_plans_.size())) {
        const auto &p = kernel_plans_[n.plan_index];
        if (!p.empty() && (p.op_type.empty() || p.op_type == n.op_type)) {
            *plan = &p;
            // op_fp16 == 2 is bf16: the plan's _fp16 cell names the module,
            // and the bf16 build of that module carries the _bf16 suffix (the
            // archive holds both, see the DUAL_FP16_SHADERS loop in
            // CMakeLists.txt).
            std::string k = p.key(backend_buffer_, op_fp16 == 2 ? 1 : op_fp16);
            if (op_fp16 == 2 && !k.empty()) {
                static const std::string fp16_suffix = "_fp16";
                if (k.size() > fp16_suffix.size() &&
                    k.compare(k.size() - fp16_suffix.size(),
                              fp16_suffix.size(), fp16_suffix) == 0) {
                    k.replace(k.size() - fp16_suffix.size(),
                              fp16_suffix.size(), "_bf16");
                }
            }
            return k;
        }
        std::fprintf(stderr,
                     "[load] node %s (op_type=%s) points at kernel plan %d "
                     "which describes %s; using the built-in kernel table\n",
                     n.name.c_str(), n.op_type.c_str(), n.plan_index,
                     p.empty() ? "no op" : p.op_type.c_str());
    }
    return shader_key_for(type, backend_buffer_,
                          op_fp16 == 2 ? 1 : op_fp16, op_fp16 == 2);
}

void Runtime::LoadModel() {
    // Reset what the previous load took: a Runtime may load twice (a model
    // swap), and a stale list would make the skip set look bigger than it is.
    unloaded_taken_.clear();
    run_static_tables_valid_ = false;
    // Comma-separated: one dump pass per name, so a whole chain can be
    // captured in a single run instead of one 45 s round each.
    if (const char *dm = std::getenv("VKOP_DUMP_NODE")) {
        std::string all(dm), one;
        std::stringstream ss(all);
        while (std::getline(ss, one, ',')) {
            if (!one.empty()) dump_matches_.push_back(one);
        }
    }
    if (const char *cd = std::getenv("VKOP_ATTN_CAPTURE")) {
        attn_capture_dir_ = cd;
    }
    if (const char *cn = std::getenv("VKOP_ATTN_CAPTURE_NODES")) {
        std::string all(cn), one;
        std::stringstream ss(all);
        while (std::getline(ss, one, ',')) {
            if (!one.empty()) attn_capture_names_.push_back(one);
        }
    }
    const bool pprof = pipeline_prof_enabled();
    const auto load_t0 = std::chrono::steady_clock::now();
    pipeline_prof_set_phase("load");
    ds_prof_set_phase("load");
    LoadPipelineCache();

    auto model = load::VkModel(model_path_);

    // SPIR-V source: the archive the .vkopbin itself carries. onnx2vkop
    // always embeds one, and libvkop ships no built-in SPIR-V, so this is the
    // only place a shipping binary can get shaders from -- that is the
    // single-file property, and there is deliberately no environment override
    // that could quietly substitute different kernels at run time. A model
    // without an archive (an old file, or one converted before the master
    // archive existed) leaves every op with nothing to build from and fails
    // loudly at op build time. Ops built outside LoadModel -- unit fixtures,
    // probes -- get theirs from ShaderArchive::process_default(), installed by
    // include/dev_shaders.hpp.
    if (model.shader_archive_size > 0) {
        shader_archive_ = ShaderArchive::open_from_memory(
            model.shader_archive_memory, model.shader_archive_size);
        if (!shader_archive_) {
            std::fprintf(stderr,
                         "[shaders] %s carries a shader archive blob that is "
                         "not a usable VKSP archive; every op will fail to "
                         "resolve its shader. Reconvert it with onnx2vkop.\n",
                         model_path_.c_str());
        }
    }
    if (std::getenv("VKOP_SHADER_DEBUG")) {
        if (shader_archive_) {
            std::fprintf(stderr, "[shaders] opened %s (%zu entries)\n",
                         model_path_.c_str(), shader_archive_->entry_count());
        } else if (model.shader_archive_size == 0) {
            std::fprintf(stderr,
                         "[shaders] %s carries no shader archive; there is no "
                         "other source, since libvkop embeds no shaders\n",
                         model_path_.c_str());
        }
    }

    // model.dump_model();
    // Take ownership of the kernel plan before anything can outlive `model`:
    // LoadModel's VkModel is a local and its FlatBuffer strings die with it,
    // while the ops built below live for the Runtime's whole lifetime. Empty
    // for a pre-plan file, which then uses the built-in table.
    kernel_plans_ = std::move(model.kernel_plans);
    std::unordered_map<std::string, std::shared_ptr<ITensor>> tensor_map;

    std::unordered_map<std::string, std::string> inputs_for_node_type;
    std::unordered_map<std::string, std::queue<std::shared_ptr<ITensor>>>
        outshape_tensor_map;

    std::unordered_map<std::string, int> consumers;

    auto dev = m_cmdpool_->getVulkanDevice();
    // Probe the driver's real workgroup shared-memory ceiling once per device
    // if the model carries the probe module. The reported limit can be
    // pessimistic (Adreno 650 reports 32 KiB but accepts 48 KiB+), and the
    // effective budget sizes specialization constant 255 in modules that ask
    // for it and is compared against shared-memory tier variants
    // (_sm32/_sm64/...); no tier variants ship today, so that lookup always
    // lands on the base key.
    if (dev && shader_archive_) {
        auto [probe_spv, probe_len] =
            shader_archive_->lookup("buffer_smem_probe");
        if (probe_spv && probe_len) {
            dev->probeSharedMemoryLimit(probe_spv, probe_len);
        }
    }

    // The image backend packs every >=3-D initializer/input as an RGBA
    // image2DArray and the converter's kernel plans name image shaders, so a
    // device without image support cannot run that layout at all.
    //
    // The buffer backend is the complete one (Gemm/Topk/Gather/Shape/Where/
    // Range/Squeeze/Conv1d/LinearAttention have no image twin), and the
    // converter fills BOTH the image and buffer columns of every KernelPlan,
    // so a graph converted for image still carries buffer keys. Switching here
    // -- before any tensor is allocated, which is what makes it safe: every
    // layout decision below derives from backend_buffer_ -- keeps any graph
    // runnable on an image-less device.
    //
    // Only when the caller did NOT pick a backend. An explicit
    // set_backend_buffer(false) is a deliberate request and is refused rather
    // than silently rewritten, because the tensors the caller then hands in
    // are packed for the image layout (ResizeInput/fill paths) and a late
    // switch would misread them.
    if (!backend_buffer_ && !dev->is_support_images()) {
        if (backend_buffer_explicit_) {
            throw std::runtime_error(
                "Runtime: the image backend was requested, but the device has "
                "no image support (" +
                (dev->image_unsupported_reason().empty()
                     ? std::string("images disabled")
                     : dev->image_unsupported_reason()) +
                "). Drop set_backend_buffer(false) to let the device choose, "
                "or pass set_backend_buffer(true).");
        }
        LOG_INFO("device has no image support; using the buffer backend");
        backend_buffer_ = true;
    }
    // Stream initializers straight out of the file instead of reading them
    // through the mmap: faulting a multi-GB blob in one 16KB page at a time
    // measures ~1.4 GB/s here, large preads ~13 GB/s in isolation (~4 GB/s once
    // the per-buffer staging submit+wait is in the loop) — and the bytes land
    // in the Vulkan staging buffer without the usual host->host memcpy. Only
    // verbatim buffer copies can use it (an image upload converts the layout
    // on the host, and the int64/int32 shape constants are consumed by the CPU
    // anyway), so those keep the mapped view. VKOP_LOAD_MMAP=1 forces the old
    // path for A/B runs.
    const bool stream_blob = std::getenv("VKOP_LOAD_MMAP") == nullptr &&
                             model.initializer_memory != nullptr;
    const load::FileMapping *blob_file =
        stream_blob ? &model.fileMapping() : nullptr;
    const size_t blob_base = model.initializer_file_offset;
    if (blob_file != nullptr)
        blob_file->advise_sequential();
    auto file_fill = [&](size_t blob_offset) {
        return [blob_file, blob_base, blob_offset](void *dst, size_t len,
                                                   size_t done) {
            blob_file->read_at(dst, len, blob_base + blob_offset + done);
        };
    };

    // preprocess inputs, make sure we know node types for inputs
    for (const auto &n : model.nodes) {
        for (const auto &in_shape : n.inputs) {
            inputs_for_node_type[in_shape.name] = n.op_type;
            consumers[in_shape.name] += 1;
        }
    }
    printf("Total nodes %zu\n", model.nodes.size());

    // Conv weight-image layout, decided by the converter and written on the
    // node as weight_transpose / weight_pack (ConvWeightLayoutPass in
    // onnx2vkop/optimizer.py). This used to be inferred here from
    // inputs_for_node_type plus the weight's geometry, which had two faults:
    // the name -> op_type map is last-writer-wins, so a weight shared by two
    // consumers took whichever node was walked last, and the transpose flag was
    // applied without a rank guard, so a 5-D Conv3d weight got transpose=1 and
    // Tensor::getGPUShape invented a batch/chan for it. A file written before
    // the attributes falls back to the rank-gated geometry rule, so no on-disk
    // model is orphaned. Two Convs sharing a weight is not a hazard any more:
    // the converter writes the same values on both, so either entry agrees.
    std::unordered_map<std::string, std::pair<bool, bool>> conv_weight_layout;
    for (const auto &n : model.nodes) {
        if ((n.op_type != "Conv" && n.op_type != "Conv2d") ||
            n.inputs.size() < 2)
            continue;
        const bool rank4 = n.inputs[1].dims.size() == 4;
        bool transpose = rank4, pack = rank4;
        if (auto it = n.attributes.find("weight_transpose");
            it != n.attributes.end())
            transpose = std::stol(it->second) != 0;
        if (auto it = n.attributes.find("weight_pack");
            it != n.attributes.end())
            pack = std::stol(it->second) != 0;
        conv_weight_layout[n.inputs[1].name] = {transpose, pack};
    }

    // bf16 MatMul B weights to range-check while they upload. The converter
    // writes bf16_wide=1 on a MatMul whose bf16 B holds |w| > 65504 (or
    // inf/NaN), which keeps the half-staging tile routes away; it writes
    // nothing when the weight is in range, so a missing attribute cannot tell
    // "in range" from "written before the scan existed". The bytes pass through
    // host memory anyway -- the mmap view, or the staging chunk / UMA mapping
    // file_fill just wrote -- so the same bit test runs over them there, with no
    // extra copy, and a hit sets the attribute on every consumer below.
    // VKOP_BF16_SCAN=0 skips it (the converter's attribute still applies).
    const bool bf16_scan_on = [] {
        const char *e = std::getenv("VKOP_BF16_SCAN");
        return e == nullptr || std::atoi(e) != 0;
    }();
    std::unordered_set<std::string> bf16_scan_names;
    std::unordered_set<std::string> bf16_wide_names;
    if (bf16_scan_on) {
        for (const auto &n : model.nodes) {
            if (n.op_type == "MatMul" && n.inputs.size() >= 2 &&
                n.attributes.find("bf16_wide") == n.attributes.end()) {
                bf16_scan_names.insert(n.inputs[1].name);
            }
        }
    }

    // Batched initializer upload. Every initializer otherwise gets its own
    // staging copy plus a submit and a fence wait, which measures 271 us
    // whatever the buffer holds: llm.vkopbin's 2846 entries are therefore
    // dominated by pipeline round trips, not by bytes (19 KiB of payload sits
    // in entries of 64 B and below). Recording those copies into one command
    // buffer and flushing it every few MiB keeps the identical aligned,
    // zero-tailed upload while turning N waits into about one. Big weights stay
    // on their own synchronous flush because they are bandwidth-bound -- the
    // submit is nothing next to the copy -- and staging several MiB at once
    // would only pin that much host memory. VKOP_BATCH_UPLOAD=0 restores the
    // per-tensor flush, for A/B runs.
    const char *batch_env = std::getenv("VKOP_BATCH_UPLOAD");
    const bool batch_upload = batch_env == nullptr || batch_env[0] != '0';
    constexpr size_t kBatchMaxInit = 65536;
    constexpr size_t kBatchStagingLimit = 4 << 20;
    std::shared_ptr<VulkanCommandBuffer> batch_cmd;
    size_t batched_uploads = 0;
    size_t batched_bytes = 0;
    auto batch_flush = [&]() {
        if (!batch_cmd) {
            return;
        }
        batch_cmd->end();
        batch_cmd->submit(dev->getComputeQueue());
        batch_cmd->wait();
        // The staged bytes are only consumed now, so the pool must not recycle
        // them before this point -- that is why the per-upload reset moved
        // here.
        m_cmdpool_->getStagingBufferPool()->reset();
        batch_cmd.reset();
        batched_bytes = 0;
    };
    // The command buffer this upload records into, or nullptr when it has to
    // run synchronously (batching off, or a buffer too big to be
    // latency-bound).
    auto batch_for = [&](size_t bytes) -> std::shared_ptr<VulkanCommandBuffer> {
        // A synchronous upload ends with stpool->reset(), which recycles every
        // staged byte the pool has handed out -- including the ones still
        // referenced by copies recorded into the open batch and not yet
        // submitted. Drain the batch first so those copies read real data.
        if (!batch_upload || bytes == 0 || bytes > kBatchMaxInit) {
            batch_flush();
            return nullptr;
        }
        if (batch_cmd && batched_bytes + bytes > kBatchStagingLimit) {
            batch_flush();
        }
        if (!batch_cmd) {
            batch_cmd = std::make_shared<VulkanCommandBuffer>(m_cmdpool_);
            batch_cmd->begin();
        }
        // Count what the pool really hands out: every allocation is padded to
        // its 256-byte alignment, so thousands of tiny entries take far more
        // staging than their payload.
        batched_bytes += (bytes + 255) & ~static_cast<size_t>(255);
        batched_uploads++;
        return batch_cmd;
    };

    // Inputs are dtype-aware now that ShapeRef carries dtype. For the buffer
    // (SSBO) backend every input is a storage buffer; for the legacy image
    // backend fp16 inputs stay as input images (matching the original
    // behaviour that add_conv_model and the vision tests rely on).
    for (const auto &i : model.inputs) {
        // Sanitize recorded dims: a -1 dynamic sentinel in dims_ would make
        // size_ negative (size_ *= d) in the ctor, breaking the initial
        // as_storage_buffer allocation. Replace -1 with a placeholder 1 — the
        // real shape is supplied later by ResizeInput (the LLM driver calls
        // rt->ResizeInput(name, arr.shape) before Run). 0 (genuinely empty)
        // is kept.
        std::vector<int32_t> in_dims;
        in_dims.reserve(i.dims.size());
        for (auto d : i.dims) {
            in_dims.push_back(d < 0 ? 1 : d);
        }
        std::shared_ptr<ITensor> t;
        if (backend_buffer_) {
            // The file's dtype string decides; the C++ storage type is picked
            // from it, never the other way round. An unrecorded dtype keeps the
            // historical fp16 default (older writer versions omit the field).
            const std::string dt = i.dtype.empty() ? "float16" : i.dtype;
            const ElemKind kind =
                require_supported_elem(dt, ("graph input " + i.name).c_str());
            switch (kind) {
            case ElemKind::kInt64: {
                auto typed = std::make_shared<Tensor<int64_t>>(in_dims);
                typed->set_elem_kind(kind);
                typed->set_ref_cnt_forever();
                typed->set_read_only_leaf();
                typed->as_storage_buffer(dev);
                t = typed;
                break;
            }
            case ElemKind::kInt32: {
                auto typed = std::make_shared<Tensor<int>>(in_dims);
                typed->set_elem_kind(kind);
                typed->set_ref_cnt_forever();
                typed->set_read_only_leaf();
                typed->as_storage_buffer(dev);
                t = typed;
                break;
            }
            case ElemKind::kInt8:
            case ElemKind::kBool:
            case ElemKind::kUint8: {
                // bool/int8/uint8 share the int8 storage representation; the
                // LLM's image_pad_mask is bool but buffer ops consume it as
                // bytes, and a uint8 QDQ weight (ORT dynamic quantize's default
                // for weights) rides the same container with elem_kind
                // recording the unsigned interpretation.
                auto typed = std::make_shared<Tensor<int8_t>>(in_dims);
                typed->set_elem_kind(kind);
                typed->set_ref_cnt_forever();
                typed->set_read_only_leaf();
                typed->as_storage_buffer(dev);
                t = typed;
                break;
            }
            case ElemKind::kFloat32: {
                auto typed = std::make_shared<Tensor<float>>(in_dims);
                typed->set_elem_kind(kind);
                typed->set_ref_cnt_forever();
                typed->set_read_only_leaf();
                typed->as_storage_buffer(dev);
                t = typed;
                break;
            }
            // bf16 takes the fp16 path exactly: same two-per-word uint16_t
            // storage, same leaf semantics. The KIND is what tells the op
            // which bit layout to unpack (shaders/common/bf16.comp), so
            // nothing here depends on the difference.
            case ElemKind::kFloat16:
            case ElemKind::kBFloat16: {
                auto typed = std::make_shared<Tensor<uint16_t>>(in_dims);
                typed->set_elem_kind(kind);
                typed->set_ref_cnt_forever();
                typed->set_read_only_leaf();
                typed->as_storage_buffer(dev);
                t = typed;
                break;
            }
            // fp8 rides an int8_t container the same way a bool mask or an int8
            // weight does: the byte is a payload only a shader decodes, and
            // elem_kind() is what records which fp8 variant it is. The LLM KV
            // cache uses this path when the graph's past_key_values inputs are
            // spelled float8e4m3fn (see kv_cache.hpp).
            case ElemKind::kFloat8E4M3FN:
            case ElemKind::kFloat8E5M2: {
                auto typed = std::make_shared<Tensor<int8_t>>(in_dims);
                typed->set_elem_kind(kind);
                typed->set_ref_cnt_forever();
                typed->set_read_only_leaf();
                typed->as_storage_buffer(dev);
                t = typed;
                break;
            }
            // A packed 4-bit graph input (the LLM's 4-bit KV cache): int4/nf4/
            // float4e2m1 hold two values per byte, so dims stay the logical
            // shape while the payload is half the element count.
            // set_payload_bytes must run before as_storage_buffer() sizes the
            // SSBO. The same int8_t container carries the raw nibbles -- only
            // the consuming shader knows a value is half a slot.
            case ElemKind::kInt4:
            case ElemKind::kNF4:
            case ElemKind::kFloat4E2M1:
            case ElemKind::kUint4: {
                auto typed = std::make_shared<Tensor<int8_t>>(in_dims);
                typed->set_elem_kind(kind);
                size_t elements = 1;
                for (auto d : in_dims) {
                    elements *= static_cast<size_t>(d);
                }
                typed->set_payload_bytes(
                    static_cast<int>(elem_bytes(kind, elements)));
                typed->set_ref_cnt_forever();
                typed->set_read_only_leaf();
                typed->as_storage_buffer(dev);
                t = typed;
                break;
            }
            default:
                throw std::runtime_error(
                    "vkop: graph input " + i.name + " has element format " +
                    elem_name(kind) + ", which no input path can hold");
            }
            // A graph input the driver fills from the host (fillToCPU +
            // copyToGPU before Run) has valid host bytes for its whole
            // lifetime: it is a leaf no node writes, so a copyToCPU could only
            // re-derive the same bytes. Without this every consumer that
            // reaches one through a CPU-path op pays a full sync readback —
            // pre_readback_hook forces a graph-segment boundary, then
            // submit+wait. Measured 2026-10-22: the vision tower's two
            // grid_thw Gathers, and the LLM's /mrope_static/Cast
            // (position_ids) + /NonZero (image_pad_mask), ~0.7-0.9 ms each,
            // re-paid once per phase because invalidate_replay() resets the
            // shape caches at the prefill->decode boundary.
            //
            // set_host_copy_valid(), NOT set_host_authoritative(): the
            // latter doubles as a CPU-path selector in Reshape /
            // SqueezeUnsqueeze / Concat / Gather / Transpose / Slice / Where /
            // Equal, and marking grid_thw with it sent the vision graph's
            // grid-derived seq chain down the host path, leaving the tower's
            // attention K at seq=-1 ("Attention: kv_len must be > 0"). The new
            // flag is read by copyToCPU alone, so it removes the readbacks and
            // changes no branch.
            //
            // Restricted to the metadata dtypes on purpose: the fp16/fp8/int4
            // past_key_values inputs are written IN PLACE by the fused
            // Attention op (present==past), so their host bytes go stale after
            // the first round and must not be advertised as valid.
            if (kind == ElemKind::kInt64 || kind == ElemKind::kInt32 ||
                kind == ElemKind::kInt8 || kind == ElemKind::kBool ||
                kind == ElemKind::kUint8) {
                t->set_host_copy_valid();
            }
        } else {
            // legacy image backend: fp16 inputs as images (original path).
            auto t16 = std::make_shared<Tensor<uint16_t>>(in_dims);
            t16->set_ref_cnt_forever();
            t16->set_read_only_leaf();
            t16->as_input_image(dev, nullptr);
            t = t16;
        }
        inputs_[i.name] = t;
        tensor_map[i.name] = t;
    }

    for (const auto &o : model.outputs) {
        // The file's dtype string decides for fp8 outputs (the LLM KV cache's
        // present_key_values when stored as fp8); precision_ stays the fallback
        // for the historical fp16/fp32-only outputs (logits, visual features).
        const std::string odt = o.dtype.empty() ? "" : o.dtype;
        const ElemKind okind =
            odt.empty() ? ElemKind::kInvalid : elem_kind_from_name(odt);
        if (okind == ElemKind::kFloat8E4M3FN ||
            okind == ElemKind::kFloat8E5M2) {
            auto t = std::make_shared<Tensor<int8_t>>(o.dims, true);
            t->set_elem_kind(okind);
            t->set_ref_cnt_forever();
            t->set_read_only_leaf();
            outputs_[o.name] = t;
            tensor_map[o.name] = t;
            real_outputs_[o.name] = t;
        } else if (elem_kind_packed(okind)) {
            // A packed 4-bit graph output (the LLM's 4-bit present_key_values):
            // logical dims from the file, payload half the element count. The
            // kind must be set before the ctor's packed branch sizes size_.
            auto t = std::make_shared<Tensor<int8_t>>(o.dims, true);
            t->set_elem_kind(okind);
            t->set_ref_cnt_forever();
            t->set_read_only_leaf();
            outputs_[o.name] = t;
            tensor_map[o.name] = t;
            real_outputs_[o.name] = t;
        } else if (okind == ElemKind::kInt32) {
            // A TopK indices graph output (the MoE router's top-k ids): the
            // kernel writes int32 and ops/Topk.hpp refuses anything else at
            // execute time. Pre-binding an fp16 tensor under this name makes
            // the node-output walk take it verbatim (the tensor_map hit in
            // the "model output" branch) and the op throws on first run, so
            // the file's dtype must be honored here, like the fp8 branches
            // above. Dims are sanitized (the fp16/fp32 branches keep raw
            // dims on purpose — established behavior the dense model's
            // dynamic outputs rely on): a raw -1 in an int32 [bs, k] output
            // makes size_ negative and vkCreateBuffer rejects the huge
            // unsigned result, while the TopK kernel resize()s the shape at
            // execute anyway.
            std::vector<uint32_t> sane;
            sane.reserve(o.dims.size());
            for (int d : o.dims) {
                sane.push_back(d < 0 ? 1u : static_cast<uint32_t>(d));
            }
            auto t = std::make_shared<Tensor<int32_t>>(sane, true);
            t->set_ref_cnt_forever();
            t->set_read_only_leaf();
            outputs_[o.name] = t;
            tensor_map[o.name] = t;
            real_outputs_[o.name] = t;
        } else if (okind == ElemKind::kInt64) {
            // An int64 graph output (a model that exposes shape metadata as an
            // output, e.g. a shape or index vector). Without this branch the
            // output falls through to the precision_ default and is created as
            // an fp16/fp32 tensor; the node-output walk then takes that
            // tensor verbatim (the tensor_map hit in the "model output"
            // branch), so `as_tensor<int64_t>(outputs[0])` returns null inside
            // the producing op and dereferences it. Dims are sanitized for the
            // same reason as the int32 branch: a raw -1 makes size_ negative
            // and the resulting unsigned buffer size is rejected, while the
            // op resize()s to the concrete shape at execute time anyway.
            // Created ON the GPU, unlike the per-node int64 intermediates: a
            // graph output goes through the "model output" branch of the node
            // walk, which asserts the pre-bound tensor is already on the GPU.
            std::vector<uint32_t> sane;
            sane.reserve(o.dims.size());
            for (int d : o.dims) {
                sane.push_back(d < 0 ? 1u : static_cast<uint32_t>(d));
            }
            auto t = std::make_shared<Tensor<int64_t>>(sane, true);
            t->set_elem_kind(ElemKind::kInt64);
            t->set_ref_cnt_forever();
            t->set_read_only_leaf();
            outputs_[o.name] = t;
            tensor_map[o.name] = t;
            real_outputs_[o.name] = t;
        } else if (okind == ElemKind::kFloat32) {
            // The file says fp32, and fp32 has to win over precision_. A model
            // can carry a mixed-precision output: the qwen3_5 linear-attention
            // state (`conv_state_out_*`, `recurrent_state_out_*`) is fp32 in an
            // otherwise-fp16 artifact, because its recurrence accumulates in
            // fp32 (see ops/LinearAttention.hpp). Creating it as fp16 here
            // makes the producing op's as_tensor<float>(outputs[1]) return null
            // and it throws "state_out is not an fp32 tensor".
            //
            // Before this branch existed every float output took precision_,
            // which was right for the historical graphs because their
            // declarations agreed with it.
            auto t = std::make_shared<Tensor<float>>(o.dims, true);
            t->set_elem_kind(ElemKind::kFloat32);
            t->set_ref_cnt_forever();
            t->set_read_only_leaf();
            outputs_[o.name] = t;
            tensor_map[o.name] = t;
            real_outputs_[o.name] = t;
        } else if (okind == ElemKind::kBFloat16) {
            // A bf16 graph output (--act bf16). Same container as
            // fp16, so without this branch it fell to precision_ and was born
            // kFloat16: the producer then resolved its _fp16 module (or, with
            // a bf16 input, mixed the two) and the caller decoded bf16 bytes
            // as fp16. The kind is the whole contract.
            if (!backend_buffer_) {
                throw std::runtime_error(
                    "vkop: graph output " + o.name +
                    " is bfloat16, which only the buffer backend produces");
            }
            auto t = std::make_shared<Tensor<uint16_t>>(o.dims, true);
            t->set_elem_kind(ElemKind::kBFloat16);
            t->set_ref_cnt_forever();
            t->set_read_only_leaf();
            outputs_[o.name] = t;
            tensor_map[o.name] = t;
            real_outputs_[o.name] = t;
        } else if (precision_ == 1) {
            auto t = std::make_shared<Tensor<uint16_t>>(o.dims, true);
            t->set_ref_cnt_forever();
            t->set_read_only_leaf();
            outputs_[o.name] = t;
            tensor_map[o.name] = t;
            real_outputs_[o.name] = t;
        } else {
            auto t = std::make_shared<Tensor<float>>(o.dims, true);
            t->set_ref_cnt_forever();
            t->set_read_only_leaf();
            outputs_[o.name] = t;
            tensor_map[o.name] = t;
            real_outputs_[o.name] = t;
        }
    }

    auto handle_floating_point_tensor = [&](const load::Initializer &init,
                                            const uint8_t *src_base,
                                            size_t blob_offset, auto &tensor,
                                            Bf16RangeScan *bf16_scan =
                                                nullptr) {
        using T =
            typename std::remove_reference_t<decltype(*tensor)>::value_type;
        auto *src = const_cast<T *>(reinterpret_cast<const T *>(src_base));
        tensor->set_ref_cnt_forever();
        tensor->set_read_only_leaf();
        // Weight-image layout, as the converter decided it: transpose swaps the
        // image's batch/chan addressing, pack folds the channel group into the
        // width. Both are inert on the buffer backend (Conv2dBufferPC has no
        // such fields).
        if (auto it = conv_weight_layout.find(init.name);
            it != conv_weight_layout.end()) {
            if (it->second.first)
                tensor->set_transpose();
            if (it->second.second)
                tensor->set_pack();
        }

        if (backend_buffer_) {
            // A paged weight (set_paged_initializers): bind it into the shared
            // arena instead of allocating a private buffer, and never upload
            // its bytes. The sub-range keeps a normal SSBO of exactly the size
            // the op expects, at the offset the arena assigned, so the op is
            // unchanged -- only which bytes back it, and who fills them.
            //
            // Deliberately NOT marked on-GPU: a pager writes the bytes and
            // nothing should believe they are already there.
            if (is_unloaded_initializer(init.name) && paged_arena_) {
                const size_t off = paged_arena_offset(init.name);
                // size() is the payload in BYTES: for a packed 4-bit weight the
                // constructor already reduced it from the logical element count
                // via set_payload_bytes, so this is the arena span to bind --
                // not prod(dims) * sizeof(T).
                const VkDeviceSize len =
                    static_cast<VkDeviceSize>(tensor->size());
                tensor->alias_storage_buffer_range(paged_arena_, off, len,
                                                   nullptr);
                unloaded_taken_.push_back(init.name);
                tensor_map[init.name] = tensor;
                initializers_[init.name] = tensor;
                return;
            }
            // SSBO backend: every initializer is a storage buffer regardless of
            // rank (row-major compact, no NCHW->RGBA image packing). This is
            // the path the LLM (buffer-only ops) uses.
            tensor->as_storage_buffer(dev);
            auto batch = batch_for(init.size);
            if (stream_blob) {
                if (bf16_scan != nullptr) {
                    // Scan each chunk where the read put it (staging, or the
                    // UMA buffer's own mapping): the bytes are already there.
                    auto inner = file_fill(blob_offset);
                    tensor->copyToGPU(
                        m_cmdpool_, nullptr,
                        [inner, bf16_scan](void *dst, size_t len,
                                           size_t done) {
                            inner(dst, len, done);
                            bf16_scan->feed(dst, len);
                        },
                        batch);
                } else {
                    tensor->copyToGPU(m_cmdpool_, nullptr,
                                      file_fill(blob_offset), batch);
                }
            } else {
                if (bf16_scan != nullptr) {
                    bf16_scan->feed(src, init.size);
                }
                tensor->copyToGPU(m_cmdpool_, src, nullptr, batch);
            }
        } else if (tensor->num_dims() <= 2) {
            if (inputs_for_node_type[init.name] == "Conv" ||
                inputs_for_node_type[init.name] == "BatchNormalization") {
                tensor->as_uniform_bufferview(dev);
            } else {
                tensor->as_storage_buffer(dev);
            }
            // src points into the read-only mmap'd initializer blob; the
            // Tensor upload overloads only read from it.
            auto batch = batch_for(init.size);
            if (stream_blob) {
                tensor->copyToGPU(m_cmdpool_, nullptr, file_fill(blob_offset),
                                  batch);
            } else {
                tensor->copyToGPU(m_cmdpool_, src, nullptr, batch);
            }
        } else {
            // The image upload runs synchronously and resets the staging pool,
            // so it cannot overlap a batch that is still pending its submit.
            batch_flush();
            tensor->as_input_image(dev, nullptr, false, true);
            tensor->copyToGPUImage(m_cmdpool_, src, model.rgba);
        }
        tensor_map[init.name] = tensor;
        initializers_[init.name] = tensor;
    };

    auto handle_unified_tensors = [&](const load::Initializer &init,
                                      const uint8_t *src_base, auto &tensor,
                                      auto &meta, auto &buffer) {
        using T =
            typename std::remove_reference_t<decltype(*tensor)>::value_type;
        auto *src = const_cast<T *>(reinterpret_cast<const T *>(src_base));
        tensor->set_ref_cnt_forever();
        tensor->set_read_only_leaf();
        // See handle_floating_point_tensor: the layout is the converter's,
        // read from the node, not inferred from the consumer's op_type.
        if (auto it = conv_weight_layout.find(init.name);
            it != conv_weight_layout.end()) {
            if (it->second.first)
                tensor->set_transpose();
            if (it->second.second)
                tensor->set_pack();
        }

        if (tensor->num_dims() <= 2) {
            tensor->as_uniform_bufferview(dev, buffer, meta.offset());
        } else {
            tensor->as_input_image(dev, nullptr, false, true);
            tensor->copyToGPUImage(m_cmdpool_, src, model.rgba);
        }
        tensor_map[init.name] = tensor;
        initializers_[init.name] = tensor;
    };

    // From here to the final batch_flush only initializers are created: on a
    // UMA device their buffers are host-visible and written in place (see
    // ITensor::InitializerUploadScope).
    std::optional<ITensor::InitializerUploadScope> init_upload_scope;
    init_upload_scope.emplace();

    // ---- shared arena for paged weights ----
    //
    // One device-local buffer that every paged weight binds a sub-range of, so
    // N weights that are never live at once cost one arena rather than the sum
    // of their sizes. Slot assignment happens here (before the upload loop) so
    // handle_floating_point_tensor only has to look the offset up.
    //
    // Alignment: minStorageBufferOffsetAlignment is the device's floor for a
    // non-zero SSBO offset (the same limit the Slice/Split zero-copy views
    // respect). A slot that ignored it would bind at an illegal offset and the
    // descriptor would fail validation rather than compute -- loud, but only at
    // the first dispatch, so it is enforced here instead.
    if (!paged_plan_.names.empty()) {
        const VkDeviceSize align =
            std::max<VkDeviceSize>(1, dev->minStorageBufferOffsetAlignment());
        auto align_up = [align](size_t v) {
            return (v + align - 1) / align * align;
        };
        // Size each weight's slot from the file's own byte count, which is
        // authoritative (a packed 4-bit payload holds several values per byte).
        std::vector<std::pair<std::string, size_t>> slots;
        size_t largest = 0, sum = 0;
        for (const auto &name : paged_plan_.names) {
            auto it = model.initializers.find(name);
            if (it == model.initializers.end()) continue; // not an initializer
            const size_t sz = align_up(it->second.size);
            slots.emplace_back(name, sz);
            largest = std::max(largest, sz);
            sum += sz;
        }
        // Which weights may alias each other. A slot group is the unit that is
        // live all at once, so its members get DISJOINT offsets inside one
        // region sized to their sum; separate groups reuse that same region.
        //
        // Two layouts share this one code path:
        //   * not sharing: every weight gets its own address, which is the same
        //     as "one group, laid out end to end" -- the historical per-weight
        //     layout, so a caller that never asked for sharing is unaffected;
        //   * sharing: groups reuse one region, and a group's members are
        //     packed inside it.
        //
        // The flat share_slots case (no slot_of) makes the whole plan one
        // group -- right for a plan paged one weight at a time, and wrong for a
        // band, which is paged in one call and whose members are read together.
        // That mistake is not theoretical: with one flat slot every weight of a
        // band was copied to offset 0 and the last one won, so a k/q/v band left
        // only v_proj's bytes in VRAM. The model still answered, slightly wrong
        // ("The main and most famous capital of France"), which is the worst
        // kind of wrong; page more bands and it degraded to noise.
        std::string flat = paged_plan_.share_slots ? "\x01all" : "";
        auto group_of = [&](const std::string &name) -> std::string {
            if (!paged_plan_.share_slots) return flat; // one run, all distinct
            if (!paged_plan_.slot_of.empty()) {
                auto it = paged_plan_.slot_of.find(name);
                if (it != paged_plan_.slot_of.end()) return it->second;
            }
            return flat;
        };
        // group -> (bytes laid out end to end, name -> offset within the group)
        std::unordered_map<std::string, size_t> group_cursor;
        std::unordered_map<std::string, size_t> group_bytes;
        std::unordered_map<std::string, size_t> offset_in_group;
        size_t region = 0; // bytes of the largest group: what one region holds
        for (const auto &[name, sz] : slots) {
            const std::string g = group_of(name);
            size_t &cur = group_cursor[g];
            offset_in_group[name] = cur;
            cur += sz;
            group_bytes[g] = cur;
            region = std::max(region, cur);
        }
        if (!slots.empty()) {
            // A shared plan needs one region big enough for the LARGEST group
            // (every group reuses the same region). A split plan needs the sum.
            const size_t shared_need = region;
            const size_t arena_bytes = paged_plan_.arena_bytes != 0
                                           ? paged_plan_.arena_bytes
                                           : (paged_plan_.share_slots ? shared_need
                                                                      : sum);
            if (paged_plan_.share_slots && shared_need > arena_bytes) {
                throw std::runtime_error(
                    "vkop: paged arena is " + std::to_string(arena_bytes) +
                    " bytes but the largest slot group needs " +
                    std::to_string(shared_need) +
                    "; a shared region must hold every weight that is live at "
                    "the same time");
            }
            if (!paged_plan_.share_slots && sum > arena_bytes) {
                throw std::runtime_error(
                    "vkop: paged arena is " + std::to_string(arena_bytes) +
                    " bytes but the per-weight slots need " +
                    std::to_string(sum));
            }
            auto &dev_mut = const_cast<std::shared_ptr<VulkanDevice> &>(dev);
            paged_arena_ = std::make_shared<VulkanBuffer>(
                dev_mut, arena_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            // Every group starts at 0 and lays its members out end to end;
            // groups reuse each other's region, which is what makes a shared
            // plan cost one region instead of the sum.
            for (const auto &[name, sz] : slots) {
                (void)sz;
                paged_offsets_[name] = offset_in_group[name];
            }
            const std::string how =
                paged_plan_.share_slots
                    ? "shared over " + std::to_string(group_bytes.size()) +
                          " group(s)"
                    : std::string("per-weight");
            printf("Paged arena: %.2f MiB, %zu weight(s), %s slots\n",
                   static_cast<double>(arena_bytes) / (1 << 20), slots.size(),
                   how.c_str());
        }
    }

    if (model.unified && !model.unified_meta.empty()) {
        // A unified model sub-allocates every member out of ONE region streamed
        // in a single copy, so a member cannot be left unfilled -- skipping one
        // would mean uploading the region with a hole. Refuse rather than
        // silently upload everything: the caller asked to save VRAM, and a
        // paged plan over a -u artifact is a plan the artifact cannot support.
        if (!unloaded_inits_.empty()) {
            const char *np = model.unified_names.data();
            size_t noff = 0;
            for (const auto &meta : model.unified_meta) {
                const size_t len = meta.name_len();
                if (noff + len > model.unified_names.size()) break; // the
                // main loop below reports this corruption with a better message
                const std::string nm(np + noff, len);
                noff += len;
                if (unloaded_inits_.count(nm) != 0) {
                    throw std::runtime_error(
                        "vkop: initializer " + nm +
                        " was declared unloaded, but this is a unified (-u) "
                        "model: its members share one region and cannot be "
                        "skipped individually; reconvert without -u to page "
                        "them");
                }
            }
        }
        // Unified-tensor sub-allocation: one shared GPU uniform buffer holds
        // the whole unified region of the blob; each tensor is a BufferView at
        // meta.offset() into it. (Replaces the legacy unified_metadata /
        // unified_names / unified_tensors magic-initializer scan.)
        size_t unified_base = model.unified_blob_offset;
        const uint8_t *src_ptr = model.initializer_memory + unified_base;
        const char *name_ptr = model.unified_names.data();

        // Derive the unified region's overall dims from the first meta entry
        // (matches legacy behaviour where unified_tensors was a single blob).
        // The shared buffer's element count is the total unified byte size /
        // sizeof(float); runtime only uses it as a backing store.
        //
        // meta.offset()/size() are unsigned (model/vkop_model.fbs) because the
        // region is a multi-GiB weight store -- 3.2 GiB for an fp16 LLM, whose
        // later members sit past 2^31. The 32-bit field is not the binding
        // limit any more; 4 GiB is, and the converter fails closed before it
        // gets there.
        size_t unified_total_bytes = 0;
        for (const auto &meta : model.unified_meta) {
            size_t end = static_cast<size_t>(meta.offset()) +
                         static_cast<size_t>(meta.size());
            if (end > unified_total_bytes)
                unified_total_bytes = end;
        }
        std::vector<uint32_t> unified_dims = {
            static_cast<uint32_t>(unified_total_bytes / sizeof(float))};
        auto unified_tensor = std::make_shared<Tensor<float>>(unified_dims);
        unified_tensor->set_ref_cnt_forever();
        unified_tensor->set_read_only_leaf();
        auto buffer = unified_tensor->as_uniform_buffer(dev);
        if (stream_blob) {
            unified_tensor->copyToGPU(m_cmdpool_, nullptr,
                                      file_fill(unified_base));
        } else {
            unified_tensor->copyToGPU(
                m_cmdpool_,
                const_cast<float *>(reinterpret_cast<const float *>(src_ptr)));
        }

        size_t name_idx_offset = 0;
        for (const auto &meta : model.unified_meta) {
            // name_len/offset/size are independent fields, so a corrupt or
            // hand-edited file can name a range outside either buffer. Check
            // before dereferencing: this is the check_initializer_payload
            // analogue for the unified path, which has no per-tensor offset to
            // validate against the blob.
            if (static_cast<size_t>(meta.name_len()) >
                    model.unified_names.size() ||
                name_idx_offset >
                    model.unified_names.size() - meta.name_len()) {
                throw std::runtime_error(
                    "vkop: unified_meta entry names " +
                    std::to_string(meta.name_len()) + " bytes at name offset " +
                    std::to_string(name_idx_offset) +
                    ", past the end of unified_names (" +
                    std::to_string(model.unified_names.size()) + " bytes)");
            }
            size_t member_end = static_cast<size_t>(meta.offset()) +
                                static_cast<size_t>(meta.size());
            if (member_end > unified_total_bytes) {
                throw std::runtime_error(
                    "vkop: unified_meta entry at offset " +
                    std::to_string(meta.offset()) + " with size " +
                    std::to_string(meta.size()) + " runs " +
                    std::to_string(member_end - unified_total_bytes) +
                    " bytes past the end of the unified region (" +
                    std::to_string(unified_total_bytes) + " bytes)");
            }
            auto name =
                std::string(name_ptr + name_idx_offset,
                            name_ptr + name_idx_offset + meta.name_len());
            name_idx_offset += meta.name_len();
            auto init = model.initializers[name];
            const ElemKind kind = require_supported_elem(
                init.dtype, ("unified initializer " + init.name).c_str());
            if (kind == ElemKind::kFloat32) {
                auto t = std::make_shared<Tensor<float>>(init.dims);
                t->set_elem_kind(kind);
                handle_unified_tensors(init, src_ptr, t, meta, buffer);
            } else if (kind == ElemKind::kFloat16 ||
                       kind == ElemKind::kBFloat16) {
                // bf16 shares fp16's 2-byte uint16_t container; the kind is
                // what keeps it from being read as fp16.
                auto t = std::make_shared<Tensor<uint16_t>>(init.dims);
                t->set_elem_kind(kind);
                handle_unified_tensors(init, src_ptr, t, meta, buffer);
            } else if (kind == ElemKind::kInt8 || kind == ElemKind::kBool) {
                auto t = std::make_shared<Tensor<int8_t>>(init.dims);
                t->set_elem_kind(kind);
                handle_unified_tensors(init, src_ptr, t, meta, buffer);
            } else {
                // Widening this whitelist for quantized weights was measured,
                // not assumed, to be worthless: fitting LoadModel over the five
                // GLM-Edge graphs (fp16/int8/fp8/int4/nvfp4, paired repeats)
                // gives t = 2.275 s fixed + 0.10 us/MiB + 0.21 ms per
                // initializer, so the 169-338 payload/scale buffers a quantized
                // graph adds cost 0.04-0.07 s ONCE at load and nothing per
                // token (a 4-input vs 2-input MatMul decode was already inside
                // noise). The per-buffer mass is elsewhere and mergeable only
                // in principle: 3847 int64 shape constants per LLM graph, 8-40
                // bytes each. Two harder limits sit on this path regardless of
                // dtype -- UnifiedMeta's offset/size now carry the region past
                // 2 GiB (they are unsigned, see vkop_model.fbs) but still cap
                // it at 4 GiB, which the converter refuses to cross, and the
                // shared buffer's element count above comes from dividing the
                // region by sizeof(float), which a byte or sub-byte payload
                // would not survive.
                throw std::runtime_error(
                    "vkop: unified initializer " + init.name +
                    " has element format " + elem_name(kind) +
                    ", which the unified path cannot sub-allocate");
            }

            model.initializers.erase(name);
        }
    }

    // Upload in ascending blob-offset order: the blob is written front-to-back,
    // so this turns the per-tensor preads into one advancing sweep on this fd,
    // which is the precondition for the POSIX_FADV_SEQUENTIAL hint above to
    // mean anything on Linux/FreeBSD. Measured neutral here — paired cold loads
    // of same-size graphs came out within +-6% either way — because the
    // residual upload cost on this machine is the per-buffer staging
    // submit+wait, not the read order. .at() rather than operator[] so a
    // missing offset throws instead of silently reading from byte 0.
    std::vector<std::pair<size_t, load::Initializer>> ordered_inits;
    ordered_inits.reserve(model.initializers.size());
    for (const auto &itr : model.initializers) {
        ordered_inits.emplace_back(model.initializer_offsets.at(itr.first),
                                   itr.second);
    }
    std::sort(ordered_inits.begin(), ordered_inits.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });

    for (const auto &entry : ordered_inits) {
        const auto &init = entry.second;
        size_t offset = entry.first;
        const uint8_t *src_ptr = model.initializer_memory + offset;
        const ElemKind kind = require_supported_elem(
            init.dtype, ("initializer " + init.name).c_str());
        check_initializer_payload(init, kind, offset,
                                  model.initializer_memory_size);
        // Names that reach a path which cannot be left unfilled are refused
        // here rather than silently uploaded (which would waste the VRAM the
        // caller was trying to save) or silently skipped (which would leave a
        // half-initialized graph). The float/quantized buffer paths handle the
        // skip themselves; these are the three that cannot.
        if (is_unloaded_initializer(init.name) &&
            (kind == ElemKind::kInt64 || kind == ElemKind::kInt32)) {
            throw std::runtime_error(
                "vkop: initializer " + init.name +
                " is a " + elem_name(kind) +
                " constant, which set_unloaded_initializers cannot skip: it is "
                "read on the host, not paged");
        }
        if (is_unloaded_initializer(init.name) && !backend_buffer_) {
            throw std::runtime_error(
                "vkop: initializer " + init.name +
                " was declared unloaded, but this model does not use the "
                "buffer backend; image-backed weights cannot be paged");
        }
        if (kind == ElemKind::kInt64) {
            auto t = std::make_shared<Tensor<int64_t>>(init.dims);
            t->set_elem_kind(kind);
            t->set_ref_cnt_forever();
            t->set_read_only_leaf();
            t->fillToCPU(const_cast<int64_t *>(
                reinterpret_cast<const int64_t *>(src_ptr)));
            // Upload to GPU as an SSBO. Explicit src keeps the CPU copy alive
            // so downstream ops can read it via as_tensor<int64_t>() without a
            // GPU->CPU round trip (int64 is only consumed by buffer-backend
            // CPU-compute branches).
            t->as_storage_buffer(dev);
            t->copyToGPU(m_cmdpool_,
                         const_cast<int64_t *>(
                             reinterpret_cast<const int64_t *>(src_ptr)),
                         nullptr, batch_for(init.size));
            // data_ is the authoritative copy (explicit src above keeps it
            // alive); tell downstream copyToCPU to skip the GPU round trip.
            t->set_host_authoritative();
            tensor_map[init.name] = t;
            initializers_[init.name] = t;
        } else if (kind == ElemKind::kInt32) {
            auto t = std::make_shared<Tensor<int>>(init.dims);
            t->set_elem_kind(kind);
            t->set_ref_cnt_forever();
            t->set_read_only_leaf();
            t->fillToCPU(
                const_cast<int *>(reinterpret_cast<const int *>(src_ptr)));
            t->as_storage_buffer(dev);
            t->copyToGPU(
                m_cmdpool_,
                const_cast<int *>(reinterpret_cast<const int *>(src_ptr)),
                nullptr, batch_for(init.size));
            t->set_host_authoritative();
            tensor_map[init.name] = t;
            initializers_[init.name] = t;
        } else if (kind == ElemKind::kFloat32) {
            auto t = std::make_shared<Tensor<float>>(init.dims);
            t->set_elem_kind(kind);
            handle_floating_point_tensor(init, src_ptr, offset, t);
        } else if (kind == ElemKind::kFloat16) {
            auto t = std::make_shared<Tensor<uint16_t>>(init.dims);
            t->set_elem_kind(kind);
            handle_floating_point_tensor(init, src_ptr, offset, t);
        } else if (kind == ElemKind::kBFloat16) {
            // Raw little-endian bf16 bits on fp16's uint16_t container. The
            // elem_kind is the only thing that says "bf16": every reader keys
            // on it (MatMul/Gemm B, Gather's table) and LoadModel refuses any
            // other consumer (core/Bf16Gate.hpp). The image backend has no bf16
            // read at all, so a bf16 weight there must not become an image.
            if (!backend_buffer_) {
                throw std::runtime_error(
                    "vkop: initializer " + init.name +
                    " is bfloat16, which only the buffer backend reads "
                    "(no bf16 image kernel)");
            }
            auto t = std::make_shared<Tensor<uint16_t>>(init.dims);
            t->set_elem_kind(kind);
            if (bf16_scan_names.count(init.name) != 0) {
                Bf16RangeScan scan;
                handle_floating_point_tensor(init, src_ptr, offset, t, &scan);
                if (scan.overflow()) {
                    bf16_wide_names.insert(init.name);
                }
            } else {
                handle_floating_point_tensor(init, src_ptr, offset, t);
            }
        } else if (elem_kind_packed(kind)) {
            // int4 / nf4 / float4e2m1 weight-only payloads: two values per
            // byte, so the tensor's byte count is elem_bytes(kind, prod(dims))
            // — which check_initializer_payload() has just proven matches what
            // the file recorded — while dims stay the logical [K, N] (or [N,
            // K]) matrix the kernel indexes. The int8_t container holds raw
            // bytes; only the kernel's nibble unpack knows a value is half a
            // slot.
            size_t elements = 1;
            for (uint32_t d : init.dims) {
                elements *= d;
            }
            auto t = std::make_shared<Tensor<int8_t>>(init.dims);
            t->set_elem_kind(kind);
            t->set_payload_bytes(static_cast<int>(elem_bytes(kind, elements)));
            handle_floating_point_tensor(init, src_ptr, offset, t);
        } else {
            // kInt8 / kBool / fp8: a quantized weight, a mask and an fp8
            // payload all land on the same one-byte-per-value storage, and only
            // the recorded dtype tells them apart. (The fp8 kinds are decoded
            // to float inside the buffer MatMul kernel, never reinterpreted
            // here.)
            auto t = std::make_shared<Tensor<int8_t>>(init.dims);
            t->set_elem_kind(kind);
            handle_floating_point_tensor(init, src_ptr, offset, t);
        }
    }

    batch_flush();
    init_upload_scope.reset();
    // Load is over: drop the staging pool back to its initial size. It may
    // have grown to its 64 MB cap streaming big weights, and would otherwise
    // keep that pinned for the life of the process.
    m_cmdpool_->getStagingBufferPool()->trim();
    printf("Initializers: %zu loaded, %zu uploads batched\n",
           ordered_inits.size(), batched_uploads);

    std::unordered_map<std::string, const load::Node *> node_name_map;
    for (const auto &n : model.nodes) {
        node_name_map[n.name] = &n;
    }
    const auto &concurrent_levels = model.getConcurrentExecutionLevels();
    printf("Building execution plan with %zu concurrent levels\n",
           concurrent_levels.size());

    // Build-time chain-structure analysis (kernel-fusion planning). Populated
    // once at LoadModel; no per-round cost. Printed to stderr so stdout model
    // dumps stay clean.
    level_node_indices_.resize(concurrent_levels.size());
    size_t global_node_index = 0;
    size_t total_nodes = 0;
    for (const auto &level_nodes : concurrent_levels) {
        total_nodes += level_nodes.size();
    }
    node_dependency_indices_.resize(total_nodes);

    for (size_t level_idx = 0; level_idx < concurrent_levels.size();
         ++level_idx) {
        const auto &level_nodes = concurrent_levels[level_idx];
        // printf("Level %zu: %zu nodes\n", level_idx, level_nodes.size());
        level_node_indices_[level_idx].reserve(level_nodes.size());

        for (const auto &node_name : level_nodes) {
            auto node_it = node_name_map.find(node_name);
            if (node_it == node_name_map.end()) {
                printf("Warning: Node %s not found in model\n",
                       node_name.c_str());
                continue;
            }
            const auto &n = *(node_it->second);
            auto type = vkop::ops::convert_opstring_to_enum(n.op_type);
            if (type == vkop::ops::OpType::UNKNOWN) {
                // No implementation for this op_type. Skipping it (the old
                // behaviour) registered no output tensor for the node, so a
                // downstream consumer reads a null/short node_inputs vector and
                // a graph output keeps stale bytes — wrong output, no error.
                // Fail loudly: the converter validates its graph against this
                // same op set, so reaching here means a stale or hand-edited
                // file.
                throw std::runtime_error("vkop: unsupported op type '" +
                                         n.op_type + "' (node '" + n.name +
                                         "')");
            }

            std::vector<int> current_node_dependencies;
            for (const auto &depend_name : n.dependencies) {
                for (int prev_idx = node_ops_.size() - 1; prev_idx >= 0;
                     --prev_idx) {
                    if (node_ops_[prev_idx]->get_name() == depend_name) {
                        current_node_dependencies.push_back(prev_idx);
                        break;
                    }
                }
            }
            node_dependency_indices_[global_node_index] =
                std::move(current_node_dependencies);

            std::vector<std::shared_ptr<ITensor>> node_inputs;
            std::vector<std::shared_ptr<ITensor>> node_outputs;
            std::vector<std::vector<int>> node_input_shapes;
            std::vector<bool> node_input_vd;

            for (const auto &in_shape : n.inputs) {
                // Capture the recorded logical shape for execute-time
                // reshape_view (see node_input_shapes_ doc). int dims even
                // though ShapeRef carries unsigned — reshape_view handles both.
                std::vector<int> rec;
                rec.reserve(in_shape.dims.size());
                for (auto d : in_shape.dims) {
                    rec.push_back(static_cast<int>(d));
                }
                node_input_shapes.push_back(std::move(rec));
                node_input_vd.push_back(in_shape.value_dynamic);

                if (tensor_map.find(in_shape.name) != tensor_map.end()) {
                    auto t = tensor_map[in_shape.name];
                    if (t->ref_cnt() != std::numeric_limits<uint16_t>::max()) {
                        t->ref_dec();
                    }
                    node_inputs.push_back(tensor_map[in_shape.name]);
                } else if (in_shape.dims.empty()) {
                    node_inputs.push_back(nullptr);
                } else {
                    printf("we should not reach here %s\n",
                           in_shape.name.c_str());
                    assert(false);
                }
            }

            for (const auto &out_shape : n.outputs) {
                if (tensor_map.find(out_shape.name) != tensor_map.end()) {
                    // model output, seperate tensors
                    assert(tensor_map[out_shape.name]->is_on_GPU());
                    node_outputs.push_back(tensor_map[out_shape.name]);
                } else {
                    // Sanitize recorded dims for the initial Tensor allocation:
                    // a -1 dynamic sentinel in dims_ would make size_ negative
                    // (size_ *= d), breaking num_elements()/dispatch. Replace
                    // -1 with a placeholder 1 — the producing op resize()s to
                    // the concrete shape at execute time. 0 (genuinely empty)
                    // is kept (yields size_=0 -> 16-byte dummy buffer). The
                    // recorded shape (with -1) is still used below for the
                    // outshape_tensor_map cache key and for node_input_shapes_.
                    std::vector<int32_t> alloc_dims;
                    alloc_dims.reserve(out_shape.dims.size());
                    for (auto d : out_shape.dims) {
                        alloc_dims.push_back(d < 0 ? 1 : d);
                    }
                    // Infer the output tensor dtype. ShapeRef carries only
                    // name+dims, so we derive it from op semantics and the
                    // dtypes already present in tensor_map.
                    std::string dtype_marker = "_";
                    if (type == vkop::ops::OpType::SHAPE) {
                        dtype_marker = "_i64_";
                    } else if (type == vkop::ops::OpType::NONZERO) {
                        dtype_marker = "_i64_";
                    } else if (type == vkop::ops::OpType::CAST) {
                        int to = 0;
                        auto it = n.attributes.find("to");
                        if (it != n.attributes.end()) {
                            to = std::stoi(it->second);
                        }
                        // Only the three float widths have a kernel (the shader
                        // converts fp32/fp16/bf16 words; Cast::execute adds the
                        // int64->fp32 host path). Allocating anything else —
                        // notably ONNX's default int64 indices — as fp32
                        // would hand every consumer a tensor whose container
                        // disagrees with its declared dtype. That is the one
                        // thing a wrong `to` cannot be allowed to do quietly.
                        if (to == 10) { // fp16
                            dtype_marker = "_f16_";
                        } else if (to == 16) { // bf16 (cast.comp modes 3-6)
                            dtype_marker = "_bf16_";
                        } else if (to == 1) { // fp32
                            dtype_marker = "_f32_";
                        } else {
                            const char *name = onnx_type_name(to);
                            throw std::runtime_error(
                                "vkop: Cast to " +
                                (name != nullptr ? std::string(name)
                                                 : std::string("elem_type ")) +
                                (name != nullptr
                                     ? "(" + std::to_string(to) + ")"
                                     : std::to_string(to)) +
                                " in node '" + n.name +
                                "' is not supported (only FLOAT, FLOAT16 and "
                                "BFLOAT16 have a conversion kernel)");
                        }
                    } else if (type == vkop::ops::OpType::QUANTIZE_LINEAR) {
                        // fp16/fp32 -> int8/uint8/fp8 bytes: the output is an
                        // int8_t container regardless of which byte format.
                        // Marked _i8_ so the byte-tensor creation path below
                        // fires; elem_kind is then set from the recorded dtype
                        // so a reader can tell fp8 from a bool/int8/uint8
                        // payload (the _i8_ dispatch below reads
                        // out_shape.dtype).
                        dtype_marker = "_i8_";
                    } else if (type == vkop::ops::OpType::DEQUANTIZE_LINEAR) {
                        // int8/uint8/fp8 -> float: output dtype follows the
                        // graph's recorded output dtype (float16 for the fp16
                        // LLM, float32 for an fp32 model), not a hardcoded
                        // fp16.
                        const auto &odt = out_shape.dtype;
                        if (odt == "float32") {
                            dtype_marker = "_f32_";
                        } else {
                            dtype_marker = "_f16_";
                        }
                    } else if (type == vkop::ops::OpType::FUSED_ELEMWISE) {
                        // Fusion across Cast: the chain's terminal op may be a
                        // dtype-crossing Cast, so the output dtype is NOT
                        // necessarily node_inputs[0]'s dtype. The converter
                        // reuses the terminal's output tensor dict, whose
                        // recorded dtype (ShapeRef.dtype, e.g. "float16") is
                        // authoritative. Honor it so the output tensor and the
                        // fp16/fp32 shader build (selected below from
                        // node_outputs[0]->dtype()) both match the terminal.
                        const auto &odt = out_shape.dtype;
                        if (odt == "float16") {
                            dtype_marker = "_f16_";
                        } else if (odt == "float32") {
                            dtype_marker = "_f32_";
                        } else if (odt == "bfloat16") {
                            // The chain TERMINAL is bf16 while an operand
                            // earlier in the chain may be fp32 (fusing across
                            // a Cast is what this op is for). Without this arm
                            // the declaration fell through to _f32_ and every
                            // downstream consumer of the terminal went fp32 --
                            // measured as a whole attention block running fp32
                            // inside a bf16 graph, which then met a bf16 Add
                            // and produced garbage.
                            dtype_marker = "_bf16_";
                        } else if (!node_inputs.empty() &&
                                   node_inputs[0] != nullptr &&
                                   node_inputs[0]->dtype() ==
                                       typeid(uint16_t)) {
                            dtype_marker = node_inputs[0]->elem_kind() ==
                                                   core::ElemKind::kBFloat16
                                               ? "_bf16_"
                                               : "_f16_";
                        } else {
                            dtype_marker = "_f32_";
                        }
                    } else if (type == vkop::ops::OpType::SINCOS) {
                        // Dual-output SinCos: the build and both output
                        // containers follow the recorded output dtype (a
                        // table-mode node reads int64 positions, so the
                        // generic input-0 arm below would say _i64_).
                        const auto &odt = out_shape.dtype;
                        if (odt == "float16") {
                            dtype_marker = "_f16_";
                        } else if (odt == "float32") {
                            dtype_marker = "_f32_";
                        } else if (odt == "bfloat16") {
                            dtype_marker = "_bf16_";
                        } else if (!node_inputs.empty() &&
                                   node_inputs[0] != nullptr &&
                                   node_inputs[0]->dtype() ==
                                       typeid(uint16_t)) {
                            dtype_marker = node_inputs[0]->elem_kind() ==
                                                   core::ElemKind::kBFloat16
                                               ? "_bf16_"
                                               : "_f16_";
                        } else if (!node_inputs.empty() &&
                                   node_inputs[0] != nullptr &&
                                   node_inputs[0]->dtype() == typeid(float)) {
                            dtype_marker = "_f32_";
                        } else {
                            dtype_marker = precision_ == 1 ? "_f16_" : "_f32_";
                        }
                    } else if (type == vkop::ops::OpType::VISUAL_GRID_EMBED) {
                        // Dual-output host op: output 0 follows the recorded
                        // dtype (fp16/bf16/fp32), output 1 is always fp32.
                        const auto &odt = out_shape.dtype;
                        if (odt == "float16") {
                            dtype_marker = "_f16_";
                        } else if (odt == "float32") {
                            dtype_marker = "_f32_";
                        } else if (odt == "bfloat16") {
                            dtype_marker = "_bf16_";
                        } else {
                            dtype_marker = precision_ == 1 ? "_f16_" : "_f32_";
                        }
                    } else if (type == vkop::ops::OpType::TOPK) {
                        // TopK has two outputs with different dtypes: the
                        // values follow the data input, but the indices are
                        // int32 — topk.comp writes core::Tensor<int> and
                        // ops/Topk.hpp's execute() refuses anything else. The
                        // generic branches below would hand the indices output
                        // the data dtype (fp16/fp32) and the op would throw at
                        // execute time. The graph's recorded dtype is the only
                        // per-output channel (hf_builders/qwen2_moe.py declares
                        // the router TopK indices int32 for exactly this).
                        const std::string &rdt = out_shape.dtype;
                        if (rdt == "int32") {
                            dtype_marker = "_i32_";
                        } else if (rdt == "int64") {
                            dtype_marker = "_i64_";
                        } else if (rdt == "float32") {
                            dtype_marker = "_f32_";
                        } else {
                            dtype_marker = "_f16_";
                        }
                    } else if (type == vkop::ops::OpType::CONV1D ||
                               type == vkop::ops::OpType::LINEAR_ATTENTION) {
                        // Two outputs of different widths: the DATA output
                        // follows the data input, the STATE output is fp32 in
                        // every build (see ops/Conv1d.hpp / LinearAttention.hpp
                        // -- a half-precision recurrent state drifts). The
                        // generic branch below would give BOTH the data dtype,
                        // so the state output would be born fp16 and the op's
                        // as_tensor<float>(outputs[1]) would return null.
                        //
                        // The converter records the state type in the file
                        // (the same per-output channel TopK uses for its int32
                        // indices), which is the only place the two can be
                        // told apart.
                        dtype_marker = (out_shape.dtype == "float32")
                                           ? "_f32_"
                                           : "_f16_";
                    } else if (type == vkop::ops::OpType::GATHER &&
                               out_shape.dtype == "bfloat16") {
                        // A bf16 ACTIVATION gathered from an fp16/fp32 (or
                        // bf16) table: gather.comp -DBF16_OUT narrows the
                        // table to bf16, so the output follows the recorded
                        // dtype rather than the table's container.
                        dtype_marker = "_bf16_";
                    } else if (!node_inputs.empty() &&
                               node_inputs[0] != nullptr &&
                               node_inputs[0]->elem_kind() ==
                                   ElemKind::kBFloat16) {
                        // A bf16 table (Gather; the only op allowed a bf16
                        // input 0): the result is an ACTIVATION, so it takes
                        // the recorded output dtype rather than the table's
                        // uint16_t container, which would make it fp16 even
                        // in an fp32 graph. No recorded dtype: precision_.
                        const auto &odt = out_shape.dtype;
                        // bf16 ACTIVATION: the file declares the output
                        // bf16, so the tensor must carry that KIND and the
                        // op must resolve to its _bf16 module. Without this
                        // arm every such op got _f16_ while its bytes were
                        // bf16 (measured: Add in0 kind 14 beside in1 kind 2).
                        dtype_marker = odt == "float32"    ? "_f32_"
                                       : odt == "float16"  ? "_f16_"
                                       : odt == "bfloat16" ? "_bf16_"
                                       : precision_ == 1   ? "_f16_"
                                                           : "_f32_";
                    } else if (!node_inputs.empty() &&
                               node_inputs[0] != nullptr &&
                               node_inputs[0]->dtype() == typeid(int64_t)) {
                        // dtype follows the DATA input (int64 flows through
                        // Div/Gather/Concat/Equal/Where/Mul/Neg/Add/Slice/
                        // Reshape/Transpose/Expand)
                        dtype_marker = "_i64_";
                    } else if (type == vkop::ops::OpType::MATMUL &&
                               !node_inputs.empty() &&
                               node_inputs[0] != nullptr &&
                               node_inputs[0]->dtype() == typeid(int8_t)) {
                        // int8 x int8 DP4A: A is a byte tensor but the route
                        // still writes a float result (acc * a_scale *
                        // weight_scale). The input0-follows rule below would
                        // hand this node an int8 output and Matmul.hpp's
                        // require_float_elem would throw. The converter records
                        // the real output dtype; honor it.
                        dtype_marker = (out_shape.dtype == "float32")
                                           ? "_f32_"
                                           : "_f16_";
                    } else if (!node_inputs.empty() &&
                               node_inputs[0] != nullptr &&
                               node_inputs[0]->dtype() == typeid(int8_t)) {
                        // int8/bool flows through (the LLM's image_pad_mask ->
                        // Reshape -> NonZero chain). Without this the output
                        // falls back to fp16 and the int8 Reshape CPU path
                        // null-casts the output.
                        dtype_marker = "_i8_";
                    } else if (!node_inputs.empty() &&
                               node_inputs[0] != nullptr &&
                               node_inputs[0]->dtype() == typeid(uint16_t)) {
                        // fp16 data input -> fp16 output.
                        dtype_marker = "_f16_";
                    } else if (!node_inputs.empty() &&
                               node_inputs[0] != nullptr &&
                               node_inputs[0]->dtype() == typeid(float)) {
                        // fp32 data input -> fp32 output. This matters for the
                        // RMSNorm chain: the model wraps Pow/ReduceMean/Add/
                        // Sqrt/Div in Cast(to=1)...Cast(to=10) so the squaring
                        // runs in fp32 and |x|^2 for |x|~200 doesn't overflow
                        // fp16's 65504 max. If we force fp16 here (precision_),
                        // Pow(206,2) overflows to Inf and RMSNorm collapses.
                        dtype_marker = "_f32_";
                    } else {
                        dtype_marker = precision_ == 1 ? "_f16_" : "_f32_";
                    }

                    std::string key = "_";
                    for (const auto &dim : out_shape.dims) {
                        key += std::to_string(dim) + "_";
                    }
                    key += dtype_marker;
                    // NOTE: must bind by reference — `auto q = map[key]`
                    // copies the queue, so the pop below would silently
                    // resurrect the same front tensor every time and never
                    // drain the pool.
                    auto &q = outshape_tensor_map[key];
                    // Only pool tensors with a fully recorded static shape:
                    // nodes whose recorded output dims are empty (the
                    // converter omits them for some ops, e.g. Transpose) or
                    // contain -1 sentinels would collide under a degenerate
                    // key (e.g. "__f16_") and cross-alias unrelated outputs.
                    bool poolable = !out_shape.dims.empty();
                    for (int d : out_shape.dims) {
                        if (d < 0)
                            poolable = false;
                    }
                    if (poolable && !q.empty()) {
                        auto t = q.front();
                        q.pop();
                        t->set_ref_cnt(consumers[out_shape.name]);
                        tensor_map[out_shape.name] = t;
                        node_outputs.push_back(t);
                    } else {
                        if (dtype_marker == "_i64_") {
                            // int64 outputs are CPU-computed by the shape
                            // meta-chain ops (Shape/Gather/Slice/...); they
                            // upload to an SSBO themselves. Create off-GPU so
                            // is_on_GPU() doesn't lie about a non-existent
                            // buffer (which would make copyToCPU deref null).
                            auto t = std::make_shared<Tensor<int64_t>>(
                                alloc_dims, false);
                            t->set_ref_cnt(consumers[out_shape.name]);
                            tensor_map[out_shape.name] = t;
                            node_outputs.push_back(t);
                        } else if (dtype_marker == "_bf16_") {
                            // Same uint16_t container as _f16_; the KIND is
                            // what every consumer decodes by and what
                            // op_shader_fp16 reads to pick the _bf16 module.
                            auto t = std::make_shared<Tensor<uint16_t>>(
                                alloc_dims, true);
                            t->set_elem_kind(core::ElemKind::kBFloat16);
                            t->set_ref_cnt(consumers[out_shape.name]);
                            tensor_map[out_shape.name] = t;
                            node_outputs.push_back(t);
                        } else if (dtype_marker == "_f16_") {
                            auto t = std::make_shared<Tensor<uint16_t>>(
                                alloc_dims, true);
                            t->set_ref_cnt(consumers[out_shape.name]);
                            tensor_map[out_shape.name] = t;
                            node_outputs.push_back(t);
                        } else if (dtype_marker == "_i8_") {
                            // int8/bool output (image_pad_mask -> Reshape).
                            // The Reshape CPU path uploads to an SSBO itself;
                            // create off-GPU so copyToCPU doesn't deref null.
                            auto t = std::make_shared<Tensor<int8_t>>(
                                alloc_dims, false);
                            t->set_ref_cnt(consumers[out_shape.name]);
                            tensor_map[out_shape.name] = t;
                            node_outputs.push_back(t);
                        } else if (dtype_marker == "_i32_") {
                            // TopK's indices output: topk.comp writes it on
                            // GPU, so unlike the host-computed int64 chain it
                            // must be backed by a device buffer.
                            auto t = std::make_shared<Tensor<int32_t>>(
                                alloc_dims, true);
                            t->set_ref_cnt(consumers[out_shape.name]);
                            tensor_map[out_shape.name] = t;
                            node_outputs.push_back(t);
                        } else {
                            auto t = std::make_shared<Tensor<float>>(alloc_dims,
                                                                     true);
                            t->set_ref_cnt(consumers[out_shape.name]);
                            tensor_map[out_shape.name] = t;
                            node_outputs.push_back(t);
                        }
                    }
                    // A byte-tensor output is either a bool mask, an int8
                    // value, or an fp8 payload, and the marker above cannot
                    // tell them apart; the recorded dtype can. The float
                    // formats are left alone on purpose: precision_
                    // deliberately runs fp32-recorded chains in fp16, so for
                    // them the file's dtype is not authoritative about the
                    // bytes the runtime actually holds.
                    if (dtype_marker == "_i8_") {
                        const ElemKind recorded =
                            elem_kind_from_name(out_shape.dtype);
                        if (recorded == ElemKind::kFloat8E4M3FN ||
                            recorded == ElemKind::kFloat8E5M2) {
                            node_outputs.back()->set_elem_kind(recorded);
                        } else if (out_shape.dtype == "bool") {
                            node_outputs.back()->set_elem_kind(ElemKind::kBool);
                        } else if (out_shape.dtype == "uint8") {
                            node_outputs.back()->set_elem_kind(
                                ElemKind::kUint8);
                        } else if (elem_kind_packed(recorded)) {
                            // A packed 4-bit payload (an int4/nf4
                            // QuantizeLinear output feeding the KV cache). The
                            // container is int8_t; the kind records the nibble
                            // packing, and Tensor::resize() derives size_ from
                            // it (half the element count under logical dims).
                            // No set_payload_bytes needed — the kind alone is
                            // the contract.
                            auto ti =
                                core::as_tensor<int8_t>(node_outputs.back());
                            ti->set_elem_kind(recorded);
                            size_t elements = 1;
                            for (int d : alloc_dims)
                                elements *= static_cast<size_t>(d);
                            const size_t nb = elem_bytes(recorded, elements);
                            if (nb > 0)
                                ti->set_payload_bytes(static_cast<int>(nb));
                        } else {
                            node_outputs.back()->set_elem_kind(ElemKind::kInt8);
                        }
                    }
                }
            }
            // bf16 ACTIVATIONS reach only the kernels verified to decode them
            // (core/Bf16Gate.hpp). Asking the archive whether a _bf16 key
            // exists -- the gate this replaces -- admitted every dual shader,
            // most of whose _bf16 builds still decode fp16, and every op
            // without one (its bf16 key falls back to the plain fp32 module).
            // Checked here, after the outputs exist, because a bf16 OUTPUT
            // (Gather of a bf16 table declared bf16, a bf16 Cast) is just as
            // wrong as a bf16 input.
            core::check_bf16_activation(type, n.op_type, n.name, node_inputs,
                                        node_outputs, backend_buffer_);
            // An input name can be listed twice on one node (Pow(x,2), x-x),
            // and the ref count then drops to zero on the first decrement —
            // without this, the loop would push the same object into the pool
            // twice and hand one buffer to two unrelated outputs.
            std::unordered_set<const ITensor *> recycled_here;
            for (auto &t : node_inputs) {
                // Small integer tensors (shape metadata, <= one
                // vkCmdUpdateBuffer) are not pooled: a few bytes each, and an
                // object with a single producer may be uploaded through a
                // mapping instead of an in-order GPU update (set_host_mirror).
                const bool small_int =
                    t && (t->dtype() == typeid(int64_t) ||
                          t->dtype() == typeid(int)) &&
                    t->size() <= 65536;
                if (t && t->ref_cnt() == 0 && t->num_dims() > 0 &&
                    !small_int && recycled_here.insert(t.get()).second) {
                    // recycle to outshape_tensor_map (rank-0/empty-dims
                    // tensors are never pooled — see the pop-side gate).
                    std::string key = "_";
                    for (const auto &dim : t->getShape()) {
                        key += std::to_string(dim) + "_";
                    }
                    key += "_";
                    if (t->dtype() == typeid(int64_t)) {
                        key += "i64_";
                    } else if (t->dtype() == typeid(uint16_t)) {
                        // bf16 and fp16 share the container but not the
                        // pool: a recycled tensor keeps its elem_kind, so a
                        // bf16 buffer handed to an _f16_ output would be read
                        // as bf16 by its consumers (and vice versa).
                        key += t->elem_kind() == ElemKind::kBFloat16
                                   ? "bf16_"
                                   : "f16_";
                    } else if (t->dtype() == typeid(float)) {
                        key += "f32_";
                    } else if (t->dtype() == typeid(int)) {
                        key += "i32_";
                    } else if (t->dtype() == typeid(int8_t)) {
                        key += "i8_";
                    } else {
                        key += "other_";
                    }
                    // NOTE: must bind by reference — pushing into a copy is
                    // silently discarded and the pool stays empty forever
                    // (every node output then allocates its own GPU buffer).
                    auto &q = outshape_tensor_map[key];
                    q.push(t);
                }
            }
            if (type == vkop::ops::OpType::SOFTMAX) {
                // (Legacy 2-D SSBO auto-path removed — softmax now uses the
                // buffer backend via backend_buffer_, set elsewhere.)
            }
            // For elementwise / unary / reduce / activation ops the fp16 flag
            // must track the DATA input's actual dtype, not the global
            // precision_; op_shader_fp16 is the single table for that decision
            // (and what its unit test pins).
            const ITensor *data_in =
                node_inputs.empty() ? nullptr : node_inputs[0].get();
            const ITensor *data_out =
                node_outputs.empty() ? nullptr : node_outputs[0].get();
            int op_fp16 = op_shader_fp16(type, data_in, data_out, precision_);
            auto op = ops::create_from_type(type, op_fp16,
                                            dev->is_support_nv_tensor_core(),
                                            backend_buffer_);
            if (!op) {
                // Returning here used to leave a plan truncated at this node
                // that Run() then executed without complaint: every later
                // node silently never ran and the outputs kept their
                // load-time placeholders (seen with an op type this build's
                // factory did not know). Refuse to build a partial graph.
                throw std::runtime_error(
                    "vkop: no operator for node " + n.name + " (op_type " +
                    n.op_type + "); this build's OperatorFactory does not "
                    "know it");
            }

            op->set_name(n.name);
            // Give the op a handle on the archive so it can look up its own
            // primary shader and any secondary pipelines (Matmul's coop/pack,
            // Conv2d's pack) by key.
            op->set_shader_archive(shader_archive_.get());
            // Hand the op its primary SPIR-V before the pipeline is built. A
            // miss (an op whose name isn't in the key table, or a key the
            // converter's subset skipped) leaves the op to resolve its own
            // built-in key, and Operator then fails with the op and the key
            // named.
            if (shader_archive_) {
                const vkop::core::KernelPlan *plan = nullptr;
                auto key = kernel_key_for_node(n, type, op_fp16, &plan);
                if (!key.empty()) {
                    key = shared_budget_variant_key(
                        *shader_archive_, dev->sharedMemoryBudget(), key);
                    key = subgroup_variant_key(*shader_archive_, *dev, key);
                    auto [spv, len] = shader_archive_->lookup(key);
                    if (spv) {
                        op->override_spv(spv, len);
                        if (std::getenv("VKOP_SHADER_DEBUG")) {
                            std::fprintf(stderr,
                                         "[shaders] hit key=%s len=%u op=%s "
                                         "(from %s)\n",
                                         key.c_str(), len, n.name.c_str(),
                                         plan ? "kernel plan"
                                              : "built-in table");
                        }
                    } else if (plan != nullptr) {
                        // The model's own embedded subset lacks a key its own
                        // plan lists. That is a converter bug (the two are
                        // built from the same rows), and with no built-in
                        // SPIR-V to fall back on it is fatal a moment later, so
                        // say so here while the cause is still obvious rather
                        // than only in debug mode.
                        std::fprintf(
                            stderr,
                            "[shaders] %s: the model's embedded "
                            "archive has no key=%s although its kernel "
                            "plan requires it (op=%s). Reconvert it "
                            "with onnx2vkop; the run will fail with a "
                            "missing-shader error.\n",
                            model_path_.c_str(), key.c_str(), n.name.c_str());
                    } else if (std::getenv("VKOP_SHADER_DEBUG")) {
                        std::fprintf(stderr,
                                     "[shaders] miss key=%s op=%s, leaving the "
                                     "op to resolve its own key\n",
                                     key.c_str(), n.name.c_str());
                    }
                } else if (std::getenv("VKOP_SHADER_DEBUG")) {
                    std::fprintf(
                        stderr, "[shaders] no key for op_type=%s op=%s\n",
                        vkop::ops::convert_optype_to_string(type).c_str(),
                        n.name.c_str());
                }
            }
            pipeline_prof_set_context(n.name.c_str());
            op->set_runtime_device(dev, m_cmdpool_, pipeline_cache_);
            // A bf16 B the upload scan found past fp16's range, on a node the
            // converter did not flag (see bf16_scan_names above).
            const bool add_bf16_wide =
                type == ops::OpType::MATMUL && n.inputs.size() >= 2 &&
                bf16_wide_names.count(n.inputs[1].name) != 0;
            if (add_bf16_wide) {
                auto attrs = n.attributes;
                attrs["bf16_wide"] = "1";
                LOG_INFO("bf16 weight %s holds |w| > 65504; MatMul %s keeps "
                         "off the half-staging tile routes",
                         n.inputs[1].name.c_str(), n.name.c_str());
                op->setAttribute(attrs);
            } else {
                op->setAttribute(n.attributes);
            }

            level_node_indices_[level_idx].push_back(global_node_index++);
            node_ops_.push_back(std::move(op));
            node_input_tensors_.push_back(std::move(node_inputs));
            node_output_tensors_.push_back(std::move(node_outputs));
            node_input_shapes_.push_back(std::move(node_input_shapes));
            node_input_value_dynamic_.push_back(std::move(node_input_vd));

            // Phase 4-r2: parse the converter's host-evaluated target-shape
            // attribute (model/pypi/onnx2vkop/host_shape.py). Terms:
            //   c<val>            constant dim
            //   i<dim_idx>:<name> live dim of tensor <name>
            // REF tensors are guaranteed (Python-side reachability check) to
            // be graph inputs, initializers, or producers of this node's
            // data inputs — i.e. already in tensor_map by the time this
            // level loads. Evaluation is deferred to Run() (see
            // eval_host_target_shape) because a REF tensor's dims are only
            // final once its producer has executed.
            std::vector<HostShapeTerm> host_terms;
            // Ops whose runtime implementation consumes set_host_target_shape.
            // Reshape was the original (and only) consumer; Expand joined when
            // its own target chain turned out to be dimension-only too, which
            // is what removes the last mid-round readback from the decode
            // graph (see the converter's host_shape pass).
            if (type == vkop::ops::OpType::RESHAPE ||
                type == vkop::ops::OpType::EXPAND) {
                auto hs = n.attributes.find("vkop_host_shape");
                if (hs != n.attributes.end() && !hs->second.empty()) {
                    size_t pos = 0;
                    while (pos < hs->second.size()) {
                        size_t comma = hs->second.find(',', pos);
                        if (comma == std::string::npos) {
                            comma = hs->second.size();
                        }
                        std::string tok = hs->second.substr(pos, comma - pos);
                        pos = comma + 1;
                        if (tok.empty()) {
                            continue;
                        }
                        if (tok[0] == 'c') {
                            HostShapeTerm t;
                            t.is_const = true;
                            t.cval = std::stoi(tok.substr(1));
                            host_terms.push_back(std::move(t));
                        } else if (tok[0] == 'i') {
                            size_t colon = tok.find(':');
                            if (colon == std::string::npos) {
                                throw std::runtime_error(
                                    "bad vkop_host_shape term: " + tok);
                            }
                            HostShapeTerm t;
                            t.dim_idx = std::stoi(tok.substr(1, colon - 1));
                            auto src = tensor_map.find(tok.substr(colon + 1));
                            if (src == tensor_map.end()) {
                                throw std::runtime_error(
                                    "vkop_host_shape REF tensor not found: " +
                                    tok);
                            }
                            t.src = src->second;
                            host_terms.push_back(std::move(t));
                        } else {
                            throw std::runtime_error(
                                "bad vkop_host_shape term: " + tok);
                        }
                    }
                }
            }
            node_host_shapes_.push_back(std::move(host_terms));
        }
    }
    // Graph-output dtype fixup. outputs_/real_outputs_ are allocated up front
    // from precision_, before any node exists — but an op that runs in the
    // fp32 domain (e.g. a Max/Min tail after an fp32 Conv) writes one float
    // per element. Handing it a half-typed output tensor binds a 2-byte/elem
    // buffer and silently drops every other value, so reallocate the output
    // to its producer's dtype. Cast/FusedElemwise are exempt: their output
    // dtype is deliberately the other side of a Cast.
    for (auto &entry : real_outputs_) {
        const std::string &name = entry.first;
        auto out_t = entry.second;
        if (!out_t || (out_t->dtype() != typeid(uint16_t) &&
                       out_t->dtype() != typeid(float))) {
            continue;
        }
        for (size_t i = 0; i < node_output_tensors_.size(); ++i) {
            const auto type = node_ops_[i]->get_type();
            if (type == vkop::ops::OpType::CAST ||
                type == vkop::ops::OpType::FUSED_ELEMWISE ||
                type == vkop::ops::OpType::QUANTIZE_LINEAR ||
                type == vkop::ops::OpType::DEQUANTIZE_LINEAR ||
                type == vkop::ops::OpType::VISUAL_GRID_EMBED) {
                continue;
            }
            // The qwen3_5 ops take TWO widths on purpose: their data output
            // follows the data input while the state output is fp32 in every
            // build (the recurrence accumulates in fp32; a half state drifts).
            // This fixup exists for ops with ONE float output whose width the
            // graph cannot state, and applying it here rewrote the fp32 state
            // to fp16 -- which is why the op then threw "state_out is not an
            // fp32 tensor" even though the .vkopbin declared float32.
            // The file's own declaration is authoritative for these.
            if (type == vkop::ops::OpType::CONV1D ||
                type == vkop::ops::OpType::LINEAR_ATTENTION) {
                continue;
            }
            if (i >= node_input_tensors_.size() ||
                node_input_tensors_[i].empty() ||
                node_input_tensors_[i][0] == nullptr) {
                continue;
            }
            const auto &idt = node_input_tensors_[i][0]->dtype();
            if (idt != typeid(uint16_t) && idt != typeid(float)) {
                continue;
            }
            size_t k = 0;
            for (; k < node_output_tensors_[i].size(); ++k) {
                if (node_output_tensors_[i][k].get() == out_t.get()) {
                    break;
                }
            }
            if (k == node_output_tensors_[i].size()) {
                continue;
            }
            bool want_fp16 = idt == typeid(uint16_t);
            if (want_fp16 == (out_t->dtype() == typeid(uint16_t))) {
                break;
            }
            auto dims = out_t->getShape();
            std::shared_ptr<ITensor> nt;
            if (want_fp16) {
                nt = std::make_shared<Tensor<uint16_t>>(dims, true);
            } else {
                nt = std::make_shared<Tensor<float>>(dims, true);
            }
            nt->set_ref_cnt_forever();
            nt->set_read_only_leaf();
            node_output_tensors_[i][k] = nt;
            tensor_map[name] = nt;
            outputs_[name] = nt;
            real_outputs_[name] = nt;
            break;
        }
    }
    printf("Execution plan built with %zu operations\n", node_ops_.size());
    // Integer node outputs written by exactly one node may take
    // copyToGPUDeferred's mapped path (see ITensor::set_host_mirror). The
    // count is over tensor OBJECTS: the shape pool hands one object to
    // several producers, and those must keep the in-order GPU update.
    {
        std::unordered_map<const ITensor *, int> writers;
        for (const auto &outs : node_output_tensors_) {
            std::unordered_set<const ITensor *> seen;
            for (const auto &t : outs) {
                if (t && seen.insert(t.get()).second) ++writers[t.get()];
            }
        }
        for (const auto &outs : node_output_tensors_) {
            for (const auto &t : outs) {
                if (t && writers[t.get()] == 1 &&
                    (t->dtype() == typeid(int64_t) || t->dtype() == typeid(int))) {
                    t->set_host_mirror();
                }
            }
        }
    }
    // Persist a name->tensor view of every named tensor for post-Run
    // inspection (driver dumps intermediates to diagnose NaN propagation).
    tensor_map_ = tensor_map;

    // Weight-residency hit-rate profiling (VKOP_WEIGHT_PROF=1). Observation
    // only — no behaviour change, no extra GPU work. Snapshot the resident
    // initializer table, then install a bind hook on every MatMul so the
    // weight operand is resolved back to its initializer by pointer identity
    // each time it is bound. Every MatMul's B (or, for a transposed weight,
    // still B) is the weight; A is an activation and can never match an
    // initializer, so the comparison is safe and miss-biased (a weight that
    // went through a wrapper object simply isn't counted).
    weight_prof_ = std::getenv("VKOP_WEIGHT_PROF") != nullptr;
    if (weight_prof_) {
        weight_prof_resident_.clear();
        weight_prof_consumers_ = consumers;
        weight_prof_bytes_.clear();
        for (const auto &kv : initializers_) {
            const auto &t = kv.second;
            if (!t || !t->gpu_resource()) {
                continue;
            }
            weight_prof_resident_.push_back(
                {kv.first, static_cast<size_t>(t->size())});
            weight_prof_bytes_[kv.first] = static_cast<size_t>(t->size());
        }
        std::sort(
            weight_prof_resident_.begin(), weight_prof_resident_.end(),
            [](const auto &a, const auto &b) { return a.second > b.second; });
        if (weight_prof_resident_.empty()) {
            // GetTensor already merged the initializer and tensor-map paths, so
            // an empty resident table here means profiling cannot attribute
            // anything; say so rather than print a misleading all-NEVER table.
            fprintf(stderr, "[weightprof] no resident initializers found; "
                            "profiling disabled\n");
            weight_prof_ = false;
        }
    }
    if (weight_prof_) {
        // Map every initializer's GPU buffer to its name once, so the hook (an
        // op binding the weight operand) can resolve a bound buffer back to the
        // initializer that owns it.
        //
        // The key is the underlying VkBuffer HANDLE, not the VulkanResource
        // pointer: bind_ssbo() goes through Tensor::as_storage_buffer(), which
        // hands back the tensor's own vkobj_ — but a tensor whose buffer the
        // shape pool recycled for another node can be holding a buffer object
        // created later than load time, while the handle stays the same. A
        // VulkanResource* key silently misses those (that is exactly what made
        // an early run report 100% NEVER). A resource may legitimately back two
        // initializers (alias_storage_buffer shares one VkBuffer), and then
        // either name counts — the bytes are read regardless, which is the
        // question being asked.
        auto name_by_buffer =
            std::make_shared<std::unordered_map<VkBuffer, std::string>>();
        auto name_by_resource = std::make_shared<
            std::unordered_map<const VulkanResource *, std::string>>();
        for (const auto &kv : initializers_) {
            const auto &t = kv.second;
            if (!t) {
                continue;
            }
            auto *r = t->gpu_resource();
            if (!r) {
                continue;
            }
            name_by_resource->emplace(r, kv.first);
            if (r->getResourceType() == ResourceType::VK_BUFFER) {
                auto *b = static_cast<const VulkanBuffer *>(r);
                if (b->getBuffer() != VK_NULL_HANDLE) {
                    name_by_buffer->emplace(b->getBuffer(), kv.first);
                }
            }
        }
        for (size_t i = 0; i < node_ops_.size(); ++i) {
            auto *op = node_ops_[i].get();
            if (!op || op->get_type() != vkop::ops::OpType::MATMUL) {
                continue;
            }
            // MatMul binds, in order: output[0], A[1] (the activation), B[2]
            // (the weight), then the scratch/dummy/dequant-scaling operands
            // appended below. The hook fires once positions 0..2 are bound and
            // before anything else is, so objs_ is exactly [output, A, B] and
            // index 2 is unambiguously the weight. A null or absent entry
            // contributes nothing.
            auto *self = this;
            op->set_bind_prof_hook(
                [self, name_by_buffer, name_by_resource](
                    const std::vector<std::shared_ptr<VulkanResource>> &objs) {
                    if (objs.size() <= 2 || !objs[2]) {
                        return;
                    }
                    const auto *r = objs[2].get();
                    // Prefer the buffer handle (stable across object churn);
                    // fall back to resource identity for a non-buffer resource.
                    std::string name;
                    if (r->getResourceType() == ResourceType::VK_BUFFER) {
                        auto *b = static_cast<const VulkanBuffer *>(r);
                        if (b->getBuffer() != VK_NULL_HANDLE) {
                            auto it = name_by_buffer->find(b->getBuffer());
                            if (it != name_by_buffer->end()) {
                                name = it->second;
                            }
                        }
                    }
                    if (name.empty()) {
                        auto it = name_by_resource->find(r);
                        if (it != name_by_resource->end()) {
                            name = it->second;
                        }
                    }
                    if (name.empty()) {
                        return;
                    }
                    ++self->weight_prof_round_hits_[name];
                    // Byte accounting for the paging-bandwidth estimate: sum
                    // every binding, so a weight read by N consumers costs N
                    // reads. That is what a host-residency policy would have
                    // to move over the bus each round.
                    auto b = self->weight_prof_bytes_.find(name);
                    if (b != self->weight_prof_bytes_.end()) {
                        self->weight_prof_round_read_bytes_ += b->second;
                    }
                });
        }
    }

    SavePipelineCache();

    if (pprof) {
        const double load_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - load_t0)
                                   .count();
        std::fprintf(
            stderr,
            "[pcreate] model=%s cache=%s initial=%zuB LoadModel=%.1fms\n",
            model_path_.c_str(),
            pipeline_cache_enabled_
                ? (g_pcache_file_present ? "hot" : "cold(no .pcache)")
                : "off (VK_PIPELINE_CACHE not set)",
            g_pcache_initial_bytes, load_ms);
        pipeline_prof_report("load", load_ms);
    }
    ds_prof_report("load", std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - load_t0)
                               .count());
}

std::shared_ptr<ITensor> Runtime::GetInput(const std::string &name) const {
    if (name.empty() && inputs_.size() > 1) {
        throw std::runtime_error(
            "Input name is empty but there are multiple inputs");
    }
    if (name.empty() && inputs_.size() == 1) {
        return inputs_.begin()->second;
    }
    auto it = inputs_.find(name);
    if (it == inputs_.end()) {
        return nullptr;
    }
    return it->second;
}

std::vector<std::string> Runtime::ListInputNames() const {
    // Sorted for determinism across runs; the underlying map does not
    // preserve LoadModel's insertion order (which is the vkopbin's
    // declared order, but that would require an extra vector to track
    // without a payoff for the benchmark caller).
    std::vector<std::string> out;
    out.reserve(inputs_.size());
    for (const auto &kv : inputs_) {
        out.push_back(kv.first);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> Runtime::ListOutputNames() const {
    std::vector<std::string> out;
    out.reserve(outputs_.size());
    for (const auto &kv : outputs_) {
        out.push_back(kv.first);
    }
    std::sort(out.begin(), out.end());
    return out;
}

void Runtime::ResizeInput(const std::string &name,
                          const std::vector<uint32_t> &dims) {
    auto it = inputs_.find(name);
    if (it == inputs_.end()) {
        throw std::runtime_error("ResizeInput: unknown input " + name);
    }
    auto dev = m_cmdpool_->getVulkanDevice();
    auto &t = it->second;
    if (t->dtype() == typeid(int64_t)) {
        as_tensor<int64_t>(t)->resize(dims);
        as_tensor<int64_t>(t)->recreate_storage_buffer(dev);
    } else if (t->dtype() == typeid(int)) {
        as_tensor<int>(t)->resize(dims);
        as_tensor<int>(t)->recreate_storage_buffer(dev);
    } else if (t->dtype() == typeid(int8_t)) {
        as_tensor<int8_t>(t)->resize(dims);
        as_tensor<int8_t>(t)->recreate_storage_buffer(dev);
    } else if (t->dtype() == typeid(float)) {
        as_tensor<float>(t)->resize(dims);
        as_tensor<float>(t)->recreate_storage_buffer(dev);
    } else {
        as_tensor<uint16_t>(t)->resize(dims);
        as_tensor<uint16_t>(t)->recreate_storage_buffer(dev);
    }
}

std::shared_ptr<ITensor> Runtime::GetOutput(const std::string &name) const {
    // An empty name means "the single graph output", so the ambiguity lives in
    // outputs_ (the old guard read inputs_, which threw for multi-input models
    // and returned a silent nullptr for a model with zero or several outputs).
    // A named miss stays nullptr: callers probe for optional outputs with it
    // (image_gen counts KV layers until a name stops resolving).
    if (name.empty()) {
        if (outputs_.size() != 1) {
            std::string names;
            for (const auto &entry : outputs_) {
                names += (names.empty() ? "" : ", ") + entry.first;
            }
            throw std::runtime_error(
                "vkop: asked for the unnamed output but the model has " +
                std::to_string(outputs_.size()) + " outputs" +
                (names.empty() ? "" : ": " + names));
        }
        return outputs_.begin()->second;
    }
    auto it = outputs_.find(name);
    if (it == outputs_.end()) {
        // RegisterPostProcess publishes its outputs ("post_<Op><i>") in
        // real_outputs_ only. Without this fallback a caller probing for them
        // always missed: llm_chat's GPU argmax silently fell back to reading
        // the whole logits row back and scanning it on the CPU every token,
        // while the TopK post-op still ran on the GPU for nothing.
        auto rit = real_outputs_.find(name);
        if (rit == real_outputs_.end()) {
            return nullptr;
        }
        return rit->second;
    }
    return it->second;
}

std::shared_ptr<ITensor>
Runtime::GetInitializer(const std::string &name) const {
    auto it = initializers_.find(name);
    if (it == initializers_.end()) {
        return nullptr;
    }
    return it->second;
}

std::shared_ptr<ITensor> Runtime::GetTensor(const std::string &name) const {
    auto it = tensor_map_.find(name);
    if (it != tensor_map_.end()) {
        return it->second;
    }
    auto ini = initializers_.find(name);
    if (ini != initializers_.end()) {
        return ini->second;
    }
    auto inp = inputs_.find(name);
    if (inp != inputs_.end()) {
        return inp->second;
    }
    return nullptr;
}

std::vector<std::pair<std::string, std::shared_ptr<ITensor>>>
Runtime::ListTensors() const {
    std::vector<std::pair<std::string, std::shared_ptr<ITensor>>> out;
    out.reserve(tensor_map_.size());
    for (const auto &kv : tensor_map_) {
        out.push_back({kv.first, kv.second});
    }
    return out;
}

std::vector<Runtime::NodeOutInfo>
Runtime::node_outputs_checksum(int node_idx) const {
    std::vector<NodeOutInfo> out;
    if (node_idx < 0 ||
        node_idx >= static_cast<int>(node_output_tensors_.size())) {
        return out;
    }
    (void)node_ops_;
    auto op_name =
        (node_idx < static_cast<int>(node_ops_.size()) && node_ops_[node_idx])
            ? node_ops_[node_idx]->get_name()
            : std::string("?");
    for (const auto &t : node_output_tensors_[node_idx]) {
        if (!t) {
            out.push_back({op_name, "null", 0, 0});
            continue;
        }
        NodeOutInfo info;
        info.bytes = 0;
        info.cksum = 1469598103934665603ull;
        const auto &dt = t->dtype();
        if (dt == typeid(uint16_t)) {
            auto g = std::dynamic_pointer_cast<Tensor<uint16_t>>(t);
            info.dtype = "fp16";
            if (g) {
                g->copyToCPU(m_cmdpool_);
                info.bytes = g->data().size() * sizeof(uint16_t);
                for (auto x : g->data())
                    info.cksum = (info.cksum ^ x) * 1099511628211ull;
            }
        } else if (dt == typeid(float)) {
            auto g = std::dynamic_pointer_cast<Tensor<float>>(t);
            info.dtype = "fp32";
            if (g) {
                g->copyToCPU(m_cmdpool_);
                info.bytes = g->data().size() * sizeof(float);
                union {
                    float f;
                    uint32_t u;
                } cvt;
                for (auto x : g->data()) {
                    cvt.f = x;
                    info.cksum = (info.cksum ^ cvt.u) * 1099511628211ull;
                }
            }
        } else if (dt == typeid(int64_t)) {
            auto g = std::dynamic_pointer_cast<Tensor<int64_t>>(t);
            info.dtype = "i64";
            if (g) {
                g->copyToCPU(m_cmdpool_);
                info.bytes = g->data().size() * sizeof(int64_t);
                for (auto x : g->data())
                    info.cksum =
                        (info.cksum ^ static_cast<uint64_t>(x)) *
                        1099511628211ull;
            }
        } else {
            info.dtype = "?";
        }
        info.op = op_name;
        out.push_back(std::move(info));
    }
    return out;
}

size_t Runtime::live_level_prefix(const std::vector<std::vector<size_t>> &levels,
                                  const std::vector<bool> &live,
                                  const std::vector<bool> &side_effect) {
    auto level_needed = [&](size_t li) {
        for (size_t ni : levels[li]) {
            if (ni >= live.size()) return true;      // unknown: keep it
            if (live[ni]) return true;
            if (ni < side_effect.size() && side_effect[ni]) return true;
        }
        return false;
    };
    // The count of levels to execute = one past the LAST level that must run.
    // A level before that one is executed even if it is itself dead: the
    // scheduler numbers replayable segments by level ordinal, so the answer has
    // to be a prefix and a hole has to be filled by running the dead level.
    size_t keep = 0;
    for (size_t li = 0; li < levels.size(); ++li) {
        if (level_needed(li)) keep = li + 1;
    }
    return keep;
}

// Resolve set_unused_outputs() into live_levels_.
//
// The question Run() asks is "which nodes must execute this round", and the
// graph already answers it: a node must run if it feeds, transitively, any
// output the caller will read. Everything else is dead bytes.
//
// Three things keep this from being a naive DCE:
//
//   1. Node identity is not a DAG in this table -- node_dependency_indices_ is
//      the converter's list, while execution order is level_node_indices_. The
//      analysis therefore walks the DEPENDENCY edges and then intersects with
//      the level order.
//
//   2. The result must be a PREFIX of the level table, not an arbitrary subset.
//      The scheduler splits levels into replayable segments by ordinal; a hole
//      in the middle would shift every later ordinal and the cached recordings
//      would describe the wrong levels (the corruption note in Run() records
//      exactly that failure). So the answer is the longest prefix of levels
//      whose nodes are all live. For the shape this exists to serve -- an LM
//      head and the TopK on it, both at the tail -- that is the whole win.
//
//   3. An op that does host work or whose recording changes per round has a
//      side effect beyond its output bytes, so it is never skipped. This is the
//      same predicate segment replay uses, and it is what keeps in-place KV
//      writes and host-readback shape chains running.
static bool st2_env_is_2() {
    const char *e = std::getenv("VKOP_ACTIVATION_REUSE_STATS");
    return e && e[0] == '2';
}

void Runtime::apply_alap_levels() {
    alap_applied_ = true;
    if (const char *e = std::getenv("VKOP_REUSE_ALAP")) {
        if (e[0] == '0') return;
    }
    const size_t n = node_ops_.size();
    const size_t nl = level_node_indices_.size();
    if (n == 0 || nl < 2) return;
    std::vector<int> level(n, -1);
    for (size_t li = 0; li < nl; ++li)
        for (size_t ni : level_node_indices_[li])
            if (ni < n) level[ni] = static_cast<int>(li);
    // consumers: declared dependency edges plus tensor edges
    std::unordered_map<const ITensor *, int> producer;
    for (size_t i = 0; i < n; ++i)
        for (const auto &t : node_output_tensors_[i])
            if (t) producer[t.get()] = static_cast<int>(i);
    std::vector<std::vector<int>> consumers(n);
    for (size_t i = 0; i < n; ++i) {
        if (i < node_dependency_indices_.size())
            for (int d : node_dependency_indices_[i])
                if (d >= 0 && static_cast<size_t>(d) < n)
                    consumers[d].push_back(static_cast<int>(i));
        for (const auto &t : node_input_tensors_[i]) {
            if (!t) continue;
            auto it = producer.find(t.get());
            if (it != producer.end() && it->second != static_cast<int>(i))
                consumers[it->second].push_back(static_cast<int>(i));
        }
    }
    std::vector<int> alap(level);
    size_t moved = 0;
    for (size_t li = nl; li-- > 0;) {
        for (size_t ni : level_node_indices_[li]) {
            if (ni >= n) continue;
            int lim = -1;
            for (int c : consumers[ni]) {
                const int cl = alap[c] - 1;
                lim = lim < 0 ? cl : std::min(lim, cl);
            }
            // a sink keeps its level; a node never moves earlier
            if (lim > level[ni]) {
                alap[ni] = lim;
                ++moved;
            }
        }
    }
    if (moved == 0) return;
    std::vector<std::vector<size_t>> out(nl);
    for (size_t li = 0; li < nl; ++li)
        for (size_t ni : level_node_indices_[li])
            out[ni < n ? static_cast<size_t>(alap[ni]) : li].push_back(ni);
    // a level emptied by the move is dropped (the scheduler walks levels in
    // order; an empty one would only add a barrier)
    std::vector<std::vector<size_t>> packed;
    for (auto &l : out)
        if (!l.empty()) packed.push_back(std::move(l));
    level_node_indices_ = std::move(packed);
    run_static_tables_valid_ = false;
    std::fprintf(stderr, "[activation-reuse] ALAP moved %zu of %zu nodes, "
                         "%zu -> %zu levels\n",
                 moved, n, nl, level_node_indices_.size());
}

// Build the per-graph static tables Run() reads every round but whose inputs
// only change when the graph itself changes (LoadModel, RegisterPostProcess,
// apply_alap_levels). Keeping them off the per-round path matters for LLM
// decode, where Run() is called once per token.
void Runtime::ensure_run_static_tables() {
    if (run_static_tables_valid_) return;
    run_static_tables_valid_ = true;

    // Per node / input: recorded logical view application mode.
    std::unordered_set<const ITensor *> init_ptrs;
    init_ptrs.reserve(initializers_.size());
    for (const auto &kv : initializers_) {
        if (kv.second) init_ptrs.insert(kv.second.get());
    }
    node_input_view_mode_.assign(node_input_shapes_.size(), {});
    for (size_t ni = 0; ni < node_input_shapes_.size(); ++ni) {
        const auto &shapes = node_input_shapes_[ni];
        auto &modes = node_input_view_mode_[ni];
        modes.assign(shapes.size(), 0);
        const bool have_ins = ni < node_input_tensors_.size();
        for (size_t k = 0; k < shapes.size(); ++k) {
            if (!have_ins || k >= node_input_tensors_[ni].size() ||
                !node_input_tensors_[ni][k]) {
                continue;
            }
            if (shapes[k].empty()) {
                // Empty recorded shape = scalar; only an initializer is
                // reshaped to rank 0 (a node output [] means unknown).
                if (init_ptrs.count(node_input_tensors_[ni][k].get()))
                    modes[k] = 2;
                continue;
            }
            if (std::find(shapes[k].begin(), shapes[k].end(), -1) ==
                shapes[k].end())
                modes[k] = 1;
        }
    }

    // Activation pool: tensor -> stable id (node index * 16 + output index),
    // excluding graph inputs/outputs.
    {
        std::unordered_set<const ITensor *> io;
        for (const auto &e : inputs_) io.insert(e.second.get());
        for (const auto &e : outputs_) io.insert(e.second.get());
        for (const auto &e : real_outputs_) io.insert(e.second.get());
        act_pool_ids_.clear();
        for (size_t ni = 0; ni < node_output_tensors_.size(); ++ni) {
            for (size_t k = 0; k < node_output_tensors_[ni].size(); ++k) {
                const ITensor *t = node_output_tensors_[ni][k].get();
                if (t && !io.count(t))
                    act_pool_ids_.emplace(t, static_cast<int>(ni * 16 + k));
            }
        }
    }

    // Activation reuse retirement schedule: a tensor produced by exactly one
    // node and last read at level L is offered for retirement at level L.
    {
        struct Lifetime {
            std::shared_ptr<ITensor> tensor;
            size_t last_level = 0;
            size_t producers = 0;
        };
        std::unordered_set<const ITensor *> pinned;
        for (const auto &entry : inputs_) pinned.insert(entry.second.get());
        for (const auto &entry : initializers_) pinned.insert(entry.second.get());
        for (const auto &entry : outputs_) pinned.insert(entry.second.get());
        for (const auto &entry : real_outputs_) pinned.insert(entry.second.get());

        std::unordered_map<const ITensor *, Lifetime> lifetimes;
        for (size_t li = 0; li < level_node_indices_.size(); ++li) {
            for (size_t ni : level_node_indices_[li]) {
                for (const auto &tensor : node_output_tensors_[ni]) {
                    if (!tensor || pinned.count(tensor.get())) continue;
                    auto &life = lifetimes[tensor.get()];
                    life.tensor = tensor;
                    life.last_level = li;
                    ++life.producers;
                }
            }
        }
        for (size_t li = 0; li < level_node_indices_.size(); ++li) {
            for (size_t ni : level_node_indices_[li]) {
                for (const auto &tensor : node_input_tensors_[ni]) {
                    if (!tensor) continue;
                    auto it = lifetimes.find(tensor.get());
                    if (it != lifetimes.end()) {
                        it->second.last_level =
                            std::max(it->second.last_level, li);
                    }
                }
            }
        }
        retire_at_level_.assign(level_node_indices_.size(), {});
        for (const auto &entry : lifetimes) {
            const auto &life = entry.second;
            const auto &tensor = life.tensor;
            if (life.producers != 1 ||
                life.last_level >= retire_at_level_.size() ||
                (tensor->dtype() != typeid(float) &&
                 tensor->dtype() != typeid(uint16_t)) ||
                tensor->is_read_only_leaf() || tensor->get_prealloc_keep() ||
                tensor->ref_cnt() == std::numeric_limits<uint16_t>::max() ||
                tensor->get_host_authoritative() ||
                tensor->get_host_copy_valid()) {
                continue;
            }
            retire_at_level_[life.last_level].push_back(tensor);
        }
    }
}


std::unordered_map<std::string, size_t>
Runtime::initializer_first_read_levels() {
    const auto enabled = [](const char *name) {
        const char *value = std::getenv(name);
        return value && value[0] != '\0' && value[0] != '0';
    };
    if ((enabled("VKOP_ACTIVATION_REUSE") || act_reuse_requested_) &&
        !alap_applied_) {
        apply_alap_levels();
    }
    std::unordered_map<const ITensor *, std::string> name_of;
    name_of.reserve(initializers_.size() * 2);
    for (const auto &kv : initializers_) {
        if (kv.second) name_of.emplace(kv.second.get(), kv.first);
    }
    std::unordered_map<std::string, size_t> out;
    out.reserve(initializers_.size());
    for (size_t li = 0; li < level_node_indices_.size(); ++li) {
        for (size_t ni : level_node_indices_[li]) {
            if (ni >= node_input_tensors_.size()) continue;
            for (const auto &t : node_input_tensors_[ni]) {
                if (!t) continue;
                auto it = name_of.find(t.get());
                if (it == name_of.end()) continue;
                auto ins = out.emplace(it->second, li);
                if (!ins.second && li < ins.first->second)
                    ins.first->second = li;
            }
        }
    }
    return out;
}

int Runtime::compute_live_levels() {
    const size_t n = node_ops_.size();
    live_levels_ = level_node_indices_.size();
    last_run_skipped_nodes_ = 0;
    if (unused_outputs_.empty() || n == 0 || level_node_indices_.empty()) {
        return 0;
    }

    // Roots that are still live: every graph output the caller did not
    // declare unused. A name that does not resolve is ignored rather than
    // fatal -- a driver may declare an output this model does not have.
    std::vector<bool> live(n, false);
    std::vector<int> stack;
    for (const auto &kv : outputs_) {
        const auto &name = kv.first;
        bool unused = false;
        for (const auto &u : unused_outputs_) {
            if (u == name) { unused = true; break; }
        }
        if (unused) continue;
        // Find the node that produces this output tensor, by pointer identity:
        // the graph output tensor is the same object the producer wrote.
        const ITensor *want = kv.second.get();
        for (size_t i = 0; i < node_output_tensors_.size(); ++i) {
            bool hit = false;
            for (const auto &t : node_output_tensors_[i]) {
                if (t.get() == want) { hit = true; break; }
            }
            if (hit) {
                if (!live[i]) { live[i] = true; stack.push_back((int)i); }
                break;
            }
        }
    }
    // Post-process outputs (TopK on logits) published only in real_outputs_.
    // They are registered as their own node with the producing levels as
    // dependencies, so they join the same walk. A caller that reads one keeps
    // it live by NOT declaring it unused.
    for (const auto &kv : real_outputs_) {
        bool unused = false;
        for (const auto &u : unused_outputs_) {
            if (u == kv.first) { unused = true; break; }
        }
        if (unused) continue;
        const ITensor *want = kv.second.get();
        for (size_t i = 0; i < node_output_tensors_.size(); ++i) {
            bool hit = false;
            for (const auto &t : node_output_tensors_[i]) {
                if (t.get() == want) { hit = true; break; }
            }
            if (hit) {
                if (!live[i]) { live[i] = true; stack.push_back((int)i); }
                break;
            }
        }
    }

    // Backward reachability over the dependency edges.
    while (!stack.empty()) {
        const int ni = stack.back();
        stack.pop_back();
        if (ni < 0 || static_cast<size_t>(ni) >= node_dependency_indices_.size())
            continue;
        for (int dep : node_dependency_indices_[ni]) {
            if (dep < 0 || static_cast<size_t>(dep) >= n) continue;
            if (!live[dep]) { live[dep] = true; stack.push_back(dep); }
        }
    }

    // Fold the op predicates into a plain vector so the prefix scan can be a
    // pure function (and therefore testable without a GPU).
    std::vector<std::vector<size_t>> levels(level_node_indices_.size());
    for (size_t li = 0; li < level_node_indices_.size(); ++li) {
        for (int ni : level_node_indices_[li]) {
            levels[li].push_back(ni < 0 ? n : static_cast<size_t>(ni));
        }
    }
    std::vector<bool> side_effect(n, false);
    for (size_t i = 0; i < n; ++i) {
        // did_host_work_last_round() is the precise answer (it defaults to the
        // type-level has_host_side_effects() until an op reports otherwise),
        // so a plain dense MatMul -- which reports "no host work" every round
        // -- is skippable, while a split-K one that rewrote its control header
        // is not. recording_changes_per_round() is orthogonal: it says the
        // recording itself bakes a per-round host value.
        side_effect[i] = node_ops_[i]->did_host_work_last_round() ||
                         node_ops_[i]->recording_changes_per_round();
    }
    const size_t exec_levels = live_level_prefix(levels, live, side_effect);

    // Count what the truncated tail would have run, for the trace line and for
    // last_run_skipped_nodes(): only nodes that are dead AND side-effect free.
    int skipped = 0;
    for (size_t lj = exec_levels; lj < levels.size(); ++lj) {
        for (size_t ni : levels[lj]) {
            if (ni < n && !live[ni] && !side_effect[ni]) ++skipped;
        }
    }
    last_run_skipped_nodes_ = skipped;
    live_levels_ = exec_levels;
    return skipped;
}

// VKOP_NAN_SCAN=1 (see Run): per-level synchronous execution with a
// NaN/Inf scan of every node output. Moved out of Run() unchanged.
double Runtime::run_nan_scan(
    const std::chrono::steady_clock::time_point &start,
    const std::function<void(size_t)> &apply_recorded_input_views) {
    auto dev = m_cmdpool_->getVulkanDevice();
    // Each level is submitted as one batch and read back immediately: the batch
    // fence is what its recordings wait, so the readback holds that submission
    // instead of the whole device.
    ScratchFence level_fence;
    level_fence.device = dev->is_support_timeline_semaphore()
                             ? VK_NULL_HANDLE
                             : dev->getLogicalDevice();
    size_t last_level_index = level_node_indices_.size() - 1;
    for (size_t level_idx = 0; level_idx < level_node_indices_.size();
         level_idx++) {
        const auto &level_nodes = level_node_indices_[level_idx];
        int id = 0;
        std::vector<std::shared_ptr<VulkanCommandBuffer>> cmds;
        for (auto node_idx : level_nodes) {
            // Apply this consumer's recorded logical view to each input
            // tensor right before recording. reshape_view is a pure
            // metadata reset (guards on equal element count), so sharing
            // one tensor across consumers with different views is safe:
            // each onExecute sees exactly the shape recorded for IT, in
            // execution order, with no last-writer-wins race.
            apply_recorded_input_views(node_idx);
            eval_host_target_shape(node_idx);
            node_ops_[node_idx]->set_input_value_dynamic(
                node_input_value_dynamic_[node_idx]);
            node_ops_[node_idx]->onExecute(node_input_tensors_[node_idx],
                                           node_output_tensors_[node_idx],
                                           id);
            auto cmd = node_ops_[node_idx]->get_record();
            for (auto &dep : node_dependency_indices_[node_idx]) {
                cmd->addWait(
                    node_ops_[dep]->get_record()->getSignalSemaphore(),
                    node_ops_[dep]->get_record()->getSignalValue());
            }
            cmds.push_back(cmd);
            id++;
            id %= vkop::kInflight;
        }
        // Submit + wait this level before proceeding so outputs are ready.
        std::vector<VkSubmitInfo> sis;
        for (auto &c : cmds)
            sis.push_back(c->buildSubmitInfo());
        if (!sis.empty()) {
            VulkanCommandBuffer::submit(dev->getComputeQueue(0), sis,
                                        level_fence.next());
        }
        if (level_fence.armed()) {
            level_fence.wait();
        } else {
            for (auto &c : cmds)
                c->wait();
        }
        for (auto &c : cmds) {
            c->clearWaits();
            c->reset();
        }

        // Scan outputs of every node in this level for NaN/Inf.
        for (auto node_idx : level_nodes) {
            const auto &outs = node_output_tensors_[node_idx];
            for (size_t oi = 0; oi < outs.size(); ++oi) {
                auto &t = outs[oi];
                if (!t)
                    continue;
                // Only float-bearing dtypes can hold NaN.
                bool is_fp16 = (t->dtype() == typeid(uint16_t));
                bool is_fp32 = (t->dtype() == typeid(float));
                if (!is_fp16 && !is_fp32)
                    continue;
                int ne = static_cast<int>(t->size() /
                                          (is_fp16 ? 2 : 4));
                if (ne <= 0)
                    continue;
                // bf16 shares fp16's uint16_t container, so the storage
                // type alone cannot pick the decode -- elem_kind has to.
                // Reading bf16 bits with unpackHalf2x16 turned every
                // ordinary value into a spurious NaN (0x7C2A is a fine
                // bf16 and an fp16 NaN), which sent two debugging rounds
                // after a defect that was in this scanner, not the graph.
                const bool is_bf16 =
                    t->elem_kind() == core::ElemKind::kBFloat16;
                int nan_cnt = 0, inf_cnt = 0;
                if (is_fp16) {
                    auto tg = as_tensor<uint16_t>(t);
                    tg->copyToCPU(m_cmdpool_);
                    const uint16_t *p = reinterpret_cast<const uint16_t *>(
                        tg->data().data());
                    for (int i = 0; i < ne; ++i) {
                        const float v =
                            is_bf16 ? core::bf16_to_float(p[i])
                                    : ITensor::fp16_to_fp32(p[i]);
                        if (std::isnan(v))
                            nan_cnt++;
                        else if (std::isinf(v))
                            inf_cnt++;
                    }
                } else {
                    auto tg = as_tensor<float>(t);
                    tg->copyToCPU(m_cmdpool_);
                    const float *p =
                        reinterpret_cast<const float *>(tg->data().data());
                    for (int i = 0; i < ne; ++i) {
                        if (std::isnan(p[i]))
                            nan_cnt++;
                        else if (std::isinf(p[i]))
                            inf_cnt++;
                    }
                }
                if (nan_cnt > 0 || inf_cnt > 0) {
                    std::printf(
                        "[NANSCAN] FIRST NaN/Inf at level=%zu nodeidx=%zu "
                        "name=%s out=%zu ne=%d nan=%d inf=%d\n",
                        level_idx, node_idx,
                        node_ops_[node_idx]->get_name().c_str(), oi, ne,
                        nan_cnt, inf_cnt);
                    // Dump input stats so we can tell whether the NaN came
                    // from the op itself or was already in its inputs.
                    const auto &ins = node_input_tensors_[node_idx];
                    for (size_t ii = 0; ii < ins.size(); ++ii) {
                        auto &it = ins[ii];
                        if (!it) {
                            std::printf("  in[%zu]=null\n", ii);
                            continue;
                        }
                        bool ifp16 = (it->dtype() == typeid(uint16_t));
                        bool ifp32 = (it->dtype() == typeid(float));
                        if (!ifp16 && !ifp32) {
                            std::printf("  in[%zu] ne=%zu (non-fp)\n", ii,
                                        it->size());
                            continue;
                        }
                        int ine = static_cast<int>(it->size() /
                                                   (ifp16 ? 2 : 4));
                        if (ine <= 0) {
                            std::printf("  in[%zu] ne=0\n", ii);
                            continue;
                        }
                        const bool ibf16 =
                            it->elem_kind() == core::ElemKind::kBFloat16;
                        int inan = 0, iinf = 0;
                        float imn = 1e30f, imx = -1e30f;
                        if (ifp16) {
                            auto tg = as_tensor<uint16_t>(it);
                            tg->copyToCPU(m_cmdpool_);
                            const uint16_t *p =
                                reinterpret_cast<const uint16_t *>(
                                    tg->data().data());
                            for (int i = 0; i < ine; ++i) {
                                const float v =
                                    ibf16 ? core::bf16_to_float(p[i])
                                          : ITensor::fp16_to_fp32(p[i]);
                                if (std::isnan(v))
                                    inan++;
                                else if (std::isinf(v))
                                    iinf++;
                                else {
                                    if (v < imn)
                                        imn = v;
                                    if (v > imx)
                                        imx = v;
                                }
                            }
                        } else {
                            auto tg = as_tensor<float>(it);
                            tg->copyToCPU(m_cmdpool_);
                            const float *p =
                                reinterpret_cast<const float *>(
                                    tg->data().data());
                            for (int i = 0; i < ine; ++i) {
                                if (std::isnan(p[i]))
                                    inan++;
                                else if (std::isinf(p[i]))
                                    iinf++;
                                else {
                                    if (p[i] < imn)
                                        imn = p[i];
                                    if (p[i] > imx)
                                        imx = p[i];
                                }
                            }
                        }
                        std::printf("  in[%zu] ne=%d nan=%d inf=%d "
                                    "min=%.5g max=%.5g\n",
                                    ii, ine, inan, iinf, imn, imx);
                    }
                    // Identify which upstream node produced each input by
                    // pointer-matching against dependency outputs.
                    for (size_t ii = 0; ii < ins.size(); ++ii) {
                        auto &it = ins[ii];
                        if (!it)
                            continue;
                        std::string prod = "<none>";
                        for (auto dep :
                             node_dependency_indices_[node_idx]) {
                            if (dep < 0 || dep >= (int)node_ops_.size())
                                continue;
                            const auto &douts = node_output_tensors_[dep];
                            for (size_t k = 0; k < douts.size(); ++k) {
                                if (douts[k].get() == it.get()) {
                                    prod = node_ops_[dep]->get_name() +
                                           "/out" + std::to_string(k);
                                    break;
                                }
                            }
                            if (prod != "<none>")
                                break;
                        }
                        std::printf("  in[%zu] <- %s\n", ii, prod.c_str());
                    }
                    // Dump up to 16 output-NaN indices paired with the
                    // corresponding input[0] and input[1] values, so we
                    // can see exactly which (a,b) pairs go NaN.
                    //
                    // Every operand is read through `read_elem`, which
                    // dispatches on the tensor's OWN dtype and elem_kind.
                    // Add/Sub/Mul process mixed fp32 and bf16, and the
                    // earlier version understood only two uint16 inputs --
                    // a fp32 operand printed as a `nan` placeholder and
                    // sent debugging rounds after defects that were in this
                    // probe.
                    if (oi == 0 && !ins.empty()) {
                        auto read_elem = [&](const ITensor *tt,
                                             int i) -> float {
                            const float nan_v =
                                std::numeric_limits<float>::quiet_NaN();
                            if (!tt || i < 0) return nan_v;
                            if (tt->dtype() == typeid(float)) {
                                auto *g = const_cast<core::Tensor<float> *>(
                                    dynamic_cast<const core::Tensor<float> *>(tt));
                                if (!g) return nan_v;
                                if (g->gpu_resource()) g->copyToCPU(m_cmdpool_);
                                return g->data()[static_cast<size_t>(i)];
                            }
                            if (tt->dtype() != typeid(uint16_t))
                                return nan_v;
                            const auto *g =
                                dynamic_cast<const core::Tensor<uint16_t> *>(tt);
                            if (!g) return nan_v;
                            const uint16_t bits =
                                g->data()[static_cast<size_t>(i)];
                            return tt->elem_kind() ==
                                           core::ElemKind::kBFloat16
                                       ? core::bf16_to_float(bits)
                                       : ITensor::fp16_to_fp32(bits);
                        };
                        int shown = 0;
                        std::printf("  nanidx (i: a -> out):");
                        for (int i = 0; i < ne && shown < 16; ++i) {
                            const float ov = read_elem(t.get(), i);
                            if (!std::isnan(ov) && !std::isinf(ov)) continue;
                            const float av = read_elem(ins[0].get(), i);
                            const float bv =
                                ins.size() > 1
                                    ? read_elem(ins[1].get(), i)
                                    : std::numeric_limits<float>::
                                          quiet_NaN();
                            std::printf(" [%d: a=%.6g b=%.6g o=%.6g]", i,
                                        av, bv, ov);
                            shown++;
                        }
                        std::printf("\n");
                    }
                    std::fflush(stdout);
                    (void)last_level_index;
                    auto end = std::chrono::steady_clock::now();
                    std::chrono::duration<double> e = end - start;
                    return e.count() * 1000.0F;
                }
            }
        }
    }
    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    return elapsed.count() * 1000.0F;
}

// VKOP_LEVEL_STAT=1 (see Run): per-level synchronous execution with
// output statistics for levels in [lstat_lo, lstat_hi). Moved out of
// Run() unchanged.
double Runtime::run_level_stat(
    const std::chrono::steady_clock::time_point &start,
    const std::function<void(size_t)> &apply_recorded_input_views,
    size_t lstat_lo, size_t lstat_hi) {
    auto dev = m_cmdpool_->getVulkanDevice();
    // See run_nan_scan: one fence per level instead of a device-wide wait.
    ScratchFence level_fence;
    level_fence.device = dev->is_support_timeline_semaphore()
                             ? VK_NULL_HANDLE
                             : dev->getLogicalDevice();
    std::vector<std::shared_ptr<VulkanCommandBuffer>> prev_cmds;
    for (size_t level_idx = 0; level_idx < level_node_indices_.size();
         level_idx++) {
        const auto &level_nodes = level_node_indices_[level_idx];
        std::vector<std::shared_ptr<VulkanCommandBuffer>> cur_cmds;
        std::vector<VkSubmitInfo> sis;
        int id = 0;
        for (auto node_idx : level_nodes) {
            apply_recorded_input_views(node_idx);
            eval_host_target_shape(node_idx);
            std::fprintf(stderr, "[lstat-op] lvl=%zu node=%zu %s\n", level_idx,
                         node_idx, node_ops_[node_idx]->get_name().c_str());
            node_ops_[node_idx]->set_input_value_dynamic(
                node_input_value_dynamic_[node_idx]);
            node_ops_[node_idx]->onExecute(node_input_tensors_[node_idx],
                                           node_output_tensors_[node_idx],
                                           id);
            auto cmd = node_ops_[node_idx]->get_record();
            // Every level below is CPU-waited to idle before the next one is
            // submitted, so the dependency semaphores add nothing here. They
            // are also unusable on a driver without timeline semaphores (every
            // consumer would wait on one binary semaphore), which is exactly
            // the kind of device this debug path gets pointed at.
            if (dev->is_support_timeline_semaphore()) {
                for (auto &dep : node_dependency_indices_[node_idx]) {
                    cmd->addWait(
                        node_ops_[dep]->get_record()->getSignalSemaphore(),
                        node_ops_[dep]->get_record()->getSignalValue());
                }
                for (const auto &pc : prev_cmds) {
                    cmd->addWait(pc->getSignalSemaphore(),
                                 pc->getSignalValue());
                }
            }
            sis.push_back(cmd->buildSubmitInfo());
            cur_cmds.push_back(cmd);
            id++;
            id %= vkop::kInflight;
        }
        if (!sis.empty()) {
            VulkanCommandBuffer::submit(dev->getComputeQueue(0), sis,
                                        level_fence.next());
        }
        if (level_fence.armed()) {
            level_fence.wait();
        } else {
            for (auto &c : cur_cmds)
                c->wait();
        }
        // stderr, so the last completed level survives a driver that kills the
        // process mid-round (this path is how such a round gets localized).
        std::fprintf(stderr, "[lstat] level %zu/%zu done\n", level_idx,
                     level_node_indices_.size());
        bool in_range = (level_idx >= lstat_lo && level_idx < lstat_hi);
        // Helper: compute (min,max,mean,nan,inf,zero) for an fp tensor.
        auto fp_stats = [&](const std::shared_ptr<ITensor> &tt, float &mn,
                            float &mx, float &meanv, int &nan_cnt,
                            int &inf_cnt, int &zero_cnt) -> int {
            mn = 1e30f;
            mx = -1e30f;
            nan_cnt = inf_cnt = zero_cnt = 0;
            double sum = 0;
            bool f16 = (tt->dtype() == typeid(uint16_t));
            bool f32 = (tt->dtype() == typeid(float));
            if (!f16 && !f32)
                return 0;
            int ne = static_cast<int>(tt->size() / (f16 ? 2 : 4));
            if (ne <= 0)
                return 0;
            if (f16) {
                auto tg = as_tensor<uint16_t>(tt);
                tg->copyToCPU(m_cmdpool_);
                const uint16_t *p =
                    reinterpret_cast<const uint16_t *>(tg->data().data());
                for (int i = 0; i < ne; ++i) {
                    float v = ITensor::fp16_to_fp32(p[i]);
                    if (std::isnan(v)) {
                        nan_cnt++;
                        continue;
                    }
                    if (std::isinf(v)) {
                        inf_cnt++;
                        continue;
                    }
                    if (v == 0.f)
                        zero_cnt++;
                    sum += v;
                    if (v < mn)
                        mn = v;
                    if (v > mx)
                        mx = v;
                }
            } else {
                auto tg = as_tensor<float>(tt);
                tg->copyToCPU(m_cmdpool_);
                const float *p =
                    reinterpret_cast<const float *>(tg->data().data());
                for (int i = 0; i < ne; ++i) {
                    float v = p[i];
                    if (std::isnan(v)) {
                        nan_cnt++;
                        continue;
                    }
                    if (std::isinf(v)) {
                        inf_cnt++;
                        continue;
                    }
                    if (v == 0.f)
                        zero_cnt++;
                    sum += v;
                    if (v < mn)
                        mn = v;
                    if (v > mx)
                        mx = v;
                }
            }
            meanv = (ne - nan_cnt - inf_cnt) > 0
                        ? (float)(sum / (ne - nan_cnt - inf_cnt))
                        : 0.f;
            return ne;
        };
        if (in_range) {
            int ni = 0;
            for (auto node_idx : level_nodes) {
                const auto &outs = node_output_tensors_[node_idx];
                auto &t = outs.empty() ? nullptr : outs[0];
                if (!t)
                    continue;
                bool is_fp16 = (t->dtype() == typeid(uint16_t));
                bool is_fp32 = (t->dtype() == typeid(float));
                if (!is_fp16 && !is_fp32)
                    continue;
                int ne = static_cast<int>(t->size() /
                                          (is_fp16 ? 2 : 4));
                if (ne <= 0)
                    continue;
                int nan_cnt = 0, inf_cnt = 0, zero_cnt = 0;
                double sum = 0;
                float mn = 1e30f, mx = -1e30f;
                if (is_fp16) {
                    auto tg = as_tensor<uint16_t>(t);
                    tg->copyToCPU(m_cmdpool_);
                    const uint16_t *p = reinterpret_cast<const uint16_t *>(
                        tg->data().data());
                    for (int i = 0; i < ne; ++i) {
                        float v = ITensor::fp16_to_fp32(p[i]);
                        if (std::isnan(v)) {
                            nan_cnt++;
                            continue;
                        }
                        if (std::isinf(v)) {
                            inf_cnt++;
                            continue;
                        }
                        if (v == 0.f)
                            zero_cnt++;
                        sum += v;
                        if (v < mn)
                            mn = v;
                        if (v > mx)
                            mx = v;
                    }
                } else {
                    auto tg = as_tensor<float>(t);
                    tg->copyToCPU(m_cmdpool_);
                    const float *p =
                        reinterpret_cast<const float *>(tg->data().data());
                    for (int i = 0; i < ne; ++i) {
                        float v = p[i];
                        if (std::isnan(v)) {
                            nan_cnt++;
                            continue;
                        }
                        if (std::isinf(v)) {
                            inf_cnt++;
                            continue;
                        }
                        if (v == 0.f)
                            zero_cnt++;
                        sum += v;
                        if (v < mn)
                            mn = v;
                        if (v > mx)
                            mx = v;
                    }
                }
                float mean = (ne - nan_cnt - inf_cnt) > 0
                                 ? (float)(sum / (ne - nan_cnt - inf_cnt))
                                 : 0.f;
                std::printf(
                    "[LSTAT] L=%zu n=%zu ni=%d name=%s ne=%d "
                    "nan=%d inf=%d zero=%d min=%.5g max=%.5g mean=%.5g\n",
                    level_idx, level_nodes.size(), ni,
                    node_ops_[node_idx]->get_name().c_str(), ne, nan_cnt,
                    inf_cnt, zero_cnt, mn, mx, mean);
                // Dump each fp input's min/max/mean so we can compare a
                // node's input against its producer's reported output
                // (catches tensor-recycle buffer aliasing: if an input's
                // stats here differ from when it was produced, the buffer
                // was overwritten between the two levels).
                {
                    const auto &ins = node_input_tensors_[node_idx];
                    for (size_t ii = 0; ii < ins.size(); ++ii) {
                        auto &it = ins[ii];
                        if (!it)
                            continue;
                        float imn, imx, imean;
                        int inan, iinf, izero;
                        int ine = fp_stats(it, imn, imx, imean, inan, iinf,
                                           izero);
                        if (ine <= 0)
                            continue;
                        std::printf("[LIN]  L=%zu %s in[%zu] ne=%d "
                                    "min=%.5g max=%.5g mean=%.5g\n",
                                    level_idx,
                                    node_ops_[node_idx]->get_name().c_str(),
                                    ii, ine, imn, imx, imean);
                    }
                }
                // For input_layernorm (block 0) nodes, dump each fp
                // input's dtype + first values + output dtype, to trace
                // the fp32-domain RMSNorm chain.
                std::string nm = node_ops_[node_idx]->get_name();
                if (nm.find("input_layernorm/") != std::string::npos &&
                    nm.find("input_layernorm_") == std::string::npos) {
                    const auto &ins = node_input_tensors_[node_idx];
                    for (size_t ii = 0; ii < ins.size(); ++ii) {
                        auto &it = ins[ii];
                        if (!it) {
                            std::printf("[LTR] %s in[%zu]=null\n",
                                        nm.c_str(), ii);
                            continue;
                        }
                        bool ifp16 = (it->dtype() == typeid(uint16_t));
                        bool ifp32 = (it->dtype() == typeid(float));
                        if (!ifp16 && !ifp32) {
                            std::printf("[LTR] %s in[%zu] dtype=other\n",
                                        nm.c_str(), ii);
                            continue;
                        }
                        int ine = static_cast<int>(it->size() /
                                                   (ifp16 ? 2 : 4));
                        std::printf(
                            "[LTR] %s in[%zu] dtype=%s ne=%d: ", nm.c_str(),
                            ii, ifp16 ? "f16" : "f32", ine);
                        if (ifp16) {
                            auto itg = as_tensor<uint16_t>(it);
                            itg->copyToCPU(m_cmdpool_);
                            for (int i = 0; i < 4 && i < ine; ++i)
                                std::printf(
                                    "%.4g ",
                                    ITensor::fp16_to_fp32(
                                        reinterpret_cast<const uint16_t *>(
                                            itg->data().data())[i]));
                        } else {
                            auto itg = as_tensor<float>(it);
                            itg->copyToCPU(m_cmdpool_);
                            for (int i = 0; i < 4 && i < ine; ++i)
                                std::printf("%.4g ",
                                            reinterpret_cast<const float *>(
                                                itg->data().data())[i]);
                        }
                        std::printf("\n");
                    }
                    std::printf("[LTR] %s out dtype=%s\n", nm.c_str(),
                                is_fp16 ? "f16" : "f32");
                }
                // [ROT] trace the rotary_emb cos/sin chain + the RoPE
                // application Muls. Dumps output shape/size/dtype + first
                // values, and each input's shape/size/dtype + first values,
                // so we can see exactly where cos/sin go wrong.
                if (nm.find("rotary_emb/") != std::string::npos ||
                    (nm.size() && nm[0] == '/' &&
                     (nm == "/Mul" || nm == "/Mul_1" || nm == "/Mul_2" ||
                      nm == "/Mul_3" || nm == "/Add" || nm == "/Add_1" ||
                      nm == "/Concat_3" || nm == "/Concat_4"))) {
                    auto dump_t = [&](const char *tag,
                                      const std::shared_ptr<ITensor> &tt) {
                        if (!tt) {
                            std::printf("[ROT]   %s=null\n", tag);
                            return;
                        }
                        bool f16 = (tt->dtype() == typeid(uint16_t));
                        bool f32 = (tt->dtype() == typeid(float));
                        auto sh = tt->getShape();
                        std::printf("[ROT]   %s dtype=%s size=%zu shape=[",
                                    tag,
                                    f16 ? "f16" : (f32 ? "f32" : "other"),
                                    tt->size());
                        for (size_t d = 0; d < sh.size(); ++d)
                            std::printf("%d%s", sh[d],
                                        d + 1 < sh.size() ? "," : "");
                        std::printf("] vals=");
                        if (f16) {
                            auto tg = as_tensor<uint16_t>(tt);
                            tg->copyToCPU(m_cmdpool_);
                            int ne = (int)(tt->size() / 2);
                            for (int i = 0; i < 8 && i < ne; ++i)
                                std::printf(
                                    "%.4g ",
                                    ITensor::fp16_to_fp32(
                                        reinterpret_cast<const uint16_t *>(
                                            tg->data().data())[i]));
                        } else if (f32) {
                            auto tg = as_tensor<float>(tt);
                            tg->copyToCPU(m_cmdpool_);
                            int ne = (int)(tt->size() / 4);
                            for (int i = 0; i < 8 && i < ne; ++i)
                                std::printf("%.4g ",
                                            reinterpret_cast<const float *>(
                                                tg->data().data())[i]);
                        }
                        std::printf("\n");
                    };
                    std::printf("[ROT] L=%d %s\n", (int)level_idx,
                                nm.c_str());
                    const auto &rins = node_input_tensors_[node_idx];
                    for (size_t ii = 0; ii < rins.size(); ++ii) {
                        char buf[32];
                        std::snprintf(buf, sizeof(buf), "in[%zu]", ii);
                        dump_t(buf, rins[ii]);
                    }
                    dump_t("out", t);
                }
                ni++;
            }
        }
        for (auto &c : cur_cmds) {
            c->clearWaits();
            c->reset();
        }
        prev_cmds = std::move(cur_cmds);
    }
    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    return elapsed.count() * 1000.0F;
}

// VKOP_SUBMIT_PROF: read back the per-op timestamp queries of the round
// that just finished and print GPU time per op / op type. Moved out of
// Run() unchanged.
void Runtime::report_submit_prof(size_t n_levels) {
    auto dev = m_cmdpool_->getVulkanDevice();
    // Only nodes that actually executed wrote their timestamps: a round
    // that skipped a dead tail (set_unused_outputs) leaves those queries
    // with no result, and VK_QUERY_RESULT_WAIT_BIT would block forever on
    // one that is never written. Query the executed range only.
    uint32_t executed = 0;
    for (size_t li = 0; li < n_levels && li < level_node_indices_.size();
         ++li) {
        for (int ni : level_node_indices_[li]) {
            if (ni >= 0 && static_cast<uint32_t>(ni) + 1 > executed) {
                executed = static_cast<uint32_t>(ni) + 1;
            }
        }
    }
    const uint32_t nq = executed * 2;
    std::vector<uint64_t> ts(nq, 0);
    // VK_QUERY_RESULT_WAIT_BIT blocks until each query is available; since
    // the final-level wait above already drained the queue, all are ready.
    VkResult r = nq == 0
                     ? VK_SUCCESS
                     : vkGetQueryPoolResults(
                           dev->getLogicalDevice(), submit_prof_pool_, 0, nq,
                           nq * sizeof(uint64_t), ts.data(),
                           sizeof(uint64_t),
                           VK_QUERY_RESULT_64_BIT |
                               VK_QUERY_RESULT_WAIT_BIT);
    if (r == VK_SUCCESS) {
        // Aggregate per op-type. Sum the per-op GPU ms.
        std::map<std::string, std::pair<double, int>>
            agg; // name -> (ms, count)
        double total_gpu_ms = 0.0;
        struct PerOp {
            double ms;
            std::string type;
            std::string name;
        };
        std::vector<PerOp> per_op_ms;
        for (size_t i = 0; i < executed; ++i) {
            uint64_t b = ts[i * 2];
            uint64_t e = ts[i * 2 + 1];
            if (e < b)
                continue; // unavailable / wrapped
            double ns = static_cast<double>(e - b) * timestamp_period_;
            double ms = ns / 1.0e6;
            if (ms < 0)
                continue;
            auto name = convert_optype_to_string(node_ops_[i]->get_type());
            auto &entry = agg[name];
            entry.first += ms;
            entry.second += 1;
            total_gpu_ms += ms;
            // Also collect per-op (name+type) for a top-N slowest listing.
            per_op_ms.push_back({ms, name, node_ops_[i]->get_name()});
        }
        // Cache the same data as last_run_timings_ so a driver (e.g.
        // vkop-bench --profile-out) can walk it without scraping stderr.
        // Node index -> level mapping comes from level_node_indices_,
        // built once per readback (cheap; runs after Run()).
        {
            std::vector<int> node_level(node_ops_.size(), -1);
            for (size_t lvl = 0; lvl < level_node_indices_.size(); ++lvl) {
                for (size_t ni : level_node_indices_[lvl]) {
                    if (ni < node_level.size())
                        node_level[ni] = static_cast<int>(lvl);
                }
            }
            last_run_timings_.clear();
            last_run_timings_.reserve(per_op_ms.size());
            // Correlate per_op_ms entries back to node index by the
            // order they were pushed -- same iteration order as the
            // query readback above.
            size_t oi = 0;
            for (size_t i = 0; i < executed; ++i) {
                uint64_t b = ts[i * 2];
                uint64_t e = ts[i * 2 + 1];
                if (e < b)
                    continue;
                double ns = static_cast<double>(e - b) * timestamp_period_;
                double ms = ns / 1.0e6;
                if (ms < 0)
                    continue;
                if (oi >= per_op_ms.size())
                    break;
                last_run_timings_.push_back({per_op_ms[oi].type,
                                             per_op_ms[oi].name,
                                             node_level[i], ms});
                ++oi;
            }
        }
        fprintf(stderr,
                "[submitprof] op-type       calls   gpu_ms   avg_ms\n");
        std::vector<std::pair<std::string, std::pair<double, int>>> sv(
            agg.begin(), agg.end());
        std::sort(sv.begin(), sv.end(), [](const auto &a, const auto &b) {
            return a.second.first > b.second.first;
        });
        for (const auto &p : sv) {
            double avg =
                p.second.second ? p.second.first / p.second.second : 0.0;
            fprintf(stderr, "[submitprof] %-14s %6d %8.2f %8.3f\n",
                    p.first.c_str(), p.second.second, p.second.first, avg);
        }
        fprintf(stderr, "[submitprof] %-14s %6d %8.2f\n", "TOTAL",
                static_cast<int>(node_ops_.size()), total_gpu_ms);
        // Top-N slowest individual ops (reveals which MatMuls dominate).
        // VKOP_SUBMITPROF_TOPN raises the list for per-node studies: the
        // default 15 truncates a graph whose interesting family (e.g. the
        // 28 down_proj nodes) is larger than that, and a truncated sum
        // silently under-reports. 0 means "every op".
        std::sort(per_op_ms.begin(), per_op_ms.end(),
                  [](const auto &a, const auto &b) { return a.ms > b.ms; });
        const char *topn_env = std::getenv("VKOP_SUBMITPROF_TOPN");
        const int topn = topn_env ? std::atoi(topn_env) : 15;
        const int topn_clamped =
            (topn <= 0) ? static_cast<int>(per_op_ms.size()) : topn;
        fprintf(stderr, "[submitprof] --- top %d slowest ops ---\n",
                topn_clamped);
        for (int i = 0; i < topn_clamped && i < (int)per_op_ms.size(); ++i) {
            const auto &e = per_op_ms[i];
            fprintf(stderr, "[submitprof] %8.3fms  %-12s %s\n", e.ms,
                    e.type.c_str(), e.name.c_str());
        }
    } else {
        fprintf(stderr, "[submitprof] vkGetQueryPoolResults = %d\n", r);
    }
}

double Runtime::Run() {
    auto dev = m_cmdpool_->getVulkanDevice();
    // DGC execute requires a non-SIMULTANEOUS_USE primary recording, so the
    // replay/secondary-command paths below are disabled while it is active.
    const bool dgc_on = dev && dev->is_support_device_generated_commands();
    auto start = std::chrono::steady_clock::now();
    const auto enabled = [](const char *name) {
        const char *value = std::getenv(name);
        return value && value[0] != '\0' && value[0] != '0';
    };
    // Opt-in, by env var or by enable_activation_reuse(). It saves activation
    // memory, which only matters for models whose intermediates are large
    // (video/image DiT, VAE); an LLM decode round's activations are well under
    // 1 MiB. A driver that knows its graph needs it sets it in code, so the
    // run does not depend on the caller exporting a variable.
    //
    // A level hook (weight paging) is compatible: the seam below settles the
    // device before the hook when paged weights share a slot, then reopens a
    // fresh segment whose leading fullMemoryBarrier orders the re-used
    // activation slots against earlier levels' dispatches. Nothing about the
    // pool depends on a level having no side effects -- only the hook itself
    // must not touch activation buffers.
    // VKOP_NO_ACT_REUSE is a kill switch, not an opt-in: a driver sets reuse in
    // code (LLM engine), and reuse forces the whole-graph path, which hides the
    // per-level waits a device-lost hunt needs (a loss is then only reported at
    // some later submit and looks like whichever node that submit carried).
    const bool activation_reuse =
        !enabled("VKOP_NO_ACT_REUSE") &&
        (enabled("VKOP_ACTIVATION_REUSE") || act_reuse_requested_);
    const char *reuse_level_stat = std::getenv("VKOP_LEVEL_STAT");
    const bool reuse_compatible =
        backend_buffer_ && !replay_mode_ && !enabled("VKOP_REPLAY") &&
        !enabled("VKOP_SEGMENT_REPLAY") && !enabled("VKOP_NAN_SCAN") &&
        !enabled("VKOP_LEVEL_STAT") &&
        !(reuse_level_stat && std::strchr(reuse_level_stat, ',')) &&
        dump_matches_.empty() && !enabled("VKOP_DUMP_NODE") &&
        !std::getenv("VKOP_NODE_DUMP");
    if (activation_reuse && !reuse_compatible) {
        throw std::runtime_error(
            "VKOP_ACTIVATION_REUSE requires the buffer backend and "
            "does not support replay, tensor dumps, level statistics, or "
            "NaN scan");
    }
    if (activation_reuse) {
        if (!activation_buffer_pool_) {
            activation_buffer_pool_ = std::make_unique<ActivationBufferPool>();
        }
    } else {
        if (activation_buffer_pool_) {
            // A subsequent non-graph round must not record into the previous
            // reuse round's already-submitted shared command buffer.
            for (auto &op : node_ops_) op->set_graph_cmd(nullptr);
        }
        activation_buffer_pool_.reset();
    }
    ActivationBufferPool::Scope reuse_scope(
        activation_reuse ? activation_buffer_pool_.get() : nullptr);
    if (activation_reuse) {
        activation_buffer_pool_->set_device(m_cmdpool_->getVulkanDevice());
        ensure_run_static_tables();
        activation_buffer_pool_->set_ids(&act_pool_ids_);
        // A recorded plan is reused across processes when VKOP_REUSE_PLAN_DIR
        // names a directory: keyed by the graph size and the input shapes,
        // and checked acquire by acquire anyway (a mismatch drops it).
        if (const char *dir = std::getenv("VKOP_REUSE_PLAN_DIR")) {
            std::string sig = std::to_string(node_ops_.size());
            std::vector<std::string> names;
            for (const auto &in : inputs_) names.push_back(in.first);
            std::sort(names.begin(), names.end());
            for (const auto &nm : names) {
                sig += "|" + nm;
                for (int d : inputs_.at(nm)->getShape()) sig += "," + std::to_string(d);
            }
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%016zx", std::hash<std::string>()(sig));
            activation_buffer_pool_->set_plan_path(std::string(dir) + "/reuse_plan_" +
                                                   buf + ".txt");
        }
    }
    // Ops build some pipelines lazily on the first dispatch of a shape (the
    // decode-shape re-create after a prefill, Matmul's coop/pack variants), so
    // that compilation has to stay separable from the load-phase one.
    pipeline_prof_set_phase("run");
    ds_prof_set_phase("run");
    if (activation_reuse && !alap_applied_) apply_alap_levels();
    ensure_run_static_tables();
    // Resolve this round's dead-output declaration into a level count. Done
    // first, before any scheduler state is touched, and the declaration is
    // consumed here so it applies to exactly one Run(). With no declaration
    // (every existing driver) this restores the full level count and costs two
    // branches.
    {
        if (!unused_outputs_.empty()) {
            const int skipped = compute_live_levels();
            if (skipped > 0 && std::getenv("VKOP_UNUSED_OUTPUTS_TRACE")) {
                std::fprintf(stderr,
                             "[unused] skipping %d dead node(s): levels %zu -> "
                             "%zu\n",
                             skipped, level_node_indices_.size(), live_levels_);
            }
        } else {
            live_levels_ = level_node_indices_.size();
            last_run_skipped_nodes_ = 0;
        }
        unused_outputs_.clear();
    }
    // Every scheduling use of the level table goes through `n_levels` so a
    // truncated round keeps the segment split a PREFIX of the full one -- a
    // hole would shift every later ordinal, and the consequence is the
    // corruption documented in the segment-split block below.
    const size_t n_levels = live_levels_;
    const auto &retire_at_level = retire_at_level_;
    // One [dswrite] line per dispatch round, on whichever path Run() returns
    // through: the guard spans the whole round, so its percentages line up with
    // the round time the driver reports. Prints nothing when the gate is off.
    struct DsRound {
        std::chrono::steady_clock::time_point t0;
        ~DsRound() {
            ds_prof_round(std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count());
        }
    } ds_round{start};

    // RenderDoc capture window: with VKOP_RDOC=1 the n-th Run() round
    // (VKOP_RDOC_RUN, default 1) is captured whole; other rounds are a
    // counter bump. See vulkan/Renderdoc.hpp.
    RenderdocRunCapture rdoc_capture(
        VulkanInstance::getVulkanInstance().getInstance(),
        dev->getLogicalDevice());

    // [mmroute] per-op MatMul kernel-route readout: one stderr line per MatMul
    // per round, naming the kernel family the op dispatched and the shape
    // contract it was picked from (Matmul.hpp set_route). The route is stored
    // on the op, so it survives a CACHED replay round where execute() is
    // skipped -- the print sits after onExecute in the per-op loop and reads
    // the op's last recording either way. Off unless set.
    const bool mmroute = std::getenv("VKOP_MATMUL_ROUTE") != nullptr;

    // Record-once-replay: VKOP_REPLAY=1 caches each op's recorded command
    // buffer after round 0 and replays it verbatim on later rounds, skipping
    // the ~0.5ms re-record that dominates the ~1.8s/round decode bottleneck.
    // Correctness guard: before Run, compare each op's LIVE input shapes to
    // the snapshot from the cached round; any change (e.g. KV Concat whose
    // kv_len grew) forces a re-record for that op only.
    if (!replay_mode_ && !dgc_on) {
        const char *rp = std::getenv("VKOP_REPLAY");
        if (rp && (rp[0] == '1' || rp[0] == '2')) {
            replay_mode_ = true;
            replay_dbg_ = (rp[0] == '2');
            replay_live_shapes_.assign(node_ops_.size(), {});
            for (auto &op : node_ops_)
                op->enable_replay(true);
            fprintf(stderr, "[replay] enabled: %zu ops\n", node_ops_.size());
        }
    }
    // Per-op invariance is decided by fingerprint comparison inside onExecute
    // (record-then-compare). No per-op force_refresh here: a CACHED op whose
    // fingerprint later changes drops to FRESH automatically inside onExecute.
    // The live-shape snapshot is kept only for invalidate_replay() to clear
    // stale CACHED state across a phase boundary (prefill→decode).

    bool single_queue = dev->getNumComputeQueues() <= 1;

    // GPU submit-side profiling (VKOP_SUBMIT_PROF env OR
    // Runtime::enable_submit_profiling()): allocate a timestamp query pool
    // with 2 queries per op (begin/end) and assign each op its query base.
    // Results are read back at Run() end and aggregated per op-type. opprof
    // measures CPU record time; this measures GPU execution (the ~515ms
    // submit floor that opprof cannot attribute). The env check only runs
    // when the caller hasn't already turned profiling on programmatically
    // (e.g. vkop-bench --profile-out), so the two paths coexist.
    if (!submit_prof_) {
        const char *sp = std::getenv("VKOP_SUBMIT_PROF");
        if (sp && sp[0] == '1')
            submit_prof_ = true;
    }
    if (submit_prof_ && submit_prof_pool_ == VK_NULL_HANDLE &&
        !node_ops_.empty()) {
        timestamp_period_ = dev->getTimestampPeriod();
        uint32_t nq = static_cast<uint32_t>(node_ops_.size()) * 2;
        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = nq;
        if (vkCreateQueryPool(dev->getLogicalDevice(), &qpci, nullptr,
                              &submit_prof_pool_) == VK_SUCCESS) {
            for (size_t i = 0; i < node_ops_.size(); ++i) {
                node_ops_[i]->set_prof_query(submit_prof_pool_,
                                             static_cast<uint32_t>(i) * 2);
            }
            fprintf(stderr,
                    "[submitprof] enabled: %zu ops, %u queries, "
                    "timestampPeriod=%.3f ns\n",
                    node_ops_.size(), nq, timestamp_period_);
        } else {
            submit_prof_ = false;
            fprintf(stderr, "[submitprof] query pool creation FAILED\n");
        }
    }
    // No host-side pool reset here. vkResetQueryPool is core 1.2 /
    // VK_EXT_host_query_reset, and a null test on the loaded pointer does not
    // guard it on Android: the loader exports a trampoline for every core entry
    // point even on a 1.1 driver, so the pointer is non-null and the call lands
    // on the driver's null dispatch slot (measured: Adreno 650, pc=0). Each op
    // resets its own pair in-stream at record time (writeTimestampBegin emits
    // vkCmdResetQueryPool, core 1.0), and a CACHED replay carries that reset, so
    // the per-op spans still describe THIS round.

    // Apply node_idx's recorded logical view to each of its input tensors
    // right before it records. reshape_view is a pure metadata reset (guards
    // on equal element count), so one tensor shared by consumers with
    // different views is safe: each onExecute sees exactly the shape recorded
    // for IT, in execution order. It is called both in a per-level pre-pass
    // and again per node, because an op may itself reshape_view a shared
    // input (Expand's 5-D view) and the next consumer needs its own back.
    //   - Empty recorded shape = scalar. dag.py materializes every Constant
    //     as a >=1-D initializer (np.atleast_1d), so an ONNX scalar such as
    //     /rotary_emb/Constant_8 arrives with dims_=[1]; passing [] restores
    //     rank 0 so Gather's index-rank -> output-rank matches ORT. Only for
    //     initializers: a [] on a node output means "unknown shape", and
    //     making a 1-element node output scalar crashes int64 Concat.
    //   - A recorded shape with a -1 (symbolic dim the converter could not
    //     resolve) is skipped: the live tensor already holds the concrete
    //     runtime shape (ResizeInput, or the producing op), and a -1 in dims_
    //     would make size_ negative. 0 means genuinely empty and IS applied.
    // The per-input decision (view vs scalar-initializer vs skip) is
    // precomputed in ensure_run_static_tables(): the loop below never touches
    // initializers_ or scans shapes for -1.
    auto apply_recorded_input_views = [&](size_t node_idx) {
        if (node_idx >= node_input_view_mode_.size()) return;
        const auto &modes = node_input_view_mode_[node_idx];
        const auto &shapes = node_input_shapes_[node_idx];
        const auto &ins = node_input_tensors_[node_idx];
        for (size_t k = 0; k < modes.size() && k < ins.size(); ++k) {
            if (modes[k] == 0 || !ins[k]) continue;
            if (modes[k] == 2 && !shapes[k].empty()) continue;
            ins[k]->reshape_view(shapes[k]);
        }
    };

    // Debug: VKOP_NAN_SCAN=1 synchronizes after every concurrent level and
    // scans each node's output tensors for NaN/Inf, printing the first node
    // (name + op idx + level) that produces a non-finite value. Slow (forces
    // a full GPU stall per level) but pinpoints where NaN first appears.
    const char *nan_scan_env = std::getenv("VKOP_NAN_SCAN");
    bool nan_scan = nan_scan_env && nan_scan_env[0] == '1';

    if (nan_scan) {
        return run_nan_scan(start, apply_recorded_input_views);
    }

    // Debug: VKOP_LEVEL_STAT=1 submits per-level (with a CPU wait after each
    // level) and prints min/max/mean/nonzero-count for every node's first fp
    // output, to bisect which level the numerics diverge at. Slow (full GPU
    // stall per level). VKOP_LEVEL_STAT=Lo,Hi restricts output to levels in
    // [Lo,Hi).
    const char *lstat_env = std::getenv("VKOP_LEVEL_STAT");
    bool level_stat = lstat_env && lstat_env[0] == '1';
    size_t lstat_lo = 0, lstat_hi = SIZE_MAX;
    if (lstat_env && std::strchr(lstat_env, ',')) {
        size_t lo = 0, hi = 0;
        if (std::sscanf(lstat_env, "%zu,%zu", &lo, &hi) == 2) {
            lstat_lo = lo;
            lstat_hi = hi;
            level_stat = true;
        }
    }
    if (level_stat) {
        return run_level_stat(start, apply_recorded_input_views, lstat_lo,
                              lstat_hi);
    }

    std::vector<std::shared_ptr<VulkanCommandBuffer>> last_commands(
        vkop::kInflight);

    // Submission strategy. The graph is submitted ONE LEVEL AT A TIME: each
    // level's command buffers go into their own vkQueueSubmit call, and every
    // command in level N waits (via timeline semaphore) on the commands in
    // level N-1 that produced its inputs (direct data deps) — plus, as an
    // anti-aliasing barrier, on ALL of level N-1's commands.
    //
    // Why not one big vkQueueSubmit for the whole graph (the old strategy):
    // outshape_tensor_map recycles a Tensor (and its backing VkBuffer) the
    // moment its ref_cnt hits 0 during build — i.e. when its last TOPOLOGICAL
    // consumer is processed. An unrelated producer C at a later level can then
    // grab that recycled buffer as its output. C and the last reader B share
    // the SAME VkBuffer but may have no data-dependency edge between them, so
    // the GPU could schedule C's write while B still reads it. On this driver
    // a single vkQueueSubmit carrying thousands of command buffers with
    // timeline-semaphore waits also produced all-zero outputs (the waits were
    // not honored correctly); splitting per-level restored correct results.
    //
    // No deadlock risk from multiple submits on a single queue: each level's
    // commands only wait on EARLIER levels' signal semaphores (deps + the
    // previous-level barrier), never on a later submit, so submits resolve in
    // order. Intra-level parallelism is preserved within each submit.
    //
    // VKOP_LEVEL_SYNC=1 forces a CPU wait+reset after every level (NANSCAN-
    // style, without the NaN scan) for debugging; the default (0/2) just waits
    // for the final level at the end.
    const char *lsync_env = std::getenv("VKOP_LEVEL_SYNC");
    int level_sync = lsync_env ? std::atoi(lsync_env) : 0;
    bool per_level_wait = (level_sync == 1);
    // VKOP_NO_ALIAS_BARRIER=1 drops the anti-aliasing prev-level wait (see
    // below), keeping ONLY true data-dependency waits. The barrier was added
    // as a belt-and-suspenders guard against the outshape_tensor_map buffer-
    // recycling race (a later producer reusing a recycled VkBuffer that an
    // earlier reader still needs, with no data-dep edge). Measurement shows
    // the data-dep waits alone preserve correctness on this graph: 12-round
    // decode (Hello! How can I assist you today) + 34/34 BufferRankTest pass
    // with the barrier off, and submit drops ~237ms (~15% per-round: 1067→912ms
    // on a loaded machine). The barrier's per-level all-prev-level timeline
    // semaphore waits are a real submit-cost contributor on Intel ANV. Kept
    // gated (default off) because the recycling race is graph-dependent: a
    // graph where a non-data-dependent producer/reader share a recycled
    // buffer would still need it. Enable for the validated LLM decode path.
    bool no_alias_barrier = !activation_reuse &&
                            std::getenv("VKOP_NO_ALIAS_BARRIER") != nullptr;

    // VKOP_RUN_PROFILE=1 splits Run() wall time into record (onExecute) vs
    // submit (vkQueueSubmit) vs gpu-wait, printed once per Run() call. Used to
    // quantify the per-round bottleneck: every op is re-recorded each round and
    // each level gets its own vkQueueSubmit (unfused; graph-submit mode batches
    // them). The 2026-10 llm.vkopbin fused graph is 683 ops / 439 levels.
    const char *rp_env = std::getenv("VKOP_RUN_PROFILE");
    bool run_profile = rp_env && rp_env[0] == '1';
    double prof_record_ms = 0.0, prof_submit_ms = 0.0, prof_onexec_ms = 0.0;
    int prof_nlevels = 0, prof_nops = 0;

    // VKOP_OPPROF=1 accumulates per-op-type onExecute wall time + call count
    // across the Run(), printed once at Run() end. Reveals which op types
    // actually dominate the onExecute (record) cost (vs just being "dynamic"
    // in the replay sense — a dynamic fp16 MatMul re-records in ~0, an int64
    // Gather stalls ~1ms). Static (so not cleared across rounds within a Run);
    // the caller sees the per-Run accumulation.
    const char *opp_env = std::getenv("VKOP_OPPROF");
    bool opprof = opp_env && opp_env[0] == '1';
    static std::map<std::string, std::pair<double, int>> op_type_time_count;
    if (opprof)
        op_type_time_count.clear();
    // Per-op-type readback counter: which op types trigger a synchronous
    // copyToCPU (and thus force a per-level submit).
    static std::map<std::string, int> op_type_readback_count;
    if (opprof)
        op_type_readback_count.clear();

    std::vector<std::shared_ptr<VulkanCommandBuffer>> prev_level_cmds;
    size_t last_level_index = level_node_indices_.size() - 1;

    // [DEBUG] count levels that contain a synchronous readback (detected via
    // the queue submit counter advancing during onExecute recording). Each
    // readback level's copyToCPU does its own cmd.submit+wait on queue0,
    // relying on single-queue FIFO ordering to see the producer's submitted
    // work — so a readback level forces a per-level submit point. Printed by
    // VKOP_BATCH_DBG / rbprof. Batching (VKOP_BATCH_LEVELS) was tried and found
    // net-neutral: readback levels can't be batched with their pending
    // producers, so the submits just move to a pre-flush. The count is small
    // now (2026-10 llm.vkopbin: 2/439 prefill, 0/439 decode) since the shape-
    // meta chain is folded at build time.
    int n_readback_levels = 0;
    int n_total_levels = static_cast<int>(level_node_indices_.size());
    bool batch_dbg = std::getenv("VKOP_BATCH_DBG");
    auto queue0 = dev->getComputeQueue(0);
    // [BATCH-PROF] fine-grained record split to find the non-onexec overhead.
    double prof_reshape_ms = 0, prof_addwait_ms = 0, prof_buildsi_ms = 0;
    // prof_preflush_ms stays 0 without batching; retained in the runprof line
    // so a future re-enable of VKOP_BATCH_LEVELS reports it without format
    // churn.
    double prof_preflush_ms = 0;
    // -------------------------------------------------------------------
    // Batch submit: accumulate BATCH_LEVELS levels' VkSubmitInfo into one
    // vkQueueSubmit call. Each VkSubmitInfo already carries its timeline-
    // semaphore waits to earlier producers; submitting N VkSubmitInfos in a
    // single vkQueueSubmit is equivalent to N separate submits w.r.t. queue
    // ordering and timeline semantics (the waits honor cross-item signal).
    // This collapses the 815×~0.24ms host-side submit floor to ~13× (for
    // BATCH_LEVELS=64). See doc/submit-bottleneck.md for why per-level submit
    // was initially chosen; this change preserves correctness by keeping a
    // forced flush on any readback level (the copyToCPU inside onExecute does
    // its own queue submit and must see its producer work already submitted).
    // Gated by VKOP_BATCH_LEVELS=N. Default BATCH_LEVELS=16. Setting N=1 is
    // identical to the old per-level behavior. Setting N=0 flushes every
    // level (debug).
    int batch_levels = 0; // default OFF: Apple driver does not honor timeline
                          // waits across VkSubmitInfo array items within a
                          // single vkQueueSubmit (every batch > 1 level
                          // produces wrong outputs). Re-enable on platforms
                          // where the driver correctly chains timeline across
                          // array items (Linux/Windows).
    if (const char *bl = std::getenv("VKOP_BATCH_LEVELS")) {
        batch_levels = std::atoi(bl);
        if (batch_levels < 0)
            batch_levels = 0;
    }
    std::vector<std::vector<VkSubmitInfo>> batched_sis(vkop::kInflight);
    int levels_since_flush = 0;
    // -------------------------------------------------------------------
    // level_readback_ records, per level, whether round 0 saw a sync readback.
    // Populated on round 0 (sees it empty) and read by rbprof/opprof on later
    // rounds. Kept across the session (cleared only by invalidate_replay).
    bool readback_learned = !level_readback_.empty();
    if (!readback_learned) {
        level_readback_.assign(level_node_indices_.size(), false);
    }

    // -------------------------------------------------------------------
    // Graph submit (VKOP_GRAPH_SUBMIT): record every level's ops into ONE
    // shared command buffer and submit once per segment, instead of one
    // vkQueueSubmit per level. Measured on MoltenVK, a vkQueueSubmit costs
    // ~0.31ms of fixed driver time almost regardless of its contents, so the
    // 981 per-level submits of the Qwen3-8B decode graph are ~324ms of the
    // ~365ms steady-state round (folding the same 981 VkSubmitInfos into ONE
    // call measured 22-26ms — the cost is the call count, not the payload).
    // The ordering that used to come from the per-op timeline-semaphore chain
    // is provided instead by (a) a full pipeline barrier at each level boundary
    // inside the recording, and (b) the same timeline chain kept BETWEEN
    // segments — the only submit shape Apple's driver honors a timeline wait
    // in (a wait on a non-first VkSubmitInfo array item is silently ignored).
    //
    // Readback levels become segment boundaries: Tensor::copyToCPU issues its
    // own submit+wait and must see its producers already submitted. They are
    // located exactly, at the moment of the readback, through
    // VulkanCommandBuffer::pre_readback_hook — not predicted from a learned
    // map, which is phase-specific and would read stale data on a wrong guess.
    // The map is mostly empty now: the int64 shape-meta chain is gone (the
    // converter's host_shape pass folds every Reshape target, and the host-
    // authoritative metadata inputs make the survivors' copyToCPU a free
    // early-return). Measured on llm.vkopbin (683 nodes / 439 levels, text
    // prompt, 2026-10): prefill 2/439 readback levels (NonZero + the rotary
    // int64->fp32 Cast), decode 0/439.
    // Graph submit is ON by default: on MoltenVK a per-level vkQueueSubmit
    // costs ~0.24 ms of driver overhead, so that measurement's 981-level
    // Qwen3-8B decode graph spent ~232 ms/round submitting and only ~16 ms
    // computing. Set
    // VKOP_GRAPH_SUBMIT=0 to fall back to the per-level path (e.g. when
    // bisecting a correctness issue against the pre-graph behaviour).
    const char *gs_env = std::getenv("VKOP_GRAPH_SUBMIT");
    // Every segment is submitted to queue0 regardless of how many compute
    // queues the device exposes: a segment's ops are packed into one command
    // buffer and ordered by pipeline barriers, which requires them to share a
    // queue. The per-level path's lane spread is unavailable here, but the
    // level's ops are already recorded in order and the graph's parallelism is
    // intra-level anyway.
    bool graph_mode = activation_reuse || !(gs_env && gs_env[0] == '0');
    if (graph_mode && replay_mode_) {
        // A recording shared with other ops cannot be cached per op, and replay
        // buys nothing here: record is ~18ms/round against the ~324ms of submit
        // this mode removes.
        for (auto &op : node_ops_)
            op->enable_replay(false);
        replay_mode_ = false;
    }
    // Levels per segment (VKOP_GRAPH_SEGMENT=N). The default 64 splits the
    // 981-level decode graph into 16 segments, which measured fastest: one
    // segment for the whole round is slower because the single command buffer
    // serializes the tail of the round, and N=1 degenerates to the per-level
    // submit path. Readback levels still force a boundary regardless of this
    // cap. Any non-positive value (0 or negative) is clamped to 64, because
    // graph_segment=0 would collapse every level into one segment AND break
    // the est_seg ceiling division ((N + 0 - 1) / 0), and negative values are
    // nonsensical. A one-shot warning is emitted so the operator knows their
    // setting was overridden, rather than silently doing something unexpected.
    static bool gs_warned = false;
    int graph_segment = graph_segment_hint_ > 0 ? graph_segment_hint_ : 64;
    if (const char *gse = std::getenv("VKOP_GRAPH_SEGMENT")) {
        graph_segment = std::atoi(gse);
        if (graph_segment <= 0) {
            graph_segment = 64;
            if (!gs_warned) {
                fprintf(stderr,
                        "[graph] VKOP_GRAPH_SEGMENT must be positive, got %d; "
                        "clamped to default 64\n",
                        std::atoi(gse));
                gs_warned = true;
            }
        }
    }
    // Skip all intra-segment vkCmdPipelineBarrier calls. On MoltenVK / Apple
    // GPUs, dispatches within one compute encoder are strictly ordered by
    // command order — no explicit memory barrier is needed for write→read
    // between adjacent dispatches (they write different SSBOs anyway). The
    // saving is small on this machine — measured 2026-10-06 on GLM-Edge with
    // the split-K GEMV in place: -1.6% (0.7ms) per decode token for fp16
    // weights and within noise for int8, with bit-identical token streams
    // (an earlier "~100ms" note here predates split-K, when the round was
    // 2.5x longer). Still OFF by default to keep the code portable to
    // non-Metal backends, where intra-encoder ordering is not guaranteed.
    bool graph_no_barrier = false;
    if (const char *gnb = std::getenv("VKOP_GRAPH_NO_BARRIER"))
        graph_no_barrier = gnb[0] == '1';
    // Activation reuse hands a buffer freed at level L to a writer at a later
    // level of the same recording; the level barrier is what orders the two.
    if (activation_reuse) graph_no_barrier = false;

    // Secondary-command-buffer submit shape (VKOP_SEC_CMD=1).
    //
    // MoltenVK charges ~0.16ms per SUBMITTED command buffer, so the per-segment
    // submit cost scales with how many segments a round has, not with whether
    // their recordings were reused: 375 segments ~60ms, 6 ~0.07ms. A secondary
    // command buffer is never submitted on its own -- a primary executes it via
    // vkCmdExecuteCommands and stays EXECUTABLE after doing so, so the same
    // recording can be re-executed from a fresh primary every round. That keeps
    // segment replay's one-level-per-segment granularity (the only split that
    // is correct today, see the corruption note below) while the round costs
    // ONE vkQueueSubmit, which is what graph mode's coarse segments were only
    // achieving by packing levels.
    bool sec_cmd = false;
    if (graph_mode && !activation_reuse && !dgc_on) {
        if (const char *sc = std::getenv("VKOP_SEC_CMD"))
            sec_cmd = sc[0] == '1';
    }

    // Segment-level replay (VKOP_SEGMENT_REPLAY=1). Off by default.
    // 仅当 graph_mode 开时有效. 与 Operator 级 replay_mode_ 互不干扰.
    bool seg_replay = false;
    const bool seg_trace = std::getenv("VKOP_SEG_TRACE") != nullptr;
    // Per-node probes, read once per Run() rather than once per node (tests
    // toggle VKOP_NODE_DUMP between runs, so not once per process).
    const bool shape_trace = std::getenv("VKOP_SHAPE_TRACE") != nullptr;
    const bool node_dump = std::getenv("VKOP_NODE_DUMP") != nullptr;
    const bool node_dump_in = std::getenv("VKOP_NODE_DUMP_IN") != nullptr;
    if (graph_mode && !dgc_on) {
        if (const char *sr = std::getenv("VKOP_SEGMENT_REPLAY")) {
            seg_replay = sr[0] == '1';
            if (const char *sw = std::getenv("VKOP_SEGMENT_REPLAY_WARMUP")) {
                int w = std::atoi(sw);
                if (w > 0) segment_replay_warmup_ = w;
            }
        }
        if (const char *sn = std::getenv("VKOP_SEG_NO_REPLAY")) {
            if (sn[0] != '\0') {
                seg_no_replay_substrs_ =
                    std::make_unique<std::vector<std::string>>();
                const char *p = sn;
                while (*p != '\0') {
                    const char *q = std::strchr(p, ',');
                    size_t len =
                        q ? static_cast<size_t>(q - p) : std::strlen(p);
                    if (len > 0)
                        seg_no_replay_substrs_->emplace_back(p, len);
                    if (!q)
                        break;
                    p = q + 1;
                }
                if (seg_no_replay_substrs_->empty())
                    seg_no_replay_substrs_.reset();
            }
        }
    }
    segment_replay_enabled_ = seg_replay;

    // Per-op fingerprint collection stays OFF under segment replay. An
    // earlier design enabled replay_enabled_ here so each op would fill
    // fp_passes_ for a segment-level fingerprint comparison; that comparison
    // is gone (replay is classified per level by op type -- see the segment
    // replay 预判 comment below) and current_fingerprint()/recorded_passes()
    // have no caller on this path, so the flag only paid for a per-dispatch
    // pc copy + handle walk with zero readers. The flag still exists for the
    // opt-in per-op cache (VKOP_REPLAY=1 with VKOP_GRAPH_SUBMIT=0), whose
    // onExecute state machine is the only remaining fingerprint consumer.

    // graph_cmds_ 是 Runtime 成员变量 (runtime.hpp), 跨轮持久化.
    //   - replay 关闭: 保留 VkCommandBuffer + timeline semaphore 对象, 每轮
    //     graph_open 里 reset + begin 重新录制. 以前这里每轮 clear(), 每个
    //     segment 都要 vkAllocateCommandBuffers + vkCreateSemaphore (MoltenVK
    //     上是 MTLSharedEvent) 再在下一轮销毁. 上一轮的 tail wait 已经等完
    //     所有用过的 segment, 所以复用时它们都不在 pending 状态.
    //   - replay 开启 & 稳定: 保留, 跨轮复用 buffer 内容
    //   - replay 开启 & 不稳定/miss: 预判分支里 clear (见 segment 预判)
    // graph_cmds_ 可能比本轮用到的多 (prefill/decode 段数不同), 本轮实际
    // 用到的是前 graph_next_seg 个, tail wait 和统计只看这一段.
    std::shared_ptr<VulkanCommandBuffer> graph_seg; // the open segment, or null
    size_t graph_next_seg = 0;  // next free slot in graph_cmds_
    size_t graph_seg_start = 0; // level_idx the open segment started at
    // level_idx the Runtime is currently executing. The readback hook needs it
    // because a readback SPLITS a segment mid-level: the piece after the split
    // belongs to the same level, and if it were opened at graph_seg_start the
    // next round's planned range for that ordinal would not describe what the
    // recording actually covers (measured: with VKOP_SEG_PACK>1 the split made
    // every later ordinal's recording lag its plan, the replay round replayed
    // the wrong levels, and decode froze at one token).
    size_t graph_cur_level = 0;
    uint64_t graph_prev_val = 0;
    VkSemaphore graph_prev_sem = VK_NULL_HANDLE;
    int graph_op_idx = -1;   // node currently inside onExecute
    int graph_readbacks = 0; // readback-hook firings this Run()
    // One persistent command buffer per segment ordinal so rounds reuse the
    // pool slots, and so the readback hook always opens a *distinct* buffer: a
    // VkSubmitInfo may not wait on the semaphore it signals.
    auto graph_open = [&](size_t level_idx) {
        if (graph_next_seg >= graph_cmds_.size()) {
            // id 0, not the segment ordinal: the id picks a command pool and
            // VulkanCommandPool keeps one pool per compute QUEUE FAMILY. Every
            // segment is submitted on queue0, so every buffer must come from
            // queue0's family. A device with a dedicated compute family (NVIDIA
            // exposes family 0 = G+C+T and family 2 = C+T) otherwise records
            // odd segments into family 2's pool and submits them on a family 0
            // queue -- a VUID-vkQueueSubmit-pCommandBuffers-00074 violation that
            // takes the driver down in vkQueueSubmit.
            graph_cmds_.push_back(std::make_shared<VulkanCommandBuffer>(
                m_cmdpool_, 0, sec_cmd));
        }
        graph_seg = graph_cmds_[graph_next_seg++];
        // DGC execute forbids SIMULTANEOUS_USE (VUID 11143), so under DGC the
        // segment is a plain ONE_TIME_SUBMIT primary and is reset at round tail.
        graph_seg->set_replayable(!dgc_on);
        graph_seg->clearWaits();
        graph_seg->begin();
        if (activation_reuse) graph_seg->fullMemoryBarrier();
        // A page-in copy submitted during the seam must finish before this
        // segment's first dispatch reads the band it moved. The signal is
        // registered by the level hook and cleared at the end of that level.
        if (!seam_wait_applied_ && !pending_level_waits_.empty()) {
            for (const auto &w : pending_level_waits_) {
                graph_seg->addWait(w.semaphore, w.value);
            }
            seam_wait_applied_ = true;
        }
        graph_seg_start = level_idx;
        if (seg_trace)
            std::fprintf(stderr, "[seg-open] ord=%zu lvl=%zu\n",
                         graph_next_seg - 1, level_idx);
    };
    // segment replay 用: 每 segment 覆盖的 op indices, graph_submit 时聚合 fp.
    // 必须在 graph_submit lambda 之前声明, 让 [&] 能捕获到.
    std::vector<std::vector<int>> seg_op_indices_curr;
    seg_op_indices_curr.push_back({});  // 第 0 段

    // The bindings a segment's recording baked in, collected while it records.
    // An identity is (root VkBuffer, window offset, window size) — the exact
    // bytes the recorded descriptor offset / BDA address point at:
    //    buffer_info_.offset = abs_offset(), BDA addr = parent + range_offset_,
    // so a sub-range view that slides inside an unchanged parent allocation
    // (KV cache growing one row per round) invalidates the recording while the
    // root handle stays put.
    //
    // INPUTS AND OUTPUTS both: a recorded write bakes its destination exactly
    // like a read bakes its source (Transpose's BDA fast path puts out_addr in
    // its PC; every op's descriptor set names its output buffer). A recycled
    // output buffer means the replay writes into a dead allocation while the
    // live output tensor never advances — measured as /Transpose_4's output
    // freezing at the previous round's value while its input stayed fresh.
    //
    // Shapes are NOT part of the identity; see the header for why getShape()
    // here only produced false positives.
    //
    // Collected here (during recording) rather than in a pre-pass, because the
    // tensors are only guaranteed to hold their round's buffers once the
    // producing levels have run.
    auto note_one_buffer = [&](std::set<SegmentBinding> &ids,
                               const std::shared_ptr<core::ITensor> &t) {
        if (!t) return;
        auto res = t->gpu_buffer();
        if (!res || res->getResourceType() != ResourceType::VK_BUFFER) return;
        auto vb = std::dynamic_pointer_cast<VulkanBuffer>(res);
        if (!vb) return;
        ids.insert({reinterpret_cast<uint64_t>(vb->getBuffer()),
                    (uint64_t)vb->abs_offset(), (uint64_t)vb->getSize()});
    };
    auto note_segment_buffers = [&](std::set<SegmentBinding> &ids,
                                    const std::vector<int> &op_indices) {
        for (int op_idx : op_indices) {
            for (auto &t : node_input_tensors_[op_idx]) note_one_buffer(ids, t);
            for (auto &t : node_output_tensors_[op_idx]) note_one_buffer(ids, t);
        }
    };

    // ------------------------------------------------------------------
    // Segment submit batching (VKOP_SEG_BATCH=N, default on for N=32).
    //
    // Every segment used to cost its own vkQueueSubmit — 384 of them per
    // decode round, 3.2 ms of driver call overhead for ~13 ms of GPU work.
    // The segments are already ordered by a timeline-semaphore chain (each
    // waits on the previous one's signal), and Vulkan guarantees that N
    // VkSubmitInfos passed to ONE vkQueueSubmit execute in array order with
    // their cross-item timeline waits honoured. So batching them does not
    // change the ordering contract at all: it is the same chain, submitted
    // fewer times.
    //
    // This is deliberately NOT the same thing as packing several levels into
    // one command buffer (which corrupts decode — see the segment-split note
    // above). Each segment keeps its own VkCommandBuffer and its own waits;
    // only the submit CALL is shared.
    //
    // A batch must be flushed before its command buffers can be touched
    // again, so the flush points are the readback hook (a copyToCPU issues its
    // own submit and must see its producers submitted first), and the end of
    // the round. VKOP_SEG_BATCH=1 restores one submit per segment (the
    // historical path) for bisecting.
    int seg_batch = 32;
    if (const char *sb = std::getenv("VKOP_SEG_BATCH")) {
        seg_batch = std::atoi(sb);
        if (seg_batch < 1) seg_batch = 1;
    }
    // ...but a batch also flushes once it holds this many recorded ops
    // (VKOP_SEG_BATCH_OPS, 0 = count-only). The count cap was sized for
    // one-level segments (~2 ops each, 384 per decode round). Graph mode's
    // default segments are coarse -- 7 of ~100 ops on Qwen3-VL-2B -- so a
    // 32-segment batch held the WHOLE round until recording finished and the
    // GPU sat idle for the ~2 ms of record. Flushing a coarse segment as soon
    // as it closes overlaps the rest of the recording with its execution:
    // decode 16.3 -> 13.9 ms/token on M5 Max, identical tokens. Fine-grained
    // segments still coalesce (~16 per submit at the default).
    int seg_batch_ops_cap = 32;
    if (const char *sbo = std::getenv("VKOP_SEG_BATCH_OPS")) {
        seg_batch_ops_cap = std::max(0, std::atoi(sbo));
    }
    // VKOP_SEG_TIME=1: CPU-wait every submission right after recording it and
    // print that submission's own GPU time. This serializes the round (each
    // flush waits for its own work), so the end-to-end number it prints is much
    // worse than a normal round -- but each [segt] line is the real GPU time of
    // the levels that submission carries, which is exactly what the record /
    // submit / drain split cannot attribute (there submit-blocking and the tail
    // wait are just where the CPU happens to sit while the GPU works).
    // Combine with VKOP_GRAPH_SEGMENT=1 to get one line per level. An explicit
    // VKOP_SEG_TIME=0 is OFF, matching every other VKOP_* switch.
    const char *seg_time_env = std::getenv("VKOP_SEG_TIME");
    const bool seg_time_probe =
        seg_time_env != nullptr && seg_time_env[0] != '\0' &&
        !(seg_time_env[0] == '0' && seg_time_env[1] == '\0');
    int graph_seg_ops = 0;  // ops recorded into the open segment
    int seg_batch_ops = 0;  // ops held by the unflushed batch
    std::vector<VkSubmitInfo> seg_batch_sis;
    std::vector<std::shared_ptr<VulkanCommandBuffer>> seg_batch_cmds;
    seg_batch_sis.reserve(static_cast<size_t>(seg_batch));
    seg_batch_cmds.reserve(static_cast<size_t>(seg_batch));
    // --- Bounded in-flight submissions ---------------------------------------
    // How many submissions the GPU may have queued ahead of the host. With
    // timeline semaphores the cap is enforced on each segment's signal value
    // (see flush_seg_batch). A device without them has no host-visible value to
    // wait on, so the same cap is enforced by a ring of submit fences: every
    // submission takes the next slot, and a slot whose fence is still pending
    // from an earlier submission is waited before reuse. That bounds the queue
    // depth, and it is also what makes a recycled recording legal to re-record,
    // because its previous submission has provably finished.
    //
    // Default 4 (VKOP_GRAPH_MAX_INFLIGHT overrides, 0 means "no cap"): deep
    // enough that the queue is never the bottleneck, shallow enough to bound
    // the memory one queued segment holds.
    //
    // On a device without timeline semaphores 0 cannot be honoured. There the
    // ring is not just a throttle: it is what makes this round's submissions
    // individually waitable. Every submission arms a slot and hands its fence to
    // the recordings it carries (setSubmitFence); the round-end tail then waits
    // the live slots, and a recycled recording is re-recorded only after its
    // slot signalled. Without a ring a graph segment is submitted with no fence
    // at all, so the tail wait degrades to vkDeviceWaitIdle -- every queue, not
    // this round -- and the queue depth goes back to unbounded, which is exactly
    // the hazard the ring was introduced for (a deep queue of long segments
    // trips a GPU watchdog). So 0 falls back to the depth an unset variable gets
    // on such a device and says so once: silently clamping would turn a mistyped
    // knob into an unexplained queue depth, and honouring it would give back
    // both the bound and the per-round wait.
    const bool has_timeline = dev->is_support_timeline_semaphore();
    constexpr int kNoTimelineRingDepth = 4;
    int inflight_cap = 0;
    if (const char *ic_env = std::getenv("VKOP_GRAPH_MAX_INFLIGHT")) {
        inflight_cap = std::max(0, std::atoi(ic_env));
        if (!has_timeline && inflight_cap == 0) {
            inflight_cap = kNoTimelineRingDepth;
            static bool inflight_zero_noted = false;
            if (!inflight_zero_noted) {
                inflight_zero_noted = true;
                std::fprintf(
                    stderr,
                    "[graph] VKOP_GRAPH_MAX_INFLIGHT=0 cannot disable the "
                    "submit-fence ring without timeline semaphores; using %d\n",
                    kNoTimelineRingDepth);
            }
        }
    } else if (!has_timeline) {
        inflight_cap = kNoTimelineRingDepth;
    }
    // A device without timeline semaphores hands a level's completion to no
    // signal value at all, so the per-op path's per-level submits chain only
    // through the queue itself -- and the driver the note above describes
    // executes such a chain wrongly (all-zero outputs). Waiting each level
    // before the host records the next is then not a debug option but the only
    // correct form of that path; it is the same wait VKOP_LEVEL_SYNC=1 makes by
    // hand. Measured on a Redmi K40 (Adreno 650): the unwaited per-op path
    // answers token 18137 where the graph path and the waited per-op path both
    // answer 108386 for the same prompt. The graph path needs nothing: its
    // segment submits are covered by the fence ring above.
    if (!has_timeline && !graph_mode && !per_level_wait) {
        per_level_wait = true;
        static bool level_wait_noted = false;
        if (!level_wait_noted) {
            level_wait_noted = true;
            std::fprintf(stderr,
                         "[level] per-level CPU wait forced: no timeline "
                         "semaphore on the per-op path\n");
        }
    }
    std::vector<VkFence> fence_slots;
    std::vector<char> fence_live;
    size_t fence_next = 0;
    std::vector<std::shared_ptr<VulkanCommandBuffer>> cmds_inflight;
    if (!has_timeline && inflight_cap > 0) {
        fence_slots.assign(static_cast<size_t>(inflight_cap), VK_NULL_HANDLE);
        fence_live.assign(static_cast<size_t>(inflight_cap), 0);
        for (auto &f : fence_slots) {
            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            if (vkCreateFence(dev->getLogicalDevice(), &fci, nullptr, &f) !=
                VK_SUCCESS) {
                throw std::runtime_error("Failed to create submit fence!");
            }
        }
        cmds_inflight.reserve(static_cast<size_t>(inflight_cap));
    }
    // Destroyed on every way out of Run(), including a mid-round throw.
    struct FenceSlotGuard {
        std::shared_ptr<VulkanDevice> dev;
        std::vector<VkFence> &slots;
        std::vector<char> &live;
        ~FenceSlotGuard() {
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i] == VK_NULL_HANDLE) continue;
                // A fence may only be destroyed once the submission it belongs
                // to has finished (VUID-vkDestroyFence-fence-01120). On the
                // normal path every slot was reaped already; a throw can leave
                // one in flight, so give it a bounded chance to land rather
                // than destroying a live fence (a lost device returns here
                // immediately).
                if (live[i]) {
                    vkWaitForFences(dev->getLogicalDevice(), 1, &slots[i],
                                    VK_TRUE, 1000ull * 1000ull * 1000ull);
                }
                vkDestroyFence(dev->getLogicalDevice(), slots[i], nullptr);
            }
        }
    } fence_guard{dev, fence_slots, fence_live};
    // Next ring slot, waited first when it still holds an earlier submission.
    // VK_NULL_HANDLE means "no fence" (timeline device, or the cap is off) and
    // the caller then submits exactly as before. The slot is only marked live
    // by arm_submit_fence() after vkQueueSubmit returns, so a submit that
    // throws cannot leave the round-end reap waiting on a fence that will
    // never signal.
    size_t fence_arm_slot = 0;
    auto next_submit_fence = [&]() -> VkFence {
        if (fence_slots.empty()) return VK_NULL_HANDLE;
        const size_t slot = fence_next;
        VkFence f = fence_slots[slot];
        if (fence_live[slot]) {
            VkResult wres = vkWaitForFences(dev->getLogicalDevice(), 1, &f,
                                            VK_TRUE, UINT64_MAX);
            if (wres != VK_SUCCESS) {
                std::fprintf(stderr, "fence ret %d\n",
                             static_cast<int>(wres));
                throw std::runtime_error("Failed to wait for submit fence!");
            }
            fence_live[slot] = 0;
        }
        if (vkResetFences(dev->getLogicalDevice(), 1, &f) != VK_SUCCESS) {
            throw std::runtime_error("Failed to reset submit fence!");
        }
        fence_arm_slot = slot;
        fence_next = (fence_next + 1) % fence_slots.size();
        return f;
    };
    auto arm_submit_fence = [&](VkFence f) {
        if (f != VK_NULL_HANDLE && fence_arm_slot < fence_live.size()) {
            fence_live[fence_arm_slot] = 1;
        }
    };
    // Track a single-recording submission (the sec_cmd path submits one primary
    // per chunk) so the same cap bounds those too.
    auto note_cmd_inflight =
        [&](const std::shared_ptr<VulkanCommandBuffer> &c) {
            if (inflight_cap <= 0 || has_timeline) return;
            cmds_inflight.push_back(c);
            while (static_cast<int>(cmds_inflight.size()) > inflight_cap) {
                cmds_inflight.front()->wait();
                cmds_inflight.erase(cmds_inflight.begin());
            }
        };

    // Submit the per-op path's accumulated batch. All lanes of one flush share a
    // single ring fence (a fence signals once every submission referencing it
    // has completed), and every recording in that flush is handed that fence, so
    // the per-level wait -- and the round-end recycle -- wait the work that was
    // actually submitted instead of the whole device. Defined here, after the
    // ring, because it is the ring slot that gives the batch its completion
    // signal; VK_NULL_HANDLE (timeline device, or cap 0) submits as before.
    auto flush_batched = [&](std::vector<std::vector<VkSubmitInfo>> &bsis,
                             int nlanes,
                             const std::vector<std::shared_ptr<VulkanCommandBuffer>>
                                 &cmds) {
        bool any = false;
        for (int ci = 0; ci < nlanes; ci++) {
            any = any || !bsis[ci].empty();
        }
        if (!any) return;
        VkFence batch_fence = next_submit_fence();
        for (int ci = 0; ci < nlanes; ci++) {
            if (bsis[ci].empty()) continue;
            if (batch_fence == VK_NULL_HANDLE) {
                VulkanCommandBuffer::submit(dev->getComputeQueue(ci), bsis[ci]);
            } else {
                VulkanCommandBuffer::submit(dev->getComputeQueue(ci), bsis[ci],
                                            batch_fence);
            }
            bsis[ci].clear();
        }
        if (batch_fence != VK_NULL_HANDLE) {
            arm_submit_fence(batch_fence);
            for (auto &c : cmds) c->setSubmitFence(batch_fence);
        }
    };

    // --- VKOP_SEC_CMD state --------------------------------------------------
    // Secondaries closed this round but not yet attached to a primary, and the
    // primaries recorded+submitted so far this round (one per readback
    // boundary, because a mid-round readback needs its producers already on the
    // queue and a secondary only reaches the queue through a primary).
    std::vector<VkCommandBuffer> sec_pending;
    std::vector<std::shared_ptr<VulkanCommandBuffer>> prims_this_round;
    // Close the accumulated secondaries into one primary and submit it. Cheap
    // per round: the primary's recording is just vkCmdExecuteCommands (the
    // memory dependency between segments was recorded as a trailing barrier
    // inside each secondary, so one call covers the whole round).
    // How many secondaries one vkCmdExecuteCommands may carry.
    //
    // Not the same knob as seg_batch (below), even though both are "how many
    // segments per submit": seg_batch tunes the DESCRIPTOR path, where N
    // segments are N VkSubmitInfos in one vkQueueSubmit; here N secondaries
    // ride in one vkCmdExecuteCommands inside one primary, and the whole point
    // of the secondary path is to keep that at ONE call. A small default here
    // would silently give that back (measured: 383 ViT segments at chunk=32
    // cost ~6 submits/round against 1).
    //
    // There is no limit worth respecting in the spec itself
    // (maxCommandBufferCount is enormous on every device seen), but the count
    // arrives as a uint32_t and a driver is free to reject an oversized array
    // -- and a whole 384-level decode round goes through ONE primary when
    // VKOP_SEC_CMD=1, so a driver with a lower internal ceiling would fail the
    // entire round on the first submit. Chunking keeps that from being a
    // cliff: each primary carries at most this many secondaries and the
    // primaries are submitted in order on the same queue, so the ordering the
    // round depends on is unchanged.
    //
    // The chunks are submitted back to back on queue0, which is what the
    // timeline chain already assumed; the barrier each secondary ends with
    // still orders it against the next one, across a chunk boundary too.
    //
    // Default 512: comfortably above any real round (a 384-level decode graph
    // packs to a handful of segments, and 383 unpacked ViT levels fit with
    // room to spare), so chunking costs nothing in the common case while still
    // bounding what one call carries. Chunking is NOT free -- each primary is
    // its own vkQueueSubmit, measured ~345ms vs ~270ms per ViT round at
    // chunk=1 -- so this must stay well above the segment count, not merely
    // above some spec minimum.
    size_t sec_cmd_chunk = 512;
    if (const char *sc_chunk = std::getenv("VKOP_SEC_CHUNK")) {
        const long v = std::strtol(sc_chunk, nullptr, 10);
        if (v > 0) sec_cmd_chunk = static_cast<size_t>(v);
    }
    auto commit_primaries = [&]() {
        if (sec_pending.empty())
            return;
        for (size_t off = 0; off < sec_pending.size();
             off += sec_cmd_chunk) {
            const size_t n =
                std::min(sec_cmd_chunk, sec_pending.size() - off);
            if (graph_prims_.size() <= prims_this_round.size()) {
                graph_prims_.push_back(
                    std::make_shared<VulkanCommandBuffer>(m_cmdpool_, 0));
            }
            auto prim = graph_prims_[prims_this_round.size()];
            // A recording recycled from an earlier round can still be pending on
            // the GPU there: the implicit reset in begin() would rewrite a
            // command buffer the driver is still executing.
            if (prim->fencePending()) prim->wait();
            prim->set_replayable(true);  // implicit reset + SIMULTANEOUS_USE
            prim->clearWaits();
            prim->begin();
            prim->execute_commands(
                std::vector<VkCommandBuffer>(sec_pending.begin() + off,
                                             sec_pending.begin() + off + n));
            prim->end();
            auto cp_t0 = run_profile ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
            prim->submit(queue0);
            note_cmd_inflight(prim);
            if (run_profile) {
                auto cp_t1 = std::chrono::steady_clock::now();
                prof_submit_ms += std::chrono::duration<double, std::milli>(
                                      cp_t1 - cp_t0)
                                      .count();
            }
            prims_this_round.push_back(prim);
        }
        sec_pending.clear();
    };
    // Flush the accumulated batch: one vkQueueSubmit for all of it.
    // VKOP_GRAPH_MAX_INFLIGHT=N: at most N submitted segments ahead of the
    // GPU. Every segment waits on its predecessor's timeline signal; Metal
    // counts that wait into the command buffer's execution time, so a deep
    // queue of long segments trips the GPU watchdog
    // (kIOGPUCommandBufferCallbackErrorTimeout -> VK_ERROR_DEVICE_LOST) even
    // when each segment's own work is short (MiniMax-H3 at 1080p). 0: no cap.
    int max_inflight = [] {
        const char *e = std::getenv("VKOP_GRAPH_MAX_INFLIGHT");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    // The cap throttles on each segment's host-visible signal value, which only
    // a timeline semaphore provides. A device without one enforces the same
    // VKOP_GRAPH_MAX_INFLIGHT through the submit-fence ring above instead (the
    // wait below would be vkWaitSemaphores over a binary semaphore, invalid,
    // and it crashed the round when tried), so this copy stays 0 there.
    if (max_inflight > 0 && !dev->is_support_timeline_semaphore()) {
        static bool inflight_gate_noted = false;
        if (!inflight_gate_noted) {
            inflight_gate_noted = true;
            std::fprintf(stderr,
                         "[graph] VKOP_GRAPH_MAX_INFLIGHT ignored: no timeline "
                         "semaphore\n");
        }
        max_inflight = 0;
    }
    std::deque<std::pair<VkSemaphore, uint64_t>> inflight;
    // A batched vkQueueSubmit puts every segment of the batch in flight at
    // once, so the cap has to bound the batch too.
    if (max_inflight > 0 && seg_batch > max_inflight) seg_batch = max_inflight;
    auto flush_seg_batch = [&]() {
        if (seg_batch_sis.empty()) return;
        if (max_inflight > 0) {
            for (auto &c : seg_batch_cmds)
                inflight.emplace_back(c->getSignalSemaphore(), c->getSignalValue());
        }
        VkFence batch_fence = next_submit_fence();
        if (batch_fence == VK_NULL_HANDLE) {
            VulkanCommandBuffer::submit(queue0, seg_batch_sis);
        } else {
            VulkanCommandBuffer::submit(queue0, seg_batch_sis, batch_fence);
            arm_submit_fence(batch_fence);
            // The segments in this batch now hold a completion signal of their
            // own: the round-end recycle waits that fence instead of the whole
            // device. Not done under the probe below, which waits and resets the
            // fence itself (a recording holding a reset fence would hang).
            if (!seg_time_probe) {
                for (auto &c : seg_batch_cmds) c->setSubmitFence(batch_fence);
            }
        }
        if (seg_time_probe) {
            auto st0 = std::chrono::steady_clock::now();
            if (batch_fence != VK_NULL_HANDLE) {
                vkWaitForFences(dev->getLogicalDevice(), 1, &batch_fence,
                                VK_TRUE, UINT64_MAX);
                vkResetFences(dev->getLogicalDevice(), 1, &batch_fence);
                for (size_t k = 0; k < fence_slots.size(); ++k) {
                    if (fence_slots[k] == batch_fence) fence_live[k] = 0;
                }
            } else {
                for (auto &c : seg_batch_cmds) c->wait();
            }
            auto st1 = std::chrono::steady_clock::now();
            const size_t nsegs = seg_batch_cmds.size();
            std::fprintf(stderr,
                         "[segt] ord=%zu..%zu segs=%zu ops=%d lvl<=%zu ms=%.2f\n",
                         graph_next_seg - nsegs, graph_next_seg - 1, nsegs,
                         seg_batch_ops, graph_cur_level,
                         std::chrono::duration<double, std::milli>(st1 - st0)
                             .count());
            // A fine batch (one or two ops) is only recorded to name the op that
            // ate the time, so print what it contains instead of making the
            // reader map ordinals back onto the graph by hand.
            if (seg_batch_ops <= 4) {
                std::string names;
                for (size_t l = graph_next_seg - nsegs;
                     l <= graph_cur_level && l < level_node_indices_.size() &&
                     names.size() < 200;
                     ++l)
                    for (int oi : level_node_indices_[l])
                        names += node_ops_[oi]->get_name() + " ";
                std::fprintf(stderr, "[segt-ops] %s\n", names.c_str());
            }
        }
        while (max_inflight > 0 &&
               static_cast<int>(inflight.size()) > max_inflight) {
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &inflight.front().first;
            wi.pValues = &inflight.front().second;
            vkWaitSemaphores(dev->getLogicalDevice(), &wi, UINT64_MAX);
            inflight.pop_front();
        }
        // Mirror what the per-segment submit() did after its call: the wait
        // lists are per-submission, so they must not leak into the next round.
        // Safe here because the batch is flushed before any of these buffers
        // is recorded into again.
        for (auto &c : seg_batch_cmds) {
            c->clearWaits();
        }
        seg_batch_sis.clear();
        seg_batch_cmds.clear();
        seg_batch_ops = 0;
    };

    // Close + submit the open segment, chaining it onto the previous segment's
    // timeline signal so the two are ordered on the queue.
    // 自动判断 skip_record: 如果当前 segment 在 segment_replay_hit_this_round_
    // 里标记为 hit, 就不再 end() (buffer 上轮已经 end 过了), 直接重建 timeline
    // 链并 submit 上轮录好的内容.
    auto graph_submit = [&]() {
        if (!graph_seg)
            return;
        size_t ord = graph_next_seg - 1;
        bool skip_record = seg_replay &&
                           ord < segment_replay_hit_this_round_.size() &&
                           segment_replay_hit_this_round_[ord];
        // 只有非 hit 段才更新 buffer 身份. hit 段的身份是上轮记下的.
        if (seg_replay && !skip_record) {
            if (segment_buf_ranges_.size() <= ord)
                segment_buf_ranges_.resize(ord + 1);
            segment_buf_ranges_[ord].clear();
            // Enumerate the segment's ops from its LEVEL RANGE, which is the
            // same source the replay-time identity check uses. Collecting them
            // as they execute (the previous approach) saw only the ops that
            // actually ran this round: a level that was already closed for the
            // segment boundary, or an op the recorder skipped, was missing from
            // the recorded set while still being checked at replay time -- so
            // the check reported a phantom "binding moved" every round and the
            // segment could never replay. Measured on the ViT tower: segment 2
            // recorded one op (/Mul) but was verified over its whole level,
            // which made /Range_2's input look like it had moved when its
            // buffer handle was byte-for-byte identical every round.
            std::vector<int> seg_ops;
            if (ord < seg_level_ranges_.size()) {
                for (size_t li = seg_level_ranges_[ord].first;
                     li < seg_level_ranges_[ord].second; ++li) {
                    for (int op_idx : level_node_indices_[li]) {
                        seg_ops.push_back(op_idx);
                    }
                }
            }
            if (seg_ops.empty()) seg_ops = seg_op_indices_curr[ord];
            note_segment_buffers(segment_buf_ranges_[ord], seg_ops);
        }
        if (!skip_record) {
            // A secondary's recording must end with the barrier that orders it
            // against the NEXT secondary in the primary: vkCmdExecuteCommands
            // gives no memory dependency between the buffers it chains, and the
            // primary records a single call for the whole round. Recording it
            // inside the segment costs nothing per round -- a replayed segment
            // already carries last round's trailing barrier.
            if (sec_cmd && !graph_no_barrier)
                graph_seg->pipelineBarrier();
            graph_seg->end();
        }
        if (sec_cmd) {
            sec_pending.push_back(graph_seg->get());
            graph_seg = nullptr;
            seg_op_indices_curr.push_back({});
            if (seg_trace)
                std::fprintf(
                    stderr, "[sec-seg] pending=%zu ord=%zu lvl=[%zu,%zu)\n",
                    sec_pending.size(), ord,
                    ord < seg_level_ranges_.size()
                        ? seg_level_ranges_[ord].first
                        : size_t(0),
                    ord < seg_level_ranges_.size()
                        ? seg_level_ranges_[ord].second
                        : size_t(0));
            return;
        }
        if (graph_prev_sem != VK_NULL_HANDLE)
            graph_seg->addWait(graph_prev_sem, graph_prev_val);
        auto gs_t0 = run_profile ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
        // buildSubmitInfo() reserves this segment's signal value and returns a
        // struct pointing into the command buffer's own vectors, so it has to
        // be flushed before that buffer is touched again — which the batch
        // bookkeeping below guarantees (a batch holds at most seg_batch
        // buffers, all of which stay untouched until the flush).
        seg_batch_sis.push_back(graph_seg->buildSubmitInfo());
        seg_batch_cmds.push_back(graph_seg);
        graph_prev_val = graph_seg->getSignalValue();
        graph_prev_sem = graph_seg->getSignalSemaphore();
        graph_seg = nullptr;
        seg_op_indices_curr.push_back({});  // 开下一段的空集合
        seg_batch_ops += graph_seg_ops;
        graph_seg_ops = 0;
        if (static_cast<int>(seg_batch_sis.size()) >= seg_batch ||
            (seg_batch_ops_cap > 0 && seg_batch_ops >= seg_batch_ops_cap)) {
            flush_seg_batch();
        }
        if (seg_trace && std::getenv("VKOP_SEG_TRACE_OPS")) {
            // which ops this submit carries, with a wall clock, to find the
            // command buffer the GPU watchdog killed
            std::string names;
            for (size_t li = graph_seg_start;
                 li <= graph_cur_level && li < level_node_indices_.size() &&
                 names.size() < 240; ++li)
                for (int oi : level_node_indices_[li])
                    names += node_ops_[oi]->get_name() + " ";
            std::fprintf(stderr, "[seg-ops] t=%lld ord=%zu %s\n",
                         (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now().time_since_epoch()).count(),
                         ord, names.c_str());
        }
        if (seg_trace)
            std::fprintf(stderr,
                         "[seg-sub] ord=%zu lvl=[%zu,%zu) skip_record=%d "
                         "val=%llu\n",
                         ord, seg_level_ranges_.empty() || ord >= seg_level_ranges_.size()
                                  ? size_t(0)
                                  : seg_level_ranges_[ord].first,
                         seg_level_ranges_.empty() || ord >= seg_level_ranges_.size()
                             ? size_t(0)
                             : seg_level_ranges_[ord].second,
                         (int)skip_record,
                         (unsigned long long)graph_prev_val);
        if (run_profile) {
            auto gs_t1 = run_profile ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
            prof_submit_ms +=
                std::chrono::duration<double, std::milli>(gs_t1 - gs_t0)
                    .count();
        }
    };
    // The hooks below capture this frame by reference. Clear them on every
    // way out of Run(), including an op throwing mid-round; otherwise the
    // next copyToCPU on this thread calls into a dead stack frame.
    struct GraphHookGuard {
        ~GraphHookGuard() {
            VulkanCommandBuffer::pre_readback_hook = nullptr;
            VulkanCommandBuffer::segment_break_hook = nullptr;
            VulkanCommandBuffer::foreign_queue_hook = nullptr;
        }
    } graph_hook_guard;
    if (graph_mode) {
        VulkanCommandBuffer::pre_readback_hook = [&](core::ITensor &rb_t) {
            graph_readbacks++;
            // Attribute this readback to the op whose onExecute is currently
            // running (graph_op_idx). Counting here is exact; the
            // post-onExecute delta test below cannot tell WHICH op in the level
            // read back.
            if (opprof && graph_op_idx >= 0) {
                op_type_readback_count[convert_optype_to_string(
                    node_ops_[graph_op_idx]->get_type())]++;
            }
            // VKOP_RB_NAMES=1: name the op that forced each readback.
            static const bool rb_names = std::getenv("VKOP_RB_NAMES") != nullptr;
            if (rb_names && graph_op_idx >= 0) {
                int which = -1;
                const auto &ins = node_input_tensors_[graph_op_idx];
                for (size_t q = 0; q < ins.size(); ++q) {
                    if (ins[q].get() == &rb_t) which = static_cast<int>(q);
                }
                fprintf(stderr, "[rb] %s input %d\n",
                        node_ops_[graph_op_idx]->get_name().c_str(), which);
            }
            // Close+submit everything recorded so far (this op's producers plus
            // its own pre-readback commands), then reopen a segment and repoint
            // the op at it so the remainder of its recording has a live target.
            graph_submit();
            // The readback issues its own submit+wait and must observe its
            // producers already on the queue, so the batch cannot stay pending
            // across this point.
            if (sec_cmd)
                commit_primaries();
            else
                flush_seg_batch();
            // Reopen at the CURRENT level, not at the split segment's start:
            // the remainder of this level's ops are recorded into the new
            // segment, so that is the level its recording begins at.
            graph_open(graph_cur_level);
            if (graph_op_idx >= 0)
                node_ops_[graph_op_idx]->repoint_graph_cmd(graph_seg);
        };
        VulkanCommandBuffer::segment_break_hook = [&]() {
            graph_submit();
            if (sec_cmd)
                commit_primaries();
            else
                flush_seg_batch();
            graph_open(graph_cur_level);
            if (graph_op_idx >= 0)
                node_ops_[graph_op_idx]->repoint_graph_cmd(graph_seg);
        };
        // Work on another queue between two segments (MetalBridge): the
        // segments are chained through graph_prev_sem/val, so the foreign
        // work waits on the last submitted segment and the next one waits on
        // it. Not under secondary command buffers, which chain differently.
        if (!sec_cmd) {
            VulkanCommandBuffer::foreign_queue_hook =
                [&](const VulkanCommandBuffer::ForeignEncode &encode) {
                    graph_submit();
                    flush_seg_batch();
                    VkSemaphore done_sem = VK_NULL_HANDLE;
                    uint64_t done_val = 0;
                    encode(graph_prev_sem, graph_prev_val, &done_sem, &done_val);
                    graph_prev_sem = done_sem;
                    graph_prev_val = done_val;
                    graph_open(graph_cur_level);
                    if (graph_op_idx >= 0)
                        node_ops_[graph_op_idx]->repoint_graph_cmd(graph_seg);
                };
        }
    }
    int graph_readbacks_lvl = 0; // readback count at the current level's start

    // --- Segment replay 预判 ---
    //
    // Replay is decided PER LEVEL by op type alone -- there is no fingerprint.
    //
    // An earlier design compared a per-segment fingerprint of push constants
    // and buffer handles across rounds. It could never work: the comparison
    // runs at the top of Run(), before any onExecute, while fp_passes_ is
    // cleared and refilled inside execute(). Both sides therefore read the SAME
    // previous round's leftovers, so pc differences were structurally
    // unreportable (measured: pc_diff==0 for every segment, including
    // Attention, whose kv_len grows every step). It also cost ~4 ms/round to
    // compare and another ~1-2 ms to record.
    //
    // What actually determines replayability is a property of the op, not of
    // the round's data:
    //   - recording_changes_per_round(): the recording bakes a per-round host
    //     value (Attention's kv_len/kv_past). Must re-record -- verified by
    //     bypassing it: the KV cache froze and decode repeated one token.
    //   - has_host_side_effects(): the op does host work the replay skips.
    // Everything else records identically every round once its buffer
    // addresses are stable, and they are: host-imported decode inputs keep
    // their import across ResizeInput (Tensor::recreate_storage_buffer) and
    // pooled intermediates keep their per-node tensor objects.
    //
    // Buffer identity still has to hold, so a node whose bindings moved since
    // the last recording invalidates its segment.
    const bool seg_log = std::getenv("VKOP_SEGMENT_REPLAY_LOG") != nullptr;
    if (graph_mode && seg_replay) {
        segment_replay_round_++;
        // Segments follow the OP GRAPH's levels, one level each.
        //
        // A segment is replayable only while every op inside it is, and the
        // per-op answer is CONSTRUCTION-TIME STATIC in steady state (option B):
        // Attention's recording bakes kv_len (recording_changes_per_round),
        // Reshape's shape-target learner and MatMul's shape-derived split-K /
        // down-act control header report via did_host_work_last_round. Those
        // instance predicates FLIP during the learning rounds and across a
        // phase boundary, so the split is compared against the previous
        // round's and any difference discards every cached recording and
        // restarts the warm-up -- otherwise the ordinal->level mapping drifts
        // and graph_cmds_[N] is re-submitted over the wrong levels (measured:
        // segments 328->300, garbage tokens).
        //
        // The split itself is one level per segment; see the corruption note
        // below for why packing is off. This is only safe because the level
        // loop retires a HIT segment too: while the retirement test carried
        // `!seg_hit`, a hit segment was never submitted and the split silently
        // froze the KV cache.
        seg_level_ranges_.clear();
        {
            const size_t nlev = n_levels;
            // ONE LEVEL PER SEGMENT. Packing several static levels into one
            // segment corrupts decode: with graph_segment >= 2 the model emits
            // "The capital capital of France is Paris Paris", with
            // graph_segment == 1 it emits "The capital of France is Paris."
            // (measured 3/3 each, warmup=2). The replayed commands of a packed
            // segment are individually buffer-correct -- the (dims, buffer,
            // offset, size) identity check passes for every one of them -- so
            // the defect is in what the pack SKIPS between the levels, not in
            // what it re-submits. Ruled out along the way: barriers
            // (VKOP_LEVEL_SYNC / VKOP_NO_ALIAS_BARRIER change nothing), BDA and
            // descriptor buffers (both off: same corruption), and the per-op
            // host-work predicates (excluding any single op type leaves the
            // corruption; excluding all six types that appear inside hit
            // segments fixes it only because that empties the static segments).
            //
            // One level per segment is also what the hit rate wants: 266/384
            // hit vs 90/241 + 29/61 for packing, because a pack is only
            // replayable while EVERY level in it is. Decode round timings are
            // equal within noise. Revisit packing once the remaining decode
            // optimisations land -- the workaround costs nothing today.
            //
            // VKOP_SEG_PACK=N groups N levels per segment (default 1). The
            // corruption above was measured when six op types did host work
            // that a replayed pack skipped; every one of them now either
            // reports its answer structurally or computes on the device, so
            // packing is re-measured rather than assumed broken.
            int seg_pack = 1;
            if (const char *sp = std::getenv("VKOP_SEG_PACK")) {
                const int v = std::atoi(sp);
                if (v > 0) seg_pack = v;
            }
            for (size_t li = 0; li < nlev; li += static_cast<size_t>(seg_pack)) {
                const size_t hi =
                    std::min(nlev, li + static_cast<size_t>(seg_pack));
                seg_level_ranges_.push_back({li, hi});
            }
        }
        // Split changed since last round -> the cached recordings describe
        // different level ranges than this round's ordinals. Drop them all
        // and re-warm: correctness first, the re-record is one round.
        if (seg_replay_rounds_valid_ &&
            seg_level_ranges_ != seg_level_ranges_prev_) {
            graph_cmds_.clear();
            segment_buf_ranges_.clear();
            segment_replay_round_ = 0;
            if (seg_log) {
                fprintf(stderr,
                        "[seg-replay] split changed (%zu -> %zu segments); "
                        "re-recording everything\n",
                        seg_level_ranges_prev_.size(),
                        seg_level_ranges_.size());
            }
        }
        seg_level_ranges_prev_ = seg_level_ranges_;
        seg_replay_rounds_valid_ = true;
        const size_t est_seg = seg_level_ranges_.size();
        // Warm-up: the first rounds establish each segment's recording and its
        // buffer identity. Before that nothing may be replayed.
        const bool warm = segment_replay_round_ > segment_replay_warmup_;
        segment_replay_hit_this_round_.assign(est_seg, warm);
        if (!warm) {
            segment_buf_ranges_.clear();
        }
        for (size_t ord = 0; warm && ord < est_seg; ord++) {
            const size_t seg_start = seg_level_ranges_[ord].first;
            const size_t seg_end = seg_level_ranges_[ord].second;
            int trigger_op_idx = -1;
            for (size_t li = seg_start; li < seg_end && trigger_op_idx < 0;
                 li++) {
                for (int op_idx : level_node_indices_[li]) {
                    auto &op = node_ops_[op_idx];
                    bool forced = false;
                    if (seg_no_replay_substrs_) {
                        // VKOP_SEG_NO_REPLAY: diagnostic bisect knob. Force a
                        // type dynamic regardless of its own predicate.
                        std::string tn =
                            convert_optype_to_string(op->get_type());
                        for (auto &s : *seg_no_replay_substrs_) {
                            if (!s.empty() && tn.find(s) != std::string::npos) {
                                forced = true;
                                break;
                            }
                        }
                    }
                    if (forced || op->recording_changes_per_round() ||
                        op->did_host_work_last_round()) {
                        trigger_op_idx = op_idx;
                        break;
                    }
                }
            }
            if (trigger_op_idx >= 0) {
                segment_replay_hit_this_round_[ord] = false;
                if (seg_log) {
                    auto *op = trigger_op_idx < static_cast<int>(node_ops_.size())
                                   ? node_ops_[trigger_op_idx].get()
                                   : nullptr;
                    fprintf(stderr,
                            "[seg-replay] seg %zu: record (op[%d] %s)\n", ord,
                            trigger_op_idx,
                            op ? op->get_name().c_str() : "?");
                }
                continue;
            }
            // Static segment: replayable in principle, but only if every
            // binding still has the identity its recording baked in. That
            // check CANNOT be done here: at the top of Run() no producer of
            // this round has run, so every tensor still holds LAST round's
            // buffer. The check passes spuriously and the replay then reads
            // buffers that this round's producers replaced further down the
            // level loop (measured: /Transpose_4's input handle is a fresh
            // allocation every round, while its output is stable). The
            // identity test therefore runs at the segment's first level, once
            // everything it reads from outside the segment has been produced —
            // see the pre_hit branch in the level loop.
            if (ord >= segment_buf_ranges_.size()) {
                segment_replay_hit_this_round_[ord] = false;
            }
        }
    }

    // Activation reuse, level end (recorded, NOT waited). Dropping this
    // level's references makes the pool buffers nothing reads any more free
    // for the following levels, which the level barrier orders after this
    // one. Nothing is destroyed here: pool buffers are owned by the pool, and
    // any other resource an op was the last owner of is parked in
    // reuse_keep_alive until the round's final wait.
    std::vector<std::shared_ptr<VulkanResource>> reuse_keep_alive;
    auto finish_reuse_level = [&](size_t level_idx) {
        auto *pool = activation_buffer_pool_.get();
        for (size_t ni : level_node_indices_[level_idx]) {
            node_ops_[ni]->release_recorded_bindings(reuse_keep_alive);
        }
        for (const auto &tensor : retire_at_level[level_idx]) {
            if (tensor->get_prealloc_keep() || tensor->has_shape_ssbo() ||
                tensor->is_read_only_leaf() ||
                tensor->get_host_authoritative() ||
                tensor->get_host_copy_valid() ||
                tensor->ref_cnt() == std::numeric_limits<uint16_t>::max())
                continue;
            auto buffer =
                std::dynamic_pointer_cast<VulkanBuffer>(tensor->gpu_buffer());
            if (!buffer) continue;
            // A sub-range view (Split/Slice/Gather zero-copy) borrows its
            // parent's VkBuffer; dropping the view object frees nothing.
            // Walk the whole view chain: a zero-copy view of a pooled tensor
            // has the pool root several levels up, and stopping at the
            // immediate parent would skip its release and leak that buffer
            // for the round.
            const VulkanBuffer *root = buffer.get();
            while (root && root->is_view_range()) root = root->parent().get();
            // A planned arena slot: the arena stays, the tensor lets go of
            // its view so it acquires (in the same order) next round.
            if (pool->is_arena(root)) {
                buffer.reset();
                tensor->retire_activation_buffer();
                continue;
            }
            // Memory the pool did not allocate (host import, a buffer from
            // before reuse was enabled) stays with its tensor.
            if (!pool->owns(root)) continue;
            buffer.reset();
            tensor->retire_activation_buffer();
            pool->release(root);
        }
        pool->collect_held();
        pool->finish_level();
    };
    // A host write or separate-submit upload into a buffer freed earlier in
    // this round (Tensor::copyToGPUBuffer) has to see those earlier levels
    // executed: submit what is recorded, wait, and continue in a new segment,
    // exactly as a readback does.
    struct HostSyncGuard {
        ActivationBufferPool *pool;
        ~HostSyncGuard() {
            if (pool) pool->set_host_sync(nullptr);
        }
    } host_sync_guard{activation_reuse ? activation_buffer_pool_.get()
                                       : nullptr};
    if (activation_reuse) {
        activation_buffer_pool_->set_host_sync([&]() {
            if (graph_seg) graph_submit();
            flush_seg_batch();
            dev->wait_all_done();
            graph_open(graph_cur_level);
            if (graph_op_idx >= 0)
                node_ops_[graph_op_idx]->repoint_graph_cmd(graph_seg);
        });
    }

    std::vector<std::vector<VkSubmitInfo>> level_sis(vkop::kInflight);
    // A pager may hand back an async copy signal only when a wait can be
    // attached to this level's own commands. A secondary's wait list is dropped
    // by vkCmdExecuteCommands, and a replayed segment is re-submitted after
    // clearWaits(), so both modes keep the synchronous page-in.
    seam_async_ok_ = !sec_cmd && !seg_replay &&
                     std::getenv("VKOP_PAGED_NO_SETTLE") == nullptr;
    pending_level_waits_.clear();
    seam_wait_applied_ = false;
    for (size_t level_idx = 0; level_idx < n_levels;
         level_idx++) {
        graph_cur_level = level_idx;
        if (activation_reuse) activation_buffer_pool_->set_level(level_idx);
        // --- weight-paging seam ---
        //
        // Runs BEFORE this level records anything, so a pager can move the
        // band this level reads into its resident buffer.
        //
        // ORDERING. The copy a pager issues is submitted on its own queue and
        // waited on immediately, so it lands the moment this hook returns. What
        // it lands INTO decides whether that is safe:
        //
        //  * distinct slots (one weight, one address): no flush is needed. A
        //    band is read by exactly one level (measured 312/313 weights on
        //    llm.vkopbin), so a copy into THIS band's bytes cannot disturb an
        //    earlier level's still-unsubmitted dispatches; those read other
        //    addresses. Only "copy precedes THIS level's dispatches" has to
        //    hold, and this level has not begun recording.
        //
        //  * a shared slot (every paged weight aliased onto one arena offset,
        //    which is what makes paging actually save VRAM): the argument above
        //    does NOT hold, because "this band's bytes" IS the address every
        //    earlier paged level reads. A copy landing now can execute before
        //    those levels' dispatches, and they then read this band.
        //    Measured (core/ArenaSeamPagingCheck.cpp, a 6-layer chain whose
        //    output depends on every layer): with the default graph-submit mode
        //    the shared arena diverged from a normal load in 2048/2048 elements,
        //    deterministically, while one-slot-per-weight stayed bit-exact; the
        //    per-level submit path was correct in both. So the hazard is exactly
        //    "an earlier level's segment is still unsubmitted when a later level
        //    overwrites the slot".
        //
        // The fix is therefore conditional: when the runtime owns paged weights
        // that share a slot, settle everything recorded so far before running
        // the hook, so no earlier level's dispatches can still be pending. A
        // pager with distinct slots pays nothing (its caller's copies were
        // already ordered correctly), and so does a Runtime told nothing.
        if (level_hook_ &&
            (!level_hook_runs_at_ || level_hook_runs_at_(level_idx))) {
            // VKOP_PAGED_NO_SETTLE=1 restores the pre-fix behaviour, so the
            // hazard stays reproducible on demand (core/ArenaSeamPagingCheck.cpp
            // fails 2048/2048 with it set and passes without it).
            static const bool no_settle =
                std::getenv("VKOP_PAGED_NO_SETTLE") != nullptr;
            if (paged_shared_slot_ && !no_settle) {
                // Everything recorded for earlier levels must have EXECUTED
                // before the hook can overwrite the slot they read. Submitting
                // is not enough: the copy the pager issues is its own submit
                // and the queue may still be executing the segment that reads
                // the slot. So close+submit the open segment, flush whatever is
                // batched, and wait for the device.
                if (graph_mode) {
                    if (graph_seg) graph_submit();
                    flush_seg_batch();
                    if (sec_cmd) commit_primaries();
                } else {
                    // Per-op path with batching on (VKOP_BATCH_LEVELS>0):
                    // earlier levels' submit infos may still be sitting in
                    // batched_sis, never handed to the queue, so waiting for the
                    // device would not constrain them at all. Close the batch
                    // first. With the default batch_levels==0 this is a no-op
                    // (every level already flushed when it ended), so it costs
                    // nothing in the configuration that does not need it.
                    // The fence is not handed to the recordings: the
                    // wait_all_done() below settles the whole device anyway.
                    flush_batched(batched_sis, single_queue ? 1 : vkop::kInflight,
                                  {});
                    levels_since_flush = 0;
                }
                // Both branches have now put everything recorded so far on the
                // queue, so the wait below is what actually guarantees the
                // earlier levels EXECUTED before the hook overwrites the slot
                // they read.
                dev->wait_all_done();
                // The device is now idle, so any activation buffer the pool
                // marked reuse_pending (commands recorded earlier this round)
                // has executed: clear the flag so a later host write into it
                // does not pay another device settle.
                if (activation_reuse && activation_buffer_pool_)
                    activation_buffer_pool_->mark_device_idle();
            }
            level_hook_(level_idx);
        }
        // The hook may have submitted an asynchronous page-in and registered
        // its signal. Attach it to the segment that is already open; if this
        // level opens a new one, graph_open attaches it there instead.
        if (!pending_level_waits_.empty() && graph_seg) {
            for (const auto &w : pending_level_waits_) {
                graph_seg->addWait(w.semaphore, w.value);
            }
            seam_wait_applied_ = true;
        }
        // --- Host-side reshape_view pre-pass ---
        // This block used to sit deep inside the per-op loop, and the
        // segment-replay hit path skipped it entirely — which broke decode:
        // input tensors (past_key_values, input_ids…) share a single
        // VkBuffer allocation across rounds and only their dims/strides
        // need updating on the host side. Skipping reshape_view on a hit
        // segment meant the GPU kept reading last round's view, producing
        // stale logits forever. Running this before the hit check makes
        // reshape_view unconditional for every level; reshape_view is
        // shape-idempotent (same shape → no-op) so a second occurrence
        // further down the per-op loop is harmless.
        for (int node_idx : level_node_indices_[level_idx]) {
            apply_recorded_input_views(node_idx);
        }

        if (graph_mode) {
            graph_readbacks_lvl = graph_readbacks;
            // 计算当前 segment 是否 replay hit
            bool seg_hit = graph_seg && graph_next_seg > 0 &&
                           graph_next_seg - 1 < segment_replay_hit_this_round_.size() &&
                           segment_replay_hit_this_round_[graph_next_seg - 1];
            // Retirement must NOT test `!seg_hit`. A hit segment still has to be
            // closed and submitted when its level range ends; with `!seg_hit`
            // in this condition a hit segment was never retired, graph_seg
            // stayed open for the rest of the round, and every later level was
            // skipped as though it belonged to that one segment -- so the
            // replayed commands never ran (measured: past_len frozen, one token
            // repeated forever). graph_submit() already skips end() and keeps
            // the previous recording when the segment is a hit, so retiring it
            // is exactly the right thing to do.
            bool boundary = graph_seg && level_idx != graph_seg_start;
            bool close_segment = false;
            if (boundary) {
                if (seg_replay && graph_next_seg > 0 &&
                    graph_next_seg - 1 < seg_level_ranges_.size()) {
                    close_segment =
                        level_idx >= seg_level_ranges_[graph_next_seg - 1].second;
                } else {
                    close_segment =
                        static_cast<int>(level_idx - graph_seg_start) >=
                        graph_segment;
                }
            }
            if (close_segment) {
                graph_submit();
                boundary = false;
            }
            // 预判下一段是否 hit → pre_hit: 跳过 graph_open 的 begin(), 保留上轮录制内容
            bool pre_hit = !graph_seg && seg_replay &&
                           segment_replay_round_ > segment_replay_warmup_ &&
                           graph_next_seg < segment_replay_hit_this_round_.size() &&
                           segment_replay_hit_this_round_[graph_next_seg];
            // Bindings verified AT REPLAY TIME, not at the top of Run().
            //
            // The top-of-Run() pass can only compare against tensors that still
            // hold the PREVIOUS round's buffers (no producer has run yet), so it
            // verifies nothing: it reports every static segment as unchanged and
            // then replays commands whose baked (buffer, offset) no longer
            // matches what this round's producers actually allocated. Measured
            // on the canonical decode repro: /Transpose_4's input is a fresh
            // 4 KiB allocation every round while the cached command still names
            // the previous one, so the replayed attention block read stale K/V
            // and the model emitted "capital capital".
            //
            // Here, at the segment's first level, everything produced OUTSIDE
            // the segment has run this round, and everything produced INSIDE it
            // still holds the buffer the recording used (the in-segment
            // producers are exactly the commands being skipped). So a bound
            // identity that differs now can only be an external input that this
            // round reallocated -- the segment must re-record.
            if (pre_hit) {
                const size_t hord = graph_next_seg;
                bool bindings_ok = hord < segment_buf_ranges_.size();
                if (bindings_ok) {
                    const auto &bound = segment_buf_ranges_[hord];
                    bindings_ok = false;
                    const size_t s0 = seg_level_ranges_[hord].first;
                    const size_t s1 = seg_level_ranges_[hord].second;
                    for (size_t li = s0; li < s1 && !bindings_ok; li++) {
                        bindings_ok = true;
                        for (int op_idx : level_node_indices_[li]) {
                            auto chk = [&](const std::shared_ptr<core::ITensor> &t,
                                           int port, bool is_out) {
                                if (!bindings_ok || !t) return;
                                auto r = t->gpu_buffer();
                                if (!r || r->getResourceType() !=
                                              ResourceType::VK_BUFFER)
                                    return;
                                auto v = std::dynamic_pointer_cast<VulkanBuffer>(r);
                                if (!v) return;
                                const SegmentBinding key(
                                    (uint64_t)reinterpret_cast<uint64_t>(
                                        v->getBuffer()),
                                    (uint64_t)v->abs_offset(),
                                    (uint64_t)v->getSize());
                                if (bound.count(key) == 0) {
                                    bindings_ok = false;
                                    if (seg_log)
                                        fprintf(stderr,
                                                "[seg-replay] seg %zu: record "
                                                "(binding moved: %s %s%d)\n",
                                                hord,
                                                node_ops_[op_idx]
                                                    ->get_name()
                                                    .c_str(),
                                                is_out ? "out" : "in", port);
                                }
                            };
                            for (size_t k = 0;
                                 k < node_input_tensors_[op_idx].size(); k++)
                                chk(node_input_tensors_[op_idx][k], (int)k,
                                    false);
                            for (size_t k = 0;
                                 k < node_output_tensors_[op_idx].size(); k++)
                                chk(node_output_tensors_[op_idx][k], (int)k,
                                    true);
                            if (!bindings_ok) break;
                        }
                    }
                }
                if (!bindings_ok) {
                    segment_replay_hit_this_round_[hord] = false;
                    pre_hit = false;
                }
            }
            if (pre_hit) {
                if (graph_next_seg >= graph_cmds_.size())
                    graph_cmds_.push_back(std::make_shared<VulkanCommandBuffer>(
                        m_cmdpool_, 0, sec_cmd));
                graph_seg = graph_cmds_[graph_next_seg++];
                graph_seg->set_replayable(true);
                graph_seg->clearWaits();
                // 不调 begin(): 保留上轮 Executable 状态, 直接 re-submit.
                graph_seg_start = level_idx;
            } else if (!graph_seg) {
                graph_open(level_idx);
            } else if (boundary && !seg_hit) {
                if (!graph_no_barrier) {
                    // A reused activation buffer is written at this level by an
                    // op that may be a NODE MOVED HERE by the ALAP schedule, so
                    // the pair the barrier has to separate can be any earlier
                    // access, on any stage: use the full barrier rather than
                    // the narrow compute/transfer one (measured: with ALAP on,
                    // packing two levels into one command buffer was enough to
                    // corrupt the tokens with the narrow barrier).
                    if (activation_reuse) {
                        graph_seg->fullMemoryBarrier();
                    } else {
                        graph_seg->pipelineBarrier();
                    }
                }
            }
            // replay hit 段: 跳过 per-level 所有 op 的 record, 等段尾 graph_submit
            // 自动用 skip_record=true re-submit 上轮 buffer.
            if (seg_replay && segment_replay_round_ > segment_replay_warmup_ &&
                graph_seg && graph_next_seg > 0 &&
                graph_next_seg - 1 < segment_replay_hit_this_round_.size() &&
                segment_replay_hit_this_round_[graph_next_seg - 1]) {
                // Per-round device parameters still have to be published: the
                // replay re-submits a recording whose dispatch reads them from
                // a host-mapped buffer, and that buffer must say THIS round's
                // numbers. Without this a replayed Attention would sweep the
                // previous round's kv range. (Host-side only — no command is
                // appended to the recorded segment.)
                for (int node_idx : level_node_indices_[level_idx]) {
                    node_ops_[node_idx]->refresh_dynamic_params(
                        node_input_tensors_[node_idx],
                        node_output_tensors_[node_idx]);
                }
                // runprof 计数器在下面的 per-level 循环里累加; hit 段
                // continue 跳过了那部分, 所以在这里补上. 不改任何耗时统计
                // (hit 段确实零 record 开销).
                if (run_profile) {
                    prof_nlevels++;
                    prof_nops += static_cast<int>(level_node_indices_[level_idx].size());
                }
                continue;
            }
        }
        const auto &level_nodes = level_node_indices_[level_idx];
        std::vector<std::shared_ptr<VulkanCommandBuffer>> cur_level_cmds;
        bool level_had_readback = false;
        // Per-lane submit batches (multi-queue case); single-queue uses [0].
        // Allocated once per Run() (level_sis below) and emptied per level.
        auto &sis = level_sis;
        for (auto &lane : sis)
            lane.clear();
        int id = 0;
        double onexec_ms = 0.0;
        double reshape_ms = 0, addwait_ms = 0, buildsi_ms = 0;
        auto rec_t0 = run_profile ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
        for (auto node_idx : level_nodes) {
            auto rs_t0 = run_profile ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
            apply_recorded_input_views(node_idx);
            const auto &ins = node_input_tensors_[node_idx];
            if (run_profile) {
                auto rs_t1 = std::chrono::steady_clock::now();
                reshape_ms +=
                    std::chrono::duration<double, std::milli>(rs_t1 - rs_t0)
                        .count();
            }
            auto oe_t0 = run_profile ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
            const auto oe_prof_t0 =
                opprof ? std::chrono::steady_clock::now()
                       : std::chrono::steady_clock::time_point{};
            // [BATCH] snapshot the queue submit counter before onExecute; if it
            // advances, this op did a synchronous readback (copyToCPU does its
            // own cmd.submit+wait on queue0). Such a level cannot be batched
            // with pending producers.
            uint64_t sc_before = graph_mode ? 0 : queue0->submitCount();
            if (graph_mode)
                node_ops_[node_idx]->set_graph_cmd(graph_seg);
            eval_host_target_shape(node_idx);
            node_ops_[node_idx]->set_input_value_dynamic(
                node_input_value_dynamic_[node_idx]);
            graph_op_idx = graph_mode ? static_cast<int>(node_idx) : -1;
            // [probe] name the node on stderr (unbuffered) before executing it:
            // with VKOP_SHAPE_TRACE the post-execute trace is block-buffered,
            // so a crash inside onExecute loses it and the offending node stays
            // anonymous. This line survives and names exactly that node.
            if (shape_trace)
                fprintf(stderr, "[exec] lvl=%zu node=%zu %s\n", level_idx,
                        node_idx, node_ops_[node_idx]->get_name().c_str());
            // A pure-view op hands its output the producer's VkBuffer instead
            // of copying, so two tensor objects address the same bytes. The
            // shape pool recycles tensor objects by shape and cannot see that
            // sharing, so a recycled object can be handed to an unrelated node
            // that then writes through the buffer a live view still reads.
            // Guard it at the write site: if this node's output buffer was
            // aliased out AND was last written by a different node, this node
            // is that recycle — give it a buffer of its own.
            // (Same node writing again is the round loop re-producing the same
            // tensor, where a fresh buffer would be pure churn; and a view op
            // is excluded because it re-aliases rather than writes.)
            //
            // "Is a view" is the INSTANCE answer, not the type: Reshape/
            // Squeeze/Unsqueeze always alias, but Transpose aliases only when
            // its perm is a flat identity and gathers for real otherwise. The
            // type-level test used to miss that, so on an aliasing round
            // Transpose was stamped as the writer of a buffer it merely
            // borrowed; the real producer then saw "aliased out, written by
            // someone else" and dropped its own output buffer every round. One
            // chain per layer (Transpose → Reshape → o_proj) missed replay on
            // the resulting moved input: 266/384 → 350/384 once fixed.
            auto op_writes_output = [&]() {
                switch (node_ops_[node_idx]->get_type()) {
                case vkop::ops::OpType::RESHAPE:
                case vkop::ops::OpType::SQUEEZE:
                case vkop::ops::OpType::UNSQUEEZE:
                    // Pure view builders: they re-alias, they never write.
                    return false;
                default:
                    // Everything else may write; Transpose states its answer
                    // per round from inside execute().
                    return !node_ops_[node_idx]->did_alias_output_last_round();
                }
            };
            const bool is_view_op = !op_writes_output();
            if (!is_view_op) {
                for (const auto &o : node_output_tensors_[node_idx]) {
                    if (o && !o->get_prealloc_keep() &&
                        o->gpu_buffer_view_shared() &&
                        o->gpu_buffer_view_writer() != (int)node_idx) {
                        o->drop_gpu_buffer();
                    }
                }
            }
            node_ops_[node_idx]->onExecute(node_input_tensors_[node_idx],
                                           node_output_tensors_[node_idx], id);
            // VKOP_DUMP_NODE: per-node stats, taken while this node's output
            // bytes are still its own. See dump_node_tensors for why a
            // post-Run walk cannot answer the same question.
            const std::string &nd_name = node_ops_[node_idx]->get_name();
            bool want_dump = false;
            for (const auto &pat : dump_matches_) {
                if (nd_name.find(pat) != std::string::npos) { want_dump = true; break; }
            }
            if (want_dump) {
                // Inputs as well as outputs: for an op whose result is wrong,
                // "the producer ran" and "the consumer received it" are
                // different claims, and a view op folded away upstream makes
                // the second one false while the first stays true.
                dump_node_tensors(nd_name + " IN",
                                  node_input_tensors_[node_idx], m_cmdpool_);
                dump_node_tensors(nd_name + " OUT",
                                  node_output_tensors_[node_idx], m_cmdpool_);
                std::fflush(stdout);
            }
            if (!attn_capture_dir_.empty() && !attn_capture_names_.empty() &&
                node_ops_[node_idx]->get_type() == vkop::ops::OpType::ATTENTION) {
                bool want = false;
                for (const auto &pat : attn_capture_names_) {
                    if (nd_name.find(pat) != std::string::npos) {
                        want = true;
                        break;
                    }
                }
                if (want) {
                    capture_attn_tensors(attn_capture_dir_, nd_name,
                                         node_input_tensors_[node_idx],
                                         node_output_tensors_[node_idx],
                                         m_cmdpool_);
                    std::fflush(stdout);
                }
            }
            // Re-ask AFTER execute: an op like Transpose decides per round.
            if (op_writes_output()) {
                for (const auto &o : node_output_tensors_[node_idx]) {
                    if (o) {
                        o->set_gpu_buffer_view_writer((int)node_idx);
                    }
                }
            }
            graph_op_idx = -1;
            if (graph_mode) {
                ++graph_seg_ops;
            }
            // segment replay: 记录本 op 属于当前 segment. replay hit 段被 continue
            // 跳过不会走到这里; 只有正常 record 的 miss 段才收集.
            if (graph_mode && seg_replay && graph_next_seg > 0 &&
                !segment_replay_hit_this_round_.empty() &&
                graph_next_seg - 1 < segment_replay_hit_this_round_.size() &&
                !segment_replay_hit_this_round_[graph_next_seg - 1]) {
                seg_op_indices_curr[graph_next_seg - 1].push_back(
                    static_cast<int>(node_idx));
            }
            // [probe] report-only per-node live shape trace
            if (shape_trace) {
                printf("[shape] lvl=%zu node=%zu %s", level_idx, node_idx,
                       node_ops_[node_idx]->get_name().c_str());
                for (size_t k = 0; k < node_input_tensors_[node_idx].size();
                     ++k) {
                    auto &t = node_input_tensors_[node_idx][k];
                    if (!t)
                        continue;
                    printf(" | in%zu(", k);
                    for (int d : t->getShape())
                        printf("%d,", d);
                    printf(")");
                }
                for (size_t k = 0; k < node_output_tensors_[node_idx].size();
                     ++k) {
                    auto &t = node_output_tensors_[node_idx][k];
                    if (!t)
                        continue;
                    printf(" | out%zu(", k);
                    for (int d : t->getShape())
                        printf("%d,", d);
                    printf(")");
                }
                printf("\n");
            }
            // [probe] report-only per-node output byte dump for offline
            // first-divergence analysis against ORT intermediates.
            if (node_dump) {
                static int dump_seq = 0;
                auto dump_one = [&](const std::shared_ptr<core::ITensor> &t,
                                    const char *kind, size_t k) {
                    if (!t)
                        return;
                    size_t elems = 1;
                    for (int d : t->getShape())
                        elems *= (size_t)std::max(d, 0);
                    if (elems == 0)
                        return;
                    const char *bytes = nullptr;
                    size_t nbytes = 0;
                    const auto &dt = t->dtype();
                    std::vector<float> fbuf;
                    std::vector<uint16_t> hbuf;
                    std::vector<int64_t> ibuf;
                    if (dt == typeid(float)) {
                        auto tg = as_tensor<float>(t);
                        tg->copyToCPU(m_cmdpool_);
                        fbuf = tg->data();
                        bytes = reinterpret_cast<const char *>(fbuf.data());
                        nbytes = fbuf.size() * sizeof(float);
                    } else if (dt == typeid(uint16_t)) {
                        auto tg = as_tensor<uint16_t>(t);
                        tg->copyToCPU(m_cmdpool_);
                        hbuf = tg->data();
                        bytes = reinterpret_cast<const char *>(hbuf.data());
                        nbytes = hbuf.size() * sizeof(uint16_t);
                    } else if (dt == typeid(int64_t)) {
                        auto tg = as_tensor<int64_t>(t);
                        tg->copyToCPU(m_cmdpool_);
                        ibuf = tg->data();
                        bytes = reinterpret_cast<const char *>(ibuf.data());
                        nbytes = ibuf.size() * sizeof(int64_t);
                    }
                    if (!bytes)
                        return;
                    char fname[256];
                    snprintf(fname, sizeof(fname),
                             "node_dump/%06d_lvl%zu_n%zu_%s_%s%zu.raw",
                             dump_seq, level_idx, node_idx,
                             node_ops_[node_idx]->get_name().c_str(), kind, k);
                    for (char *c = fname + 10; *c; ++c) {
                        if (*c == '/')
                            *c = '_';
                    }
                    if (dump_seq == 0)
                        (void)!system("mkdir -p node_dump");
                    std::ofstream os(fname, std::ios::binary);
                    if (os)
                        os.write(bytes, (std::streamsize)nbytes);
                    ++dump_seq;
                };
                for (size_t k = 0; k < node_input_tensors_[node_idx].size();
                     ++k) {
                    if (node_dump_in)
                        dump_one(node_input_tensors_[node_idx][k], "in", k);
                }
                for (size_t k = 0; k < node_output_tensors_[node_idx].size();
                     ++k) {
                    dump_one(node_output_tensors_[node_idx][k], "out", k);
                }
            }
            if (graph_mode) {
                // Readback count for this level is derived from the hook
                // (graph_readbacks), which also does the per-op-type
                // attribution. A segment submit bumps queue0's counter too, so
                // the submitCount delta cannot be used in this mode.
                if (graph_readbacks != graph_readbacks_lvl) {
                    level_had_readback = true;
                }
            } else if (sc_before != queue0->submitCount()) {
                level_had_readback = true;
                if (opprof) {
                    auto name = convert_optype_to_string(
                        node_ops_[node_idx]->get_type());
                    op_type_readback_count[name]++;
                }
            }
            if (run_profile) {
                auto oe_t1 = std::chrono::steady_clock::now();
                onexec_ms +=
                    std::chrono::duration<double, std::milli>(oe_t1 - oe_t0)
                        .count();
            }
            if (opprof) {
                auto oe_t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(
                                oe_t1 - oe_prof_t0)
                                .count();
                auto name =
                    convert_optype_to_string(node_ops_[node_idx]->get_type());
                auto &e = op_type_time_count[name];
                e.first += ms;
                e.second += 1;
            }
            // Snapshot live input shapes for the replay guard. Done every round
            // (cheap): if this op just re-recorded (refresh or first cache),
            // this is the new contract; if it replayed, the snapshot is
            // unchanged and the comparison next round still holds.
            if (replay_mode_) {
                auto &snap = replay_live_shapes_[node_idx];
                snap.assign(ins.size(), {});
                for (size_t k = 0; k < ins.size(); ++k) {
                    if (ins[k])
                        snap[k] = ins[k]->getShape();
                }
                if (node_ops_[node_idx]->replay_cached()) {
                    replay_cached_count_++;
                } else if (replay_dbg_) {
                    fprintf(stderr, "[replay] DYNAMIC node %zu (%s)\n",
                            node_idx,
                            convert_optype_to_string(
                                node_ops_[node_idx]->get_type())
                                .c_str());
                }
            }
            // [mmroute] per-op MatMul kernel-route 打点. The route is recorded
            // as a member on the op (Matmul.hpp set_route), so it survives a
            // CACHED replay round where execute() is skipped -- this print runs
            // in both graph and replay modes and always reads the op's last
            // recording. Env-gated; off, this costs one getenv.
            if (mmroute &&
                node_ops_[node_idx]->get_type() == ops::OpType::MATMUL) {
                fprintf(stderr, "[mmroute] %s | %s\n",
                        node_ops_[node_idx]->get_name().c_str(),
                        node_ops_[node_idx]->route_info().c_str());
            }
            // Attention's kernel (row / flash / flash_coop8 / split-KV) under
            // the same switch: its route_tag() is what --act bf16 routing
            // decides, and nothing else names it.
            if (mmroute &&
                node_ops_[node_idx]->get_type() == ops::OpType::ATTENTION) {
                fprintf(stderr, "[attnroute] %s | %s\n",
                        node_ops_[node_idx]->get_name().c_str(),
                        node_ops_[node_idx]->route_tag().c_str());
            }
            auto aw_t0 = run_profile ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
            // In graph mode the op recorded straight into the shared segment,
            // so there is no per-op command buffer to order or submit here.
            if (graph_mode) {
                id++;
                id %= vkop::kInflight;
                continue;
            }
            auto cmd = node_ops_[node_idx]->get_record();
            for (auto &dep : node_dependency_indices_[node_idx]) {
                cmd->addWait(node_ops_[dep]->get_record()->getSignalSemaphore(),
                             node_ops_[dep]->get_record()->getSignalValue());
            }
            // Anti-aliasing level barrier: wait on every previous-level
            // command (direct data deps are a subset of this for true
            // producers; redundant addWait on an already-waited semaphore is
            // harmless). Gated off by VKOP_NO_ALIAS_BARRIER (see above): the
            // data-dep waits alone suffice on validated graphs and save the
            // per-level timeline-semaphore chain overhead.
            if (!no_alias_barrier) {
                for (const auto &pc : prev_level_cmds) {
                    cmd->addWait(pc->getSignalSemaphore(),
                                 pc->getSignalValue());
                }
            }
            // Asynchronous page-in for this level: every command waits for the
            // copy before it runs, so the band is resident by the time any op
            // reads it.
            for (const auto &w : pending_level_waits_) {
                cmd->addWait(w.semaphore, w.value);
            }
            if (run_profile) {
                auto aw_t1 = std::chrono::steady_clock::now();
                addwait_ms +=
                    std::chrono::duration<double, std::milli>(aw_t1 - aw_t0)
                        .count();
            }
            auto bs_t0 = run_profile ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
            int lane = single_queue ? 0 : id;
            sis[lane].push_back(cmd->buildSubmitInfo());
            if (run_profile) {
                auto bs_t1 = std::chrono::steady_clock::now();
                buildsi_ms +=
                    std::chrono::duration<double, std::milli>(bs_t1 - bs_t0)
                        .count();
            }
            cur_level_cmds.push_back(cmd);
            if (level_idx == last_level_index) {
                last_commands[single_queue ? 0 : id] = cmd;
            }
            id++;
            id %= vkop::kInflight;
        }
        if (run_profile) {
            auto rec_t1 = std::chrono::steady_clock::now();
            prof_record_ms +=
                std::chrono::duration<double, std::milli>(rec_t1 - rec_t0)
                    .count();
            prof_onexec_ms += onexec_ms;
            prof_reshape_ms += reshape_ms;
            prof_addwait_ms += addwait_ms;
            prof_buildsi_ms += buildsi_ms;
            prof_nlevels++;
            prof_nops += static_cast<int>(level_nodes.size());
        }
        // Batch-submit this level: accumulate into batched_sis and flush when
        // we hit a readback level (copyToCPU in onExecute does its own submit
        // and needs the producer already visible), or when the batch reaches
        // batch_levels. Setting batch_levels=0 flushes every level (old
        // behavior, equivalent to per-level submit).
        auto sub_t0 = run_profile ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
        // The seam's waits apply to this level only. Anything the hook did not
        // get attached (a level with no recorded commands) is dropped here
        // rather than leaking into the next level.
        pending_level_waits_.clear();
        seam_wait_applied_ = false;
        // In graph mode the level's ops already sit in the open shared segment;
        // there is nothing to accumulate or submit per level (segment submits
        // happen at the loop top / the readback hook / the tail below).
        if (graph_mode) {
            if (level_had_readback) {
                n_readback_levels++;
                level_readback_[level_idx] = true;
            }
            if (activation_reuse) finish_reuse_level(level_idx);
            // Reclaim completed async libcuda handoffs (core/CudaBridge) so
            // imported dmabuf mappings and retained activation buffers from
            // earlier levels are released promptly.
            cuda::reclaim_async(dev.get());
            if (run_profile) {
                auto sub_t1 = std::chrono::steady_clock::now();
                prof_submit_ms +=
                    std::chrono::duration<double, std::milli>(sub_t1 - sub_t0)
                        .count();
            }
            continue;
        }
        // Batch-submit this level: accumulate into batched_sis and flush when
        // we hit a readback level (copyToCPU in onExecute does its own submit
        // and needs the producer already visible), or when the batch reaches
        // batch_levels. Setting batch_levels=0 flushes every level (old
        // behavior, equivalent to per-level submit).
        // VKOP_SEG_TRACE on the per-level path: name the level's nodes, so a
        // hang located by VKOP_LEVEL_SYNC reads straight off the last
        // [lvl-wait] line (the graph path has its own [seg-ops] trace).
        if (seg_trace && !graph_mode) {
            std::string names;
            for (auto oi : level_nodes)
                names += node_ops_[oi]->get_name() + " ";
            std::fprintf(stderr, "[lvl-ops] lvl=%zu n=%zu %s\n", level_idx,
                         level_nodes.size(), names.c_str());
        }
        int nlanes = single_queue ? 1 : vkop::kInflight;
        if (level_had_readback) {
            n_readback_levels++;
            level_readback_[level_idx] = true;
        }
        // Accumulate this level's submit infos into the batch.
        for (int ci = 0; ci < nlanes; ci++) {
            if (!sis[ci].empty()) {
                batched_sis[ci].insert(batched_sis[ci].end(), sis[ci].begin(),
                                       sis[ci].end());
            }
        }
        for (auto &lane : sis) // contents were copied into batched_sis
            lane.clear();
        levels_since_flush++;
        // A level that is about to be CPU-waited has to be submitted first,
        // whatever VKOP_BATCH_LEVELS asks for: the wait below would otherwise
        // hold no submit of its own, and the level would be reset while its
        // submit infos still sit in the batch.
        bool must_flush =
            level_had_readback || per_level_wait ||
            (batch_levels > 0 && levels_since_flush >= batch_levels) ||
            (batch_levels == 0);
        if (must_flush) {
            flush_batched(batched_sis, nlanes, cur_level_cmds);
            levels_since_flush = 0;
        }
        if (run_profile) {
            auto sub_t1 = std::chrono::steady_clock::now();
            prof_submit_ms +=
                std::chrono::duration<double, std::milli>(sub_t1 - sub_t0)
                    .count();
        }
        if (per_level_wait) {
            for (auto &c : cur_level_cmds) {
                c->wait();
                if (seg_trace)
                    std::fprintf(stderr, "[lvl-wait] lvl=%zu ok\n",
                                 level_idx);
            }
            for (auto &c : cur_level_cmds) {
                c->clearWaits();
                c->reset();
            }
        }
        prev_level_cmds = std::move(cur_level_cmds);
    }
    if (graph_mode) {
        // Submit the tail segment and tear the hook down. The segment buffers
        // are waited and reset further down, alongside the per-op path's tail.
        graph_submit();
        // Whatever is still batched has to reach the queue before the tail wait
        // below (the round is not over until every segment has been submitted).
        if (sec_cmd)
            commit_primaries();
        else
            flush_seg_batch();
        VulkanCommandBuffer::pre_readback_hook = nullptr;
        VulkanCommandBuffer::segment_break_hook = nullptr;
        VulkanCommandBuffer::foreign_queue_hook = nullptr;
        if (sec_cmd) {
            if (!prims_this_round.empty())
                last_commands[0] = prims_this_round.back();
        } else if (graph_next_seg > 0)
            last_commands[0] = graph_cmds_[graph_next_seg - 1];
    } else {
        // Flush the tail: any remaining levels that didn't trigger a forced
        // flush above (the last batch, or the tail of a non-readback run).
        flush_batched(batched_sis, single_queue ? 1 : vkop::kInflight,
                      prev_level_cmds);
    }

    // Wait for the final level, then reset all command buffers.
    if (seg_trace && graph_mode) {
        auto dev = m_cmdpool_->getVulkanDevice();
        // vkGetSemaphoreCounterValue is a timeline entry point; a driver
        // without timeline semaphores may not implement it at all and the call
        // faults inside the driver (Adreno 650, symbolised to this loop). The
        // per-segment frontier cannot be polled there, so skip the trace.
        const bool trace_sem = dev->is_support_timeline_semaphore();
        for (int poll = 0; poll < 10 && trace_sem; ++poll) {
            std::string line = "[frontier] poll" + std::to_string(poll) + ":";
            for (size_t si = 0; si < graph_next_seg; ++si) {
                auto &c = graph_cmds_[si];
                uint64_t cv = 0;
                VkSemaphore s = c->getSignalSemaphore();
                if (s) {
                    vkGetSemaphoreCounterValue(dev->getLogicalDevice(), s, &cv);
                }
                line += " " + std::to_string(cv);
            }
            std::fprintf(stderr, "%s\n", line.c_str());
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        }
    }
    for (int ci = 0; ci < vkop::kInflight; ci++) {
        if (last_commands[ci]) {
            if (seg_trace)
                std::fprintf(stderr, "[tail-wait] ci=%d\n", ci);
            last_commands[ci]->wait();
        }
    }
    // A device without timeline semaphores has no per-segment signal value, so
    // the batch ring fences are the only proof that this round's submissions
    // finished. Every pending slot has to be reaped before any recording is
    // reset or re-recorded next round.
    for (size_t slot = 0; slot < fence_slots.size(); ++slot) {
        if (!fence_live[slot]) continue;
        VkResult wres = vkWaitForFences(dev->getLogicalDevice(), 1,
                                        &fence_slots[slot], VK_TRUE, UINT64_MAX);
        fence_live[slot] = 0;
        if (wres != VK_SUCCESS) {
            std::fprintf(stderr, "fence ret %d\n", static_cast<int>(wres));
            throw std::runtime_error("Failed to wait for submit fence!");
        }
    }
    for (auto &c : cmds_inflight) c->wait();
    cmds_inflight.clear();
    if (graph_mode) {
        // 只 wait + clearWaits, **不 reset**: 让 segment buffer 保持
        // Executable 状态, 下轮 replay hit 时可以直接 submit. miss 段的
        // graph_open 里会先 reset 再 begin (见 graph_open 的 replayable_
        // 分支). 这对非 replay 场景也安全 — 仅多一次无条件 reset.
        //
        // VKOP_SEC_CMD: the secondaries were never submitted, so their signal
        // values mean nothing — the primaries that executed them are what has
        // to be CPU-waited before next round's vkBeginCommandBuffer.
        if (sec_cmd) {
            for (auto &p : prims_this_round) {
                p->wait();
                p->clearWaits();
            }
        } else {
            for (size_t si = 0; si < graph_next_seg; ++si) {
                graph_cmds_[si]->wait();
                graph_cmds_[si]->clearWaits();
                if (dgc_on) {
                    // ONE_TIME_SUBMIT recordings are invalid after completion
                    // and must be reset before the next round's begin().
                    graph_cmds_[si]->reset();
                }
            }
        }
    }
    // The final-level wait (timeline semaphore above) guarantees the GPU has
    // reached the final level, but on the CPU side the intermediate-level
    // command buffers may still read as "pending" to vkResetCommandBuffer.
    // Resetting a pending buffer leaves the driver with an invalid handle
    // (observed as a segfault inside vkBeginCommandBuffer on the NEXT Run() —
    // e.g. LLM decode round1 reusing round0's command buffers). CPU-wait every
    // command before reset so all buffers are back in the initial state.
    // Graph mode has no per-op buffers (the reset above handled its segments).
    if (!graph_mode) {
        for (const auto &level_nodes : level_node_indices_) {
            for (auto node_idx : level_nodes) {
                // Skip reset for replay-cached ops: their cmd buffer is kept
                // for verbatim re-submission next round (SIMULTANEOUS_USE).
                // Resetting would discard the cached recording.
                if (replay_mode_ && node_ops_[node_idx]->replay_cached()) {
                    auto cmd = node_ops_[node_idx]->get_record();
                    cmd->wait();
                    cmd->clearWaits();
                    continue;
                }
                auto cmd = node_ops_[node_idx]->get_record();
                cmd->wait();
                cmd->clearWaits();
                cmd->reset();
            }
        }
    }
    // Every command recorded this round has completed; release DGC preprocess
    // regions / token slots so the next round can reuse them.
    if (dgc_on) {
        for (auto &op : node_ops_)
            op->retire_dgc();
    }

    if (run_profile) {
        auto end = std::chrono::steady_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        double total_ms = elapsed.count() * 1000.0;
        double gpuwait_ms =
            total_ms - prof_record_ms - prof_submit_ms - prof_preflush_ms;
        fprintf(stderr,
                "[runprof] total=%.1fms  record=%.1fms (onexec=%.1fms) "
                "(%d ops/%d levels)  "
                "submit=%.1fms  preflush=%.1fms  gpu+reset=%.1fms\n",
                total_ms, prof_record_ms, prof_onexec_ms, prof_nops,
                prof_nlevels, prof_submit_ms, prof_preflush_ms, gpuwait_ms);
        fprintf(stderr,
                "[runprof2] reshape=%.1fms onexec=%.1fms addwait=%.1fms "
                "buildsi=%.1fms\n",
                prof_reshape_ms, prof_onexec_ms, prof_addwait_ms,
                prof_buildsi_ms);
    }
    if (batch_dbg) {
        fprintf(stderr, "[batchdbg] %d/%d levels had a sync readback\n",
                n_readback_levels, n_total_levels);
    }
    // Every segment has been waited above; reclaim whatever async handoff
    // records are now complete (imported mappings, external semaphores and
    // buffer references).
    cuda::reclaim_async(m_cmdpool_->getVulkanDevice().get(), /*drain=*/true);
    if (graph_mode) {
        // Only when the shape of the round changes: an unconditional line
        // here was one unbuffered stderr write per decoded token.
        if (graph_next_seg != graph_log_last_segments_ ||
            graph_readbacks != graph_log_last_readbacks_) {
            fprintf(stderr, "[graph] %zu segments, %d readback boundaries%s\n",
                    graph_next_seg, graph_readbacks,
                    sec_cmd ? " [secondary cmds]" : "");
            graph_log_last_segments_ = graph_next_seg;
            graph_log_last_readbacks_ = graph_readbacks;
        }
        if (segment_replay_enabled_) {
            int hits = 0, miss = 0;
            for (auto b : segment_replay_hit_this_round_)
                b ? hits++ : miss++;
            fprintf(stderr,
                    "[seg-replay] %d/%d hit, %d miss (warmup=%d round=%d "
                    "readbacks=%d)\n",
                    hits, hits + miss, miss, segment_replay_warmup_,
                    segment_replay_round_, graph_readbacks);
            segment_replay_last_readbacks_ = graph_readbacks;
            segment_replay_last_segment_count_ = graph_next_seg;
        }
    }

    if (replay_mode_) {
        long hits = ops::Operator::replay_total_hits_.exchange(0);
        fprintf(stderr,
                "[replay] %d/%zu ops cached this Run() (onExecute CACHED "
                "returns: %ld)\n",
                replay_cached_count_, node_ops_.size(), hits);
        replay_cached_count_ = 0;
    }

    if (opprof) {
        // Sort by total time descending.
        std::vector<std::pair<std::string, std::pair<double, int>>> v(
            op_type_time_count.begin(), op_type_time_count.end());
        std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) {
            return a.second.first > b.second.first;
        });
        double grand = 0.0;
        fprintf(stderr, "[opprof] op-type        calls   total_ms   avg_ms\n");
        for (const auto &p : v) {
            fprintf(stderr, "[opprof] %-14s %6d  %9.2f  %7.3f\n",
                    p.first.c_str(), p.second.second, p.second.first,
                    p.second.first / std::max(1, p.second.second));
            grand += p.second.first;
        }
        fprintf(stderr, "[opprof] %-14s %6d  %9.2f\n", "TOTAL",
                static_cast<int>(std::accumulate(
                    v.begin(), v.end(), 0,
                    [](int s, const auto &p) { return s + p.second.second; })),
                grand);
        // Per-op-type synchronous-readback counts (each historically forced a
        // per-level submit; the submit floor that made that costly is gone
        // now — see the readback-level note at the top of this Run()).
        std::vector<std::pair<std::string, int>> rv(
            op_type_readback_count.begin(), op_type_readback_count.end());
        std::sort(rv.begin(), rv.end(), [](const auto &a, const auto &b) {
            return a.second > b.second;
        });
        int rg = 0;
        fprintf(stderr, "[rbprof] op-type        readbacks\n");
        for (const auto &p : rv) {
            fprintf(stderr, "[rbprof] %-14s %6d\n", p.first.c_str(), p.second);
            rg += p.second;
        }
        fprintf(stderr, "[rbprof] %-14s %6d\n", "TOTAL", rg);
    }

    // GPU submit-side profiling: read back all timestamp queries and aggregate
    // GPU time per op-type. Each op owns queries (2*i, 2*i+1); the delta ×
    // timestampPeriod / 1e6 = ms of GPU execution for that op. This is the ONLY
    // attribution of the ~515ms submit floor by op-type (opprof is
    // record-side).
    if (submit_prof_ && submit_prof_pool_ != VK_NULL_HANDLE) {
        report_submit_prof(n_levels);
    }

    // Weight-residency hit-rate profiling (VKOP_WEIGHT_PROF=1). Fold this
    // round's bind counts into the cross-round totals and report. Placed after
    // the GPU timings so the profiling block sits with the other reports.
    if (weight_prof_) {
        weight_prof_finish_round();
    }

    if (activation_reuse) {
        // The round's final wait above has drained every recorded command.
        reuse_keep_alive.clear();
        // Every intermediate whose bytes live in a planned arena lets go of
        // its view now (a zero-copy Slice of a planned tensor is not retired
        // by its level): the values are recomputed next round, and a view
        // left over would keep the arena alive into the next plan's
        // allocation. Graph inputs/outputs are not planned.
        {
            std::unordered_set<const ITensor *> io;
            for (const auto &e : inputs_) io.insert(e.second.get());
            for (const auto &e : outputs_) io.insert(e.second.get());
            for (const auto &e : real_outputs_) io.insert(e.second.get());
            for (auto &outs : node_output_tensors_)
                for (auto &t : outs) {
                    if (!t || io.count(t.get())) continue;
                    auto b = std::dynamic_pointer_cast<VulkanBuffer>(t->gpu_buffer());
                    if (!b || !b->is_view_range()) continue;
                    const VulkanBuffer *r = b.get();
                    while (r->is_view_range()) r = r->parent().get();
                    if (!r || !activation_buffer_pool_->is_arena(r)) continue;
                    b.reset();
                    t->retire_activation_buffer();
                }
        }
        activation_buffer_pool_->finish_round();
        if (std::getenv("VKOP_ACTIVATION_REUSE_STATS"))
            activation_buffer_pool_->report();
        if (st2_env_is_2()) {
            for (size_t ni = 0; ni < node_output_tensors_.size(); ++ni)
                for (const auto &t : node_output_tensors_[ni]) {
                    if (!t) continue;
                    auto b = std::dynamic_pointer_cast<VulkanBuffer>(t->gpu_buffer());
                    if (!b || !b->is_view_range()) continue;
                    const VulkanBuffer *r = b.get();
                    while (r->is_view_range()) r = r->parent().get();
                    if (activation_buffer_pool_->is_arena(r))
                        std::fprintf(stderr,
                                     "[activation-reuse] arena view held after round: %s "
                                     "(shape_ssbo %d host_auth %d host_copy %d keep %d)\n",
                                     node_ops_[ni]->get_name().c_str(),
                                     (int)t->has_shape_ssbo(),
                                     (int)t->get_host_authoritative(),
                                     (int)t->get_host_copy_valid(),
                                     (int)t->get_prealloc_keep());
                }
        }
        // STATS=2: node outputs whose memory the pool does not own, by why.
        const char *st = std::getenv("VKOP_ACTIVATION_REUSE_STATS");
        if (st && st[0] == '2') {
            std::unordered_set<const VulkanBuffer *> seen;
            std::map<std::string, std::pair<size_t, size_t>> why; // n, bytes
            std::vector<std::pair<size_t, std::string>> big;
            for (size_t ni = 0; ni < node_output_tensors_.size(); ++ni) {
                for (const auto &t : node_output_tensors_[ni]) {
                    if (!t) continue;
                    auto b = std::dynamic_pointer_cast<VulkanBuffer>(
                        t->gpu_buffer());
                    if (!b) continue;
                    const VulkanBuffer *root = b.get();
                    while (root && root->is_view_range())
                        root = root->parent().get();
                    if (!root || activation_buffer_pool_->owns(root) ||
                        !seen.insert(root).second)
                        continue;
                    std::string r =
                        t->get_prealloc_keep()        ? "prealloc_keep"
                        : t->has_shape_ssbo()         ? "shape_ssbo"
                        : t->get_host_authoritative() ? "host_authoritative"
                        : t->get_host_copy_valid()    ? "host_copy_valid"
                        : t->is_read_only_leaf()      ? "read_only_leaf"
                        : (t->dtype() != typeid(float) &&
                           t->dtype() != typeid(uint16_t))
                            ? "non-float dtype"
                            : "other (multi-producer / pre-reuse alloc)";
                    auto &w = why[r];
                    ++w.first;
                    w.second += root->getSize();
                    big.emplace_back(root->getSize(),
                                     node_ops_[ni]->get_name() + " [" + r + "]");
                }
            }
            for (const auto &w : why)
                std::fprintf(stderr,
                             "[activation-reuse] not pooled: %-42s %5zu "
                             "buffers %9.1f MiB\n",
                             w.first.c_str(), w.second.first,
                             w.second.second / 1048576.0);
            std::sort(big.begin(), big.end(),
                      [](const auto &x, const auto &y) { return x.first > y.first; });
            for (size_t i = 0; i < big.size() && i < 12; ++i)
                std::fprintf(stderr, "[activation-reuse]   %9.1f MiB  %s\n",
                             big[i].first / 1048576.0, big[i].second.c_str());
        }
    }

    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    return elapsed.count() * 1000.0F;
}

void Runtime::ReadResult() {
    auto dev = m_cmdpool_->getVulkanDevice();
    dev->wait_all_done();

    for (auto &p : real_outputs_) {
        if (p.second->dtype() == typeid(float)) {
            auto t = vkop::core::as_tensor<float>(p.second);
            t->copyToCPU(m_cmdpool_);
        } else if (p.second->dtype() == typeid(int)) {
            auto t = vkop::core::as_tensor<int>(p.second);
            t->copyToCPU(m_cmdpool_);
        } else if (p.second->dtype() == typeid(uint16_t)) {
            auto t = vkop::core::as_tensor<uint16_t>(p.second);
            t->copyToCPU(m_cmdpool_);
        } else {
            assert(false);
        }
    }
}

void Runtime::RegisterPostProcess(
    ops::OpType ops,
    const std::unordered_map<std::string, std::string> &attributes,
    const std::vector<std::shared_ptr<ITensor>> &inputs,
    const std::vector<std::shared_ptr<ITensor>> &outputs) {

    auto dev = m_cmdpool_->getVulkanDevice();

    // The image backend packs tensors as image2DArray (NCHW->RGBA) and needs
    // >=3-D tensors (getGPUShape asserts ndim>=3). A post-process op like
    // Softmax over a 2-D [batch, classes] logits output can't be represented
    // as an image — force the buffer backend for it, mirroring setup.hpp's
    // low-rank Softmax handling. The buffer Softmax handles any rank.
    bool use_buffer = backend_buffer_;
    if (!use_buffer && ops == vkop::ops::OpType::SOFTMAX) {
        for (const auto &in : inputs) {
            if (in && in->num_dims() < 3) {
                use_buffer = true;
                break;
            }
        }
    }
    // The op's fp16/fp32 shader build must follow the tensors it is handed,
    // not precision_: the image backend executes the activation chain in fp16
    // even for an fp32 model file, so a graph output can be half-typed while
    // the model was loaded with precision 0 (an fp32 build writing into a
    // 2-byte/elem buffer yields garbage, not an error).
    auto float_family_precision =
        [](const std::vector<std::shared_ptr<ITensor>> &ts) {
            for (const auto &t : ts) {
                if (!t) {
                    continue;
                }
                if (t->dtype() == typeid(uint16_t)) {
                    return 1;
                }
                if (t->dtype() == typeid(float)) {
                    return 0;
                }
            }
            return -1;
        };
    int pp_precision = float_family_precision(inputs);
    if (pp_precision < 0) {
        pp_precision = float_family_precision(outputs);
    }
    if (pp_precision < 0) {
        pp_precision = precision_;
    }
    auto op = ops::create_from_type(
        ops, pp_precision, dev->is_support_nv_tensor_core(), use_buffer);
    op->set_name("post_" + convert_optype_to_string(ops));
    pipeline_prof_set_context(op->get_name().c_str());
    if (shader_archive_) {
        op->set_shader_archive(shader_archive_.get());
        auto key = shader_key_for(ops, use_buffer, pp_precision);
        if (!key.empty()) {
            key = shared_budget_variant_key(
                *shader_archive_, dev->sharedMemoryBudget(), key);
            key = subgroup_variant_key(*shader_archive_, *dev, key);
            auto [spv, len] = shader_archive_->lookup(key);
            if (spv) {
                op->override_spv(spv, len);
            }
        }
    }
    op->set_runtime_device(dev, m_cmdpool_, pipeline_cache_);
    op->setAttribute(attributes);

    size_t current_op_idx = node_ops_.size();
    // Record each input's current (concrete) shape BEFORE moving inputs away,
    // so Run()'s per-node node_input_shapes_[node_idx] lookup stays in sync
    // with node_ops_ — the two vectors MUST stay parallel (Run indexes them by
    // node_idx). The post-process inputs are already-concrete output tensors,
    // so this just captures their live shape (reshape_view to the same shape
    // is a no-op at execute time).
    std::vector<std::vector<int>> post_input_shapes;
    post_input_shapes.reserve(inputs.size());
    std::vector<bool> post_input_vd;
    post_input_vd.reserve(inputs.size());
    for (const auto &in : inputs) {
        if (in) {
            post_input_shapes.push_back(in->getShape());
        } else {
            post_input_shapes.emplace_back();
        }
        // Post-process inputs are concrete output tensors (no converter
        // annotation) — conservatively mark dynamic so consumers readback.
        post_input_vd.push_back(true);
    }
    node_ops_.push_back(std::move(op));
    node_input_tensors_.push_back(std::move(inputs));
    node_output_tensors_.push_back(std::move(outputs));
    node_input_shapes_.push_back(std::move(post_input_shapes));
    node_input_value_dynamic_.push_back(std::move(post_input_vd));
    // Keep node_host_shapes_ parallel with node_ops_ (Run indexes both by
    // node_idx). Post-process ops never carry a host shape expression.
    node_host_shapes_.emplace_back();

    std::vector<int> post_process_dependencies;
    if (!level_node_indices_.empty()) {
        const auto &last_level_indices = level_node_indices_.back();
        post_process_dependencies.insert(post_process_dependencies.end(),
                                         last_level_indices.begin(),
                                         last_level_indices.end());
    }
    node_dependency_indices_.resize(current_op_idx + 1);
    node_dependency_indices_[current_op_idx] =
        std::move(post_process_dependencies);

    size_t new_level_idx = level_node_indices_.size();
    level_node_indices_.resize(new_level_idx + 1);
    level_node_indices_[new_level_idx].push_back(node_ops_.size() - 1);
    real_outputs_.clear();
    for (size_t i = 0; i < outputs.size(); ++i) {
        real_outputs_["post_" + convert_optype_to_string(ops) +
                      std::to_string(i)] = outputs[i];
    }
    run_static_tables_valid_ = false;
}

// Phase 4-r2 shape-chain host-ification: evaluate a Reshape's parsed
// vkop_host_shape term list from LIVE tensor metadata and push the result
// to the op. Called right before onExecute every round — a REF term may
// reference a tensor produced earlier in the SAME round, whose dims are
// only final once its producer has run, so this cannot be hoisted to
// LoadModel. Replaces the GPU int64 chain (Shape/Gather/Concat) the
// converter deleted: zero GPU dispatches, zero readbacks for the target.
void Runtime::eval_host_target_shape(size_t node_idx) {
    if (node_idx >= node_host_shapes_.size())
        return;
    const auto &terms = node_host_shapes_[node_idx];
    if (terms.empty())
        return;
    std::vector<int> dims;
    dims.reserve(terms.size());
    for (const auto &t : terms) {
        if (t.is_const) {
            dims.push_back(t.cval);
            continue;
        }
        if (!t.src) {
            throw std::runtime_error("vkop_host_shape: null REF tensor");
        }
        const auto s = t.src->dims();
        if (t.dim_idx < 0 || t.dim_idx >= static_cast<int>(s.size())) {
            throw std::runtime_error("vkop_host_shape: dim_idx " +
                                     std::to_string(t.dim_idx) +
                                     " out of range for REF tensor (rank " +
                                     std::to_string(s.size()) + ")");
        }
        dims.push_back(s[static_cast<size_t>(t.dim_idx)]);
    }
    node_ops_[node_idx]->set_host_target_shape(dims);
}

// Fold this round's per-initializer bind counts into the cross-round totals
// and reset the per-round map. Called at the end of each Run() while
// weight_prof_ is on. Counting is per ROUND, not per dispatch: with
// record-once-replay active a CACHED op replays its recorded command buffers
// without re-entering the bind path, so its weight is counted once for the
// round rather than once per replay. That is the quantity the residency
// decision wants ("is this weight read every round?"), not a dispatch census.
void Runtime::weight_prof_finish_round() {
    ++weight_prof_rounds_;
    weight_prof_round_distinct_.push_back(
        static_cast<int>(weight_prof_round_hits_.size()));
    weight_prof_total_read_bytes_ += weight_prof_round_read_bytes_;
    weight_prof_round_read_bytes_ = 0;
    for (const auto &kv : weight_prof_round_hits_) {
        weight_prof_total_hits_[kv.first] += kv.second;
    }
    weight_prof_round_hits_.clear();
}

// Print the two tables the weight-tiering decision needs: what is resident,
// and how often each resident byte was actually bound by a MatMul. Hottest
// first. NEVER = never bound in any round, the bytes that could live on the
// host; OCCASIONAL = bound in fewer rounds than were observed, which needs a
// prefetch policy rather than permanent demotion.
void Runtime::weight_prof_report() {
    if (!weight_prof_ || weight_prof_rounds_ == 0) {
        return;
    }
    size_t resident_bytes = 0;
    for (const auto &p : weight_prof_resident_) {
        resident_bytes += p.second;
    }
    // "shared" counts initializers with more than one consumer NODE, from the
    // same map the load-time pooling uses (consumers[]). ref_cnt_ is not that
    // number: every initializer is stamped set_ref_cnt_forever() so pool
    // recycling never frees it, so reading it here would report a flat 100%.
    size_t shared_count = 0;
    for (const auto &kv : weight_prof_resident_) {
        auto c = weight_prof_consumers_.find(kv.first);
        if (c != weight_prof_consumers_.end() && c->second > 1) {
            ++shared_count;
        }
    }
    const double mib = 1024.0 * 1024.0;
    const double rounds = static_cast<double>(weight_prof_rounds_);
    fprintf(stderr,
            "[weightprof] resident: %zu initializers, %.2f MiB device-local, "
            "%zu shared (>1 consumer node)\n",
            weight_prof_resident_.size(), resident_bytes / mib, shared_count);
    fprintf(stderr, "[weightprof] rounds observed: %ld\n", weight_prof_rounds_);
    fprintf(stderr, "[weightprof] %10s %13s  %s\n", "bytes", "hits/round",
            "name");
    for (const auto &p : weight_prof_resident_) {
        auto it = weight_prof_total_hits_.find(p.first);
        double hits = it == weight_prof_total_hits_.end()
                          ? 0.0
                          : static_cast<double>(it->second);
        fprintf(stderr, "[weightprof] %8.2fMiB %13.3f  %s\n", p.second / mib,
                hits / rounds, p.first.c_str());
    }
    // The two decision buckets, listed individually with their byte sizes so
    // the total that could be dropped is on the last line of each block.
    size_t never_bytes = 0;
    size_t never_n = 0;
    size_t occ_bytes = 0;
    size_t occ_n = 0;
    fprintf(stderr,
            "[weightprof] --- NEVER (bound by no MatMul this run) ---\n");
    for (const auto &p : weight_prof_resident_) {
        if (weight_prof_total_hits_.count(p.first)) {
            continue;
        }
        ++never_n;
        never_bytes += p.second;
        fprintf(stderr, "[weightprof] %8.2fMiB  %s\n", p.second / mib,
                p.first.c_str());
    }
    fprintf(stderr, "[weightprof] NEVER: %zu initializers, %.2f MiB\n", never_n,
            never_bytes / mib);
    fprintf(stderr,
            "[weightprof] --- OCCASIONAL (bound in < %ld of %ld rounds) ---\n",
            weight_prof_rounds_, weight_prof_rounds_);
    for (const auto &p : weight_prof_resident_) {
        auto it = weight_prof_total_hits_.find(p.first);
        if (it == weight_prof_total_hits_.end()) {
            continue;
        }
        double hits = static_cast<double>(it->second);
        if (hits >= rounds) {
            continue; // bound at least once every round: hot, keep it resident
        }
        ++occ_n;
        occ_bytes += p.second;
        fprintf(stderr, "[weightprof] %8.2fMiB  %13.3f  %s\n", p.second / mib,
                hits / rounds, p.first.c_str());
    }
    fprintf(stderr, "[weightprof] OCCASIONAL: %zu initializers, %.2f MiB\n",
            occ_n, occ_bytes / mib);
    fprintf(stderr,
            "[weightprof] droppable (NEVER + OCCASIONAL): %.2f MiB of %.2f MiB "
            "(%.1f%%)\n",
            (never_bytes + occ_bytes) / mib, resident_bytes / mib,
            resident_bytes
                ? 100.0 * static_cast<double>(never_bytes + occ_bytes) /
                      static_cast<double>(resident_bytes)
                : 0.0);
    // Read-bytes per round: what a host-residency policy would have to move
    // over the bus each token if every weight lived in host memory. Compare it
    // with the device's measured PCIe bandwidth to get the paging floor. On a
    // dense decoder it converges on the resident total (every byte is read
    // every round, several of them twice); a routed model would read a
    // fraction, and that fraction is the whole point of tiering.
    const double read_mib =
        static_cast<double>(weight_prof_total_read_bytes_) / (mib * rounds);
    fprintf(stderr,
            "[weightprof] read bytes/round: %.2f MiB (%.1f%% of resident) "
            "= %.3f GiB/s at 60 fps\n",
            read_mib,
            resident_bytes ? 100.0 * read_mib / (resident_bytes / mib) : 0.0,
            read_mib * 60.0 / 1024.0);
}

void Runtime::TraceNode(const std::string &name) {
    for (auto &op : node_ops_) {
        if (op->get_name() == name) {
            op->enable_trace();
            break;
        }
    }
}

} // namespace core
} // namespace vko // namespace vkop
