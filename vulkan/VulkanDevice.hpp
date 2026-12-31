// Copyright 2025 @junka
#ifndef SRC_VULKANDEVICE_HPP_
#define SRC_VULKANDEVICE_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "core/KernelSelect.hpp"
#include "vulkan/VMA.hpp"
// The cm2 property structs, for the same reason the .cpp includes it: this
// project builds against 1.3.275 headers that predate VK_NV_cooperative_matrix2,
// and the workgroup-scope query below names them. The header collapses to
// nothing on a 1.4+ toolchain.
#include "vulkan/vulkan_cm2_compat.hpp"

namespace vkop {

class DescriptorBufferPool;

// Drop every thread's VkBuffer -> device address cache. Called from the
// VulkanBuffer destroy paths: a freed VkBuffer handle can be reissued by a
// later vkCreateBuffer with a different address, so a cached entry must not
// outlive its handle.
void invalidate_buffer_address_cache();

constexpr int kInflight = 2;
class VulkanQueue {
  public:
    VulkanQueue(uint32_t familyIdx, VkQueue queue)
        : familyIdx_(familyIdx), queue_(queue) {}
    ~VulkanQueue() = default;

    VkQueue getQueue() const { return queue_; }
    uint32_t getFamilyIdx() const { return familyIdx_; }
    // Monotonic submit counter: incremented on every vkQueueSubmit through
    // this queue. The runtime's level-batching uses it to DETECT synchronous
    // readbacks (copyToCPU does its own cmd.submit+wait on this same queue)
    // — if the counter advanced during a level's onExecute recording, that
    // level contained a sync readback, so the batch MUST be flushed before
    // it (the readback relied on the producer already being queued, which
    // single-queue FIFO ordering only guarantees if prior levels submitted).
    uint64_t submitCount() const { return submit_count_; }
    void bumpSubmitCount() { submit_count_++; }

  private:
    uint32_t familyIdx_;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint64_t submit_count_ = 0;
};

// One probed shader capability, split into the three questions that actually
// differ: `available` = the extension enumerated (or the feature is core in
// this apiVersion), `supported` = the driver reported the bit, `enabled` = the
// bit was handed to vkCreateDevice and the device came up with it. A kernel
// gate must read `enabled`; the [devcaps] dump prints all three so a bit the
// driver offers but this engine does not ask for yet shows up as "supported,
// off" instead of a flat false.
struct DeviceCap {
    bool available = false;
    bool supported = false;
    bool enabled = false;
};

// Shader-level features the compute kernels could use. The names map 1:1 onto
// VK_KHR_shader_float16_int8, VK_KHR_16bit_storage, VK_KHR_8bit_storage,
// VK_EXT_shader_atomic_float (fp32 add, buffer and workgroup scope),
// VK_NV_shader_atomic_float16_vector, VK_KHR_shader_subgroup_rotate,
// VK_KHR_workgroup_memory_explicit_layout (plus its scalar-block and 8/16-bit
// sub-features) and VK_KHR_zero_initialize_workgroup_memory. Nothing routes on
// these yet (core::DeviceTraits carries the enabled subset for the table-driven
// selector); this exists so the probe can be verified per box before a kernel
// depends on it.
struct ShaderCapabilities {
    DeviceCap shader_float16;
    DeviceCap shader_int8;
    // shaderInt64 (a Vulkan 1.0 core feature, so it lives in
    // VkPhysicalDeviceFeatures rather than any feature2 chain). Needed by the
    // int64 data kernels: without it a shader cannot do 64-bit integer
    // ARITHMETIC, which is what turns an int64 tensor into another type. Ops
    // that only move int64 bytes as opaque ivec2 words (concat/gather/expand)
    // do not need it and keep working either way.
    DeviceCap shader_int64;
    DeviceCap storage_buffer_16bit;
    DeviceCap storage_buffer_8bit;
    DeviceCap uniform_storage_8bit;
    DeviceCap f32_global_atomic_add;
    DeviceCap f32_shared_atomic_add;
    DeviceCap f16x2_global_atomic_add;
    DeviceCap subgroup_rotate;
    DeviceCap subgroup_rotate_clustered;
    DeviceCap wmem_explicit_layout;
    DeviceCap wmem_explicit_scalar_block;
    DeviceCap wmem_explicit_8bit_access;
    DeviceCap wmem_explicit_16bit_access;
    DeviceCap zero_init_wmem;
    // VK_EXT_descriptor_indexing (core in Vulkan 1.2) bits the descriptor
    // backend actually asks to have enabled, not just reported. `supported`
    // tracks descriptorBindingStorageBufferUpdateAfterBind; the individual
    // per-type UAB bits are in VulkanDevice::supports_update_after_bind().
    DeviceCap descriptor_indexing;
    // descriptorBindingPartiallyBound: lets a layout leave bindings the op
    // never populates undefined (the buffer shaders declare optional SSBOs).
    DeviceCap descriptor_partially_bound;
    // VK_EXT_descriptor_buffer: the whole descriptor backend runs out of a
    // host-visible descriptor buffer instead of pools/sets when this is
    // enabled.
    DeviceCap descriptor_buffer;
    // VK_EXT_device_generated_commands: the device can build dispatch
    // sequences from an indirect commands layout + execution set. Not
    // promoted into core, so the header guard always stays. `enabled` also
    // means every entry point resolved and the device reports compute in
    // supportedIndirectCommandsShaderStages (see initDeviceGeneratedCommands).
    // Off unless VKOP_DGC is set; DGC and the existing replay path are
    // independent, so this never changes a run that does not opt in. When
    // enabled, Runtime and Operator select DGC for descriptor-free BDA work.
    DeviceCap device_generated_commands;
    // VK_EXT_shader_float8 (NOT core in 1.4 -- it stays an extension, so a 1.4
    // core feature struct never carries it and the header guard has to stay).
    // shader_float8 enables OpTypeFloat 8 plus the float<->fp8 conversion
    // instructions; shader_float8_coopmat additionally allows E4M3/E5M2
    // operands in a cooperative matrix. They are separate bits because a
    // device can decode fp8 without an fp8 MMA.
    DeviceCap shader_float8;
    DeviceCap shader_float8_coopmat;
    DeviceCap shader_bfloat16;
    DeviceCap shader_bfloat16_coopmat;
    DeviceCap vulkan_memory_model;
    // VK_KHR_shader_integer_dot_product, promoted to Vulkan 1.3 core.
    // Enabling the bit is what lets a module carry `OpCapability DotProduct`;
    // without it the driver rejects the whole module at pipeline creation, so
    // a dot-product kernel must gate on `enabled` and nothing else.
    //
    // Whether the *packed* form is accelerated is a PROPERTY, not a feature:
    // see VulkanDevice::supports_dot_product_packed_signed(). This device
    // reports integerDotProduct8BitSignedAccelerated = false while the packed
    // 4x8 signed form is accelerated, so a gate that only asked "is the
    // feature on" would pick a code path the driver emulates.
    DeviceCap integer_dot_product;
    // VK_NV_cooperative_vector (GLSL GL_NV_cooperative_vector). This is the
    // *vector* MMA (coopVecMatMul), NOT the matrix MMA of
    // VK_KHR_cooperative_matrix, and it is a separate extension that never
    // promotes into core. `cooperative_vector` is the feature bit OpCapability
    // CooperativeVectorNV needs; OpCapability is module-wide, so a coopvec
    // kernel is its own module and must gate on `enabled`. The training bit
    // (outer product / reduce-sum accumulate) is tracked separately because it
    // is a distinct capability and nothing uses it yet.
    DeviceCap cooperative_vector;
    DeviceCap cooperative_vector_training;
    // VK_NV_cooperative_matrix2 (GLSL GL_NV_cooperative_matrix2), the tensor
    // addressing / workgroup-scope extension of the KHR matrix MMA. Two bits,
    // not one, because the engine enables exactly these two out of the seven
    // the extension reports and a route must be able to tell which it may rely
    // on:
    //   cm2_tensor_addressing -- coopMatLoadTensorNV loads a fragment straight
    //     out of a tensor layout (global memory), with no shared staging.
    //   cm2_workgroup_scope   -- gl_ScopeWorkgroup cooperative matrices, i.e.
    //     one matrix covering the whole workgroup instead of one per subgroup.
    //     This is the half that actually pays for this GEMM; a subgroup-scope
    //     cm2 kernel is correct but slower than the dp4a tile.
    // The remaining five (blockLoads, flexibleDimensions, reductions,
    // conversions, perElementOperations) are NOT enabled here: the kernel uses
    // none of them, and every bit put in the device chain is a requirement some
    // driver has to satisfy. Enabling only what the module needs is also what
    // lets the trait mean "the kernel can run" rather than "the extension is
    // advertised".
    DeviceCap cm2_tensor_addressing;
    DeviceCap cm2_workgroup_scope;
    // VK_EXT_cooperative_matrix_maintenance1: the fragment primitives. Three
    // bits, individually, because the fragment-softmax Attention module needs
    // exactly these three and enabling any other is a requirement with no
    // consumer (see vulkan_cm2_compat.hpp). The module's OpCapability set is
    // what defines "this kernel can run":
    //   m1_reductions    -- coopMatReduceEXT (CooperativeMatrixReductionsEXT)
    //   m1_per_element   -- coopMatPerElementEXT (...PerElementOperationsEXT)
    //   m1_conversions   -- the ACC(float)->UseA(bf16) constructor
    //                       (CooperativeMatrixConversionsEXT). NOT shared with
    //                       cm2: its conversions bit is a different capability.
    // The combined verdict ops/Attention keys on ANDs the three; m1_available
    // says the extension enumerated at all, so [devcaps] can tell "extension
    // absent" from "driver reported a bit 0".
    DeviceCap m1_available;
    DeviceCap m1_reductions;
    DeviceCap m1_per_element;
    DeviceCap m1_conversions;
};

// Device-scoped VK_EXT_descriptor_buffer state, resolved once in the
// VulkanDevice constructor. Returned by descriptor_buffer_info() only when the
// feature is enabled, every entry point resolved, and BDA is usable (the
// extension addresses the descriptor buffer through a device address).
struct DescriptorBufferInfo {
#ifdef VK_EXT_descriptor_buffer
    PFN_vkGetDescriptorSetLayoutSizeEXT getLayoutSize = nullptr;
    PFN_vkGetDescriptorSetLayoutBindingOffsetEXT getBindingOffset = nullptr;
    PFN_vkGetDescriptorEXT getDescriptor = nullptr;
    PFN_vkCmdBindDescriptorBuffersEXT cmdBindBuffers = nullptr;
    PFN_vkCmdSetDescriptorBufferOffsetsEXT cmdSetOffsets = nullptr;
#endif
    // Turns each VkDescriptorBufferInfo into a VkDescriptorAddressInfoEXT.
    PFN_vkGetBufferDeviceAddress getBufferAddress = nullptr;

    VkDeviceSize offsetAlignment = 1;
    VkDeviceSize storageBufferSize = 0;
    VkDeviceSize uniformBufferSize = 0;
    VkDeviceSize storageImageSize = 0;
    VkDeviceSize sampledImageSize = 0;
    VkDeviceSize combinedImageSamplerSize = 0;
    VkDeviceSize storageTexelBufferSize = 0;
    VkDeviceSize uniformTexelBufferSize = 0;

    bool valid() const;
    VkDeviceSize sizeFor(VkDescriptorType type) const;
};

// One sequence of the canonical DGC layout: [EXECUTION_SET u32][PUSH_CONSTANT
// 128 B][DISPATCH 12 B]. Every engine pipeline caps push constants at 128 B,
// so one layout can drive any of them; the offsets live next to the struct in
// vulkan/DgcBatch.cpp.
constexpr uint32_t kDgcMaxPushConstantBytes = 128;
constexpr uint32_t kDgcSequenceStride = 4 + kDgcMaxPushConstantBytes + 12;

// Device-scoped VK_EXT_device_generated_commands state. The extension is not
// core even in 1.4, and the 1.3.275 headers ship no symbols for it, so this
// struct (and every consumer) is behind the extension guard and the entry
// points are resolved through vkGetDeviceProcAddr. The old 1.3 loader does not
// export the new vkCmd* names, but it forwards vkGetDeviceProcAddr to the ICD,
// which is why resolution follows the descriptor-buffer pattern rather than
// linking against the symbols.
struct DeviceGeneratedCommandsInfo {
#ifdef VK_EXT_device_generated_commands
    PFN_vkGetGeneratedCommandsMemoryRequirementsEXT getMemoryRequirements =
        nullptr;
    PFN_vkCreateIndirectExecutionSetEXT createExecutionSet = nullptr;
    PFN_vkDestroyIndirectExecutionSetEXT destroyExecutionSet = nullptr;
    PFN_vkUpdateIndirectExecutionSetPipelineEXT updateExecutionSetPipeline =
        nullptr;
    PFN_vkCreateIndirectCommandsLayoutEXT createLayout = nullptr;
    PFN_vkDestroyIndirectCommandsLayoutEXT destroyLayout = nullptr;
    PFN_vkCmdPreprocessGeneratedCommandsEXT cmdPreprocess = nullptr;
    PFN_vkCmdExecuteGeneratedCommandsEXT cmdExecute = nullptr;
#endif
    // Device facts copied out of VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT.
    uint32_t maxPipelineCount = 0;
    uint32_t maxShaderObjectCount = 0;
    uint32_t maxSequenceCount = 0;
    uint32_t maxTokenCount = 0;
    uint32_t maxTokenOffset = 0;
    uint32_t maxIndirectStride = 0;
    VkShaderStageFlags supportedStages = 0;
    VkShaderStageFlags supportedPipelineBindingStages = 0;
    VkShaderStageFlags supportedShaderBindingStages = 0;
    uint32_t supportedInputModes = 0;
    bool transformFeedback = false;
    bool multiDrawIndirectCount = false;
    // VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT::dynamicGeneratedPipelineLayout.
    bool dynamicGeneratedPipelineLayout = false;

    bool valid() const {
#ifdef VK_EXT_device_generated_commands
        return getMemoryRequirements && createExecutionSet &&
               destroyExecutionSet && updateExecutionSetPipeline &&
               createLayout && destroyLayout && cmdPreprocess && cmdExecute;
#else
        return false;
#endif
    }
};

class FeatureChain;

class VulkanDevice {

  private:
    using QueueFamily = std::tuple<uint32_t, uint32_t, VkQueueFlags>;

    // Fills every cached property (limits, subgroup, coopmat, dot product,
    // descriptor buffer, host image copy, host import alignment).
    VkPhysicalDeviceProperties getProperties();
#ifdef VK_KHR_cooperative_matrix
    void queryCooperativeMatrixProperties();
#endif
#ifdef VK_NV_cooperative_matrix
    // The legacy NV property table (pre-KHR drivers such as NVIDIA L20 on
    // 535.x). The KHR query above only resolves when VK_KHR_cooperative_matrix
    // is present; this one lets the engine run the GL_NV_cooperative_matrix
    // kernels on a device that never advertises the KHR extension.
    void queryNvCooperativeMatrixProperties();
#endif
    // Enumerate VK_NV_cooperative_matrix2's flexible-dimensions table: the
    // granulariy rows that say which (M, N, K) a workgroup-scope cm2 kernel may
    // be specialized to. Not the same source as queryCooperativeMatrixProperties
    // -- measured on Ada, the KHR table contributes zero workgroup-scope rows.
    void queryCm2FlexibleProperties();
#ifdef VK_NV_cooperative_vector
    // Enumerate the VkCooperativeVectorPropertiesNV combo list. Prefers the
    // loader's vkGetPhysicalDeviceCooperativeVectorPropertiesNV; falls back to
    // a short-lived ICD-only instance when the loader does not resolve it (see
    // queryCoopvecPropsViaIcd).
    void queryCooperativeVectorProperties();
    // Safe fallback for a loader that returns NULL for the coopvec properties
    // entry point (Thor's libvulkan.so.1.3.290). Creates an ICD-only instance
    // through the ICD's own vk_icdGetInstanceProcAddr and queries combos on the
    // ICD's own physical device. Never hands the loader's dispatchable handles
    // to the ICD -- doing so SIGSEGVs (see the .cpp for the details).
    bool queryCoopvecPropsViaIcd(
        std::vector<VkCooperativeVectorPropertiesNV> &out);
#endif

    bool
    createLogicalDevice(const VkPhysicalDeviceProperties &deviceProperties);

    uint32_t findComputeQueueFamily();

    std::vector<VkDeviceQueueCreateInfo>
    setupQueueCreateInfo(std::vector<std::vector<float>> &queue_priority);

    // Queues created per family: up to kInflight, never more than the family
    // offers. A single compute family with two queues is what makes the
    // dual-lane submit work on devices that expose only one compute family --
    // the old (kInflight + 1) / 2 collapsed to 1 whenever kInflight == 2, so
    // those devices always fell back to single-queue.
    static uint32_t queuesPerFamily(uint32_t family_count) {
        return std::min<uint32_t>(family_count, static_cast<uint32_t>(kInflight));
    }

    // Probe (not assert) the image backend's format/usage matrix. Logs the
    // first missing combination into image_unsupported_reason_ and leaves
    // m_support_images_ false instead of aborting, so a device with no image
    // support still yields a usable VulkanDevice for the buffer backend.
    void checkImageFormatSupport();

    // Registers every feature struct this engine may enable, each gated on
    // the extension list and on `api_version` (min of instance and device).
    void addFeatureProbes(FeatureChain &chain, uint32_t api_version,
                          const std::set<std::string> &extensions);
    template <typename T> void pickDescriptorIndexing(const T &q, T &e);

    // Creates a HOST_TRANSFER image and transitions it on the host; false
    // when the advertised host image copy cannot actually be used.
    bool probeHostImageCopy();

    // Resolve vkGetBufferDeviceAddress (or its KHR alias on pre-1.2 devices)
    // and run a one-shot create/allocate/get-address probe. Any failure
    // downgrades the feature to unsupported so every consumer takes the
    // descriptor path.
    void initBufferDeviceAddress();
    bool probeBufferDeviceAddress();
    // Resolve the VK_EXT_descriptor_buffer entry points and validate the
    // per-type descriptor sizes. Called after initBufferDeviceAddress(), since
    // a descriptor buffer is addressed by VkDeviceAddress. Any failure
    // downgrades the feature so pipelines keep using descriptor sets.
    void initDescriptorBuffer();
    // Resolve the VK_EXT_device_generated_commands entry points and validate
    // the properties the DGC batch relies on (compute stages, token count,
    // stride, pipeline count). Called after initBufferDeviceAddress(), since a
    // DGC indirect/preprocess address is a VkDeviceAddress. Any failure
    // downgrades the feature so the replay path is untouched.
    void initDeviceGeneratedCommands();

    // First memory type in `type_bits` whose flags include `want`, or -1.
    int32_t findMemoryType(uint32_t type_bits,
                           VkMemoryPropertyFlags want) const;

    static std::shared_ptr<VulkanQueue>
    pickQueue(const std::vector<std::shared_ptr<VulkanQueue>> &queues,
              uint32_t idx) {
        const uint32_t slot = (idx % 2) * kInflight / 2 + idx / 2;
        return queues[slot % queues.size()];
    }

  public:
    explicit VulkanDevice(VkPhysicalDevice physicalDevice_);
    ~VulkanDevice();

    // Getters
    VkDevice getLogicalDevice() const { return logicalDevice_; }
    VkPhysicalDevice getPhysicalDevice() const { return physicalDevice_; }
    size_t getNumComputeQueues() const { return computeQueues_.size(); }
    // GPU SM count from VkPhysicalDeviceShaderSMBuiltinsPropertiesNV
    // (VK_NV_shader_sm_builtins), 0 when the driver does not report it.
    // Unlike most properties, this struct is answered by
    // vkGetPhysicalDeviceProperties2 even when the extension is not enabled
    // on the device, so it is queried unconditionally in getProperties().
    // Feeds DeviceTraits::sm_count / core::sm_estimate().
    uint32_t shader_sm_count() const { return m_shader_sm_count_; }

    // minStorageBufferOffsetAlignment (>= 1). A binding that points an SSBO
    // at a non-zero byte offset (the Slice/Split zero-copy range-view fast
    // path) must keep that offset a multiple of this, so the op gates on it
    // before aliasing.
    VkDeviceSize minStorageBufferOffsetAlignment() const {
        return min_sb_offset_align_;
    }

    std::shared_ptr<VulkanQueue> getComputeQueue(uint32_t idx = 0) const {
        return pickQueue(computeQueues_, idx);
    }

    std::string getDeviceName() const { return deviceName_; }

    std::vector<QueueFamily> getComputeQueueFamilyIndex() const {
        return computeQueueIdxs_;
    }
    std::vector<QueueFamily> getGraphicsQueueFamilyIndex() const {
        return graphicsQueueIdxs_;
    }

    std::shared_ptr<VulkanQueue> getGraphicsQueues(uint32_t idx = 0) const {
        return pickQueue(graphicsQueues_, idx);
    }

    // Dedicated transfer-only queue (a family with VK_QUEUE_TRANSFER_BIT but
    // neither COMPUTE nor GRAPHICS). Null when the driver exposes no such
    // family, or when timeline semaphores are unavailable (the cross-queue
    // hand-off below needs them), or when VKOP_NO_TRANSFER_QUEUE is set. Always
    // gate on has_dedicated_transfer_queue() -- callers that get null keep
    // submitting copies on the compute queue, which is the universal path.
    std::shared_ptr<VulkanQueue> getTransferQueue(uint32_t idx = 0) const {
        return transferQueues_.empty()
                   ? nullptr
                   : transferQueues_[idx % transferQueues_.size()];
    }
    bool has_dedicated_transfer_queue() const {
        return !transferQueues_.empty();
    }
    uint32_t transfer_queue_family_index() const {
        return transferQueueIdxs_.empty() ? ~0u
                                          : std::get<0>(transferQueueIdxs_[0]);
    }
    // Families every buffer must be CONCURRENT-shared across so a copy on the
    // transfer queue is legal. Empty means the old EXCLUSIVE behaviour: either
    // there is no dedicated transfer queue, or the selected compute family is
    // the only family the engine copies on.
    const std::vector<uint32_t> &buffer_sharing_families() const {
        return buffer_sharing_families_;
    }
    // Record `record(cmd)` into a transfer-family command buffer, submit it on
    // the dedicated transfer queue, wait for it on the host, then order every
    // compute queue behind the timeline signal so later dispatches observe the
    // bytes without a device-wide drain. Returns false (and records nothing
    // durable) when there is no dedicated transfer queue, in which case the
    // caller keeps its compute-queue copy. Synchronous by contract: `record`
    // may not touch engine state that outlives the call.
    bool vulkan_transfer_submit(
        const std::function<void(VkCommandBuffer)> &record);

    // Completion signal of an asynchronous transfer copy: the timeline
    // semaphore plus the value that fires when the copy has executed.
    struct TransferSignal {
        VkSemaphore semaphore = VK_NULL_HANDLE;
        uint64_t value = 0;
        explicit operator bool() const { return semaphore != VK_NULL_HANDLE; }
    };
    // Record `record` into a transfer-family command buffer and submit it on the
    // dedicated transfer queue WITHOUT a host wait, so the caller can keep
    // recording compute while the copy runs. `waits` are ordered before the copy
    // on the transfer queue (the WAR edge against producers). The returned
    // signal must be waited on by every consumer; the caller must not touch the
    // bytes `record` read until the signal fires. Returns a null signal when
    // there is no dedicated transfer queue, in which case the caller keeps its
    // synchronous compute-queue copy.
    TransferSignal vulkan_transfer_submit_async(
        const std::function<void(VkCommandBuffer)> &record,
        const std::vector<std::pair<VkSemaphore, uint64_t>> &waits);
    // Block the host until a signal from vulkan_transfer_submit_async has fired.
    void wait_transfer_signal(const TransferSignal &signal);

    float getTimestampPeriod() const { return timestampPeriod_; }
    uint32_t getMaxImageArrayLayers() const { return maxImageArrayLayers_; }
    uint32_t getMaxImageDimension2D() const { return maxImageDimension2D_; }

    // Workgroup shared-memory limit (VkPhysicalDeviceLimits::
    // maxComputeSharedMemorySize). `maxComputeSharedMemorySize()` is the raw
    // reported limit; `sharedMemoryBudget()` is the EFFECTIVE budget -- the
    // reported value (or VKOP_SHARED_MEMORY_BYTES when set) possibly raised by
    // probeSharedMemoryLimit(). Shaders that adapt their shared arrays via
    // specialization constant 255 receive the effective budget.
    uint32_t maxComputeSharedMemorySize() const {
        return max_compute_shared_memory_;
    }
    uint32_t sharedMemoryBudget() const { return shared_memory_budget_; }
    bool sharedMemoryProbed() const { return shared_memory_probed_; }
    // Empirically discover the driver's real workgroup shared-memory ceiling by
    // creating pipelines from shaders/buffer/smem_probe.comp (whose workgroup
    // array is sized by specialization constant 255) at ascending byte sizes.
    // Some drivers under-report maxComputeSharedMemorySize (Adreno 650 reports
    // 32 KiB yet accepted the old 48,384 B matmul module). Returns true when
    // the effective budget was raised above the reported limit. Idempotent.
    bool probeSharedMemoryLimit(const uint32_t *spirv, size_t spirv_bytes);

    bool checkHostImageCopyDstLayoutSupport(VkImageLayout layout) {
        return std::any_of(copyDstLayout_.begin(), copyDstLayout_.end(),
                           [layout](VkImageLayout i) { return i == layout; });
    }
    void wait_all_done();
    // VKOP_NO_HOST_IMAGE_COPY=1 forces the regular staging-buffer paths:
    // vkCopyMemoryToImageEXT's host pointer points into arbitrary host RAM
    // with no VkDeviceMemory behind it, so a RenderDoc capture cannot
    // snapshot the transferred pixels.
    bool is_support_host_image_copy() const {
        static const bool disabled =
            std::getenv("VKOP_NO_HOST_IMAGE_COPY") != nullptr;
        return m_support_host_image_copy_ && !disabled;
    }
    // The image backend (RGBA image2DArray tensors + image ops) is usable.
    // Probed from the device's format/usage matrix in the constructor rather
    // than asserted, so an image-less device (the Alibaba PPU) still creates a
    // VulkanDevice and runs the buffer backend. VKOP_NO_IMAGES=1 forces the
    // "no image support" answer for A/B on a device that has it; use it to
    // exercise the degraded path without such hardware. Consumers must treat
    // false as "image ops cannot run" and fail by name, never silently fall
    // back to the buffer backend (that would silently change the tensors an op
    // reads).
    bool is_support_images() const {
        static const bool disabled =
            std::getenv("VKOP_NO_IMAGES") != nullptr;
        return m_support_images_ && !disabled;
    }
    // Why is_support_images() is false, for the error a caller raises when it
    // is asked for image work on this device. Empty when images are usable
    // (or when only the env switch disabled them).
    const std::string &image_unsupported_reason() const {
        return image_unsupported_reason_;
    }
    // Host-pointer import (VK_EXT_external_memory_host) enabled at device
    // creation. Buffer ctor imports caller-provided aligned host memory as
    // device memory; see VulkanBuffer's host-import ctor and
    // Tensor::as_host_imported_buffer.
    bool is_support_host_import() const { return m_support_host_import_; }
    // VK_KHR_external_memory_fd + external_semaphore_fd enabled: buffers can be
    // exported as dmabuf fds for a foreign context (core/CudaBridge fallback).
    bool is_support_external_fd() const { return m_support_external_fd_; }
    // The device can export a TIMELINE semaphore as an opaque fd (the async
    // libcuda handoff in core/CudaBridge). Reported by
    // vkGetPhysicalDeviceExternalSemaphoreProperties with a timeline
    // VkSemaphoreTypeCreateInfo; false when either fd extension is absent or
    // the driver cannot export a timeline semaphore. Gated on the cuda route
    // opt-ins (same condition as allocate_exportable()), so plain Vulkan
    // devices without an NVIDIA CUDA stack never report it.
    bool is_support_external_timeline_semaphore() const {
        return m_support_external_timeline_sem_;
    }
    // Allocate buffers EXPORTABLE as dmabuf, so a libcuda context can import
    // the exact tensor bytes (the fallback bridge's zero-copy path). On only
    // when VKOP_CUDA_FALLBACK is set AND the device has the fd extensions, so
    // default runs keep the byte-for-byte allocation they had.
    bool allocate_exportable() const { return m_allocate_exportable_; }
    // External memory handle type used for exportable buffers: DMA_BUF when
    // the driver reports exportable support for it (Thor), else OPAQUE_FD
    // (Ada on b3, whose driver exposes no VK_EXT_external_memory_dma_buf but
    // does export/import OPAQUE_FD through CUDA VMM). 0 when exportable is off
    // or neither handle type is exportable.
    uint32_t external_memory_handle_type() const {
        return m_external_memory_handle_type_;
    }
    // VK_EXT_memory_budget enabled on the logical device.
    bool is_support_memory_budget() const { return m_support_memory_budget_; }
    // limits.nonCoherentAtomSize: vkFlush/InvalidateMappedMemoryRanges ranges
    // must start at a multiple of it and span a multiple of it (or reach the
    // end of the allocation).
    VkDeviceSize non_coherent_atom_size() const {
        return non_coherent_atom_size_;
    }
    // shaderInt64 enabled at device creation. Kernels that do 64-bit integer
    // ARITHMETIC gate on this; byte movers over ivec2 do not.
    // VKOP_NO_SHADER_INT64=1 forces the CPU fallback paths, for A/B.
    bool is_support_shader_int64() const {
        static const bool disabled =
            std::getenv("VKOP_NO_SHADER_INT64") != nullptr;
        return shader_caps_.shader_int64.enabled && !disabled;
    }
    uint32_t host_import_alignment() const { return m_host_import_alignment_; }
    // UMA: the device exposes a single memory heap (Apple, Intel/AMD iGPU),
    // so DEVICE_LOCAL memory is system RAM. A HOST_VISIBLE|DEVICE_LOCAL type
    // alone does not qualify -- a dGPU BAR (ReBAR or not) has one too, with a
    // separate system heap. Ops use this to pick routing thresholds measured
    // on the matching device class; uploads use it to skip staging.
    bool is_unified_memory() const { return m_is_unified_memory_; }
    // VK_KHR_buffer_device_address / Vulkan 1.2 core. True only when the
    // feature was handed to vkCreateDevice, the entry point resolved, and the
    // one-shot allocation probe at device init succeeded. VKOP_NO_BDA keeps
    // the feature out of vkCreateDevice entirely; the extra check makes the
    // getter a hard gate even if a caller reads it before/after init.
    bool is_support_buffer_device_address() const {
        static const bool disabled = std::getenv("VKOP_NO_BDA") != nullptr;
        return m_support_buffer_device_address_ && !disabled;
    }
    // Raw address for a buffer. Throws when BDA is not supported: every
    // caller that can run on a non-BDA device must gate on
    // is_support_buffer_device_address() and keep the descriptor path.
    VkDeviceAddress getBufferDeviceAddress(VkBuffer buffer) const;
    // Memoized VkBuffer -> address (thread-local table, dropped en masse when
    // any buffer handle is destroyed -- a recycled VkBuffer can get a
    // different address). The descriptor-buffer write path binds every
    // operand by VkBuffer each dispatch; re-querying the driver per binding
    // showed up in record-time profiles.
    VkDeviceAddress getBufferDeviceAddressCached(VkBuffer buffer) const;
    bool is_support_timeline_semaphore() const {
        return m_support_timeline_semaphore_;
    }
    // "A CUDA module can be loaded and launched inside this device's command
    // buffers." Two drivers expose that under different names: the modern
    // VK_NV_cuda_kernel_launch (Ada, feature bit + NV entry points) and the
    // older VK_NVX_binary_import (Tegra/Thor, NVX entry points, no feature
    // struct). core/CudaBridge picks the entry points off this flag, so this
    // is the one gate; VKOP_NO_CUDA_LAUNCH keeps both out.
    bool is_support_cuda_kernel_launch() const {
        static const bool disabled = std::getenv("VKOP_NO_CUDA_LAUNCH") != nullptr;
        if (disabled) return false;
        return m_support_cuda_kernel_launch_ || m_support_cu_binary_import_;
    }
    // Which of the two APIs backed the flag above (NVX when the modern one is
    // absent). Only CudaBridge reads it, and only after
    // is_support_cuda_kernel_launch() is true.
    bool cuda_launch_uses_nvx() const {
        return !m_support_cuda_kernel_launch_ && m_support_cu_binary_import_;
    }
    bool is_support_nv_tensor_core() const { return m_support_nv_tensor_core_; }
    bool is_support_cooperate_matrix() const {
        return m_support_cooperate_matrix_;
    }
    // Legacy VK_NV_cooperative_matrix usable for compute: the NV feature bit
    // was enabled on the logical device and the physical device reported a
    // supported stage. Separate from is_support_cooperate_matrix() (KHR) --
    // NV-only drivers (L20 / 535.x) must never be offered KHR-compiled
    // cooperative-matrix SPIR-V, which SEGFAULTs inside
    // vkCreateComputePipelines there.
    bool is_support_nv_coopmat() const {
        return m_support_nv_tensor_core_ &&
               m_nv_coopmat_supported_stages_ != 0;
    }
    uint32_t nv_coopmat_supported_stages() const {
        return m_nv_coopmat_supported_stages_;
    }
    // cooperativeMatrixSupportedStages as reported by the physical device.
    // MoltenVK advertises the KHR extension and the feature bool, but reports
    // 0 supported stages — a combo that fails at pipeline creation, so the
    // feature gate below must treat 0 stages as "not usable".
    uint32_t coopmat_supported_stages() const {
        return m_coopmat_supported_stages_;
    }
    // VK_NV_cooperative_vector feature bit as enabled on the logical device.
    // Separate from coopmat: this is the vector MMA (coopVecMatMul), an
    // independent extension a device may have with or without coopmat.
    bool is_support_cooperative_vector() const {
        return m_support_cooperative_vector_;
    }
    // VK_NV_cooperative_matrix2's two enabled bits, individually. A cm2 module
    // needs BOTH, so the combined verdict the selector keys on is the
    // DeviceTraits::coopmat2 flag; these two exist so [devcaps] and a probe can
    // say which half a driver refused.
    bool is_support_cm2_tensor_addressing() const {
        return shader_caps_.cm2_tensor_addressing.enabled;
    }
    bool is_support_cm2_workgroup_scope() const {
        return shader_caps_.cm2_workgroup_scope.enabled;
    }
    // VK_EXT_cooperative_matrix_maintenance1's three enabled fragment bits,
    // ANDed: this is what a maintenance1 module (the fragment-softmax
    // Attention) requires to be creatable. False on a device with the
    // extension absent OR with any one bit 0 -- both mean the module cannot
    // run, and the selector treats them the same. The individual accessors
    // below exist so [devcaps] and a probe can say which one is missing.
    bool is_support_cm1_fragments() const {
        return shader_caps_.m1_reductions.enabled &&
               shader_caps_.m1_per_element.enabled &&
               shader_caps_.m1_conversions.enabled;
    }
    bool is_support_m1_reductions() const {
        return shader_caps_.m1_reductions.enabled;
    }
    bool is_support_m1_per_element() const {
        return shader_caps_.m1_per_element.enabled;
    }
    bool is_support_m1_conversions() const {
        return shader_caps_.m1_conversions.enabled;
    }
    // cooperativeMatrixWorkgroupScopeMaxWorkgroupSize: a workgroup-scope
    // cooperative matrix requires local size <= this. Reported as a property
    // (vkGetPhysicalDeviceProperties2), not a feature. Zero when the extension
    // is absent, which reads as "no workgroup-scope tile is legal".
    uint32_t cm2_workgroup_scope_max_workgroup_size() const {
        return m_cm2_workgroup_scope_max_wg_;
    }
    // cooperativeMatrixWorkgroupScopeReservedSharedMemory: shared memory the
    // driver reserves for a workgroup-scope matrix, on top of whatever the
    // shader declares. A tile's own shared budget must leave room for it.
    uint32_t cm2_workgroup_scope_reserved_shared() const {
        return m_cm2_workgroup_scope_reserved_smem_;
    }
    // cooperativeVectorSupportedStages / maxCooperativeVectorComponents as
    // reported by the physical device.
    uint32_t coopvec_supported_stages() const {
        return m_coopvec_supported_stages_;
    }
    uint32_t coopvec_max_components() const {
        return m_coopvec_max_components_;
    }
    // True when the combo list came from the ICD-only fallback rather than the
    // loader (logged; lets the probe explain why the loader path was skipped).
    bool coopvec_combos_via_icd() const { return m_coopvec_via_icd_; }
    // Raw facts for the table-driven kernel selection (core/KernelSelect):
    // vendor/driver ids, UMA, cooperative-matrix combos, subgroup arithmetic,
    // buffer limits. Filled once in the constructor, after the logical device
    // has settled every capability flag — do not query this per dispatch.
    const core::DeviceTraits &device_traits() const { return device_traits_; }
    // The resolved kernel-selection profile for this device (core/KernelSelect
    // device_profile_for()), resolved once in the constructor. Ops read this
    // instead of re-walking the CSV/built-in match tables on every dispatch.
    const core::DeviceProfile &device_profile() const {
        return *device_profile_;
    }
    // Shader-level capability probe results, final once the logical device
    // exists. VKOP_DEVCAPS=1 prints the whole matrix (see
    // dumpShaderCapabilities).
    const ShaderCapabilities &shader_caps() const { return shader_caps_; }
    // Prints "[devcaps]" lines to stderr: one per probed capability, with the
    // extension-available / driver-reported / device-enabled answers. Env-gated
    // like the other probes because Release compiles LOG_INFO away, and the
    // point is to read the matrix on a machine that has no debugger attached.
    void dumpShaderCapabilities() const;

#ifdef VK_KHR_cooperative_matrix
    const std::vector<VkCooperativeMatrixPropertiesKHR> &
    getCooperativeMatrixProperties() const {
        return coopmatProps_;
    }
    // SINT8 -> SINT32 subgroup-scope cooperative matrix (W8A8) with an
    // explicit tile shape. There is no boolean feature for "this device does
    // integer MMA"; the KHR properties list is the only source of truth, so
    // scan it for the exact combination the int8 MatMul kernel declares.
    // Intel ARL reports 8x8x32 A=SINT8 B=SINT8 C=SINT32 R=SINT32; NVIDIA Ada
    // lists 16x16x32 instead and silently produces zeros for 8x8x32, so the
    // kernel shape has to be matched, not just the component types.
    bool supports_coopmat_sint8_tile(uint32_t M, uint32_t N, uint32_t K) const {
        for (const auto &p : coopmatProps_) {
            if (p.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                p.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                p.ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
                p.scope == VK_SCOPE_SUBGROUP_KHR && p.MSize == M &&
                p.NSize == N && p.KSize == K) {
                return true;
            }
        }
        return false;
    }
    // UINT8 -> UINT32 cooperative-matrix tile (same A/B types as SINT8 but
    // unsigned accumulator). Intel ARL lists this alongside SINT8 at the
    // same 8x8x32 shape (see coopmatProps probe). Ada's coopmatProps enumerate
    // UINT8 at 16x16x32 / 16x8x32 — those tiles probe listed on Ada and the
    // 8x8x32 entry below stays filtered out there.
    bool supports_coopmat_uint8_tile(uint32_t M, uint32_t N, uint32_t K) const {
        for (const auto &p : coopmatProps_) {
            if (p.AType == VK_COMPONENT_TYPE_UINT8_KHR &&
                p.BType == VK_COMPONENT_TYPE_UINT8_KHR &&
                p.ResultType == VK_COMPONENT_TYPE_UINT32_KHR &&
                p.scope == VK_SCOPE_SUBGROUP_KHR && p.MSize == M &&
                p.NSize == N && p.KSize == K) {
                return true;
            }
        }
        return false;
    }
    // fp16 -> fp32 subgroup-scope cooperative matrix with an explicit tile
    // shape. The 8x8x16 combo is the only fp16 shape Intel ARL exposes; it
    // is what matmul_coop.comp declares. NVIDIA (Ada Lovelace) does NOT list
    // 8x8x16 -- it lists 16x16x16 / 16x8x16 / 16x8x8 -- so the 8x8x16 shader
    // silently miscomputes there. matmul_coop16.comp declares 16x16x16; this
    // query picks the shader whose tile the device actually supports.
    bool supports_coopmat_fp16_tile(uint32_t M, uint32_t N, uint32_t K) const {
        for (const auto &p : coopmatProps_) {
            if (p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                p.scope == VK_SCOPE_SUBGROUP_KHR && p.MSize == M &&
                p.NSize == N && p.KSize == K) {
                return true;
            }
        }
        return false;
    }
    // fp8 E4M3 -> fp16/fp32 subgroup-scope cooperative matrix. VK_EXT_shader_float8
    // lists the fp8 MMA in the SAME KHR property table as the integer and fp16
    // tiles; what separates it is the component type. A device may expose
    // Float8EXT (the storage/convert half, DeviceTraits::shader_float8) and
    // still reject the MMA (shader_float8_coopmat), so the two are queried
    // independently.
    //
    // The accumulator is accepted at either width: b3 lists the 16x16x32 E4M3
    // tile twice, C=fp16 and C=fp32, and the kernel declares fp32 (matching the
    // shader's `coopmat<float, ...>` accumulator, which is what makes the scale
    // leave the K loop). A C=fp16-only device is filtered out here rather than
    // dispatched and believed -- the fault mode that costs a day is a listed
    // tile that computes the wrong matrix, not an unlisted one.
    bool supports_coopmat_fp8_e4m3_tile(uint32_t M, uint32_t N,
                                        uint32_t K) const {
#ifdef VK_EXT_shader_float8
        for (const auto &p : coopmatProps_) {
            if (p.AType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT &&
                p.BType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT &&
                p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                p.scope == VK_SCOPE_SUBGROUP_KHR && p.MSize == M &&
                p.NSize == N && p.KSize == K) {
                return true;
            }
        }
#else
        (void)M;
        (void)N;
        (void)K;
#endif
        return false;
    }
    bool supports_coopmat_fp8_e5m2_tile(uint32_t M, uint32_t N,
                                        uint32_t K) const {
#ifdef VK_EXT_shader_float8
        for (const auto &p : coopmatProps_) {
            if (p.AType == VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT &&
                p.BType == VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT &&
                p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                p.scope == VK_SCOPE_SUBGROUP_KHR && p.MSize == M &&
                p.NSize == N && p.KSize == K) {
                return true;
            }
        }
#else
        (void)M;
        (void)N;
        (void)K;
#endif
        return false;
    }
    bool supports_coopmat_bf16_tile(uint32_t M, uint32_t N, uint32_t K) const {
#ifdef VK_KHR_shader_bfloat16
        for (const auto &p : coopmatProps_) {
            if (p.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                p.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                p.scope == VK_SCOPE_SUBGROUP_KHR && p.MSize == M &&
                p.NSize == N && p.KSize == K) return true;
        }
#else
        (void)M;
        (void)N;
        (void)K;
#endif
        return false;
    }
#else
    bool supports_coopmat_sint8_tile(uint32_t, uint32_t, uint32_t) const {
        return false;
    }
    bool supports_coopmat_uint8_tile(uint32_t, uint32_t, uint32_t) const {
        return false;
    }
    bool supports_coopmat_fp16_tile(uint32_t, uint32_t, uint32_t) const {
        return false;
    }
    bool supports_coopmat_bf16_tile(uint32_t, uint32_t, uint32_t) const {
        return false;
    }
    bool supports_coopmat_fp8_e4m3_tile(uint32_t, uint32_t, uint32_t) const {
        return false;
    }
    bool supports_coopmat_fp8_e5m2_tile(uint32_t, uint32_t, uint32_t) const {
        return false;
    }
#endif
#ifdef VK_NV_cooperative_matrix
    const std::vector<VkCooperativeMatrixPropertiesNV> &
    getNvCooperativeMatrixProperties() const {
        return nvCoopmatProps_;
    }
    // Legacy NV property rows carry CType/DType instead of the KHR ResultType,
    // and the component/scope enum values are shared with the KHR spellings.
    // These are the NV-backend twins of the supports_coopmat_*_tile queries
    // above; the KHR queries stay KHR-only so a device with ONLY the NV
    // extension never makes a KHR-only route (SkLast, ACC geometries, cm2,
    // bf16/fp8 attention) look available.
    bool supports_nv_coopmat_fp16_tile(uint32_t M, uint32_t N,
                                       uint32_t K) const {
        for (const auto &p : nvCoopmatProps_) {
            if (p.AType == VK_COMPONENT_TYPE_FLOAT16_NV &&
                p.BType == VK_COMPONENT_TYPE_FLOAT16_NV &&
                p.CType == VK_COMPONENT_TYPE_FLOAT32_NV &&
                p.DType == VK_COMPONENT_TYPE_FLOAT32_NV &&
                p.scope == VK_SCOPE_SUBGROUP_NV && p.MSize == M &&
                p.NSize == N && p.KSize == K) {
                return true;
            }
        }
        return false;
    }
    bool supports_nv_coopmat_sint8_tile(uint32_t M, uint32_t N,
                                        uint32_t K) const {
        for (const auto &p : nvCoopmatProps_) {
            if (p.AType == VK_COMPONENT_TYPE_SINT8_NV &&
                p.BType == VK_COMPONENT_TYPE_SINT8_NV &&
                p.CType == VK_COMPONENT_TYPE_SINT32_NV &&
                p.DType == VK_COMPONENT_TYPE_SINT32_NV &&
                p.scope == VK_SCOPE_SUBGROUP_NV && p.MSize == M &&
                p.NSize == N && p.KSize == K) {
                return true;
            }
        }
        return false;
    }
    bool supports_nv_coopmat_uint8_tile(uint32_t M, uint32_t N,
                                        uint32_t K) const {
        for (const auto &p : nvCoopmatProps_) {
            if (p.AType == VK_COMPONENT_TYPE_UINT8_NV &&
                p.BType == VK_COMPONENT_TYPE_UINT8_NV &&
                p.CType == VK_COMPONENT_TYPE_UINT32_NV &&
                p.DType == VK_COMPONENT_TYPE_UINT32_NV &&
                p.scope == VK_SCOPE_SUBGROUP_NV && p.MSize == M &&
                p.NSize == N && p.KSize == K) {
                return true;
            }
        }
        return false;
    }
#else
    bool supports_nv_coopmat_fp16_tile(uint32_t, uint32_t, uint32_t) const {
        return false;
    }
    bool supports_nv_coopmat_sint8_tile(uint32_t, uint32_t, uint32_t) const {
        return false;
    }
    bool supports_nv_coopmat_uint8_tile(uint32_t, uint32_t, uint32_t) const {
        return false;
    }
#endif
#ifdef VK_NV_cooperative_vector
    const std::vector<VkCooperativeVectorPropertiesNV> &
    getCooperativeVectorProperties() const {
        return coopvecProps_;
    }
    // Scan the combo list for one that matches every component-type field. The
    // coopvec list is the only source of truth for what a coopVecMatMul may be
    // built with (like coopmatProps_ for the matrix MMA); dispatching a combo
    // the device did not list is undefined. There is no tile shape here -- the
    // vector width is a shader compile-time constant -- so the match is on the
    // four component types plus the transpose flag.
    bool supports_coopvec_combo(VkComponentTypeKHR input,
                                VkComponentTypeKHR matrix,
                                VkComponentTypeKHR bias,
                                VkComponentTypeKHR result,
                                VkBool32 transpose) const {
        for (const auto &p : coopvecProps_) {
            if (p.inputType == input && p.matrixInterpretation == matrix &&
                p.biasInterpretation == bias && p.resultType == result &&
                (p.transpose != VK_FALSE) == (transpose != VK_FALSE)) {
                return true;
            }
        }
        return false;
    }
    // The same scan without the transpose flag. A kernel that uses a
    // row-/column-major layout MUST pass Transpose=false (the GLSL spec:
    // "Transposing is not supported for the RowMajorNV/ColumnMajorNV
    // layouts"), and a false Transpose imposes no property check (VUID-10089
    // only constrains Transpose==true). So the F16 combo being listed with
    // transpose=TRUE -- as it is on Thor -- still permits a RowMajor kernel,
    // and keying the trait on the property's transpose bit would wrongly
    // reject it. Match the types alone.
    bool supports_coopvec_types(VkComponentTypeKHR input,
                                VkComponentTypeKHR matrix,
                                VkComponentTypeKHR bias,
                                VkComponentTypeKHR result) const {
        for (const auto &p : coopvecProps_) {
            if (p.inputType == input && p.matrixInterpretation == matrix &&
                p.biasInterpretation == bias && p.resultType == result) {
                return true;
            }
        }
        return false;
    }
#else
    // Unguarded stubs: core/KernelSelect.cpp (device_traits_from) calls these,
    // and they must compile against 1.3.275 headers that lack
    // VkCooperativeVectorPropertiesNV.
    bool supports_coopvec_combo(uint32_t, uint32_t, uint32_t, uint32_t,
                                uint32_t) const {
        return false;
    }
    bool supports_coopvec_types(uint32_t, uint32_t, uint32_t,
                                uint32_t) const {
        return false;
    }
#endif
    // WORKGROUP-scope cooperative matrix eligibility, the query the cm2 kernel
    // must pass before any geometry is chosen.
    //
    // The supports_coopmat_*_tile helpers above all match
    // VK_SCOPE_SUBGROUP_KHR, which is what the KHR kernels declare. A cm2
    // kernel declares gl_ScopeWorkgroup, and a workgroup-scope matrix is a
    // DIFFERENT property row -- so a geometry can be listed for subgroups and
    // absent for workgroups, and keying a cm2 kernel on the subgroup query
    // would admit tiles the driver cannot run.
    //
    // This is the query that makes "is (M, K, N) legal?" answerable before
    // changing a geometry, which is the check 8x8x32 on Ada taught us to make:
    // that shape compiles, creates a pipeline, and returns zeros.
    //
    // The geometry comes from the FLEXIBLE-DIMENSIONS table,
    // not from VkCooperativeMatrixPropertiesKHR. Measured on Ada (driver
    // 620.73.04): the KHR table has ZERO workgroup-scope rows, so a query
    // written against it answers "no workgroup geometry exists" while the
    // kernel plainly runs. The cm2 table lists GRANULARITIES instead of fixed
    // shapes -- any M/N/K that is a multiple of them is legal, up to
    // cooperativeMatrixFlexibleDimensionsMaxDimension.
    //
    // `sint8` picks the SINT8/SINT8->SINT32 row; false picks fp16->fp32.
    // `wg` is the kernel's local_size_x. The table lists granularities per
    // workgroup size, so a row for a different size is not a match -- Ada
    // answers wg=32 with M%16 N%16 and wg=256 with M%32 N%32.
    bool supports_cm2_tile(uint32_t M, uint32_t N, uint32_t K, bool sint8,
                           uint32_t wg) const {
        for (const auto &p : cm2_flex_props_) {
            if (p.scope != VK_SCOPE_WORKGROUP_KHR ||
                p.workgroupInvocations != wg) {
                continue;
            }
            if (p.MGranularity == 0 || p.NGranularity == 0 ||
                p.KGranularity == 0) {
                continue;
            }
            const bool type_ok =
                sint8 ? (p.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                         p.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                         p.ResultType == VK_COMPONENT_TYPE_SINT32_KHR)
                      : (p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                         p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                         p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR);
            if (!type_ok) {
                continue;
            }
            if (M % p.MGranularity == 0 && N % p.NGranularity == 0 &&
                K % p.KGranularity == 0) {
                return true;
            }
        }
        return false;
    }
    // The raw flexible-dimensions rows, for [devcaps] and for a caller that
    // wants to enumerate granularities rather than test one shape.
    const std::vector<VkCooperativeMatrixFlexibleDimensionsPropertiesNV> &
    cm2_flexible_props() const {
        return cm2_flex_props_;
    }
    // The K granularity for a dtype at a given local workgroup size.
    // core/KernelSelect's DeviceTraits carries these as scalars (the selector is
    // pure and has no device handle), so this is what device_traits_from()
    // reads. 0 = no such row was enumerated.
    //
    // `wg` is REQUIRED, not defaulted: the table is keyed on it (the spec calls
    // workgroupInvocations "the number of invocations in the local workgroup
    // when this combination of values is supported" and provides several rows
    // when several sizes are), and on Ada the granularities differ between
    // them. A default would let a caller silently pick whichever row the driver
    // happens to return first, which is the hole this parameter closes.
    uint32_t cm2_flex_k_granularity(bool sint8, uint32_t wg) const {
        for (const auto &p : cm2_flex_props_) {
            if (p.scope != VK_SCOPE_WORKGROUP_KHR || p.KGranularity == 0 ||
                p.workgroupInvocations != wg) {
                continue;
            }
            if (sint8) {
                if (p.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    p.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    p.ResultType == VK_COMPONENT_TYPE_SINT32_KHR) {
                    return p.KGranularity;
                }
            } else if (p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                       p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                       p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                return p.KGranularity;
            }
        }
        return 0;
    }
    // The M/N granularity at a given local workgroup size. Was "identical
    // across the workgroup rows on every device seen so far" -- that is not
    // true on Ada, where wg=32 lists M%16 and wg=256 lists M%32, so this reads
    // the row for the kernel's actual size rather than the first one.
    uint32_t cm2_flex_m_granularity(uint32_t wg) const {
        for (const auto &p : cm2_flex_props_) {
            if (p.scope == VK_SCOPE_WORKGROUP_KHR && p.MGranularity != 0 &&
                p.workgroupInvocations == wg) {
                return p.MGranularity;
            }
        }
        return 0;
    }
    uint32_t cm2_flex_n_granularity(uint32_t wg) const {
        for (const auto &p : cm2_flex_props_) {
            if (p.scope == VK_SCOPE_WORKGROUP_KHR && p.NGranularity != 0 &&
                p.workgroupInvocations == wg) {
                return p.NGranularity;
            }
        }
        return 0;
    }
    uint32_t cm2_flexible_max_dimension() const {
        return m_cm2_flexible_max_dim_;
    }
    bool is_support_descriptor_update_after_bind() const {
        return m_support_descriptor_update_after_bind_;
    }
    // True only when a descriptor set binding of `type` may carry
    // VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT: the per-type feature bit
    // was reported by the driver AND enabled on the logical device. The old
    // gate only asked about storage buffers, but SplitImage and friends put
    // image bindings behind the same UAB layout flag.
    bool supports_update_after_bind(VkDescriptorType type) const;
    bool is_support_descriptor_partially_bound() const {
        return m_support_descriptor_partially_bound_;
    }
    // VK_EXT_descriptor_buffer, enabled (and cross-checked against BDA) at
    // device creation. Null when unsupported or killed with
    // VKOP_NO_DESCRIPTOR_BUFFER. See DescriptorBufferInfo.
    bool is_support_descriptor_buffer() const {
        return m_support_descriptor_buffer_;
    }
    const DescriptorBufferInfo *descriptor_buffer_info() const {
        return m_support_descriptor_buffer_ ? &m_descriptor_buffer_info_
                                            : nullptr;
    }
    // VK_EXT_device_generated_commands, enabled at device creation only when
    // VKOP_DGC is set, BDA/maintenance5 are usable, and every entry point
    // resolved. Never implied by "the extension enumerated": a caller must
    // gate on this and keep the record/replay path otherwise.
    bool is_support_device_generated_commands() const;
    const DeviceGeneratedCommandsInfo *device_generated_commands_info() const {
        return is_support_device_generated_commands() ? &m_dgc_info_ : nullptr;
    }
    // Device-wide descriptor buffer shared by every descriptor-buffer
    // pipeline. Created lazily on first use; null when unsupported or when the
    // backing buffer could not be allocated. Keeping one buffer (instead of
    // one per pipeline) lets a recording bind it once and then only change set
    // offsets per dispatch.
    std::shared_ptr<DescriptorBufferPool> descriptor_buffer_pool();
    // True when a DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT memory type exists,
    // i.e. the shared descriptor buffer can live in BAR/device-local memory.
    // Only then is the descriptor-buffer backend enabled by default on a
    // discrete GPU; without it the GPU fetches descriptors over PCIe (the b3
    // 8.6% regression) and pipelines keep descriptor sets.
    bool descriptor_buffer_has_device_local_memory() const {
        return m_descriptor_buffer_device_local_memory_;
    }
    // Resolve a logical device handle back to the owning VulkanDevice. Used by
    // VulkanBasePipeline, which is constructed with only the VkDevice handle,
    // to reach the descriptor-buffer entry points without changing every
    // pipeline construction site. Null for an unregistered handle.
    static VulkanDevice *fromLogicalDevice(VkDevice device);
#ifdef VK_EXT_subgroup_size_control
    // Range of subgroup sizes the driver will allow a compute pipeline to
    // pin via requiredSubgroupSize. 0 when the extension/feature is absent.
    uint32_t getMinSubgroupSize() const { return minSubgroupSize_; }
    uint32_t getMaxSubgroupSize() const { return maxSubgroupSize_; }
#else
    uint32_t getMinSubgroupSize() const { return 0; }
    uint32_t getMaxSubgroupSize() const { return 0; }
#endif
    // True when the physical device advertises
    // VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, i.e. subgroupAdd/subgroupMax/... are
    // usable (Vulkan 1.1 core). The *_sg shader builds need it; see
    // shaders/common/subgroup_reduce.comp.
    bool supportsSubgroupArithmetic() const {
        return m_support_subgroup_arithmetic_;
    }
    // True when `dot()` on two packed 4x8 int8 vectors is a hardware
    // instruction (integerDotProduct4x8BitPackedSignedAccelerated). This is
    // the "is it worth routing to" answer, deliberately separate from the
    // feature bit: on this device family the feature is on, the 8-bit-per-lane
    // signed form is NOT accelerated, and only the packed 4x8 form is -- so a
    // kernel written with the i8vec4 form would be emulated while the packed
    // one runs on real hardware. Requires the feature to be enabled, because a
    // property without the feature is unusable.
    bool supports_dot_product_packed_signed() const {
        return shader_caps_.integer_dot_product.enabled &&
               m_dot_product_packed_signed_;
    }
#ifdef USE_VMA
    vkop::VMA *getVMA() const { return m_vma_.get(); }
#endif

    bool checkDeviceUnifiedMemoryAccess();

  private:
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkDevice logicalDevice_ = VK_NULL_HANDLE;
    std::vector<std::shared_ptr<VulkanQueue>> computeQueues_;
    std::vector<std::shared_ptr<VulkanQueue>> graphicsQueues_;
    // Dedicated transfer-only family/queue. Both stay empty unless the device
    // has such a family, timeline semaphores are core (1.2+) and usable, and
    // VKOP_NO_TRANSFER_QUEUE is unset.
    std::vector<QueueFamily> transferQueueIdxs_;
    std::vector<std::shared_ptr<VulkanQueue>> transferQueues_;
    // CONCURRENT-sharing family list for VulkanBuffer. {compute family,
    // transfer family} when the transfer queue is live, otherwise empty.
    std::vector<uint32_t> buffer_sharing_families_;

    bool m_support_host_image_copy_ = false;
    // Image backend usable: every required format/usage combination probed by
    // checkImageFormatSupport() held. False on a buffer-only device.
    bool m_support_images_ = false;
    // First missing format+feature combination seen by
    // checkImageFormatSupport()/probeImageConfigurationSupported(); empty when
    // images are supported. Read via image_unsupported_reason().
    std::string image_unsupported_reason_;
    bool m_is_unified_memory_ = false;
    // VK_EXT_external_memory_host: host-pointer import supported (extension
    // enabled). alignment = minImportedHostPointerAlignment (4096 on
    // MoltenVK); imported host blocks must start at a multiple of it.
    bool m_support_host_import_ = false;
    // VK_KHR_external_memory_fd + VK_KHR_external_semaphore_fd: a buffer's
    // memory can be exported as a dmabuf fd and a timeline semaphore as a
    // sync fd, so a separate libcuda context can share both with vkop (the
    // core/CudaBridge fallback). Enabled only when both extensions are present.
    bool m_support_external_fd_ = false;
    bool m_external_memory_fd_ok = false;
    bool m_external_semaphore_fd_ok = false;
    bool m_support_external_timeline_sem_ = false;
    bool m_allocate_exportable_ = false;
    uint32_t m_external_memory_handle_type_ = 0;
    uint32_t m_host_import_alignment_ = 4096;
    bool m_support_memory_budget_ = false;
    VkDeviceSize non_coherent_atom_size_ = 256;
    bool m_support_buffer_device_address_ = false;
    // Resolved in initBufferDeviceAddress(); null unless the feature is
    // usable. Kept out of VulkanLib's assert-all function list because that
    // list would abort on a Vulkan 1.1 loader that only exports the KHR alias.
    PFN_vkGetBufferDeviceAddress get_buffer_device_address_fn_ = nullptr;
    bool m_support_timeline_semaphore_ = false;
    bool m_support_cuda_kernel_launch_ = false;
    bool m_support_cu_binary_import_ = false;
    bool m_support_nv_tensor_core_ = false;
    bool m_support_cooperate_matrix_ = false;
    uint32_t m_coopmat_supported_stages_ = 0;
    uint32_t m_nv_coopmat_supported_stages_ = 0;
    // VK_NV_cooperative_vector feature bit + physical-device facts. Plain
    // scalars so the accessors compile without the extension headers; the
    // combo list and the resolved entry point are guarded below.
    bool m_support_cooperative_vector_ = false;
    uint32_t m_coopvec_supported_stages_ = 0;
    uint32_t m_coopvec_max_components_ = 0;
    bool m_coopvec_via_icd_ = false;
    // VK_NV_cooperative_matrix2 properties. Plain scalars for the same reason
    // as the coopvec ones: the accessors must compile without the extension
    // headers (this project builds against 1.3.275, see vulkan_cm2_compat.hpp).
    //   max_wg: the local-size ceiling a gl_ScopeWorkgroup matrix imposes.
    //   reserved_shared: shared memory the driver takes out of the budget.
    // The cm2 flexible-dimensions rows (granularities per dtype/scope),
    // enumerated once at device init. See supports_cm2_tile.
    std::vector<VkCooperativeMatrixFlexibleDimensionsPropertiesNV>
        cm2_flex_props_;
    uint32_t m_cm2_flexible_max_dim_ = 0;
    uint32_t m_cm2_workgroup_scope_max_wg_ = 0;
    uint32_t m_cm2_workgroup_scope_reserved_smem_ = 0;
    // deviceID from the loader's VkPhysicalDeviceProperties, kept so the
    // ICD-only fallback can match the ICD's own physical device to this one.
    uint32_t m_physical_device_id_ = 0;
    // VK_NV_shader_sm_builtins shaderSMCount, 0 when the driver leaves the
    // properties struct zeroed.
    uint32_t m_shader_sm_count_ = 0;
    // Cached DeviceTraits for core/KernelSelect (filled after the logical
    // device exists, see the constructor).
    core::DeviceTraits device_traits_;
    // Resolved profile row for device_traits_, cached at the same point. The
    // table may be a CSV override; refreshed only by construction.
    const core::DeviceProfile *device_profile_ = nullptr;
    ShaderCapabilities shader_caps_;
    bool m_support_descriptor_update_after_bind_ = false;
    // Per-type UPDATE_AFTER_BIND capability, gated so a layout only sets the
    // binding flag for descriptor types the device actually enabled.
    bool m_uab_storage_buffer_ = false;
    bool m_uab_storage_image_ = false;
    bool m_uab_sampled_image_ = false;
    bool m_uab_uniform_buffer_ = false;
    bool m_support_descriptor_partially_bound_ = false;
    bool m_support_descriptor_buffer_ = false;
    bool m_descriptor_buffer_device_local_memory_ = false;
    DescriptorBufferInfo m_descriptor_buffer_info_;
    // VK_EXT_device_generated_commands. m_support_ is the hard gate (set only
    // when the feature was enabled and initDeviceGeneratedCommands validated
    // the entry points); the properties are cached as plain scalars so the
    // accessors compile without the extension headers.
    bool m_support_device_generated_commands_ = false;
    // VK_KHR_maintenance5 / Vulkan 1.4 core. DGC needs flags2 for the
    // INDIRECT_BINDABLE pipeline bit and PREPROCESS_BUFFER usage, so it is a
    // prerequisite for enabling DGC.
    bool m_support_maintenance5_ = false;
    DeviceGeneratedCommandsInfo m_dgc_info_;
    // Lazily created; guarded by descriptor_buffer_pool_mutex_.
    std::shared_ptr<DescriptorBufferPool> descriptor_buffer_pool_;
    std::mutex descriptor_buffer_pool_mutex_;
#ifdef VK_EXT_descriptor_buffer
    VkPhysicalDeviceDescriptorBufferPropertiesEXT m_descriptor_buffer_props_{};
#endif
    bool m_support_subgroup_arithmetic_ = false;
    // VK_KHR_shader_integer_dot_product property answers (queried in
    // getProperties(), gated on the feature being enabled at the getter).
    // Only the packed 4x8 signed form is cached: it is the one the int8 GEMV
    // routes on, and 8BitSignedAccelerated is false on this hardware.
    bool m_dot_product_packed_signed_ = false;
#ifdef VK_KHR_shader_integer_dot_product
    VkPhysicalDeviceShaderIntegerDotProductProperties m_dot_product_props_{};
#endif

#ifdef VK_EXT_subgroup_size_control
    uint32_t minSubgroupSize_ = 0;
    uint32_t maxSubgroupSize_ = 0;
#endif

    std::vector<QueueFamily> computeQueueIdxs_;
    std::vector<QueueFamily> graphicsQueueIdxs_;
    // One-shot transfer copy state (vulkan_transfer_submit), created lazily and
    // guarded by transfer_mutex_. Destroyed in the destructor before the
    // VkDevice.
    std::mutex transfer_mutex_;
    VkCommandPool transfer_cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer transfer_cmd_ = VK_NULL_HANDLE;
    VkSemaphore transfer_timeline_ = VK_NULL_HANDLE;
    uint64_t transfer_value_ = 0;
    // Ring of command buffers for the asynchronous path: a copy may still be
    // executing when the next one is recorded, so the sync path's single buffer
    // cannot be reused. A slot is host-waited only when the ring wraps.
    static constexpr uint32_t kTransferRing = 8;
    struct TransferSlot {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        uint64_t last_value = 0;
    };
    std::array<TransferSlot, kTransferRing> transfer_slots_{};
    uint32_t transfer_slot_ = 0;

    float timestampPeriod_ = 0;
    uint32_t maxImageArrayLayers_ = 0;
    VkDeviceSize min_sb_offset_align_ = 1;
    // Packed NCHW images address along width, so a tensor whose W*C4 exceeds
    // this cannot be represented as one image at all.
    uint32_t maxImageDimension2D_ = 0;
    // Raw VkPhysicalDeviceLimits::maxComputeSharedMemorySize, the effective
    // budget (reported, env override, or empirically probed), and probe state.
    uint32_t max_compute_shared_memory_ = 0;
    uint32_t shared_memory_budget_ = 0;
    bool shared_memory_probed_ = false;
    bool shared_memory_probe_ok_ = false;

    std::vector<VkImageLayout> copySrcLayout_;
    std::vector<VkImageLayout> copyDstLayout_;

#ifdef VK_KHR_cooperative_matrix
    std::vector<VkCooperativeMatrixPropertiesKHR> coopmatProps_;
#endif
#ifdef VK_NV_cooperative_matrix
    std::vector<VkCooperativeMatrixPropertiesNV> nvCoopmatProps_;
#endif
#ifdef VK_NV_cooperative_vector
    std::vector<VkCooperativeVectorPropertiesNV> coopvecProps_;
    PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV
        m_get_coopvec_props_fn_ = nullptr;
#endif

    std::string deviceName_;

#ifdef USE_VMA
    std::unique_ptr<vkop::VMA> m_vma_;
#endif
};

} // namespace vkop

#endif // SRC_VULKANDEVICE_HPP_
