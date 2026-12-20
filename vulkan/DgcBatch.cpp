// Copyright 2026 @junka
#include "vulkan/DgcBatch.hpp"

#ifdef VK_EXT_device_generated_commands

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanCommandBuffer.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanPipeline.hpp"
#include "vulkan/VulkanDebug.hpp"

namespace vkop {
namespace {
// Fixed offsets of the canonical [EXECUTION_SET, PUSH_CONSTANT, DISPATCH]
// layout. Keep in sync with the header comment and VulkanDevice's
// kDgcSequenceStride.
constexpr uint32_t kExecutionSetOffset = 0;
constexpr uint32_t kPushConstantOffset = 4;
constexpr uint32_t kDispatchOffset =
    kPushConstantOffset + kDgcMaxPushConstantBytes;

bool has_dynamic_descriptor(const std::vector<VkDescriptorType> &types) {
    for (VkDescriptorType t : types) {
        if (t == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
            t == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
            return true;
        }
    }
    return false;
}

} // namespace

bool DgcBatch::supported(const VulkanDevice &vdev) {
    return vdev.is_support_device_generated_commands() &&
           vdev.device_generated_commands_info() != nullptr;
}

DgcBatch::DgcBatch(std::shared_ptr<VulkanDevice> vdev,
                   const std::vector<VulkanPipeline *> &pipelines,
                   uint32_t max_sequences, uint32_t push_constant_size,
                   bool explicit_preprocess)
    : vdev_(std::move(vdev)) {
    if (!vdev_ || !vdev_->is_support_device_generated_commands()) {
        throw std::runtime_error(
            "vkop: DgcBatch requires VK_EXT_device_generated_commands "
            "(set VKOP_DGC=1 and use a device that supports it)");
    }
    dgc_ = vdev_->device_generated_commands_info();
    if (!dgc_ || !dgc_->valid()) {
        throw std::runtime_error("vkop: DGC entry points are not resolved");
    }
    device_ = vdev_->getLogicalDevice();
    if (pipelines.empty()) {
        throw std::runtime_error("vkop: DgcBatch needs at least one pipeline");
    }
    if (pipelines.size() > dgc_->maxPipelineCount) {
        throw std::runtime_error("vkop: DgcBatch pipeline count " +
                                 std::to_string(pipelines.size()) +
                                 " exceeds maxIndirectPipelineCount " +
                                 std::to_string(dgc_->maxPipelineCount));
    }
    if (max_sequences == 0 || max_sequences > dgc_->maxSequenceCount) {
        throw std::runtime_error(
            "vkop: DgcBatch max_sequences must be in [1, " +
            std::to_string(dgc_->maxSequenceCount) + "]");
    }
    if (dgc_->maxTokenCount < 3 || dgc_->maxTokenOffset < kDispatchOffset ||
        dgc_->maxIndirectStride < kDgcSequenceStride) {
        throw std::runtime_error(
            "vkop: DGC limits cannot hold the 3-token/144-byte layout");
    }
    if ((dgc_->supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0 ||
        (dgc_->supportedPipelineBindingStages & VK_SHADER_STAGE_COMPUTE_BIT) ==
            0) {
        throw std::runtime_error(
            "vkop: DGC device does not support compute execution sets");
    }
    if (push_constant_size > kDgcMaxPushConstantBytes ||
        (push_constant_size % 4) != 0) {
        throw std::runtime_error(
            "vkop: DgcBatch push_constant_size must be a multiple of 4 and "
            "<= 128");
    }
    explicit_preprocess_ = explicit_preprocess;
    capacity_ = max_sequences;
    push_constant_size_ = push_constant_size;

    for (VulkanPipeline *p : pipelines) {
        if (!p) {
            throw std::runtime_error("vkop: DgcBatch got a null pipeline");
        }
        if (!p->is_indirect_bindable()) {
            throw std::runtime_error(
                "vkop: DgcBatch pipeline was not created with "
                "VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT");
        }
        if (push_constant_size > p->push_constant_size()) {
            throw std::runtime_error(
                "vkop: DgcBatch push constants exceed a pipeline's push "
                "constant range");
        }
        if (has_dynamic_descriptor(p->descriptor_types())) {
            throw std::runtime_error(
                "vkop: DGC execution sets cannot use dynamic descriptors");
        }
        if (p->descriptor_types() != pipelines[0]->descriptor_types()) {
            throw std::runtime_error(
                "vkop: DgcBatch pipelines have incompatible descriptor "
                "layouts");
        }
        if (p->push_constant_size() != pipelines[0]->push_constant_size()) {
            throw std::runtime_error(
                "vkop: DgcBatch pipelines have incompatible push constant "
                "ranges");
        }
        pipelines_.push_back(p->getPipeline());
    }

    // Initial pipeline occupies execution-set index 0; the rest are written
    // in one host-side update. Clean up on every error path so a failed
    // construction never leaks an execution set or layout.
    VkIndirectExecutionSetPipelineInfoEXT pipeline_info{};
    pipeline_info.sType =
        VK_STRUCTURE_TYPE_INDIRECT_EXECUTION_SET_PIPELINE_INFO_EXT;
    pipeline_info.initialPipeline = pipelines_[0];
    pipeline_info.maxPipelineCount = static_cast<uint32_t>(pipelines_.size());

    VkIndirectExecutionSetCreateInfoEXT create_info{};
    create_info.sType =
        VK_STRUCTURE_TYPE_INDIRECT_EXECUTION_SET_CREATE_INFO_EXT;
    create_info.type = VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT;
    create_info.info.pPipelineInfo = &pipeline_info;
    VkResult ret = dgc_->createExecutionSet(device_, &create_info, nullptr,
                                            &execution_set_);
    if (ret != VK_SUCCESS) {
        execution_set_ = VK_NULL_HANDLE;
        throw std::runtime_error(
            "vkop: vkCreateIndirectExecutionSetEXT failed vkret=" +
            std::to_string(ret));
    }

    try {
        if (pipelines_.size() > 1) {
            std::vector<VkWriteIndirectExecutionSetPipelineEXT> writes;
            writes.reserve(pipelines_.size() - 1);
            for (uint32_t i = 1; i < pipelines_.size(); ++i) {
                VkWriteIndirectExecutionSetPipelineEXT w{};
                w.sType =
                    VK_STRUCTURE_TYPE_WRITE_INDIRECT_EXECUTION_SET_PIPELINE_EXT;
                w.index = i;
                w.pipeline = pipelines_[i];
                writes.push_back(w);
            }
            dgc_->updateExecutionSetPipeline(
                device_, execution_set_, static_cast<uint32_t>(writes.size()),
                writes.data());
        }

        // [EXECUTION_SET][PUSH_CONSTANT][DISPATCH], pipeline bind point
        // compute. The implicit layout leaves flags at 0; an explicit layout
        // sets EXPLICIT_PREPROCESS, which makes preprocess() + execute(true)
        // mandatory for every execute.
        VkIndirectCommandsExecutionSetTokenEXT exec_token{};
        exec_token.type = VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT;
        exec_token.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;

        VkIndirectCommandsPushConstantTokenEXT pc_token{};
        pc_token.updateRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc_token.updateRange.offset = 0;
        pc_token.updateRange.size = push_constant_size_;

        VkIndirectCommandsLayoutTokenEXT tokens[3]{};
        tokens[0].sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT;
        tokens[0].type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT;
        tokens[0].data.pExecutionSet = &exec_token;
        tokens[0].offset = kExecutionSetOffset;

        tokens[1].sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT;
        tokens[1].type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT;
        tokens[1].data.pPushConstant = &pc_token;
        tokens[1].offset = kPushConstantOffset;

        tokens[2].sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT;
        tokens[2].type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT;
        tokens[2].offset = kDispatchOffset;

        VkIndirectCommandsLayoutCreateInfoEXT layout_info{};
        layout_info.sType =
            VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT;
        layout_info.flags =
            explicit_preprocess_
                ? VK_INDIRECT_COMMANDS_LAYOUT_USAGE_EXPLICIT_PREPROCESS_BIT_EXT
                : 0;
        layout_info.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
        layout_info.indirectStride = kDgcSequenceStride;
        // The layout's push-constant range and descriptor set layouts are
        // taken from this pipeline layout, so the execution set's pipelines
        // must be layout-compatible with it.
        layout_info.pipelineLayout = pipelines[0]->getPipelineLayout();
        layout_info.tokenCount = 3;
        layout_info.pTokens = tokens;
        ret = dgc_->createLayout(device_, &layout_info, nullptr, &layout_);
        if (ret != VK_SUCCESS) {
            layout_ = VK_NULL_HANDLE;
            throw std::runtime_error(
                "vkop: vkCreateIndirectCommandsLayoutEXT failed vkret=" +
                std::to_string(ret));
        }

        // Host-visible token buffer. Chain a flags2 struct so the buffer
        // carries VK_BUFFER_USAGE_2_INDIRECT_BUFFER_BIT_KHR (VUID 12407),
        // device-address usage for the DGC address, and keeps the legacy
        // bits for engine code that inspects usage. VulkanBuffer's
        // createBuffer also ORs the legacy BDA bit; when a flags2 struct is
        // present that legacy `usage` is ignored, so flags2 has to carry
        // every bit the buffer actually needs.
        VkBufferUsageFlags2CreateInfoKHR token_usage2{};
        token_usage2.sType =
            VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR;
        token_usage2.usage =
            VK_BUFFER_USAGE_2_INDIRECT_BUFFER_BIT_KHR |
            VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_2_TRANSFER_DST_BIT;
        indirect_buffer_ = std::make_unique<VulkanBuffer>(
            vdev_, static_cast<VkDeviceSize>(capacity_) * kDgcSequenceStride,
            static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                            VK_BUFFER_USAGE_TRANSFER_DST_BIT),
            static_cast<VkMemoryPropertyFlags>(
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
            -1, &token_usage2);
        mapped_ = indirect_buffer_->getMappedMemory();
        if (!mapped_) {
            throw std::runtime_error(
                "vkop: DGC token buffer is not host-visible");
        }
        std::memset(mapped_, 0,
                    static_cast<size_t>(capacity_) * kDgcSequenceStride);

        // Preprocess storage. The driver returns size/alignment/memory-type
        // bits for this layout + execution set; those bits are authoritative
        // (VUID 11064), so allocation intersects them with the buffer's own
        // requirements and honours the returned alignment. A zero size means
        // preprocessing can be skipped (and preprocessAddress may be 0).
        VkGeneratedCommandsMemoryRequirementsInfoEXT req{};
        req.sType =
            VK_STRUCTURE_TYPE_GENERATED_COMMANDS_MEMORY_REQUIREMENTS_INFO_EXT;
        req.indirectExecutionSet = execution_set_;
        req.indirectCommandsLayout = layout_;
        req.maxSequenceCount = capacity_;
        req.maxDrawCount = 0;
        VkMemoryRequirements2 mem2{};
        mem2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        dgc_->getMemoryRequirements(device_, &req, &mem2);
        preprocess_size_ = mem2.memoryRequirements.size;
        preprocess_alignment_ =
            static_cast<uint32_t>(std::max<VkDeviceSize>(
                1, mem2.memoryRequirements.alignment));
        preprocess_memory_type_bits_ = mem2.memoryRequirements.memoryTypeBits;
        // Do not acquire a region until the first execute: a batch that is
        // only ever constructed is allowed to own no preprocess memory.
    } catch (...) {
        if (layout_ != VK_NULL_HANDLE) {
            dgc_->destroyLayout(device_, layout_, nullptr);
            layout_ = VK_NULL_HANDLE;
        }
        if (execution_set_ != VK_NULL_HANDLE) {
            dgc_->destroyExecutionSet(device_, execution_set_, nullptr);
            execution_set_ = VK_NULL_HANDLE;
        }
        throw;
    }
}

DgcBatch::~DgcBatch() {
    // Buffers release after this body; the set/layout only need the device.
    if (!dgc_ || device_ == VK_NULL_HANDLE) {
        return;
    }
    if (layout_ != VK_NULL_HANDLE) {
        dgc_->destroyLayout(device_, layout_, nullptr);
        layout_ = VK_NULL_HANDLE;
    }
    if (execution_set_ != VK_NULL_HANDLE) {
        dgc_->destroyExecutionSet(device_, execution_set_, nullptr);
        execution_set_ = VK_NULL_HANDLE;
    }
}

uint32_t DgcBatch::stride() const { return kDgcSequenceStride; }

void DgcBatch::check_sequence_count(uint32_t sequence_count) const {
    check_sequence_range(0, sequence_count);
}

void DgcBatch::check_sequence_range(uint32_t first_sequence,
                                    uint32_t sequence_count) const {
    if (sequence_count == 0 || first_sequence >= capacity_ ||
        sequence_count > capacity_ - first_sequence) {
        throw std::runtime_error(
            "vkop: DGC sequence range [" + std::to_string(first_sequence) +
            ", +" + std::to_string(sequence_count) + ") must be inside [0, " +
            std::to_string(capacity_) + "]");
    }
}

void DgcBatch::retire(uint32_t completed_executes) {
    // Regions are acquired in order and marked in_use in that order; retire
    // the oldest in-use regions first, since the caller's oldest completed
    // execute is the one whose region may be recycled first. Never release a
    // region still reserved by a preprocess() awaiting its execute(true).
    uint32_t remaining = completed_executes;
    for (size_t i = 0; i < preprocess_regions_.size(); ++i) {
        if (remaining == 0) {
            break;
        }
        if (has_pending_preprocess_ && i == pending_preprocess_region_) {
            break;
        }
        auto &r = preprocess_regions_[i];
        if (r.in_use) {
            r.in_use = false;
            --preprocess_in_use_;
            --remaining;
        }
    }
}

void DgcBatch::retire_all() {
    for (size_t i = 0; i < preprocess_regions_.size(); ++i) {
        if (has_pending_preprocess_ && i == pending_preprocess_region_) {
            continue;
        }
        auto &r = preprocess_regions_[i];
        if (r.in_use) {
            r.in_use = false;
            --preprocess_in_use_;
        }
    }
}

size_t DgcBatch::acquire_preprocess_region() {
    if (preprocess_size_ == 0) {
        return kNoRegion;
    }
    for (size_t i = 0; i < preprocess_regions_.size(); ++i) {
        if (!preprocess_regions_[i].in_use) {
            preprocess_regions_[i].in_use = true;
            ++preprocess_in_use_;
            return i;
        }
    }
    // A new region starts at a fresh allocation. The alignment size the
    // requirements query returned is already included in `size`, so a plain
    // buffer of that size is aligned to it at offset 0. Retain every region
    // until retire() because VUID 11142 forbids reusing an address for a
    // second execute recording.
    VkBufferUsageFlags2CreateInfoKHR usage2{};
    usage2.sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR;
    usage2.usage = VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT |
                   VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT;
    VkMemoryPropertyFlags props = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (preprocess_memory_type_bits_ == 0) {
        // A zero bitmask is never valid from Vulkan (memoryTypeBits only
        // restricts); treat it as "no restriction" for odd emulators.
        preprocess_memory_type_bits_ = ~0u;
    }
    auto buf = std::make_unique<VulkanBuffer>(
        vdev_, preprocess_size_, 0, props, -1, &usage2,
        preprocess_memory_type_bits_);
    PreprocessRegion region;
    region.address = buf->getDeviceAddress();
    region.size = preprocess_size_;
    region.buffer = std::move(buf);
    region.in_use = true;
    preprocess_regions_.push_back(std::move(region));
    ++preprocess_in_use_;
    return preprocess_regions_.size() - 1;
}

void DgcBatch::write_sequence(uint32_t sequence_index, uint32_t pipeline_index,
                              const void *push_constants,
                              uint32_t push_constant_size, uint32_t x,
                              uint32_t y, uint32_t z) {
    if (sequence_index >= capacity_) {
        throw std::runtime_error("vkop: DGC sequence_index out of range");
    }
    if (pipeline_index >= pipelines_.size()) {
        throw std::runtime_error("vkop: DGC pipeline_index out of range");
    }
    if (push_constant_size > push_constant_size_) {
        throw std::runtime_error(
            "vkop: DGC push constants exceed the layout range");
    }
    if (push_constant_size != 0 && push_constants == nullptr) {
        throw std::runtime_error("vkop: DGC null push constants");
    }
    auto *base = static_cast<uint8_t *>(mapped_) +
                 static_cast<size_t>(sequence_index) * kDgcSequenceStride;
    std::memcpy(base + kExecutionSetOffset, &pipeline_index,
                sizeof(pipeline_index));
    // The layout copies `push_constant_size_` bytes for this token, not the
    // smaller amount a caller may supply here, so clear the whole range first:
    // a reused sequence must not leak the previous dispatch's constants.
    std::memset(base + kPushConstantOffset, 0, kDgcMaxPushConstantBytes);
    if (push_constant_size != 0) {
        std::memcpy(base + kPushConstantOffset, push_constants,
                    push_constant_size);
    }
    const VkDispatchIndirectCommand dispatch{x, y, z};
    std::memcpy(base + kDispatchOffset, &dispatch, sizeof(dispatch));
    if (!indirect_buffer_->is_host_visible()) {
        // Host-coherent buffers do not need a flush, but keep the range write
        // explicit for drivers that require a flush on non-coherent memory.
        indirect_buffer_->flushMappedRange(
            static_cast<size_t>(sequence_index) * kDgcSequenceStride,
            kDgcSequenceStride);
    }
}

void DgcBatch::fill_info(VkGeneratedCommandsInfoEXT &info,
                         uint32_t first_sequence, uint32_t sequence_count,
                         PreprocessRegion *region) const {
    info.sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT;
    info.pNext = nullptr;
    info.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
    info.indirectExecutionSet = execution_set_;
    info.indirectCommandsLayout = layout_;
    info.indirectAddress =
        indirect_buffer_->getDeviceAddress() +
        static_cast<VkDeviceSize>(first_sequence) * kDgcSequenceStride;
    info.indirectAddressSize =
        static_cast<VkDeviceSize>(sequence_count) * kDgcSequenceStride;
    info.preprocessAddress = region ? region->address : 0;
    info.preprocessSize = region ? region->size : 0;
    // With sequenceCountAddress == NULL this is the exact number of sequences
    // to execute (and the count bounded by the preprocess allocation).
    info.maxSequenceCount = sequence_count;
    info.sequenceCountAddress = 0;
    info.maxDrawCount = 0;
}

void DgcBatch::execute(VkCommandBuffer cmd, uint32_t sequence_count,
                       bool preprocessed) {
    execute_range(cmd, 0, sequence_count, preprocessed);
}

void DgcBatch::execute_range(VkCommandBuffer cmd, uint32_t first_sequence,
                             uint32_t sequence_count, bool preprocessed) {
    check_sequence_range(first_sequence, sequence_count);
    const bool explicit_mode = explicit_preprocess_;
    if (explicit_mode && !preprocessed) {
        throw std::runtime_error(
            "vkop: explicit-preprocess DGC layout requires preprocessed=true");
    }
    if (!explicit_mode && preprocessed) {
        throw std::runtime_error(
            "vkop: implicit DGC layout must use preprocessed=false; create "
            "the batch with explicit_preprocess=true for preprocess()");
    }
    if (explicit_mode && first_sequence != 0) {
        throw std::runtime_error(
            "vkop: explicit DGC execute_range only supports first_sequence=0 "
            "with preprocess()");
    }
    size_t region_index = kNoRegion;
    if (explicit_mode) {
        if (!has_pending_preprocess_) {
            throw std::runtime_error(
                "vkop: explicit DGC execute requires a preceding preprocess()");
        }
        if (pending_preprocess_sequence_count_ != sequence_count) {
            throw std::runtime_error(
                "vkop: explicit DGC execute sequence_count must match "
                "preprocess()");
        }
        region_index = pending_preprocess_region_;
        has_pending_preprocess_ = false;
        pending_preprocess_region_ = kNoRegion;
        pending_preprocess_sequence_count_ = 0;
    } else {
        region_index = acquire_preprocess_region();
    }
    PreprocessRegion *region = region_at(region_index);
    // VUID-vkCmdExecuteGeneratedCommandsEXT-None-08606: a valid pipeline must
    // be bound at the bind point unless shader objects are enabled. The
    // execution set's initial pipeline is also the shader state the
    // preprocessing snapshot expects.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[0]);
    VkGeneratedCommandsInfoEXT info{};
    fill_info(info, first_sequence, sequence_count, region);
    dgc_->cmdExecute(cmd, preprocessed ? VK_TRUE : VK_FALSE, &info);
}

void DgcBatch::preprocess(VkCommandBuffer cmd, VkCommandBuffer state_cmd,
                          uint32_t sequence_count) {
    check_sequence_count(sequence_count);
    if (!explicit_preprocess_) {
        throw std::runtime_error(
            "vkop: DgcBatch::preprocess requires an explicit-preprocess "
            "layout (construct with explicit_preprocess=true)");
    }
    if (has_pending_preprocess_) {
        throw std::runtime_error(
            "vkop: DgcBatch::preprocess called twice before execute(true); "
            "each preprocess() pairs with exactly one execute(true)");
    }
    // VUID-vkCmdPreprocessGeneratedCommandsEXT-indirectCommandsLayout-11084:
    // the execution set's initial shader state must be bound on the state
    // command buffer.
    vkCmdBindPipeline(state_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[0]);
    // VUID-vkCmdExecuteGeneratedCommandsEXT-preprocessAddress-11142 forbids
    // reusing one preprocessAddress for two execute recordings, so reserve a
    // fresh region now; the matching execute(true) consumes the same address
    // (preprocess wrote the artifact there). retire() frees it after both
    // commands complete.
    const size_t region_index = acquire_preprocess_region();
    pending_preprocess_region_ = region_index;
    pending_preprocess_sequence_count_ = sequence_count;
    has_pending_preprocess_ = true;
    PreprocessRegion *region = region_at(region_index);
    VkGeneratedCommandsInfoEXT info{};
    fill_info(info, 0, sequence_count, region);
    dgc_->cmdPreprocess(cmd, &info, state_cmd);
}

constexpr uint32_t kEngineDgcSequenceCapacity = 4;

// Rounds one dispatch through DGC. Returns true when the dispatch was written
// into `batch`'s next token slot and recorded as a DGC execute; false asks the
// caller to record the raw dispatch instead.
bool DgcSubmitter::submit(VulkanCommandBuffer &cmd,
                          const std::shared_ptr<VulkanDevice> &dev,
                          VulkanPipeline *pipe, size_t push_constant_size,
                          const void *push_constants, uint32_t x, uint32_t y,
                          uint32_t z) {
    if (failed_ || !dev || !dev->is_support_device_generated_commands()) {
        return false;
    }
    if (!pipe || !pipe->is_indirect_bindable() || push_constants == nullptr ||
        push_constant_size == 0) {
        return false;
    }
    if (push_constant_size > kDgcMaxPushConstantBytes ||
        (push_constant_size % 4) != 0) {
        return false;
    }
    if (!cmd.can_record_generated_commands()) {
        return false;
    }
    if (!batch_) {
        uint32_t capacity = kEngineDgcSequenceCapacity;
        const auto *info = dev->device_generated_commands_info();
        if (info && capacity > info->maxSequenceCount) {
            capacity = info->maxSequenceCount;
        }
        try {
            batch_ = std::make_unique<DgcBatch>(
                dev, std::vector<VulkanPipeline *>{pipe}, capacity,
                static_cast<uint32_t>(push_constant_size), false);
            capacity_ = capacity;
            cursor_ = 0;
            if (std::getenv("VKOP_DGC_DEBUG")) {
                std::fprintf(stderr,
                             "[dgc] submitter batch created pc=%zu cap=%u\n",
                             push_constant_size, capacity);
            }
        } catch (const std::exception &e) {
            batch_.reset();
            failed_ = true;
            if (std::getenv("VKOP_DGC_DEBUG")) {
                std::fprintf(stderr,
                             "[dgc] submitter batch failed (%s); keeping raw "
                             "BDA dispatch\n",
                             e.what());
            }
            return false;
        }
    }
    if (cursor_ >= capacity_) {
        return false;
    }
    try {
        batch_->write_sequence(cursor_, 0, push_constants,
                               static_cast<uint32_t>(push_constant_size), x, y,
                               z);
    } catch (const std::exception &) {
        // A permanent mismatch (push constant size changed for this pipeline)
        // latches the raw fallback so every later round takes it directly.
        failed_ = true;
        return false;
    }
    try {
        cmd.execute_generated_commands(*batch_, cursor_, 1, false);
    } catch (const std::exception &) {
        // Nothing was recorded when execute_generated_commands rejects the
        // command buffer; fall back to the raw dispatch.
        return false;
    }
    ++cursor_;
    return true;
}

void DgcSubmitter::retire() {
    if (batch_) {
        batch_->retire_all();
    }
    cursor_ = 0;
}

} // namespace vkop

#endif // VK_EXT_device_generated_commands
