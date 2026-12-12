// Copyright 2026 @junka
#include "vulkan/DgcBatch.hpp"

#ifdef VK_EXT_device_generated_commands

#include <cstring>
#include <stdexcept>
#include <string>

#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanPipeline.hpp"

namespace vkop {
namespace {
// Fixed offsets of the canonical [EXECUTION_SET, PUSH_CONSTANT, DISPATCH]
// layout. Keep in sync with the header comment and VulkanDevice's
// kDgcSequenceStride.
constexpr uint32_t kExecutionSetOffset = 0;
constexpr uint32_t kPushConstantOffset = 4;
constexpr uint32_t kDispatchOffset =
    kPushConstantOffset + kDgcMaxPushConstantBytes;
} // namespace

bool DgcBatch::supported(const VulkanDevice &vdev) {
    return vdev.is_support_device_generated_commands() &&
           vdev.device_generated_commands_info() != nullptr;
}

DgcBatch::DgcBatch(std::shared_ptr<VulkanDevice> vdev,
                   const std::vector<VulkanPipeline *> &pipelines,
                   uint32_t max_sequences, uint32_t push_constant_size)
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
    if (dgc_->maxTokenCount < 3 ||
        dgc_->maxIndirectStride < kDgcSequenceStride) {
        throw std::runtime_error(
            "vkop: DGC limits cannot hold the 3-token/144-byte layout");
    }
    if (push_constant_size > kDgcMaxPushConstantBytes ||
        (push_constant_size % 4) != 0) {
        throw std::runtime_error(
            "vkop: DgcBatch push_constant_size must be a multiple of 4 and "
            "<= 128");
    }
    capacity_ = max_sequences;
    push_constant_size_ = push_constant_size;

    for (VulkanPipeline *p : pipelines) {
        if (!p) {
            throw std::runtime_error("vkop: DgcBatch got a null pipeline");
        }
        pipelines_.push_back(p->getPipeline());
    }

    // Initial pipeline occupies execution-set index 0; the rest are written
    // in one host-side update. Every pipeline must have been created with
    // INDIRECT_BINDABLE and a layout compatible with pipelines[0].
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
        throw std::runtime_error(
            "vkop: vkCreateIndirectExecutionSetEXT failed vkret=" +
            std::to_string(ret));
    }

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
        dgc_->updateExecutionSetPipeline(device_, execution_set_,
                                         static_cast<uint32_t>(writes.size()),
                                         writes.data());
    }

    // [EXECUTION_SET][PUSH_CONSTANT][DISPATCH], pipeline bind point compute.
    // EXPLICIT_PREPROCESS is set so preprocess() is legal; execute(false)
    // still performs the implicit preprocessing step.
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
        VK_INDIRECT_COMMANDS_LAYOUT_USAGE_EXPLICIT_PREPROCESS_BIT_EXT;
    layout_info.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
    layout_info.indirectStride = kDgcSequenceStride;
    // The layout's push-constant range and descriptor set layouts are taken
    // from this pipeline layout, so the execution set's pipelines must be
    // layout-compatible with it.
    layout_info.pipelineLayout = pipelines[0]->getPipelineLayout();
    layout_info.tokenCount = 3;
    layout_info.pTokens = tokens;
    ret = dgc_->createLayout(device_, &layout_info, nullptr, &layout_);
    if (ret != VK_SUCCESS) {
        throw std::runtime_error(
            "vkop: vkCreateIndirectCommandsLayoutEXT failed vkret=" +
            std::to_string(ret));
    }

    // Host-visible token buffer. createBuffer() adds SHADER_DEVICE_ADDRESS to
    // the legacy usage field, which VkBufferCreateInfo ignores when the
    // process buffer's usage2 struct is chained (the DGC buffer does not
    // chain one, so this one really is addressable).
    indirect_buffer_ = std::make_unique<VulkanBuffer>(
        vdev_, static_cast<VkDeviceSize>(capacity_) * kDgcSequenceStride,
        static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT),
        static_cast<VkMemoryPropertyFlags>(
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
    mapped_ = indirect_buffer_->getMappedMemory();
    if (!mapped_) {
        throw std::runtime_error("vkop: DGC token buffer is not host-visible");
    }
    std::memset(mapped_, 0,
                static_cast<size_t>(capacity_) * kDgcSequenceStride);

    // Preprocess storage. The driver returns its own size and memory type
    // mask for the layout/execution set combination, so ask instead of
    // guessing. The usage flag is a flags2 bit, hence the maintenance5
    // struct -- and because flags2 replaces VkBufferCreateInfo::usage, BDA
    // has to be requested there too for getDeviceAddress() to be legal.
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
    if (preprocess_size_ > 0) {
        VkBufferUsageFlags2CreateInfoKHR usage2{};
        usage2.sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR;
        usage2.usage = VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT |
                       VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT;
        preprocess_buffer_ = std::make_unique<VulkanBuffer>(
            vdev_, preprocess_size_, 0,
            static_cast<VkMemoryPropertyFlags>(
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
            -1, &usage2);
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
    if (sequence_count == 0 || sequence_count > capacity_) {
        throw std::runtime_error("vkop: DGC sequence_count must be in [1, " +
                                 std::to_string(capacity_) + "]");
    }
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
}

void DgcBatch::fill_info(VkGeneratedCommandsInfoEXT &info,
                         uint32_t sequence_count) const {
    info.sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT;
    info.pNext = nullptr;
    info.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
    info.indirectExecutionSet = execution_set_;
    info.indirectCommandsLayout = layout_;
    info.indirectAddress = indirect_buffer_->getDeviceAddress();
    info.indirectAddressSize =
        static_cast<VkDeviceSize>(sequence_count) * kDgcSequenceStride;
    info.preprocessAddress =
        preprocess_buffer_ ? preprocess_buffer_->getDeviceAddress() : 0;
    info.preprocessSize = preprocess_size_;
    // With sequenceCountAddress == NULL this is the exact number of sequences
    // to execute (and the count bounded by the preprocess allocation).
    info.maxSequenceCount = sequence_count;
    info.sequenceCountAddress = 0;
    info.maxDrawCount = 0;
}

void DgcBatch::execute(VkCommandBuffer cmd, uint32_t sequence_count,
                       bool preprocessed) {
    check_sequence_count(sequence_count);
    // VUID-vkCmdExecuteGeneratedCommandsEXT-None-08606: a valid pipeline must
    // be bound at the bind point unless shader objects are enabled. The
    // execution set's initial pipeline is also the shader state the
    // preprocessing snapshot expects.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[0]);
    VkGeneratedCommandsInfoEXT info{};
    fill_info(info, sequence_count);
    dgc_->cmdExecute(cmd, preprocessed ? VK_TRUE : VK_FALSE, &info);
}

void DgcBatch::preprocess(VkCommandBuffer cmd, VkCommandBuffer state_cmd,
                          uint32_t sequence_count) {
    check_sequence_count(sequence_count);
    if (preprocess_size_ == 0) {
        throw std::runtime_error(
            "vkop: this device requested no DGC preprocess buffer");
    }
    // VUID-vkCmdPreprocessGeneratedCommandsEXT-indirectCommandsLayout-11084:
    // the execution set's initial shader state must be bound on the state
    // command buffer.
    vkCmdBindPipeline(state_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[0]);
    VkGeneratedCommandsInfoEXT info{};
    fill_info(info, sequence_count);
    dgc_->cmdPreprocess(cmd, &info, state_cmd);
}

} // namespace vkop

#endif // VK_EXT_device_generated_commands
