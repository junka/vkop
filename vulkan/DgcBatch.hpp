// Copyright 2026 @junka
#ifndef SRC_VULKANDGCBATCH_HPP_
#define SRC_VULKANDGCBATCH_HPP_

#include <cstdint>
#include <memory>
#include <vector>

#include <vulkan/vulkan.hpp>

namespace vkop {

class VulkanBuffer;
class VulkanDevice;
class VulkanPipeline;
struct DeviceGeneratedCommandsInfo;

#ifdef VK_EXT_device_generated_commands
// A host-written batch of compute dispatch sequences for
// VK_EXT_device_generated_commands.
//
// The canonical layout is one token triplet per sequence:
//
//   offset 0    VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT  (u32 index)
//   offset 4    VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT  (<=128 B)
//   offset 132  VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT       (12 B)
//   stride 144
//
// Every sequence therefore selects a pipeline from the execution set, pushes a
// push-constant block and dispatches once. The layout is built from the FIRST
// pipeline's VkPipelineLayout, so every pipeline passed in must have a
// compatible layout (same descriptor set layouts and push constant range) --
// exactly what the execution-set validation requires anyway.
//
// The class owns:
//   - VkIndirectExecutionSetEXT, initial pipeline at index 0, the rest written
//     with vkUpdateIndirectExecutionSetPipelineEXT;
//   - VkIndirectCommandsLayoutEXT with EXPLICIT_PREPROCESS enabled, so both
//     execute(false) and preprocess()+execute(true) are legal;
//   - a host-visible token buffer (INDIRECT_BUFFER + device address);
//   - the preprocess buffer sized by
//   vkGetGeneratedCommandsMemoryRequirementsEXT.
//
// Unlike a vkCmdDispatchIndirect recording, this is not replayable across
// token changes: host writes to the token buffer invalidate any preprocessed
// artifact, so preprocess() must run again after write_sequence(). Compute
// sequences are implicitly unordered regardless of the layout flag.
class DgcBatch {
  public:
    // `pipelines` must all be compute pipelines created with
    // VulkanPipeline::indirect_bindable = true and compatible pipeline
    // layouts. `max_sequences` sizes the token/preprocess buffers (and must
    // be <= the device's maxIndirectSequenceCount).
    // `push_constant_size` is the token updateRange size, in bytes; it must
    // match (or be a subset of) the pipelines' push constant range.
    DgcBatch(std::shared_ptr<VulkanDevice> vdev,
             const std::vector<VulkanPipeline *> &pipelines,
             uint32_t max_sequences, uint32_t push_constant_size);
    ~DgcBatch();

    DgcBatch(const DgcBatch &) = delete;
    DgcBatch &operator=(const DgcBatch &) = delete;

    // True when the device enabled VK_EXT_device_generated_commands (VKOP_DGC)
    // and the entry points the batch needs are resolved.
    static bool supported(const VulkanDevice &vdev);

    // Write sequence `sequence_index`'s execution-set index, push constants and
    // dispatch dimensions into the host-visible token buffer. `push_constants`
    // may be null only when the batch's push_constant_size is 0.
    void write_sequence(uint32_t sequence_index, uint32_t pipeline_index,
                        const void *push_constants, uint32_t push_constant_size,
                        uint32_t x, uint32_t y = 1, uint32_t z = 1);

    // Record vkCmdExecuteGeneratedCommandsEXT for the first `sequence_count`
    // sequences. The caller must have bound the execution set's initial
    // pipeline point's descriptor state (descriptor set or buffer offsets)
    // before this call; execute() binds the initial pipeline itself, because
    // VUID-vkCmdExecuteGeneratedCommandsEXT-None-08606 requires a pipeline at
    // the bind point. When `preprocessed` is true the caller must have
    // recorded preprocess() and submitted it first.
    void execute(VkCommandBuffer cmd, uint32_t sequence_count,
                 bool preprocessed = false);

    // Record vkCmdPreprocessGeneratedCommandsEXT into `cmd` (a PRIMARY command
    // buffer), snapshotting compute state from `state_cmd` (also recording).
    // Binds the execution set's initial pipeline on `state_cmd` so the required
    // initial shader state is present. Submit `cmd` before execute(true).
    void preprocess(VkCommandBuffer cmd, VkCommandBuffer state_cmd,
                    uint32_t sequence_count);

    uint32_t capacity() const { return capacity_; }
    uint32_t stride() const;
    uint32_t push_constant_size() const { return push_constant_size_; }

  private:
    void fill_info(VkGeneratedCommandsInfoEXT &info,
                   uint32_t sequence_count) const;
    void check_sequence_count(uint32_t sequence_count) const;

    std::shared_ptr<VulkanDevice> vdev_;
    VkDevice device_ = VK_NULL_HANDLE;
    const DeviceGeneratedCommandsInfo *dgc_ = nullptr;

    std::vector<VkPipeline> pipelines_;
    VkIndirectExecutionSetEXT execution_set_ = VK_NULL_HANDLE;
    VkIndirectCommandsLayoutEXT layout_ = VK_NULL_HANDLE;
    std::unique_ptr<VulkanBuffer> indirect_buffer_;
    std::unique_ptr<VulkanBuffer> preprocess_buffer_;
    void *mapped_ = nullptr;

    uint32_t capacity_ = 0;
    uint32_t push_constant_size_ = 0;
    VkDeviceSize preprocess_size_ = 0;
};
#endif // VK_EXT_device_generated_commands

} // namespace vkop

#endif // SRC_VKANDGCBATCH_HPP_
