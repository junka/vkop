// Copyright 2026 @junka
#ifndef SRC_VULKANDGCBATCH_HPP_
#define SRC_VULKANDGCBATCH_HPP_

#include <cstdint>
#include <memory>
#include <vector>

#include <vulkan/vulkan.hpp>

namespace vkop {

class VulkanBuffer;
class VulkanCommandBuffer;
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
//   - VkIndirectCommandsLayoutEXT, implicit (flags 0) by default or
//     EXPLICIT_PREPROCESS when `explicit_preprocess` is requested;
//   - a host-visible token buffer (INDIRECT_BUFFER via flags2 + device
//     address);
//   - preprocess storage regions sized by
//     vkGetGeneratedCommandsMemoryRequirementsEXT.
//
// VUID-vkCmdExecuteGeneratedCommandsEXT-preprocessAddress-11142 forbids
// reusing one preprocessAddress for two execute recordings, so every
// execute() (implicit, or explicit after preprocess()) consumes a region
// reserved from the preprocess pool. preprocess() reserves the region it
// writes, and execute(preprocessed=true) reuses that same region -- the
// pairing is 1:1, and a second preprocess() without an intervening execute()
// is rejected. A region is recycled only after retire() is called; the token
// buffer is caller-owned in the sense that write_sequence() overwrites it in
// place, so callers must not rewrite a sequence range until the commands that
// read it have completed. Compute sequences are implicitly unordered
// regardless of the layout flag.
class DgcBatch {
  public:
    // `pipelines` must all be compute pipelines created with
    // VulkanPipeline::indirect_bindable = true and compatible pipeline
    // layouts. `max_sequences` sizes the token/preprocess buffers (and must
    // be <= the device's maxIndirectSequenceCount).
    // `push_constant_size` is the token updateRange size, in bytes; it must
    // match (or be a subset of) the pipelines' push constant range.
    // `explicit_preprocess` selects EXPLICIT_PREPROCESS (then execute must
    // pass preprocessed=true after preprocess()); the default implicit
    // layout takes execute(preprocessed=false).
    DgcBatch(std::shared_ptr<VulkanDevice> vdev,
             const std::vector<VulkanPipeline *> &pipelines,
             uint32_t max_sequences, uint32_t push_constant_size,
             bool explicit_preprocess = false);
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

    // Record vkCmdExecuteGeneratedCommandsEXT for sequences
    // [first_sequence, first_sequence + sequence_count). The caller must have
    // bound the execution set's initial pipeline point's descriptor state
    // (descriptor set or buffer offsets) before this call; execute() binds the
    // initial pipeline itself, because
    // VUID-vkCmdExecuteGeneratedCommandsEXT-None-08606 requires a pipeline at
    // the bind point. When `preprocessed` is true the caller must have
    // recorded preprocess() and submitted it first.
    //
    // The first_sequence form lets one recording issue several disjoint
    // single-dispatch executions out of one token buffer; each execution gets
    // its own preprocess region from the pool. Explicit (preprocessed) layouts
    // currently only support first_sequence == 0, matching preprocess().
    void execute(VkCommandBuffer cmd, uint32_t sequence_count,
                 bool preprocessed = false);
    void execute_range(VkCommandBuffer cmd, uint32_t first_sequence,
                       uint32_t sequence_count, bool preprocessed = false);

    // Record vkCmdPreprocessGeneratedCommandsEXT into `cmd` (a PRIMARY command
    // buffer), snapshotting compute state from `state_cmd` (also recording).
    // Binds the execution set's initial pipeline on `state_cmd` so the required
    // initial shader state is present. Submit `cmd` before execute(true).
    // Reserves one preprocess region for the matching execute(true); a second
    // preprocess() before that execute() is rejected.
    void preprocess(VkCommandBuffer cmd, VkCommandBuffer state_cmd,
                    uint32_t sequence_count);

    // Release preprocess regions whose execute recordings have completed
    // (call after the command buffer that recorded them is idle). Without a
    // retire() call each execute() bumps an in-flight counter and the pool
    // grows by one region per execute; that is valid but unbounded, so a
    // long-running caller should retire.
    void retire(uint32_t completed_executes);

    // Mark every in-use preprocess region free except a pending explicit
    // preprocess() awaiting its execute(true). Call only after the device has
    // completed all commands that used the batch (e.g. at the end of a fully
    // waited engine round). Regions whose preprocessSize is 0 are unaffected.
    void retire_all();

    // True when the layout was created with EXPLICIT_PREPROCESS.
    bool explicit_preprocess() const { return explicit_preprocess_; }

    uint32_t capacity() const { return capacity_; }
    uint32_t stride() const;
    uint32_t push_constant_size() const { return push_constant_size_; }

  private:
    struct PreprocessRegion {
        std::unique_ptr<VulkanBuffer> buffer;
        VkDeviceAddress address = 0;
        VkDeviceSize size = 0;
        bool in_use = false;
    };
    static constexpr size_t kNoRegion = static_cast<size_t>(-1);
    PreprocessRegion *region_at(size_t index) {
        return index == kNoRegion ? nullptr : &preprocess_regions_[index];
    }
    void fill_info(VkGeneratedCommandsInfoEXT &info, uint32_t first_sequence,
                   uint32_t sequence_count, PreprocessRegion *region) const;
    void check_sequence_count(uint32_t sequence_count) const;
    void check_sequence_range(uint32_t first_sequence,
                              uint32_t sequence_count) const;
    size_t acquire_preprocess_region();

    std::shared_ptr<VulkanDevice> vdev_;
    VkDevice device_ = VK_NULL_HANDLE;
    const DeviceGeneratedCommandsInfo *dgc_ = nullptr;

    std::vector<VkPipeline> pipelines_;
    VkIndirectExecutionSetEXT execution_set_ = VK_NULL_HANDLE;
    VkIndirectCommandsLayoutEXT layout_ = VK_NULL_HANDLE;
    std::unique_ptr<VulkanBuffer> indirect_buffer_;
    std::vector<PreprocessRegion> preprocess_regions_;
    void *mapped_ = nullptr;

    uint32_t capacity_ = 0;
    uint32_t push_constant_size_ = 0;
    VkDeviceSize preprocess_size_ = 0;
    uint32_t preprocess_alignment_ = 0;
    uint32_t preprocess_memory_type_bits_ = 0;
    uint32_t preprocess_in_use_ = 0;
    size_t pending_preprocess_region_ = kNoRegion;
    uint32_t pending_preprocess_sequence_count_ = 0;
    bool has_pending_preprocess_ = false;
    bool explicit_preprocess_ = false;
};

// Engine-side single-pipeline submitter for DGC. It lazily builds one
// DgcBatch around `pipe`, writes one sequence per submit() call into rotating
// token slots (so several dispatches recorded into one command buffer never
// share a token slot), and records them through
// VulkanCommandBuffer::execute_generated_commands.
//
// A submit() returns false when DGC cannot record this dispatch (device gate
// off, command buffer is a secondary or SIMULTANEOUS_USE recording, the
// pipeline is not indirect-bindable, the per-round slot budget is exhausted,
// or batch construction failed) and the caller must record the raw dispatch
// instead. Call retire() after every command recorded through this submitter
// has completed on the device; it frees the preprocess regions for reuse and
// restarts the slot cursor for the next round.
class DgcSubmitter {
  public:
    DgcSubmitter() = default;
    DgcSubmitter(const DgcSubmitter &) = delete;
    DgcSubmitter &operator=(const DgcSubmitter &) = delete;

    bool submit(VulkanCommandBuffer &cmd,
                const std::shared_ptr<VulkanDevice> &dev, VulkanPipeline *pipe,
                size_t push_constant_size, const void *push_constants,
                uint32_t x, uint32_t y = 1, uint32_t z = 1);
    void retire();
    bool active() const { return batch_ != nullptr; }

  private:
    std::unique_ptr<DgcBatch> batch_;
    uint32_t capacity_ = 0;
    uint32_t cursor_ = 0;
    bool failed_ = false;
};
#endif // VK_EXT_device_generated_commands

} // namespace vkop

#endif // SRC_VKANDGCBATCH_HPP_
