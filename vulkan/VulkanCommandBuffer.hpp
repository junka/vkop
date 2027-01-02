// Copyright 2025 @junka
#ifndef SRC_VULKANCOMMANDBUFFER_HPP_
#define SRC_VULKANCOMMANDBUFFER_HPP_

#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDebug.hpp"
#include "vulkan/VulkanGraphicsPipeline.hpp"
#include "vulkan/VulkanPipeline.hpp"
#include "vulkan/VulkanSemaphore.hpp"

#include <functional>
#include <memory>
#include <vulkan/vulkan.hpp>

namespace vkop {
namespace core {
class ITensor;
}
#ifdef VK_EXT_device_generated_commands
class DgcBatch;
#endif
class VulkanCommandBuffer {

  public:
    explicit VulkanCommandBuffer(std::shared_ptr<VulkanCommandPool> cmdpool,
                                 int id = 0, bool secondary = false);
    ~VulkanCommandBuffer();

    // Graph-submit readback hook. Set by Runtime::Run() while VKOP_GRAPH_SUBMIT
    // is active, cleared at the end of the round. Tensor::copyToCPU fires it
    // immediately before a synchronous GPU->CPU readback so the Runtime can
    // close+submit the segment currently being recorded: the readback's own
    // submission must observe its producers already submitted on the queue
    // (the per-level path relies on the same single-queue FIFO ordering). Null
    // whenever graph mode is off, so the hook is a no-op cost elsewhere.
    //
    // All three hooks are thread_local: they capture the recording Run()'s
    // stack frame, so they belong to the thread running that Run() (a second
    // Runtime on another thread, e.g. a vision tower next to the LLM, gets
    // its own), and Runtime clears them with a scope guard so an op that
    // throws mid-round cannot leave them pointing into a dead frame.
    static thread_local std::function<void(core::ITensor &)> pre_readback_hook;
    // Graph mode: close and submit the open segment and continue the current
    // op's recording in a fresh one (Operator::repoint_graph_cmd). A long op
    // splits its dispatches across command buffers with it, so no single
    // Metal command buffer runs long enough for the GPU watchdog.
    static thread_local std::function<void()> segment_break_hook;
    // Graph mode: run work on ANOTHER queue (a Metal 4 kernel, core/
    // MetalBridge) between two Vulkan submits. The hook closes and submits the
    // open segment, calls `encode(after_sem, after_val, &done_sem, &done_val)`
    // with the timeline value that segment signals (VK_NULL_HANDLE: nothing
    // submitted yet), makes the next segment wait on the returned value, and
    // repoints the current op at that fresh segment. Null outside graph mode
    // (callers then keep their Vulkan kernel).
    using ForeignEncode = std::function<void(VkSemaphore, uint64_t,
                                             VkSemaphore *, uint64_t *)>;
    static thread_local std::function<void(const ForeignEncode &)>
        foreign_queue_hook;

    VulkanCommandBuffer() = delete;

    // Begin recording commands
    void begin();

    // End recording commands
    void end();

    void bind(VulkanPipeline &pipeline, VkDescriptorSet descriptor_set);

    // Bind only the pipeline, no descriptor set. Used by the buffer-device-
    // address kernels, whose pipeline layout declares zero descriptor sets
    // and whose data addresses travel in the push constants.
    void bind_pipeline(VulkanPipeline &pipeline);
    // vkCmdBindPipeline unless this recording already has it bound.
    void bind_compute_pipeline(VkPipeline pipeline);

    void bindGraphics(VulkanGraphicsPipeline &pipeline,
                      VkDescriptorSet descriptor_set, VkBuffer vertex_buffer,
                      VkBuffer indexbuffer);

    // Submit the command buffer to a queue
    uint64_t submit(const std::shared_ptr<VulkanQueue> &queue);
    static void submit(const std::shared_ptr<VulkanQueue> &queue,
                       std::vector<VkSubmitInfo> &submit_infos);
    // Same, but reports completion through a caller-owned fence. This is how a
    // batch of segments is tracked on a device without timeline semaphores:
    // the batch has no per-recording signal to wait on, so one fence per
    // submission is the only handle the host can hold (see the fence ring in
    // runtime.cpp).
    static void submit(const std::shared_ptr<VulkanQueue> &queue,
                       std::vector<VkSubmitInfo> &submit_infos, VkFence fence);

    VkSubmitInfo buildSubmitInfo();

    // Reset the command buffer
    void reset();

    void clearWaits() {
        m_waitsems_.clear();
        m_waitstages_.clear();
        m_waitvalues_.clear();
        m_sigsems_.clear();
        m_sigvalues_.clear();
    }
    void
    addWait(VkSemaphore sem, uint64_t value,
            VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
        // On a device without timeline semaphores the producer cannot express
        // this dependency either: its binary semaphore has no value to compare
        // and can be consumed by exactly ONE queue submission, while a
        // fan-out consumer set waits on it from several. submit() therefore
        // waits the submit fence before returning there, so submission order
        // already carries the ordering this wait asks for, and recording the
        // wait would only add an imbalance (a semaphore nobody signals any
        // more, since buildSubmitInfo() stops signalling it in that mode).
        if (!m_support_timeline_) {
            return;
        }
        m_waitsems_.emplace_back(sem);
        if (m_support_timeline_) {
            m_waitvalues_.emplace_back(value);
        }
        m_waitstages_.emplace_back(stage);
    }

    void
    addWait(VkSemaphore sem, uint64_t value, VkSemaphore sigsem,
            VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
        // Same reason as the overload above.
        if (!m_support_timeline_) {
            return;
        }
        m_waitsems_.emplace_back(sem);
        m_sigsems_.emplace_back(sigsem);
        if (m_support_timeline_) {
            m_waitvalues_.emplace_back(value);
        }
        m_waitstages_.emplace_back(stage);
    }

    int wait();

    // True while this recording's submission has not been reaped by wait().
    // Only meaningful on a device without timeline semaphores, where the fence
    // is the completion signal; a caller that wants to keep N recordings in
    // flight (or recycle one) asks this before resetting and re-recording.
    bool fencePending() const { return m_fence_pending_; }

    // Hand this recording the fence that its batched submission signals (the
    // fence ring in runtime.cpp), so wait() holds that submission instead of
    // stalling the whole device. VK_NULL_HANDLE (timeline device, or a batch
    // submitted without a fence) leaves wait() exactly as it was.
    void setSubmitFence(VkFence fence) { m_submit_fence_ = fence; }

    // Get the Vulkan command buffer handle
    VkCommandBuffer get() const { return m_commandBuffer_; }

    // Get the command pool this buffer was allocated from (used by tensor
    // upload fallbacks that need a VulkanCommandPool for a fresh staging copy).
    std::shared_ptr<VulkanCommandPool> getCommandPool() const {
        return m_cmdpool_;
    }

    // Mark this command buffer as replayable: begin() will use
    // SIMULTANEOUS_USE_BIT instead of ONE_TIME_SUBMIT_BIT so the recorded
    // buffer can be submitted more than once (cuda-graph-style replay). The
    // caller must NOT call reset() between replays.
    void set_replayable(bool v) { replayable_ = v; }
    bool is_replayable() const { return replayable_; }

    void push_constants(VulkanPipeline &pipeline, uint32_t size,
                        const void *ptr);
    void dispatch(int w = 1, int h = 1, int z = 1);

    // Debug_utils label attached to the next dispatch/dispatch_indirect
    // recorded here. Set once per op by Operator::onExecute so every Event
    // Browser entry carries the graph node's name; empty string disables.
    void set_debug_label(std::string name) { debug_label_ = std::move(name); }

    // Full memory barrier covering every prior write in this recording. Used
    // by graph-submit mode (VKOP_GRAPH_SUBMIT), which packs many levels into
    // ONE command buffer: the timeline-semaphore ordering that normally sits
    // between per-op command buffers does not exist inside a single recording,
    // so the producer->consumer memory dependency has to come from a barrier.
    // MEMORY_WRITE -> MEMORY_READ|MEMORY_WRITE over ALL_COMMANDS covers every
    // pair the graph can produce (shader, transfer via vkCmdCopyBuffer/
    // vkCmdUpdateBuffer, indirect dispatch reads).
    void pipelineBarrier(bool order_transfer_writes = false);
    // Full memory dependency on everything earlier in queue submission
    // order (earlier segments included); opens each activation-reuse segment.
    void fullMemoryBarrier();

    // Append secondary command buffers to this (primary) recording, in array
    // order. A secondary stays EXECUTABLE after vkEndCommandBuffer AND after
    // being executed, so the same recording can be re-executed from a fresh
    // primary every round: one vkCmdExecuteCommands + one vkQueueSubmit per
    // round instead of one submit per segment. The driver charges MoltenVK per
    // submitted command buffer (~0.16ms each), which is what made fine-grained
    // segment replay 3x slower than graph mode; nesting the segments removes
    // that cost without giving up the per-segment recording granularity.
    void execute_commands(const std::vector<VkCommandBuffer> &secondaries);

    // Dispatch with dimensions read from a GPU buffer (vkCmdDispatchIndirect).
    // `buffer` holds a VkDispatchIndirectCommand{uint32 x,y,z} at `offset`.
    // Enables data-driven dispatch where the thread count depends on a shape
    // value computed on the GPU (e.g. kv_len-dependent attention), avoiding a
    // GPU->CPU readback just to know the dispatch dims. The buffer must have
    // been written (e.g. by a shape->dispatch shader) and barriered to
    // INDIRECT_READ before this call.
    void dispatch_indirect(VkBuffer buffer, VkDeviceSize offset = 0);

#ifdef VK_EXT_device_generated_commands
    // True when this command buffer is a primary recording created without
    // SIMULTANEOUS_USE (DGC execute forbids SIMULTANEOUS_USE by VUID 11143 and
    // secondary command buffers by VUID 11147).
    bool can_record_generated_commands() const;
    // Record one DgcBatch execution range: rejects secondary / SIMULTANEOUS_USE
    // recordings, emits the debug label, marks the command buffer as
    // memory-touching for the barrier tracker, and invalidates the cached
    // bound-pipeline/descriptor-buffer state because the DGC execution
    // invalidates shader/push-constant state.
    void execute_generated_commands(DgcBatch &batch, uint32_t first_sequence,
                                    uint32_t sequence_count,
                                    bool preprocessed = false);
#endif

    void exec(const std::shared_ptr<VulkanQueue> &queue);

    // GPU timestamp profiling (submit-side attribution). Writes a timestamp
    // into this command buffer's recording at the given query index. Call
    // writeTimestampBegin AFTER begin() (TOP_OF_PIPE = when the cmd reaches
    // the front of the queue) and writeTimestampEnd BEFORE end()
    // (BOTTOM_OF_PIPE = after all prior work in this cmd completes). The host
    // reads results via vkGetQueryPoolResults after the round's final wait.
    // Used by VKOP_SUBMIT_PROF to attribute the ~515ms submit floor per op-type
    // (opprof only measures CPU record time, not GPU execution).
    //
    // The pair is reset in-stream here (core 1.0 vkCmdResetQueryPool), not on
    // the host: vkResetQueryPool is core 1.2, and on Android the loader exports
    // a trampoline for it on a 1.1 driver, so the loaded pointer is non-null
    // and calling it jumps to the driver's null dispatch slot (measured: Adreno
    // 650, pc=0). Resetting in the recorded stream is portable to 1.0, and a
    // CACHED replay carries the reset with it, so every re-submission reports
    // that replay's own span instead of a stale one.
    void writeTimestampBegin(VkQueryPool pool, uint32_t query) {
        vkCmdResetQueryPool(m_commandBuffer_, pool, query, 2);
        vkCmdWriteTimestamp(m_commandBuffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            pool, query);
    }
    void writeTimestampEnd(VkQueryPool pool, uint32_t query) {
        vkCmdWriteTimestamp(m_commandBuffer_,
                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, query);
    }
    // Reset a range of timestamp queries at the start of the frame. Must be
    // recorded into a command buffer that runs before any query writes.
    static void resetQueryRange(VkCommandBuffer cmd, VkQueryPool pool,
                                uint32_t first, uint32_t count) {
        vkCmdResetQueryPool(cmd, pool, first, count);
    }

    VkSemaphore getSignalSemaphore() const {
        return m_signalsem_->getSemaphore();
    }
    uint64_t getSignalValue() const { return m_signalValue_; }

  private:
    int id_ = 0;
    std::shared_ptr<VulkanCommandPool> m_cmdpool_;
    bool m_support_timeline_ = true;
    uint64_t m_signalValue_ = 0;
    std::string debug_label_;

    VkCommandBuffer m_primaryBuffer_ = VK_NULL_HANDLE;
    VkCommandBuffer m_commandBuffer_ = VK_NULL_HANDLE;

    std::unique_ptr<VulkanSemaphore> m_signalsem_ = nullptr;
    // Per-submit host sync object for devices without timeline semaphores: a
    // binary semaphore cannot be waited on from the host (vkWaitSemaphores
    // takes timeline semaphores only), so "has this recording finished?" is
    // answered by a fence. VK_NULL_HANDLE on devices that do support timeline
    // semaphores, where the signal value is the sync object instead.
    VkFence m_fence_ = VK_NULL_HANDLE;
    // Set by submit() and cleared by wait() in that mode; a fence cannot be
    // reset while the submission it belongs to is still pending.
    bool m_fence_pending_ = false;
    // Fence of the batch this recording was submitted in, owned by the caller
    // (see setSubmitFence). Consumed (and cleared) by the first wait(), and
    // dropped by reset() so a re-recorded buffer never inherits it.
    VkFence m_submit_fence_ = VK_NULL_HANDLE;
    std::vector<VkSemaphore> m_waitsems_;
    std::vector<VkSemaphore> m_sigsems_;
    std::vector<uint64_t> m_waitvalues_;
    std::vector<uint64_t> m_sigvalues_;
    std::vector<VkPipelineStageFlags> m_waitstages_;
    VkTimelineSemaphoreSubmitInfo m_timeline_submit_info_ = {};
    bool replayable_ = false;
    // Allocated at SECONDARY level: executed by a primary via
    // vkCmdExecuteCommands instead of submitted on its own.
    bool secondary_ = false;
    VkCommandBufferInheritanceInfo m_inheritance_{};
    // Last VK_EXT_descriptor_buffer bound in this recording. Binding is
    // command-buffer state, so a dispatch only re-binds when the pipeline
    // switches; VK_NULL_HANDLE means nothing is bound yet. Reset with the
    // command buffer (begin/reset), since both return state to initial.
    VkBuffer m_descriptor_buffer_bound_ = VK_NULL_HANDLE;
    // Last compute pipeline bound in this recording. Consecutive dispatches of
    // one kernel (multi-pass ops, runs of the same op type) skip the redundant
    // vkCmdBindPipeline, which MoltenVK turns into a full re-apply of the
    // Metal pipeline state. Reset with the recording, like the field above.
    VkPipeline m_bound_pipeline_ = VK_NULL_HANDLE;

    // Allocate command buffers
    void allocate();
};

} // namespace vkop

#endif // SRC_VULKANCOMMANDBUFFER_HPP_
