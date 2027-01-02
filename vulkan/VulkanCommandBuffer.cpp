// Copyright 2025 - 2026 @junka
#include "vulkan/VulkanCommandBuffer.hpp"
#include "vulkan/VulkanSemaphore.hpp"
#include "vulkan/BarrierTracker.hpp"
#ifdef VK_EXT_device_generated_commands
#include "vulkan/DgcBatch.hpp"
#endif

#include "vulkan/DescriptorWriteProf.hpp"
#include "vulkan/VulkanLib.hpp"
#include <memory>
#include <string>

namespace vkop {

#define UP_DIV(x, y) (((x) + (y) - 1) / (y))

namespace {
// A negative VkResult out of a submit or a wait is usually
// VK_ERROR_DEVICE_LOST (-4): the driver killed the GPU mid-submission and
// every later submit from this process fails too. The bare number reads like
// a timeout, so name it -- the recovery is a process restart, not a retry,
// and llm_serve keys off the "VK_ERROR_DEVICE_LOST" text.
std::string vk_result_label(VkResult r) {
    if (r == VK_ERROR_DEVICE_LOST)
        return "[VK_ERROR_DEVICE_LOST: GPU is gone, restart required]";
    return "[VkResult=" + std::to_string(static_cast<int>(r)) + "]";
}
}  // namespace

thread_local std::function<void()> VulkanCommandBuffer::segment_break_hook =
    nullptr;
thread_local std::function<void(const VulkanCommandBuffer::ForeignEncode &)>
    VulkanCommandBuffer::foreign_queue_hook = nullptr;
thread_local std::function<void(core::ITensor &)>
    VulkanCommandBuffer::pre_readback_hook = nullptr;

void VulkanCommandBuffer::pipelineBarrier(bool order_transfer_writes) {
    // Narrow barrier: the graph segment only issues compute shader dispatches,
    // vkCmdDispatchIndirect (Attention's flash/row/split routines read their
    // grid from the device-local RoundState buffer) and
    // vkCmdCopyBuffer/vkCmdUpdateBuffer/image transfers. We do NOT emit
    // graphics, raytrace or host-copy work between levels.
    //
    // DRAW_INDIRECT / INDIRECT_COMMAND_READ must be in scope on both sides:
    // the dst side orders the state-buffer copy (or any prior writer) before
    // the next level's vkCmdDispatchIndirect grid read; the src side orders a
    // prior level's indirect read before a later writer reuses that buffer.
    // Measured on MiniMax-H3 with ALAP + activation reuse: a schedule that
    // reuses buffers across levels produced nondeterministic outputs until
    // this scope was added (bit-exact vs the VKOP_ACTIVATION_REUSE=0 reference
    // after). COMPUTE_SHADER|TRANSFER|DRAW_INDIRECT + SHADER|TRANSFER|INDIRECT
    // access is still far tighter than ALL_COMMANDS and kept the ~0.01 ms/
    // barrier cost of the 980-level decode loop.
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.pNext = nullptr;
    barrier.srcAccessMask =
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                            VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    // Activation reuse hands a buffer to a later level's writer, which may be
    // a vkCmdUpdateBuffer/copy (write-after-write through a transfer).
    if (order_transfer_writes)
        barrier.dstAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
    const VkPipelineStageFlags stages =
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    vkCmdPipelineBarrier(m_commandBuffer_, stages, stages, 0, 1, &barrier, 0,
                         nullptr, 0, nullptr);
    barrier_track_global(m_commandBuffer_, stages, stages,
                         barrier.dstAccessMask);
}

void VulkanCommandBuffer::fullMemoryBarrier() {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(m_commandBuffer_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier,
                         0, nullptr, 0, nullptr);
    barrier_track_global(m_commandBuffer_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         barrier.dstAccessMask);
}

void VulkanCommandBuffer::execute_commands(
    const std::vector<VkCommandBuffer> &secondaries) {
    if (secondaries.empty())
        return;
    // ONE call for the whole round; the memory dependency between the chained
    // secondaries is the barrier each one records as its last command (see
    // Runtime's VKOP_SEC_CMD branch of graph_submit).
    barrier_track_work(m_commandBuffer_);
    vkCmdExecuteCommands(m_commandBuffer_,
                         static_cast<uint32_t>(secondaries.size()),
                         secondaries.data());
}

VulkanCommandBuffer::VulkanCommandBuffer(
    std::shared_ptr<VulkanCommandPool> cmdpool, int id, bool secondary)
    : id_(id), m_cmdpool_(std::move(cmdpool)) {
    secondary_ = secondary;
    m_inheritance_.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    allocate();
    std::shared_ptr<VulkanDevice> device = m_cmdpool_->getVulkanDevice();
    m_support_timeline_ = device->is_support_timeline_semaphore();

    // Exportable when a libcuda route asked for exportable allocations and the
    // device can export a timeline semaphore as an fd: the async libcuda
    // handoff (core/CudaBridge) imports the segment's signal semaphore into
    // CUDA as an external timeline semaphore. Plain Vulkan runs keep
    // non-exportable semaphores.
    const bool export_sem =
        device->allocate_exportable() &&
        device->is_support_external_timeline_semaphore();
    m_signalsem_ = std::make_unique<VulkanSemaphore>(
        device->getLogicalDevice(), device->is_support_timeline_semaphore(), 0,
        export_sem);

    // Fallback sync object for a device with no timeline semaphores: there the
    // binary semaphore above has no value to compare and cannot be waited on
    // from the host, so every submit carries this fence instead (see submit()
    // and wait()). Created signalled so a wait() before the first submit is a
    // no-op rather than a hang.
    if (!m_support_timeline_) {
        VkFenceCreateInfo fence_info{};
        fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        VkResult fres = vkCreateFence(device->getLogicalDevice(), &fence_info,
                                      nullptr, &m_fence_);
        if (fres != VK_SUCCESS) {
            throw std::runtime_error("Failed to create submit fence! " +
                                     vk_result_label(fres));
        }
    }
}

void VulkanCommandBuffer::bind(VulkanPipeline &pipeline,
                               VkDescriptorSet descriptor_set) {
    // Split-timed per command: under VK_KHR_push_descriptor
    // vkCmdBindDescriptorSets goes away (the bindings are pushed instead) while
    // vkCmdBindPipeline stays, so only the "bind_ds" column is in play.
    const bool prof = ds_prof_enabled();
    const uint64_t t_prof0 = prof ? ds_prof_now() : 0;
    bind_compute_pipeline(pipeline.getPipeline());
    const uint64_t t_prof1 = prof ? ds_prof_now() : 0;
    if (pipeline.usesDescriptorBuffer()) {
        // The descriptor bytes live in the pipeline's own buffer; only the
        // buffer binding is stateful. Re-bind it when switching pipelines and
        // always set this dispatch's set offset (the token encodes the slot).
        const VkBuffer buffer = pipeline.getDescriptorBuffer();
        if (buffer != m_descriptor_buffer_bound_) {
            pipeline.bindDescriptorBuffer(m_commandBuffer_);
            m_descriptor_buffer_bound_ = buffer;
        }
        pipeline.setDescriptorBufferOffsets(m_commandBuffer_, descriptor_set);
    } else {
        vkCmdBindDescriptorSets(
            m_commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE,
            pipeline.getPipelineLayout(), 0, 1, &descriptor_set, 0, nullptr);
    }
    if (prof) {
        ds_prof_record("bind_pipeline", t_prof1 - t_prof0, 1);
        ds_prof_record("bind_ds", ds_prof_now() - t_prof1, 1);
    }
}

void VulkanCommandBuffer::bind_pipeline(VulkanPipeline &pipeline) {
    if (!ds_prof_enabled()) {
        bind_compute_pipeline(pipeline.getPipeline());
        return;
    }
    const uint64_t t_prof0 = ds_prof_now();
    bind_compute_pipeline(pipeline.getPipeline());
    ds_prof_record("bind_pipeline", ds_prof_now() - t_prof0, 1);
}

void VulkanCommandBuffer::bind_compute_pipeline(VkPipeline pipeline) {
    if (pipeline == m_bound_pipeline_)
        return;
    vkCmdBindPipeline(m_commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE,
                      pipeline);
    m_bound_pipeline_ = pipeline;
}

void VulkanCommandBuffer::bindGraphics(VulkanGraphicsPipeline &pipeline,
                                       VkDescriptorSet descriptor_set,
                                       VkBuffer vertex_buffer,
                                       VkBuffer indexbuffer) {
    vkCmdBindPipeline(m_commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      pipeline.getPipeline());
    if (vertex_buffer) {
        VkBuffer vertex_buffers[] = {vertex_buffer};
        VkDeviceSize offsets[] = {0};
        vkCmdBindVertexBuffers(m_commandBuffer_, 0, 1, vertex_buffers, offsets);
    }
    if (indexbuffer) {
        vkCmdBindIndexBuffer(m_commandBuffer_, indexbuffer, 0,
                             VK_INDEX_TYPE_UINT32);
    }
    vkCmdBindDescriptorSets(m_commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipeline.getPipelineLayout(), 0, 1, &descriptor_set,
                            0, nullptr);
}

VulkanCommandBuffer::~VulkanCommandBuffer() {
    std::shared_ptr<VulkanDevice> device = m_cmdpool_->getVulkanDevice();
    if (m_commandBuffer_) {
        vkFreeCommandBuffers(device->getLogicalDevice(),
                             m_cmdpool_->getCommandPool(id_), 1,
                             &m_commandBuffer_);
    }
    if (m_primaryBuffer_) {
        vkFreeCommandBuffers(device->getLogicalDevice(),
                             m_cmdpool_->getCommandPool(id_), 1,
                             &m_primaryBuffer_);
    }
    if (m_fence_ != VK_NULL_HANDLE) {
        vkDestroyFence(device->getLogicalDevice(), m_fence_, nullptr);
        m_fence_ = VK_NULL_HANDLE;
    }
}

void VulkanCommandBuffer::allocate() {
    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool = m_cmdpool_->getCommandPool(id_);
    alloc_info.level = secondary_ ? VK_COMMAND_BUFFER_LEVEL_SECONDARY
                                  : VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = 1;

    std::shared_ptr<VulkanDevice> device = m_cmdpool_->getVulkanDevice();
    auto ret = vkAllocateCommandBuffers(device->getLogicalDevice(), &alloc_info,
                                        &m_commandBuffer_);
    if (ret != VK_SUCCESS) {
        fprintf(stderr, "ret %d\n", ret);
        throw std::runtime_error("Failed to allocate command buffer");
    }
}

void VulkanCommandBuffer::begin() {
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    // ONE_TIME_SUBMIT is the default (cheapest on most drivers) but prevents
    // re-submission. Replayable buffers (cached for cuda-graph-style replay)
    // use SIMULTANEOUS_USE so the same recording can be submitted every round.
    begin_info.flags = replayable_
                           ? VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT
                           : VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    // A compute-only secondary inherits nothing (no render pass), but the
    // inheritance info struct itself is required at SECONDARY level.
    if (secondary_)
        begin_info.pInheritanceInfo = &m_inheritance_;

    // replayable_ 的 buffer 可能已经处于 Executable 状态 (上轮 end + submit
    // 过, reset 循环不再主动 reset), 必须先 vkResetCommandBuffer 让它回到
    // Initial 再 begin. 非 replayable buffer 依赖外部 reset 循环, 不做隐式 reset.
    if (replayable_) {
        vkResetCommandBuffer(m_commandBuffer_, 0);
    }
    // begin() always starts a fresh recording (non-replayable buffers were
    // reset externally); descriptor-buffer binding is recording state.
    m_descriptor_buffer_bound_ = VK_NULL_HANDLE;
    m_bound_pipeline_ = VK_NULL_HANDLE;
    barrier_track_reset(m_commandBuffer_);

    // Defensive: a NULL handle means the buffer was never allocated (or was
    // lost); re-allocate rather than crashing inside vkBeginCommandBuffer.
    if (m_commandBuffer_ == VK_NULL_HANDLE) {
        allocate();
    }
    if (vkBeginCommandBuffer(m_commandBuffer_, &begin_info) != VK_SUCCESS) {
        throw std::runtime_error("Failed to begin recording command buffer!");
    }
}

void VulkanCommandBuffer::end() {
    if (vkEndCommandBuffer(m_commandBuffer_) != VK_SUCCESS) {
        throw std::runtime_error("Failed to record command buffer!");
    }
}

uint64_t
VulkanCommandBuffer::submit(const std::shared_ptr<VulkanQueue> &queue) {

    // buildSubmitInfo() reserves the timeline signal value; reserving one
    // here as well burnt two values per submit and threw the first away.
    if (!m_support_timeline_) {
        m_signalValue_ = 0;
    }

    auto submit_info = buildSubmitInfo();

    if (!m_support_timeline_) {
        // Without timeline semaphores the fence is the only completion signal:
        // buildSubmitInfo() signals no semaphore there (addWait() drops the
        // waits, so nothing would consume it) and the host cannot poll a
        // binary semaphore. The submission is asynchronous and wait() reaps
        // this recording's fence, so a caller can keep several levels or
        // segments in flight (see the fence ring in runtime.cpp).
        VkDevice vdev = m_cmdpool_->getVulkanDevice()->getLogicalDevice();
        // A previous submission still parked on this recording has to be reaped
        // before its fence can be reset, so the caller is allowed to keep
        // several recordings in flight but not to recycle one early.
        if (m_fence_pending_) {
            VkResult pre =
                vkWaitForFences(vdev, 1, &m_fence_, VK_TRUE, UINT64_MAX);
            if (pre != VK_SUCCESS) {
                fprintf(stderr, "fence ret %d\n", pre);
                throw std::runtime_error("Failed to wait for submit fence! " +
                                         vk_result_label(pre));
            }
            m_fence_pending_ = false;
        }
        vkResetFences(vdev, 1, &m_fence_);
        auto ret =
            vkQueueSubmit(queue->getQueue(), 1, &submit_info, m_fence_);
        if (ret != VK_SUCCESS) {
            fprintf(stderr, "ret %d\n", ret);
            throw std::runtime_error("Failed to submit sem command buffer! " +
                                     vk_result_label(ret));
        }
        m_fence_pending_ = true;
        queue->bumpSubmitCount();
        clearWaits();
        return 0;
    }

    auto ret =
        vkQueueSubmit(queue->getQueue(), 1, &submit_info, VK_NULL_HANDLE);
    if (ret != VK_SUCCESS) {
        fprintf(stderr, "ret %d\n", ret);
        throw std::runtime_error("Failed to submit sem command buffer! " +
                                 vk_result_label(ret));
    }
    queue->bumpSubmitCount();
    clearWaits();
    return m_signalValue_;
}

void VulkanCommandBuffer::submit(const std::shared_ptr<VulkanQueue> &queue,
                                 std::vector<VkSubmitInfo> &submit_infos,
                                 VkFence fence) {
    auto ret = vkQueueSubmit(queue->getQueue(),
                             static_cast<uint32_t>(submit_infos.size()),
                             submit_infos.data(), fence);
    if (ret != VK_SUCCESS) {
        fprintf(stderr, "ret %d\n", ret);
        throw std::runtime_error("Failed to submit sem command buffer! " +
                                 vk_result_label(ret));
    }
    queue->bumpSubmitCount();
}

void VulkanCommandBuffer::submit(const std::shared_ptr<VulkanQueue> &queue,
                                 std::vector<VkSubmitInfo> &submit_infos) {
    auto ret = vkQueueSubmit(queue->getQueue(),
                             static_cast<uint32_t>(submit_infos.size()),
                             submit_infos.data(), VK_NULL_HANDLE);
    if (ret != VK_SUCCESS) {
        fprintf(stderr, "ret %d\n", ret);
        throw std::runtime_error("Failed to submit sem command buffer! " +
                                 vk_result_label(ret));
    }
    queue->bumpSubmitCount();
}

VkSubmitInfo VulkanCommandBuffer::buildSubmitInfo() {
    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;

    // The per-recording semaphore exists to hand a timeline value to whoever
    // wants to wait for this recording. A device without timeline semaphores
    // has no such value and no legal consumer for a binary semaphore that gets
    // signalled once per round, so it is left off that submission and the
    // fence in submit() reports completion instead.
    if (m_support_timeline_) {
        m_sigsems_.push_back(m_signalsem_->getSemaphore());
        submit_info.signalSemaphoreCount =
            static_cast<uint32_t>(m_sigsems_.size());
        submit_info.pSignalSemaphores = m_sigsems_.data();
    }

    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &m_commandBuffer_;

    submit_info.waitSemaphoreCount = static_cast<uint32_t>(m_waitsems_.size());
    submit_info.pWaitSemaphores =
        m_waitsems_.empty() ? nullptr : m_waitsems_.data();
    submit_info.pWaitDstStageMask =
        m_waitstages_.empty() ? nullptr : m_waitstages_.data();

    if (m_support_timeline_) {
        m_signalValue_ = m_cmdpool_->getNextSubmitValue();
        m_timeline_submit_info_.sType =
            VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        m_timeline_submit_info_.pNext = nullptr;
        m_timeline_submit_info_.waitSemaphoreValueCount =
            static_cast<uint32_t>(m_waitvalues_.size());
        m_timeline_submit_info_.pWaitSemaphoreValues =
            m_waitvalues_.empty() ? nullptr : m_waitvalues_.data();
        m_timeline_submit_info_.signalSemaphoreValueCount =
            static_cast<uint32_t>(m_sigsems_.size());
        // assign, not resize: resize only fills NEW slots, so a second build
        // without clearWaits() kept the previous submit's signal values.
        m_sigvalues_.assign(m_sigsems_.size(), m_signalValue_);
        m_timeline_submit_info_.pSignalSemaphoreValues = m_sigvalues_.data();
        submit_info.pNext = &m_timeline_submit_info_;
    }

    return submit_info;
}

int VulkanCommandBuffer::wait() {
    std::shared_ptr<VulkanDevice> device = m_cmdpool_->getVulkanDevice();

    // A binary semaphore cannot be waited on from the host (vkWaitSemaphores
    // takes timeline semaphores only, and pValues = nullptr was invalid), so
    // the submit fence is this recording's completion signal when it was
    // submitted on its own. Waiting a fence that already signalled is free,
    // which is what lets the caller wait lazily: submit() does not block, and
    // whoever needs the recording (a recycle, a readback, the end of the
    // round) waits here. A recording submitted as part of a batch has no
    // fence, and the fallback below is what keeps wait() honest for it.
    //
    // This used to pop one entry off m_waitsems_ first, leaving it shorter
    // than m_waitvalues_/m_waitstages_; callers clearWaits() after waiting,
    // so the pop did nothing useful and could only desync the three lists.
    if (!m_support_timeline_) {
        if (m_fence_pending_) {
            VkResult fres = vkWaitForFences(device->getLogicalDevice(), 1,
                                            &m_fence_, VK_TRUE, UINT64_MAX);
            m_fence_pending_ = false;
            if (fres != VK_SUCCESS) {
                std::fprintf(stderr, "[fence-wait] res=%d this=%p\n",
                             static_cast<int>(fres), static_cast<void *>(this));
                throw std::runtime_error("Failed to wait for submit fence! " +
                                         vk_result_label(fres));
            }
            return 0;
        }
        // The submission this recording went into may still be carrying a fence
        // of its own (the batch paths arm one through setSubmitFence): waiting
        // that submission is all wait() has ever meant here, and it keeps the
        // caller from stalling every other queue as well.
        VkFence shared = m_submit_fence_;
        m_submit_fence_ = VK_NULL_HANDLE;
        if (shared != VK_NULL_HANDLE) {
            VkResult sres =
                vkWaitForFences(device->getLogicalDevice(), 1, &shared,
                                VK_TRUE, UINT64_MAX);
            if (sres != VK_SUCCESS) {
                std::fprintf(stderr, "[fence-wait] shared res=%d this=%p\n",
                             static_cast<int>(sres), static_cast<void *>(this));
                throw std::runtime_error("Failed to wait for submit fence! " +
                                         vk_result_label(sres));
            }
            return 0;
        }
        // No fence of ours is pending, but that does NOT mean this recording
        // has finished: only submit(queue) (the per-recording form) installs
        // the fence. A recording batched through the static
        // submit(queue, submit_infos) -- the per-op level flush, the segment
        // fence ring, run_nan_scan, run_level_stat -- has no object of its
        // own anywhere. wait() is the only completion contract those callers
        // have ("read back after waiting"), so it has to fall back to the
        // device-wide wait this path used before the fence existed. Every such
        // submit now hands its fence over through setSubmitFence(), so this is
        // reached only when a batch was submitted without one.
        VkResult wres = vkDeviceWaitIdle(device->getLogicalDevice());
        if (wres != VK_SUCCESS) {
            throw std::runtime_error("Failed to wait for device idle! " +
                                     vk_result_label(wres));
        }
        return 0;
    }

    auto *signalsem = m_signalsem_->getSemaphore();
    VkSemaphoreWaitInfo wait_info{};
    wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wait_info.semaphoreCount = 1;
    wait_info.pSemaphores = &signalsem;

    uint64_t cur_time = 0;
    vkGetSemaphoreCounterValue(device->getLogicalDevice(), signalsem,
                               &cur_time);
    // Reached means done: >= (it was >, which paid a vkWaitSemaphores call
    // for every buffer whose counter sat exactly on its signal value).
    if (cur_time >= m_signalValue_) {
        return 0;
    }
    wait_info.pValues = &m_signalValue_;

    VkResult wres = vkWaitSemaphores(device->getLogicalDevice(), &wait_info,
                                     UINT64_MAX);
    if (VK_SUCCESS != wres) {
        std::fprintf(stderr,
                     "[sem-wait] res=%d timeline=%d want=%llu cur=%llu "
                     "this=%p\n",
                     static_cast<int>(wres),
                     static_cast<int>(m_support_timeline_),
                     static_cast<unsigned long long>(m_signalValue_),
                     static_cast<unsigned long long>(cur_time),
                     static_cast<void *>(this));
        throw std::runtime_error("Failed to wait for timeline semaphore! " +
                                 vk_result_label(wres));
    }

    return 0;
}

void VulkanCommandBuffer::reset() {
    if (vkResetCommandBuffer(m_commandBuffer_, 0) != VK_SUCCESS) {
        throw std::runtime_error("Failed to reset command buffer!");
    }
    m_descriptor_buffer_bound_ = VK_NULL_HANDLE;
    m_bound_pipeline_ = VK_NULL_HANDLE;
    // A recycled recording must not wait the fence of the batch it used to be
    // part of: that submission has been reaped by now, and the slot may already
    // carry a newer one.
    m_submit_fence_ = VK_NULL_HANDLE;
    barrier_track_reset(m_commandBuffer_);
}

void VulkanCommandBuffer::push_constants(VulkanPipeline &pipeline,
                                         uint32_t size, const void *ptr) {
    // Timed as the anchor for what an inline recorded command costs on this
    // driver: vkCmdPushDescriptorSetKHR, which is what VK_KHR_push_descriptor
    // would swap in for vkUpdateDescriptorSets, is the same kind of call.
    const uint64_t t_prof0 = ds_prof_now();
    vkCmdPushConstants(m_commandBuffer_, pipeline.getPipelineLayout(),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, size, ptr);
    ds_prof_record("push_const", ds_prof_now() - t_prof0, 1);
}

void VulkanCommandBuffer::dispatch(int w, int h, int z) {
    VulkanDebug::insert_label(m_commandBuffer_, debug_label_.c_str());
    barrier_track_work(m_commandBuffer_);
    vkCmdDispatch(m_commandBuffer_, w, h, z);
}

void VulkanCommandBuffer::dispatch_indirect(VkBuffer buffer,
                                            VkDeviceSize offset) {
    VulkanDebug::insert_label(m_commandBuffer_, debug_label_.c_str());
    barrier_track_work(m_commandBuffer_);
    vkCmdDispatchIndirect(m_commandBuffer_, buffer, offset);
}

#ifdef VK_EXT_device_generated_commands
bool VulkanCommandBuffer::can_record_generated_commands() const {
    return !secondary_ && !replayable_ && m_commandBuffer_ != VK_NULL_HANDLE;
}

void VulkanCommandBuffer::execute_generated_commands(DgcBatch &batch,
                                                     uint32_t first_sequence,
                                                     uint32_t sequence_count,
                                                     bool preprocessed) {
    // VUID-vkCmdExecuteGeneratedCommandsEXT-bufferlevel: primary only.
    // VUID-vkCmdExecuteGeneratedCommandsEXT-commandBuffer-11143: a
    // SIMULTANEOUS_USE recording (replayable_) must not record DGC execute.
    if (!can_record_generated_commands()) {
        throw std::runtime_error(
            "vkop: DGC execute requires a non-replayable primary command "
            "buffer");
    }
    VulkanDebug::insert_label(m_commandBuffer_, debug_label_.c_str());
    batch.execute_range(m_commandBuffer_, first_sequence, sequence_count,
                        preprocessed);
    barrier_track_work(m_commandBuffer_);
    // The EXECUTION_SET / PUSH_CONSTANT tokens invalidate the shader and
    // push-constant state of the bind point, so the cached recording state
    // must not claim the previous pipeline or descriptor buffer is bound.
    m_bound_pipeline_ = VK_NULL_HANDLE;
    m_descriptor_buffer_bound_ = VK_NULL_HANDLE;
}
#endif

void VulkanCommandBuffer::exec(const std::shared_ptr<VulkanQueue> &queue) {
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    if (vkBeginCommandBuffer(m_primaryBuffer_, &begin_info) != VK_SUCCESS) {
        throw std::runtime_error("Failed to begin recording command buffer!");
    }
    vkCmdExecuteCommands(m_primaryBuffer_, 1, &m_commandBuffer_);
    if (vkEndCommandBuffer(m_primaryBuffer_) != VK_SUCCESS) {
        throw std::runtime_error("Failed to record primary command buffer!");
    }
    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &m_primaryBuffer_;
    wait();
    std::shared_ptr<VulkanDevice> device = m_cmdpool_->getVulkanDevice();
    auto ret = vkQueueSubmit(queue->getQueue(), 1, &submit_info, nullptr);
    if (ret != VK_SUCCESS) {
        throw std::runtime_error("Failed to submit command buffer!");
    }
}

} // namespace vkop
