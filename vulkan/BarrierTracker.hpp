// Copyright 2026 @junka
#ifndef VULKAN_BARRIERTRACKER_HPP_
#define VULKAN_BARRIERTRACKER_HPP_

#include <vulkan/vulkan.h>

#include <algorithm>
#include <vector>

namespace vkop {

// Decides when a per-buffer barrier (VulkanBuffer::transitionBuffer, i.e. the
// readBarrier/writeBarrier every op records for each buffer it binds) is
// implied by a GLOBAL memory barrier already in the same command buffer.
//
// Graph mode records each level as
//     pipelineBarrier (global) ; op A barriers, dispatches ; op B barriers,
//     dispatches ; ...
// Op A's barriers come right after the global one: they order the same
// earlier commands with a narrower scope and add nothing. Op B's barriers
// also order everything before them, which now includes op A's dispatches:
// a sync point between two ops of one level. Ops in one level do not depend
// on each other (that is what a level is), so the sync point is only needed
// when the two ops share a buffer. Removing those sync points measured
// 11.3 -> 10.8 ms of GPU time per Qwen3-VL-2B decode round on MoltenVK,
// where each one stops independent dispatches from overlapping.
//
// A barrier on buffer B is skipped only when all of these hold:
//   - the last global barrier recorded on this thread went into this
//     command buffer, and since then only graph ops have recorded work
//     (non-op work, e.g. a runtime copy, ends the window);
//   - the barrier is inside the global barrier's stage/access scope;
//   - either nothing has been recorded since the global barrier, or we are
//     inside an op (barrier_track_op_begin) that has not dispatched yet and
//     no EARLIER op of this level touched B: neither bound it as an
//     input/output nor recorded a barrier on it. Read/read sharing counts
//     as touching, so this is conservative.
// A barrier recorded after the op's own first dispatch is always kept: it
// orders the op's own passes (pass 2 reading what pass 1 wrote).
//
// Buffers shared by several ops outside the graph's tensors (the kq split-K
// scratch in ops/Matmul.hpp) order themselves with shaderWriteBarrier, which
// is not routed through here and is never skipped.
//
// Every place that records a command that touches memory must call
// barrier_track_work(): dispatches, copies, fills, updates, image layout
// transitions, vkCmdExecuteCommands.
struct BarrierTracker {
    // Command buffer of the last global barrier, or null when the window it
    // opened has been closed by non-op work or a reset.
    VkCommandBuffer level_cmd = VK_NULL_HANDLE;
    // True while nothing at all has been recorded since that barrier.
    bool pristine = false;
    VkPipelineStageFlags src_stages = 0;
    VkPipelineStageFlags dst_stages = 0;
    VkAccessFlags dst_access = 0;
    // Root buffers touched by the ops of the current level that have
    // finished recording.
    std::vector<VkBuffer> level_touched;

    // The op currently recording, if any.
    VkCommandBuffer op_cmd = VK_NULL_HANDLE;
    bool op_dispatched = false;
    std::vector<VkBuffer> op_touched;
};

inline BarrierTracker &barrier_tracker() {
    static thread_local BarrierTracker t;
    return t;
}

// A level-sized list stays short; past this many buffers stop skipping
// rather than pay for the linear scan.
constexpr size_t kBarrierTrackMaxTouched = 512;

inline void barrier_track_global(VkCommandBuffer cmd,
                                 VkPipelineStageFlags src_stages,
                                 VkPipelineStageFlags dst_stages,
                                 VkAccessFlags dst_access) {
    auto &t = barrier_tracker();
    t.level_cmd = cmd;
    t.pristine = true;
    t.src_stages = src_stages;
    t.dst_stages = dst_stages;
    t.dst_access = dst_access;
    t.level_touched.clear();
}

inline void barrier_track_work(VkCommandBuffer cmd) {
    auto &t = barrier_tracker();
    if (t.level_cmd != cmd)
        return;
    t.pristine = false;
    if (t.op_cmd == cmd)
        t.op_dispatched = true;
    else
        t.level_cmd = VK_NULL_HANDLE; // work outside any op: stop skipping
}

// Recording begins or resets: nothing in a fresh recording is covered.
inline void barrier_track_reset(VkCommandBuffer cmd) {
    auto &t = barrier_tracker();
    if (t.level_cmd == cmd) {
        t.level_cmd = VK_NULL_HANDLE;
        t.level_touched.clear();
    }
    if (t.op_cmd == cmd)
        t.op_cmd = VK_NULL_HANDLE;
}

inline void barrier_track_op_begin(VkCommandBuffer cmd) {
    auto &t = barrier_tracker();
    t.op_cmd = cmd;
    t.op_dispatched = false;
    t.op_touched.clear();
}

// `bound` is every root buffer the op's tensors live in (inputs and
// outputs); together with the buffers it barriered they become the level's
// touched set for the ops that follow.
inline void barrier_track_op_end(VkCommandBuffer cmd,
                                 const std::vector<VkBuffer> &bound) {
    auto &t = barrier_tracker();
    if (t.op_cmd == cmd && t.level_cmd == cmd) {
        t.level_touched.insert(t.level_touched.end(), t.op_touched.begin(),
                               t.op_touched.end());
        t.level_touched.insert(t.level_touched.end(), bound.begin(),
                               bound.end());
    }
    t.op_cmd = VK_NULL_HANDLE;
    t.op_touched.clear();
}

// Called for every per-buffer barrier on root buffer `buf`. Returns true when
// the barrier is implied and must not be recorded.
inline bool barrier_track_skip(VkCommandBuffer cmd, VkBuffer buf,
                               VkPipelineStageFlags src_stage,
                               VkPipelineStageFlags dst_stage,
                               VkAccessFlags dst_access) {
    auto &t = barrier_tracker();
    const bool in_op = t.op_cmd == cmd && cmd != VK_NULL_HANDLE;
    if (in_op && t.op_touched.size() < kBarrierTrackMaxTouched)
        t.op_touched.push_back(buf);
    if (t.level_cmd != cmd || cmd == VK_NULL_HANDLE)
        return false;
    const bool all_src = (t.src_stages & VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) != 0;
    const bool all_dst = (t.dst_stages & VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) != 0;
    if (!all_src && (src_stage & ~t.src_stages) != 0)
        return false;
    if (!all_dst && (dst_stage & ~t.dst_stages) != 0)
        return false;
    constexpr VkAccessFlags kAll =
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    if ((t.dst_access & kAll) != kAll && (dst_access & ~t.dst_access) != 0)
        return false;
    if (t.pristine)
        return true;
    if (!in_op || t.op_dispatched)
        return false;
    if (t.level_touched.size() >= kBarrierTrackMaxTouched)
        return false;
    return std::find(t.level_touched.begin(), t.level_touched.end(), buf) ==
           t.level_touched.end();
}

} // namespace vkop

#endif // VULKAN_BARRIERTRACKER_HPP_
