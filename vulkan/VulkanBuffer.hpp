// Copyright 2025 @junka
#ifndef SRC_VULKANBUFFER_HPP_
#define SRC_VULKANBUFFER_HPP_

#include <variant>
#include <vulkan/vulkan.hpp>

#include "vulkan/VulkanResource.hpp"

namespace vkop {

class VulkanBuffer : public VulkanResource {
  public:
    VulkanBuffer(std::shared_ptr<VulkanDevice> &vdev, VkDeviceSize size,
                 VkBufferUsageFlags usage, VkMemoryPropertyFlags properties,
                 int ext_fd = -1, const void *pnext = nullptr,
                 uint32_t memory_type_mask = ~0u);

    // Host-import ctor (VK_EXT_external_memory_host): bind this buffer to
    // host memory the CALLER owns — `host_ptr` must be aligned to
    // VulkanDevice::host_import_alignment() (minImportedHostPointerAlignment,
    // 4096 on MoltenVK) and `host_size` bytes long. No device allocation
    // happens: vkAllocateMemory imports the host pointer
    // (HOST_ALLOCATION handle type), so a shader reading the SSBO reads the
    // host bytes directly. The CPU keeps writing the same mapping per step
    // (HOST_VISIBLE|HOST_COHERENT type is required by the import memory-type
    // scan), so per-round inputs never traverse a staging submit.
    //
    // The import path bypasses VMA (VMA cannot import foreign memory) and
    // the regular m_buffer_/m_memory_ pair: ext_buffer_/ext_memory_ below
    // exist in BOTH builds for it, and host_imported_ selects which pair
    // every getter and the destructor read. vkFreeMemory releases the
    // VkDeviceMemory wrapper — it never frees the host block itself, which
    // stays with the caller.
    //
    // Throws on: import not enabled, no suitable memory type, or
    // vkAllocateMemory/vkBindBufferMemory failure (e.g. misaligned pointer).
    VulkanBuffer(std::shared_ptr<VulkanDevice> &vdev, VkDeviceSize size,
                 VkBufferUsageFlags usage, void *host_ptr, size_t host_size);

    // Borrowed sub-range ctor: this object OWNS NOTHING — it shares `parent`'s
    // VkBuffer and exposes only the byte window [offset, offset+range). The
    // descriptor it produces is bound at that offset (VkDescriptorBufferInfo
    // offset is transparent to the shader, so a consumer reads element 0 =
    // parent byte `offset` with no shader change). Used for zero-copy Slice/
    // Split views: the output aliases the producer's buffer at a byte offset
    // instead of moving the bytes. The parent is kept alive by shared_ptr.
    // All barriers and the view_aliased/view_writer bookkeeping forward to the
    // parent, so access tracking and the shape-pool write-site hazard logic
    // keep keying on the one real allocation.
    VulkanBuffer(std::shared_ptr<VulkanBuffer> parent, VkDeviceSize offset,
                 VkDeviceSize range);
    ~VulkanBuffer() override;

    VkBuffer getBuffer() const;
    ResourceType getResourceType() const override {
        return ResourceType::VK_BUFFER;
    }

    // True for a borrowed sub-range view (see the ctor above). Not the owner of
    // the VkBuffer; never map/free it.
    bool is_view_range() const { return parent_ != nullptr; }
    // Memory is HOST_VISIBLE|HOST_COHERENT and persistently mappable: the
    // host may write it in place (no staging copy), with no flush needed.
    bool is_host_visible() const {
        return parent_ ? parent_->is_host_visible() : host_visible_;
    }
    // True for a host-imported buffer (host-import ctor): m_buffer_/m_memory_
    // (and the VMA slot) are unused; ext_buffer_/ext_memory_ carry the buffer.
    bool is_host_imported() const { return host_imported_; }
    std::shared_ptr<VulkanBuffer> parent() const { return parent_; }
    // Byte offset of this view's window within its immediate parent (the
    // parent-relative offset). Forwarding the byte movers adds this up the
    // chain, so it must stay parent-relative.
    VkDeviceSize range_offset() const { return range_offset_; }
    // Byte offset within the ROOT allocation. getBuffer() recurses to the root
    // VkBuffer, so the descriptor offset must accumulate the chain too: a view
    // of a view (a contiguous Slice of a Split block) is otherwise bound short
    // by every ancestor's offset. Only the descriptor path needs this — the
    // movers adopt the root buffer but walk offsets incrementally.
    // The VkDeviceMemory this buffer's bytes live in and the byte offset of
    // this buffer (view offsets included) within it. Metal interop maps the
    // memory to its MTLBuffer (core/MetalBridge).
    void memory_range(VkDeviceMemory *mem, VkDeviceSize *offset) const;
    // Export this buffer's memory as a dmabuf fd for the libcuda fallback
    // (core/CudaBridge). Only valid when the device allocated exportable
    // (is_support_external_fd() and VKOP_CUDA_FALLBACK set); throws otherwise.
    // The caller owns the fd (close()s it). For a view it exports the root.
    int getMemoryFd() const;
    VkDeviceSize abs_offset() const {
        return range_offset_ + (parent_ ? parent_->abs_offset() : 0);
    }
    std::variant<VkDescriptorImageInfo *, VkDescriptorBufferInfo *,
                 VkBufferView *>
    getDescriptorInfo() override;

    VkDeviceSize getSize() const { return m_size_; }

    // Per-buffer capability: true only for an OWNING buffer created with
    // VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT (i.e. while the device BDA
    // feature was enabled). Host-imported buffers are deliberately false for
    // now; views forward to the root. Callers that can run on a non-BDA
    // device, or on a host-imported tensor, must keep the descriptor path.
    bool hasDeviceAddress() const {
        return parent_ ? parent_->hasDeviceAddress() : bda_capable_;
    }
    // Raw address of this buffer's window. For a borrowed sub-range view this
    // is root_address + abs_offset(), so it must satisfy the shader's
    // buffer_reference_align; callers that cannot guarantee the alignment
    // keep using the descriptor offset path. Throws when BDA is unsupported.
    VkDeviceAddress getDeviceAddress() const;

    // True once some tensor handed this buffer's bytes to ANOTHER tensor object
    // as a view alias (Tensor::alias_storage_buffer, the Reshape/Squeeze/
    // Unsqueeze fast path). From then on at least two tensor objects address
    // the same bytes. Sticky: an alias cannot be revoked from the producer
    // side. A borrowed sub-range view reports the PARENT's flag, so the
    // write-site hazard check in Runtime::Run sees the shared bytes.
    bool view_aliased() const {
        return parent_ ? parent_->view_aliased() : view_aliased_;
    }
    void mark_view_aliased() {
        if (parent_) {
            parent_->mark_view_aliased();
        } else {
            view_aliased_ = true;
        }
    }

    // Global node index of the last op that WROTE these bytes (-1 = never).
    // With view_aliased it lets Runtime::Run tell the two cases apart at the
    // write site: the same node writing again is the LLM/DiT round loop
    // re-making the same tensor (the view re-aliases the same bytes every
    // round, so a fresh buffer there would be pure churn), while a DIFFERENT
    // node is the shape pool having recycled this tensor object to an unrelated
    // op — that write would clobber what the aliased view still reads, so the
    // recycler takes its own buffer instead.
    //
    // A borrowed sub-range view keeps its OWN marker: it is RE-ALIASED each
    // round, not written, so Runtime's post-execute set_gpu_buffer_view_writer
    // must not stomp the parent's writer (which belongs to the real producer).
    // Reading the view's writer falls back to the parent's when unset, so the
    // aliased-from-producer case is still detected on the first round.
    int32_t view_writer() const {
        if (!parent_)
            return view_writer_;
        return view_writer_ >= 0 ? view_writer_ : parent_->view_writer();
    }
    void set_view_writer(int32_t node_idx) { view_writer_ = node_idx; }

    // ActivationBufferPool only: a buffer it takes back is owned by nothing
    // else, so the alias bookkeeping of its previous life no longer describes
    // any live view and must not follow it to the next owner.
    void reset_view_tracking() {
        view_aliased_ = false;
        view_writer_ = -1;
    }
    // ActivationBufferPool only: handed out during the round in which it was
    // freed, so commands recorded (maybe not yet executed) earlier in that
    // round can still access it. Commands recorded later are ordered after
    // them by the level barrier; a host write or a separate queue submit is
    // not, and must synchronize first (see Tensor::copyToGPUBuffer).
    bool reuse_pending() const {
        return parent_ ? parent_->reuse_pending() : reuse_pending_;
    }
    void set_reuse_pending(bool pending) { reuse_pending_ = pending; }

    void transferBarrier(VkCommandBuffer commandBuffer,
                         VkAccessFlags dstAccessMask,
                         VkDeviceSize size = VK_WHOLE_SIZE,
                         VkDeviceSize offset = 0);
    void transferWriteBarrier(VkCommandBuffer commandBuffer,
                              VkDeviceSize size = VK_WHOLE_SIZE,
                              VkDeviceSize offset = 0);
    void transferReadBarrier(VkCommandBuffer commandBuffer,
                             VkDeviceSize size = VK_WHOLE_SIZE,
                             VkDeviceSize offset = 0);
    void readBarrier(VkCommandBuffer commandBuffer,
                     VkDeviceSize size = VK_WHOLE_SIZE,
                     VkDeviceSize offset = 0);
    void writeBarrier(VkCommandBuffer commandBuffer,
                      VkDeviceSize size = VK_WHOLE_SIZE,
                      VkDeviceSize offset = 0);
    // Proper shader-write -> shader-read barrier. Unlike
    // writeBarrier+readBarrier (which rely on m_access_ tracking that doesn't
    // capture shader writes), this explicitly sets srcAccess=SHADER_WRITE to
    // flush prior compute-shader writes before a subsequent compute-shader
    // read.
    void shaderWriteBarrier(VkCommandBuffer commandBuffer,
                            VkDeviceSize size = VK_WHOLE_SIZE,
                            VkDeviceSize offset = 0);
    // shader-write -> indirect-command-read barrier. Used after a compute
    // shader (dispatch_from_shape.comp) writes a VkDispatchIndirectCommand
    // into an indirect buffer, before vkCmdDispatchIndirect reads it. The
    // dst stage is DRAW_INDIRECT (the pipeline stage that sources indirect
    // command data), dst access INDIRECT_COMMAND_READ. Without this, the
    // indirect dispatch may read stale/unflushed bytes from the pre-pass.
    void indirectReadBarrier(VkCommandBuffer commandBuffer,
                             VkDeviceSize size = VK_WHOLE_SIZE,
                             VkDeviceSize offset = 0);

    void copyBufferToStageBuffer(VkCommandBuffer commandBuffer,
                                 VkBuffer dstbuffer, VkDeviceSize dstoffset,
                                 VkDeviceSize size, VkDeviceSize offset = 0);

    // Fill the whole buffer (or a [offset, offset+size) region) with a 4-byte
    // pattern via vkCmdFillBuffer. Transitions to TRANSFER_WRITE before and
    // back to the prior access afterwards. Requires TRANSFER_DST usage.
    void fillBuffer(VkCommandBuffer commandBuffer, uint32_t value,
                    VkDeviceSize size = VK_WHOLE_SIZE, VkDeviceSize offset = 0);

    void copyStageBufferToBuffer(VkCommandBuffer commandBuffer,
                                 VkBuffer srcbuffer, VkDeviceSize srcoffset,
                                 VkDeviceSize size, VkDeviceSize offset = 0);

    // Copy a host-filled staging range into this DEVICE_LOCAL buffer and leave
    // it visible to BOTH compute shaders and vkCmdDispatchIndirect in one
    // explicit pair of barriers: ALL_COMMANDS -> TRANSFER_WRITE, copy,
    // TRANSFER_WRITE -> COMPUTE_SHADER|DRAW_INDIRECT. Unlike
    // copyStageBufferToBuffer this does not depend on m_access_ tracking (the
    // source is a transfer write, not a tracked shader access), so it is the
    // safe way to feed a device-local round-state / page-table buffer that a
    // recorded segment re-reads every replay.
    void copyStageToDeviceWithBarrier(VkCommandBuffer commandBuffer,
                                      VkBuffer srcbuffer,
                                      VkDeviceSize srcoffset, VkDeviceSize size,
                                      VkDeviceSize offset = 0);

    // Copy up to 65536 bytes of host data directly into this buffer during
    // command recording via vkCmdUpdateBuffer — NO staging buffer, NO staging
    // pool, NO submit+wait. The driver copies the data inline into the command
    // buffer (or defers it), so `data` must remain valid only for the duration
    // of this call (not until submit). Used by CPU-only shape-meta producers
    // (Shape) whose tiny outputs (32-64 bytes) don't justify a synchronous
    // copyToGPU pipeline stall. Transitions to TRANSFER_WRITE then back to the
    // prior access (shader read).
    void updateBuffer(VkCommandBuffer commandBuffer, const void *data,
                      VkDeviceSize size, VkDeviceSize offset = 0);

    // Emit a real vkFlushMappedMemoryRanges for a host-written range. Not
    // needed for GPU visibility on HOST_COHERENT memory, but RenderDoc
    // reconstructs buffer contents only from map/unmap/flush events, so a
    // capture session requires the call to exist for buffers the CPU writes
    // directly through the mapped pointer (e.g. the Matmul split-K control
    // header). No-op semantics on the device; cheap enough to call
    // unconditionally.
    void flushMappedRange(VkDeviceSize offset, VkDeviceSize size);
    // Device -> host counterpart of flushMappedRange, for the same range
    // after a D2H copy's wait and before host reads of the mapping.
    void invalidateMappedRange(VkDeviceSize offset, VkDeviceSize size);

    void *getMappedMemory() {
        if (parent_)
            return parent_->getMappedMemory();
        if (host_imported_) {
            if (!ext_map_) {
                vkMapMemory(m_vdev_->getLogicalDevice(), ext_memory_, 0,
                            m_size_, 0, &ext_map_);
            }
            return ext_map_;
        }
#ifdef USE_VMA
        return VMA::getMappedMemory(&m_vma_buffer_);

#else
        if (data_)
            return data_;
        auto ret = vkMapMemory(m_vdev_->getLogicalDevice(), getMemory(),
                               getOffset(), m_size_, 0, &data_);
        if (ret != VK_SUCCESS) {
            return nullptr;
        }
        return data_;
#endif
    };

#ifdef USE_VMA
    VMA::VmaBuffer *getVmaBuffer() {
        return parent_ ? parent_->getVmaBuffer() : &m_vma_buffer_;
    }
#endif

    void unmapMemory() {
        if (parent_) {
            parent_->unmapMemory();
            return;
        }
        // Imported buffers stay mapped for their lifetime: getMappedMemory()
        // caches ext_map_, so an unmap here would leave it dangling.
        if (host_imported_) {
            return;
        }
        // VMA_ALLOCATION_CREATE_MAPPED_BIT already keeps the memory mapped, so
        // we don't need to unmap it.
#ifndef USE_VMA
        if (data_) {
            vkUnmapMemory(m_vdev_->getLogicalDevice(), getMemory());
            data_ = nullptr;
        }
#endif
    }

  private:
#ifndef USE_VMA
    VkBuffer m_buffer_ = VK_NULL_HANDLE;
#else
    VMA::VmaBuffer m_vma_buffer_;
#endif
    VkDeviceSize m_size_;
    // Cached once per owning buffer. VMA/allocations never move, and a
    // texture-like reallocation replaces the VulkanBuffer object, so no
    // invalidation hook is needed. Views derive from their root instead.
    mutable VkDeviceAddress device_address_ = 0;
    // True when this owning buffer was created with the device-address usage
    // bit. False for host-imported buffers (see the ctor comment).
    bool bda_capable_ = false;
    // Allocated with HOST_VISIBLE|HOST_COHERENT required (staging, UMA
    // weights, host-imported); see is_host_visible().
    bool host_visible_ = false;
    VkAccessFlags m_access_ = 0;
    bool view_aliased_ = false;
    bool reuse_pending_ = false;
    int32_t view_writer_ = -1;
    void *data_ = nullptr;
    // Borrowed sub-range state (null parent_ = this object owns its VkBuffer).
    std::shared_ptr<VulkanBuffer> parent_;
    VkDeviceSize range_offset_ = 0;

    // Host-import state (host-import ctor). Present in BOTH builds because
    // the import path bypasses VMA as well as the raw allocation pair.
    bool host_imported_ = false;
    VkBuffer ext_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory ext_memory_ = VK_NULL_HANDLE;
    void *ext_map_ = nullptr;

    VkDescriptorBufferInfo buffer_info_;

    void transitionBuffer(VkCommandBuffer commandBuffer,
                          VkAccessFlags dstAccessMask,
                          VkPipelineStageFlags src_stage,
                          VkPipelineStageFlags dst_stage,
                          VkDeviceSize size = VK_WHOLE_SIZE,
                          VkDeviceSize offset = 0);
    void createBuffer(VkBufferUsageFlags usage,
                      VkMemoryPropertyFlags requireProperties,
                      const void *pnext = nullptr);
    void createBufferView(VkFormat format, VkDeviceSize offset);
#ifndef USE_VMA
    VkMappedMemoryRange alignedMappedRange(VkDeviceSize offset,
                                           VkDeviceSize size) const;
#endif
};

// dynamic_pointer_cast<VulkanBuffer> without the RTTI walk: VulkanBuffer has
// no subclasses, so the resource-type tag identifies it exactly.
template <typename R>
inline std::shared_ptr<VulkanBuffer>
as_vk_buffer(const std::shared_ptr<R> &r) {
    if (r && r->getResourceType() == ResourceType::VK_BUFFER)
        return std::static_pointer_cast<VulkanBuffer>(r);
    return nullptr;
}
} // namespace vkop
#endif // SRC_VULKANBUFFER_HPP_
