// Copyright 2025 - 2026 @junka
#ifndef SRC_VULKANSEMAPHORE_HPP_
#define SRC_VULKANSEMAPHORE_HPP_

#include "vulkan/VulkanLib.hpp"

namespace vkop {

// Export `sem` as an opaque fd (VK_KHR_external_semaphore_fd). The semaphore
// must have been created with VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT.
// Returns the fd (owned by the caller) or -1 on failure.
int export_semaphore_fd(VkDevice dev, VkSemaphore sem);

class VulkanSemaphore {
  public:
    explicit VulkanSemaphore(VkDevice vdev, bool is_support_timeline = false,
                             uint64_t initvalue = 0, bool exportable = false);

    ~VulkanSemaphore();

    VkSemaphore getSemaphore() { return m_sem_; }

    // Export the semaphore as an opaque fd (VK_KHR_external_semaphore_fd).
    // Only valid when created with `exportable = true`. The returned fd is
    // owned by the caller (close it when done); a CUDA import takes ownership
    // of it via cuImportExternalSemaphore. Throws on failure.
    int getFd() const;

    VulkanSemaphore(const VulkanSemaphore &) = delete;
    VulkanSemaphore &operator=(const VulkanSemaphore &) = delete;
    VulkanSemaphore &operator=(VulkanSemaphore &&other) = delete;

  private:
    VkDevice m_dev_;
    VkSemaphore m_sem_ = VK_NULL_HANDLE;
    bool m_exportable_ = false;
};

} // namespace vkop

#endif // SRC_VULKANSEMAPHORE_HPP_
