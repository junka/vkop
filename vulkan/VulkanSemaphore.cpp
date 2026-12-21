#include "vulkan/VulkanSemaphore.hpp"

#include <stdexcept>
#include <string>

namespace vkop {
VulkanSemaphore::VulkanSemaphore(VkDevice vdev, bool is_support_timeline,
                                 uint64_t initvalue, bool exportable)
    : m_dev_(vdev), m_exportable_(exportable) {
    VkSemaphoreTypeCreateInfo timeline_info{};
    timeline_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    if (is_support_timeline) {
        timeline_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    } else {
        timeline_info.semaphoreType = VK_SEMAPHORE_TYPE_BINARY;
    }
    timeline_info.initialValue = initvalue;

    // Exportable semaphores add VkExportSemaphoreCreateInfo to the chain: the
    // bridge's timeline semaphores cross to a libcuda context as external
    // timeline semaphores (cuImportExternalSemaphore / vkGetSemaphoreFdKHR).
    VkExportSemaphoreCreateInfo export_info{};
    export_info.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    export_info.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    if (exportable) {
        timeline_info.pNext = &export_info;
    }

    VkSemaphoreCreateInfo sem_info{};
    sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sem_info.pNext = &timeline_info;
    if (vkCreateSemaphore(m_dev_, &sem_info, nullptr, &m_sem_) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create timeline semaphore");
    }
}

int export_semaphore_fd(VkDevice dev, VkSemaphore sem) {
    auto getfd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
        vkGetDeviceProcAddr(dev, "vkGetSemaphoreFdKHR"));
    if (!getfd)
        return -1;
    VkSemaphoreGetFdInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    info.semaphore = sem;
    info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    int fd = -1;
    VkResult r = getfd(dev, &info, &fd);
    return r == VK_SUCCESS ? fd : -1;
}

int VulkanSemaphore::getFd() const {
    if (!m_exportable_) {
        throw std::runtime_error(
            "vkop: getFd on a semaphore not created exportable");
    }
    int fd = export_semaphore_fd(m_dev_, m_sem_);
    if (fd < 0) {
        throw std::runtime_error(
            "vkop: vkGetSemaphoreFdKHR failed (or VK_KHR_external_semaphore_fd "
            "not enabled)");
    }
    return fd;
}

VulkanSemaphore::~VulkanSemaphore() {
    if (m_sem_) {
        vkDestroySemaphore(m_dev_, m_sem_, nullptr);
    }
}

} // namespace vkop