// Copyright 2025 @junka
#ifndef SRC_VULKANLIB_HPP_
#define SRC_VULKANLIB_HPP_

#include <vulkan/vulkan.hpp>

namespace vkop {

#define VK_FUNCTION_LIST                                                       \
    PFN(vkEnumerateInstanceVersion)                                            \
    PFN(vkEnumerateInstanceLayerProperties)                                    \
    PFN(vkCreateInstance)                                                      \
    PFN(vkEnumerateInstanceExtensionProperties)                                \
    PFN(vkGetInstanceProcAddr)                                                 \
    PFN(vkMapMemory)                                                           \
    PFN(vkUnmapMemory)                                                         \
    PFN(vkGetBufferMemoryRequirements)                                         \
    PFN(vkGetPhysicalDeviceMemoryProperties)                                   \
    PFN(vkAllocateMemory)                                                      \
    PFN(vkAllocateCommandBuffers)                                              \
    PFN(vkBindBufferMemory)                                                    \
    PFN(vkCmdBindPipeline)                                                     \
    PFN(vkCmdDispatch)                                                         \
    PFN(vkCmdDispatchIndirect)                                                 \
    PFN(vkCmdWriteTimestamp)                                                   \
    PFN(vkCmdBindDescriptorSets)                                               \
    PFN(vkCmdResetQueryPool)                                                   \
    PFN(vkBeginCommandBuffer)                                                  \
    PFN(vkEndCommandBuffer)                                                    \
    PFN(vkQueueSubmit)                                                         \
    PFN(vkCreateBuffer)                                                        \
    PFN(vkCreateBufferView)                                                    \
    PFN(vkDestroyBufferView)                                                   \
    PFN(vkCreateQueryPool)                                                     \
    PFN(vkCreateDescriptorPool)                                                \
    PFN(vkAllocateDescriptorSets)                                              \
    PFN(vkUpdateDescriptorSets)                                                \
    PFN(vkCreateCommandPool)                                                   \
    PFN(vkResetCommandPool)                                                    \
    PFN(vkCreateComputePipelines)                                              \
    PFN(vkCreateDevice)                                                        \
    PFN(vkGetDeviceQueue)                                                      \
    PFN(vkCreateDescriptorSetLayout)                                           \
    PFN(vkCreatePipelineLayout)                                                \
    PFN(vkDestroyBuffer)                                                       \
    PFN(vkDestroyQueryPool)                                                    \
    PFN(vkDestroyDescriptorPool)                                               \
    PFN(vkDestroyPipeline)                                                     \
    PFN(vkDestroyPipelineLayout)                                               \
    PFN(vkDestroyDescriptorSetLayout)                                          \
    PFN(vkDestroyDevice)                                                       \
    PFN(vkDestroyInstance)                                                     \
    PFN(vkGetQueryPoolResults)                                                 \
    PFN(vkCreateShaderModule)                                                  \
    PFN(vkDestroyShaderModule)                                                 \
    PFN(vkDestroyCommandPool)                                                  \
    PFN(vkFreeMemory)                                                          \
    PFN(vkGetPhysicalDeviceQueueFamilyProperties)                              \
    PFN(vkGetPhysicalDeviceProperties)                                         \
    PFN(vkGetPhysicalDeviceProperties2)                                        \
    PFN(vkGetPhysicalDeviceMemoryProperties2)                                  \
    PFN(vkEnumeratePhysicalDevices)                                            \
    PFN(vkEnumerateDeviceExtensionProperties)                                  \
    PFN(vkResetCommandBuffer)                                                  \
    PFN(vkFreeCommandBuffers)                                                  \
    PFN(vkGetPhysicalDeviceFeatures)                                           \
    PFN(vkGetPhysicalDeviceFeatures2)                                          \
    PFN(vkGetPhysicalDeviceFormatProperties)                                   \
    PFN(vkBindBufferMemory2)                                                   \
    PFN(vkCreateImage)                                                         \
    PFN(vkGetImageMemoryRequirements)                                          \
    PFN(vkDestroyImage)                                                        \
    PFN(vkBindImageMemory)                                                     \
    PFN(vkCreateImageView)                                                     \
    PFN(vkDestroyImageView)                                                    \
    PFN(vkCreateSampler)                                                       \
    PFN(vkDestroySampler)                                                      \
    PFN(vkCmdPipelineBarrier)                                                  \
    PFN(vkGetImageSubresourceLayout)                                           \
    PFN(vkCmdCopyBufferToImage)                                                \
    PFN(vkCmdCopyImageToBuffer)                                                \
    PFN(vkCmdCopyBuffer)                                                       \
    PFN(vkCmdCopyImage)                                                        \
    PFN(vkFreeDescriptorSets)                                                  \
    PFN(vkCreateDescriptorUpdateTemplate)                                      \
    PFN(vkResetQueryPool)                                                      \
    PFN(vkGetImageMemoryRequirements2)                                         \
    PFN(vkGetBufferMemoryRequirements2)                                        \
    PFN(vkGetImageSparseMemoryRequirements2)                                   \
    PFN(vkGetDeviceProcAddr)                                                   \
    PFN(vkBindImageMemory2)                                                    \
    PFN(vkInvalidateMappedMemoryRanges)                                        \
    PFN(vkFlushMappedMemoryRanges)                                             \
    PFN(vkDeviceWaitIdle)                                                      \
    PFN(vkCreateSemaphore)                                                     \
    PFN(vkSignalSemaphore)                                                     \
    PFN(vkGetSemaphoreCounterValue)                                            \
    PFN(vkDestroySemaphore)                                                    \
    PFN(vkCmdFillBuffer)                                                       \
    PFN(vkCmdUpdateBuffer)                                                     \
    PFN(vkCmdPushConstants)                                                    \
    PFN(vkWaitSemaphores)                                                      \
    PFN(vkResetFences)                                                         \
    PFN(vkCreateFence)                                                         \
    PFN(vkDestroyFence)                                                        \
    PFN(vkWaitForFences)                                                       \
    PFN(vkCmdExecuteCommands)                                                  \
    PFN(vkGetPhysicalDeviceImageFormatProperties)                              \
    PFN(vkGetPhysicalDeviceSurfaceFormatsKHR)                                  \
    PFN(vkGetPhysicalDeviceSurfaceCapabilitiesKHR)                             \
    PFN(vkGetPhysicalDeviceSurfacePresentModesKHR)                             \
    PFN(vkCreateSwapchainKHR)                                                  \
    PFN(vkDestroySwapchainKHR)                                                 \
    PFN(vkGetSwapchainImagesKHR)                                               \
    PFN(vkDestroySurfaceKHR)                                                   \
    PFN(vkQueuePresentKHR)                                                     \
    PFN(vkCmdEndRenderPass)                                                    \
    PFN(vkCmdBeginRenderPass)                                                  \
    PFN(vkCmdSetScissor)                                                       \
    PFN(vkCreateRenderPass)                                                    \
    PFN(vkDestroyRenderPass)                                                   \
    PFN(vkCreateFramebuffer)                                                   \
    PFN(vkDestroyFramebuffer)                                                  \
    PFN(vkCmdSetViewport)                                                      \
    PFN(vkAcquireNextImageKHR)                                                 \
    PFN(vkCreateGraphicsPipelines)                                             \
    PFN(vkCmdDraw)                                                             \
    PFN(vkCmdBindVertexBuffers)                                                \
    PFN(vkCmdBindIndexBuffer)                                                  \
    PFN(vkCreatePipelineCache)                                                 \
    PFN(vkDestroyPipelineCache)                                                \
    PFN(vkGetPipelineCacheData)                                                \
    PFN(vkGetPhysicalDeviceFormatProperties2)

class VulkanLib {
  public:
    static VulkanLib &getVulkanLib() {
        static VulkanLib instance;
        return instance;
    }

    VulkanLib();
    ~VulkanLib();
    void *get_proc_address(const char *name);
    VulkanLib(const VulkanLib &) = delete;
    VulkanLib &operator=(const VulkanLib &) = delete;

#define PFN(name) PFN_##name name;
    VK_FUNCTION_LIST
#undef PFN
  private:
    void *lib_ = nullptr;
};

// this file should be included in all vulkanXX.cpp files
#define PFN(name) static PFN_##name name = VulkanLib::getVulkanLib().name;
VK_FUNCTION_LIST
#undef PFN

} // namespace vkop

#endif // SRC_VULKANLIB_HPP_
