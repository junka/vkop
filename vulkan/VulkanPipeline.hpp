// Copyright 2025 @junka
#ifndef SRC_VULKANPIPELINE_HPP_
#define SRC_VULKANPIPELINE_HPP_

#include <vector>

#include "vulkan/VulkanBasePipeline.hpp"

namespace vkop {
class VulkanPipeline : public VulkanBasePipeline {
  public:
    VulkanPipeline(VkDevice device, std::vector<VkDescriptorType> types,
                   size_t pushconstant_size, const uint32_t *spirv,
                   int codesize, bool update_after_bind,
                   uint32_t required_subgroup_size = 0,
                   VkPipelineCache cache = VK_NULL_HANDLE,
                   const VkSpecializationInfo *spec = nullptr,
                   bool indirect_bindable = false);

    size_t push_constant_size() const { return m_pushconstant_size_; }
    bool is_indirect_bindable() const { return m_indirect_bindable_; }

    // Shared-memory budget ABI (see vulkan/SpirvInfo.hpp). VulkanDevice
    // registers the device's effective workgroup shared-memory budget (reported
    // maxComputeSharedMemorySize, raised by the empirical probe when the driver
    // under-reports). Any module declaring specialization constant 255 gets it
    // appended to VkSpecializationInfo automatically at pipeline creation.
    static void set_device_shared_budget(VkDevice device, uint32_t bytes);
    static uint32_t device_shared_budget(VkDevice device);

  private:
    size_t m_pushconstant_size_;
    uint32_t required_subgroup_size_;
    // Specialization constants for this pipeline (borrowed: read only inside
    // the constructor's vkCreateComputePipelines call).
    const VkSpecializationInfo *spec_ = nullptr;
    // VK_EXT_device_generated_commands: create with
    // VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT so the pipeline can be
    // put in a VkIndirectExecutionSetEXT. Off by default; the flag changes
    // nothing for a pipeline nothing adds to a DGC set.
    bool m_indirect_bindable_ = false;

    void createComputePipeline(VkPipelineLayout pipelineLayout,
                               VkShaderModule shaderModule,
                               VkPipelineCache cache, int spv_size = 0,
                               const VkSpecializationInfo *spec = nullptr,
                               uint32_t static_shared_bytes = 0,
                               uint32_t smem_budget = 0);
};
} // namespace vkop

#endif // SRC_VULKANPIPELINE_HPP_
