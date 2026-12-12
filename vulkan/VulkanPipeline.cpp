// Copyright 2025 @junka
#include "VulkanLib.hpp"

#include <atomic>
#include <map>
#include <stdexcept>
#include <vector>

#include "vulkan/PipelineCreateProf.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanPipeline.hpp"
#include "vulkan/VulkanShader.hpp"

namespace vkop {
namespace {
// The create duration is measured inside createComputePipeline and consumed by
// the constructor, which records both it and the whole-construction time.
// Atomic so a concurrent second create cannot overwrite the other's delta.
std::atomic<uint64_t> s_last_create_ns_{0};
} // namespace

VulkanPipeline::VulkanPipeline(VkDevice device,
                               std::vector<VkDescriptorType> types,
                               size_t pushconstant_size, const uint32_t *spirv,
                               int codesize, bool update_after_bind,
                               uint32_t required_subgroup_size,
                               VkPipelineCache cache,
                               const VkSpecializationInfo *spec,
                               bool indirect_bindable)
    : VulkanBasePipeline(device, std::move(types)),
      m_pushconstant_size_(pushconstant_size),
      required_subgroup_size_(required_subgroup_size), spec_(spec),
      m_indirect_bindable_(indirect_bindable) {
    const uint64_t t_ctor0 = pipeline_prof_now();
    VulkanShader shader(device, spirv, codesize);
    // Optional VK_EXT_descriptor_buffer backend. This only changes host-side
    // plumbing (no pool/set, no vkUpdateDescriptorSets); the SPIR-V declares
    // the same set/bindings either way. Must run before the layout is built.
    enable_descriptor_buffer();
    createDescriptorSetLayout(VK_SHADER_STAGE_COMPUTE_BIT, update_after_bind);
    createPipelineLayout(VK_SHADER_STAGE_COMPUTE_BIT, pushconstant_size);
    createDescriptorPool(update_after_bind);

    createComputePipeline(m_pipelineLayout_, shader.getShaderModule(), cache,
                          codesize);
    pipeline_prof_record(
        s_last_create_ns_.exchange(0), pipeline_prof_now() - t_ctor0,
        static_cast<uint32_t>(codesize), required_subgroup_size);
    // could destroy shader here
}

void VulkanPipeline::createComputePipeline(VkPipelineLayout pipelineLayout,
                                           VkShaderModule shaderModule,
                                           VkPipelineCache cache,
                                           int spv_size) {
    VkPipelineShaderStageCreateInfo shader_stage_create_info = {};
    shader_stage_create_info.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stage_create_info.pNext = nullptr;
    shader_stage_create_info.flags = 0;
    shader_stage_create_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    shader_stage_create_info.module = shaderModule;
    shader_stage_create_info.pName = "main";
    shader_stage_create_info.pSpecializationInfo = spec_;

    // Pin the compute shader's subgroup size when requested. Some shaders
    // (e.g. softmax.comp) hard-code numSubgroups = workgroup/subgroupSize and
    // a cross-subgroup reduce that only subgroup 0 drives; if the driver picks
    // a different subgroupSize than assumed, the global max/sum are computed
    // from a subset of partials. Requiring a fixed size makes that assumption
    // hold. Requires the VK_EXT_subgroup_size_control feature (1.3 core).
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT ssc_info = {};
    ssc_info.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
    ssc_info.requiredSubgroupSize = required_subgroup_size_;
    if (required_subgroup_size_ != 0) {
        shader_stage_create_info.pNext = &ssc_info;
        shader_stage_create_info.flags |=
            VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
    }

    VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage = shader_stage_create_info;
    pipeline_info.layout = pipelineLayout;
#ifdef VK_EXT_device_generated_commands
    // Declared at function scope, not inside the `if` below: its address is
    // linked into pipeline_info.pNext and must stay alive across
    // vkCreateComputePipelines.
    VkPipelineCreateFlags2CreateInfoKHR flags2{};
#endif
#ifdef VK_EXT_descriptor_buffer
    if (usesDescriptorBuffer()) {
        // Required for any dispatch that sources descriptors from a buffer
        // bound with vkCmdBindDescriptorBuffersEXT
        // (VUID-vkCmdDispatch-None-08117).
        pipeline_info.flags |= VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    }
#endif
#ifdef VK_EXT_device_generated_commands
    if (m_indirect_bindable_) {
        // INDIRECT_BINDABLE is a VkPipelineCreateFlagBits2, so it can only be
        // expressed through VkPipelineCreateFlags2CreateInfoKHR (maintenance5
        // / Vulkan 1.4). When that struct is chained, its `flags` replace
        // VkComputePipelineCreateInfo::flags, so every bit set above has to be
        // repeated here or the pipeline silently loses its descriptor-buffer
        // flag.
        flags2.sType =
            VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR;
        flags2.flags = VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT;
#ifdef VK_EXT_descriptor_buffer
        if (usesDescriptorBuffer()) {
            flags2.flags |= VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT;
        }
#endif
        flags2.pNext = pipeline_info.pNext;
        pipeline_info.pNext = &flags2;
    }
#endif

    const uint64_t t_create0 = pipeline_prof_now();
    auto ret = vkCreateComputePipelines(m_device_, cache, 1, &pipeline_info,
                                        nullptr, &m_pipeline_);
    s_last_create_ns_.store(pipeline_prof_now() - t_create0);
    if (ret != VK_SUCCESS) {
        throw std::runtime_error(
            "Failed to create compute pipeline!" + std::to_string(ret) +
            " spv_bytes=" + std::to_string(spv_size) +
            " req_subgroup=" + std::to_string(required_subgroup_size_));
    }
}

// void VulkanPipeline::createDescriptorUpdataTemplate() {
//     std::vector<VkDescriptorUpdateTemplateEntry> entries(m_types_.size());
//     for (size_t i = 0; i < m_types_.size(); i++) {
//         entries[i].dstBinding = static_cast<uint32_t>(i);
//         entries[i].dstArrayElement = 0;
//         entries[i].descriptorCount = 1;
//         entries[i].descriptorType = m_types_[i];
//         entries[i].offset = sizeof(VkDescriptorSetLayoutBinding) * i;
//         if (m_objs_[i]->getResourceType() == ResourceType::VK_BUFFER) {
//             entries[i].stride = sizeof(VkDescriptorBufferInfo);
//         } else {
//             entries[i].stride = sizeof(VkDescriptorImageInfo);
//         }
//     }

//     VkDescriptorUpdateTemplateCreateInfo tempcreateinfo = {};
//     tempcreateinfo.sType =
//         VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
//     tempcreateinfo.templateType =
//         VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
//     tempcreateinfo.descriptorSetLayout = m_descriptorSetLayout_;
//     tempcreateinfo.pipelineLayout = m_pipelineLayout_;
//     tempcreateinfo.pipelineBindPoint = VK_PIPELINE_BIND_POINT_COMPUTE;
//     tempcreateinfo.descriptorUpdateEntryCount =
//         static_cast<uint32_t>(m_types_.size());
//     tempcreateinfo.pDescriptorUpdateEntries = entries.data();
//     tempcreateinfo.set = 0;

//     VkDescriptorUpdateTemplate temp;
//     vkCreateDescriptorUpdateTemplate(m_device_, &tempcreateinfo, nullptr,
//                                      &temp);
// }

} // namespace vkop
