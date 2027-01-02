// Copyright 2025 @junka
#include "VulkanLib.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

#include "include/logger.hpp"
#include "vulkan/DescriptorBufferPool.hpp"
#include "vulkan/PipelineCreateProf.hpp"
#include "vulkan/SpirvInfo.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanPipeline.hpp"
#include "vulkan/VulkanShader.hpp"

namespace vkop {
namespace {
// The create duration is measured inside createComputePipeline and consumed by
// the constructor, which records both it and the whole-construction time.
// Atomic so a concurrent second create cannot overwrite the other's delta.
std::atomic<uint64_t> s_last_create_ns_{0};

// Per-VkDevice shared-memory budget registered by VulkanDevice. Keyed by the
// logical device handle so several devices in one process stay independent.
std::mutex g_shared_budget_mutex;
std::map<VkDevice, uint32_t> g_shared_budgets;

// Reads a runtime switch from the environment, falling back to an Android
// system property (adb shell setprop) because an app process cannot be handed
// a new environment variable after it started. An explicit "0" is OFF, like
// every other VKOP_* switch: leaving `VKOP_PIPELINE_SHARE_DEBUG=0` in a script
// must not turn the debug line on.
bool option_enabled(const char *env_name, const char *android_prop) {
    const auto on = [](const char *v) {
        return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
    };
    if (const char *e = std::getenv(env_name)) {
        return on(e);
    }
#ifdef __ANDROID__
    char value[PROP_VALUE_MAX] = {0};
    if (__system_property_get(android_prop, value) > 0) {
        return on(value);
    }
#else
    (void)android_prop;
#endif
    return false;
}

// Registry for shared pipeline cores. Holds weak references: the cores are
// owned by the pipeline instances, so they are destroyed with the last
// instance (before its device) instead of at static destruction.
std::mutex g_core_mutex;
std::map<std::vector<uint8_t>, std::weak_ptr<PipelineCore>> g_cores;

void append_bytes(std::vector<uint8_t> &key, const void *data, size_t size) {
    const auto *bytes = static_cast<const uint8_t *>(data);
    key.insert(key.end(), bytes, bytes + size);
}

template <typename T> void append_value(std::vector<uint8_t> &key, T value) {
    append_bytes(key, &value, sizeof(value));
}

// Builds the identity of everything that ends up baked into the immutable
// objects of a pipeline: device, descriptor bindings, push constants, the
// layout/pipeline creation flags, specialization constants and the SPIR-V
// module itself. SPIR-V is hashed by content, not by pointer, because the same
// shader is uploaded into different buffers.
std::vector<uint8_t>
make_core_key(VkDevice device, const std::vector<VkDescriptorType> &types,
              size_t pushconstant_size, bool update_after_bind,
              uint32_t required_subgroup_size, bool indirect_bindable,
              bool descriptor_buffer, const VkSpecializationInfo *spec,
              uint32_t smem_budget, const uint32_t *spirv, int codesize) {
    std::vector<uint8_t> key;
    append_value(key,
                 static_cast<uint64_t>(reinterpret_cast<uintptr_t>(device)));
    append_value(key, static_cast<uint32_t>(types.size()));
    for (VkDescriptorType type : types) {
        append_value(key, static_cast<uint32_t>(type));
    }
    append_value(key, static_cast<uint64_t>(pushconstant_size));
    append_value(key, static_cast<uint8_t>(update_after_bind ? 1 : 0));
    append_value(key, required_subgroup_size);
    append_value(key, static_cast<uint8_t>(indirect_bindable ? 1 : 0));
    append_value(key, static_cast<uint8_t>(descriptor_buffer ? 1 : 0));
    append_value(key, smem_budget);
    uint64_t spv_hash = 1469598103934665603ull;
    const auto *spv_bytes = reinterpret_cast<const uint8_t *>(spirv);
    const int spv_size = codesize > 0 ? codesize : 0;
    for (int i = 0; i < spv_size; ++i) {
        spv_hash ^= spv_bytes[i];
        spv_hash *= 1099511628211ull;
    }
    append_value(key, spv_hash);
    append_value(key, static_cast<int32_t>(spv_size));
    const uint32_t entry_count = spec != nullptr ? spec->mapEntryCount : 0;
    append_value(key, entry_count);
    if (spec != nullptr) {
        for (uint32_t i = 0; i < entry_count; ++i) {
            append_value(key, spec->pMapEntries[i].constantID);
            append_value(key, spec->pMapEntries[i].offset);
            append_value(key, spec->pMapEntries[i].size);
        }
        append_value(key, static_cast<uint64_t>(spec->dataSize));
        if (spec->dataSize > 0 && spec->pData != nullptr) {
            append_bytes(key, spec->pData, spec->dataSize);
        }
    }
    return key;
}
} // namespace

void VulkanPipeline::set_device_shared_budget(VkDevice device, uint32_t bytes) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_shared_budget_mutex);
    g_shared_budgets[device] = bytes;
}

uint32_t VulkanPipeline::device_shared_budget(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(g_shared_budget_mutex);
    auto it = g_shared_budgets.find(device);
    return it == g_shared_budgets.end() ? 0 : it->second;
}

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
    // Optional VK_EXT_descriptor_buffer backend. This only changes host-side
    // plumbing (no pool/set, no vkUpdateDescriptorSets); the SPIR-V declares
    // the same set/bindings either way. Must run before the layout is built,
    // and before the share key is built (it changes the layout flags).
    enable_descriptor_buffer();
    const bool descriptor_buffer_mode = descriptor_buffer_ != nullptr;

    // Shared-memory budget ABI (vulkan/SpirvInfo.hpp): a module that declares
    // specialization constant 255 (SC_SMEM_BYTES) gets the device's effective
    // workgroup shared-memory budget appended to VkSpecializationInfo. Existing
    // explicit specs (coop strides, FusedElemwise) are merged, not replaced; an
    // explicit constant 255 still wins.
    const SpirvSharedInfo smem_info = analyze_spirv_shared(
        spirv, codesize > 0 ? static_cast<size_t>(codesize) : 0);
    const uint32_t smem_budget = device_shared_budget(device);
    // The tiled GEMM's second shared stage is opt-in. Overlapping the next
    // tile's loads with the FMA nest is correct on desktop drivers, but
    // Adreno 650 reorders that nest's shared loads across the barrier and reads
    // uninitialised staging: the K40 probe in bench_matmul read -2048 with the
    // historical load/barrier/compute/barrier loop and -65504 for every shape
    // that took the overlap loop, with the same arrays, barrier semantics
    // (AcquireRelease | WorkgroupMemory) and stage offsets. A module sizes its
    // stage count from the injected budget, so the switch caps what this
    // process hands over: off (the default) keeps the mobile kernel on its
    // single-stage loop and single-stage footprint, and
    // VKOP_SMEM_STAGE2=1 hands the device budget over unchanged. See
    // docs/shared-memory-budget.md.
    constexpr uint32_t kStage2OffCap = 16384;
    const uint32_t spec_budget =
        option_enabled("VKOP_SMEM_STAGE2", "debug.vkop.smem_stage2")
            ? smem_budget
            : std::min(smem_budget, kStage2OffCap);
    std::vector<VkSpecializationMapEntry> merged_entries;
    std::vector<uint8_t> merged_data;
    VkSpecializationInfo merged_spec{};
    const VkSpecializationInfo *eff_spec = spec_;
    if (smem_info.uses_budget_spec && spec_budget > 0) {
        bool caller_has_budget = false;
        if (spec_ != nullptr) {
            for (uint32_t k = 0; k < spec_->mapEntryCount; ++k) {
                if (spec_->pMapEntries[k].constantID == kSharedBudgetSpecId) {
                    caller_has_budget = true;
                    break;
                }
            }
        }
        if (!caller_has_budget) {
            const uint32_t base_entries =
                spec_ != nullptr ? spec_->mapEntryCount : 0;
            const size_t base_size = spec_ != nullptr ? spec_->dataSize : 0;
            // Keep the appended uint32 aligned inside the data blob.
            const size_t budget_off =
                (base_size + 3u) & ~static_cast<size_t>(3u);
            merged_entries.resize(base_entries + 1);
            if (base_entries > 0) {
                std::memcpy(merged_entries.data(), spec_->pMapEntries,
                            base_entries * sizeof(VkSpecializationMapEntry));
            }
            VkSpecializationMapEntry budget_entry{};
            budget_entry.constantID = kSharedBudgetSpecId;
            budget_entry.offset = budget_off;
            budget_entry.size = sizeof(uint32_t);
            merged_entries[base_entries] = budget_entry;
            merged_data.assign(budget_off + sizeof(uint32_t), 0);
            if (base_size > 0 && spec_->pData != nullptr) {
                std::memcpy(merged_data.data(), spec_->pData, base_size);
            }
            const uint32_t v = spec_budget;
            std::memcpy(merged_data.data() + budget_off, &v, sizeof(v));
            merged_spec.mapEntryCount = base_entries + 1;
            merged_spec.pMapEntries = merged_entries.data();
            merged_spec.dataSize = merged_data.size();
            merged_spec.pData = merged_data.data();
            eff_spec = &merged_spec;
        }
    }

    // Refuse a module whose workgroup shared memory exceeds the device limit.
    // A driver that compiles lazily (Adreno) accepts the pipeline anyway and
    // only faults on the first dispatch, which surfaces as
    // VK_ERROR_DEVICE_LOST and loses the whole device; measured on Adreno 650
    // (limit 32768 B) with buffer_matmul_w8_wide_fp16, which declared 37184 B
    // of which 16 KB was all the entry could reach (fixed at the source, see
    // UNUSED_SMEM in shaders/buffer/matmul.comp; the general
    // buffer_matmul_fp16 module is 27984 B after the split-K scratch merge and
    // the W8_WIDE build is 16480 B).
    // Every first-use build in the selector catches this and treats the route
    // as unavailable, falling back to a kernel that fits. Modules that size
    // their arrays from kSharedBudgetSpecId are skipped: their default-value
    // size says nothing about what they actually allocate.
    //
    // There is deliberately no override: the check is the only thing standing
    // between an over-declaring module and a lost device, and a process-wide
    // switch would silently disarm it for the modules that are NOT under
    // investigation. To exercise such a module, build a variant whose declared
    // size fits (UNUSED_SMEM / the spec-constant budget above) instead.
    //
    // The ceiling is the EFFECTIVE budget, not the reported limit: that is
    // what VKOP_SHARED_MEMORY_BYTES sets out to emulate (a smaller device than
    // the driver reports), and the probe can only raise the budget, never
    // lower it below the reported value.
    const uint32_t reported_shared_bytes =
        vdev_ != nullptr ? vdev_->maxComputeSharedMemorySize() : 0;
    const uint32_t hw_shared_bytes =
        reported_shared_bytes > 0 && smem_budget > 0
            ? std::min(reported_shared_bytes, smem_budget)
            : reported_shared_bytes;
    if (hw_shared_bytes > 0 && !smem_info.uses_budget_spec &&
        smem_info.static_bytes > hw_shared_bytes) {
        throw std::runtime_error(
            "shader declares " + std::to_string(smem_info.static_bytes) +
            " bytes of workgroup shared memory, device limit is " +
            std::to_string(hw_shared_bytes) + " (spv_bytes=" +
            std::to_string(codesize) + ")");
    }

    // Pipeline sharing. A driver charges device memory per compute pipeline
    // even for byte-identical SPIR-V (Adreno 650 measured ~33MB each), so a
    // graph with hundreds of instances of the same shader runs out of device
    // memory. Instances with identical parameters share one immutable
    // PipelineCore; only the descriptor pool stays per instance.
    // On Android an app cannot be given environment variables, so the same
    // switches are also read from system properties (adb shell setprop).
    const bool allow_share =
        !option_enabled("VKOP_NO_PIPELINE_SHARE",
                        "debug.vkop.no_pipeline_share");
    const bool share_debug = option_enabled("VKOP_PIPELINE_SHARE_DEBUG",
                                            "debug.vkop.pipeline_share");
    std::vector<uint8_t> core_key;
    std::shared_ptr<PipelineCore> core;
    if (allow_share) {
        core_key = make_core_key(device, m_types_, pushconstant_size,
                                 update_after_bind, required_subgroup_size,
                                 indirect_bindable, descriptor_buffer_mode,
                                 eff_spec, spec_budget, spirv, codesize);
        std::lock_guard<std::mutex> lock(g_core_mutex);
        auto it = g_cores.find(core_key);
        if (it != g_cores.end()) {
            core = it->second.lock();
            if (!core) {
                g_cores.erase(it);
            }
        }
    }

    if (core) {
        // Borrow the shared objects. Recorded dispatches still get their own
        // descriptor set from the per-instance pool below, so two threads
        // recording concurrently never write into the same descriptors.
        m_descriptorSetLayout_ = core->descriptorSetLayout;
        m_pipelineLayout_ = core->pipelineLayout;
        m_pipeline_ = core->pipeline;
        any_uab_binding_ = core->any_uab_binding;
        owns_shared_objects_ = false;
        shared_core_ = std::move(core);
        bool borrow_ok = true;
        if (descriptor_buffer_) {
            try {
                setupDescriptorBufferRegion();
            } catch (const std::exception &e) {
                // Same recovery the from-scratch path takes inside
                // createDescriptorSetLayout (descriptor-buffer pool exhausted
                // or not mappable): give the region back and build this
                // pipeline on its own as a descriptor-set pipeline. The
                // borrowed layout carries VK_DESCRIPTOR_SET_LAYOUT_CREATE_
                // DESCRIPTOR_BUFFER_BIT_EXT and cannot be used with
                // vkAllocateDescriptorSets, but it belongs to the core and
                // stays there (still shared, still destroyed with it); this
                // instance builds its own layout below instead.
                LOG_WARN("descriptor buffer for a shared pipeline failed: %s; "
                         "building this pipeline without sharing",
                         e.what());
                if (descriptor_buffer_pool_ &&
                    descriptor_buffer_region_size_ != 0) {
                    descriptor_buffer_pool_->free(descriptor_buffer_region_,
                                                  descriptor_buffer_region_size_);
                }
                descriptor_buffer_pool_.reset();
                descriptor_buffer_region_ = 0;
                descriptor_buffer_region_size_ = 0;
                descriptor_buffer_map_ = nullptr;
                descriptor_buffer_stride_ = 0;
                descriptor_buffer_binding_offsets_.clear();
                descriptor_buffer_slot_used_.clear();
                descriptor_buffer_ = nullptr;
                shared_core_.reset();
                // The handles above are the core's; drop them without
                // destroying and take ownership of whatever is built next.
                m_descriptorSetLayout_ = VK_NULL_HANDLE;
                m_pipelineLayout_ = VK_NULL_HANDLE;
                m_pipeline_ = VK_NULL_HANDLE;
                any_uab_binding_ = false;
                owns_shared_objects_ = true;
                borrow_ok = false;
            }
        }
        if (borrow_ok) {
            createDescriptorPool(update_after_bind);
            if (share_debug) {
                LOG_INFO("[pipeline-share] reuse %p bindings=%zu spv=%d pc=%zu",
                         static_cast<const void *>(shared_core_->pipeline),
                         m_types_.size(), codesize,
                         static_cast<size_t>(pushconstant_size));
            }
            pipeline_prof_record(0, pipeline_prof_now() - t_ctor0,
                                 static_cast<uint32_t>(codesize),
                                 required_subgroup_size);
            return;
        }
    }

    VulkanShader shader(device, spirv, codesize);
    createDescriptorSetLayout(VK_SHADER_STAGE_COMPUTE_BIT, update_after_bind);
    createPipelineLayout(VK_SHADER_STAGE_COMPUTE_BIT, pushconstant_size);
    createDescriptorPool(update_after_bind);
    createComputePipeline(m_pipelineLayout_, shader.getShaderModule(), cache,
                          codesize, eff_spec, smem_info.static_bytes,
                          smem_budget);
    pipeline_prof_record(
        s_last_create_ns_.exchange(0), pipeline_prof_now() - t_ctor0,
        static_cast<uint32_t>(codesize), required_subgroup_size);
    // could destroy shader here

    // Publish only when creation kept the parameters the key was built from:
    // the descriptor-buffer path can fall back to descriptor sets, in which
    // case the layout flags no longer match the key.
    if (allow_share &&
        descriptor_buffer_mode == (descriptor_buffer_ != nullptr)) {
        auto published = std::make_shared<PipelineCore>();
        published->device = m_device_;
        published->descriptorSetLayout = m_descriptorSetLayout_;
        published->pipelineLayout = m_pipelineLayout_;
        published->pipeline = m_pipeline_;
        published->any_uab_binding = any_uab_binding_;
        {
            std::lock_guard<std::mutex> lock(g_core_mutex);
            g_cores[core_key] = published;
        }
        shared_core_ = std::move(published);
        owns_shared_objects_ = false;
        // Always logged: one line per distinct pipeline in the process, which
        // is the number that matters for device memory on mobile drivers.
        LOG_INFO("[pipeline-share] create %p bindings=%zu spv=%d pc=%zu",
                 static_cast<const void *>(shared_core_->pipeline),
                 m_types_.size(), codesize,
                 static_cast<size_t>(pushconstant_size));
    }
}

void VulkanPipeline::createComputePipeline(
    VkPipelineLayout pipelineLayout, VkShaderModule shaderModule,
    VkPipelineCache cache, int spv_size, const VkSpecializationInfo *spec,
    uint32_t static_shared_bytes, uint32_t smem_budget) {
    VkPipelineShaderStageCreateInfo shader_stage_create_info = {};
    shader_stage_create_info.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stage_create_info.pNext = nullptr;
    shader_stage_create_info.flags = 0;
    shader_stage_create_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    shader_stage_create_info.module = shaderModule;
    shader_stage_create_info.pName = "main";
    shader_stage_create_info.pSpecializationInfo = spec;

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
            " req_subgroup=" + std::to_string(required_subgroup_size_) +
            " static_shared=" + std::to_string(static_shared_bytes) +
            " smem_budget=" + std::to_string(smem_budget));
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
