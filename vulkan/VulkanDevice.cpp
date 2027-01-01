// Copyright 2025 @junka
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/DescriptorBufferPool.hpp"
#include "vulkan/SpirvInfo.hpp"
#include "vulkan/VulkanDebug.hpp"
#include "vulkan/VulkanLib.hpp"
#include "vulkan/VulkanPipeline.hpp"
#include "vulkan/vulkan_cm2_compat.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <dlfcn.h>
#endif

#include "include/logger.hpp"

// Pre-1.4 headers do not define the promoted version macro; the extension
// fallbacks below still need to compare against it.
#ifndef VK_API_VERSION_1_4
#define VK_API_VERSION_1_4 VK_MAKE_API_VERSION(0, 1, 4, 0)
#endif

namespace vkop {
namespace {
// VKOP_SHARED_MEMORY_BYTES: explicit effective shared-memory budget override
// (used to emulate a smaller device on desktop and to cap the budget when a
// driver's real limit is not wanted). 0 means "no override".
uint32_t shared_memory_env_override() {
    const char *e = std::getenv("VKOP_SHARED_MEMORY_BYTES");
    if (e == nullptr || e[0] == '\0') {
        return 0;
    }
    char *end = nullptr;
    unsigned long v = std::strtoul(e, &end, 0);
    if (end == e || v < 1024 || v > 64ul * 1024 * 1024) {
        return 0;
    }
    return static_cast<uint32_t>(v);
}
} // namespace

// Every Vulkan feature struct the device is asked about, in one pNext chain
// for vkGetPhysicalDeviceFeatures2, and then -- for the ones whose `pick`
// returns true -- in the pNext chain handed to vkCreateDevice.
//
// `pick(query, enable)` copies the bits the engine wants from the queried
// struct into a zeroed enable struct of the same type and returns whether any
// bit is set. Copying only reported bits is what keeps vkCreateDevice from
// failing on a driver that lacks one: a capability reaches the device exactly
// when it was supported. Picks run in insertion order, so a pick may read a
// flag an earlier one set (descriptor buffer reads the BDA verdict).
class FeatureChain {
  public:
    template <typename T, typename Pick>
    void add(VkStructureType stype, const char *extension, Pick pick) {
        auto query = std::make_shared<T>();
        auto enable = std::make_shared<T>();
        query->sType = stype;
        enable->sType = stype;
        entries_.push_back(Entry{extension, query, enable, [query, enable, pick] {
                                     return pick(*query, *enable);
                                 }});
    }

    void query(VkPhysicalDevice pd) {
        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.pNext = link(&Entry::query, [](const Entry &) { return true; });
        vkGetPhysicalDeviceFeatures2(pd, &features2);
    }

    // Runs every pick (in order) and returns the head of the enable chain;
    // the extension of every picked entry is appended to `extensions`.
    void *enable(std::vector<const char *> &extensions) {
        for (auto &e : entries_) {
            e.picked = e.pick();
            if (e.picked && e.extension) {
                extensions.push_back(e.extension);
            }
        }
        return link(&Entry::enable, [](const Entry &e) { return e.picked; });
    }

  private:
    struct Entry {
        const char *extension; // nullptr for a core VkPhysicalDeviceVulkanXXFeatures
        // shared_ptr<void> keeps the concrete type's deleter.
        std::shared_ptr<void> query;
        std::shared_ptr<void> enable;
        std::function<bool()> pick;
        bool picked = false;
    };

    template <typename Filter>
    void *link(std::shared_ptr<void> Entry::*which, Filter keep) {
        void *head = nullptr;
        for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
            if (!keep(*it)) {
                continue;
            }
            auto *base = static_cast<VkBaseOutStructure *>(((*it).*which).get());
            base->pNext = static_cast<VkBaseOutStructure *>(head);
            head = base;
        }
        return head;
    }

    std::vector<Entry> entries_;
};

namespace {

// Records a probed bit: `supported` = the driver reported it, `enabled` = it
// goes to vkCreateDevice. They are equal because every pick copies the
// reported bit; `available` is set where the entry is added, since that is
// the spot that knows whether the extension enumerated at all.
void recordCap(DeviceCap &cap, VkBool32 reported) {
    cap.supported = reported != VK_FALSE;
    cap.enabled = cap.supported;
}

template <typename... B> bool any(B... bits) {
    return ((bits != VK_FALSE) || ...);
}

// VKOP_NO_BDA is read once, before the feature chain is built, so the feature
// never reaches vkCreateDevice. That matters beyond the shader path: VMA's
// allocator flag and every buffer's SHADER_DEVICE_ADDRESS usage bit are gated
// on the same support flag, and both are invalid when the device feature is
// off.
bool buffer_device_address_disabled() {
    static const bool disabled = std::getenv("VKOP_NO_BDA") != nullptr;
    return disabled;
}

// VKOP_NO_DESCRIPTOR_BUFFER is read once, before the feature chain is built.
// The descriptor-buffer feature must never reach vkCreateDevice when this is
// set, because every descriptor buffer usage bit downstream is invalid then.
bool descriptor_buffer_disabled() {
    static const bool disabled =
        std::getenv("VKOP_NO_DESCRIPTOR_BUFFER") != nullptr;
    return disabled;
}

// VKOP_DGC opts the device into VK_EXT_device_generated_commands. It is
// opt-in: without it the feature never reaches vkCreateDevice, so a default
// run keeps the exact feature chain it had. A set-but-zero value disables it
// too (same convention as the other VKOP_* switches). Read once.
bool device_generated_commands_requested() {
    static const bool requested = [] {
        const char *env = std::getenv("VKOP_DGC");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return requested;
}

// VKOP_NO_CM2: keep the VK_NV_cooperative_matrix2 features out of
// vkCreateDevice. OpCapability CooperativeMatrixTensorAddressingNV is
// module-wide, so a cm2 pipeline can only be created on a device that enabled
// the feature -- this switch is what lets a cm2 module be A/B'd against the
// same driver without it, and what a user sets if a cm2 route ever misbehaves.
// Read once.
bool cm2_disabled() {
    static const bool disabled = std::getenv("VKOP_NO_CM2") != nullptr;
    return disabled;
}

// VKOP_NO_M1: keep VK_EXT_cooperative_matrix_maintenance1's feature struct out
// of vkCreateDevice, so the fragment-softmax Attention module can be A/B'd
// against a device that does not carry it. Same shape as VKOP_NO_CM2: an
// OpCapability is module-wide, so the switch that removes the feature is also
// the switch that makes the module uncreatable. Read once.
bool m1_disabled() {
    static const bool disabled = std::getenv("VKOP_NO_M1") != nullptr;
    return disabled;
}

// VKOP_NO_COOPVEC: keep the coopvec feature out of vkCreateDevice, so a coopvec
// module can be exercised against a device that reports the extension without
// the kernel being built (the same shape as VKOP_NO_SUBGROUP_ARITH). Read once.
#ifdef VK_NV_cooperative_vector
bool coopvec_disabled() {
    static const bool disabled = std::getenv("VKOP_NO_COOPVEC") != nullptr;
    return disabled;
}

// VKOP_NO_COOPVEC_ICD: disable the ICD-only fallback for the loader bug, so
// the loader path and the fallback can be A/B'd. Read once.
bool coopvec_icd_fallback_disabled() {
    static const bool disabled =
        std::getenv("VKOP_NO_COOPVEC_ICD") != nullptr;
    return disabled;
}

// The ICD library path to dlopen for the coopvec fallback. VK_DRIVER_FILES
// (the Vulkan 1.3.230+ name) then the legacy VK_ICD_FILENAMES; each is a
// colon-separated list of ICD json paths, and each json carries a
// "library_path". This is a deliberately minimal scan for that key -- the
// fallback is a no-root convenience and must not pull in a json dependency.
// Returns empty when nothing usable is set.
std::string icd_library_path_from_env() {
    const char *env = std::getenv("VK_DRIVER_FILES");
    if (env == nullptr || env[0] == '\0') {
        env = std::getenv("VK_ICD_FILENAMES");
    }
    if (env == nullptr || env[0] == '\0') {
        return {};
    }
    // Walk the colon-separated json list; return the first library_path that
    // names an NVIDIA ICD. A json with a relative library_path is resolved
    // against the json's own directory (the loader does the same).
    std::string list(env);
    size_t start = 0;
    while (start <= list.size()) {
        const size_t sep = list.find(':', start);
        const std::string json_path =
            list.substr(start, sep == std::string::npos ? std::string::npos
                                                        : sep - start);
        start = (sep == std::string::npos) ? list.size() + 1 : sep + 1;
        if (json_path.empty()) {
            continue;
        }
        FILE *f = std::fopen(json_path.c_str(), "rb");
        if (f == nullptr) {
            continue;
        }
        std::string text;
        char buf[4096];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
            text.append(buf, n);
        }
        std::fclose(f);
        const size_t key = text.find("\"library_path\"");
        if (key == std::string::npos) {
            continue;
        }
        const size_t q1 = text.find('"', text.find(':', key) + 1);
        if (q1 == std::string::npos) {
            continue;
        }
        const size_t q2 = text.find('"', q1 + 1);
        if (q2 == std::string::npos) {
            continue;
        }
        std::string lib = text.substr(q1 + 1, q2 - q1 - 1);
        // Only the NVIDIA ICD is worth dlopening for a coopvec query.
        if (lib.find("nvidia") == std::string::npos &&
            lib.find("EGL_nvidia") == std::string::npos) {
            continue;
        }
        if (!lib.empty() && lib[0] != '/') {
            const size_t slash = json_path.find_last_of('/');
            if (slash != std::string::npos) {
                lib = json_path.substr(0, slash + 1) + lib;
            }
        }
        return lib;
    }
    return {};
}
#endif

// VkDevice -> VulkanDevice registry. VulkanBasePipeline is constructed with a
// bare VkDevice handle (26 call sites); this lets it reach the device-scoped
// descriptor-buffer entry points without threading the owner through every
// constructor. Multiple devices can coexist in tests.
//
// Deliberately leaked (process lifetime): a VulkanDevice may itself be a
// function-local static destroyed after this registry in another TU, and
// ~VulkanDevice dereferences the map to unregister. Never destroyed => no
// static-destruction-order UB.
std::mutex &device_registry_mutex() {
    static std::mutex *m = new std::mutex();
    return *m;
}

std::unordered_map<VkDevice, VulkanDevice *> &device_registry() {
    static auto *r = new std::unordered_map<VkDevice, VulkanDevice *>();
    return *r;
}

// Prepends `s` (any Vulkan out-struct) to the chain starting at `head`.
template <typename T> void chain(void *&head, T &s) {
    s.pNext = head;
    head = &s;
}

} // namespace

bool DescriptorBufferInfo::valid() const {
#ifdef VK_EXT_descriptor_buffer
    return getLayoutSize != nullptr && getBindingOffset != nullptr &&
           getDescriptor != nullptr && cmdBindBuffers != nullptr &&
           cmdSetOffsets != nullptr && getBufferAddress != nullptr &&
           storageBufferSize > 0 && storageImageSize > 0 &&
           sampledImageSize > 0 && combinedImageSamplerSize > 0;
#else
    return false;
#endif
}

VkDeviceSize DescriptorBufferInfo::sizeFor(VkDescriptorType type) const {
    switch (type) {
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        return storageBufferSize;
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        return uniformBufferSize;
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        return storageImageSize;
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        return sampledImageSize;
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        return combinedImageSamplerSize;
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
        return storageTexelBufferSize;
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        return uniformTexelBufferSize;
    default:
        return 0;
    }
}

VulkanDevice *VulkanDevice::fromLogicalDevice(VkDevice device) {
    std::lock_guard<std::mutex> lock(device_registry_mutex());
    auto it = device_registry().find(device);
    return it == device_registry().end() ? nullptr : it->second;
}

bool VulkanDevice::supports_update_after_bind(VkDescriptorType type) const {
    switch (type) {
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        return m_uab_storage_buffer_;
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        return m_uab_storage_image_;
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        return m_uab_sampled_image_;
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        return m_uab_uniform_buffer_;
    default:
        return false;
    }
}

VulkanDevice::VulkanDevice(VkPhysicalDevice physicalDevice)
    : physicalDevice_(physicalDevice) {
    if (physicalDevice_ == VK_NULL_HANDLE) {
        throw std::runtime_error("Invalid Vulkan physical device handle.");
    }
    checkImageFormatSupport();
    m_is_unified_memory_ = checkDeviceUnifiedMemoryAccess();
    auto props = getProperties();
    if (!createLogicalDevice(props)) {
        LOG_ERROR("Failed to create logical device!");
        return;
    }
    // Effective shared-memory budget starts at the reported physical-device
    // limit (or an explicit override); Runtime may raise it via
    // probeSharedMemoryLimit() once a probe shader module is available.
    shared_memory_budget_ = shared_memory_env_override();
    if (shared_memory_budget_ == 0) {
        shared_memory_budget_ =
            max_compute_shared_memory_ ? max_compute_shared_memory_ : 4096;
    }
    VulkanPipeline::set_device_shared_budget(getLogicalDevice(),
                                             shared_memory_budget_);
    // Everything the table-driven selector keys on is final now: the coopmat
    // feature bool comes from createLogicalDevice()'s feature chain, and the
    // property list / UMA probe are already cached. One query per device.
    device_traits_ = core::device_traits_from(*this);
    const core::DeviceProfile &profile =
        core::device_profile_for(device_traits_);
    device_profile_ = &profile;
    // NDEBUG compiles LOG_INFO away, which leaves `profile` unused.
    (void)profile;
    LOG_INFO("MatMul profile: %s (byte_min_m=%d fp16_min_m=%d wide_n=%d "
             "ks_target=%d)",
             profile.name.c_str(), profile.byte_min_m, profile.fp16_min_m,
             profile.wide_n, profile.ks_target_blocks);
    // After device_traits_: the dump wants the resolved facts next to the
    // enabled feature bits. No-op unless VKOP_DEVCAPS=1.
    dumpShaderCapabilities();
    // Resolve the entry point and prove the whole host-side path works before
    // anything (VMA especially) keys on the capability. A driver that reports
    // the feature but cannot allocate an addressable buffer is downgraded
    // here, so no caller ever needs its own deny list.
    initBufferDeviceAddress();
    LOG_INFO("buffer device address %s supported",
             (is_support_buffer_device_address() ? "is" : "not"));
    // After BDA: a descriptor buffer is bound by VkDeviceAddress, so the
    // extension is only usable once the address path proved itself.
    initDescriptorBuffer();
    LOG_INFO("descriptor buffer %s supported",
             (is_support_descriptor_buffer() ? "is" : "not"));
    // After BDA and maintenance5: DGC addresses both the indirect and
    // preprocess buffers as VkDeviceAddress and builds its layout/pipeline
    // flags with the maintenance5 flags2 structs. No-op unless VKOP_DGC made
    // the feature reach vkCreateDevice.
    initDeviceGeneratedCommands();
    LOG_INFO("device generated commands %s supported",
             (is_support_device_generated_commands() ? "is" : "not"));
#ifdef USE_VMA
    // Conditional on purpose: VMA's BDA allocator flag makes every allocation
    // carry VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, which is invalid when the
    // device feature was not enabled.
    m_vma_ = std::make_unique<VMA>(physicalDevice_, logicalDevice_,
                                   is_support_buffer_device_address(),
                                   m_support_memory_budget_);
#endif
}

VulkanDevice::~VulkanDevice() {
    computeQueues_.clear();
    graphicsQueues_.clear();
    transferQueues_.clear();
    // Destroy the transfer one-shot objects while the device is still alive.
    // Nothing is in flight here: the user's destructor order guarantees every
    // command buffer that used this device is gone.
    if (transfer_timeline_ != VK_NULL_HANDLE) {
        vkDestroySemaphore(logicalDevice_, transfer_timeline_, nullptr);
        transfer_timeline_ = VK_NULL_HANDLE;
    }
    if (transfer_cmd_pool_ != VK_NULL_HANDLE) {
        vkDestroyCommandPool(logicalDevice_, transfer_cmd_pool_, nullptr);
        transfer_cmd_pool_ = VK_NULL_HANDLE;
        transfer_cmd_ = VK_NULL_HANDLE;
    }
    // Destroy the shared descriptor buffer while the device is still alive.
    // Pipelines normally hold the last reference; they are gone by now, so
    // this reset is what actually releases the VkBuffer.
    descriptor_buffer_pool_.reset();
#ifdef USE_VMA
    m_vma_.reset();
#endif
    if (logicalDevice_ != VK_NULL_HANDLE) {
        {
            std::lock_guard<std::mutex> lock(device_registry_mutex());
            device_registry().erase(logicalDevice_);
        }
        vkDestroyDevice(logicalDevice_, nullptr);
        logicalDevice_ = VK_NULL_HANDLE;
    }
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

VkPhysicalDeviceProperties VulkanDevice::getProperties() {
    // The driver walks the chain by sType, so order is irrelevant; a struct
    // the driver does not know is left zeroed, which reads as "absent".
    void *head = nullptr;

    VkPhysicalDeviceSubgroupProperties subgroup_properties = {};
    subgroup_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    chain(head, subgroup_properties);

    // driverID is what separates MoltenVK's MSL backend from a native driver
    // on the same vendor ID.
    VkPhysicalDeviceDriverProperties driver_properties = {};
    driver_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    chain(head, driver_properties);

#ifdef VK_KHR_cooperative_matrix
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR coopmat_properties = {};
    coopmat_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    chain(head, coopmat_properties);
#endif
#ifdef VK_NV_cooperative_matrix
    // Legacy NV property struct: the property table and supported stages for
    // VK_NV_cooperative_matrix. Drivers that only expose the NV extension
    // (NVIDIA L20 on 535.x) leave the KHR struct zeroed; this is the source of
    // truth used to build the GL_NV_cooperative_matrix kernels there.
    VkPhysicalDeviceCooperativeMatrixPropertiesNV nv_coopmat_properties = {};
    nv_coopmat_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_NV;
    chain(head, nv_coopmat_properties);
#endif
#ifdef VK_NV_cooperative_vector
    // coopvec is a separate extension from coopmat; the property struct carries
    // the supported stages and the max vector width the vector MMA accepts.
    VkPhysicalDeviceCooperativeVectorPropertiesNV coopvec_properties = {};
    coopvec_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_PROPERTIES_NV;
    chain(head, coopvec_properties);
#endif
#ifdef VK_NV_cuda_kernel_launch
    VkPhysicalDeviceCudaKernelLaunchPropertiesNV cuda_properties = {};
    cuda_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_PROPERTIES_NV;
    chain(head, cuda_properties);
#endif
#ifdef VK_EXT_host_image_copy
    VkPhysicalDeviceHostImageCopyPropertiesEXT host_copy_properties = {};
    host_copy_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES_EXT;
    chain(head, host_copy_properties);
#endif
    // VK_NV_cooperative_matrix2. A PROPERTIES struct, so it belongs in this
    // chain -- not in the feature chain that vkGetPhysicalDeviceFeatures2 walks
    // (a properties struct put there stays zeroed and reads as "0 max
    // workgroup", which is indistinguishable from "extension absent").
    VkPhysicalDeviceCooperativeMatrix2PropertiesNV cm2_properties = {};
    cm2_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV;
    chain(head, cm2_properties);
#ifdef VK_EXT_subgroup_size_control
    // Queried so the pipeline can request a fixed requiredSubgroupSize; the
    // Intel ANV driver is free to pick any subgroupSize in [min,max] when it
    // is not pinned, which breaks shaders that hard-assume a specific
    // numSubgroups (e.g. softmax.comp).
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT ssc_properties = {};
    ssc_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
    chain(head, ssc_properties);
#endif
#ifdef VK_EXT_descriptor_buffer
    // Descriptor sizes and the set-offset alignment the descriptor-buffer
    // backend must honour.
    VkPhysicalDeviceDescriptorBufferPropertiesEXT db_properties = {};
    db_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT;
    chain(head, db_properties);
#endif
#ifdef VK_EXT_device_generated_commands
    // The DGC limits and the stage mask its layouts may name. Queried even
    // when VKOP_DGC is off so [devcaps] can report "driver supports, engine
    // did not ask"; initDeviceGeneratedCommands copies them into m_dgc_info_
    // only for a usable device.
    VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT dgc_properties = {};
    dgc_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT;
    chain(head, dgc_properties);
#endif
#ifdef VK_KHR_shader_integer_dot_product
    // Whether dot() on a packed 4x8 vector is a hardware instruction is a
    // PROPERTY, not a feature: the feature bit only grants permission to put
    // `OpCapability DotProduct` in a module. The sType is the same number in
    // its 1.3-core and KHR spellings, so one struct answers either way.
    VkPhysicalDeviceShaderIntegerDotProductProperties dot_properties = {};
    dot_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
    chain(head, dot_properties);
#endif
#ifdef VK_EXT_external_memory_host
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_import_properties = {};
    host_import_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    chain(head, host_import_properties);
#endif
#ifdef VK_NV_shader_sm_builtins
    // shaderSMCount is the GPU's SM count. The driver answers this property
    // struct in vkGetPhysicalDeviceProperties2 even when the extension is
    // not enabled on the device (verified on b3 and L20); the loader leaves
    // it zeroed on drivers that do not know the sType, which reads as 0.
    VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sm_builtins_properties = {};
    sm_builtins_properties.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV;
    chain(head, sm_builtins_properties);
#endif

    VkPhysicalDeviceProperties2 properties2 = {};
    properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties2.pNext = head;
    vkGetPhysicalDeviceProperties2(physicalDevice_, &properties2);
    const VkPhysicalDeviceLimits &limits = properties2.properties.limits;

#ifdef VK_EXT_host_image_copy
    // Layout arrays take a second pass: counts first, then the arrays.
    if (host_copy_properties.copySrcLayoutCount > 0 ||
        host_copy_properties.copyDstLayoutCount > 0) {
        copySrcLayout_.resize(host_copy_properties.copySrcLayoutCount);
        copyDstLayout_.resize(host_copy_properties.copyDstLayoutCount);
        host_copy_properties.pCopySrcLayouts = copySrcLayout_.data();
        host_copy_properties.pCopyDstLayouts = copyDstLayout_.data();
        vkGetPhysicalDeviceProperties2(physicalDevice_, &properties2);
    }
    LOG_INFO("HostImageCopy identicalMemoryTypeRequirements %s",
             host_copy_properties.identicalMemoryTypeRequirements ? "True"
                                                                  : "False");
    for (auto l : copySrcLayout_) {
        (void)l;
        LOG_INFO("HostImageCopy support src layout %d", l);
    }
    for (auto l : copyDstLayout_) {
        (void)l;
        LOG_INFO("HostImageCopy support dst layout %d", l);
    }
#endif
#ifdef VK_KHR_shader_integer_dot_product
    m_dot_product_props_ = dot_properties;
    m_dot_product_packed_signed_ =
        dot_properties.integerDotProduct4x8BitPackedSignedAccelerated !=
        VK_FALSE;
#endif
#ifdef VK_EXT_descriptor_buffer
    m_descriptor_buffer_props_ = db_properties;
#endif
#ifdef VK_EXT_device_generated_commands
    m_dgc_info_.maxPipelineCount = dgc_properties.maxIndirectPipelineCount;
    m_dgc_info_.maxShaderObjectCount =
        dgc_properties.maxIndirectShaderObjectCount;
    m_dgc_info_.maxSequenceCount = dgc_properties.maxIndirectSequenceCount;
    m_dgc_info_.maxTokenCount = dgc_properties.maxIndirectCommandsTokenCount;
    m_dgc_info_.maxTokenOffset =
        dgc_properties.maxIndirectCommandsTokenOffset;
    m_dgc_info_.maxIndirectStride =
        dgc_properties.maxIndirectCommandsIndirectStride;
    m_dgc_info_.supportedStages =
        dgc_properties.supportedIndirectCommandsShaderStages;
    m_dgc_info_.supportedPipelineBindingStages =
        dgc_properties.supportedIndirectCommandsShaderStagesPipelineBinding;
    m_dgc_info_.supportedShaderBindingStages =
        dgc_properties.supportedIndirectCommandsShaderStagesShaderBinding;
    m_dgc_info_.supportedInputModes =
        static_cast<uint32_t>(dgc_properties.supportedIndirectCommandsInputModes);
    m_dgc_info_.transformFeedback =
        dgc_properties.deviceGeneratedCommandsTransformFeedback != VK_FALSE;
    m_dgc_info_.multiDrawIndirectCount =
        dgc_properties.deviceGeneratedCommandsMultiDrawIndirectCount !=
        VK_FALSE;
#endif
#ifdef VK_EXT_external_memory_host
    // Only meaningful when the extension enumerates; createLogicalDevice()
    // decides that. minImportedHostPointerAlignment is 4096 on MoltenVK.
    if (host_import_properties.minImportedHostPointerAlignment > 0) {
        m_host_import_alignment_ = static_cast<uint32_t>(
            host_import_properties.minImportedHostPointerAlignment);
    }
#endif

    timestampPeriod_ = limits.timestampPeriod;
    maxImageArrayLayers_ = limits.maxImageArrayLayers;
    maxImageDimension2D_ = limits.maxImageDimension2D;
    max_compute_shared_memory_ = limits.maxComputeSharedMemorySize;
    min_sb_offset_align_ =
        std::max<VkDeviceSize>(1, limits.minStorageBufferOffsetAlignment);
    non_coherent_atom_size_ =
        std::max<VkDeviceSize>(1, limits.nonCoherentAtomSize);
    deviceName_ = properties2.properties.deviceName;
    m_physical_device_id_ = properties2.properties.deviceID;
#ifdef VK_NV_shader_sm_builtins
    m_shader_sm_count_ = sm_builtins_properties.shaderSMCount;
    LOG_INFO("Shader SM count %u (warps/SM %u)", m_shader_sm_count_,
             sm_builtins_properties.shaderWarpsPerSM);
#endif
    LOG_INFO("GPU %s", deviceName_.c_str());
    LOG_INFO("Driver ID %d (vendor 0x%x)", driver_properties.driverID,
             properties2.properties.vendorID);
    LOG_INFO("Max image array layers %d", maxImageArrayLayers_);
    LOG_INFO("Max image dimension 2D %d", maxImageDimension2D_);
    LOG_INFO("Max compute shared memory %u", max_compute_shared_memory_);
    LOG_INFO("Min TexelBuffer Alignment %llu",
             limits.minTexelBufferOffsetAlignment);
#ifdef VK_EXT_subgroup_size_control
    minSubgroupSize_ = ssc_properties.minSubgroupSize;
    maxSubgroupSize_ = ssc_properties.maxSubgroupSize;
    LOG_INFO("Subgroup size control min %u max %u", minSubgroupSize_,
             maxSubgroupSize_);
#endif
    // Feeds the *_sg shader variant decision (Runtime::LoadModel and
    // Operator::resolve_primary_spv).
    m_support_subgroup_arithmetic_ = (subgroup_properties.supportedOperations &
                                      VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    // VKOP_NO_SUBGROUP_ARITH=1 forces the base (shared-tree) modules, so the
    // fallback a device without the feature runs can be tested on one that
    // has it.
    if (const char *e = std::getenv("VKOP_NO_SUBGROUP_ARITH");
        e != nullptr && e[0] == '1') {
        m_support_subgroup_arithmetic_ = false;
    }
    if (m_support_subgroup_arithmetic_) {
        LOG_INFO("Device support subgroup arithmetic, subgroup size %d",
                 subgroup_properties.subgroupSize);
    }
#ifdef VK_KHR_cooperative_matrix
    m_coopmat_supported_stages_ =
        coopmat_properties.cooperativeMatrixSupportedStages;
    LOG_INFO("Cooperative matrix supported stages 0x%x",
             m_coopmat_supported_stages_);
    queryCooperativeMatrixProperties();
#endif
#ifdef VK_NV_cooperative_matrix
    m_nv_coopmat_supported_stages_ =
        nv_coopmat_properties.cooperativeMatrixSupportedStages;
    LOG_INFO("NV cooperative matrix supported stages 0x%x",
             m_nv_coopmat_supported_stages_);
    queryNvCooperativeMatrixProperties();
#endif
#ifdef VK_NV_cooperative_vector
    m_coopvec_supported_stages_ =
        coopvec_properties.cooperativeVectorSupportedStages;
    m_coopvec_max_components_ =
        coopvec_properties.maxCooperativeVectorComponents;
    LOG_INFO("Cooperative vector supported stages 0x%x max components %u",
             m_coopvec_supported_stages_, m_coopvec_max_components_);
    queryCooperativeVectorProperties();
#endif
    // Zero when the extension is absent (the loader leaves an unknown struct
    // untouched), which is exactly the "no workgroup-scope tile is legal"
    // value, so no separate presence test is needed here.
    m_cm2_workgroup_scope_max_wg_ =
        cm2_properties.cooperativeMatrixWorkgroupScopeMaxWorkgroupSize;
    m_cm2_workgroup_scope_reserved_smem_ =
        cm2_properties.cooperativeMatrixWorkgroupScopeReservedSharedMemory;
    m_cm2_flexible_max_dim_ =
        cm2_properties.cooperativeMatrixFlexibleDimensionsMaxDimension;
    LOG_INFO("cm2 workgroup-scope max workgroup %u, reserved shared %u B",
             m_cm2_workgroup_scope_max_wg_,
             m_cm2_workgroup_scope_reserved_smem_);
    queryCm2FlexibleProperties();
#ifdef VK_NV_cuda_kernel_launch
    LOG_INFO("CUDA kernel launch compute capability %u.%u",
             cuda_properties.computeCapabilityMajor,
             cuda_properties.computeCapabilityMinor);
#endif
    return properties2.properties;
}

#ifdef VK_KHR_cooperative_matrix
void VulkanDevice::queryCooperativeMatrixProperties() {
    // Enumerate every (M, N, K, type, scope) combination the device supports.
    // RenderDoc's capture layer (up to and including 1.47) never installs a
    // device entry point for this query: the loader trampoline tail-jumps
    // into an empty dispatch-table slot and the process SIGSEGVs. The list
    // only feeds the coopmat tile-shape selectors (supports_coopmat_*_tile),
    // so skipping it under capture degrades routing exactly like a
    // non-coopmat device. Define VKOP_DISABLE_COOPMAT_RDOC_GUARD to compile
    // the guard out, or set VKOP_RDOC_COOPMAT_ENUM=1 to force the enumeration
    // at runtime.
#ifndef VKOP_DISABLE_COOPMAT_RDOC_GUARD
    static const bool skipped =
        std::getenv("ENABLE_VULKAN_RENDERDOC_CAPTURE") != nullptr &&
        std::getenv("VKOP_RDOC_COOPMAT_ENUM") == nullptr;
#else
    static constexpr bool skipped = false;
#endif
    if (skipped) {
        LOG_WARN("RenderDoc capture layer active: skipping "
                 "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR "
                 "(layer <= 1.47 lacks its device entry point); coopmat "
                 "tile probing disabled");
        return;
    }
    if (m_coopmat_supported_stages_ == 0) {
        return;
    }
    auto fn = reinterpret_cast<
        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(
            VulkanInstance::getVulkanInstance().getInstance(),
            "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    if (!fn) {
        return;
    }
    uint32_t count = 0;
    fn(physicalDevice_, &count, nullptr);
    VkCooperativeMatrixPropertiesKHR blank = {};
    blank.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    coopmatProps_.assign(count, blank);
    if (count > 0) {
        fn(physicalDevice_, &count, coopmatProps_.data());
    }
    for (uint32_t i = 0; i < count; i++) {
        const auto &p = coopmatProps_[i];
        (void)p;
        LOG_INFO("CoopMat [%u]: %ux%ux%u AType=%d BType=%d CType=%d "
                 "ResultType=%d scope=%d",
                 i, p.MSize, p.NSize, p.KSize, p.AType, p.BType, p.CType,
                 p.ResultType, p.scope);
    }
}
#endif

#ifdef VK_NV_cooperative_matrix
void VulkanDevice::queryNvCooperativeMatrixProperties() {
    if (m_nv_coopmat_supported_stages_ == 0) {
        return;
    }
    // Only query the extension entry point when the device actually
    // enumerates it; vkGetInstanceProcAddr may return a loader trampoline for
    // unknown names, and calling it on a driver without the extension is not
    // legal.
    uint32_t ext_count = 0;
    if (vkEnumerateDeviceExtensionProperties(physicalDevice_, nullptr,
                                             &ext_count, nullptr) !=
        VK_SUCCESS) {
        return;
    }
    std::vector<VkExtensionProperties> exts(ext_count);
    if (ext_count > 0 &&
        vkEnumerateDeviceExtensionProperties(physicalDevice_, nullptr,
                                             &ext_count, exts.data()) !=
            VK_SUCCESS) {
        return;
    }
    bool has_ext = false;
    for (const auto &e : exts) {
        if (std::strcmp(e.extensionName,
                        VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
            has_ext = true;
            break;
        }
    }
    if (!has_ext) {
        return;
    }
#ifndef VKOP_DISABLE_COOPMAT_RDOC_GUARD
    static const bool skipped =
        std::getenv("ENABLE_VULKAN_RENDERDOC_CAPTURE") != nullptr &&
        std::getenv("VKOP_RDOC_COOPMAT_ENUM") == nullptr;
#else
    static constexpr bool skipped = false;
#endif
    if (skipped) {
        LOG_WARN("RenderDoc capture layer active: skipping "
                 "vkGetPhysicalDeviceCooperativeMatrixPropertiesNV; NV coopmat "
                 "tile probing disabled");
        return;
    }
    auto fn = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesNV>(
        vkGetInstanceProcAddr(
            VulkanInstance::getVulkanInstance().getInstance(),
            "vkGetPhysicalDeviceCooperativeMatrixPropertiesNV"));
    if (!fn) {
        return;
    }
    uint32_t count = 0;
    if (fn(physicalDevice_, &count, nullptr) != VK_SUCCESS) {
        return;
    }
    VkCooperativeMatrixPropertiesNV blank = {};
    blank.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_NV;
    nvCoopmatProps_.assign(count, blank);
    if (count > 0) {
        if (fn(physicalDevice_, &count, nvCoopmatProps_.data()) != VK_SUCCESS) {
            nvCoopmatProps_.clear();
            return;
        }
        nvCoopmatProps_.resize(count);
    }
    for (uint32_t i = 0; i < nvCoopmatProps_.size(); i++) {
        const auto &p = nvCoopmatProps_[i];
        (void)p;
        LOG_INFO("NV CoopMat [%u]: %ux%ux%u AType=%d BType=%d CType=%d "
                 "DType=%d scope=%d",
                 i, p.MSize, p.NSize, p.KSize, p.AType, p.BType, p.CType,
                 p.DType, p.scope);
    }
}
#endif

// VK_NV_cooperative_matrix2's geometry table. This -- not
// vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR -- is what a workgroup-
// scope kernel has to be checked against: the KHR table enumerates fixed
// shapes and, on Ada, contains no workgroup-scope row at all, so a query
// written against it reports "nothing legal" for a kernel that runs fine.
//
// The rows carry GRANULARITIES (MGranularity/NGranularity/KGranularity): any
// M/N/K that is a multiple of them is legal, bounded by
// cooperativeMatrixFlexibleDimensionsMaxDimension. supports_cm2_tile() does
// that division test.
void VulkanDevice::queryCm2FlexibleProperties() {
    // Nothing to enumerate when the extension did not arrive or the driver
    // reported no flexible-dimensions support: the trampoline for the NV query
    // may still be non-NULL on an old loader, and calling it tail-jumps into
    // an empty dispatch slot (same failure mode the coopmat query documents).
    if (m_cm2_workgroup_scope_max_wg_ == 0) {
        return;
    }
#if defined(VK_NV_cooperative_matrix2) ||     defined(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME)
    auto fn =
        reinterpret_cast<
            PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV>(
            vkGetInstanceProcAddr(
                VulkanInstance::getVulkanInstance().getInstance(),
                "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV"));
    if (!fn) {
        LOG_WARN("cm2: flexible-dimensions entry point unavailable");
        return;
    }
    uint32_t count = 0;
    if (fn(physicalDevice_, &count, nullptr) != VK_SUCCESS || count == 0) {
        LOG_WARN("cm2: no flexible-dimensions rows");
        return;
    }
    VkCooperativeMatrixFlexibleDimensionsPropertiesNV blank = {};
    blank.sType =
        VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV;
    cm2_flex_props_.assign(count, blank);
    if (fn(physicalDevice_, &count, cm2_flex_props_.data()) != VK_SUCCESS) {
        cm2_flex_props_.clear();
        return;
    }
    for (const auto &p : cm2_flex_props_) {
        // NDEBUG compiles LOG_INFO away, which would leave `p` unused under
        // -Werror. Same guard queryCooperativeMatrixProperties uses.
        (void)p;
        LOG_INFO("cm2 flex: M%%%u N%%%u K%%%u A=%d B=%d C=%d R=%d scope=%d wg=%u",
                 p.MGranularity, p.NGranularity, p.KGranularity,
                 static_cast<int>(p.AType), static_cast<int>(p.BType),
                 static_cast<int>(p.CType), static_cast<int>(p.ResultType),
                 static_cast<int>(p.scope), p.workgroupInvocations);
    }
    if (const char *env = std::getenv("VKOP_DEVCAPS");
        env != nullptr && std::strcmp(env, "1") == 0) {
        std::fprintf(stderr, "[devcaps] cm2 flexible rows: %zu\n",
                     cm2_flex_props_.size());
        for (const auto &p : cm2_flex_props_) {
            std::fprintf(stderr,
                         "[devcaps]   M%%%u N%%%u K%%%u A=%d B=%d C=%d R=%d "
                         "scope=%d wg=%u\n",
                         p.MGranularity, p.NGranularity, p.KGranularity,
                         static_cast<int>(p.AType), static_cast<int>(p.BType),
                         static_cast<int>(p.CType),
                         static_cast<int>(p.ResultType),
                         static_cast<int>(p.scope), p.workgroupInvocations);
        }
    }
#endif
}

#ifdef VK_NV_cooperative_vector
void VulkanDevice::queryCooperativeVectorProperties() {
    // Gate exactly like the coopmat query: the chained
    // VkPhysicalDeviceCooperativeVectorPropertiesNV stays zero when the device
    // does not support the extension, and 0 supported stages means there is
    // nothing to enumerate. This is load-bearing beyond tidiness: an old loader
    // (the local 1.3.275 one) can still hand back a NON-NULL trampoline for
    // vkGetPhysicalDeviceCooperativeVectorPropertiesNV on a device that lacks
    // the extension, and calling it tail-jumps into an empty dispatch slot and
    // SIGSEGVs -- the same failure mode the coopmat query documents for
    // RenderDoc. Report nothing here; probe on a device that lists the ext.
    if (m_coopvec_supported_stages_ == 0) {
        return;
    }
    // Prefer the loader's entry point. VkPhysicalDeviceCooperativeVectorPropertiesNV
    // already told us the stages and max width; this fills the combo list that
    // says which (input, matrix, bias, result) tuples a coopVecMatMul may use.
    auto fn = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV>(
        vkGetInstanceProcAddr(
            VulkanInstance::getVulkanInstance().getInstance(),
            "vkGetPhysicalDeviceCooperativeVectorPropertiesNV"));
    m_get_coopvec_props_fn_ = fn;
    if (fn != nullptr) {
        uint32_t count = 0;
        fn(physicalDevice_, &count, nullptr);
        VkCooperativeVectorPropertiesNV blank = {};
        blank.sType = VK_STRUCTURE_TYPE_COOPERATIVE_VECTOR_PROPERTIES_NV;
        coopvecProps_.assign(count, blank);
        if (count > 0) {
            fn(physicalDevice_, &count, coopvecProps_.data());
        }
        for (uint32_t i = 0; i < count; i++) {
            const auto &p = coopvecProps_[i];
            (void)p;
            LOG_INFO("CoopVec [%u]: in=%d inInterp=%d matInterp=%d bias=%d "
                     "result=%d transpose=%d",
                     i, p.inputType, p.inputInterpretation,
                     p.matrixInterpretation, p.biasInterpretation, p.resultType,
                     p.transpose);
        }
        return;
    }
    // The loader did not resolve the entry point (Thor's libvulkan.so.1.3.290
    // does exactly this even though the ICD exports it). Try the ICD-only path.
    if (!coopvec_icd_fallback_disabled() &&
        queryCoopvecPropsViaIcd(coopvecProps_)) {
        m_coopvec_via_icd_ = true;
        LOG_INFO("coopvec combos via ICD-only instance (%zu combos)",
                 coopvecProps_.size());
        for (size_t i = 0; i < coopvecProps_.size(); i++) {
            const auto &p = coopvecProps_[i];
            (void)p;
            LOG_INFO("CoopVec [%zu]: in=%d inInterp=%d matInterp=%d bias=%d "
                     "result=%d transpose=%d",
                     i, p.inputType, p.inputInterpretation,
                     p.matrixInterpretation, p.biasInterpretation, p.resultType,
                     p.transpose);
        }
        return;
    }
    LOG_WARN("vkGetPhysicalDeviceCooperativeVectorPropertiesNV unresolved and "
             "the ICD fallback did not produce combos; coopvec combo probing "
             "disabled (swap in a >=1.4 loader or set VK_ICD_FILENAMES / "
             "VK_DRIVER_FILES)");
}

bool VulkanDevice::queryCoopvecPropsViaIcd(
    std::vector<VkCooperativeVectorPropertiesNV> &out) {
    // Fallback for a loader that returns NULL for the coopvec properties
    // entry point. The trap this avoids: handing the LOADER's dispatchable
    // VkInstance/VkPhysicalDevice to the ICD's vk_icdGetInstanceProcAddr
    // appears to work (it returns a non-NULL function pointer) but calling
    // that pointer SIGSEGVs -- the loader's handle is layered, not the ICD's
    // internal object. The safe path is a self-contained ICD-only instance:
    // the ICD only ever sees handles it created itself.
    if (physicalDevice_ == VK_NULL_HANDLE) {
        return false;
    }
#ifndef _WIN32
    const std::string lib = icd_library_path_from_env();
    if (lib.empty()) {
        LOG_INFO("coopvec ICD fallback: no VK_DRIVER_FILES/VK_ICD_FILENAMES "
                 "with an NVIDIA ICD library_path; skipping");
        return false;
    }
    void *h = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        LOG_WARN("coopvec ICD fallback: dlopen(%s) failed: %s", lib.c_str(),
                 dlerror() != nullptr ? dlerror() : "?");
        return false;
    }
    // vk_icdGetInstanceProcAddr is declared in vk_icd.h, which this TU does
    // not include (only vk_icd add-ons need it), so spell the signature here.
    using IcdGetInstanceProcAddr = PFN_vkVoidFunction (*)(VkInstance,
                                                          const char *);
    auto icd_gipa = reinterpret_cast<IcdGetInstanceProcAddr>(
        dlsym(h, "vk_icdGetInstanceProcAddr"));
    if (icd_gipa == nullptr) {
        dlclose(h);
        return false;
    }
    auto icd_create = reinterpret_cast<PFN_vkCreateInstance>(
        icd_gipa(VK_NULL_HANDLE, "vkCreateInstance"));
    if (icd_create == nullptr) {
        dlclose(h);
        return false;
    }
    // NOTE: vkDestroyInstance is deliberately NOT fetched here. The NVIDIA ICD
    // resolves vkCreateInstance at VK_NULL_HANDLE but returns NULL for
    // vkDestroyInstance at the same handle (measured on Thor, driver 581.1.0),
    // so requiring both would fail the whole query. It is fetched after the
    // instance exists, below, and is best-effort: a missing destroy leaks one
    // tiny ICD instance for the process lifetime rather than dropping the
    // combos.
    VkApplicationInfo ai = {};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "vkop-coopvec-probe";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &ai;
    VkInstance inst = VK_NULL_HANDLE;
    if (icd_create(&ci, nullptr, &inst) != VK_SUCCESS) {
        dlclose(h);
        return false;
    }
    auto icd_enum = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        icd_gipa(inst, "vkEnumeratePhysicalDevices"));
    auto icd_get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        icd_gipa(inst, "vkGetPhysicalDeviceProperties"));
    auto icd_coopvec = reinterpret_cast<
        PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV>(
        icd_gipa(inst, "vkGetPhysicalDeviceCooperativeVectorPropertiesNV"));
    // Retry destroy now the instance exists; best-effort (see the note above).
    auto icd_destroy = reinterpret_cast<PFN_vkDestroyInstance>(
        icd_gipa(inst, "vkDestroyInstance"));
    if (icd_destroy == nullptr) {
        icd_destroy = reinterpret_cast<PFN_vkDestroyInstance>(
            icd_gipa(VK_NULL_HANDLE, "vkDestroyInstance"));
    }
    bool ok = false;
    if (icd_enum != nullptr && icd_get_props != nullptr &&
        icd_coopvec != nullptr) {
        uint32_t n = 0;
        icd_enum(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> devs(n);
        icd_enum(inst, &n, devs.data());
        // Match the ICD device to this loader's device by deviceID. A single
        // NVIDIA ICD has one physical device here, so the first match wins.
        for (VkPhysicalDevice p : devs) {
            VkPhysicalDeviceProperties pp = {};
            icd_get_props(p, &pp);
            if (pp.deviceID != m_physical_device_id_) {
                continue;
            }
            uint32_t c = 0;
            if (icd_coopvec(p, &c, nullptr) == VK_SUCCESS && c > 0) {
                VkCooperativeVectorPropertiesNV blank = {};
                blank.sType =
                    VK_STRUCTURE_TYPE_COOPERATIVE_VECTOR_PROPERTIES_NV;
                out.assign(c, blank);
                if (icd_coopvec(p, &c, out.data()) != VK_SUCCESS) {
                    out.clear();
                } else {
                    ok = true;
                }
            }
            break;
        }
    }
    if (icd_destroy != nullptr) {
        icd_destroy(inst, nullptr);
    }
    dlclose(h);
    return ok;
#else
    (void)out;
    return false;
#endif
}
#endif

// ---------------------------------------------------------------------------
// Queues
// ---------------------------------------------------------------------------

uint32_t VulkanDevice::findComputeQueueFamily() {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &count,
                                             families.data());

    computeQueueIdxs_.clear();
    graphicsQueueIdxs_.clear();
    transferQueueIdxs_.clear();

    // One compute family feeds every compute lane. Prefer a GRAPHICS|COMPUTE
    // family (so command pools, present and compute share one family), and
    // among those the one with the most queues. Falling back to a compute-only
    // family covers headless parts (the Alibaba PPU) that expose no graphics
    // queue at all.
    //
    // This used to register EVERY compute-capable family, which made the
    // runtime spread its two lanes across two families while command buffers
    // were allocated from a pool of whichever family `id % poolCount` picked.
    // Submitting a pool-0 (family A) command buffer to a family-B queue is
    // invalid; one family keeps pools, queues and buffers consistent, and
    // still gives two concurrent lanes whenever that family has >= 2 queues.
    int best = -1;
    int best_compute_only = -1;
    for (uint32_t i = 0; i < count; ++i) {
        if (!(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) ||
            families[i].queueCount == 0) {
            continue;
        }
        const bool is_graphics =
            (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
        auto better = [&](int cur) {
            if (cur < 0) {
                return true;
            }
            const auto &c = families[static_cast<size_t>(cur)];
            if (families[i].queueCount != c.queueCount) {
                return families[i].queueCount > c.queueCount;
            }
            return i < static_cast<uint32_t>(cur);
        };
        if (is_graphics) {
            if (better(best)) {
                best = static_cast<int>(i);
            }
        } else if (better(best_compute_only)) {
            best_compute_only = static_cast<int>(i);
        }
    }
    const int chosen = best >= 0 ? best : best_compute_only;
    if (chosen < 0) {
        return 0;
    }
    const uint32_t ci = static_cast<uint32_t>(chosen);
    computeQueueIdxs_.emplace_back(ci, families[ci].queueCount,
                                   families[ci].queueFlags);
    if (families[ci].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
        graphicsQueueIdxs_.emplace_back(ci, families[ci].queueCount,
                                        families[ci].queueFlags);
    }
    LOG_INFO("compute queue family %u (%u queues, flags 0x%x)", ci,
             families[ci].queueCount, static_cast<unsigned>(families[ci].queueFlags));

    // Dedicated transfer family: TRANSFER only, no COMPUTE/GRAPHICS. Optional;
    // without one every copy stays on the compute queue, which is the path
    // every device supports. VKOP_NO_TRANSFER_QUEUE forces that fallback for
    // A/B on a driver whose transfer engine misbehaves.
    static const bool no_transfer =
        std::getenv("VKOP_NO_TRANSFER_QUEUE") != nullptr;
    if (!no_transfer) {
        for (uint32_t i = 0; i < count; ++i) {
            const VkQueueFlags f = families[i].queueFlags;
            if ((f & VK_QUEUE_TRANSFER_BIT) &&
                !(f & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) &&
                families[i].queueCount > 0) {
                transferQueueIdxs_.emplace_back(i, families[i].queueCount, f);
                LOG_INFO("dedicated transfer queue family %u (%u queues)", i,
                         families[i].queueCount);
                break;
            }
        }
    }
    return static_cast<uint32_t>(computeQueueIdxs_.size());
}

// ---------------------------------------------------------------------------
// Image backend probe
// ---------------------------------------------------------------------------

// The image backend packs tensors into four RGBA formats (Tensor::make_vkimg)
// and creates them as OPTIMAL-tiled sampled+storage images that are uploaded
// and read back through transfers; it also exposes them as texel buffers
// (VulkanBufferView). Any missing combination turns the image backend off
// (and records why) instead of asserting, so an image-less device (the
// Alibaba PPU) still runs the buffer backend.
//
// Deliberately the Vulkan 1.0 vkGetPhysicalDeviceFormatProperties and not the
// FormatProperties2/3 chain: the pNext chain is the part an unknown driver is
// most likely to mishandle, and nothing here needs a 64-bit feature bit. Host
// image transfer is NOT required: createLogicalDevice() probes it for real and
// the staged path covers its absence.
void VulkanDevice::checkImageFormatSupport() {
    struct FormatReq {
        VkFormat format;
        const char *name;
    };
    const FormatReq formats[] = {
        {VK_FORMAT_R32G32B32A32_SFLOAT, "RGBA32_SFLOAT"},
        {VK_FORMAT_R16G16B16A16_SFLOAT, "RGBA16_SFLOAT"},
        {VK_FORMAT_R8G8B8A8_SNORM, "RGBA8_SNORM"},
        {VK_FORMAT_R8G8B8A8_UNORM, "RGBA8_UNORM"},
    };
    const VkFormatFeatureFlags optimal_required =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    const VkFormatFeatureFlags buffer_any =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    auto fail = [this](const char *name, const std::string &why) {
        LOG_WARN("no image support: format %s: %s", name, why.c_str());
        image_unsupported_reason_ = std::string(name) + ": " + why;
    };

    for (const FormatReq &fr : formats) {
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(physicalDevice_, fr.format,
                                            &props);
        if ((props.bufferFeatures & buffer_any) == 0) {
            fail(fr.name,
                 "bufferFeatures lack sampled-image|storage-texel-buffer");
            return;
        }
        if ((props.optimalTilingFeatures & optimal_required) !=
            optimal_required) {
            fail(fr.name, "optimalTilingFeatures 0x" +
                              std::to_string(props.optimalTilingFeatures) +
                              " lack sampled|storage|transfer-src|"
                              "transfer-dst");
            return;
        }
        VkImageFormatProperties image_props{};
        VkResult r = vkGetPhysicalDeviceImageFormatProperties(
            physicalDevice_, fr.format, VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_OPTIMAL, usage, 0, &image_props);
        if (r != VK_SUCCESS) {
            fail(fr.name, "vkGetPhysicalDeviceImageFormatProperties returned " +
                              std::to_string(static_cast<int>(r)) +
                              " for a sampled|storage|transfer image");
            return;
        }
        LOG_INFO("format %s supports %u layers", fr.name,
                 image_props.maxArrayLayers);
    }
    m_support_images_ = true;
    // The probe passed, but VKOP_NO_IMAGES can still force the backend off.
    LOG_INFO("image backend %s", is_support_images()
                                     ? "supported"
                                     : "disabled by VKOP_NO_IMAGES");
}

// ---------------------------------------------------------------------------
// Feature probes
// ---------------------------------------------------------------------------

void VulkanDevice::addFeatureProbes(FeatureChain &fc, uint32_t api_version,
                                    const std::set<std::string> &extensions) {
    auto has = [&](const char *name) { return extensions.count(name) > 0; };
    ShaderCapabilities &sc = shader_caps_;

    // ---- core feature structs ----------------------------------------------
    // Each promoted feature is reached through exactly one struct: the core
    // VkPhysicalDeviceVulkanXXFeatures when api_version covers it, otherwise
    // the extension struct further down. Chaining both for one feature is
    // invalid (VUID-VkDeviceCreateInfo-pNext-02829/02830/06532/...), which
    // is why every extension fallback tests `api_version <` its promotion.
#ifdef VK_VERSION_1_1
    if (api_version >= VK_API_VERSION_1_1) {
        sc.storage_buffer_16bit.available = true;
        fc.add<VkPhysicalDeviceVulkan11Features>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, nullptr,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.storage_buffer_16bit,
                          q.storageBuffer16BitAccess);
                e.storageBuffer16BitAccess = q.storageBuffer16BitAccess;
                e.storageInputOutput16 = q.storageInputOutput16;
                e.uniformAndStorageBuffer16BitAccess =
                    q.uniformAndStorageBuffer16BitAccess;
                return any(e.storageBuffer16BitAccess, e.storageInputOutput16,
                           e.uniformAndStorageBuffer16BitAccess);
            });
    }
#endif
#ifdef VK_VERSION_1_2
    if (api_version >= VK_API_VERSION_1_2) {
        sc.shader_float16.available = true;
        sc.shader_int8.available = true;
        sc.storage_buffer_8bit.available = true;
        sc.uniform_storage_8bit.available = true;
        sc.descriptor_indexing.available = true;
        sc.descriptor_partially_bound.available = true;
        sc.vulkan_memory_model.available = true;
        fc.add<VkPhysicalDeviceVulkan12Features>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, nullptr,
            [this](const auto &q, auto &e) {
                auto &c = shader_caps_;
                recordCap(c.shader_float16, q.shaderFloat16);
                recordCap(c.shader_int8, q.shaderInt8);
                recordCap(c.vulkan_memory_model, q.vulkanMemoryModel);
                recordCap(c.storage_buffer_8bit, q.storageBuffer8BitAccess);
                recordCap(c.uniform_storage_8bit,
                          q.uniformAndStorageBuffer8BitAccess);
                e.shaderFloat16 = q.shaderFloat16;
                e.shaderInt8 = q.shaderInt8;
                e.vulkanMemoryModel = q.vulkanMemoryModel;
                // Only the storage-buffer 8-bit forms: storagePushConstant8
                // would widen the push constant range nothing uses.
                e.storageBuffer8BitAccess = q.storageBuffer8BitAccess;
                e.uniformAndStorageBuffer8BitAccess =
                    q.uniformAndStorageBuffer8BitAccess;
                e.timelineSemaphore = q.timelineSemaphore;
                m_support_timeline_semaphore_ = q.timelineSemaphore;
                // Everything downstream (VMA allocator flag, per-buffer usage
                // bit, BDA shader variants) keys on this enabled bit, so a
                // known-broken driver has one switch: VKOP_NO_BDA.
                e.bufferDeviceAddress =
                    q.bufferDeviceAddress && !buffer_device_address_disabled();
                m_support_buffer_device_address_ = e.bufferDeviceAddress;
                pickDescriptorIndexing(q, e);
                return any(e.shaderFloat16, e.shaderInt8, e.vulkanMemoryModel,
                           e.storageBuffer8BitAccess,
                           e.uniformAndStorageBuffer8BitAccess,
                           e.timelineSemaphore, e.bufferDeviceAddress,
                           e.descriptorBindingStorageBufferUpdateAfterBind,
                           e.descriptorBindingStorageImageUpdateAfterBind,
                           e.descriptorBindingSampledImageUpdateAfterBind,
                           e.descriptorBindingUniformBufferUpdateAfterBind,
                           e.descriptorBindingPartiallyBound);
            });
    }
#endif
#ifdef VK_VERSION_1_3
    if (api_version >= VK_API_VERSION_1_3) {
        sc.zero_init_wmem.available = true;
        // VK_KHR_shader_integer_dot_product is core in 1.3, so on a 1.3+
        // device the bit lives here. Without it, any module carrying
        // OpCapability DotProduct is rejected at pipeline creation (b3:
        // instance 1.3.275, device 1.4.329 lands in this branch).
        sc.integer_dot_product.available = true;
        fc.add<VkPhysicalDeviceVulkan13Features>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, nullptr,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.zero_init_wmem,
                          q.shaderZeroInitializeWorkgroupMemory);
                recordCap(shader_caps_.integer_dot_product,
                          q.shaderIntegerDotProduct);
                e.robustImageAccess = q.robustImageAccess;
                e.subgroupSizeControl = q.subgroupSizeControl;
                e.maintenance4 = q.maintenance4;
                e.shaderZeroInitializeWorkgroupMemory =
                    q.shaderZeroInitializeWorkgroupMemory;
                e.shaderIntegerDotProduct = q.shaderIntegerDotProduct;
                return any(e.robustImageAccess, e.subgroupSizeControl,
                           e.maintenance4,
                           e.shaderZeroInitializeWorkgroupMemory,
                           e.shaderIntegerDotProduct);
            });
    }
#endif
#ifdef VK_VERSION_1_4
    if (api_version >= VK_API_VERSION_1_4) {
        sc.subgroup_rotate.available = true;
        sc.subgroup_rotate_clustered.available = true;
        fc.add<VkPhysicalDeviceVulkan14Features>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, nullptr,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.subgroup_rotate, q.shaderSubgroupRotate);
                recordCap(shader_caps_.subgroup_rotate_clustered,
                          q.shaderSubgroupRotateClustered);
                e.hostImageCopy = q.hostImageCopy;
                m_support_host_image_copy_ = q.hostImageCopy;
                e.maintenance5 = q.maintenance5;
                m_support_maintenance5_ = q.maintenance5 != VK_FALSE;
                // Deliberately NOT pushDescriptor: measured host-side only,
                // see the [dswrite] probe notes.
                e.shaderSubgroupRotate = q.shaderSubgroupRotate;
                // Same pair as the KHR fallback enables; [devcaps] already
                // reported it as enabled on this path.
                e.shaderSubgroupRotateClustered =
                    q.shaderSubgroupRotateClustered;
                return any(e.hostImageCopy, e.maintenance5,
                           e.shaderSubgroupRotate);
            });
    }
#endif

    // ---- extension fallbacks for promoted features -------------------------
#ifdef VK_KHR_16bit_storage
    if (api_version < VK_API_VERSION_1_1 &&
        has(VK_KHR_16BIT_STORAGE_EXTENSION_NAME)) {
        sc.storage_buffer_16bit.available = true;
        fc.add<VkPhysicalDevice16BitStorageFeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES_KHR,
            VK_KHR_16BIT_STORAGE_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.storage_buffer_16bit,
                          q.storageBuffer16BitAccess);
                e.storageBuffer16BitAccess = q.storageBuffer16BitAccess;
                e.storageInputOutput16 = q.storageInputOutput16;
                e.uniformAndStorageBuffer16BitAccess =
                    q.uniformAndStorageBuffer16BitAccess;
                return any(e.storageBuffer16BitAccess, e.storageInputOutput16,
                           e.uniformAndStorageBuffer16BitAccess);
            });
    }
#endif
#ifdef VK_KHR_8bit_storage
    if (api_version < VK_API_VERSION_1_2 &&
        has(VK_KHR_8BIT_STORAGE_EXTENSION_NAME)) {
        sc.storage_buffer_8bit.available = true;
        sc.uniform_storage_8bit.available = true;
        fc.add<VkPhysicalDevice8BitStorageFeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR,
            VK_KHR_8BIT_STORAGE_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.storage_buffer_8bit,
                          q.storageBuffer8BitAccess);
                recordCap(shader_caps_.uniform_storage_8bit,
                          q.uniformAndStorageBuffer8BitAccess);
                e.storageBuffer8BitAccess = q.storageBuffer8BitAccess;
                e.uniformAndStorageBuffer8BitAccess =
                    q.uniformAndStorageBuffer8BitAccess;
                return any(e.storageBuffer8BitAccess,
                           e.uniformAndStorageBuffer8BitAccess);
            });
    }
#endif
#ifdef VK_KHR_shader_float16_int8
    // Promoted in 1.2 (shaderFloat16/shaderInt8 live in Vulkan12Features).
    // This used to be gated `< 1.3`, which on a 1.2 device chained this
    // struct next to Vulkan12Features -- invalid per VUID 02830.
    if (api_version < VK_API_VERSION_1_2 &&
        has(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)) {
        sc.shader_float16.available = true;
        sc.shader_int8.available = true;
        fc.add<VkPhysicalDeviceShaderFloat16Int8FeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR,
            VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.shader_float16, q.shaderFloat16);
                recordCap(shader_caps_.shader_int8, q.shaderInt8);
                e.shaderFloat16 = q.shaderFloat16;
                e.shaderInt8 = q.shaderInt8;
                return any(e.shaderFloat16, e.shaderInt8);
            });
    }
#endif
#ifdef VK_KHR_timeline_semaphore
    if (api_version < VK_API_VERSION_1_2 &&
        has(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME)) {
        fc.add<VkPhysicalDeviceTimelineSemaphoreFeatures>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
            VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                e.timelineSemaphore = q.timelineSemaphore;
                m_support_timeline_semaphore_ = q.timelineSemaphore;
                return any(e.timelineSemaphore);
            });
    }
#endif
#ifdef VK_KHR_buffer_device_address
    if (api_version < VK_API_VERSION_1_2 &&
        has(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)) {
        fc.add<VkPhysicalDeviceBufferDeviceAddressFeatures>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
            VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                e.bufferDeviceAddress =
                    q.bufferDeviceAddress && !buffer_device_address_disabled();
                m_support_buffer_device_address_ = e.bufferDeviceAddress;
                return any(e.bufferDeviceAddress);
            });
    }
#endif
#ifdef VK_EXT_descriptor_indexing
    if (api_version < VK_API_VERSION_1_2 &&
        has(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME)) {
        sc.descriptor_indexing.available = true;
        sc.descriptor_partially_bound.available = true;
        fc.add<VkPhysicalDeviceDescriptorIndexingFeaturesEXT>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES,
            VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                pickDescriptorIndexing(q, e);
                return any(e.descriptorBindingStorageBufferUpdateAfterBind,
                           e.descriptorBindingStorageImageUpdateAfterBind,
                           e.descriptorBindingSampledImageUpdateAfterBind,
                           e.descriptorBindingUniformBufferUpdateAfterBind,
                           e.descriptorBindingPartiallyBound);
            });
    }
#endif
#ifdef VK_KHR_shader_integer_dot_product
    if (api_version < VK_API_VERSION_1_3 &&
        has(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) {
        sc.integer_dot_product.available = true;
        fc.add<VkPhysicalDeviceShaderIntegerDotProductFeatures>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR,
            VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.integer_dot_product,
                          q.shaderIntegerDotProduct);
                e.shaderIntegerDotProduct = q.shaderIntegerDotProduct;
                return any(e.shaderIntegerDotProduct);
            });
    }
#endif
#ifdef VK_KHR_zero_initialize_workgroup_memory
    if (api_version < VK_API_VERSION_1_3 &&
        has(VK_KHR_ZERO_INITIALIZE_WORKGROUP_MEMORY_EXTENSION_NAME)) {
        sc.zero_init_wmem.available = true;
        fc.add<VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES_KHR,
            VK_KHR_ZERO_INITIALIZE_WORKGROUP_MEMORY_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.zero_init_wmem,
                          q.shaderZeroInitializeWorkgroupMemory);
                e.shaderZeroInitializeWorkgroupMemory =
                    q.shaderZeroInitializeWorkgroupMemory;
                return any(e.shaderZeroInitializeWorkgroupMemory);
            });
    }
#endif
#ifdef VK_EXT_image_robustness
    if (api_version < VK_API_VERSION_1_3 &&
        has(VK_EXT_IMAGE_ROBUSTNESS_EXTENSION_NAME)) {
        fc.add<VkPhysicalDeviceImageRobustnessFeatures>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES,
            VK_EXT_IMAGE_ROBUSTNESS_EXTENSION_NAME,
            [](const auto &q, auto &e) {
                e.robustImageAccess = q.robustImageAccess;
                return any(e.robustImageAccess);
            });
    }
#endif
#ifdef VK_EXT_subgroup_size_control
    if (api_version < VK_API_VERSION_1_3 &&
        has(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)) {
        fc.add<VkPhysicalDeviceSubgroupSizeControlFeaturesEXT>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT,
            VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME,
            [](const auto &q, auto &e) {
                e.subgroupSizeControl = q.subgroupSizeControl;
                return any(e.subgroupSizeControl);
            });
    }
#endif
#ifdef VK_KHR_shader_subgroup_rotate
    if (api_version < VK_API_VERSION_1_4 &&
        has(VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME)) {
        sc.subgroup_rotate.available = true;
        sc.subgroup_rotate_clustered.available = true;
        fc.add<VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR,
            VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.subgroup_rotate, q.shaderSubgroupRotate);
                recordCap(shader_caps_.subgroup_rotate_clustered,
                          q.shaderSubgroupRotateClustered);
                e.shaderSubgroupRotate = q.shaderSubgroupRotate;
                e.shaderSubgroupRotateClustered =
                    q.shaderSubgroupRotateClustered;
                return any(e.shaderSubgroupRotate);
            });
    }
#endif
#ifdef VK_EXT_host_image_copy
    if (api_version < VK_API_VERSION_1_4 &&
        has(VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME)) {
        fc.add<VkPhysicalDeviceHostImageCopyFeaturesEXT>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT,
            VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                e.hostImageCopy = q.hostImageCopy;
                m_support_host_image_copy_ = q.hostImageCopy;
                return any(e.hostImageCopy);
            });
    }
#endif
#ifdef VK_KHR_maintenance5
    if (api_version < VK_API_VERSION_1_4 &&
        has(VK_KHR_MAINTENANCE_5_EXTENSION_NAME)) {
        fc.add<VkPhysicalDeviceMaintenance5FeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR,
            VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                e.maintenance5 = q.maintenance5;
                m_support_maintenance5_ = q.maintenance5 != VK_FALSE;
                return any(e.maintenance5);
            });
    }
#endif
#ifdef VK_EXT_device_generated_commands
    // VK_EXT_device_generated_commands (device-side command generation).
    // Opt-in through VKOP_DGC=1: without it the feature never reaches
    // vkCreateDevice, so a default device is byte-for-byte unchanged. DGC
    // also needs BDA (the indirect/preprocess addresses in
    // VkGeneratedCommandsInfoEXT are device addresses) and maintenance5
    // (VkPipelineCreateFlags2CreateInfoKHR for INDIRECT_BINDABLE,
    // VkBufferUsageFlags2CreateInfoKHR for the preprocess buffer), whose picks
    // run above. `supported` still records what the driver offered so
    // [devcaps] can tell absent from not-asked-for.
    if (has(VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME)) {
        sc.device_generated_commands.available = true;
        fc.add<VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT,
            VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                shader_caps_.device_generated_commands.supported =
                    q.deviceGeneratedCommands != VK_FALSE;
                m_dgc_info_.dynamicGeneratedPipelineLayout =
                    q.dynamicGeneratedPipelineLayout != VK_FALSE;
                const bool use = q.deviceGeneratedCommands &&
                                 device_generated_commands_requested() &&
                                 m_support_buffer_device_address_ &&
                                 m_support_maintenance5_;
                e.deviceGeneratedCommands = use ? VK_TRUE : VK_FALSE;
                // Ask for dynamicGeneratedPipelineLayout only when the driver
                // reports it; the engine records layouts against their pipeline
                // layout today, but a caller may want the dynamic path later.
                e.dynamicGeneratedPipelineLayout =
                    (use && q.dynamicGeneratedPipelineLayout != VK_FALSE)
                        ? VK_TRUE
                        : VK_FALSE;
                shader_caps_.device_generated_commands.enabled = use;
                m_support_device_generated_commands_ = use;
                return use;
            });
    }
#endif

    // ---- extensions never promoted -----------------------------------------
#ifdef VK_EXT_shader_atomic_float
    // fp32 atomic add on a storage buffer is what would collapse the two-pass
    // split-K (deposit partials + fold) into one pass. The float64 and
    // image/sparse variants stay off.
    if (has(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) {
        sc.f32_global_atomic_add.available = true;
        sc.f32_shared_atomic_add.available = true;
        fc.add<VkPhysicalDeviceShaderAtomicFloatFeaturesEXT>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
            VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.f32_global_atomic_add,
                          q.shaderBufferFloat32AtomicAdd);
                recordCap(shader_caps_.f32_shared_atomic_add,
                          q.shaderSharedFloat32AtomicAdd);
                e.shaderBufferFloat32AtomicAdd = q.shaderBufferFloat32AtomicAdd;
                e.shaderSharedFloat32AtomicAdd = q.shaderSharedFloat32AtomicAdd;
                return any(e.shaderBufferFloat32AtomicAdd,
                           e.shaderSharedFloat32AtomicAdd);
            });
    }
#endif
#ifdef VK_NV_shader_atomic_float16_vector
    // Half2 global atomic add. Reported on hardware that also has
    // shaderFloat16 clear (Pascal does), so read the [devcaps] pair together.
    if (has(VK_NV_SHADER_ATOMIC_FLOAT16_VECTOR_EXTENSION_NAME)) {
        sc.f16x2_global_atomic_add.available = true;
        fc.add<VkPhysicalDeviceShaderAtomicFloat16VectorFeaturesNV>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT16_VECTOR_FEATURES_NV,
            VK_NV_SHADER_ATOMIC_FLOAT16_VECTOR_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.f16x2_global_atomic_add,
                          q.shaderFloat16VectorAtomics);
                e.shaderFloat16VectorAtomics = q.shaderFloat16VectorAtomics;
                return any(e.shaderFloat16VectorAtomics);
            });
    }
#endif
#ifdef VK_KHR_workgroup_memory_explicit_layout
    // One shared block with an explicit layout lets the tile buffers and the
    // split-K accumulator alias the same bytes. The 8/16-bit sub-features
    // only mean something on top of the matching storage features.
    if (has(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME)) {
        sc.wmem_explicit_layout.available = true;
        sc.wmem_explicit_scalar_block.available = true;
        sc.wmem_explicit_8bit_access.available = true;
        sc.wmem_explicit_16bit_access.available = true;
        fc.add<VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR,
            VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                auto &c = shader_caps_;
                recordCap(c.wmem_explicit_layout,
                          q.workgroupMemoryExplicitLayout);
                recordCap(c.wmem_explicit_scalar_block,
                          q.workgroupMemoryExplicitLayoutScalarBlockLayout);
                recordCap(c.wmem_explicit_8bit_access,
                          q.workgroupMemoryExplicitLayout8BitAccess);
                recordCap(c.wmem_explicit_16bit_access,
                          q.workgroupMemoryExplicitLayout16BitAccess);
                e.workgroupMemoryExplicitLayout =
                    q.workgroupMemoryExplicitLayout;
                e.workgroupMemoryExplicitLayoutScalarBlockLayout =
                    q.workgroupMemoryExplicitLayoutScalarBlockLayout;
                e.workgroupMemoryExplicitLayout8BitAccess =
                    q.workgroupMemoryExplicitLayout8BitAccess;
                e.workgroupMemoryExplicitLayout16BitAccess =
                    q.workgroupMemoryExplicitLayout16BitAccess;
                return any(e.workgroupMemoryExplicitLayout);
            });
    }
#endif
#ifdef VK_EXT_shader_float8
    // Not promoted into Vulkan 1.4, so there is no core branch; gated on the
    // header (1.3.275 headers lack the struct) and on the extension. Float8EXT
    // is a module-wide capability, so the hardware fp8 kernel is a separate
    // module (-DFP8_HW on buffer/matmul.comp). The coopmat bit is separate
    // because a device can decode fp8 without an fp8 MMA.
    if (has(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME)) {
        sc.shader_float8.available = true;
        sc.shader_float8_coopmat.available = true;
        fc.add<VkPhysicalDeviceShaderFloat8FeaturesEXT>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT,
            VK_EXT_SHADER_FLOAT8_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.shader_float8, q.shaderFloat8);
                recordCap(shader_caps_.shader_float8_coopmat,
                          q.shaderFloat8CooperativeMatrix);
                e.shaderFloat8 = q.shaderFloat8;
                e.shaderFloat8CooperativeMatrix =
                    q.shaderFloat8CooperativeMatrix;
                return any(e.shaderFloat8, e.shaderFloat8CooperativeMatrix);
            });
    }
#endif
#ifdef VK_KHR_shader_bfloat16
    if (has(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME)) {
        sc.shader_bfloat16.available = true;
        sc.shader_bfloat16_coopmat.available = true;
        fc.add<VkPhysicalDeviceShaderBfloat16FeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
            VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                recordCap(shader_caps_.shader_bfloat16, q.shaderBFloat16Type);
                recordCap(shader_caps_.shader_bfloat16_coopmat,
                          q.shaderBFloat16CooperativeMatrix);
                e.shaderBFloat16Type = q.shaderBFloat16Type;
                e.shaderBFloat16CooperativeMatrix =
                    q.shaderBFloat16CooperativeMatrix;
                return any(e.shaderBFloat16Type, e.shaderBFloat16CooperativeMatrix);
            });
    }
#endif
#ifdef VK_AMD_device_coherent_memory
    if (has(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME)) {
        fc.add<VkPhysicalDeviceCoherentMemoryFeaturesAMD>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD,
            VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME,
            [](const auto &q, auto &e) {
                e.deviceCoherentMemory = q.deviceCoherentMemory;
                return any(e.deviceCoherentMemory);
            });
    }
#endif
#ifdef VK_KHR_performance_query
    if (has(VK_KHR_PERFORMANCE_QUERY_EXTENSION_NAME)) {
        fc.add<VkPhysicalDevicePerformanceQueryFeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_FEATURES_KHR,
            VK_KHR_PERFORMANCE_QUERY_EXTENSION_NAME,
            [](const auto &q, auto &e) {
                e.performanceCounterQueryPools = q.performanceCounterQueryPools;
                return any(e.performanceCounterQueryPools);
            });
    }
#endif
#ifdef VK_EXT_memory_priority
    if (has(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME)) {
        fc.add<VkPhysicalDeviceMemoryPriorityFeaturesEXT>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT,
            VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME, [](const auto &q, auto &e) {
                e.memoryPriority = q.memoryPriority;
                return any(e.memoryPriority);
            });
    }
#endif
#ifdef VK_KHR_cooperative_matrix
    if (has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        fc.add<VkPhysicalDeviceCooperativeMatrixFeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
            VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                // MoltenVK advertises the extension + feature but reports 0
                // supported stages, and any coopmat pipeline then dies in
                // SPIR-V -> MSL conversion; gate on the reported stages too.
                e.cooperativeMatrix =
                    q.cooperativeMatrix && m_coopmat_supported_stages_ != 0;
                m_support_cooperate_matrix_ = e.cooperativeMatrix;
                return any(e.cooperativeMatrix);
            });
    }
#endif
#ifdef VK_NV_cooperative_matrix
    if (has(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        fc.add<VkPhysicalDeviceCooperativeMatrixFeaturesNV>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV,
            VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                e.cooperativeMatrix = q.cooperativeMatrix;
                m_support_nv_tensor_core_ = q.cooperativeMatrix;
                return any(e.cooperativeMatrix);
            });
    }
#endif
    // VK_NV_cooperative_matrix2 (tensor addressing + workgroup-scope matrices).
    // Enables EXACTLY the two bits the cm2 MatMul kernel uses; the other five
    // stay off on purpose (see ShaderCapabilities::cm2_tensor_addressing for
    // why every enabled bit is a requirement, and the shader's "WHICH cm2
    // FEATURES THIS USES" header for the kernel-side contract).
    //
    // The two bits are picked independently so a driver reporting only one
    // still gets that one -- but the module needs both, so the selector's
    // DeviceTraits::coopmat2 ANDs them. Note the extension has no promotion
    // path: it is NV-only and never becomes core, so this is gated on the
    // extension alone, with no api_version branch.
    if (has(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME)) {
        sc.cm2_tensor_addressing.available = true;
        sc.cm2_workgroup_scope.available = true;
        fc.add<VkPhysicalDeviceCooperativeMatrix2FeaturesNV>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV,
            VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                const bool off = cm2_disabled();
                recordCap(shader_caps_.cm2_tensor_addressing,
                          off ? VK_FALSE : q.cooperativeMatrixTensorAddressing);
                // A workgroup-scope matrix needs the property ceiling too: the
                // feature bit says the scope exists, the property says how big
                // a workgroup may use it. Reporting 0 means no tile fits, so
                // the bit is useless and must not reach the device.
                const bool wg_ok = !off && q.cooperativeMatrixWorkgroupScope &&
                                   m_cm2_workgroup_scope_max_wg_ != 0;
                recordCap(shader_caps_.cm2_workgroup_scope,
                          wg_ok ? VK_TRUE : VK_FALSE);
                e.cooperativeMatrixTensorAddressing =
                    off ? VK_FALSE : q.cooperativeMatrixTensorAddressing;
                e.cooperativeMatrixWorkgroupScope = wg_ok ? VK_TRUE : VK_FALSE;
                return any(e.cooperativeMatrixTensorAddressing,
                           e.cooperativeMatrixWorkgroupScope);
            });
    }
    // VK_EXT_cooperative_matrix_maintenance1: the fragment primitives the
    // in-fragment softmax needs (shaders/common/attn_softmax.comp). Enables
    // EXACTLY the three bits that module's OpCapability set carries --
    // reductions, per-element operations, conversions -- and leaves
    // properties2 / getCoordinate off, because the kernel uses neither and
    // every enabled bit is a requirement.
    //
    // Why not reuse cm2's struct, which is already enabled: reductions and
    // perElement are shared (the registry enables 5430 / 5432 from either
    // extension), but the fp32->bf16 P convert's capability,
    // CooperativeMatrixConversionsEXT (5429), is enable-able from maintenance1
    // only. cm2's conversions bit maps to CooperativeMatrixConversionsNV
    // (5431), a different capability. Pixel-identical modules reject under the
    // cm2 struct -- measured on b3: the module is ACCEPTed under the
    // maintenance1 struct and REJECTed under cm2's. So this is its own entry.
    if (has(VK_EXT_COOPERATIVE_MATRIX_MAINTENANCE_1_EXTENSION_NAME)) {
        sc.m1_available.available = true;
        sc.m1_reductions.available = true;
        sc.m1_per_element.available = true;
        sc.m1_conversions.available = true;
        fc.add<VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT,
            VK_EXT_COOPERATIVE_MATRIX_MAINTENANCE_1_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                const bool off = m1_disabled();
                recordCap(shader_caps_.m1_reductions,
                          off ? VK_FALSE : q.cooperativeMatrixReductions);
                recordCap(shader_caps_.m1_per_element,
                          off ? VK_FALSE
                              : q.cooperativeMatrixPerElementOperations);
                recordCap(shader_caps_.m1_conversions,
                          off ? VK_FALSE : q.cooperativeMatrixConversions);
                e.cooperativeMatrixReductions =
                    off ? VK_FALSE : q.cooperativeMatrixReductions;
                e.cooperativeMatrixPerElementOperations =
                    off ? VK_FALSE : q.cooperativeMatrixPerElementOperations;
                e.cooperativeMatrixConversions =
                    off ? VK_FALSE : q.cooperativeMatrixConversions;
                return any(e.cooperativeMatrixReductions,
                           e.cooperativeMatrixPerElementOperations,
                           e.cooperativeMatrixConversions);
            });
    }
#ifdef VK_NV_cooperative_vector
    // The vector MMA (coopVecMatMul). Never promoted to core, so no api_version
    // branch; gated on the header and the extension. OpCapability
    // CooperativeVectorNV is module-wide, so a coopvec kernel is its own module
    // and can only be built when this bit is enabled -- the same shape as the
    // float8 / dot-product gates. VKOP_NO_COOPVEC keeps it off the device.
    if (has(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME)) {
        sc.cooperative_vector.available = true;
        sc.cooperative_vector_training.available = true;
        fc.add<VkPhysicalDeviceCooperativeVectorFeaturesNV>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV,
            VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                const VkBool32 want =
                    coopvec_disabled() ? VK_FALSE : q.cooperativeVector;
                recordCap(shader_caps_.cooperative_vector, want);
                recordCap(shader_caps_.cooperative_vector_training,
                          q.cooperativeVectorTraining);
                e.cooperativeVector = want;
                e.cooperativeVectorTraining = q.cooperativeVectorTraining;
                m_support_cooperative_vector_ = e.cooperativeVector;
                return any(e.cooperativeVector, e.cooperativeVectorTraining);
            });
    }
#endif
#ifdef VK_NV_cuda_kernel_launch
    if (has(VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME)) {
        fc.add<VkPhysicalDeviceCudaKernelLaunchFeaturesNV>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV,
            VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME,
            [this](const auto &q, auto &e) {
                e.cudaKernelLaunchFeatures = q.cudaKernelLaunchFeatures;
                m_support_cuda_kernel_launch_ = q.cudaKernelLaunchFeatures;
                return any(e.cudaKernelLaunchFeatures);
            });
    }
#endif
#ifdef VK_NVX_binary_import
    // The older sibling of VK_NV_cuda_kernel_launch: same driver path, NVX
    // entry points, and no feature struct to chain -- so its whole gate is
    // "the extension enumerated". Tegra (Thor) exposes this one and NOT the
    // NV one, which is why the GEMM bridge needs both. Whether it or the NV
    // extension is the one in use is decided by cuda_launch_uses_nvx().
    if (has(VK_NVX_BINARY_IMPORT_EXTENSION_NAME)) {
        m_support_cu_binary_import_ = true;
    }
#endif
#ifdef VK_EXT_descriptor_buffer
    // Descriptor buffers remove descriptor pools, vkAllocateDescriptorSets and
    // vkUpdateDescriptorSets from the per-dispatch path. Added LAST: its pick
    // reads the BDA verdict the 1.2 / KHR-BDA picks above set, because the
    // binding info addresses the buffer by VkDeviceAddress.
    // VKOP_NO_DESCRIPTOR_BUFFER keeps the feature out of vkCreateDevice.
    if (has(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)) {
        sc.descriptor_buffer.available = true;
        if (!descriptor_buffer_disabled()) {
            fc.add<VkPhysicalDeviceDescriptorBufferFeaturesEXT>(
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
                VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME,
                [this](const auto &q, auto &e) {
                    shader_caps_.descriptor_buffer.supported =
                        q.descriptorBuffer != VK_FALSE;
                    e.descriptorBuffer =
                        q.descriptorBuffer && m_support_buffer_device_address_;
                    shader_caps_.descriptor_buffer.enabled = e.descriptorBuffer;
                    m_support_descriptor_buffer_ = e.descriptorBuffer;
                    return any(e.descriptorBuffer);
                });
        }
    }
#endif
}

// Shared by the 1.2 core struct and the pre-1.2 EXT struct: same field names.
// The engine's UAB layouts put the binding flag on every descriptor in the
// set, including the image bindings SplitImage/Conv2dImage use, so the bit is
// enabled per type the driver reports; flagging a type whose feature was not
// enabled is invalid usage.
template <typename T>
void VulkanDevice::pickDescriptorIndexing(const T &q, T &e) {
    recordCap(shader_caps_.descriptor_indexing,
              q.descriptorBindingStorageBufferUpdateAfterBind);
    recordCap(shader_caps_.descriptor_partially_bound,
              q.descriptorBindingPartiallyBound);
    e.descriptorBindingStorageBufferUpdateAfterBind =
        q.descriptorBindingStorageBufferUpdateAfterBind;
    e.descriptorBindingStorageImageUpdateAfterBind =
        q.descriptorBindingStorageImageUpdateAfterBind;
    e.descriptorBindingSampledImageUpdateAfterBind =
        q.descriptorBindingSampledImageUpdateAfterBind;
    e.descriptorBindingUniformBufferUpdateAfterBind =
        q.descriptorBindingUniformBufferUpdateAfterBind;
    e.descriptorBindingPartiallyBound = q.descriptorBindingPartiallyBound;
    m_uab_storage_buffer_ = q.descriptorBindingStorageBufferUpdateAfterBind;
    m_uab_storage_image_ = q.descriptorBindingStorageImageUpdateAfterBind;
    m_uab_sampled_image_ = q.descriptorBindingSampledImageUpdateAfterBind;
    m_uab_uniform_buffer_ = q.descriptorBindingUniformBufferUpdateAfterBind;
    m_support_descriptor_update_after_bind_ = m_uab_storage_buffer_;
    m_support_descriptor_partially_bound_ = q.descriptorBindingPartiallyBound;
}

void VulkanDevice::dumpShaderCapabilities() const {
    const char *env = std::getenv("VKOP_DEVCAPS");
    if (!env || std::strcmp(env, "1") != 0) {
        return;
    }
    auto yes_no = [](bool b) { return b ? "yes" : "no"; };
    auto pr = [&](const char *name, const DeviceCap &c) {
        if (!c.available) {
            // Nothing was queried: the extension did not enumerate and the
            // feature is not core here, so "no" would be a lie.
            std::fprintf(stderr, "[devcaps] %-30s %s\n", name, "not queried");
            return;
        }
        std::fprintf(stderr, "[devcaps] %-30s driver=%-4s device=%-4s\n", name,
                     yes_no(c.supported), yes_no(c.enabled));
    };
    const ShaderCapabilities &c = shader_caps_;
    const core::DeviceTraits &t = device_traits_;
    std::fprintf(stderr, "[devcaps] device=%s\n", deviceName_.c_str());
    std::fprintf(stderr, "[devcaps] vendor=0x%x device=0x%x driver_id=%u\n",
                 t.vendor_id, t.device_id, t.driver_id);
    std::fprintf(stderr,
                 "[devcaps] coopmat=%s fp16_8x8x16=%s fp16_16x16x16=%s "
                 "sint8_8x8x32=%s sint8_16x16x32=%s subgroup_arith=%s "
                 "subgroup_size=%u\n",
                 yes_no(t.coopmat), yes_no(t.coopmat_fp16_8x8x16),
                 yes_no(t.coopmat_fp16_16x16x16),
                 yes_no(t.coopmat_sint8_8x8x32),
                 yes_no(t.coopmat_sint8_16x16x32),
                 yes_no(t.subgroup_arithmetic), t.subgroup_size);
    std::fprintf(stderr,
                 "[devcaps] nv_coopmat=%s nv_coopmat_fp16_16x16x16=%s "
                 "nv_coopmat_sint8_16x16x32=%s nv_stages=0x%x backend=%s\n",
                 yes_no(t.coopmat_nv),
                 yes_no(t.coopmat_nv_fp16_16x16x16),
                 yes_no(t.coopmat_nv_sint8_16x16x32),
                 m_nv_coopmat_supported_stages_,
                 t.coopmat_nv ? "nv" : "khr");
    // The resolved class, next to the facts it is derived from: the W8A8
    // crossover (coop_i8_min_m) and every other profile number are chosen
    // per class, so "which row did this device take" is the first thing a
    // surprising route needs answered. Reading only the sint8_8x8x32 bit is
    // how a device that lists 16x16x32 instead was once misread as having no
    // SINT8 MMA at all.
    const core::DeviceProfile &prof = core::device_profile_for(t);
    std::fprintf(stderr,
                 "[devcaps] matmul_profile=%s coop_i8_min_m=%d "
                 "coop_shared_stride_align=%d byte_min_m=%d fp16_min_m=%d "
                 "ksplit_floor=%d\n",
                 prof.name.c_str(), prof.coop_i8_min_m,
                 prof.coop_shared_stride_align, prof.byte_min_m,
                 prof.fp16_min_m, prof.ksplit_floor);
    pr("shader_float16", c.shader_float16);
    pr("shader_int8", c.shader_int8);
    pr("storage_buffer_16bit", c.storage_buffer_16bit);
    pr("storage_buffer_8bit", c.storage_buffer_8bit);
    pr("uniform_storage_buffer_8bit", c.uniform_storage_8bit);
    pr("f32_global_atomic_add", c.f32_global_atomic_add);
    pr("f32_shared_atomic_add", c.f32_shared_atomic_add);
    pr("f16x2_global_atomic_add", c.f16x2_global_atomic_add);
    pr("subgroup_rotate", c.subgroup_rotate);
    pr("subgroup_rotate_clustered", c.subgroup_rotate_clustered);
    pr("wmem_explicit_layout", c.wmem_explicit_layout);
    pr("wmem_explicit_scalar_block", c.wmem_explicit_scalar_block);
    pr("wmem_explicit_8bit_access", c.wmem_explicit_8bit_access);
    pr("wmem_explicit_16bit_access", c.wmem_explicit_16bit_access);
    pr("zero_init_wmem", c.zero_init_wmem);
    pr("descriptor_indexing", c.descriptor_indexing);
    pr("descriptor_partially_bound", c.descriptor_partially_bound);
    pr("descriptor_buffer", c.descriptor_buffer);
    pr("device_generated_commands", c.device_generated_commands);
    if (c.device_generated_commands.available) {
        std::fprintf(stderr,
                     "[devcaps] %-30s max_seq=%u tokens=%u token_off=%u "
                     "stride=%u pipelines=%u shader_obj=%u stages=0x%x "
                     "pipe_stages=0x%x shader_stages=0x%x modes=0x%x "
                     "dyn_layout=%d tf=%d mdi=%d\n",
                     "dgc_facts", m_dgc_info_.maxSequenceCount,
                     m_dgc_info_.maxTokenCount, m_dgc_info_.maxTokenOffset,
                     m_dgc_info_.maxIndirectStride,
                     m_dgc_info_.maxPipelineCount,
                     m_dgc_info_.maxShaderObjectCount,
                     m_dgc_info_.supportedStages,
                     m_dgc_info_.supportedPipelineBindingStages,
                     m_dgc_info_.supportedShaderBindingStages,
                     m_dgc_info_.supportedInputModes,
                     m_dgc_info_.dynamicGeneratedPipelineLayout ? 1 : 0,
                     m_dgc_info_.transformFeedback ? 1 : 0,
                     m_dgc_info_.multiDrawIndirectCount ? 1 : 0);
    }
    pr("shader_float8", c.shader_float8);
    pr("shader_float8_coopmat", c.shader_float8_coopmat);
    pr("shader_bfloat16", c.shader_bfloat16);
    pr("shader_bfloat16_coopmat", c.shader_bfloat16_coopmat);
    pr("vulkan_memory_model", c.vulkan_memory_model);
    pr("integer_dot_product", c.integer_dot_product);
    pr("cooperative_vector", c.cooperative_vector);
    pr("cooperative_vector_training", c.cooperative_vector_training);
    pr("cm2_tensor_addressing", c.cm2_tensor_addressing);
    pr("cm2_workgroup_scope", c.cm2_workgroup_scope);
    // The three maintenance1 fragment bits the Attention kernel needs, plus
    // the ANDED verdict the selector actually reads. Printed individually so
    // "why did the fragment route refuse" is answerable: a device with the
    // extension and reductions but no conversions is the interesting case
    // (cm2 cannot substitute for that bit).
    pr("m1_reductions", c.m1_reductions);
    pr("m1_per_element", c.m1_per_element);
    pr("m1_conversions", c.m1_conversions);
    std::fprintf(stderr, "[devcaps] %-30s fragments=%s\n",
                 "m1_attention_gate", yes_no(is_support_cm1_fragments()));
    std::fprintf(stderr,
                 "[devcaps] %-30s max_wg=%u reserved_shared=%u B\n",
                 "cm2_facts", m_cm2_workgroup_scope_max_wg_,
                 m_cm2_workgroup_scope_reserved_smem_);
    std::fprintf(stderr,
                 "[devcaps] %-30s reported=%u budget=%u probed=%s\n",
                 "shared_memory", max_compute_shared_memory_,
                 shared_memory_budget_,
                 yes_no(shared_memory_probed_ && shared_memory_probe_ok_));
    // The geometry the cm2 kernel may be specialized to, as the traits the
    // selector gates on -- printed next to the facts so "why did the route
    // refuse" is answerable without a debugger.
    std::fprintf(stderr,
                 "[devcaps] %-30s M%%%u N%%%u K%%%u(int8)/%u(fp16) "
                 "max_dim=%u wg=%u int8=%s fp16=%s\n",
                 "cm2_geometry", t.coopmat2_flex_m, t.coopmat2_flex_n,
                 t.coopmat2_flex_k, t.coopmat2_flex_k_f16,
                 t.coopmat2_flex_max_dim, t.coopmat2_flex_wg,
                 t.coopmat2_int8_geometry ? "yes" : "no",
                 t.coopmat2_fp16_geometry ? "yes" : "no");
    // The profile's cm2 arms: this is what the selector and ops/MatMul both
    // read, so printing it here settles "did the flag take effect?" without a
    // debugger. A class that has not measured the route reads "no" for both.
    std::fprintf(stderr, "[devcaps] %-30s f16_auto=%s i8_auto=%s\n",
                 "cm2_profile", prof.coop_f16_cm2_auto ? "yes" : "no",
                 prof.coop_i8_cm2_auto ? "yes" : "no");
#ifdef VK_NV_cooperative_vector
    std::fprintf(stderr,
                 "[devcaps] %-30s stages=0x%x components=%u combos=%zu "
                 "via_icd=%s fp16=%s fp8_e4m3=%s\n",
                 "coopvec_facts", m_coopvec_supported_stages_,
                 m_coopvec_max_components_, coopvecProps_.size(),
                 yes_no(m_coopvec_via_icd_), yes_no(t.coopvec_fp16),
                 yes_no(supports_coopvec_types(VK_COMPONENT_TYPE_FLOAT16_KHR,
                                               VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT,
                                               VK_COMPONENT_TYPE_FLOAT16_KHR,
                                               VK_COMPONENT_TYPE_FLOAT16_KHR)));
#endif
    // The packed 4x8 answer is a property, and it is the one that decides
    // whether a dot() route is worth taking -- a feature bit alone would say
    // "yes" to a kernel the driver expands into shifts.
#ifdef VK_KHR_shader_integer_dot_product
    std::fprintf(
        stderr, "[devcaps] %-30s packed_signed=%s (8bit_signed=%s) feature=%s\n",
        "dot_product_accel", yes_no(m_dot_product_packed_signed_),
        yes_no(m_dot_product_props_.integerDotProduct8BitSignedAccelerated !=
               VK_FALSE),
        yes_no(c.integer_dot_product.enabled));
#else
    std::fprintf(stderr, "[devcaps] %-30s packed_signed=no (headers lack "
                         "VK_KHR_shader_integer_dot_product)\n",
                 "dot_product_accel");
#endif
    const bool images = is_support_images();
    if (images || image_unsupported_reason_.empty()) {
        std::fprintf(stderr, "[devcaps] %-30s %s\n", "images", yes_no(images));
    } else {
        std::fprintf(stderr, "[devcaps] %-30s no (%s)\n", "images",
                     image_unsupported_reason_.c_str());
    }
    std::fflush(stderr);
}

// ---------------------------------------------------------------------------
// Logical device
// ---------------------------------------------------------------------------

bool VulkanDevice::createLogicalDevice(
    const VkPhysicalDeviceProperties &deviceProperties) {
    if (findComputeQueueFamily() == 0) {
        LOG_ERROR("Failed to find a suitable compute queue family!");
        return false;
    }

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physicalDevice_, nullptr, &ext_count,
                                         nullptr);
    std::vector<VkExtensionProperties> ext_properties(ext_count);
    vkEnumerateDeviceExtensionProperties(physicalDevice_, nullptr, &ext_count,
                                         ext_properties.data());
    std::set<std::string> extensions;
    for (const auto &ext : ext_properties) {
        extensions.insert(ext.extensionName);
        LOG_INFO("device extension %s", ext.extensionName);
    }

    // shaderInt64 lives in the Vulkan 1.0 core feature set, not in any
    // feature2 struct, so it goes through pEnabledFeatures. Needed by kernels
    // that do 64-bit integer ARITHMETIC; byte movers over ivec2 do not.
    VkPhysicalDeviceFeatures device_features = {};
    vkGetPhysicalDeviceFeatures(physicalDevice_, &device_features);
    VkPhysicalDeviceFeatures enabled_core_features = {};
    enabled_core_features.shaderInt64 = device_features.shaderInt64;
    shader_caps_.shader_int64.available = true;
    recordCap(shader_caps_.shader_int64, device_features.shaderInt64);

    // The version every gate compares against is the one the application may
    // legally use, min(instance apiVersion, device apiVersion). A driver can
    // advertise a newer apiVersion than the VkInstance was created with
    // (NVIDIA 595 reports 1.4.329 through an instance created at 1.3.275);
    // gating on the device value there would pick a core struct that cannot
    // legally be used and drop the EXT path that can.
    const uint32_t api_version =
        std::min(deviceProperties.apiVersion,
                 VulkanInstance::getVulkanInstance().apiVersion());

    FeatureChain features;
    addFeatureProbes(features, api_version, extensions);
    features.query(physicalDevice_);
    std::vector<const char *> enabled_extensions;
    void *enable_chain = features.enable(enabled_extensions);

    // Extensions with no feature struct of their own.
    // - swapchain: an old path gated it on geometryShader, excluding Intel ARL.
    // - external_memory_host: makes VulkanBuffer's host-import ctor legal;
    //   the alignment comes from getProperties().
    const char *plain_extensions[] = {
#ifdef VK_EXT_tooling_info
        VK_EXT_TOOLING_INFO_EXTENSION_NAME,
#endif
#ifdef VK_KHR_shader_non_semantic_info
        VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME,
#endif
#ifdef VK_KHR_swapchain
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
#endif
#ifdef VK_EXT_external_memory_host
        VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
#endif
#ifdef __APPLE__
        // MoltenVK: MTLDevice/MTLBuffer/MTLSharedEvent export for the Metal 4
        // tensor-op kernels (core/MetalBridge). Literal: the macro needs
        // VK_USE_PLATFORM_METAL_EXT.
        "VK_EXT_metal_objects",
#endif
#ifdef VK_EXT_memory_budget
        // Lets VMA track real heap usage/budget (it is only legal to ask VMA
        // for that once the extension is enabled on the device).
        VK_EXT_MEMORY_BUDGET_EXTENSION_NAME,
#endif
    };
    for (const char *name : plain_extensions) {
        if (extensions.count(name) > 0) {
            enabled_extensions.push_back(name);
        }
    }
#ifdef VK_NVX_binary_import
    // NVX binary import has no feature struct, so it is enabled like a plain
    // extension -- but only when it is the API core/CudaBridge will use, i.e.
    // when the modern NV extension (which does carry a feature bit) is not
    // present. That bit was resolved by features.enable() above.
    if (m_support_cu_binary_import_ && !m_support_cuda_kernel_launch_ &&
        std::getenv("VKOP_NO_CUDA_LAUNCH") == nullptr) {
        enabled_extensions.push_back(VK_NVX_BINARY_IMPORT_EXTENSION_NAME);
    }
#endif
#ifdef VK_EXT_memory_budget
    m_support_memory_budget_ =
        extensions.count(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) > 0;
#endif
#ifdef VK_EXT_external_memory_host
    m_support_host_import_ =
        extensions.count(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) > 0;
    if (m_support_host_import_) {
        LOG_INFO("host import alignment %u", m_host_import_alignment_);
    }
#endif
    // dmabuf export for the libcuda fallback: BOTH the memory and the
    // semaphore fd extensions, so a buffer and a timeline can cross to a CUDA
    // context. Plain extensions (no feature struct of their own).
#ifdef VK_KHR_external_memory_fd
    if (extensions.count(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) > 0 &&
        extensions.count(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME) > 0)
        m_external_memory_fd_ok = true;
#endif
#ifdef VK_KHR_external_semaphore_fd
    if (extensions.count(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME) > 0 &&
        extensions.count(VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME) > 0)
        m_external_semaphore_fd_ok = true;
#endif
    m_support_external_fd_ = m_external_memory_fd_ok && m_external_semaphore_fd_ok;
    if (m_support_external_fd_) {
#ifdef VK_KHR_external_memory_fd
        enabled_extensions.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        enabled_extensions.push_back(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME);
#endif
#ifdef VK_KHR_external_semaphore_fd
        enabled_extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
        enabled_extensions.push_back(
            VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME);
#endif
    }
    // Can a TIMELINE semaphore be exported as an opaque fd? The plain
    // extension check above only says the entry points exist. On Linux a
    // Vulkan timeline semaphore export is reported through the external
    // semaphore properties query (VkPhysicalDeviceExternalSemaphoreInfo with
    // VkSemaphoreTypeCreateInfo chained). This is what the async libcuda
    // handoff (core/CudaBridge) relies on: a Vulkan segment signals an
    // exportable timeline, CUDA imports it, and the CUDA stream signals a
    // bridge-owned timeline Vulkan waits on. A driver that reports the
    // extension but cannot export timeline semaphores keeps the host-wait
    // path.
    m_support_external_timeline_sem_ = false;
    if (m_support_external_fd_ && m_support_timeline_semaphore_ &&
        (std::getenv("VKOP_CUDA_FALLBACK") != nullptr ||
         std::getenv("VKOP_CUDA_TCGEN05") != nullptr ||
         std::getenv("VKOP_CUDA_WGMMA") != nullptr ||
         std::getenv("VKOP_CUDA_EXPORTABLE") != nullptr)) {
        auto get_props = reinterpret_cast<
            PFN_vkGetPhysicalDeviceExternalSemaphoreProperties>(
            VulkanLib::getVulkanLib().get_proc_address(
                "vkGetPhysicalDeviceExternalSemaphoreProperties"));
        if (!get_props) {
            get_props = reinterpret_cast<
                PFN_vkGetPhysicalDeviceExternalSemaphoreProperties>(
                VulkanLib::getVulkanLib().get_proc_address(
                    "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR"));
        }
        if (get_props) {
            VkSemaphoreTypeCreateInfo timeline{};
            timeline.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
            timeline.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            VkPhysicalDeviceExternalSemaphoreInfo info{};
            info.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO;
            info.pNext = &timeline;
            info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
            VkExternalSemaphoreProperties props{};
            props.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
            get_props(physicalDevice_, &info, &props);
            m_support_external_timeline_sem_ =
                (props.externalSemaphoreFeatures &
                 VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) != 0;
        }
    }
    LOG_INFO("external fd export %s available",
             m_support_external_fd_ ? "is" : "is not");
    LOG_INFO("external timeline semaphore export %s available",
             m_support_external_timeline_sem_ ? "is" : "is not");
    // Only the arms that import a buffer's dmabuf into another API ask every
    // allocation to be dmabuf-exportable. That is a real (small) cost on every
    // buffer, so it stays off unless requested.
    // VKOP_CUDA_EXPORTABLE=1 forces it independently, to measure what the
    // exportable allocation itself costs a plain Vulkan route (the fallback
    // otherwise conflates that with the dmabuf-import read penalty).
    //
    // VKOP_CUDA_TCGEN05 and VKOP_CUDA_WGMMA belong in this list for the same
    // reason VKOP_CUDA_FALLBACK does: those routes import A/B/D by dmabuf and
    // decline when allocate_exportable() is false. Leaving them out made each
    // a switch that could not turn the route on by itself -- it silently
    // required a second env var, exactly the hidden-dependency trap the
    // route's own gate comment warns about.
    m_allocate_exportable_ =
        m_support_external_fd_ &&
        (std::getenv("VKOP_CUDA_FALLBACK") != nullptr ||
         std::getenv("VKOP_CUDA_TCGEN05") != nullptr ||
         std::getenv("VKOP_CUDA_WGMMA") != nullptr ||
         std::getenv("VKOP_CUDA_EXPORTABLE") != nullptr);
    // Choose the export handle type by what the driver actually reports, not
    // by the extension list. VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
    // needs VK_EXT_external_memory_dma_buf (absent on Ada/b3: the extension
    // is not enumerated and vkGetPhysicalDeviceExternalBufferProperties
    // returns features=0), whereas OPAQUE_FD is always exportable through
    // VK_KHR_external_memory_fd and libcuda's VMM import accepts it. Probe
    // DMA_BUF first so Thor keeps its existing handle type; fall back to
    // OPAQUE_FD only when the driver says DMA_BUF is not exportable.
    m_external_memory_handle_type_ = 0;
    if (m_allocate_exportable_) {
        auto get_buf_props = reinterpret_cast<
            PFN_vkGetPhysicalDeviceExternalBufferProperties>(
            VulkanLib::getVulkanLib().get_proc_address(
                "vkGetPhysicalDeviceExternalBufferProperties"));
        if (!get_buf_props) {
            get_buf_props = reinterpret_cast<
                PFN_vkGetPhysicalDeviceExternalBufferProperties>(
                VulkanLib::getVulkanLib().get_proc_address(
                    "vkGetPhysicalDeviceExternalBufferPropertiesKHR"));
        }
        uint32_t dma_ok = 0, opaque_ok = 0;
        if (get_buf_props) {
            for (int pass = 0; pass < 2; ++pass) {
                VkPhysicalDeviceExternalBufferInfo info{};
                info.sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
                info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
                info.handleType =
                    pass == 0
                        ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                        : VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
                VkExternalBufferProperties props{};
                props.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
                get_buf_props(physicalDevice_, &info, &props);
                const VkExternalMemoryFeatureFlags f =
                    props.externalMemoryProperties.externalMemoryFeatures;
                if ((pass == 0 &&
                     (f & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) != 0) ||
                    (pass == 1 &&
                     (f & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) != 0))
                    (pass == 0 ? dma_ok : opaque_ok) = 1;
            }
        } else {
            // Old loader without the query: keep the historical DMA_BUF choice.
            dma_ok = 1;
        }
        m_external_memory_handle_type_ =
            dma_ok ? (uint32_t)VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                   : opaque_ok
                         ? (uint32_t)VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                         : 0;
        if (m_external_memory_handle_type_ == 0)
            m_allocate_exportable_ = false;
    }
    LOG_INFO("exportable buffer handle type %s",
             m_external_memory_handle_type_ ==
                     (uint32_t)VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                 ? "DMA_BUF"
                 : m_external_memory_handle_type_ ==
                           (uint32_t)VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                       ? "OPAQUE_FD"
                       : "none");
    LOG_INFO("timeline semaphore %s supported",
             (m_support_timeline_semaphore_ ? "is" : "not"));
    LOG_INFO("host image copy %s supported",
             (m_support_host_image_copy_ ? "is" : "not"));
    LOG_INFO("update after bind %s supported",
             (m_support_descriptor_update_after_bind_ ? "is" : "not"));
    for (const char *e : enabled_extensions) {
        (void)e;
        LOG_INFO("enabled extension: %s", e);
    }

    std::vector<std::vector<float>> queue_priority;
    auto queue_create_info = setupQueueCreateInfo(queue_priority);
    VkDeviceCreateInfo create_info = {};
    create_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    create_info.pNext = enable_chain;
    create_info.pEnabledFeatures = &enabled_core_features;
    create_info.queueCreateInfoCount =
        static_cast<uint32_t>(queue_create_info.size());
    create_info.pQueueCreateInfos = queue_create_info.data();
    create_info.enabledExtensionCount =
        static_cast<uint32_t>(enabled_extensions.size());
    create_info.ppEnabledExtensionNames = enabled_extensions.data();

    VkResult ret =
        vkCreateDevice(physicalDevice_, &create_info, nullptr, &logicalDevice_);
    if (ret != VK_SUCCESS) {
        LOG_ERROR("Failed to create logical device! ret=%d", ret);
        return false;
    }
    VulkanDebug::set_device(logicalDevice_);

    if (m_support_host_image_copy_ && !probeHostImageCopy()) {
        m_support_host_image_copy_ = false;
        LOG_WARN("host image copy unusable for OPTIMAL images on this "
                 "driver, falling back to staged copies");
    }

    auto get_queues = [this](const std::vector<QueueFamily> &families,
                             std::vector<std::shared_ptr<VulkanQueue>> &out,
                             uint32_t per_family) {
        for (const auto &[qidx, count, flags] : families) {
            (void)flags;
            const uint32_t n =
                per_family == 0 ? queuesPerFamily(count)
                                : std::min(per_family, count);
            for (uint32_t i = 0; i < n; i++) {
                VkQueue queue;
                vkGetDeviceQueue(logicalDevice_, qidx, i, &queue);
                out.emplace_back(std::make_shared<VulkanQueue>(qidx, queue));
            }
        }
    };
    get_queues(computeQueueIdxs_, computeQueues_, 0);
    get_queues(graphicsQueueIdxs_, graphicsQueues_, 0);
    // Exactly one transfer queue, matching setupQueueCreateInfo's request.
    get_queues(transferQueueIdxs_, transferQueues_, 1);

    // The transfer path needs timeline semaphores (core in Vulkan 1.2): the
    // empty wait-submit that orders compute behind a transfer copy is built
    // from one, and vkWaitSemaphores is the host wait. Without either, drop the
    // transfer family entirely so every caller takes the compute-queue path.
    bool transfer_ok = !transferQueues_.empty() && m_support_timeline_semaphore_;
#ifdef VK_VERSION_1_2
    transfer_ok = transfer_ok && (api_version >= VK_API_VERSION_1_2);
#else
    transfer_ok = false;
#endif
    if (!transfer_ok) {
        if (!transferQueues_.empty()) {
            LOG_WARN("dedicated transfer family present but timeline semaphores "
                     "are unavailable; copies stay on the compute queue");
        }
        transferQueues_.clear();
        transferQueueIdxs_.clear();
    } else {
        buffer_sharing_families_.push_back(std::get<0>(computeQueueIdxs_[0]));
        buffer_sharing_families_.push_back(transfer_queue_family_index());
        std::sort(buffer_sharing_families_.begin(),
                  buffer_sharing_families_.end());
        buffer_sharing_families_.erase(
            std::unique(buffer_sharing_families_.begin(),
                        buffer_sharing_families_.end()),
            buffer_sharing_families_.end());
        LOG_INFO("transfer queue family %u enabled; buffers shared across %zu "
                 "families",
                 transfer_queue_family_index(),
                 buffer_sharing_families_.size());
    }

    std::lock_guard<std::mutex> lock(device_registry_mutex());
    device_registry()[logicalDevice_] = this;
    return true;
}

// Some drivers advertise host image copy yet cannot use it:
// - an empty memory-type mask for OPTIMAL images with HOST_TRANSFER usage
//   (Windows, NVIDIA Pascal), which makes every such image unallocatable;
// - NVIDIA 595 on Ada answers VK_ERROR_EXTENSION_NOT_PRESENT to
//   vkTransitionImageLayout on a device created through this engine, though
//   the extension and feature are both enabled.
// Probe one representative image through both steps instead of trusting the
// advertised bit; VulkanImage only asserts on a failing transition.
bool VulkanDevice::probeHostImageCopy() {
    VkImageCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    info.extent = {64, 640, 1};
    info.mipLevels = 1;
    info.arrayLayers = 2;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                 VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage image = VK_NULL_HANDLE;
    if (vkCreateImage(logicalDevice_, &info, nullptr, &image) != VK_SUCCESS) {
        return false;
    }

    VkImageMemoryRequirementsInfo2 req_info = {};
    req_info.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2;
    req_info.image = image;
    VkMemoryRequirements2 req = {};
    req.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    vkGetImageMemoryRequirements2(logicalDevice_, &req_info, &req);
    bool usable = req.memoryRequirements.memoryTypeBits != 0;

    // Bind a real allocation first. An image may only be touched once its
    // memory is bound completely and contiguously
    // (VUID-VkHostImageLayoutTransitionInfoEXT-image-01932), and the transition
    // below is the very call that would fault on a driver strict enough to
    // enforce it -- which is also why the probe must bind: skipping it would
    // turn "can this device transition?" into "does this driver tolerate an
    // unbound image?", and a device that answers the latter with
    // VK_ERROR_DEVICE_LOST fails the whole run instead of this probe.
    VkDeviceMemory mem = VK_NULL_HANDLE;
    const int32_t mem_type =
        usable ? findMemoryType(req.memoryRequirements.memoryTypeBits, 0) : -1;
    if (usable && mem_type >= 0) {
        VkMemoryAllocateInfo alloc = {};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.memoryRequirements.size;
        alloc.memoryTypeIndex = static_cast<uint32_t>(mem_type);
        if (vkAllocateMemory(logicalDevice_, &alloc, nullptr, &mem) !=
            VK_SUCCESS) {
            mem = VK_NULL_HANDLE;
        }
    }
    usable = usable && mem != VK_NULL_HANDLE &&
             vkBindImageMemory(logicalDevice_, image, mem, 0) == VK_SUCCESS;

#ifdef VK_EXT_host_image_copy
    if (usable) {
        auto instance = VulkanInstance::getVulkanInstance().getInstance();
        auto transition = reinterpret_cast<PFN_vkTransitionImageLayoutEXT>(
            vkGetInstanceProcAddr(instance, "vkTransitionImageLayout"));
        if (!transition) {
            transition = reinterpret_cast<PFN_vkTransitionImageLayoutEXT>(
                vkGetInstanceProcAddr(instance, "vkTransitionImageLayoutEXT"));
        }
        VkHostImageLayoutTransitionInfoEXT t = {};
        t.sType = VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO_EXT;
        t.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        t.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        t.image = image;
        t.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        t.subresourceRange.levelCount = 1;
        t.subresourceRange.layerCount = 2;
        usable = transition != nullptr &&
                 transition(logicalDevice_, 1, &t) == VK_SUCCESS;
    }
#endif
    vkDestroyImage(logicalDevice_, image, nullptr);
    if (mem != VK_NULL_HANDLE) {
        vkFreeMemory(logicalDevice_, mem, nullptr);
    }
    return usable;
}

std::vector<VkDeviceQueueCreateInfo> VulkanDevice::setupQueueCreateInfo(
    std::vector<std::vector<float>> &queue_priority) {
    // (family, queue count) pairs: the compute family gets up to kInflight
    // queues (dual lanes on one family), the optional transfer family gets one.
    // Everything requested here must be fetched in exactly this quantity by
    // get_queues below -- asking for 1 and fetching 2 is invalid usage.
    std::vector<std::pair<uint32_t, uint32_t>> want;
    for (const auto &[qidx, count, flags] : computeQueueIdxs_) {
        (void)flags;
        LOG_INFO("queue count %d", count);
        want.emplace_back(qidx, queuesPerFamily(count));
    }
    for (const auto &[qidx, count, flags] : transferQueueIdxs_) {
        (void)count;
        (void)flags;
        want.emplace_back(qidx, 1u);
    }

    std::vector<VkDeviceQueueCreateInfo> infos(want.size());
    queue_priority.resize(want.size());
    for (size_t i = 0; i < want.size(); i++) {
        // Multiple queues per family for pipeline parallelism.
        queue_priority[i].assign(want[i].second, 1.0F);
        infos[i].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        infos[i].queueFamilyIndex = want[i].first;
        infos[i].queueCount = static_cast<uint32_t>(queue_priority[i].size());
        infos[i].pQueuePriorities = queue_priority[i].data();
    }
    return infos;
}

// ---------------------------------------------------------------------------
// Buffer device address / descriptor buffer
// ---------------------------------------------------------------------------

void VulkanDevice::initBufferDeviceAddress() {
    if (!m_support_buffer_device_address_) {
        return;
    }
    // The core symbol is the 1.2 entry point; a 1.1 driver with only
    // VK_KHR_buffer_device_address exports the KHR alias instead. Device-level
    // commands must be queried through vkGetDeviceProcAddr: on Android 13's
    // libvulkan.so the global dlsym entry point is a trampoline whose device
    // dispatch slot (offset 0x508) is not populated until the device proc
    // addr has resolved it, so calling the dlsym pointer SIGSEGVs at pc 0.
    auto load = [this](const char *name) {
        return vkGetDeviceProcAddr(logicalDevice_, name);
    };
    auto fn = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
        load("vkGetBufferDeviceAddress"));
    if (!fn) {
        fn = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
            load("vkGetBufferDeviceAddressKHR"));
    }
    if (!fn) {
        m_support_buffer_device_address_ = false;
        LOG_WARN("buffer device address enabled but no entry point resolved; "
                 "falling back to descriptors");
        return;
    }
    get_buffer_device_address_fn_ = fn;
    if (!probeBufferDeviceAddress()) {
        get_buffer_device_address_fn_ = nullptr;
        m_support_buffer_device_address_ = false;
        LOG_WARN("buffer device address probe failed; falling back to "
                 "descriptors");
    }
}

bool VulkanDevice::probeBufferDeviceAddress() {
    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = 64;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (vkCreateBuffer(logicalDevice_, &buffer_info, nullptr, &buffer) !=
        VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(logicalDevice_, buffer, &requirements);
    // Prefer DEVICE_LOCAL, but any type that accepts the allocation proves the
    // flag/usage combination is valid on this driver.
    int32_t type = findMemoryType(requirements.memoryTypeBits,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type < 0) {
        type = findMemoryType(requirements.memoryTypeBits, 0);
    }
    if (type < 0) {
        vkDestroyBuffer(logicalDevice_, buffer, nullptr);
        return false;
    }

    VkMemoryAllocateFlagsInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo allocate_info{};
    allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate_info.pNext = &flags_info;
    allocate_info.allocationSize = requirements.size;
    allocate_info.memoryTypeIndex = static_cast<uint32_t>(type);

    VkDeviceMemory memory = VK_NULL_HANDLE;
    bool ok = vkAllocateMemory(logicalDevice_, &allocate_info, nullptr,
                               &memory) == VK_SUCCESS &&
              vkBindBufferMemory(logicalDevice_, buffer, memory, 0) ==
                  VK_SUCCESS;
    if (ok) {
        VkBufferDeviceAddressInfo address_info{};
        address_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        address_info.buffer = buffer;
        // Nonzero is the compatibility gate. Concrete alignment is a
        // per-shader buffer_reference_align contract, checked where a BDA
        // variant is selected.
        ok = get_buffer_device_address_fn_(logicalDevice_, &address_info) != 0;
    }
    if (memory != VK_NULL_HANDLE) {
        vkFreeMemory(logicalDevice_, memory, nullptr);
    }
    vkDestroyBuffer(logicalDevice_, buffer, nullptr);
    return ok;
}

VkDeviceAddress VulkanDevice::getBufferDeviceAddress(VkBuffer buffer) const {
    if (!m_support_buffer_device_address_ ||
        get_buffer_device_address_fn_ == nullptr) {
        throw std::runtime_error(
            "vkop: buffer device address requested but the device does not "
            "support it (feature disabled, probe failed, or VKOP_NO_BDA)");
    }
    VkBufferDeviceAddressInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buffer;
    return get_buffer_device_address_fn_(logicalDevice_, &info);
}

// ---- VkBuffer -> device address cache -------------------------------------
// A buffer's device address is constant for its lifetime, but the Vulkan
// handle is NOT: destroying a buffer frees its handle value, and a later
// vkCreateBuffer can hand the same value back with a different address.
// A process-wide generation counter bumped on every destroy invalidates all
// thread-local tables lazily (a table whose generation is stale is cleared on
// its next lookup), so a recycled handle can never return a stale address.
namespace {
std::atomic<uint64_t> g_buffer_destroy_generation{0};

struct BdaCache {
    uint64_t generation = 0;
    std::unordered_map<VkBuffer, VkDeviceAddress> map;
};
BdaCache &bda_cache() {
    static thread_local BdaCache c;
    return c;
}
} // namespace

void invalidate_buffer_address_cache() {
    g_buffer_destroy_generation.fetch_add(1, std::memory_order_release);
}

VkDeviceAddress
VulkanDevice::getBufferDeviceAddressCached(VkBuffer buffer) const {
    auto &c = bda_cache();
    const uint64_t gen =
        g_buffer_destroy_generation.load(std::memory_order_acquire);
    if (c.generation != gen) {
        c.map.clear();
        c.generation = gen;
    }
    auto it = c.map.find(buffer);
    if (it != c.map.end()) return it->second;
    const VkDeviceAddress addr = getBufferDeviceAddress(buffer);
    c.map.emplace(buffer, addr);
    return addr;
}

void VulkanDevice::initDescriptorBuffer() {
#ifdef VK_EXT_descriptor_buffer
    if (!m_support_descriptor_buffer_) {
        return;
    }
    // LOG_WARN compiles to nothing under NDEBUG, which would make `why` an
    // unused parameter and break the -Werror Release build.
    auto disable = [this]([[maybe_unused]] const char *why) {
        m_support_descriptor_buffer_ = false;
        shader_caps_.descriptor_buffer.enabled = false;
        LOG_WARN("VK_EXT_descriptor_buffer %s; falling back to descriptor "
                 "pools",
                 why);
    };
    if (descriptor_buffer_disabled() || !is_support_buffer_device_address()) {
        disable("enabled but BDA is unusable");
        return;
    }
    auto load = [this](const char *name) {
        return vkGetDeviceProcAddr(logicalDevice_, name);
    };
    auto &info = m_descriptor_buffer_info_;
    info.getLayoutSize = reinterpret_cast<PFN_vkGetDescriptorSetLayoutSizeEXT>(
        load("vkGetDescriptorSetLayoutSizeEXT"));
    info.getBindingOffset =
        reinterpret_cast<PFN_vkGetDescriptorSetLayoutBindingOffsetEXT>(
            load("vkGetDescriptorSetLayoutBindingOffsetEXT"));
    info.getDescriptor =
        reinterpret_cast<PFN_vkGetDescriptorEXT>(load("vkGetDescriptorEXT"));
    info.cmdBindBuffers = reinterpret_cast<PFN_vkCmdBindDescriptorBuffersEXT>(
        load("vkCmdBindDescriptorBuffersEXT"));
    info.cmdSetOffsets =
        reinterpret_cast<PFN_vkCmdSetDescriptorBufferOffsetsEXT>(
            load("vkCmdSetDescriptorBufferOffsetsEXT"));
    info.getBufferAddress = get_buffer_device_address_fn_;

    const auto &props = m_descriptor_buffer_props_;
    info.offsetAlignment =
        std::max<VkDeviceSize>(1, props.descriptorBufferOffsetAlignment);
    info.storageBufferSize = props.storageBufferDescriptorSize;
    info.uniformBufferSize = props.uniformBufferDescriptorSize;
    info.storageImageSize = props.storageImageDescriptorSize;
    info.sampledImageSize = props.sampledImageDescriptorSize;
    info.combinedImageSamplerSize = props.combinedImageSamplerDescriptorSize;
    info.storageTexelBufferSize = props.storageTexelBufferDescriptorSize;
    info.uniformTexelBufferSize = props.uniformTexelBufferDescriptorSize;

    if (!info.valid()) {
        disable("entry points or descriptor sizes missing");
        return;
    }
    // Whether the shared descriptor buffer can live in device-local memory
    // (UMA on an iGPU, BAR on a discrete GPU). This decides both the memory
    // flags and whether discrete devices enable the backend by default.
    m_descriptor_buffer_device_local_memory_ =
        findMemoryType(~0U, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) >= 0;
    LOG_INFO("descriptor buffer: offsetAlign %llu sb %llu ubo %llu img %llu "
             "sampled %llu cimg %llu",
             static_cast<unsigned long long>(info.offsetAlignment),
             static_cast<unsigned long long>(info.storageBufferSize),
             static_cast<unsigned long long>(info.uniformBufferSize),
             static_cast<unsigned long long>(info.storageImageSize),
             static_cast<unsigned long long>(info.sampledImageSize),
             static_cast<unsigned long long>(info.combinedImageSamplerSize));
#else
    m_support_descriptor_buffer_ = false;
#endif
}

bool VulkanDevice::is_support_device_generated_commands() const {
    return m_support_device_generated_commands_ &&
           device_generated_commands_requested();
}

void VulkanDevice::initDeviceGeneratedCommands() {
#ifdef VK_EXT_device_generated_commands
    if (!m_support_device_generated_commands_) {
        return;
    }
    // LOG_WARN compiles to nothing under NDEBUG; the attribute keeps `why`
    // used in Release -Werror builds.
    auto disable = [this]([[maybe_unused]] const char *why) {
        m_support_device_generated_commands_ = false;
        shader_caps_.device_generated_commands.enabled = false;
        LOG_WARN("VK_EXT_device_generated_commands %s; DGC disabled",
                 why);
    };
    if (!is_support_buffer_device_address()) {
        disable("enabled but BDA is unusable");
        return;
    }
    if (!m_support_maintenance5_) {
        // The layout needs VkPipelineCreateFlags2CreateInfoKHR (INDIRECT_BINDABLE
        // pipeline bit) and the preprocess buffer needs
        // VkBufferUsageFlags2CreateInfoKHR (PREPROCESS_BUFFER usage).
        disable("maintenance5 is not enabled");
        return;
    }
    auto load = [this](const char *name) {
        return vkGetDeviceProcAddr(logicalDevice_, name);
    };
    auto &info = m_dgc_info_;
    info.getMemoryRequirements =
        reinterpret_cast<PFN_vkGetGeneratedCommandsMemoryRequirementsEXT>(
            load("vkGetGeneratedCommandsMemoryRequirementsEXT"));
    info.createExecutionSet =
        reinterpret_cast<PFN_vkCreateIndirectExecutionSetEXT>(
            load("vkCreateIndirectExecutionSetEXT"));
    info.destroyExecutionSet =
        reinterpret_cast<PFN_vkDestroyIndirectExecutionSetEXT>(
            load("vkDestroyIndirectExecutionSetEXT"));
    info.updateExecutionSetPipeline =
        reinterpret_cast<PFN_vkUpdateIndirectExecutionSetPipelineEXT>(
            load("vkUpdateIndirectExecutionSetPipelineEXT"));
    info.createLayout = reinterpret_cast<PFN_vkCreateIndirectCommandsLayoutEXT>(
        load("vkCreateIndirectCommandsLayoutEXT"));
    info.destroyLayout =
        reinterpret_cast<PFN_vkDestroyIndirectCommandsLayoutEXT>(
            load("vkDestroyIndirectCommandsLayoutEXT"));
    info.cmdPreprocess = reinterpret_cast<PFN_vkCmdPreprocessGeneratedCommandsEXT>(
        load("vkCmdPreprocessGeneratedCommandsEXT"));
    info.cmdExecute = reinterpret_cast<PFN_vkCmdExecuteGeneratedCommandsEXT>(
        load("vkCmdExecuteGeneratedCommandsEXT"));

    if (!info.valid()) {
        disable("entry points missing");
        return;
    }
    if ((info.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0) {
        disable("compute is not an indirect-commands shader stage");
        return;
    }
    if ((info.supportedPipelineBindingStages &
         VK_SHADER_STAGE_COMPUTE_BIT) == 0) {
        disable("compute is not a pipeline-binding shader stage");
        return;
    }
    // The canonical layout is three tokens and a 144-byte stride, with the
    // dispatch token at byte offset 132. A device that cannot describe it has
    // no useful compute DGC path, so the gate stays false instead of failing
    // inside DgcBatch construction.
    if (info.maxSequenceCount == 0 || info.maxTokenCount < 3 ||
        info.maxTokenOffset < kDgcSequenceStride - 12 ||
        info.maxIndirectStride < kDgcSequenceStride ||
        info.maxPipelineCount < 1) {
        disable("limits cannot hold the 3-token/144-byte layout");
        return;
    }
    LOG_INFO("device generated commands: maxSequences %u tokens %u "
             "tokenOffset %u stride %u pipelines %u stages 0x%x "
             "pipelineBindingStages 0x%x dynamicLayout %s",
             info.maxSequenceCount, info.maxTokenCount, info.maxTokenOffset,
             info.maxIndirectStride, info.maxPipelineCount,
             info.supportedStages, info.supportedPipelineBindingStages,
             info.dynamicGeneratedPipelineLayout ? "yes" : "no");
#else
    m_support_device_generated_commands_ = false;
#endif
}

std::shared_ptr<DescriptorBufferPool> VulkanDevice::descriptor_buffer_pool() {
    if (!m_support_descriptor_buffer_) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(descriptor_buffer_pool_mutex_);
    if (descriptor_buffer_pool_) {
        return descriptor_buffer_pool_;
    }

    // Descriptor memory is host-written but GPU-fetched. Prefer a
    // DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT type (the UMA memory type on an
    // iGPU, BAR on a discrete GPU); b3's decode lost ~2.4 ms/round (~8.6%)
    // when the descriptors lived in system RAM and were fetched over PCIe.
    VkMemoryPropertyFlags memory_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (m_descriptor_buffer_device_local_memory_) {
        memory_flags |= VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    }

    size_t pool_mb = 32;
    if (const char *env = std::getenv("VKOP_DESCRIPTOR_BUFFER_POOL_MB")) {
        const int v = std::atoi(env);
        if (v > 0) {
            pool_mb = static_cast<size_t>(v);
        }
    }
    // VulkanBuffer needs a shared_ptr to the device; the real owner (Runtime /
    // the test fixture) outlives every pipeline, exactly like the raw VkDevice
    // handle VulkanBasePipeline already holds.
    std::shared_ptr<VulkanDevice> self(this, [](VulkanDevice *) {});
    auto pool = DescriptorBufferPool::create(
        self, &m_descriptor_buffer_info_, memory_flags,
        static_cast<VkDeviceSize>(pool_mb) << 20);
    if (!pool) {
        LOG_WARN("descriptor buffer pool allocation failed (%zu MiB, flags "
                 "0x%x); pipelines keep descriptor sets",
                 pool_mb, static_cast<unsigned>(memory_flags));
        return nullptr;
    }
    LOG_INFO("descriptor buffer pool: %zu MiB, memory flags 0x%x%s", pool_mb,
             static_cast<unsigned>(memory_flags),
             m_descriptor_buffer_device_local_memory_ ? " (device-local)"
                                                      : " (system)");
    descriptor_buffer_pool_ = std::move(pool);
    return descriptor_buffer_pool_;
}

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

int32_t VulkanDevice::findMemoryType(uint32_t type_bits,
                                     VkMemoryPropertyFlags want) const {
    VkPhysicalDeviceMemoryProperties mem{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &mem);
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
        if ((type_bits & (1U << i)) &&
            (mem.memoryTypes[i].propertyFlags & want) == want) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

bool VulkanDevice::checkDeviceUnifiedMemoryAccess() {
    VkPhysicalDeviceMemoryProperties mem{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &mem);
    // A HOST_VISIBLE|DEVICE_LOCAL memory type is NOT sufficient: discrete
    // NVIDIA/AMD expose their BAR as exactly that combination (a 256 MB window
    // of VRAM mapped to the host), which would tag every dGPU as UMA. The
    // reliable discriminator is the heap layout: an iGPU exposes a single
    // DEVICE_LOCAL heap, a dGPU always has a separate non-local system heap.
    const bool uma = mem.memoryHeapCount == 1;
    LOG_INFO("This device %s Unified Memory Architecture (UMA).",
             uma ? "supports" : "does not support");
    return uma;
}

void VulkanDevice::wait_all_done() { vkDeviceWaitIdle(logicalDevice_); }

bool VulkanDevice::vulkan_transfer_submit(
    const std::function<void(VkCommandBuffer)> &record) {
    if (transferQueues_.empty()) {
        return false;
    }
#ifdef VK_VERSION_1_2
    std::lock_guard<std::mutex> lock(transfer_mutex_);

    if (transfer_cmd_pool_ == VK_NULL_HANDLE) {
        VkCommandPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_info.queueFamilyIndex = transfer_queue_family_index();
        pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                          VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(logicalDevice_, &pool_info, nullptr,
                                &transfer_cmd_pool_) != VK_SUCCESS) {
            LOG_WARN("transfer command pool creation failed; copies fall back "
                     "to the compute queue");
            transfer_cmd_pool_ = VK_NULL_HANDLE;
            return false;
        }
    }
    if (transfer_cmd_ == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc_info.commandPool = transfer_cmd_pool_;
        alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc_info.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(logicalDevice_, &alloc_info,
                                     &transfer_cmd_) != VK_SUCCESS) {
            return false;
        }
    }
    if (transfer_timeline_ == VK_NULL_HANDLE) {
        VkSemaphoreTypeCreateInfo type_info{};
        type_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        type_info.initialValue = 0;
        VkSemaphoreCreateInfo sem_info{};
        sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sem_info.pNext = &type_info;
        if (vkCreateSemaphore(logicalDevice_, &sem_info, nullptr,
                              &transfer_timeline_) != VK_SUCCESS) {
            transfer_timeline_ = VK_NULL_HANDLE;
            return false;
        }
    }

    if (vkResetCommandBuffer(transfer_cmd_, 0) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(transfer_cmd_, &begin_info) != VK_SUCCESS) {
        return false;
    }
    record(transfer_cmd_);
    if (vkEndCommandBuffer(transfer_cmd_) != VK_SUCCESS) {
        return false;
    }

    const uint64_t value = ++transfer_value_;
    VkTimelineSemaphoreSubmitInfo timeline_info{};
    timeline_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    timeline_info.signalSemaphoreValueCount = 1;
    timeline_info.pSignalSemaphoreValues = &value;
    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.pNext = &timeline_info;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &transfer_cmd_;
    submit_info.signalSemaphoreCount = 1;
    submit_info.pSignalSemaphores = &transfer_timeline_;
    auto transfer_queue = transferQueues_[0];
    if (vkQueueSubmit(transfer_queue->getQueue(), 1, &submit_info,
                      VK_NULL_HANDLE) != VK_SUCCESS) {
        LOG_WARN("transfer submit failed; copies fall back to the compute "
                 "queue");
        return false;
    }
    transfer_queue->bumpSubmitCount();

    VkSemaphoreWaitInfo wait_info{};
    wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wait_info.semaphoreCount = 1;
    wait_info.pSemaphores = &transfer_timeline_;
    wait_info.pValues = &value;
    if (vkWaitSemaphores(logicalDevice_, &wait_info, UINT64_MAX) !=
        VK_SUCCESS) {
        return false;
    }

    // Order every compute queue behind the copy. A submit carrying only a wait
    // is a legal VkSubmitInfo (0 command buffers) and creates the cross-queue
    // memory dependency; later dispatches on that queue are FIFO after it.
    // Without this, host-waiting the copy does NOT make the bytes visible to
    // the device's other queue.
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                      VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkTimelineSemaphoreSubmitInfo chain_timeline{};
    chain_timeline.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    chain_timeline.waitSemaphoreValueCount = 1;
    chain_timeline.pWaitSemaphoreValues = &value;
    VkSubmitInfo chain_info{};
    chain_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    chain_info.pNext = &chain_timeline;
    chain_info.waitSemaphoreCount = 1;
    chain_info.pWaitSemaphores = &transfer_timeline_;
    chain_info.pWaitDstStageMask = &wait_stage;
    for (auto &cq : computeQueues_) {
        if (vkQueueSubmit(cq->getQueue(), 1, &chain_info, VK_NULL_HANDLE) ==
            VK_SUCCESS) {
            cq->bumpSubmitCount();
        }
    }
    return true;
#else
    (void)record;
    return false;
#endif
}

VulkanDevice::TransferSignal VulkanDevice::vulkan_transfer_submit_async(
    const std::function<void(VkCommandBuffer)> &record,
    const std::vector<std::pair<VkSemaphore, uint64_t>> &waits) {
    if (transferQueues_.empty()) {
        return {};
    }
#ifdef VK_VERSION_1_2
    std::lock_guard<std::mutex> lock(transfer_mutex_);

    if (transfer_cmd_pool_ == VK_NULL_HANDLE) {
        VkCommandPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_info.queueFamilyIndex = transfer_queue_family_index();
        pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                          VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(logicalDevice_, &pool_info, nullptr,
                                &transfer_cmd_pool_) != VK_SUCCESS) {
            transfer_cmd_pool_ = VK_NULL_HANDLE;
            return {};
        }
    }
    if (transfer_timeline_ == VK_NULL_HANDLE) {
        VkSemaphoreTypeCreateInfo type_info{};
        type_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        type_info.initialValue = 0;
        VkSemaphoreCreateInfo sem_info{};
        sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sem_info.pNext = &type_info;
        if (vkCreateSemaphore(logicalDevice_, &sem_info, nullptr,
                              &transfer_timeline_) != VK_SUCCESS) {
            transfer_timeline_ = VK_NULL_HANDLE;
            return {};
        }
    }

    TransferSlot &slot = transfer_slots_[transfer_slot_];
    transfer_slot_ = (transfer_slot_ + 1) % kTransferRing;
    if (slot.cmd == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc_info.commandPool = transfer_cmd_pool_;
        alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc_info.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(logicalDevice_, &alloc_info, &slot.cmd) !=
            VK_SUCCESS) {
            slot.cmd = VK_NULL_HANDLE;
            return {};
        }
    } else if (slot.last_value != 0) {
        // The ring wrapped: the previous copy that used this command buffer may
        // still be executing. Wait for it before resetting the buffer.
        VkSemaphoreWaitInfo wait_info{};
        wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wait_info.semaphoreCount = 1;
        wait_info.pSemaphores = &transfer_timeline_;
        wait_info.pValues = &slot.last_value;
        if (vkWaitSemaphores(logicalDevice_, &wait_info, UINT64_MAX) !=
            VK_SUCCESS) {
            return {};
        }
    }

    if (vkResetCommandBuffer(slot.cmd, 0) != VK_SUCCESS) {
        return {};
    }
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(slot.cmd, &begin_info) != VK_SUCCESS) {
        return {};
    }
    record(slot.cmd);
    if (vkEndCommandBuffer(slot.cmd) != VK_SUCCESS) {
        return {};
    }

    const uint64_t value = ++transfer_value_;
    std::vector<VkSemaphore> wait_sems;
    std::vector<VkPipelineStageFlags> wait_stages;
    std::vector<uint64_t> wait_values;
    wait_sems.reserve(waits.size());
    wait_stages.reserve(waits.size());
    wait_values.reserve(waits.size());
    for (const auto &w : waits) {
        if (w.first == VK_NULL_HANDLE) continue;
        wait_sems.push_back(w.first);
        wait_stages.push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                              VK_PIPELINE_STAGE_TRANSFER_BIT);
        wait_values.push_back(w.second);
    }

    VkTimelineSemaphoreSubmitInfo timeline_info{};
    timeline_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    timeline_info.waitSemaphoreValueCount =
        static_cast<uint32_t>(wait_values.size());
    timeline_info.pWaitSemaphoreValues = wait_values.data();
    timeline_info.signalSemaphoreValueCount = 1;
    timeline_info.pSignalSemaphoreValues = &value;

    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.pNext = &timeline_info;
    submit_info.waitSemaphoreCount = static_cast<uint32_t>(wait_sems.size());
    submit_info.pWaitSemaphores = wait_sems.data();
    submit_info.pWaitDstStageMask = wait_stages.data();
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &slot.cmd;
    submit_info.signalSemaphoreCount = 1;
    submit_info.pSignalSemaphores = &transfer_timeline_;

    auto transfer_queue = transferQueues_[0];
    if (vkQueueSubmit(transfer_queue->getQueue(), 1, &submit_info,
                      VK_NULL_HANDLE) != VK_SUCCESS) {
        LOG_WARN("async transfer submit failed; the caller falls back");
        return {};
    }
    transfer_queue->bumpSubmitCount();
    slot.last_value = value;
    return TransferSignal{transfer_timeline_, value};
#else
    (void)record;
    (void)waits;
    return {};
#endif
}

void VulkanDevice::wait_transfer_signal(const TransferSignal &signal) {
#ifdef VK_VERSION_1_2
    if (!signal) {
        return;
    }
    VkSemaphoreWaitInfo wait_info{};
    wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wait_info.semaphoreCount = 1;
    wait_info.pSemaphores = &signal.semaphore;
    wait_info.pValues = &signal.value;
    vkWaitSemaphores(logicalDevice_, &wait_info, UINT64_MAX);
#else
    (void)signal;
#endif
}

bool VulkanDevice::probeSharedMemoryLimit(const uint32_t *spirv,
                                          size_t spirv_bytes) {
    if (shared_memory_probed_) {
        return shared_memory_probe_ok_;
    }
    shared_memory_probed_ = true;
    const VkDevice dev = getLogicalDevice();
    const uint32_t reported =
        max_compute_shared_memory_ ? max_compute_shared_memory_ : 4096;
    // An explicit override is authoritative; do not second-guess it.
    if (shared_memory_env_override() != 0 || spirv == nullptr ||
        spirv_bytes < 20 || dev == VK_NULL_HANDLE) {
        return false;
    }
    if (const char *e = std::getenv("VKOP_SMEM_PROBE");
        e == nullptr || e[0] != '1') {
        // Opt-in only. The probe just creates pipelines, and a driver that
        // compiles lazily (Adreno) accepts a workgroup array larger than the
        // hardware allows: on Adreno 650 it reported 32768 B, "accepted"
        // 262144 B, and the first dispatch of a 256 KiB variant lost the
        // device. Creation therefore proves nothing, and dispatching a probe
        // that is over the real limit would lose the device too, so there is
        // no safe way to measure the ceiling here.
        return false;
    }
    // The probe module's workgroup array is sized by specialization constant
    // kSharedBudgetSpecId (bytes); each trial creates a pipeline at one size
    // and destroys it immediately.
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spirv_bytes;
    smci.pCode = spirv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &smci, nullptr, &module) != VK_SUCCESS ||
        module == VK_NULL_HANDLE) {
        return false;
    }
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 1;
    dslci.pBindings = &binding;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl) != VK_SUCCESS) {
        vkDestroyShaderModule(dev, module, nullptr);
        return false;
    }
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(dev, &plci, nullptr, &layout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkDestroyShaderModule(dev, module, nullptr);
        return false;
    }

    auto try_budget = [&](uint32_t bytes) -> bool {
        uint32_t value = bytes;
        VkSpecializationMapEntry entry{};
        entry.constantID = kSharedBudgetSpecId;
        entry.offset = 0;
        entry.size = sizeof(uint32_t);
        VkSpecializationInfo si{};
        si.mapEntryCount = 1;
        si.pMapEntries = &entry;
        si.dataSize = sizeof(uint32_t);
        si.pData = &value;
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = module;
        stage.pName = "main";
        stage.pSpecializationInfo = &si;
        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage = stage;
        ci.layout = layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        const VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci,
                                                    nullptr, &pipe);
        if (r == VK_SUCCESS && pipe != VK_NULL_HANDLE) {
            vkDestroyPipeline(dev, pipe, nullptr);
            return true;
        }
        return false;
    };

    bool raised = false;
    if (try_budget(reported)) {
        uint32_t best = reported;
        // Ascending hardware tiers; the first failure ends the walk because
        // the shared-memory ceiling is monotonic.
        static const uint32_t kTiers[] = {
            32768, 40960, 45056, 48128, 48384, 49152, 57344,
            65536, 81920, 98304, 114688, 131072, 163840, 196608,
            229376, 262144};
        for (uint32_t tier : kTiers) {
            if (tier <= best) {
                continue;
            }
            if (try_budget(tier)) {
                best = tier;
            } else {
                break;
            }
        }
        if (best > reported) {
            shared_memory_budget_ = best;
            shared_memory_probe_ok_ = true;
            device_traits_.max_shared_memory = best;
            VulkanPipeline::set_device_shared_budget(dev, best);
            raised = true;
            LOG_INFO("Shared memory probe: reported %u B, usable %u B", reported,
                     best);
            std::fprintf(stderr, "[smem] reported=%u probed=%u bytes\n",
                         reported, best);
        } else {
            LOG_INFO("Shared memory probe: reported %u B accepted, no larger "
                     "tier",
                     reported);
        }
    } else {
        LOG_INFO("Shared memory probe: pipeline creation at reported %u B "
                 "failed",
                 reported);
        std::fprintf(stderr,
                     "[smem] reported=%u probe-failed (keeping reported)\n",
                     reported);
    }
    vkDestroyPipelineLayout(dev, layout, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyShaderModule(dev, module, nullptr);
    return raised;
}

} // namespace vkop
