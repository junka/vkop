// VK_NV_cooperative_matrix2 declarations for toolchains whose vulkan_core.h
// predates the extension.
//
// The engine builds against whatever Vulkan headers the host provides, and the
// ones this project is developed on are 1.3.275 -- which has VK_KHR_cooperative
// _matrix (the matrix MMA) but not VK_NV_cooperative_matrix2 (tensor addressing
// + workgroup-scope matrices + block loads). The driver still advertises the
// extension, so the structs have to be nameable at compile time or the feature
// chain can never query or enable it.
//
// This is the same guarded block tools/probes/cm2_probe.cpp carries inline; it
// lives in a header now because VulkanDevice.cpp and core/KernelSelect.hpp both
// need the names.
//
// The value of every sType here is FIXED by the registry and must not be
// re-derived: 1000593000 (FEATURES) / 1000593001
// (FLEXIBLE_DIMENSIONS_PROPERTIES) / 1000593002 (PROPERTIES). A struct the
// driver does not recognise is left zeroed by the loader, which reads as
// "feature absent" -- the safe direction, but it is also why a wrong sType
// would silently disable the extension rather than fail.
//
// When the build headers DO carry the extension, this whole file collapses to
// nothing and the real declarations are used. VK_HEADER_VERSION 290 is the
// first registry release that shipped these, and checking for the extension
// name covers a vendor header that backported them earlier.
#ifndef VKOP_VULKAN_CM2_COMPAT_HPP
#define VKOP_VULKAN_CM2_COMPAT_HPP

#include <vulkan/vulkan.h>

#if !defined(VK_NV_cooperative_matrix2) &&                                     \
    !defined(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME)

#define VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME "VK_NV_cooperative_matrix2"
#define VK_NV_COOPERATIVE_MATRIX_2_SPEC_VERSION 1

#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV     \
    ((VkStructureType)1000593000)
#define VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV \
    ((VkStructureType)1000593001)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV   \
    ((VkStructureType)1000593002)

// The seven feature bits. A device may report any subset; the engine enables
// exactly the two its kernel uses (tensor addressing and workgroup scope) and
// deliberately leaves the rest off -- see addFeatureProbes().
typedef struct VkPhysicalDeviceCooperativeMatrix2FeaturesNV {
    VkStructureType sType;
    void *pNext;
    VkBool32 cooperativeMatrixWorkgroupScope;
    VkBool32 cooperativeMatrixFlexibleDimensions;
    VkBool32 cooperativeMatrixReductions;
    VkBool32 cooperativeMatrixConversions;
    VkBool32 cooperativeMatrixPerElementOperations;
    VkBool32 cooperativeMatrixTensorAddressing;
    VkBool32 cooperativeMatrixBlockLoads;
} VkPhysicalDeviceCooperativeMatrix2FeaturesNV;

typedef struct VkPhysicalDeviceCooperativeMatrix2PropertiesNV {
    VkStructureType sType;
    void *pNext;
    uint32_t cooperativeMatrixWorkgroupScopeMaxWorkgroupSize;
    uint32_t cooperativeMatrixFlexibleDimensionsMaxDimension;
    uint32_t cooperativeMatrixWorkgroupScopeReservedSharedMemory;
} VkPhysicalDeviceCooperativeMatrix2PropertiesNV;

// The FLEXIBLE-DIMENSIONS property row. This is where a cm2 kernel's legal
// geometry actually lives: unlike VkCooperativeMatrixPropertiesKHR, which
// enumerates fixed (M, N, K) triples, this lists GRANULARITIES -- any M/N/K
// that is a multiple of them is legal, bounded by
// cooperativeMatrixFlexibleDimensionsMaxDimension. On Ada the KHR table has
// ZERO workgroup-scope rows (measured), so a query written against it reports
// that no workgroup geometry exists while the kernel plainly runs; this table
// is the correct source.
typedef struct VkCooperativeMatrixFlexibleDimensionsPropertiesNV {
    VkStructureType sType;
    void *pNext;
    uint32_t MGranularity;
    uint32_t NGranularity;
    uint32_t KGranularity;
    VkComponentTypeKHR AType;
    VkComponentTypeKHR BType;
    VkComponentTypeKHR CType;
    VkComponentTypeKHR ResultType;
    VkBool32 saturatingAccumulation;
    VkScopeKHR scope;
    uint32_t workgroupInvocations;
} VkCooperativeMatrixFlexibleDimensionsPropertiesNV;

typedef VkResult(VKAPI_PTR *
                 PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV)(
    VkPhysicalDevice physicalDevice, uint32_t *pPropertyCount,
    VkCooperativeMatrixFlexibleDimensionsPropertiesNV *pProperties);

#endif // no cm2 in the build headers

// VK_EXT_cooperative_matrix_maintenance1 (the fragment primitives:
// coopMatReduceEXT / coopMatPerElementEXT / coopMatGetCoordinateEXT /
// coopMatTransposeEXT, and the register-space ACC->UseA element conversion).
//
// Same reason as the cm2 block above: the 1.3.275 registry predates it, so the
// struct has to be nameable to be queried and enabled. The sType is FIXED at
// 1000659000 (extension 660) and a wrong value is silently left zeroed by the
// loader, which reads as "feature absent" -- the safe direction, but the whole
// reason not to re-derive it.
//
// WHICH BITS THE ENGINE ENABLES, AND WHY IT IS THREE, NOT FIVE
// addFeatureProbes() enables exactly cooperativeMatrixReductions,
// cooperativeMatrixConversions and cooperativeMatrixPerElementOperations --
// the three OpCapabilities the fragment-softmax Attention module actually
// carries (see shaders/common/attn_softmax.comp). properties2 and getCoordinate
// stay OFF: the kernel uses neither, and every enabled bit is a hard
// requirement some driver must satisfy.
//
// WHY THIS STRUCT AT ALL, WHEN VK_NV_cooperative_matrix2 IS ALREADY ENABLED
// Reductions and perElement are shared: the registry enables their
// capabilities (5430 / 5432) from EITHER extension, so cm2 alone satisfies
// them. CONVERSIONS is NOT shared. The capability this kernel needs for the
// fp32->bf16 P convert (CooperativeMatrixConversionsEXT, 5429) is enable-able
// from maintenance1 only; cm2's conversions bit maps to a different capability
// (CooperativeMatrixConversionsNV, 5431) that glslang emits only for
// coopMatTransposeNV. So the kernel's OpCapability set cannot be satisfied by
// the cm2 struct, and reusing cm2 would produce a module the driver rejects at
// pipeline creation -- the exact class of silent gate bug this file exists to
// prevent. See VulkanDevice's addFeatureProbes.
#ifndef VK_EXT_COOPERATIVE_MATRIX_MAINTENANCE_1_EXTENSION_NAME
#define VK_EXT_COOPERATIVE_MATRIX_MAINTENANCE_1_EXTENSION_NAME                \
    "VK_EXT_cooperative_matrix_maintenance1"
#define VK_EXT_COOPERATIVE_MATRIX_MAINTENANCE_1_SPEC_VERSION 1

#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT \
    ((VkStructureType)1000659000)

typedef struct VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT {
    VkStructureType sType;
    void *pNext;
    VkBool32 cooperativeMatrixProperties2;
    VkBool32 cooperativeMatrixReductions;
    VkBool32 cooperativeMatrixConversions;
    VkBool32 cooperativeMatrixPerElementOperations;
    VkBool32 cooperativeMatrixGetCoordinate;
} VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT;
#endif // no maintenance1 in the build headers

#endif // VKOP_VULKAN_CM2_COMPAT_HPP
