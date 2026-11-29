// Copyright 2025 @junka
#include "vulkan/VulkanImage.hpp"
#include "include/logger.hpp"
#include "vulkan/VulkanInstance.hpp"
#include "vulkan/VulkanLib.hpp"
#include "vulkan/BarrierTracker.hpp"
#include <cassert>
#include <cstdio>

namespace vkop {

#ifdef VK_EXT_host_image_copy
// VK_EXT_host_image_copy was promoted to Vulkan 1.4 core (unsuffixed entry
// points).  When a device enables hostImageCopy through
// VkPhysicalDeviceVulkan14Features without naming the EXT extension, the
// loader only fills the dispatch for the core names; calling the EXT-suffixed
// function then jumps to a NULL pointer (e.g. MoltenVK).  Resolve the core
// name first and fall back to the EXT name for older drivers.
static void *get_host_image_copy_proc(const char *core_name,
                                      const char *ext_name) {
    auto instance = VulkanInstance::getVulkanInstance().getInstance();
    auto proc = vkGetInstanceProcAddr(instance, core_name);
    if (!proc)
        proc = vkGetInstanceProcAddr(instance, ext_name);
    return reinterpret_cast<void *>(proc);
}
#endif

VulkanImage::VulkanImage(std::shared_ptr<VulkanDevice> &vdev, VkExtent3D dim,
                         uint32_t layers, VkImageUsageFlags usage,
                         VkFormat format,
                         VkMemoryPropertyFlags requireProperties, int ext_fd)
    : VulkanResource(vdev), m_dim_(dim), m_layers_(layers), m_format_(format),
      m_usage_(usage) {
    if (!vdev->is_support_images()) {
        throw std::runtime_error(
            "VulkanImage: this device has no image support (" +
            (vdev->image_unsupported_reason().empty()
                 ? std::string("images disabled")
                 : vdev->image_unsupported_reason()) +
            "); use the buffer backend");
    }
    if (m_format_ == VK_FORMAT_UNDEFINED) {
        throw std::runtime_error("Invalid Vulkan image format.");
    }
    if (m_usage_ == 0) {
        throw std::runtime_error("Invalid Vulkan image usage.");
    }
    if (m_layers_ == 0 || m_layers_ > vdev->getMaxImageArrayLayers()) {
        throw std::runtime_error("Invalid Vulkan image layers.");
    }
    if (dim.width > vdev->getMaxImageDimension2D() ||
        dim.height > vdev->getMaxImageDimension2D()) {
        // Name the extent: a bogus one here is almost always a shape bug
        // upstream (a tensor whose dims don't describe it), not a device limit.
        throw std::runtime_error(
            "too large Vulkan image size: " + std::to_string(dim.width) + "x" +
            std::to_string(dim.height) + "x" + std::to_string(layers) +
            " (max 2D dimension is " +
            std::to_string(vdev->getMaxImageDimension2D()) + ")");
    }
    calcImageSize();
    createImage();
#ifndef USE_VMA
#ifdef VK_KHR_get_memory_requirements2
    VkMemoryRequirements2 mem_requirements2 = {};
    mem_requirements2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    VkImageMemoryRequirementsInfo2 image_info{};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2;
    image_info.image = m_image_;
    vkGetImageMemoryRequirements2(m_vdev_->getLogicalDevice(), &image_info,
                                  &mem_requirements2);
    VkMemoryRequirements memory_requirements =
        mem_requirements2.memoryRequirements;
    // printf("mem req %lu, align %lu\n", memory_requirements.size,
    //        memory_requirements.alignment);
#else
    VkMemoryRequirements memoryRequirements;
    vkGetImageMemoryRequirements(m_device, m_image, &memoryRequirements);
#endif
    m_alloc_size_ = memory_requirements.size;
    if (!allocMemory(memory_requirements, requireProperties, ext_fd)) {
        destroyImage();
        throw std::runtime_error("failed to allocate image memory!");
    }
    if (vkBindImageMemory(m_vdev_->getLogicalDevice(), m_image_, getMemory(),
                          0)) {
        destroyImage();
        throw std::runtime_error("failed to bind image memory!");
    }
#else
    (void)ext_fd;
    (void)requireProperties;
#endif
    createImageView(0, m_layers_);
    createSampler();
}

void VulkanImage::calcImageSize() {
    switch (m_format_) {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_R8_USCALED:
    case VK_FORMAT_R8_SSCALED:
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R8_SRGB:
    case VK_FORMAT_S8_UINT:
        m_chansize_ = 1;
        m_chans_ = 1;
        break;
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R8G8_USCALED:
    case VK_FORMAT_R8G8_SSCALED:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R8G8_SRGB:
        m_chansize_ = 1;
        m_chans_ = 2;
        break;
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_R16_USCALED:
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_D16_UNORM:
        m_chansize_ = 2;
        m_chans_ = 1;
        break;
    case VK_FORMAT_R8G8B8_UNORM:
    case VK_FORMAT_R8G8B8_SNORM:
    case VK_FORMAT_R8G8B8_USCALED:
    case VK_FORMAT_R8G8B8_SSCALED:
    case VK_FORMAT_R8G8B8_UINT:
    case VK_FORMAT_R8G8B8_SINT:
    case VK_FORMAT_R8G8B8_SRGB:
    case VK_FORMAT_B8G8R8_UNORM:
    case VK_FORMAT_B8G8R8_SNORM:
    case VK_FORMAT_B8G8R8_USCALED:
    case VK_FORMAT_B8G8R8_SSCALED:
    case VK_FORMAT_B8G8R8_UINT:
    case VK_FORMAT_B8G8R8_SINT:
    case VK_FORMAT_B8G8R8_SRGB:
        m_chansize_ = 1;
        m_chans_ = 3;
        break;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_USCALED:
    case VK_FORMAT_R8G8B8A8_SSCALED:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SNORM:
    case VK_FORMAT_B8G8R8A8_USCALED:
    case VK_FORMAT_B8G8R8A8_SSCALED:
    case VK_FORMAT_B8G8R8A8_UINT:
    case VK_FORMAT_B8G8R8A8_SINT:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_USCALED_PACK32:
    case VK_FORMAT_A8B8G8R8_SSCALED_PACK32:
    case VK_FORMAT_A8B8G8R8_UINT_PACK32:
    case VK_FORMAT_A8B8G8R8_SINT_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        m_chansize_ = 1;
        m_chans_ = 4;
        break;
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_USCALED:
    case VK_FORMAT_R16G16_SSCALED:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16_SFLOAT:
        m_chansize_ = 2;
        m_chans_ = 2;
        break;
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32_SFLOAT:
        m_chansize_ = 4;
        m_chans_ = 1;
        break;
    case VK_FORMAT_R16G16B16_UNORM:
    case VK_FORMAT_R16G16B16_SNORM:
    case VK_FORMAT_R16G16B16_USCALED:
    case VK_FORMAT_R16G16B16_SSCALED:
    case VK_FORMAT_R16G16B16_UINT:
    case VK_FORMAT_R16G16B16_SINT:
    case VK_FORMAT_R16G16B16_SFLOAT:
        m_chansize_ = 2;
        m_chans_ = 3;
        break;
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_USCALED:
    case VK_FORMAT_R16G16B16A16_SSCALED:
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        m_chansize_ = 2;
        m_chans_ = 4;
        break;
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32_SFLOAT:
        m_chansize_ = 4;
        m_chans_ = 2;
        break;
    case VK_FORMAT_R64_UINT:
    case VK_FORMAT_R64_SINT:
    case VK_FORMAT_R64_SFLOAT:
        m_chansize_ = 8;
        m_chans_ = 1;
        break;
    case VK_FORMAT_R32G32B32_UINT:
    case VK_FORMAT_R32G32B32_SINT:
    case VK_FORMAT_R32G32B32_SFLOAT:
        m_chansize_ = 4;
        m_chans_ = 3;
        break;
    case VK_FORMAT_R32G32B32A32_UINT:
    case VK_FORMAT_R32G32B32A32_SINT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        m_chansize_ = 4;
        m_chans_ = 4;
        break;
    case VK_FORMAT_R64G64_UINT:
    case VK_FORMAT_R64G64_SINT:
    case VK_FORMAT_R64G64_SFLOAT:
        m_chansize_ = 8;
        m_chans_ = 2;
        break;
    case VK_FORMAT_R64G64B64_UINT:
    case VK_FORMAT_R64G64B64_SINT:
    case VK_FORMAT_R64G64B64_SFLOAT:
        m_chansize_ = 8;
        m_chans_ = 3;
        break;
    case VK_FORMAT_R64G64B64A64_UINT:
    case VK_FORMAT_R64G64B64A64_SINT:
    case VK_FORMAT_R64G64B64A64_SFLOAT:
        m_chansize_ = 8;
        m_chans_ = 4;
        break;
    default:
        break;
    }
}

VulkanImage::~VulkanImage() { destroyImage(); }

void VulkanImage::createImage() {
    m_imagetype_ = VK_IMAGE_TYPE_3D;
    if (m_dim_.depth == 1) {
        m_imagetype_ = VK_IMAGE_TYPE_2D;
    }
    LOG_INFO("create image %ux%ux%u layers %u, packed size %llu bytes",
             m_dim_.width, m_dim_.height, m_dim_.depth, m_layers_,
             (unsigned long long)getImageSize());

    VkImageCreateInfo image_create_info = {};
    image_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_create_info.imageType = m_imagetype_;
    image_create_info.format = m_format_;
    image_create_info.extent = m_dim_;
    image_create_info.mipLevels = 1;
    image_create_info.arrayLayers = m_layers_;
    image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_create_info.usage = m_usage_;
    image_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_create_info.flags = 0;
    image_create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    image_create_info.queueFamilyIndexCount = 0;
    image_create_info.pQueueFamilyIndices = nullptr;
#ifdef USE_VMA
    auto ret =
        m_vdev_->getVMA()->createImage(&image_create_info, &m_vma_image_);
#else
    auto ret = vkCreateImage(m_vdev_->getLogicalDevice(), &image_create_info,
                             nullptr, &m_image_);
#endif
    if (ret != VK_SUCCESS) {
        printf("fail create for image size %llu, usage 0x%x ret %d\n",
               (unsigned long long)getImageSize(), m_usage_, ret);
        throw std::runtime_error("Failed to CreateImage " +
                                 std::to_string(ret));
    }
}

uint64_t VulkanImage::getAllocatedSize() const {
#ifdef USE_VMA
    return m_vdev_->getVMA()->getAllocatedSize(&m_vma_image_);
#else
    return m_alloc_size_;
#endif
}

void VulkanImage::destroyImage() {
    if (m_sampler_)
        vkDestroySampler(m_vdev_->getLogicalDevice(), m_sampler_, nullptr);
    if (m_imageView_ != VK_NULL_HANDLE)
        vkDestroyImageView(m_vdev_->getLogicalDevice(), m_imageView_, nullptr);
#ifndef USE_VMA
    if (m_image_)
        vkDestroyImage(m_vdev_->getLogicalDevice(), m_image_, nullptr);
#else
    m_vdev_->getVMA()->destroyImage(&m_vma_image_);
#endif
}

void VulkanImage::createImageView(uint32_t base_layer, uint32_t layer_count) {
    VkImage img = getImage();
    VkImageViewCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    info.image = img;
    info.viewType = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    if (m_imagetype_ == VK_IMAGE_TYPE_3D) {
        info.viewType = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    } else if (m_imagetype_ == VK_IMAGE_TYPE_2D) {
        info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    }
    info.format = m_format_;
    info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    info.subresourceRange.baseMipLevel = 0;
    info.subresourceRange.levelCount = 1;
    info.subresourceRange.baseArrayLayer = base_layer;
    info.subresourceRange.layerCount = layer_count;

    if (vkCreateImageView(m_vdev_->getLogicalDevice(), &info, nullptr,
                          &m_imageView_) != VK_SUCCESS) {
        throw std::runtime_error("failed to create image view!");
    }
    image_info_.imageView = m_imageView_;
}

void VulkanImage::splitImageView(std::vector<int> &layers) {
    splitImageView_.resize(layers.size());
    int sum_layers = 0;
    VkImage img = getImage();
    for (size_t i = 0; i < layers.size(); i++) {
        VkImageViewCreateInfo info = {};
        info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        info.image = img;
        info.viewType = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
        if (m_imagetype_ == VK_IMAGE_TYPE_3D) {
            info.viewType = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        } else if (m_imagetype_ == VK_IMAGE_TYPE_2D) {
            info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        }
        info.format = m_format_;
        info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        info.subresourceRange.baseMipLevel = 0;
        info.subresourceRange.levelCount = 1;
        info.subresourceRange.baseArrayLayer = sum_layers;
        info.subresourceRange.layerCount = layers[i];
        sum_layers += layers[i];

        if (vkCreateImageView(m_vdev_->getLogicalDevice(), &info, nullptr,
                              &splitImageView_[i]) != VK_SUCCESS) {
            throw std::runtime_error("failed to split image view!");
        }
    }
}

void VulkanImage::createSampler() {
    VkFilter filter = VK_FILTER_NEAREST;
    VkSamplerAddressMode mode = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSamplerCreateInfo sampler_info = {};
    sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter = filter;
    sampler_info.minFilter = filter;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler_info.addressModeU = mode;
    sampler_info.addressModeV = mode;
    sampler_info.addressModeW = mode;
    sampler_info.mipLodBias = 0.0F;
    sampler_info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    sampler_info.anisotropyEnable = VK_FALSE;
    sampler_info.maxAnisotropy = 1.0F;
    sampler_info.compareEnable = VK_FALSE;
    sampler_info.minLod = 0.0F;
    sampler_info.maxLod = 0.0F;
    if (vkCreateSampler(m_vdev_->getLogicalDevice(), &sampler_info, nullptr,
                        &m_sampler_) != VK_SUCCESS) {
        throw std::runtime_error("failed to create texture sampler!");
    }
    image_info_.sampler = m_sampler_;
}

std::variant<VkDescriptorImageInfo *, VkDescriptorBufferInfo *, VkBufferView *>
VulkanImage::getDescriptorInfo() {
    image_info_.imageLayout = m_layout_;
    return &image_info_;
}

void VulkanImage::transitionImageLayout(VkCommandBuffer commandBuffer,
                                        VkImageLayout newLayout,
                                        VkAccessFlags dstAccessMask,
                                        VkPipelineStageFlags sourceStage,
                                        VkPipelineStageFlags destinationStage) {
    if (m_layout_ == newLayout && m_access_ == dstAccessMask) {
        return;
    }

    VkImage img = getImage();

    VkImageSubresourceRange subrange = {};
    subrange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    subrange.baseMipLevel = 0;
    subrange.baseArrayLayer = 0;
    subrange.levelCount = 1;
    subrange.layerCount = m_layers_;

    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = m_layout_;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;

    barrier.image = img;
    barrier.subresourceRange = subrange;
    barrier.srcAccessMask = m_access_;
    barrier.dstAccessMask = dstAccessMask;

    // A layout transition rewrites the image's memory: treat it as work so a
    // later buffer barrier is not skipped on the strength of an earlier
    // global barrier (BarrierTracker.hpp).
    barrier_track_work(commandBuffer);
    vkCmdPipelineBarrier(commandBuffer, sourceStage, destinationStage, 0, 0,
                         nullptr, 0, nullptr, 1, &barrier);

    m_layout_ = newLayout;
    m_access_ = dstAccessMask;

    if (m_access_ == VK_ACCESS_SHADER_READ_BIT) {
        m_desc_type_ = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    } else if (m_access_ == VK_ACCESS_SHADER_WRITE_BIT) {
        m_desc_type_ = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
}

void VulkanImage::transferBarrier(VkCommandBuffer commandBuffer,
                                  VkImageLayout newLayout,
                                  VkAccessFlags dstAccessMask) {
    VkPipelineStageFlags source_stage =
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkPipelineStageFlags destination_stage =
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    transitionImageLayout(commandBuffer, newLayout, dstAccessMask, source_stage,
                          destination_stage);
}
void VulkanImage::transferReadBarrier(VkCommandBuffer commandBuffer) {
    transitionImageLayout(commandBuffer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          VK_ACCESS_TRANSFER_READ_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT);
}
void VulkanImage::transferWriteBarrier(VkCommandBuffer commandBuffer) {
    transitionImageLayout(commandBuffer, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT);
}
void VulkanImage::readBarrier(VkCommandBuffer commandBuffer) {
    transitionImageLayout(
        commandBuffer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

void VulkanImage::writeBarrier(VkCommandBuffer commandBuffer) {
    transitionImageLayout(commandBuffer, VK_IMAGE_LAYOUT_GENERAL,
                          VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

void VulkanImage::readwriteBarrier(VkCommandBuffer commandBuffer) {
    transitionImageLayout(commandBuffer, VK_IMAGE_LAYOUT_GENERAL,
                          VK_ACCESS_SHADER_WRITE_BIT |
                              VK_ACCESS_SHADER_READ_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

void VulkanImage::copyImageToBuffer(VkCommandBuffer commandBuffer,
                                    VkBuffer buffer, VkDeviceSize offset) {
    VkImageLayout old_layout = m_layout_;
    VkAccessFlags old_access = m_access_;
    // Ensure the image is in a readable layout
    if (m_layout_ != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        transferReadBarrier(commandBuffer);
    }

    VkImage img = getImage();

    VkBufferImageCopy region = {};
    region.bufferOffset = offset;
    region.bufferRowLength = 0;   // Tightly packed
    region.bufferImageHeight = 0; // Tightly packed
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = m_layers_;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = m_dim_;

    assert(m_layout_ == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    barrier_track_work(commandBuffer);
    vkCmdCopyImageToBuffer(commandBuffer, img, m_layout_, buffer, 1, &region);

    // Optionally transition the image back to its original layout
    transferBarrier(commandBuffer, old_layout, old_access);
}

void VulkanImage::copyBufferToImage(VkCommandBuffer commandBuffer,
                                    VkBuffer buffer, VkDeviceSize offset) {
    VkImageLayout old_layout = m_layout_;
    VkAccessFlags old_access = m_access_;
    // Ensure the image is in a readable layout
    if (m_layout_ != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        transferWriteBarrier(commandBuffer);
    }

    VkImage img = getImage();
    VkBufferImageCopy region = {};
    region.bufferOffset = offset;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = m_layers_;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = m_dim_;
    assert(m_layout_ == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    barrier_track_work(commandBuffer);
    vkCmdCopyBufferToImage(commandBuffer, buffer, img, m_layout_, 1, &region);

    // Optionally transition the image back to its original layout
    if (VK_IMAGE_LAYOUT_UNDEFINED != old_layout &&
        VK_IMAGE_LAYOUT_PREINITIALIZED != old_layout) {
        transferBarrier(commandBuffer, old_layout, old_access);
    } else {
        // not initilized, so make it as readable
        transferBarrier(commandBuffer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_ACCESS_SHADER_READ_BIT);
    }
}

void VulkanImage::copyImageToImage(VkCommandBuffer commandBuffer,
                                   const std::shared_ptr<VulkanImage> &src,
                                   VkOffset3D dstOffset,
                                   uint32_t dstBaseLayer) {
    VkImageLayout old_layout = m_layout_;
    VkAccessFlags old_access = m_access_;
    // Ensure the image is in a readable layout
    if (m_layout_ != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        transferWriteBarrier(commandBuffer);
    }
    VkImage img = getImage();

    VkImageCopy region = {};
    region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.srcSubresource.mipLevel = 0;
    region.srcSubresource.baseArrayLayer = 0;
    region.srcSubresource.layerCount = src->getImageLayers();
    region.srcOffset = {0, 0, 0};
    region.extent = {src->getImageWidth(), src->getImageHeight(), 1};

    region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.dstSubresource.mipLevel = 0;
    region.dstSubresource.baseArrayLayer = dstBaseLayer;
    region.dstSubresource.layerCount = src->getImageLayers();
    region.dstOffset = dstOffset;

    assert(m_layout_ == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    barrier_track_work(commandBuffer);
    vkCmdCopyImage(commandBuffer, src->getImage(),
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img, m_layout_, 1,
                   &region);

    // Optionally transition the image back to its original layout
    if (VK_IMAGE_LAYOUT_UNDEFINED != old_layout &&
        VK_IMAGE_LAYOUT_PREINITIALIZED != old_layout) {
        transferBarrier(commandBuffer, old_layout, old_access);
    } else {
        // not initilized, so make it as readable
        transferBarrier(commandBuffer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_ACCESS_SHADER_READ_BIT);
    }
}

#ifdef VK_EXT_host_image_copy
void VulkanImage::hostImaggeTransition(VkImageLayout newLayout) {
    VkResult ret;
    (void)ret; // checked only in the assert below (empty under NDEBUG)
    VkImageSubresourceRange subrange = {};
    subrange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    subrange.baseMipLevel = 0;
    subrange.baseArrayLayer = 0;
    subrange.levelCount = 1;
    subrange.layerCount = m_layers_;

    VkImage img = getImage();
    VkHostImageLayoutTransitionInfoEXT transinfo = {};
    transinfo.sType = VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO_EXT;
    transinfo.oldLayout = m_layout_;
    transinfo.newLayout = newLayout;
    transinfo.image = img;
    transinfo.subresourceRange = subrange;
    auto vkTransitionImageLayoutEXT =
        reinterpret_cast<PFN_vkTransitionImageLayoutEXT>(
            get_host_image_copy_proc("vkTransitionImageLayout",
                                     "vkTransitionImageLayoutEXT"));
    if (vkTransitionImageLayoutEXT) {
        ret = vkTransitionImageLayoutEXT(m_vdev_->getLogicalDevice(), 1,
                                         &transinfo);
        // An assert here is only valid in a build where the device was proved
        // to accept the call (VulkanDevice's host-image-copy probe does that
        // once at device creation and downgrades the feature otherwise). Do
        // not abort on a driver that advertised the extension but refuses the
        // call -- report it, leave the layout untouched, and let the caller
        // fall back to a staged copy.
        if (ret != VK_SUCCESS) {
            fprintf(stderr,
                    "[vulkan] vkTransitionImageLayout failed (VkResult %d); "
                    "leaving the image at its previous layout. Set "
                    "VKOP_NO_HOST_IMAGE_COPY=1 to use staged copies.\n",
                    static_cast<int>(ret));
            return;
        }
        m_layout_ = newLayout;
    }
    if (m_access_ == VK_ACCESS_SHADER_READ_BIT) {
        m_desc_type_ = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    } else if (m_access_ == VK_ACCESS_SHADER_WRITE_BIT) {
        m_desc_type_ = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
}

void VulkanImage::hostImageCopyToDevice(void *ptr) {
    VkMemoryToImageCopyEXT region = {};
    region.sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = m_layers_;
    region.imageExtent = m_dim_;
    region.pHostPointer = ptr;
    // 0 == tightly packed host layout, which is how the caller sized its
    // buffer; the driver applies the image's own row/array pitch internally.
    region.memoryRowLength = 0;
    region.memoryImageHeight = 0;

    VkImage img = getImage();
    VkCopyMemoryToImageInfoEXT copyinfo = {};
    copyinfo.sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT;
    copyinfo.dstImage = img;
    copyinfo.dstImageLayout = m_layout_;
    copyinfo.regionCount = 1;
    copyinfo.pRegions = &region;
    auto vkCopyMemoryToImageEXT =
        reinterpret_cast<PFN_vkCopyMemoryToImageEXT>(get_host_image_copy_proc(
            "vkCopyMemoryToImage", "vkCopyMemoryToImageEXT"));
    if (vkCopyMemoryToImageEXT) {
        auto ret =
            vkCopyMemoryToImageEXT(m_vdev_->getLogicalDevice(), &copyinfo);
        if (ret != VK_SUCCESS) {
            printf("Fail to do vkCopyMemoryToImageEXT %d\n", ret);
            throw std::runtime_error("Fail to do vkCopyMemoryToImageEXT " +
                                     std::to_string(ret));
        }
    }
}

void VulkanImage::hostImageCopyToHost(void *ptr) {
    VkImageToMemoryCopyEXT region = {};
    region.sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY_EXT;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = m_layers_;
    region.imageExtent = m_dim_;
    region.pHostPointer = ptr;
    region.memoryRowLength = 0;
    region.memoryImageHeight = 0;

    VkImage img = getImage();
    VkCopyImageToMemoryInfoEXT copyinfo = {};
    copyinfo.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO_EXT;
    copyinfo.srcImage = img;
    copyinfo.srcImageLayout = m_layout_;
    copyinfo.regionCount = 1;
    copyinfo.pRegions = &region;
    auto vkCopyImageToMemoryEXT =
        reinterpret_cast<PFN_vkCopyImageToMemoryEXT>(get_host_image_copy_proc(
            "vkCopyImageToMemory", "vkCopyImageToMemoryEXT"));
    if (vkCopyImageToMemoryEXT) {
        auto ret =
            vkCopyImageToMemoryEXT(m_vdev_->getLogicalDevice(), &copyinfo);
        if (ret != VK_SUCCESS) {
            throw std::runtime_error("Fail to do vkCopyImageToMemoryEXT " +
                                     std::to_string(ret));
        }
    }
}
#endif

} // namespace vkop
