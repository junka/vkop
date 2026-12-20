// Copyright 2026 @junka
// dgc: VK_EXT_device_generated_commands compute PoC.
//
// Exercises the three pieces of the engine-side DGC PoC:
//   1. the device gate (VKOP_DGC=1 -> feature + extension enabled),
//   2. VulkanPipeline(indirect_bindable=true),
//   3. DgcBatch's execution set / layout / token buffer.
//
// Two tiny compute pipelines with identical interfaces but different bodies
// are put in one execution set. Eight sequences select a pipeline, push a
// 16-byte constant block and dispatch once. The probe runs four sequences on
// an implicit-preprocess batch, then builds a separate EXPLICIT_PREPROCESS
// batch and runs preprocess() + execute(preprocessed=true) twice (each call
// consuming a fresh preprocess region, per VUID 11142), checking the
// resulting SSBO against a host reference every time.
//
// This is a manual diagnostic (like the other tools/probes entries), not a
// ctest case: a device without the extension exits 0 with SKIP.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "probe_common.hpp"

#ifdef VK_EXT_device_generated_commands

#ifdef _WIN32
int setenv(const char *, const char *, int);
#endif

#include "include/logger.hpp"
#include "vulkan/DgcBatch.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanCommandBuffer.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanInstance.hpp"
#include "vulkan/VulkanPipeline.hpp"

namespace vkop {
namespace probes {
namespace dgc_probe {

namespace {

int failures = 0;

void check(bool cond, const char *what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

std::vector<uint32_t> load_spv(const char *path) {
    FILE *f = std::fopen(path, "rb");
    if (!f) {
        std::printf("FAIL: cannot open %s\n", path);
        return {};
    }
    std::fseek(f, 0, SEEK_END);
    const long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (bytes <= 0 || (bytes % 4) != 0) {
        std::fclose(f);
        std::printf("FAIL: %s is not a SPIR-V module\n", path);
        return {};
    }
    std::vector<uint32_t> spv(static_cast<size_t>(bytes) / 4);
    const size_t got = std::fread(spv.data(), 1, static_cast<size_t>(bytes), f);
    std::fclose(f);
    if (got != static_cast<size_t>(bytes)) {
        std::printf("FAIL: short read on %s\n", path);
        return {};
    }
    return spv;
}

struct SequenceCase {
    uint32_t pipeline;
    uint32_t index;
    uint32_t y;
    uint32_t z;
    uint32_t expected;
};

} // namespace

int run_dgc(int argc, char **argv) {
    (void)argc;
    (void)argv;
    // The feature reaches vkCreateDevice only when this is set. Done before
    // the instance/device exists so the feature chain sees it.
    setenv("VKOP_DGC", "1", 1);
    Logger::getInstance().setLevel(LOG_INFO);

    const auto &physical =
        VulkanInstance::getVulkanInstance().getPhysicalDevices();
    if (physical.empty()) {
        std::printf("SKIP: no Vulkan device\n");
        return 0;
    }

    // Try every enumerated device: the first one may be an iGPU without the
    // extension while a discrete GPU in the same machine has it.
    std::shared_ptr<VulkanDevice> dev;
    for (VkPhysicalDevice pd : physical) {
        try {
            auto candidate = std::make_shared<VulkanDevice>(pd);
            if (DgcBatch::supported(*candidate)) {
                dev = std::move(candidate);
                break;
            }
        } catch (const std::exception &e) {
            std::printf("device probe failed: %s\n", e.what());
        }
    }
    if (!dev) {
        std::printf("SKIP: VK_EXT_device_generated_commands not usable "
                    "(VKOP_DGC=1 set, need the extension + BDA + "
                    "maintenance5)\n");
        return 0;
    }
    std::printf("GPU: %s\n", dev->getDeviceName().c_str());
    const DeviceGeneratedCommandsInfo *dgc =
        dev->device_generated_commands_info();
    std::printf(
        "DGC: max_seq=%u tokens=%u stride=%u pipelines=%u stages=0x%x\n",
        dgc->maxSequenceCount, dgc->maxTokenCount, dgc->maxIndirectStride,
        dgc->maxPipelineCount, dgc->supportedStages);

    std::vector<uint32_t> spv_a = load_spv(DGC_PROBE_SPV_A);
    std::vector<uint32_t> spv_b = load_spv(DGC_PROBE_SPV_B);
    if (spv_a.empty() || spv_b.empty()) {
        return 1;
    }

    constexpr uint32_t kPushConstantBytes = 16;
    constexpr uint32_t kSequenceCount = 8;
    std::vector<VkDescriptorType> types{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    std::vector<uint32_t> out_words(kSequenceCount, 0);
    const VkDeviceSize out_bytes = out_words.size() * sizeof(uint32_t);

    auto out_buf = std::make_shared<VulkanBuffer>(
        dev, out_bytes,
        static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT),
        static_cast<VkMemoryPropertyFlags>(
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));

    // Two pipelines, same descriptor/push-constant interface, different
    // bodies: A writes y+z, B writes y*z+1000.
    auto pipe_a = std::make_unique<VulkanPipeline>(
        dev->getLogicalDevice(), types, kPushConstantBytes, spv_a.data(),
        static_cast<int>(spv_a.size() * 4), /*update_after_bind=*/false,
        /*required_subgroup_size=*/0, VK_NULL_HANDLE,
        /*spec=*/nullptr, /*indirect_bindable=*/true);
    auto pipe_b = std::make_unique<VulkanPipeline>(
        dev->getLogicalDevice(), types, kPushConstantBytes, spv_b.data(),
        static_cast<int>(spv_b.size() * 4), /*update_after_bind=*/false,
        /*required_subgroup_size=*/0, VK_NULL_HANDLE,
        /*spec=*/nullptr, /*indirect_bindable=*/true);

    // One descriptor set is enough: both pipelines use compatible layouts.
    VkDescriptorSet ds = pipe_a->allocDescriptorSets();
    VkDescriptorBufferInfo buffer_info{};
    buffer_info.buffer = out_buf->getBuffer();
    buffer_info.offset = 0;
    buffer_info.range = VK_WHOLE_SIZE;
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = ds;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer_info;
    pipe_a->updateDescriptorSets({write});

    std::vector<VulkanPipeline *> pipes{pipe_a.get(), pipe_b.get()};
    DgcBatch batch(dev, pipes, kSequenceCount, kPushConstantBytes,
                   /*explicit_preprocess=*/false);
    DgcBatch explicit_batch(dev, pipes, kSequenceCount, kPushConstantBytes,
                            /*explicit_preprocess=*/true);

    const SequenceCase cases[kSequenceCount] = {
        {0, 0, 1, 2, 3},      // A: 1+2
        {1, 1, 10, 20, 1200}, // B: 10*20+1000
        {0, 2, 5, 5, 10},     // A
        {1, 3, 7, 8, 1056},   // B
        {0, 4, 100, 23, 123}, // A
        {1, 5, 3, 4, 1012},   // B
        {0, 6, 0, 0, 0},      // A
        {1, 7, 1, 1, 1001},   // B
    };
    for (uint32_t i = 0; i < kSequenceCount; ++i) {
        const uint32_t pc[4] = {cases[i].index, cases[i].y, cases[i].z, 0};
        batch.write_sequence(i, cases[i].pipeline, pc, sizeof(pc), 1, 1, 1);
        explicit_batch.write_sequence(i, cases[i].pipeline, pc, sizeof(pc), 1,
                                      1, 1);
    }

    auto pool = std::make_shared<VulkanCommandPool>(dev);
    auto *out = static_cast<uint32_t *>(out_buf->getMappedMemory());
    if (!out) {
        std::printf("FAIL: output buffer is not host-visible\n");
        return 1;
    }

    // ---- implicit preprocessing -------------------------------------------
    {
        VulkanCommandBuffer cb(pool);
        cb.begin();
        cb.bind(*pipe_a, ds);
        batch.execute(cb.get(), 4, /*preprocessed=*/false);
        cb.end();
        cb.submit(dev->getComputeQueue());
        cb.wait();
        out_buf->invalidateMappedRange(0, out_bytes);

        for (uint32_t i = 0; i < 4; ++i) {
            const std::string what = "implicit sequence " + std::to_string(i);
            if (out[i] != cases[i].expected) {
                std::printf("FAIL: %s expected %u got %u\n", what.c_str(),
                            cases[i].expected, out[i]);
                ++failures;
            }
        }
        for (uint32_t i = 4; i < kSequenceCount; ++i) {
            check(out[i] == 0, "implicit run touched an unwritten sequence");
        }
    }

    // ---- explicit preprocess + execute ------------------------------------
    for (int round = 0; round < 2; ++round) {
        {
            VulkanCommandBuffer preprocess_cmd(pool);
            VulkanCommandBuffer state_cmd(pool);
            preprocess_cmd.begin();
            state_cmd.begin();
            explicit_batch.preprocess(preprocess_cmd.get(), state_cmd.get(),
                                      kSequenceCount);
            // The snapshot is taken when preprocess is recorded; the state
            // command buffer may be ended (and later destroyed) immediately.
            state_cmd.end();
            preprocess_cmd.end();
            preprocess_cmd.submit(dev->getComputeQueue());
            preprocess_cmd.wait();
        }
        {
            VulkanCommandBuffer cb(pool);
            cb.begin();
            cb.bind(*pipe_a, ds);
            explicit_batch.execute(cb.get(), kSequenceCount,
                                   /*preprocessed=*/true);
            cb.end();
            cb.submit(dev->getComputeQueue());
            cb.wait();
            out_buf->invalidateMappedRange(0, out_bytes);

            for (uint32_t i = 0; i < kSequenceCount; ++i) {
                if (out[i] != cases[i].expected) {
                    std::printf("FAIL: preprocessed sequence %u expected %u "
                                "got %u (round %d)\n",
                                i, cases[i].expected, out[i], round);
                    ++failures;
                }
            }
        }
        explicit_batch.retire(1);
    }

    if (failures == 0) {
        std::printf("PASS: DGC implicit + preprocessed sequences match\n");
        return 0;
    }
    std::printf("FAILED: %d check(s)\n", failures);
    return 1;
}

} // namespace dgc_probe
} // namespace probes
} // namespace vkop

namespace vkop {
namespace probes {
namespace dgc_probe {
REGISTER_PROBE("dgc", "VK_EXT_device_generated_commands compute PoC", nullptr,
               run_dgc);
}
} // namespace probes
} // namespace vkop

#else // !VK_EXT_device_generated_commands

namespace vkop {
namespace probes {
namespace dgc_probe {
int run_dgc(int, char **) {
    std::printf(
        "SKIP: built without VK_EXT_device_generated_commands headers\n");
    return 0;
}
} // namespace dgc_probe
} // namespace probes
} // namespace vkop

namespace vkop {
namespace probes {
namespace dgc_probe {
REGISTER_PROBE("dgc", "VK_EXT_device_generated_commands compute PoC", nullptr,
               run_dgc);
}
} // namespace probes
} // namespace vkop

#endif // VK_EXT_device_generated_commands
