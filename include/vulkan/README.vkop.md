# Vendored Vulkan headers

Source: https://github.com/KhronosGroup/Vulkan-Headers
Tag: `vulkan-sdk-1.4.363.0`
Commit: `6802bb4733b63ed5efd3adb308a6c885ef180ea1`
`VK_HEADER_VERSION`: 363
License: Apache-2.0 OR MIT (see `LICENSE.md` and `LICENSES/` here)

Vendored so every build compiles against the same header version regardless of
the Vulkan loader/ICD installed at runtime. The engine dlopen()s `libvulkan`
(`vulkan/VulkanLib.cpp`) and gates features at runtime, so a 1.4 header build
still runs on older loaders: the instance version is clamped to the loader's
`vkEnumerateInstanceVersion` result, and extension entry points are resolved
with `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr`.

`include/vulkan/` and `include/vk_video/` must stay siblings: `vulkan_core.h`
includes `"vk_video/..."` by that relative path.

Refresh by replacing both directories from the same upstream tag and updating
this file.
