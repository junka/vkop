// Copyright 2025 @junka
#include "vulkan/VulkanLib.hpp"

#include "include/logger.hpp"

namespace vkop {

VulkanLib::VulkanLib() {
#ifdef __APPLE__
    lib_ = dlopen("libvulkan.dylib", RTLD_LAZY | RTLD_LOCAL);
    if (!lib_)
        lib_ = dlopen("libvulkan.1.dylib", RTLD_LAZY | RTLD_LOCAL);
    if (!lib_)
        lib_ = dlopen("libMoltenVK.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!lib_ && getenv("DYLD_FALLBACK_LIBRARY_PATH") == nullptr)
        lib_ = dlopen("/usr/local/lib/libvulkan.dylib", RTLD_NOW | RTLD_LOCAL);
#elif defined(__ANDROID__)
    // Android ships the loader as libvulkan.so (no versioned .so.1 symlink).
    lib_ = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
#elif defined __linux__
    lib_ = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib_)
        lib_ = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
#elif defined(__MSYS__)
    lib_ = dlopen("vulkan-1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib_) {
        lib_ =
            dlopen("/c/Windows/System32/vulkan-1.dll", RTLD_LAZY | RTLD_LOCAL);
    }
#elif defined(_WIN32)
    lib_ = LoadLibraryA("vulkan-1.dll");
    if (!lib_) {
        lib_ = LoadLibraryA("C:\\Windows\\System32\\vulkan-1.dll");
    }
#else
#error "Unsupported platform"
#endif
    if (!lib_) {
        LOG_ERROR("Failed to load vulkan library");
        return;
    }

    // Some platform loaders (older Android libvulkan.so) export only the
    // core Vulkan 1.0 entry points as symbols; newer ones are reachable
    // through vkGetInstanceProcAddr(VK_NULL_HANDLE, name). Try the symbol
    // first, then that fallback, so a newer function missing on an older
    // loader stays nullptr instead of reading uninitialized.
    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        get_proc_address("vkGetInstanceProcAddr"));
#define PFN(name)                                                              \
    name = reinterpret_cast<PFN_##name>(get_proc_address(#name));              \
    if ((name) == nullptr && gipa != nullptr) {                                \
        name = reinterpret_cast<PFN_##name>(                                   \
            gipa(VK_NULL_HANDLE, #name));                                      \
    }                                                                          \
    assert((name) != nullptr);
    VK_FUNCTION_LIST
#undef PFN
}

VulkanLib::~VulkanLib() {
    if (lib_) {
#ifdef _WIN32
        FreeLibrary(static_cast<HINSTANCE>(lib_));
#else
        dlclose(lib_);
#endif
    }
}

void *VulkanLib::get_proc_address(const char *name) {
#ifdef _WIN32
    return reinterpret_cast<void *>(
        GetProcAddress(static_cast<HINSTANCE>(lib_), name));
#else
    return dlsym(lib_, name);
#endif
}

} // namespace vkop
