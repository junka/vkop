// Now that vkCreateCudaModuleNV works (needs a real queue), pin down the
// launch ABI. Generic: kernel name + arg list from argv. Reads back through the
// mapped pointer after a queue idle, so a "kernel didn't run" is separable from
// "the write isn't visible".
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <vector>
#define VKC(x) do{VkResult r_=(x); if(r_){printf("FAIL %s=%d line %d\n",#x,(int)r_,__LINE__);return 1;}}while(0)

static const char *g_kernel = "scale2";

int main(int argc, char **argv) {
    const char *ptx_path = argc > 1 ? argv[1] : "t.ptx";
    if (argc > 2) g_kernel = argv[2];
    std::ifstream f(ptx_path, std::ios::binary);
    std::vector<char> ptx((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    ptx.push_back(0);

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &ai;
    VkInstance inst; VKC(vkCreateInstance(&ici, 0, &inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, 0);
    std::vector<VkPhysicalDevice> ph(n); vkEnumeratePhysicalDevices(inst, &n, ph.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    for (auto p : ph) { VkPhysicalDeviceProperties q; vkGetPhysicalDeviceProperties(p, &q);
        if (strstr(q.deviceName, "NVIDIA")) pd = p; }
    if (!pd) { printf("no nvidia\n"); return 1; }

    uint32_t qfc = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, 0);
    std::vector<VkQueueFamilyProperties> qfp(qfc); vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfp.data());
    uint32_t qf = 0; for (uint32_t i = 0; i < qfc; i++) if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceCudaKernelLaunchFeaturesNV ckf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV};
    ckf.cudaKernelLaunchFeatures = VK_TRUE;
    VkPhysicalDeviceBufferDeviceAddressFeatures bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    bda.bufferDeviceAddress = VK_TRUE; bda.pNext = &ckf;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext = &bda;
    const char *exts[] = {"VK_NV_cuda_kernel_launch"};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = exts;
    VkDevice dev; VKC(vkCreateDevice(pd, &dci, 0, &dev));
    VkQueue queue; vkGetDeviceQueue(dev, qf, 0, &queue);

    auto CM = (PFN_vkCreateCudaModuleNV)vkGetDeviceProcAddr(dev, "vkCreateCudaModuleNV");
    auto CF = (PFN_vkCreateCudaFunctionNV)vkGetDeviceProcAddr(dev, "vkCreateCudaFunctionNV");
    auto CK = (PFN_vkCmdCudaLaunchKernelNV)vkGetDeviceProcAddr(dev, "vkCmdCudaLaunchKernelNV");
    VkCudaModuleCreateInfoNV mci{VK_STRUCTURE_TYPE_CUDA_MODULE_CREATE_INFO_NV};
    mci.dataSize = ptx.size(); mci.pData = ptx.data();
    VkCudaModuleNV mod; VkResult mr = CM(dev, &mci, 0, &mod);
    printf("module -> %d\n", mr); if (mr) return 1;
    VkCudaFunctionCreateInfoNV fci{VK_STRUCTURE_TYPE_CUDA_FUNCTION_CREATE_INFO_NV};
    fci.module = mod; fci.pName = g_kernel;
    VkCudaFunctionNV fn; VkResult fr = CF(dev, &fci, 0, &fn);
    printf("function '%s' -> %d\n", g_kernel, fr); if (fr) return 1;

    const int N = 1024;
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    auto mk = [&](VkDeviceSize sz, VkDeviceMemory *om) -> VkBuffer {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        auto ck = [](VkResult r, const char *w){ if(r){printf("FAIL %s=%d\n",w,(int)r);exit(1);} };
        VkBuffer b; ck(vkCreateBuffer(dev, &bci, 0, &b), "vkCreateBuffer");
        VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev, b, &r);
        uint32_t idx = 0; for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((r.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
                && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { idx = i; break; }
        VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &af; mai.allocationSize = r.size; mai.memoryTypeIndex = idx;
        VkDeviceMemory m; ck(vkAllocateMemory(dev, &mai, 0, &m), "vkAllocateMemory");
        ck(vkBindBufferMemory(dev, b, m, 0), "vkBindBufferMemory");
        *om = m; return b;
    };
    VkDeviceMemory min, mout; VkBuffer bin = mk(N * 4, &min), bout = mk(N * 4, &mout);
    VkBufferDeviceAddressInfo bi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bi.buffer = bin; VkDeviceAddress ain = vkGetBufferDeviceAddress(dev, &bi);
    bi.buffer = bout; VkDeviceAddress aout = vkGetBufferDeviceAddress(dev, &bi);
    void *pin, *pout; VKC(vkMapMemory(dev, min, 0, VK_WHOLE_SIZE, 0, &pin));
    VKC(vkMapMemory(dev, mout, 0, VK_WHOLE_SIZE, 0, &pout));
    float *fin = (float *)pin, *fo = (float *)pout;
    for (int i = 0; i < N; i++) { fin[i] = i * 0.5f; fo[i] = -1.0f; }

    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.queueFamilyIndex = qf;
    VkCommandPool pool; VKC(vkCreateCommandPool(dev, &cp, 0, &pool));
    VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cba.commandPool = pool; cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cba.commandBufferCount = 1;
    VkCommandBuffer cb; VKC(vkAllocateCommandBuffers(dev, &cba, &cb));
    VkCommandBufferBeginInfo cbb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; VKC(vkBeginCommandBuffer(cb, &cbb));

    uint64_t p_in = ain, p_out = aout; int32_t p_n = N;
    const void *params[] = {&p_in, &p_out, &p_n};
    VkCudaLaunchInfoNV li{VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV};
    li.function = fn; li.gridDimX = (N + 255) / 256; li.gridDimY = 1; li.gridDimZ = 1;
    li.blockDimX = 256; li.blockDimY = 1; li.blockDimZ = 1;
    li.paramCount = 3; li.pParams = params;
    CK(cb, &li);
    VKC(vkEndCommandBuffer(cb));

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VkResult sr = vkQueueSubmit(queue, 1, &si, 0);
    printf("submit -> %d\n", sr);
    VkResult wr = vkQueueWaitIdle(queue);
    printf("waitIdle -> %d\n", wr);

    printf("fo[0..3] = %.1f %.1f %.1f %.1f (want 0 1 2 3)\n", fo[0], fo[1], fo[2], fo[3]);
    printf("fo[0] still -1? %s\n", fo[0] == -1.0f ? "KERNEL DID NOT WRITE" : "wrote something");
    return 0;
}
