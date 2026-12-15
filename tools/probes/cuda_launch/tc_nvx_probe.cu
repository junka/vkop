// Does tcgen05 work through the Vulkan NVX path vkop launches kernels with?
// Minimal: load a PTX/cubin, launch vkop_tc_alloc(int*) on one grid, read marks.
// The marks tell us the exact stage: 10 reached, 20 alloc survived, 30 dealloc.
//
// HOST AND DEVICE IN ONE TRANSLATION UNIT. The carrier used to be
// kernels/tc_alloc_probe.cu compiled separately; folding it in means the PTX this
// driver loads is built from the file it lives in:
//   nvcc -ptx -arch=sm_101a -o tc_alloc_probe.ptx tc_nvx_probe.cu
// (PTX, not a cubin: vkCreateCuModuleNVX on b3 takes PTX. The tcgen05 ops then
// fail the driver's PTX JIT, which is the point of the probe.)
#include <cstdint>
#include <cstdio>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ unsigned sm_u(const void*p){return(unsigned)__cvta_generic_to_shared(p);}
// tcgen05.alloc is warp-wide (.sync.aligned): exactly one full warp must run it.
extern "C" __global__ void __launch_bounds__(128)
vkop_tc_alloc(int* out) {
    __shared__ __align__(8) unsigned tmem[1];
    int tid=threadIdx.x;
    if(tid==0) out[0]=10;
    __syncthreads();
    if(tid<32){ // warp 0, all lanes
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"::"r"(sm_u(tmem)),"r"(32));
    }
    __syncthreads();
    if(tid==0) out[1]=20;
    unsigned taddr=tmem[0];
    if(tid==0) out[2]=(int)taddr;
    __syncthreads();
    if(tid<32){
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"::"r"(taddr),"r"(32));
    }
    if(tid==0) out[3]=30;
}
#else
extern "C" __global__ void vkop_tc_alloc(int* out){ out[0]=-1; }
#endif

// ======================= host driver =======================
// The kernel above is compiled to the .ptx this driver loads with
// `nvcc -ptx tc_nvx_probe.cpp`; building through the NVX path needs PTX, not a
// cubin, because that is what vkCreateCuModuleNVX accepts on b3.
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <vector>
#define VKC(x) do{VkResult r_=(x); if(r_){printf("FAIL %s=%d line %d\n",#x,(int)r_,__LINE__);return 1;}}while(0)

int main(int argc, char **argv) {
    const char *mod_path = argc > 1 ? argv[1] : "tc_alloc_probe.ptx";
    std::ifstream f(mod_path, std::ios::binary);
    std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    blob.push_back(0);

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &ai;
    VkInstance inst; VKC(vkCreateInstance(&ici, 0, &inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, 0);
    std::vector<VkPhysicalDevice> ph(n); vkEnumeratePhysicalDevices(inst, &n, ph.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    for (auto p : ph) { VkPhysicalDeviceProperties q; vkGetPhysicalDeviceProperties(p, &q);
        printf("dev: %s\n", q.deviceName);
        if (strstr(q.deviceName, "NVIDIA")) pd = p; }
    if (!pd) { printf("no nvidia\n"); return 1; }

    uint32_t qfc = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, 0);
    std::vector<VkQueueFamilyProperties> qfp(qfc); vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfp.data());
    uint32_t qf = 0; for (uint32_t i = 0; i < qfc; i++) if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceBufferDeviceAddressFeatures bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    bda.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext = &bda;
    const char *exts[] = {"VK_NVX_binary_import", "VK_KHR_buffer_device_address"};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2; dci.ppEnabledExtensionNames = exts;
    VkDevice dev; VKC(vkCreateDevice(pd, &dci, 0, &dev));
    VkQueue queue; vkGetDeviceQueue(dev, qf, 0, &queue);

    auto CM = (PFN_vkCreateCuModuleNVX)vkGetDeviceProcAddr(dev, "vkCreateCuModuleNVX");
    auto CF = (PFN_vkCreateCuFunctionNVX)vkGetDeviceProcAddr(dev, "vkCreateCuFunctionNVX");
    auto CK = (PFN_vkCmdCuLaunchKernelNVX)vkGetDeviceProcAddr(dev, "vkCmdCuLaunchKernelNVX");
    VkCuModuleCreateInfoNVX mci{VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX};
    mci.dataSize = blob.size(); mci.pData = blob.data();
    VkCuModuleNVX mod; VkResult mr = CM(dev, &mci, 0, &mod);
    printf("module -> %d\n", mr); if (mr) return 1;
    VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX};
    fci.module = mod; fci.pName = "vkop_tc_alloc";
    VkCuFunctionNVX fn; VkResult fr = CF(dev, &fci, 0, &fn);
    printf("function vkop_tc_alloc -> %d\n", fr); if (fr) return 1;

    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = 64; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBuffer b; VKC(vkCreateBuffer(dev, &bci, 0, &b));
    VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev, b, &r);
    uint32_t idx = 0; for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((r.memoryTypeBits & (1u<<i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { idx = i; break; }
    VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &af; mai.allocationSize = r.size; mai.memoryTypeIndex = idx;
    VkDeviceMemory m; VKC(vkAllocateMemory(dev, &mai, 0, &m));
    VKC(vkBindBufferMemory(dev, b, m, 0));
    VkBufferDeviceAddressInfo bi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO}; bi.buffer = b;
    VkDeviceAddress ad = vkGetBufferDeviceAddress(dev, &bi);
    void *p; VKC(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, &p));
    int *marks = (int*)p; for (int i=0;i<4;i++) marks[i] = -9;

    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.queueFamilyIndex = qf;
    VkCommandPool pool; VKC(vkCreateCommandPool(dev, &cp, 0, &pool));
    VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cba.commandPool = pool; cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cba.commandBufferCount = 1;
    VkCommandBuffer cb; VKC(vkAllocateCommandBuffers(dev, &cba, &cb));

    uint64_t pa = ad;
    const void *params[] = {&pa};
    VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX};
    li.function = fn; li.gridDimX = 1; li.gridDimY = 1; li.gridDimZ = 1;
    li.blockDimX = 128; li.blockDimY = 1; li.blockDimZ = 1;
    li.sharedMemBytes = 0; li.paramCount = 1; li.pParams = params;

    VkCommandBufferBeginInfo cbb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; VKC(vkBeginCommandBuffer(cb, &cbb));
    CK(cb, &li);
    VKC(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VkResult sr = vkQueueSubmit(queue, 1, &si, 0);
    printf("submit -> %d\n", sr);
    VkResult wr = vkQueueWaitIdle(queue);
    printf("waitIdle -> %d\n", wr);
    printf("marks: %d %d taddr=%d %d  (want 10 20 .. 30)\n", marks[0], marks[1], marks[2], marks[3]);
    return 0;
}