// Prove BYTES flow both ways on a CUDA-allocated, Vulkan-imported dmabuf:
//   CUDA writes a pattern -> Vulkan reads it (via a Vulkan copy to a host buf).
// If Vulkan sees CUDA's pattern, the shared buffer is real (not just handle-import).
#include <vulkan/vulkan.h>
#include <cuda.h>
#include <cstdio>
#include <cstring>
#include <vector>
#define VKC(x) do{VkResult r_=(x); if(r_){printf("FAIL %s=%d\n",#x,(int)r_);return 1;}}while(0)
#define DRV(x) do{CUresult r_=(x); if(r_){printf("CU %s=%d\n",#x,(int)r_);return 2;}}while(0)
int main(){
  DRV(cuInit(0)); CUdevice d; DRV(cuDeviceGet(&d,0)); CUcontext ctx; DRV(cuCtxCreate(&ctx,0,d));
  CUmemAllocationProp p{}; p.type=CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type=CU_MEM_LOCATION_TYPE_DEVICE; p.location.id=0;
  p.requestedHandleTypes=CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  size_t g=0; DRV(cuMemGetAllocationGranularity(&g,&p,CU_MEM_ALLOC_GRANULARITY_MINIMUM)); size_t SZ=2*g;
  CUmemGenericAllocationHandle gh; DRV(cuMemCreate(&gh,SZ,&p,0));
  int fd=-1; DRV(cuMemExportToShareableHandle(&fd,gh,CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,0));
  CUdeviceptr ptr=0; DRV(cuMemAddressReserve(&ptr,SZ,0,0,0)); DRV(cuMemMap(ptr,SZ,0,gh,0));
  CUmemAccessDesc ad{}; ad.location.type=CU_MEM_LOCATION_TYPE_DEVICE; ad.location.id=0; ad.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  DRV(cuMemSetAccess(ptr,SZ,&ad,1));
  const int N=256; std::vector<int> w(N); for(int i=0;i<N;i++) w[i]=i*11+5;
  DRV(cuMemcpyHtoD(ptr,w.data(),N*4));
  // CUDA write visible before we read
  DRV(cuCtxSynchronize());

  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion=VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo=&ai;
  VkInstance inst; VKC(vkCreateInstance(&ici,0,&inst));
  uint32_t n=0; vkEnumeratePhysicalDevices(inst,&n,0);
  std::vector<VkPhysicalDevice> ph(n); vkEnumeratePhysicalDevices(inst,&n,ph.data());
  VkPhysicalDevice pd=ph[0];
  uint32_t qfc=0; vkGetPhysicalDeviceQueueFamilyProperties(pd,&qfc,0);
  std::vector<VkQueueFamilyProperties> qfp(qfc); vkGetPhysicalDeviceQueueFamilyProperties(pd,&qfc,qfp.data());
  uint32_t qf=0; for(uint32_t i=0;i<qfc;i++) if(qfp[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qf=i;break;}
  float prio=1.f; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex=qf;qci.queueCount=1;qci.pQueuePriorities=&prio;
  const char* exts[]={"VK_KHR_external_memory_fd","VK_KHR_external_memory"};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount=1;dci.pQueueCreateInfos=&qci;dci.enabledExtensionCount=2;dci.ppEnabledExtensionNames=exts;
  VkDevice vkd; VKC(vkCreateDevice(pd,&dci,0,&vkd));
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  VkExternalMemoryBufferCreateInfo embi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO}; embi.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bci.pNext=&embi; bci.size=SZ;
  bci.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer b; VKC(vkCreateBuffer(vkd,&bci,0,&b));
  VkMemoryRequirements r; vkGetBufferMemoryRequirements(vkd,b,&r);
  uint32_t mi=0; for(uint32_t i=0;i<mp.memoryTypeCount;i++) if(r.memoryTypeBits&(1u<<i)){mi=i;break;}
  VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO}; dai.buffer=b;
  VkImportMemoryFdInfoKHR ifi{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR}; ifi.pNext=&dai; ifi.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; ifi.fd=fd;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.pNext=&ifi; mai.allocationSize=SZ; mai.memoryTypeIndex=mi;
  VkDeviceMemory vm; VKC(vkAllocateMemory(vkd,&mai,0,&vm)); VKC(vkBindBufferMemory(vkd,b,vm,0));
  // host-visible staging to copy out
  VkBufferCreateInfo hbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; hbci.size=SZ;
  hbci.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer hb; VKC(vkCreateBuffer(vkd,&hbci,0,&hb));
  VkMemoryRequirements hr; vkGetBufferMemoryRequirements(vkd,hb,&hr);
  uint32_t hi=0; for(uint32_t i=0;i<mp.memoryTypeCount;i++)
    if((hr.memoryTypeBits&(1u<<i))&&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
       &&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)){hi=i;break;}
  VkMemoryAllocateInfo hmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; hmai.allocationSize=hr.size; hmai.memoryTypeIndex=hi;
  VkDeviceMemory hm2; VKC(vkAllocateMemory(vkd,&hmai,0,&hm2)); VKC(vkBindBufferMemory(vkd,hb,hm2,0));
  VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.queueFamilyIndex=qf;
  VkCommandPool pool; VKC(vkCreateCommandPool(vkd,&cp,0,&pool));
  VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cba.commandPool=pool;cba.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cba.commandBufferCount=1;
  VkCommandBuffer cb; VKC(vkAllocateCommandBuffers(vkd,&cba,&cb));
  VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; cbbi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VKC(vkBeginCommandBuffer(cb,&cbbi));
  VkBufferCopy cp2{0,0,(VkDeviceSize)N*4}; vkCmdCopyBuffer(cb,b,hb,1,&cp2);
  VKC(vkEndCommandBuffer(cb));
  VkQueue queue; vkGetDeviceQueue(vkd,qf,0,&queue);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&cb;
  VKC(vkQueueSubmit(queue,1,&si,0)); VKC(vkQueueWaitIdle(queue));
  void* pm; VKC(vkMapMemory(vkd,hm2,0,VK_WHOLE_SIZE,0,&pm));
  int bad=0; for(int i=0;i<N;i++) if(((int*)pm)[i]!=i*11+5) bad++;
  printf("Vulkan read of CUDA-written pattern: bad=%d [0]=%d [255]=%d (want %d)\n",bad,((int*)pm)[0],((int*)pm)[255],255*11+5);
  printf("%s\n", bad==0?"BYTE-LEVEL SHARE OK":"SHARE BROKEN");
  return 0;
}
