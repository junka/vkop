// Missing combination: Vulkan allocates + exports dmabuf, CUDA imports it via
// the VMM API cuMemImportFromShareableHandle (not the legacy
// cuImportExternalMemory). If this works, vkop's existing tensors can be used
// in place -- no allocator change.
#include <vulkan/vulkan.h>
#include <cuda.h>
#include <cstdio>
#include <cstring>
#include <vector>
#define VKC(x) do{VkResult r_=(x); if(r_){printf("FAIL %s=%d\n",#x,(int)r_);return 1;}}while(0)
#define DRV(x) do{CUresult r_=(x); if(r_){printf("CU %s=%d\n",#x,(int)r_);return 2;}}while(0)
int main(){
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
  auto GetMemFd=(PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(vkd,"vkGetMemoryFdKHR");
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  size_t SZ=2*1024*1024; // >= 2MB gran
  VkExternalMemoryBufferCreateInfo embi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO}; embi.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bci.pNext=&embi; bci.size=SZ;
  bci.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer b; VKC(vkCreateBuffer(vkd,&bci,0,&b));
  VkMemoryRequirements r; vkGetBufferMemoryRequirements(vkd,b,&r);
  // device-local for a real tensor
  uint32_t mi=0; for(uint32_t i=0;i<mp.memoryTypeCount;i++) if((r.memoryTypeBits&(1u<<i))&&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)){mi=i;break;}
  VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO}; dai.buffer=b;
  VkExportMemoryAllocateInfo emai{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO}; emai.pNext=&dai; emai.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.pNext=&emai; mai.allocationSize=r.size; mai.memoryTypeIndex=mi;
  VkDeviceMemory vm; VKC(vkAllocateMemory(vkd,&mai,0,&vm)); VKC(vkBindBufferMemory(vkd,b,vm,0));
  VkMemoryGetFdInfoKHR gfdi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR}; gfdi.memory=vm; gfdi.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  int fd=-1; VKC(GetMemFd(vkd,&gfdi,&fd)); printf("vk dmabuf fd=%d sz=%zu\n",fd,r.size);

  DRV(cuInit(0)); CUdevice d; DRV(cuDeviceGet(&d,0)); CUcontext ctx; DRV(cuCtxCreate(&ctx,0,d));
  // VMM import
  CUmemGenericAllocationHandle gh;
  CUresult ir=cuMemImportFromShareableHandle(&gh,(void*)(long)fd,CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
  const char* es="?"; cuGetErrorString(ir,&es);
  printf("cuMemImportFromShareableHandle(POSIX_FD) = %d (%s)\n",(int)ir,es);
  if(ir) return 2;
  CUdeviceptr ptr=0; DRV(cuMemAddressReserve(&ptr,r.size,0,0,0));
  DRV(cuMemMap(ptr,r.size,0,gh,0));
  CUmemAccessDesc ad{}; ad.location.type=CU_MEM_LOCATION_TYPE_DEVICE; ad.location.id=0; ad.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  DRV(cuMemSetAccess(ptr,r.size,&ad,1));
  std::vector<int> w(256); for(int i=0;i<256;i++) w[i]=i*13+2;
  DRV(cuMemcpyHtoD(ptr,w.data(),256*4)); DRV(cuCtxSynchronize());
  // Vulkan reads via copy to host buffer
  VkBufferCreateInfo hb{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; hb.size=SZ; hb.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer hbuf; VKC(vkCreateBuffer(vkd,&hb,0,&hbuf));
  VkMemoryRequirements hr; vkGetBufferMemoryRequirements(vkd,hbuf,&hr);
  uint32_t hi=0; for(uint32_t i=0;i<mp.memoryTypeCount;i++) if((hr.memoryTypeBits&(1u<<i))&&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)&&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)){hi=i;break;}
  VkMemoryAllocateInfo hm{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; hm.allocationSize=hr.size; hm.memoryTypeIndex=hi;
  VkDeviceMemory hmem; VKC(vkAllocateMemory(vkd,&hm,0,&hmem)); VKC(vkBindBufferMemory(vkd,hbuf,hmem,0));
  VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.queueFamilyIndex=qf; VkCommandPool pool; VKC(vkCreateCommandPool(vkd,&cp,0,&pool));
  VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cba.commandPool=pool;cba.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cba.commandBufferCount=1;
  VkCommandBuffer cb; VKC(vkAllocateCommandBuffers(vkd,&cba,&cb));
  VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; cbbi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; VKC(vkBeginCommandBuffer(cb,&cbbi));
  VkBufferCopy c2{0,0,(VkDeviceSize)1024}; vkCmdCopyBuffer(cb,b,hbuf,1,&c2); VKC(vkEndCommandBuffer(cb));
  VkQueue q; vkGetDeviceQueue(vkd,qf,0,&q);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1;si.pCommandBuffers=&cb;
  VKC(vkQueueSubmit(q,1,&si,0)); VKC(vkQueueWaitIdle(q));
  void* pm; VKC(vkMapMemory(vkd,hmem,0,VK_WHOLE_SIZE,0,&pm));
  int bad=0; for(int i=0;i<256;i++) if(((int*)pm)[i]!=i*13+2) bad++;
  printf("Vulkan read of CUDA-written (on vk-allocated mem): bad=%d [0]=%d [255]=%d\n",bad,((int*)pm)[0],((int*)pm)[255]);
  printf("%s\n", bad==0?"VK->CUDA VMM IMPORT + SHARE OK":"BROKEN");
  return 0;
}
