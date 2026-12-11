#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <vector>
typedef int CUresult; typedef void* CUdevice; typedef void* CUcontext; typedef void* CUexternalMemory;
typedef unsigned long long CUdeviceptr;
// CUDA_EXTERNAL_MEMORY_HANDLE_DESC_v1 (from cuda.h)
struct HDesc { int type; union { int fd; struct { void* h; const void* name; } win32; const void* nvSci; } handle;
               unsigned long long size; unsigned int flags; unsigned int reserved[16]; };
struct BDesc { unsigned long long offset; unsigned long long size; unsigned int flags; unsigned int reserved[16]; };
#define VKC(x) do{VkResult r_=(x); if(r_){printf("FAIL %s=%d\n",#x,(int)r_);return 1;}}while(0)
int main(){
  void* h=dlopen("libcuda.so.1",RTLD_NOW); if(!h){printf("nocuda:%s\n",dlerror());return 1;}
  auto cuInit=(CUresult(*)(unsigned))dlsym(h,"cuInit");
  auto cuDeviceGet=(CUresult(*)(CUdevice*,int))dlsym(h,"cuDeviceGet");
  auto cuCtxCreate=(CUresult(*)(CUcontext*,unsigned,CUdevice))dlsym(h,"cuCtxCreate");
  auto cuImportExternalMemory=(CUresult(*)(CUexternalMemory*,const HDesc*))dlsym(h,"cuImportExternalMemory");
  auto cuExternalMemoryGetMappedBuffer=(CUresult(*)(CUdeviceptr*,CUexternalMemory,const BDesc*))dlsym(h,"cuExternalMemoryGetMappedBuffer");
  auto cuMemcpyDtoH=(CUresult(*)(void*,CUdeviceptr,size_t))dlsym(h,"cuMemcpyDtoH");
  auto cuMemcpyHtoD=(CUresult(*)(CUdeviceptr,const void*,size_t))dlsym(h,"cuMemcpyHtoD");
  auto cuDeviceGetAttribute=(CUresult(*)(int*,int,CUdevice))dlsym(h,"cuDeviceGetAttribute");

  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion=VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo=&ai;
  VkInstance inst; VKC(vkCreateInstance(&ici,0,&inst));
  uint32_t n=0; vkEnumeratePhysicalDevices(inst,&n,0);
  std::vector<VkPhysicalDevice> ph(n); vkEnumeratePhysicalDevices(inst,&n,ph.data());
  VkPhysicalDevice pd=ph[0];
  uint32_t qfc=0; vkGetPhysicalDeviceQueueFamilyProperties(pd,&qfc,0);
  std::vector<VkQueueFamilyProperties> qfp(qfc); vkGetPhysicalDeviceQueueFamilyProperties(pd,&qfc,qfp.data());
  uint32_t qf=0; for(uint32_t i=0;i<qfc;i++) if(qfp[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qf=i;break;}
  float prio=1.f; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex=qf; qci.queueCount=1; qci.pQueuePriorities=&prio;
  const char* exts[]={"VK_KHR_external_memory_fd","VK_KHR_external_memory"};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci; dci.enabledExtensionCount=2; dci.ppEnabledExtensionNames=exts;
  VkDevice dev; VKC(vkCreateDevice(pd,&dci,0,&dev));
  auto GetMemFd=(PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(dev,"vkGetMemoryFdKHR");
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  const size_t SZ=4096;
  VkExternalMemoryBufferCreateInfo embi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  embi.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.pNext=&embi; bci.size=SZ; bci.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer b; VKC(vkCreateBuffer(dev,&bci,0,&b));
  VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev,b,&r);
  uint32_t idx=0; for(uint32_t i=0;i<mp.memoryTypeCount;i++)
    if((r.memoryTypeBits&(1u<<i))&&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
       &&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)){idx=i;break;}
  VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO}; dai.buffer=b;
  VkExportMemoryAllocateInfo emai{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  emai.pNext=&dai; emai.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext=&emai; mai.allocationSize=r.size; mai.memoryTypeIndex=idx;
  VkDeviceMemory m; VKC(vkAllocateMemory(dev,&mai,0,&m)); VKC(vkBindBufferMemory(dev,b,m,0));
  VkMemoryGetFdInfoKHR gfdi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gfdi.memory=m; gfdi.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  int fd=-1; VKC(GetMemFd(dev,&gfdi,&fd)); printf("dmabuf fd=%d\n",fd);
  void* mapped; VKC(vkMapMemory(dev,m,0,VK_WHOLE_SIZE,0,&mapped));
  for(int i=0;i<64;i++) ((int*)mapped)[i]=i*7+1;

  cuInit(0); CUdevice cd; if(cuDeviceGet(&cd,0)){printf("devget\n");return 2;}
  int dmabufsup=-1; if(cuDeviceGetAttribute) cuDeviceGetAttribute(&dmabufsup,124,cd);
  printf("CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED=%d\n",dmabufsup);
  CUcontext ctx; printf("ctxcreate=%d\n",(int)cuCtxCreate(&ctx,0,cd));
  HDesc hd{}; hd.type=1; hd.handle.fd=fd; hd.size=SZ; hd.flags=1; // DEDICATED
  CUexternalMemory ext; CUresult ir=cuImportExternalMemory(&ext,&hd);
  printf("cuImportExternalMemory -> %d\n",(int)ir); if(ir) return 2;
  BDesc bd{}; bd.offset=0; bd.size=SZ; CUdeviceptr ptr; CUresult mr=cuExternalMemoryGetMappedBuffer(&ptr,ext,&bd);
  printf("GetMappedBuffer -> %d ptr=0x%llx\n",(int)mr,(unsigned long long)ptr); if(mr) return 2;
  int got[64]={0}; cuMemcpyDtoH(got,ptr,sizeof(got));
  int bad=0; for(int i=0;i<64;i++) if(got[i]!=i*7+1) bad++;
  printf("CUDA read Vulkan-written: bad=%d [0]=%d [63]=%d\n",bad,got[0],got[63]);
  int w[64]; for(int i=0;i<64;i++) w[i]=100000+i; cuMemcpyHtoD(ptr,w,sizeof(w));
  bad=0; for(int i=0;i<64;i++) if(((int*)mapped)[i]!=100000+i) bad++;
  printf("Vulkan read CUDA-written: bad=%d [63]=%d\n",bad,((int*)mapped)[63]);
  printf("%s\n",(bad==0&&got[0]==1&&got[63]==442)?"INTEROP OK":"INTEROP BROKEN");
  return 0;
}
