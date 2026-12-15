// END-TO-END proof of the libcuda fallback bridge on Thor:
//   1. Vulkan allocates the GEMM operands (A, B, C) as EXPORTABLE dmabuf memory
//      and hands out fds  -- the way the bridge will get vkop's own buffers.
//   2. CUDA imports each fd via VMM (cuMemImportFromShareableHandle) and maps it.
//   3. The SHIPPED cp.async kernel (gemm_f16_swz) is launched through libcuda on
//      those mapped pointers, at STAGES=4 (64 KiB dynamic smem) -- the deeper
//      pipeline the NVX path's 49152-byte cap forbids.
//   4. The result is read back through Vulkan and checked bit-exact.
// If this passes, the fallback bridge is proven: same kernel, same memory, just
// a libcuda launch instead of NVX, with libcuda's full smem headroom.
#include <vulkan/vulkan.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#define VKC(x) do{VkResult r_=(x); if(r_){printf("FAIL %s=%d line %d\n",#x,(int)r_,__LINE__);return 1;}}while(0)
#define DRV(x) do{CUresult r_=(x); if(r_){printf("CU %s=%d line %d\n",#x,(int)r_,__LINE__);return 2;}}while(0)
#define VKX(x) do{VkResult r_=(x); if(r_){printf("FAIL %s=%d line %d\n",#x,(int)r_,__LINE__);exit(1);}}while(0)
#define DRX(x) do{CUresult r_=(x); if(r_){printf("CU %s=%d line %d\n",#x,(int)r_,__LINE__);exit(1);}}while(0)

static float wpat(int j){ return (float)((j % 7) - 3); }

struct VkBuf { VkBuffer b; VkDeviceMemory m; size_t sz; int fd; };

int main(int argc,char**argv){
  const char* cub = argc>1?argv[1]:"gemm_swz_s4.cubin";
  int M=argc>2?atoi(argv[2]):512, N=argc>3?atoi(argv[3]):512, K=argc>4?atoi(argv[4]):512;
  int dyn_smem = argc>5?atoi(argv[5]):65536;

  // ---- Vulkan instance/device with external memory ----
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
  VkPhysicalDeviceBufferDeviceAddressFeatures bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
  bda.bufferDeviceAddress=VK_TRUE;
  VkPhysicalDeviceFeatures2 f2s{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2s.pNext=&bda;
  const char* exts[]={"VK_KHR_external_memory_fd","VK_KHR_external_memory","VK_KHR_buffer_device_address"};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext=&f2s; dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci;
  dci.enabledExtensionCount=3; dci.ppEnabledExtensionNames=exts;
  VkDevice vkd; VKC(vkCreateDevice(pd,&dci,0,&vkd));
  auto GetMemFd=(PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(vkd,"vkGetMemoryFdKHR");
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  VkQueue q; vkGetDeviceQueue(vkd,qf,0,&q);

  // helper: create an exportable device-local BDA buffer, return fd
  auto mkbuf=[&](size_t bytes, VkBufferUsageFlags usage)->VkBuf{
    const size_t GRAN=2097152; bytes=((bytes+GRAN-1)/GRAN)*GRAN;
    VkExternalMemoryBufferCreateInfo embi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    embi.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.pNext=&embi; bci.size=bytes; bci.usage=usage|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer b; if(vkCreateBuffer(vkd,&bci,0,&b)){printf("cbuf fail\n");exit(1);}
    VkMemoryRequirements r; vkGetBufferMemoryRequirements(vkd,b,&r);
    size_t SZ=r.size;
    uint32_t mi=0; for(uint32_t i=0;i<mp.memoryTypeCount;i++)
      if((r.memoryTypeBits&(1u<<i))&&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)){mi=i;break;}
    VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO}; dai.buffer=b;
    VkExportMemoryAllocateInfo emai{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    emai.pNext=&dai; emai.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    af.flags=VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT; af.pNext=&emai;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext=&af; mai.allocationSize=SZ; mai.memoryTypeIndex=mi;
    VkDeviceMemory m; if(vkAllocateMemory(vkd,&mai,0,&m)){printf("amem fail\n");exit(1);}
    if(vkBindBufferMemory(vkd,b,m,0)){printf("bind fail\n");exit(1);}
    VkMemoryGetFdInfoKHR gf{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    gf.memory=m; gf.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    int fd=-1; if(GetMemFd(vkd,&gf,&fd)){printf("getfd fail\n");exit(1);}
    return {b,m,SZ,fd};
  };
  auto aN=(size_t)M*K, bN=(size_t)K*N, cN=(size_t)M*N;
  VkBuf A=mkbuf(aN*2,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  VkBuf B=mkbuf(bN*2,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  VkBuf C=mkbuf(cN*2,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  printf("Vulkan exportable buffers: A fd=%d(%zu) B fd=%d(%zu) C fd=%d(%zu)\n",A.fd,A.sz,B.fd,B.sz,C.fd,C.sz);

  // ---- upload A (ones) and B (wpat) via Vulkan staging copy ----
  auto upload=[&](VkBuf& dst, const void* src, size_t bytes){
    VkBufferCreateInfo hb{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; hb.size=bytes; hb.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkBuffer hbuf; VKX(vkCreateBuffer(vkd,&hb,0,&hbuf));
    VkMemoryRequirements hr; vkGetBufferMemoryRequirements(vkd,hbuf,&hr);
    uint32_t hi=0; for(uint32_t i=0;i<mp.memoryTypeCount;i++) if((hr.memoryTypeBits&(1u<<i))&&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)&&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)){hi=i;break;}
    VkMemoryAllocateInfo hm{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; hm.allocationSize=hr.size; hm.memoryTypeIndex=hi;
    VkDeviceMemory hmem; VKX(vkAllocateMemory(vkd,&hm,0,&hmem)); VKX(vkBindBufferMemory(vkd,hbuf,hmem,0));
    void* pm; VKX(vkMapMemory(vkd,hmem,0,VK_WHOLE_SIZE,0,&pm)); memcpy(pm,src,bytes);
    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.queueFamilyIndex=qf;
    VkCommandPool pool; VKX(vkCreateCommandPool(vkd,&cp,0,&pool));
    VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cba.commandPool=pool;cba.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cba.commandBufferCount=1;
    VkCommandBuffer cb; VKX(vkAllocateCommandBuffers(vkd,&cba,&cb));
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; cbbi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; VKX(vkBeginCommandBuffer(cb,&cbbi));
    VkBufferCopy c{0,0,bytes}; vkCmdCopyBuffer(cb,hbuf,dst.b,1,&c); VKX(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1;si.pCommandBuffers=&cb;
    VKX(vkQueueSubmit(q,1,&si,0)); VKX(vkQueueWaitIdle(q));
    vkDestroyBuffer(vkd,hbuf,0); vkFreeMemory(vkd,hmem,0); vkDestroyCommandPool(vkd,pool,0);
  };
  std::vector<__half> hA(aN), hB(bN);
  for(size_t i=0;i<aN;i++) hA[i]=__float2half(1.0f);
  for(int k=0;k<K;k++) for(int j=0;j<N;j++) hB[(size_t)k*N+j]=__float2half(wpat(j));
  upload(A,hA.data(),aN*2); upload(B,hB.data(),bN*2);
  printf("uploaded A,B via Vulkan\n");

  // ---- CUDA: import the three fds via VMM, map ----
  DRV(cuInit(0)); CUdevice d; DRV(cuDeviceGet(&d,0));
  CUcontext ctx; DRV(cuCtxCreate(&ctx,0,d));
  auto import=[&](VkBuf& v, CUdeviceptr* out)->bool{
    CUmemGenericAllocationHandle gh;
    CUresult ir=cuMemImportFromShareableHandle(&gh,(void*)(long)v.fd,CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    if(ir){printf("import fd %d -> %d\n",v.fd,(int)ir);return false;}
    CUdeviceptr ptr=0; DRX(cuMemAddressReserve(&ptr,v.sz,0,0,0));
    DRX(cuMemMap(ptr,v.sz,0,gh,0));
    CUmemAccessDesc ad{}; ad.location.type=CU_MEM_LOCATION_TYPE_DEVICE; ad.location.id=0; ad.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    DRX(cuMemSetAccess(ptr,v.sz,&ad,1));
    *out=ptr; return true;
  };
  CUdeviceptr dA,dB,dC;
  if(!import(A,&dA)||!import(B,&dB)||!import(C,&dC)){printf("CUDA import failed\n");return 2;}
  printf("CUDA imported A=0x%llx B=0x%llx C=0x%llx\n",(unsigned long long)dA,(unsigned long long)dB,(unsigned long long)dC);

  // a device-local ws buffer (ks=1 so unused, but pass a real pointer)
  CUdeviceptr dWs; DRV(cuMemAlloc(&dWs,(size_t)1*M*N*4));

  // ---- launch the shipped kernel via libcuda ----
  CUmodule mod; DRV(cuModuleLoad(&mod,cub));
  CUfunction fn; DRV(cuModuleGetFunction(&fn,mod,"vkop_gemm_f16_swz"));
  DRV(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,dyn_smem));
  int KS=1,l2=16; int KTP=(K+32-1)/32;
  int aM=M,aNn=N,aK=K;
  void* params[]={&dA,&dB,&dWs,&dC,&aM,&aNn,&aK,&KTP,&KS,&l2};
  int T=4*32;
  CUresult lr=cuLaunchKernel(fn,N/128,M/128,1,T,1,1,dyn_smem,0,params,0);
  printf("launch(smem=%d)=%d\n",dyn_smem,(int)lr);
  DRV(cuCtxSynchronize());
  // Warm timing over the SAME dmabuf-imported pointers, min of 20 -- the
  // comparable number to libcuda_gemm_runner's cudaMalloc control. If this is
  // slower at equal kernel/warmth, the import path (Tegra sysmem) is the cost.
  {
    cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    int reps=20; float best=1e9f;
    for(int r=0;r<reps;r++){
      cudaEventRecord(e0);
      cuLaunchKernel(fn,N/128,M/128,1,T,1,1,dyn_smem,0,params,0);
      cudaEventRecord(e1); cudaEventSynchronize(e1);
      float ms; cudaEventElapsedTime(&ms,e0,e1); if(ms<best)best=ms;
    }
    double tf=2.0*M*N*K/best/1e9;
    printf("TIMING dmabuf-import %dx%dx%d: %.3f ms %.1f TF/s (min of %d)\n",
           M,N,K,best,tf,reps);
  }

  // ---- read C back via Vulkan copy to host, verify ----
  std::vector<__half> hC(cN);
  {
    VkBufferCreateInfo hb{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; hb.size=cN*2; hb.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer hbuf; VKC(vkCreateBuffer(vkd,&hb,0,&hbuf));
    VkMemoryRequirements hr; vkGetBufferMemoryRequirements(vkd,hbuf,&hr);
    uint32_t hi=0; for(uint32_t i=0;i<mp.memoryTypeCount;i++) if((hr.memoryTypeBits&(1u<<i))&&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)&&(mp.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)){hi=i;break;}
    VkMemoryAllocateInfo hm{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; hm.allocationSize=hr.size; hm.memoryTypeIndex=hi;
    VkDeviceMemory hmem; VKC(vkAllocateMemory(vkd,&hm,0,&hmem)); VKC(vkBindBufferMemory(vkd,hbuf,hmem,0));
    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.queueFamilyIndex=qf;
    VkCommandPool pool; VKC(vkCreateCommandPool(vkd,&cp,0,&pool));
    VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cba.commandPool=pool;cba.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cba.commandBufferCount=1;
    VkCommandBuffer cb; VKC(vkAllocateCommandBuffers(vkd,&cba,&cb));
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; cbbi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; VKC(vkBeginCommandBuffer(cb,&cbbi));
    VkBufferCopy c{0,0,cN*2}; vkCmdCopyBuffer(cb,C.b,hbuf,1,&c); VKC(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1;si.pCommandBuffers=&cb;
    VKC(vkQueueSubmit(q,1,&si,0)); VKC(vkQueueWaitIdle(q));
    void* pm; VKC(vkMapMemory(vkd,hmem,0,VK_WHOLE_SIZE,0,&pm)); memcpy(hC.data(),pm,cN*2);
  }
  int bad=0; double maxe=0;
  for(int mm=0;mm<M;mm++) for(int j=0;j<N;j++){
    float want=(float)K*wpat(j), got=__half2float(hC[(size_t)mm*N+j]);
    double e=std::fabs(got-want); if(e>maxe)maxe=e; if(e>0.05f)bad++;
  }
  printf("RESULT %s M=%d N=%d K=%d smem=%d: bad=%d maxerr=%.4f\n",
         cub,M,N,K,dyn_smem,bad,maxe);
  printf("%s\n", bad==0?"FALLBACK END-TO-END OK":"BROKEN");
  return bad?3:0;
}
