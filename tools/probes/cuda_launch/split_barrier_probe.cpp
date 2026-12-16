// Can a Vulkan compute shader express a WARP-SPECIALIZED handoff in hardware?
//
// This is where the CUDA investigation ended. There, producer/consumer sharing
// only beat the uniform kernel once every wait was a hardware barrier
// (`bar.arrive` on the producer, `bar.sync` on the consumer); the mbarrier
// version lost because its consumer wait is a software poll. Numbers:
// docs/spirv-opt-and-ada-gemm-ceiling.md section 2.
//
// The Vulkan candidates, and what this probe establishes for each:
//
//  1. `barrier()` (OpControlBarrier) -- a full rendezvous; every invocation in
//     the scope must execute it, so it cannot express "the producer gets ahead".
//     This is what every shader in shaders/ uses, and why the GEMM pays it twice
//     per K tile.
//  2. OpControlBarrierArriveEXT / OpControlBarrierWaitEXT (VK_EXT_shader_split_
//     barrier, capability SplitBarrierEXT=6141, opcodes 6142/6143) -- arrive and
//     wait as SEPARATE instructions, which is the shape the CUDA hybrid needs.
//     Supported on this device: the extension and the feature bit are both
//     present and a hand-built module runs. But it is SLOWER, not faster:
//     measured 10.6x (64 sync points) to 14.4x (256) the cost of barrier(),
//     ~1.8 us per arrive+wait pair against ~0.11 us per OpControlBarrier, both
//     arms 256x512 invocations, two runs each, stable to 1%.
//  3. OpGroupNonUniformBarrierArriveKHR/WaitKHR, and the OpenCL pair
//     OpNamedBarrierInitialize/OpMemoryNamedBarrier. The latter needs the
//     NamedBarrier capability, which requires Kernel -- NOT available in Vulkan.
//
// THE DECIDING PROPERTY IS PARTITIONING. OpControlBarrierArriveEXT takes a
// SCOPE, never a thread count -- that much is certain. What the spec says about
// who must execute it is narrower than "everybody, always", and worth quoting
// because it is the whole question:
//
//   "When _Execution_ is Workgroup or larger, behavior is undefined unless all
//    invocations within _Execution_ execute the same dynamic instance of this
//    instruction. When _Execution_ is Subgroup or Invocation, the behavior of
//    this instruction in non-uniform control flow is defined by the client API."
//
// So a PARTITIONED split barrier is not forbidden in principle: it needs the
// scope narrowed to Subgroup, or Vulkan to say what Invocation-scope split
// barriers do under non-uniform control flow. Neither is usable for the CUDA
// hybrid:
//   - Subgroup scope is a barrier WITHIN a subgroup. The CUDA handoff is
//     producer warps -> consumer warps, i.e. across subgroups, which needs
//     Workgroup scope and therefore the all-invocations rule.
//   - Vulkan defines no Invocation-scope split-barrier behaviour for compute
//     (VUID silence, and the driver is free to do what it does).
// CUDA's bar.arrive id, count sidesteps this entirely by declaring how many
// participants there are, so producer and consumer can be different instruction
// streams. Nothing in Vulkan declares a participant count.
//
// So the honest, measurable question is: is a split barrier cheaper than
// barrier() when BOTH sides run it? If not, no partitioning scheme on top of it
// can pay either. ANSWER: no, it is 10-14x more expensive, so the question is
// closed twice over -- the language cannot express the partition, and the
// instruction that would carry it is the slow one. The two timed arms below
// answer it against a no-barrier control that prices the loop body alone.
//
// Build: g++ -O2 -std=c++17 -I<vk headers> split_barrier_probe.cpp -lvulkan \
//            -o split_barrier_probe      (needs VK_EXT_shader_split_barrier in
//            the headers, i.e. a recent Vulkan-Headers)
// Run:   ./split_barrier_probe [local_size] [blocks] [iters] [reps]
//   SPLIT_DUMP=1            write module_<kind>.spv for spirv-val
//   SPLIT_MODULE=<x.spv>    load that module instead of generating one (this is
//                           how the spirv-as / INTEL-spelling route gets checked;
//                           it overrides all three arms with the same module)
//
// WHY THE MODULE IS HAND-EMITTED, and what the toolchain can actually do -- this
// was wrong in an earlier revision of this comment, so it is worth stating
// precisely:
//
//   - glslc/glslang CANNOT, at any version available here. GLSL_EXT_split_barrier
//     landed in glslang 16.5.0 (2026-07-31); this box's glslc is shaderc 2023.8,
//     which predates it by three years and has no such builtin in the binary
//     (`strings glslc | grep -i split_barrier` finds nothing). The upstream
//     builtins are controlBarrierArrive(exec, mem, storage, semantics) and
//     controlBarrierWait(...) under `#extension GL_EXT_split_barrier : require`.
//   - spirv-as CAN, right now, under the INTEL spelling -- 6142/6143 are the
//     same opcodes with the same operands; SPV_EXT_split_barrier is a promotion
//     of SPV_INTEL_split_barrier, and the tabulated grammar here (SPIRV-Tools
//     v2025.1 / SPIRV-Headers Feb 2025) still only has the INTEL names:
//         OpCapability SplitBarrierINTEL
//         OpExtension "SPV_INTEL_split_barrier"
//         OpControlBarrierArriveINTEL <exec> <mem> <semantics>
//         OpControlBarrierWaitINTEL   <exec> <mem> <semantics>
//     `spirv-val --target-env vulkan1.2` accepts that, and the NVIDIA driver
//     runs the bytes. So `SPLIT_MODULE=<path.spv>` exists to load a
//     spirv-as-built module instead of the generated one: the tool route and
//     the hand-built route are the same question only if you check.
//
// The generator below therefore exists for the TIMING fixture (unrolled bodies,
// three arms from one source), not because the opcodes are unreachable.
//
// CHECK IT WITH THE VALIDATION LAYER, not by trial: the NVIDIA driver segfaults
// on a malformed module instead of returning an error, and a module missing
// `Block` or with OpDecorate after a type declaration is exactly that.
// `SPLIT_DUMP=1` writes module_<kind>.spv so spirv-val can judge it. Two traps
// this probe actually hit:
//   - the header's ID BOUND must exceed every id used, including the ones the
//     unrolled body allocates (it said 100 while the body used 200+);
//   - SSA: each OpAccessChain/OpLoad needs its OWN id, including for the same
//     address, or it is "Id defined more than once".
// Both show up as a segfault, never as a message.
#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define VKC(x)                                                                  \
    do {                                                                       \
        VkResult r_ = (x);                                                     \
        if (r_) {                                                              \
            printf("FAIL %s = %d (line %d)\n", #x, (int)r_, __LINE__);          \
            return 1;                                                          \
        }                                                                      \
    } while (0)
#define VKCV(x)                                                                \
    do {                                                                       \
        VkResult r_ = (x);                                                     \
        if (r_) {                                                              \
            printf("FAIL %s = %d (line %d)\n", #x, (int)r_, __LINE__);          \
            return;                                                            \
        }                                                                      \
    } while (0)

namespace {

struct Spv {
    std::vector<uint32_t> w;
    void inst(uint32_t opcode, std::vector<uint32_t> ops) {
        w.push_back(((uint32_t)(ops.size() + 1) << 16) | opcode);
        for (uint32_t o : ops) w.push_back(o);
    }
    static std::vector<uint32_t> str(const char *s) {
        std::vector<uint32_t> out;
        size_t n = strlen(s) + 1, words = (n + 3) / 4;
        out.resize(words, 0);
        memcpy(out.data(), s, n);
        return out;
    }
};

enum {
    OpTypeVoid = 19, OpTypeInt = 21, OpTypeRuntimeArray = 29, OpTypeStruct = 30,
    OpTypePointer = 32, OpTypeFunction = 33, OpConstant = 43, OpCapability = 17,
    OpExtension = 10, OpMemoryModel = 14, OpEntryPoint = 15, OpExecutionMode = 16,
    OpDecorate = 71, OpFunction = 54, OpFunctionEnd = 56, OpLabel = 248,
    OpReturn = 253, OpVariable = 59, OpLoad = 61, OpStore = 62, OpAccessChain = 65,
    OpIAdd = 128, OpIMul = 132, OpControlBarrier = 224,
    OpControlBarrierArriveEXT = 6142, OpControlBarrierWaitEXT = 6143,
};
// Capability 6141 is SplitBarrierEXT in the newest grammar and SplitBarrierINTEL
// in the shipping unified1 grammar -- same number, same instructions. b3's
// spirv-val still calls it SplitBarrierINTEL and rejects the SPV_EXT_split_barrier
// extension string as unknown, which is a validator-version artifact and not a
// driver limitation: the module runs either way.
enum { CapabilityShader = 1, CapabilitySplitBarrierEXT = 6141 };
enum { ExecutionModelGLCompute = 5, ExecutionModeLocalSize = 17 };
enum { StorageClassStorageBuffer = 12 };
enum { DecorationBlock = 2, DecorationArrayStride = 6, DecorationBinding = 33,
       DecorationDescriptorSet = 34 };
enum { MemorySemanticsAcquireRelease = 0x8, MemorySemanticsWorkgroupMemory = 0x100 };
enum { AddressingLogical = 0, MemoryModelGLSL450 = 1 };

// kind 0 = OpControlBarrier, 1 = split arrive+wait, 2 = no barrier (control).
// The body is buf[1] = buf[1]*buf[2] + buf[3], executed once per sync point.
// Every invocation writes the same words, so the run is a TIMING fixture and its
// result does not depend on ordering.
std::vector<uint32_t> build_module(int kind, uint32_t iters, uint32_t local_size) {
    Spv m;
    const uint32_t idVoid = 1, idFnType = 2, idMain = 3, idU32 = 6;
    const uint32_t idPtrSB = 11, idRT = 12, idStruct = 13, idPtrStruct = 14;
    const uint32_t idVar = 15, idLabel = 16, idPtrElem = 17;
    const uint32_t idTmp = 24, idAcc = 25, idMemSem = 20;

    // The bound must exceed every id actually used: the unrolled body allocates
    // 200 + 2*i. Declaring 100 here made EVERY module with iters >= 1 invalid,
    // and the driver answers an out-of-bound id with a segfault, not an error.
    const uint32_t idBound = 202 + 2 * iters;
    m.w = {0x07230203, 0x00010600, 0u, idBound, 0u};
    m.inst(OpCapability, {CapabilityShader});
    if (kind == 1) {
        m.inst(OpCapability, {CapabilitySplitBarrierEXT});
        m.inst(OpExtension, Spv::str("SPV_EXT_split_barrier"));
    }
    m.inst(OpMemoryModel, {AddressingLogical, MemoryModelGLSL450});
    {
        std::vector<uint32_t> v{ExecutionModelGLCompute, idMain};
        auto s = Spv::str("main");
        v.insert(v.end(), s.begin(), s.end());
        m.inst(OpEntryPoint, v);
    }
    m.inst(OpExecutionMode, {idMain, ExecutionModeLocalSize, local_size, 1, 1});

    // ---- annotations: every OpDecorate precedes every OpType
    m.inst(OpDecorate, {idRT, DecorationArrayStride, 4});
    m.inst(OpDecorate, {idStruct, DecorationBlock});
    m.inst(OpDecorate, {idVar, DecorationDescriptorSet, 0});
    m.inst(OpDecorate, {idVar, DecorationBinding, 0});

    // ---- types
    m.inst(OpTypeVoid, {idVoid});
    m.inst(OpTypeFunction, {idFnType, idVoid});
    m.inst(OpTypeInt, {idU32, 32, 0});
    m.inst(OpTypeRuntimeArray, {idRT, idU32});
    m.inst(OpTypeStruct, {idStruct, idRT});
    m.inst(OpTypePointer, {idPtrSB, StorageClassStorageBuffer, idU32});
    m.inst(OpTypePointer, {idPtrStruct, StorageClassStorageBuffer, idStruct});

    // ---- constants
    const uint32_t c0 = 30, c1 = 31, c2 = 32, c3 = 33, cScopeWg = 35,
                   c3mul = 37;
    m.inst(OpConstant, {idU32, c0, 0});
    m.inst(OpConstant, {idU32, c1, 1});
    m.inst(OpConstant, {idU32, c2, 2});
    m.inst(OpConstant, {idU32, c3, 3});
    m.inst(OpConstant, {idU32, cScopeWg, 2});   // Scope Workgroup
    m.inst(OpConstant, {idU32, idMemSem,
                        MemorySemanticsAcquireRelease |
                            MemorySemanticsWorkgroupMemory});
    m.inst(OpConstant, {idU32, c3mul, 3});

    // ---- globals and body
    m.inst(OpVariable, {idPtrStruct, idVar, StorageClassStorageBuffer});
    m.inst(OpFunction, {idVoid, idMain, 0, idFnType});
    m.inst(OpLabel, {idLabel});

    // The body between sync points is REGISTER-ONLY on purpose. An earlier
    // version did a load-modify-store through the storage buffer every
    // iteration, and then the no-barrier control measured 3x SLOWER than the
    // barrier arms: with all 256 invocations writing one word, that fixture
    // measured global-memory contention, not the barrier. Reading the seed once
    // and keeping the recurrence in a register makes the arms differ only in
    // their sync points.
    //
    // buf[1] is read once here and written once at the end, so the timed
    // quantity is purely the sync cost plus the dispatch.
    m.inst(OpAccessChain, {idPtrSB, idPtrElem, idVar, c0, c1});
    m.inst(OpLoad, {idU32, idAcc, idPtrElem});
    // c3mul is declared with the other constants ABOVE the function: a
    // constant inside a function body is a validation error, and the driver
    // segfaults rather than saying so.

    for (uint32_t i = 0; i < iters; i++) {
        if (kind == 0)
            m.inst(OpControlBarrier, {cScopeWg, cScopeWg, idMemSem});
        else if (kind == 1)
            m.inst(OpControlBarrierArriveEXT, {cScopeWg, cScopeWg, idMemSem});

        // SSA: every instruction writes a NEW id, so the loop-carried value
        // needs one per unrolled iteration. Reusing idAcc here would be multiple
        // definitions of one id -- invalid, and again a segfault rather than an
        // error from this driver.
        const uint32_t idMul = 200 + i * 2, idNext = 201 + i * 2;
        const uint32_t prev = i == 0 ? idAcc : (201 + (i - 1) * 2);
        m.inst(OpIMul, {idU32, idMul, prev, c3mul});
        m.inst(OpIAdd, {idU32, idNext, idMul, c1});

        if (kind == 1)
            m.inst(OpControlBarrierWaitEXT, {cScopeWg, cScopeWg, idMemSem});
    }
    // A SECOND AccessChain needs a SECOND result id: reusing idPtrElem is
    // "Id defined more than once", which this driver turns into a segfault.
    const uint32_t idPtrElem2 = 18;
    m.inst(OpAccessChain, {idPtrSB, idPtrElem2, idVar, c0, c1});
    m.inst(OpStore, {idPtrElem2, iters > 0 ? 201 + (iters - 1) * 2 : idAcc});
    m.inst(OpReturn, {});
    m.inst(OpFunctionEnd, {});
    return m.w;
}

} // namespace

int main(int argc, char **argv) {
    const uint32_t LOCAL = argc > 1 ? (uint32_t)atoi(argv[1]) : 256;
    const uint32_t BLOCKS = argc > 2 ? (uint32_t)atoi(argv[2]) : 512;
    const uint32_t ITERS = argc > 3 ? (uint32_t)atoi(argv[3]) : 32;
    const uint32_t REPS = argc > 4 ? (uint32_t)atoi(argv[4]) : 20;

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VkInstance inst;
    VKC(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> ph(n);
    vkEnumeratePhysicalDevices(inst, &n, ph.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    char pname[256] = {0};
    for (auto p : ph) {
        VkPhysicalDeviceProperties q;
        vkGetPhysicalDeviceProperties(p, &q);
        if (strstr(q.deviceName, "NVIDIA")) {
            pd = p;
            snprintf(pname, sizeof(pname), "%s", q.deviceName);
        }
    }
    if (!pd) {
        printf("no NVIDIA device\n");
        return 2;
    }

    uint32_t ec = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ec, nullptr);
    std::vector<VkExtensionProperties> ex(ec);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ec, ex.data());
    bool have_ext = false;
    for (auto &e : ex)
        if (!strcmp(e.extensionName, "VK_EXT_shader_split_barrier")) have_ext = true;

    VkPhysicalDeviceShaderSplitBarrierFeaturesEXT sbf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SPLIT_BARRIER_FEATURES_EXT};
    VkPhysicalDeviceShaderSplitBarrierPropertiesEXT sbp{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SPLIT_BARRIER_PROPERTIES_EXT};
    sbf.pNext = &sbp;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &sbf;
    vkGetPhysicalDeviceFeatures2(pd, &f2);

    printf("device: %s\n", pname);
    printf("VK_EXT_shader_split_barrier: ext=%s feature=%s reserved_shared=%u "
           "bytes\n",
           have_ext ? "yes" : "NO", sbf.shaderSplitBarrier ? "TRUE" : "false",
           sbp.splitBarrierReservedSharedMemory);
    printf("workgroup %u, %u blocks, %u sync points, %u dispatches per timing\n\n",
           LOCAL, BLOCKS, ITERS, REPS);

    uint32_t qfc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, nullptr);
    std::vector<VkQueueFamilyProperties> qfp(qfc);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfp.data());
    uint32_t qf = 0;
    for (uint32_t i = 0; i < qfc; i++)
        if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qf = i;
            break;
        }
    float prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceShaderSplitBarrierFeaturesEXT sbe{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SPLIT_BARRIER_FEATURES_EXT};
    sbe.shaderSplitBarrier = have_ext ? VK_TRUE : VK_FALSE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = have_ext ? &sbe : nullptr;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    const char *one[1] = {"VK_EXT_shader_split_barrier"};
    dci.enabledExtensionCount = have_ext ? 1u : 0u;
    dci.ppEnabledExtensionNames = have_ext ? one : nullptr;
    VkDevice dev;
    VKC(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, qf, 0, &queue);

    const uint32_t WORDS = 16;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = WORDS * 4;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBuffer buf;
    VKC(vkCreateBuffer(dev, &bci, nullptr, &buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buf, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint32_t mt = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            (mp.memoryTypes[i].propertyFlags &
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            mt = i;
            break;
        }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mt;
    VkDeviceMemory mem;
    VKC(vkAllocateMemory(dev, &mai, nullptr, &mem));
    VKC(vkBindBufferMemory(dev, buf, mem, 0));
    void *map = nullptr;
    VKC(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &map));
    auto *w = (uint32_t *)map;
    w[1] = 1;
    w[2] = 1;   // multiply by 1 so the value cannot explode over the unrolled body
    w[3] = 0;

    VkDescriptorSetLayoutBinding b{};
    b.binding = 0;
    b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b.descriptorCount = 1;
    b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dslc{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslc.bindingCount = 1;
    dslc.pBindings = &b;
    VkDescriptorSetLayout dsl;
    VKC(vkCreateDescriptorSetLayout(dev, &dslc, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plc.setLayoutCount = 1;
    plc.pSetLayouts = &dsl;
    VkPipelineLayout pl;
    VKC(vkCreatePipelineLayout(dev, &plc, nullptr, &pl));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpc{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpc.maxSets = 1;
    dpc.poolSizeCount = 1;
    dpc.pPoolSizes = &ps;
    VkDescriptorPool dp;
    VKC(vkCreateDescriptorPool(dev, &dpc, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsa.descriptorPool = dp;
    dsa.descriptorSetCount = 1;
    dsa.pSetLayouts = &dsl;
    VkDescriptorSet ds;
    VKC(vkAllocateDescriptorSets(dev, &dsa, &ds));
    VkDescriptorBufferInfo dbi{buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wds.dstSet = ds;
    wds.dstBinding = 0;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wds.pBufferInfo = &dbi;
    vkUpdateDescriptorSets(dev, 1, &wds, 0, nullptr);

    VkCommandPoolCreateInfo cpcp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpcp.queueFamilyIndex = qf;
    VkCommandPool cmdpool;
    VKC(vkCreateCommandPool(dev, &cpcp, nullptr, &cmdpool));
    VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cba.commandPool = cmdpool;
    cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cba.commandBufferCount = 1;
    VkCommandBuffer cb;
    VKC(vkAllocateCommandBuffers(dev, &cba, &cb));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VKC(vkCreateFence(dev, &fci, nullptr, &fence));

    double ms[3] = {0, 0, 0};
    auto bench = [&](int kind, const char *label) {
        std::vector<uint32_t> code = build_module(kind, ITERS, LOCAL);
        // SPLIT_MODULE=<path.spv> swaps in a module built by a real tool. This
        // answers "does the driver accept TOOL output, or only my hand-built
        // bytes?" -- the two are not the same question. See the header note on
        // spirv-as and the INTEL spelling.
        const char *modpath = getenv("SPLIT_MODULE");
        if (modpath && *modpath) {
            FILE *f = fopen(modpath, "rb");
            if (!f) {
                printf("cannot open %s\n", modpath);
                return;
            }
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            code.resize((size_t)sz / 4);
            if (fread(code.data(), 4, code.size(), f) != code.size()) {
                printf("short read on %s\n", modpath);
                fclose(f);
                return;
            }
            fclose(f);
            printf("%-22s (external module %s, %zu words)\n", label, modpath,
                   code.size());
        }
        // The driver segfaults on a malformed module instead of returning an
        // error, so dump each one and run spirv-val on it: that is the only
        // feedback loop this probe has.
        if (getenv("SPLIT_DUMP")) {
            char path[64];
            snprintf(path, sizeof(path), "module_%d.spv", kind);
            if (FILE *f = fopen(path, "wb")) {
                fwrite(code.data(), 4, code.size(), f);
                fclose(f);
                printf("wrote %s (%zu words)\n", path, code.size());
            }
        }
        VkShaderModuleCreateInfo smc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smc.codeSize = code.size() * 4;
        smc.pCode = code.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        VkResult sr = vkCreateShaderModule(dev, &smc, nullptr, &sm);
        if (sr) {
            printf("%-22s shader module REJECTED (%d)\n", label, (int)sr);
            return;
        }
        VkComputePipelineCreateInfo cpc{
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpc.stage.module = sm;
        cpc.stage.pName = "main";
        cpc.layout = pl;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult pr =
            vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpc, nullptr, &pipe);
        if (pr) {
            printf("%-22s pipeline FAILED (%d)\n", label, (int)pr);
            vkDestroyShaderModule(dev, sm, nullptr);
            return;
        }
        VkCommandBufferBeginInfo cbb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        // warm
        VKCV(vkResetCommandBuffer(cb, 0));
        VKCV(vkBeginCommandBuffer(cb, &cbb));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0,
                                nullptr);
        vkCmdDispatch(cb, BLOCKS, 1, 1);
        VKCV(vkEndCommandBuffer(cb));
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, 30ull * 1000 * 1000 * 1000);
        vkResetFences(dev, 1, &fence);

        // timed
        VKCV(vkResetCommandBuffer(cb, 0));
        VKCV(vkBeginCommandBuffer(cb, &cbb));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0,
                                nullptr);
        for (uint32_t r = 0; r < REPS; r++) vkCmdDispatch(cb, BLOCKS, 1, 1);
        VKCV(vkEndCommandBuffer(cb));
        auto t0 = std::chrono::steady_clock::now();
        VkResult qr = vkQueueSubmit(queue, 1, &si, fence);
        if (!qr)
            qr = vkWaitForFences(dev, 1, &fence, VK_TRUE,
                                 30ull * 1000 * 1000 * 1000);
        auto t1 = std::chrono::steady_clock::now();
        ms[kind] = std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;
        printf("%-22s %8.4f ms/dispatch   buffered[1]=%u   %s\n", label, ms[kind],
               w[1], qr == VK_SUCCESS ? "" : "TIMEOUT");
        vkResetFences(dev, 1, &fence);
        vkDestroyPipeline(dev, pipe, nullptr);
        vkDestroyShaderModule(dev, sm, nullptr);
    };

    bench(2, "no barrier (control)");
    bench(0, "OpControlBarrier");
    if (have_ext && sbf.shaderSplitBarrier)
        bench(1, "split arrive+wait");
    else
        printf("%-22s skipped (not supported)\n", "split arrive+wait");

    if (ms[2] > 0 && ms[0] > 0) {
        printf("\nbarrier() costs          %.4f ms over %u sync points\n",
               ms[0] - ms[2], ITERS);
        if (ms[1] > 0) {
            printf("split arrive+wait costs  %.4f ms over %u sync points\n",
                   ms[1] - ms[2], ITERS);
            printf("split / barrier          %.3fx  %s\n", ms[1] / ms[0],
                   ms[1] < ms[0] * 0.95 ? "(split is CHEAPER)"
                                        : "(no win -- a split barrier is not "
                                          "cheaper than barrier() on this "
                                          "driver)");
        }
    }
    printf("\nNOTE: this measures a split barrier used by EVERY invocation, which\n"
           "is the only form Vulkan offers -- OpControlBarrierArriveEXT takes a\n"
           "scope, never a thread count, so the arrive cannot be confined to\n"
           "producer warps. CUDA's bar.arrive takes a count, which is why the\n"
           "CUDA hybrid could split the roles and this cannot.\n");

    vkDestroyFence(dev, fence, nullptr);
    vkDestroyCommandPool(dev, cmdpool, nullptr);
    vkDestroyDescriptorPool(dev, dp, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkUnmapMemory(dev, mem);
    vkDestroyBuffer(dev, buf, nullptr);
    vkFreeMemory(dev, mem, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}
