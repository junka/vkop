// Correctness probe for the SHIPPED byte-weight GEMM (int8 / fp8-e4m3 /
// fp8-e5m2) in tools/probes/cuda_launch/kernels/gemm_f16_swz.cu, run through
// VK_NV_cuda_kernel_launch.
//
// The op's quantized-weight contract is [A_fp16, B_byte, scale(N)]: a
// per-output-column dequant scale, NOT a dense 8-bit activation. This probe
// pins that contract and the kernel's split-K paths.
//
//   byte_probe <gemm.ptx> [M] [N] [K] [ks] [s8|e4m3|e5m2] [l2swiz]
//
// A fp16 [M,K], B one byte per element [K,N], scale fp32[N], out fp16 [M,N].
// Reference = sum_k A[m,k]*deq(B[k,n]) * scale[n], from the SAME rounded
// operands, in double.
//
// The launch's grid/smem/parameter list is the part worth reading here: it must
// match vkop_gemm_s8_swz / e4m3 / e5m2 in the kernel file. Everything else
// (instance, device, buffers, decoders) is nvx_probe_common.hpp.
#include "nvx_probe_common.hpp"
#include "nvx_probe_registry.hpp"

using namespace nvx;

int run_byte(int argc, char **argv) {
    const char *ptx_path = argc > 1 ? argv[1] : "gemm.ptx";
    int M = argc > 2 ? atoi(argv[2]) : 256;
    int N = argc > 3 ? atoi(argv[3]) : 256;
    int K = argc > 4 ? atoi(argv[4]) : 128;
    int KS = argc > 5 ? atoi(argv[5]) : 1;
    const char *fmt = argc > 6 ? argv[6] : "s8";
    const int FMT = !strcmp(fmt, "e4m3") ? 1 : !strcmp(fmt, "e5m2") ? 2 : 0;
    // L2 band width (0 = row-major). Production runs 16; 0 is the probe
    // default so recorded numbers stay comparable.
    const int l2swiz = argc > 7 ? atoi(argv[7]) : 0;
    std::vector<char> ptx = slurp(ptx_path);

    if (M % 128 || N % 128 || K % 32 || (K / 32) % KS) {
        printf("bad shape for the kernel tile (M%%128 N%%128 K%%32 (K/32)%%ks)\n");
        return 1;
    }

    char what[128];
    snprintf(what, sizeof what, "shape %dx%dx%d ks=%d fmt=%s", M, N, K, KS, fmt);
    Device d;
    if (!d.open(what)) return kSkip;
    Module m;
    if (!m.create(d, ptx)) return 1;

    const char *gname = FMT == 1 ? "vkop_gemm_e4m3_swz"
                       : FMT == 2 ? "vkop_gemm_e5m2_swz"
                                  : "vkop_gemm_s8_swz";
    VkCudaFunctionNV fn_gemm = m.fn(d, gname);
    VkCudaFunctionNV fn_red = KS > 1 ? m.fn(d, "vkop_gemm_f16_red") : VK_NULL_HANDLE;

    const VkDeviceSize bytesA = (VkDeviceSize)M * K * 2, bytesB = (VkDeviceSize)K * N,
                       bytesC = (VkDeviceSize)M * N * 2, bytesS = (VkDeviceSize)N * 4,
                       bytesW = (VkDeviceSize)KS * M * N * 4;
    VkDeviceMemory mA, mB, mC, mS, mW = VK_NULL_HANDLE;
    VkBuffer bA = mk_device(d, bytesA, &mA), bB = mk_device(d, bytesB, &mB),
             bC = mk_device(d, bytesC, &mC), bS = mk_device(d, bytesS, &mS);
    VkBuffer bW = KS > 1 ? mk_device(d, bytesW, &mW) : VK_NULL_HANDLE;
    const VkDeviceAddress aA = addr_of(d, bA), aB = addr_of(d, bB),
                          aC = addr_of(d, bC), aS = addr_of(d, bS);
    const VkDeviceAddress aW = KS > 1 ? addr_of(d, bW) : 0;

    // Host operands. A fp16, B raw bytes, scale fp32[N] (mild spread so a
    // column mis-map shows).
    std::mt19937 rng(1);
    auto rnd = [&] { return rnd_small(rng); };
    std::vector<float> fA((size_t)M * K);
    for (auto &v : fA) v = rnd();
    std::vector<unsigned short> hA((size_t)M * K);
    for (size_t i = 0; i < fA.size(); i++) hA[i] = f2h(fA[i]);
    std::vector<unsigned char> hB((size_t)K * N);
    for (auto &v : hB) {
        if (FMT == 0) v = (unsigned char)(int8_t)((int)(rng() % 255) - 127);
        else v = (unsigned char)(rng() % 256);   // any bit pattern; decoder handles it
    }
    std::vector<float> hS((size_t)N);
    for (auto &v : hS) v = 0.5f + (float)(rng() % 1000) / 1000.0f;

    // Reference from the same rounded operands, in double.
    std::vector<double> rA(fA.size());
    for (size_t i = 0; i < rA.size(); i++) rA[i] = h2f(hA[i]);
    std::vector<double> rB(hB.size());
    for (size_t i = 0; i < rB.size(); i++)
        rB[i] = FMT == 0 ? (double)(int8_t)hB[i]
               : FMT == 1 ? (double)e4m3_to_f(hB[i])
                          : (double)e5m2_to_f(hB[i]);

    VkDeviceMemory mst;
    VkBuffer bst = mk_staging(d, std::max({bytesA, bytesB, bytesC, bytesS}), &mst);
    void *pst;
    VKC(vkMapMemory(d.dev, mst, 0, VK_WHOLE_SIZE, 0, &pst));
    Cmd cmd;
    cmd.init(d);
    auto upload = [&](VkBuffer dst, const void *src, VkDeviceSize bytes) {
        memcpy(pst, src, bytes);
        cmd.upload(d, bst, dst, bytes);
    };
    upload(bA, hA.data(), bytesA);
    upload(bB, hB.data(), bytesB);
    upload(bS, hS.data(), bytesS);

    const int KTP = (K / 32) / KS;
    uint64_t pa = aA, pb = aB, pws = aW, pc = aC, psc = aS;
    int32_t pM = M, pN = N, pK = K, pKTP = KTP, pKS = KS, pL2 = l2swiz;
    const void *params[] = {&pa, &pb, &pws, &pc, &psc,
                            &pM, &pN, &pK, &pKTP, &pKS, &pL2};

    GemmLaunch gemm{(uint32_t)(N / 128), (uint32_t)(M / 128), (uint32_t)KS, 128,
                    40960, 11, params};
    VkCudaLaunchInfoNV li = gemm.info(fn_gemm);

    // Split-K: KS fp32 partial tiles, folded by the shipped reduce.
    uint64_t rws = aW, rc = aC, rmn = (uint64_t)M * N;
    int32_t rks = KS;
    const void *rparams[] = {&rws, &rc, &rmn, &rks};
    VkCudaLaunchInfoNV ri = reduce_launch(fn_red, rparams, 4, rmn);
    SplitK sk{&cmd, li, ri, KS > 1};

    auto CK = (PFN_vkCmdCudaLaunchKernelNV)vkGetDeviceProcAddr(d.dev,
                                                             "vkCmdCudaLaunchKernelNV");
    cmd.begin();
    sk.record(CK);
    cmd.submit_and_wait(d);
    // A DEVICE_LOST here means the kernel faulted; distinguish it from a wrong
    // answer because the readback below would be garbage either way.
    if (vkDeviceWaitIdle(d.dev) != VK_SUCCESS) {
        printf("device lost after the launch\n");
        return 4;
    }

    std::vector<unsigned short> hC((size_t)M * N, 0);
    cmd.download(d, bC, bst, bytesC);
    memcpy(hC.data(), pst, bytesC);

    int bad = 0, checked = 0;
    double worst = 0;
    for (int t = 0; t < 2000; t++) {
        int i = rng() % M, j = rng() % N;
        double ref = 0;
        for (int k = 0; k < K; k++) ref += rA[(size_t)i * K + k] * rB[(size_t)k * N + j];
        ref *= hS[j];
        double got = h2f(hC[(size_t)i * N + j]);
        double err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
        worst = std::max(worst, err);
        if (err > 2e-2) bad++;
        checked++;
    }
    printf("correctness: %s (%d/%d bad, worst rel %.2e)\n", bad ? "FAIL" : "ok",
           bad, checked, worst);
    return bad ? 2 : 0;
}

REGISTER_NVX_PROBE("byte", "int8 / fp8-e4m3 / fp8-e5m2 byte-weight GEMM", run_byte);
