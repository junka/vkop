// Correctness probe for the SHIPPED multi-precision cp.async GEMM
// (tools/probes/cuda_launch/kernels/gemm_f16_swz.cu), run through
// VK_NV_cuda_kernel_launch. The engine route binds the same parameter list, so
// this pins the kernel contract before the in-engine A/B.
//
//   dtype_probe <gemm.ptx> [M] [N] [K] [ks] [f16|bf16] [l2swiz]
//
// It exercises both dtypes and both the ks==1 (direct fp16/bf16 write) and
// ks>1 (fp32 partials + reduce) paths, and reports bit-level error against a
// host reference computed from the SAME rounded operands, so the comparison is
// exact modulo accumulation order.
#include "nvx_probe_common.hpp"
#include "nvx_probe_registry.hpp"

using namespace nvx;

int run_dtype(int argc, char **argv) {
    const char *ptx_path = argc > 1 ? argv[1] : "gemm.ptx";
    int M = argc > 2 ? atoi(argv[2]) : 256;
    int N = argc > 3 ? atoi(argv[3]) : 256;
    int K = argc > 4 ? atoi(argv[4]) : 128;
    int KS = argc > 5 ? atoi(argv[5]) : 1;
    const bool bf16 = argc > 6 && strcmp(argv[6], "bf16") == 0;
    // The L2 band width. Default 0 (plain row-major) so the probe's numbers
    // stay comparable to the ones already recorded for this kernel; the
    // production route runs 16.
    const int l2swiz = argc > 7 ? atoi(argv[7]) : 0;
    std::vector<char> ptx = slurp(ptx_path);

    if (M % 128 || N % 128 || K % 32 || (K / 32) % KS) {
        printf("bad shape for the kernel tile (M%%128 N%%128 K%%32 (K/32)%%ks)\n");
        return 1;
    }

    char what[128];
    snprintf(what, sizeof what, "shape %dx%dx%d ks=%d %s", M, N, K, KS,
             bf16 ? "bf16" : "f16");
    Device d;
    if (!d.open(what)) return kSkip;
    Module m;
    if (!m.create(d, ptx)) return 1;

    VkCudaFunctionNV fn_gemm = m.fn(d, bf16 ? "vkop_gemm_bf16_swz" : "vkop_gemm_f16_swz");
    VkCudaFunctionNV fn_red =
        KS > 1 ? m.fn(d, bf16 ? "vkop_gemm_bf16_red" : "vkop_gemm_f16_red")
               : VK_NULL_HANDLE;

    const VkDeviceSize bytesA = (VkDeviceSize)M * K * 2, bytesB = (VkDeviceSize)K * N * 2,
                       bytesC = (VkDeviceSize)M * N * 2,
                       bytesW = (VkDeviceSize)KS * M * N * 4;
    VkDeviceMemory mA, mB, mC, mW = VK_NULL_HANDLE;
    VkBuffer bA = mk_device(d, bytesA, &mA), bB = mk_device(d, bytesB, &mB),
             bC = mk_device(d, bytesC, &mC);
    VkBuffer bW = KS > 1 ? mk_device(d, bytesW, &mW) : VK_NULL_HANDLE;
    const VkDeviceAddress aA = addr_of(d, bA), aB = addr_of(d, bB), aC = addr_of(d, bC);
    const VkDeviceAddress aW = KS > 1 ? addr_of(d, bW) : 0;

    // Host operands, rounded to the operand dtype so the reference is exact.
    std::mt19937 rng(1);
    auto rnd = [&] { return rnd_small(rng); };
    std::vector<float> fA((size_t)M * K), fB((size_t)K * N);
    for (auto &v : fA) v = rnd();
    for (auto &v : fB) v = rnd();
    std::vector<unsigned short> hA((size_t)M * K), hB((size_t)K * N);
    for (size_t i = 0; i < fA.size(); i++) hA[i] = bf16 ? f2bf(fA[i]) : f2h(fA[i]);
    for (size_t i = 0; i < fB.size(); i++) hB[i] = bf16 ? f2bf(fB[i]) : f2h(fB[i]);
    // Reference uses the rounded operand values, in double.
    std::vector<double> rA(fA.size()), rB(fB.size());
    for (size_t i = 0; i < rA.size(); i++) rA[i] = bf16 ? bf2f(hA[i]) : h2f(hA[i]);
    for (size_t i = 0; i < rB.size(); i++) rB[i] = bf16 ? bf2f(hB[i]) : h2f(hB[i]);

    VkDeviceMemory mst;
    VkBuffer bst = mk_staging(d, std::max({bytesA, bytesB, bytesC}), &mst);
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

    const int KTP = (K / 32) / KS;
    uint64_t pa = aA, pb = aB, pws = aW, pc = aC;
    int32_t pM = M, pN = N, pK = K, pKTP = KTP, pKS = KS, pL2 = l2swiz;
    const void *params[] = {&pa, &pb, &pws, &pc, &pM, &pN, &pK, &pKTP, &pKS, &pL2};

    GemmLaunch gemm{(uint32_t)(N / 128), (uint32_t)(M / 128), (uint32_t)KS, 128,
                    32768, 10, params};
    VkCudaLaunchInfoNV li = gemm.info(fn_gemm);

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
    if (vkDeviceWaitIdle(d.dev) != VK_SUCCESS) {
        printf("device lost after the launch\n");
        return 4;
    }

    std::vector<unsigned short> hC((size_t)M * N, 0);
    cmd.download(d, bC, bst, bytesC);
    memcpy(hC.data(), pst, bytesC);

    int bad = 0, checked = 0;
    double worst = 0;
    // bf16 operands put the reference at ~2^-8 relative, so the write-back is an
    // order of magnitude coarser than fp16's; the C tensor is bf16 in that arm,
    // so it must be decoded with bf2f rather than h2f.
    const double tol = bf16 ? 2e-2 : 1e-2;
    for (int t = 0; t < 2000; t++) {
        int i = rng() % M, j = rng() % N;
        double ref = 0;
        for (int k = 0; k < K; k++) ref += rA[(size_t)i * K + k] * rB[(size_t)k * N + j];
        const size_t o = (size_t)i * N + j;
        double got = bf16 ? bf2f(hC[o]) : h2f(hC[o]);
        double err = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
        worst = std::max(worst, err);
        if (err > tol) bad++;
        checked++;
    }
    printf("correctness: %s (%d/%d bad, worst rel %.2e)\n", bad ? "FAIL" : "ok",
           bad, checked, worst);
    return bad ? 2 : 0;
}

REGISTER_NVX_PROBE("dtype", "fp16 / bf16 dense GEMM", run_dtype);
