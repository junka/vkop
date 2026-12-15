// Correctness probe for the SHIPPED NVFP4 GEMM in
// tools/probes/cuda_launch/kernels/gemm_f16_swz.cu, run through
// VK_NV_cuda_kernel_launch.
//
//   nvfp4_probe <gemm.ptx> [M] [N] [K] [ks] [l2swiz]
//
// A is fp16 [M,K]; B is E2M1 nibbles packed two per byte along N, [K][N/2]; the
// scale is ONE e4m3 BYTE per (16-value K block, column) in [K/16][N], times a
// single fp32 global factor; out is fp16 [M,N]. Reference from the SAME rounded
// operands, in double.
//
// This is the NVFP4-only arm; the group-scaled formats (int4/uint4/nf4) and
// NVFP4 behind a format flag live in nib_probe, whose argument order differs.
//
// FIXED 2026-12-15: this probe launched vkop_gemm_nvfp4_swz with 12 parameters
// while the kernel takes 13 (the trailing `int group`); the driver faulted
// inside libcuda instead of reporting the mismatch. It now passes group = 16,
// which is what NVFP4 always blocks.
#include "nvx_probe_common.hpp"
#include "nvx_probe_registry.hpp"

using namespace nvx;

int run_nvfp4(int argc, char **argv) {
    const char *ptx_path = argc > 1 ? argv[1] : "gemm.ptx";
    int M = argc > 2 ? atoi(argv[2]) : 256;
    int N = argc > 3 ? atoi(argv[3]) : 256;
    int K = argc > 4 ? atoi(argv[4]) : 128;
    int KS = argc > 5 ? atoi(argv[5]) : 1;
    // L2 band width (0 = row-major). Production runs 16.
    const int l2swiz = argc > 6 ? atoi(argv[6]) : 0;
    std::vector<char> ptx = slurp(ptx_path);

    // NVFP4's scale row covers a whole BK=32 stage.
    if (M % 128 || N % 128 || K % 32 || (K / 32) % KS || (K % 16) || (32 % 16)) {
        printf("bad shape (M%%128 N%%128 K%%32 (K/32)%%ks K%%16)\n");
        return 1;
    }

    char what[128];
    snprintf(what, sizeof what, "shape %dx%dx%d ks=%d nvfp4", M, N, K, KS);
    Device d;
    if (!d.open(what)) return kSkip;
    Module m;
    if (!m.create(d, ptx)) return 1;

    VkCudaFunctionNV fn_gemm = m.fn(d, "vkop_gemm_nvfp4_swz");
    VkCudaFunctionNV fn_red = KS > 1 ? m.fn(d, "vkop_gemm_f16_red") : VK_NULL_HANDLE;

    const VkDeviceSize bytesA = (VkDeviceSize)M * K * 2;
    const VkDeviceSize bytesB = (VkDeviceSize)K * (N / 2);      // packed nibbles
    const VkDeviceSize bytesS = (VkDeviceSize)(K / 16) * N;     // e4m3 block bytes
    const VkDeviceSize bytesG = 4;                              // one fp32
    const VkDeviceSize bytesC = (VkDeviceSize)M * N * 2;
    const VkDeviceSize bytesW = (VkDeviceSize)KS * M * N * 4;
    VkDeviceMemory mA, mB, mC, mS, mG, mW = VK_NULL_HANDLE;
    VkBuffer bA = mk_device(d, bytesA, &mA), bB = mk_device(d, bytesB, &mB),
             bC = mk_device(d, bytesC, &mC), bS = mk_device(d, bytesS, &mS),
             bG = mk_device(d, bytesG, &mG);
    VkBuffer bW = KS > 1 ? mk_device(d, bytesW, &mW) : VK_NULL_HANDLE;
    const VkDeviceAddress aA = addr_of(d, bA), aB = addr_of(d, bB),
                          aC = addr_of(d, bC), aS = addr_of(d, bS), aG = addr_of(d, bG);
    const VkDeviceAddress aW = KS > 1 ? addr_of(d, bW) : 0;

    std::mt19937 rng(1);
    auto rnd = [&] { return rnd_small(rng); };
    std::vector<float> fA((size_t)M * K);
    for (auto &v : fA) v = rnd();
    std::vector<unsigned short> hA((size_t)M * K);
    for (size_t i = 0; i < fA.size(); i++) hA[i] = f2h(fA[i]);
    // B nibbles: code j%16 in column j, packed even->low, odd->high.
    std::vector<unsigned char> hB((size_t)K * (N / 2));
    for (int k = 0; k < K; k++)
        for (int j = 0; j < N / 2; j++) {
            unsigned lo = (unsigned)((2 * j) % 16), hi = (unsigned)((2 * j + 1) % 16);
            hB[(size_t)k * (N / 2) + j] = (unsigned char)(lo | (hi << 4));
        }
    // e4m3 blocks with a mild per-column spread so a column mis-map or a wrong
    // K block shows. The global factor is nonzero and not 1 so a dropped factor
    // shows.
    std::vector<unsigned char> hS((size_t)(K / 16) * N);
    std::vector<double> rS(hS.size());
    for (int kb = 0; kb < K / 16; kb++)
        for (int j = 0; j < N; j++) {
            const unsigned char b = (unsigned char)(0x30 + (j % 8));
            hS[(size_t)kb * N + j] = b;
            rS[(size_t)kb * N + j] = e4m3_to_f(b);
        }
    std::vector<float> hG{1.0f + (float)(rng() % 100) / 200.0f};

    std::vector<double> rA(fA.size());
    for (size_t i = 0; i < rA.size(); i++) rA[i] = h2f(hA[i]);
    std::vector<double> rB((size_t)K * N);
    for (int k = 0; k < K; k++)
        for (int j = 0; j < N; j++) {
            unsigned char byte = hB[(size_t)k * (N / 2) + j / 2];
            unsigned code = (j & 1) ? (byte >> 4) : (byte & 15);
            rB[(size_t)k * N + j] = e2m1_val(code);
        }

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
    upload(bG, hG.data(), bytesG);

    const int KTP = (K / 32) / KS;
    uint64_t pa = aA, pb = aB, pws = aW, pc = aC, psc = aS, pgs = aG;
    int32_t pM = M, pN = N, pK = K, pKTP = KTP, pKS = KS, pL2 = l2swiz, pGrp = 16;
    const void *params[] = {&pa, &pb, &pws, &pc,  &psc, &pgs, &pM,
                            &pN, &pK, &pKTP, &pKS, &pL2, &pGrp};

    GemmLaunch gemm{(uint32_t)(N / 128), (uint32_t)(M / 128), (uint32_t)KS, 128,
                    36864, 13, params};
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
    for (int t = 0; t < 2000; t++) {
        int i = rng() % M, j = rng() % N;
        double ref = 0;
        for (int k = 0; k < K; k++)
            ref += rA[(size_t)i * K + k] * rB[(size_t)k * N + j] *
                   rS[(size_t)(k / 16) * N + j];
        ref *= hG[0];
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

REGISTER_NVX_PROBE("nvfp4", "nvfp4 block-scaled GEMM", run_nvfp4);
