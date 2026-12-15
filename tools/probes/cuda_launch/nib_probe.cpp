// Correctness probe for the SHIPPED packed-nibble GEMMs in
// tools/probes/cuda_launch/kernels/gemm_f16_swz.cu, run through
// VK_NV_cuda_kernel_launch.
//
//   nib_probe <gemm.ptx> [M] [N] [K] [ks] [l2swiz] [fmt] [group]
//     fmt   = nvfp4 (default) | int4 | uint4 | nf4
//     group = the K group of the fp32 scale table for int4/uint4/nf4
//             (default 64; ignored for nvfp4, which always blocks 16).
//
// B is nibbles packed two per byte along N (element 2i low, 2i+1 high),
// [K][N/2]. The scale differs by format:
//   nvfp4 : one e4m3 BYTE per (16-value K block, column) in [K/16][N], times a
//           single fp32 global factor;
//   int4/uint4/nf4 : one fp32 per (K group, column) in [K/group][N].
// out is fp16 [M, N]. Reference from the SAME rounded operands, in double.
//
// NOTE the argument order: l2swiz is argv[6] and fmt is argv[7], i.e. the
// reverse of nvfp4_probe, which takes no group and puts fmt at argv[5]. That is
// historical, and it is why the two stayed separate probes instead of one with
// a flag -- the command lines in the README depend on it.
#include "nvx_probe_common.hpp"
#include "nvx_probe_registry.hpp"

using namespace nvx;

int run_nib(int argc, char **argv) {
    const char *ptx_path = argc > 1 ? argv[1] : "gemm.ptx";
    int M = argc > 2 ? atoi(argv[2]) : 256;
    int N = argc > 3 ? atoi(argv[3]) : 256;
    int K = argc > 4 ? atoi(argv[4]) : 128;
    int KS = argc > 5 ? atoi(argv[5]) : 1;
    // L2 band width (0 = row-major). Production runs 16.
    const int l2swiz = argc > 6 ? atoi(argv[6]) : 0;
    const char *fmt = argc > 7 ? argv[7] : "nvfp4";
    const int FMT = !strcmp(fmt, "int4")  ? kFmtInt4
                    : !strcmp(fmt, "uint4") ? kFmtUint4
                    : !strcmp(fmt, "nf4")   ? kFmtNf4
                                            : kFmtNvfp4;
    // Scale table's K group. NVFP4 always blocks 16; the group formats take it
    // from the weight (bench default 64).
    const int group = FMT == kFmtNvfp4 ? 16 : (argc > 8 ? atoi(argv[8]) : 64);
    std::vector<char> ptx = slurp(ptx_path);

    // A scale row must cover a whole BK=32 stage: group 16 (NVFP4) and 32/64/...
    // (the group formats, group_size % 32 == 0) both divide 32.
    if (M % 128 || N % 128 || K % 32 || (K / 32) % KS ||
        (K % group) || (32 % group)) {
        printf("bad shape (M%%128 N%%128 K%%32 (K/32)%%ks K%%group 32%%group)\n");
        return 1;
    }

    char what[160];
    snprintf(what, sizeof what, "shape %dx%dx%d ks=%d fmt=%s group=%d", M, N, K, KS,
             fmt, group);
    Device d;
    if (!d.open(what)) return kSkip;
    Module m;
    if (!m.create(d, ptx)) return 1;

    const char *gname = FMT == kFmtNf4    ? "vkop_gemm_nf4_swz"
                        : FMT == kFmtUint4 ? "vkop_gemm_uint4_swz"
                        : FMT == kFmtInt4  ? "vkop_gemm_int4_swz"
                                           : "vkop_gemm_nvfp4_swz";
    VkCudaFunctionNV fn_gemm = m.fn(d, gname);
    VkCudaFunctionNV fn_red = KS > 1 ? m.fn(d, "vkop_gemm_f16_red") : VK_NULL_HANDLE;

    const int ngrp = K / group;                                  // scale table rows
    const bool is_nv = FMT == kFmtNvfp4;
    // NVFP4's block table is e4m3 BYTES [K/16][N]; the group formats are fp32
    // [K/group][N]. One buffer either way, sized to whichever is larger.
    const VkDeviceSize bytesS = (VkDeviceSize)ngrp * N * (is_nv ? 1 : 4);
    const VkDeviceSize bytesA = (VkDeviceSize)M * K * 2;
    const VkDeviceSize bytesB = (VkDeviceSize)K * (N / 2);      // packed nibbles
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
    // Scale table. NVFP4: e4m3 bytes (0x38 = 1.0) with a mild per-column spread
    // so a column mis-map or wrong K block shows. Group formats: fp32 with the
    // same spread. The global factor (NVFP4 only) is a nonzero, non-1 constant
    // so a dropped factor shows.
    std::vector<unsigned char> hS(bytesS);
    std::vector<double> rS((size_t)ngrp * N);
    for (int g = 0; g < ngrp; g++)
        for (int j = 0; j < N; j++) {
            if (is_nv) {
                const unsigned char b = (unsigned char)(0x30 + (j % 8));
                hS[(size_t)g * N + j] = b;
                rS[(size_t)g * N + j] = e4m3_to_f(b);
            } else {
                const float v = 0.5f + (float)(j % 8) / 8.0f;
                reinterpret_cast<float *>(hS.data())[(size_t)g * N + j] = v;
                rS[(size_t)g * N + j] = v;
            }
        }
    std::vector<float> hG{1.0f + (float)(rng() % 100) / 200.0f};

    std::vector<double> rA(fA.size());
    for (size_t i = 0; i < rA.size(); i++) rA[i] = h2f(hA[i]);
    std::vector<double> rB((size_t)K * N);
    for (int k = 0; k < K; k++)
        for (int j = 0; j < N; j++) {
            unsigned char byte = hB[(size_t)k * (N / 2) + j / 2];
            unsigned code = (j & 1) ? (byte >> 4) : (byte & 15);
            rB[(size_t)k * N + j] = dec_code(FMT, code);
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
    int32_t pM = M, pN = N, pK = K, pKTP = KTP, pKS = KS, pL2 = l2swiz,
            pGrp = group;
    const void *params[] = {&pa, &pb, &pws, &pc,  &psc, &pgs, &pM,
                            &pN, &pK, &pKTP, &pKS, &pL2, &pGrp};

    GemmLaunch gemm{(uint32_t)(N / 128), (uint32_t)(M / 128), (uint32_t)KS, 128,
                    36864, 13, params};
    VkCudaLaunchInfoNV li = gemm.info(fn_gemm);

    uint64_t rws = aW, rc = aC, rmn = (uint64_t)M * N;
    int32_t rks = KS, rl2 = l2swiz;
    const void *rparams[] = {&rws, &rc, &rmn, &rks, &rl2};
    VkCudaLaunchInfoNV ri = reduce_launch(fn_red, rparams, 5, rmn);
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
                   rS[(size_t)(k / group) * N + j];
        if (is_nv) ref *= hG[0];   // the group formats carry no per-tensor factor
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

REGISTER_NVX_PROBE("nib", "int4 / uint4 / nf4 nibble-weight GEMM", run_nib);
