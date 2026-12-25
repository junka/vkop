#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <vector>
#include <cmath>

#include "setup.hpp"
#include "core/CudaBridge.hpp"
#include "core/Tensor.hpp"
#include "include/logger.hpp"

using vkop::core::Tensor;
using vkop::tests::TestCase;

#ifdef USE_CPP_REF
static void reference_matmul(const std::shared_ptr<Tensor<float>> &inputa, const std::shared_ptr<Tensor<float>> &inputb, std::shared_ptr<Tensor<float>> &output) {
    int M = inputa->get_height(); // A: [..., M, K]
    int K = inputa->get_width();
    int N = inputb->get_width();
    auto batch = inputa->get_batch();
    auto chan = inputa->get_channel();
    printf("M: %d, K: %d, N: %d\n", M, K, N);

    for (int b = 0; b < batch; b++) {
        for (int c = 0; c < chan; c++) {
            for (int i = 0; i < M; i++) {
                for (int j = 0; j < N; j++) {
                    float sum = 0.0F;
                    size_t idxc = (b * chan * M * N) + (c * M * N) + (i * N) + j;
                    for (int k = 0; k < K; k++) {
                        // M * k, K * N
                        size_t idxa = (b * chan * M * K) + (c * M * K) + (i * K) + k;
                        size_t idxb = (b * chan * K * N) + (c * K * N) + (k * N) + j;
                        sum += (*inputa)[idxa] * (*inputb)[idxb];
                    }
                    (*output)[idxc] = sum;
                }
            }
        }
    }
}
#endif
namespace {

template<typename T>
class MatMulTest : public TestCase<T> {
public:
    std::vector<int> t1;
    std::vector<int> t2;
    std::shared_ptr<Tensor<T>> inputa;
    std::shared_ptr<Tensor<T>> inputb;
    std::shared_ptr<Tensor<T>> output;

    MatMulTest(const std::vector<int> &t1, const std::vector<int> &t2) : TestCase<T>("MatMul"), t1(t1), t2(t2) {
        initTestdata();
    }

private:
    void initTestdata() {
        int batch = t1[0];
        inputa = std::make_shared<Tensor<T>>(t1);
        inputb = std::make_shared<Tensor<T>>(t2);
        size_t rank = t1.size();
        std::vector<int> to = {batch, t1[rank-2], t2[rank-1]};
        int kk = t1[rank-1];
        output = std::make_shared<Tensor<T>>(to);
        std::vector<int64_t> t1shape(t1.begin(), t1.end());
        std::vector<int64_t> t2shape(t2.begin(), t2.end());

        auto torch_in1 = torch::randn(t1shape, this->getTorchConf());
        auto torch_in2 = torch::randn(t2shape, this->getTorchConf());

        auto torch_output = torch::matmul(torch_in1, torch_in2);
        this->fillTensorFromTorch(inputa, torch_in1);
        this->fillTensorFromTorch(inputb, torch_in2);
        this->fillTensorFromTorch(output, torch_output);

        printf("M %d, N %d, K %d\n", to[rank-2], to[rank-1], kk);
        printf("==============================================================\n");
        printf("Input A:\n");
        auto shapea = inputa->getShape();
        inputa->print_tensor();
        printf("Input B:\n");
        auto shapeb = inputb->getShape();
        inputb->print_tensor();
#if 0
        reference_matmul(inputa, inputb, output);
#endif
        printf("Output:\n");
        output->print_tensor();
    }
};
}

TEST(MatMulTest, MatMulComprehensiveTest) {
    const std::vector<std::tuple<std::vector<int>, std::vector<int>>> test_cases = {
        {{5, 4, 1}, {5, 1, 6}},
        {{3, 4, 5}, {3, 5, 6}},
        {{3, 8, 16}, {3, 16, 32}},
        {{3, 15, 15}, {3, 15, 15}},
        {{3, 16, 16}, {3, 16, 16}},
    };
    for (const auto &test_case : test_cases) {
        auto [t1, t2] = test_case;
        MatMulTest<float> mmtest(t1, t2);
        EXPECT_TRUE(mmtest.run_test({mmtest.inputa, mmtest.inputb}, {mmtest.output}));

        MatMulTest<uint16_t> mmtest1(t1, t2);
        EXPECT_TRUE(mmtest1.run_test({mmtest1.inputa, mmtest1.inputb}, {mmtest1.output}));
    }
}

// The 3 <= batch*m <= 8 band is the only place where the split-K GEMV gate
// (batch*m <= 8) and the shared-memory tile gate (m >= tiled_min_m = 3 for fp16)
// are simultaneously true. matmul.comp's main() tests uPC.ksplit BEFORE uPC.tile,
// so with both flags raised the host dispatched the tile's grid
// (y = UP_DIV(m,64) = 1) into the split-K GEMV, which takes its output row from
// gl_WorkGroupID.y and therefore wrote only row 0; rows 1..m-1 kept whatever the
// output buffer held. Measured at HEAD on ARL (m=3..8) and on a RTX 4000 Ada
// (m=3..7 -- there coop claims m >= 8). The cases in MatMulComprehensiveTest
// cannot see this: their K < 256 keeps ksplit off, and they run the image
// backend. fp16 only, because both gates require fused_fp16.
TEST(MatMulTest, MatMulTileGemvRowOverlap) {
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<std::vector<int>, std::vector<int>>> cases = {
        {{3, 256}, {256, 64}},   // m below one TILE_M, ksplit-eligible K
        {{5, 256}, {256, 64}},
        {{8, 512}, {512, 96}},
        {{4, 1024}, {1024, 32}},
    };
    for (const auto &test_case : cases) {
        auto [t1, t2] = test_case;
        MatMulTest<uint16_t> mmtest(t1, t2);
        EXPECT_TRUE(mmtest.run_test({mmtest.inputa, mmtest.inputb},
                                    {mmtest.output}));
    }
}

// The 128x128 tile kernel (uPC.tile == 2) takes fp16 [batch,K,N] shapes with
// m >= 256, n >= 256, N % 8 == 0, once the shape has the 128 64x64 tiles the
// selector wants before it picks plain `tiled` over `tiled_ks`. Ragged M and N (not
// multiples of 128) hit its row/column guards; the batched case its per-batch
// A/output offsets.
TEST(MatMulTest, MatMulTile128) {
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<std::vector<int>, std::vector<int>>> cases = {
        {{512, 128}, {128, 1024}},
        {{520, 256}, {256, 1032}},
        {{2, 264, 64}, {2, 64, 1288}},
    };
    for (const auto &test_case : cases) {
        auto [t1, t2] = test_case;
        MatMulTest<uint16_t> mmtest(t1, t2);
        EXPECT_TRUE(mmtest.run_test({mmtest.inputa, mmtest.inputb},
                                    {mmtest.output}));
    }
}

// A batched activation times a shared rank-2 weight used to index B by flat
// batch, as if every batch had its own slice: batch >= 1 read past the weight
// (zeros in a fresh SSBO, or the next tensor in the unified weight region).
// b_shared folds every batch index to slice 0. Covers the decode/split-K path,
// the tile/coop path, and a folded-transpose ([N,K]) weight.
namespace {
template <typename T>
class MatMulBroadcastWeightTest : public TestCase<T> {
public:
    std::shared_ptr<Tensor<T>> inputa, inputb, output;

    MatMulBroadcastWeightTest(int batch, int m, int k, int n, bool trans_b)
        : TestCase<T>("MatMul") {
        inputa = std::make_shared<Tensor<T>>(std::vector<int>{batch, m, k});
        inputb = std::make_shared<Tensor<T>>(
            trans_b ? std::vector<int>{n, k} : std::vector<int>{k, n});
        output = std::make_shared<Tensor<T>>(std::vector<int>{batch, m, n});

        auto ta = torch::randn({batch, m, k}, this->getTorchConf());
        auto weight = torch::randn({k, n}, this->getTorchConf());
        auto ref = torch::matmul(ta, weight);
        auto stored_weight =
            trans_b ? weight.transpose(-1, -2).contiguous() : weight;
        this->fillTensorFromTorch(inputa, ta);
        this->fillTensorFromTorch(inputb, stored_weight);
        this->fillTensorFromTorch(output, ref);
    }
};
} // namespace

TEST(MatMulTest, MatMulBatchBroadcastWeight) {
    vkop::tests::ScopedBufferBackend buffer;
    struct Case {
        int batch, m, k, n;
        bool trans_b;
    };
    const std::vector<Case> cases = {
        {2, 1, 256, 64, false},  // decode; batch*m <= 8 -> split-K GEMV
        {2, 16, 512, 96, false}, // batch*m > 8 -> coop, or the tile on non-coop
        {2, 3, 256, 64, true},   // transposed [N,K] weight
        // transB weights now reach the tiled prefill kernels too: the 64-row
        // tile's pipelined [column][k-pair] staging and the 128x128 tile's
        // [k-pair][column] staging both feed the same FMA nest as the row form.
        {1, 64, 256, 1024, true},   // 64-tile transB, several k-tiles
        {1, 512, 256, 1024, true},  // 128x128 tile transB
    };
    for (const auto &c : cases) {
        MatMulBroadcastWeightTest<uint16_t> t(c.batch, c.m, c.k, c.n,
                                              c.trans_b);
        std::unordered_map<std::string, std::string> attrs;
        if (c.trans_b) attrs["transB"] = "1";
        EXPECT_TRUE(t.run_test({t.inputa, t.inputb}, {t.output},
            [attrs](std::unique_ptr<vkop::ops::Operator> &op) {
                if (!attrs.empty()) op->setAttribute(attrs);
            }))
            << "batch=" << c.batch << " m=" << c.m << " k=" << c.k
            << " n=" << c.n << " transB=" << c.trans_b;
    }
}

// The fp16 split-K GEMV on a [N, K] weight (matmul16_ksplit_transb), the
// layout every --hf-checkpoint graph keeps. Decode rows (batch*m <= 8,
// K >= 256): K/2 not a multiple of the lane slice count (ragged last word),
// N not a multiple of a block's columns (quads past N), one and several rows.
TEST(MatMulTest, MatMulSplitKGemvTransB) {
    vkop::tests::ScopedBufferBackend buffer;
    struct Case {
        int batch, m, k, n;
    };
    const std::vector<Case> cases = {
        {1, 1, 2048, 2048}, {1, 1, 1410, 68}, {2, 3, 258, 12},
        {1, 8, 5632, 96},   {1, 1, 256, 4},
    };
    for (const auto &c : cases) {
        MatMulBroadcastWeightTest<uint16_t> t(c.batch, c.m, c.k, c.n, true);
        EXPECT_TRUE(t.run_test({t.inputa, t.inputb}, {t.output},
            [](std::unique_ptr<vkop::ops::Operator> &op) {
                op->setAttribute({{"transB", "1"}});
            }))
            << "batch=" << c.batch << " m=" << c.m << " k=" << c.k
            << " n=" << c.n;
    }
}

// Odd N < 16 (matmul16_odd_n_narrow): a block row's x-lanes split K across
// the few columns. N = 1 is Qwen2-MoE's shared_expert_gate; both layouts,
// decode and prefill rows, a row count that leaves a block row partly empty.
TEST(MatMulTest, MatMulNarrowOddN) {
    vkop::tests::ScopedBufferBackend buffer;
    struct Case {
        int batch, m, k, n;
        bool trans_b;
    };
    const std::vector<Case> cases = {
        {1, 1, 2048, 1, false}, {1, 1, 2048, 1, true}, {2, 3, 300, 3, true},
        {1, 37, 2048, 1, false}, {1, 5, 129, 7, false}, {1, 2, 1000, 15, true},
    };
    for (const auto &c : cases) {
        MatMulBroadcastWeightTest<uint16_t> t(c.batch, c.m, c.k, c.n,
                                              c.trans_b);
        std::unordered_map<std::string, std::string> attrs;
        if (c.trans_b) attrs["transB"] = "1";
        EXPECT_TRUE(t.run_test({t.inputa, t.inputb}, {t.output},
            [attrs](std::unique_ptr<vkop::ops::Operator> &op) {
                if (!attrs.empty()) op->setAttribute(attrs);
            }))
            << "batch=" << c.batch << " m=" << c.m << " k=" << c.k
            << " n=" << c.n << " transB=" << c.trans_b;
    }
}

// The Apple 8x8x8 coopmat GEMM (matmul_coop8.comp, MoltenVK only; elsewhere
// these shapes run the SIMT tile and the test still holds). It takes the
// plain fp16 tile shape with N % 64 == 0, K % 16 == 0 and M >= 64: M off the
// 64-row tile, a per-batch B, and a batched A over a shared rank-2 weight.
TEST(MatMulTest, MatMulCoop8) {
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<std::vector<int>, std::vector<int>>> cases = {
        {{130, 256}, {256, 192}},
        {{2, 100, 64}, {2, 64, 128}},
        {{64, 48}, {48, 64}},
    };
    for (const auto &test_case : cases) {
        auto [t1, t2] = test_case;
        MatMulTest<uint16_t> mmtest(t1, t2);
        EXPECT_TRUE(mmtest.run_test({mmtest.inputa, mmtest.inputb},
                                    {mmtest.output}));
    }
    MatMulBroadcastWeightTest<uint16_t> bw(3, 70, 128, 64, false);
    EXPECT_TRUE(bw.run_test({bw.inputa, bw.inputb}, {bw.output}));
    // transB: a [N, K] weight (the ViT's lowered Gemm), batched and shared.
    for (auto [batch, m, k, n] : std::vector<std::tuple<int, int, int, int>>{
             {1, 130, 256, 192}, {3, 70, 128, 64}}) {
        MatMulBroadcastWeightTest<uint16_t> tw(batch, m, k, n, true);
        EXPECT_TRUE(tw.run_test({tw.inputa, tw.inputb}, {tw.output},
            [](std::unique_ptr<vkop::ops::Operator> &op) {
                op->setAttribute({{"transB", "1"}});
            }))
            << "transB batch=" << batch << " m=" << m;
    }
}

// SwiGLU gate/up fold (MatMul swiglu=1, converter fuse_swiglu_gate_up): B is
// Wg and Wu interleaved four columns at a time, [K, 2*N_up], and the output is
// silu(x . Wg) * (x . Wu). Three routes apply it: the fp16 WIDE split-K GEMV
// (decode rows) and the Apple coopmat GEMM (M >= 64) in their own epilogue,
// and every other route (here M = 20 on the tile) through the scratch + pack
// pass.
namespace {
template <typename T>
class MatMulSwigluTest : public TestCase<T> {
public:
    std::shared_ptr<Tensor<T>> inputa, inputb, output;

    // trans_b: B stored [2*N_up, K] (the converter's fold of an
    // --hf-checkpoint [out, in] pair: ROWS interleaved four at a time).
    MatMulSwigluTest(int batch, int m, int k, int n_up, bool trans_b = false)
        : TestCase<T>("MatMul") {
        inputa = std::make_shared<Tensor<T>>(std::vector<int>{batch, m, k});
        inputb = std::make_shared<Tensor<T>>(
            trans_b ? std::vector<int>{2 * n_up, k}
                    : std::vector<int>{k, 2 * n_up});
        output = std::make_shared<Tensor<T>>(std::vector<int>{batch, m, n_up});
        auto x = torch::randn({batch, m, k}, this->getTorchConf()) * 0.5;
        auto wg = torch::randn({k, n_up}, this->getTorchConf()) * 0.1;
        auto wu = torch::randn({k, n_up}, this->getTorchConf()) * 0.1;
        auto g = torch::matmul(x.to(torch::kFloat), wg.to(torch::kFloat));
        auto u = torch::matmul(x.to(torch::kFloat), wu.to(torch::kFloat));
        auto ref = (g * torch::sigmoid(g) * u).to(x.dtype());
        auto gu = torch::cat({wg.reshape({k, n_up / 4, 4}),
                              wu.reshape({k, n_up / 4, 4})}, 2)
                      .reshape({k, 2 * n_up}).contiguous();
        this->fillTensorFromTorch(inputa, x);
        this->fillTensorFromTorch(
            inputb, trans_b ? gu.transpose(0, 1).contiguous() : gu);
        this->fillTensorFromTorch(output, ref);
    }
};
} // namespace

TEST(MatMulTest, MatMulSwigluGateUp) {
    vkop::tests::ScopedBufferBackend buffer;
    struct Case {
        int batch, m, k, n_up;
    };
    const std::vector<Case> cases = {
        {1, 1, 512, 2048},  // decode, wide N: WIDE split-K GEMV epilogue
        {2, 1, 128, 64},    // narrow decode rows: scratch + pack pass
        {1, 20, 128, 96},   // tile route: scratch + pack pass
        {1, 130, 128, 128}, // M >= 64: coopmat epilogue on MoltenVK
    };
    for (const auto &c : cases) {
        MatMulSwigluTest<uint16_t> t(c.batch, c.m, c.k, c.n_up);
        EXPECT_TRUE(t.run_test({t.inputa, t.inputb}, {t.output},
            [](std::unique_ptr<vkop::ops::Operator> &op) {
                op->setAttribute({{"swiglu", "1"}});
            }))
            << "batch=" << c.batch << " m=" << c.m << " k=" << c.k
            << " n_up=" << c.n_up;
    }
}

// The same fold on a transB B ([2*N_up, K], rows interleaved four at a time):
// decode rows take the 4-column split-K GEMV, whose store applies the
// activation (ks_store_flat_at, wide == 2); the rest the tile / coopmat
// routes as above.
TEST(MatMulTest, MatMulSwigluGateUpTransB) {
    vkop::tests::ScopedBufferBackend buffer;
    struct Case {
        int batch, m, k, n_up;
    };
    const std::vector<Case> cases = {
        {1, 1, 2048, 5632}, // Qwen1.5-MoE shared expert, decode
        {2, 3, 512, 68},    // several rows; N/4 not a multiple of a block
        {1, 1, 256, 4},     // one gate/up quad pair
        {1, 20, 128, 96},   // tile route
        {1, 130, 128, 128}, // M >= 64: coopmat
    };
    for (const auto &c : cases) {
        MatMulSwigluTest<uint16_t> t(c.batch, c.m, c.k, c.n_up, true);
        EXPECT_TRUE(t.run_test({t.inputa, t.inputb}, {t.output},
            [](std::unique_ptr<vkop::ops::Operator> &op) {
                op->setAttribute({{"swiglu", "1"}, {"transB", "1"}});
            }))
            << "batch=" << c.batch << " m=" << c.m << " k=" << c.k
            << " n_up=" << c.n_up;
    }
}

// The fold kernels read B as 16-bit words. An fp32 interleaved weight reached
// them from an fp32 export (the converter's fold entry had no dtype, so the
// FP16 domain pass never downcast it) and decoded as pairs of halves: every
// output NaN, on every route. The host now refuses it by name.
TEST(MatMulTest, MatMulSwigluRefusesFp32Weight) {
    vkop::tests::ScopedBufferBackend buffer;
    for (int m : {1, 20}) {
        MatMulSwigluTest<uint16_t> t(1, m, 128, 96);
        auto wide = std::make_shared<Tensor<float>>(std::vector<int>{128, 192});
        wide->fillToCPU(std::vector<float>(128 * 192, 0.01F));
        std::string what;
        try {
            t.run_test({t.inputa, wide}, {t.output},
                       [](std::unique_ptr<vkop::ops::Operator> &op) {
                           op->setAttribute({{"swiglu", "1"}});
                       });
        } catch (const std::runtime_error &e) {
            what = e.what();
        }
        EXPECT_NE(what.find("fp32 weight"), std::string::npos)
            << "m=" << m << ": expected the fold's fp32 refusal, got '"
            << what << "'";
    }
}

// ONNX MatMul with a 1-D operand: a rank-1 A is a single row [K] (promoted to
// [1,K]), a rank-1 B a single column [K] (promoted to [K,1]), and the promoted
// dim is dropped from the output again — {K}x{K,N} -> {N}, {M,K}x{K} -> {M}.
// The buffer op used to `return` on rank < 2 without dispatching at all, so the
// freshly allocated output kept whatever it held (zeros); MatMulImage read
// shape[rank-2] out of bounds.
namespace {
template <typename T>
class MatMulRank1Test : public TestCase<T> {
public:
    std::shared_ptr<Tensor<T>> inputa;
    std::shared_ptr<Tensor<T>> inputb;
    std::shared_ptr<Tensor<T>> output;

    MatMulRank1Test(const std::vector<int> &t1, const std::vector<int> &t2)
        : TestCase<T>("MatMul") {
        inputa = std::make_shared<Tensor<T>>(t1);
        inputb = std::make_shared<Tensor<T>>(t2);
        std::vector<int64_t> s1(t1.begin(), t1.end());
        std::vector<int64_t> s2(t2.begin(), t2.end());
        auto torch_in1 = torch::randn(s1, this->getTorchConf());
        auto torch_in2 = torch::randn(s2, this->getTorchConf());
        auto torch_output = torch::matmul(torch_in1, torch_in2);

        // Rank-0 (both operands 1-D) materializes as [1], the form the
        // converter writes ONNX scalars in.
        std::vector<int> to(torch_output.sizes().begin(),
                            torch_output.sizes().end());
        if (to.empty()) {
            to = {1};
        }
        output = std::make_shared<Tensor<T>>(to);
        this->fillTensorFromTorch(inputa, torch_in1);
        this->fillTensorFromTorch(inputb, torch_in2);
        this->fillTensorFromTorch(output, torch_output);
    }
};
} // namespace

TEST(MatMulTest, MatMulRank1Operands) {
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<std::vector<int>, std::vector<int>>> cases = {
        {{6}, {6, 4}}, // [K] x [K,N] -> [N]
        {{5, 6}, {6}}, // [M,K] x [K] -> [M]
        {{6}, {6}},    // [K] x [K] -> scalar ([1])
    };
    for (const auto &test_case : cases) {
        auto [t1, t2] = test_case;
        MatMulRank1Test<float> t(t1, t2);
        EXPECT_TRUE(t.run_test({t.inputa, t.inputb}, {t.output}));
        MatMulRank1Test<uint16_t> th(t1, t2);
        EXPECT_TRUE(th.run_test({th.inputa, th.inputb}, {th.output}));
    }
}

// Attention QK^T epilogue: MatMul * epi_scale + epi_bias[col], where the bias
// is broadcast over the head axis (bias batch = total batch / heads). Verifies
// the shader's epi_bias_at indexing and the scale-then-add order against a
// torch reference that does the same matmul * scale + bias.
namespace {
template <typename T>
class MatMulEpiTest : public TestCase<T> {
public:
    int B, heads, M, K, N;
    float scale;
    std::shared_ptr<Tensor<T>> inputa, inputb, bias, output;
    // The fp32 torch reference for (A@B)*scale+bias; the epilogue case differs
    // by low bits that are past the suite's 2% fp16 band there and shifts each
    // row by the same amount into the softmax, so it compares against logits in
    // the native fp16 instead.
    std::shared_ptr<Tensor<T>> logits;

    MatMulEpiTest(int B, int heads, int M, int K, int N, float scale)
        : TestCase<T>("MatMul"), B(B), heads(heads), M(M), K(K), N(N),
          scale(scale) {
        int batch = B * heads;
        inputa = std::make_shared<Tensor<T>>(std::vector<int>{batch, M, K});
        inputb = std::make_shared<Tensor<T>>(std::vector<int>{batch, K, N});
        // bias is [B, M, N] (broadcast over heads); the runtime reads
        // epi_bias_batch = B from its element count.
        bias = std::make_shared<Tensor<T>>(std::vector<int>{B, M, N});
        output = std::make_shared<Tensor<T>>(std::vector<int>{batch, M, N});

        auto ta = torch::randn({batch, M, K}, this->getTorchConf());
        auto tb = torch::randn({batch, K, N}, this->getTorchConf());
        auto tbias = torch::randn({B, M, N}, this->getTorchConf());
        // ref = (A @ B) * scale + bias[b/heads]
        auto mm = torch::matmul(ta, tb);
        auto bias_rep = tbias.repeat_interleave(heads, 0); // [B*heads, M, N]
        auto ref = mm * scale + bias_rep;
        this->fillTensorFromTorch(inputa, ta);
        this->fillTensorFromTorch(inputb, tb);
        this->fillTensorFromTorch(bias, tbias);
        this->fillTensorFromTorch(output, ref);
        logits = std::make_shared<Tensor<T>>(true);
        logits->resize(std::vector<int>{batch, M, N});
        this->fillTensorFromTorch(
            logits, (mm * scale + bias_rep).to(torch::kFloat16));
    }

    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int idx,
                       const std::shared_ptr<vkop::core::ITensor> &out_t,
                       const std::shared_ptr<vkop::core::ITensor> &exp_t)
        override {
        auto out = vkop::core::as_tensor<T>(out_t);
        auto lg = vkop::core::as_tensor<T>(logits);
        for (int i = 0; i < out->num_elements(); i++) {
            float ov = vkop::core::ITensor::fp16_to_fp32((*out)[i]);
            float lv = vkop::core::ITensor::fp16_to_fp32((*lg)[i]);
            // The only slack allowed is the one fp16 rounding of the final
            // multiply; a missing bias or a wrong head moves a value by an
            // O(1) amount, far outside this band.
            if (std::isnan(ov)) {
                LOG_ERROR("epi MatMul NaN at %d, expected %f", i, lv);
                return false;
            }
            float band = 0.005F + 0.01F * std::abs(lv);
            if (std::abs(ov - lv) > band) {
                LOG_ERROR("epi MatMul Fail (%d): %f vs fp16 ref %f (band %f)",
                          i, ov, lv, band);
                return false;
            }
        }
        return true;
    }
};
} // namespace

TEST(MatMulTest, MatMulEpilogueScaleBias) {
    // The scale/bias epilogue only exists in the buffer (SSBO) shader set;
    // the image path has no epilogue at all, so force the backend here.
    vkop::tests::ScopedBufferBackend buffer;
    // (B, heads, M, K, N, scale) — decode shape: 1 batch, 16 heads, q=1, hd=128
    // is too slow to fill; use a smaller K and a couple of shapes.
    const std::vector<std::tuple<int, int, int, int, int, float>> cases = {
        {2, 4, 1, 16, 8, 0.0884f},
        {1, 8, 3, 32, 16, 0.5f},
        {2, 2, 4, 16, 16, 1.0f},
        // Odd N routes through matmul16_odd_n + the fp32->half2 pack pass,
        // which must carry the epilogue too (a real prefill has odd kv_len).
        {1, 2, 3, 16, 9, 0.0884f},
        {2, 4, 1, 32, 7, 0.5f},
    };
    for (const auto &c : cases) {
        auto [B, heads, M, K, N, scale] = c;
        MatMulEpiTest<uint16_t> t(B, heads, M, K, N, scale);
        std::unordered_map<std::string, std::string> attr = {
            {"epi_scale", std::to_string(scale)},
            {"epi_bias", "1"},
        };
        EXPECT_TRUE(t.run_test({t.inputa, t.inputb, t.bias}, {t.output},
            [&attr](std::unique_ptr<vkop::ops::Operator> &op) {
                op->setAttribute(attr);
            })) << "pattern=" << B << "/" << heads << "/" << M << "/" << K
                << "/" << N
                << " | B=" << B << " heads=" << heads << " M=" << M
                << " K=" << K << " N=" << N;
    }
}

// A DENSE column bias: MatMul(A[M,K], B[K,N]) + bias[N] with a 2-D A, which is
// what the converter's fuse_col_bias writes for a float weight (the qkv/proj/
// mlp projections of every transformer block). The attention test above covers
// the 3-D broadcast-over-heads indexing; this one pins the rank-1 case, where
// M and the batch are real and the bias must only advance along the column.
namespace {
template <typename T>
class MatMulColBiasTest : public TestCase<T> {
public:
    int M, K, N;
    std::shared_ptr<Tensor<T>> inputa, inputb, output;
    // The bias is an fp32 [N] table on the col_bias contract: the pack pass
    // reads it with as_tensor<float> whatever width the product around it
    // runs at, so it is NOT an activation tensor and must not be half.
    std::shared_ptr<Tensor<float>> bias;
    std::shared_ptr<Tensor<T>> logits;

    MatMulColBiasTest(int M, int K, int N)
        : TestCase<T>("MatMul"), M(M), K(K), N(N) {
        inputa = std::make_shared<Tensor<T>>(std::vector<int>{M, K});
        inputb = std::make_shared<Tensor<T>>(std::vector<int>{K, N});
        bias = std::make_shared<Tensor<float>>(std::vector<int>{N});
        output = std::make_shared<Tensor<T>>(std::vector<int>{M, N});

        auto ta = torch::randn({M, K}, this->getTorchConf());
        auto tb = torch::randn({K, N}, this->getTorchConf());
        // The bias is an fp32 [N] table (see the member comment), so it is
        // generated in fp32 whatever the activation width is.
        auto tbias = torch::randn({N}, torch::TensorOptions().dtype(
            torch::kFloat32));
        auto ref = torch::matmul(ta, tb) + tbias;
        this->fillTensorFromTorch(inputa, ta);
        this->fillTensorFromTorch(inputb, tb);
        this->fillTensorFromTorch(bias, tbias);
        // The fp32 addend promotes `ref` to fp32; the output tensor is the
        // activation's width, so hand it back the half it expects.
        this->fillTensorFromTorch(output,
                                  ref.to(this->getTorchConf().dtype()));
        logits = std::make_shared<Tensor<T>>(true);
        logits->resize(std::vector<int>{M, N});
        this->fillTensorFromTorch(logits,
                                  ref.to(torch::kFloat16).to(torch::kFloat16));
    }

    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int idx,
                       const std::shared_ptr<vkop::core::ITensor> &out_t,
                       const std::shared_ptr<vkop::core::ITensor> &exp_t)
        override {
        auto out = vkop::core::as_tensor<T>(out_t);
        auto lg = vkop::core::as_tensor<T>(logits);
        for (int i = 0; i < out->num_elements(); i++) {
            float ov = vkop::core::ITensor::fp16_to_fp32((*out)[i]);
            float lv = vkop::core::ITensor::fp16_to_fp32((*lg)[i]);
            if (std::isnan(ov)) {
                LOG_ERROR("col-bias MatMul NaN at %d, expected %f", i, lv);
                return false;
            }
            // A dropped bias or one indexed by the row moves an element by an
            // O(1) amount; only the final fp16 rounding is allowed here.
            float band = 0.005F + 0.01F * std::abs(lv);
            if (std::abs(ov - lv) > band) {
                LOG_ERROR("col-bias MatMul Fail (%d): %f vs fp16 ref %f "
                          "(band %f)", i, ov, lv, band);
                return false;
            }
        }
        return true;
    }
};
} // namespace

// The GELU epilogue: the same dense col_bias contract plus gelu=1 (tanh
// approximation) or gelu=2 (erf form), applied in the pack pass after the
// bias. The reference is computed in fp32 with the exact constants the
// converter carries from the FusedElemwise program.
namespace {
template <typename T>
class MatMulGeluTest : public TestCase<T> {
public:
    int M, K, N, kind;
    std::shared_ptr<Tensor<T>> inputa, inputb, output;
    std::shared_ptr<Tensor<float>> bias;
    std::shared_ptr<Tensor<T>> logits;

    MatMulGeluTest(int M, int K, int N, int kind)
        : TestCase<T>("MatMul"), M(M), K(K), N(N), kind(kind) {
        inputa = std::make_shared<Tensor<T>>(std::vector<int>{M, K});
        inputb = std::make_shared<Tensor<T>>(std::vector<int>{K, N});
        bias = std::make_shared<Tensor<float>>(std::vector<int>{N});
        output = std::make_shared<Tensor<T>>(std::vector<int>{M, N});

        auto ta = torch::randn({M, K}, this->getTorchConf());
        auto tb = torch::randn({K, N}, this->getTorchConf());
        auto tbias = torch::randn({N}, torch::TensorOptions().dtype(
            torch::kFloat32));
        auto z = torch::matmul(ta, tb) + tbias;
        auto zf = z.to(torch::kFloat32);
        torch::Tensor ref;
        if (kind == 1) {
            const float c0 = 0.7978515625f;
            const float c1 = 0.044708251953125f;
            auto x2 = zf * zf;
            auto x3 = zf * x2;
            auto t = c1 * x3;
            t = zf + t;
            t = c0 * t;
            t = torch::tanh(t);
            ref = 0.5f * (zf * (1.0f + t));
        } else {
            const float c0 = 1.4140625f;
            ref = 0.5f * (zf * (1.0f + torch::erf(zf / c0)));
        }
        this->fillTensorFromTorch(inputa, ta);
        this->fillTensorFromTorch(inputb, tb);
        this->fillTensorFromTorch(bias, tbias);
        auto refh = ref.to(this->getTorchConf().dtype());
        this->fillTensorFromTorch(output, refh);
        logits = std::make_shared<Tensor<T>>(true);
        logits->resize(std::vector<int>{M, N});
        this->fillTensorFromTorch(logits, refh);
    }

    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int idx,
                       const std::shared_ptr<vkop::core::ITensor> &out_t,
                       const std::shared_ptr<vkop::core::ITensor> &exp_t)
        override {
        auto out = vkop::core::as_tensor<T>(out_t);
        auto lg = vkop::core::as_tensor<T>(logits);
        for (int i = 0; i < out->num_elements(); i++) {
            float ov = vkop::core::ITensor::fp16_to_fp32((*out)[i]);
            float lv = vkop::core::ITensor::fp16_to_fp32((*lg)[i]);
            if (std::isnan(ov)) {
                LOG_ERROR("gelu MatMul NaN at %d, expected %f", i, lv);
                return false;
            }
            float band = 0.01F + 0.02F * std::abs(lv);
            if (std::abs(ov - lv) > band) {
                LOG_ERROR("gelu MatMul Fail (%d): %f vs fp16 ref %f "
                          "(band %f)", i, ov, lv, band);
                return false;
            }
        }
        return true;
    }
};
} // namespace

TEST(MatMulTest, DenseColumnBiasGeluEpilogue) {
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<int, int, int>> cases = {
        {1, 32, 16},
        {4, 32, 16},
        {3, 64, 8},
        {8, 128, 24},
        {5, 96, 40},
    };
    for (int kind = 1; kind <= 2; ++kind) {
        for (const auto &c : cases) {
            auto [M, K, N] = c;
            MatMulGeluTest<uint16_t> t(M, K, N, kind);
            std::unordered_map<std::string, std::string> attr = {
                {"col_bias", "1"},
                {"gelu", std::to_string(kind)},
                {"gelu_c0", kind == 1 ? "0.7978515625" : "1.4140625"},
                {"gelu_c1", "0.044708251953125"},
            };
            EXPECT_TRUE(t.run_test({t.inputa, t.inputb, t.bias}, {t.output},
                [&attr](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(attr);
                })) << "kind=" << kind << " M=" << M << " K=" << K
                    << " N=" << N;
        }
    }
}

TEST(MatMulTest, DenseColumnBiasEpilogue) {
    // fuse_col_bias's float-weight form: [A, B, bias] with col_bias=1 and an
    // fp32 [N] bias, finished by the pack pass. Covers M == 1 (decode) and
    // M > 1 (prefill), and both an N that divides the pack pass's 8-column
    // groups and one that is a multiple of 8 but not of 32.
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<int, int, int>> cases = {
        {1, 32, 16},
        {4, 32, 16},
        {3, 64, 8},
        {8, 128, 24},
        {5, 96, 40},
    };
    for (const auto &c : cases) {
        auto [M, K, N] = c;
        MatMulColBiasTest<uint16_t> t(M, K, N);
        std::unordered_map<std::string, std::string> attr = {
            {"col_bias", "1"},
        };
        EXPECT_TRUE(t.run_test({t.inputa, t.inputb, t.bias}, {t.output},
            [&attr](std::unique_ptr<vkop::ops::Operator> &op) {
                op->setAttribute(attr);
            })) << "M=" << M << " K=" << K << " N=" << N;
    }
}

// Plan B: fused QK^T + scale/bias epilogue + Softmax. The MatMul kernel does
// the K-dot, applies epi_scale*result + epi_bias[col], then an in-kernel online
// softmax (per-row max -> sum-of-exp -> normalize) and stores exp(x-max)/sum.
// Verifies against a torch reference that does softmax(mm*scale + bias, dim=-1)
// with the same head-broadcast bias as the epi test.
namespace {
template <typename T>
class MatMulSoftmaxTest : public TestCase<T> {
public:
    int B, heads, M, K, N;
    float scale;
    std::shared_ptr<Tensor<T>> inputa, inputb, bias, output;

    MatMulSoftmaxTest(int B, int heads, int M, int K, int N, float scale)
        : TestCase<T>("MatMul"), B(B), heads(heads), M(M), K(K), N(N),
          scale(scale) {
        int batch = B * heads;
        inputa = std::make_shared<Tensor<T>>(std::vector<int>{batch, M, K});
        inputb = std::make_shared<Tensor<T>>(std::vector<int>{batch, K, N});
        bias = std::make_shared<Tensor<T>>(std::vector<int>{B, M, N});
        output = std::make_shared<Tensor<T>>(std::vector<int>{batch, M, N});

        auto ta = torch::randn({batch, M, K}, this->getTorchConf());
        auto tb = torch::randn({batch, K, N}, this->getTorchConf());
        auto tbias = torch::randn({B, M, N}, this->getTorchConf());
        auto mm = torch::matmul(ta, tb);
        auto bias_rep = tbias.repeat_interleave(heads, 0);
        auto logits = mm * scale + bias_rep;
        // softmax over the last (N) axis, computed in fp32 then cast back.
        auto ref = torch::softmax(logits.to(torch::kFloat32), -1).to(this->getTorchConf());
        this->fillTensorFromTorch(inputa, ta);
        this->fillTensorFromTorch(inputb, tb);
        this->fillTensorFromTorch(bias, tbias);
        this->fillTensorFromTorch(output, ref);
    }

    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int idx,
                       const std::shared_ptr<vkop::core::ITensor> &out_t,
                       const std::shared_ptr<vkop::core::ITensor> &exp_t)
        override {
        auto out = vkop::core::as_tensor<T>(out_t);
        auto exp = vkop::core::as_tensor<T>(exp_t);
        for (int i = 0; i < out->num_elements(); i++) {
            float ov = vkop::core::ITensor::fp16_to_fp32((*out)[i]);
            float ev = vkop::core::ITensor::fp16_to_fp32((*exp)[i]);
            // The reference divides in fp32, so the default band (2% of |e|)
            // is what separates a real error from rounding.
            if (std::isnan(ov)) {
                LOG_ERROR("softmax MatMul NaN at %d, expected %f", i, ev);
                return false;
            }
            float threshold =
                (std::abs(ev) > 1.0F) ? (std::abs(ev) * 0.02F) : 0.02F;
            if (std::abs(ov - ev) > threshold) {
                LOG_ERROR("softmax MatMul Fail (%d): %f vs %f (thr %f)", i, ov,
                          ev, threshold);
                return false;
            }
        }
        return true;
    }
};
} // namespace

TEST(MatMulTest, MatMulSoftmaxFusion) {
    // attn_softmax only exists in the buffer (SSBO) shader set; force it.
    vkop::tests::ScopedBufferBackend buffer;
    // (B, heads, M, K, N, scale) — attention-QK^T decode shapes. M is the q_len
    // (1 at decode); a small M>1 case exercises multi-row workgroups.
    const std::vector<std::tuple<int, int, int, int, int, float>> cases = {
        {2, 4, 1, 16, 64, 0.0884f},
        {1, 8, 1, 32, 128, 0.5f},
        {2, 2, 2, 16, 64, 1.0f},
        // Boundaries of the kernel's own limits: n_owned = ceil(N/256) columns
        // per lane means N=2 (one live lane) and N=512 (two per lane) are the
        // ends of the row-reduce, and K=1024 is the sA_row staging capacity the
        // host gate (k <= 1024) mirrors.
        {2, 4, 1, 16, 2, 0.0884f},
        {2, 2, 1, 16, 512, 0.5f},
        {1, 4, 1, 1024, 64, 0.0884f},
    };
    for (const auto &c : cases) {
        auto [B, heads, M, K, N, scale] = c;
        MatMulSoftmaxTest<uint16_t> t(B, heads, M, K, N, scale);
        std::unordered_map<std::string, std::string> attr = {
            {"epi_scale", std::to_string(scale)},
            {"epi_bias", "1"},
            {"attn_softmax", "1"},
        };
        EXPECT_TRUE(t.run_test({t.inputa, t.inputb, t.bias}, {t.output},
            [&attr](std::unique_ptr<vkop::ops::Operator> &op) {
                op->setAttribute(attr);
            })) << "B=" << B << " heads=" << heads << " M=" << M
                << " K=" << K << " N=" << N;
    }
}

// transB=1 variant: the real attention QK^T ships K transposed ([batch, N, K]),
// so the kernel's transB column-walk must produce the same softmax. B is stored
// as [batch, N, K]; the reference matmul uses the un-transposed [K, N] weight.
namespace {
template <typename T>
class MatMulSoftmaxTransBTest : public TestCase<T> {
public:
    MatMulSoftmaxTransBTest(int B, int heads, int M, int K, int N, float scale)
        : TestCase<T>("MatMul") {
        int batch = B * heads;
        auto inputa = std::make_shared<Tensor<T>>(std::vector<int>{batch, M, K});
        auto inputb = std::make_shared<Tensor<T>>(std::vector<int>{batch, N, K});
        auto bias = std::make_shared<Tensor<T>>(std::vector<int>{B, M, N});
        auto output = std::make_shared<Tensor<T>>(std::vector<int>{batch, M, N});

        auto ta = torch::randn({batch, M, K}, this->getTorchConf());
        auto tb_kn = torch::randn({batch, K, N}, this->getTorchConf());  // ref weight
        auto tb_nk = tb_kn.transpose(-1, -2).contiguous();               // stored [N,K]
        auto tbias = torch::randn({B, M, N}, this->getTorchConf());
        auto mm = torch::matmul(ta, tb_kn);
        auto bias_rep = tbias.repeat_interleave(heads, 0);
        auto logits = mm * scale + bias_rep;
        auto ref = torch::softmax(logits.to(torch::kFloat32), -1).to(this->getTorchConf());
        this->fillTensorFromTorch(inputa, ta);
        this->fillTensorFromTorch(inputb, tb_nk);
        this->fillTensorFromTorch(bias, tbias);
        this->fillTensorFromTorch(output, ref);
        inputa_ = inputa; inputb_ = inputb; bias_ = bias; output_ = output;
    }
    std::shared_ptr<Tensor<T>> inputa_, inputb_, bias_, output_;
};
} // namespace

TEST(MatMulTest, MatMulSoftmaxFusionTransB) {
    // attn_softmax only exists in the buffer (SSBO) shader set; force it.
    vkop::tests::ScopedBufferBackend buffer;
    // transB=1, the layout the attention QK^T actually uses at runtime.
    const std::vector<std::tuple<int, int, int, int, int, float>> cases = {
        {2, 4, 1, 16, 64, 0.0884f},
        {1, 8, 1, 128, 256, 0.0884f},  // real head_dim=128, decode kv slice
        // K at the staging bound, with the transposed column walk.
        {1, 4, 1, 1024, 64, 0.0884f},
    };
    for (const auto &c : cases) {
        auto [B, heads, M, K, N, scale] = c;
        MatMulSoftmaxTransBTest<uint16_t> t(B, heads, M, K, N, scale);
        std::unordered_map<std::string, std::string> attr = {
            {"transB", "1"},
            {"epi_scale", std::to_string(scale)},
            {"epi_bias", "1"},
            {"attn_softmax", "1"},
        };
        EXPECT_TRUE(t.run_test({t.inputa_, t.inputb_, t.bias_}, {t.output_},
            [&attr](std::unique_ptr<vkop::ops::Operator> &op) {
                op->setAttribute(attr);
            })) << "transB B=" << B << " heads=" << heads << " M=" << M
                << " K=" << K << " N=" << N;
    }
}

namespace {
// int8 weight-only MatMul (buffer backend, where the int8 kernel lives). B is
// the quantized weight and its per-output-column fp32 scale (amax/127 reduced
// over K) is the LAST input — [A, B_int8, scale], the convention the optimizer
// appends. transB picks the layout ([K, N] when 0, [N, K] when 1) while the
// scale always holds N entries.
//
// A batched call needs a batched B: the kernel offsets B by batch index *
// K * N, so a rank-2 B under a rank-3 A would read past the matrix. That is
// how the converter delivers it too (the broadcast Expand is materialized),
// which is why batched_b repeats one quantized matrix — the per-column scale
// is then the same for every slice by construction.
//
// The reference is computed from the DEQUANTIZED weight, so this pins the byte
// unpack and the fold-the-scale-out-of-the-K-loop, not quantization noise.
template <typename T>
class MatMulInt8Test : public TestCase<T> {
public:
    std::unordered_map<std::string, std::string> attr;
    std::shared_ptr<Tensor<T>> inputa;
    std::shared_ptr<Tensor<int8_t>> weight;
    std::shared_ptr<Tensor<float>> scale_data;
    std::shared_ptr<Tensor<T>> output;

    // swiglu: B is the converter's int8 gate/up fold, [K, 2*N_up] with the
    // columns interleaved four at a time and one scale per column; the
    // output is silu(g) * u, [.., N_up] (ops/Matmul.hpp swiglu_int8).
    MatMulInt8Test(int batch, int m, int k, int n, bool transB, bool batched_b,
                   bool swiglu = false)
        : TestCase<T>("MatMul"), batch_(batch), m_(m), k_(k), n_(n),
          transB_(transB), batched_b_(batched_b), swiglu_(swiglu) {
        attr = {{"transB", transB_ ? "1" : "0"}};
        if (swiglu_) attr["swiglu"] = "1";
        initTestData();
    }

    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int idx,
                       const std::shared_ptr<vkop::core::ITensor> &output,
                       const std::shared_ptr<vkop::core::ITensor> &expect)
        override {
        auto out = vkop::core::as_tensor<T>(output);
        auto exp = vkop::core::as_tensor<T>(expect);
        for (int i = 0; i < out->num_elements(); i++) {
            float ov = to_float((*out)[i]);
            float ev = to_float((*exp)[i]);
            if (std::isnan(ov)) {
                LOG_ERROR("int8 MatMul NaN at %d, expected %f", i, ev);
                return false;
            }
            // Weight-only int8 leaves A exact, so the old floor of 0.05 was
            // enough. The coopmat kernel quantizes A per output row as well
            // (W8A8), and the error that adds is bounded by the activation
            // step, not by the magnitude of any single output: it is at most
            // (amax_row/254) * sum_k |b_k|, which tol_bound_ holds per
            // element. That bound collapses to ~0 on a device without the
            // SINT8 cooperative matrix, where the weight-only kernel runs and
            // this check is exactly as tight as it was. Measured error on a
            // device that does have it is ~0.5% of |E|max -- an order of
            // magnitude inside the bound -- so a real bug (a transposed or
            // misstrided B read is ~100% wrong) still fails loudly.
            float threshold =
                std::max(0.05F, std::max(std::abs(ev) * 0.05F, tol_bound_[i]));
            if (std::abs(ov - ev) > threshold) {
                LOG_ERROR("int8 MatMul Fail (%d): %f vs %f (thr %f)", i, ov, ev,
                          threshold);
                // LOG_ERROR is compiled out under NDEBUG (the test build), so
                // mirror it to stderr; a bare EXPECT_TRUE failure with no
                // numbers is undebuggable.
                fprintf(stderr, "[int8] MatMul Fail (%d): %f vs %f (thr %f)\n",
                        i, ov, ev, threshold);
                return false;
            }
        }
        return true;
    }

  private:
    int batch_, m_, k_, n_;
    bool transB_, batched_b_;
    bool swiglu_ = false;
    // Per-output-element bound on the error A's int8 quantization introduces,
    // flattened in the same order as the output.
    std::vector<float> tol_bound_;

    static float to_float(T v) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return vkop::core::ITensor::fp16_to_fp32(v);
        } else {
            return v;
        }
    }

    static torch::Tensor store(const torch::Tensor &t) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return t.to(torch::kFloat16);
        } else {
            return t;
        }
    }

    void initTestData() {
        auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
        torch::manual_seed(42);

        std::vector<int64_t> a_shape = shape({batch_, m_, k_});
        auto a = store(torch::randn(a_shape, f32));

        auto w_src = torch::randn(
            transB_ ? std::vector<int64_t>{n_, k_}
                    : std::vector<int64_t>{k_, n_},
            f32);
        const int reduce_axis = transB_ ? 1 : 0;
        auto amax = std::get<0>(w_src.abs().max(reduce_axis, true));
        auto scale = amax / 127.0;
        scale = torch::where(scale == 0, torch::ones_like(scale), scale);
        auto q = torch::round(w_src / scale).to(torch::kInt8);
        auto deq = q.to(torch::kFloat32) * scale.to(torch::kFloat32);
        auto b = transB_ ? deq.t() : deq; // [K, N]

        torch::Tensor y;
        torch::Tensor bound;
        // A is quantized to int8 per output ROW at runtime (the weight path
        // only quantized B), so each A element carries up to amax_row/254 of
        // error. Worst case every tap aligns with |b|: bound = (amax/254) *
        // sum_k|b|. On a device without the SINT8 cooperative matrix the
        // weight-only kernel runs, A stays exact, and this collapses to ~0.
        {
            auto a32 = a.to(torch::kFloat32);
            auto row_amax = std::get<0>(a32.abs().max(-1, true)); // [.., m, 1]
            if (swiglu_) {
                // The two halves of every column octet, then silu(g) * u; the
                // bound propagates each half's through |d silu| <= 1.1.
                const int64_t n_up = n_ / 2;
                auto p = b.reshape({k_, n_up / 4, 2, 4});
                auto g = p.select(2, 0).reshape({k_, n_up});
                auto u = p.select(2, 1).reshape({k_, n_up});
                auto gg = torch::matmul(a32, g);
                auto uu = torch::matmul(a32, u);
                auto sg = gg * torch::sigmoid(gg);
                y = sg * uu;
                auto bg = (row_amax / 254.0) * g.abs().sum(-2, true);
                auto bu = (row_amax / 254.0) * u.abs().sum(-2, true);
                bound = 1.1 * uu.abs() * bg + sg.abs() * bu;
            } else {
                y = torch::matmul(a32, b);
                bound = (row_amax / 254.0) * b.abs().sum(-2, true);
            }
            auto flat = bound.contiguous().flatten();
            auto acc = flat.accessor<float, 1>();
            tol_bound_.reserve(flat.numel());
            for (int64_t i = 0; i < flat.numel(); i++) {
                tol_bound_.push_back(acc[i]);
            }
        }

        inputa = std::make_shared<Tensor<T>>(to_ints(a_shape));
        this->fillTensorFromTorch(inputa, a);

        auto cpu_q = q.cpu().contiguous().flatten();
        auto *qptr = cpu_q.data_ptr<int8_t>();
        std::vector<int8_t> bytes(qptr, qptr + cpu_q.numel());
        if (batched_b_) {
            const size_t one = bytes.size();
            bytes.resize(one * static_cast<size_t>(batch_));
            for (int i = 1; i < batch_; i++) {
                std::copy_n(bytes.begin(), one, bytes.begin() + i * one);
            }
        }
        std::vector<int> w_ints =
            to_ints(shape(batched_b_ ? std::vector<int64_t>{batch_, transB_ ? n_ : k_,
                                                             transB_ ? k_ : n_}
                                     : std::vector<int64_t>{transB_ ? n_ : k_,
                                                            transB_ ? k_ : n_}));
        weight = std::make_shared<Tensor<int8_t>>(w_ints);
        weight->fillToCPU(bytes);

        scale_data = std::make_shared<Tensor<float>>(std::vector<int>{n_});
        auto cpu_scale = scale.cpu().contiguous().flatten();
        auto sacc = cpu_scale.accessor<float, 1>();
        std::vector<float> svec;
        svec.reserve(cpu_scale.numel());
        for (int64_t i = 0; i < cpu_scale.numel(); i++) svec.push_back(sacc[i]);
        scale_data->fillToCPU(svec);

        output = std::make_shared<Tensor<T>>(to_ints(y.sizes().vec()));
        this->fillTensorFromTorch(output, store(y));

        LOG_INFO("int8 MatMul batch %d, M %d, N %d, K %d, transB %d, "
                 "batched B %d, fp16 %d",
                 batch_, m_, n_, k_, transB_ ? 1 : 0, batched_b_ ? 1 : 0,
                 std::is_same_v<T, uint16_t> ? 1 : 0);
    }

    // Drop a leading batch of 1 so the un-batched cases stay plain 2-D.
    static std::vector<int64_t> shape(const std::vector<int64_t> &s) {
        if (s.size() == 3 && s[0] == 1) {
            return {s[1], s[2]};
        }
        return s;
    }

    static std::vector<int> to_ints(const std::vector<int64_t> &s) {
        return std::vector<int>(s.begin(), s.end());
    }
};

template <typename T>
void run_matmul_int8(
    const std::vector<std::tuple<int, int, int, int, bool, bool>> &cases) {
    for (const auto &tc : cases) {
        auto [batch, m, k, n, transB, batched_b] = tc;
        MatMulInt8Test<T> t(batch, m, k, n, transB, batched_b);
        EXPECT_TRUE(t.run_test({t.inputa, t.weight, t.scale_data}, {t.output},
            [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                op->setAttribute(t.attr);
            }));
    }
}

// fp8 weight-only MatMul (buffer backend): the same multi-input convention as
// int8 — [A, B_fp8, scale], one fp32 scale per output column — but each byte
// holds sign | exponent | mantissa instead of a two's-complement value, because
// MoltenVK has no shader-float8 extension and the kernel unpacks it with bit
// math (f8_val in shaders/buffer/matmul.comp). The scale is amax/max_finite
// (448 for E4M3, 57344 for E5M2), so a column's largest weight lands on the
// layout's largest finite code.
//
// The bytes come from libtorch's own Float8 cast, which knows nothing about that
// bit math or about the converter's encoder. Three independent implementations
// of one grid agreeing is the point: if the kernel decoded a different grid than
// the one the writer emits, the product here would be wrong.
//
// Every byte path int8 has, fp8 rides — which is the whole design — so the case
// list below mirrors the int8 one shape for shape.
template <typename T>
class MatMulFp8Test : public TestCase<T> {
  public:
    std::unordered_map<std::string, std::string> attr;
    std::shared_ptr<Tensor<T>> inputa;
    std::shared_ptr<Tensor<int8_t>> weight;
    std::shared_ptr<Tensor<float>> scale_data;
    std::shared_ptr<Tensor<T>> output;

    // Payload coverage, filled in by initTestData.
    int subnormal_codes_ = 0;
    int zero_codes_ = 0;

    MatMulFp8Test(int batch, int m, int k, int n, bool e5m2, bool transB,
                  bool batched_b, bool wide = false)
        : TestCase<T>("MatMul"), batch_(batch), m_(m), k_(k), n_(n),
          e5m2_(e5m2), transB_(transB), batched_b_(batched_b), wide_(wide) {
        attr = {{"transB", transB_ ? "1" : "0"}};
        initTestData();
    }

    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int idx,
                       const std::shared_ptr<vkop::core::ITensor> &output,
                       const std::shared_ptr<vkop::core::ITensor> &expect)
        override {
        auto out = vkop::core::as_tensor<T>(output);
        auto exp = vkop::core::as_tensor<T>(expect);
        for (int i = 0; i < out->num_elements(); i++) {
            float ov = to_float((*out)[i]);
            float ev = to_float((*exp)[i]);
            if (std::isnan(ov)) {
                LOG_ERROR("fp8 MatMul NaN at %d, expected %f", i, ev);
                return false;
            }
            float threshold = std::max(0.05F, std::abs(ev) * 0.05F);
            if (std::abs(ov - ev) > threshold) {
                LOG_ERROR("fp8 MatMul Fail (%d): %f vs %f (thr %f)", i, ov, ev,
                          threshold);
                return false;
            }
        }
        return true;
    }

  private:
    int batch_, m_, k_, n_;
    bool e5m2_, transB_, batched_b_, wide_;

    static float to_float(T v) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return vkop::core::ITensor::fp16_to_fp32(v);
        } else {
            return v;
        }
    }

    static torch::Tensor store(const torch::Tensor &t) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return t.to(torch::kFloat16);
        } else {
            return t;
        }
    }

    void initTestData() {
        auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
        torch::manual_seed(42);

        const auto fp8 = e5m2_ ? c10::ScalarType::Float8_e5m2
                               : c10::ScalarType::Float8_e4m3fn;
        const float max_finite = e5m2_ ? 57344.0F : 448.0F;

        std::vector<int64_t> a_shape = shape({batch_, m_, k_});
        auto a = store(torch::randn(a_shape, f32));

        auto w_src = torch::randn(
            transB_ ? std::vector<int64_t>{n_, k_}
                    : std::vector<int64_t>{k_, n_},
            f32);
        if (wide_) {
            // A spread wide enough, in one column, for the column's absolute
            // scale to push a real share of its weights under the layout's
            // smallest normal (f8_val's subnormal arm) and under half its step
            // (the zero byte). Neither is reachable on randn weights. E5M2 needs
            // more decades than E4M3 because its range is 57344-wide but its
            // smallest normal is 2^-14, so its subnormal band starts a further
            // 10^4 below the top.
            const double spread = e5m2_ ? 14.0 : 8.0;
            w_src = w_src * torch::pow(10.0,
                                       torch::rand(w_src.sizes().vec(), f32) *
                                           -spread);
        }
        // N entries either way; transB only says which physical axis of the
        // stored matrix N runs along.
        auto amax = std::get<0>(w_src.abs().max(transB_ ? 1 : 0, false));
        auto scale =
            torch::where(amax == 0, torch::ones_like(amax), amax / max_finite);
        auto bcast = scale.reshape(transB_ ? std::vector<int64_t>{n_, 1}
                                           : std::vector<int64_t>{1, n_});
        // The clamp is the converter's: past the largest finite code the only
        // encodings left are Inf/NaN, which no kernel decodes.
        auto q8 = (w_src / bcast).clamp(-max_finite, max_finite).to(fp8);
        auto deq = q8.to(torch::kFloat32) * bcast;
        auto b = transB_ ? deq.t() : deq; // [K, N]
        auto y = torch::matmul(a.to(torch::kFloat32), b);

        // How much of the payload sits in the layout's subnormal band (a nonzero
        // magnitude below its smallest normal) or below it (a zero byte). Counted
        // on the normalized values rather than the bytes, and recorded, so the
        // wide cases can prove they reach those two arms of f8_val instead of
        // assuming a particular magnitude distribution did.
        {
            const float min_normal = e5m2_ ? 1.0F / 16384.0F : 1.0F / 64.0F;
            auto norm = (deq / bcast).abs();
            subnormal_codes_ = static_cast<int>(
                norm.lt(min_normal).logical_and(norm.gt(0)).sum().item<int64_t>());
            zero_codes_ = static_cast<int>(norm.eq(0).sum().item<int64_t>());
        }

        inputa = std::make_shared<Tensor<T>>(to_ints(a_shape));
        this->fillTensorFromTorch(inputa, a);

        // The fp8 byte pattern is the payload; reinterpreting it as int8 is how
        // a host with no fp8 container moves it.
        auto cpu_bytes =
            q8.view(c10::ScalarType::Char).cpu().contiguous().flatten();
        auto *bptr = cpu_bytes.data_ptr<int8_t>();
        std::vector<int8_t> bytes(bptr, bptr + cpu_bytes.numel());
        if (batched_b_) {
            const size_t one = bytes.size();
            bytes.resize(one * static_cast<size_t>(batch_));
            for (int i = 1; i < batch_; i++) {
                std::copy_n(bytes.begin(), one, bytes.begin() + i * one);
            }
        }
        std::vector<int> w_ints = to_ints(shape(
            batched_b_
                ? std::vector<int64_t>{batch_, transB_ ? n_ : k_,
                                       transB_ ? k_ : n_}
                : std::vector<int64_t>{transB_ ? n_ : k_, transB_ ? k_ : n_}));
        weight = std::make_shared<Tensor<int8_t>>(w_ints);
        // int8_t is the container, not the element type: the kernel has to be
        // told which of the two byte grids to decode against.
        weight->set_elem_kind(
            e5m2_ ? vkop::core::ElemKind::kFloat8E5M2
                  : vkop::core::ElemKind::kFloat8E4M3FN);
        weight->fillToCPU(bytes);

        scale_data = std::make_shared<Tensor<float>>(std::vector<int>{n_});
        auto cpu_scale = scale.cpu().contiguous().flatten();
        auto sacc = cpu_scale.accessor<float, 1>();
        std::vector<float> svec;
        svec.reserve(static_cast<size_t>(cpu_scale.numel()));
        for (int64_t i = 0; i < cpu_scale.numel(); i++)
            svec.push_back(sacc[i]);
        scale_data->fillToCPU(svec);

        output = std::make_shared<Tensor<T>>(to_ints(y.sizes().vec()));
        this->fillTensorFromTorch(output, store(y));

        LOG_INFO("fp8 (%s) MatMul batch %d, M %d, N %d, K %d, transB %d, "
                 "batched B %d, wide %d, fp16 %d, %d subnormal / %d zero bytes",
                 e5m2_ ? "e5m2" : "e4m3", batch_, m_, n_, k_, transB_ ? 1 : 0,
                 batched_b_ ? 1 : 0, wide_ ? 1 : 0,
                 std::is_same_v<T, uint16_t> ? 1 : 0, subnormal_codes_,
                 zero_codes_);
    }

    static std::vector<int64_t> shape(const std::vector<int64_t> &s) {
        if (s.size() == 3 && s[0] == 1) {
            return {s[1], s[2]};
        }
        return s;
    }

    static std::vector<int> to_ints(const std::vector<int64_t> &s) {
        return std::vector<int>(s.begin(), s.end());
    }
};

template <typename T>
void run_matmul_fp8(
    const std::vector<std::tuple<int, int, int, int, bool, bool, bool>> &cases) {
    for (const auto &tc : cases) {
        auto [batch, m, k, n, transB, batched_b, wide] = tc;
        for (const bool e5m2 : {false, true}) {
            MatMulFp8Test<T> t(batch, m, k, n, e5m2, transB, batched_b, wide);
            if (wide) {
                // A wide case that quantized to nothing but normals would test
                // the same arm as an ordinary one and leave the claim in its
                // comment unbacked.
                EXPECT_GT(t.subnormal_codes_, 0);
                EXPECT_GT(t.zero_codes_, 0);
            }
            EXPECT_TRUE(t.run_test({t.inputa, t.weight, t.scale_data},
                                   {t.output},
                                   [&t](
                                       std::unique_ptr<vkop::ops::Operator> &op) {
                                       op->setAttribute(t.attr);
                                   }));
        }
    }
}

// The NF4 codebook the shader carries: 16 quantiles of a unit normal, extreme
// codes exactly -1 and +1. Duplicated here on purpose — if the test used the
// shader's table the comparison would be vacuous.
static const float kNf4Codebook[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f,
    0.33791524171829224f, 0.44070982933044434f, 0.5626170039176941f,
    0.7229568362236023f, 1.0f};

// 4-bit weight-only MatMul (buffer backend). B is a nibble-packed weight: two
// values per byte, the even element in the LOW nibble, so element i of the
// row-major matrix lives in byte i/2 at nibble i%2. The LAST input is the fp32
// dequant scale table laid out [K/group, N] — one absmax per (K group, output
// column) — which is the multi-input convention the optimizer appends:
//   int4 : [A, B_int4, scale]   nibble = signed value, scale = amax/7
//   nf4  : [A, B_nf4,  scale]   nibble = codebook index, scale = amax
// A group's taps are summed before its scale is applied, so the reference
// dequantizes the same way instead of comparing against the original weight.
template <typename T>
class MatMulW4Test : public TestCase<T> {
  public:
    std::unordered_map<std::string, std::string> attr;
    std::shared_ptr<Tensor<T>> inputa;
    std::shared_ptr<Tensor<int8_t>> weight;
    std::shared_ptr<Tensor<float>> scale_data;
    std::shared_ptr<Tensor<T>> output;

    MatMulW4Test(int batch, int m, int k, int n, int group, bool nf4,
                 bool batched_b = false, bool transB = false,
                 bool uint4 = false, bool swiglu = false)
        : TestCase<T>("MatMul"), batch_(batch), m_(m), k_(k), n_(n),
          group_(group), nf4_(nf4), batched_b_(batched_b), transB_(transB),
          uint4_(uint4), swiglu_(swiglu) {
        attr = {{"transB", transB_ ? "1" : "0"}};
        if (swiglu_) attr["swiglu"] = "1";
        initTestData();
    }

    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int idx,
                       const std::shared_ptr<vkop::core::ITensor> &output,
                       const std::shared_ptr<vkop::core::ITensor> &expect)
        override {
        auto out = vkop::core::as_tensor<T>(output);
        auto exp = vkop::core::as_tensor<T>(expect);
        for (int i = 0; i < out->num_elements(); i++) {
            float ov = to_float((*out)[i]);
            float ev = to_float((*exp)[i]);
            if (std::isnan(ov)) {
                LOG_ERROR("4bit MatMul NaN at %d, expected %f", i, ev);
                return false;
            }
            // Mixed abs+rel. A folded (swiglu) node needs a wider band than a
            // plain product because silu multiplies a near-zero gate by its
            // slope, which magnifies whatever relative error the gate carries.
            // The 4-bit kernels are exact in fp32 (tile_load_b_w4 stages the
            // dequantized value as fp32 and matmul16_w4_ksplit_wide applies
            // the group scale after accumulating), so nothing here hides a
            // decode or layout defect: those are orders of magnitude larger
            // (the nf4 WIDE defect was 460 against -25 on one shape), while
            // the fp16 STAGING the tile used to do measured at most 12-56% on
            // a handful of elements and was fixed rather than absorbed.
            const float rel = swiglu_ ? 0.10F : 0.05F;
            const float abs_floor = swiglu_ ? 0.10F : 0.05F;
            float threshold = std::max(abs_floor, std::abs(ev) * rel);
            if (std::abs(ov - ev) > threshold) {
                LOG_ERROR("4bit MatMul Fail (%d): %f vs %f (thr %f)", i, ov, ev,
                          threshold);
                return false;
            }
        }
        return true;
    }

  private:
    int batch_, m_, k_, n_, group_;
    bool nf4_, batched_b_, transB_, uint4_, swiglu_ = false;

    static float to_float(T v) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return vkop::core::ITensor::fp16_to_fp32(v);
        } else {
            return v;
        }
    }

    static torch::Tensor store(const torch::Tensor &t) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return t.to(torch::kFloat16);
        } else {
            return t;
        }
    }

    void initTestData() {
        auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
        torch::manual_seed(42);

        const int n_groups = k_ / group_;
        std::vector<int64_t> a_shape = shape({batch_, m_, k_});
        auto a = store(torch::randn(a_shape, f32));

        // Quantize on the [K, N] view: the kernel's unpack is defined for that
        // layout only (a transB case below exists to be refused).
        auto w_src = torch::randn({k_, n_}, f32);
        auto w3 = w_src.reshape({n_groups, group_, n_});
        auto amax = std::get<0>(w3.abs().max(1, true)); // [n_groups, 1, N]
        torch::Tensor codes, deq3;
        torch::Tensor scale = amax;
        if (nf4_) {
            // Nearest codebook entry to the group-normalized value; the scale
            // the kernel multiplies by is the group absmax itself.
            auto cb = torch::from_blob(const_cast<float *>(kNf4Codebook), {16},
                                       f32)
                          .clone();
            auto norm = w3 / amax;
            codes = (norm.unsqueeze(-1) - cb.reshape({1, 1, 1, 16}))
                        .abs()
                        .argmin(-1);
            deq3 = cb.index_select(0, codes.reshape({-1}))
                       .reshape({n_groups, group_, n_}) *
                   amax;
        } else if (uint4_) {
            // Unsigned nibble: 16 levels from 0 to 15 below the group absmax,
            // with a zero point of 0. The shader reads the nibble without a
            // sign extension and multiplies by the scale, so a faithful
            // reference quantizes against amax / 15 and reconstructs codes *
            // scale, never a signed grid.
            scale = amax / 15.0;
            codes = (w3 / scale).round().clamp(0, 15).to(torch::kInt64);
            deq3 = codes.to(torch::kFloat32) * scale;
        } else {
            scale = amax / 7.0; // symmetric int4 reaches +7; -8 stays unused
            codes = (w3 / scale).round().clamp(-8, 7).to(torch::kInt64);
            deq3 = codes.to(torch::kFloat32) * scale;
        }
        auto deq = deq3.reshape({k_, n_});
        // SwiGLU gate/up fold: `n_` is the INTERLEAVED width 2*N_up, so the
        // reference is silu(g) * u where g/u are the two halves of every
        // octet, and the output is [.., n_/2]. That is the shape the kernel's
        // swiglu store writes (ks_store_wide, uPC.wide == 2).
        torch::Tensor y;
        if (swiglu_) {
            auto n_up = n_ / 2;
            auto p = deq.reshape({k_, n_up / 4, 2, 4});
            auto g = p.select(2, 0).reshape({k_, n_up});
            auto u = p.select(2, 1).reshape({k_, n_up});
            auto af = a.to(torch::kFloat32);
            auto gg = torch::matmul(af, g);
            auto uu = torch::matmul(af, u);
            y = gg * torch::sigmoid(gg) * uu;
        } else {
            y = torch::matmul(a.to(torch::kFloat32), deq);
        }

        inputa = std::make_shared<Tensor<T>>(to_ints(a_shape));
        this->fillTensorFromTorch(inputa, a);

        // Pack the CODES nibble-wise: element i in byte i/2, low nibble for
        // even i. A batched weight repeats the same matrix, so its bytes repeat.
        auto flat_codes = codes.reshape({-1}).cpu();
        auto cacc = flat_codes.accessor<int64_t, 1>();
        const int64_t values = flat_codes.numel();
        std::vector<int8_t> bytes(static_cast<size_t>((values + 1) / 2), 0);
        for (int64_t i = 0; i < values; i += 2) {
            const uint32_t lo = static_cast<uint32_t>(cacc[i]) & 0xFu;
            const uint32_t hi = i + 1 < values
                                    ? (static_cast<uint32_t>(cacc[i + 1]) & 0xFu)
                                    : 0u;
            bytes[static_cast<size_t>(i / 2)] =
                static_cast<int8_t>(lo | (hi << 4));
        }
        std::vector<int8_t> wbytes = bytes;
        if (batched_b_) {
            for (int i = 1; i < batch_; i++)
                wbytes.insert(wbytes.end(), bytes.begin(), bytes.end());
        }
        std::vector<int> w_ints = to_ints(shape(
            batched_b_ ? std::vector<int64_t>{batch_, k_, n_}
                       : std::vector<int64_t>{k_, n_}));
        weight = std::make_shared<Tensor<int8_t>>(w_ints);
        weight->set_elem_kind(nf4_    ? vkop::core::ElemKind::kNF4
                              : uint4_ ? vkop::core::ElemKind::kUint4
                                       : vkop::core::ElemKind::kInt4);
        // Two values per byte: the payload is half the element count, while the
        // dims keep describing the logical matrix (what the kernel indexes).
        weight->set_payload_bytes(static_cast<int>(wbytes.size()));
        weight->fillToCPU(wbytes);

        // A broadcast batch shares one weight, so one [n_groups, N] table serves
        // every slice — it is NOT repeated per batch.
        scale_data = std::make_shared<Tensor<float>>(
            std::vector<int>{n_groups * n_});
        auto cpu_scale = scale.reshape({-1}).cpu().contiguous();
        auto sacc = cpu_scale.accessor<float, 1>();
        std::vector<float> svec;
        svec.reserve(static_cast<size_t>(cpu_scale.numel()));
        for (int64_t i = 0; i < cpu_scale.numel(); i++)
            svec.push_back(sacc[i]);
        scale_data->fillToCPU(svec);

        output = std::make_shared<Tensor<T>>(to_ints(y.sizes().vec()));
        this->fillTensorFromTorch(output, store(y));

        LOG_INFO("4bit MatMul %s batch %d, M %d, N %d, K %d, group %d, "
                 "batched B %d, transB %d, fp16 %d",
                 nf4_ ? "nf4" : uint4_ ? "uint4" : "int4", batch_, m_, n_, k_,
                 group_, batched_b_ ? 1 : 0, transB_ ? 1 : 0,
                 std::is_same_v<T, uint16_t> ? 1 : 0);
    }

    static std::vector<int64_t> shape(const std::vector<int64_t> &s) {
        if (s.size() == 3 && s[0] == 1) {
            return {s[1], s[2]};
        }
        return s;
    }

    static std::vector<int> to_ints(const std::vector<int64_t> &s) {
        return std::vector<int>(s.begin(), s.end());
    }
};

// Cases are picked for the edges, not for coverage of sizes: a group count
// below / equal to / above the 16 K slices the split-K GEMV hands out, a last
// 16-quad block that is partial, a single group (the table degenerates to one
// scale per column), more than one A row, and a materialized broadcast batch.
template <typename T>
void run_matmul_w4(
    const std::vector<std::tuple<int, int, int, int, int, bool>> &cases) {
    for (const auto &tc : cases) {
        auto [batch, m, k, n, group, batched_b] = tc;
        // uint4 is the third nibble meaning and shares every gate with int4 --
        // same packing, same group-scale table, only the decode branch differs,
        // so it rides the identical geometry sweep.
        for (const int variant : {0, 1, 2}) {
            const bool nf4 = variant == 1;
            const bool uint4 = variant == 2;
            MatMulW4Test<T> t(batch, m, k, n, group, nf4, batched_b, false,
                              uint4);
            EXPECT_TRUE(t.run_test(
                {t.inputa, t.weight, t.scale_data}, {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(t.attr);
                }));
        }
    }
}

// NVFP4's nibble, decoded the way the buffer kernel does it: the magnitude
// field's exponent and mantissa slid into an fp32's, with only exponent 0 on the
// subnormal term. Restated from the shader's expression rather than read from a
// grid table, so this checks the kernel's arithmetic instead of agreeing with it
// twice.
static float e2m1_bits(uint32_t c) {
    const uint32_t m = c & 7u;
    float v;
    if (m > 1u) {
        const uint32_t bits = (((m + 252u) >> 1u) << 23u) | ((m & 1u) << 22u);
        std::memcpy(&v, &bits, sizeof(v));
    } else {
        v = static_cast<float>(m) * 0.5F;
    }
    return (c & 8u) != 0u ? -v : v;
}

// The same nibble's encoding, from libm's round-to-nearest-even instead of
// numpy's: exponent from repeated halving, one mantissa bit rounded out of the
// [1,2) significand, a carry bumping the exponent and clearing it. Below 1.0 the
// grid is the subnormal step 0.5, and a carry there lands on the smallest normal
// on its own (2 * 0.5 IS 1.0), so no extra case.
static uint32_t e2m1_encode(float v) {
    const uint32_t sign = std::signbit(v) ? 8u : 0u;
    const float a = std::fabs(v);
    if (a < 1.0F) return sign | static_cast<uint32_t>(std::nearbyint(a * 2.0F));
    int e = 0;
    float q = a;
    while (q >= 2.0F) {
        q *= 0.5F;
        ++e;
    }
    float mb = std::nearbyint((q - 1.0F) * 2.0F);
    if (mb > 1.5F) {
        mb = 0.0F;
        ++e;
    }
    return sign | (static_cast<uint32_t>(e + 1) << 1) |
           static_cast<uint32_t>(mb);
}

// 4-bit weight-only MatMul with NVFP4's two scale levels (buffer backend). B is
// an E2M1 nibble payload like int4's, but the dequant table is one fp8 E4M3 byte
// per (16-value block of K, output column) and the tensor has one fp32 factor on
// top, so the graph carries FOUR inputs:
//   nvfp4 : [A, B_4bit, block_scale(n_blocks * N, fp8), global_scale(1, fp32)]
// The factor is the absmax of the whole weight over 448 * 6, which puts the
// largest block's scale exactly on e4m3's top byte — the reason one byte can
// cover a block at all. A block's taps are summed before its scale, so the
// reference dequantizes the same way.
template <typename T>
class MatMulNvfp4Test : public TestCase<T> {
  public:
    std::unordered_map<std::string, std::string> attr;
    std::shared_ptr<Tensor<T>> inputa;
    std::shared_ptr<Tensor<int8_t>> weight;
    std::shared_ptr<Tensor<int8_t>> block_scale;
    std::shared_ptr<Tensor<float>> global_scale;
    std::shared_ptr<Tensor<T>> output;
    // How many codes the block-scale rounding pushed past the grid's top, and how
    // many block scales landed in e4m3's subnormal band or on zero, so a case can
    // prove it exercised those arms rather than assuming a distribution did.
    int saturated_ = 0;
    int subnormal_scales_ = 0;
    int dead_blocks_ = 0;

    MatMulNvfp4Test(int batch, int m, int k, int n, bool batched_b = false,
                    bool wide = false)
        : TestCase<T>("MatMul"), batch_(batch), m_(m), k_(k), n_(n),
          batched_b_(batched_b), wide_(wide) {
        attr = {{"transB", "0"}};
        initTestData();
    }

    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int idx,
                       const std::shared_ptr<vkop::core::ITensor> &output,
                       const std::shared_ptr<vkop::core::ITensor> &expect)
        override {
        auto out = vkop::core::as_tensor<T>(output);
        auto exp = vkop::core::as_tensor<T>(expect);
        for (int i = 0; i < out->num_elements(); i++) {
            const float ov = to_float((*out)[i]);
            const float ev = to_float((*exp)[i]);
            if (std::isnan(ov)) {
                LOG_ERROR("nvfp4 MatMul NaN at %d, expected %f", i, ev);
                return false;
            }
            const float threshold = std::max(0.05F, std::abs(ev) * 0.05F);
            if (std::abs(ov - ev) > threshold) {
                LOG_ERROR("nvfp4 MatMul Fail (%d): %f vs %f (thr %f)", i, ov, ev,
                          threshold);
                return false;
            }
        }
        return true;
    }

  private:
    static constexpr int kBlock = 16;

    int batch_, m_, k_, n_;
    bool batched_b_, wide_;

    static float to_float(T v) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return vkop::core::ITensor::fp16_to_fp32(v);
        } else {
            return v;
        }
    }

    static torch::Tensor store(const torch::Tensor &t) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return t.to(torch::kFloat16);
        } else {
            return t;
        }
    }

    void initTestData() {
        auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
        torch::manual_seed(42);

        const int n_blocks = k_ / kBlock;
        std::vector<int64_t> a_shape = shape({batch_, m_, k_});
        auto a = store(torch::randn(a_shape, f32));

        auto w_src = torch::randn({k_, n_}, f32);
        if (wide_) {
            // A spread of decades ACROSS the K blocks of a column, so the
            // tensor-wide factor leaves some blocks with a scale below e4m3's
            // smallest normal and some with none at all. Neither arm is reachable
            // on randn weights, and the second one is the format's own way of
            // erasing a block, so it has to be exercised and counted rather than
            // assumed away.
            const int n_blocks_spread = k_ / kBlock;
            w_src = w_src.reshape({n_blocks_spread, kBlock, n_}) *
                    torch::pow(10.0, torch::rand({n_blocks_spread, 1, n_}, f32) *
                                            -7.0)
                        .reshape({n_blocks_spread, 1, n_});
            w_src = w_src.reshape({k_, n_});
        }
        auto w3 = w_src.reshape({n_blocks, kBlock, n_});
        const float amax_t = w_src.abs().max().item<float>();
        const float g = amax_t / (448.0F * 6.0F);
        auto amax_b = std::get<0>(w3.abs().max(1, true)); // [n_blocks, 1, N]
        // The block scale as the format stores it: e4m3 rounded, so torch's own
        // cast is the oracle for the converter's hand-written encoder.
        auto s_real = amax_b / (6.0F * g);
        auto s8 = s_real.to(c10::ScalarType::Float8_e4m3fn);
        auto s_eff = s8.to(torch::kFloat32) * g; // [n_blocks, 1, N]
        // A block scale that rounds to zero erases its block — the format's own
        // answer, which the wide cases below reach. Dividing by it would be a
        // nan, so encode against a stand-in: the dequantized product is zero
        // either way, and that is what both the kernel and this oracle give.
        auto divide_by = torch::where(s_eff == 0, torch::ones_like(s_eff), s_eff);
        {
            // What the two arms of the format's own scale grid did, counted here
            // so a wide case can assert it reached them: e4m3's smallest normal is
            // 2^-6, below it a scale is a multiple of 2^-9, and under half that
            // the byte is zero and the block it covers decodes to nothing.
            auto sv = s8.to(torch::kFloat32).reshape({-1}).cpu();
            auto av = amax_b.reshape({-1}).cpu();
            auto *sp = sv.data_ptr<float>();
            auto *ap = av.data_ptr<float>();
            for (int64_t i = 0; i < sv.numel(); i++) {
                const float mag = std::fabs(sp[i]);
                if (mag > 0.0F && mag < 1.0F / 64.0F)
                    subnormal_scales_++;
                if (mag == 0.0F && ap[i] > 0.0F)
                    dead_blocks_++;
            }
        }
        auto codes3 = torch::empty(
            {n_blocks, kBlock, n_},
            torch::TensorOptions().dtype(torch::kUInt8));
        auto *cd = codes3.data_ptr<uint8_t>();
        {
            // Count on the ratio, before the clip: a block whose byte rounded down
            // leaves its own absmax above the grid's top, and that is the saturation
            // the case is meant to have exercised. A value that merely equals 6.0 is
            // on the grid and encodes without clipping.
            auto norm = w3 / divide_by;
            auto cpu_norm = norm.cpu().contiguous();
            auto acc = cpu_norm.accessor<float, 3>();
            for (int b = 0; b < n_blocks; b++)
                for (int i = 0; i < kBlock; i++)
                    for (int j = 0; j < n_; j++) {
                        const float v = acc[b][i][j];
                        if (std::fabs(v) > 6.0F)
                            saturated_++;
                        cd[(b * kBlock + i) * n_ + j] =
                            static_cast<uint8_t>(e2m1_encode(
                                std::max(-6.0F, std::min(6.0F, v))));
                    }
        }
        auto deq3 = codes3.to(torch::kFloat32);
        {
            // Decode through the kernel's bit arithmetic, not the nibble itself.
            auto *p = deq3.data_ptr<float>();
            for (int64_t i = 0; i < deq3.numel(); i++)
                p[i] = e2m1_bits(cd[i]);
        }
        deq3 = deq3 * s_eff;
        auto deq = deq3.reshape({k_, n_});
        auto y = torch::matmul(a.to(torch::kFloat32), deq);

        inputa = std::make_shared<Tensor<T>>(to_ints(a_shape));
        this->fillTensorFromTorch(inputa, a);

        // Pack the CODES nibble-wise: element i in byte i/2, low nibble for even
        // i. A batched weight repeats the same matrix, so its bytes repeat.
        const int64_t values = k_ * static_cast<int64_t>(n_);
        std::vector<int8_t> bytes(static_cast<size_t>((values + 1) / 2), 0);
        for (int64_t i = 0; i < values; i += 2) {
            const uint32_t lo = cd[i] & 0xFu;
            const uint32_t hi =
                i + 1 < values ? (cd[i + 1] & 0xFu) : 0u;
            bytes[static_cast<size_t>(i / 2)] =
                static_cast<int8_t>(lo | (hi << 4));
        }
        std::vector<int8_t> wbytes = bytes;
        if (batched_b_) {
            for (int i = 1; i < batch_; i++)
                wbytes.insert(wbytes.end(), bytes.begin(), bytes.end());
        }
        std::vector<int> w_ints = to_ints(shape(
            batched_b_ ? std::vector<int64_t>{batch_, k_, n_}
                       : std::vector<int64_t>{k_, n_}));
        weight = std::make_shared<Tensor<int8_t>>(w_ints);
        // int8_t is the container, not the element type: the kernel has to be
        // told its nibble is an E2M1 code and not an int4 value or an NF4 index.
        weight->set_elem_kind(vkop::core::ElemKind::kFloat4E2M1);
        weight->set_payload_bytes(static_cast<int>(wbytes.size()));
        weight->fillToCPU(wbytes);

        // The block scale table travels as the bytes torch just wrote, one per
        // (block, column) row-major — the same view the kernel reads four of them
        // out of one word.
        auto cpu_s8 =
            s8.view(c10::ScalarType::Char).cpu().contiguous().flatten();
        auto *sptr = cpu_s8.data_ptr<int8_t>();
        std::vector<int8_t> sbytes(sptr, sptr + cpu_s8.numel());
        block_scale = std::make_shared<Tensor<int8_t>>(
            std::vector<int>{n_blocks * n_});
        block_scale->set_elem_kind(vkop::core::ElemKind::kFloat8E4M3FN);
        block_scale->fillToCPU(sbytes);

        global_scale = std::make_shared<Tensor<float>>(std::vector<int>{1});
        global_scale->fillToCPU(std::vector<float>{g});

        output = std::make_shared<Tensor<T>>(to_ints(y.sizes().vec()));
        this->fillTensorFromTorch(output, store(y));

        LOG_INFO("nvfp4 MatMul batch %d, M %d, N %d, K %d, blocks %d, batched "
                 "B %d, wide %d, fp16 %d, %d saturated, %d subnormal scales, "
                 "%d dead blocks",
                 batch_, m_, n_, k_, n_blocks, batched_b_ ? 1 : 0,
                 wide_ ? 1 : 0, std::is_same_v<T, uint16_t> ? 1 : 0, saturated_,
                 subnormal_scales_, dead_blocks_);
    }

    static std::vector<int64_t> shape(const std::vector<int64_t> &s) {
        if (s.size() == 3 && s[0] == 1) {
            return {s[1], s[2]};
        }
        return s;
    }

    static std::vector<int> to_ints(const std::vector<int64_t> &s) {
        return std::vector<int>(s.begin(), s.end());
    }
};

template <typename T>
void run_matmul_nvfp4(
    const std::vector<std::tuple<int, int, int, int, bool, bool>> &cases) {
    for (const auto &tc : cases) {
        auto [batch, m, k, n, batched_b, wide] = tc;
        MatMulNvfp4Test<T> t(batch, m, k, n, batched_b, wide);
        if (wide) {
            // A wide case that reached neither arm would test the same thing an
            // ordinary one does and leave its comment's claim unbacked.
            EXPECT_GT(t.subnormal_scales_, 0);
            EXPECT_GT(t.dead_blocks_, 0);
        }
        EXPECT_GT(t.saturated_, 0) << "no value saturated, so the grid's top "
                                      "arm was never read";
        EXPECT_TRUE(t.run_test(
            {t.inputa, t.weight, t.block_scale, t.global_scale}, {t.output},
            [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                op->setAttribute(t.attr);
            }));
    }
}
} // namespace

TEST(MatMulTest, MatMulInt4Nf4WeightOnlyBuffer) {
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<int, int, int, int, int, bool>> cases = {
        {1, 4, 32, 16, 8, false},    // 4 groups, plain quad path
        {1, 1, 256, 64, 64, false},  // decode: 4 groups over 16 slices
        {1, 1, 256, 64, 16, false},  // decode: exactly 16 groups
        {1, 1, 256, 64, 8, false},   // decode: 32 groups, 2 per slice
        {1, 1, 256, 2048, 64, false}, // WIDE (n >= wide_thr_fp16) for all three
                                      // nibble meanings; int4 only? see below
        {1, 1, 320, 104, 32, false}, // partial last 16-quad block
        {1, 3, 96, 24, 24, false},   // a few rows, 4 groups
        {2, 1, 128, 32, 128, true},  // one group: per-column scales, batched A
        {1, 16, 64, 16, 64, false},  // prefill-shaped M
        {2, 4, 64, 16, 32, true},    // materialized broadcast weight
        // fp16 batch*m > 8 takes the 64x64 tile (tile_load_b_w4):
        {1, 9, 64, 16, 16, false},   // first row past the split-K window
        {1, 70, 96, 136, 32, false}, // two row tiles, partial column tile
        {3, 5, 128, 72, 64, false},  // batch*m = 15, broadcast weight
        {2, 33, 64, 64, 16, true},   // materialized broadcast weight
    };
    LOG_INFO("4bit MatMul, FP32");
    run_matmul_w4<float>(cases);
    LOG_INFO("4bit MatMul, FP16");
    run_matmul_w4<uint16_t>(cases);
}

// The contracts the converter is supposed to guarantee, checked here so a graph
// that breaks one fails instead of computing a wrong answer: a packed row must
// start on a word (N % 8), a group must be walkable in A's half2 pairs (even),
// the table must be a whole number of N-rows whose count divides K, and only
// the [K, N] layout is unpacked.
TEST(MatMulTest, MatMulInt4ContractThrows) {
    vkop::tests::ScopedBufferBackend buffer;
    {
        MatMulW4Test<float> t(1, 4, 32, 12, 8, false); // N % 8 != 0
        EXPECT_THROW(t.run_test({t.inputa, t.weight, t.scale_data}, {t.output},
                                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                                    op->setAttribute(t.attr);
                                }),
                     std::runtime_error);
    }
    {
        MatMulW4Test<float> t(1, 4, 40, 16, 5, false); // odd group
        EXPECT_THROW(t.run_test({t.inputa, t.weight, t.scale_data}, {t.output},
                                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                                    op->setAttribute(t.attr);
                                }),
                     std::runtime_error);
    }
    {
        // transB: the same bytes read as [N, K] would need different
        // addressing, so the host refuses rather than unpacking a transpose.
        MatMulW4Test<float> t(1, 4, 32, 16, 8, false, false, true);
        EXPECT_THROW(t.run_test({t.inputa, t.weight, t.scale_data}, {t.output},
                                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                                    op->setAttribute(t.attr);
                                }),
                     std::runtime_error);
    }
    {
        // A scale row count that does not divide K: 24 entries over 16 columns
        // says 1.5 groups, which no grouping of K could have produced.
        MatMulW4Test<float> t(1, 4, 32, 16, 8, false);
        auto wrong = std::make_shared<Tensor<float>>(std::vector<int>{24});
        wrong->fillToCPU(std::vector<float>(24, 1.0F));
        EXPECT_THROW(t.run_test({t.inputa, t.weight, wrong}, {t.output},
                                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                                    op->setAttribute(t.attr);
                                }),
                     std::runtime_error);
    }
}

TEST(MatMulTest, MatMulNvfp4WeightOnlyBuffer) {
    vkop::tests::ScopedBufferBackend buffer;
    // The block is fixed at 16, so the edges are the same ones the split-K GEMV
    // and the quad kernel care about: K below / at / above the 16 slices a
    // workgroup hands out, a partial last 16-quad block, more than one A row, a
    // materialized broadcast batch, and a weight spread across decades so the
    // fp8 scale table reaches its own subnormal and zero arms.
    const std::vector<std::tuple<int, int, int, int, bool, bool>> cases = {
        {1, 4, 32, 16, false, false},    // 2 blocks, prefill-shaped M
        {1, 1, 128, 64, false, false},   // decode: 8 blocks over 16 slices
        {1, 1, 256, 64, false, false},   // decode: exactly 16 blocks
        {1, 1, 512, 64, false, false},   // decode: 32 blocks, 2 per slice
        {1, 1, 320, 104, false, false},  // partial last 16-quad block
        {1, 3, 96, 24, false, false},    // 6 blocks, N not a multiple of 16
        {2, 1, 128, 32, true, false},    // broadcast batch
        {1, 16, 64, 16, false, false},   // 4 blocks, large M
        {2, 4, 64, 16, true, false},     // materialized broadcast weight
        {1, 4, 64, 16, false, true},     // decades-wide: subnormal + dead scales
    };
    LOG_INFO("nvfp4 MatMul, FP32");
    run_matmul_nvfp4<float>(cases);
    LOG_INFO("nvfp4 MatMul, FP16");
    run_matmul_nvfp4<uint16_t>(cases);
}

// NVFP4's own contract, on top of the shared 4-bit gates: four inputs, an e4m3
// block table, a single fp32 factor, and a table whose row count says 16 values
// per block. A graph that breaks one of these is a different format, and reading
// it as this one would apply every scale to the wrong span of values.
TEST(MatMulTest, MatMulNvfp4ContractThrows) {
    vkop::tests::ScopedBufferBackend buffer;
    const int kBlock = 16;
    {
        // The global factor missing: a three-input graph is int4's convention.
        MatMulNvfp4Test<float> t(1, 4, 32, 16);
        EXPECT_THROW(t.run_test({t.inputa, t.weight, t.block_scale}, {t.output},
                                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                                    op->setAttribute(t.attr);
                                }),
                     std::runtime_error);
    }
    {
        // A block scale left as fp32 costs four bytes where the format promises
        // one, so the byte count the kernel walks would be wrong fourfold.
        MatMulNvfp4Test<float> t(1, 4, 32, 16);
        const int n_blocks = 32 / kBlock;
        auto fp32_scales = std::make_shared<Tensor<float>>(
            std::vector<int>{n_blocks * 16});
        fp32_scales->fillToCPU(
            std::vector<float>(static_cast<size_t>(n_blocks * 16), 1.0F));
        EXPECT_THROW(
            t.run_test(
                {t.inputa, t.weight, fp32_scales, t.global_scale}, {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(t.attr);
                }),
            std::runtime_error);
    }
    {
        // The factor is not a byte: it is the one fp32 that lets the table be
        // bytes at all, so an fp8 or half here is a mislabeled graph.
        MatMulNvfp4Test<float> t(1, 4, 32, 16);
        EXPECT_THROW(
            t.run_test(
                {t.inputa, t.weight, t.block_scale, t.block_scale}, {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(t.attr);
                }),
            std::runtime_error);
    }
    {
        // More than one fp32 where the format defines exactly one.
        MatMulNvfp4Test<float> t(1, 4, 32, 16);
        auto two_floats = std::make_shared<Tensor<float>>(std::vector<int>{2});
        two_floats->fillToCPU(std::vector<float>{1.0F, 1.0F});
        EXPECT_THROW(
            t.run_test(
                {t.inputa, t.weight, t.block_scale, two_floats}, {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(t.attr);
                }),
            std::runtime_error);
    }
    {
        // A table that says 32 values per block: the row count divides K and the
        // columns cleanly, so only the format's own block length can reject it.
        MatMulNvfp4Test<float> t(1, 4, 32, 16);
        auto half_table = std::make_shared<Tensor<int8_t>>(
            std::vector<int>{16});
        half_table->set_elem_kind(vkop::core::ElemKind::kFloat8E4M3FN);
        half_table->fillToCPU(std::vector<int8_t>(16, 0x3c));
        EXPECT_THROW(
            t.run_test(
                {t.inputa, t.weight, half_table, t.global_scale}, {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(t.attr);
                }),
            std::runtime_error);
    }
    {
        MatMulNvfp4Test<float> t(1, 4, 32, 12); // N % 8 != 0
        EXPECT_THROW(
            t.run_test(
                {t.inputa, t.weight, t.block_scale, t.global_scale}, {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(t.attr);
                }),
            std::runtime_error);
    }
    {
        // 48 bytes over 16 columns says 1.5 blocks of 16 for K = 24... which no
        // grouping produced, and 32 % 3 is not a block: the row count has to
        // divide K before the block length can even be asked about.
        MatMulNvfp4Test<float> t(1, 4, 32, 16);
        auto ragged = std::make_shared<Tensor<int8_t>>(std::vector<int>{48});
        ragged->set_elem_kind(vkop::core::ElemKind::kFloat8E4M3FN);
        ragged->fillToCPU(std::vector<int8_t>(48, 0x3c));
        EXPECT_THROW(
            t.run_test(
                {t.inputa, t.weight, ragged, t.global_scale}, {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(t.attr);
                }),
            std::runtime_error);
    }
}

TEST(MatMulTest, MatMulSplitKGemvBuffer) {
    // Decode-shaped calls (one A row, long K), where the kernel splits K across
    // the workgroup lanes the single row leaves idle. The cases are chosen to
    // cover the slicing edges rather than more sizes: K a multiple of 16 slices,
    // K that is not (the tail slices go empty), an N whose last 16-quad block is
    // partial, more than one output row, and a broadcast batch.
    //
    // The guard is what makes the name true: without VKOP_BUFFER_BACKEND the
    // fixture builds the *image* MatMul, so this "Buffer" test was exercising
    // the image path -- and with no linked-in SPIR-V to hide it, the
    // split-K GEMV shape resolves a different shader key than the one the
    // image op wants and the lookup fails.
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<std::vector<int>, std::vector<int>>> cases = {
        {{1, 1, 512}, {1, 512, 256}},
        {{1, 1, 258}, {1, 258, 260}},
        {{1, 8, 260}, {1, 260, 64}},
        {{2, 1, 300}, {2, 300, 128}},
    };
    for (const auto &test_case : cases) {
        auto [t1, t2] = test_case;
        MatMulTest<uint16_t> mmtest(t1, t2);
        EXPECT_TRUE(mmtest.run_test({mmtest.inputa, mmtest.inputb},
                                    {mmtest.output}));
    }
}

TEST(MatMulTest, MatMulInt8WeightOnlyBuffer) {
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<int, int, int, int, bool, bool>> cases = {
        {1, 4, 32, 16, false, false},  // even N, plain 2-D weight
        {1, 8, 20, 7, false, false},   // odd N: fp32 direct store, fp16
                                        // reduce->pack
        {1, 1, 64, 12, true, false},   // transB=1 GEMV over [N, K]
        {1, 2, 22, 12, true, false},   // even N, K % 4 != 0: the word-aligned
                                        // 4-taps-per-load nest does not apply
        {1, 5, 10, 14, false, false},  // even N, transB=0: a column's bytes are
                                       // N apart, so one tap per extract
        {2, 3, 24, 9, false, true},    // broadcast weight materialized, odd N
        {2, 4, 16, 6, true, true},     // transB=1 with a batched weight
        // Decode shapes: one A row over a long K, which the host routes to the
        // split-K GEMV (K sliced across the workgroup's idle lanes). K divisible
        // and not divisible by the slice length, a partial last 16-quad block,
        // and more than one row all have to stay exact.
        {1, 1, 512, 256, false, false},
        {1, 1, 258, 260, false, false},
        {1, 3, 258, 32, false, false},
        {2, 1, 300, 128, false, true},
        // Byte WIDE: from N >= 896 (host heuristic) a byte weight's split-K GEMV
        // moves to a module of its own whose lanes own SIXTEEN columns, so the
        // column-octet addressing, the four accumulator chains and the
        // shared-memory fold over K slices all need their own shapes. K % 16
        // != 0 keeps the kernel's two-per-trip tail live.
        {1, 1, 512, 896, false, false},
        {1, 1, 258, 896, false, false},
        // Compute-bound shapes: from m >= 12 with K % 16 == 0 and N % 4 == 0 the
        // host puts a byte weight in the shared-memory tile, which stages the
        // decoded value and applies the column scale in the epilogue. The 64-row
        // tile edge, several k-tiles, a partial last 64-column block (only the
        // quads at 128 and 132 are live) and the batched z extent all have to
        // hold. The per-column scales differ enough that a column paired with
        // another column's scale fails here.
        {1, 12, 16, 4, false, false},    // the m >= 12 gate exactly
        {1, 13, 32, 16, false, false},   // one A row past a 64-row tile
        {1, 70, 64, 136, false, false},  // K over several k-tiles, partial block
        {2, 16, 32, 24, false, true},    // batched, so the tile grid's z matters
        // Byte transB: the tile stages four consecutive K of ONE column per
        // 32-bit word, so the column's byte stream has to be K-aligned and the
        // epilogue still applies the per-output-column scale.
        {1, 12, 16, 8, true, false},     // the m >= 12 gate exactly
        {1, 70, 64, 136, true, false},   // several k-tiles, partial column block
        {2, 16, 32, 24, true, true},     // batched byte transB
    };
    LOG_INFO("int8 MatMul, FP32");
    run_matmul_int8<float>(cases);
    LOG_INFO("int8 MatMul, FP16");
    run_matmul_int8<uint16_t>(cases);
}

// A scale quantized along K instead of N is the failure the converter gate is
// meant to prevent, but a graph that got it wrong must not be computed with:
// the kernel indexes uScale by output column, so 32 entries for a 16-column
// output silently multiplies every column by some other column's step. The
// host has to refuse the call.
TEST(MatMulTest, MatMulInt8WrongAxisScaleThrows) {
    vkop::tests::ScopedBufferBackend buffer;
    MatMulInt8Test<float> t(/*batch=*/1, /*m=*/4, /*k=*/32, /*n=*/16,
                            /*transB=*/false, /*batched_b=*/false);
    auto wrong = std::make_shared<Tensor<float>>(std::vector<int>{32});
    wrong->fillToCPU(std::vector<float>(32, 1.0F));
    EXPECT_THROW(t.run_test({t.inputa, t.weight, wrong}, {t.output},
                            [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                                op->setAttribute(t.attr);
                            }),
                 std::runtime_error);
}

// A quantized col_bias (MatMul [A, W, bias, scale] + col_bias=1) finishes in
// the 16-bit pack pass, which decodes the scratch as fp16/bf16 words. The host
// used to accept an fp32 activation on this form anyway -- only the dense
// float-weight form checked act_16bit -- so an H3 prelude MatMul with an int4
// weight and FLOAT activation folded its bias and ran the pack pass over fp32
// products, producing garbage. Both quantized weight formats must refuse it
// before any dispatch.
TEST(MatMulTest, MatMulQuantizedColBiasRejectsFp32Activation) {
    vkop::tests::ScopedBufferBackend buffer;
    auto bias = std::make_shared<Tensor<float>>(std::vector<int>{16});
    bias->fillToCPU(std::vector<float>(16, 0.0F));
    {
        MatMulInt8Test<float> t(/*batch=*/1, /*m=*/4, /*k=*/32, /*n=*/16,
                                /*transB=*/false, /*batched_b=*/false);
        t.attr["col_bias"] = "1";
        std::string what;
        try {
            t.run_test({t.inputa, t.weight, bias, t.scale_data}, {t.output},
                       [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                           op->setAttribute(t.attr);
                       });
        } catch (const std::runtime_error &e) {
            what = e.what();
        }
        EXPECT_NE(what.find("16-bit activation"), std::string::npos)
            << "int8 col_bias fp32: expected the 16-bit refusal, got '"
            << what << "'";
    }
    {
        MatMulW4Test<float> t(1, 4, 32, 16, 8, false);
        t.attr["col_bias"] = "1";
        std::string what;
        try {
            t.run_test({t.inputa, t.weight, bias, t.scale_data}, {t.output},
                       [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                           op->setAttribute(t.attr);
                       });
        } catch (const std::runtime_error &e) {
            what = e.what();
        }
        EXPECT_NE(what.find("16-bit activation"), std::string::npos)
            << "int4 col_bias fp32: expected the 16-bit refusal, got '"
            << what << "'";
    }
}

// The same shapes the int8 list runs, because fp8 is meant to reach the same
// kernels through the same [A, B, scale] contract — a byte-grid change should
// cost the dispatch layer nothing. Both layouts are run per shape (E4M3 and
// E5M2), since they differ only in two shader constants and a case that used one
// would leave the other's shift widths unverified. The last two add a weight
// column spanning 1e-8..1, which is the only way the subnormal branch and the
// rounds-to-zero byte ever execute.
TEST(MatMulTest, MatMulFp8WeightOnlyBuffer) {
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<int, int, int, int, bool, bool, bool>> cases =
        {
            {1, 4, 32, 16, false, false, false},  // even N, plain 2-D weight
            {1, 8, 20, 7, false, false, false},   // odd N
            {1, 1, 64, 12, true, false, false},   // transB=1 GEMV over [N, K]
            {1, 2, 22, 12, true, false, false},   // K % 4 != 0
            {1, 5, 10, 14, false, false, false},  // one tap per byte extract
            {2, 3, 24, 9, false, true, false},    // materialized broadcast, odd N
            {2, 4, 16, 6, true, true, false},     // transB=1 with a batched weight
            {1, 1, 512, 256, false, false, false},  // decode: split-K GEMV
            {1, 1, 258, 260, false, false, false},  // decode: K not a multiple of
                                                   // the slice length
            {1, 3, 258, 32, false, false, false},   // decode: several rows
            {2, 1, 300, 128, false, true, false},   // decode: batched
            {1, 1, 512, 896, false, false,
             false},  // byte WIDE: sixteen columns per lane, fp8 decode
            {1, 1, 258, 896, false, false,
             false},  // byte WIDE: K % 16 != 0, so its tail loop runs
            {1, 4, 32, 16, false, false, true},    // wide spread: subnormals
            {1, 1, 256, 64, false, false, true},   // wide spread under split-K
            // The tiled byte kernel (see the int8 list): fp8 reaches it through
            // the same loader and only f8_val differs, so the same shapes run.
            {1, 12, 16, 4, false, false, false},
            {1, 13, 32, 16, false, false, false},
            {1, 70, 64, 136, false, false, false},
            {1, 64, 48, 32, false, false, true},   // wide spread inside a tile
        };
    LOG_INFO("fp8 MatMul, FP32");
    run_matmul_fp8<float>(cases);
    LOG_INFO("fp8 MatMul, FP16");
    run_matmul_fp8<uint16_t>(cases);
}

// fp8 inherits int8's two host-side contracts, checked on the fp8 tensor so the
// shared gate is proven for both formats rather than only the one that predates
// it: a byte weight with no scale has no dequantization at all, and a scale that
// is not one entry per output column mixes columns silently.
TEST(MatMulTest, MatMulFp8ContractThrows) {
    vkop::tests::ScopedBufferBackend buffer;
    {
        MatMulFp8Test<float> t(1, 4, 32, 16, false, false, false);
        EXPECT_THROW(t.run_test({t.inputa, t.weight}, {t.output},
                                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                                    op->setAttribute(t.attr);
                                }),
                     std::runtime_error);
    }
    {
        MatMulFp8Test<float> t(1, 4, 32, 16, false, false, false);
        auto wrong = std::make_shared<Tensor<float>>(std::vector<int>{32});
        wrong->fillToCPU(std::vector<float>(32, 1.0F));
        EXPECT_THROW(t.run_test({t.inputa, t.weight, wrong}, {t.output},
                                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                                    op->setAttribute(t.attr);
                                }),
                     std::runtime_error);
    }
}

namespace {
// fp8 x fp8 (fp8a8) MatMul: BOTH operands are one-byte E4M3/E5M2 and the
// output is fp16. The converter's Fp8A8ActivationFold leaves the node as
// [A_fp8, W_fp8, scale(N)] with the per-tensor activation scale in `a_scale`.
// On a device with VK_NV_cuda_kernel_launch (and the embedded fp8 arm) the
// CUDA bridge serves it as `cuda_e4m3x8[_tb][_sk]` / `cuda_e5m2x8[...]`; on
// every other device the Vulkan kCoopmatFp8 route serves it (`coopmat_fp8`).
// Either way the bytes are decoded from the same grid as the reference, so the
// comparison measures the kernel, not the quantization its inputs carry.
template <typename T>
class MatMulFp8A8Test : public TestCase<T> {
  public:
    std::unordered_map<std::string, std::string> attr;
    std::shared_ptr<Tensor<int8_t>> inputa;
    std::shared_ptr<Tensor<int8_t>> weight;
    std::shared_ptr<Tensor<float>> scale_data;
    std::shared_ptr<Tensor<T>> output;
    std::string route;
    float worst = 0.0F;

    MatMulFp8A8Test(int m, int k, int n, bool e5m2, bool transB, float a_scale)
        : TestCase<T>("MatMul"), m_(m), k_(k), n_(n), e5m2_(e5m2),
          transB_(transB), a_scale_(a_scale) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.9g", a_scale_);
        attr = {{"transB", transB_ ? "1" : "0"}, {"a_scale", buf}};
        initTestData();
    }

    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int,
                       const std::shared_ptr<vkop::core::ITensor> &output,
                       const std::shared_ptr<vkop::core::ITensor> &expect)
        override {
        route = op->route_tag();
        auto out = vkop::core::as_tensor<T>(output);
        auto exp = vkop::core::as_tensor<T>(expect);
        int bad = 0;
        worst = 0.0F;
        for (int i = 0; i < out->num_elements(); i++) {
            const float ov = to_float((*out)[i]);
            const float ev = to_float((*exp)[i]);
            if (!std::isfinite(ov)) {
                LOG_ERROR("fp8a8 MatMul non-finite at %d, expected %f", i, ev);
                return false;
            }
            const float d = std::abs(ov - ev);
            worst = std::max(worst, d);
            // fp16 output rounding plus the quantized-input product; the
            // kernel computes the same decoded grid, so a layout/scaling defect
            // is orders of magnitude larger than this band.
            if (!(d <= std::max(0.05F, std::abs(ev) * 0.02F))) {
                ++bad;
                if (bad <= 4) {
                    LOG_ERROR("fp8a8 MatMul Fail (%d): %f vs %f", i, ov, ev);
                }
            }
        }
        return bad == 0;
    }

  private:
    int m_, k_, n_;
    bool e5m2_, transB_;
    float a_scale_;

    static float to_float(T v) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return vkop::core::ITensor::fp16_to_fp32(v);
        } else {
            return v;
        }
    }

    static torch::Tensor store(const torch::Tensor &t) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return t.to(torch::kFloat16);
        } else {
            return t;
        }
    }

    void initTestData() {
        auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
        torch::manual_seed(42);
        const auto fp8 = e5m2_ ? c10::ScalarType::Float8_e5m2
                               : c10::ScalarType::Float8_e4m3fn;
        const float max_finite = e5m2_ ? 57344.0F : 448.0F;
        // Small fractions in [-1, 1]: the realistic per-tensor fp8 operand set
        // (the fp8 MMA accumulates in fp32, so K sums stay well inside the
        // exact band).
        auto af = torch::randn({m_, k_}, f32).clamp(-1.0F, 1.0F);
        auto wf = torch::randn(
            transB_ ? std::vector<int64_t>{n_, k_}
                    : std::vector<int64_t>{k_, n_},
            f32)
                      .clamp(-1.0F, 1.0F);
        auto amax = std::get<0>(wf.abs().max(transB_ ? 1 : 0, false));
        auto scale = torch::where(amax == 0, torch::ones_like(amax),
                                  amax / max_finite);
        auto bcast = scale.reshape(transB_ ? std::vector<int64_t>{n_, 1}
                                           : std::vector<int64_t>{1, n_});
        auto wq = (wf / bcast).clamp(-max_finite, max_finite).to(fp8);
        // The activation is quantized with the single per-tensor `a_scale`.
        auto aq = (af / a_scale_).clamp(-max_finite, max_finite).to(fp8);
        auto a_deq = aq.to(torch::kFloat32) * a_scale_;
        auto w_deq = wq.to(torch::kFloat32) * bcast;
        auto b_deq = transB_ ? w_deq.t() : w_deq;
        auto y = torch::matmul(a_deq, b_deq);

        auto bytes_of = [](const torch::Tensor &q) {
            auto c = q.view(c10::ScalarType::Char).cpu().contiguous().flatten();
            const auto *p = c.data_ptr<int8_t>();
            return std::vector<int8_t>(p, p + c.numel());
        };
        const auto ek = e5m2_ ? vkop::core::ElemKind::kFloat8E5M2
                              : vkop::core::ElemKind::kFloat8E4M3FN;
        inputa = std::make_shared<Tensor<int8_t>>(std::vector<int>{m_, k_});
        inputa->set_elem_kind(ek);
        inputa->fillToCPU(bytes_of(aq));
        weight = std::make_shared<Tensor<int8_t>>(
            transB_ ? std::vector<int>{n_, k_}
                    : std::vector<int>{k_, n_});
        weight->set_elem_kind(ek);
        weight->fillToCPU(bytes_of(wq));
        scale_data = std::make_shared<Tensor<float>>(std::vector<int>{n_});
        auto sc = scale.cpu().contiguous().flatten();
        auto sacc = sc.accessor<float, 1>();
        std::vector<float> sv(static_cast<size_t>(sc.numel()));
        for (int64_t i = 0; i < sc.numel(); i++) sv[i] = sacc[i];
        scale_data->fillToCPU(sv);
        output = std::make_shared<Tensor<T>>(std::vector<int>{m_, n_});
        this->fillTensorFromTorch(output, store(y));
        torch::manual_seed(0);
    }
};

void run_matmul_fp8a8(int m, int k, int n, bool transB, float a_scale) {
    for (const bool e5m2 : {false, true}) {
        MatMulFp8A8Test<uint16_t> t(m, k, n, e5m2, transB, a_scale);
        const bool ok = t.run_test(
            {t.inputa, t.weight, t.scale_data}, {t.output},
            [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                op->setAttribute(t.attr);
            });
        EXPECT_TRUE(ok) << (e5m2 ? "e5m2" : "e4m3") << " m=" << m << " k=" << k
                        << " n=" << n << " transB=" << transB
                        << " route=" << t.route << " worst=" << t.worst;
    }
}
} // namespace

// fp8 x fp8 MatMul engine test: the full tiled shapes (N % 128, K % 32) the
// CUDA bridge takes, plus smaller shapes that land on the Vulkan fp8
// cooperative-matrix route (N % 8). Both B layouts and both fp8 formats run.
TEST(MatMulTest, MatMulFp8A8Buffer) {
    vkop::tests::ScopedBufferBackend buffer;
    // An fp8 A has no fallback route: the node throws unless either the CUDA
    // bridge's fp8x8 entry or the Vulkan fp8 cooperative matrix can serve it.
    // Skip where neither exists (Intel ARL/llvmpipe), rather than asserting the
    // refusal the op already documents.
    auto dev = vkop::tests::TestEnv::get_device();
    const bool cuda_fp8 = vkop::cuda::gemm_fp8x8_available(dev.get());
    const bool vulkan_fp8 =
        dev->is_support_cooperate_matrix() &&
        dev->device_traits().shader_float8_coopmat &&
        dev->supports_coopmat_fp8_e4m3_tile(16, 16, 32) &&
        dev->supports_coopmat_fp8_e5m2_tile(16, 16, 32);
    if (!cuda_fp8 && !vulkan_fp8) {
        GTEST_SKIP() << "no fp8 x fp8 route on this device (no CUDA bridge "
                        "and no fp8 cooperative matrix)";
    }
    // Vulkan kCoopmatFp8 shapes: N % 8 == 0, K small, no CUDA tile gate.
    // A device with only the CUDA fp8x8 bridge (no fp8 cooperative matrix,
    // e.g. L20) cannot take those: the CUDA arm requires N % 64 == 0 and
    // K % 32 == 0, and an fp8 A that falls past it hits the op's no-route
    // refusal. Keep the small-shape coverage there with the smallest shapes
    // the CUDA arm accepts.
    if (vulkan_fp8) {
        run_matmul_fp8a8(4, 32, 16, false, 0.05F);
        run_matmul_fp8a8(16, 64, 24, true, 0.05F);
        run_matmul_fp8a8(3, 40, 32, false, 0.125F);
    } else {
        run_matmul_fp8a8(4, 32, 64, false, 0.05F);
        run_matmul_fp8a8(16, 64, 64, true, 0.05F);
        run_matmul_fp8a8(3, 64, 64, false, 0.125F);
    }
    // CUDA-bridge fp8x8 shapes on a device that has VK_NV_cuda_kernel_launch
    // (else Vulkan kCoopmatFp8 for the same shapes): tile edges, M tail,
    // split-K (M=1 decode and small grids), both layouts.
    run_matmul_fp8a8(128, 128, 128, false, 0.05F);
    run_matmul_fp8a8(129, 128, 256, false, 0.05F);
    run_matmul_fp8a8(128, 256, 128, true, 0.05F);
    run_matmul_fp8a8(1, 256, 256, false, 0.05F);
    run_matmul_fp8a8(256, 512, 256, true, 0.05F);
    run_matmul_fp8a8(257, 512, 512, false, 0.125F);
}

namespace {
// Grouped leading batch axis (the runtime half of repeat_kv elimination): the
// converter rewires the attention MatMul's B side to the KV cache itself, so
// the op now sees A (b0, a_heads, [s,] M, K) against B (b0, b_heads, [s,] K, N)
// with a_heads = b_heads * rep on exactly one leading axis. The host detects
// that axis per execute, the kernels map A's flat batch slice onto B's with
// bmap() — interleave semantics, A head h shares kv head h/rep — and the
// output is the full (b0, a_heads, ...) matrix the reference computes against
// the materialized repeat_interleave'd B. Every path that addresses B by
// batch (fused even-N, odd-N reduce->pack, tiled, split-K GEMV, fp32 reduce)
// has to agree with it; a wrong mapping reads the wrong kv head, which is a
// ~100% wrong answer, not noise.
template <typename T>
class MatMulGroupedTest : public TestCase<T> {
public:
    std::unordered_map<std::string, std::string> attr;
    std::shared_ptr<Tensor<T>> inputa;
    std::shared_ptr<Tensor<T>> inputb;
    std::shared_ptr<Tensor<T>> output;

    // s = one extra leading dim AFTER the grouped axis (A/B (b0, heads, s, ...)),
    // which makes the grouped axis not the last leading one and exercises the
    // host's rep_stride product; 0 keeps the plain repeat_kv shape.
    MatMulGroupedTest(int b0, int ah, int bh, int m, int k, int n, bool transB,
                      int s = 0)
        : TestCase<T>("MatMul"), b0_(b0), ah_(ah), bh_(bh), m_(m), k_(k),
          n_(n), transB_(transB), s_(s) {
        attr = {{"transB", transB_ ? "1" : "0"}};
        initTestData();
    }

  private:
    int b0_, ah_, bh_, m_, k_, n_;
    bool transB_;
    int s_;

    static float to_float(T v) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return vkop::core::ITensor::fp16_to_fp32(v);
        } else {
            return v;
        }
    }

    static torch::Tensor store(const torch::Tensor &t) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return t.to(torch::kFloat16);
        } else {
            return t;
        }
    }

    void initTestData() {
        auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
        torch::manual_seed(42);

        std::vector<int64_t> a_shape =
            s_ > 0 ? std::vector<int64_t>{b0_, ah_, s_, m_, k_}
                   : std::vector<int64_t>{b0_, ah_, m_, k_};
        std::vector<int64_t> b_shape =
            s_ > 0 ? (transB_ ? std::vector<int64_t>{b0_, bh_, s_, n_, k_}
                              : std::vector<int64_t>{b0_, bh_, s_, k_, n_})
                   : (transB_ ? std::vector<int64_t>{b0_, bh_, n_, k_}
                              : std::vector<int64_t>{b0_, bh_, k_, n_});
        auto a = store(torch::randn(a_shape, f32));
        auto b = store(torch::randn(b_shape, f32));

        const int rep = ah_ / bh_;
        auto b_mat = transB_ ? b.transpose(-1, -2) : b; // (..., k, n)
        auto b_rep = b_mat.repeat_interleave(rep, 1);
        auto y = torch::matmul(a.to(torch::kFloat32), b_rep.to(torch::kFloat32));

        inputa = std::make_shared<Tensor<T>>(to_ints(a_shape));
        this->fillTensorFromTorch(inputa, a);
        inputb = std::make_shared<Tensor<T>>(to_ints(b_shape));
        this->fillTensorFromTorch(inputb, b);
        output = std::make_shared<Tensor<T>>(to_ints(y.sizes().vec()));
        this->fillTensorFromTorch(output, store(y));

        LOG_INFO("grouped MatMul b0 %d, a_heads %d, b_heads %d (rep %d), "
                 "M %d, N %d, K %d, transB %d, extra lead s %d, fp16 %d",
                 b0_, ah_, bh_, rep, m_, n_, k_, transB_ ? 1 : 0, s_,
                 std::is_same_v<T, uint16_t> ? 1 : 0);
    }

    static std::vector<int> to_ints(const std::vector<int64_t> &s) {
        return std::vector<int>(s.begin(), s.end());
    }
};
} // namespace

// Shapes pick one B-addressing path each: the fused even-N single pass, the
// attention transB layout, the split-K GEMV (one A row, long K), the
// shared-memory tile (m >= 12), the odd-N reduce->pack fallback, and a grouped
// axis that is NOT the last leading dim (rep_stride > 1). fp32 runs the same
// list through the plain reduce kernel, which shares bmap().
TEST(MatMulTest, MatMulGroupedBatchBuffer) {
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<int, int, int, int, int, int, bool, int>>
        cases = {
            {2, 4, 2, 3, 16, 8, false, 0},   // even-N fused / fp32 reduce
            {2, 4, 2, 3, 16, 8, true, 0},    // transB, the attention k^T layout
            {1, 4, 2, 1, 512, 64, false, 0}, // one A row, long K: split-K GEMV
            {1, 4, 2, 1, 512, 64, true, 0},  // transB routes past ksplit to even-N
            {1, 4, 2, 13, 64, 64, false, 0}, // m >= 12: shared-memory tile
            {1, 4, 2, 13, 64, 64, true, 0},  // tile over transB
            {1, 8, 2, 1, 64, 7, false, 0},   // odd N: reduce->pack
            {1, 4, 2, 3, 16, 8, false, 3},   // grouped axis mid-rank: rep_stride 3
            {1, 4, 2, 3, 16, 8, true, 3},    // same, transB
            // m >= 8: the coopmat gate (8x8x16 on ARL, 16x16x16 on Ada) reads
            // B through bmap() too, so a wrong mapping must fail here and on
            // a tiled-only device alike.
            {2, 4, 2, 16, 32, 32, false, 0}, // coopmat tile, rep 2
            {2, 4, 2, 16, 32, 32, true, 0},  // coopmat tile over transB
            {1, 8, 2, 16, 64, 64, false, 0}, // coopmat, b0 1, rep 4
            {2, 4, 2, 16, 32, 32, false, 3}, // coopmat, grouped axis mid-rank
            {1, 8, 2, 16, 64, 63, false, 0}, // coopmat, odd N
        };
    LOG_INFO("grouped-batch MatMul, FP32");
    for (const auto &tc : cases) {
        auto [b0, ah, bh, m, k, n, transB, s] = tc;
        MatMulGroupedTest<float> t(b0, ah, bh, m, k, n, transB, s);
        EXPECT_TRUE(t.run_test({t.inputa, t.inputb}, {t.output},
                               [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                                   op->setAttribute(t.attr);
                               }));
    }
    LOG_INFO("grouped-batch MatMul, FP16");
    for (const auto &tc : cases) {
        auto [b0, ah, bh, m, k, n, transB, s] = tc;
        MatMulGroupedTest<uint16_t> t(b0, ah, bh, m, k, n, transB, s);
        EXPECT_TRUE(t.run_test({t.inputa, t.inputb}, {t.output},
                               [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                                   op->setAttribute(t.attr);
                               }));
    }
}
// SwiGLU gate/up fold over a 4-bit weight. B is the interleaved [K, 2*N_up]
// weight every other 4-bit MatMul would read, plus its [K/group, 2*N_up] group
// scale table; the kernel applies silu(g) * u in ks_store_wide's swiglu arm
// (uPC.wide == 2), which the nibble WIDE GEMV reaches too.
//
// The sizes are chosen to land on the routes that matter: n = 2*N_up >= the
// WIDE threshold exercises the epilogue, a smaller n the scratch + pack pass.
// All three nibble meanings run, because the decode branch (int4 / nf4 / uint4)
// and the swiglu store are independent and the WIDE kernel once hard-coded the
// signed one.
// SwiGLU gate/up fold over an int8 weight (the converter's streamed fold of
// an --hf-checkpoint pair, flipped to [K, 2*N_up]). Decode shapes reach the
// int8 WIDE GEMV, whose store (ks_store_wide_w8) applies silu(g) * u under
// wide == 2; the rest go through scratch + pack.
TEST(MatMulTest, MatMulInt8SwigluGateUp) {
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<int, int, int>> cases = {
        {1, 2560, 9728},  // Qwen3-4B gate/up: int8 WIDE epilogue
        {1, 512, 2048},   // WIDE
        {1, 128, 64},     // narrow: scratch + pack
        {1, 128, 72},     // N % 16 == 8 tail (N_up % 8 == 4)
        {4, 128, 96},     // m = 4
        {20, 128, 96},    // prefill tile
        {33, 512, 64},    // prefill tile, deeper K
    };
    for (const auto &[m, k, n_up] : cases) {
        MatMulInt8Test<uint16_t> t(1, m, k, 2 * n_up, false, false,
                                   /*swiglu=*/true);
        EXPECT_TRUE(t.run_test({t.inputa, t.weight, t.scale_data}, {t.output},
                               [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                                   op->setAttribute(t.attr);
                               }))
            << "m=" << m << " k=" << k << " n_up=" << n_up;
    }
}

TEST(MatMulTest, MatMulW4SwigluGateUp) {
    vkop::tests::ScopedBufferBackend buffer;
    struct Case {
        int batch, m, k, n_up, group;
        const char *why;
    };
    const std::vector<Case> cases = {
        {1, 1, 512, 2048, 64, "decode, N_up large: nibble WIDE epilogue"},
        {1, 1, 128, 64, 8, "decode, narrow: scratch + pack"},
        {1, 4, 128, 96, 8, "ksplit/quad: scratch + pack"},
        {1, 1, 1024, 512, 64, "WIDE, K=1024"},
        {1, 1, 512, 512, 64, "WIDE, K=512 (control)"},
        {1, 9, 128, 96, 8, "batch*m > 8: takes the 64x64 tile"},
        {1, 20, 128, 96, 8, "two row blocks on the tile"},
        // The shapes that used to expose the tile's fp16 staging: M > 8 with a
        // K deep enough (K=512) for the staging error to reach the test's
        // relative band through silu. Both take the tile now.
        {1, 33, 128, 32, 8, "M=33 K=128 on the tile"},
        {1, 33, 512, 32, 8, "M=33 K=512 on the tile"},
    };
    for (const auto &c : cases) {
        for (const int variant : {0, 1, 2}) {
            MatMulW4Test<uint16_t> t(c.batch, c.m, c.k, 2 * c.n_up, c.group,
                                     variant == 1, false, false,
                                     variant == 2, /*swiglu=*/true);
            EXPECT_TRUE(t.run_test(
                {t.inputa, t.weight, t.scale_data}, {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(t.attr);
                }))
                << "batch=" << c.batch << " m=" << c.m << " k=" << c.k
                << " n_up=" << c.n_up << " (" << c.why << ")";
        }
    }
}





// bfloat16 weight-only MatMul (buffer backend). B is a bf16 weight on a
// uint16_t container -- fp16's storage, bf16's encoding -- told apart only by
// set_elem_kind(kBFloat16); there is no scale input, a bf16 weight is a real
// float. The reference is fp32 over the SAME bf16-rounded B (torch's own
// fp32 -> bfloat16 rounding, independent of vkop's) and the same T-rounded A,
// so the only tolerance is accumulation order and the fp16 output rounding.
//
// `big` scales B by 2^17 (|w| up to ~5e5, past fp16's 65504) and A down by the
// same factor: the GEMV / even-N / reduce routes read bf16 straight to fp32,
// so a bf16 weight outside fp16's range must come out exact there. Only the
// fp16-staged routes (the SIMT tile, Apple coop8) narrow to half, so `big` is
// only run on shapes that do not reach them.
namespace {
template <typename T>
class MatMulBf16Test : public TestCase<T> {
  public:
    std::unordered_map<std::string, std::string> attr;
    std::shared_ptr<Tensor<T>> inputa;
    std::shared_ptr<Tensor<uint16_t>> weight;
    std::shared_ptr<Tensor<T>> output;

    MatMulBf16Test(int batch, int m, int k, int n, bool transB, bool big)
        : TestCase<T>("MatMul"), batch_(batch), m_(m), k_(k), n_(n),
          transB_(transB), big_(big) {
        attr = {{"transB", transB_ ? "1" : "0"}};
        initTestData();
    }

    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int idx,
                       const std::shared_ptr<vkop::core::ITensor> &out_t,
                       const std::shared_ptr<vkop::core::ITensor> &expect)
        override {
        auto out = vkop::core::as_tensor<T>(out_t);
        auto exp = vkop::core::as_tensor<T>(expect);
        for (int i = 0; i < out->num_elements(); i++) {
            float ov = to_float((*out)[i]);
            float ev = to_float((*exp)[i]);
            // fp16 output: one half ulp of the result plus accumulation-order
            // noise; fp32 output: accumulation-order noise only.
            const float rel = std::is_same_v<T, uint16_t> ? 4e-3F : 1e-4F;
            const float thr = std::abs(ev) * rel + 2e-2F;
            if (!(std::abs(ov - ev) <= thr)) {
                LOG_ERROR("bf16 MatMul Fail (%d): %f vs %f (thr %f)", i, ov,
                          ev, thr);
                return false;
            }
        }
        return true;
    }

  private:
    int batch_, m_, k_, n_;
    bool transB_, big_;

    static float to_float(T v) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return vkop::core::ITensor::fp16_to_fp32(v);
        } else {
            return v;
        }
    }

    // fillTensorFromTorch wants the container's own torch dtype.
    static torch::Tensor store(const torch::Tensor &t) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return t.to(torch::kFloat16);
        } else {
            return t;
        }
    }

    void initTestData() {
        auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
        torch::manual_seed(7);
        const double scale = big_ ? 131072.0 : 1.0;
        std::vector<int64_t> a_shape =
            batch_ == 1 ? std::vector<int64_t>{m_, k_}
                        : std::vector<int64_t>{batch_, m_, k_};
        auto a = torch::randn(a_shape, f32) / scale;
        if constexpr (std::is_same_v<T, uint16_t>) {
            a = a.to(torch::kFloat16).to(torch::kFloat32);
        }
        auto w = (torch::randn(transB_ ? std::vector<int64_t>{n_, k_}
                                       : std::vector<int64_t>{k_, n_},
                               f32) *
                  scale)
                     .to(torch::kBFloat16);
        auto b = w.to(torch::kFloat32);
        auto y = torch::matmul(a, transB_ ? b.t() : b);

        inputa = std::make_shared<Tensor<T>>(
            std::vector<int>(a_shape.begin(), a_shape.end()));
        this->fillTensorFromTorch(inputa, store(a));

        // The raw bf16 bit patterns, low byte first: what the converter writes.
        auto bits = w.view(torch::kInt16).contiguous().flatten();
        std::vector<uint16_t> raw(static_cast<size_t>(bits.numel()));
        std::memcpy(raw.data(), bits.data_ptr<int16_t>(),
                    raw.size() * sizeof(uint16_t));
        weight = std::make_shared<Tensor<uint16_t>>(
            transB_ ? std::vector<int>{n_, k_} : std::vector<int>{k_, n_});
        weight->set_elem_kind(vkop::core::ElemKind::kBFloat16);
        weight->fillToCPU(raw);

        std::vector<int> y_shape;
        for (auto d : y.sizes()) {
            y_shape.push_back(static_cast<int>(d));
        }
        output = std::make_shared<Tensor<T>>(y_shape);
        this->fillTensorFromTorch(output, store(y));
        LOG_INFO("bf16 MatMul batch %d M %d K %d N %d transB %d big %d fp16 %d",
                 batch_, m_, k_, n_, transB_ ? 1 : 0, big_ ? 1 : 0,
                 std::is_same_v<T, uint16_t> ? 1 : 0);
    }
};

struct Bf16Case {
    int batch, m, k, n;
    bool transB;
    bool big;
    const char *why;
};

template <typename T> void run_matmul_bf16(const std::vector<Bf16Case> &cases) {
    for (const auto &c : cases) {
        MatMulBf16Test<T> t(c.batch, c.m, c.k, c.n, c.transB, c.big);
        EXPECT_TRUE(t.run_test({t.inputa, t.weight}, {t.output},
                               [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                                   op->setAttribute(t.attr);
                               }))
            << "batch=" << c.batch << " m=" << c.m << " k=" << c.k
            << " n=" << c.n << " transB=" << c.transB << " big=" << c.big
            << " (" << c.why << ")";
    }
}
} // namespace

TEST(MatMulTest, MatMulBf16WeightBuffer) {
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<Bf16Case> fp16_cases = {
        {1, 1, 512, 256, false, false, "decode: split-K GEMV"},
        {1, 1, 258, 260, false, false, "decode: K tail of the split-K GEMV"},
        {1, 1, 512, 4096, false, false, "decode: WIDE split-K GEMV"},
        {1, 1, 1024, 2048, false, true, "WIDE GEMV, |w| past fp16's range"},
        {1, 1, 512, 256, false, true, "split-K GEMV, |w| past fp16's range"},
        {1, 3, 64, 12, false, false, "even N, K < 256: fused even-N kernel"},
        {1, 3, 64, 12, false, true, "even-N kernel, |w| past fp16's range"},
        {1, 4, 64, 7, false, false, "odd N: reduce + pack"},
        {1, 4, 64, 7, true, true, "odd N transB, |w| past fp16's range"},
        {1, 2, 64, 12, true, false, "transB GEMV: even-N [N, K] walk"},
        {2, 3, 32, 10, false, false, "batched A, shared 2-D weight"},
        {1, 20, 128, 96, false, false, "SIMT 64x64 tile"},
        {1, 20, 128, 96, true, false, "SIMT tile, transB"},
        {1, 16, 1024, 64, false, false, "few blocks, deep K: tile split-K"},
        {1, 130, 256, 192, false, false, "M >= 64: Apple coop8 (else tile)"},
        {3, 70, 128, 64, false, false, "coop8, batched A, shared weight"},
        {1, 130, 256, 192, true, false, "coop8 transB"},
        {1, 256, 64, 2056, false, false, "128x128 tile (N % 64 != 0)"},
    };
    LOG_INFO("bf16 MatMul, FP16 activations");
    run_matmul_bf16<uint16_t>(fp16_cases);

    // fp32 activations: the fp32 build has one kernel (matmul32), which reads
    // the bf16 B by half-word. Cover both layouts, odd N and the range case.
    const std::vector<Bf16Case> fp32_cases = {
        {1, 4, 64, 12, false, false, "fp32 reduce"},
        {1, 3, 33, 7, true, false, "fp32 reduce, transB, odd K and N"},
        {2, 5, 40, 9, false, true, "fp32 batched, |w| past fp16's range"},
        {1, 1, 512, 256, false, false, "fp32 decode row"},
    };
    LOG_INFO("bf16 MatMul, FP32 activations");
    run_matmul_bf16<float>(fp32_cases);
}

// A bf16 weight with one element past fp16's range, at a prefill shape (M=64,
// K=128, N=64) that the selector sends to a tile route -- the Apple coop8 GEMM
// on M-series, the SIMT 64x64 tile elsewhere -- both of which stage B as half.
// The activations are small, so the true output (~1e3 at the spike's column)
// fits fp16 comfortably: any error is the weight being clamped to 65504, not
// the output overflowing.
//
// With bf16_wide=1 (what onnx2vkop writes for such a weight) the selector
// keeps every tile route away and the result is exact. Without it the same op
// is shown to pick a tile route and to come out wrong at the spike's column:
// that is the evidence the attribute is load-bearing.
namespace {
class MatMulBf16WideTest : public TestCase<uint16_t> {
  public:
    std::shared_ptr<Tensor<uint16_t>> inputa;
    std::shared_ptr<Tensor<uint16_t>> weight;
    std::shared_ptr<Tensor<uint16_t>> output;
    std::string route;
    float worst = 0.0F; // largest |out - ref| seen
    int bad = 0;

    static constexpr int kM = 64, kK = 128, kN = 64;
    static constexpr int kSpikeK = 5, kSpikeN = 17;
    static constexpr float kSpike = 131072.0F; // 2^17, exact in bf16

    MatMulBf16WideTest() : TestCase<uint16_t>("MatMul") { init(); }

    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int,
                       const std::shared_ptr<vkop::core::ITensor> &out_t,
                       const std::shared_ptr<vkop::core::ITensor> &expect)
        override {
        route = op->route_tag();
        auto out = vkop::core::as_tensor<uint16_t>(out_t);
        auto exp = vkop::core::as_tensor<uint16_t>(expect);
        bad = 0;
        worst = 0.0F;
        for (int i = 0; i < out->num_elements(); i++) {
            const float ov = vkop::core::ITensor::fp16_to_fp32((*out)[i]);
            const float ev = vkop::core::ITensor::fp16_to_fp32((*exp)[i]);
            const float d = std::abs(ov - ev);
            worst = std::max(worst, std::isfinite(d) ? d : 1e30F);
            if (!(d <= std::abs(ev) * 4e-3F + 2e-2F)) {
                ++bad;
            }
        }
        return bad == 0;
    }

  private:
    void init() {
        auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
        torch::manual_seed(11);
        auto a = (torch::randn({kM, kK}, f32) * 0.01F)
                     .to(torch::kFloat16)
                     .to(torch::kFloat32);
        auto wf = torch::randn({kK, kN}, f32);
        wf.index_put_({kSpikeK, kSpikeN}, kSpike);
        auto w = wf.to(torch::kBFloat16);
        auto y = torch::matmul(a, w.to(torch::kFloat32));

        inputa = std::make_shared<Tensor<uint16_t>>(std::vector<int>{kM, kK});
        fillTensorFromTorch(inputa, a.to(torch::kFloat16));
        auto bits = w.view(torch::kInt16).contiguous().flatten();
        std::vector<uint16_t> raw(static_cast<size_t>(bits.numel()));
        std::memcpy(raw.data(), bits.data_ptr<int16_t>(),
                    raw.size() * sizeof(uint16_t));
        weight = std::make_shared<Tensor<uint16_t>>(std::vector<int>{kK, kN});
        weight->set_elem_kind(vkop::core::ElemKind::kBFloat16);
        weight->fillToCPU(raw);
        output = std::make_shared<Tensor<uint16_t>>(std::vector<int>{kM, kN});
        fillTensorFromTorch(output, y.to(torch::kFloat16));
    }
};
} // namespace

TEST(MatMulTest, MatMulBf16WideWeightAvoidsTileRoutes) {
    vkop::tests::ScopedBufferBackend buffer;
    const auto is_tile = [](const std::string &r) {
        return r.rfind("tiled", 0) == 0 || r.rfind("coop8", 0) == 0;
    };

    MatMulBf16WideTest flagged;
    const std::unordered_map<std::string, std::string> wide = {
        {"transB", "0"}, {"bf16_wide", "1"}};
    EXPECT_TRUE(flagged.run_test(
        {flagged.inputa, flagged.weight}, {flagged.output},
        [&](std::unique_ptr<vkop::ops::Operator> &op) {
            op->setAttribute(wide);
        }))
        << "bf16_wide=1: route " << flagged.route << ", " << flagged.bad
        << " bad element(s), worst |err| " << flagged.worst;
    EXPECT_FALSE(is_tile(flagged.route)) << flagged.route;
    LOG_INFO("bf16_wide=1: route %s, worst |err| %g", flagged.route.c_str(),
             flagged.worst);

    // Evidence: the same weight without the attribute.
    MatMulBf16WideTest plain;
    const std::unordered_map<std::string, std::string> no_flag = {
        {"transB", "0"}};
    const bool plain_ok = plain.run_test(
        {plain.inputa, plain.weight}, {plain.output},
        [&](std::unique_ptr<vkop::ops::Operator> &op) {
            op->setAttribute(no_flag);
        });
    LOG_INFO("no attribute: route %s, %d bad element(s), worst |err| %g",
             plain.route.c_str(), plain.bad, plain.worst);
    if (is_tile(plain.route)) {
        // The spike's column, all 64 rows: 0.01 * (131072 - 65504) ~ 650 off.
        EXPECT_FALSE(plain_ok);
        EXPECT_EQ(plain.bad, MatMulBf16WideTest::kM);
        EXPECT_GT(plain.worst, 50.0F);
    } else {
        GTEST_LOG_(INFO) << "this device does not tile M=64 (route "
                         << plain.route << "); clamping not demonstrated";
    }
}

// The CUDA bridge (core/CudaBridge) is a device feature: its routing decisions
// are gated on VK_NV_cuda_kernel_launch, so a device without it must decline.
// This pins the pure-logic half -- the kernel's geometry contract -- which is
// what a drift between the host gate and the shader's grid would silently
// break (rows/tiles skipped, wrong answer, no error).
//
// The contract only exists when the bridge is compiled in. With
// VKOP_CUDA_BRIDGE=OFF (the default, and the only option on a macOS host)
// CudaBridge.hpp hands out `inline bool gemm_f16_eligible(...) { return false; }`
// so the whole engine builds without nvcc -- there is no kernel and no geometry
// to agree with, hence nothing this test can assert.
TEST(MatMulTest, CudaBridgeGeometryGate) {
#if !defined(VKOP_CUDA_BRIDGE)
    GTEST_SKIP() << "VKOP_CUDA_BRIDGE is off: gemm_f16_eligible is a "
                    "return-false stub, no kernel geometry to pin";
#endif
    using vkop::cuda::gemm_f16_eligible;
    // The kernel is 128x128 tile, 32-K stage.
    EXPECT_TRUE(gemm_f16_eligible(128, 128, 32, 1));
    EXPECT_TRUE(gemm_f16_eligible(256, 256, 64, 1));
    EXPECT_TRUE(gemm_f16_eligible(512, 2048, 4096, 1));
    // Split-K stays in [1, 8] and needs at least one K tile (K/32) per split.
    // The cut need not divide K: the first (K/32) % ks splits take one extra
    // K tile (ks=3 at K=4096 is 43/43/42, the same z=3 cuBLAS picks).
    EXPECT_TRUE(gemm_f16_eligible(256, 256, 256, 2));
    EXPECT_TRUE(gemm_f16_eligible(256, 256, 256, 8));
    EXPECT_TRUE(gemm_f16_eligible(256, 256, 96, 3));
    EXPECT_FALSE(gemm_f16_eligible(256, 256, 256, 0));
    EXPECT_FALSE(gemm_f16_eligible(256, 256, 256, 9));
    // 2 K tiles cannot take 4 splits.
    EXPECT_FALSE(gemm_f16_eligible(128, 128, 64, 4)); // 2 < 4
    // M may leave a remainder: the kernel pads it to whole 128-row tiles, zeros
    // the invalid rows' staging, and writes only the valid ones back, so the
    // launch is ceil(M/128) rows. H3's DiT runs 2050 and 672 rows, which is why
    // this path exists.
    EXPECT_TRUE(gemm_f16_eligible(2050, 128, 32, 1));
    EXPECT_TRUE(gemm_f16_eligible(672, 128, 32, 1));
    EXPECT_TRUE(gemm_f16_eligible(129, 256, 64, 1));
    // The M tail is allowed with split-K too: the epilogue read-add and store
    // both mask rows against rows_left (validated 0 bad on 2050/129/672/1151
    // rows at ks 2/3/4/8).
    EXPECT_TRUE(gemm_f16_eligible(2050, 256, 256, 2));
    EXPECT_TRUE(gemm_f16_eligible(672, 256, 256, 4));
    // N still has no remainder path -- a partial column block would need B and
    // every epilogue masked -- and K is a stage count.
    EXPECT_FALSE(gemm_f16_eligible(100, 100, 32, 1));
    EXPECT_FALSE(gemm_f16_eligible(128, 100, 32, 1));
    EXPECT_FALSE(gemm_f16_eligible(128, 128, 16, 1));
    EXPECT_FALSE(gemm_f16_eligible(0, 128, 32, 1));
    // Declines on this device unless it exposes the extension (ARL/llvmpipe do
    // not); the point is that asking is safe and never throws.
    EXPECT_FALSE(vkop::cuda::supported(nullptr));

    // gemm_f16_split_k is pure arithmetic (defined in every build): it picks
    // the split from the wave-cost model in CudaBridge.hpp. The values below
    // are the measured best ks on b3 (ks sweep 1..8, interleaved with cuBLAS);
    // 384/768 rows are exact full waves at ks=1, and kt=16 keeps ks=1.
    using vkop::cuda::gemm_f16_split_k;
    EXPECT_EQ(gemm_f16_split_k(128, 4096, 4096), 3);
    EXPECT_EQ(gemm_f16_split_k(256, 4096, 4096), 3);
    EXPECT_EQ(gemm_f16_split_k(384, 4096, 4096), 1);
    EXPECT_EQ(gemm_f16_split_k(512, 4096, 4096), 3);
    EXPECT_EQ(gemm_f16_split_k(640, 4096, 4096), 3);
    EXPECT_EQ(gemm_f16_split_k(768, 4096, 4096), 1);
    EXPECT_EQ(gemm_f16_split_k(1024, 4096, 4096), 3);
    EXPECT_EQ(gemm_f16_split_k(4096, 4096, 4096), 1);
    EXPECT_EQ(gemm_f16_split_k(128, 4096, 2048), 3);
    EXPECT_EQ(gemm_f16_split_k(128, 4096, 512), 1); // short K loop
    EXPECT_EQ(gemm_f16_split_k(128, 1024, 4096), 5); // tiny grid
    // Mid-grid T=256/T=512/T=640 shapes whose K loop is too short to amortize
    // split-K's fixed cost (~5 K tiles, fitted over the 80-shape sweep): the
    // old a=2 model split these and measured 5-9% slower than ks=1.
    EXPECT_EQ(gemm_f16_split_k(2048, 2048, 2048), 1);   // T=256, kt=64
    EXPECT_EQ(gemm_f16_split_k(4096, 1024, 2048), 1);   // T=256, kt=64
    EXPECT_EQ(gemm_f16_split_k(2050, 4096, 4096), 1);   // T=544
    EXPECT_EQ(gemm_f16_split_k(2048, 5120, 5120), 1);   // T=640
    EXPECT_EQ(gemm_f16_split_k(512, 5120, 2048), 1);    // T=160, kt=64
    EXPECT_EQ(gemm_f16_split_k(512, 16384, 4096), 2);   // T=512
    EXPECT_EQ(gemm_f16_split_k(2048, 4096, 4096), 2);   // T=512
    EXPECT_EQ(gemm_f16_split_k(512, 13824, 5120), 2);   // T=432
    EXPECT_EQ(gemm_f16_split_k(384, 5120, 4096), 4);    // T=120
    EXPECT_EQ(gemm_f16_split_k(1024, 5120, 2048), 2);   // T=320, kt=64
    EXPECT_EQ(gemm_f16_split_k(128, 151936, 4096), 1);  // T=1187, tall N
    // T=256 with B larger than L2 (128x32768x2048) prefers a large split but
    // is left at ks=1 here: the model has no L2-residency term, and ks=1 is
    // 6.6% off the ks=8 best while still beating cuBLAS (0.99x).
    EXPECT_EQ(gemm_f16_split_k(128, 32768, 2048), 1);
    // The selector always returns an eligible ks for any tiling shape.
    for (int M : {128, 256, 384, 512, 640, 768, 1024, 2050})
        for (int N : {128, 1024, 4096})
            for (int K : {512, 1024, 4096}) {
                EXPECT_TRUE(
                    gemm_f16_eligible(M, N, K, gemm_f16_split_k(M, N, K)));
            }

    // gemm_f8x8_split_k: the fp8 kernel runs a 4-warp 128x64 tile at 2
    // CTAs/SM (96 concurrent blocks on b3), with T = (N/64)*ceil(M/128) and
    // kt = K/64 for BOTH walks when K % 64 == 0 (both stage BK=64 there).
    // One fit serves both arms; these are the measured best picks from the
    // b3 4-warp BK=64 ks sweep.
    using vkop::cuda::gemm_f8x8_split_k;
    EXPECT_EQ(gemm_f8x8_split_k(4096, 4096, 4096, false), 1);
    EXPECT_EQ(gemm_f8x8_split_k(2048, 4096, 4096, false), 1);
    EXPECT_EQ(gemm_f8x8_split_k(512, 4096, 4096, false), 1);
    EXPECT_EQ(gemm_f8x8_split_k(128, 4096, 2048, false), 1);
    EXPECT_EQ(gemm_f8x8_split_k(512, 1024, 512, false), 1);  // T=16, kt=16
    EXPECT_EQ(gemm_f8x8_split_k(384, 5120, 4096, false), 1);
    EXPECT_EQ(gemm_f8x8_split_k(640, 4096, 4096, false), 1);
    EXPECT_EQ(gemm_f8x8_split_k(128, 4096, 4096, false), 1); // T=64, kt=64
    // 64x64 geometry rules (gemm_f8x8_use64) and its own per-layout split-K
    // fit: small-M / small-N shapes; 128x64 for the rest.
    using vkop::cuda::gemm_f8x8_use64;
    EXPECT_TRUE(gemm_f8x8_use64(1, 896, 4864));
    EXPECT_TRUE(gemm_f8x8_use64(64, 896, 4864));
    EXPECT_TRUE(gemm_f8x8_use64(128, 1024, 4096));
    EXPECT_TRUE(gemm_f8x8_use64(128, 1536, 4096));
    EXPECT_FALSE(gemm_f8x8_use64(128, 2048, 4096));
    EXPECT_FALSE(gemm_f8x8_use64(128, 4096, 4096));
    EXPECT_FALSE(gemm_f8x8_use64(256, 896, 4864));
    EXPECT_FALSE(gemm_f8x8_use64(1, 896, 4096 + 32)); // K % 64
    EXPECT_EQ(gemm_f8x8_split_k(128, 1024, 4096, false), 3);
    EXPECT_EQ(gemm_f8x8_split_k(128, 896, 4864, false), 3);
    EXPECT_EQ(gemm_f8x8_split_k(256, 4096, 4096, false), 1); // T=128
    EXPECT_EQ(gemm_f8x8_split_k(1, 896, 4864, false), 3);    // decode row, T=14
    EXPECT_EQ(gemm_f8x8_split_k(1, 4864, 896, false), 1);    // shallow K
    EXPECT_EQ(gemm_f8x8_split_k(1, 4096, 4096, false), 3);
    EXPECT_EQ(gemm_f8x8_split_k(256, 896, 4864, false), 2);
    EXPECT_EQ(gemm_f8x8_split_k(1024, 1024, 4096, false), 1);
    EXPECT_EQ(gemm_f8x8_split_k(64, 896, 4864, false), 3);
    EXPECT_EQ(gemm_f8x8_split_k(128, 1536, 4096, false), 2);
    EXPECT_EQ(gemm_f8x8_split_k(128, 2048, 4096, false), 2);
    // [N][K] shares the tile rule; its 64x64 form fits 3 CTAs/SM (slots 144)
    // and picks shallower splits there.
    EXPECT_EQ(gemm_f8x8_split_k(4096, 4096, 4096, true), 1);
    EXPECT_EQ(gemm_f8x8_split_k(128, 4096, 4096, true), 1);
    EXPECT_EQ(gemm_f8x8_split_k(128, 1024, 4096, true), 2);
    EXPECT_EQ(gemm_f8x8_split_k(128, 896, 4864, true), 2);
    EXPECT_EQ(gemm_f8x8_split_k(1, 4096, 4096, true), 2);
    EXPECT_EQ(gemm_f8x8_split_k(1, 896, 4864, true), 3);
    EXPECT_EQ(gemm_f8x8_split_k(64, 896, 4864, true), 2);
    EXPECT_EQ(gemm_f8x8_split_k(128, 1280, 4096, true), 1);
    EXPECT_EQ(gemm_f8x8_split_k(512, 1024, 512, true), 1);
    // BK=32 path (K % 64 != 0): the `fixed` term doubles because the 32-wide
    // stage runs twice the K tiles, which moves b3's K=4128 cells (512 rows,
    // 128x64 tile, T=56) from ks=3 back to the measured ks=1.
    EXPECT_EQ(gemm_f8x8_split_k(512, 896, 4128, false), 1);
    EXPECT_EQ(gemm_f8x8_split_k(512, 896, 4128, true), 1);
    EXPECT_EQ(gemm_f8x8_split_k(128, 896, 4128, false), 3); // T=14, kt=129
    // An L20-class part (92 SMs) widens the wave budget to 2*92 / 3*92 slots:
    // the same fits pick deeper splits where the larger device leaves the
    // grid underfilled (fitted on the 62-row L20 sweep, clean-row mean regret
    // 1.03 vs 1.08 with the fixed 96/144 budget).
    EXPECT_EQ(gemm_f8x8_split_k(128, 1024, 4096, false, 92), 2);
    EXPECT_EQ(gemm_f8x8_split_k(128, 896, 4864, false, 92), 3);
    EXPECT_EQ(gemm_f8x8_split_k(1, 896, 4864, false, 92), 4);
    EXPECT_EQ(gemm_f8x8_split_k(128, 4096, 4096, false, 92), 2);
    EXPECT_EQ(gemm_f8x8_split_k(128, 1536, 4096, false, 92), 3);
    EXPECT_EQ(gemm_f8x8_split_k(512, 896, 4864, false, 92), 2);
    EXPECT_EQ(gemm_f8x8_split_k(512, 896, 4128, false, 92), 3);
    EXPECT_EQ(gemm_f8x8_split_k(512, 896, 4128, true, 92), 3);
    EXPECT_EQ(gemm_f8x8_split_k(128, 896, 4128, true, 92), 3);
    EXPECT_EQ(gemm_f8x8_split_k(1, 151936, 4096, true, 92), 3);
    EXPECT_EQ(gemm_f8x8_split_k(128, 1536, 4096, true, 92), 2);
    EXPECT_EQ(gemm_f8x8_split_k(256, 896, 4864, false, 92), 2);
    EXPECT_EQ(gemm_f8x8_split_k(64, 896, 4864, true, 92), 2);
    EXPECT_EQ(gemm_f8x8_split_k(1, 4864, 896, false, 92), 1);
    EXPECT_EQ(gemm_f8x8_split_k(4096, 4096, 4096, false, 92), 1);
    // Dense fp16 split-K budget is SM-scaled too: slots=0 means 2*sm
    // (96 on b3's 48 SMs, 184 on L20's 92 SMs).
    EXPECT_EQ(gemm_f16_split_k(128, 4096, 4096, 0, 92), 5);
    EXPECT_EQ(gemm_f16_split_k(512, 4096, 4096, 0, 92), 4);
    EXPECT_EQ(gemm_f16_split_k(256, 4096, 4096, 0, 92), 2);
    EXPECT_EQ(gemm_f16_split_k(2048, 4096, 4096, 0, 92), 1);
    EXPECT_EQ(gemm_f16_split_k(512, 16384, 4096, 0, 92), 1);
    EXPECT_EQ(gemm_f16_split_k(512, 13824, 5120, 0, 92), 2);
    EXPECT_EQ(gemm_f16_split_k(128, 1024, 4096, 0, 92), 5);
    EXPECT_EQ(gemm_f16_split_k(384, 5120, 4096, 0, 92), 3);
    EXPECT_EQ(gemm_f16_split_k(640, 4096, 4096, 0, 92), 1);
    EXPECT_EQ(gemm_f16_split_k(128, 151936, 4096, 0, 92), 2);
    EXPECT_EQ(gemm_f16_split_k(128, 32768, 2048, 0, 92), 2);
    EXPECT_EQ(gemm_f16_split_k(1024, 4096, 4096, 0, 92), 2);
    EXPECT_EQ(gemm_f16_split_k(4096, 4096, 4096, 0, 92), 1);
    for (int M : {1, 128, 512, 2048})
        for (int N : {128, 896, 4096})
            for (int K : {512, 896, 4096}) {
                EXPECT_TRUE(gemm_f16_eligible(
                    M, N, K, gemm_f8x8_split_k(M, N, K, false), 64));
                EXPECT_TRUE(gemm_f16_eligible(
                    M, N, K, gemm_f8x8_split_k(M, N, K, true), 64));
            }
    // The 64-wide tile accepts N % 64 == 0 that the dense 128 tile refuses,
    // and still refuses a 32 remainder.
    EXPECT_TRUE(gemm_f16_eligible(128, 64, 32, 1, 64));
    EXPECT_FALSE(gemm_f16_eligible(128, 32, 32, 1, 64));
    EXPECT_FALSE(gemm_f16_eligible(128, 64, 32, 1, 128));

    // Split-K workspace layout: counter prefix for every arm, plus the fp32
    // accumulation plane for the quantized arms (byte / nibble / int8xint8).
    // The kernel computes the plane base as Ws + gridDim.x * gridDim.y floats,
    // i.e. right after ceil(M/128)*(N/tile_n) counters, so the byte formula
    // must equal tiles*4 + M*N*4 and the dense one must stay counters-only.
    using vkop::cuda::gemm_f16_ws_bytes;
    EXPECT_EQ(gemm_f16_ws_bytes(256, 256, 1, true), 0u);
    EXPECT_EQ(gemm_f16_ws_bytes(256, 256, 1, false), 0u);
    EXPECT_EQ(gemm_f16_ws_bytes(256, 256, 2, false), 2u * 2u * 4u);
    EXPECT_EQ(gemm_f16_ws_bytes(256, 256, 2, true),
              2u * 2u * 4u + (size_t)256 * 256 * 4u);
    // An M tail rounds the counter rows up; the plane stays M*N.
    EXPECT_EQ(gemm_f16_ws_bytes(129, 256, 3, false), 2u * 2u * 4u);
    EXPECT_EQ(gemm_f16_ws_bytes(129, 256, 3, true),
              2u * 2u * 4u + (size_t)129 * 256 * 4u);
    // The 64-wide fp8 tile doubles the counter columns.
    EXPECT_EQ(gemm_f16_ws_bytes(129, 256, 3, true, 64),
              2u * 4u * 4u + (size_t)129 * 256 * 4u);
    // The 64x64 fp8 geometry also halves the row tile: ceil(129/64) = 3.
    EXPECT_EQ(gemm_f16_ws_bytes(129, 256, 3, true, 64, 64),
              3u * 4u * 4u + (size_t)129 * 256 * 4u);

    // The dtype selector is a matched-triple choice, not a geometry: the
    // eligibility contract above is identical for fp16 and bf16 (same tile).
    // A default-constructed GemmF16 must mean fp16 -- the route builds one and
    // fills only what it needs, so a reordered enum would silently send a bf16
    // operand read down the fp16 kernel. The byte dtypes (kS8/kE4M3/kE5M2)
    // share the same 128x128x32 geometry but take a per-column scale and stage
    // B as raw bytes; kNvfp4 takes the two-level table and stages packed
    // nibbles. All their enum values are pinned too (the module's function
    // table is indexed by them, so a new member MUST be appended, not inserted).
    vkop::cuda::GemmF16 g;
    EXPECT_EQ(g.dtype, vkop::cuda::GemmDType::kF16);
    EXPECT_EQ(static_cast<int>(vkop::cuda::GemmDType::kF16), 0);
    EXPECT_EQ(static_cast<int>(vkop::cuda::GemmDType::kBF16), 1);
    EXPECT_EQ(static_cast<int>(vkop::cuda::GemmDType::kS8), 2);
    EXPECT_EQ(static_cast<int>(vkop::cuda::GemmDType::kE4M3), 3);
    EXPECT_EQ(static_cast<int>(vkop::cuda::GemmDType::kE5M2), 4);
    EXPECT_EQ(static_cast<int>(vkop::cuda::GemmDType::kNvfp4), 5);
    EXPECT_EQ(static_cast<int>(vkop::cuda::GemmDType::kInt4), 6);
    EXPECT_EQ(static_cast<int>(vkop::cuda::GemmDType::kUint4), 7);
    EXPECT_EQ(static_cast<int>(vkop::cuda::GemmDType::kNf4), 8);
    // kS8xS8 must be APPENDED after the arms the gemm_nv table is indexed by:
    // it has its own entry (s8x8_nv) and gemm_handle() diverts it before the
    // table index, so a value of 9 is legal but inserting it anywhere earlier
    // would shift a table slot.
    EXPECT_EQ(static_cast<int>(vkop::cuda::GemmDType::kS8xS8), 9);
    // fp8 x fp8 appended after it for the same reason (own entries, diverted
    // before the gemm_nv table index in gemm_handle()).
    EXPECT_EQ(static_cast<int>(vkop::cuda::GemmDType::kE4M3xE4M3), 10);
    EXPECT_EQ(static_cast<int>(vkop::cuda::GemmDType::kE5M2xE5M2), 11);
    // A default-constructed GemmF16 carries no scale pointers and no group.
    EXPECT_EQ(g.scale, 0u);
    EXPECT_EQ(g.gscale, 0u);
    EXPECT_EQ(g.group, 0);
    // The activation scale is neutral until an int8 x int8 node sets it.
    EXPECT_EQ(g.a_scale, 1.0f);
    // B is [K, N] unless the caller asks for the [N, K] arm explicitly.
    EXPECT_FALSE(g.trans_b);
}

// The tcgen05 (Blackwell UMMA) route's two host-side gates. Both are pure
// arithmetic -- no device, no libcuda -- so they run everywhere, and both are
// things whose drift is invisible: the eligibility gate disagreeing with the
// kernel would skip tiles (wrong answer, no error), and the swizzle disagreeing
// with the kernel's own divisibility guard only costs throughput.
// The sm_90a TMA + wgmma route's pure gates: eligibility (TMA strides only
// require 8-element alignment; no tile-multiple M/N/K tail), tile choice and
// launch geometry. Drift here would either refuse eligible shapes or launch a
// tile whose dynamic smem the kernel refuses.
TEST(MatMulTest, CudaBridgeWgmmaGates) {
    using namespace vkop::cuda;
    EXPECT_TRUE(gemm_wgmma_eligible(1, 8, 8));
    EXPECT_TRUE(gemm_wgmma_eligible(17, 200, 80));
    EXPECT_TRUE(gemm_wgmma_eligible(128, 4096, 4096));
    EXPECT_TRUE(gemm_wgmma_eligible(4096, 151936, 2048));
    EXPECT_FALSE(gemm_wgmma_eligible(9, 8, 12));   // K % 8 != 0
    EXPECT_FALSE(gemm_wgmma_eligible(8, 10, 8));   // N % 8 != 0
    EXPECT_FALSE(gemm_wgmma_eligible(0, 8, 8));
    EXPECT_FALSE(gemm_wgmma_eligible(8, 0, 8));
    EXPECT_FALSE(gemm_wgmma_eligible(8, 8, 0));
    // Tiles: wave-cost model fitted on H20 (see gemm_wgmma_tile). 64x64 on
    // small/narrow waves and large M with moderate N; 64x128 on narrow waves
    // with wide N (64x15104: 42.8 vs 51.1 us); 128x128 on wide N at larger M.
    EXPECT_EQ(gemm_wgmma_tile(16, 2048, 2048), 0);
    EXPECT_EQ(gemm_wgmma_tile(64, 151936, 2048), 1);
    EXPECT_EQ(gemm_wgmma_tile(64, 65536, 2048), 1); // model tie -> larger tile
    EXPECT_EQ(gemm_wgmma_tile(64, 15104, 2048), 1);
    EXPECT_EQ(gemm_wgmma_tile(128, 4096, 4096), 0);
    EXPECT_EQ(gemm_wgmma_tile(192, 12288, 2048), 1);
    EXPECT_EQ(gemm_wgmma_tile(256, 151936, 2048), 2);
    EXPECT_EQ(gemm_wgmma_tile(256, 12288, 2048), 1);
    EXPECT_EQ(gemm_wgmma_tile(384, 2048, 2048), 0);
    EXPECT_EQ(gemm_wgmma_tile(512, 4096, 4096), 0);
    EXPECT_EQ(gemm_wgmma_tile(4096, 151936, 2048), 2);
    EXPECT_EQ(gemm_wgmma_tile(4096, 4096, 4096), 0);
    // Smem must cover the kernel's kSmemFor: 3 stages + epilogue + 4 KiB.
    EXPECT_GE(gemm_wgmma_smem(0), 3 * (64 * 64 + 64 * 64) * 2 + 64 * 64 * 2);
    EXPECT_GE(gemm_wgmma_smem(1), 3 * (64 * 64 + 128 * 64) * 2 + 2 * 64 * 64 * 2);
    EXPECT_GE(gemm_wgmma_smem(2),
              3 * (128 * 64 + 128 * 64) * 2 + 4 * 64 * 64 * 2);
    // Persistent grid is capped by occupancy (3/2/1 CTAs per SM) and by tiles.
    EXPECT_EQ(gemm_wgmma_grid(1, 8, 8, 78), 1);
    EXPECT_EQ(gemm_wgmma_grid(16, 2048, 2048, 78), 32);
    EXPECT_EQ(gemm_wgmma_grid(64, 151936, 2048, 78), 156);
    EXPECT_EQ(gemm_wgmma_grid(256, 151936, 2048, 78), 78);
    EXPECT_EQ(gemm_wgmma_grid(4096, 4096, 4096, 78), 234);
    EXPECT_EQ(gemm_wgmma_threads(0), 160);
    EXPECT_EQ(gemm_wgmma_threads(1), 160);
    EXPECT_EQ(gemm_wgmma_threads(2), 288);
    // No bridge here means the entry points decline; nothing throws.
    EXPECT_FALSE(wgmma_available(nullptr));
    EXPECT_FALSE(gemm_wgmma(nullptr, GemmF16{}));
}

// Small-M transposed tile gates: the shape rule (M<=32 always, M 33..64 only
// narrow N with K>=2048), MP by M, and the atomic-plane split-K schedule.
// These must agree with gemm_wgmma.cu's entries (MP 8/16/32) and smem.
TEST(MatMulTest, CudaBridgeWgmmaSmallGates) {
    using namespace vkop::cuda;
    // M<=32 wins every shape; M 33..64 only narrow N with K>=2048.
    EXPECT_TRUE(gemm_wgmma_small(9, 1024, 2048));
    EXPECT_TRUE(gemm_wgmma_small(16, 151936, 2048));
    EXPECT_TRUE(gemm_wgmma_small(32, 4096, 4096));
    EXPECT_TRUE(gemm_wgmma_small(48, 1024, 2048));
    EXPECT_TRUE(gemm_wgmma_small(64, 2048, 6144));
    EXPECT_FALSE(gemm_wgmma_small(64, 8192, 2048));
    EXPECT_FALSE(gemm_wgmma_small(48, 2048, 1024));
    EXPECT_FALSE(gemm_wgmma_small(65, 1024, 2048));
    EXPECT_FALSE(gemm_wgmma_small(16, 1024, 0));
    // MP: 8 / 16 / 32 by M.
    EXPECT_EQ(gemm_wgmma_small_mp(1), 8);
    EXPECT_EQ(gemm_wgmma_small_mp(8), 8);
    EXPECT_EQ(gemm_wgmma_small_mp(9), 16);
    EXPECT_EQ(gemm_wgmma_small_mp(16), 16);
    EXPECT_EQ(gemm_wgmma_small_mp(17), 32);
    EXPECT_EQ(gemm_wgmma_small_mp(64), 32);
    // Split-K schedule fitted on the atomic-plane sweep.
    EXPECT_EQ(gemm_wgmma_small_ks(16, 8192, 2048), 1);
    EXPECT_EQ(gemm_wgmma_small_ks(16, 151936, 2048), 1);
    EXPECT_EQ(gemm_wgmma_small_ks(16, 4096, 4096), 4);
    EXPECT_EQ(gemm_wgmma_small_ks(16, 1024, 2048), 8);
    EXPECT_EQ(gemm_wgmma_small_ks(16, 2048, 6144), 8);
    EXPECT_EQ(gemm_wgmma_small_ks(48, 2048, 6144), 4);
    EXPECT_EQ(gemm_wgmma_small_ks(64, 1024, 2048), 8);
    // Clamped to >= 4 K stages (BK=64) per split and <= 8.
    EXPECT_EQ(gemm_wgmma_small_ks(16, 1024, 512), 2); // 8 chunks -> ks 2
    EXPECT_EQ(gemm_wgmma_small_ks(16, 1024, 128), 1); // 2 chunks -> ks 1
    EXPECT_EQ(gemm_wgmma_small_ks(16, 1024, 64), 1);
    // Smem covers 4 stages + epilogue + 1 KiB; occupancy table 5/5/4.
    for (int mp : {8, 16, 32}) {
        EXPECT_GE(gemm_wgmma_small_smem(mp),
                  4 * (64 * 64 + mp * 64) * 2 + mp * 64 * 2);
    }
    EXPECT_EQ(gemm_wgmma_small_occ(8), 5);
    EXPECT_EQ(gemm_wgmma_small_occ(16), 5);
    EXPECT_EQ(gemm_wgmma_small_occ(32), 4);
    // Output tiles: 64 N cols x MP M rows.
    EXPECT_EQ(gemm_wgmma_small_tiles(16, 1024, 16), 16);
    EXPECT_EQ(gemm_wgmma_small_tiles(16, 1024, 8), 32);
    EXPECT_EQ(gemm_wgmma_small_tiles(48, 1024, 32), 32);
}

TEST(MatMulTest, CudaBridgeTcgen05Gates) {
    using vkop::cuda::gemm_tcgen05_eligible;
    // 256x256 output tile, 64-deep K stage, no tail path, no split-K.
    EXPECT_TRUE(gemm_tcgen05_eligible(256, 256, 64));
    EXPECT_TRUE(gemm_tcgen05_eligible(4096, 4096, 4096));
    EXPECT_TRUE(gemm_tcgen05_eligible(2048, 2048, 2048));
    EXPECT_TRUE(gemm_tcgen05_eligible(512, 512, 512));
    EXPECT_TRUE(gemm_tcgen05_eligible(256, 512, 512));
    // No M tail (unlike the cp.async arm, whose kernel masks rows): the
    // persistent cluster assignment assumes an exact tile grid.
    EXPECT_FALSE(gemm_tcgen05_eligible(255, 256, 64));
    EXPECT_FALSE(gemm_tcgen05_eligible(128, 128, 128));
    // N and K have no remainder path either.
    EXPECT_FALSE(gemm_tcgen05_eligible(256, 300, 64));
    EXPECT_FALSE(gemm_tcgen05_eligible(256, 256, 32));
    EXPECT_FALSE(gemm_tcgen05_eligible(0, 256, 64));
    EXPECT_FALSE(gemm_tcgen05_eligible(256, 0, 64));
    EXPECT_FALSE(gemm_tcgen05_eligible(256, 256, 0));

    using vkop::cuda::tcgen05_l2_swizzle;
    // Band raster encoding: <0 N-band width, >=1000 M-band height, 0 row-major.
    // Measured on Thor 2026-12-18 (16 MiB L2, 6 clusters).
    EXPECT_EQ(tcgen05_l2_swizzle(1024, 1024, 1024), 0);       // small square: row-major
    EXPECT_EQ(tcgen05_l2_swizzle(2048, 2048, 2048), 0);       // T=64, slab 1 MiB
    EXPECT_EQ(tcgen05_l2_swizzle(4096, 4096, 4096), -4);      // square N-band W=4
    EXPECT_EQ(tcgen05_l2_swizzle(8192, 8192, 8192), 1003);    // deep K M-band W=3
    EXPECT_EQ(tcgen05_l2_swizzle(6144, 6144, 6144), 1003);
    EXPECT_EQ(tcgen05_l2_swizzle(512, 512, 4096), 0);         // gM=gN=2, T=4
    EXPECT_EQ(tcgen05_l2_swizzle(256, 256, 4096), 0);         // one tile
    EXPECT_EQ(tcgen05_l2_swizzle(1024, 4096, 4096), 1004);    // wide, gM=4
    EXPECT_EQ(tcgen05_l2_swizzle(2560, 3072, 4096), -4);      // wide 10x12: N-band
    EXPECT_EQ(tcgen05_l2_swizzle(4096, 1024, 4096), -4);      // tall: N-band
    EXPECT_EQ(tcgen05_l2_swizzle(4096, 12288, 2048), 1004);   // very wide, K=2048
    EXPECT_EQ(tcgen05_l2_swizzle(512, 4096, 4096), 1002);     // wide, W>gM clamps
    EXPECT_EQ(tcgen05_l2_swizzle(256, 256, 4096), 0);
    // Whatever it returns must be in the kernel's encoding: 0, a negative width
    // that fits the N tile count, or 1000 + a height that fits the M tile count.
    const int shapes[][3] = {{1024, 1024, 1024}, {2048, 2048, 2048},
                             {4096, 4096, 4096}, {8192, 8192, 8192},
                             {512, 512, 4096},   {256, 256, 4096},
                             {768, 768, 4096},   {1280, 1280, 8192},
                             {1024, 4096, 4096}, {4096, 1024, 4096},
                             {2560, 3072, 4096}, {4096, 12288, 2048}};
    for (const auto &s : shapes) {
        const int G = tcgen05_l2_swizzle(s[0], s[1], s[2]);
        if (G == 0)
            continue;
        if (G < 0) {
            const int w = -G;
            ASSERT_GE(w, 1) << "N-band width must be >= 1";
            EXPECT_LE(w, s[1] / 256) << "N-band wider than the N tile grid";
        } else {
            ASSERT_GE(G, 1000) << "only 0, N-band (<0), or M-band (>=1000)";
            const int h = G - 1000;
            ASSERT_GE(h, 1) << "M-band height must be >= 1";
            EXPECT_LE(h, s[0] / 256) << "M-band taller than the M tile grid";
        }
    }

    using vkop::cuda::tcgen05_clusters_for;
    // 6 clusters beats 7 on most Thor shapes; 7 stays for gN <= 2 or a very
    // wide grid (gN >= 8*gM).
    EXPECT_EQ(tcgen05_clusters_for(4096, 4096, 4096, 7), 6);   // T=256
    EXPECT_EQ(tcgen05_clusters_for(2048, 2048, 2048, 7), 6);   // T=64
    EXPECT_EQ(tcgen05_clusters_for(8192, 8192, 8192, 7), 6);   // T=1024
    EXPECT_EQ(tcgen05_clusters_for(1792, 512, 2048, 7), 7);    // g=(7,2): narrow N
    EXPECT_EQ(tcgen05_clusters_for(1024, 8192, 2048, 7), 7);   // g=(4,32) gN=8*gM
    EXPECT_EQ(tcgen05_clusters_for(2048, 8192, 2048, 7), 6);   // g=(8,32) 4x
    EXPECT_EQ(tcgen05_clusters_for(512, 512, 512, 7), 4);      // T=4 < 7
    EXPECT_EQ(tcgen05_clusters_for(256, 256, 4096, 7), 1);     // T=1
    EXPECT_EQ(tcgen05_clusters_for(4096, 4096, 4096, 4), 4);   // smaller device
    for (int maxc = 1; maxc <= 7; ++maxc) {
        const int c = tcgen05_clusters_for(4096, 4096, 4096, maxc);
        ASSERT_GE(c, 1);
        EXPECT_LE(c, maxc);
    }
}

// The CUDA decode-attention host gate and split plan. Both are pure arithmetic,
// so they run on every device, and both are things whose drift is invisible in
// the output: `attn_decode_eligible` disagreeing with the kernel reads another
// GQA group's Q/K (wrong answer, no error), and `attn_decode_splits` disagreeing
// with the caller writes partials into a buffer sized for a different count.
TEST(MatMulTest, CudaAttnDecodeGates) {
    using vkop::cuda::attn_decode_eligible;
    using vkop::cuda::attn_decode_splits;
    // No device, or a device without the extension: refuse, never throw.
    EXPECT_FALSE(attn_decode_eligible(nullptr, 16, 8, 4096, 128));

    // The split plan fills the device two blocks per SM (measured: one block
    // per SM stalls on every memory wait, four buys nothing over two), and it
    // never cuts a slice below 2*ATTN_WARPS = 16 rows.
    const int sms = 48, warps = 8;
    // Hkv*splits should be about 2*sms workgroups.
    const int want_blocks = 2 * sms;
    for (int Hkv : {1, 2, 4, 8, 16, 32, 64}) {
        for (int L : {16, 17, 64, 512, 1024, 2048, 4096, 8192, 32768}) {
            const int sp = attn_decode_splits(Hkv, L, sms);
            EXPECT_GE(sp, 1) << "Hkv=" << Hkv << " L=" << L;
            EXPECT_LE(Hkv * sp, want_blocks + Hkv - 1)
                << "Hkv=" << Hkv << " L=" << L << " overfills the device";
            // Never a slice shorter than the kernel's row stride.
            if (L / (warps * 2) >= 1) {
                EXPECT_LE(sp, L / (warps * 2));
            }
        }
    }
    // The exact answers the production shapes get: b3's Hkv=8, so 96/8 = 12.
    EXPECT_EQ(attn_decode_splits(8, 4096, sms), 12);
    EXPECT_EQ(attn_decode_splits(8, 8192, sms), 12);
    // Short histories clamp, because a slice under 16 rows idles every warp.
    EXPECT_EQ(attn_decode_splits(8, 128, sms), 8);   // 128/16 = 8 < 12
    EXPECT_EQ(attn_decode_splits(8, 64, sms), 4);    // 64/16 = 4
    EXPECT_EQ(attn_decode_splits(8, 15, sms), 1);    // below one stride
    // Degenerate arguments fall back to one slice rather than dividing by zero.
    EXPECT_EQ(attn_decode_splits(0, 4096, sms), 1);
    EXPECT_EQ(attn_decode_splits(8, 0, sms), 1);
    EXPECT_EQ(attn_decode_splits(8, 4096, 0), 1);

    // Flash split plan: one block per SM, never a slice below four BC=64
    // tiles (256 rows). A flash block already owns BR=64 query rows, so its
    // grid is Hkv*tiles rather than Hkv*rows.
    using vkop::cuda::attn_flash_splits;
    EXPECT_EQ(attn_flash_splits(8, 4096, sms), 6);
    EXPECT_EQ(attn_flash_splits(8, 2048, sms), 6);
    EXPECT_EQ(attn_flash_splits(8, 512, sms), 2);
    EXPECT_EQ(attn_flash_splits(8, 130, sms), 1);
    EXPECT_EQ(attn_flash_splits(16, 4096, sms), 3);
    EXPECT_EQ(attn_flash_splits(64, 4096, sms), 1);
    EXPECT_EQ(attn_flash_splits(0, 4096, sms), 1);
    EXPECT_EQ(attn_flash_splits(8, 0, sms), 1);
    EXPECT_EQ(attn_flash_splits(8, 4096, 0), 1);

    // The kernel's one supported geometry. D=128 and rep=2 are compiled in
    // (VKOP_CUDA_ATTN_REP), so a shape outside them must be refused here --
    // the kernel has no runtime check and would read the wrong head.
    EXPECT_FALSE(attn_decode_eligible(nullptr, 15, 8, 4096, 128));
}
