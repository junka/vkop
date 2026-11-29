// MoeGateUp / MoeDown (ops/MoeFFN.hpp) against a torch reference.
//
// Shapes are chosen to hit the kernels' edges: H and I that are not multiples
// of the 32-lane stride or the 4-row band (tail lanes and tail rows), one
// token (decode) and many (prefill), top_k from 1 to 4, and routing that
// picks distinct experts per token in arbitrary order, so a kernel that
// ignored the ids, read slot s as expert s, or swapped the gate and up halves
// of the fused [E, 2I, H] pool would be caught. Each op is checked on its own
// (MoeDown is fed the reference h), fp32 and fp16, with a same-width pool and
// with an int8 pool plus per-row scales.
#include <cstdlib>
#include <memory>
#include <vector>

#include "core/Tensor.hpp"
#include "ops/OperatorFactory.hpp"
#include "ops/Ops.hpp"
#include "setup.hpp"

using vkop::core::Tensor;
using vkop::tests::TestCase;

namespace {

struct MoeShape {
    int tokens, top_k, experts, hidden, inter;
};

// Distinct expert ids per token, in random order.
torch::Tensor routing(const MoeShape &s) {
    std::vector<torch::Tensor> rows;
    for (int t = 0; t < s.tokens; ++t)
        rows.push_back(torch::randperm(s.experts).slice(0, 0, s.top_k));
    return torch::stack(rows).to(torch::kInt32);
}

template <typename T> class MoeFfnCase : public TestCase<T> {
  public:
    explicit MoeFfnCase(const char *op) : TestCase<T>(op) {}

    // Round through the test dtype so the reference sees what the GPU sees.
    torch::Tensor as_dev(const torch::Tensor &t) const {
        return t.to(this->getTorchConf().dtype()).to(torch::kFloat32);
    }

    std::shared_ptr<Tensor<T>> dev_tensor(const torch::Tensor &t) {
        std::vector<int> shape(t.sizes().begin(), t.sizes().end());
        auto out = std::make_shared<Tensor<T>>(shape);
        this->fillTensorFromTorch(out, t.to(this->getTorchConf().dtype()));
        return out;
    }

    // Per-row symmetric int8 (onnx2vkop moe_quant): codes and fp32 scales of
    // a [E, R, C] pool, plus the dequantized pool the reference must use.
    struct Int8Pool {
        std::shared_ptr<Tensor<int8_t>> codes;
        std::shared_ptr<Tensor<float>> scales;
        torch::Tensor dequant;
    };
    static Int8Pool int8_pool(const torch::Tensor &w) {
        auto scale = w.abs().amax(2) / 127.0;                    // [E, R]
        auto q = torch::round(w / scale.unsqueeze(2)).clamp(-127, 127);
        Int8Pool p;
        p.dequant = q * scale.unsqueeze(2);
        auto q8 = q.to(torch::kInt8).contiguous();
        std::vector<int> shape(w.sizes().begin(), w.sizes().end());
        p.codes = std::make_shared<Tensor<int8_t>>(shape);
        std::vector<int8_t> cv(q8.data_ptr<int8_t>(),
                               q8.data_ptr<int8_t>() + q8.numel());
        p.codes->fillToCPU(cv);
        auto sc = scale.to(torch::kFloat32).contiguous();
        p.scales = std::make_shared<Tensor<float>>(
            std::vector<int>{shape[0], shape[1]});
        std::vector<float> sv(sc.data_ptr<float>(),
                              sc.data_ptr<float>() + sc.numel());
        p.scales->fillToCPU(sv);
        return p;
    }

    static std::shared_ptr<Tensor<int>> id_tensor(const torch::Tensor &ids) {
        std::vector<int> shape(ids.sizes().begin(), ids.sizes().end());
        auto out = std::make_shared<Tensor<int>>(shape);
        auto c = ids.contiguous();
        std::vector<int> v(c.data_ptr<int>(), c.data_ptr<int>() + c.numel());
        out->fillToCPU(v);
        return out;
    }
};

template <typename T> bool gate_up_matches(const MoeShape &s, bool int8) {
    MoeFfnCase<T> c("MoeGateUp");
    auto x = c.as_dev(torch::randn({s.tokens, s.hidden}));
    auto w = c.as_dev(torch::randn({s.experts, 2 * s.inter, s.hidden}) /
                      std::sqrt(static_cast<double>(s.hidden)));
    auto ids = routing(s);
    std::vector<std::shared_ptr<vkop::core::ITensor>> in{
        c.dev_tensor(x), MoeFfnCase<T>::id_tensor(ids)};
    if (int8) {
        auto p = MoeFfnCase<T>::int8_pool(w);
        w = p.dequant;
        in.push_back(p.codes);
        in.push_back(p.scales);
    } else {
        in.push_back(c.dev_tensor(w));
    }
    auto sel = w.index({ids.to(torch::kLong)});            // [T,K,2I,H]
    auto gu = torch::einsum("th,tknh->tkn", {x, sel});
    auto h = torch::silu(gu.slice(2, 0, s.inter)) * gu.slice(2, s.inter);
    return c.run_test(in, {c.dev_tensor(h)});
}

template <typename T> bool down_matches(const MoeShape &s, bool int8) {
    MoeFfnCase<T> c("MoeDown");
    auto h = c.as_dev(torch::randn({s.tokens, s.top_k, s.inter}));
    auto rw = c.as_dev(torch::softmax(torch::randn({s.tokens, s.top_k}), 1));
    auto w = c.as_dev(torch::randn({s.experts, s.hidden, s.inter}) /
                      std::sqrt(static_cast<double>(s.inter)));
    auto ids = routing(s);
    std::vector<std::shared_ptr<vkop::core::ITensor>> in{
        c.dev_tensor(h), MoeFfnCase<T>::id_tensor(ids), c.dev_tensor(rw)};
    if (int8) {
        auto p = MoeFfnCase<T>::int8_pool(w);
        w = p.dequant;
        in.push_back(p.codes);
        in.push_back(p.scales);
    } else {
        in.push_back(c.dev_tensor(w));
    }
    auto sel = w.index({ids.to(torch::kLong)});            // [T,K,H,I]
    auto y = (torch::einsum("tki,tkhi->tkh", {h, sel}) * rw.unsqueeze(-1))
                 .sum(1);
    return c.run_test(in, {c.dev_tensor(y)});
}

const std::vector<MoeShape> kShapes = {
    {1, 2, 6, 96, 40},   // decode, tail lanes (96 % 32 == 0 but 40 % 32 != 0)
    {5, 4, 6, 100, 42},  // tails in both H and I, top-4
    {33, 1, 3, 64, 30},  // top-1, I not a multiple of the 8-row band
    {70, 4, 7, 72, 50},  // 280 rows: several full + partial 32-row tiles per
                         // expert, and H / I tails inside a 32x32 tile
    {3, 2, 40, 64, 32},  // more experts than rows: most experts get none
    {2, 2, 4, 67, 33},   // odd H and I: the decode GEMV's per-element walk
                         // (rows not word-aligned for any pool format)
    // coop8-eligible (gate_up N = 2I % 64 and K = H % 16; down N = H % 64,
    // K = I % 16), so the Apple grouped GEMM runs on these:
    {40, 4, 9, 128, 64},   // 160 rows: partial 64-row tiles per expert
    {130, 2, 5, 64, 96},   // H = one 64-column tile; I = 96 (3 x 32 pairs)
};

// Every execution path for every shape: the decode GEMV (forced by a
// threshold no shape reaches), the SIMT grouped GEMM (threshold 1,
// VKOP_MOE_COOP8=0) and the coop8 grouped GEMM with 64- and 32-row tiles
// (threshold 1; taken on Apple for the eligible shapes, else the same SIMT
// kernel), so none is only exercised by the shapes that happen to cross the
// defaults.
struct Path {
    const char *min_t;
    const char *coop8;
    const char *rows;
};
const Path kPaths[] = {{"100000", "1", "64"},
                       {"1", "0", "64"},
                       {"1", "1", "64"},
                       {"1", "1", "32"}};

class MoeFfnTest : public ::testing::Test {
  protected:
    void SetUp() override {
        // Buffer-only ops: make the harness bind SSBOs, not images.
        setenv("VKOP_BUFFER_BACKEND", "1", 1);
        torch::manual_seed(7);
    }
    void TearDown() override {
        unsetenv("VKOP_MOE_GROUPED_MIN_T");
        unsetenv("VKOP_MOE_COOP8");
        unsetenv("VKOP_MOE_COOP8_ROWS");
    }
};

#define FOR_EACH_PATH_AND_SHAPE(body)                                      \
    for (const Path &path : kPaths) {                                      \
        setenv("VKOP_MOE_GROUPED_MIN_T", path.min_t, 1);                   \
        setenv("VKOP_MOE_COOP8", path.coop8, 1);                           \
        setenv("VKOP_MOE_COOP8_ROWS", path.rows, 1);                       \
        for (const auto &s : kShapes) {                                    \
            SCOPED_TRACE(std::string("grouped_min_t=") + path.min_t +      \
                         " coop8=" + path.coop8 + "/" + path.rows +        \
                         " T=" + std::to_string(s.tokens) +                \
                         " K=" + std::to_string(s.top_k));                 \
            body;                                                          \
        }                                                                  \
    }

TEST_F(MoeFfnTest, GateUpFp32) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(gate_up_matches<float>(s, false)));
}
TEST_F(MoeFfnTest, GateUpFp16) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(gate_up_matches<uint16_t>(s, false)));
}
TEST_F(MoeFfnTest, DownFp32) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(down_matches<float>(s, false)));
}
TEST_F(MoeFfnTest, DownFp16) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(down_matches<uint16_t>(s, false)));
}
// int8 pools (per-row codes + fp32 scales) against the DEQUANTIZED pool, so
// the tolerance is the kernel's, not the quantizer's. The odd row widths put
// rows at byte offsets that are not word aligned.
TEST_F(MoeFfnTest, GateUpInt8PoolFp32) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(gate_up_matches<float>(s, true)));
}
TEST_F(MoeFfnTest, GateUpInt8PoolFp16) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(gate_up_matches<uint16_t>(s, true)));
}
TEST_F(MoeFfnTest, DownInt8PoolFp32) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(down_matches<float>(s, true)));
}
TEST_F(MoeFfnTest, DownInt8PoolFp16) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(down_matches<uint16_t>(s, true)));
}

} // namespace
