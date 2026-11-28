// MoeGateUp / MoeDown (ops/MoeFFN.hpp) against a torch reference.
//
// Shapes are chosen to hit the kernels' edges: H and I that are not multiples
// of the 32-lane stride or the 4-row band (tail lanes and tail rows), one
// token (decode) and many (prefill), top_k from 1 to 4, and routing that
// picks distinct experts per token in arbitrary order, so a kernel that
// ignored the ids, read slot s as expert s, or swapped the gate and up halves
// of the fused [E, 2I, H] pool would be caught. Each op is checked on its own
// (MoeDown is fed the reference h), fp32 and fp16.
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

    static std::shared_ptr<Tensor<int>> id_tensor(const torch::Tensor &ids) {
        std::vector<int> shape(ids.sizes().begin(), ids.sizes().end());
        auto out = std::make_shared<Tensor<int>>(shape);
        auto c = ids.contiguous();
        std::vector<int> v(c.data_ptr<int>(), c.data_ptr<int>() + c.numel());
        out->fillToCPU(v);
        return out;
    }
};

template <typename T> bool gate_up_matches(const MoeShape &s) {
    MoeFfnCase<T> c("MoeGateUp");
    auto x = c.as_dev(torch::randn({s.tokens, s.hidden}));
    auto w = c.as_dev(torch::randn({s.experts, 2 * s.inter, s.hidden}) /
                      std::sqrt(static_cast<double>(s.hidden)));
    auto ids = routing(s);
    auto sel = w.index({ids.to(torch::kLong)});            // [T,K,2I,H]
    auto gu = torch::einsum("th,tknh->tkn", {x, sel});
    auto h = torch::silu(gu.slice(2, 0, s.inter)) * gu.slice(2, s.inter);
    return c.run_test({c.dev_tensor(x), MoeFfnCase<T>::id_tensor(ids),
                       c.dev_tensor(w)},
                      {c.dev_tensor(h)});
}

template <typename T> bool down_matches(const MoeShape &s) {
    MoeFfnCase<T> c("MoeDown");
    auto h = c.as_dev(torch::randn({s.tokens, s.top_k, s.inter}));
    auto rw = c.as_dev(torch::softmax(torch::randn({s.tokens, s.top_k}), 1));
    auto w = c.as_dev(torch::randn({s.experts, s.hidden, s.inter}) /
                      std::sqrt(static_cast<double>(s.inter)));
    auto ids = routing(s);
    auto sel = w.index({ids.to(torch::kLong)});            // [T,K,H,I]
    auto y = (torch::einsum("tki,tkhi->tkh", {h, sel}) * rw.unsqueeze(-1))
                 .sum(1);
    return c.run_test({c.dev_tensor(h), MoeFfnCase<T>::id_tensor(ids),
                       c.dev_tensor(rw), c.dev_tensor(w)},
                      {c.dev_tensor(y)});
}

const std::vector<MoeShape> kShapes = {
    {1, 2, 6, 96, 40},   // decode, tail lanes (96 % 32 == 0 but 40 % 32 != 0)
    {5, 4, 6, 100, 42},  // tails in both H and I, top-4
    {33, 1, 3, 64, 30},  // prefill, top-1, I not a multiple of the 4-row band
};

class MoeFfnTest : public ::testing::Test {
  protected:
    void SetUp() override {
        // Buffer-only ops: make the harness bind SSBOs, not images.
        setenv("VKOP_BUFFER_BACKEND", "1", 1);
        torch::manual_seed(7);
    }
};

TEST_F(MoeFfnTest, GateUpFp32) {
    for (const auto &s : kShapes) EXPECT_TRUE(gate_up_matches<float>(s));
}
TEST_F(MoeFfnTest, GateUpFp16) {
    for (const auto &s : kShapes) EXPECT_TRUE(gate_up_matches<uint16_t>(s));
}
TEST_F(MoeFfnTest, DownFp32) {
    for (const auto &s : kShapes) EXPECT_TRUE(down_matches<float>(s));
}
TEST_F(MoeFfnTest, DownFp16) {
    for (const auto &s : kShapes) EXPECT_TRUE(down_matches<uint16_t>(s));
}

} // namespace
