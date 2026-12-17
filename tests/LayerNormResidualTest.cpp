#include <cmath>
#include <memory>
#include <vector>

#include "setup.hpp"

#include "core/Tensor.hpp"
#include "include/logger.hpp"
#include "ops/LayerNorm.hpp"

using vkop::core::Tensor;
using vkop::tests::TestCase;

// The converter's fuse_skip_layernorm writes LayerNorm(x + skip, w, b) in two
// shapes:
//
//   post-norm (BERT):   one output, only the normalized values.
//   pre-norm (ViT):     two outputs [y, x + skip]; the sum is the block's
//                       residual stream, so WITHOUT it the Add's output has two
//                       consumers and the fold cannot fire at all.
//
// The second shape is what this file covers. Its failure mode is silent: the
// residual output is an ordinary tensor that the next block reads, so writing
// x instead of x + skip, or skipping the write (leaving the Add's old buffer
// in place), produces a graph that runs and answers wrongly.
namespace {

template <typename T>
struct Block {
    std::shared_ptr<Tensor<T>> x, skip, weight, bias;
    std::shared_ptr<Tensor<T>> y, sum;
};

// Reference in fp32 regardless of T, then rounded once -- the same contract the
// shader's fp16 build states (unpack to fp32, round on store).
template <typename T>
void fill_case(vkop::tests::TestCase<T> &tc, Block<T> &b,
               const std::vector<int> &shape, const std::vector<int> &norm,
               float eps, bool residual_out) {
    torch::manual_seed(7);
    const std::vector<int64_t> ishape(shape.begin(), shape.end());
    const std::vector<int64_t> nshape(norm.begin(), norm.end());
    const bool half = typeid(T) == typeid(uint16_t);
    auto conf = half ? torch::dtype(torch::kFloat16).device(torch::kCPU)
                     : torch::dtype(torch::kFloat32).device(torch::kCPU);

    auto tx = torch::randn(ishape, conf);
    auto tskip = torch::randn(ishape, conf);
    auto tw = torch::randn(nshape, conf);
    auto tb = torch::randn(nshape, conf);

    auto sum = tx.to(torch::kFloat32) + tskip.to(torch::kFloat32);
    auto y = torch::layer_norm(sum, nshape, tw.to(torch::kFloat32),
                               tb.to(torch::kFloat32), eps);

    b.x = std::make_shared<Tensor<T>>(shape);
    tc.fillTensorFromTorch(b.x, tx);
    b.skip = std::make_shared<Tensor<T>>(shape);
    tc.fillTensorFromTorch(b.skip, tskip);
    b.weight = std::make_shared<Tensor<T>>(norm);
    tc.fillTensorFromTorch(b.weight, tw);
    b.bias = std::make_shared<Tensor<T>>(norm);
    tc.fillTensorFromTorch(b.bias, tb);

    b.y = std::make_shared<Tensor<T>>(shape);
    tc.fillTensorFromTorch(b.y, (half ? y.to(torch::kFloat16) : y));
    if (residual_out) {
        b.sum = std::make_shared<Tensor<T>>(shape);
        tc.fillTensorFromTorch(b.sum, (half ? sum.to(torch::kFloat16) : sum));
    }
}

template <typename T>
bool run_case(const std::vector<int> &shape, const std::vector<int> &norm,
              bool residual_out) {
    const float eps = 1e-5f;
    TestCase<T> tc("LayerNorm");
    Block<T> b;
    fill_case<T>(tc, b, shape, norm, eps, residual_out);
    std::vector<std::shared_ptr<vkop::core::ITensor>> inputs = {
        b.x, b.weight, b.bias, b.skip};
    std::vector<std::shared_ptr<vkop::core::ITensor>> expects = {b.y};
    if (residual_out) {
        expects.push_back(b.sum);
    }
    const std::string ns = "[" + std::to_string(norm[0]) + "]";
    return tc.run_test(inputs, expects,
                       [eps, ns](std::unique_ptr<vkop::ops::Operator> &op) {
                           op->setAttribute({{"eps", std::to_string(eps)},
                                             {"normalized_shape", ns}});
                       });
}

} // namespace

TEST(LayerNormResidualTest, ResidualSumIsWrittenAlongsideTheNormalizedOutput) {
    // Multi-slice, so the per-slice base offset (base + i, base/2 for the fp16
    // packed word) is exercised -- a residual write that ignored `base` would
    // still pass a single-slice case.
    vkop::tests::ScopedBufferBackend buffer_backend;
    EXPECT_TRUE(run_case<float>({4, 4, 8}, {8}, /*residual_out=*/true))
        << "fp32, 2 outputs";
    EXPECT_TRUE(run_case<uint16_t>({4, 3, 8}, {8}, /*residual_out=*/true))
        << "fp16, 2 outputs (odd outer count)";
}

TEST(LayerNormResidualTest, SkipWithoutASecondOutputStillNormalizesTheSum) {
    // The post-norm shape: the sum is consumed only by the norm, so nothing may
    // be written back. Guards the has_skip path against a residual write that
    // fires unconditionally.
    vkop::tests::ScopedBufferBackend buffer_backend;
    EXPECT_TRUE(run_case<float>({2, 6}, {6}, /*residual_out=*/false))
        << "fp32, 1 output";
    EXPECT_TRUE(run_case<uint16_t>({2, 6}, {6}, /*residual_out=*/false))
        << "fp16, 1 output";
}

TEST(LayerNormResidualTest, ASecondOutputWithoutASkipIsRejected) {
    // The sum is x + skip; with no skip input the shader's skip binding aliases
    // x and would write 2x under the residual stream's name. The op must refuse
    // rather than produce a plausible wrong tensor.
    vkop::tests::ScopedBufferBackend buffer_backend;
    TestCase<float> tc("LayerNorm");
    Block<float> b;
    fill_case(tc, b, {2, 6}, {6}, 1e-5f, /*residual_out=*/true);

    EXPECT_THROW(tc.run_test({b.x, b.weight, b.bias}, {b.y, b.sum}),
                 std::runtime_error);
}
