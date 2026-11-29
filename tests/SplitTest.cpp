#include <cstdint>
#include <vector>

#include "setup.hpp"
#include "core/Tensor.hpp"
#include "include/logger.hpp"
#include "ops/Split.hpp"

using vkop::core::Tensor;
using vkop::tests::TestCase;
using vkop::ops::Split;

namespace {
#ifdef CPP_REF
void split_cpu(const std::shared_ptr<Tensor<float>>& input,
               const std::vector<std::shared_ptr<Tensor<float>>>& outputs,
               const std::vector<int64_t>& split_shape,
               int axis) {
    auto input_shape = input->getShape();
    size_t rank = input_shape.size();

    assert(axis >= 0 && static_cast<size_t>(axis) < rank);
    assert(outputs.size() == split_shape.size());

    int64_t total_split = 0;
    for (int64_t s : split_shape) {
        total_split += s;
    }
    assert(total_split == input_shape[axis]);

    size_t num_outputs = outputs.size();

    int64_t outer_size = 1;
    for (int i = 0; i < axis; ++i) {
        outer_size *= input_shape[i];
    }

    int64_t inner_size = 1;
    for (size_t i = axis + 1; i < rank; ++i) {
        inner_size *= input_shape[i];
    }

    int64_t input_axis_size = input_shape[axis];
    int64_t offset = 0;

    for (size_t i = 0; i < num_outputs; ++i) {
        int64_t slice_size = split_shape[i];
        const auto& output = outputs[i];

        for (int64_t outer = 0; outer < outer_size; ++outer) {
             for (int64_t j = 0; j < slice_size; ++j) {
                for (int64_t inner = 0; inner < inner_size; ++inner) {
                    int64_t out_index = (outer * (slice_size * inner_size)) + (j * inner_size) + inner;
                    int64_t in_index  = (outer * (input_axis_size * inner_size)) + ((offset + j) * inner_size) + inner;
                    (*output)[out_index] = (*input)[in_index];
                }
            }
        }

        offset += slice_size;
    }
}
#endif

template <typename T>
class SplitTest : public TestCase<T> {
public:
    std::vector<int> input_shape_;
    int axis_ = 2;
    std::unordered_map<std::string, std::string> attributes;

    std::vector<int64_t> split_shape;

    std::shared_ptr<Tensor<T>> input;
    std::shared_ptr<Tensor<int64_t>> split_;
    std::vector<std::shared_ptr<Tensor<T>>> outputs;

    SplitTest(std::vector<int> &shape, int axis, const std::vector<int64_t> &splits):TestCase<T>("Split"), input_shape_(shape), axis_(axis), split_shape(splits) {
        attributes["axis"] = std::to_string(axis_);

        initTestdata();
    }

    ~SplitTest() {
        outputs.clear();
    }
private:
    void initTestdata()
    {
        torch::manual_seed(42);
        std::vector<int64_t> inshape(input_shape_.begin(), input_shape_.end());
        auto torch_input = torch::randn(inshape, this->getTorchConf());
        input = std::make_shared<Tensor<T>>(input_shape_);
        this->fillTensorFromTorch(input, torch_input);

        split_ = std::make_shared<Tensor<int64_t>>(split_shape.size());
        split_->fillToCPU(split_shape);
        auto torch_outputs = torch::split_with_sizes(torch_input, split_shape, axis_);
        std::cout << torch_input << std::endl;
        int num_outputs = split_shape.size();
        std::vector<int> shapes;
        for (int i = 0; i < num_outputs; i++) {
            auto shape = input_shape_;
            shape[axis_] = split_shape[i];
            auto output = std::make_shared<Tensor<T>>(shape);
            std::cout << torch_outputs[i] << std::endl;
            this->fillTensorFromTorch(output, torch_outputs[i]);
            outputs.push_back(output);
        }

        input->print_tensor();
        printf("=============================\n");
        for (auto &output : outputs) {
            output->print_tensor();
        }
    }
};
}

TEST(SplitTest, SplitComprehensiveTest) {
    const std::vector<std::tuple<std::vector<int>, int, std::vector<int64_t>>> test_cases = {
        {{8, 4, 8}, 2, {2, 6}},
        {{8, 4, 8}, 1, {1, 3}},
        {{1, 2, 8, 8}, 2, {5, 3}},
        {{1, 144, 8400}, 1, {80, 64}},
    };

    for (const auto &test_case : test_cases) {
        auto [input_shape, axis, split_shape] = test_case;
        LOG_INFO("Testing input shape: [%d, %d, %d], axis: %d, split shape: [%ld, %ld]", input_shape[0], input_shape[1], input_shape[2], axis, split_shape[0], split_shape[1]);
        LOG_INFO("Testing FP32");
        SplitTest<float> split_test(input_shape, axis, split_shape);
        const std::vector<std::shared_ptr<vkop::core::ITensor>> inputs = {
            split_test.input,
            split_test.split_,
        };
        std::vector<std::shared_ptr<vkop::core::ITensor>> outputs;
        outputs.reserve(split_test.outputs.size());
        for (auto &output : split_test.outputs) {
            outputs.push_back(output);
        };
        EXPECT_TRUE(split_test.run_test(inputs, outputs, [&split_test] (std::unique_ptr<vkop::ops::Operator> &op) {
            auto *split_op = dynamic_cast<Split *>(op.get());
            if (!split_op) {
                LOG_ERROR("Failed to cast operator to Split");
                return;
            }
            split_op->setAttribute(split_test.attributes);
        }));

        LOG_INFO("Testing FP16");        
        SplitTest<uint16_t> split_test1(input_shape, axis, split_shape);
        const std::vector<std::shared_ptr<vkop::core::ITensor>> inputs1 = {
            split_test1.input,
            split_test1.split_,
        };
        std::vector<std::shared_ptr<vkop::core::ITensor>> outputs1;
        outputs1.reserve(split_test1.outputs.size());
        for (auto &output : split_test1.outputs) {
            outputs1.push_back(output);
        };
        EXPECT_TRUE(split_test1.run_test(inputs1, outputs1, [&split_test1] (std::unique_ptr<vkop::ops::Operator> &op) {
            auto *split_op = dynamic_cast<Split *>(op.get());
            if (!split_op) {
                LOG_ERROR("Failed to cast operator to Split");
                return;
            }
            split_op->setAttribute(split_test1.attributes);
        }));
    }
}

// Zero-copy contiguous fast path. A Split along the OUTERMOST axis carves the
// input into contiguous blocks, so SplitBuffer binds the input's VkBuffer at
// each block's byte offset instead of dispatching split.comp. Every case above
// splits an inner axis, which interleaves the pieces and must stay a real
// gather; this is the fast-path guard. Correctness here also covers the
// borrowed view's byte-window readback (each output must read its own block,
// not the input's head).
TEST(SplitTest, SplitOuterAxisContiguousBuffer) {
    vkop::tests::ScopedBufferBackend buffer;
    std::vector<int> input_shape{8, 4, 8};
    int axis = 0;
    std::vector<int64_t> split_shape{2, 6};

    auto attrs_for = [](SplitTest<float> &t) {
        return [&t](std::unique_ptr<vkop::ops::Operator> &op) {
            auto *s = dynamic_cast<Split *>(op.get());
            ASSERT_NE(s, nullptr);
            s->setAttribute(t.attributes);
        };
    };

    LOG_INFO("Testing Split outer-axis fast path fp32");
    SplitTest<float> fp32(input_shape, axis, split_shape);
    std::vector<std::shared_ptr<vkop::core::ITensor>> out32(fp32.outputs.begin(),
                                                            fp32.outputs.end());
    EXPECT_TRUE(fp32.run_test({fp32.input, fp32.split_}, out32,
                              attrs_for(fp32)));

    LOG_INFO("Testing Split outer-axis fast path fp16");
    SplitTest<uint16_t> fp16(input_shape, axis, split_shape);
    std::vector<std::shared_ptr<vkop::core::ITensor>> out16(fp16.outputs.begin(),
                                                            fp16.outputs.end());
    auto attrs16 = [&fp16](std::unique_ptr<vkop::ops::Operator> &op) {
        auto *s = dynamic_cast<Split *>(op.get());
        ASSERT_NE(s, nullptr);
        s->setAttribute(fp16.attributes);
    };
    EXPECT_TRUE(fp16.run_test({fp16.input, fp16.split_}, out16, attrs16));
}
// One-dispatch multi-output path (buffer/split_multi.comp). An inner-axis split
// with an outer dim > 1 cannot be a zero-copy view, so SplitBuffer writes every
// piece (up to four) in one dispatch. Covers the Qwen3.5 in_proj shape at q=2
// (four uneven pieces), odd piece totals (an fp16 word straddles two outer
// rows), a middle-axis split, and > 4 pieces, which falls back to the
// per-output passes.
TEST(SplitTest, SplitMultiOutputBuffer) {
    vkop::tests::ScopedBufferBackend buffer;
    const std::vector<std::tuple<std::vector<int>, int, std::vector<int64_t>>>
        cases = {
            {{1, 2, 8224}, 2, {6144, 2048, 16, 16}},
            {{1, 3, 10}, 2, {3, 4, 3}},
            {{2, 5, 7}, 1, {1, 2, 2}},
            {{3, 9}, 1, {9}},
            {{1, 4, 12}, 2, {2, 2, 2, 2, 2, 2}},
        };
    for (const auto &c : cases) {
        auto [shape, axis, splits] = c;
        LOG_INFO("Testing Split multi-output: rank %zu axis %d, %zu pieces",
                 shape.size(), axis, splits.size());
        SplitTest<float> fp32(shape, axis, splits);
        std::vector<std::shared_ptr<vkop::core::ITensor>> out32(
            fp32.outputs.begin(), fp32.outputs.end());
        EXPECT_TRUE(fp32.run_test(
            {fp32.input, fp32.split_}, out32,
            [&fp32](std::unique_ptr<vkop::ops::Operator> &op) {
                auto *s = dynamic_cast<Split *>(op.get());
                ASSERT_NE(s, nullptr);
                s->setAttribute(fp32.attributes);
            }));
        SplitTest<uint16_t> fp16(shape, axis, splits);
        std::vector<std::shared_ptr<vkop::core::ITensor>> out16(
            fp16.outputs.begin(), fp16.outputs.end());
        EXPECT_TRUE(fp16.run_test(
            {fp16.input, fp16.split_}, out16,
            [&fp16](std::unique_ptr<vkop::ops::Operator> &op) {
                auto *s = dynamic_cast<Split *>(op.get());
                ASSERT_NE(s, nullptr);
                s->setAttribute(fp16.attributes);
            }));
    }
}
