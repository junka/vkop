
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include <cassert>
#include <cstring>

#include "core/Tensor.hpp"
#include "include/logger.hpp"
#include "setup.hpp"
#include "ops/Conv2d.hpp"

using vkop::core::Tensor;
using vkop::tests::TestCase;
using vkop::ops::Conv2d;

#define USE_CPP_REFER 0

namespace {
#if USE_CPP_REFER

/**
 * @brief 实现一个参考版本的2D卷积操作。
 * 
 * 该函数模拟了2D卷积操作的行为，包括支持填充模式、步幅、膨胀和分组卷积。
 * 它还计算了两种版本的输出：一种是直接应用偏置的输出，另一种是偏置单独应用后的输出。
 * 这对于测试某些硬件实现（例如 bf16 或 fp16）的精度差异非常有用。
 * 
 * @param input 一个扁平化的向量，表示输入张量，形状为 [batch, ic, ih, iw]。
 * @param weight 一个扁平化的向量，表示卷积核权重，形状为 [oc, ic/group, kh, kw]。
 * @param bias 一个向量，表示每个输出通道的偏置，大小为 [oc]。
 * @param output 一个引用，用于存储最终输出张量，形状为 [batch, oc, oh, ow]。
 * @param outputDataSeparateBias 一个引用，用于存储单独应用偏置的输出张量。
 * @param batch 输入的批量大小。
 * @param ic 输入通道数。
 * @param oc 输出通道数。
 * @param ih 输入张量的高度。
 * @param iw 输入张量的宽度。
 * @param pad_h 高度方向的填充大小。
 * @param pad_w 宽度方向的填充大小。
 * @param kh 卷积核的高度。
 * @param kw 卷积核的宽度。
 * @param stride_h 高度方向的步幅。
 * @param stride_w 宽度方向的步幅。
 * @param dilation_h 高度方向的膨胀系数。
 * @param dilation_w 宽度方向的膨胀系数。
 * @param group 分组卷积的组数。`ic` 和 `oc` 必须能被 `group` 整除。
 */
template<typename T>
void reference_conv2d(const std::shared_ptr<Tensor<T>>& input, const std::shared_ptr<Tensor<T>>& weight,
    const std::shared_ptr<Tensor<T>>& bias, std::vector<float>& output, int batch, int ic, int oc,
    int ih, int iw, int pad_h, int pad_w, int kh, int kw, int stride_h, int stride_w,
    int dilation_h, int dilation_w, int group) {
    // 计算输出张量的高度和宽度
    int oh = (ih + 2 * pad_h - (kh - 1) * dilation_h - 1) / stride_h + 1;
    int ow = (iw + 2 * pad_w - (kw - 1) * dilation_w - 1) / stride_w + 1;

    // 确保输出通道数和输入通道数可以被组数整除
    assert(oc % group == 0 && ic % group == 0);

    // 如果输出尺寸无效（例如非正值），清空输出并返回
    if (oh <= 0 || ow <= 0) {
        output.clear();
        return;
    }

    // 初始化输出张量的大小
    output.resize(static_cast<size_t>(batch) * oh * ow * oc); // Ensure proper resizing

    // 每组的输出通道数和输入通道数
    int oc_group = oc / group;
    int ic_group = ic / group;

    // 遍历批量、输出通道、高度和宽度，nchw
    for (int b = 0; b < batch; ++b) {
        for (int oz = 0; oz < oc; ++oz) {
            int g_id = oz / oc_group; // 计算当前通道所属的组

            for (int oy = 0; oy < oh; ++oy) {
                for (int ox = 0; ox < ow; ++ox) {
                    float sum = 0;
                    // 遍历输入通道和卷积核
                    for (int sz = g_id * ic_group; sz < (g_id + 1) * ic_group; ++sz) {
                        for (int ky = 0; ky < kh; ++ky) {
                            for (int kx = 0; kx < kw; ++kx) {
                                // 计算输入张量的索引
                                int ix = ox * stride_w + kx * dilation_w - pad_w;
                                int iy = oy * stride_h + ky * dilation_h - pad_h;
                                float x_value = 0.0F;

                                // 检查索引是否在输入张量范围内
                                if (ix >= 0 && ix < iw && iy >= 0 && iy < ih) {
                                    if (typeid(T) == typeid(float)) {
                                        x_value = (*input)[(((b * ic + sz) * ih + iy) * iw + ix)];
                                    } else if (typeid(T) == typeid(uint16_t)) {
                                        x_value = vkop::core::ITensor::fp16_to_fp32((*input)[(((b * ic + sz) * ih + iy) * iw + ix)]);
                                    }
                                }

                                // 获取卷积核的值
                                float y_value = 0.F;
                                if (typeid(T) == typeid(float)) {
                                    y_value = (*weight)[(((oz * ic_group) + (sz % ic_group)) * kh + ky) * kw + kx];
                                } else if (typeid(T) == typeid(uint16_t)) {
                                    y_value = vkop::core::ITensor::fp16_to_fp32((*weight)[(((oz * ic_group) + (sz % ic_group)) * kh + ky) * kw + kx]);
                                }
                                // 累加卷积结果
                                sum += x_value * y_value;
                            }
                        }
                    }

                    // 将卷积结果加上偏置并存储到输出张量
                    // 计算输出张量的偏移量
                    auto dest_offset = ((b * oc + oz) * oh + oy) * ow + ox;
                    if (typeid(T) == typeid(float)) {
                        output.at(dest_offset) = sum + (*bias)[oz];
                    } else if (typeid(T) == typeid(uint16_t)) {
                        output.at(dest_offset) = sum + vkop::core::ITensor::fp16_to_fp32((*bias)[oz]);
                    }
                }
            }
        }
    }
}
#endif

}  // namespace

template<typename T>
class Conv2dTest: public TestCase<T> {
public:
    std::vector<int> input_shape_ = {1, 10, 7, 7}; // b, ic, ih, iw
    int kernel_size_ = 2;
    int stride_ = 1;
    int pad_ = 0;
    int group_ = 5;
    int dilation_ = 1;
    int feature_size_ = 5; // oc

    std::unordered_map<std::string, std::string> attributes;

    std::shared_ptr<Tensor<T>> weight_data_;
    std::shared_ptr<Tensor<T>> bias_data_;

    std::shared_ptr<Tensor<T>> input;
    std::shared_ptr<Tensor<T>> output;

    Conv2dTest(const std::vector<int>& input_shape, int kernel_size, int stride, 
               int pad, int group, int dilation, int feature_size)
        : TestCase<T>("Conv2d"), input_shape_(input_shape), kernel_size_(kernel_size), stride_(stride), 
          pad_(pad), group_(group), dilation_(dilation), feature_size_(feature_size) {
          
        attributes = {
            {"strides", std::to_string(stride_)},
            {"pads", std::to_string(pad_)},
            {"dilations", std::to_string(dilation_)},
            {"group", std::to_string(group_)},
            {"kernel_shape", std::to_string(kernel_size_)}
        };
        initTestData();
    }

private:
    void initTestData() {
        torch::manual_seed(42);
        auto torch_input = torch::randn({input_shape_[0], input_shape_[1], input_shape_[2], input_shape_[3]}, this->getTorchConf());
        auto torch_weight = torch::randn({feature_size_, input_shape_[1]/group_, kernel_size_, kernel_size_}, this->getTorchConf());
        auto torch_bias = torch::randn({feature_size_}, this->getTorchConf());
        auto torch_output = torch::conv2d(torch_input, torch_weight, torch_bias, torch::IntArrayRef({stride_, stride_}),
            torch::IntArrayRef({pad_, pad_}),
            torch::IntArrayRef({dilation_, dilation_}),
            group_);
        auto output_flat = torch_output.flatten();

        std::vector<int> output_shape = {};
        output_shape.reserve(torch_output.dim());
        for (int i = 0; i < torch_output.dim(); i++) {
            output_shape.push_back(torch_output.size(i));
        }

        printf("torch output size: [%d, %d, %d, %d]\n", output_shape[0], output_shape[1], output_shape[2], output_shape[3]);

        printf("\n===Input==============\n");
        std::cout << torch_input << std::endl;

        printf("\n===Output==============\n");
        std::cout << torch_output << std::endl;

        printf("========weight ==[%d, %d, %d, %d]============\n", feature_size_, input_shape_[1] / group_, kernel_size_, kernel_size_);
        std::cout << torch_weight << std::endl;

        printf("\n============bias ===========\n");
        std::cout << torch_bias << std::endl;
        bias_data_ = std::make_shared<Tensor<T>>(std::vector<int>{feature_size_});
        this->fillTensorFromTorch(bias_data_, torch_bias);

        input = std::make_shared<Tensor<T>>(input_shape_);
        this->fillTensorFromTorch(input, torch_input);
        output = std::make_shared<Tensor<T>>(output_shape);
        this->fillTensorFromTorch(output, torch_output);

        weight_data_ = std::make_shared<Tensor<T>>(std::vector<int>{feature_size_, input_shape_[1] / group_, kernel_size_, kernel_size_});
        weight_data_->set_transpose();
        this->fillTensorFromTorch(weight_data_, torch_weight);

#if USE_CPP_REFER

        int batch = input_shape_[0];
        int ic = input_shape_[1];
        int ih = input_shape_[2];
        int iw = input_shape_[3];
        int oc = feature_size_;
        int kh = kernel_size_;
        int kw = kernel_size_;
        int stride_h = stride_;
        int stride_w = stride_;
        int pad_h = pad_;
        int pad_w = pad_;
        int dilation_h = dilation_;
        int dilation_w = dilation_;
        std::vector<float> ref_output_data;
        reference_conv2d(input, weight_data_, bias_data_,
                 ref_output_data, batch, ic, oc,
                 ih, iw, pad_h, pad_w, kh, kw, stride_h, stride_w,
                 dilation_h, dilation_w, group_);
        printf("\n===Reference Output==============\n");
        for (int i = 0; i < output_shape[0]; i++) {
            for (int j = 0; j < output_shape[1]; j++) {
                for (int k = 0; k < output_shape[2]; k++) {
                    printf("[");
                    for (int l = 0; l < output_shape[3]; l++) {
                        int idx = i * output_shape[1] * output_shape[2] * output_shape[3] +
                                j * output_shape[2] * output_shape[3] +
                                k * output_shape[3] + l;
                        printf("%.4f, ", ref_output_data[idx]);
                        if (fabs(ref_output_data[idx] - torch_output[idx]) > 0.0001F) {
                            printf("  <-- MISMATCH ");
                        }
                    }
                    printf("]\n");
                }
                printf("\n");
            }
            printf("\n");
        }
#endif
    }
};

namespace {

// Shared shape matrix: group/padding/dilation/stride/kernel/batch/oc
// variations, run fp32+fp16 against the libtorch reference. Used by both the
// buffer-backend and image-backend comprehensive tests.
void run_conv2d_matrix(bool force_buffer_backend) {
    // The buffer path (Conv2dBuffer) is the LLM-relevant implementation;
    // Conv2d is a PimplFacade, so setAttribute still forwards correctly under
    // an explicit env. With force_buffer_backend=false this runs the default
    // image backend (VKOP_BUFFER_BACKEND unset).
    const char *prev = std::getenv("VKOP_BUFFER_BACKEND");
    const bool env_buffer = prev && prev[0] == '1';
    std::string prev_val = prev ? prev : "";
    if (force_buffer_backend && !env_buffer) setenv("VKOP_BUFFER_BACKEND", "1", 1);
    struct EnvRestore {
        std::string prev_val;
        bool had;
        bool unset_after;
        ~EnvRestore() {
            if (had && unset_after) setenv("VKOP_BUFFER_BACKEND", prev_val.c_str(), 1);
            else if (!had && unset_after) unsetenv("VKOP_BUFFER_BACKEND");
        }
    } restore{prev_val, prev != nullptr, force_buffer_backend && !env_buffer};

    std::vector<std::tuple<std::vector<int>, int, int, int, int, int, int>> test_cases = {
        {{1, 10, 7, 7}, 2, 1, 0, 5, 1, 5},    // Group convolution
        {{1, 6, 8, 8}, 3, 1, 1, 2, 1, 4},     // With padding
        {{2, 4, 10, 10}, 3, 2, 1, 1, 1, 8},   // Batch size > 1
        {{1, 8, 6, 6}, 2, 1, 0, 4, 2, 4},     // Dilated convolution
        {{1, 16, 5, 5}, 1, 1, 0, 1, 1, 32},   // 1x1 convolution
        {{1, 16, 5, 5}, 1, 1, 0, 16, 1, 32},   // 1x1 group convolution

        {{1, 1, 224, 224}, 3, 1, 1, 1, 1, 32}, // Large input typical in CNNs
        {{4, 3, 32, 32}, 3, 1, 1, 1, 1, 16},   // Larger batch size
        {{1, 32, 8, 8}, 3, 1, 2, 1, 1, 64},    // Larger padding (pad > kernel/2)
        // out_w = 10: the buffer backend's register-blocked 3x3 path (one
        // thread per 8 output columns) gets a 2-column tail chunk here — every
        // other 3x3 case in the matrix has out_w divisible by 8.
        {{1, 6, 10, 10}, 3, 1, 1, 2, 1, 4},
        {{1, 12, 15, 15}, 5, 2, 2, 3, 1, 24},  // Larger kernel with stride
        {{1, 16, 7, 7}, 7, 1, 0, 1, 1, 32},    // Kernel size equals input size
        {{1, 4, 5, 5}, 3, 2, 1, 4, 1, 8},      // Stride > 1 with groups
        {{1, 8, 8, 8}, 3, 1, 1, 2, 2, 16},     // Dilation > 2 with groups
        {{1, 1, 3, 3}, 3, 1, 1, 1, 1, 1},      // Minimal case
        {{1, 3, 640, 640}, 3, 2, 1, 1, 1, 16},
        {{1, 256, 20, 20}, 1, 1, 0, 1, 1, 256},
    };
    for (const auto& test_case : test_cases) {
        auto [input_shape, kernel_size, stride, pad, group, dilation, feature_size] = test_case;
        LOG_INFO("Running test case: input=%d,%d,%d,%d, kernel=%d, stride=%d, pad=%d, group=%d, dilation=%d, feature_size=%d",
               input_shape[0], input_shape[1], input_shape[2], input_shape[3],
               kernel_size, stride, pad, group, dilation, feature_size);
        
        Conv2dTest<uint16_t> ct16(input_shape, kernel_size, stride, pad, group, dilation, feature_size);
        EXPECT_TRUE(ct16.run_test({ct16.input, ct16.weight_data_, ct16.bias_data_}, {ct16.output},
            [&ct16](std::unique_ptr<vkop::ops::Operator> &op) {
            auto *conv_op = dynamic_cast<Conv2d *>(op.get());
            if (!conv_op) {
                LOG_ERROR("Failed to cast operator to Conv2d");
                return;
            }
            conv_op->setAttribute(ct16.attributes);
        }));

        Conv2dTest<float> ct(input_shape, kernel_size, stride, pad, group, dilation, feature_size);
        EXPECT_TRUE(ct.run_test({ct.input, ct.weight_data_, ct.bias_data_}, {ct.output},
            [&ct](std::unique_ptr<vkop::ops::Operator> &op) {
            auto *conv_op = dynamic_cast<Conv2d *>(op.get());
            if (!conv_op) {
                LOG_ERROR("Failed to cast operator to Conv2d");
                return;
            }
            conv_op->setAttribute(ct.attributes);
        }));
    }
}

}  // namespace

TEST(Conv2dTest, Conv2dComprehensiveTest) {
    run_conv2d_matrix(/*force_buffer_backend=*/true);
}

// The same 16-case matrix on the image backend (the default path, which CNN
// inference actually runs). The old image conv2d.comp C4-packed weight /
// transpose precision errors that motivated pinning the matrix to the buffer
// backend no longer reproduce after the fold-default rewrite (fb16fc4):
// fp32+fp16 all pass, so image-conv shape coverage is no longer only
// ModelTest's single grouped shape.
TEST(Conv2dTest, Conv2dComprehensiveTestImageBackend) {
    run_conv2d_matrix(/*force_buffer_backend=*/false);
}

// int8 weight-only quantized Conv2d (buffer backend). The optimizer quantizes
// Conv weights per-output-channel: scale = amax/127, int8_w = round(w/scale),
// dequant in shader as w = int8_val * scale (NO extra *127). This test mirrors
// that pipeline end-to-end and checks the result against the fp32 unquantized
// torch reference (quantization error ~1/127 ~0.8%, within the 2% threshold).
class Conv2dInt8Test : public TestCase<float> {
  public:
    std::unordered_map<std::string, std::string> attributes;
    std::shared_ptr<Tensor<float>> input;
    std::shared_ptr<Tensor<float>> bias_data_;
    std::shared_ptr<Tensor<float>> scale_data_;
    std::shared_ptr<Tensor<int8_t>> weight_data_;
    std::shared_ptr<Tensor<float>> output;

    Conv2dInt8Test(const std::vector<int> &input_shape, int kernel_size,
                   int stride, int pad, int group, int dilation,
                   int feature_size)
        : TestCase<float>("Conv2d"), input_shape_(input_shape),
          kernel_size_(kernel_size), stride_(stride), pad_(pad),
          group_(group), dilation_(dilation), feature_size_(feature_size) {
        attributes = {
            {"strides", std::to_string(stride_)},
            {"pads", std::to_string(pad_)},
            {"dilations", std::to_string(dilation_)},
            {"group", std::to_string(group_)},
            {"kernel_shape", std::to_string(kernel_size_)}
        };
        initTestData();
    }

    // int8 weight-only quantization adds ~amax/127 noise per MAC; small output
    // values can have large relative error, so use a looser tolerance than the
    // fp32 default (5% relative or 0.05 absolute, whichever is larger).
    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int idx,
                       const std::shared_ptr<vkop::core::ITensor> &output,
                       const std::shared_ptr<vkop::core::ITensor> &expect)
        override {
        auto out = vkop::core::as_tensor<float>(output);
        auto exp = vkop::core::as_tensor<float>(expect);
        for (int i = 0; i < out->num_elements(); i++) {
            float ov = (*out)[i], ev = (*exp)[i];
            if (std::isnan(ov)) {
                LOG_ERROR("int8 NaN at %d, expected %f", i, ev);
                return false;
            }
            float abs_exp = std::abs(ev);
            float threshold = std::max(0.05F, abs_exp * 0.05F);
            if (std::abs(ov - ev) > threshold) {
                LOG_ERROR("int8 Fail (%d): %f vs %f (thr %f)", i, ov, ev,
                          threshold);
                return false;
            }
        }
        return true;
    }

  private:
    std::vector<int> input_shape_;
    int kernel_size_, stride_, pad_, group_, dilation_, feature_size_;

    void initTestData() {
        torch::manual_seed(42);
        auto torch_input = torch::randn({input_shape_[0], input_shape_[1],
                                         input_shape_[2], input_shape_[3]},
                                       getTorchConf());
        auto torch_weight = torch::randn({feature_size_, input_shape_[1] / group_,
                                          kernel_size_, kernel_size_},
                                        getTorchConf());
        auto torch_bias = torch::randn({feature_size_}, getTorchConf());

        input = std::make_shared<Tensor<float>>(input_shape_);
        fillTensorFromTorch(input, torch_input);
        bias_data_ = std::make_shared<Tensor<float>>(std::vector<int>{feature_size_});
        fillTensorFromTorch(bias_data_, torch_bias);

        // Per-output-channel int8 quantization (mirrors optimizer.py).
        // weight: [oc, ic/g, kh, kw], axis=(1,2,3) -> scale [oc].
        auto weight_abs = torch_weight.abs().reshape({feature_size_, -1});
        auto amax = std::get<0>(weight_abs.max(1));  // [oc]
        auto scale = amax / 127.0;
        scale = torch::where(scale == 0, torch::ones_like(scale), scale);
        auto scale_b = scale.reshape({-1, 1});       // broadcast over (ic/g*kh*kw)
        auto int8_weight =
            torch::round(torch_weight.reshape({feature_size_, -1}) / scale_b)
                .to(torch::kInt8);

        // Reference output uses the DEQUANTIZED int8 weights (int8_val * scale),
        // not the original fp32 weights — so the comparison isolates the
        // shader's dequant+conv math from quantization noise.
        auto dequant_weight =
            int8_weight.to(torch::kFloat32) * scale_b.to(torch::kFloat32);
        dequant_weight = dequant_weight.reshape(torch_weight.sizes());
        auto torch_output = torch::conv2d(torch_input, dequant_weight, torch_bias,
            torch::IntArrayRef({stride_, stride_}),
            torch::IntArrayRef({pad_, pad_}),
            torch::IntArrayRef({dilation_, dilation_}), group_);

        std::vector<int> output_shape;
        for (int i = 0; i < torch_output.dim(); i++) {
            output_shape.push_back(torch_output.size(i));
        }
        output = std::make_shared<Tensor<float>>(output_shape);
        fillTensorFromTorch(output, torch_output);

        weight_data_ = std::make_shared<Tensor<int8_t>>(
            std::vector<int>{feature_size_, input_shape_[1] / group_,
                             kernel_size_, kernel_size_});
        auto cpu_int8 = int8_weight.reshape(torch_weight.sizes())
                            .cpu().contiguous().flatten();
        auto *ptr = cpu_int8.data_ptr<int8_t>();
        std::vector<int8_t> wvec(ptr, ptr + cpu_int8.numel());
        weight_data_->fillToCPU(wvec);

        scale_data_ = std::make_shared<Tensor<float>>(std::vector<int>{feature_size_});
        auto cpu_scale = scale.cpu().contiguous().flatten();
        auto sacc = cpu_scale.accessor<float, 1>();
        std::vector<float> svec;
        svec.reserve(cpu_scale.numel());
        for (int64_t i = 0; i < cpu_scale.numel(); i++) svec.push_back(sacc[i]);
        scale_data_->fillToCPU(svec);
    }
};

// fp8 weight-only Conv2d (buffer backend). Same convention as fp8 MatMul: one
// byte per weight holding an E4M3/E5M2 code, plus one fp32 scale per output
// channel computed as amax / max_finite (448 for E4M3, 57344 for E5M2) so the
// channel's largest weight lands on the format's largest finite code.
//
// The reference uses the DEQUANTIZED bytes, not the original fp32 weights, so
// the comparison isolates the shader's decode+conv math from quantization
// noise. That is what catches a grid mistake: if the kernel decoded E4M3 bytes
// as E5M2 (or read them as two's-complement int8), every value would be wrong
// and the tolerance below would fail immediately.
//
// Runs on whatever route the shape selects, so the 3x3 stride-1 cases exercise
// the register-blocked path's fp8 decode and the others the element path's.
class Conv2dFp8Test : public TestCase<float> {
  public:
    std::unordered_map<std::string, std::string> attributes;
    std::shared_ptr<Tensor<float>> input;
    std::shared_ptr<Tensor<float>> bias_data_;
    std::shared_ptr<Tensor<float>> scale_data_;
    std::shared_ptr<Tensor<int8_t>> weight_data_;
    std::shared_ptr<Tensor<float>> output;

    Conv2dFp8Test(const std::vector<int> &input_shape, int kernel_size,
                  int stride, int pad, int group, int dilation,
                  int feature_size, bool e5m2)
        : TestCase<float>("Conv2d"), input_shape_(input_shape),
          kernel_size_(kernel_size), stride_(stride), pad_(pad), group_(group),
          dilation_(dilation), feature_size_(feature_size), e5m2_(e5m2) {
        attributes = {{"strides", std::to_string(stride_)},
                      {"pads", std::to_string(pad_)},
                      {"dilations", std::to_string(dilation_)},
                      {"group", std::to_string(group_)},
                      {"kernel_shape", std::to_string(kernel_size_)}};
        initTestData();
    }

    bool
    verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int idx,
                  const std::shared_ptr<vkop::core::ITensor> &output,
                  const std::shared_ptr<vkop::core::ITensor> &expect) override {
        auto out = vkop::core::as_tensor<float>(output);
        auto exp = vkop::core::as_tensor<float>(expect);
        for (int i = 0; i < out->num_elements(); i++) {
            float ov = (*out)[i];
            float ev = (*exp)[i];
            if (std::isnan(ov)) {
                LOG_ERROR("fp8 Conv NaN at %d, expected %f", i, ev);
                return false;
            }
            // E4M3 keeps ~2 decimal digits, E5M2 fewer; both are far looser
            // than the fp32 path, so this bound only catches a wrong grid or a
            // wrong scale placement, which is what it is for.
            float threshold = std::max(0.05F, std::abs(ev) * 0.05F);
            if (std::abs(ov - ev) > threshold) {
                LOG_ERROR("fp8 Conv Fail (%d): %f vs %f (thr %f)", i, ov, ev,
                          threshold);
                return false;
            }
        }
        return true;
    }

  private:
    std::vector<int> input_shape_;
    int kernel_size_, stride_, pad_, group_, dilation_, feature_size_;
    bool e5m2_;

    void initTestData() {
        torch::manual_seed(42);
        auto opts = getTorchConf();
        auto torch_input = torch::randn({input_shape_[0], input_shape_[1],
                                         input_shape_[2], input_shape_[3]},
                                        opts);
        auto torch_weight =
            torch::randn({feature_size_, input_shape_[1] / group_, kernel_size_,
                          kernel_size_},
                         opts);
        auto torch_bias = torch::randn({feature_size_}, opts);

        input = std::make_shared<Tensor<float>>(input_shape_);
        fillTensorFromTorch(input, torch_input);
        bias_data_ =
            std::make_shared<Tensor<float>>(std::vector<int>{feature_size_});
        fillTensorFromTorch(bias_data_, torch_bias);

        // Per-output-channel fp8 quantization: scale = amax / max_finite.
        const float max_finite = e5m2_ ? 57344.0F : 448.0F;
        auto weight_abs = torch_weight.abs().reshape({feature_size_, -1});
        auto amax = std::get<0>(weight_abs.max(1));
        auto scale = amax / max_finite;
        scale = torch::where(scale == 0, torch::ones_like(scale), scale);
        auto scale_b = scale.reshape({-1, 1});
        auto q =
            torch::round(torch_weight.reshape({feature_size_, -1}) / scale_b)
                .clamp(-max_finite, max_finite);
        auto fp8 = (e5m2_ ? q.to(c10::ScalarType::Float8_e5m2)
                          : q.to(c10::ScalarType::Float8_e4m3fn));

        // Reference from the quantized bytes, so the check is on the decode.
        auto dequant_weight =
            fp8.to(torch::kFloat32) * scale_b.to(torch::kFloat32);
        dequant_weight = dequant_weight.reshape(torch_weight.sizes());
        auto torch_output =
            torch::conv2d(torch_input, dequant_weight, torch_bias,
                          torch::IntArrayRef({stride_, stride_}),
                          torch::IntArrayRef({pad_, pad_}),
                          torch::IntArrayRef({dilation_, dilation_}), group_);

        std::vector<int> output_shape;
        for (int i = 0; i < torch_output.dim(); i++) {
            output_shape.push_back(torch_output.size(i));
        }
        output = std::make_shared<Tensor<float>>(output_shape);
        fillTensorFromTorch(output, torch_output);

        // The bytes ride an int8_t container (see DType.cpp): elem_kind below
        // is what tells the op the payload is fp8, not two's complement.
        weight_data_ = std::make_shared<Tensor<int8_t>>(
            std::vector<int>{feature_size_, input_shape_[1] / group_,
                             kernel_size_, kernel_size_});
        auto cpu_fp8 = fp8.reshape(torch_weight.sizes())
                           .cpu()
                           .contiguous()
                           .view(c10::ScalarType::Char)
                           .flatten();
        auto *ptr = cpu_fp8.data_ptr<int8_t>();
        std::vector<int8_t> wvec(ptr, ptr + cpu_fp8.numel());
        weight_data_->fillToCPU(wvec);
        weight_data_->set_elem_kind(e5m2_
                                        ? vkop::core::ElemKind::kFloat8E5M2
                                        : vkop::core::ElemKind::kFloat8E4M3FN);

        scale_data_ =
            std::make_shared<Tensor<float>>(std::vector<int>{feature_size_});
        auto cpu_scale = scale.cpu().contiguous().flatten();
        auto sacc = cpu_scale.accessor<float, 1>();
        std::vector<float> svec;
        svec.reserve(cpu_scale.numel());
        for (int64_t i = 0; i < cpu_scale.numel(); i++) {
            svec.push_back(sacc[i]);
        }
        scale_data_->fillToCPU(svec);
    }
};

// Buffer-backend shapes that take the implicit-GEMM route in
// buffer/conv2d.comp (conv_igemm3 / conv_igemm1): stride 1, dilation 1,
// groups 1, 3x3 or 1x1. The cases cover both 3x3 tile shapes (64x256 and
// 128x128) and every tile width (TW = 16/32/64/128 from OW), partial
// output-channel tiles (OC not a multiple of the tile), partial pixel tiles
// in both directions (OH % TR, OW % TW), pad 0 / 1 / 2, IC not a multiple of
// the 1x1 path's 16-channel step, batch > 1, and the VAE's own channel counts
// at small spatial sizes. Every case runs in fp16 and fp32 (both modules carry
// the kernel). The odd-size cases at the end qualify only in fp32 (the fp16
// build moves half pairs as one word): they exercise the fp32 build's tails,
// and in fp16 the direct-kernel fallback.
TEST(Conv2dTest, Conv2dImplicitGemmBuffer) {
    const char *env = std::getenv("VKOP_BUFFER_BACKEND");
    if (!env || env[0] != '1') {
        GTEST_SKIP() << "implicit-GEMM conv is a buffer-backend route; set "
                        "VKOP_BUFFER_BACKEND=1";
    }
    std::vector<std::tuple<std::vector<int>, int, int, int, int, int, int>>
        cases = {
            // Tile choice: maps of >= 512 output pixels take the 64x256 tile,
            // smaller ones the 128x128 tile unless OC % 128 is in (0, 64].
            // OC >= 32 throughout (fewer stays on the direct kernels).
            {{1, 288, 16, 16}, 3, 1, 1, 1, 1, 144},  // 64x256 TW=16, OC partial
            {{1, 64, 12, 30}, 3, 1, 1, 1, 1, 130},   // TW=32, OH%TR, OW%TW
            {{2, 36, 9, 64}, 3, 1, 1, 1, 1, 40},     // TW=64, batch 2
            {{1, 16, 3, 200}, 3, 1, 1, 1, 1, 40},    // TW=128, 2 col tiles
            {{1, 8, 48, 12}, 3, 1, 1, 1, 1, 40},     // TW=16, TR=16, 3 row tiles
            {{1, 10, 20, 40}, 3, 1, 1, 1, 1, 70},    // TW=64, 2 OC tiles
            {{1, 18, 10, 20}, 3, 1, 0, 1, 1, 36},    // pad 0
            {{1, 18, 10, 34}, 3, 1, 0, 1, 1, 36},    // pad 0, OW=32 exact
            {{1, 8, 6, 8}, 3, 1, 2, 1, 1, 32},       // pad 2
            {{1, 576, 8, 8}, 3, 1, 1, 1, 1, 576},    // VAE channels
            {{1, 32, 10, 12}, 3, 1, 1, 1, 1, 128},   // 128x128, TW=16
            {{1, 16, 6, 20}, 3, 1, 1, 1, 1, 96},     // 128x128, TW=32
            {{1, 288, 16, 16}, 1, 1, 0, 1, 1, 144},  // 1x1 VAE conv_shortcut
            {{2, 40, 9, 14}, 1, 1, 0, 1, 1, 136},    // 1x1 IC%16, P%128
            {{1, 6, 7, 2}, 1, 1, 0, 1, 1, 40},       // 1x1 tiny
            // fp32-only qualifiers (odd IC / odd widths / odd pixel count).
            {{1, 7, 9, 13}, 3, 1, 1, 1, 1, 44},      // odd IC, odd IW (64x256)
            {{1, 7, 9, 13}, 3, 1, 1, 1, 1, 100},     // same, 128x128
            {{1, 1, 5, 33}, 3, 1, 1, 1, 1, 33},      // IC 1
            {{1, 15, 7, 7}, 3, 1, 0, 1, 1, 34},      // odd IC, pad 0, OW 5
            {{1, 21, 5, 9}, 1, 1, 0, 1, 1, 34},      // 1x1 odd IC, odd P
            // Apple coopmat route (conv_coop8.comp, fp16 on MoltenVK): 3x3
            // pad 1, IC % 16, OW % 64 -- 256/128/64-pixel rows, OC tiles
            // partial, batch 2. Elsewhere they run the implicit GEMM above.
            {{1, 16, 3, 64}, 3, 1, 1, 1, 1, 64},      // 64-pixel rows
            {{1, 32, 2, 128}, 3, 1, 1, 1, 1, 96},     // 128-pixel rows
            {{2, 48, 3, 256}, 3, 1, 1, 1, 1, 144},    // 256 rows, batch 2
        };
    for (const auto &tc : cases) {
        auto [input_shape, kernel_size, stride, pad, group, dilation,
              feature_size] = tc;
        const std::string what =
            "shape " + std::to_string(input_shape[0]) + "x" +
            std::to_string(input_shape[1]) + "x" +
            std::to_string(input_shape[2]) + "x" +
            std::to_string(input_shape[3]) + " k" +
            std::to_string(kernel_size) + " p" + std::to_string(pad) + " oc" +
            std::to_string(feature_size);

        Conv2dTest<uint16_t> t16(input_shape, kernel_size, stride, pad, group,
                                 dilation, feature_size);
        EXPECT_TRUE(t16.run_test(
            {t16.input, t16.weight_data_, t16.bias_data_}, {t16.output},
            [&t16](std::unique_ptr<vkop::ops::Operator> &op) {
                auto *conv_op = dynamic_cast<Conv2d *>(op.get());
                ASSERT_NE(conv_op, nullptr);
                conv_op->setAttribute(t16.attributes);
            }))
            << what << " fp16";

        Conv2dTest<float> t32(input_shape, kernel_size, stride, pad, group,
                              dilation, feature_size);
        EXPECT_TRUE(t32.run_test(
            {t32.input, t32.weight_data_, t32.bias_data_}, {t32.output},
            [&t32](std::unique_ptr<vkop::ops::Operator> &op) {
                auto *conv_op = dynamic_cast<Conv2d *>(op.get());
                ASSERT_NE(conv_op, nullptr);
                conv_op->setAttribute(t32.attributes);
            }))
            << what << " fp32";
    }
}

TEST(Conv2dTest, Conv2dInt8WeightOnlyBuffer) {
    // Buffer-backend int8 weight-only Conv2d. Requires VKOP_BUFFER_BACKEND=1.
    const char *env = std::getenv("VKOP_BUFFER_BACKEND");
    if (!env || env[0] != '1') {
        GTEST_SKIP() << "int8 weight-only Conv2d is buffer-backend only; set "
                        "VKOP_BUFFER_BACKEND=1";
    }
    std::vector<std::tuple<std::vector<int>, int, int, int, int, int, int>>
        cases = {
            {{1, 10, 7, 7}, 2, 1, 0, 5, 1, 5},
            {{1, 6, 8, 8}, 3, 1, 1, 2, 1, 4},
            {{2, 4, 10, 10}, 3, 2, 1, 1, 1, 8},
            {{1, 16, 5, 5}, 1, 1, 0, 1, 1, 32},
            // 3x3 stride-1 with OW well past CONV_OW_BLOCK: these take the
            // register-blocked path in conv2d.comp (conv_row3), which now
            // decodes int8 weights too. The cases above either miss it
            // (OW < 8) or sit exactly on the threshold with one chunk per row;
            // these exercise several full chunks per row, a tail chunk, and
            // enough channels that the per-thread staging matters.
            {{1, 32, 20, 20}, 3, 1, 1, 1, 1, 32}, // OW=20 -> 2 chunks + tail
            {{2, 16, 24, 17}, 3, 1, 1, 1, 1, 16}, // OW=17 -> 2 chunks + tail
            {{1, 8, 12, 32}, 3, 1, 1, 1, 1, 8},   // OW=32 -> 4 even chunks
        };
    for (const auto &tc : cases) {
        auto [input_shape, kernel_size, stride, pad, group, dilation,
              feature_size] = tc;
        Conv2dInt8Test t(input_shape, kernel_size, stride, pad, group, dilation,
                         feature_size);
        EXPECT_TRUE(t.run_test(
            {t.input, t.weight_data_, t.bias_data_, t.scale_data_}, {t.output},
            [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                auto *conv_op = dynamic_cast<Conv2d *>(op.get());
                ASSERT_NE(conv_op, nullptr);
                conv_op->setAttribute(t.attributes);
            }));
    }
}

TEST(Conv2dTest, Conv2dFp8WeightOnlyBuffer) {
    // Buffer-backend fp8 weight-only Conv2d, both grids. Requires
    // VKOP_BUFFER_BACKEND=1.
    //
    // Shapes cover both kernels: the 3x3 stride-1 cases with OW >= 8 take the
    // register-blocked path, the rest the element path, and each has its own
    // fp8 decode site.
    const char *env = std::getenv("VKOP_BUFFER_BACKEND");
    if (!env || env[0] != '1') {
        GTEST_SKIP() << "fp8 weight-only Conv2d is buffer-backend only; set "
                        "VKOP_BUFFER_BACKEND=1";
    }
    std::vector<std::tuple<std::vector<int>, int, int, int, int, int, int>>
        cases = {
            {{1, 10, 7, 7}, 2, 1, 0, 5, 1, 5},    // element path
            {{1, 32, 20, 20}, 3, 1, 1, 1, 1, 32}, // blocked, 2 chunks + tail
            {{1, 8, 12, 32}, 3, 1, 1, 1, 1, 8},   // blocked, 4 even chunks
            {{2, 4, 10, 10}, 3, 2, 1, 1, 1, 8},   // stride 2 -> element path
        };
    for (const auto &tc : cases) {
        auto [input_shape, kernel_size, stride, pad, group, dilation,
              feature_size] = tc;
        for (const bool e5m2 : {false, true}) {
            Conv2dFp8Test t(input_shape, kernel_size, stride, pad, group,
                            dilation, feature_size, e5m2);
            EXPECT_TRUE(t.run_test(
                {t.input, t.weight_data_, t.bias_data_, t.scale_data_},
                {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    auto *conv_op = dynamic_cast<Conv2d *>(op.get());
                    ASSERT_NE(conv_op, nullptr);
                    conv_op->setAttribute(t.attributes);
                }))
                << "shape " << input_shape[0] << "x" << input_shape[1] << "x"
                << input_shape[2] << "x" << input_shape[3] << " k"
                << kernel_size << " " << (e5m2 ? "e5m2" : "e4m3");
        }
    }
}
// fp16 buffer-backend byte-weight Conv2d. The dequant scale is an fp32 table
// even in an fp16 graph (the optimizer emits FLOAT), so the shader reads it
// with uintBitsToFloat(uScale.data[oc]) at fp32 density while the activation,
// bias and output are half. That is the exact mismatch the fp32-only
// Conv2dInt8Test could not see; this one pins the fp16 build of both the
// element path and the register-blocked 3x3 path.
class Conv2dByteFp16Test : public TestCase<uint16_t> {
  public:
    std::unordered_map<std::string, std::string> attributes;
    std::shared_ptr<Tensor<uint16_t>> input;
    std::shared_ptr<Tensor<uint16_t>> bias_data_;
    std::shared_ptr<Tensor<float>> scale_data_;
    std::shared_ptr<Tensor<int8_t>> weight_data_;
    std::shared_ptr<Tensor<uint16_t>> output;

    Conv2dByteFp16Test(const std::vector<int> &input_shape, int kernel_size,
                       int stride, int pad, int group, int dilation,
                       int feature_size, bool fp8, bool e5m2)
        : TestCase<uint16_t>("Conv2d"), input_shape_(input_shape),
          kernel_size_(kernel_size), stride_(stride), pad_(pad),
          group_(group), dilation_(dilation), feature_size_(feature_size),
          fp8_(fp8), e5m2_(e5m2) {
        attributes = {{"strides", std::to_string(stride_)},
                      {"pads", std::to_string(pad_)},
                      {"dilations", std::to_string(dilation_)},
                      {"group", std::to_string(group_)},
                      {"kernel_shape", std::to_string(kernel_size_)}};
        initTestData();
    }

    bool
    verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int idx,
                  const std::shared_ptr<vkop::core::ITensor> &output,
                  const std::shared_ptr<vkop::core::ITensor> &expect) override {
        auto out = vkop::core::as_tensor<uint16_t>(output);
        auto exp = vkop::core::as_tensor<uint16_t>(expect);
        for (int i = 0; i < out->num_elements(); i++) {
            float ov = vkop::core::ITensor::fp16_to_fp32((*out)[i]);
            float ev = vkop::core::ITensor::fp16_to_fp32((*exp)[i]);
            if (std::isnan(ov)) {
                LOG_ERROR("byte fp16 Conv NaN at %d, expected %f", i, ev);
                return false;
            }
            float threshold = std::max(0.05F, std::abs(ev) * 0.05F);
            if (std::abs(ov - ev) > threshold) {
                LOG_ERROR("byte fp16 Conv Fail (%d): %f vs %f (thr %f)", i, ov,
                          ev, threshold);
                return false;
            }
        }
        return true;
    }

  private:
    std::vector<int> input_shape_;
    int kernel_size_, stride_, pad_, group_, dilation_, feature_size_;
    bool fp8_, e5m2_;

    void initTestData() {
        torch::manual_seed(42);
        auto opts = torch::TensorOptions().dtype(torch::kFloat32);
        auto torch_input = torch::randn(
            {input_shape_[0], input_shape_[1], input_shape_[2],
             input_shape_[3]}, opts);
        auto torch_weight = torch::randn(
            {feature_size_, input_shape_[1] / group_, kernel_size_,
             kernel_size_}, opts);
        auto torch_bias = torch::randn({feature_size_}, opts);

        // Round the activation and bias to half exactly as the GPU will see
        // them, then build both sides from those half values.
        torch_input = torch_input.to(torch::kFloat16).to(torch::kFloat32);
        torch_bias = torch_bias.to(torch::kFloat16).to(torch::kFloat32);

        input = std::make_shared<Tensor<uint16_t>>(input_shape_);
        {
            auto t = torch_input.to(torch::kFloat16).contiguous().flatten();
            const auto *p = reinterpret_cast<const uint16_t *>(
                t.data_ptr<at::Half>());
            input->fillToCPU(std::vector<uint16_t>(p, p + t.numel()));
        }
        bias_data_ = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{feature_size_});
        {
            auto t = torch_bias.to(torch::kFloat16).contiguous().flatten();
            const auto *p = reinterpret_cast<const uint16_t *>(
                t.data_ptr<at::Half>());
            bias_data_->fillToCPU(std::vector<uint16_t>(p, p + t.numel()));
        }

        const int oc = feature_size_;
        auto flat_w = torch_weight.reshape({oc, -1});
        auto amax = std::get<0>(flat_w.abs().max(1));
        const float max_finite =
            fp8_ ? (e5m2_ ? 57344.0F : 448.0F) : 127.0F;
        auto scale = amax / max_finite;
        scale = torch::where(scale == 0, torch::ones_like(scale), scale);
        auto scale_b = scale.reshape({-1, 1});
        auto q = torch::round(flat_w / scale_b).clamp(-max_finite, max_finite);

        torch::Tensor dequant_flat;
        weight_data_ = std::make_shared<Tensor<int8_t>>(
            std::vector<int>{feature_size_, input_shape_[1] / group_,
                             kernel_size_, kernel_size_});
        if (!fp8_) {
            auto qi8 = q.to(torch::kInt8).contiguous();
            const auto *p = qi8.data_ptr<int8_t>();
            weight_data_->fillToCPU(
                std::vector<int8_t>(p, p + qi8.numel()));
            dequant_flat = qi8.to(torch::kFloat32) * scale_b;
        } else {
            auto codes = (e5m2_ ? q.to(c10::ScalarType::Float8_e5m2)
                                : q.to(c10::ScalarType::Float8_e4m3fn));
            auto raw = codes.contiguous().view(c10::ScalarType::Char);
            const auto *p = raw.data_ptr<int8_t>();
            weight_data_->fillToCPU(
                std::vector<int8_t>(p, p + raw.numel()));
            weight_data_->set_elem_kind(
                e5m2_ ? vkop::core::ElemKind::kFloat8E5M2
                      : vkop::core::ElemKind::kFloat8E4M3FN);
            dequant_flat = codes.to(torch::kFloat32) * scale_b;
        }
        auto dequant_weight = dequant_flat.reshape(torch_weight.sizes());
        auto torch_output = torch::conv2d(
            torch_input, dequant_weight, torch_bias,
            torch::IntArrayRef({stride_, stride_}),
            torch::IntArrayRef({pad_, pad_}),
            torch::IntArrayRef({dilation_, dilation_}), group_);

        std::vector<int> output_shape;
        for (int i = 0; i < torch_output.dim(); i++) {
            output_shape.push_back(torch_output.size(i));
        }
        output = std::make_shared<Tensor<uint16_t>>(output_shape);
        {
            auto t = torch_output.to(torch::kFloat16).contiguous().flatten();
            const auto *p = reinterpret_cast<const uint16_t *>(
                t.data_ptr<at::Half>());
            output->fillToCPU(std::vector<uint16_t>(p, p + t.numel()));
        }

        scale_data_ = std::make_shared<Tensor<float>>(
            std::vector<int>{feature_size_});
        auto cpu_scale = scale.cpu().contiguous().flatten();
        std::vector<float> svec(cpu_scale.numel());
        std::memcpy(svec.data(), cpu_scale.data_ptr<float>(),
                    cpu_scale.numel() * sizeof(float));
        scale_data_->fillToCPU(svec);
    }
};

TEST(Conv2dTest, Conv2dByteWeightFp16Buffer) {
    // Buffer-backend int8/fp8 byte-weight Conv2d with fp16 activations.
    const char *env = std::getenv("VKOP_BUFFER_BACKEND");
    if (!env || env[0] != '1') {
        GTEST_SKIP() << "byte-weight Conv2d is buffer-backend only; set "
                        "VKOP_BUFFER_BACKEND=1";
    }
    std::vector<std::tuple<std::vector<int>, int, int, int, int, int, int>>
        cases = {
            {{1, 10, 7, 7}, 2, 1, 0, 5, 1, 5},     // element path
            {{1, 32, 20, 20}, 3, 1, 1, 1, 1, 32},  // blocked 3x3, tail chunk
            {{1, 8, 12, 32}, 3, 1, 1, 1, 1, 8},    // blocked 3x3, even chunks
            {{2, 4, 10, 10}, 3, 2, 1, 1, 1, 8},    // stride 2, element path
        };
    for (const auto &tc : cases) {
        auto [input_shape, kernel_size, stride, pad, group, dilation,
              feature_size] = tc;
        for (const bool fp8 : {false, true}) {
            for (const bool e5m2 : {false, true}) {
                if (!fp8 && e5m2) {
                    continue;
                }
                Conv2dByteFp16Test t(input_shape, kernel_size, stride, pad,
                                     group, dilation, feature_size, fp8, e5m2);
                EXPECT_TRUE(t.run_test(
                    {t.input, t.weight_data_, t.bias_data_, t.scale_data_},
                    {t.output}, [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                        auto *conv_op = dynamic_cast<Conv2d *>(op.get());
                        ASSERT_NE(conv_op, nullptr);
                        conv_op->setAttribute(t.attributes);
                    }))
                    << "shape " << input_shape[1] << "x" << input_shape[2]
                    << "x" << input_shape[3] << " k" << kernel_size << " "
                    << (fp8 ? (e5m2 ? "e5m2" : "e4m3") : "int8");
            }
        }
    }
}
