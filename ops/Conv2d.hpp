// Copyright 2025 @junka
#ifndef OPS_OCONV2D_HPP_
#define OPS_OCONV2D_HPP_

#include "ops/PimplFacade.hpp"
#include <memory>
#include <string>
#include <unordered_map>

#include "Operator.hpp"
#include "ops/BufferBase.hpp"
extern "C" {
// Reuse the MatMul pack pass (read two adjacent fp32 -> pack half2) for the
// fp16 conv two-pass reduce+pack.
}
namespace vkop {
namespace ops {
namespace conv2d {

enum class PaddingMode { ZEROS, REFLECT, REPLICATE, CIRCULAR };
enum class ActivationMode {
    NONE,
    RELU,
    SIGMOID,
    TANH,
    HARDSWISH,
    MISH,
    RELU6,
    SWISH,
};

struct alignas(16) GPUConv2dParam {
    ivec4 inputSize;
    ivec4 outputSize;
    ivec2 kernel_shape;
    ivec2 stride;
    ivec2 padding;
    ivec2 dilation;

    int groups;
    int bias;
    int transpose;
    // 1 = the weight image folds its channel group into the width
    // ([K_W * C4, K_H * C_other, 1]) instead of carrying array layers. Only
    // 1x1 weights are packed today.
    int pack;
    int activation;

    int accuracy; // only for conv para, 0 : fp32, 1 : fp16, 2: int8
    // 1 = edge-padding folded from Pad(mode=edge): `padding` carries the
    // spatial begin pads and out-of-range taps replicate the border.
    int pad_mode;
};

// Buffer-backend (SSBO) push constant. Naive direct convolution: one thread
// per output element [n,oc,od,oh,ow]. Supports both 2-D (4-D input, D=1) and
// 3-D (5-D input) convolution — a 2-D conv is the D=1 degenerate case. 29 ints
// = 116 bytes (well under the 128B push-constant limit).
struct alignas(16) Conv2dBufferPC {
    int N, IC, ID, IH, IW;
    int OC, OD, OH, OW;
    int KD, KH, KW;
    int stride_d, stride_h, stride_w;
    int pad_d, pad_h, pad_w;
    int dil_d, dil_h, dil_w;
    int groups;
    int has_bias;
    int fp32; // 1 = fp32 single-pass (write output); 0 = fp16 reduce (write
              // scratch)
    int activation;  // conv2d::ActivationMode (0 = NONE)
    int weight_int8; // 1 = weights are byte-per-value (int8, or fp8 when
                     // fp8=1), dequantized via scale; 0 = fp32/fp16 weights
    // 1 = the byte payload is fp8 rather than two's complement int8. Rides on
    // weight_int8 being set: same kernels, same per-output-channel scale, only
    // the byte-to-float step differs. Same role as GpuMatMulParam::fp8.
    int fp8;
    // 1 = the fp8 grid is E5M2 (5 exponent, 2 mantissa bits) instead of E4M3.
    // Only meaningful with fp8.
    int fp8_e5m2;
    // Output columns per shader thread: 1 = one output element per thread,
    // CONV_OW_BLOCK = the register-blocked 3x3 path in buffer/conv2d.comp. The
    // shader switches on this being > 1 and chunks by its own #define RW, so
    // CONV_OW_BLOCK and RW must agree.
    int ow_blk;
    // 0 = the direct kernels above. Non-zero selects the implicit-GEMM route
    // in buffer/conv2d.comp (conv_igemm3 / conv_igemm1). 3x3: bits 0..7 = the
    // pixel-tile width TW (16..128), bit 8 = 64-channel x 256-pixel tiles
    // instead of 128 x 128. 1x1: 128. The grid is (pixel tiles,
    // ceil(OC / tile rows), N) and the kernel writes the output itself (in
    // fp16: no scratch, no pack pass).
    int igemm;
    // 1 = edge-padding: the `pads` attribute is the ONNX spatial pads of a
    // Pad(mode=edge) folded into this Conv (begin + end), and out-of-range
    // taps replicate the border instead of reading zero.
    int pad_mode;
};
static_assert(sizeof(Conv2dBufferPC) <= 128, "Conv2d push constants > 128 B");

// Columns per thread in the register-blocked path; must match #define RW in
// shaders/buffer/conv2d.comp.
constexpr int CONV_OW_BLOCK = 8;

// Smallest output-channel count routed to the implicit-GEMM kernels.
constexpr int CONV_IGEMM_MIN_OC = 32;

} // namespace conv2d

class Conv2dImage : public Operator {
  public:
    // fp16 picks the half-width image module; both modules accumulate in fp32,
    // so this only changes the load/store width. It follows the graph dtype
    // (the same flag the buffer impl gets), not the build configuration.
    explicit Conv2dImage(int fp16)
        : Operator(OpType::CONV2D,
                   {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    DESCRIPTOR_TYPE_UNIFORM, DESCRIPTOR_TYPE_UNIFORM},
                   sizeof(conv2d::GPUConv2dParam), fp16) {
        activation_ = conv2d::ActivationMode::NONE;
    }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("dilations") != attributes.end()) {
            dilations_ = parse_pair(attributes.at("dilations"));
        }

        if (attributes.find("group") != attributes.end()) {
            groups_ = std::stol(attributes.at("group"));
        }

        if (attributes.find("kernel_shape") != attributes.end()) {
            kernel_shape_ = parse_pair(attributes.at("kernel_shape"));
        }

        if (attributes.find("pads") != attributes.end()) {
            pads_ = parse_pair(attributes.at("pads"));
        }
        if (attributes.find("pad_mode") != attributes.end()) {
            pad_mode_ = std::stol(attributes.at("pad_mode")) != 0 ? 1 : 0;
        }

        if (attributes.find("strides") != attributes.end()) {
            strides_ = parse_pair(attributes.at("strides"));
        }
        if (attributes.find("auto_pad") != attributes.end()) {
            std::string auto_pad = attributes.at("auto_pad");
            if (auto_pad == "VALID") {
                pads_ = {0, 0};
            } else if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
                // SAME would let out_h = ceil(in_h/stride_h)
                // so padding_h = ((out_h-1)*stride_h + (kernel_h-1)*dilations_h
                // + 1 - in_h)/2 here we just set padding to kernel_size/2, and
                // only support stride=1,dilation=1 case
                if (strides_[0] != 1 || strides_[1] != 1 ||
                    dilations_[0] != 1 || dilations_[1] != 1) {
                    throw std::invalid_argument("Only support stride=1 and "
                                                "dilation=1 for SAME auto_pad");
                }
                pads_ = {kernel_shape_[0] / 2, kernel_shape_[1] / 2};
            } else if (auto_pad == "NOTSET") {
                // do nothing
            } else {
                throw std::invalid_argument("Unsupported auto_pad: " +
                                            auto_pad);
            }
        }

        if (attributes.find("activation") != attributes.end()) {
            std::string activation = attributes.at("activation");
            if (activation == "Relu") {
                activation_ = conv2d::ActivationMode::RELU;
            } else if (activation == "Sigmoid") {
                activation_ = conv2d::ActivationMode::SIGMOID;
            } else if (activation == "Tanh") {
                activation_ = conv2d::ActivationMode::TANH;
            } else if (activation == "HardSwish") {
                activation_ = conv2d::ActivationMode::HARDSWISH;
            } else if (activation == "Mish") {
                activation_ = conv2d::ActivationMode::MISH;
            } else if (activation == "Relu6") {
                activation_ = conv2d::ActivationMode::RELU6;
            } else if (activation == "Swish") {
                activation_ = conv2d::ActivationMode::SWISH;
            } else {
                throw std::invalid_argument("Unsupported activation: " +
                                            activation);
            }
        }
    }

  private:
    // A per-axis Conv attribute as a list.
    //
    // The loader spells an ONNX list attribute as "[a, b]" (attrValueToString),
    // and this used to test only for a comma -- so a ONE-element list, which is
    // what a 1-D Conv on a 4-D [N, C, 1, L] input carries (strides=[2],
    // dilations=[1]), fell through to std::stol("[2]") and threw
    // std::invalid_argument at LoadModel. The MiniMax-H3 audio VAE decoder is
    // 256 such Convs plus 134 ConvTransposes. ConvTranspose::parseAttrList
    // already had the right test (`front() == '['`); this is the same rule.
    //
    // A list of >= 2 entries is kept as written so the 3-D (Conv3d) path still
    // sees its third axis. A bare scalar ("2", from a hand-written attribute map
    // in the tests) and a one-element list both broadcast, which by ONNX's "the
    // last value repeats" rule is what they mean: every axis gets that value,
    // so a two-long {v, v} is correct for the 2-D path and degrades to the
    // default on the two 3-D reads that index past it.
    std::vector<int> parse_pair(const std::string &raw) {
        if (raw.empty()) {
            return {1, 1};
        }
        std::vector<int> v;
        if (raw.front() == '[') {
            v = parse_attr_list<int>(raw);
        } else {
            v = {static_cast<int>(std::stol(raw))};
        }
        if (v.empty()) {
            return {1, 1};
        }
        if (v.size() == 1) {
            v.push_back(v.front());
        }
        return v;
    }

    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        std::vector<int> input_shape = inputs[0]->getShape();
        std::vector<int> weight_shape = inputs[1]->getShape();

        // getShape() returns exactly n_dims_ entries, and this path reads
        // [0..3] unconditionally: a rank<4 input (which is what a mis-folded
        // bias Add leaves behind) walked off the end of a 1-element vector and
        // segfaulted inside Conv2dImage::execute rather than naming itself.
        if (input_shape.size() < 4 || weight_shape.size() < 4) {
            throw std::runtime_error(
                "vkop: " + (name_.empty() ? std::string("Conv") : name_) +
                " needs 4-D NCHW operands, got input rank " +
                std::to_string(input_shape.size()) + " and weight rank " +
                std::to_string(weight_shape.size()));
        }

        int batch = input_shape[0];
        int depth = input_shape[1];
        int in_height = input_shape[2];
        int in_width = input_shape[3];
        int out_batch = batch;
        int out_depth = weight_shape[0];
        int kernel_h =
            kernel_shape_[0] == 0 ? weight_shape[2] : kernel_shape_[0];
        int kernel_w =
            kernel_shape_[1] == 0 ? weight_shape[3] : kernel_shape_[1];
        int pad_h = pads_[0];
        int pad_w = pads_.size() > 1 ? pads_[1] : pads_[0];
        int pad_h_end = pad_h;
        int pad_w_end = pad_w;
        if (pad_mode_ != 0 && pads_.size() >= 4) {
            // Folded Pad(mode=edge) spatial pads: [h_b, w_b, h_e, w_e].
            pad_h = pads_[0];
            pad_w = pads_[1];
            pad_h_end = pads_[2];
            pad_w_end = pads_[3];
        }
        const int pad_h_total = pad_mode_ != 0 ? pad_h + pad_h_end : 2 * pad_h;
        const int pad_w_total = pad_mode_ != 0 ? pad_w + pad_w_end : 2 * pad_w;
        int out_height =
            ((in_height + pad_h_total - dilations_[0] * (kernel_h - 1) - 1) /
             strides_[0]) +
            1;
        int out_width =
            ((in_width + pad_w_total - dilations_[1] * (kernel_w - 1) - 1) /
             strides_[1]) +
            1;
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->size() == 0) {
                output->resize(out_batch, out_depth, out_height, out_width);
            }

            auto output_image = output->as_output_image(m_dev_, m_cmd_);
            objs_.emplace_back(output_image);
        });

        dispatch_by_dtype(inputs[0]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            auto input = core::as_tensor<T>(inputs[0]);
            auto input_image = input->as_input_image(m_dev_, m_cmd_);
            objs_.emplace_back(input_image);
        });
        // accuracy picks conv2d.comp's weight format, so it has to come from
        // what the bytes MEAN: the int8_t container also carries bool masks,
        // fp8 and packed 4-bit weight payloads, none of which the int8 build
        // decodes.
        const int accuracy = core::image_accuracy_elem(
            inputs[1]->elem_kind(), "Conv", "input 1", /*allow_int8=*/true);
        dispatch_by_dtype(inputs[1]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            auto weight = core::as_tensor<T>(inputs[1]);
            auto weight_image =
                weight->as_input_image(m_dev_, m_cmd_, false, true);
            objs_.emplace_back(weight_image);
        });
        size_t scale_index = 2;
        if ((inputs.size() == 3 && accuracy != 2) ||
            (inputs.size() == 4 && accuracy == 2)) {
            dispatch_by_dtype(inputs[2]->dtype(), [&](auto type_tag) {
                using T = decltype(type_tag);
                auto bias = core::as_tensor<T>(inputs[2]);
                auto bias_buffer = bias->as_uniform_bufferview(m_dev_);
                objs_.emplace_back(bias_buffer);
            });
            scale_index++;
        } else {
            objs_.emplace_back(dummy_bufferview_or_throw());
        }

        if (accuracy == 2) {
            // has bias it is 3; no bias it is 2;
            dispatch_by_dtype(inputs[scale_index]->dtype(), [&](auto type_tag) {
                using T = decltype(type_tag);
                auto scale = core::as_tensor<T>(inputs[scale_index]);
                auto scale_buffer = scale->as_uniform_bufferview(m_dev_);
                objs_.emplace_back(scale_buffer);
            });
        } else {
            objs_.emplace_back(dummy_bufferview_or_throw());
        }

        auto out_gpu_shape = outputs[0]->getGPUShape();
        conv2d::GPUConv2dParam para;
        para.inputSize[0] = in_width;
        para.inputSize[1] = in_height;
        para.inputSize[2] = depth;
        para.inputSize[3] = batch;
        para.outputSize[0] = out_width;
        para.outputSize[1] = out_height;
        para.outputSize[2] = out_depth;
        para.outputSize[3] = out_batch;
        para.kernel_shape[0] = weight_shape[3];
        para.kernel_shape[1] = weight_shape[2];
        // ONNX spatial attribute order is H then W; the image conv shader
        // names the W axis `.x` and the H axis `.y`, so the pairs are swapped
        // here. They happened to agree on every symmetric (pads, strides,
        // dilations) model this path ran before; an asymmetric folded edge pad
        // is the first input that can tell them apart.
        para.stride[0] = strides_[1];
        para.stride[1] = strides_[0];
        para.padding[0] = pad_w;
        para.padding[1] = pad_h;
        para.dilation[0] = dilations_[1];
        para.dilation[1] = dilations_[0];

        para.groups = groups_;
        para.bias = ((inputs.size() > 2)) ? 1 : 0;
        para.transpose = inputs[1]->get_transpose() ? 1 : 0;
        para.pack = inputs[1]->get_pack() ? 1 : 0;
        para.activation = static_cast<int>(activation_);
        para.accuracy = accuracy;
        para.pad_mode = pad_mode_;

        submit(&para, UP_DIV(out_gpu_shape[0], 16),
               UP_DIV(out_gpu_shape[1], 16), out_gpu_shape[2]);
    }

    std::vector<int> kernel_shape_ = {0, 0};
    std::vector<int> strides_ = {1, 1};
    std::vector<int> pads_ = {0, 0};
    std::vector<int> dilations_ = {1, 1};
    int groups_ = 1;
    int pad_mode_ = 0;

    conv2d::ActivationMode activation_ = conv2d::ActivationMode::NONE;
};

// Conv2d buffer-backend (SSBO) op. Stride-1 ungrouped 3x3 / 1x1 float convs
// run as an implicit GEMM (single pass, see the igemm gate in execute()); the
// rest is direct convolution: one thread per output element [n,oc,oh,ow] (or
// per 8 columns for 3x3), accumulating IC/groups * KH * KW MACs in fp32.
// Mirrors the MatMulBuffer two-pass fp16 pattern: the reduce pass (this
// shader, fp16 build) writes fp32 results to a scratch buffer (one uint per
// output element — no half2 word race); the pack pass (buffer_matmul_pack,
// reused) packs two adjacent fp32 results into a half2 output word.
class Conv2dBuffer : public BufferFactory {
  public:
    explicit Conv2dBuffer(int fp16)
        : BufferFactory(OpType::CONV2D,
                        std::vector<VkDescriptorType>{
                            DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                            DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                            DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE},
                        sizeof(conv2d::Conv2dBufferPC), fp16) {
        update_after_bind_ = true;
    }

    // out, X, W, scratch, bias, per-channel scale.
    size_t bda_address_table_slots() const override { return 6; }

    void set_runtime_device(const std::shared_ptr<VulkanDevice> &dev,
                            const std::shared_ptr<VulkanCommandPool> &cmdpool,
                            VkPipelineCache cache = VK_NULL_HANDLE) override {
        BufferFactory::set_runtime_device(dev, cmdpool, cache);
        if (fp16_ != 0 && !pack_pipeline_) {
            bool use_uab = update_after_bind_ &&
                           dev->is_support_descriptor_update_after_bind();
            // The pack shader (buffer_matmul_pack) declares 4 bindings
            // (Out=0, Scratch=3); we bind 6 (matching the reduce pipeline) so
            // the same objs_ vector feeds both passes — the extra bias/scale
            // slots are inert in the pack shader.
            auto pack = resolve_spv("buffer_matmul_pack");
            pack_pipeline_ = std::make_unique<VulkanPipeline>(
                dev->getLogicalDevice(),
                std::vector<VkDescriptorType>{
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                    DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE},
                sizeof(MatMulPackPC), pack.first, static_cast<int>(pack.second),
                use_uab, 0, cache);
            for (auto &ds : pack_ds_) {
                ds = pack_pipeline_->allocDescriptorSets();
            }
            // Optional BDA pack: two direct addresses in a 32 B PC, no
            // descriptor set. Missing key (an older model subset) or a driver
            // refusal leaves the descriptor pack in charge.
            if (bda_ready()) {
                try {
                    auto spv = resolve_spv("buffer_matmul_pack_bda");
                    pack_bda_pipeline_ = std::make_unique<VulkanPipeline>(
                        dev->getLogicalDevice(),
                        std::vector<VkDescriptorType>{},
                        sizeof(MatMulPackBdaPC), spv.first,
                        static_cast<int>(spv.second), /*uab=*/false, 0, cache,
                        nullptr,
                        dev->is_support_device_generated_commands());
                } catch (const std::exception &) {
                    pack_bda_pipeline_.reset();
                }
            }
        }
    }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        // Same attribute parsing as Conv2dImage (strides/pads/dilations/group/
        // kernel_shape/auto_pad) plus fused activation (applied in the fp32
        // reduce domain before the pack pass).
        if (attributes.find("dilations") != attributes.end()) {
            dilations_ = parse_pair(attributes.at("dilations"));
        }
        if (attributes.find("group") != attributes.end()) {
            groups_ = std::stol(attributes.at("group"));
        }
        if (attributes.find("kernel_shape") != attributes.end()) {
            kernel_shape_ = parse_pair(attributes.at("kernel_shape"));
        }
        if (attributes.find("pads") != attributes.end()) {
            pads_ = parse_pair(attributes.at("pads"));
        }
        if (attributes.find("pad_mode") != attributes.end()) {
            pad_mode_ = std::stol(attributes.at("pad_mode")) != 0 ? 1 : 0;
        }
        if (attributes.find("strides") != attributes.end()) {
            strides_ = parse_pair(attributes.at("strides"));
        }
        if (attributes.find("auto_pad") != attributes.end()) {
            std::string auto_pad = attributes.at("auto_pad");
            if (auto_pad == "VALID") {
                pads_ = {0, 0};
            } else if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
                if (strides_[0] != 1 || strides_[1] != 1 ||
                    dilations_[0] != 1 || dilations_[1] != 1) {
                    throw std::invalid_argument("Only support stride=1 and "
                                                "dilation=1 for SAME auto_pad");
                }
                pads_ = {kernel_shape_[0] / 2, kernel_shape_[1] / 2};
            }
        }
        if (attributes.find("activation") != attributes.end()) {
            std::string activation = attributes.at("activation");
            if (activation == "Relu") {
                activation_ = conv2d::ActivationMode::RELU;
            } else if (activation == "Sigmoid") {
                activation_ = conv2d::ActivationMode::SIGMOID;
            } else if (activation == "Tanh") {
                activation_ = conv2d::ActivationMode::TANH;
            } else if (activation == "HardSwish") {
                activation_ = conv2d::ActivationMode::HARDSWISH;
            } else if (activation == "Mish") {
                activation_ = conv2d::ActivationMode::MISH;
            } else if (activation == "Relu6") {
                activation_ = conv2d::ActivationMode::RELU6;
            } else if (activation == "Swish") {
                activation_ = conv2d::ActivationMode::SWISH;
            } else {
                throw std::invalid_argument("Unsupported activation: " +
                                            activation);
            }
        }
    }

  private:
    // Same rule as Conv2dImage::parse_pair (see the comment there): a
    // one-element list is a broadcast, not a scalar, and must not reach
    // std::stol. Kept as written when it has >= 2 entries so the 3-D path's
    // [2] reads still have a third axis.
    std::vector<int> parse_pair(const std::string &raw) {
        if (raw.empty()) {
            return {1, 1};
        }
        std::vector<int> v;
        if (raw.front() == '[') {
            v = parse_attr_list<int>(raw);
        } else {
            v = {static_cast<int>(std::stol(raw))};
        }
        if (v.empty()) {
            return {1, 1};
        }
        if (v.size() == 1) {
            v.push_back(v.front());
        }
        return v;
    }

    struct alignas(16) MatMulPackPC {
        int total;
        int _pad0;
        int _pad1;
        int _pad2;
    };
    // Mirrors matmul_pack.comp's -DBDA push block (16 B scalars + out/scratch
    // addresses) and ops::MatMulBuffer's MatMulPackBdaPC.
    struct alignas(16) MatMulPackBdaPC {
        MatMulPackPC base;
        VkDeviceAddress out_addr;
        VkDeviceAddress scratch_addr;
    };
    static_assert(sizeof(MatMulPackBdaPC) == 32, "Conv2d pack BDA PC drift");

    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        std::vector<int> input_shape = inputs[0]->getShape();
        std::vector<int> weight_shape = inputs[1]->getShape();

        // Support both 2-D (4-D input NCHW) and 3-D (5-D input NCDHW)
        // convolution. A 2-D conv is the 3-D path with depth dims = 1, so the
        // host always fills the D fields and the shader's KD loop runs once.
        //
        // conv2d.comp dequantizes a byte-per-value weight (int8 or fp8) and
        // nothing else, so any other non-float kind reaching here would be read
        // as exponents. The 4-bit weight-only payload exists for the buffer
        // MatMul kernel only; a model that put one on a Conv has to say so
        // rather than compute plausibly wrong numbers.
        const core::ElemKind wkind = inputs[1]->elem_kind();
        const bool weight_fp8 = wkind == core::ElemKind::kFloat8E4M3FN ||
                                wkind == core::ElemKind::kFloat8E5M2;
        const bool weight_int8 = wkind == core::ElemKind::kInt8 || weight_fp8;
        if (!weight_int8) {
            core::require_float_elem(wkind, "Conv", "input 1");
        }
        int rank = static_cast<int>(input_shape.size());
        bool is_3d = (rank >= 5);
        // 1-D convolution (ONNX Conv on [N, C, L]) is the W-axis degenerate
        // case: H and D are 1, the single spatial attr maps to stride_w /
        // pad_w / dil_w and the kernel is [OC, IC, K] flattened exactly like
        // the 2-D weight's last axis. The MiniMax-H3 BigVGAN audio VAE is 256
        // such Convs ([N, C, L] in, [N, OC, L'] out); ConvTranspose already
        // accepts rank 3, and this is the Conv half.
        const bool is_1d = (rank == 3);
        if (is_1d) {
            if (weight_shape.size() != 3) {
                throw std::runtime_error(
                    "vkop: " + (name_.empty() ? std::string("Conv") : name_) +
                    " 1-D input needs a 3-D weight, got input rank " +
                    std::to_string(input_shape.size()) + " and weight rank " +
                    std::to_string(weight_shape.size()));
            }
        } else if (input_shape.size() < (is_3d ? 5u : 4u) ||
                   weight_shape.size() < (is_3d ? 5u : 4u)) {
            throw std::runtime_error(
                "vkop: " + (name_.empty() ? std::string("Conv") : name_) +
                " needs " + std::to_string(is_3d ? 5 : 4) +
                "-D operands, got input rank " +
                std::to_string(input_shape.size()) + " and weight rank " +
                std::to_string(weight_shape.size()));
        }
        int batch = input_shape[0];
        int depth = input_shape[1];
        int in_depth =
            is_1d ? 1 : (is_3d ? input_shape[2] : 1);
        int in_height =
            is_1d ? 1 : (is_3d ? input_shape[3] : input_shape[2]);
        int in_width =
            is_1d ? input_shape[2] : (is_3d ? input_shape[4] : input_shape[3]);
        int out_depth = weight_shape[0];
        // kernel_shape_: [KD,KH,KW] for 3-D, [KH,KW] for 2-D (parse_attr_list
        // keeps the full ONNX list). Fall back to weight dims when unset.
        int kd = is_3d ? (kernel_shape_.size() >= 3 ? kernel_shape_[0]
                                                    : weight_shape[2])
                       : 1;
        int kernel_h =
            is_1d ? 1
                  : (is_3d ? (kernel_shape_.size() >= 3 ? kernel_shape_[1]
                                                         : weight_shape[3])
                           : (kernel_shape_[0] == 0 ? weight_shape[2]
                                                    : kernel_shape_[0]));
        int kernel_w =
            is_1d ? (kernel_shape_[0] == 0 ? weight_shape[2]
                                           : kernel_shape_[0])
                  : (is_3d ? (kernel_shape_.size() >= 3 ? kernel_shape_[2]
                                                         : weight_shape[4])
                           : (kernel_shape_[1] == 0 ? weight_shape[3]
                                                    : kernel_shape_[1]));
        int stride_d = is_3d ? (strides_.size() >= 3 ? strides_[0] : 1) : 1;
        int stride_h =
            is_1d ? 1
                  : (is_3d ? (strides_.size() >= 3 ? strides_[1] : strides_[0])
                           : strides_[0]);
        int stride_w =
            is_1d ? strides_[0]
                  : (is_3d ? (strides_.size() >= 3 ? strides_[2] : strides_[1])
                           : strides_[1]);
        int pad_d = is_3d ? (pads_.size() >= 6 ? pads_[0] : 0) : 0;
        int pad_h =
            is_1d ? 0
                  : (is_3d ? (pads_.size() >= 6 ? pads_[2] : pads_[0])
                           : pads_[0]);
        int pad_w =
            is_1d ? pads_[0]
                  : (is_3d ? (pads_.size() >= 6 ? pads_[3] : pads_[1])
                           : pads_[1]);
        int dil_d = is_3d ? (dilations_.size() >= 3 ? dilations_[0] : 1) : 1;
        int dil_h =
            is_1d ? 1
                  : (is_3d ? (dilations_.size() >= 3 ? dilations_[1]
                                                     : dilations_[0])
                           : dilations_[0]);
        int dil_w =
            is_1d ? dilations_[0]
                  : (is_3d ? (dilations_.size() >= 3 ? dilations_[2]
                                                     : dilations_[1])
                           : dilations_[1]);
        // ONNX pads for 3-D are [d_begin, d_end, h_begin, h_end, w_begin,
        // w_end]; use the begin pads (d_begin, h_begin, w_begin).
        if (is_3d && pads_.size() >= 6) {
            pad_d = pads_[0];
            pad_h = pads_[2];
            pad_w = pads_[4];
        }
        int pad_d_end = pad_d;
        int pad_h_end = pad_h;
        int pad_w_end = pad_w;
        if (is_1d) {
            // ONNX 1-D Conv pads are [w_begin, w_end]; a symmetric export
            // repeats the value (parse_pair turns a one-long list into that),
            // an asymmetric one does not. The kernel's coordinate uses only
            // the begin pad; the end pad shapes out_width.
            pad_w_end = pads_.size() >= 2 ? pads_[1] : pad_w;
        }
        if (pad_mode_ != 0) {
            // Folded Pad(mode=edge): `pads_` is the aggregate spatial pads
            // [begin..., end...] (ONNX Conv attribute order).
            if (is_1d) {
                pad_h = 0;
                pad_h_end = 0;
                pad_d = 0;
                pad_d_end = 0;
                pad_w = pads_.empty() ? 0 : pads_[0];
                pad_w_end = pads_.size() >= 2 ? pads_[1] : pad_w;
            } else if (!is_3d) {
                if (pads_.size() >= 4) {
                    pad_h = pads_[0];
                    pad_w = pads_[1];
                    pad_h_end = pads_[2];
                    pad_w_end = pads_[3];
                } else {
                    pad_h = pads_.empty() ? 0 : pads_[0];
                    pad_w = pads_.size() >= 2 ? pads_[1] : pad_h;
                    pad_h_end = pad_h;
                    pad_w_end = pad_w;
                }
            } else if (pads_.size() >= 6) {
                pad_d = pads_[0];
                pad_h = pads_[1];
                pad_w = pads_[2];
                pad_d_end = pads_[3];
                pad_h_end = pads_[4];
                pad_w_end = pads_[5];
            }
        }
        const int pad_d_total =
            pad_mode_ != 0 ? pad_d + pad_d_end : 2 * pad_d;
        const int pad_h_total =
            pad_mode_ != 0 ? pad_h + pad_h_end : 2 * pad_h;
        const int pad_w_total =
            (is_1d || pad_mode_ != 0) ? pad_w + pad_w_end : 2 * pad_w;
        int out_d =
            ((in_depth + pad_d_total - dil_d * (kd - 1) - 1) / stride_d) + 1;
        int out_height =
            ((in_height + pad_h_total - dil_h * (kernel_h - 1) - 1) / stride_h) +
            1;
        int out_width =
            ((in_width + pad_w_total - dil_w * (kernel_w - 1) - 1) / stride_w) +
            1;
        std::vector<int> out_shape =
            is_1d ? std::vector<int>{batch, out_depth, out_width}
                  : (is_3d ? std::vector<int>{batch, out_depth, out_d,
                                              out_height, out_width}
                           : std::vector<int>{batch, out_depth, out_height,
                                              out_width});
        int total = batch * out_depth * out_d * out_height * out_width;
        bool has_bias =
            weight_int8 ? (inputs.size() == 4) : (inputs.size() > 2);
        // Register-blocked 3x3 path: one thread per CONV_OW_BLOCK contiguous
        // output columns. The shader body assumes stride_w == 1 and
        // dil_w == 1 (its tap offsets are ow0 + r + kx - pad_w) and stages
        // exactly KW == 3 weights, so everything else stays on the element
        // path. OW >= CONV_OW_BLOCK keeps a chunk from being mostly masked-off
        // tail; the tail chunk itself is handled in the shader.
        //
        // int8 weights take this path too: conv_row3 decodes the three taps as
        // signed bytes and applies the per-output-channel scale to the finished
        // row sum (see w8_at / the w8 branch there). That matters for real QDQ
        // models, whose quantized convs are overwhelmingly 3x3 stride-1 -- the
        // element path this used to fall back to is several times slower.
        //
        // VKOP_CONV_ELEM_ONLY=1 pins the element path so the two can be A/B'd
        // on one shape (benchmark/bench_conv_int8.cpp drives it).
        static const bool conv_elem_only =
            std::getenv("VKOP_CONV_ELEM_ONLY") != nullptr;
        const bool row_blocked = pad_mode_ == 0 && kernel_w == 3 &&
                                 stride_w == 1 && dil_w == 1 &&
                                 out_width >= conv2d::CONV_OW_BLOCK &&
                                 !conv_elem_only;
        const int ow_blk = row_blocked ? conv2d::CONV_OW_BLOCK : 1;

        // Implicit-GEMM route (conv_igemm3 / conv_igemm1 in
        // buffer/conv2d.comp, both the fp32 and the fp16 module): 128x128 (or
        // 64x256) output tiles, fp32 accumulation, the output written directly
        // (in the fp16 build that also drops the scratch + pack pass). It takes
        // 3x3 (any pad) and 1x1 (pad 0) convs with float weights, groups 1,
        // stride 1, dilation 1. A rank-5 [N,C,1,H,W] conv with KD == 1 is a 2-D
        // conv and qualifies. Everything else keeps the direct kernels: byte
        // weights, groups, strides, dilations, real 3-D convs, other kernel
        // sizes -- and, in fp16, odd channel or width counts, because that
        // build moves half pairs as one word (an odd IC would misalign weight
        // rows, an odd IW / OW input or output rows). Fewer than
        // CONV_IGEMM_MIN_OC output channels also stay direct: a 64/128-row tile
        // would be mostly idle (the VAE's 144->4 conv_out ran 4.4x slower on
        // it). VKOP_CONV_NO_IGEMM=1 pins the direct kernels for A/B runs.
        static const bool conv_no_igemm =
            std::getenv("VKOP_CONV_NO_IGEMM") != nullptr;
        const std::type_info &act_t =
            fp16_ != 0 ? typeid(uint16_t) : typeid(float);
        const bool ig_ok =
            pad_mode_ == 0 && !is_1d && !weight_int8 &&
            inputs[0]->dtype() == act_t &&
            inputs[1]->dtype() == act_t && outputs[0]->dtype() == act_t &&
            groups_ == 1 && stride_h == 1 && stride_w == 1 && dil_h == 1 &&
            dil_w == 1 && kd == 1 && in_depth == 1 && out_d == 1 &&
            pad_d == 0 && out_height > 0 && out_width > 0 &&
            out_depth >= conv2d::CONV_IGEMM_MIN_OC &&
            (fp16_ == 0 || depth % 2 == 0) &&
            !conv_no_igemm;
        const bool fp16_even_w =
            fp16_ == 0 || (in_width % 2 == 0 && out_width % 2 == 0);
        const bool fp16_even_p =
            fp16_ == 0 || (out_height * out_width) % 2 == 0;
        int igemm = 0;
        int ig_tm = 128; // output channels per tile
        int ig_tn = 128; // output pixels per tile
        if (ig_ok && kernel_h == 3 && kernel_w == 3 && fp16_even_w) {
            // Two tiles, the same 8x8 block per lane. 64 channels x 256 pixels
            // is the default: it was faster even where both grids are full
            // (1152 -> 1152 @64x64: 13.4 vs 14.9 ms -- a SIMD's 32 lanes then
            // share one tile row, so every A fetch is a single broadcast), and
            // it wastes less on channel counts just past a multiple of 128
            // (144 / 288 / 576 keep 75% / 90% / 100% of the rows busy instead
            // of 56% / 75% / 90%). 128 x 128 is kept for small maps (< 512
            // output pixels), where a 256-pixel tile would mostly be padding.
            // VKOP_CONV_IGEMM_M128=1 pins the 128x128 tile for A/B runs.
            const int rem = out_depth % 128;
            const bool small_map = out_height * out_width < 512;
            static const bool conv_igemm_m128 =
                std::getenv("VKOP_CONV_IGEMM_M128") != nullptr;
            if ((!small_map || (rem != 0 && rem <= 64)) && !conv_igemm_m128) {
                ig_tm = 64;
                ig_tn = 256;
            }
            // Narrowest power-of-two tile width (16..128) that spans OW, so
            // narrow maps fill the pixel tile with more rows instead of
            // masking off columns.
            int tw = 16;
            while (tw < 128 && tw < out_width) {
                tw *= 2;
            }
            igemm = tw | (ig_tm == 64 ? 0x100 : 0);
        } else if (ig_ok && kernel_h == 1 && kernel_w == 1 && pad_h == 0 &&
                   pad_w == 0 && fp16_even_p) {
            igemm = 128;
        }
        // VKOP_CONV_DEBUG=1: one line per dispatch with the geometry and the
        // kernel it took (igemm<pc.igemm> / row8 / elem1).
        if (std::getenv("VKOP_CONV_DEBUG")) {
            const char *route =
                igemm != 0 ? "igemm" : (row_blocked ? "row" : "elem");
            std::fprintf(
                stderr,
                "[conv] %s N%d IC%d %dx%dx%d -> OC%d %dx%dx%d k%dx%dx%d "
                "s%d,%d p%d,%d d%d,%d g%d byte_w=%d fp16=%d route=%s%d\n",
                name_.c_str(), batch, depth, in_depth, in_height, in_width,
                out_depth, out_d, out_height, out_width, kd, kernel_h, kernel_w,
                stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups_,
                weight_int8 ? 1 : 0, fp16_, route, igemm != 0 ? igemm : ow_blk);
        }

        // int8 weight-only quantization: weight (inputs[1]) is int8 and a
        // per-output-channel scale is appended as the last input. Layout:
        //   fp32/fp16, no bias : [X, W]
        //   fp32/fp16, w/ bias : [X, W, bias]
        //   int8,     no bias : [X, W_int8, scale]
        //   int8,     w/ bias : [X, W_int8, bias, scale]
        size_t bias_index = 2;
        size_t scale_index = weight_int8 ? (has_bias ? 3 : 2) : 0;
        // Reduce pipeline bindings: [out, X, W, scratch/dummy, bias/dummy,
        // scale/dummy].
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->num_elements() != total) {
                output->resize(out_shape);
            }
            bind_ssbo<T>(outputs[0], /*is_output=*/true);
        });
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            bind_ssbo<T>(inputs[0], /*is_output=*/false); // X
        });
        dispatch_by_dtype(inputs[1]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            bind_ssbo<T>(inputs[1], /*is_output=*/false); // W
        });

        if (fp16_ != 0 && igemm == 0) {
            // fp16 two-pass: scratch holds fp32 reduce results (one uint per
            // output element). Clamp empty (total==0) to a 16-byte dummy —
            // vkCreateBuffer rejects size 0 on Intel, and the dispatch is 0
            // threads anyway.
            size_t scratch_bytes = static_cast<size_t>(total) * sizeof(float);
            if (scratch_bytes == 0) {
                scratch_bytes = 16;
            }
            scratch_ = std::make_shared<VulkanBuffer>(
                m_dev_, scratch_bytes,
                STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            objs_.emplace_back(scratch_);
        } else {
            objs_.emplace_back(dummy_buffer_);
        }

        if (has_bias) {
            dispatch_by_dtype(inputs[bias_index]->dtype(), [&](auto type_tag) {
                using T = decltype(type_tag);
                bind_ssbo<T>(inputs[bias_index], /*is_output=*/false); // bias
            });
        } else {
            objs_.emplace_back(dummy_buffer_);
        }

        if (weight_int8) {
            // The shader reads the scale as raw fp32 (uintBitsToFloat), and
            // the optimizer / imported-QDQ fold both emit a FLOAT table even
            // in an fp16 graph. Refuse anything else rather than reading half
            // words as floats.
            if (scale_index >= inputs.size() || !inputs[scale_index] ||
                inputs[scale_index]->elem_kind() !=
                    core::ElemKind::kFloat32) {
                throw std::runtime_error(
                    "vkop: Conv byte-weight dequant scale must be a float32 "
                    "table appended as the last input");
            }
            dispatch_by_dtype(inputs[scale_index]->dtype(), [&](auto type_tag) {
                using T = decltype(type_tag);
                bind_ssbo<T>(inputs[scale_index], /*is_output=*/false); // scale
            });
        } else {
            objs_.emplace_back(dummy_buffer_);
        }

        conv2d::Conv2dBufferPC pc{};
        pc.N = batch;
        pc.IC = depth;
        pc.ID = in_depth;
        pc.IH = in_height;
        pc.IW = in_width;
        pc.OC = out_depth;
        pc.OD = out_d;
        pc.OH = out_height;
        pc.OW = out_width;
        pc.KD = kd;
        pc.KH = kernel_h;
        pc.KW = kernel_w;
        pc.stride_d = stride_d;
        pc.stride_h = stride_h;
        pc.stride_w = stride_w;
        pc.pad_d = pad_d;
        pc.pad_h = pad_h;
        pc.pad_w = pad_w;
        pc.dil_d = dil_d;
        pc.dil_h = dil_h;
        pc.dil_w = dil_w;
        pc.groups = groups_;
        pc.has_bias = has_bias ? 1 : 0;
        pc.fp32 = (fp16_ != 0) ? 0 : 1;
        pc.activation = static_cast<int>(activation_);
        pc.weight_int8 = weight_int8 ? 1 : 0;
        // fp8 rides on weight_int8 (same kernels, same per-channel scale); only
        // the byte-to-float step differs, and fp8_e5m2 picks the grid. Same
        // pair as GpuMatMulParam's fp8 / fp8_e5m2.
        pc.fp8 = weight_fp8 ? 1 : 0;
        pc.fp8_e5m2 = wkind == core::ElemKind::kFloat8E5M2 ? 1 : 0;
        pc.ow_blk = ow_blk;
        pc.igemm = igemm;
        pc.pad_mode = pad_mode_;

        // Apple: the 3x3 fp16 shape on 8x8x8 cooperative matrices
        // (conv_coop8.comp, MoltenVK only), 64 channels x 64 pixels of one
        // output row per workgroup. Needs whole 16-channel K groups and
        // whole 64-pixel row segments; anything else keeps the SIMT tile.
        if (igemm != 0 && fp16_ != 0 && kernel_h == 3 && kernel_w == 3 &&
            pad_h == 1 && pad_w == 1 && depth % 16 == 0 &&
            out_width % 64 == 0 && in_width == out_width &&
            in_height == out_height) {
            // Widest row segment that tiles OW: 256, 128 or 64 pixels.
            const int c8v = out_width % 256 == 0 ? 0
                            : out_width % 128 == 0 ? 1 : 2;
            const int c8px = 256 >> c8v;
            if (VulkanPipeline *c8 = coop8_pipeline(c8v)) {
                if (std::getenv("VKOP_CONV_DEBUG")) {
                    std::fprintf(stderr, "[conv] %s -> coop8\n", name_.c_str());
                }
                VkDescriptorSet &c8ds = coop8_ds_[c8v][m_id_];
                if (!c8ds) {
                    c8ds = c8->allocDescriptorSets();
                }
                fillWriteDescriptorSets(c8ds);
                c8->updateDescriptorSets(writes_);
                m_cmd_->bind(*c8, c8ds);
                m_cmd_->push_constants(*c8, static_cast<uint32_t>(pc_size_),
                                       &pc);
                dispatch_and_record(out_height * (out_width / c8px),
                                    UP_DIV(out_depth, 64), batch, &pc);
                return;
            }
        }
        if (igemm != 0) {
            // One workgroup per (ig_tm channels x ig_tn pixels) tile; single
            // pass.
            int tiles = 0;
            if (kernel_w == 1) {
                tiles = UP_DIV(out_height * out_width, 128);
            } else {
                const int tw = igemm & 0xFF;
                tiles = UP_DIV(out_width, tw) * UP_DIV(out_height, ig_tn / tw);
            }
            submit(&pc, tiles, UP_DIV(out_depth, ig_tm), batch);
            return;
        }

        // gid space: output elements for the element path, (row, chunk) pairs
        // for the blocked path.
        const int items = ow_blk > 1 ? batch * out_depth * out_d * out_height *
                                           ((out_width + ow_blk - 1) / ow_blk)
                                     : total;
        if (weight_fp8) {
            ensure_fp8_hw_pipeline();
        }
        submit(&pc, UP_DIV(items, 256), 1, 1);

        if (fp16_ != 0) {
            // Barrier: flush reduce's scratch writes for pack's reads.
            scratch_->shaderWriteBarrier(m_cmd_->get());

            int nwords = (total + 1) / 2;
            if (pack_bda_pipeline_) {
                auto out_buf = std::dynamic_pointer_cast<VulkanBuffer>(objs_[0]);
                auto scratch_buf =
                    std::dynamic_pointer_cast<VulkanBuffer>(objs_[3]);
                if (out_buf && scratch_buf && out_buf->hasDeviceAddress() &&
                    scratch_buf->hasDeviceAddress()) {
                    MatMulPackBdaPC bpc{};
                    bpc.base.total = total;
                    bpc.out_addr = out_buf->getDeviceAddress();
                    bpc.scratch_addr = scratch_buf->getDeviceAddress();
                    if ((bpc.out_addr % 4) == 0 && (bpc.scratch_addr % 4) == 0) {
                        if (std::getenv("VKOP_BDA_DEBUG")) {
                            std::fprintf(stderr,
                                         "[bda] conv pack key="
                                         "buffer_matmul_pack_bda\n");
                        }
#ifdef VK_EXT_device_generated_commands
                        if (m_cmd_ && m_dev_) {
                            if (!pack_dgc_submitter_) {
                                pack_dgc_submitter_ =
                                    std::make_unique<DgcSubmitter>();
                            }
                            if (pack_dgc_submitter_->submit(
                                    *m_cmd_, m_dev_,
                                    pack_bda_pipeline_.get(), sizeof(bpc), &bpc,
                                    UP_DIV(nwords, 256), 1, 1)) {
                                if (replay_enabled_) {
                                    record_fingerprint(&bpc, UP_DIV(nwords, 256),
                                                       1, 1, sizeof(bpc));
                                }
                                return;
                            }
                        }
#endif
                        m_cmd_->bind_pipeline(*pack_bda_pipeline_);
                        m_cmd_->push_constants(*pack_bda_pipeline_, sizeof(bpc),
                                               &bpc);
                        dispatch_and_record(UP_DIV(nwords, 256), 1, 1, &bpc,
                                            sizeof(bpc));
                        return;
                    }
                }
            }
            MatMulPackPC pack_pc{};
            pack_pc.total = total;

            fillPackDescriptorSet(pack_ds_[m_id_]);
            pack_pipeline_->updateDescriptorSets(pack_writes_);
            m_cmd_->bind(*pack_pipeline_, pack_ds_[m_id_]);
            m_cmd_->push_constants(*pack_pipeline_, sizeof(MatMulPackPC),
                                   &pack_pc);
            m_cmd_->dispatch(UP_DIV(nwords, 256), 1, 1);
        }
    }

    void fillPackDescriptorSet(VkDescriptorSet ds) {
        pack_writes_.resize(objs_.size());
        for (size_t i = 0; i < objs_.size(); ++i) {
            pack_writes_[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            pack_writes_[i].dstSet = ds;
            pack_writes_[i].dstBinding = static_cast<uint32_t>(i);
            pack_writes_[i].dstArrayElement = 0;
            pack_writes_[i].descriptorCount = 1;
            pack_writes_[i].descriptorType = DESCRIPTOR_TYPE_STORAGE;
            switch (objs_[i]->getResourceType()) {
            case ResourceType::VK_BUFFER:
                pack_writes_[i].pBufferInfo =
                    std::get<VkDescriptorBufferInfo *>(
                        objs_[i]->getDescriptorInfo());
                break;
            default:
                break;
            }
        }
    }

    // Resolve the fp8 hardware-decode module once per op. Three gates, and any
    // one missing leaves fp8_hw_pipeline_ null so the software decode in the
    // portable module stays in charge:
    //   1. the device enabled shader_float8 (a build against headers carrying
    //      VkPhysicalDeviceShaderFloat8FeaturesEXT),
    //   2. the archive carries the key (CMake emits it only when this glslc
    //      understood GL_EXT_float_e4m3),
    //   3. the driver accepts the pipeline.
    // A driver refusal is latched; a missing key is per-model (the op's own
    // archive), so it is not.
    void ensure_fp8_hw_pipeline() {
        if (fp8_hw_pipeline_ || fp8_hw_tried_) {
            return;
        }
        if (!m_dev_ || !m_dev_->device_traits().shader_float8) {
            if (std::getenv("VKOP_SHADER_DEBUG")) {
                const bool have_dev = m_dev_ != nullptr;
                const bool f8 =
                    have_dev && m_dev_->device_traits().shader_float8;
                std::fprintf(stderr,
                             "[shaders] conv fp8 skipped: device=%d f8=%d\n",
                             have_dev ? 1 : 0, f8 ? 1 : 0);
            }
            return;
        }
        fp8_hw_tried_ = true;
        // Two builds: the fp16 one shares the reduce/pack two-pass structure of
        // the portable module, so the op must pick the same dtype variant it
        // would have resolved for the primary.
        const char *key =
            fp16_ != 0 ? "buffer_conv2d_fp8_hw_fp16" : "buffer_conv2d_fp8_hw";
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv(key);
        } catch (const std::exception &e) {
            // Absent is the ordinary state on a build whose glslc predates
            // GL_EXT_float_e4m3, so this is silent by design.
            if (std::getenv("VKOP_SHADER_DEBUG")) {
                std::fprintf(stderr, "[shaders] conv fp8 key %s missing: %s\n",
                             key, e.what());
            }
            return;
        }
        try {
            bool use_uab = update_after_bind_ &&
                           m_dev_->is_support_descriptor_update_after_bind();
            fp8_hw_pipeline_ = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(), types_, pc_size_, spv.first,
                static_cast<int>(spv.second), use_uab, required_subgroup_size_,
                VK_NULL_HANDLE);
            for (auto &ds : fp8_hw_ds_) {
                ds = fp8_hw_pipeline_->allocDescriptorSets();
            }
            if (std::getenv("VKOP_SHADER_DEBUG")) {
                std::fprintf(stderr, "[shaders] conv fp8 hw key=%s\n", key);
            }
        } catch (const std::exception &e) {
            fp8_hw_pipeline_.reset();
            std::fprintf(stderr,
                         "[vkop] conv fp8 hardware-decode pipeline rejected "
                         "(%s); fp8 weights keep the software decode\n",
                         e.what());
        }
    }

    // The coopmat implicit-GEMM module (conv_coop8.comp). Off-spec on
    // MoltenVK (the driver does not list VK_KHR_cooperative_matrix but lowers
    // 8x8 coopmats to simdgroup_matrix). That lowering is Apple-GPU only, so
    // it is built on MoltenVK + vendor 0x106B; a missing archive key or a
    // refused pipeline keeps the SIMT kernels.
    // VKOP_CONV_COOP8=0 turns it off.
    // v: 0 = 256-pixel rows (buffer_conv_coop8), 1 = 128, 2 = 64.
    VulkanPipeline *coop8_pipeline(int v) {
        if (coop8_pipeline_[v] || coop8_tried_[v]) {
            return coop8_pipeline_[v].get();
        }
        coop8_tried_[v] = true;
        static const char *const kKeys[3] = {"buffer_conv_coop8",
                                             "buffer_conv_coop8_p128",
                                             "buffer_conv_coop8_p64"};
        static const bool conv_coop8_off = [] {
            const char *env = std::getenv("VKOP_CONV_COOP8");
            return env && std::atoi(env) == 0;
        }();
        if (conv_coop8_off ||
            !core::device_supports_apple_coop8(m_dev_->device_traits())) {
            return nullptr;
        }
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv(kKeys[v]);
        } catch (const std::exception &) {
            return nullptr;
        }
        try {
            bool use_uab = update_after_bind_ &&
                           m_dev_->is_support_descriptor_update_after_bind();
            coop8_pipeline_[v] = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(), types_, pc_size_, spv.first,
                static_cast<int>(spv.second), use_uab, 0, VK_NULL_HANDLE);
        } catch (const std::exception &e) {
            coop8_pipeline_[v].reset();
            std::fprintf(stderr,
                         "[vkop] coop8 Conv2d module rejected (%s); keeping "
                         "the SIMT implicit GEMM\n",
                         e.what());
        }
        return coop8_pipeline_[v].get();
    }
    std::unique_ptr<VulkanPipeline> coop8_pipeline_[3];
    VkDescriptorSet coop8_ds_[3][vkop::kInflight] = {};
    bool coop8_tried_[3] = {false, false, false};

    // Same body as Operator::submit, but binds the fp8 module when one was
    // built. Kept as an override rather than a branch inside the base class so
    // ops that have no second module pay nothing.
    //
    // Deliberately skips bda_submit_table() on the fp8 branch. There is no
    // -DBDA -DFP8_HW conv module, so the BDA table would bind the portable
    // module's software decode -- correct, but it gives up the hardware
    // conversion this branch exists for, and the measurement says the decode
    // (111 vs 38 GB/s on matmul) outweighs the descriptor-write saving BDA
    // buys. A model with an fp8 weight therefore runs the fp8 module on the
    // descriptor path even under VKOP_BDA=1.
    void submit(void *ptr, int width, int height, int layers) override {
        if (!fp8_hw_pipeline_) {
            Operator::submit(ptr, width, height, layers);
            return;
        }
        if (!fp8_hw_ds_[m_id_]) {
            fp8_hw_ds_[m_id_] = fp8_hw_pipeline_->allocDescriptorSets();
        }
        fillWriteDescriptorSets(fp8_hw_ds_[m_id_]);
        fp8_hw_pipeline_->updateDescriptorSets(writes_);
        m_cmd_->bind(*fp8_hw_pipeline_, fp8_hw_ds_[m_id_]);
        if (ptr) {
            m_cmd_->push_constants(*fp8_hw_pipeline_,
                                   static_cast<uint32_t>(pc_size_), ptr);
        }
        dispatch_and_record(width, height, layers, ptr);
    }

    void retire_dgc() override {
        Operator::retire_dgc();
#ifdef VK_EXT_device_generated_commands
        if (pack_dgc_submitter_) {
            pack_dgc_submitter_->retire();
        }
#endif
    }

    std::shared_ptr<VulkanBuffer> scratch_;
    std::unique_ptr<VulkanPipeline> pack_pipeline_;
    std::unique_ptr<VulkanPipeline> pack_bda_pipeline_;
#ifdef VK_EXT_device_generated_commands
    // Destroyed before pack_bda_pipeline_ (declared after it).
    std::unique_ptr<DgcSubmitter> pack_dgc_submitter_;
#endif
    VkDescriptorSet pack_ds_[vkop::kInflight] = {nullptr};
    std::vector<VkWriteDescriptorSet> pack_writes_;
    // The fp8 hardware-decode build (-DFP8_HW), resolved lazily on the first
    // dispatch whose weight is fp8. A separate module because OpCapability
    // Float8EXT is module-wide: the portable module cannot carry a runtime
    // branch to it. nullptr (no key in the archive, or the driver refused it)
    // leaves the software decode in charge, which is a slowdown, not a wrong
    // answer.
    std::unique_ptr<VulkanPipeline> fp8_hw_pipeline_;
    VkDescriptorSet fp8_hw_ds_[vkop::kInflight] = {nullptr};
    bool fp8_hw_tried_ = false;

    std::vector<int> kernel_shape_ = {0, 0};
    std::vector<int> strides_ = {1, 1};
    std::vector<int> pads_ = {0, 0};
    std::vector<int> dilations_ = {1, 1};
    int groups_ = 1;
    int pad_mode_ = 0;
    conv2d::ActivationMode activation_ = conv2d::ActivationMode::NONE;
};
// PIMPL façade: buffer SSBO impl when backend_buffer is set, else image.
class Conv2d : public PimplFacade {
  public:
    Conv2d(int fp16, bool backend_buffer) : PimplFacade(OpType::CONV2D) {
        if (backend_buffer) {
            impl_ =
                std::unique_ptr<Operator>(std::make_unique<Conv2dBuffer>(fp16));
        } else {
            impl_ = std::make_unique<Conv2dImage>(fp16);
        }
    }
};

} // namespace ops
} // namespace vkop
#endif // OPS_OCONV2D_HPP_