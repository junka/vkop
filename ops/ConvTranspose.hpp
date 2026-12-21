// Copyright 2026 @junka
#ifndef OPS_CONVTRANSPOSE_HPP_
#define OPS_CONVTRANSPOSE_HPP_

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/Tensor.hpp"
#include "ops/BufferBase.hpp"
#include "ops/Operator.hpp"
#include "ops/PimplFacade.hpp"

namespace vkop {
namespace ops {
namespace convtranspose {

// Push constant block for shaders/buffer/convtranspose.comp. Field order and
// types must match the GLSL block exactly (it is declared field-for-field).
//
// 32 ints = 128 bytes, exactly the push-constant limit.
//
// The D fields carry a 1-D or 2-D convolution the same way Conv2dBuffer does:
// a 1-D ConvTranspose ([N,C,L] / [C,Cout/g,K]) is ID = IH = KD = KH = 1 with
// unit strides/pads/dilations there, and a 2-D one is ID = KD = 1, so the
// shader's outer loops run once and the same kernel serves all three ranks.
struct alignas(16) ConvTransposePC {
    int N, IC, ID, IH, IW; // input  [N, IC, ID, IH, IW]
    int OC, OD, OH, OW;    // output [N, OC, OD, OH, OW]
    int KD, KH, KW;        // kernel (from the weight, or kernel_shape)
    int stride_d, stride_h, stride_w;
    int pad_d, pad_h, pad_w; // BEGIN pads only; the read side never needs ends
    int dil_d, dil_h, dil_w;
    int groups;
    int has_bias;
    int ocg; // OC / groups — output channels per group
    int icg; // IC / groups — input  channels per group
    // 1 = edge-padding folded from Pad(mode=edge): the input is treated as
    // padded by edge_begin/edge_end replicated samples before the transposed
    // conv, and out-of-range padded positions read the clamped border.
    int pad_mode;
    // Edge-mode pad begin/end per spatial axis, packed (h << 16) | (w & 0xFFFF)
    // so the 2-D pair fits one int each (ConvTranspose is 1-D/2-D only).
    int edge_begin;
    int edge_end;
    // Output crop folded from a following Slice (out_crop attr), same packing
    // as edge_begin/edge_end. The kernel evaluates the natural output at
    // coordinate ow + crop_begin_w and the host sizes the output to
    // natural - begin - end.
    int crop_begin;
    int crop_end;
    // 0 = none; 1..7 = the standard pointwise activations shared with
    // shaders/common/activation.comp (ACTIVATION_*: Relu, Sigmoid, Tanh,
    // HardSwish, Mish, Relu6, Swish); 8 = Snake (`x + sin(alpha*x)^2 * ib`,
    // per output channel, table in binding 4 laid out [2, OC]: alpha row then
    // ib row).
    int activation;
    // Weight format bits: bit 0 = one byte per value (int8 or fp8) with a
    // per-output-channel fp32 scale in binding 5; bit 1 = fp8 grid; bit 2 =
    // fp8 E5M2 (else E4M3). 0 = the graph's float weight storage.
    int weight_flags;
};
// 32 ints = 128 B of fields (alignas(16) adds nothing more). The
// push-constant range covers the fields.
static_assert(sizeof(ConvTransposePC) == 128,
              "ConvTransposePC is 32 ints = 128 bytes");
static_assert(offsetof(ConvTransposePC, ocg) == 92,
              "ConvTransposePC field order drifted from the GLSL block");
static_assert(offsetof(ConvTransposePC, icg) == 96,
              "ConvTransposePC field order drifted from the GLSL block");
static_assert(offsetof(ConvTransposePC, pad_mode) == 100,
              "ConvTransposePC field order drifted from the GLSL block");
static_assert(offsetof(ConvTransposePC, edge_begin) == 104,
              "ConvTransposePC field order drifted from the GLSL block");
static_assert(offsetof(ConvTransposePC, edge_end) == 108,
              "ConvTransposePC field order drifted from the GLSL block");
static_assert(offsetof(ConvTransposePC, crop_begin) == 112,
              "ConvTransposePC field order drifted from the GLSL block");
static_assert(offsetof(ConvTransposePC, crop_end) == 116,
              "ConvTransposePC field order drifted from the GLSL block");
static_assert(offsetof(ConvTransposePC, activation) == 120,
              "ConvTransposePC field order drifted from the GLSL block");
static_assert(offsetof(ConvTransposePC, weight_flags) == 124,
              "ConvTransposePC field order drifted from the GLSL block");

} // namespace convtranspose

// ONNX ConvTranspose, buffer (SSBO) backend only.
//
// The graph's ONNX node is `ConvTranspose`; the weight is
//   [IC, OC/group, kD, kH, kW]     (note the order — Conv's is the transpose
//                                   of this, which is the usual source of a
//                                   silently wrong result)
// and the op maps each input position to the outputs its kernel taps reach,
// which the kernel evaluates output-side (see the shader header comment).
//
// Semantics implemented: `group`, `strides`, `pads`, `dilations`,
// `output_padding`, `output_shape`, `kernel_shape`, and the `auto_pad`
// SAME_UPPER / SAME_LOWER / VALID forms (SAME is resolved into explicit pads
// and an exact output size here, because ONNX defines the SAME output size as
// `in * stride` and the generic formula does not land on it).
//
// fp32 and fp16 both run one thread per output element; the fp16 build stores
// `float16_t` directly, so no pack pass is needed (unlike Conv2d's half2
// convention) and accumulation stays fp32.
class ConvTransposeBuffer : public BufferFactory {
  public:
    explicit ConvTransposeBuffer(int fp16)
        : BufferFactory(OpType::CONVTRANSPOSE,
                        std::vector<VkDescriptorType>{
                            DESCRIPTOR_TYPE_STORAGE, // output
                            DESCRIPTOR_TYPE_STORAGE, // input x
                            DESCRIPTOR_TYPE_STORAGE, // weight
                            DESCRIPTOR_TYPE_STORAGE, // bias (or placeholder)
                            DESCRIPTOR_TYPE_STORAGE, // Snake [2, OC] (or placeholder)
                            DESCRIPTOR_TYPE_STORAGE, // dequant scale [OC] (or placeholder)
                        },
                        sizeof(convtranspose::ConvTransposePC), fp16) {}

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        auto has = [&attributes](const char *k) {
            return attributes.find(k) != attributes.end();
        };
        if (has("strides")) {
            strides_ = parseAttrList(attributes.at("strides"));
        }
        if (has("pads")) {
            pads_ = parseAttrList(attributes.at("pads"));
            pads_set_ = true;
        }
        if (has("pad_mode")) {
            pad_mode_ = std::stol(attributes.at("pad_mode")) != 0 ? 1 : 0;
        }
        if (has("out_crop")) {
            out_crop_ = parseAttrList(attributes.at("out_crop"));
        }
        if (has("activation")) {
            const std::string act = attributes.at("activation");
            if (act.empty() || act == "None") {
                activation_ = 0;
            } else if (act == "Snake") {
                activation_ = 8;
            } else if (act == "Relu") {
                activation_ = 1;
            } else if (act == "Sigmoid") {
                activation_ = 2;
            } else if (act == "Tanh") {
                activation_ = 3;
            } else if (act == "HardSwish") {
                activation_ = 4;
            } else if (act == "Mish") {
                activation_ = 5;
            } else if (act == "Relu6") {
                activation_ = 6;
            } else if (act == "Swish" || act == "SiLU") {
                activation_ = 7;
            } else {
                throw std::invalid_argument(
                    "ConvTranspose: unsupported activation '" + act + "'");
            }
        }
        if (has("dilations")) {
            dilations_ = parseAttrList(attributes.at("dilations"));
        }
        if (has("output_padding")) {
            output_padding_ = parseAttrList(attributes.at("output_padding"));
        }
        if (has("kernel_shape")) {
            kernel_shape_ = parseAttrList(attributes.at("kernel_shape"));
        }
        if (has("output_shape")) {
            // ONNX forbids combining `output_shape` with `pads`; that is
            // checked in execute() (this map is unordered, so the two flags
            // can arrive in either order).
            output_shape_ = parseAttrList(attributes.at("output_shape"));
            output_shape_set_ = true;
        }
        if (has("group")) {
            groups_ = static_cast<int>(std::stol(attributes.at("group")));
        }
        if (has("auto_pad")) {
            const std::string ap = attributes.at("auto_pad");
            if (ap == "NOTSET") {
                // explicit pads (or zero) already in hand
            } else if (ap == "VALID") {
                auto_pad_ = AutoPad::VALID;
            } else if (ap == "SAME_UPPER" || ap == "SAME_LOWER") {
                auto_pad_ = ap == "SAME_UPPER" ? AutoPad::SAME_UPPER
                                               : AutoPad::SAME_LOWER;
            } else {
                throw std::invalid_argument(
                    "ConvTranspose: unsupported auto_pad '" + ap + "'");
            }
        }
    }

  private:
    enum class AutoPad { NOTSET, VALID, SAME_UPPER, SAME_LOWER };

    // ONNX list attributes arrive as "[1, 2]" from the model loader and as a
    // bare "2" from a hand-written attribute map (the Conv2d tests do both),
    // so accept either and never return an empty vector for a bare scalar.
    std::vector<int> parseAttrList(const std::string &raw) {
        if (raw.empty()) {
            return {};
        }
        if (raw.front() == '[') {
            // Same "[a, b, c]" form Operator::parse_attr_list handles.
            auto v = parse_attr_list<int>(raw);
            return v;
        }
        return {static_cast<int>(std::stol(raw))};
    }

    // nth element of a list, with ONNX's "the last value repeats" rule for
    // lists shorter than the rank (a single stride applies to every axis).
    static int pick(const std::vector<int> &v, size_t i, int dflt) {
        if (v.empty()) {
            return dflt;
        }
        return v[std::min(i, v.size() - 1)];
    }

    // Number of spatial axes; the kernel supports 1-D and 2-D only.
    static constexpr int kMaxSpatial = 2;

    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        if (inputs.size() < 2 || !inputs[0] || !inputs[1]) {
            throw std::runtime_error("ConvTranspose: needs input and weight");
        }
        if (outputs.empty() || !outputs[0]) {
            throw std::runtime_error("ConvTranspose: no output bound");
        }
        // input 0 (the activation) is a float tensor in every route; the
        // weight is either a float tensor in the graph's storage or a
        // weight-only byte payload (int8 or fp8) paired with a per-output-
        // channel fp32 scale appended last. Reject any other kind rather than
        // reading exponents as data.
        core::require_float_elem(inputs[0]->elem_kind(), "ConvTranspose",
                                 "input 0");
        const core::ElemKind wkind = inputs[1]->elem_kind();
        const bool weight_fp8 = wkind == core::ElemKind::kFloat8E4M3FN ||
                                wkind == core::ElemKind::kFloat8E5M2;
        const bool weight_byte = wkind == core::ElemKind::kInt8 || weight_fp8;
        if (!weight_byte) {
            core::require_float_elem(wkind, "ConvTranspose", "input 1");
        }

        const std::vector<int> in_shape = inputs[0]->getShape();
        const std::vector<int> w_shape = inputs[1]->getShape();
        const int rank = static_cast<int>(in_shape.size());

        // 1-D ([N,C,L]) and 2-D ([N,C,H,W]) both run through the same 3-D
        // kernel (the extra spatial axes are 1). 3-D input is refused by name
        // rather than half-tested.
        if (rank != 3 && rank != 4) {
            throw std::runtime_error(
                "ConvTranspose: input must be 3-D [N,C,L] or 4-D [N,C,H,W], "
                "got rank " + std::to_string(rank));
        }
        if (static_cast<int>(w_shape.size()) != rank) {
            throw std::runtime_error(
                "ConvTranspose: weight rank " +
                std::to_string(w_shape.size()) + " does not match input rank " +
                std::to_string(rank));
        }
        const int spatial = rank - 2; // 1 or 2
        // ONNX does NOT forbid `output_shape` together with `pads`; it says
        // "If output_shape is specified pads values are ignored" and the pads
        // are then derived from the requested size. Rejecting the combination
        // would refuse graphs that are legal, so it is handled in the
        // output_shape branch below instead.
        if (output_shape_set_) {
            pads_set_ = false;
        }

        const int N = in_shape[0];
        const int IC = in_shape[1];
        // Spatial input sizes in ONNX attribute order: axis 0 is H (or L for
        // 1-D), axis 1 is W. Every spatial attribute list below is indexed
        // this way, so the pairing stays consistent.
        const int in_sp[kMaxSpatial] = {in_shape[2],
                                        rank == 4 ? in_shape[3] : 1};

        // Weight [IC, OC/group, k...]. The first axis is the INPUT channels —
        // the pair of axes ConvTranspose has swapped relative to Conv, which
        // is exactly what this check catches when a Conv weight is fed here.
        const int w_ic = w_shape[0];
        const int w_ocg = w_shape[1];
        if (w_ic != IC) {
            throw std::runtime_error(
                "ConvTranspose: weight's first dim " + std::to_string(w_ic) +
                " must equal the input channel count " +
                std::to_string(IC) +
                " (weight is [IC, OC/group, ...], unlike Conv's "
                "[OC, IC/group, ...])");
        }
        if (groups_ <= 0) {
            throw std::runtime_error(
                "ConvTranspose: group must be >= 1, got " +
                std::to_string(groups_));
        }
        if (IC % groups_ != 0) {
            throw std::runtime_error(
                "ConvTranspose: input channels " + std::to_string(IC) +
                " are not divisible by group " + std::to_string(groups_));
        }
        // IC/group is the number of INPUT channels per group (what the kernel
        // strides the weight's first axis by); the weight's second axis is
        // OUT/group, which is free — ONNX only ties it to the output count,
        // `OC = dim1 * group`. (Requiring dim1 == IC/group here was wrong:
        // it rejects every ordinary group-1 ConvTranspose whose input and
        // output channel counts differ.)
        const int ICG = IC / groups_;
        const int OCG = w_ocg;
        const int OC = OCG * groups_; // ONNX: num_output_channels

        const int K[kMaxSpatial] = {w_shape[2], rank == 4 ? w_shape[3] : 1};
        // kernel_shape is optional; when present ONNX requires it to agree
        // with the weight, and a disagreement means a pass reshaped the
        // weight without updating the attribute.
        if (!kernel_shape_.empty()) {
            for (int i = 0; i < spatial; ++i) {
                const int declared = pick(kernel_shape_, i, 0);
                if (declared > 0 && declared != K[i]) {
                    throw std::runtime_error(
                        "ConvTranspose: kernel_shape[" + std::to_string(i) +
                        "]=" + std::to_string(declared) +
                        " disagrees with the weight's kernel dim " +
                        std::to_string(K[i]));
                }
            }
        }

        // ONNX spatial attribute lists follow the tensor's axis order (H then
        // W for a 2-D convolution, L for a 1-D one), so `pick(i)` reads the
        // i-th spatial axis directly and a short list repeats its last value.
        int stride[kMaxSpatial];
        int dil[kMaxSpatial];
        int pad_begin[kMaxSpatial];
        int pad_end[kMaxSpatial];
        int out_pad[kMaxSpatial];
        for (int i = 0; i < spatial; ++i) {
            stride[i] = pick(strides_, i, 1);
            dil[i] = pick(dilations_, i, 1);
            // ONNX pads are [x1_begin, ..., xN_begin, x1_end, ..., xN_end].
            pad_begin[i] = pick(pads_, i, 0);
            pad_end[i] = pick(pads_, spatial + i, 0);
            out_pad[i] = pick(output_padding_, i, 0);
            if (stride[i] <= 0 || dil[i] <= 0) {
                throw std::runtime_error(
                    "ConvTranspose: stride and dilation must be >= 1");
            }
            if (out_pad[i] < 0 || out_pad[i] >= stride[i]) {
                throw std::runtime_error(
                    "ConvTranspose: output_padding " +
                    std::to_string(out_pad[i]) + " must be in [0, stride " +
                    std::to_string(stride[i]) + ")");
            }
        }

        // Edge-padding folded from Pad(mode=edge): the transposed conv sees
        // an input of length in + edge_begin + edge_end whose outermost
        // samples replicate the input border, with NO output cropping. The
        // padded length is what enters the natural output-size formula; the
        // pads do not subtract from the output (that is padding applied AFTER
        // a transposed conv, not before it).
        const bool edge_mode = pad_mode_ != 0;
        int edge_begin[kMaxSpatial] = {0, 0};
        int edge_end[kMaxSpatial] = {0, 0};
        if (edge_mode) {
            for (int i = 0; i < spatial; ++i) {
                edge_begin[i] = pad_begin[i];
                edge_end[i] = pad_end[i];
                pad_begin[i] = 0;
                pad_end[i] = 0;
            }
        }
        int out_sp[kMaxSpatial];
        // out = stride*(in-1) + output_padding + dilation*(k-1) + 1
        //       - pad_begin - pad_end
        for (int i = 0; i < spatial; ++i) {
            const int in_eff = in_sp[i] + edge_begin[i] + edge_end[i];
            out_sp[i] = stride[i] * (in_eff - 1) + out_pad[i] +
                        dil[i] * (K[i] - 1) + 1 - pad_begin[i] - pad_end[i];
        }

        int crop_begin[kMaxSpatial] = {0, 0};
        int crop_end[kMaxSpatial] = {0, 0};
        if (!out_crop_.empty()) {
            if (auto_pad_ != AutoPad::NOTSET || output_shape_set_) {
                throw std::runtime_error(
                    "ConvTranspose: out_crop cannot be combined with "
                    "auto_pad SAME or output_shape");
            }
            if (static_cast<int>(out_crop_.size()) != 2 * spatial) {
                throw std::runtime_error(
                    "ConvTranspose: out_crop needs " +
                    std::to_string(2 * spatial) + " values for rank " +
                    std::to_string(rank) + ", got " +
                    std::to_string(out_crop_.size()));
            }
            for (int i = 0; i < spatial; ++i) {
                crop_begin[i] = out_crop_[i];
                crop_end[i] = out_crop_[spatial + i];
                if (crop_begin[i] < 0 || crop_end[i] < 0) {
                    throw std::runtime_error(
                        "ConvTranspose: out_crop values must be >= 0");
                }
                out_sp[i] -= crop_begin[i] + crop_end[i];
            }
        }
        if (auto_pad_ == AutoPad::SAME_UPPER ||
            auto_pad_ == AutoPad::SAME_LOWER) {
            // ONNX pins the SAME size to in*stride (the formula above does not
            // land on it), and the pads absorb the difference. Resolve to
            // explicit pads so the kernel keeps a single code path.
            for (int i = 0; i < spatial; ++i) {
                out_sp[i] = in_sp[i] * stride[i];
                const int total = stride[i] * (in_sp[i] - 1) + out_pad[i] +
                                  dil[i] * (K[i] - 1) + 1 - out_sp[i];
                if (total < 0) {
                    throw std::runtime_error(
                        "ConvTranspose: SAME auto_pad needs negative padding "
                        "for kernel " + std::to_string(K[i]) + " stride " +
                        std::to_string(stride[i]));
                }
                pad_begin[i] = auto_pad_ == AutoPad::SAME_UPPER
                                   ? total / 2
                                   : total - total / 2;
                pad_end[i] = total - pad_begin[i];
            }
        } else if (output_shape_set_) {
            // `output_shape` fixes the spatial size and the pads are derived
            // from it; an explicit `pads` is ignored (ONNX: "If output_shape
            // is specified pads values are ignored"). The split follows the
            // spec's else branch --
            //   total = stride*(in-1) + output_padding + dil*(k-1) + 1 - out
            //   pad_begin = total - total/2,  pad_end = total/2
            // -- which is also what onnxruntime does: for the 13 -> 12 case it
            // drops the FIRST element (pads [0,0] and [1,0] give identical
            // output). Splitting it the other way would crop from the far side
            // and shift every value.
            for (int i = 0; i < spatial; ++i) {
                const int want = pick(output_shape_, i, -1);
                if (want <= 0) {
                    continue;
                }
                out_sp[i] = want;
                const int total = stride[i] * (in_sp[i] - 1) + out_pad[i] +
                                  dil[i] * (K[i] - 1) + 1 - want;
                if (total < 0) {
                    throw std::runtime_error(
                        "ConvTranspose: output_shape " + std::to_string(want) +
                        " is larger than the natural size " +
                        std::to_string(stride[i] * (in_sp[i] - 1) + out_pad[i] +
                                       dil[i] * (K[i] - 1) + 1) +
                        "; that needs negative padding");
                }
                pad_begin[i] = total - total / 2;
                pad_end[i] = total / 2;
            }
        }
        for (int i = 0; i < spatial; ++i) {
            if (out_sp[i] <= 0) {
                throw std::runtime_error(
                    "ConvTranspose: computed output size " +
                    std::to_string(out_sp[i]) + " on spatial axis " +
                    std::to_string(i) + " is not positive");
            }
        }

        // Input layout:
        //   float    : [x, W, (bias)?] or, with Snake,
        //              [x, W, (bias-or-placeholder), snake_params]
        //   byte     : the same list with the fp32 dequant scale appended LAST:
        //              [x, W, scale], [x, W, bias, scale],
        //              [x, W, (bias-or-placeholder), snake_params, scale]
        // A byte weight's scale slot is the last input; input 2 is a bias only
        // when it is not the scale slot (i.e. there is a later scale input)
        // and is non-null. With Snake at input 3, input 2 is the bias slot
        // (possibly a placeholder) in both forms.
        const size_t scale_index =
            weight_byte ? inputs.size() - 1 : static_cast<size_t>(-1);
        if (weight_byte && inputs.size() < 3) {
            throw std::runtime_error(
                "ConvTranspose: byte weight " + std::to_string(inputs.size()) +
                " input(s); expected [x, W, scale] at minimum");
        }
        const size_t base_inputs =
            weight_byte ? inputs.size() - 1 : inputs.size();
        const bool has_bias =
            base_inputs > 2 && inputs[2] != nullptr;
        if (has_bias) {
            const std::vector<int> b_shape = inputs[2]->getShape();
            if (b_shape.size() != 1 || b_shape[0] != OC) {
                throw std::runtime_error(
                    "ConvTranspose: bias must be 1-D with OC=" +
                    std::to_string(OC) + " entries");
            }
            core::require_float_elem(inputs[2]->elem_kind(), "ConvTranspose",
                                     "input 2 (bias)");
        }
        if (weight_byte) {
            const auto &st = inputs[scale_index];
            if (!st) {
                throw std::runtime_error(
                    "ConvTranspose: byte weight needs a dequant scale input");
            }
            if (st->elem_kind() != core::ElemKind::kFloat32) {
                throw std::runtime_error(
                    "ConvTranspose: byte weight dequant scale must be float32, "
                    "got " + std::string(core::elem_name(st->elem_kind())));
            }
            const std::vector<int> s_shape = st->getShape();
            if (s_shape.size() != 1 || s_shape[0] != OC) {
                throw std::runtime_error(
                    "ConvTranspose: dequant scale must be 1-D with OC=" +
                    std::to_string(OC) + " entries, got " +
                    std::to_string(s_shape.size()) + "-D");
            }
        }

        // Snake activation: input 3 is the per-channel [2, OC] table (alpha
        // row then ib row). It must be stored in the same element format as
        // the data/weight tensors -- the shader build is chosen from input 0,
        // so an fp32 table beside fp16 data would be read at half density.
        const bool has_snake = activation_ == 8;
        if (has_snake) {
            if (base_inputs <= 3 || inputs[3] == nullptr) {
                throw std::runtime_error(
                    "ConvTranspose: activation=Snake needs the [2, OC] "
                    "parameter table at input 3");
            }
            core::require_float_elem(inputs[3]->elem_kind(), "ConvTranspose",
                                     "input 3 (Snake params)");
            if (inputs[3]->elem_kind() != inputs[0]->elem_kind()) {
                throw std::runtime_error(
                    "ConvTranspose: Snake parameter table has a different "
                    "element kind from the input tensor");
            }
            const std::vector<int> s_shape = inputs[3]->getShape();
            long long s_numel = 1;
            for (int d : s_shape) {
                s_numel *= d;
            }
            if (s_numel != 2LL * OC) {
                throw std::runtime_error(
                    "ConvTranspose: Snake parameter table must have 2*OC=" +
                    std::to_string(2 * OC) + " entries (shape [2, OC]), got " +
                    std::to_string(s_numel));
            }
        }

        // Output [N, OC, (H), (W)] — kept as an explicit list per rank so a
        // refactor cannot silently swap the two spatial axes.
        std::vector<int> out_shape =
            rank == 4 ? std::vector<int>{N, OC, out_sp[0], out_sp[1]}
                      : std::vector<int>{N, OC, out_sp[0]};
        const int total = total_elems(out_shape);

        dispatch_by_dtype(outputs[0]->dtype(), [&](auto tag) {
            using T = decltype(tag);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->num_elements() != total) {
                output->resize(out_shape);
            }
            bind_ssbo<T>(outputs[0], /*is_output=*/true);
        });
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto tag) {
            using T = decltype(tag);
            bind_ssbo<T>(inputs[0], /*is_output=*/false);
        });
        dispatch_by_dtype(inputs[1]->dtype(), [&](auto tag) {
            using T = decltype(tag);
            bind_ssbo<T>(inputs[1], /*is_output=*/false);
        });
        if (has_bias) {
            dispatch_by_dtype(inputs[2]->dtype(), [&](auto tag) {
                using T = decltype(tag);
                bind_ssbo<T>(inputs[2], /*is_output=*/false);
            });
        } else {
            // Binding 3 is declared in the shader whether or not a bias is
            // bound, so a placeholder keeps the descriptor set complete; the
            // shader never dereferences it when has_bias == 0.
            objs_.emplace_back(dummy_buffer_);
        }
        if (has_snake) {
            dispatch_by_dtype(inputs[3]->dtype(), [&](auto tag) {
                using T = decltype(tag);
                bind_ssbo<T>(inputs[3], /*is_output=*/false);
            });
        } else {
            // Binding 4 is declared in the shader whether or not Snake is
            // active; same placeholder rule as the bias binding.
            objs_.emplace_back(dummy_buffer_);
        }
        if (weight_byte) {
            dispatch_by_dtype(inputs[scale_index]->dtype(), [&](auto tag) {
                using T = decltype(tag);
                bind_ssbo<T>(inputs[scale_index], /*is_output=*/false);
            });
        } else {
            // Binding 5 is declared in the shader whether or not a byte weight
            // is bound; the shader never reads it when weight_flags bit 0 is
            // clear.
            objs_.emplace_back(dummy_buffer_);
        }

        // The kernel is 3-D; a 1-D/2-D conv compresses into it by putting the
        // spatial axes W (always) and H (2-D only) with the D axis at 1.
        convtranspose::ConvTransposePC pc{};
        pc.N = N;
        pc.IC = IC;
        pc.ID = 1;
        pc.IH = rank == 4 ? in_sp[0] : 1;
        pc.IW = rank == 4 ? in_sp[1] : in_sp[0];
        pc.OC = OC;
        pc.OD = 1;
        pc.OH = rank == 4 ? out_sp[0] : 1;
        pc.OW = rank == 4 ? out_sp[1] : out_sp[0];
        pc.KD = 1;
        pc.KH = rank == 4 ? K[0] : 1;
        pc.KW = rank == 4 ? K[1] : K[0];
        pc.stride_d = 1;
        pc.stride_h = rank == 4 ? stride[0] : 1;
        pc.stride_w = rank == 4 ? stride[1] : stride[0];
        pc.pad_d = 0;
        pc.pad_h = rank == 4 ? pad_begin[0] : 0;
        pc.pad_w = rank == 4 ? pad_begin[1] : pad_begin[0];
        pc.dil_d = 1;
        pc.dil_h = rank == 4 ? dil[0] : 1;
        pc.dil_w = rank == 4 ? dil[1] : dil[0];
        pc.groups = groups_;
        pc.has_bias = has_bias ? 1 : 0;
        pc.ocg = OCG;
        pc.icg = ICG;
        pc.pad_mode = pad_mode_;
        if (rank == 4) {
            pc.edge_begin = (edge_begin[0] << 16) | (edge_begin[1] & 0xFFFF);
            pc.edge_end = (edge_end[0] << 16) | (edge_end[1] & 0xFFFF);
            pc.crop_begin = (crop_begin[0] << 16) | (crop_begin[1] & 0xFFFF);
            pc.crop_end = (crop_end[0] << 16) | (crop_end[1] & 0xFFFF);
        } else {
            pc.edge_begin = edge_begin[0] & 0xFFFF;
            pc.edge_end = edge_end[0] & 0xFFFF;
            pc.crop_begin = crop_begin[0] & 0xFFFF;
            pc.crop_end = crop_end[0] & 0xFFFF;
        }
        pc.activation = activation_;
        pc.weight_flags = weight_byte
                              ? (1 | (weight_fp8 ? 2 : 0) |
                                 (wkind == core::ElemKind::kFloat8E5M2 ? 4 : 0))
                              : 0;

        submit(&pc, UP_DIV(total, 256), 1, 1);
    }

    std::vector<int> strides_;
    std::vector<int> pads_;
    std::vector<int> dilations_;
    std::vector<int> output_padding_;
    std::vector<int> kernel_shape_;
    std::vector<int> output_shape_;
    bool pads_set_ = false;
    int pad_mode_ = 0;
    std::vector<int> out_crop_;
    bool output_shape_set_ = false;
    int groups_ = 1;
    int activation_ = 0; // 0 = none, 1..7 = activation.comp, 8 = Snake
    AutoPad auto_pad_ = AutoPad::NOTSET;
};

// PIMPL façade. ConvTranspose has no image twin (there is no image
// transposed-convolution kernel), so the image request is refused by name
// instead of silently building the SSBO op.
class ConvTranspose : public PimplFacade {
  public:
    ConvTranspose(int fp16, bool backend_buffer) : PimplFacade(OpType::CONVTRANSPOSE) {
        if (!backend_buffer) {
            throw std::runtime_error(
                "ConvTranspose is buffer-backend only (no image impl).");
        }
        impl_ = std::make_unique<ConvTransposeBuffer>(fp16);
    }
};

} // namespace ops
} // namespace vkop
#endif // OPS_CONVTRANSPOSE_HPP_
