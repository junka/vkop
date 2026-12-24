// Copyright 2025 @junka
#ifndef OPS_ROTARY_EMBEDDING_HPP_
#define OPS_ROTARY_EMBEDDING_HPP_

#include "ops/PimplFacade.hpp"
#include <cstring>
#include <memory>

#include "Operator.hpp"
#include "ops/BufferBase.hpp"
namespace vkop {
namespace ops {

// Push constant for shaders/buffer/rotary.comp（字段顺序必须与 shader 里的
// push_constant 完全一致，尾部可多不可少）。
// X is [B, num_heads, seq, head_dim]; output is the same shape. cos/sin are
// pre-broadcast to [B, 1, S, rotary_dim]（rotary_dim == head_dim 时即整维旋转）
// 且按 (b*seq + s)*rotary_dim + d 索引，不含 heads 轴。
// When input_untransposed is set, X is actually laid out as
// [B, seq, num_heads, head_dim] (a Transpose(perm=[0,2,1,3]) feeding RE was
// folded away); the shader remaps the read index. num_heads/seq are still
// passed in the output-layout order (num_heads = shape[-3], seq = shape[-2]
// of the UNTRANSPOSED input, which the execute() swaps before filling PC).
struct alignas(16) RotaryPC {
    int total;              // Y element count = B * num_heads * seq * head_dim
    int head_dim;           // full head dim (rotary_embedding_dim)
    int num_heads;          // heads dim of X
    int seq;                // sequence len of X
    int input_untransposed; // 1 = X is [B, seq, num_heads, head_dim] (folded
                            // Transpose)
    int seq_major; // 1 = X is [seq, num_heads, head_dim] (rank 3, vision
                   // encoder: the seq axis leads the head axis)
    // cos/sin 每行的列数 == RoPE 实际作用的维数。等于 head_dim
    // 时整维旋转（Qwen、 DiT），小于 head_dim 时是 partial rotary（Phi-4:
    // head_dim 128 只转前 96 维， 后 32 维直通）。0 = 按 head_dim
    // 处理，兼容不填这个字段的旧图。
    int rotary_dim;
    // 1 = cos/sin 是 fp32（X 允许是 fp16）。视觉塔的导出把整个 RoPE 放在 fp32
    // 域里，激活却是 fp16；fp16 build 的 shader 据此按 fp32 步长读 cos/sin，
    // 于是两个 build 内部的 fp32 运算逐位一致 —— 这正是把包裹 RE 的
    // Cast(f16->f32)/Cast(f32->f16) 对折掉仍然逐位相同的前提。
    // 0 = cos/sin 与 X 同 dtype（LLM 的 MRoPE 是 fp16）。
    int cs_fp32;
    // >= 0: X 是视觉塔 qkv 的 [seq, C, num_heads, head_dim] 张量，本 op 只读第
    // comp 个分量，Y 仍是 rank-3 [seq, num_heads, head_dim]。converter 的
    // fuse_qkv_components 把「Transpose([N,C,H,D]->[C,N,H,D]) + Split(axis=0)
    // + Squeeze」三个 op 折成这条寻址（它们只为让 Split 落在 axis 0 而存在，
    // 见 [[zero-copy-range-views]]）。head_dim 在两种布局里都是最内维，所以
    // 只有读点的 stride 变了。 -1 = 关闭（默认）。
    int comp;
    // comp >= 0 时 X 相邻 seq 行的距离（元素）= C*num_heads*head_dim。
    int in_seq_stride;
    // 1 = fused RMSNorm over head_dim applied to X before the rotation (weight
    // in input[3] / binding 4). 0 = plain RotaryEmbedding. Set by the
    // converter's fuse_rmsnorm_into_rotary (Qwen3 q_norm/k_norm -> RoPE).
    int norm;
    float norm_eps; // RMSNorm epsilon; only read when norm != 0.
    // 1 = X is a rank-3 combined projection [B, S, C_total] (e.g. one merged
    // qkv MatMul before a Split): read component `comp` of H*D contiguous
    // elements at offset comp*H*D within each row, and write the head-major
    // [B, H, S, D] output. `in_seq_stride` then holds the row width
    // C_total. Set by fuse_parallel_qkv_components (LLM qkv Split+Reshape
    // fold); 0 keeps every other layout unchanged.
    int combined;
    int comp_offset; // element offset of the component within one row
                     // (combined mode only; `comp` stays -1 there).
};
static_assert(sizeof(RotaryPC) <= 128, "RotaryPC PC overflow");

// Device-address variant. The base struct's alignas(16) tail padding (64 vs the
// last field ending at 52) is NOT part of the std430 layout, so the pointers
// are listed explicitly after the 52-byte scalar prefix (8-byte aligned, so 4
// bytes of padding) and the GLSL block declares the same order: 13 scalars =
// 52 bytes, pad to 56, then 5 addresses = 96 bytes.
struct alignas(8) RotaryBdaPC {
    int total;
    int head_dim;
    int num_heads;
    int seq;
    int input_untransposed;
    int seq_major;
    int rotary_dim;
    int cs_fp32;
    int comp;
    int in_seq_stride;
    int norm;
    float norm_eps;
    int combined;
    int comp_offset;
    VkDeviceAddress out_addr;
    VkDeviceAddress x_addr;
    VkDeviceAddress cos_addr;
    VkDeviceAddress sin_addr;
    VkDeviceAddress weight_addr;
};
static_assert(offsetof(RotaryBdaPC, out_addr) == 56, "RotaryBdaPC drift");
static_assert(offsetof(RotaryBdaPC, weight_addr) == 88, "RotaryBdaPC drift");
static_assert(sizeof(RotaryBdaPC) == 96, "RotaryBdaPC drift");

// Buffer-backend (SSBO) RotaryEmbedding. Half-split (non-interleaved); 整维旋转
// (rotary_dim == head_dim) 或 partial rotary（cos/sin
// 行宽更窄时，超出的一段直通）。The shader runs ONE THREAD PER OUTPUT WORD (two
// packed
// elements) so the fp16 build avoids the half2 read-modify-write race
// ([[expand-fp16-race]]): each output word is owned by a single thread that
// computes both halves and writes the whole word once. Dispatch is therefore
// words = ceil(total/2) threads, not total.
//
// Bindings: out=0, X=1, cos=2, sin=3, norm_weight=4 (fused RMSNorm -> RoPE;
// absent = plain RoPE, binding 4 mirrors X).
class RotaryEmbeddingBuffer : public BufferFactory {
  public:
    explicit RotaryEmbeddingBuffer(int fp16)
        : BufferFactory(OpType::ROTARY_EMBEDDING,
                        std::vector<VkDescriptorType>{
                            DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                            DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                            DESCRIPTOR_TYPE_STORAGE},
                        sizeof(RotaryPC), fp16),
          fp16_(fp16) {
        update_after_bind_ = true;
    }

    bool supports_bda_variant() const override { return true; }
    size_t bda_pc_size() const override { return sizeof(RotaryBdaPC); }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.find("input_untransposed") != attributes.end()) {
            input_untransposed_ =
                std::stol(attributes.at("input_untransposed")) != 0;
        }
        // input_component: read one component out of a [seq, C, heads, dim]
        // tensor instead of a whole [seq, heads, dim] one (see RotaryPC::comp).
        // Set by the converter's fuse_qkv_components; absent on every other
        // graph, which leaves the addressing exactly as it was.
        if (attributes.find("input_component") != attributes.end()) {
            input_component_ =
                static_cast<int>(std::stol(attributes.at("input_component")));
        }
        if (attributes.find("norm_eps") != attributes.end()) {
            norm_eps_ = std::stof(attributes.at("norm_eps"));
        }
        // seq_major: explicit rank-4 [B, S, H, D] layout for X (output keeps
        // the same order). Absent = the historical heuristic from the cos/sin
        // row count; set by fuse_partial_rope_norm so a square static shape
        // (S == H) cannot fall back to the native [B,H,S,D] reading.
        if (attributes.find("seq_major") != attributes.end()) {
            seq_major_ =
                static_cast<int>(std::stol(attributes.at("seq_major"))) != 0;
        }
        // input_combined: rank-3 combined component read. The attribute is the
        // list [offset, heads, head_dim, row_stride] (element offset of the
        // component within each C_total row, its head count and head dim, and
        // the row width C_total).
        if (attributes.find("input_combined") != attributes.end()) {
            auto vals = parse_attr_list<int>(attributes.at("input_combined"));
            if (vals.size() != 4) {
                throw std::runtime_error(
                    "RotaryEmbedding: input_combined needs 4 values "
                    "[offset, heads, head_dim, stride]");
            }
            input_combined_ = true;
            combined_offset_ = vals[0];
            input_heads_ = vals[1];
            input_head_dim_ = vals[2];
            combined_stride_ = vals[3];
        }
    }

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        // X is [B, num_heads, seq, head_dim] by default. When
        // input_untransposed_ is set, a Transpose(perm=[0,2,1,3]) feeding X
        // was folded away, so X is actually laid out [B, seq, num_heads,
        // head_dim] — shape[-2] is num_heads and shape[-3] is seq (swapped
        // relative to the default). The output is still [B, num_heads, seq,
        // head_dim]; the shader remaps the read index accordingly.
        const auto xshape = inputs[0]->dims();
        int head_dim = xshape.back();
        int seq = xshape[xshape.size() - 2];
        int num_heads = xshape.size() >= 3 ? xshape[xshape.size() - 3] : 1;
        // Combined read (LLM qkv merge): X is rank-3 [B, S, C_total], and the
        // op reads component `input_component_` (H*D contiguous elements) out of
        // each row and writes the head-major [B, H, S, D] layout. H and D come
        // from input_heads/input_head_dim (the row width alone cannot tell q
        // heads from kv heads), and the component must lie inside the row.
        int combined_batch = 0;
        int combined_offset = 0;
        if (input_combined_) {
            if (xshape.size() != 3) {
                throw std::runtime_error(
                    "RotaryEmbedding: input_combined needs a rank-3 "
                    "[B, S, C_total] input");
            }
            combined_batch = xshape[0];
            seq = xshape[1];
            const int row_width = xshape[2];
            if (input_heads_ <= 0 || input_head_dim_ <= 0 ||
                combined_stride_ <= 0) {
                throw std::runtime_error(
                    "RotaryEmbedding: input_combined needs positive "
                    "heads/head_dim/stride");
            }
            if (combined_stride_ != row_width) {
                throw std::runtime_error(
                    "RotaryEmbedding: input_combined stride " +
                    std::to_string(combined_stride_) + " disagrees with the "
                    "input row width " + std::to_string(row_width));
            }
            if (combined_offset_ < 0 ||
                combined_offset_ + input_heads_ * input_head_dim_ > row_width) {
                throw std::runtime_error(
                    "RotaryEmbedding: input_combined component is outside "
                    "the row width");
            }
            num_heads = input_heads_;
            head_dim = input_head_dim_;
            combined_offset = combined_offset_;
            if (combined_batch <= 0 || seq <= 0) {
                throw std::runtime_error(
                    "RotaryEmbedding: input_combined needs resolved "
                    "batch/seq");
            }
        }
        // Component read: X is the vision tower's rank-4 qkv tensor
        // [seq, C, heads, dim] and only component `input_component_` is
        // rotated. Y is still the rank-3 [seq, heads, dim] the Split+Squeeze
        // chain used to hand over, so heads/seq come from the other two axes
        // and C is the component count. Checked rather than assumed: reading
        // the wrong axis here would rotate the wrong tensor silently.
        int comp_count = 1;
        if (input_combined_) {
            // handled above; keep comp_count = 1
        } else if (input_component_ >= 0) {
            if (xshape.size() != 4) {
                throw std::runtime_error(
                    "RotaryEmbedding: input_component needs a rank-4 "
                    "[seq, C, heads, dim] input");
            }
            seq = xshape[0];
            comp_count = xshape[1];
            num_heads = xshape[2];
            if (comp_count <= 0 || input_component_ >= comp_count) {
                throw std::runtime_error(
                    "RotaryEmbedding: input_component " +
                    std::to_string(input_component_) +
                    " is outside C=" + std::to_string(comp_count));
            }
            if (seq <= 0 || num_heads <= 0) {
                throw std::runtime_error("RotaryEmbedding: input_component "
                                         "needs resolved seq/heads");
            }
        } else if (input_untransposed_) {
            // X is [B, seq, num_heads, head_dim]: swap the two middle axes.
            std::swap(seq, num_heads);
        }
        // cos/sin 的行宽就是 RoPE 真正作用的维数：Phi-4 这类 partial rotary
        // 模型里 它只有 head_dim 的一部分（128 维只转前 96
        // 维），内核据此决定哪一段参与 旋转、哪一段直通。取不到（旧图/缺 shape
        // 信息）时按整维处理，行为与原来 一致。
        const auto cshape = inputs[1]->dims();
        int rotary_dim = cshape.empty() ? head_dim : cshape.back();
        if (rotary_dim <= 0 || rotary_dim > head_dim)
            rotary_dim = head_dim;

        // Leading dims (batch etc.) collapse into `total - heads*seq*head_dim`.
        // A component read outputs the rank-3 [seq, heads, dim], not X's
        // [seq, C, heads, dim], so its total is the product of those three.
        int total = input_combined_
                        ? combined_batch * seq * num_heads * head_dim
                        : ((input_component_ >= 0) ? seq * num_heads * head_dim
                                                   : total_elems(xshape));
        // Rank-3 [seq, heads, head_dim] (vision encoder: batch axis squeezed
        // away and seq leading). cos/sin carry `seq` rows, so the row count
        // they cover identifies the layout: xshape[-2] is heads, not seq.
        //
        // The SAME question comes up one rank up, on the [B, seq, heads, dim]
        // that MiniMax-H3's DiT feeds: nothing marks that tensor (no Transpose
        // was folded -- it is seq-major straight out of a Reshape/RMSNorm), so
        // execute() read seq from xshape[-2] and heads from xshape[-3], which
        // is the swap the wrong way round. The shader then decoded
        // `s = row % seq` with seq = the HEAD count, i.e. it used the head
        // index as the cos/sin row: 36 of the 56 head indices ran off the
        // 20-row table and the rest read a row unrelated to the position, so
        // the rotation stopped preserving norms (attention core came out
        // orthogonal to the reference, cos 0.005, while q/k/v before RoPE were
        // at 0.998).
        //
        // The cos/sin row count is the authority in both cases: if it matches
        // the axis in xshape[-3] (not [-2]) then seq leads. This only ever
        // FIRES where the shapes disambiguate -- a square layout (seq == heads)
        // or a table whose rows match neither is left on the historical
        // reading, so no existing graph changes behaviour.
        const long cs_rows = rotary_dim > 0
                                 ? total_elems(inputs[1]->getShape()) / rotary_dim
                                 : 0;
        bool seq_leading = false;
        // Only the RANK-4 [B, S, H, D] case is what this detects. A rank-3
        // [S, H, D] input is the vision encoder's form and is recognised below
        // by its own rule; letting this fire there too would route it down the
        // rank-4 branch, which decodes the position differently.
        if (!input_untransposed_ && input_component_ < 0 && !input_combined_ &&
            xshape.size() == 4) {
            const int ax_m2 = xshape[xshape.size() - 2];
            const int ax_m3 = xshape[xshape.size() - 3];
            // cos/sin are indexed `(b * seq + s) * rotary_dim + d`, so they
            // carry batch * seq rows -- not seq. Divide the batch factor out
            // before comparing against an axis, or a batch > 1 silently
            // defeats the test (B=1 is what H3 happens to use).
            const long elems = static_cast<long>(total_elems(xshape));
            const long batch = (head_dim > 0 && ax_m2 > 0 && ax_m3 > 0)
                                   ? elems / (static_cast<long>(ax_m2) *
                                              static_cast<long>(ax_m3) *
                                              static_cast<long>(head_dim))
                                   : 1;
            const long rows_per_batch = batch > 0 ? cs_rows / batch : cs_rows;
            seq_leading = ax_m2 != ax_m3 && rows_per_batch == ax_m3;
        }
        // A rank-4 [B, S, H, D] X whose table has S rows is seq-leading, and
        // the graph H3 exports wants the op to be LAYOUT-PRESERVING there: the
        // RotaryEmbedding output feeds a Concat and then an explicit
        // Transpose([0,2,1,3]) on the way to Attention, so the op must return
        // [B, S, H, D] exactly as it received it. What was wrong was only the
        // cos/sin ROW: with seq read as the head count (56) the shader decoded
        // `s = row % 56`, i.e. the head index -- 36 of the 56 head indices ran
        // off the 20-row table and the rest read a row unrelated to their
        // position. Setting `input_untransposed` here would be wrong in two
        // ways: it remaps the X read (input and output are the same layout, so
        // no remap is wanted) and it swaps the OUTPUT shape, which then no
        // longer matches the V operand at the Attention op.
        //
        // So: seq-leading rank-4 selects the seq_major DECODE only. The
        // shader's seq_major branch computes s = row / heads, which is exactly
        // the position in a [B, S, H, D] layout.
        const bool untransposed = input_combined_ ? false : input_untransposed_;
        if ((seq_leading || seq_major_) && input_component_ < 0 &&
            !input_combined_)
            std::swap(seq, num_heads);
        // Rank 3 with seq leading is the vision encoder's form; rank-4
        // seq-leading uses the same decode (see above).
        const bool seq_major =
            input_combined_
                ? false
                : (input_component_ >= 0 ||
                   (xshape.size() == 3 && !untransposed &&
                    cs_rows == xshape[0]) ||
                   seq_leading || seq_major_);
        // Output layout is [B, num_heads, seq, head_dim] (the transposed layout
        // downstream MatMul Q@K^T / Concat K-cache expect). When X is
        // untransposed ([B, seq, num_heads, head_dim]), the OUTPUT shape is the
        // swapped input shape — NOT xshape. Resizing to xshape would set the
        // output dims_ metadata to the untransposed layout and corrupt every
        // downstream op that reads getShape() for dispatch/broadcast math.
        // A component read likewise outputs [seq, heads, dim], not X's rank-4.
        std::vector<int> out_shape(xshape.begin(), xshape.end());
        if (input_combined_) {
            out_shape = {combined_batch, num_heads, seq, head_dim};
        } else if (input_component_ >= 0) {
            out_shape = {seq, num_heads, head_dim};
        } else if (untransposed && out_shape.size() >= 3) {
            std::swap(out_shape[out_shape.size() - 2],
                      out_shape[out_shape.size() - 3]);
        }

        // Output has the same shape as X; resize if the runtime created it
        // with a placeholder (e.g. dynamic -1 -> 1 at load). A component read
        // is the one case where the output layout is NOT X's, and its element
        // count alone cannot tell the two apart ([1,S,H,D] and [S,H,D] hold
        // the same number), so the shape has to be compared too — the same
        // guard Attention's seq_major resize uses.
        // Fused RMSNorm: input[3] is the 1-D [head_dim] weight, same dtype as
        // X. The fused path reduces one head_dim row per 64-lane group, so it
        // requires even row geometry (packed half2 words pair two elements).
        const bool fused_norm = inputs.size() >= 4 && inputs[3];
        std::shared_ptr<VulkanBuffer> out_buf;
        std::shared_ptr<VulkanBuffer> x_buf;
        std::shared_ptr<VulkanBuffer> cos_buf;
        std::shared_ptr<VulkanBuffer> sin_buf;
        std::shared_ptr<VulkanBuffer> weight_buf;
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->num_elements() != total ||
                ((input_component_ >= 0 || input_combined_) &&
                 output->getShape() != out_shape)) {
                output->resize(out_shape);
            }
            out_buf = bind_ssbo<T>(outputs[0], /*is_output=*/true);
        });
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            x_buf = bind_ssbo<T>(inputs[0], /*is_output=*/false); // X
        });
        dispatch_by_dtype(inputs[1]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            cos_buf = bind_ssbo<T>(inputs[1], /*is_output=*/false); // cos
        });
        dispatch_by_dtype(inputs[2]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            sin_buf = bind_ssbo<T>(inputs[2], /*is_output=*/false); // sin
        });
        if (fused_norm) {
            if (total_elems(inputs[3]->getShape()) != head_dim) {
                throw std::runtime_error(
                    "RotaryEmbedding fused RMSNorm: weight must have "
                    "head_dim elements");
            }
            if (inputs[3]->dtype() != inputs[0]->dtype()) {
                throw std::runtime_error(
                    "RotaryEmbedding fused RMSNorm: weight must have X's "
                    "element type");
            }
            if ((head_dim % 2) != 0 || (rotary_dim % 2) != 0) {
                throw std::runtime_error(
                    "RotaryEmbedding fused RMSNorm: head_dim and rotary_dim "
                    "must be even");
            }
            dispatch_by_dtype(inputs[3]->dtype(), [&](auto type_tag) {
                using T = decltype(type_tag);
                weight_buf = bind_ssbo<T>(inputs[3], /*is_output=*/false);
            });
        } else {
            // The shader never reads binding 4 when norm == 0; mirror X to keep
            // the binding set complete.
            weight_buf = x_buf;
            objs_.emplace_back(weight_buf);
        }

        RotaryPC pc{};
        pc.total = total;
        pc.head_dim = head_dim;
        pc.num_heads = num_heads;
        pc.seq = seq;
        pc.input_untransposed = untransposed ? 1 : 0;
        pc.seq_major = seq_major ? 1 : 0;
        pc.rotary_dim = rotary_dim;
        // cos/sin are read at their own dtype's stride, which is independent of
        // X's. The vision tower folds away the fp16->fp32 Cast that used to
        // feed this op, leaving fp16 X next to the exporter's fp32 cos/sin.
        pc.cs_fp32 = (inputs[1]->dtype() == typeid(uint16_t)) ? 0 : 1;
        pc.comp = input_component_;
        pc.in_seq_stride = input_combined_ ? combined_stride_
                                           : comp_count * num_heads * head_dim;
        pc.norm = fused_norm ? 1 : 0;
        pc.norm_eps = norm_eps_;
        pc.combined = input_combined_ ? 1 : 0;
        pc.comp_offset = combined_offset;

        // Dispatch: the fused-norm path runs one 64-lane group per output row
        // (4 rows per 256-thread workgroup), independent of dtype; the plain
        // path is fp16: one thread per output word (race-free whole-word
        // write, [[expand-fp16-race]]), fp32: one thread per element.
        const int rows = total / head_dim;
        const int groups = fused_norm ? (rows + 3) / 4
                         : UP_DIV(fp16_ ? (total + 1) / 2 : total, 256);
        if (bda_ready() && out_buf && x_buf && cos_buf && sin_buf &&
            weight_buf && out_buf->hasDeviceAddress() &&
            x_buf->hasDeviceAddress() && cos_buf->hasDeviceAddress() &&
            sin_buf->hasDeviceAddress() && weight_buf->hasDeviceAddress()) {
            const VkDeviceAddress out_addr = out_buf->getDeviceAddress();
            const VkDeviceAddress x_addr = x_buf->getDeviceAddress();
            const VkDeviceAddress cos_addr = cos_buf->getDeviceAddress();
            const VkDeviceAddress sin_addr = sin_buf->getDeviceAddress();
            const VkDeviceAddress weight_addr = weight_buf->getDeviceAddress();
            if ((out_addr % 4) == 0 && (x_addr % 4) == 0 &&
                (cos_addr % 4) == 0 && (sin_addr % 4) == 0 &&
                (weight_addr % 4) == 0) {
                RotaryBdaPC bpc{};
                std::memcpy(&bpc, &pc, offsetof(RotaryBdaPC, out_addr));
                bpc.out_addr = out_addr;
                bpc.x_addr = x_addr;
                bpc.cos_addr = cos_addr;
                bpc.sin_addr = sin_addr;
                bpc.weight_addr = weight_addr;
                submit_bda(&bpc, sizeof(bpc), groups, 1, 1);
                return;
            }
        }
        submit(&pc, groups, 1, 1);
    }

  private:
    int fp16_;
    bool input_untransposed_ =
        false; // X laid out as [B, seq, num_heads, head_dim]
    // Read component `input_component_` of a [seq, C, heads, dim] input;
    // -1 (default) reads the whole [seq, heads, dim] tensor. Set by the
    // converter's fuse_qkv_components.
    int input_component_ = -1;
    // Explicit rank-4 [B,S,H,D] layout (attribute seq_major): 0 = derive from
    // the cos/sin row count; 1 = always the seq-leading decode/output order.
    bool seq_major_ = false;
    // RMSNorm epsilon for the fused-norm mode (attribute norm_eps).
    float norm_eps_ = 1e-6f;
    // Rank-3 combined component read (fuse_parallel_qkv_components):
    // input_combined=[offset, heads, head_dim, stride].
    bool input_combined_ = false;
    int combined_offset_ = 0;
    int combined_stride_ = 0;
    int input_heads_ = 0;
    int input_head_dim_ = 0;
};

// PIMPL façade. Buffer-only (per the runtime-op authorization); the image
// backend is not implemented.
class RotaryEmbedding : public PimplFacade {
  public:
    RotaryEmbedding(int fp16, bool backend_buffer)
        : PimplFacade(OpType::ROTARY_EMBEDDING) {
        if (!backend_buffer) {
            throw std::runtime_error(
                "RotaryEmbedding is buffer-backend only (no image impl).");
        } // namespace ops
        impl_ = std::unique_ptr<Operator>(
            std::make_unique<RotaryEmbeddingBuffer>(fp16));
    } // namespace vkop
};

} // namespace ops
} // namespace vkop
#endif // OPS_ROTARY_EMBEDDING_HPP_
