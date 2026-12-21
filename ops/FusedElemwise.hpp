// Copyright 2026 @junka
#ifndef OPS_FUSED_ELEMWISE_HPP_
#define OPS_FUSED_ELEMWISE_HPP_

#include "core/Tensor.hpp"
#include "ops/BufferBase.hpp"
#include "ops/Operator.hpp"
#include <algorithm>
#include <map>
#include <memory>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace vkop {
namespace ops {

// Fused elementwise op: executes a chain of N elemwise operations in ONE
// GPU dispatch (one thread per output element) instead of N separate
// dispatches. This is the kernel-fusion engine — collapses chains like the
// 9-op SwiGLU block (Add Sqrt Div Mul Cast Mul Sigmoid Mul Mul) to amortize
// the ~0.3ms Intel ARL iGPU kernel-launch overhead that dominates decode
// (3270 fragmented dispatches/round). See
// plan-kernel-fusion-dispatch-reduction.md.
//
// The op program (op codes + operand encodings + per-input broadcast shapes
// + scalar constants) is encoded as an int32 SSBO ("program buffer") bound
// at binding MAX_INPUTS+1, built once from converter-supplied attributes.
// The push constant carries only sizes (total/nInputs/nOps/nScalars) — all
// shape/program detail lives in the program SSBO to stay within the 128B PC
// limit for long chains.
//
// Op-code set (mirrors shaders/buffer/fused_elemwise.comp):
//   ADD, SUB, MUL, DIV, POW (binary); SQRT, SIGMOID, SILU, NEG, EXP, TANH,
//   ERF, CAST (unary). Operand encoding: 0..MAX_REGS-1 = register;
//   100..100+nScalars-1 = scalar constant. Inputs are preloaded into
//   reg[0..nInputs-1].
//
// The converter (model/pypi/onnx2vkop/optimizer.py fuse_elemwise_chain)
// emits a FUSED_ELEMWISE node whose attributes encode the chain. This op
// parses them into the program buffer at setAttribute time.
inline constexpr int kFusedMaxInputs = 8;
inline constexpr int kFusedMaxRegs = 16;
inline constexpr int kFusedMaxOps = 32;

// Op codes — must match shaders/buffer/fused_elemwise.comp.
enum class FusedOp {
    ADD = 1,
    SUB = 2,
    MUL = 3,
    DIV = 4,
    POW = 5,
    SQRT = 6,
    SIGMOID = 7,
    NEG = 8,
    EXP = 9,
    TANH = 10,
    CAST = 11,
    WHERE = 12,
    // Exact GELU's missing primitive: ONNX exports gelu(x) as
    // 0.5*x*(1+erf(x/sqrt(2))) (TorchScript does; tanh-approx exports use
    // TANH, already opcode 10). Without ERF those chains break at the erf and
    // the einsum around it stays unfolded — visual.onnx carries 4 such nodes.
    ERF = 13,
    // x*sigmoid(x). Emitted by the converter only when a SIGMOID's output is
    // consumed solely by MUL(same_input, sigmoid) — the SwiGLU gate pattern.
    SILU = 14,
    MIN = 15,
    MAX = 16,
    ABS = 17,
    LOG = 18,
    FLOOR = 19,
    ROUND = 20,
    LEAKY_RELU = 21,
    SOFTPLUS = 22,
    SIGN = 23,
    // Snake's primitive (BigVGAN's `x + sin^2(ax)/a`): 127 sites on the audio
    // VAE decoder, each a standalone dispatch before these existed.
    SIN = 24,
    COS = 25,
    CEIL = 26,
};

struct alignas(16) FusedElemwisePC {
    int total;    // output element count
    int nInputs;  // number of bound input SSBOs (≤ kFusedMaxInputs)
    int nOps;     // number of ops in the program
    int nScalars; // number of scalar constants in the program
    int _pad0;
    int _pad1;
    int _pad2;
    int _pad3;
};
static_assert(sizeof(FusedElemwisePC) <= 128, "FusedElemwisePC PC overflow");

class FusedElemwise : public BufferFactory {
  public:
    explicit FusedElemwise(int fp16 = 0)
        : BufferFactory(
              OpType::FUSED_ELEMWISE,
              // Bindings: 0 = output, 1..8 = inputs (kFusedMaxInputs), 9 =
              // prog. All STORAGE (the program buffer is read-only but
              // SSBO-typed in the shader; UPDATE_AFTER_BIND lets unused input
              // slots stay unbound when nInputs < kFusedMaxInputs).
              []() {
                  std::vector<VkDescriptorType> t(
                      1 + kFusedMaxInputs + 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
                  return t;
              }(),
              sizeof(FusedElemwisePC), fp16) {}

    // output + kFusedMaxInputs inputs + program.
    size_t bda_address_table_slots() const override {
        return 1 + kFusedMaxInputs + 1;
    }

    // Attributes (from the converter):
    //   "ops"        flat int list, 4 per op: {op, dst, a, b}
    //   "input_shapes" flat int list, rank*nInputs dims (left-aligned, padded
    //                to `rank` per input; rank is inferred from the longest)
    //   "scalars"    flat float list (encoded as their int bits in the program)
    //   "rank"       common rank for nd<->linear
    //   "out_shape"  output shape (also written as input slot 0's dims when
    //                input 0 is the full-shape tensor; if input 0 is scalar,
    //                the host still places out_shape in the dims block slot 0)
    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        if (attributes.count("ops")) {
            ops_ = parse_attr_list<int>(attributes.at("ops"));
        }
        if (attributes.count("input_shapes")) {
            input_shapes_ = parse_attr_list<int>(attributes.at("input_shapes"));
        }
        if (attributes.count("scalars")) {
            scalar_floats_ = parse_attr_list<float>(attributes.at("scalars"));
        }
        if (attributes.count("rank")) {
            rank_ = std::stoi(attributes.at("rank"));
        }
        if (attributes.count("out_shape")) {
            out_shape_ = parse_attr_list<int>(attributes.at("out_shape"));
        }
    }

  private:
    std::vector<int> ops_;          // 4 ints/op
    std::vector<int> input_shapes_; // rank*nInputs, left-aligned per input
    std::vector<float> scalar_floats_;
    std::vector<int> out_shape_;
    int rank_ = 0;
    // The program buffer is (re)built on first execute (needs m_dev_/m_cmd_).
    std::shared_ptr<VulkanBuffer> prog_buf_;
    std::vector<int32_t> prog_data_;
    bool prog_built_ = false;

    // Specialized pipelines, one per distinct spec-constant vector (see the
    // shader's SC_* block). The vector holds only round-invariant words --
    // opcodes, registers, input dtypes and broadcast KINDS -- so a decode loop
    // whose dims grow every round keeps hitting the same entry. `id` is
    // pushed in the PC pad so the replay fingerprint tells variants apart.
    struct SpecVariant {
        std::unique_ptr<VulkanPipeline> pipe; // null: creation failed
        int id = 0;
        // Descriptor sets allocated FROM this pipeline. Under
        // VK_EXT_descriptor_buffer a "set" is a slot index into the owning
        // pipeline's own region, so a specialized pipeline must allocate and
        // be written through its own object: reusing the base pipeline's slot
        // writes the bytes into a region the specialized pipeline never reads,
        // and every dispatch binds blank descriptors (the values came out
        // all-zero). Also correct in descriptor-set mode, where the set is a
        // real object and either pool would do.
        VkDescriptorSet ds[vkop::kInflight] = {};
    };
    std::map<std::vector<int32_t>, SpecVariant> spec_variants_;
    static constexpr int kSpecIds = 19 + 4 * kFusedMaxOps;

    std::vector<int32_t> spec_vector(int nInputs) const {
        const int nOps = static_cast<int>(ops_.size()) / 4;
        const int rank = prog_data_[3];
        const int dtypesBase = 4 + rank * (1 + nInputs);
        const int bcBase = dtypesBase + nInputs + 4 * nOps +
                           static_cast<int>(scalar_floats_.size());
        int total = 1;
        for (int i = 0; i < rank; ++i) total *= prog_data_[4 + i];
        std::vector<int32_t> v(kSpecIds, 0);
        v[0] = 1;
        v[1] = nOps;
        v[2] = nInputs;
        for (int k = 0; k < nInputs; ++k) {
            v[3 + k] = prog_data_[dtypesBase + k];
            const int div = prog_data_[bcBase + 2 * k];
            const int mod = prog_data_[bcBase + 2 * k + 1];
            int kind = 3;                              // general N-d
            if (mod == 1) kind = 1;                    // scalar
            else if (div == 1 && mod == total) kind = 0; // same shape
            else if (mod != 0) kind = 2;               // affine
            v[11 + k] = kind;
        }
        for (int i = 0; i < kFusedMaxOps; ++i) {
            for (int j = 0; j < 4; ++j) {
                v[19 + 4 * i + j] =
                    i < nOps ? ops_[4 * i + j] : (j == 0 ? 0 : -1);
            }
        }
        return v;
    }

    // `out` receives the variant entry (its descriptor slots live there), and
    // is valid whenever the return value is non-null.
    VulkanPipeline *spec_pipeline(const std::vector<int32_t> &v,
                                  SpecVariant **out = nullptr) {
        auto it = spec_variants_.find(v);
        if (it != spec_variants_.end()) {
            if (out) *out = &it->second;
            return it->second.pipe.get();
        }
        SpecVariant var;
        var.id = static_cast<int>(spec_variants_.size()) + 1;
        std::vector<VkSpecializationMapEntry> entries(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            entries[i].constantID = static_cast<uint32_t>(i);
            entries[i].offset = static_cast<uint32_t>(i * sizeof(int32_t));
            entries[i].size = sizeof(int32_t);
        }
        VkSpecializationInfo info{};
        info.mapEntryCount = static_cast<uint32_t>(entries.size());
        info.pMapEntries = entries.data();
        info.dataSize = v.size() * sizeof(int32_t);
        info.pData = v.data();
        try {
            const bool use_uab =
                update_after_bind_ &&
                m_dev_->is_support_descriptor_update_after_bind();
            var.pipe = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(), types_, pc_size_,
                reinterpret_cast<const uint32_t *>(spv_), spv_len_, use_uab,
                required_subgroup_size_, pipeline_cache_, &info);
        } catch (const std::exception &e) {
            std::fprintf(stderr,
                         "[fused] specialized pipeline for %s failed: %s; "
                         "using the interpreter\n",
                         get_name().c_str(), e.what());
            var.pipe.reset();
        }
        VulkanPipeline *p = var.pipe.get();
        SpecVariant *slot = &spec_variants_.emplace(v, std::move(var))
                                 .first->second;
        if (out) *out = slot;
        return p;
    }

    static bool spec_enabled() {
        static const bool on = [] {
            const char *e = std::getenv("VKOP_FE_SPEC");
            return e == nullptr || std::atoi(e) != 0;
        }();
        return on;
    }

    // Build the program SSBO contents. Layout (mirrors the shader):
    //   [0] nOps  [1] nInputs  [2] nScalars  [3] rank
    //   [4 .. 4+rank)            output dims (left-aligned, padded to rank)
    //   [4+rank .. 4+rank*(1+nInputs))  input dims: input k at offset
    //                                   (k+1)*rank, ONNX right-aligned
    //   [...] ops: 4 ints/op
    //   [...] scalars (float bits as uint)
    //
    // Shapes are derived from the LIVE input/output tensors at execute time
    // (the converter-time shapes carry -1 for dynamic dims like kv_len, which
    // grows each decode round). The program (ops + scalars) is static; only
    // the dims block is rebuilt each round.
    void
    build_program(int nInputs,
                  const std::vector<std::shared_ptr<core::ITensor>> &inputs,
                  const std::shared_ptr<core::ITensor> &output) {
        int nOps = static_cast<int>(ops_.size()) / 4;
        int nScalars = static_cast<int>(scalar_floats_.size());

        // Resolve the output shape. The output tensor was resized by execute()
        // to the broadcast-max shape (or the converter out_shape_ if concrete).
        // For the dims block, slot 0 = output shape. Rank = max input rank.
        std::vector<std::vector<int>> in_shapes;
        in_shapes.reserve(nInputs);
        int rank = 0;
        for (int k = 0; k < nInputs; ++k) {
            auto s = inputs[k]->getShape();
            in_shapes.push_back(s);
            rank = std::max(rank, static_cast<int>(s.size()));
        }
        std::vector<int> out_shp = output->getShape();
        if (out_shp.empty())
            out_shp = out_shape_; // fallback to converter
        rank = std::max(rank, static_cast<int>(out_shp.size()));
        if (rank == 0)
            rank = 1;
        rank = std::min(rank, 8); // IArr8 cap

        prog_data_.clear();
        prog_data_.push_back(nOps);
        prog_data_.push_back(nInputs);
        prog_data_.push_back(nScalars);
        prog_data_.push_back(rank);

        // Dims block layout: [outDims (rank)] [in0Dims (rank)] [in1Dims] ...
        // The output shape occupies the FIRST `rank` ints (the shader reads
        // outDims from dimsBase+0), then EACH input's own shape follows at
        // dimsBase + (k+1)*rank. This is critical for broadcast chains: input
        // 0 may be a lower-rank / broadcast tensor (e.g. a ReduceMean [1,1,N,1]
        // feeding a pointwise Mul with a [1,1,N,M] tensor) and MUST NOT be
        // aliased to the output shape — otherwise broadcast_index reads input
        // 0 with the output dims and strays out of bounds.
        auto push_left_aligned = [&](const std::vector<int> &s) {
            for (int i = 0; i < rank; ++i) {
                prog_data_.push_back(
                    (i < static_cast<int>(s.size()) && s[i] > 0) ? s[i] : 1);
            }
        };
        push_left_aligned(out_shp);
        // Each input's shape, ONNX right-aligned (pad LEADING with 1 so a
        // lower-rank input broadcasts on its trailing axes — matches the
        // shader's broadcast_index which treats any dim==1 as a broadcast
        // axis).
        for (int k = 0; k < nInputs; ++k) {
            const auto &s = in_shapes[k];
            // Right-align: leading 1s, then the shape in trailing slots.
            std::vector<int> padded(rank, 1);
            int r =
                static_cast<int>(std::min(s.size(), static_cast<size_t>(rank)));
            for (int i = 0; i < r; ++i) {
                padded[rank - r + i] = (s[i] > 0) ? s[i] : 1;
            }
            for (int i = 0; i < rank; ++i)
                prog_data_.push_back(padded[i]);
        }
        // Input dtypes block: nInputs ints, 1 = fp16 (uint16_t packed), 0 =
        // fp32. Enables fusion across a dtype-crossing Cast — the shader reads
        // each input at its native stride (unpackHalf2x16 vs uintBitsToFloat)
        // and computes in fp32 registers, so a Cast inside the chain is a
        // register no-op. The build dtype (fp16/fp32 spv) follows the OUTPUT
        // dtype; inputs may differ.
        //
        // 2 = bf16: same two-per-word stride as fp16, decoded with the bf16
        // unpack (fused_elemwise.comp dec16). The code is per INPUT, so a bf16
        // chain may still read an fp32/fp16 leaf across a fused Cast; the
        // store format is the build's (the _bf16 module packs bf16).
        for (int k = 0; k < nInputs; ++k) {
            int dt = 0;
            if (inputs[k]->dtype() == typeid(uint16_t)) {
                dt = inputs[k]->elem_kind() == core::ElemKind::kBFloat16 ? 2
                                                                         : 1;
            }
            prog_data_.push_back(dt);
        }
        // Ops.
        for (int v : ops_)
            prog_data_.push_back(v);
        // Scalars (float bits as uint32).
        for (float s : scalar_floats_) {
            uint32_t bits;
            std::memcpy(&bits, &s, sizeof(bits));
            prog_data_.push_back(static_cast<int32_t>(bits));
        }
        // Broadcast descriptors, 2 ints/input: the input's element index is
        // (lin / div) % mod when the dims it keeps form ONE contiguous run of
        // the output's non-1 dims (same shape, scalar, [1,1,C] over [1,N,C],
        // [N,1] over [N,C], [1,1,S,T] over [1,H,S,T], ...). mod 0 = not
        // affine; the shader then decomposes the N-d coordinate per element.
        std::vector<int> o(rank, 1);
        for (int i = 0; i < rank; ++i)
            o[i] = (i < static_cast<int>(out_shp.size()) && out_shp[i] > 0)
                       ? out_shp[i]
                       : 1;
        for (int k = 0; k < nInputs; ++k) {
            const auto &s = in_shapes[k];
            std::vector<int> p(rank, 1);
            int r =
                static_cast<int>(std::min(s.size(), static_cast<size_t>(rank)));
            for (int i = 0; i < r; ++i)
                p[rank - r + i] = (s[i] > 0) ? s[i] : 1;
            int first = -1;
            int last = -1;
            bool affine = true;
            bool gap = false;
            for (int i = 0; i < rank; ++i) {
                if (o[i] == 1)
                    continue;
                bool kept = (p[i] == o[i]);
                if (!kept && p[i] != 1) {
                    affine = false; // not a broadcast of the output shape
                    break;
                }
                if (kept) {
                    if (gap) {
                        affine = false;
                        break;
                    }
                    if (first < 0)
                        first = i;
                    last = i;
                } else if (first >= 0) {
                    gap = true;
                }
            }
            int div = 1;
            int mod = 0;
            if (affine) {
                if (first < 0) {
                    mod = 1; // scalar
                } else {
                    long long m = 1;
                    long long d = 1;
                    for (int i = first; i <= last; ++i)
                        m *= o[i];
                    for (int i = last + 1; i < rank; ++i)
                        d *= o[i];
                    div = static_cast<int>(d);
                    mod = static_cast<int>(m);
                }
            }
            prog_data_.push_back(div);
            prog_data_.push_back(mod);
        }
    }
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        // Build dtype follows the chain's TERMINAL (output) dtype. Leaf inputs
        // may be mixed fp16/fp32 (fusion across a dtype-crossing Cast); each is
        // bound at its own dtype and the shader's per-input dtype flag selects
        // the load stride. The terminal/output dtype decides the store packing.
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto output = core::as_tensor<T>(outputs[0]);

            int nInputs = static_cast<int>(inputs.size());
            nInputs = std::min(nInputs, kFusedMaxInputs);

            // Compute the broadcast-max output shape from the LIVE input
            // tensors (the converter-time shapes carry -1 for dynamic dims
            // like kv_len, which grows each decode round). ONNX right-aligned
            // broadcast: align to the max rank, element-wise max (1
            // broadcasts).
            int rank = 0;
            for (int k = 0; k < nInputs; ++k) {
                rank = std::max(rank,
                                static_cast<int>(inputs[k]->getShape().size()));
            }
            rank = std::min(rank, 8); // IArr8 cap
            std::vector<int> out_shp(rank, 1);
            for (int k = 0; k < nInputs; ++k) {
                auto s = inputs[k]->getShape();
                int r = static_cast<int>(
                    std::min(s.size(), static_cast<size_t>(rank)));
                for (int i = 0; i < r; ++i) {
                    int dim = s[r - 1 - i] > 0 ? s[r - 1 - i] : 1;
                    int idx = rank - 1 - i;
                    out_shp[idx] = std::max(out_shp[idx], dim);
                }
            }
            if (out_shp.empty())
                out_shp = out_shape_;
            int total = total_elems(out_shp);
            if (output->num_elements() != total) {
                output->resize(out_shp);
            } else {
                // Same element count, possibly different RANK: the output may
                // be a recycled tensor still carrying its previous owner's
                // dims ([1,1152,32,32] and [1,1152,1,32,32] have the same
                // element count). resize() is skipped by the count check, and
                // build_program() then left-pads that stale lower-rank shape
                // into the rank-sized output dims block, so the shader
                // decomposes gid in the wrong coordinate system and applies
                // every broadcast operand on the wrong axis. The output is this
                // chain's own, so re-stamping its logical shape is always right
                // no matter where the object came from.
                output->reshape_view(out_shp);
            }

            auto out_buf = bind_ssbo<T>(outputs[0], /*is_output=*/true);
            // Bind each input at its OWN dtype (fusion across Cast means inputs
            // may be fp16 while the output is fp32, or vice versa). The
            // shader's per-input dtype flag (build_program) selects the load
            // stride.
            for (int k = 0; k < nInputs; ++k) {
                dispatch_by_dtype(inputs[k]->dtype(), [&](auto dummy) {
                    using U = decltype(dummy);
                    bind_ssbo<U>(inputs[k], /*is_output=*/false);
                });
            }
            // The program SSBO lives at binding MAX_INPUTS+1 (=9). Descriptor
            // binding is positional (objs_[i] -> binding i), so the unused
            // input slots nInputs..MAX_INPUTS-1 must be filled with a valid
            // SSBO placeholder (the output buffer is fine — the shader's
            // input-preload loop is gated by nInputs and never reads them).
            for (int k = nInputs; k < kFusedMaxInputs; ++k) {
                objs_.emplace_back(out_buf);
            }

            // Build the program SSBO each round (dims change with kv_len; the
            // op program is static). The program is tiny (a few hundred bytes)
            // so vkCmdUpdateBuffer handles it inline.
            build_program(nInputs, inputs, outputs[0]);
            if (!prog_built_) {
                prog_buf_ = std::make_shared<VulkanBuffer>(
                    m_dev_,
                    static_cast<VkDeviceSize>(prog_data_.size() *
                                              sizeof(int32_t)),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                prog_built_ = true;
            }
            // Upload (data may have grown if the dims changed across rounds).
            // Pre-set SHADER_READ so updateBuffer's restore barrier is a real
            // TRANSFER_WRITE -> SHADER_READ visibility edge.
            const VkDeviceSize prog_bytes =
                prog_data_.size() * sizeof(int32_t);
            prog_buf_->readBarrier(m_cmd_->get(), prog_bytes, 0);
            prog_buf_->updateBuffer(m_cmd_->get(), prog_data_.data(),
                                    prog_bytes);
            objs_.emplace_back(prog_buf_);

            FusedElemwisePC pc{};
            pc.total = total;
            pc.nInputs = nInputs;
            pc.nOps = static_cast<int>(ops_.size()) / 4;
            pc.nScalars = static_cast<int>(scalar_floats_.size());
            // fp16: one thread per uint word (two packed half elements). The
            // shader guards `if (gid >= (total+1)/2) return;`, so dispatching
            // `total` threads is a 2× overdispatch — correct but wasteful on
            // large fp16 chains. Dispatch ceil(total/2) threads instead.
            // fp32: one thread per element.
            constexpr bool is_fp16 = std::is_same<T, uint16_t>::value;
            int nthreads = is_fp16 ? (total + 1) / 2 : total;
            const int nOps = static_cast<int>(ops_.size()) / 4;
            VulkanPipeline *sp = nullptr;
            SpecVariant *var = nullptr;
            if (spec_enabled() && spv_ && nOps <= kFusedMaxOps &&
                nInputs <= kFusedMaxInputs &&
                !bound_buffer_exceeds_descriptor_limit()) {
                // The specialized path binds descriptors directly (it never
                // goes through submit()'s BDA switch), so an oversized buffer
                // must fall back to the interpreter path, whose submit() builds
                // the BDA pipeline on demand.
                auto v = spec_vector(nInputs);
                sp = spec_pipeline(v, &var);
                if (sp) pc._pad0 = var->id;
            }
            if (sp) {
                // Allocate/write through the SPECIALIZED pipeline, not the
                // base one: in descriptor-buffer mode a set is a slot in the
                // pipeline's own region (see SpecVariant::ds), so allocating
                // from the base pipeline writes the descriptor bytes into a
                // region this pipeline never reads and the dispatch binds
                // blank descriptors (address=0, range=0 -> all-zero output).
                // In descriptor-set mode the set is a real object and either
                // pool would do; allocating here keeps one code path.
                if (!var->ds[m_id_]) {
                    var->ds[m_id_] = sp->allocDescriptorSets();
                }
                fillWriteDescriptorSets(var->ds[m_id_]);
                sp->updateDescriptorSets(writes_);
                m_cmd_->bind(*sp, var->ds[m_id_]);
                m_cmd_->push_constants(*sp, static_cast<uint32_t>(pc_size_),
                                       &pc);
                dispatch_and_record(UP_DIV(nthreads, 256), 1, 1, &pc);
            } else {
                submit(&pc, UP_DIV(nthreads, 256), 1, 1);
            }
        });
    }
};

} // namespace ops
} // namespace vkop

#endif // OPS_FUSED_ELEMWISE_HPP_
