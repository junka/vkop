// Copyright 2026 @junka
#ifndef OPS_VISUAL_GRID_EMBED_HPP_
#define OPS_VISUAL_GRID_EMBED_HPP_

#include "core/DType.hpp"
#include "core/Tensor.hpp"
#include "ops/Operator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// CPU-only op: fused Qwen3-VL visual-tower grid chain (converter pass
// fold_visual_grid_embed).
//
// The export derives, at run time, two data-dependent tensors from the int64
// grid_thw input through ~79 tiny nodes: the int64 grid-index arithmetic
// (Range/Div/Mul/Add, linspace floor/fraction table Gathers), the fp16/fp32
// bilinear weights, the four pos_embed Gathers + Muls + Adds, the RoPE
// row/col phase tables (Range/Cast/Mul/Add/Reshape) and the final Reshape.
// Almost all of those are int64 shape arithmetic, each a separate dispatch or
// host round trip. This op evaluates the whole chain on the host and caches
// the result on the grid_thw fingerprint (compare, never learn -- the same
// rule NonZero/Range use).
//
// Inputs (in order):
//   0 grid_thw           int64    [N, 3]  (column 1 = h, column 2 = w)
//   1 lin_fl             int64    [rows * max_grid]  floor(linspace) table
//   2 lin_dh             f16/f32  [same length]      fraction table
//   3 pos_embed_padded   16-bit  [rows, hidden]      table
//   4 inv_hi             f32     [rot/2]             RoPE half table
//   5 inv_lo             f32     [rot/2]
//
// Outputs:
//   0 pos_embed  [S, hidden]  at the graph's declared width (fp16, bf16 or
//                             fp32)
//   1 phase      [S, rot/2]   fp32 (the phase the SinCos node consumes)
//
// S = (h / m) * (w / m) * m * m (= h * w for m = 2), tokens ordered
// (rb, cb, ir, ic) -- row major over the merge blocks, matching
// qwen3vl_visual_dynamic.VisualDynamic._pos_embeds / _rope.
//
// Arithmetic matches the nodes it replaces bit for bit, including their
// intermediate roundings (the graph's weight chain dtype is fp16 in an fp16
// artifact, bf16 in a bf16 artifact and fp32 in the un-downcast export):
//   * weights: dh/dw are rounded to the weight dtype, 1 - d, the four
//     products and the Cast(to=10 fp16) are rounded after each node; the
//     blend sums (((g0*w0) + (g1*w1)) + (g2*w2)) + (g3*w3) in fp32 in the
//     export's order and stores at the output's declared dtype.
//   * phase: row * inv_hi[k] + col * inv_lo[k], separate fp32 multiply then
//     add (FP contraction disabled around it).
//
// Outputs are assembled on the host and uploaded through the normal deferred
// path. The constant tables are read once. On a repeated grid the cached
// bytes are re-filled and re-uploaded without recomputing the index math.
namespace vkop {
namespace ops {

class VisualGridEmbed : public Operator {
  public:
    // Single-impl op: always the SSBO path (no image twin).
    bool uses_buffer_backend() const override { return true; }

    explicit VisualGridEmbed() : Operator(OpType::VISUAL_GRID_EMBED, {}) {}

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        auto read_i = [&](const char *key, int &dst) {
            auto it = attributes.find(key);
            if (it == attributes.end()) {
                return;
            }
            try {
                dst = std::stoi(it->second);
            } catch (const std::exception &) {
                throw std::runtime_error(
                    std::string("VisualGridEmbed: attribute '") + key + "' '" +
                    it->second + "' is not an integer");
            }
        };
        read_i("spatial_merge", spatial_merge_);
        read_i("num_grid_per_side", num_grid_per_side_);
        read_i("max_grid", max_grid_);
        if (spatial_merge_ <= 0 || num_grid_per_side_ <= 0 || max_grid_ <= 0) {
            throw std::runtime_error(
                "VisualGridEmbed: spatial_merge/num_grid_per_side/max_grid "
                "must be > 0");
        }
        if (max_grid_ % spatial_merge_ != 0) {
            throw std::runtime_error(
                "VisualGridEmbed: max_grid must be divisible by "
                "spatial_merge");
        }
    }

    bool has_host_side_effects() const override { return true; }

    // Replay answers, same shape as NonZero/Range: a repeating grid means
    // the host half reproduces the same bytes, so refresh_dynamic_params()
    // can redo it on a replayed segment.
    bool recording_changes_per_round() const override { return !reusable_; }
    bool did_host_work_last_round() const override { return !reusable_; }

    bool refresh_dynamic_params(
        const std::vector<std::shared_ptr<core::ITensor>> & /*inputs*/,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        if (!reusable_ || outputs.size() != 2 || !outputs[0] || !outputs[1]) {
            return false;
        }
        if (outputs[0]->dtype() != *out0_dtype_ ||
            outputs[1]->dtype() != typeid(float)) {
            return false;
        }
        // Re-fill from the cached payload and mark the tensors device-resident
        // (the replayed recording re-issues the upload the recording made;
        // this mirrors execute()'s tail, which ends in copyToGPUDeferred's
        // toGPU()).
        if (!fill_output(outputs[0], out0_shape_, cached_out0_, *out0_dtype_)) {
            return false;
        }
        if (!fill_output(outputs[1], out1_shape_, cached_out1_,
                         typeid(float))) {
            return false;
        }
        // Mirror execute()'s tail: the recording that gets replayed holds the
        // upload of the cached bytes (or, when the buffer already carries
        // them, no upload at all -- see upload_output), so the host copy is
        // marked device-resident for downstream is_on_GPU() checks.
        outputs[0]->toGPU();
        outputs[1]->toGPU();
        return true;
    }

    void invalidate_shape_cache() override {
        invalidate_pending_ = true;
        reusable_ = false;
    }

    // CPU-only (no pipeline/spv, no submit()): the record-once-replay state
    // machine keys on dispatch fingerprints and would see an empty one, mark
    // it CACHED, and skip execute() on later rounds, leaving the outputs
    // stale (same reason Shape refuses replay).
    void enable_replay(bool /*v*/) override { replay_enabled_ = false; }

  private:
    int spatial_merge_ = 2;
    int num_grid_per_side_ = 48;
    int max_grid_ = 256;

    // Fingerprint of the last computed result.
    std::vector<int64_t> cached_grid_;
    bool cached_valid_ = false;
    bool reusable_ = false;
    bool invalidate_pending_ = false;

    // Constant tables, decoded once (read-only leaves).
    std::vector<int64_t> lin_fl_;
    std::vector<float> lin_dh_;
    std::vector<float> pos_embed_;
    std::vector<float> inv_hi_;
    std::vector<float> inv_lo_;
    bool tables_loaded_ = false;

    // Last computed outputs (raw bytes in the output's storage T).
    std::vector<uint8_t> cached_out0_;
    std::vector<uint8_t> cached_out1_;
    std::vector<int> out0_shape_;
    std::vector<int> out1_shape_;
    const std::type_info *out0_dtype_ = &typeid(uint16_t);
    core::ElemKind cached_out0_kind_ = core::ElemKind::kFloat16;

    // GPU-side state of the two outputs: the last buffer identity + payload
    // size uploaded for each. A repeat round whose buffer identity and size
    // match skips the upload (the bytes are identical; see upload_output).
    struct UploadState {
        uintptr_t buf_id = 0;
        size_t bytes = 0;
        const std::type_info *dtype = nullptr;
        uint64_t gen = 0;
    };
    UploadState uploaded_out0_, uploaded_out1_;
    // Bumped whenever compute() rewrites the cached payload. A grid change
    // that happens to produce the same token count (e.g. 4x6 -> 6x4) keeps
    // the buffer identity and size, so the generation is what forces the
    // re-upload in that case.
    uint64_t payload_gen_ = 0;

    // Round the host payload to the output's storage container.
    bool fill_output(const std::shared_ptr<core::ITensor> &out,
                     const std::vector<int> &shape,
                     const std::vector<uint8_t> &bytes,
                     const std::type_info &ti) {
        if (ti == typeid(float)) {
            auto t = core::as_tensor<float>(out);
            if (!t) {
                return false;
            }
            if (t->getShape() != shape) {
                t->resize(shape);
            }
            std::vector<float> v(bytes.size() / sizeof(float));
            if (!bytes.empty()) {
                std::memcpy(v.data(), bytes.data(), bytes.size());
            }
            t->fillToCPU(v);
            return true;
        }
        auto t = core::as_tensor<uint16_t>(out);
        if (!t) {
            return false;
        }
        if (t->getShape() != shape) {
            t->resize(shape);
        }
        std::vector<uint16_t> v(bytes.size() / sizeof(uint16_t));
        if (!bytes.empty()) {
            std::memcpy(v.data(), bytes.data(), bytes.size());
        }
        t->fillToCPU(v);
        return true;
    }

    // Read a read-only leaf table once. A loaded initializer keeps its host
    // bytes (the loader uploaded through an explicit src), so read them
    // directly and avoid a GPU readback + segment boundary; a streamed table
    // (no host bytes) falls back to copyToCPU.
    template <typename T>
    void read_leaf(const std::shared_ptr<core::ITensor> &t,
                   std::vector<T> &dst) {
        auto typed = core::as_tensor<T>(t);
        if (!typed) {
            throw std::runtime_error("VisualGridEmbed " + get_name() +
                                     ": table input has an unexpected dtype");
        }
        // A loaded initializer keeps its host bytes and copyToCPU returns them
        // without a GPU round trip (see ITensor::copyToCPU); a streamed table
        // falls back to a real readback. This runs once per model.
        if (!t->is_read_only_leaf() || !typed->has_cpu_data()) {
            typed->copyToCPU(m_cmdpool_);
        }
        dst.assign(typed->data().begin(), typed->data().end());
    }

    // Fetch the constant tables from the read-only leaves (once).
    void load_tables(const std::vector<std::shared_ptr<core::ITensor>> &inputs) {
        if (tables_loaded_) {
            return;
        }
        if (inputs[1]->dtype() != typeid(int64_t)) {
            throw std::runtime_error(
                "VisualGridEmbed: input 1 (lin_fl) must be int64");
        }
        read_leaf<int64_t>(inputs[1], lin_fl_);
        lin_dh_.assign(lin_fl_.size(), 0.0f);
        if (inputs[2]->dtype() == typeid(float)) {
            std::vector<float> v;
            read_leaf<float>(inputs[2], v);
            if (v.size() != lin_fl_.size()) {
                throw std::runtime_error(
                    "VisualGridEmbed: lin_dh and lin_fl lengths differ");
            }
            lin_dh_ = std::move(v);
        } else if (inputs[2]->dtype() == typeid(uint16_t)) {
            std::vector<uint16_t> v;
            read_leaf<uint16_t>(inputs[2], v);
            if (v.size() != lin_fl_.size()) {
                throw std::runtime_error(
                    "VisualGridEmbed: lin_dh and lin_fl lengths differ");
            }
            const bool bf16 = inputs[2]->elem_kind() ==
                              core::ElemKind::kBFloat16;
            for (size_t i = 0; i < v.size(); ++i) {
                lin_dh_[i] = bf16 ? core::bf16_to_float(v[i])
                                  : core::ITensor::fp16_to_fp32(v[i]);
            }
        } else {
            throw std::runtime_error(
                "VisualGridEmbed: input 2 (lin_dh) must be float32 or 16-bit");
        }
        // pos_embed table: decoded to fp32 once, rounded exactly as the
        // Gather node's output format (the table is fp16 storage in the
        // export; a bf16 artifact's Gather writes bf16 -- rounded per element
        // in load_gather).
        if (inputs[3]->dtype() == typeid(uint16_t)) {
            std::vector<uint16_t> v;
            read_leaf<uint16_t>(inputs[3], v);
            const bool bf16 = inputs[3]->elem_kind() ==
                              core::ElemKind::kBFloat16;
            pos_embed_.resize(v.size());
            for (size_t i = 0; i < v.size(); ++i) {
                pos_embed_[i] = bf16 ? core::bf16_to_float(v[i])
                                     : core::ITensor::fp16_to_fp32(v[i]);
            }
        } else if (inputs[3]->dtype() == typeid(float)) {
            std::vector<float> v;
            read_leaf<float>(inputs[3], v);
            // The graph's pos_embed_gathers produce fp16, so a float table
            // round-trips through fp16.
            pos_embed_.resize(v.size());
            for (size_t i = 0; i < v.size(); ++i) {
                pos_embed_[i] = core::ITensor::fp16_to_fp32(
                    core::ITensor::fp32_to_fp16(v[i]));
            }
        } else {
            throw std::runtime_error(
                "VisualGridEmbed: input 3 (pos_embed_padded) must be 16-bit "
                "or float32");
        }
        if (inputs[4]->dtype() != typeid(float) ||
            inputs[5]->dtype() != typeid(float)) {
            throw std::runtime_error(
                "VisualGridEmbed: inv_hi and inv_lo must be float32");
        }
        read_leaf<float>(inputs[4], inv_hi_);
        read_leaf<float>(inputs[5], inv_lo_);
        tables_loaded_ = true;
    }

    static float round_to(float x, core::ElemKind k) {
        if (k == core::ElemKind::kFloat16) {
            return core::ITensor::fp16_to_fp32(
                core::ITensor::fp32_to_fp16(x));
        }
        if (k == core::ElemKind::kBFloat16) {
            return core::bf16_to_float(core::float_to_bf16(x));
        }
        return x;
    }

#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((optimize("O2", "fp-contract=off")))
#endif
    static float phase_value(float row_f, float hi, float col_f, float lo) {
        const float r = row_f * hi;
        const float c = col_f * lo;
        return r + c;
    }

    // Blend one output element: fp32 register program of the FusedElemwise
    // the chain used (separate multiply/add, no contraction).
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((optimize("O2", "fp-contract=off")))
#endif
    static float blend_value(float p0, float w0, float p1, float w1, float p2,
                             float w2, float p3, float w3) {
        const float r0 = p0 * w0;
        const float r1 = p1 * w1;
        const float r2 = p2 * w2;
        const float r3 = p3 * w3;
        const float s0 = r0 + r1;
        const float s1 = s0 + r2;
        return s1 + r3;
    }

    // Compute all images into the cached payload buffers.
    void compute(const std::vector<int64_t> &grid, int n_img, bool out0_bf16,
                 bool out0_fp16, core::ElemKind wkind, int hidden, int tbl_rows,
                 int half_dim, size_t total) {
        const int m = spatial_merge_;
        const int N = num_grid_per_side_;
        cached_out0_.resize(total * static_cast<size_t>(hidden) *
                            (out0_fp16 || out0_bf16 ? 2 : 4));
        cached_out1_.resize(total * static_cast<size_t>(half_dim) *
                            sizeof(float));
        uint8_t *o0 = cached_out0_.data();
        uint8_t *o1 = cached_out1_.data();
        const bool out0_f32 = !out0_bf16 && !out0_fp16;

        auto store0 = [&](size_t idx, float v) {
            if (out0_f32) {
                std::memcpy(o0 + idx * 4, &v, 4);
            } else {
                uint16_t bits = out0_bf16 ? core::float_to_bf16(v)
                                          : core::ITensor::fp32_to_fp16(v);
                std::memcpy(o0 + idx * 2, &bits, 2);
            }
        };
        auto store1 = [&](size_t idx, float v) {
            std::memcpy(o1 + idx * sizeof(float), &v, sizeof(float));
        };
        // Gather output format: fp16 in the fp16/fp32 artifacts, bf16 in the
        // bf16 artifact (the table is fp16 storage).
        auto gather = [&](int64_t row, const float *tbl, float *dst) {
            if (row < 0 || row >= tbl_rows) {
                std::fill(dst, dst + hidden, 0.0f);
                return;
            }
            const float *src =
                tbl + static_cast<size_t>(row) * static_cast<size_t>(hidden);
            if (out0_bf16) {
                for (int c = 0; c < hidden; ++c) {
                    dst[c] = round_to(src[c], core::ElemKind::kBFloat16);
                }
            } else {
                std::memcpy(dst, src,
                            static_cast<size_t>(hidden) * sizeof(float));
            }
        };
        // The blend multiplies the gather output by the Cast(to=10 fp16)
        // weight: in the fp32 export the weight chain is fp32 and Cast_6..9
        // round it to fp16; in the bf16 artifact Cast_6..9 repack the bf16
        // weight as fp16; in the fp16 artifact the Cast was removed.
        auto weight_as_fe = [&](float x) -> float {
            if (out0_bf16 || wkind == core::ElemKind::kFloat32) {
                return core::ITensor::fp16_to_fp32(
                    core::ITensor::fp32_to_fp16(x));
            }
            return x;
        };

        std::vector<float> hbuf(static_cast<size_t>(hidden) * 4);
        float *b0 = hbuf.data();
        float *b1 = b0 + hidden;
        float *b2 = b1 + hidden;
        float *b3 = b2 + hidden;
        const float *tbl = pos_embed_.data();

        size_t tok_base = 0;
        for (int t = 0; t < n_img; ++t) {
            const int h = static_cast<int>(grid[static_cast<size_t>(t) * 3 + 1]);
            const int w = static_cast<int>(grid[static_cast<size_t>(t) * 3 + 2]);
            const int mh = h / m;
            const int mw = w / m;
            // _axis(n): index = (n / m) * max_grid + [0..n-1]; the table row
            // stride is max_grid.
            const int hrow = (h / m) * max_grid_;
            const int wrow = (w / m) * max_grid_;

            int tok = 0;
            for (int rb = 0; rb < mh; ++rb) {
                for (int cb = 0; cb < mw; ++cb) {
                    for (int ir = 0; ir < m; ++ir) {
                        for (int ic = 0; ic < m; ++ic) {
                            const int hi = rb * m + ir;
                            const int wi = cb * m + ic;
                            const int64_t hf =
                                lin_fl_[static_cast<size_t>(hrow + hi)];
                            const int64_t wf =
                                lin_fl_[static_cast<size_t>(wrow + wi)];
                            const float dh =
                                round_to(lin_dh_[static_cast<size_t>(hrow + hi)],
                                         wkind);
                            const float dw =
                                round_to(lin_dh_[static_cast<size_t>(wrow + wi)],
                                         wkind);
                            const float one_dh = round_to(1.0f - dh, wkind);
                            const float one_dw = round_to(1.0f - dw, wkind);
                            const float fw0 = weight_as_fe(
                                round_to(one_dh * one_dw, wkind));
                            const float fw1 = weight_as_fe(
                                round_to(one_dh * dw, wkind));
                            const float fw2 = weight_as_fe(
                                round_to(dh * one_dw, wkind));
                            const float fw3 = weight_as_fe(
                                round_to(dh * dw, wkind));

                            const int64_t base =
                                hf * static_cast<int64_t>(N) + wf;
                            gather(base, tbl, b0);
                            gather(base + 1, tbl, b1);
                            gather(base + N, tbl, b2);
                            gather(base + N + 1, tbl, b3);
                            const size_t out0_row =
                                (tok_base + static_cast<size_t>(tok)) *
                                static_cast<size_t>(hidden);
                            for (int c = 0; c < hidden; ++c) {
                                store0(out0_row + static_cast<size_t>(c),
                                       blend_value(b0[c], fw0, b1[c], fw1,
                                                   b2[c], fw2, b3[c], fw3));
                            }
                            const size_t out1_row =
                                (tok_base + static_cast<size_t>(tok)) *
                                static_cast<size_t>(half_dim);
                            const float row_f = static_cast<float>(hi);
                            const float col_f = static_cast<float>(wi);
                            for (int k = 0; k < half_dim; ++k) {
                                store1(out1_row + static_cast<size_t>(k),
                                       phase_value(row_f, inv_hi_[k], col_f,
                                                   inv_lo_[k]));
                            }
                            ++tok;
                        }
                    }
                }
            }
            tok_base += static_cast<size_t>(h) * static_cast<size_t>(w);
        }
    }

    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        set_did_host_work_last_round(true);
        if (inputs.size() != 6) {
            throw std::runtime_error(
                "VisualGridEmbed " + get_name() +
                ": expects 6 inputs (grid_thw, lin_fl, lin_dh, "
                "pos_embed_padded, inv_hi, inv_lo)");
        }
        if (outputs.size() != 2) {
            throw std::runtime_error(
                "VisualGridEmbed " + get_name() +
                ": expects 2 outputs ([pos_embed, phase])");
        }
        if (inputs[0]->dtype() != typeid(int64_t)) {
            throw std::runtime_error(
                "VisualGridEmbed " + get_name() +
                ": input 0 (grid_thw) must be int64");
        }
        const auto &out0_dt = outputs[0]->dtype();
        if (out0_dt != typeid(float) && out0_dt != typeid(uint16_t)) {
            throw std::runtime_error(
                "VisualGridEmbed " + get_name() +
                ": output 0 must be float32 or 16-bit storage");
        }
        if (outputs[1]->dtype() != typeid(float)) {
            throw std::runtime_error(
                "VisualGridEmbed " + get_name() + ": output 1 must be float32");
        }
        const core::ElemKind out0_kind = outputs[0]->elem_kind();
        const bool out0_bf16 = out0_kind == core::ElemKind::kBFloat16;
        const bool out0_fp16 = out0_dt == typeid(uint16_t) && !out0_bf16;

        // Read grid_thw (host-copy-valid graph input: no readback).
        auto grid_t = core::as_tensor<int64_t>(inputs[0]);
        grid_t->copyToCPU(m_cmdpool_);
        const auto grid_shape = grid_t->getShape();
        if (grid_shape.size() != 2 || grid_shape[1] != 3 ||
            grid_shape[0] < 1) {
            throw std::runtime_error(
                "VisualGridEmbed " + get_name() +
                ": grid_thw must have shape [N, 3] with N >= 1 (got rank " +
                std::to_string(grid_shape.size()) + ")");
        }
        const int n_img = grid_shape[0];
        std::vector<int64_t> grid_vals(static_cast<size_t>(n_img) * 3);
        for (int i = 0; i < n_img * 3; ++i) {
            grid_vals[static_cast<size_t>(i)] = (*grid_t)[i];
        }
        for (int t = 0; t < n_img; ++t) {
            if (grid_vals[static_cast<size_t>(t) * 3] != 1) {
                throw std::runtime_error(
                    "VisualGridEmbed " + get_name() +
                    ": grid_t != 1 is not supported (single image per call)");
            }
        }

        // Reusable when the grid repeats and the output container matches the
        // cached result.
        reusable_ = cached_valid_ && !invalidate_pending_ &&
                    grid_vals == cached_grid_ && out0_dt == *out0_dtype_ &&
                    out0_kind == cached_out0_kind_;
        invalidate_pending_ = false;
        if (reusable_) {
            set_did_host_work_last_round(false);
            fill_output(outputs[0], out0_shape_, cached_out0_, *out0_dtype_);
            fill_output(outputs[1], out1_shape_, cached_out1_, typeid(float));
            upload_output(outputs[0], cached_out0_, uploaded_out0_);
            upload_output(outputs[1], cached_out1_, uploaded_out1_);
            return;
        }

        // (Re)compute. The constant tables are read once; a grid change only
        // re-runs the indexing arithmetic.
        load_tables(inputs);
        const int m = spatial_merge_;
        const auto tbl_shape = inputs[3]->getShape();
        if (tbl_shape.size() != 2 || tbl_shape[0] <= 0 || tbl_shape[1] <= 0) {
            throw std::runtime_error(
                "VisualGridEmbed " + get_name() +
                ": pos_embed_padded must be rank-2 [rows, hidden]");
        }
        const int hidden = tbl_shape[1];
        const int tbl_rows = tbl_shape[0];
        if (static_cast<int64_t>(lin_fl_.size()) <
            (static_cast<int64_t>(max_grid_) / m + 1) * max_grid_) {
            throw std::runtime_error(
                "VisualGridEmbed " + get_name() +
                ": linspace table is smaller than max_grid expects");
        }
        if (static_cast<size_t>(pos_embed_.size()) !=
            static_cast<size_t>(tbl_rows) * static_cast<size_t>(hidden)) {
            throw std::runtime_error(
                "VisualGridEmbed " + get_name() +
                ": pos_embed_padded payload does not match its shape");
        }
        if (inv_hi_.empty() || inv_hi_.size() != inv_lo_.size()) {
            throw std::runtime_error(
                "VisualGridEmbed " + get_name() +
                ": inv_hi and inv_lo must be non-empty and equal length");
        }
        const int half_dim = static_cast<int>(inv_hi_.size());

        size_t total = 0;
        for (int t = 0; t < n_img; ++t) {
            const int64_t h = grid_vals[static_cast<size_t>(t) * 3 + 1];
            const int64_t w = grid_vals[static_cast<size_t>(t) * 3 + 2];
            if (h < m || w < m || h % m != 0 || w % m != 0) {
                throw std::runtime_error(
                    "VisualGridEmbed " + get_name() +
                    ": grid h/w must be positive multiples of spatial_merge "
                    "(got h=" + std::to_string(h) +
                    ", w=" + std::to_string(w) + ")");
            }
            if (h > max_grid_ || w > max_grid_) {
                throw std::runtime_error(
                    "VisualGridEmbed " + get_name() +
                    ": grid h/w must be <= max_grid (" +
                    std::to_string(max_grid_) + ")");
            }
            total += static_cast<size_t>(h) * static_cast<size_t>(w);
        }
        if (total == 0 ||
            total > static_cast<size_t>(std::numeric_limits<int>::max()) /
                        static_cast<size_t>(std::max(hidden, half_dim))) {
            throw std::runtime_error(
                "VisualGridEmbed " + get_name() +
                ": token count out of range for 32-bit indexing");
        }
        // Weight-chain dtype: bf16 for a bf16 graph; otherwise the type the
        // converter left lin_dh at (fp16 after the fp16 domain pass, fp32 in
        // the un-downcast export).
        const core::ElemKind wkind =
            out0_bf16 ? core::ElemKind::kBFloat16
                      : (inputs[2]->dtype() == typeid(float)
                             ? core::ElemKind::kFloat32
                             : core::ElemKind::kFloat16);

        compute(grid_vals, n_img, out0_bf16, out0_fp16, wkind, hidden, tbl_rows,
                half_dim, total);
        ++payload_gen_;
        const int total_i = static_cast<int>(total);
        out0_shape_ = {total_i, hidden};
        out1_shape_ = {total_i, half_dim};
        out0_dtype_ = &outputs[0]->dtype();
        cached_out0_kind_ = out0_kind;
        cached_grid_ = grid_vals;
        cached_valid_ = true;
        reusable_ = true;
        set_did_host_work_last_round(true);
        fill_output(outputs[0], out0_shape_, cached_out0_, *out0_dtype_);
        fill_output(outputs[1], out1_shape_, cached_out1_, typeid(float));
        upload_output(outputs[0], cached_out0_, uploaded_out0_);
        upload_output(outputs[1], cached_out1_, uploaded_out1_);
    }

    // Attach an SSBO, copy the host bytes up, and mark device-resident.
    //
    // The upload is deferred when the payload fits vkCmdUpdateBuffer (<=64 KB)
    // and synchronous otherwise. A full-resolution visual grid produces
    // [S, 1024] fp16 = 1.5 MB (S=768) per round, so a synchronous upload here
    // would be a submit+wait every round. The cached payload is the same bytes
    // on a repeat grid and the buffer survives across rounds, so once a buffer
    // has been filled with a payload of this size+dtype it is left alone: the
    // host copy is re-filled (for host readers) and the tensor stays
    // device-resident. A new grid resizes the output and uploads again.
    template <typename T>
    void upload_one(const std::shared_ptr<core::Tensor<T>> &t,
                    const std::vector<uint8_t> &bytes, UploadState &st) {
        objs_.emplace_back(t->as_storage_buffer(m_dev_, m_cmd_));
        const uintptr_t rid = t->gpu_resource_id();
        if (t->has_gpu_buffer() && rid != 0 && rid == st.buf_id &&
            bytes.size() == st.bytes && &t->dtype() == st.dtype &&
            st.gen == payload_gen_) {
            // Same buffer, same payload generation: it already holds these
            // bytes.
            t->toGPU();
            return;
        }
        t->copyToGPUDeferred(m_cmd_);
        st.buf_id = rid;
        st.bytes = bytes.size();
        st.dtype = &t->dtype();
        st.gen = payload_gen_;
    }

    void upload_output(const std::shared_ptr<core::ITensor> &output,
                       const std::vector<uint8_t> &bytes, UploadState &st) {
        if (output->dtype() == typeid(float)) {
            upload_one(core::as_tensor<float>(output), bytes, st);
        } else {
            upload_one(core::as_tensor<uint16_t>(output), bytes, st);
        }
    }
};

} // namespace ops
} // namespace vkop
#endif // OPS_VISUAL_GRID_EMBED_HPP_
