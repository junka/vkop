// Copyright 2025 @junka
#ifndef OPS_SLICE_HPP_
#define OPS_SLICE_HPP_

#include "core/Tensor.hpp"
#include "ops/BufferBase.hpp"
#include "ops/Operator.hpp"
#include "ops/PimplFacade.hpp"
#include "ops/SliceCalc.hpp"
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
namespace vkop {
namespace ops {

namespace slice {
struct GpuSliceParam {
    // ivec4 inImgSize;
    // ivec4 outImgSize;
    ivec4 inShape;
    ivec4 outShape;
    ivec4 start; // Start indices for slicing
    ivec4 end;   // End indices for slicing
    ivec4 step;  // Step sizes for slicing
};

} // namespace slice

class SliceImage : public Operator {
  public:
    explicit SliceImage()
        : Operator(OpType::SLICE,
                   {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
                   sizeof(slice::GpuSliceParam)) {}

    template <typename T>
    static std::vector<std::vector<int>>
    CalculateOutputShape(const std::vector<int> &input_shape,
                         const std::vector<T> &starts,
                         const std::vector<T> &ends, const std::vector<T> &axes,
                         const std::vector<T> &steps) {
        return slice_calc::calculate_output_shape<T>(input_shape, starts, ends,
                                                     axes, steps);
    }

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {

        auto inshape = inputs[0]->getShape();
        auto rank = inputs[0]->num_dims();
        std::vector<std::vector<int>> out_size;

        dispatch_by_dtype(inputs[1]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto starts = core::as_tensor<T>(inputs[1]);
            auto ends = core::as_tensor<T>(inputs[2]);
            std::shared_ptr<core::Tensor<T>> axes;
            std::shared_ptr<core::Tensor<T>> steps;

            if (inputs.size() > 3) {
                axes = core::as_tensor<T>(inputs[3]);
            } else {
                axes = std::make_shared<core::Tensor<T>>(rank);
                std::vector<T> axes_data(rank);
                std::iota(axes_data.begin(), axes_data.end(), 0);
                axes->fillToCPU(axes_data);
            }
            if (inputs.size() > 4) {
                steps = core::as_tensor<T>(inputs[4]);
            } else {
                steps = std::make_shared<core::Tensor<T>>(rank);
                std::vector<T> step_data(rank);
                for (int i = 0; i < rank; i++) {
                    step_data[i] = 1;
                }
                steps->fillToCPU(step_data);
            }

            out_size =
                CalculateOutputShape(inshape, starts->data(), ends->data(),
                                     axes->data(), steps->data());

            // for (auto i = 0; i < static_cast<int>(out_size[0].size()); i++) {
            //     printf("outSize[%d] = %d\n", i, out_size[0][i]);
            // }
        });
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->num_elements() != total_elems(out_size[0])) {
                output->resize(out_size[0]);
            }
            auto output_image = output->as_output_image(m_dev_, m_cmd_);
            objs_.emplace_back(output_image);
        });
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto input = core::as_tensor<T>(inputs[0]);
            auto input_image = input->as_input_image(m_dev_, m_cmd_);
            objs_.emplace_back(input_image);
        });

        auto outshape = outputs[0]->getShape();
        auto out_gpu_shape = outputs[0]->getGPUShape();
        auto in_gpu_shape = inputs[0]->getGPUShape();
        // The image shader reads one fixed-width ivec4 per
        // shape/start/end/step, so a rank below 4 is expressed by left-padding
        // a 1-wide leading axis (a leading 1 contributes nothing to the linear
        // addressing) and pinning the spare lanes. This used to be filled only
        // for rank 3 and 4: every other rank submitted an uninitialised
        // GpuSliceParam holding whatever the stack had, which corrupted the
        // output non-deterministically. rank > 4 cannot be expressed in an
        // ivec4 at all, and rank 0 has no shape to slice.
        if (rank == 0 || rank > 4) {
            throw std::runtime_error(
                "Slice (image backend) supports rank 1..4, got rank " +
                std::to_string(rank));
        }
        slice::GpuSliceParam param{};
        const int pad = 4 - rank;
        for (int i = 0; i < pad; i++) {
            param.inShape[i] = 1;
            param.outShape[i] = 1;
            param.start[i] = 0;
            param.end[i] = 1;
            param.step[i] = 1;
        }
        for (int i = 0; i < rank; i++) {
            param.inShape[i + pad] = inshape[i];
            param.outShape[i + pad] = out_size[0][i];
            param.start[i + pad] = out_size[1][i];
            param.end[i + pad] = out_size[2][i];
            param.step[i + pad] = out_size[3][i];
        }
        submit(&param, UP_DIV(out_gpu_shape[0], 16),
               UP_DIV(out_gpu_shape[1], 16), out_gpu_shape[2]);
    }
};
// Slice buffer op (SSBO). Inputs: data, starts/ends, [axes], [steps].
// fp32 and fp16 are separate shader builds: fp16 packs two halfs per uint
// word, so one thread owns a whole output word. The previous fp16 route sliced
// on the host, which read back and rewrote every activation (128 readbacks per
// DiT decode step).
class SliceBuffer : public BufferFactory {
  public:
    explicit SliceBuffer(int fp16)
        : BufferFactory(OpType::SLICE,
                        {DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE},
                        sizeof(SlicePC), fp16),
          fp16_(fp16) {}

    // output + input.
    size_t bda_address_table_slots() const override { return 2; }

    // The 8 Slice instances in the decode graph read starts/ends/axes/steps
    // (int64 shape-meta). The fp32/fp16 paths read no data (it goes through the
    // GPU shader); the i64 path still walks the bytes on the host.
    // The slicing parameters and the data shape from the round the recording
    // was built with. Comparing against them answers "would a replay produce
    // this round's output size?" directly, with no learned state.
    //
    // (This used to be a LEARNING/CONFIRMING/STABLE machine with a periodic
    // verify. It compared the same vectors; the state added a way to get stuck
    // — it only advanced inside execute(), which a re-recorded segment may
    // skip — and a phase-boundary reset contract.)
    std::vector<int> last_inshape_;
    std::vector<int64_t> last_starts_, last_ends_, last_axes_, last_steps_;
    std::vector<std::vector<int>> last_out_size_;
    bool last_meta_valid_ = false;
    bool meta_dirty_ = true;
    // Whether this round's parameters differ from the last round's (set in
    // execute()). Drives both the replay answer and the host-work report.
    bool meta_changed_last_round_ = true;
    // Output size computed from read-only leaf slicing parameters, keyed on
    // the data input's shape (the only thing that can change). See the
    // structural fast path in execute().
    std::vector<std::vector<int>> leaf_out_size_;
    std::vector<int> leaf_inshape_;
    bool leaf_meta_valid_ = false;

    void invalidate_shape_cache() override {
        meta_dirty_ = true;
    }
    bool has_host_side_effects() const override { return true; }

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        // Host work here: the int64 data slice walks the bytes on the host
        // (below), and a meta readback stalls when the parameters changed. An
        // unchanged fp32/fp16 slice is a pure GPU dispatch. Reported up front
        // so every path states its answer.
        set_did_host_work_last_round(
            inputs[0]->dtype() == typeid(int64_t) ||
            (meta_dirty_ || meta_changed_last_round_));
        auto inshape = inputs[0]->getShape();
        int rank = static_cast<int>(inshape.size());

        // SlicePC carries 6 dims (the shader's IArr6) and the shader walks all
        // `rank` of them, so a rank above 6 reads past the array into the
        // neighbouring push-constant fields and aliases them as shape values.
        // Nothing emits such a Slice; refuse rather than silently slice the
        // wrong elements.
        if (rank > 6) {
            throw std::runtime_error(
                "Slice (buffer backend) supports at most rank 6, got rank " +
                std::to_string(rank));
        }

        // Fail closed on a <= 1-byte payload: this mover has no byte build (see
        // core::require_word_movable_elem), so an fp8/int8/bool slice would
        // copy 4-per-word and mis-slice silently. int64 is fine — it takes the
        // host slice below.
        core::require_word_movable_elem(inputs[0]->elem_kind(), "Slice");

        // The shader build is fixed at construction, so the live dtype has to
        // match it: packed half2 read as float bits (or the reverse) is silent
        // garbage. int64 data always takes the host slice below, so it must
        // come with the fp32-built variant.
        if ((inputs[0]->dtype() == typeid(uint16_t)) != (fp16_ != 0)) {
            throw std::runtime_error(
                "Slice: input dtype disagrees with the built fp16 variant");
        }

        // Reuse path: when the meta inputs (inshape + starts/ends/axes/steps)
        // match last round's, the cached out_size still holds. The data input
        // is still read below for the i64 CPU-slice path; the fp32/fp16 GPU
        // paths read no data, so for them this skips every readback.
        std::vector<std::vector<int>> out_size;
        bool meta_reused = false;
        // Structural fast path: every slicing parameter (starts/ends/axes/
        // steps) is a read-only leaf, so the ONLY thing that can change the
        // output size is the data input's shape. Cache against that shape
        // instead of learning whether the parameters repeat.
        //
        // Different from the machine below in the way that matters: a leaf
        // cannot change, so this cannot be wrong; and it is evaluated on the
        // shape we already have, so it cannot get stuck when a replayed
        // segment skips execute().
        const bool meta_is_leaf =
            inputs.size() > 2 && inputs[1] && inputs[1]->is_read_only_leaf() &&
            inputs[2] && inputs[2]->is_read_only_leaf() &&
            (inputs.size() <= 3 || !inputs[3] ||
             inputs[3]->is_read_only_leaf()) &&
            (inputs.size() <= 4 || !inputs[4] ||
             inputs[4]->is_read_only_leaf());
        if (meta_is_leaf && leaf_meta_valid_ && inshape == leaf_inshape_) {
            out_size = leaf_out_size_;
            meta_reused = true;
        } else {
            // Read the slicing parameters.
            auto starts_t = core::as_tensor<int64_t>(inputs[1]);
            starts_t->copyToCPU(m_cmdpool_);
            auto ends_t = core::as_tensor<int64_t>(inputs[2]);
            ends_t->copyToCPU(m_cmdpool_);
            std::vector<int64_t> axes_vec;
            if (inputs.size() > 3) {
                auto axes_t = core::as_tensor<int64_t>(inputs[3]);
                axes_t->copyToCPU(m_cmdpool_);
                axes_vec = axes_t->data();
            }
            std::vector<int64_t> steps_vec;
            if (inputs.size() > 4) {
                auto steps_t = core::as_tensor<int64_t>(inputs[4]);
                steps_t->copyToCPU(m_cmdpool_);
                steps_vec = steps_t->data();
            }
            out_size = slice_calc::calculate_output_shape<int64_t>(
                inshape, starts_t->data(), ends_t->data(), axes_vec, steps_vec);
            if (meta_is_leaf) {
                // The parameters are constants; remember the answer against the
                // data shape that produced it.
                leaf_out_size_ = out_size;
                leaf_inshape_ = inshape;
                leaf_meta_valid_ = true;
            }

            // Compare with the round the recording was built from. Equal
            // means a replay reproduces this output size; different means the
            // segment must re-record. No state to advance, nothing to promote.
            std::vector<int64_t> s = starts_t->data();
            std::vector<int64_t> e = ends_t->data();
            meta_changed_last_round_ =
                meta_dirty_ || !last_meta_valid_ || inshape != last_inshape_ ||
                s != last_starts_ || e != last_ends_ ||
                axes_vec != last_axes_ || steps_vec != last_steps_;
            meta_dirty_ = false;
            last_meta_valid_ = true;
            last_inshape_ = inshape;
            last_starts_ = s;
            last_ends_ = e;
            last_axes_ = axes_vec;
            last_steps_ = steps_vec;
            last_out_size_ = out_size;
        }
        (void)meta_reused;

        // int64 data: CPU slice (part of the shape meta-chain). Walk the
        // output linearly; each output coordinate maps to an input coordinate
        // via in_coord[d] = full_starts[d] + out_coord[d] * full_steps[d].
        if (inputs[0]->dtype() == typeid(int64_t)) {
            auto out_shape = out_size[0];
            auto &full_starts = out_size[1];
            auto &full_steps = out_size[3];
            int total = total_elems(out_shape);
            std::vector<int64_t> out(static_cast<size_t>(total));
            auto src = core::as_tensor<int64_t>(inputs[0]);

            std::vector<int> in_stride(rank, 1);
            for (int d = rank - 2; d >= 0; --d) {
                in_stride[d] = in_stride[d + 1] * inshape[d + 1];
            }
            std::vector<int> out_stride(rank, 1);
            for (int d = rank - 2; d >= 0; --d) {
                out_stride[d] = out_stride[d + 1] * out_shape[d + 1];
            }
            std::vector<int> in_coord(rank, 0);
            std::vector<int> out_coord(rank, 0);
            for (int o = 0; o < total; ++o) {
                int r = o;
                for (int d = 0; d < rank; ++d) {
                    out_coord[d] = (r / out_stride[d]) % out_shape[d];
                }
                int in_lin = 0;
                for (int d = 0; d < rank; ++d) {
                    in_coord[d] = full_starts[d] + out_coord[d] * full_steps[d];
                    in_lin += in_coord[d] * in_stride[d];
                }
                out[static_cast<size_t>(o)] = (*src)[in_lin];
            }

            auto output = core::as_tensor<int64_t>(outputs[0]);
            // Always resize to the computed out_shape so output->size() matches
            // out.size()*sizeof(int64_t); the runtime may have pre-created the
            // output with the model's symbolic dims (e.g. [1]), which would
            // otherwise mismatch an empty slice result (total==0) and cause
            // fillToCPU to overread `out`.
            output->resize(out_shape);
            output->fillToCPU(out);
            objs_.emplace_back(output->as_storage_buffer(m_dev_, m_cmd_));
            output->copyToGPUDeferred(m_cmd_);
            if (host_shape_enabled())
                output->set_host_authoritative();
            return;
        }

        // fp16 data falls through to the GPU shader below
        // (buffer_slice_fp16): it extracts and stores raw packed half bits,
        // so the rotary cos/sin slice that used to be host-sliced now stays on
        // the GPU.

        // Zero-copy contiguous fast path: when the slice selects a contiguous
        // run of the input (all steps 1, no gaps) and the byte offset satisfies
        // the device alignment + fp16 word parity, the output can bind the
        // input's VkBuffer at that offset instead of dispatching the gather
        // shader. The descriptor offset is transparent to downstream shaders,
        // so this removes both the dispatch and the read/write of the bytes.
        {
            size_t esz = (inputs[0]->dtype() == typeid(uint16_t))
                             ? sizeof(uint16_t)
                             : sizeof(float);
            VkDeviceSize bo = 0, bl = 0;
            if (contiguous_slice_range(inshape, out_size[0], out_size[1],
                                       out_size[3], esz, bo, bl) &&
                offset_view_aligned(
                    bo, m_dev_->minStorageBufferOffsetAlignment())) {
                bool aliased = false;
                dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
                    using T = decltype(dummy);
                    auto src = core::as_tensor<T>(inputs[0]);
                    if (!src->has_gpu_buffer()) {
                        return; // host-only input: no buffer to alias
                    }
                    auto output = core::as_tensor<T>(outputs[0]);
                    if (output->num_elements() != total_elems(out_size[0])) {
                        output->resize(out_size[0]);
                    }
                    auto src_buff = std::dynamic_pointer_cast<VulkanBuffer>(
                        src->as_storage_buffer(m_dev_, m_cmd_));
                    if (!src_buff) {
                        return;
                    }
                    objs_.emplace_back(output->alias_storage_buffer_range(
                        src_buff, bo, bl, m_cmd_));
                    aliased = true;
                });
                if (aliased) {
                    return;
                }
            }
        }

        dispatch_by_dtype(outputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->num_elements() != total_elems(out_size[0])) {
                output->resize(out_size[0]);
            }
            bind_ssbo<T>(outputs[0], /*is_output=*/true);
        });
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto dummy) {
            using T = decltype(dummy);
            bind_ssbo<T>(inputs[0], /*is_output=*/false);
        });

        SlicePC pc{};
        pc.rank = rank;
        // SlicePC uses int[6] (not the int[8]/IArr8 convention of the other
        // buffer ops) so the push constant fits in 128 bytes — the shader's
        // slice.comp matches with int[6] fields + 6-D nd<->linear helpers.
        for (int i = 0; i < 6; ++i) {
            pc.inDims[i] = (i < rank) ? inshape[i] : 1;
            pc.outDims[i] = (i < rank) ? out_size[0][i] : 1;
            pc.starts[i] = (i < rank) ? out_size[1][i] : 0;
            pc.steps[i] = (i < rank) ? out_size[3][i] : 1;
            pc.fc[i] = 0;
        }
        int total = total_elems(out_size[0]);
        // fp16 packs two halfs per uint word, so the shader dispatches one
        // thread per output word.
        int nwords = fp16_ ? (total + 1) / 2 : total;

        // Row-run fast path. The general gather shader decodes the output
        // coordinate per element -- 6 divmods forward and 6 multiplies back,
        // and for a 16-bit word it does that twice (once per packed half) --
        // and that ALU, not bandwidth, is what it costs: the 96-wide and
        // 32-wide families at 1080p both run at exactly 10.1 ns per output
        // word although their traffic differs 3x. When every leading axis is
        // selected in full (start 0, step 1, out == in) the output is a
        // sequence of equal contiguous runs, so ONE divide maps a thread to its
        // run and the rest is a linear copy. Measured -29% on the Slice family
        // at 1080p (3561 -> 2526 ms), output bit-identical.
        // The host proves it here; the layout of the *input* is what makes a
        // run contiguous, and words (not elements) keep fp16's two-per-uint
        // packing aligned.
        {
            const int elem_per_word = fp16_ ? 2 : 1;
            int run_elems = 1;
            bool full_outer = true;
            for (int i = rank - 1; i >= 0; --i) {
                if (i == rank - 1) {
                    run_elems = out_size[0][i];
                    continue;
                }
                if (out_size[1][i] != 0 || out_size[3][i] != 1 ||
                    out_size[0][i] != inshape[i]) {
                    full_outer = false;
                    break;
                }
            }
            // The innermost output run must be contiguous in the input too.
            const int last = rank - 1;
            const bool inner_ok =
                last >= 0 && out_size[3][last] == 1 &&
                out_size[1][last] >= 0 &&
                out_size[1][last] + out_size[0][last] <= inshape[last];
            if (full_outer && inner_ok && run_elems > 0) {
                // base of run 0 = sum of starts * stride over the outer axes
                int64_t in_base = 0;
                int64_t st = 1;
                for (int i = rank - 1; i >= 0; --i) {
                    in_base += static_cast<int64_t>(out_size[1][i]) * st;
                    st *= inshape[i];
                }
                // stride between runs = the innermost input axis length
                const int64_t run_stride = inshape[last];
                const int64_t n_runs =
                    total > 0 ? total / run_elems : 0;
                // Words: the run must start and end on word boundaries for a
                // whole-word copy. fp16 needs an even element base and an even
                // run; fp32 is always word aligned.
                const bool word_aligned =
                    elem_per_word == 1 ||
                    ((in_base % 2) == 0 && (run_elems % 2) == 0 &&
                     (run_stride % 2) == 0);
                // The PC fields are 32-bit, and the shader's own index math is
                // 32-bit: keep every address and the thread count inside int32.
                const int64_t kIntMax = 0x7fffffff;
                const int64_t last_word = in_base / elem_per_word +
                                          (n_runs - 1) * (run_stride / elem_per_word);
                if (word_aligned && n_runs > 0 && last_word < kIntMax) {
                    const int run_words = run_elems / elem_per_word;
                    // One word per thread: the copy is latency-bound (see the
                    // shader), so keep the widest grid -- a 4-words-per-thread
                    // version measured 7.5x SLOWER on the 1080p SwiGLU slice.
                    if (n_runs * run_words < kIntMax) {
                        pc.fc[0] = run_words;
                        pc.fc[1] = static_cast<int>(in_base / elem_per_word);
                        pc.fc[2] = static_cast<int>(run_stride / elem_per_word);
                        pc.fc[3] = static_cast<int>(n_runs) * run_words;
                        submit(&pc, UP_DIV(pc.fc[3], 256), 1, 1);
                        return;
                    }
                }
            }
        }

        submit(&pc, UP_DIV(nwords, 256), 1, 1);
    }

    int fp16_ = 0;
};

// PIMPL façade: buffer SSBO impl when backend_buffer is set, else image.
class Slice : public PimplFacade {
  public:
    Slice(int fp16, bool backend_buffer) : PimplFacade(OpType::SLICE) {
        impl_ =
            backend_buffer
                ? std::unique_ptr<Operator>(std::make_unique<SliceBuffer>(fp16))
                : std::make_unique<SliceImage>();
    }

    // ONNX slice output-shape helper (used by tests), delegating to the
    // shared slice_calc free function.
    template <typename T>
    static std::vector<std::vector<int>>
    CalculateOutputShape(const std::vector<int> &input_shape,
                         const std::vector<T> &starts,
                         const std::vector<T> &ends, const std::vector<T> &axes,
                         const std::vector<T> &steps) {
        return slice_calc::calculate_output_shape<T>(input_shape, starts, ends,
                                                     axes, steps);
    }
};

} // namespace ops
} // namespace vkop
#endif // OPS_SLICE_HPP_
