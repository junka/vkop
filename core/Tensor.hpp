// Copyright 2025 @junka
#ifndef CORE_TENSOR_HPP_
#define CORE_TENSOR_HPP_

#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanBufferView.hpp"
#include "vulkan/VulkanCommandBuffer.hpp"
#include "vulkan/VulkanCommandPool.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanImage.hpp"
#include "vulkan/VulkanResource.hpp"

#include "core/DType.hpp"
#include "core/ActivationBufferPool.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#elif (defined(__x86_64__) || defined(__amd64)) && !defined(__ANDROID__)
#include <immintrin.h>
#endif

#define UP_DIV(x, y) (((x) + (y) - 1) / (y))

using ivec4 = int[4];
using ivec2 = int[2];

namespace vkop {
namespace core {

// Fills dst[0,len) with the bytes of an upload that live at [upload_offset,
// upload_offset+len), streaming them straight from the model file. The loader
// uses this instead of a host pointer because touching a multi-GB initializer
// blob through its mmap costs ~1.4 GB/s in page faults, while large preads
// run ~13 GB/s on the same volume — and the bytes land in the Vulkan staging
// buffer with no host->host copy at all. Must throw on a short read.
using StagingFillFn =
    std::function<void(void *dst, size_t len, size_t upload_offset)>;

template <typename T> class Tensor;

// Rendering for the VKOP_SHAPE_DEBUG diagnostics and the throws that name a
// shape (a bare "[1,64,56,56]" beats four unlabeled integers).
inline std::string shape_to_string(const int *dims, uint8_t n) {
    std::string s = "[";
    for (uint8_t i = 0; i < n; ++i) {
        if (i) {
            s += ",";
        }
        s += std::to_string(dims[i]);
    }
    return s + "]";
}

template <typename U> std::string shape_to_string(const std::vector<U> &shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) {
            s += ",";
        }
        s += std::to_string(static_cast<int>(shape[i]));
    }
    return s + "]";
}

// Tensor objects are touched by every op on every round (shape, size, flags,
// the GPU resource), so the hot fields are packed into one 128-byte Apple
// Silicon cache line and the object is aligned to it. Rarely used state lives
// behind cold_ (see ColdState). static_asserts after Tensor<T> keep it there.
class alignas(128) ITensor {
  public:
    // dims_ slots. Buffer kernels take at most 8 (push-constant dims[8]) and
    // every rank-generic op enforces that; host-side shape tensors may use
    // more. Setters throw past this instead of writing out of bounds.
    static constexpr int kMaxDims = 16;

    // The flags are one-bit fields (C++17 has no default member initializers
    // for bit-fields), so they are cleared here.
    ITensor()
        : read_only_leaf_(false), transpose_(false), pack_(false),
          converted_(false), prealloc_keep_(false),
          activation_storage_retired_(false), host_authoritative_(false),
          host_copy_valid_(false), host_readable_(false), host_mirror_(false) {}
    virtual ~ITensor() = default;

    virtual const std::type_info &dtype() const = 0;

    // What the elements MEAN, as opposed to dtype(), the C++ type holding them.
    // See core/DType.hpp for why the two are separate. Tensor<T> answers with
    // the format its storage type stands for, unless the model file recorded
    // something else and set_elem_kind() pinned it.
    virtual ElemKind elem_kind() const = 0;

    // Pin the element semantics, overriding the storage-type default. Called by
    // the loader with the dtype string read from the model file.
    void set_elem_kind(ElemKind kind) { declared_kind_ = kind; }

    uint8_t num_dims() const { return n_dims_; }

    // Payload size in BYTES. Deliberately 64-bit: a long-context LLM's logits
    // plane is q*vocab*2 bytes, which passes 2 GiB at q≈7k and overflowed the
    // previous `int` into a negative size — VulkanBuffer then rejected the
    // "huge" buffer, and the fold/readback saw a garbage length. Both the
    // storage and the accessor are wide; callers that need an int must cast
    // (and are the ones that must reason about the limit).
    size_t size() const { return size_; }
    bool is_on_GPU() const { return converted_; }
    // The attached GPU resource if there is one, by pointer identity, for
    // callers outside Tensor<T> that must ask "is this the buffer I think it
    // is?" — weight-residency profiling compares a MatMul's bound weight
    // buffer against its initializers' buffers. Null when the tensor has no
    // GPU buffer (see gpu_resource_id below for the uintptr form).
    virtual const VulkanResource *gpu_resource() const = 0;
    // The owning handle to that same resource. Weight-residency profiling needs
    // to hand the buffer to a hook that outlives the call (the hook folds it
    // into a per-round counter), so it wants a shared_ptr, not a bare pointer.
    virtual std::shared_ptr<VulkanResource> gpu_buffer() = 0;
    void toGPU() { converted_ = true; }
    void toCPU() { converted_ = false; }
    void ref_inc() { ref_cnt_++; }
    void ref_dec() { ref_cnt_--; }
    int ref_cnt() const { return ref_cnt_; }
    void set_ref_cnt(uint16_t cnt) { ref_cnt_ = cnt; }
    void set_ref_cnt_forever() {
        ref_cnt_ = std::numeric_limits<uint16_t>::max();
    }
    // True for a tensor the LOADER created and no graph node writes: an
    // initializer or a graph input. Ops use it in place of the
    // LEARNING/CONFIRMING/STABLE machinery — such a tensor's bytes cannot
    // change for the model's lifetime, so reading it once is a structural
    // fact rather than an observation, and it cannot get stuck when a
    // replayed segment skips execute().
    //
    // A separate flag, not `ref_cnt() == forever`: the ref count is a
    // retention optimisation, and tying a correctness decision to it means a
    // future change to retention silently changes what ops may skip. The
    // loader sets both (see Runtime::LoadModel), and read-only-ness also has
    // to survive a view: a byte-preserving alias of a leaf is still a leaf.
    bool is_read_only_leaf() const { return read_only_leaf_; }

    // A tensor the host reads back every round (the LLM driver's TopK ids):
    // on a unified-memory device its buffer is allocated HOST_VISIBLE |
    // HOST_COHERENT, so copyToCPUCompleted() reads it through the mapping
    // instead of a staging copy + submit + wait. Takes effect the next time
    // the buffer is (re)allocated, i.e. the next Run() that writes it.
    void set_host_readable() { host_readable_ = true; }
    bool host_readable() const { return host_readable_; }
    // Runtime::LoadModel sets this on a node output that exactly ONE node
    // writes (the shape pool did not hand the object to a second producer).
    // copyToGPUDeferred may then write such a tensor's host bytes straight
    // through a mapped buffer at record time instead of recording a
    // vkCmdUpdateBuffer: no earlier command of the round can still be reading
    // the old bytes (Run() drains the previous round before returning, and
    // within a round every reader of this object comes after its one
    // writer). With a second writer the record-time write would land before
    // the first value's GPU readers ran. On MoltenVK each vkCmdUpdateBuffer
    // switches the compute encoder to a blit encoder and back: ~48 of them
    // cost Qwen3-VL-2B decode 0.6 ms per token.
    void set_host_mirror() { host_mirror_ = true; }
    void set_read_only_leaf() { read_only_leaf_ = true; }

    // UMA in-place weight upload. While an InitializerUploadScope is alive on
    // this thread (Runtime::LoadModel's initializer section), a read-only
    // leaf's buffer is allocated DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT on a
    // unified-memory device and copyToGPU writes it through the mapping:
    // no staging buffer, no GPU copy, and no second resident copy of the
    // weight while it loads. Scoped rather than keyed on read_only_leaf
    // alone because graph inputs are leaves too, and some of them (KV cache)
    // are written in place by the GPU every round. Opt-in (VKOP_UMA_IN_PLACE=1):
    // writing through the mapping costs Qwen-Image ~1.5-2.4 s of extra load
    // on an M5 Max (14 GB of DiT weights), so the staged path is the default.
    class InitializerUploadScope {
      public:
        InitializerUploadScope() : prev_(flag()) { flag() = true; }
        ~InitializerUploadScope() { flag() = prev_; }
        InitializerUploadScope(const InitializerUploadScope &) = delete;
        InitializerUploadScope &
        operator=(const InitializerUploadScope &) = delete;

      private:
        bool prev_;
    };
    static bool in_initializer_upload_scope() { return flag(); }

  private:
    static bool &flag() {
        static thread_local bool on = false;
        return on;
    }

  public:
    void set_transpose() { transpose_ = true; }
    bool get_transpose() const { return transpose_; }
    void set_pack() { pack_ = true; }
    bool get_pack() const { return pack_; }
    // Mark this tensor's GPU buffer as pre-allocated to a max size; subsequent
    // make_vkbuff calls reuse the buffer as long as it is large enough (>=)
    // rather than requiring an exact size match. See prealloc_keep_ doc.
    void set_prealloc_keep() { prealloc_keep_ = true; }
    bool get_prealloc_keep() const { return prealloc_keep_; }
    // Mark this tensor's host data_ as authoritative for its whole lifetime:
    // the CPU bytes are the source of truth and are never overwritten by a GPU
    // write. Set for read-only initializers whose bytes were loaded into data_
    // at model-load (int64/int32 Constants) and merely mirrored to the GPU for
    // shader consumers. copyToCPU can then skip the GPU->CPU round trip (and
    // the graph segment boundary it forces) since data_ is already correct.
    void set_host_authoritative() { host_authoritative_ = true; }
    bool get_host_authoritative() const { return host_authoritative_; }
    // Mark this tensor's host data_ as valid for its whole lifetime WITHOUT
    // claiming membership in the host-computed shape chain. Set for a graph
    // input the driver filled from the host (fillToCPU + copyToGPU before
    // Run): the CPU bytes are exactly the bytes the driver wrote and no node
    // in the graph writes the tensor (a graph input is a leaf), so copyToCPU
    // can return them instead of paying a GPU->CPU round trip plus the graph
    // segment boundary it forces. A byte-preserving VIEW of such a tensor
    // (Reshape's alias path) mirrors the bytes and propagates this flag.
    //
    // Deliberately NOT get_host_authoritative(): that flag is also a path
    // SELECTOR — Reshape / SqueezeUnsqueeze / Concat / Gather / Transpose /
    // Slice / Where / Equal each branch to a CPU implementation when their
    // input is authoritative. Flipping a driver-supplied input onto those
    // paths changes the graph's shape arithmetic, not just its readbacks:
    // measured 2026-10-22, marking the vision graph's int64 grid_thw left the
    // tower's attention K at seq=-1 ("Attention: kv_len must be > 0"), because
    // the grid-derived seq chain then resolved on the host instead of through
    // the converter's intended path. Only copyToCPU consults this flag.
    void set_host_copy_valid() { host_copy_valid_ = true; }
    bool get_host_copy_valid() const { return host_copy_valid_; }
    // Per-row element count padded onto the GPU buffer's row stride beyond the
    // logical cols. When >0, the GPU wrote the buffer with a packed row stride
    // of (logical_cols + gpu_row_pad_) and copyBufferToCPU must compact it back
    // to the contiguous logical layout. Used by Topk's fp16 path, where k is
    // rounded up to even so packHalf2x16 writes have an even out_base.
    void set_gpu_row_pad(int pad) { gpu_row_pad_ = pad; }
    int get_gpu_row_pad() const { return gpu_row_pad_; }

    // ---- view alias at the WRITE site (used by Runtime::Run) ----
    // The shape pool recycles tensor OBJECTS by shape while a pure-view op
    // (Reshape/Squeeze/Unsqueeze) makes its output a second object aliasing the
    // producer's VkBuffer. The pool cannot see that sharing (the alias is made
    // at execute time), so just before a node writes its outputs the Runtime
    // asks: is this buffer aliased out (gpu_buffer_view_shared), and was it
    // last written by this very node (gpu_buffer_view_writer)? A different
    // writer means the object was recycled from an unrelated node, and writing
    // would clobber bytes the view still reads — so drop_gpu_buffer() hands the
    // buffer back and the node's own as_storage_buffer() allocates a private
    // one. Reads never go through this: a tensor that merely binds a buffer to
    // read must keep it.
    virtual bool gpu_buffer_view_shared() const { return false; }
    virtual int gpu_buffer_view_writer() const { return -1; }
    virtual void set_gpu_buffer_view_writer(int /* node_idx */) {}
    virtual void drop_gpu_buffer() {}
    void retire_activation_buffer() {
        drop_gpu_buffer();
        activation_storage_retired_ = true;
    }

    // ---- GPU-driven shape-meta side-channel accessors (Phase 2-4) ----
    // True when this tensor carries an authoritative GPU-resident shape SSBO
    // that downstream GPU-driven consumers can read instead of getShape().
    bool has_shape_ssbo() const { return cold_ && cold_->shape_ssbo; }
    std::shared_ptr<VulkanBuffer> get_shape_ssbo() const {
        return cold_ ? cold_->shape_ssbo : nullptr;
    }
    int get_shape_ssbo_rank() const { return cold_ ? cold_->shape_ssbo_rank : 0; }
    // Populate the side-channel. `buf` is an int64 SSBO holding `rank` dims.
    // Callers alias the tensor's OWN producing SSBO where the tensor's data IS
    // shape values (Shape/Gather/Concat/Reshape/Expand int64 outputs).
    void set_shape_ssbo(std::shared_ptr<VulkanBuffer> buf, int rank) {
        if (!buf && !cold_)
            return;
        cold().shape_ssbo = std::move(buf);
        cold_->shape_ssbo_rank = rank;
    }
    void clear_shape_ssbo() {
        if (!cold_)
            return;
        cold_->shape_ssbo.reset();
        cold_->shape_ssbo_rank = 0;
    }
    // Zero-allocation view of the logical dims, for hot paths that only read
    // them (getShape() builds a std::vector every call). Valid until the
    // tensor is resized.
    struct DimsView {
        const int *p;
        size_t n;
        size_t size() const { return n; }
        bool empty() const { return n == 0; }
        int operator[](size_t i) const { return p[i]; }
        int front() const { return p[0]; }
        int back() const { return p[n - 1]; }
        const int *begin() const { return p; }
        const int *end() const { return p + n; }
    };
    DimsView dims() const { return {dims_, n_dims_}; }

    std::vector<int> getShape() {
        std::vector<int> shape;
        shape.reserve(n_dims_);
        for (uint8_t i = 0; i < n_dims_; ++i) {
            shape.push_back(dims_[i]);
        }
        return shape;
    }
    // --- shape-view / buffer-alias accounting ------------------------------
    // A view op is zero-copy only while its guard holds. When the guard fails
    // the call currently does NOTHING and does not say so, which is how a
    // tensor ends up used with the wrong rank (a Conv2dImage input reached
    // execute() with rank 0). These counters make that observable without
    // changing any behavior: VKOP_SHAPE_DEBUG=1 logs each accepted/rejected
    // view, and a driver prints the totals at the end.
    struct ShapeViewStats {
        uint64_t views_applied = 0;
        uint64_t views_rejected = 0;
        uint64_t buffer_aliases = 0;
    };

    static ShapeViewStats &shape_view_stats() {
        static ShapeViewStats stats;
        return stats;
    }

    static bool shape_debug_enabled() {
        static const bool on = std::getenv("VKOP_SHAPE_DEBUG") != nullptr;
        return on;
    }

    // --- readback accounting ------------------------------------------------
    // copyToCPU has three exits and only one of them is a real GPU->CPU copy;
    // the pre_readback_hook (rbprof) only sees that one, so the cached exits
    // are invisible to it. VKOP_RB_AUDIT=1 makes the split observable: the
    // two early-return buckets are readback SITES that stay free only while
    // the host copy happens to be current (host_authoritative_ initializers /
    // host_copy_valid_ driver-filled inputs) — the cache-masked population
    // Phase 4 wants to retire structurally.
    struct ReadbackAudit {
        uint64_t early_authoritative = 0; // host_authoritative_ short-circuit
        uint64_t early_copy_valid = 0;    // host_copy_valid_ short-circuit
        uint64_t no_vkobj = 0;            // never uploaded; nothing to copy
        uint64_t real_copies = 0;         // reached the sync copy (rbprof sees)
    };

    static ReadbackAudit &readback_audit() {
        static ReadbackAudit audit;
        static const bool report = [] {
            if (std::getenv("VKOP_RB_AUDIT") == nullptr)
                return false;
            static bool registered = false;
            if (!registered) {
                registered = true;
                std::atexit([] {
                    const auto &a = readback_audit();
                    std::printf(
                        "[rbaudit] early_authoritative=%llu "
                        "early_copy_valid=%llu no_vkobj=%llu real_copies=%llu\n",
                        (unsigned long long)a.early_authoritative,
                        (unsigned long long)a.early_copy_valid,
                        (unsigned long long)a.no_vkobj,
                        (unsigned long long)a.real_copies);
                });
            }
            return true;
        }();
        (void)report;
        return audit;
    }

    // Pure-logical reshape: reset dims_/n_dims_ to `shape` WITHOUT touching the
    // underlying storage (vkobj_ GPU buffer or CPU data_). Safe only when
    // product(shape) == num_elements() — i.e. the new view has the same element
    // count as the existing flat buffer, so every flat linear index still maps
    // to the same physical element. This restores the *logical* shape that an
    // optimizer fold (e.g. fold_aliasable_squeeze_unsqueeze) recorded in the
    // vkopbin but that the producing op overwrote with its physical shape at
    // runtime. Example: Unsqueeze at axis 2 of [1,8,1,128] is folded to a
    // 5-D view [1,8,1,1,128] on the downstream consumer; the producing Concat
    // leaves the tensor as 4-D, and the consumer (Expand) needs the 5-D view to
    // right-align its broadcast correctly. The caller MUST verify element-count
    // equivalence before calling.
    template <typename U> void reshape_view(const std::vector<U> &shape) {
        int64_t ne_new = 1;
        for (U d : shape) {
            ne_new *= static_cast<int64_t>(d);
        }
        int64_t ne_old = 1;
        for (uint8_t i = 0; i < n_dims_; ++i) {
            ne_old *= dims_[i];
        }
        // Guard: only reshape if the element count is unchanged. A mismatch
        // would silently desync the logical view from the physical buffer.
        if (ne_new != ne_old) {
            shape_view_stats().views_rejected++;
            if (shape_debug_enabled()) {
                std::fprintf(stderr,
                             "[shapeview] REJECTED view %s -> %s (elements %lld "
                             "!= %lld); tensor keeps rank %u and the caller "
                             "silently sees the old shape\n",
                             shape_to_string(dims_, n_dims_).c_str(),
                             shape_to_string(shape).c_str(),
                             static_cast<long long>(ne_new),
                             static_cast<long long>(ne_old),
                             static_cast<unsigned>(n_dims_));
            }
            return;
        }
        shape_view_stats().views_applied++;
        if (shape_debug_enabled()) {
            std::fprintf(stderr,
                         "[shapeview] applied view %s -> %s (%lld elements)\n",
                         shape_to_string(dims_, n_dims_).c_str(),
                         shape_to_string(shape).c_str(),
                         static_cast<long long>(ne_new));
        }
        // No-op view (the common case: the same recorded shape is re-applied
        // every round): skip the rank check and the dims_ copy.
        if (shape.size() == n_dims_) {
            bool same = true;
            for (size_t i = 0; i < shape.size(); ++i) {
                if (dims_[i] != static_cast<int>(shape[i])) {
                    same = false;
                    break;
                }
            }
            if (same) return;
        }
        check_rank(shape.size());
        memset(dims_, 0, sizeof(dims_));
        n_dims_ = static_cast<uint8_t>(shape.size());
        for (size_t i = 0; i < shape.size(); ++i) {
            dims_[i] = static_cast<int>(shape[i]);
        }
        // size_ unchanged (bytes = ne * sizeof(T), and ne is the same).
    }
    std::vector<int> getGPUShape() {
        uint8_t ndim = num_dims();
        // The image layout is defined by the TRAILING dims (right-aligned, the
        // same convention computeBroadcastShape and get_width() use):
        // [..., C, H, W]. Before this, dims_[ndim-3] and dims_[ndim-2] were
        // read unconditionally, so any tensor of rank 1 or 2 indexed OFF THE
        // FRONT of dims_ — and the `assert(ndim >= 3)` that documented the
        // assumption is compiled out under NDEBUG, which is exactly how a conv
        // bias ([64]) in image mode reached VulkanImage with
        // width=0xFFFEC4B0 height=0x7FFF (adjacent memory) and the user saw
        // "too large Vulkan image size.". Ranks below 3 now mean what ONNX
        // means by them: [N] is a row of width N, [H,W] a plane.
        auto width = (ndim >= 1) ? dims_[ndim - 1] : 1;
        auto height = (ndim >= 2) ? dims_[ndim - 2] : 1;
        int pre = ((ndim == 4) ? dims_[0] : 1);
        int sec = ((ndim >= 3) ? dims_[ndim - 3] : 1);
        auto batch = transpose_ ? sec : pre;
        auto chan = transpose_ ? pre : sec;
        int chan4 = UP_DIV(chan, 4);
        return std::vector<int>{width, height * batch, chan4};
    }
    int get_batch() const { return (n_dims_ == 4) ? dims_[0] : 1; }
    int get_channel() const {
        if (n_dims_ == 4) {
            return dims_[1];
        }
        if (n_dims_ == 3) {
            return dims_[0];
        }
        return 1;
    }
    int get_height() const {
        if (n_dims_ == 4) {
            return dims_[2];
        }
        if (n_dims_ == 3) {
            return dims_[1];
        }
        if (n_dims_ == 2) {
            return dims_[0];
        }
        // rank <= 1: there is no height axis. Matches getGPUShape(), which
        // puts every element of a rank-1 tensor along width.
        return 1;
    }
    int get_width() const {
        if (n_dims_ == 4) {
            return dims_[3];
        }
        if (n_dims_ == 3) {
            return dims_[2];
        }
        if (n_dims_ == 2) {
            return dims_[1];
        }
        // rank 1: the single dim IS the width; rank 0: a 1x1 plane.
        return (n_dims_ == 1) ? dims_[0] : 1;
    }

    void get_shape(ivec4 &shape) const {
        shape[0] = get_batch();
        shape[1] = get_channel();
        shape[2] = get_height();
        shape[3] = get_width();
    }

    static float fp16_to_fp32(uint16_t h) {
#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(__clang__)
        // The h0/s0 register aliases below are GCC-only; clang (e.g. Apple
        // clang on arm64) rejects them and falls back to the portable path.
        float f;
        __asm__ volatile("uxth   %w[h], %w[h]     \n\t"
                         "fmov   h0, %w[h]        \n\t"
                         "fcvt   s0, h0           \n\t"
                         "fmov   %s[f], s0        \n\t"
                         : [f] "=w"(f)
                         : [h] "r"(h)
                         : "h0", "s0");
        return f;
#elif (defined(__x86_64__) || defined(__amd64)) && !defined(__ANDROID__)
        return _cvtsh_ss(h);
#else
        uint32_t sign = (static_cast<uint32_t>(h) & 0x8000) << 16;
        uint32_t exponent = (h & 0x7C00) >> 10;
        uint32_t mantissa = h & 0x03FF;

        if (exponent == 0) {
            if (mantissa == 0) {
                // ±0
                uint32_t r = sign;
                float f;
                std::memcpy(&f, &r, sizeof(f));
                return f;
            }
            // Subnormal
            while ((mantissa & 0x0400) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            exponent++;
            mantissa &= 0x03FF;

        } else if (exponent == 31) {
            // Inf or NaN
            uint32_t r = sign | 0x7F800000 | (mantissa << 13);
            float f;
            std::memcpy(&f, &r, sizeof(f));
            return f;
        }

        uint32_t r = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        float f;
        std::memcpy(&f, &r, sizeof(f));
        return f;
#endif
    }
    static uint16_t fp32_to_fp16(float f) {
#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(__clang__)
        uint16_t r;
        __asm__ volatile(
            "fcvt h0, s0\n\t"  // FP32 (s0) -> FP16 (h0)
            "fmov %w0, h0\n\t" // h0 -> 32-bit reg, then truncate to 16-bit
            : "=r"(r)
            : "w"(f)
            :);
        return r;
#elif (defined(__x86_64__) || defined(__amd64)) && !defined(__ANDROID__)
        return _cvtss_sh(f, 0);
#else
        uint32_t x;
        std::memcpy(&x, &f, sizeof(f));

        uint16_t sign = (x >> 16) & 0x8000;
        int16_t exponent = ((x >> 23) & 0xFF) - 127 + 15; // adjust bias
        uint32_t mantissa = x & 0x007FFFFF;

        if (exponent <= 0) {
            // Zero or subnormal
            if (exponent < -10)
                return sign;
            mantissa = (mantissa | 0x00800000) >> (1 - exponent);
            return static_cast<uint16_t>(sign | (mantissa + 0x00001000) >> 13);
        }
        if (exponent >= 31) {
            // Infinity or NaN
            return sign | 0x7C00;
        }
        // Normal number. A bare `mantissa >> 13` truncates (round-toward-zero),
        // while IEEE fp32->fp16 defaults to round-to-nearest-even, so every
        // host-side conversion would sit up to 1 fp16 ulp (relative ~5e-4)
        // below the true value. The guard+sticky bias below gives RNE; when it
        // carries out of the mantissa (a value just under a power of two),
        // `rounded` becomes 0x400, which is the exponent's low bit, so the two
        // fields must be ADDED - OR'ing them drops the carry whenever the
        // exponent's low bit is already set and halves the result.
        const uint32_t lsb = (mantissa >> 13) & 1u;
        const uint32_t rounded = (mantissa + 0x0FFFu + lsb) >> 13;
        return static_cast<uint16_t>(sign | ((exponent << 10) + rounded));
#endif
    }

  protected:
    // ---- hot: read by ops every round ----------------------------------
    // Logical tensor dims. The image path only ever uses the first 4 slots
    // (image packing is NCHW/NCW/etc.); the SSBO buffer path uses up to 8
    // (push-constant dims[8] convention). Setters reject more than kMaxDims.
    int dims_[kMaxDims] = {};
    size_t size_ = 0;
    uint16_t ref_cnt_ = 0;
    uint8_t n_dims_ = 0;
    // ElemKind pinned by the model file's dtype string, or kInvalid to fall
    // back on the storage type's own meaning (see Tensor::elem_kind()).
    ElemKind declared_kind_ = ElemKind::kInvalid;
    int gpu_row_pad_ = 0;
    // Set by the loader for an initializer / graph input; see
    // is_read_only_leaf().
    bool read_only_leaf_ : 1;
    bool transpose_ : 1;
    bool pack_ : 1;
    bool converted_ : 1;
    // When true, make_vkbuff reuses an existing VkBuffer as long as it is
    // LARGE ENOUGH (>= aligned) rather than requiring an exact size match.
    // Used by the LLM KV-cache: past/present buffers are pre-allocated to
    // max_kv_len once, then each round the logical kv_len grows by 1 but the
    // physical buffer stays the same (shaders write only the logical region
    // bounded by push-constant dims + dispatch count, so over-allocation is
    // safe). Without this, make_vkbuff would drop and reallocate the buffer
    // every round because aligned changes as kv_len grows.
    bool prealloc_keep_ : 1;
    bool activation_storage_retired_ : 1;
    // data_ is the source of truth for this tensor's lifetime (read-only
    // initializer); copyToCPU skips the GPU->CPU round trip. See setter doc.
    bool host_authoritative_ : 1;
    // A driver-supplied graph input: data_ is the bytes the driver wrote and
    // no op overwrites them, so copyToCPU may return them — but the tensor is
    // not a host-chain member, so path selection must ignore this flag. See
    // setter doc.
    bool host_copy_valid_ : 1;
    // See set_host_readable().
    bool host_readable_ : 1;
    // See set_host_mirror().
    bool host_mirror_ : 1;

    // ---- cold: allocated on first use -----------------------------------
    struct ColdState {
        // GPU-driven shape-meta side-channel (Phase 2-4). Authoritative
        // producing-shape for GPU-driven downstream consumers: an int64 SSBO
        // carrying this tensor's REAL shape values (rank dims), populated by
        // the op that produced the tensor (Shape/Gather/Concat/Reshape/Expand
        // on their int64 shape-value outputs). When set, downstream GPU
        // shaders (Binary/MatMul) read broadcast/dispatch dims from here
        // instead of push_constant dims — eliminating the copyToCPU readback
        // those ops otherwise do to resolve output dims on the CPU.
        //
        // Migration invariant: a tensor carries BOTH dims_ (best-effort, may
        // be a placeholder whose product == element count) AND shape_ssbo
        // (authoritative). Downstream checks shape_ssbo first; if absent it
        // falls back to getShape() (compat with unconverted ops), so partial
        // migration is safe. Cleared by the recycle path (reset_for_reuse).
        std::shared_ptr<VulkanBuffer> shape_ssbo;
        int shape_ssbo_rank = 0;
        // Cached borrowed sub-range view (see alias_storage_buffer_range).
        // Kept so the same view object — hence the same descriptor binding
        // and objs_ pointer identity — is reused across rounds rather than
        // re-created.
        std::shared_ptr<VulkanBuffer> view_range;
        // The buffer write_mapped last confirmed as this tensor's own
        // allocation (weak: never keeps it alive, never matches a later
        // buffer that happens to reuse the address).
        std::weak_ptr<VulkanBuffer> mirror_buf;
        // Host-imported storage (see as_host_imported_buffer): the aligned
        // block the VkBuffer is imported from. posix_memalign'd, freed by the
        // deleter when the tensor dies — the VulkanBuffer shares the bytes
        // but never frees them. Lives in the base, so it is freed after the
        // derived class's vkobj_ (the importing VkBuffer) is released.
        std::unique_ptr<void, void (*)(void *)> host_import_ptr{nullptr,
                                                                ::free};
        size_t host_import_bytes = 0;
    };
    ColdState &cold() {
        if (!cold_)
            cold_ = std::make_unique<ColdState>();
        return *cold_;
    }
    std::unique_ptr<ColdState> cold_;

    // Throws for a rank past kMaxDims, before any dims_ write.
    static void check_rank(size_t rank) {
        if (rank > static_cast<size_t>(kMaxDims)) {
            throw std::runtime_error("vkop: tensor rank " +
                                     std::to_string(rank) + " exceeds " +
                                     std::to_string(kMaxDims));
        }
    }
};

template <typename T> class Tensor : public ITensor {
  public:
    using value_type = T;
    // empty
    explicit Tensor(bool is_on_GPU = false) {
        if (is_on_GPU) {
            toGPU();
        }
    }

    template <
        typename U,
        typename = typename std::enable_if<
            std::is_same<U, int>::value || std::is_same<U, uint32_t>::value ||
            std::is_same<U, int64_t>::value ||
            std::is_same<U, uint64_t>::value ||
            std::is_same<U, int16_t>::value ||
            std::is_same<U, uint16_t>::value ||
            std::is_same<U, int8_t>::value || std::is_same<U, uint8_t>::value ||
            // On macOS size_t (unsigned long) is NOT uint64_t
            // (unsigned long long), so without this a call
            // like Tensor<int64_t>(v.size()) falls through to
            // the Tensor(bool) ctor and yields an empty
            // tensor.
            std::is_same<U, std::size_t>::value>::type>
    explicit Tensor(U n) {
        memset(dims_, 0, sizeof(dims_));
        n_dims_ = 1;
        dims_[0] = static_cast<int>(n);
        size_ = n * sizeof(T);
    }

    // nchw
    Tensor(int n, int c, int h, int w, bool is_on_GPU = false) {
        dims_[0] = n;
        dims_[1] = c;
        dims_[2] = h;
        dims_[3] = w;
        n_dims_ = ((dims_[0] != 0) + (dims_[1] != 0) + (dims_[2] != 0) +
                   (dims_[3] != 0));
        size_ = sizeof(T) * n * c * h * w;
        if (is_on_GPU) {
            toGPU();
        }
    }

    // nchw in vector
    template <typename U>
    explicit Tensor(const std::vector<U> &dims, bool is_on_GPU = false) {
        check_rank(dims.size());
        memset(dims_, 0, sizeof(dims_));
        // A rank-0 (scalar, empty dims) tensor holds exactly 1 element — same
        // as ONNX (). Treating it as 0 bytes (the old behaviour) discarded the
        // value, which is why dag.py historically np.atleast_1d'd every
        // Constant. With a real 1-elem scalar representation, scalar Gather
        // indices / Range start/limit can flow through the shape meta-chain
        // (Gather→Cast→Range) without losing data. A genuinely empty tensor
        // (a 0 in some dim, e.g. kv_len=0 past_key_values [1,2,8,0,128]) still
        // gets size_=0 because the 0 dim multiplies through below.
        size_ = sizeof(T);
        int i = 0;
        n_dims_ = static_cast<uint8_t>(dims.size());
        for (auto d : dims) {
            size_ *= d;
            dims_[i++] = static_cast<int>(d);
        }
        if (is_on_GPU) {
            toGPU();
        }
    }

    ~Tensor() {
        if (vkobj_) {
            vkobj_.reset();
        }
    }

    const std::type_info &dtype() const override { return typeid(T); }

    const VulkanResource *gpu_resource() const override { return vkobj_.get(); }
    std::shared_ptr<VulkanResource> gpu_buffer() override { return vkobj_; }

    // The storage type's meaning, unless the model file said otherwise
    // (set_elem_kind). uint16_t storage means fp16 here, and int8_t means a
    // signed byte — an ONNX bool rides on the same byte, and only the file's
    // recorded dtype can tell a mask from a quantized weight.
    ElemKind elem_kind() const override {
        return declared_kind_ != ElemKind::kInvalid ? declared_kind_
                                                    : elem_kind_of_storage<T>();
    }

    void resize(int n, int c, int h, int w) {
        memset(dims_, 0, sizeof(dims_));
        dims_[0] = n;
        dims_[1] = c;
        dims_[2] = h;
        dims_[3] = w;
        n_dims_ = 0;
        if (dims_[3] != 0) {
            n_dims_ = 4;
        } else if (dims_[2] != 0) {
            n_dims_ = 3;
        } else if (dims_[1] != 0) {
            n_dims_ = 2;
        } else {
            n_dims_ = 1;
        }
        size_ = sizeof(T) * n * c * h * w;
        if (elem_kind_packed(elem_kind())) {
            size_ = elem_bytes(elem_kind(),
                               static_cast<size_t>(n) * c * h * w);
        }
        if (!is_on_GPU())
            reserveOnCPU();
    }

    template <typename U> void resize(const std::vector<U> &dims) {
        check_rank(dims.size());
        int old_dims[kMaxDims];
        memcpy(old_dims, dims_, sizeof(dims_));
        uint8_t old_n_dims = n_dims_;

        memset(dims_, 0, sizeof(dims_));
        n_dims_ = static_cast<uint8_t>(dims.size());
        // rank-0 (scalar) → 1 element (see Tensor ctor comment). A 0 in any
        // dim still yields size_=0 via the multiply below.
        size_ = sizeof(T);
        int i = 0;
        for (auto d : dims) {
            size_ *= d;
            dims_[i++] = static_cast<int>(d);
        }
        // A packed element format (4-bit) holds two values per storage byte, so
        // the payload is half the element count. dims_ stays logical (the
        // kernels index it that way); only size_ — from which every allocation,
        // upload and readback derives its length — shrinks. This is what lets
        // the 4-bit KV cache resize past/present with ResizeInput like the
        // fp16/fp8 caches do.
        if (elem_kind_packed(elem_kind())) {
            size_ = elem_bytes(elem_kind(), size_ / sizeof(T));
        }
        if (!is_on_GPU()) {
            // data_ may exist but be empty: copyToGPU clears it after upload,
            // and recreate_storage_buffer flips converted_=false without
            // touching data_. In that state there's no old data to preserve,
            // so reserve fresh CPU storage instead of memcpy'ing from empty.
            if (!data_ || data_->empty()) {
                reserveOnCPU();
            } else {
                resize_tensor(old_n_dims, old_dims);
            }
        }
    }

    void resize(int len) {
        int old_dims[16];
        memcpy(old_dims, dims_, sizeof(dims_));
        uint8_t old_n_dims = n_dims_;

        if (len == 0) {
            if (is_on_GPU()) {
                vkobj_.reset();
                vkobj_ = nullptr;
            } else {
                data_->clear();
                data_->shrink_to_fit();
            }
            size_ = 0;
            memset(dims_, 0, sizeof(dims_));
        } else {
            memset(dims_, 0, sizeof(dims_));
            n_dims_ = 1;
            size_ = sizeof(T) * len;
            dims_[0] = len;
            if (!data_) {
                reserveOnCPU();
            } else {
                resize_tensor(old_n_dims, old_dims);
            }
        }
    }

    /**
     * @brief Deleted copy constructor to prevent copying of tensor objects.
     */
    Tensor(const Tensor &tensor) = delete;
    /**
     * @brief Deleted move constructor to prevent moving of tensor objects.
     */
    Tensor(const Tensor &&tensor) = delete;
    /**
     * @brief Deleted copy assignment operator to prevent copying of tensor
     * objects.
     */
    Tensor &operator=(const Tensor &) = delete;

    /**
     * @brief Deleted move assignment operator to prevent moving of tensor
     * objects.
     */
    Tensor &operator=(const Tensor &&) = delete;

    // True if a real GPU buffer/image is attached. Distinct from is_on_GPU():
    // int64 outputs are created off-GPU (converted_=false) but producer ops
    // like NonZero bind an SSBO (vkobj_ set) without flipping converted_, so
    // consumers must check has_gpu_buffer() to decide whether a readback is
    // needed to populate data_ before (*this)[i].
    bool has_gpu_buffer() const { return vkobj_ != nullptr; }
    // Stable identity of the attached GPU resource (the VulkanResource ptr),
    // for cheap cross-round cache-keying by consumers that only need to know
    // whether the buffer was replaced since last read (0 = no GPU buffer).
    // Two tensors backed by the same recycled VulkanResource compare equal,
    // which is exactly the condition under which a cached readback stays
    // valid (the resource's contents are produced by the same recorded cmd).
    uintptr_t gpu_resource_id() const {
        return reinterpret_cast<uintptr_t>(vkobj_.get());
    }
    // True if CPU staging (data_) holds valid element data.
    bool has_cpu_data() const { return data_ && !data_->empty(); }
    // 0=none, 1=VK_BUFFER, 2=VK_IMAGE, 3=VK_BUFFER_VIEW (debug helper).
    int resource_type() const {
        if (!vkobj_)
            return 0;
        return static_cast<int>(vkobj_->getResourceType());
    }

    // Drop any backing GPU buffer/image and mark the tensor host-only. Used by
    // CPU-only shape-meta producers (Shape) whose output is consumed ONLY via
    // copyToCPU() by downstream int64 ops: leaving vkobj_ null makes those
    // consumers take the !vkobj_ fast path (reserveOnCPU only, no submit+wait
    // stall), instead of reading back the very data we just uploaded. Must be
    // called AFTER fillToCPU() so data_ is populated, and clears a stale
    // vkobj_ left on a recycled tensor by a previous round's GPU path.
    void detach_gpu() {
        vkobj_.reset();
        vkobj_ = nullptr;
        toCPU();
    }

    T &operator[](std::size_t index) { return (*data_)[index]; }

    const T &operator[](std::size_t index) const { return (*data_)[index]; }

    T &at(std::size_t index) {
        if (index >= data_->size()) {
            throw std::out_of_range("Index out of range");
        }
        return (*data_)[index];
    }

    const T &at(std::size_t index) const {
        if (index >= data_->size()) {
            throw std::out_of_range("Index out of range");
        }
        return (*data_)[index];
    }
    // Element count, 64-bit on purpose: a shape like [1, 32, 10705, 10705]
    // (an unfused VAE attention score matrix) is 3.67e9 fp16 elements — past
    // INT_MAX. As `int` it wrapped negative, the aligned-buffer arithmetic
    // `sizeof(T) * UP_DIV(num_elements(), 4) * 4` sign-extended to ~2^64 and
    // VulkanBuffer failed with "Failed to create buffer! size=18446744...".
    // Signed 64-bit keeps the many `num_elements() != <int>` comparisons
    // warning-free (-Werror) while staying wide enough for any real payload.
    int64_t num_elements() const { return static_cast<int64_t>(size_ / sizeof(T)); }

    // Shrink this tensor's payload to `bytes` while keeping its logical dims.
    // Only for the packed (sub-byte) element formats, whose value count is not
    // their byte count: int4 [K, N] holds K*N values in K*N/2 bytes, so the
    // host staging and the SSBO are sized by elem_bytes() while dims still
    // describe the matrix. Every allocation, upload and readback below derives
    // its length from size_, so setting it here — before as_storage_buffer()
    // and copyToGPU() — is the whole change. num_elements() then counts
    // STORAGE slots (bytes, for the int8_t container), not values: a packed
    // tensor's K and N come from getShape(), which is what its kernels already
    // do. Must be called on a freshly constructed tensor; re-doing it after a
    // buffer exists would leave the SSBO sized for the old length.
    void set_payload_bytes(int bytes) {
        if (!elem_kind_packed(elem_kind())) {
            throw std::runtime_error(
                std::string(
                    "vkop: set_payload_bytes on a non-packed tensor (") +
                elem_name(elem_kind()) + " has no sub-byte packing)");
        }
        if (sizeof(T) != 1 || bytes <= 0 ||
            static_cast<size_t>(bytes) > size_) {
            throw std::runtime_error(
                "vkop: packed payload of " + std::to_string(bytes) +
                " bytes does not fit " + std::to_string(size_) +
                " bytes of 1-byte storage");
        }
        if (vkobj_ || (data_ && !data_->empty())) {
            throw std::runtime_error(
                "vkop: set_payload_bytes must run before the tensor is "
                "allocated or uploaded");
        }
        size_ = bytes;
    }

    // Return by reference (NOT by value). A by-value return made callers that
    // did `tensor.data().data()` take a dangling pointer into an immediately
    // destroyed temporary vector — the root cause of the bogus "all-NaN logits"
    // readback in the LLM driver (it was reading freed heap memory, not
    // logits).
    std::vector<T> &data() { return *data_; }
    const std::vector<T> &data() const { return *data_; }

    std::shared_ptr<VulkanBuffer> as_storage_buffer(
        std::shared_ptr<VulkanDevice> &vd,
        const std::shared_ptr<VulkanCommandBuffer> &cmd = nullptr) {
        make_vkbuff(vd, STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        auto buff = as_vk_buffer(vkobj_);
        if (cmd) {
            buff->readBarrier(cmd->get());
        }
        return buff;
    }

    // View-op aliasing (Squeeze/Unsqueeze/Reshape-of-same-bytes): make this
    // tensor share another tensor's GPU VulkanBuffer instead of allocating a
    // new one and round-tripping the bytes through the CPU. The element bytes
    // are identical for a pure view op (only the logical shape differs), so
    // the output SSBO binding can reference the SAME underlying VkBuffer. This
    // eliminates the ~3.2ms copyToCPU readback that dominated decode for these
    // metadata-only ops. Caller must have already resize()d this tensor to the
    // view shape and ensured the source's vkobj_ is a VulkanBuffer of
    // sufficient size. Records a read barrier on the level cmd buffer so the
    // alias is visible to the consumer's shader.
    std::shared_ptr<VulkanBuffer>
    alias_storage_buffer(std::shared_ptr<VulkanBuffer> src,
                         const std::shared_ptr<VulkanCommandBuffer> &cmd) {
        vkobj_ = src; // share the same VkBuffer (shared_ptr refcount)
        activation_storage_retired_ = false;
        // The bytes belong to the producer: this tensor is a read-only view of
        // them. Marking the buffer tells the producer side the same thing, and
        // lets Runtime::Run hand a buffer to the node that actually owns the
        // data (see the write-site comment on gpu_buffer_view_shared).
        if (src) {
            src->mark_view_aliased();
            shape_view_stats().buffer_aliases++;
            if (shape_debug_enabled()) {
                std::fprintf(stderr,
                             "[shapeview] aliased %s (%zu bytes) onto the "
                             "producer's VkBuffer\n",
                             shape_to_string(dims_, n_dims_).c_str(), size_);
            }
        }
        auto buff = as_vk_buffer(vkobj_);
        if (cmd && buff) {
            buff->readBarrier(cmd->get());
        }
        return buff;
    }

    // Zero-copy byte-range view: make this tensor bind the SAME VkBuffer as
    // `src` but only the byte window [byte_offset, byte_offset+byte_len). The
    // descriptor's VkDescriptorBufferInfo.offset carries the shift, which is
    // transparent to the shader (its element 0 maps to parent byte
    // `byte_offset`), so a consumer reads the sub-region with NO shader change
    // and NO data movement. This is the contiguous-Slice/Split fast path: an
    // output that selects a contiguous block of its producer can alias the
    // producer's buffer at an offset instead of dispatching a gather/copy.
    //
    // Distinct from alias_storage_buffer(): that one shares the WHOLE buffer
    // (same bytes, new shape — Reshape/Squeeze/Unsqueeze); this one shifts the
    // binding. The caller must have resize()d this tensor to the view shape and
    // guaranteed byte_offset % minStorageBufferOffsetAlignment == 0 (the device
    // limit) — the op checks that before calling.
    //
    // The view is a borrowed VulkanBuffer (owns nothing, keeps `src` alive) and
    // is cached on this tensor so the same object/binding is reused across
    // rounds: replay fingerprints use objs_ pointer identity, and a fresh
    // object every round would miss the cache.
    std::shared_ptr<VulkanBuffer> alias_storage_buffer_range(
        const std::shared_ptr<VulkanBuffer> &src, VkDeviceSize byte_offset,
        VkDeviceSize byte_len,
        const std::shared_ptr<VulkanCommandBuffer> &cmd) {
        if (!src) {
            throw std::runtime_error(
                "vkop: alias_storage_buffer_range with a null source buffer");
        }
        auto &view_range = cold().view_range;
        if (!view_range || view_range->parent() != src ||
            view_range->range_offset() != byte_offset ||
            view_range->getSize() != byte_len) {
            view_range =
                std::make_shared<VulkanBuffer>(src, byte_offset, byte_len);
        }
        vkobj_ = view_range;
        activation_storage_retired_ = false;
        src->mark_view_aliased();
        shape_view_stats().buffer_aliases++;
        if (shape_debug_enabled()) {
            std::fprintf(stderr,
                         "[shapeview] range-aliased %s (%zu bytes) onto "
                         "producer +%llu\n",
                         shape_to_string(dims_, n_dims_).c_str(), size_,
                         static_cast<unsigned long long>(byte_offset));
        }
        auto buff = as_vk_buffer(vkobj_);
        if (cmd && buff) {
            buff->readBarrier(cmd->get());
        }
        return buff;
    }

    // Write-site view-alias handling; see the declaration on ITensor. All four
    // are no-ops for a tensor with no GPU buffer, and for an image-backed one
    // (VulkanBuffer is the only resource that can be aliased out).
    bool gpu_buffer_view_shared() const override {
        auto buff = as_vk_buffer(vkobj_);
        return buff && buff->view_aliased();
    }
    int gpu_buffer_view_writer() const override {
        auto buff = as_vk_buffer(vkobj_);
        return buff ? (int)buff->view_writer() : -1;
    }
    void set_gpu_buffer_view_writer(int node_idx) override {
        auto buff = as_vk_buffer(vkobj_);
        if (buff) {
            buff->set_view_writer((int32_t)node_idx);
        }
    }
    void drop_gpu_buffer() override {
        if (!vkobj_) {
            return;
        }
        vkobj_.reset();
        drop_view_range();
    }

    // Upload host data (data_) into the backing SSBO NON-synchronously: records
    // a vkCmdUpdateBuffer into the given command buffer (the level's m_cmd_),
    // which executes when the level submits — no per-op submit+wait stall. Used
    // by CPU-only shape-meta producers (Shape) whose tiny outputs (<=64KB) are
    // read by GPU consumers (e.g. the int64 Gather shader) and must be
    // GPU-resident, but don't justify a synchronous copyToGPU pipeline flush.
    // The caller must have already called as_storage_buffer()/make_vkbuff so
    // vkobj_ exists. No-op if the tensor is empty or exceeds the 65536-byte
    // vkCmdUpdateBuffer limit (caller falls back to copyToGPU for those).
    void copyToGPUDeferred(const std::shared_ptr<VulkanCommandBuffer> &cmd) {
        if (!vkobj_ || size_ == 0 || size_ > 65536) {
            // Fallback: synchronous upload for empty or >64KB tensors
            // (vkCmdUpdateBuffer is capped at 65536 bytes). Must actually
            // upload -- toGPU() alone would leave the buffer uninitialized.
            if (data_ && !data_->empty()) {
                copyToGPUBuffer(cmd->getCommandPool(), data_->data());
            } else {
                toGPU();
            }
            return;
        }
        auto buff = as_vk_buffer(vkobj_);
        if (!buff) {
            return;
        }
        // data_ must hold the host data to upload. If it's empty (e.g. the
        // tensor was filled then data_ cleared), fall back to sync upload.
        if (!data_ || data_->empty()) {
            return;
        }
        if (host_mirror_ && write_mapped(cmd)) {
            toGPU();
            return;
        }
        buff->updateBuffer(cmd->get(), data_->data(),
                           static_cast<VkDeviceSize>(size_));
        toGPU();
    }

    // copyToGPUDeferred's mapped path (see set_host_mirror). The buffer must
    // be this tensor's own allocation. A range view, or a whole buffer this
    // tensor borrowed from another (alias_storage_buffer), holds bytes some
    // other writer owns, so those keep the in-order vkCmdUpdateBuffer. Our own
    // buffer stays writable after a downstream Reshape/Unsqueeze aliased it
    // OUT: the aliasing objects only read it, and Runtime::Run's write-site
    // check gives any other writer of such an object a private buffer first.
    bool write_mapped(const std::shared_ptr<VulkanCommandBuffer> &cmd) {
        auto buff = as_vk_buffer(vkobj_);
        if (!buff || buff->is_view_range()) {
            return false;
        }
        const bool own = cold_ && cold_->mirror_buf.lock() == buff;
        // Not confirmed own and shared: it may be borrowed.
        if (!own && buff->view_aliased()) {
            return false;
        }
        if (!buff->is_host_visible()) {
            auto vd = cmd->getCommandPool()->getVulkanDevice();
            if (!vd->is_unified_memory()) {
                return false;
            }
            // Reallocate mapped once (make_vkbuff honours host_mirror_ from
            // here on). Nothing has bound the old buffer this round: this
            // tensor's writer is recording right now.
            vkobj_.reset();
            drop_view_range();
            as_storage_buffer(vd);
            buff = as_vk_buffer(vkobj_);
            if (!buff || !buff->is_host_visible()) {
                return false;
            }
        }
        auto *base = static_cast<char *>(buff->getMappedMemory());
        if (!base) {
            return false;
        }
        if (!own) {
            cold().mirror_buf = buff;
        }
        std::memcpy(base + buff->abs_offset(), data_->data(), size_);
        return true;
    }

    // Recreate the backing SSBO at the tensor's *current* dims/size, dropping
    // any previously-allocated buffer. Used by the LLM driver to resize graph
    // inputs (e.g. past_key_values with kv_len=0) after LoadModel already
    // created a buffer sized to the model's recorded (symbolic) dims. Leaves
    // the tensor off-GPU so the caller's copyToGPU() actually performs the
    // upload (otherwise is_on_GPU() short-circuits it).
    //
    // When prealloc_keep_ is set (KV-cache buffers pre-allocated to
    // max_kv_len), do NOT drop the buffer — only re-mark off-GPU so the
    // caller's copyToGPU uploads into the existing oversized buffer.
    // make_vkbuff would reuse it anyway (>= check), but resetting converted_ is
    // the point: the logical shape changed so the host data must be
    // re-uploaded.
    void recreate_storage_buffer(std::shared_ptr<VulkanDevice> &vd) {
        // Host-imported buffers (VK_EXT_external_memory_host): keep the import
        // when the already-imported block is large enough for the tensor's new
        // logical size, and only re-mark it off-GPU so the caller uploads into
        // the existing bytes. Dropping it unconditionally (the old behaviour)
        // re-ran posix_memalign + vkCreateBuffer on EVERY ResizeInput, which
        // the decode loop does per round for attention_bias / position_ids /
        // inputs_embeds -- so those VkBuffer addresses moved every round and
        // no command buffer that had bound them could ever be re-submitted
        // (segment replay's whole premise). The block installed by
        // as_host_imported_buffer is already sized for the decode capacity, so
        // the growth path is the rare exception, not the rule.
        //
        // A buffer that is too small must still be rebuilt: pointing at a
        // short import while the shader writes to the logical size would run
        // past the end of the imported memory.
        auto buff =
            vkobj_ ? as_vk_buffer(vkobj_) : nullptr;
        if (buff && buff->is_host_imported()) {
            // Same alignment make_vkbuff applies: kernels address the buffer in
            // whole uint words, so the capacity test must allow for the padded
            // tail or a resize to a non-multiple-of-4 element count would be
            // judged too small and churn anyway.
            const size_t need =
                sizeof(T) * UP_DIV(static_cast<size_t>(num_elements()), 4) * 4;
            if (buff->getSize() >= need) {
                converted_ = false;
                return;
            }
            prealloc_keep_ = false;
        }
        if (prealloc_keep_ && vkobj_) {
            converted_ = false;
            return;
        }
        vkobj_.reset();
        converted_ = false;
        make_vkbuff(vd, STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    }

    // Pre-allocate the backing SSBO to hold `n_elements` items (rounded up to
    // the 4-element alignment make_vkbuff uses), and mark the tensor so future
    // make_vkbuff calls reuse this buffer as long as it is large enough (>=).
    // The tensor's logical dims/size_ are NOT changed — only the physical
    // buffer is oversized. Used by the LLM KV-cache: allocate once to
    // max_kv_len so the buffer isn't reallocated every round as kv_len grows
    // by 1. After this call the tensor is on-GPU with an oversized buffer; the
    // producing op (Concat) writes only the logical region (bounded by
    // push-constant outDims + dispatch count), so the tail beyond logical size
    // is inert.
    void preallocate_buffer(std::shared_ptr<VulkanDevice> &vd,
                            std::size_t n_elements) {
        prealloc_keep_ = true;
        auto aligned = sizeof(T) * UP_DIV(n_elements, 4) * 4;
        if (aligned == 0)
            aligned = 16;
        if (vkobj_) {
            auto buff = as_vk_buffer(vkobj_);
            if (buff && buff->getSize() >= aligned) {
                return;
            }
            vkobj_.reset();
        }
        vkobj_ = std::make_shared<VulkanBuffer>(
            vd, aligned,
            STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        // Leave converted_=false: the buffer is allocated but not yet filled.
        // resize() will reserveOnCPU (since !is_on_GPU()), and the caller's
        // copyToGPU uploads real data. recreate_storage_buffer keeps the
        // buffer (prealloc_keep_) and only re-marks converted_=false.
    }

    // Exchange the GPU resource identity of two tensors of the same element
    // type, leaving their logical shapes and host staging alone. The LLM KV
    // cache uses this instead of a device->device copy: `present` holds the
    // history the graph just wrote, and the next round's `past` must hold
    // exactly those bytes, so re-pointing the two tensors at each other's
    // buffer is the same statement done for free.
    //
    // Only pre-allocated tensors may be swapped: a buffer sized to the logical
    // shape (the default) would be too small for the other tensor's next write,
    // and shaders bound by push-constant dims would run past the end. That is
    // why both sides are checked rather than assumed.
    void swap_gpu_buffer_with(Tensor<T> &other) {
        if (!prealloc_keep_ || !other.prealloc_keep_) {
            throw std::runtime_error(
                "vkop: swap_gpu_buffer_with on a tensor that is not "
                "pre-allocated (the buffer may be too small for the other "
                "side)");
        }
        if (!vkobj_ || !other.vkobj_) {
            throw std::runtime_error(
                "vkop: swap_gpu_buffer_with on a tensor without a GPU buffer");
        }
        auto mine = vkobj_;
        vkobj_ = other.vkobj_;
        other.vkobj_ = mine;
    }

    // Make this tensor a second handle on `other`'s buffer, leaving `other`
    // where it is — unlike swap_gpu_buffer_with, which exchanges the two. The
    // LLM KV cache uses this so `present` and `past` address the same bytes:
    // the attention op's cache form then sees its cache_in and cache_out as one
    // buffer, skips the history copy (the history is already where it belongs),
    // and the driver's per-round present->past exchange becomes the identity.
    // It also halves KV VRAM, since there is only one allocation.
    //
    // `other` must be pre-allocated (see preallocate_buffer): the point of the
    // alias is that this side is written at `other`'s row pitch, so a buffer
    // sized to a logical shape is not enough — the same reason
    // swap_gpu_buffer_with checks both sides. Any buffer this tensor already
    // had is dropped (its last owner frees it).
    //
    // The upload state is left alone: the aliasing call is not an upload, so
    // whoever makes this tensor host-authoritative decides that (for a graph
    // output — the only current user — the runtime already made it on-GPU and
    // never uploads it). Do not copyToGPU() into an aliased tensor afterwards,
    // or this side's staging data would land in `other`'s buffer.
    void alias_gpu_buffer(const Tensor<T> &other) {
        if (!other.prealloc_keep_ || !other.vkobj_) {
            throw std::runtime_error(
                "vkop: alias_gpu_buffer needs a pre-allocated source buffer "
                "(a shape-sized one is too small to write at that pitch)");
        }
        vkobj_ = other.vkobj_;
        prealloc_keep_ = true;
    }

    // Host-imported SSBO (VK_EXT_external_memory_host): allocate an aligned
    // host block, bind it as this tensor's storage buffer, and return the
    // buffer. The caller then writes per-step values straight into
    // host_import_ptr() — the shaders read those bytes directly, with no
    // staging buffer and no upload submit.
    //
    // `n_elements` is the CAPACITY (e.g. max_kv_len for a bias that grows one
    // element per decode step): the buffer is created at that size and
    // prealloc_keep_ is set, so later ResizeInput calls to smaller-or-equal
    // shapes keep this buffer (make_vkbuff's >= path) instead of silently
    // replacing it with a device-local one. A LARGER shape (the next round's
    // prefill) drops it and reverts to the normal device-local allocation +
    // copyToGPU path, so the caller re-installs per decode round.
    //
    // Sets converted_ = true (the mapping IS the device data — the tensor
    // starts "on-GPU" and copyToGPU must never run on it afterwards; resize()
    // through ResizeInput only re-marks converted_=false, which nothing reads
    // because the driver no longer uploads this tensor).
    //
    // Throws when the device lacks VK_EXT_external_memory_host or the import
    // fails; callers should gate on VulkanDevice::is_support_host_import().
    std::shared_ptr<VulkanBuffer>
    as_host_imported_buffer(std::shared_ptr<VulkanDevice> &vd,
                            std::size_t n_elements) {
        if (!vd->is_support_host_import()) {
            throw std::runtime_error(
                "vkop: as_host_imported_buffer needs VK_EXT_external_memory_"
                "host enabled on the device");
        }
        size_t bytes = sizeof(T) * UP_DIV(n_elements, 4) * 4;
        if (bytes == 0)
            bytes = 16;
        // Already imported at a sufficient size: keep the existing block. The
        // decode loop re-installs these inputs every round, and tearing the
        // import down (vkobj_.reset() + posix_memalign + vkCreateBuffer) moved
        // the VkBuffer address each time, which invalidated every command
        // buffer that had bound it. The host pointer and the mapping are still
        // valid, so only the caller's memsets need to run again.
        if (auto cur = vkobj_
                           ? as_vk_buffer(vkobj_)
                           : nullptr) {
            if (cur->is_host_imported() && cur->getSize() >= bytes) {
                prealloc_keep_ = true;
                converted_ = true;
                return cur;
            }
        }
        // Drop any previous buffer (device-local from the last prefill, or a
        // previous round's import that is now too small) and install a fresh
        // import.
        vkobj_.reset();
        drop_view_range();
        prealloc_keep_ = true;
        converted_ = true;
        auto align = vd->host_import_alignment();
        // The driver pads memory requirements to the import alignment; keep
        // one alignment's worth of headroom above the logical size for it.
        size_t host_bytes = ((bytes + align - 1) / align) * align + align;
        void *p = nullptr;
#if defined(_MSC_VER)
        // MSVC has no posix_memalign; _aligned_malloc pairs with _aligned_free.
        p = _aligned_malloc(host_bytes, align);
        if (!p) {
            throw std::runtime_error(
                "vkop: _aligned_malloc failed for a host-imported tensor");
        }
        cold().host_import_ptr = HostBlock(p, _aligned_free);
#else
        if (posix_memalign(&p, align, host_bytes) != 0) {
            throw std::runtime_error(
                "vkop: posix_memalign failed for a host-imported tensor");
        }
        cold().host_import_ptr = HostBlock(p, ::free);
#endif
        cold_->host_import_bytes = host_bytes;
        vkobj_ = std::make_shared<VulkanBuffer>(
            vd, bytes,
            STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            p, host_bytes);
        return as_vk_buffer(vkobj_);
    }

    // The aligned host block backing a host-imported tensor (null until
    // as_host_imported_buffer runs). The CPU writes per-step bytes here;
    // shaders bound to this tensor's SSBO read them.
    void *host_import_ptr() const {
        return cold_ ? cold_->host_import_ptr.get() : nullptr;
    }
    size_t host_import_bytes() const {
        return cold_ ? cold_->host_import_bytes : 0;
    }
    // True when this tensor's current storage is a host-imported buffer and
    // the CPU should write host_import_ptr() instead of calling copyToGPU().
    bool is_host_imported() const {
        auto buff = as_vk_buffer(vkobj_);
        return buff && buff->is_host_imported();
    }
    // True when the current storage is any VulkanBuffer (device-local or
    // host-imported): the plain copyToGPU() upload is the right path. False
    // (image-backed or no GPU storage yet) means copyToGPUImage() territory.
    bool is_buffer_backed() const {
        return as_vk_buffer(vkobj_) != nullptr;
    }

    std::shared_ptr<VulkanBuffer>
    as_uniform_buffer(std::shared_ptr<VulkanDevice> &vd) {
        if (vkobj_) {
            auto buff = as_vk_buffer(vkobj_);
            return buff;
        }
        make_vkbuff(vd, UNIFORM | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        auto vkbuffer = as_vk_buffer(vkobj_);
        return vkbuffer;
    }

    std::shared_ptr<VulkanBufferView>
    as_uniform_bufferview(std::shared_ptr<VulkanDevice> &vd,
                          const std::shared_ptr<VulkanBuffer> &buffer = nullptr,
                          size_t offset = 0) {
        if (vkobj_) {
            auto buff = std::dynamic_pointer_cast<VulkanBufferView>(vkobj_);
            if (!buff) {
                // The tensor is already bound as a different resource kind —
                // typically an image created for the image backend while an op
                // (Conv2d/BatchNorm bias, scale) needs a uniform texel view.
                // Every caller emplaces the result straight into objs_ without
                // checking, so returning nullptr here used to turn into a null
                // shared_ptr dereference inside fillWriteDescriptorSets.
                auto gpushape = getGPUShape();
                throw std::runtime_error(
                    "vkop: tensor of shape [" + std::to_string(get_batch()) +
                    ", " + std::to_string(get_channel()) + ", " +
                    std::to_string(get_height()) + ", " +
                    std::to_string(get_width()) +
                    "] is already bound as a non-buffer resource (image "
                    "extent " +
                    std::to_string(gpushape[0]) + "x" +
                    std::to_string(gpushape[1]) + "x" +
                    std::to_string(gpushape[2]) +
                    ") but a uniform buffer view was requested; the op "
                    "reading it needs the other backend's storage");
            }
            return buff;
        }

        auto aligned = sizeof(T) * UP_DIV(static_cast<size_t>(num_elements()), 4) * 4;
        VkFormat format = VK_FORMAT_R32G32B32A32_SFLOAT;
        if constexpr (std::is_same_v<T, int8_t>) {
            format = VK_FORMAT_R8G8B8A8_SNORM;
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            format = VK_FORMAT_R16G16B16A16_SFLOAT;
        }
        std::shared_ptr<VulkanBuffer> vbuffer;
        if (!buffer) {
            VkMemoryPropertyFlags props = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            if (upload_in_place_eligible(vd)) {
                props |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            }
            vbuffer = std::make_shared<VulkanBuffer>(
                vd, aligned, UNIFORM | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                props);
        } else {
            vbuffer = buffer;
        }
        auto view = std::make_shared<VulkanBufferView>(vd, vbuffer, format,
                                                       aligned, offset);
        vkobj_ = view;
        return view;
    }

    std::shared_ptr<VulkanImage>
    as_input_image(std::shared_ptr<VulkanDevice> &vd,
                   const std::shared_ptr<VulkanCommandBuffer> &cmd,
                   bool unorm = false, bool readonly = false) {
        uint32_t flags = VK_IMAGE_USAGE_SAMPLED_BIT;
        if (vd->is_support_host_image_copy()) {
            flags |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
        } else {
            flags |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        }
        if (!readonly) {
            flags |= VK_IMAGE_USAGE_STORAGE_BIT;

            if (!vd->is_support_host_image_copy()) {
                flags |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            }
        }
        make_vkimg(vd, flags, unorm);
        auto img = std::dynamic_pointer_cast<VulkanImage>(vkobj_);
        if (!img) {
            // Handle error case appropriately
            throw std::runtime_error(
                "Expected VulkanImage but got something else.");
        }
#ifdef VK_EXT_host_image_copy
        if (vd->is_support_host_image_copy()) {
            img->hostImaggeTransition(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        } else
#endif
        {
            if (cmd) {
                img->readBarrier(cmd->get());
            }
        }

        return img;
    }

    std::shared_ptr<VulkanImage>
    as_output_image(std::shared_ptr<VulkanDevice> &vd,
                    const std::shared_ptr<VulkanCommandBuffer> &cmd) {
        auto flags = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

        if (vd->is_support_host_image_copy()) {
            flags |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
        } else {
            flags |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        }
        make_vkimg(vd, flags);
        auto img = std::dynamic_pointer_cast<VulkanImage>(vkobj_);
#ifdef VK_EXT_host_image_copy
        if (vd->is_support_host_image_copy()) {
            if (vd->checkHostImageCopyDstLayoutSupport(
                    VK_IMAGE_LAYOUT_GENERAL)) {
                img->hostImaggeTransition(VK_IMAGE_LAYOUT_GENERAL);
            } else {
                img->hostImaggeTransition(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            }
        } else
#endif
        {
            if (cmd) {
                img->writeBarrier(cmd->get());
            }
        }

        return img;
    }
    void copyToGPUImage(const std::shared_ptr<VulkanCommandPool> &cmdpool,
                        T *src = nullptr, bool rgba = false) {
        auto img = std::dynamic_pointer_cast<VulkanImage>(vkobj_);
        if (num_dims() < 3) {
            return;
        }
        auto dev = cmdpool->getVulkanDevice();
        VulkanCommandBuffer cmd(cmdpool);

#ifdef VK_EXT_host_image_copy
        if (dev->is_support_host_image_copy()) {
            // The host copy below is issued on the HOST and, per
            // VK_EXT_host_image_copy, may be executed asynchronously by the
            // driver — so three things must hold, and none did:
            //   * the image must be in a layout a host copy may write (it was
            //     left in UNDEFINED on this path; see below),
            //   * the image must have no GPU work in flight,
            //   * `ptr` must stay alive until the copy has consumed it — it is
            //     a local vector, so an async copy read freed memory.
            // Together those lost the device (-4) in roughly half of
            // ModelTest's runs on ARL, and occasionally corrupted the heap.
            // These copies only happen for image-backed initializers and
            // preprocessed inputs — never per decode step — so the waits cost
            // nothing that matters.
            dev->wait_all_done();
            std::vector<T> ptr(img->getImageSize() / sizeof(T));
            if (!rgba) {
                convertTensorToRGBA(ptr.data(), src);
            } else {
                memcpy(ptr.data(), src, img->getImageSize());
            }
            // The image is still in VK_IMAGE_LAYOUT_UNDEFINED here: nothing
            // transitions it on this path (as_output_image does it for the
            // write path, but the upload path never did). A host copy into an
            // UNDEFINED-layout image is not a valid operation, and this was
            // the actual cause of the device loss — draining alone left ~7% of
            // runs failing. Move it to GENERAL first: that is the layout a
            // host transfer may write, and the read barrier below transitions
            // it on to SHADER_READ_ONLY for the consumers.
            img->hostImaggeTransition(VK_IMAGE_LAYOUT_GENERAL);
            img->hostImageCopyToDevice(ptr.data());
            // Before the layout transition below touches the image and before
            // `ptr` is destroyed: the copy must have completed.
            dev->wait_all_done();
            cmd.begin();
            img->readBarrier(cmd.get());
            cmd.end();
            cmd.submit(dev->getComputeQueue());
            // Complete before returning: the caller's next command buffer (or
            // the next host-side transition on this image) must not observe a
            // half-finished upload. The graph path in particular keeps
            // recording buffers that reference this image right afterwards.
            dev->wait_all_done();
        } else
#endif
        {
            auto imagesize = img->getImageSize();
            auto stpool = cmdpool->getStagingBufferPool();
            auto b = stpool->allocate(imagesize);
            if (!b) {
                printf("copyToGPUImage stpool alloc failed %llu\n",
                       (unsigned long long)imagesize);
                return;
            }
            if (!rgba) {
                convertTensorToRGBA(static_cast<T *>(b->ptr), src);
            } else {
                memcpy(static_cast<T *>(b->ptr), src, imagesize);
            }
            stpool->flush(*b);
            cmd.begin();
            img->copyBufferToImage(cmd.get(), b->buffer, b->offset);
            img->readBarrier(cmd.get());
            cmd.end();
            cmd.submit(dev->getComputeQueue());
            cmd.wait();
            stpool->reset();
        }
        toGPU();
    }
    void
    copyToGPU(const std::shared_ptr<VulkanCommandPool> &cmdpool,
              T *data = nullptr, const StagingFillFn &fill = nullptr,
              const std::shared_ptr<VulkanCommandBuffer> &batch = nullptr) {
        if (is_on_GPU()) {
            return;
        }
        if (fill) {
            // Streaming from the file is a verbatim buffer copy; an image
            // upload converts NCHW->RGBA on the host and needs real bytes.
            if (vkobj_->getResourceType() == ResourceType::VK_IMAGE) {
                throw std::runtime_error(
                    "copyToGPU: file streaming is only supported for buffer "
                    "resources");
            }
            copyToGPUBuffer(cmdpool, nullptr, fill, batch);
            return;
        }
        if (vkobj_->getResourceType() == ResourceType::VK_IMAGE) {
            copyToGPUImage(cmdpool, data ? data : data_->data());
        } else {
            copyToGPUBuffer(cmdpool, data ? data : data_->data(), nullptr,
                            batch);
        }
        // Drop the host staging: it was only the upload's source, and keeping
        // it would double the tensor's footprint. Skipped when the caller
        // supplied an explicit src (already the case for initializers, whose
        // CPU copy downstream host readers want) and for a driver-filled graph
        // input, whose staged bytes are the only host copy there will ever be
        // — without this the upload would empty data_, and the next
        // copyToCPU would hand its reader a freshly zero-filled vector
        // (measured: the vision graph's int64 grid_thw came back as [0,0,0],
        // collapsing the tower's attention seq to 0).
        if (!data && data_ && !host_copy_valid_) {
            data_->clear();
            data_->shrink_to_fit();
        }
    }

    void copyToCPU(const std::shared_ptr<VulkanCommandPool> &cmdpool) {
        if (activation_storage_retired_ && !vkobj_) {
            throw std::runtime_error(
                "vkop: intermediate activation was retired by "
                "VKOP_ACTIVATION_REUSE and cannot be read after Run");
        }
        // Host-authoritative tensor (read-only int64/int32 initializer, or a
        // driver-filled graph input): data_ was filled at model-load / by the
        // driver and never overwritten by a GPU write, so the GPU->CPU copy
        // would just re-derive the same bytes. Return the existing host copy.
        // Crucially this also skips the graph segment boundary the hook would
        // force (~0.3ms submit) plus the copy's own submit+wait
        // (~1ms) — the dominant prefill cost (219 of 581 readbacks/round).
        if (host_authoritative_ || host_copy_valid_) {
            auto &a = readback_audit();
            if (host_authoritative_)
                a.early_authoritative++;
            else
                a.early_copy_valid++;
            reserveOnCPU();
            return;
        }
        // Read GPU->CPU whenever a real buffer exists, regardless of the
        // converted_ flag (int64 outputs are created off-GPU but producer ops
        // like NonZero bind an SSBO without flipping converted_, so is_on_GPU()
        // would wrongly skip the readback and leave data_ empty).
        if (!vkobj_) {
            if (!is_on_GPU()) {
                printf("not on GPU\n");
            }
            readback_audit().no_vkobj++;
            reserveOnCPU();
            return;
        }
        // Graph-submit mode: this readback issues its own vkQueueSubmit and
        // then waits, so every producer of this tensor must already be
        // submitted on that queue. Fire the hook first so the Runtime closes
        // and submits the segment it is currently recording. No-op when graph
        // mode is off (hook null). Only fired on the real-copy path: a tensor
        // with no GPU buffer needs no submission, so firing there would force a
        // spurious segment boundary (~0.3ms) for nothing.
        if (VulkanCommandBuffer::pre_readback_hook)
            VulkanCommandBuffer::pre_readback_hook(
                static_cast<core::ITensor &>(*this));
        readback_audit().real_copies++;
        reserveOnCPU();
        if (vkobj_->getResourceType() == ResourceType::VK_IMAGE) {
            copyImageToCPU(cmdpool);
        } else {
            copyBufferToCPU(cmdpool);
        }
    }

    // copyToCPU for a caller that knows every GPU write to this tensor has
    // completed (e.g. right after Runtime::Run returned, which waits for the
    // round). A host-visible, unpadded buffer is read through its mapping:
    // no command buffer, no staging, no submit and no wait -- the copy path
    // also drains every queue first on a multi-queue device. Anything else
    // takes copyToCPU.
    void copyToCPUCompleted(const std::shared_ptr<VulkanCommandPool> &cmdpool) {
        VulkanBuffer *buff =
            (vkobj_ && vkobj_->getResourceType() == ResourceType::VK_BUFFER)
                ? static_cast<VulkanBuffer *>(vkobj_.get())
                : nullptr;
        // Per-row GPU padding (TopK pads k to even for packed fp16 writes):
        // rows of (cols + pad) elements on the device, compacted on the host
        // exactly as copyBufferToCPU does.
        const int row_pad = get_gpu_row_pad();
        const size_t rows = row_pad > 0 ? static_cast<size_t>(dims_[0]) : 1;
        const size_t cols = row_pad > 0 ? static_cast<size_t>(dims_[1]) : 0;
        const size_t dev_bytes =
            row_pad > 0 ? rows * (cols + static_cast<size_t>(row_pad)) * sizeof(T)
                        : size_;
        if (!buff || !buff->is_host_visible() || host_authoritative_ ||
            host_copy_valid_ || size_ == 0 || buff->getSize() < dev_bytes ||
            (row_pad > 0 && (n_dims_ != 2 || rows * cols * sizeof(T) != size_))) {
            copyToCPU(cmdpool);
            return;
        }
        const char *base = static_cast<const char *>(buff->getMappedMemory());
        if (!base) {
            copyToCPU(cmdpool);
            return;
        }
        reserveOnCPU();
        // The mapping starts at the root allocation; a sub-range view's bytes
        // start abs_offset() into it. HOST_COHERENT: no invalidate needed.
        const char *src = base + buff->abs_offset();
        char *dst = reinterpret_cast<char *>(data_->data());
        if (row_pad == 0) {
            std::memcpy(dst, src, size_);
        } else {
            const size_t src_stride = (cols + static_cast<size_t>(row_pad)) * sizeof(T);
            const size_t dst_stride = cols * sizeof(T);
            for (size_t r = 0; r < rows; ++r)
                std::memcpy(dst + r * dst_stride, src + r * src_stride, dst_stride);
        }
        toCPU();
    }

    void fillToCPU(const std::vector<T> &data) {
        reserveOnCPU();
        // size_ may be 0 (empty slice/shape result) and data.data() is then
        // a null pointer; memcpy(nullptr,...,0) is UB and trips the optimized
        // memmove. Guard the no-op case.
        if (size_ > 0) {
            // reserveOnCPU now grows data_ to match size_, but keep a defensive
            // clamp so a future caller can never write past data_ (heap
            // corruption that surfaces as an unrelated segfault).
            size_t cap_bytes = data_->size() * sizeof(T);
            size_t src_bytes = data.size() * sizeof(T);
            size_t n = std::min<size_t>(size_, std::min(cap_bytes, src_bytes));
            if (n > 0)
                memcpy(data_->data(), data.data(), n);
        }
        toCPU();
    }
    void fillToCPU(const T *data) {
        reserveOnCPU();
        // fillToCPU({}) binds this overload with nullptr, not the vector one.
        if (size_ > 0 && data != nullptr) {
            memcpy(data_->data(), data, size_);
        }
        toCPU();
    }

    // implicity fp convertor
    void fillFP32ToCPU(std::vector<float> &data) {
        if (typeid(T) == typeid(uint16_t)) {
            reserveOnCPU();
            for (int64_t i = 0; i < num_elements(); i++) {
                (*data_)[i] = fp32_to_fp16(data[i]);
            }
            toCPU();
        } else if (typeid(T) == typeid(float)) {
            reserveOnCPU();
            memcpy(data_->data(), data.data(), size_);
            toCPU();
        } else {
            throw std::runtime_error("not convertedto fp16");
        }
    }
    void fillFP32ToCPU(float *data) {
        if (typeid(T) == typeid(uint16_t)) {
            reserveOnCPU();
            for (int64_t i = 0; i < num_elements(); i++) {
                (*data_)[i] = fp32_to_fp16(data[i]);
            }
        } else if (typeid(T) == typeid(float)) {
            reserveOnCPU();
            memcpy(data_->data(), data, size_);
            toCPU();
        } else {
            throw std::runtime_error("not convertedto fp16");
        }
    }

    void reserveOnCPU() {
        // (Re)allocate when data_ is missing OR when size_ has grown beyond
        // the existing vector's capacity (e.g. resize() enlarged size_ after
        // data_ was already populated). Without this, a subsequent fillToCPU
        // memcpy of size_ bytes would write past the end of data_ — heap
        // corruption that later surfaces as an unrelated segfault.
        size_t need = num_elements();
        if (!data_ || data_->size() < need) {
            auto neu = std::make_unique<std::vector<T>>(need);
            if (data_ && !data_->empty())
                std::copy(data_->begin(),
                          data_->begin() + std::min(data_->size(), need),
                          neu->begin());
            data_ = std::move(neu);
        }
        toCPU();
    }

    void print_tensor(int len = -1) {
        printf("======= %d [%d, %d, %d, %d]===========\n", n_dims_, dims_[0],
               dims_[1], dims_[2], dims_[3]);
        int cnt = 0;
        auto shape = getShape();
        if (shape.size() == 4) {
            printf("[\n");
            for (int i = 0; i < shape[0]; i++) {
                printf("  [\n");
                for (int j = 0; j < shape[1]; j++) {
                    printf("    [\n");
                    for (int k = 0; k < shape[2]; k++) {
                        printf("      [");
                        for (int l = 0; l < shape[3]; l++) {
                            int idx = (i * shape[1] * shape[2] * shape[3]) +
                                      (j * shape[2] * shape[3]) +
                                      (k * shape[3]) + l;
                            if constexpr (std::is_same_v<T, uint16_t>) {
                                std::cout
                                    << core::ITensor::fp16_to_fp32((*this)[idx])
                                    << ", ";
                            } else {
                                std::cout << (*this)[idx] << ",";
                            }
                            cnt++;
                            if (len != -1 && cnt >= len) {
                                return;
                            }
                        }
                        printf("],\n");
                    }
                    printf("    ],\n");
                }
                printf("  ],\n");
            }
            printf("]\n");
        } else if (shape.size() == 3) {
            printf("[\n");
            for (int i = 0; i < shape[0]; i++) {
                printf("  [\n");
                for (int j = 0; j < shape[1]; j++) {
                    printf("    [");
                    for (int k = 0; k < shape[2]; k++) {
                        int idx =
                            (i * shape[1] * shape[2]) + (j * shape[2]) + k;
                        if constexpr (std::is_same_v<T, uint16_t>) {
                            std::cout
                                << core::ITensor::fp16_to_fp32((*this)[idx])
                                << ", ";
                        } else {
                            std::cout << (*this)[idx] << ",";
                        }
                        cnt++;
                        if (len != -1 && cnt >= len) {
                            return;
                        }
                    }
                    printf("],\n");
                }
                printf("  ],\n");
            }
            printf("]\n");
        } else if (shape.size() == 2) {
            printf("[\n");
            for (int i = 0; i < shape[0]; i++) {
                printf("  [");
                for (int j = 0; j < shape[1]; j++) {
                    int idx = (i * shape[1]) + j;
                    if constexpr (std::is_same_v<T, uint16_t>) {
                        std::cout << core::ITensor::fp16_to_fp32((*this)[idx])
                                  << ",";
                    } else {
                        std::cout << (*this)[idx] << ", ";
                    }
                    cnt++;
                    if (len != -1 && cnt >= len) {
                        return;
                    }
                }
                printf("],\n");
            }
            printf("]\n");
        } else if (shape.size() == 1) {
            printf("[");
            for (int idx = 0; idx < shape[0]; idx++) {
                if constexpr (std::is_same_v<T, uint16_t>) {
                    std::cout << core::ITensor::fp16_to_fp32((*this)[idx])
                              << ",";
                } else {
                    std::cout << (*this)[idx] << ", ";
                }
                cnt++;
                if (len != -1 && cnt >= len) {
                    return;
                }
            }
            printf("]\n");
        }
    }

  private:
    std::shared_ptr<VulkanResource> vkobj_;
    std::unique_ptr<std::vector<T>> data_;
    // The sub-range view cache and the host-import block live in ITensor's
    // ColdState (cold_): rarely set, and keeping them out keeps the object in
    // one cache line.
    using HostBlock = std::unique_ptr<void, void (*)(void *)>;
    void drop_view_range() {
        if (cold_)
            cold_->view_range.reset();
    }

    void make_vkbuff(std::shared_ptr<VulkanDevice> &vd, uint32_t flags) {
        auto aligned = sizeof(T) * UP_DIV(static_cast<size_t>(num_elements()), 4) * 4;
        // Vulkan requires buffer size > 0; empty tensors (e.g. kv_len=0
        // past_key_values) get a minimal dummy buffer so creation succeeds.
        if (aligned == 0)
            aligned = 16;
        // Reuse an existing buffer when its size is sufficient. By default
        // require an EXACT match (a buffer created for a smaller shape, e.g.
        // the 16-byte dummy for kv_len=0, MUST be reallocated when the tensor
        // later holds real data — otherwise the shader writes past the end and
        // downstream reads zero padding, silently corrupting the KV-cache).
        // With prealloc_keep_ (LLM KV-cache buffers pre-allocated to
        // max_kv_len), reuse as long as the buffer is large enough (>=): the
        // logical kv_len grows by 1 each round but the physical buffer stays
        // the same; shaders write only the logical region bounded by
        // push-constant dims + the dispatch count, so over-allocation is safe.
        // NOTE: nothing here may consult view_aliased. This runs for READ paths
        // too (every op binds the buffers it reads via as_storage_buffer), so
        // refusing a reuse here silently replaces a tensor holding valid data
        // with an empty one — the consumer then reads zeros instead of being
        // protected from a clobber. The shape-pool/view-alias hazard is handled
        // at the write site instead, where Runtime::Run knows which node is
        // about to write (see the view-writer check there).
        if (vkobj_) {
            auto buff = as_vk_buffer(vkobj_);
            // A borrowed sub-range view is kept only while its window still
            // COVERS this round's payload. "Must NEVER be reallocated" held
            // only while the same op re-took the same view every round (the
            // static decode loop these views were built for); the 27B breaks
            // that: its Split runs the zero-copy alias at q_len=1 (prefix==1)
            // and the real dispatch at q_len=17, and the dispatch round then
            // wrote its 69/69/208 KB outputs into the previous decode's
            // 4/4/12 KB view windows -- shaders kept splitting into a dead
            // buffer, every later request in the process read stale bytes
            // (three slices sharing one max was the tell), and the write
            // itself ran past the window. A view that has become too small
            // drops back to a private allocation; the zero-copy path rebuilds
            // the alias next time it fires.
            if (buff && buff->is_view_range()) {
                if (buff->getSize() >= aligned) {
                    return;
                }
                vkobj_.reset();
                drop_view_range();
            }
            // A host-readable tensor still on a device-only buffer is
            // reallocated mapped (see set_host_readable).
            // (host_mirror_ is not here: write_mapped reallocates itself, at
            // the one point -- its writer recording -- where dropping the old
            // bytes is safe.)
            const bool want_mapped = buff && host_readable_ &&
                                     vd->is_unified_memory() &&
                                     !buff->is_host_visible();
            if (buff && !want_mapped) {
                if (prealloc_keep_ ? (buff->getSize() >= aligned)
                                   : (buff->getSize() == aligned)) {
                    return;
                }
            }
            vkobj_.reset();
            drop_view_range();
        }
        VkMemoryPropertyFlags props = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if (upload_in_place_eligible(vd) ||
            ((host_readable_ || host_mirror_) && vd->is_unified_memory())) {
            props |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        }
        // Only activations come from the pool: a weight, graph input, KV
        // cache or host-computed tensor must own (and free) its own memory --
        // a weight pager evicting a band expects the bytes to go away.
        auto *pool = ActivationBufferPool::active();
        if (pool && !read_only_leaf_ && !prealloc_keep_ &&
            !host_authoritative_ && !host_readable_ && !host_mirror_ &&
            (std::is_same<T, float>::value ||
             std::is_same<T, uint16_t>::value)) {
            vkobj_ = pool->acquire(vd, aligned, flags, props,
                                   static_cast<const ITensor *>(this));
        } else {
            vkobj_ = std::make_shared<VulkanBuffer>(vd, aligned, flags, props);
        }
        activation_storage_retired_ = false;
    }
    bool upload_in_place_eligible(const std::shared_ptr<VulkanDevice> &vd) {
        static const bool in_place =
            std::getenv("VKOP_UMA_IN_PLACE") != nullptr &&
            std::getenv("VKOP_UMA_IN_PLACE")[0] != '0';
        return in_place && read_only_leaf_ &&
               ITensor::in_initializer_upload_scope() &&
               vd->is_unified_memory();
    }
    void make_vkimg(std::shared_ptr<VulkanDevice> &vd, uint32_t flags,
                    bool unorm = false) {
        if (vkobj_) {
            return;
        }
        // Last line of defence: a device without image support must never get
        // a VkImage. The op-level gate (Operator::set_runtime_device) and the
        // Runtime load gate name the failing op / backend choice; this names
        // the tensor, for any caller that reached here directly (test
        // fixtures, drivers). Creating the image anyway would fail deeper in
        // vkCreateImage with no hint why.
        if (!vd->is_support_images()) {
            throw std::runtime_error(
                "vkop: tensor needs an image tensor, but this device has no "
                "image support (" +
                (vd->image_unsupported_reason().empty()
                     ? std::string("images disabled")
                     : vd->image_unsupported_reason()) +
                "); this tensor must be a storage buffer (buffer backend)");
        }
        VkFormat format = VK_FORMAT_R32G32B32A32_SFLOAT;
        if constexpr (std::is_same_v<T, int8_t>) {
            format =
                (unorm ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R8G8B8A8_SNORM);
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            format = (unorm ? VK_FORMAT_R16G16B16A16_UNORM
                            : VK_FORMAT_R16G16B16A16_SFLOAT);
        }
        auto gpushape = getGPUShape();
        uint32_t width = gpushape[0];
        uint32_t height = gpushape[1];
        uint32_t chan4 = gpushape[2];
        if (pack_) {
            // one layer image, now for 1x1 kernel,
            // for NCHW, realW,realH (W * C4, N*H) and now (C4, N)
            // (Cout, Cin_per_group, kH, kW) now (Cin_per_group4, Cout)
            // after transpose it is (Cout4, Cin_per_group)
            width = gpushape[0] * gpushape[2];
            chan4 = 1;
        }
        if (vd->is_support_host_image_copy()) {
#ifdef VK_EXT_host_image_copy
            flags |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
#endif
        }

        auto vkdim = VkExtent3D{width, height, 1};
        printf("img flags %x\n", flags);
        vkobj_ = std::make_shared<VulkanImage>(vd, vkdim, chan4, flags, format);
    }

    void copyToGPUBuffer(
        const std::shared_ptr<VulkanCommandPool> &cmdpool, T *src = nullptr,
        const StagingFillFn &fill = nullptr,
        const std::shared_ptr<VulkanCommandBuffer> &batch = nullptr) {
        auto dev = cmdpool->getVulkanDevice();
        // Without a batch the upload owns its own recording; with one it only
        // records, and the caller submits and waits once for the group.
        std::shared_ptr<VulkanCommandBuffer> cmd =
            batch ? batch : std::make_shared<VulkanCommandBuffer>(cmdpool);
        auto stpool = cmdpool->getStagingBufferPool();
        auto aligned = sizeof(T) * UP_DIV(static_cast<size_t>(num_elements()), 4) * 4;
        if (aligned == 0) {
            // Empty tensor (0 elements): nothing to upload, and the staging
            // pool asserts size != 0. The SSBO was already given a minimal
            // dummy buffer in make_vkbuff, so just mark on-GPU and return.
            toGPU();
            return;
        }
        std::shared_ptr<VulkanBuffer> buffer;
        size_t offset = 0;
        if (vkobj_->getResourceType() == ResourceType::VK_BUFFER) {
            buffer = as_vk_buffer(vkobj_);
        } else {
            auto view = std::dynamic_pointer_cast<VulkanBufferView>(vkobj_);
            buffer = view->getBuffer();
            offset = view->getOffset();
        }
        // A reused activation buffer may still be accessed by commands of this
        // round that are recorded but not yet executed. Both paths below (host
        // memcpy, or a copy in a separate submit) bypass the level barrier
        // that orders GPU reuse, so drain the round first.
        if (buffer->reuse_pending()) {
            if (auto *pool = ActivationBufferPool::active()) {
                pool->sync_for_host();
            }
        }
        if (buffer->is_host_visible() && upload_in_place_eligible(dev)) {
            // UMA weight (see InitializerUploadScope): write straight into
            // the buffer's own mapping. Nothing on the GPU has touched it yet
            // (it was allocated by this load), and the queue submit that
            // first reads it makes host writes visible, so no copy, barrier
            // or wait is needed. The re-check of eligibility keeps any other
            // host-visible buffer on the ordered, staged path.
            char *dst = static_cast<char *>(buffer->getMappedMemory());
            if (dst == nullptr) {
                throw std::runtime_error(
                    "copyToGPUBuffer: host-visible buffer failed to map");
            }
            write_upload_payload(dst + offset, aligned, 0, src, fill);
            buffer->flushMappedRange(offset, aligned);
            toGPU();
            return;
        }
        if (!batch && aligned > VulkanStagingBufferPool::chunkSize()) {
            // Past one staging chunk: stream it through the pool chunk by
            // chunk so staging peaks at one chunk, not at the whole weight.
            // Not in batch mode: the chunked loop submits and resets the pool
            // per chunk, which would recycle the staging of copies already
            // recorded into the caller's open batch. A batched upload takes
            // one (possibly one-shot) allocation, released by the caller's
            // reset() after its wait.
            upload_buffer_chunked(cmdpool, aligned, src, fill);
            return;
        }
        auto b = stpool->allocate(aligned);
        if (!b && batch) {
            throw std::runtime_error(
                "copyToGPUBuffer: a " + std::to_string(aligned) +
                "-byte batched upload exceeds the staging per-allocation "
                "limit; upload it without a batch so it can be chunked");
        }
        if (!b) {
            // The tensor is larger than one staging range: Phi-4-style
            // tie_word_embeddings models make lm_head the [vocab, hidden]
            // weight table itself (200064x3072 fp16 = 1.23GB), which can never
            // fit a single allocation. Returning here used to leave the SSBO
            // all zeroes — the chain's last stage then produced zero logits and
            // argmax was permanently id 0, with no error reported. Chunk it
            // instead.
            upload_buffer_chunked(cmdpool, aligned, src, fill);
            return;
        }
        write_upload_payload(static_cast<char *>(b->ptr), aligned, 0, src,
                             fill);
        // The GPU copy must observe these bytes. In batch mode the caller
        // submits later — flushing at write time is still correct (every
        // flush precedes that submit).
        stpool->flush(*b);

        if (!batch) {
            cmd->begin();
        }
        buffer->copyStageBufferToBuffer(cmd->get(), b->buffer, b->offset,
                                        aligned, offset);
        buffer->readBarrier(cmd->get());
        if (batch) {
            toGPU();
            return;
        }
        cmd->end();
        cmd->submit(dev->getComputeQueue());
        cmd->wait();
        stpool->reset();
        toGPU();
    }

    // Fill dst with bytes [done, done+n) of the upload: the payload from
    // fill/src/data_, then zeroes for the vector-rounding tail past size_.
    void write_upload_payload(char *dst, size_t n, size_t done, T *src,
                              const StagingFillFn &fill) {
        const size_t have = size_ > 0 ? static_cast<size_t>(size_) : 0;
        const size_t payload = done < have ? std::min(n, have - done) : 0;
        if (payload > 0) {
            if (fill) {
                fill(dst, payload, done);
            } else {
                const char *bytes = reinterpret_cast<const char *>(
                    src ? static_cast<const void *>(src)
                        : static_cast<const void *>(data_->data()));
                memcpy(dst, bytes + done, payload);
            }
        }
        // Only the up-to-3-element tail that rounds the buffer to a vector
        // boundary is padding.
        if (n > payload) {
            memset(dst + payload, 0, n - payload);
        }
    }

    // 超过 staging pool 单次分配上限的大张量：按 pool 的上限分块，分配→拷贝→
    // 提交→等待→复位，峰值只占一个块。常规尺寸仍走 copyToGPUBuffer 的单次快速路径。
    void
    upload_buffer_chunked(const std::shared_ptr<VulkanCommandPool> &cmdpool,
                          size_t aligned, T *src,
                          const StagingFillFn &fill = nullptr) {
        auto dev = cmdpool->getVulkanDevice();
        auto stpool = cmdpool->getStagingBufferPool();
        // One chunk per staging allocation the pool will actually hand out, so
        // the two limits cannot disagree. The chunks that will not fit are
        // streamed through the same buffer one at a time, so peak staging is
        // one chunk regardless of the tensor's size.
        const size_t kChunkBytes = VulkanStagingBufferPool::chunkSize();

        std::shared_ptr<VulkanBuffer> buffer;
        size_t base_offset = 0;
        if (vkobj_->getResourceType() == ResourceType::VK_BUFFER) {
            buffer = as_vk_buffer(vkobj_);
        } else {
            auto view = std::dynamic_pointer_cast<VulkanBufferView>(vkobj_);
            buffer = view->getBuffer();
            base_offset = view->getOffset();
        }

        // Chunked uploads are weight-sized (this path only runs past the
        // staging pool's per-allocation cap), which is exactly the copy a
        // dedicated transfer engine can take off the compute queue. Decided
        // once: the transfer queue does not share the compute queue's FIFO, so
        // drain once first -- no compute work is submitted during this loop,
        // and the drain makes the WAR ordering against any earlier in-flight
        // reader unconditional.
        static const bool no_transfer =
            std::getenv("VKOP_NO_TRANSFER_QUEUE") != nullptr;
        const bool use_transfer =
            !no_transfer && dev->has_dedicated_transfer_queue() &&
            aligned >= (size_t{4} << 20);
        if (use_transfer) {
            dev->wait_all_done();
        }

        for (size_t done = 0; done < aligned; done += kChunkBytes) {
            size_t n = std::min(kChunkBytes, aligned - done);
            auto part = stpool->allocate(n);
            if (!part) {
                // Cannot happen for n <= the pool's own cap; if it does, fail
                // loudly instead of leaving the tail of the buffer unset.
                throw std::runtime_error(
                    "copyToGPUBuffer: staging allocation of " +
                    std::to_string(n) + " bytes failed (chunk " +
                    std::to_string(done) + " of " + std::to_string(aligned) +
                    ")");
            }
            write_upload_payload(static_cast<char *>(part->ptr), n, done, src,
                                 fill);
            stpool->flush(*part);
            if (use_transfer && n >= (size_t{4} << 20)) {
                if (dev->vulkan_transfer_submit([&](VkCommandBuffer cmd) {
                        buffer->copyStageBufferToBuffer(
                            cmd, part->buffer, part->offset, n,
                            base_offset + done);
                        buffer->readBarrier(cmd);
                    })) {
                    stpool->reset();
                    continue;
                }
            }
            VulkanCommandBuffer cmd(cmdpool);
            cmd.begin();
            buffer->copyStageBufferToBuffer(
                cmd.get(), part->buffer, part->offset, n, base_offset + done);
            buffer->readBarrier(cmd.get());
            cmd.end();
            cmd.submit(dev->getComputeQueue());
            cmd.wait();
            // The chunk has been consumed; rewind (the pool keeps its size).
            stpool->reset();
        }
        toGPU();
    }

    void copyBufferToCPU(const std::shared_ptr<VulkanCommandPool> &cmdpool) {

        auto dev = cmdpool->getVulkanDevice();
        VulkanCommandBuffer cmd(cmdpool);
        auto stpool =
            cmdpool
                ->getStagingBufferPool(); // When the GPU buffer holds per-row
                                          // padding (e.g. Topk fp16 odd-k,
        // where k is rounded up to even so packed fp16 writes have an even
        // out_base), the device wrote each row with stride
        // (logical_cols + gpu_row_pad_). Copy the full padded footprint back
        // and compact it into the contiguous logical layout on the host.
        int row_pad = get_gpu_row_pad();
        bool need_compact = (row_pad > 0);
        size_t copy_bytes = size_;
        int logical_cols = dims_[1];
        int rows = dims_[0];
        if (need_compact) {
            copy_bytes = static_cast<size_t>(rows) * (logical_cols + row_pad) *
                         sizeof(T);
        }

        // Empty tensor (0 elements, e.g. an int64 shape-meta slice result):
        // nothing to copy back, and the staging pool asserts size != 0.
        if (copy_bytes == 0) {
            reserveOnCPU();
            toCPU();
            return;
        }
        if constexpr (std::is_same_v<T, uint16_t>) {
            // temporarily silent during LLM numerics debug
        }

        std::shared_ptr<VulkanBuffer> buffer;
        size_t offset = 0;
        if (vkobj_->getResourceType() == ResourceType::VK_BUFFER) {
            buffer = as_vk_buffer(vkobj_);
        } else {
            auto view = std::dynamic_pointer_cast<VulkanBufferView>(vkobj_);
            buffer = view->getBuffer();
            offset = view->getOffset();
        }

        // Cross-queue ordering for a mid-graph readback. Runtime::Run() spreads
        // each level over vkop::kInflight lanes (one VkQueue per lane) and
        // orders them with timeline-semaphore waits that only exist BETWEEN op
        // command buffers. This copy buffer is a fresh command buffer with no
        // waits, submitted on queue0 — so when the producer of this tensor was
        // submitted on another lane, the copy can run before that producer's
        // dispatch finished. The host then reads whatever the recycled SSBO
        // held: for the LLM's int64 shape-meta chain (NonZero/Where ->
        // Reshape/Expand/Slice readbacks) that means garbage dims, showing up
        // as a huge/negative buffer allocation, a broadcast-shape mismatch or
        // std::length_error, ~40% of runs on a multi-queue device. Draining
        // first restores the ordering that a single-queue device gets for free
        // from per-queue FIFO. Costs nothing beyond the wait the copy already
        // needed: at readback time the only outstanding work is earlier levels.
        //
        // Draining once before the loop below is enough: every chunk's submit
        // is ordered after it by per-queue FIFO, so none of them can overtake
        // the producer either.
        if (dev->getNumComputeQueues() > 1) {
            dev->wait_all_done();
        }

        // Readback is chunked for the same reason upload is (see
        // upload_buffer_chunked): the staging pool refuses a single allocation
        // past its per-transfer cap, and a wide logits plane (q * vocab * 2
        // bytes: 1.22 GB at q=4001 / vocab=151936) is past it. The old code
        // printed "alloc failed" and returned, leaving data_ holding whatever
        // the previous copy wrote — a silent wrong answer at exactly the
        // context lengths where the caller least expects one.
        //
        // Chunk boundaries are row-aligned when the buffer carries per-row
        // padding, because the compaction below rewrites whole rows. Otherwise
        // one chunk is exactly what the pool will hand out in one allocation.
        const size_t max_chunk = VulkanStagingBufferPool::chunkSize();
        const size_t packed_stride_bytes =
            need_compact
                ? static_cast<size_t>(logical_cols + row_pad) * sizeof(T)
                : 0;
        size_t step = max_chunk;
        if (need_compact) {
            if (packed_stride_bytes > max_chunk) {
                // One padded row is already past the pool's per-transfer cap,
                // and the compaction rewrites whole rows, so a chunk boundary
                // cannot fall inside one. Refuse rather than silently returning
                // stale data (which is what the pre-chunking code did).
                throw std::runtime_error(
                    "copyBufferToCPU: a " + std::to_string(packed_stride_bytes) +
                    "-byte padded row exceeds the " +
                    std::to_string(max_chunk) +
                    "-byte staging limit; readback cannot be chunked on whole "
                    "rows");
            }
            const size_t rows_per_chunk =
                std::max<size_t>(1, max_chunk / packed_stride_bytes);
            step = rows_per_chunk * packed_stride_bytes;
        }

        for (size_t done = 0; done < copy_bytes; done += step) {
            const size_t n = std::min(step, copy_bytes - done);
            auto b = stpool->allocate(n);
            if (!b) {
                stpool->reset();
                throw std::runtime_error(
                    "copyBufferToCPU: staging allocation of " +
                    std::to_string(n) + " bytes failed (chunk " +
                    std::to_string(done) + " of " +
                    std::to_string(copy_bytes) + ")");
            }
            cmd.begin();
            buffer->copyBufferToStageBuffer(cmd.get(), b->buffer, b->offset,
                                            n, offset + done);
            cmd.end();
            cmd.submit(dev->getComputeQueue());
            // cmd.wait() is the wait this readback has always used, and it is
            // not enough: it waits on THIS copy's own binary semaphore, which
            // bounds this command buffer and says nothing about what the host
            // may read. The submit above is ordered w.r.t. earlier submits by
            // per-queue FIFO, but nothing fences the host memcpy at the end of
            // this function against work the GPU is still executing -- on a
            // single-queue device the drain above is skipped, so a small
            // readback (a 64x64 fp16 tile, tens of microseconds of GPU) can
            // finish on the host side before the copy lands, and read the
            // staging bytes as they were. That is data-dependent: a wide fp16
            // row gives the copy time to land before the host thread gets
            // there, which is why this only bit the small shapes. Drain the
            // queue, then the existing semaphore wait is redundant but
            // harmless (it is already signalled).
            dev->wait_all_done();
            cmd.wait();
            // Device->host visibility: the copy wrote through non-coherent
            // cached memory (when the pool landed there); drop stale cache
            // lines before the host reads.
            stpool->invalidate(*b);
            if (need_compact) {
                const int first_row =
                    static_cast<int>(done / packed_stride_bytes);
                const int n_rows = static_cast<int>(n / packed_stride_bytes);
                for (int r = 0; r < n_rows; ++r) {
                    std::memcpy(
                        data_->data() +
                            static_cast<size_t>(first_row + r) * logical_cols,
                        static_cast<char *>(b->ptr) +
                            static_cast<size_t>(r) * packed_stride_bytes,
                        static_cast<size_t>(logical_cols) * sizeof(T));
                }
            } else {
                std::memcpy(reinterpret_cast<char *>(data_->data()) + done,
                            b->ptr, n);
            }
            // The chunk has been consumed; rewind (the pool keeps its size).
            stpool->reset();
        }
        // Padding is consumed; drop the marker so subsequent copies use the
        // plain contiguous path.
        if (need_compact) {
            gpu_row_pad_ = 0;
        }
        toCPU();
    }
    void copyImageToCPU(const std::shared_ptr<VulkanCommandPool> &cmdpool) {
        auto img = std::dynamic_pointer_cast<VulkanImage>(vkobj_);
        auto dev = cmdpool->getVulkanDevice();
        // Same cross-queue readback ordering as copyBufferToCPU (and the
        // host-image-copy path below has no queue submit at all to order it).
        if (dev->getNumComputeQueues() > 1) {
            dev->wait_all_done();
        }

#ifdef VK_EXT_host_image_copy
        if (dev->is_support_host_image_copy()) {
            // Same async contract as copyToGPUImage: the host copy may still
            // be running when it returns, and `rgba` is a local vector read
            // immediately afterwards, so drain before it starts (no GPU work
            // may be in flight on this image) and again after it (the bytes
            // must be there before convertRGBAToTensor reads them).
            dev->wait_all_done();
            std::vector<T> rgba((img->getImageSize() / sizeof(T)));
            img->hostImageCopyToHost(rgba.data());
            dev->wait_all_done();
            convertRGBAToTensor(rgba.data());
        } else
#endif
        {
            VulkanCommandBuffer cmd(cmdpool);

            auto stpool = cmdpool->getStagingBufferPool();
            auto b = stpool->allocate(img->getImageSize());
            if (!b) {
                printf("copyImageToCPU stpool alloc failed %llu\n",
                       (unsigned long long)img->getImageSize());
                return;
            }

            cmd.begin();
            img->copyImageToBuffer(cmd.get(), b->buffer, b->offset);
            cmd.end();
            cmd.submit(dev->getComputeQueue());
            cmd.wait();
            stpool->invalidate(*b);
            convertRGBAToTensor(static_cast<T *>(b->ptr));
            stpool->reset();
        }

        toCPU();
    }

    /**
     * @brief Converts a tensor into an RGBA format suitable for Vulkan image
     * processing.
     *
     * This function assumes the tensor data is stored in a specific layout and
     * converts it into an RGBA format, where each pixel contains four channels
     * (R, G, B, A). The conversion is necessary because Vulkan images typically
     * use RGBA formats for efficient rendering and processing. The function
     * handles cases where the depth of the tensor is less than 4 by padding the
     * remaining channels with zeros.
     *
     * @tparam T The data type of the tensor elements. Size of it make be equal
     *  to getImageSize()
     *
     * @details
     * - The function first ensures that the resource type is a Vulkan image.
     * - It dynamically casts the Vulkan resource to a VulkanImage object.
     * - The tensor dimensions (batch, depth, height, width) are used to
     * calculate strides and the real dimensions required for RGBA conversion.
     * - The tensor data is rearranged into RGBA format, with padding for
     * channels beyond the tensor's depth.
     * - The resulting RGBA data is stored in a temporary vector and returned.
     *
     * @throws std::runtime_error If the Vulkan resource cannot be cast to a
     * VulkanImage.
     *
     * @note This function is designed for tensors used in Vulkan-based GPU
     * processing pipelines. The conversion ensures compatibility with Vulkan's
     * image formats and facilitates efficient GPU operations.
     * CPU packing for NCHW -> (W, H*N, arrayLayers=C4)
     */
    void convertTensorToRGBA(T *ptr, T *src = nullptr) {
        auto img = std::dynamic_pointer_cast<VulkanImage>(vkobj_);
        if (!img) {
            throw std::runtime_error(
                "Failed to cast VulkanResource to VulkanImage");
        }
        uint8_t ndim = num_dims();
        assert(ndim >= 2);
        int pre = ((ndim == 4) ? dims_[0] : 1);
        int sec = ((ndim >= 3) ? dims_[ndim - 3] : 1);
        auto batch = transpose_ ? sec : pre;
        auto chan = transpose_ ? pre : sec;
        auto height = dims_[ndim - 2];
        auto width = dims_[ndim - 1];
        int chan4 = UP_DIV(chan, 4);

        const T *input = src ? src : data_->data();

        uint32_t row_pitch = width * 4;
        uint32_t layer_stride = batch * height * row_pitch;

        for (int c4 = 0; c4 < chan4; c4++) {
            for (int n = 0; n < batch; n++) {
                for (int h = 0; h < height; h++) {
                    for (int w = 0; w < width; w++) {
                        int dst_idx_offset =
                            (pack_ ? ((n * height + h) * (width * chan4) +
                                      (w + c4 * width)) *
                                         4
                                   : (c4 * layer_stride) +
                                         ((n * height + h) * row_pitch) +
                                         (w * 4));
                        T *dst = (ptr + dst_idx_offset);
                        for (int k = 0; k < 4; k++) {
                            int c = (c4 * 4) + k;
                            if (c < chan) {
                                int offset =
                                    (transpose_
                                         ? ((c * batch * height * width) +
                                            (n * height * width) + (h * width) +
                                            w)
                                         : ((n * chan * height * width) +
                                            (c * height * width) + (h * width) +
                                            w));

                                dst[k] = input[offset];
                            } else {
                                dst[k] = T(0);
                            }
                        }
                    }
                }
            }
        }
    }

    void convertRGBAToTensor(T *ptr) {
        uint8_t ndim = num_dims();
        assert(ndim >= 2);
        int pre = ndim == 4 ? dims_[0] : 1;
        int sec = ((ndim >= 3) ? dims_[ndim - 3] : 1);
        auto batch = transpose_ ? sec : pre;
        auto chan = transpose_ ? pre : sec;
        auto height = dims_[ndim - 2];
        auto width = dims_[ndim - 1];
        int chan4 = UP_DIV(chan, 4);

        uint32_t row_pitch = width * 4 * sizeof(T);
        uint32_t layer_stride = height * batch * row_pitch;
        T *src = nullptr;
        for (int c4 = 0; c4 < chan4; ++c4) {
            for (int n = 0; n < batch; n++) {
                for (int h = 0; h < height; h++) {
                    for (int w = 0; w < width; w++) {
                        int src_bytes_offset =
                            (pack_ ? ((n * height + h) * (width * chan4) +
                                      (w + c4 * width)) *
                                         4 * sizeof(T)
                                   : (c4 * layer_stride) +
                                         ((n * height + h) * row_pitch) +
                                         (w * 4 * sizeof(T)));
                        src = reinterpret_cast<T *>(
                            reinterpret_cast<uint8_t *>(ptr) +
                            src_bytes_offset);

                        for (int k = 0; k < 4; k++) {
                            int c = (c4 * 4) + k;
                            if (c < chan) {
                                size_t offset;
                                if (transpose_) {
                                    offset = c * batch * height * width +
                                             n * height * width + h * width + w;
                                } else {
                                    offset = n * chan * height * width +
                                             c * height * width + h * width + w;
                                }
                                (*data_)[offset] = src[k];
                            }
                        }
                    }
                }
            }
        }
    }

    void resize_tensor(uint8_t old_n_dims, int old_dims[16]) {
        auto new_data = std::make_unique<std::vector<T>>(num_elements());
        // Defensive: if old data is shorter than old_dims implies (e.g. data_
        // was partially cleared), there is nothing valid to copy — start fresh.
        if (!data_ || data_->empty()) {
            data_ = std::move(new_data);
            return;
        }
        if (old_n_dims == n_dims_ && old_n_dims > 0) {
            if (n_dims_ == 1) {
                std::memcpy(new_data->data(), data_->data(),
                            std::min(old_dims[0], dims_[0]) * sizeof(T));
            } else if (n_dims_ == 2) {
                int rows = std::min(old_dims[0], dims_[0]);
                int cols = std::min(old_dims[1], dims_[1]);
                for (int i = 0; i < rows; i++) {
                    std::memcpy(&(*new_data)[i * dims_[1]],
                                &(*data_)[i * old_dims[1]], cols * sizeof(T));
                }
            } else if (n_dims_ == 3) {
                int d0 = std::min(old_dims[0], dims_[0]);
                int d1 = std::min(old_dims[1], dims_[1]);
                int d2 = std::min(old_dims[2], dims_[2]);
                for (int i = 0; i < d0; i++) {
                    for (int j = 0; j < d1; j++) {
                        std::memcpy(&(*new_data)[(i * dims_[1] * dims_[2]) +
                                                 (j * dims_[2])],
                                    &(*data_)[(i * old_dims[1] * old_dims[2]) +
                                              (j * old_dims[2])],
                                    d2 * sizeof(T));
                    }
                }
            } else if (n_dims_ == 4) {
                int d0 = std::min(old_dims[0], dims_[0]);
                int d1 = std::min(old_dims[1], dims_[1]);
                int d2 = std::min(old_dims[2], dims_[2]);
                int d3 = std::min(old_dims[3], dims_[3]);
                for (int i = 0; i < d0; i++) {
                    for (int j = 0; j < d1; j++) {
                        for (int k = 0; k < d2; k++) {
                            std::memcpy(
                                &(*new_data)[(i * dims_[1] * dims_[2] *
                                              dims_[3]) +
                                             (j * dims_[2] * dims_[3]) +
                                             (k * dims_[3])],
                                &(*data_)[(i * old_dims[1] * old_dims[2] *
                                           old_dims[3]) +
                                          (j * old_dims[2] * old_dims[3]) +
                                          (k * old_dims[3])],
                                d3 * sizeof(T));
                        }
                    }
                }
            }
        } else {
            // Rank changed (or the old rank was unrecorded): the layout is not
            // comparable, so the flat prefix is all that can be carried over.
            //
            // Clamp to what the SOURCE actually holds. `size_` is this
            // tensor's element count and may have grown past data_->size()
            // (resize() updates size_ before data_ is reallocated), and an
            // unclamped copy then reads past the source vector — a heap
            // over-read whose corrupted neighbour surfaces much later, far
            // from here. Measured: multi-turn LLM decode (each prompt resizes
            // the recycled KV tensors) segfaulted inside MatMulBuffer's
            // output resize, and the same class of overflow is what
            // reserveOnCPU/fillToCPU were already hardened against.
            memcpy(new_data->data(), data_->data(),
                   std::min<size_t>(size_, data_->size() * sizeof(T)));
        }
        data_.reset();
        data_ = std::move(new_data);
    }
};

#if !defined(_MSC_VER)
// One 128-byte cache line per tensor (Itanium ABI: Tensor<T>'s fields fill
// ITensor's tail padding). A new hot field that breaks this belongs in
// ITensor::ColdState unless it is read on every round.
static_assert(alignof(Tensor<float>) == 128, "Tensor alignment drift");
static_assert(sizeof(Tensor<float>) == 128, "Tensor no longer one cache line");
static_assert(sizeof(Tensor<uint16_t>) == 128,
              "Tensor no longer one cache line");
#endif

template <typename T>
inline std::shared_ptr<Tensor<T>>
as_tensor(const std::shared_ptr<ITensor> &ptr) {
    // Every concrete tensor in the codebase is Tensor<T>, and Tensor<T>::dtype()
    // is typeid(T): the virtual call is a cheaper discriminator than a full
    // dynamic_pointer_cast (RTTI walk + shared_ptr copy), and it is exact for
    // the only subclass that exists. Keep dynamic_pointer_cast for the miss
    // path so a future non-Tensor subclass still resolves correctly.
    if (!ptr) return nullptr;
    if (ptr->dtype() == typeid(T)) {
        return std::static_pointer_cast<Tensor<T>>(ptr);
    }
    return std::dynamic_pointer_cast<Tensor<T>>(ptr);
}

// Non-owning view of the same lookup for short-lived hot-path uses that bind
// or read the tensor right away (no shared_ptr refcount traffic). Null on a
// type mismatch, like as_tensor().
template <typename T>
inline Tensor<T> *as_tensor_ptr(const ITensor *ptr) {
    if (!ptr) return nullptr;
    if (ptr->dtype() == typeid(T)) {
        return static_cast<Tensor<T> *>(const_cast<ITensor *>(ptr));
    }
    return dynamic_cast<Tensor<T> *>(const_cast<ITensor *>(ptr));
}

} // namespace core
} // namespace vkop

#endif // CORE_TENSOR_HPP_
