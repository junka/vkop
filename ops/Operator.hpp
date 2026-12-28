// Copyright 2025 @junka
#ifndef OPS_OPERATOR_HPP_
#define OPS_OPERATOR_HPP_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/Tensor.hpp"
#include "ops/Ops.hpp"
#include "vulkan/DgcBatch.hpp"

namespace vkop {
namespace core {
class ShaderArchive;
}
class VulkanBuffer;
namespace ops {

// VKOP_HOST_SHAPE evaluates the int64 shape/metadata chain entirely on the
// host instead of via GPU shaders whose outputs must be read back to the CPU
// by downstream shape-consuming ops (Reshape/Expand/Mul/Cast). The chain is
// derived purely from tensor shape metadata + int64 constants — no hidden
// state — so host evaluation is exact. Producers mark their int64 outputs
// host-authoritative (Tensor::set_host_authoritative) so a downstream
// copyToCPU returns the already-correct host bytes with no GPU round trip;
// the bytes are still mirrored to the GPU via copyToGPUDeferred for GPU
// consumers. On by default; VKOP_HOST_SHAPE=0 restores the GPU-shader baseline
// for A/B comparison.
inline bool host_shape_enabled() {
    static const bool enabled = [] {
        const char *env = std::getenv("VKOP_HOST_SHAPE");
        return env == nullptr || env[0] != '0';
    }();
    return enabled;
}

class Operator {
  public:
    // Ops take no shader symbol: their primary SPIR-V is resolved from the
    // archive the .vkopbin carries, keyed by shader_key_for(type_,
    // uses_buffer_backend(), fp16_) — see set_runtime_device. Only ops with
    // secondary pipelines (Matmul/Conv2d) ever name a key themselves.
    explicit Operator(OpType type, const std::vector<VkDescriptorType> &types,
                      size_t pc_size = 0, int fp16 = 0)
        : type_(type), pc_size_(pc_size), types_(std::move(types)),
          fp16_(fp16) {
        assert(pc_size_ <= 128);
        instance_count_.fetch_add(1);

        objs_.reserve(types_.size());
        writes_.resize(types_.size());
    }

    // Pin the compute pipeline's subgroup size. Set to the device's reported
    // subgroup size before set_runtime_device() for shaders that hard-assume a
    // fixed numSubgroups (e.g. softmax.comp's cross-subgroup reduce).
    virtual void set_required_subgroup_size(uint32_t size) {
        required_subgroup_size_ = size;
    }

    virtual ~Operator() {
        for (auto &m_d : m_ds_) {
            if (m_d)
                pipeline_->freeDescriptorSets(m_d);
        }
        if (bda_ds_ != VK_NULL_HANDLE && bda_pipeline_) {
            bda_pipeline_->freeDescriptorSets(bda_ds_);
            bda_ds_ = VK_NULL_HANDLE;
        }
        // Do NOT reset dummy_buffer_ / dummy_bufferview_ here. They are static
        // shared_ptrs owned by VulkanDevice, and resetting them while other
        // Operator instances are still alive leaves those instances holding a
        // dangling reference -- see issue ~Operator free invalid pointer. The
        // no-op deleter installed in init_dummy() (below) ensures nothing
        // actually gets freed, so we just let the shared_ptrs naturally leak
        // on process exit instead of crash on exit.
        (void)instance_count_.fetch_sub(1);
        m_cmdpool_ = nullptr;
        m_dev_ = nullptr;
    };
    Operator(const Operator &) = delete;
    Operator &operator=(const Operator &) = delete;
    Operator(Operator &&) = delete;
    Operator &operator=(Operator &&) = delete;

    // Replace the SPIR-V this op builds its pipeline from, called by the
    // Runtime after create_from_type() and before set_runtime_device().
    // libvkop links in no shader bytes of its own: the model's .vkopbin is the
    // only source, and this is how its per-op entry reaches the op. Passing
    // nullptr leaves whatever the op resolved for itself alone (used when the
    // archive does not have an entry for this op — e.g. an int64 shape-meta
    // path that reaches the archive by a different key).
    //
    // `spv_len == 0` is the "no shader" sentinel (a PimplFacade shell whose
    // impl_ owns the real pipeline). Both fields are updated together so a
    // caller can't leave spv_ and spv_len_ in disagreeing states.
    virtual void override_spv(const uint32_t *spv, uint32_t spv_len) {
        if (!spv || spv_len == 0) {
            return;
        }
        spv_ = reinterpret_cast<uint8_t *>(const_cast<uint32_t *>(spv));
        spv_len_ = spv_len;
    }

    // Ops whose set_runtime_device override builds secondary pipelines
    // (Matmul's coop/pack/coop_i8, Conv2d's pack) call this to reach the
    // archive from inside those builds. Runtime calls set_shader_archive()
    // immediately after create_from_type(), before any override_spv() or
    // set_runtime_device(), so an archive is available whenever the op needs
    // one. Null means the op was built with no model behind it; it then falls
    // back to ShaderArchive::process_default(), which only the dev binaries
    // install.
    virtual void set_shader_archive(const vkop::core::ShaderArchive *archive) {
        shader_archive_ = archive;
    }

    virtual void
    set_runtime_device(const std::shared_ptr<VulkanDevice> &dev,
                       const std::shared_ptr<VulkanCommandPool> &cmdpool,
                       VkPipelineCache cache = VK_NULL_HANDLE) {
        // A device that failed the image-format probe (VulkanDevice::
        // is_support_images() false, e.g. the Alibaba PPU) cannot back any of
        // this op type's image resources. Fail here, by name, instead of
        // letting as_input_image()/as_output_image() create a VkImage the
        // device cannot use -- and never silently swap in the buffer impl: the
        // tensors this op was handed were built for the image packing.
        if (dev && !uses_buffer_backend() && !dev->is_support_images()) {
            throw std::runtime_error(
                "vkop: " +
                (name_.empty() ? std::string(convert_optype_to_string(type_))
                               : name_) +
                " is an image-backend operator, but this device has no image "
                "support (" +
                (dev->image_unsupported_reason().empty()
                     ? std::string("images disabled")
                     : dev->image_unsupported_reason()) +
                "). Load/convert the model for the buffer backend "
                "(Runtime::set_backend_buffer(true), onnx2vkop "
                "--target-backend buffer).");
        }
        m_dev_ = dev;
        m_cmdpool_ = cmdpool;
        // Kept for the pipelines an op builds lazily on its first dispatch of
        // a new shape (MatMul's split-K / SwiGLU-fold / WIDE modules). Built
        // without it, every MatMul instance re-ran MoltenVK's SPIR-V -> MSL
        // conversion for the same module: 317 creates, ~725 ms of the first
        // prefill on Qwen3-VL-2B. Through the runtime's cache the conversion
        // is shared by key, and persisted with VK_PIPELINE_CACHE=1.
        pipeline_cache_ = cache;
        // Nothing supplied this op's shader yet: Runtime swaps archive bytes in
        // via override_spv() before calling this for ops it builds from a model
        // file, and ops built straight through create_from_type() (unit-test
        // fixtures, example drivers) never get that call. Resolve this op's own
        // key against whatever archive is reachable, and throw a named error if
        // that fails rather than letting pipeline_ stay null and every later
        // submit() crash on pipeline_->allocDescriptorSets(). A host-only op
        // (Shape, SqueezeUnsqueeze) has no key and legitimately builds none.
        if (spv_len_ == 0) {
            resolve_primary_spv();
        }
        if (spv_len_ > 0 && spv_) {
            bool use_uab = update_after_bind_ &&
                           m_dev_->is_support_descriptor_update_after_bind();
            pipeline_ = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(), types_, pc_size_,
                reinterpret_cast<const uint32_t *>(spv_), spv_len_, use_uab,
                required_subgroup_size_, cache);
            for (auto &ds : m_ds_) {
                ds = pipeline_->allocDescriptorSets();
            }
            // Optional second pipeline: the same op dispatched through
            // VkDeviceAddress values. Failure is non-fatal by design — the
            // descriptor pipeline above is the fallback.
            try_build_bda_pipeline(cache);
        }
        if (!dummy_buffer_) {
            // Use `new` + no-op deleter so the shared_ptr refcount controls
            // lifetime without ever actually deleting the underlying object.
            // A make_shared<> intermediate would delete the object when that
            // local goes out of scope, leaving a dangling pointer in the
            // static member -- the exact UAF this is here to fix.
            //
            // This buffer is deliberately NOT gated on is_support_images():
            // the buffer-backend ops (Conv1d/Softmax/Attention/Gemm/Expand/
            // EmbeddingForward/Nms) bind it as a placeholder SSBO, and it is
            // created with plain buffer usage, which a compute-only device
            // (the PPU ICD) accepts. Only the texel VIEW below needs format
            // feature bits.
            dummy_buffer_ = std::shared_ptr<VulkanBuffer>(
                new VulkanBuffer(
                    m_dev_, 16, UNIFORM | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
                [](VulkanBuffer *) {});
            assert(dummy_buffer_);
        }
        // The placeholder texel view is created only where it can exist. A
        // VkBufferView needs the format's bufferFeatures to carry
        // sampled-image|storage-texel-buffer, and vkCreateBufferView is
        // refused outright by a device that has none -- which used to abort
        // EVERY operator's construction, including the pure buffer-backend
        // ones that never touch a texel buffer. is_support_images() is the
        // right predicate: its probe rejects exactly those devices on that
        // same bufferFeatures check before it looks at image tiling (see
        // VulkanDevice::checkImageFormatSupport), so false means either "no
        // image backend" or "no texel buffers", and the view's only consumers
        // are image-backend ops (Conv2dImage's bias/scale slots). Those ops
        // are refused by name at the top of set_runtime_device on such a
        // device, so a null view is unreachable from a dispatch; see
        // dummy_bufferview_or_throw() for the guard at the use site.
        if (!dummy_bufferview_ && m_dev_ && m_dev_->is_support_images()) {
            dummy_bufferview_ = std::shared_ptr<VulkanBufferView>(
                new VulkanBufferView(
                    m_dev_, dummy_buffer_,
                    VK_FORMAT_R32G32B32A32_SFLOAT, 16, 0),
                [](VulkanBufferView *) {});
            assert(dummy_bufferview_);
        }
    }

    virtual void setAttribute(
        const std::unordered_map<std::string, std::string> &attributes) {
        if (!attributes.empty()) {
            for (const auto &attr : attributes) {
                std::cout << "attribute " << attr.first << ": " << attr.second
                          << " in operator." << std::endl;
            }
        }
    }
    template <typename T>
    std::vector<T> parse_attr_list(const std::string &str) {
        std::vector<T> result;
        if (str.front() == '[' && str.back() == ']') {
            std::string content = str.substr(1, str.size() - 2);
            size_t comma_count = 0;
            for (char c : content) {
                if (c == ',')
                    ++comma_count;
            }
            size_t estimated_size = comma_count + 1;
            result.reserve(estimated_size);
            std::stringstream ss(content);
            std::string item;
            while (std::getline(ss, item, ',')) {
                try {
                    if (std::is_same<T, float>::value) {
                        result.emplace_back(std::stof(item));
                    } else {
                        result.emplace_back(std::stol(item));
                    }
                } catch (const std::invalid_argument &e) {
                    throw std::runtime_error(
                        "Invalid number in attribute list: " + item + " :" +
                        e.what());
                } catch (const std::out_of_range &e) {
                    throw std::runtime_error(
                        "Number out of range in attribute list: " + item +
                        " :" + e.what());
                }
            }
        }
        return result;
    }

    virtual OpType get_type() { return type_; }

    // Diagnostics only: true when this op built its device-address pipeline.
    // Dispatch still chooses per call (buffer capability/alignment), so this
    // says "the variant is available", not "the last call used it".
    virtual bool bda_pipeline_ready() const {
        return bda_pipeline_ != nullptr;
    }
    // True once a dispatch actually went through submit_bda (diagnostics).
    virtual bool bda_dispatched() const { return bda_dispatched_; }

    // Release DGC preprocess regions / token slots after the commands recorded
    // through this op have completed on the device. Runtime calls this once
    // per round (after its tail waits) and at phase-boundary invalidation.
    virtual void retire_dgc() {
#ifdef VK_EXT_device_generated_commands
        if (dgc_submitter_) {
            dgc_submitter_->retire();
        }
#endif
    }

    // Which backend this instance actually implements. The PIMPL façades pick
    // image/buffer at construction and a request for a missing backend falls
    // back silently to the other one, so callers (tests) cannot infer it from
    // the flag they passed — they have to ask the constructed op.
    virtual bool uses_buffer_backend() const { return false; }

    // Record-once-replay control (cuda-graph-style). The Runtime enables this
    // for the LLM decode loop; see onExecute for the state machine. An op is
    // FRESH until its first onExecute stores a fingerprint and flips it to
    // CACHED; thereafter onExecute skips recording and reuses the kept cmd.
    // force_refresh() drops back to FRESH so the next onExecute re-records
    // (used when the Runtime detects an input shape change for this op).
    virtual void enable_replay(bool v) { replay_enabled_ = v; }
    virtual bool replay_cached() const {
        return replay_state_ == ReplayState::CACHED;
    }
    virtual void force_replay_refresh() {
        replay_state_ = ReplayState::FRESH;
        fp_stored_.clear();
    }

    // PassFingerprint 需要在 public, 因为 Runtime 侧的 segment replay 要
    // 引用它 (segment_fp_stored_ 存的就是 vector<PassFingerprint>). 原本在
    // protected 里只有 Operator 内部能用, 移到 public 不影响现有 protected
    // 成员的访问 (class 默认 public 已经可以访问 protected).
    struct PassFingerprint {
        std::vector<uint8_t> pc;
        int w = 0, h = 0, layers = 0;
        std::vector<uint64_t>
            handles; // VkBuffer/VkImage handles, in binding order
        bool operator==(const PassFingerprint &o) const {
            return pc == o.pc && w == o.w && h == o.h && layers == o.layers &&
                   handles == o.handles;
        }
    };

    // Segment replay 用: 取回本轮 onExecute 收集到的 fp_passes_ 聚合.
    // graph_cmd_ 路径下 record_fingerprint 依然会填充 fp_passes_ (在 submit /
    // dispatch 调用点无条件触发), 所以调用此方法取到的就是段 replay
    // 比对所需的数据. graph_mode 关 / replay 关 / 非 graph 路径时也安全.
    virtual const std::vector<PassFingerprint> &current_fingerprint() const {
        return fp_passes_;
    }

    // --- Segment replay: 结构门控 ----------------------------------------
    //
    // 段 replay 会跳过该段所有 op 的 onExecute/execute, 而有些 op 的副作用
    // 发生在**宿主侧**——不录制在 command buffer 里, 一旦跳过就会让 GPU
    // 读到旧内容. 典型例子:
    //   - MatMul down_act 路径: scratch_da_->getMappedMemory() 直接写
    //     HOST_VISIBLE|HOST_COHERENT buffer 里的 KS_HDR + slice table, 不
    //     走 vkCmdXxx.
    //   - Range/Reshape/Squeeze/Expand/Gather/Equal/Where/Cast/Concat/
    //     NonZero/Transpose/Slice/Split/Shape: host-shape 模式下
    //     copyToCPU + fillToCPU + copyToGPUDeferred.
    //   - Attention: copyToCPU 回读 kv_cache ring_head.
    //   - Expand: 同步 copyToGPU(m_cmdpool_) 直接 staging 上传.
    //
    // 这类 op 所在的 segment **一律不可 replay**. 默认 false (无副作用),
    // 只在真正有宿主侧写操作的 op override 返回 true. 判定只看节点类型,
    // 不看内容.
    virtual bool has_host_side_effects() const { return false; }

    // True when the op's LAST execute() made its output a pure ALIAS of an
    // existing buffer instead of writing to it (Reshape/Squeeze/Unsqueeze
    // always do; Transpose does only when its perm is a flat identity, and
    // gathers for real otherwise).
    //
    // Runtime::Run uses this at the write site: an output that was aliased out
    // needs its ";last writer" tracked, because the shape pool recycles tensor
    // objects by shape and can hand a still-read buffer to an unrelated node.
    // A TYPE-level answer is wrong for Transpose — calling it a view
    // unconditionally would skip the guard on the rounds it genuinely writes.
    //
    // Why it matters for replay (measured): Transpose's aliasing round used to
    // be misclassified as a write, so the runtime stamped it as the buffer's
    // writer, stealing the producer's identity. The producer then dropped and
    // reallocated its own output every round (the guard saw "aliased out and
    // written by someone else"), and every consumer downstream — Transpose,
    // Reshape, o_proj, one chain per layer — missed replay on a moved input.
    // Reporting the alias correctly took replay from 266/384 to 350/384.
    virtual bool did_alias_output_last_round() const {
        return alias_output_last_round_;
    }
    virtual void set_did_alias_output_last_round(bool v) {
        alias_output_last_round_ = v;
    }

    // True when the op's LAST execute() actually did host-side work that a
    // replay would skip -- the INSTANCE answer, not the type answer.
    //
    // Segment replay needs this distinction. `has_host_side_effects()` says a
    // type CAN touch the host; for Transpose that is only an int64 payload (the
    // CPU permute), for Reshape only a readback that changed the target, for
    // MatMul only a split-K control header that actually changed. Gating on
    // the type
    // marked every segment dynamic: measured 296 of 384 segments re-recording,
    // with submit rising 0.1 -> 3.3 ms/round and the round going 20.1 -> 34.7
    // ms. Ops that can skip their host work set this to false on the rounds
    // they do; the runtime then treats the segment as replayable.
    //
    // Defaults to the type answer so an op that has not been taught the
    // distinction keeps the conservative behaviour.
    virtual bool did_host_work_last_round() const {
        // Start conservative: an op that never reports anything keeps the type
        // answer, so nothing silently becomes replayable.
        return host_work_observed_ ? host_work_last_round_
                                   : has_host_side_effects();
    }
    void set_did_host_work_last_round(bool v) {
        host_work_last_round_ = v;
        host_work_observed_ = true;
    }

    // True when this op's RECORDED COMMAND BUFFER changes between rounds even
    // though its input buffers do not move -- i.e. something it bakes into the
    // recording is derived from a per-round host value.
    //
    // This is the only reason a segment cannot be replayed once buffer identity
    // is stable. Attention is the canonical case: its push constant carries
    // kv_len / kv_past, which grow by one every decode step, so the recorded
    // dispatch and its pc are wrong for the next round. Replaying it silently
    // freezes the KV cache (measured: with the gate bypassed the decode loop
    // emitted "capital capital capital ..." and past_len stopped growing).
    //
    // Distinct from has_host_side_effects(), which is about host-side work
    // skipped by the replay; this one is about the recording itself going
    // stale. Both make a segment unreplayable, but they are answered by
    // different op types and only this one is a correctness hazard that no
    // fingerprint over buffer handles can catch.
    virtual bool recording_changes_per_round() const { return false; }

    // Per-round values that must reach the DEVICE even on a replayed segment.
    //
    // A hit segment skips onExecute entirely, so anything an op used to write
    // from inside execute() (Attention's kv_len / kv_past parameter SSBO and
    // the indirect dispatch command in it) would stop being refreshed the
    // moment its segment started replaying — the replay would re-run a
    // dispatch whose grid and parameters describe an older round. The runtime
    // calls this on every op of every level, hit or not, right before the
    // level is submitted.
    //
    // It receives the node's live tensors because that is where a hit path can
    // recover this round's values from: the inputs' SHAPES are already updated
    // by the per-level reshape_view pre-pass, so e.g. Attention can re-derive
    // kv_past from the cache's shape without any host readback.
    //
    // The buffer it writes is host-mapped, so this needs no command buffer:
    // the recorded segment is re-submitted as-is and the only thing that
    // changes between rounds is the buffer's contents. Returning true means
    // "I refreshed something".
    virtual bool refresh_dynamic_params(
        const std::vector<std::shared_ptr<core::ITensor>> & /*inputs*/,
        const std::vector<std::shared_ptr<core::ITensor>> & /*outputs*/) {
        return false;
    }

    // Drop any cached shape-input readback (option C: converter static
    // annotation). Called by Runtime across a phase boundary (prefill→decode)
    // where, even for value_dynamic=false shape tensors, the resolved dim[]
    // could differ. Default no-op; only shape-consuming ops (Reshape) override.
    virtual void invalidate_shape_cache() {}

    // Per-position state history, for speculative decoding on models with a
    // carried state (Qwen3.5's LinearAttention / Conv1d). While enabled, a
    // stateful op also keeps the state after each of the first seq-1 tokens
    // of its last round (the state after all seq tokens is its state_out as
    // before), so a verify round whose later tokens are rejected can resume
    // from the state after the accepted prefix. Default: unsupported.
    virtual void set_state_history(bool on) { (void)on; }
    // Longest round that records a history (a verify round, never a prefill).
    static constexpr int kMaxHistSeq = 64;
    // When (state_buf, state_off) -- a root VkBuffer and byte offset -- is
    // where this op wrote its state output, and 1 <= keep < seq of the last
    // round: the window holding the state after `keep` tokens. False otherwise
    // (not this op, history off, or an older shader without it). Matched by
    // storage, not tensor identity: the graph output can be a zero-copy view
    // (Reshape/Unsqueeze) of the op's own output tensor.
    virtual bool state_history_window(VkBuffer state_buf, VkDeviceSize state_off,
                                      int keep,
                                      std::shared_ptr<VulkanBuffer> &buf,
                                      VkDeviceSize &offset,
                                      VkDeviceSize &bytes) const {
        (void)state_buf; (void)state_off; (void)keep; (void)buf; (void)offset;
        (void)bytes;
        return false;
    }

    // GPU submit-side profiling (VKOP_SUBMIT_PROF). The Runtime assigns each
    // op a pair of timestamp-query indices (base, base+1) in a shared pool;
    // onExecute writes a TOP_OF_PIPE timestamp right after begin() and a
    // BOTTOM_OF_PIPE timestamp right before end(), so the delta (×
    // timestampPeriod) is this op's GPU execution time. No-op when pool is
    // null. CACHED-replay ops keep their recorded timestamps (the recording
    // from the round that earned CACHED carries them) and re-emit them on
    // re-submission. Forwarded by PimplFacade to the impl.
    virtual void set_prof_query(VkQueryPool pool, uint32_t base) {
        prof_query_pool_ = pool;
        prof_query_base_ = base;
    }

    // Print the recorded replay fingerprint to stdout (one line per
    // submit()). The fingerprint is exactly what the cache compares to decide
    // CACHED -- pc bytes, dispatch dims, bound handles -- so it is a direct,
    // Vulkan-layer-free readout of WHICH KERNEL RAN and with what geometry.
    // Two passes at dispatch (n/32, m) are the coopmat MMA + pack; one pass at
    // (n/4, m) is the 4-column ksplit GEMV; (n/64, ceil(m/64)) is tiled. Call
    // it right after onExecute (the list is cleared at the top of the next
    // one) or after a CACHED round (the list is empty then, by design).
    // Virtual so a PIMPL façade op forwards these to its impl_ -- the façade
    // never dispatches, so its own fp_passes_ stays permanently empty.
    virtual void dump_fingerprint() const {
        printf("fingerprint: %zu submit(s)\n", fp_passes_.size());
        for (size_t i = 0; i < fp_passes_.size(); ++i) {
            const auto &p = fp_passes_[i];
            printf("  [%zu] w=%d h=%d z=%d pc=%zuB\n", i, p.w, p.h, p.layers,
                   p.pc.size());
        }
    }

    // These members are the public API the runtime/tests drive. They are
    // virtual so a PIMPL façade op can forward each to its image/buffer
    // impl (which owns the real pipeline/command-buffer state).
    virtual std::shared_ptr<VulkanCommandBuffer> get_record() { return m_cmd_; }

    // Graph-submit mode (VKOP_GRAPH_SUBMIT). The Runtime records every level's
    // ops into ONE shared command buffer so ~980 per-level vkQueueSubmit calls
    // collapse into a handful. While a non-null graph cmd is set, onExecute
    // records into it (borrowed — the Runtime owns begin/end/submit) and the
    // per-op replay cache is bypassed, since a shared recording target cannot
    // be cached per op. Passing nullptr restores the normal per-op path.
    virtual void
    set_graph_cmd(const std::shared_ptr<VulkanCommandBuffer> &cmd) {
        graph_cmd_ = cmd;
    }

    // Repoint the recording target mid-onExecute. The Runtime's readback hook
    // (VulkanCommandBuffer::pre_readback_hook) closes the open segment right
    // before an op does a synchronous GPU->CPU readback, then calls this so the
    // remainder of the op's recording lands in the freshly opened segment.
    virtual void
    repoint_graph_cmd(const std::shared_ptr<VulkanCommandBuffer> &cmd) {
        graph_cmd_ = cmd;
        m_cmd_ = cmd;
    }

    virtual void
    onExecute(const std::vector<std::shared_ptr<core::ITensor>> &inputs,
              const std::vector<std::shared_ptr<core::ITensor>> &outputs,
              int id); // defined below the class: its body is long enough that
                       // gcc declines to emit a weak copy for every TU that
                       // includes this header (see the definition for why)

    virtual void enable_trace() { trace_ = true; }
    virtual void disable_trace() { trace_ = false; }

    // Drop the bindings this op recorded, so a buffer it no longer needs can
    // be reused by later levels of the same round. The commands may still be
    // pending on the GPU: a resource this op was the last owner of is moved
    // into `keep_alive` (released by the caller after the round's wait)
    // instead of being destroyed here.
    virtual void release_recorded_bindings(
        std::vector<std::shared_ptr<VulkanResource>> &keep_alive) {
        for (auto &obj : objs_) {
            if (!obj || obj.use_count() != 1) continue;
            // Destroying a borrowed sub-range view frees nothing while its
            // parent has another owner; parking it would pin the parent (a
            // pool buffer) for the rest of the round.
            auto *view = dynamic_cast<VulkanBuffer *>(obj.get());
            if (view && view->is_view_range() &&
                view->parent().use_count() > 2) // view + the copy parent() made
                continue;
            keep_alive.push_back(std::move(obj));
        }
        objs_.clear();
    }

    virtual void set_name(const std::string &name) { name_ = name; }
    virtual const std::string &get_name() const { return name_; }

    // Per-input "value_dynamic" annotation (converter-side: whether this
    // input's ELEMENT VALUES vary across decode rounds — e.g. a shape tensor
    // derived from kv_len is value_dynamic=true; a folded Constant shape is
    // false). The runtime sets this before onExecute for shape-consuming ops
    // (Reshape inputs[1]) so they can cache readback results across rounds and
    // skip the per-round copyToCPU stall. Default no-op: only ops that read a
    // shape input need override it. See core/runtime.cpp
    // node_input_value_dynamic_.
    virtual void set_input_value_dynamic(const std::vector<bool> &vd) {
        (void)vd;
    }

    // Phase 4-r2 shape-chain host-ification: the runtime evaluates the
    // converter's `vkop_host_shape` term list from LIVE tensor metadata each
    // round and pushes the resulting target dims here, right before
    // onExecute. The Reshape then has NO inputs[1] (single-input form — the
    // converter deleted the int64 Shape/Gather/Concat chain) and takes its
    // target shape from this call instead. Default no-op; only ops that
    // consume a shape input override it.
    virtual void set_host_target_shape(const std::vector<int> &dims) {
        (void)dims;
    }

    // The placeholder texel-buffer view, for IMAGE-backend slots that stay
    // unbound (Conv2dImage's absent bias / absent per-channel scale). It is
    // null on a device with no texel-buffer/format support, where creating it
    // would have thrown out of set_runtime_device -- see the creation site.
    // Requesting it there is a bug in the caller, not a degraded mode: the
    // op's shader is an image kernel and the device cannot run it, so say that
    // by name instead of letting a null shared_ptr reach the descriptor write.
    std::shared_ptr<VulkanBufferView> dummy_bufferview_or_throw() const {
        if (!dummy_bufferview_) {
            throw std::runtime_error(
                "vkop: " +
                (name_.empty() ? std::string(convert_optype_to_string(type_))
                               : name_) +
                " needs the placeholder texel-buffer view, but this device "
                "has no texel-buffer/format support (" +
                (m_dev_ && !m_dev_->image_unsupported_reason().empty()
                     ? m_dev_->image_unsupported_reason()
                     : std::string("images disabled")) +
                "). This is an image-backend operator; load the model for "
                "the buffer backend instead.");
        }
        return dummy_bufferview_;
    }

    static std::shared_ptr<VulkanBuffer> dummy_buffer_;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    // passDescriptorSet() cache and the pipeline whose pool it came from.
    std::vector<VkDescriptorSet> pass_ds_cache_;
    const VulkanPipeline *pass_ds_owner_ = nullptr;
    static std::shared_ptr<VulkanBufferView> dummy_bufferview_;
    static std::atomic<int> instance_count_;
    static std::atomic<long>
        replay_total_hits_; // onExecute CACHED-return count

  public:
    // Read-only view of the passes recorded by the last onExecute: one entry
    // per submit() call, carrying the pc bytes, the dispatch dims and the bound
    // resource handles. The replay cache compares these to decide CACHED, so
    // they are exactly "what ran" for a recording -- which makes them the only
    // reliable way for a harness to identify the kernel without a Vulkan debug
    // layer or a per-shader marker (/tmp/bench_tc.cpp).
    struct PassInfo {
        std::vector<uint8_t> pc;
        int w = 0, h = 0, layers = 0;
    };
    virtual std::vector<PassInfo> recorded_passes() const {
        std::vector<PassInfo> out;
        out.reserve(fp_passes_.size());
        for (const auto &p : fp_passes_) {
            out.push_back(PassInfo{p.pc, p.w, p.h, p.layers});
        }
        return out;
    }

    // Which kernel route the op took on the last RECORDING round, as a short
    // tag ("coopmat", "ksplit_wide512", "tiled", ...), plus the shape contract
    // it was chosen from. Only Matmul fills this in; everything else stays
    // empty. It is a member rather than a printf at the dispatch site because
    // execute() is not called on a CACHED replay round (Operator.cpp), so a
    // print there would go silent after warmup -- exactly when a profiling run
    // wants the readout. Runtime prints it once per op per round behind
    // VKOP_MATMUL_ROUTE.
    virtual std::string route_tag() const { return std::string(); }
    virtual std::string route_info() const { return std::string(); }

    // Debug observation for the indirect-dispatch pre-pass (VKOP_INDIRECT_
    // DEBUG): read back the 16 B VkDispatchIndirectCommand the op's
    // dispatch_from_shape pre-pass wrote into its dedicated indirect buffer,
    // so a test/driver can verify the dispatch grid really came from the GPU.
    // Must be called after the recorded commands were submitted AND completed
    // (it records its own one-shot copy+submit). Empty for ops without a
    // pre-pass. Explicit synchronous readback — the hot path never does this.
    virtual std::vector<uint32_t> debug_indirect_grid() { return {}; }

  protected:
    std::shared_ptr<VulkanDevice> m_dev_;
    std::shared_ptr<VulkanCommandPool> m_cmdpool_;
    std::shared_ptr<VulkanCommandBuffer> m_cmd_ = nullptr;
    // Non-null only in graph-submit mode; borrowed from the Runtime (see
    // set_graph_cmd). When set, onExecute records into it instead of m_cmd_.
    std::shared_ptr<VulkanCommandBuffer> graph_cmd_ = nullptr;

    std::unique_ptr<VulkanPipeline> pipeline_;
    VkDescriptorSet m_ds_[vkop::kInflight] = {nullptr};
    std::vector<VkWriteDescriptorSet> writes_;
    std::vector<VkDescriptorBufferInfo> buffer_infos_;
    std::vector<VkDescriptorImageInfo> image_infos_;
    int m_id_;
    OpType type_;
    size_t pc_size_ = 0;
    uint8_t *spv_ = nullptr;
    uint32_t spv_len_ = 0;
    // When Runtime loaded a vkop_shaders.bin archive, this points at it so
    // ops with secondary pipelines (Matmul/Conv2d) can consult it inside
    // their set_runtime_device overrides. Null otherwise.
    const vkop::core::ShaderArchive *shader_archive_ = nullptr;
    bool update_after_bind_ = false;
    bool trace_ = false;
    std::string name_;
    uint32_t required_subgroup_size_ = 0;

    // Secondary-pipeline helper for ops like Matmul/Conv2d that build more
    // than one VulkanPipeline inside their set_runtime_device override, and so
    // name a variant key the op's primary lookup does not cover. Runtime's
    // post-construct override_spv() can only reach the op's primary spv_; these
    // extra pipelines need to consult the archive directly. Returns the mapped
    // blob range for `key`, or throws a missing-variant error naming it: there
    // is no fallback, because libvkop links in no SPIR-V of its own.
    std::pair<const uint32_t *, uint32_t>
    resolve_spv(const std::string &key) const;

    // Non-throwing probe for the same lookup: does the reachable archive carry
    // `key`? Capability-like secondary paths (Cast's int64 twin) consult this
    // BEFORE building, so an archive exported before the twin existed falls
    // back to the op's host path instead of dying on a missing variant.
    bool archive_has_spv(const std::string &key) const;

    // Recovery of this op's PRIMARY shader when nothing supplied one: looks up
    // shader_key_for(type_, uses_buffer_backend(), fp16_) on the op's own
    // archive pointer, or on ShaderArchive::process_default() when Runtime
    // never set one, and feeds the result through override_spv(). An empty key
    // means a host-only op (Shape, SqueezeUnsqueeze) and returns quietly;
    // otherwise a miss throws the named "carries no built-in shaders …
    // reconvert" error. Lives in Operator.cpp: it needs ShaderKeys.hpp and the
    // complete ShaderArchive type, both of which the header avoids.
    void resolve_primary_spv();

    // we should release objs_ here, since for some intermediate tensor, we will
    // release them in the end of the execution.
    std::vector<std::shared_ptr<VulkanResource>> objs_;
    std::vector<VkDescriptorType> types_;
    int fp16_ = 0; // 0: fp32, 1: fp16

    // Which fp16 STORAGE layout the shader build indexes, for the ops that ship
    // both (<key>_fp16 native half arrays vs <key>_fp16_packed two-halves-per-
    // word). Read from VKOP_FP16_PACKED, a comma-separated op list, so the two
    // can be measured against each other without a rebuild. Default is native:
    // one element per array slot, no pack/unpack pair per access.
    bool fp16_packed_ = false;
    void resolve_fp16_layout() {
        fp16_packed_ = false;
        const char *env = std::getenv("VKOP_FP16_PACKED");
        if (!env || !*env) {
            return;
        }
        const std::string me = convert_optype_to_string(type_);
        std::string list(env);
        size_t pos = 0;
        while (pos <= list.size()) {
            const size_t comma = list.find(',', pos);
            const std::string tok = list.substr(
                pos, comma == std::string::npos ? std::string::npos
                                                : comma - pos);
            if (!tok.empty() && tok == me) {
                fp16_packed_ = true;
                return;
            }
            if (comma == std::string::npos) {
                break;
            }
            pos = comma + 1;
        }
    }

    // --- Record-once-replay (cuda-graph-style) ---------------------------
    // The LLM decode loop calls Run() every round with q_len=1; past_kv grows
    // by one token per round but, for INVARIANT ops (weight Gemms, RMSNorm,
    // elementwise on fixed-shape tensors), the push-constant bytes, dispatch
    // dimensions, and bound buffer handles are identical every round. Such an
    // op's recorded command buffer can be replayed verbatim — skipping the
    // ~0.5ms onExecute re-record that dominates the ~1.8s/round bottleneck
    // (3270 ops × re-record = 1771ms; see KV_INPLACE_PLAN.md Step 4).
    //
    // State machine (per op, keyed by m_id_/inflight lane):
    //   FRESH  : first recording. onExecute records normally; each submit()
    //            call appends a PassFingerprint. At onExecute end the op is
    //            marked CACHED and the cmd buffer is kept (NOT reset at Run()
    //            end) with SIMULTANEOUS_USE so it can be re-submitted.
    //   CACHED : a later round. onExecute builds a NEW fingerprint and
    //            compares to the stored one. Match  -> REPLAY (skip recording,
    //            reuse m_cmd_). Mismatch -> the op is dynamic for this round;
    //            re-record (REFRESH) and update the stored fingerprint.
    //
    // A fingerprint covers everything submit() records: pc bytes, dispatch
    // (w,h,layers), and the VkBuffer/VkImage handle of every bound resource
    // (handle, not contents — preallocated KV buffers keep a stable handle
    // across rounds even as their contents change). Buffer *contents* changing
    // is fine (the shader reads whatever is in the buffer at submit time); only
    // a handle/shape/dispatch change forces a re-record. PassFingerprint
    // struct 已移至 public 区域 (Runtime 侧 segment replay 需引用).
    std::vector<PassFingerprint> fp_passes_; // accumulated during one onExecute
    std::vector<PassFingerprint>
        fp_stored_; // from the round that earned CACHED
    enum class ReplayState { FRESH, CACHED };
    ReplayState replay_state_ = ReplayState::FRESH;
    bool replay_enabled_ = false; // set true by Runtime when cache mode on
    // Whether the last execute() actually touched the host (see
    // did_host_work_last_round). `observed` keeps an op that never reports
    // anything on the conservative type-answer path.
    bool host_work_last_round_ = true;
    bool host_work_observed_ = false;
    // Whether the last execute() handed its output an ALIAS of an existing
    // buffer instead of writing to it (see did_alias_output_last_round).
    bool alias_output_last_round_ = false;
    long replay_hits_ = 0;        // times onExecute took the CACHED return
    // GPU timestamp profiling (VKOP_SUBMIT_PROF). Assigned once by Runtime
    // (set_prof_query); null when profiling is off (no overhead).
    VkQueryPool prof_query_pool_ = VK_NULL_HANDLE;
    uint32_t prof_query_base_ = 0;
    // Weight-residency hit-rate profiling (VKOP_WEIGHT_PROF). An op that opts
    // in (set by Runtime on MatMul) fires this ONCE per recording with the
    // resource list it just bound, so the Runtime can ask "which initializers
    // did this op actually read this round?". Rides the per-dispatch site
    // record_fingerprint already pays for and is a no-op when the flag is off,
    // so it never perturbs the replay fingerprint or the CACHED path.
  public:
    using BindProfHook = std::function<void(
        const std::vector<std::shared_ptr<VulkanResource>> &)>;
    virtual void set_bind_prof_hook(BindProfHook hook) {
        bind_prof_hook_ = std::move(hook);
        bind_prof_enabled_ = bind_prof_hook_ != nullptr;
    }
    bool bind_prof_enabled_ = false;
    BindProfHook bind_prof_hook_;

  protected:
    // --- Buffer device address variant --------------------------------
    // Ops that can dispatch through VkDeviceAddress values instead of
    // descriptor bindings opt in here. The base builds a SECOND pipeline
    // (bda_pipeline_) from the archive's "<primary>_bda" key and leaves the
    // descriptor pipeline in place, so every dispatch can choose at runtime:
    // host-imported or misaligned buffers simply take the descriptor path.
    //
    // Most ops opt in by overriding bda_address_table_slots(): the BDA build
    // declares ONE storage buffer at binding 0 holding the first N data
    // buffers' addresses in descriptor-binding order, the base owns that
    // table, and submit()/submit_per_ds() switch automatically. That keeps
    // the descriptor push-constant layout unchanged and needs no per-op
    // dispatch branch.
    virtual bool supports_bda_variant() const {
        return bda_address_table_slots() > 0;
    }
    // Push-constant size of the BDA kernel; table ops keep the descriptor
    // layout, direct-address ops override this.
    virtual size_t bda_pc_size() const {
        return bda_address_table_slots() > 0 ? pc_size_ : 0;
    }
    // Number of leading objs_ entries exposed to the BDA shader as an address
    // table (0 = no generic table).
    virtual size_t bda_address_table_slots() const { return 0; }
    // True for ops whose ONE shader module handles both dtypes (Cast, QDQ):
    // there is no "_fp16" descriptor key, and the BDA key should likewise stay
    // "<base>_bda" even when the op's fp16_ flag is set.
    virtual bool bda_variant_ignores_fp16() const { return false; }
    // Descriptor types for the BDA pipeline. Most variants are descriptor-free
    // ({}), but an op whose push constant is already full (MatMul) can bind a
    // SINGLE address-table buffer here and keep the data addresses in it.
    virtual std::vector<VkDescriptorType> bda_descriptor_types() const {
        return {};
    }
    bool bda_ready() const { return bda_pipeline_ != nullptr; }

    std::unique_ptr<VulkanPipeline> bda_pipeline_;
    size_t bda_pc_size_ = 0;
    // Non-null only when bda_descriptor_types() is non-empty (the table slot).
    VkDescriptorSet bda_ds_ = VK_NULL_HANDLE;
#ifdef VK_EXT_device_generated_commands
    // Descriptor-free direct-BDA dispatches go through DGC when enabled.
    // Declared after bda_pipeline_ so it is destroyed first.
    std::unique_ptr<DgcSubmitter> dgc_submitter_;
#endif
    bool bda_dispatched_ = false;
    // Generic per-op address table (see bda_address_table_slots()). Created
    // and bound by try_build_bda_pipeline; rewritten with vkCmdUpdateBuffer at
    // each dispatch by fill_bda_table().
    std::shared_ptr<VulkanBuffer> bda_table_buf_;
    bool bda_table_ready() const {
        return bda_address_table_slots() > 0 && bda_table_buf_ != nullptr &&
               bda_ds_ != VK_NULL_HANDLE;
    }
    virtual bool fill_bda_table();
    // Dispatch through the BDA pipeline + address table when everything is
    // available. Returns false (and the caller stays on descriptors) when the
    // archive lacks the key, a buffer is host-imported (no device address), or
    // BDA is off.
    bool bda_submit_table(void *ptr, size_t pc_bytes, int width, int height,
                          int layers) {
        if (!bda_ready() || !bda_table_ready()) {
            return false;
        }
        if (!fill_bda_table()) {
            return false;
        }
        submit_bda(ptr, pc_bytes, width, height, layers);
        return true;
    }

    // Same address-table mechanism for a module the op resolves by name
    // instead of through shader_key_for -- today only the int64 data twins
    // (buffer_*_int64). The -DBDA build keeps the descriptor PC and reads the
    // data pointers from one table at binding 0.
    struct BdaTableModule {
        std::unique_ptr<VulkanPipeline> pipeline;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        std::shared_ptr<VulkanBuffer> table;
        size_t pc_bytes = 0;
        size_t slots = 0;
    };
    bool build_bda_table_module(const std::string &key, size_t pc_bytes,
                                size_t slots, BdaTableModule &m,
                                VkPipelineCache cache = VK_NULL_HANDLE);
    bool fill_bda_table_module(BdaTableModule &m);
    bool fill_bda_table_module(
        BdaTableModule &m,
        const std::vector<std::shared_ptr<VulkanResource>> &bufs);
    bool submit_bda_table_module(BdaTableModule &m, const void *pc, int width,
                                 int height, int layers);
    bool submit_bda_table_module(
        BdaTableModule &m,
        const std::vector<std::shared_ptr<VulkanResource>> &bufs,
        const void *pc, int width, int height, int layers);

    // Look up "<primary>_bda"[_fp16|_bf16] in this op's archive and build the
    // second pipeline. Missing key, disabled device feature, or a driver
    // that rejects the module all leave bda_pipeline_ null, which is the
    // descriptor-only behaviour every existing model expects. `force` skips
    // the VKOP_BDA opt-in gate for ops whose bound buffers exceed the device's
    // SSBO descriptor range (maxStorageBufferRange, 4 GiB on Ada): the
    // descriptor path cannot legally bind them, so the BDA module is the only
    // way to dispatch, and it is built lazily at record time.
    void try_build_bda_pipeline(VkPipelineCache cache, bool force = false);

    // True when any bound buffer is larger than maxStorageBufferRange.
    bool bound_buffer_exceeds_descriptor_limit() const {
        if (!m_dev_) {
            return false;
        }
        const uint64_t limit =
            m_dev_->device_traits().max_storage_buffer_range;
        if (limit == 0) {
            return false;
        }
        for (const auto &o : objs_) {
            if (!o || o->getResourceType() != ResourceType::VK_BUFFER)
                continue;
            // VulkanBuffer has no subclasses, so the tag identifies it; use a
            // raw cast (no shared_ptr refcount traffic on the dispatch path).
            const auto *buf = static_cast<const VulkanBuffer *>(o.get());
            if (buf->getSize() > limit) {
                return true;
            }
        }
        return false;
    }
    // Build the BDA pipeline on demand when a descriptor binding would be
    // illegal (oversized buffer). Runs at record time, before the dispatch.
    // `large` is the caller's already-computed bound_buffer_exceeds_descriptor_limit().
    void ensure_bda_for_large_buffers(bool large) {
        if (bda_ready() || !large) {
            return;
        }
        if (!m_dev_ || !m_dev_->is_support_buffer_device_address()) {
            return;
        }
        try_build_bda_pipeline(pipeline_cache_, /*force=*/true);
    }

    // Descriptor-free dispatch: push the BDA push constants and dispatch.
    // objs_ still holds the buffers (bind_ssbo appended them) for lifetime
    // and for the replay fingerprint.
    void submit_bda(const void *ptr, size_t pc_size, int width, int height,
                    int layers) {
        if (!bda_pipeline_) {
            throw std::runtime_error(
                "vkop: submit_bda called without a BDA pipeline");
        }
        if (pc_size != bda_pc_size_) {
            throw std::runtime_error(
                "vkop: BDA push-constant size does not match the pipeline");
        }
#ifdef VK_EXT_device_generated_commands
        // Descriptor-free direct BDA only: table BDA needs its descriptor set
        // bound at the execution-set bind point and stays on the raw path.
        if (bda_ds_ == VK_NULL_HANDLE && m_cmd_ && m_dev_ && ptr) {
            if (!dgc_submitter_) {
                dgc_submitter_ = std::make_unique<DgcSubmitter>();
            }
            if (dgc_submitter_->submit(
                    *m_cmd_, m_dev_, bda_pipeline_.get(), pc_size, ptr,
                    static_cast<uint32_t>(width),
                    static_cast<uint32_t>(height),
                    static_cast<uint32_t>(layers))) {
                bda_dispatched_ = true;
                if (replay_enabled_) {
                    record_fingerprint(ptr, width, height, layers, pc_size);
                }
                return;
            }
        }
#endif
        if (bda_ds_ != VK_NULL_HANDLE) {
            m_cmd_->bind(*bda_pipeline_, bda_ds_);
        } else {
            m_cmd_->bind_pipeline(*bda_pipeline_);
        }
        bda_dispatched_ = true;
        if (ptr) {
            m_cmd_->push_constants(*bda_pipeline_,
                                   static_cast<uint32_t>(pc_size), ptr);
        }
        dispatch_and_record(width, height, layers, ptr, pc_size);
    }

    // Descriptor-free indirect dispatch: same bindings as submit_bda, but the
    // dispatch dimensions are read from `dispatch_buf` at `dispatch_off`.
    void submit_bda_indirect(const void *ptr, size_t pc_size,
                             VkBuffer dispatch_buf, VkDeviceSize dispatch_off) {
        if (!bda_pipeline_) {
            throw std::runtime_error(
                "vkop: submit_bda_indirect called without a BDA pipeline");
        }
        if (pc_size != bda_pc_size_) {
            throw std::runtime_error(
                "vkop: BDA push-constant size does not match the pipeline");
        }
        if (bda_ds_ != VK_NULL_HANDLE) {
            m_cmd_->bind(*bda_pipeline_, bda_ds_);
        } else {
            m_cmd_->bind_pipeline(*bda_pipeline_);
        }
        bda_dispatched_ = true;
        if (ptr) {
            m_cmd_->push_constants(*bda_pipeline_,
                                   static_cast<uint32_t>(pc_size), ptr);
        }
        m_cmd_->dispatch_indirect(dispatch_buf, dispatch_off);
        if (replay_enabled_) {
            record_fingerprint(ptr, 0, 0, 0, pc_size);
        }
    }

    // Accumulate the fingerprint of ONE DISPATCH -- not of one submit() call.
    // Called from every dispatch site (submit / submit_per_ds / dispatch_on /
    // the branches that bind a secondary pipeline and dispatch directly) when
    // replay_enabled_. That distinction is the whole point: a fingerprint with
    // one entry per submit() misses every dispatch issued outside submit(), and
    // then two recordings of DIFFERENT pipelines look identical. The concrete
    // case: fp16 MatMul at M=3..8 takes the ksplit path here while M=9 goes
    // through coopmat, and the coopmat branch's MMA dispatch is a direct
    // m_cmd_->dispatch, so submit()'s fingerprint saw only the pack pass --
    // making an M=3 ksplit recording and an M=9 coopmat recording compare
    // EQUAL. A dynamic op whose dispatch geometry grows (attention's kv_len)
    // would then be told it is invariant and would replay a stale recording at
    // the wrong size. Nothing ever DECLARED replay to be per-submit; the cache
    // just observed one entry per submit on the paths anyone had exercised.
    //
    // Cheap: one small alloc + handle reads (handles are already materialized
    // in objs_).
    // pc_bytes overrides the push-constant span copied into the fingerprint.
    // The BDA variant pushes a LARGER block (addresses included) while
    // pc_size_ still holds the descriptor kernel's size; without the override
    // the addresses would be missing from the fingerprint and a buffer change
    // could replay a stale recording.
    void record_fingerprint(const void *ptr, int width, int height, int layers,
                            size_t pc_bytes = 0) {
        PassFingerprint p;
        p.w = width;
        p.h = height;
        p.layers = layers;
        const size_t n = pc_bytes != 0 ? pc_bytes : pc_size_;
        if (ptr && n > 0) {
            p.pc.assign(static_cast<const uint8_t *>(ptr),
                        static_cast<const uint8_t *>(ptr) + n);
        }
        p.handles.reserve(objs_.size());
        for (const auto &r : objs_) {
            if (!r) {
                p.handles.push_back(0);
                continue;
            }
            // VulkanResource::getDescriptorInfo returns the handle-bearing
            // variant; for buffers pBufferInfo->buffer, for images
            // pImageInfo... For a stable fingerprint we just use the resource
            // pointer identity — stable across rounds iff the Tensor (and its
            // backing VkBuffer) is reused, which is exactly the invariant we
            // care about. (Handle value would be more precise but requires
            // pulling VkBuffer out of the variant; pointer identity suffices
            // because a recycled Tensor gets a new VulkanResource.)
            p.handles.push_back(reinterpret_cast<uint64_t>(r.get()));
        }
        fp_passes_.push_back(std::move(p));
    }
    bool fingerprint_matches() const {
        if (fp_passes_.size() != fp_stored_.size())
            return false;
        for (size_t i = 0; i < fp_passes_.size(); i++) {
            const auto &a = fp_passes_[i], &b = fp_stored_[i];
            if (a.w != b.w || a.h != b.h || a.layers != b.layers)
                return false;
            if (a.pc != b.pc)
                return false;
            if (a.handles != b.handles)
                return false;
        }
        return true;
    }

    using SupportedTypes = std::tuple<float, uint16_t, int, int64_t, int8_t>;
    template <typename Func>
    void dispatch_by_dtype(const std::type_info &dtype, Func &&func) {
        // Written as an if-chain rather than std::apply over SupportedTypes:
        // NDK r27's clang 18 crashes (SIGSEGV in the frontend) on the
        // std::apply + fold-expression + templated-lambda form this used to
        // be. The set of types is the same one SupportedTypes names, and
        // operator() is instantiated with the same T.
        if (dtype == typeid(float)) {
            func.template operator()<float>(float{});
        } else if (dtype == typeid(uint16_t)) {
            func.template operator()<uint16_t>(uint16_t{});
        } else if (dtype == typeid(int)) {
            func.template operator()<int>(int{});
        } else if (dtype == typeid(int64_t)) {
            func.template operator()<int64_t>(int64_t{});
        } else if (dtype == typeid(int8_t)) {
            func.template operator()<int8_t>(int8_t{});
        } else {
            throw std::runtime_error("Unsupported dtype: " +
                                     std::string(dtype.name()));
        }
    }

    virtual void submit(void *ptr, int width, int height, int layers) {
        // A buffer past maxStorageBufferRange cannot be bound through a
        // descriptor at all: build the BDA module lazily even without
        // VKOP_BDA=1 (it is the only legal path for such a dispatch).
        const bool large = bound_buffer_exceeds_descriptor_limit();
        ensure_bda_for_large_buffers(large);
        // Generic table path: same PC as the descriptor build.
        if (bda_submit_table(ptr, pc_size_, width, height, layers)) {
            return;
        }
        if (large) {
            throw std::runtime_error(
                "vkop: " + (name_.empty() ? std::string("operator")
                                          : name_) +
                " binds a buffer larger than the device's "
                "maxStorageBufferRange and no BDA shader variant could be "
                "built for it; reconvert the model with a master archive that "
                "carries this op's _bda variant (or chunk the tensor)");
        }
        if (!m_ds_[m_id_]) {
            m_ds_[m_id_] = pipeline_->allocDescriptorSets();
        }
        fillWriteDescriptorSets(m_ds_[m_id_]);
        pipeline_->updateDescriptorSets(writes_);

        m_cmd_->bind(*pipeline_, m_ds_[m_id_]);
        if (ptr) {
            m_cmd_->push_constants(*pipeline_, static_cast<uint32_t>(pc_size_),
                                   ptr);
        }
        dispatch_and_record(width, height, layers, ptr);
    }

    // Variant of submit() where the dispatch dimensions come from a GPU buffer
    // (vkCmdDispatchIndirect) instead of CPU-provided w/h/layers. Used by
    // dynamic-dispatch ops whose thread count depends on a shape value that
    // lives on the GPU (e.g. kv_len-driven attention) — avoids a GPU->CPU
    // readback solely to know the dispatch dims. `dispatch_buf` must hold a
    // VkDispatchIndirectCommand{w,h,z} at `dispatch_off`, written and
    // barriered to INDIRECT_READ by a prior shader in the same cmd buffer.
    // The fingerprint stores 0,0,0 for dims (the indirect buffer's contents
    // aren't visible to the host at record time). fingerprint_matches() has no
    // zero-dims special case, so (0,0,0) trivially self-matches: a stable
    // shape op reaching here DOES reach CACHED and replays, re-running the
    // recorded pre-pass + indirect dispatch against the same bound buffers —
    // safe because everything the grid depends on (the shape SSBO bytes, at
    // record time) is baked into the recording. A shape-changing round alters
    // the shape-derived pc bytes instead, so the fingerprint mismatches and
    // the op re-records normally.
    void submit_indirect(void *ptr, VkBuffer dispatch_buf,
                         VkDeviceSize dispatch_off) {
        if (!m_ds_[m_id_]) {
            m_ds_[m_id_] = pipeline_->allocDescriptorSets();
        }
        fillWriteDescriptorSets(m_ds_[m_id_]);
        pipeline_->updateDescriptorSets(writes_);

        m_cmd_->bind(*pipeline_, m_ds_[m_id_]);
        if (ptr) {
            m_cmd_->push_constants(*pipeline_, static_cast<uint32_t>(pc_size_),
                                   ptr);
        }
        m_cmd_->dispatch_indirect(dispatch_buf, dispatch_off);
        if (replay_enabled_) {
            record_fingerprint(ptr, 0, 0, 0);
        }
    }
    // Each pass must use its own descriptor set because vkUpdateDescriptorSets
    // modifies the set immediately — all dispatches referencing the same set
    // see the LAST update's bindings, causing earlier passes to read wrong
    // buffers on some drivers (e.g. Intel ANV).
    void submit_per_ds(VkDescriptorSet ds, void *ptr, int width, int height,
                       int layers) {
        // The table is per-op, not per-pass: multi-pass kernels refill objs_
        // before each call, so the table reflects the pass being recorded.
        const bool large = bound_buffer_exceeds_descriptor_limit();
        ensure_bda_for_large_buffers(large);
        if (bda_submit_table(ptr, pc_size_, width, height, layers)) {
            return;
        }
        if (large) {
            throw std::runtime_error(
                "vkop: " + (name_.empty() ? std::string("operator")
                                          : name_) +
                " binds a buffer larger than the device's "
                "maxStorageBufferRange and no BDA shader variant could be "
                "built for it; reconvert the model with a master archive that "
                "carries this op's _bda variant (or chunk the tensor)");
        }
        fillWriteDescriptorSets(ds);
        pipeline_->updateDescriptorSets(writes_);

        m_cmd_->bind(*pipeline_, ds);
        if (ptr) {
            m_cmd_->push_constants(*pipeline_, static_cast<uint32_t>(pc_size_),
                                   ptr);
        }
        dispatch_and_record(width, height, layers, ptr);
    }

    // Descriptor set for pass `i` of a multi-pass op, allocated from the op's
    // own pipeline pool on first use and kept for the op's lifetime.
    //
    // The sets used to be allocated before recording and freed right after,
    // i.e. before the command buffer that names them was even submitted. The
    // spec makes a command buffer invalid once a set it binds is freed (it
    // only worked because MoltenVK encodes bindings at bind time), and in
    // descriptor-buffer mode the freed slot went straight to the next op of
    // the same segment, which rewrote its bytes before the GPU read them.
    // Rewriting a kept set next round is safe: Run() waits for the round.
    // The cache follows pipeline_: a rebuilt pipeline comes with a new pool.
    VkDescriptorSet passDescriptorSet(size_t i) {
        if (pass_ds_owner_ != pipeline_.get()) {
            pass_ds_cache_.clear(); // the old pool went with the old pipeline
            pass_ds_owner_ = pipeline_.get();
        }
        while (pass_ds_cache_.size() <= i)
            pass_ds_cache_.push_back(pipeline_->allocDescriptorSets());
        return pass_ds_cache_[i];
    }

  protected:
    // The single place every dispatch goes through, so that the replay
    // fingerprint covers what actually went into the command buffer rather
    // than only the dispatches that came from submit(). Call it immediately
    // before m_cmd_->dispatch(...); it reads the current push constants from
    // pc_ptr_/pc_size_ and the resource handles from objs_, both of which are
    // materialized by the bind/push that precedes every dispatch.
    void dispatch_and_record(int w, int h, int z, const void *pc,
                             size_t pc_bytes = 0) {
        m_cmd_->dispatch(w, h, z);
        if (replay_enabled_) {
            record_fingerprint(const_cast<void *>(pc), w, h, z, pc_bytes);
        }
    }

  protected:
    // fillWriteDescriptorSets is overridden by façade ops (e.g. Gather's int64
    // submit override calls it to bind the int64 pipeline's descriptor set).
    virtual void fillWriteDescriptorSets(VkDescriptorSet ds) {
        // Write one descriptor per BOUND object. The pipeline layout may
        // declare MORE bindings than we bind (e.g. Phase 3 binary shaders
        // declare optional shape-SSBO bindings 3/4/5 that are only bound when
        // an input carries shape_ssbo_). Under UPDATE_AFTER_BIND the unbound
        // bindings are legal and the shader only reads them when its dispatch
        // mode selects the SSBO path — so we never write descriptors we didn't
        // bind.
        size_t n = std::min(types_.size(), objs_.size());
        writes_.resize(
            types_.size()); // ensure capacity for all declared bindings
        for (size_t i = 0; i < n; i++) {
            if (!objs_[i]) {
                // A null entry means some op bound an input whose storage was
                // already created as the other backend's resource kind; the
                // dereference below would segfault with no hint of which op or
                // which binding, so name both.
                throw std::runtime_error(
                    "vkop: " +
                    (name_.empty()
                         ? std::string(convert_optype_to_string(type_))
                         : name_) +
                    " has no resource for binding " + std::to_string(i) +
                    "; an input was bound for the other backend");
            }
            writes_[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes_[i].dstSet = ds;
            writes_[i].dstBinding = static_cast<uint32_t>(i);
            writes_[i].dstArrayElement = 0;
            writes_[i].descriptorCount = 1;
            writes_[i].descriptorType = types_[i];
            switch (objs_[i]->getResourceType()) {
            case ResourceType::VK_BUFFER_VIEW:
                writes_[i].pTexelBufferView =
                    std::get<VkBufferView *>(objs_[i]->getDescriptorInfo());
                break;
            case ResourceType::VK_BUFFER:
                writes_[i].pBufferInfo = std::get<VkDescriptorBufferInfo *>(
                    objs_[i]->getDescriptorInfo());
                break;
            case ResourceType::VK_IMAGE:
                writes_[i].pImageInfo = std::get<VkDescriptorImageInfo *>(
                    objs_[i]->getDescriptorInfo());
                break;
            default:
                break;
            }
        }
        // Truncate to the bound-object count so updateDescriptorSets() only
        // sees the initialized writes (see the note above on optional
        // bindings).
        writes_.resize(n);
    }

    virtual void
    execute(const std::vector<std::shared_ptr<core::ITensor>> &inputs,
            const std::vector<std::shared_ptr<core::ITensor>> &outputs) = 0;
};

} // namespace ops
} // namespace vkop
#endif // OPS_OPERATOR_HPP_
