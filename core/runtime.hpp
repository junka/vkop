// Copyright 2025 @junka
#ifndef CORE_RUNTIME_HPP_
#define CORE_RUNTIME_HPP_

#include <functional>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/ShaderArchive.hpp"
#include "core/Tensor.hpp"
#include "ops/Operator.hpp"

namespace vkop {
namespace core {

// Which shader build (0 = fp32, 1 = fp16) an op must use for one node.
//
// Most ops must follow the DATA tensor's actual dtype rather than the model's
// precision_: the image backend runs an fp32 model's activation chain in fp16,
// and the LLM runs fp16 tensors through a runtime whose precision_ is only the
// fallback for ops whose inputs say nothing (a Cast crosses the domains on
// purpose). Building such an op from precision_ makes it read the other
// packing -- a packed half2 word read as one float, or vice versa -- which is
// silent corruption rather than an error, so the decision lives in one place
// that a unit test can pin without a GPU or a converted model.
//
// `data_input` is the node's first input (nullptr when it has none);
// `output` is its first output (only FUSED_ELEMWISE reads it). Ops not listed
// in the table keep `precision`.
//
// Returns 0 for fp32, 1 for fp16 and 2 for bf16. bf16 is a third value rather
// than a separate query because it is the same decision -- the width of the
// graph's activations -- and every caller either compares against 0 or uses
// the value to pick an archive key.
int op_shader_fp16(ops::OpType type, const ITensor *data_input,
                   const ITensor *output, int precision);

// Which initializers LoadModel routes into one shared arena instead of giving
// each its own device buffer. Defined out of line (before Runtime) because a
// Runtime member holds one by value; see set_paged_initializers for the
// contract and the fail-closed rules.
struct PagedArenaPlan {
    std::vector<std::string> names;
    // Reuse one slot instead of giving each weight its own. Only correct when
    // no two weights that are LIVE AT THE SAME TIME alias the same bytes.
    //
    // "At the same time" is the part that has a trap in it: it means within one
    // page-in, not within one round. A band is paged in by ONE page_in_group
    // call and every weight in it is read by the level that opens that band, so
    // two weights of the same band are live together and must NOT overlap. Use
    // `slot_of` to say which weights may share; with a flat share_slots the
    // whole plan is one slot, which is only correct for a plan whose weights
    // are paged one at a time.
    bool share_slots = false;
    // Optional: weight name -> slot group. A group's members are laid out end
    // to end inside one region, because they are live at the same time (one
    // band, paged in by one call). Separate groups reuse that same region.
    //
    // Empty means "one group for the whole plan", which is what a plan paged one
    // weight at a time wants and is exactly the historical behaviour. A plan
    // whose weights are paged in BANDS must fill this in (WeightPager's
    // slot_groups()) or the band members will overwrite each other.
    std::unordered_map<std::string, std::string> slot_of;
    // Arena bytes. 0 = size it from the plan (largest slot when sharing, the
    // sum when not).
    size_t arena_bytes = 0;
};

class Runtime {
  public:
    // A timeline-semaphore wait attached to a level's commands (see
    // add_pending_level_wait at the bottom of this class).
    struct LevelWait {
        VkSemaphore semaphore = VK_NULL_HANDLE;
        uint64_t value = 0;
    };

    // Longest live PREFIX of `levels`, given which nodes must run.
    //
    // Split out of Runtime so the policy is testable without a GPU or a
    // converted model (tests/UnusedOutputsTest.cpp): the inputs are plain
    // vectors, which is also what makes the two rules explicit --
    //
    //   * a level is kept if ANY of its nodes is live or has a side effect
    //     (`side_effect` carries has_host_side_effects() ||
    //     recording_changes_per_round(), which the caller folds together so
    //     this stays a pure function of data);
    //   * the answer is a PREFIX, never an arbitrary subset, because the
    //     scheduler splits levels into replayable segments by ordinal and a
    //     hole would shift every later ordinal (see the corruption note in
    //     Runtime::Run).
    //
    // `live` is filled in by the caller from the graph outputs it must
    // produce; this function only does the prefix scan. Returns the number of
    // levels to execute (== levels.size() when nothing can be dropped).
    static size_t live_level_prefix(const std::vector<std::vector<size_t>> &levels,
                                   const std::vector<bool> &live,
                                   const std::vector<bool> &side_effect);

  private:
    // Debug-only alternatives to Run()'s dispatch loop (VKOP_NAN_SCAN /
    // VKOP_LEVEL_STAT); both return Run()'s elapsed-ms result.
    double run_nan_scan(
        const std::chrono::steady_clock::time_point &start,
        const std::function<void(size_t)> &apply_recorded_input_views);
    double run_level_stat(
        const std::chrono::steady_clock::time_point &start,
        const std::function<void(size_t)> &apply_recorded_input_views,
        size_t lstat_lo, size_t lstat_hi);
    // VKOP_SUBMIT_PROF report for the levels [0, n_levels) Run() executed.
    void report_submit_prof(size_t n_levels);
    int graph_segment_hint_ = 0;
    // Graph precision for the tensors this Runtime allocates (outputs at load
    // time, plus the fallback for ops whose own dtypes are not informative).
    // The fp16/fp32 shader module is picked per op from the tensor dtype, so
    // this is not a kernel-selection flag; drivers running a half model pass 1.
    int precision_ = 0; // 0: fp32, 1: fp16
    // When true, ops are built on the SSBO buffer backend (compact
    // row-major tensors of arbitrary rank) instead of the image backend
    // (NCHW->RGBA). Each op's PIMPL façade selects its BufferImpl when this
    // is set (if a buffer port exists) or falls back to its ImageImpl.
    bool backend_buffer_ = false;
    // Whether a caller chose backend_buffer_ explicitly (set_backend_buffer).
    // When it did, the choice is honoured and a device that cannot run it is a
    // hard error. When it did not, LoadModel picks from the device: images
    // when the device has them, the buffer backend otherwise. The buffer side
    // is the complete one -- Gemm/Topk/Gather/Shape/Where/Range/Squeeze/
    // Conv1d/LinearAttention have no image twin at all -- so a device without
    // image support can still run any converted graph.
    bool backend_buffer_explicit_ = false;
    std::shared_ptr<VulkanCommandPool> m_cmdpool_;

    // VKOP_DUMP_NODE=<substr>[,<substr>...], read once at LoadModel. Empty
    // means the per-node stats are off and the level loop pays nothing.
    std::vector<std::string> dump_matches_;

    // VKOP_ATTN_CAPTURE=<dir> + VKOP_ATTN_CAPTURE_NODES=<substr>[,<substr>...]:
    // diagnostic only. Writes the raw 16-bit bytes of a matched Attention
    // node's Q/K/V inputs and Y output (one file per tensor, skipped if the
    // file already exists so the first round wins) for offline numerics work.
    // Empty dir means off.
    std::string attn_capture_dir_;
    std::vector<std::string> attn_capture_names_;

    std::vector<std::vector<size_t>> level_node_indices_;

    // Optional per-level seam (set_level_hook). Empty for every driver that
    // does not page, in which case the level loop pays one branch.
    std::function<void(size_t)> level_hook_;
    // Optional predicate: true for levels at which the hook actually pages a
    // band. When set, a level outside it skips the hook AND the shared-slot
    // settle, so a graph whose hook owns only a handful of its many levels
    // (H3: 52 bands across 1295 levels) pays for neither on the other levels.
    // Empty means "run the hook at every level" (the historical behaviour).
    std::function<bool(size_t)> level_hook_runs_at_;
    // Waits a level hook asked the CURRENT level's commands to observe (see
    // add_pending_level_wait), and whether this mode can honour them at all.
    // seam_wait_applied_ dedupes the graph path, where the wait may attach
    // either to the segment that is already open or to the one graph_open
    // creates afterwards.
    std::vector<LevelWait> pending_level_waits_;
    bool seam_async_ok_ = false;
    bool seam_wait_applied_ = false;

    // Initializers routed to a shared arena (set_paged_initializers). An empty
    // plan keeps LoadModel's historical "upload everything" behaviour.
    PagedArenaPlan paged_plan_;
    std::unordered_map<std::string, char> unloaded_inits_;
    // What the skip actually applied to, for the driver to assert against.
    std::vector<std::string> unloaded_taken_;
    // The shared arena and each paged weight's slot offset inside it.
    std::shared_ptr<VulkanBuffer> paged_arena_;
    std::unordered_map<std::string, size_t> paged_offsets_;
    // True when the plan aliased every paged weight onto ONE slot. This is what
    // makes paging save VRAM (23.87 GiB of 27B weights fit in a 1.19 GiB arena
    // on b3), but it also means a page-in for level N overwrites the bytes
    // level N-1 read -- so the level seam must settle the device before running
    // the hook. Set from the plan; false keeps the seam's zero-cost path.
    bool paged_shared_slot_ = false;

    // Per-level "contains a synchronous readback" flag, learned on round 0
    // (via the queue submit counter advancing during onExecute) and reused to
    // attribute any forced per-level submit. A readback level's copyToCPU does
    // its own cmd.submit+wait on queue0, relying on single-queue FIFO ordering
    // (an op's readback behavior is determined by its dtype/path, not the
    // round), so such a level cannot batch with pending producers. Most levels
    // are readback-free now (the int64 shape-meta chain is folded at build time
    // and host-authoritative inputs skip the copy), so this map is usually
    // empty; see the 2026-10 llm.vkopbin numbers in runtime.cpp Run().
    std::vector<bool> level_readback_;

    // Model file path
    std::string model_path_;

    // Cache directory path
    std::string cache_dir_;

    // Input and output tensors mapping by name
    std::unordered_map<std::string, std::shared_ptr<ITensor>> inputs_;
    std::unordered_map<std::string, std::shared_ptr<ITensor>> outputs_;
    // Persistent view of every named tensor (inputs, initializers, and every
    // node output) for post-Run inspection by name (e.g. dumping intermediates
    // to diagnose NaN propagation). Mirrors the local tensor_map in LoadModel.
    std::unordered_map<std::string, std::shared_ptr<ITensor>> tensor_map_;
    std::unordered_map<std::string, std::shared_ptr<ITensor>> real_outputs_;
    // Initializer tensors
    std::unordered_map<std::string, std::shared_ptr<ITensor>> initializers_;

    // Tensor pointers for each node's inputs and outputs
    std::vector<std::unique_ptr<vkop::ops::Operator>> node_ops_;
    std::vector<std::vector<int>> node_dependency_indices_;
    std::vector<std::vector<std::shared_ptr<ITensor>>> node_input_tensors_;
    std::vector<std::vector<std::shared_ptr<ITensor>>> node_output_tensors_;
    // VKOP_ACTIVATION_REUSE owns its buffers per Runtime, not per device.
    std::unique_ptr<ActivationBufferPool> activation_buffer_pool_;
    // enable_activation_reuse() -- the programmatic form of the env var. A
    // driver that knows its graph has large intermediates (a video/image DiT
    // or VAE decoder) turns reuse on here instead of depending on the caller
    // to export an environment variable: without it every intermediate keeps
    // its own buffer and the round fails on allocation at high resolution.
    bool act_reuse_requested_ = false;
    // Per-node recorded input shapes (from the vkopbin ShapeRef dims). Applied
    // as a pure-logical reshape_view at execute time so each consumer sees the
    // view the converter recorded for IT (e.g. an Unsqueeze fold records a 5-D
    // view [1,8,1,1,128] on the Expand consumer, but the producing Concat
    // leaves the shared tensor 4-D [1,8,1,128]). Resolving at LoadModel time
    // would race: multiple consumers sharing one tensor each reshape it, and
    // the last writer wins — so we store the shapes and apply them right
    // before onExecute in execution order.
    std::vector<std::vector<std::vector<int>>> node_input_shapes_;

    // Per-node, per-input: whether the input tensor's ELEMENT VALUES vary
    // across decode rounds (converter annotation, load::Shape::value_dynamic).
    // Used by shape-consuming ops (Reshape inputs[1]) to cache readback results
    // across rounds and skip the per-round copyToCPU stall. Only meaningful for
    // int64 shape-meta inputs; false for all others (no cache attempted).
    std::vector<std::vector<bool>> node_input_value_dynamic_;

    // Phase 4-r2 shape-chain host-ification: per-node parsed term list from
    // the converter's `vkop_host_shape` Reshape attribute. Each term is
    // either a constant dim or "the dim_idx-th dim of tensor src". The
    // runtime evaluates the term list from LIVE tensor metadata right before
    // the Reshape executes each round — lazy, because a REF term may
    // reference a tensor produced earlier in the SAME round whose dims are
    // only final once its producer has run — and pushes the result via
    // Operator::set_host_target_shape. Empty list = legacy two-input Reshape
    // (target still read from a GPU int64 chain).
    struct HostShapeTerm {
        bool is_const = false;
        int cval = 0;
        int dim_idx = 0;
        std::shared_ptr<ITensor> src;
    };
    std::vector<std::vector<HostShapeTerm>> node_host_shapes_;

    // Evaluate node_host_shapes_[node_idx] (if any) from live tensor shapes
    // and push the result to the op (set_host_target_shape). No-op for
    // legacy two-input Reshapes (empty term list).
    void eval_host_target_shape(size_t node_idx);

    // Record-once-replay (cuda-graph-style): per-node snapshot of the LIVE
    // input shapes (tensor->getShape()) from the round that earned CACHED. On
    // a later round, if any input's live shape differs, the op is dynamic for
    // that round → force_replay_refresh() (re-record). This is the correctness
    // guard that prevents a stale replay when kv_len grows. Empty entry = no
    // snapshot yet (first round). See KV_INPLACE_PLAN.md Step 4.
    std::vector<std::vector<std::vector<int>>> replay_live_shapes_;
    bool replay_mode_ = false;    // set by VKOP_REPLAY=1
    int replay_cached_count_ = 0; // ops that replayed (CACHED) this Run()
    bool replay_dbg_ = false;     // set by VKOP_REPLAY=2 (log dynamic ops)

    // graph segment 级 replay (VKOP_SEGMENT_REPLAY=1): 复用持久化的 graph segment
    // command buffer, 每轮只按 op 类型 / buffer 身份判定该段能否直接 re-submit.
    // 与 Operator 级 replay (replay_mode_) 互斥关系相同: graph_mode 开时
    // replay_mode_ 会被关, 但 segment replay 是 Runtime 侧独立的一层.
    bool segment_replay_enabled_ = false;
    int segment_replay_warmup_ = 2;
    int segment_replay_round_ = 0;
    // [seg-replay debug] VKOP_SEG_NO_REPLAY=<names>: comma-separated list of
    // OpTypeName substrings; any level whose op type name contains one of them
    // is forced dynamic (never replayed). Bisects which op class poisons a
    // replayed segment. Null = off.
    std::unique_ptr<std::vector<std::string>> seg_no_replay_substrs_;
    // segment ordinal -> the set of bound input/output identities its
    // recording baked in. An identity is
    //   (root VkBuffer, window offset, window size).
    // All three matter: the descriptor offset and the BDA address bake the byte
    // window into the recording, so a sub-range view that slides inside an
    // unchanged parent allocation (the KV cache growing one row per decode
    // round) leaves the root handle untouched while the recorded offset moves.
    //
    // Shapes are deliberately NOT part of the identity. Every op's input shape
    // is pinned by the per-level reshape_view pre-pass from node_input_shapes_
    // (concrete dims only; a -1 sentinel leaves the live shape in place, and
    // those tensors belong to ops whose predicates already report per-round
    // change). Carrying getShape() here instead produced pure false positives:
    // the SAME tensor is re-viewed between levels by that very pre-pass, so
    // /lm_head/MatMul's output is recorded as [1,151936] and checked as
    // [1,1,151936] — one segment per round re-recorded for a rank change that
    // never reaches any shader.
    using SegmentBinding = std::tuple<uint64_t, uint64_t, uint64_t>;
    std::vector<std::set<SegmentBinding>> segment_buf_ranges_;
    // Segment ordinal -> [first level, one-past-last level). One level per
    // segment: packing several levels into one replayable segment corrupts
    // decode (see the corruption note in Run()). The level loop closes a
    // segment when level_idx reaches its end -- including HIT segments, which
    // is what makes this split safe.
    std::vector<std::pair<size_t, size_t>> seg_level_ranges_;
    // Last round's seg_level_ranges_. The split must be identical across
    // rounds for the cached recordings to describe the right levels; a
    // difference (learning-state convergence, phase boundary) discards every
    // cached recording and restarts the warm-up.
    std::vector<std::pair<size_t, size_t>> seg_level_ranges_prev_;

    // set_unused_outputs() declaration, consumed (and cleared) by the next
    // Run(). See that method for what the skip does and why it is derived from
    // the dependency graph rather than from op types.
    std::vector<std::string> unused_outputs_;
    int last_run_skipped_nodes_ = 0;
    // How many leading levels of level_node_indices_ this round must execute.
    // level_node_indices_.size() normally, and smaller only when the trailing
    // levels are provably dead (see compute_live_levels). Every consumer of the
    // level table inside Run() uses this instead of the vector's size, so the
    // scheduler's segment split stays a prefix of the full one and cached
    // recordings keep describing the same levels.
    size_t live_levels_ = 0;
    // Resolve the unused-output declaration into live_levels_. Returns the
    // number of trailing nodes skipped. Declared here, defined in runtime.cpp.
    int compute_live_levels();
    // Activation reuse: move every node to the latest level its consumers
    // allow (ALAP) once, so an early-schedulable producer (MiniMax-H3's 300
    // adaLN modulation gathers, which depend only on t_emb) does not hold its
    // output from the first level to its block. VKOP_REUSE_ALAP=0 keeps ASAP.
    void apply_alap_levels();
    bool alap_applied_ = false;
    // Lazily built per graph-shape static tables for Run() (rebuilt only when
    // the graph it was built from changes: LoadModel / RegisterPostProcess /
    // apply_alap_levels). See ensure_run_static_tables().
    void ensure_run_static_tables();
    bool run_static_tables_valid_ = false;
    // Per node, per input: the recorded logical view application mode
    // (0 = no-op, 1 = apply, 2 = apply only when the tensor is an initializer).
    // Precomputed once from node_input_shapes_ and initializers_ so the
    // per-level/per-node reshape pre-pass skips the per-Run init_ptrs set and
    // the per-call -1 scan.
    std::vector<std::vector<uint8_t>> node_input_view_mode_;
    // Tensor -> stable id (node index * 16 + output index) for the activation
    // buffer pool's plan, excluding graph inputs/outputs.
    std::unordered_map<const void *, int> act_pool_ids_;
    // Per level: node outputs that may be retired at the end of that level.
    std::vector<std::vector<std::shared_ptr<ITensor>>> retire_at_level_;
    bool seg_replay_rounds_valid_ = false;
    // 本轮每 segment 是 hit (true) 还是 miss/重录 (false). Run() 开头填,
    // 末尾 reset 循环据此决定是保留 buffer 内容还是 reset.
    std::vector<bool> segment_replay_hit_this_round_;
    // 每 segment 覆盖的 op indices, 用于录完后收集该段的 fp 聚合.
    std::vector<std::vector<int>> segment_op_indices_;
    // 上一轮 Run() 里 graph_readbacks 的值. Run() 开头读来判断 segment
    // 划分是否稳定 (readback>0 表示 pre-readback_hook 中途切了 segment,
    // 本轮 segment 数量与存储的 segment_buf_ids_ 对不上, 不能 replay).
    int segment_replay_last_readbacks_ = -1;
    // 上一轮 Run() 的 segment 总数. 用来判断本轮 segment 数量是否一致.
    size_t segment_replay_last_segment_count_ = 0;
    // Last "[graph] N segments" line printed, so the per-round log fires only
    // when the segment count or readback count changes.
    size_t graph_log_last_segments_ = SIZE_MAX;
    int graph_log_last_readbacks_ = -1;
    // 持久化的 graph segment command buffers. 从 Run() 局部变量提升为成员:
    // segment replay 开启时跨轮复用 (Run 结束后不析构, 保持 Executable 状态),
    // replay 关闭或 segment 数变化时 clear 重建.
    std::vector<std::shared_ptr<VulkanCommandBuffer>> graph_cmds_;
    // VKOP_SEC_CMD: the primaries that execute graph_cmds_ (then secondaries).
    // Indexed by readback boundary within the round, reused across rounds.
    std::vector<std::shared_ptr<VulkanCommandBuffer>> graph_prims_;

    // GPU submit-side profiling (VKOP_SUBMIT_PROF=1). A timestamp query pool
    // with 2 queries per op (begin/end); results read back at Run() end and
    // aggregated per op-type to attribute the submit floor. opprof only
    // measures CPU record time; this measures actual GPU execution.
    VkQueryPool submit_prof_pool_ = VK_NULL_HANDLE;
    bool submit_prof_ = false;
    float timestamp_period_ = 1.0f;
    // Per-node GPU timings from the last profiled Run(), filled when
    // submit_prof_ is on. A driver that wants the same data VKOP_SUBMIT_PROF
    // prints to stderr (but as a structured vector for a JSON dump or a
    // table view) calls enable_submit_profiling() before Run() and reads
    // last_run_timings_ after.
    struct NodeTiming {
        std::string op_type;
        std::string name;
        int level;
        double ms;
    };
    std::vector<NodeTiming> last_run_timings_;

    // Weight-residency hit-rate profiling (VKOP_WEIGHT_PROF=1). Purely
    // observational: it answers "which resident initializers does a round
    // actually read?", which is the premise the weight-tiering idea rests on.
    // Every initializer is eagerly uploaded device-local today; if a large
    // fraction is never bound by any MatMul, host-residency + on-demand paging
    // is worth building. Hooks are installed on MatMul ops only (see
    // LoadModel): the weight operand is bound at a known index there, and
    // intermediate tensors — whose VulkanResource objects get recycled — are
    // never mistaken for weights. Off by default; when off, no hook is
    // installed and nothing is accumulated.
    bool weight_prof_ = false;
    // Initializer name -> bytes, snapshot of the resident table (for the
    // residency table and for sizing the NEVER/OCCASIONAL buckets).
    std::vector<std::pair<std::string, size_t>> weight_prof_resident_;
    // Initializer name -> how many nodes consume it, copied out of LoadModel's
    // consumers[] map. That is the load-time graph fact behind "is this weight
    // shared?", and it is the only one available after LoadModel returns: the
    // tensors themselves carry ref_cnt_ == forever, so their use_count is a
    // constant and says nothing.
    std::unordered_map<std::string, int> weight_prof_consumers_;
    // Per-round hit counts (initializer name -> times bound this round) and the
    // cross-round accumulation (name -> total bindings over all rounds seen).
    std::unordered_map<std::string, int> weight_prof_round_hits_;
    std::unordered_map<std::string, long> weight_prof_total_hits_;
    // Initializer name -> bytes, for the hook's O(1) byte accounting. The
    // resident table is already sorted and would need a search on every bind;
    // this is the same data keyed for lookup.
    std::unordered_map<std::string, size_t> weight_prof_bytes_;
    // Bytes any MatMul read this round (summed over every binding, so a weight
    // bound by N consumers counts N times) and the cross-round total. This is
    // the number the host-residency decision actually turns on: resident bytes
    // say what *could* be paged out, but the bandwidth a paging policy would
    // have to pay is read-bytes-per-round, and it is what a dense model pins
    // at (nearly) every resident byte every round while a routed model does
    // not.
    size_t weight_prof_round_read_bytes_ = 0;
    size_t weight_prof_total_read_bytes_ = 0;
    // Round index -> how many distinct initializers were hit that round (for
    // the OCCASIONAL "seen in k of N rounds" statistic).
    std::vector<int> weight_prof_round_distinct_;
    // Number of rounds whose hits have been folded into
    // weight_prof_total_hits_. Purely observational: what the profile measures
    // is "how many times a round binds this weight", not code path coverage.
    long weight_prof_rounds_ = 0;
    // Emit the profiling report (called at the end of Run(); also the point
    // where the current round's counters are folded into the cross-round ones).
    void weight_prof_finish_round();
    void weight_prof_report();

    // Vulkan pipeline cache (VK_PIPELINE_CACHE=1). Serialises compiled
    // VkPipeline binaries to disk so a subsequent LoadModel on the same device
    // can skip per-shader driver compilation. The cache is device-specific:
    // Vulkan's pipeline cache header embeds the device UUID, vendor ID, and
    // driver info, so a mismatched cache is silently discarded by the driver
    // (the cache simply misses, and pipelines rebuild from SPIR-V).
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    bool pipeline_cache_enabled_ = false;
    std::string pipeline_cache_path_;

    void LoadPipelineCache();
    void SavePipelineCache();

    // SPIR-V source for this model: the archive the .vkopbin itself carries.
    // onnx2vkop always embeds one, and libvkop carries no built-in SPIR-V, so
    // this is the only source a shipping binary has -- there is deliberately no
    // environment override, which could otherwise substitute different kernels
    // at run time. Null means the model has no archive: every op then has
    // nothing to build a pipeline from and fails by name at build time. The
    // archive is
    // copied out of the model mmap, so only the shader blobs a model actually
    // fires become resident: the trtexec-style "extract only what's needed"
    // property that avoids baking every libvkop shader into every driver.
    std::unique_ptr<ShaderArchive> shader_archive_;

    // The kernel selection the .vkopbin records (Model.kernel_plans), copied
    // out of the transient load::VkModel because ops outlive it. Empty for a
    // file written before the field existed: LoadModel then derives each key
    // from the built-in table in core/ShaderKeys.hpp exactly as it always did.
    std::vector<vkop::core::KernelPlan> kernel_plans_;

    // The key this node's op should be looked up under: the plan's answer when
    // the file carries one, else the built-in OpType table. `plan` is set to
    // the row used (nullptr when the fallback ran) for diagnostics.
    std::string kernel_key_for_node(const load::Node &n, vkop::ops::OpType type,
                                    int op_fp16,
                                    const vkop::core::KernelPlan **plan) const;

  public:
    // Entry count of the loaded archive, 0 when there is none. The bench
    // reports this so an A/B can tell whether the model actually carried one.
    size_t shader_archive_entries() const {
        return shader_archive_ ? shader_archive_->entry_count() : 0;
    }

    // Levels per graph-mode segment for the following Run()s (0 = default
    // 64). Segments are recorded and submitted progressively, so this sets
    // how CPU recording overlaps GPU work, and the best value depends on how
    // much GPU work a level carries: Qwen3.5-0.8B decode (q=1) is fastest at
    // 64, a 2..8-row speculative verify at 48. VKOP_GRAPH_SEGMENT, when set,
    // overrides this for A/B runs.
    void set_graph_segment(int levels) { graph_segment_hint_ = levels; }
    int graph_segment() const { return graph_segment_hint_; }

    // Per-position state history for speculative decoding (see
    // Operator::set_state_history): while on, LinearAttention / Conv1d keep the
    // state after each of the first seq-1 tokens of the last Run().
    void set_state_history(bool on) {
        for (auto &op : node_ops_)
            if (op) op->set_state_history(on);
    }
    // The window holding graph output `state_out_name`'s state after `keep`
    // tokens of the last Run() (1 <= keep < seq). False when no op keeps that
    // history -- including a model whose embedded shaders predate it -- in
    // which case the caller must not resume from a partial verify.
    bool state_history_window(const std::string &state_out_name, int keep,
                              std::shared_ptr<VulkanBuffer> &buf,
                              VkDeviceSize &offset, VkDeviceSize &bytes) const {
        auto t = GetOutput(state_out_name);
        if (!t) return false;
        auto res = t->gpu_buffer();
        VkBuffer root = VK_NULL_HANDLE;
        VkDeviceSize off = 0;
        if (auto b = std::dynamic_pointer_cast<VulkanBuffer>(res)) {
            root = b->getBuffer();
            off = b->abs_offset();
        } else if (auto v = std::dynamic_pointer_cast<VulkanBufferView>(res)) {
            root = v->getBuffer()->getBuffer();
            off = v->getBuffer()->abs_offset() + v->getOffset();
        } else {
            return false;
        }
        for (const auto &op : node_ops_)
            if (op && op->state_history_window(root, off, keep, buf, offset,
                                               bytes))
                return true;
        return false;
    }

    // Drop every op's cached recording (back to FRESH) so the next Run()
    // re-records all. Call across a phase boundary where shapes change en masse
    // (e.g. prefill q_len=L → decode q_len=1): partial replay across such a
    // boundary leaves mid-graph tensors at stale shapes and corrupts
    // downstream.
    void invalidate_replay() {
        // Shape-input readback caches (option C) must drop across a phase
        // boundary regardless of replay mode: a value_dynamic=false shape
        // tensor is round-invariant WITHIN a phase, but prefill→decode changes
        // shapes en masse. Cheap (virtual no-op on non-Reshape ops).
        for (auto &op : node_ops_)
            op->invalidate_shape_cache();
        // The per-level readback map is phase-specific (prefill vs decode run
        // different op paths); re-learn it on the first Run() of the new phase.
        level_readback_.clear();
        // graph segment replay 也需要在 phase 边界清掉: prefill→decode 的
        // segment 划分 (graph_readbacks>0 vs =0) 可能不同, 硬比对会误命中.
        segment_buf_ranges_.clear();
        segment_replay_hit_this_round_.clear();
        segment_op_indices_.clear();
        // The cached RECORDINGS themselves must go: they were recorded against
        // the previous phase's shapes, and a hit segment re-submits them
        // verbatim without running any op. Leaving them here is what made a
        // multi-turn conversation crash under replay: the hit bookkeeping was
        // cleared but the command buffers it refers to were not, so the first
        // round of the new prompt replayed the old prompt's graph (measured:
        // single-turn decode fine, second prompt SIGSEGV).
        // graph_cmds_ 可能已经提交在 GPU 上; 销毁 command buffer 前先等设备
        // 空闲, 同时释放 DGC 的 preprocess/token 区域.
        if (m_cmdpool_) {
            auto dev = m_cmdpool_->getVulkanDevice();
            if (dev) {
                dev->wait_all_done();
            }
        }
        for (auto &op : node_ops_)
            op->retire_dgc();
        graph_prims_.clear();
        graph_cmds_.clear();
        // ...and the warm-up has to restart with them, or the very next round
        // computes `warm` from the previous phase's round counter and treats
        // those empty slots as replayable.
        segment_replay_round_ = 0;
        // The per-round split comparison is phase-specific too: the instance
        // predicates flip at the boundary, so forget the previous split
        // instead of treating the new phase's split as a drift.
        seg_replay_rounds_valid_ = false;
        if (!replay_mode_)
            return;
        for (auto &op : node_ops_)
            op->force_replay_refresh();
        for (auto &s : replay_live_shapes_)
            s.clear();
    }

  public:
    // Constructor
    Runtime(const std::shared_ptr<VulkanCommandPool> &cmdpool,
            std::string model_path, int precision, std::string cache_dir = "");
    Runtime(const std::shared_ptr<VulkanCommandPool> &cmdpool,
            std::string model_path, std::string cache_dir = "");

    ~Runtime();

    // Load cache if available
    void LoadCache();

    void LoadModel();

    // Get input tensor by name
    std::shared_ptr<ITensor> GetInput(const std::string &name = "") const;

    // Names of every graph input, in the order the vkopbin declared them.
    // Lets a caller (vkop-bench, a debug dumper) iterate all inputs by name
    // without parsing the .vkopbin a second time via load::VkModel.
    std::vector<std::string> ListInputNames() const;

    // Counterpart to ListInputNames for outputs. Same sorted-for-
    // determinism contract.
    std::vector<std::string> ListOutputNames() const;

    // Resize a graph input to the caller's actual shape and recreate its SSBO
    // at the new size. Used by the LLM driver: the model records symbolic
    // dims (e.g. past_key_values kv_len=1) but the real prefill tensor has a
    // concrete shape (kv_len=0). Must be called after LoadModel, before Run.
    void ResizeInput(const std::string &name,
                     const std::vector<uint32_t> &dims);

    // Get output tensor by name
    std::shared_ptr<ITensor> GetOutput(const std::string &name = "") const;

    // Get any named tensor (input, initializer, or node output) by name.
    // Returns nullptr if not found. For inspecting intermediates after Run.
    std::shared_ptr<ITensor> GetTensor(const std::string &name) const;

    // List all named tensors (inputs, initializers, node outputs). For
    // driver-side dump-all diagnostics comparing against ORT intermediates.
    std::vector<std::pair<std::string, std::shared_ptr<ITensor>>>
    ListTensors() const;

    // Get initializer tensor by name, for test only
    std::shared_ptr<ITensor> GetInitializer(const std::string &name) const;

    // Segment-replay debug: checksum a node's output(s) by NODE INDEX after a
    // Run(). Returns a list of (dtype_name, byte_checksum, nbytes) per output
    // of the node, or an empty vector when the index is out of range. The
    // checksum runs a copyToCPU (post-Run: every segment is already waited).
    struct NodeOutInfo {
        std::string op;   // producing op's node name
        std::string dtype;
        uint64_t cksum = 0;
        size_t bytes = 0;
    };
    std::vector<NodeOutInfo> node_outputs_checksum(int node_idx) const;

    // should be called before loading model
    void TraceNode(const std::string &name);

    double Run();

    void ReadResult();

    void setPrecision(int precision) { precision_ = precision; }

    int getPrecision() const { return precision_; }

    // Select the buffer (SSBO) backend for subsequently-loaded operators.
    // Marked explicit: LoadModel then honours it verbatim and refuses an
    // image-capable request on a device that cannot run images, rather than
    // overriding a deliberate choice.
    void set_backend_buffer(bool b) {
        backend_buffer_ = b;
        backend_buffer_explicit_ = true;
    }
    bool get_backend_buffer() const { return backend_buffer_; }

    // Initializers LoadModel must NOT allocate or fill -- they are paged.
    //
    // Skipping only the upload saves no memory: the buffer is still allocated at
    // full size (measured: a skipped 170 MiB weight still cost its 170 MiB).
    // What actually saves device memory is pointing every paged weight into a
    // SHARED ARENA, so N weights that are never live at the same time cost one
    // arena instead of the sum of their sizes. LoadModel therefore:
    //
    //   1. allocates ONE device-local arena big enough for the largest paged
    //      weight (or the sum, if the caller wants them all resident);
    //   2. binds each paged weight's tensor to a sub-range of it
    //      (alias_storage_buffer_range, so the op still sees a normal SSBO of
    //      the right size at the right offset);
    //   3. does not upload their bytes -- a pager writes them
    //      (WeightPager::page_in_*).
    //
    // Compatibility is the point of a per-name list with an empty default: a
    // Runtime that is never told anything uploads every initializer exactly as
    // before.
    //
    // Fail-closed, because an unfilled weight is a silent-wrong-answer hazard:
    //   * only float/quantized buffer-backed weights may be paged; int64/int32
    //     host-authoritative constants, the unified (-u) region and
    //     image-backed weights are refused;
    //   * each weight gets its OWN arena slot unless `share_slots` is set, so
    //     the default cannot alias two live weights by accident. With
    //     `share_slots`, slots are reused in declaration order -- the caller
    //     asserts that the weights are never live at the same time, which is
    //     the single-consuming-level property bands rest on;
    //   * what was skipped is reported, so a driver can assert the set it asked
    //     for is the set that took effect.
    //
    // Must be called before LoadModel(). The plan type is PagedArenaPlan,
    // declared above Runtime.
    void set_paged_initializers(PagedArenaPlan plan) {
        paged_shared_slot_ = plan.share_slots;
        paged_plan_ = std::move(plan);
        unloaded_inits_.clear();
        unloaded_inits_.reserve(paged_plan_.names.size() * 2);
        for (const auto &n : paged_plan_.names) unloaded_inits_.emplace(n, 1);
    }
    bool is_unloaded_initializer(const std::string &name) const {
        return unloaded_inits_.count(name) != 0;
    }
    // Names LoadModel actually routed to the arena, in load order. Empty unless
    // a paged plan named something that reached the buffer path.
    const std::vector<std::string> &unloaded_initializers() const {
        return unloaded_taken_;
    }
    // The shared arena the paged weights were bound into, or null when nothing
    // was paged. A driver hands this to WeightPager so the two agree on which
    // bytes are which weight.
    std::shared_ptr<VulkanBuffer> paged_arena() const { return paged_arena_; }
    // Byte offset of a paged weight inside the arena (0 when not paged). The
    // pager needs it: a weight's bytes go to its slot, not to offset 0.
    size_t paged_arena_offset(const std::string &name) const {
        auto it = paged_offsets_.find(name);
        return it == paged_offsets_.end() ? 0 : it->second;
    }

    // Turn on per-op GPU timestamp profiling programmatically. Same path
    // VKOP_SUBMIT_PROF=1 takes; setting the flag here before the first
    // Run() gets the query pool allocated without needing an env var, so a
    // driver can produce a --profile-out JSON dump on demand. Idempotent;
    // the pool survives across Run()s and each call overwrites the last
    // results, so a consumer can read timings from any run.
    void enable_submit_profiling() { submit_prof_ = true; }
    bool submit_profiling_enabled() const { return submit_prof_; }
    // Turn on activation buffer reuse programmatically. Same path
    // VKOP_ACTIVATION_REUSE=1 takes, for a driver whose graph has
    // large intermediates (a video/image DiT or VAE decoder): without reuse
    // every intermediate keeps its own buffer, so a high-resolution decode
    // runs out of memory even though most of those buffers are dead at any
    // given moment. Read at Run() entry, so call it before the first Run().
    void enable_activation_reuse() { act_reuse_requested_ = true; }
    bool activation_reuse_enabled() const { return act_reuse_requested_; }
    const std::vector<NodeTiming> &last_run_timings() const {
        return last_run_timings_;
    }
    // Nanoseconds per Vulkan timestamp tick on this device (from
    // VkPhysicalDeviceLimits::timestampPeriod). Only meaningful once
    // enable_submit_profiling() has been set and Run() has captured
    // timestamps; before that it is the vkop default 1.0f.
    float timestamp_period_ns() const { return timestamp_period_; }

    void RegisterPostProcess(
        ops::OpType ops,
        const std::unordered_map<std::string, std::string> &attributes,
        const std::vector<std::shared_ptr<ITensor>> &inputs,
        const std::vector<std::shared_ptr<ITensor>> &outputs);

    // Declare graph outputs whose value THIS round's caller will not read, so
    // Run() can skip the nodes that exist only to produce them.
    //
    // The motivating case: a chunked prefill runs the whole graph N times and
    // needs `logits` (plus the TopK registered on it) only for the LAST chunk,
    // yet every chunk pays for the LM head (~39 ms at m=256) and for TopK
    // (~27 ms). Those are the largest single ops in a prefill chunk.
    //
    // What is skipped is derived from the graph, never assumed: a node is
    // skippable only when (a) it is not needed, transitively, by ANY output
    // that is still live, and (b) it does no host work and its recording does
    // not change per round -- i.e. it is a pure GPU producer of dead bytes.
    // That keeps the rule honest for ops with side effects (in-place KV writes,
    // host-readback shape chains) which must run even if nobody reads them.
    //
    // The declaration applies to the next Run() only; Run() clears it, so a
    // caller must re-declare every round it wants the skip. Empty (the default)
    // means "everything is live", which is the behaviour every existing driver
    // already gets.
    void set_unused_outputs(const std::vector<std::string> &names) {
        unused_outputs_.assign(names.begin(), names.end());
    }
    // Whether the last Run() actually skipped anything (and how many nodes).
    // Diagnostic only: lets a driver/tests assert the declaration took effect
    // instead of trusting that the shapes were what the policy expected.
    int last_run_skipped_nodes() const { return last_run_skipped_nodes_; }

    // ---- per-level hook: the seam a weight pager attaches to ----
    //
    // Called at the top of each level, BEFORE that level records anything, with
    // the level index. A pager uses it to move the band this level reads into
    // its resident buffer so the level finds it there.
    //
    // Why a hook and not a pager inside Runtime: the copy has to be its own
    // submit (it is a transfer, and a replayed segment skips re-recording but
    // not the memory it reads -- see tools/probes/weight_paging_probe.cpp,
    // which measured that arrangement exact).
    //
    // Runtime does NOT flush before calling it, and does not need to: a band is
    // read by exactly one level (measured 312/313 weights on llm.vkopbin), so
    // the still-unsubmitted segment for earlier levels cannot read the band
    // being written, and the copy may execute before that segment. What must
    // hold is only that the copy precedes THIS level's dispatches, which it
    // does because this level has not started recording. A caller that paged a
    // band shared by two levels would get a stale read, not an error, which is
    // why the band derivation refuses to declare a shared weight.
    //
    // Measured: with a hook installed the seam is exact on a 6-level chain,
    // including under warm segment replay. A driver that does not page pays one
    // null check per level. The hook must not call back into Run(), and must
    // leave the GPU idle when it returns (a synchronous submit+wait), which is
    // what WeightPager::page_in_* does.
    void set_level_hook(std::function<void(size_t)> hook,
                        std::function<bool(size_t)> runs_at = {}) {
        level_hook_ = std::move(hook);
        level_hook_runs_at_ = std::move(runs_at);
    }
    // Whether a level hook is installed (so a driver can skip the per-level
    // branch entirely by choosing a different path).
    bool has_level_hook() const { return static_cast<bool>(level_hook_); }

    // ---- weight-paging pipeline seam ----
    // A level hook may page a band in ASYNCHRONOUSLY: the copy returns a
    // timeline signal before it has executed, the hook hands that signal back
    // through add_pending_level_wait(), and every command recorded for the
    // current level then waits on it before running. This removes the host
    // stall of the synchronous submit+wait from the level seam and, for a band
    // whose bytes are not read by an earlier in-flight level, lets the copy
    // overlap the previous level's dispatches.
    //
    // False in the secondary-command (VKOP_SEC_CMD) and segment-replay modes:
    // a secondary's wait list is dropped by vkCmdExecuteCommands, and a
    // replayed segment is re-submitted after clearWaits(). A pager must page in
    // synchronously when this is false.
    bool async_level_wait_supported() const { return seam_async_ok_; }
    void add_pending_level_wait(VkSemaphore semaphore, uint64_t value) {
        if (semaphore != VK_NULL_HANDLE) {
            pending_level_waits_.push_back(LevelWait{semaphore, value});
        }
    }
    // Number of concurrent levels this graph executes. A pager derives its
    // bands from the same level numbers (WeightPager::add_bands_from_graph).
    size_t level_count() const { return level_node_indices_.size(); }
    // Weight-paging validation: the earliest level in the schedule the next
    // Run() will execute that reads each initializer, keyed by initializer
    // name. If activation reuse is requested, applies the same ALAP level
    // rewrite Run() performs before its first round, so a paging plan derived
    // from the file's level table can be checked against what will actually
    // run. Call after LoadModel() and before the first Run().
    std::unordered_map<std::string, size_t>
    initializer_first_read_levels();
};

} // namespace core
} // namespace vkop

#endif // CORE_RUNTIME_HPP_
