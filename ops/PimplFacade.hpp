// Copyright 2025 @junka
#ifndef OPS_PIMPL_FACADE_HPP_
#define OPS_PIMPL_FACADE_HPP_

#include "ops/Operator.hpp"
#include <memory>
#include <utility>

// PIMPL façade base for op headers. Each public op class (Relu, Add, ...)
// derives from PimplFacade and holds a `std::unique_ptr<Operator> impl_`
// that is either the ImageImpl (e.g. ReluImage) or the BufferImpl
// (e.g. <Op>Buffer (e.g. ReluBuffer)), selected at construction. PimplFacade
// forwards the full public API the runtime/tests drive to impl_:
// set_runtime_device, setAttribute, onExecute, get_record, get_type,
// set_name/get_name, enable_trace/disable_trace,
// set_required_subgroup_size. The impl owns its own
// pipeline/command-buffer/descriptor state; the façade's stays null.
//
// The façade passes an empty Operator base ctor so it never builds a pipeline
// of its own — all dispatch flows through impl_.

namespace vkop {
namespace ops {

class PimplFacade : public Operator {
  public:
    // Empty façade: no descriptor layout and no shader, so set_runtime_device
    // is overridden below to forward to impl_ and the base class's
    // resolve_primary_spv()/pipeline build never runs here. impl_ is assigned
    // by the derived class ctor body.
    PimplFacade(OpType type)
        : Operator(type, std::vector<VkDescriptorType>{}, 0, 0) {}

    void set_runtime_device(const std::shared_ptr<VulkanDevice> &dev,
                            const std::shared_ptr<VulkanCommandPool> &cmdpool,
                            VkPipelineCache cache = VK_NULL_HANDLE) override {
        impl_->set_runtime_device(dev, cmdpool, cache);
    }
    // The facade's own spv_ is null/0 (it builds no pipeline), so overriding
    // the base without forwarding would just silently write fields nobody
    // reads. Route to the impl_ that actually builds the pipeline.
    void override_spv(const uint32_t *spv, uint32_t spv_len) override {
        impl_->override_spv(spv, spv_len);
    }
    void set_shader_archive(const vkop::core::ShaderArchive *archive) override {
        impl_->set_shader_archive(archive);
    }
    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        impl_->setAttribute(attributes);
    }
    void onExecute(const std::vector<std::shared_ptr<core::ITensor>> &inputs,
                   const std::vector<std::shared_ptr<core::ITensor>> &outputs,
                   int id) override {
        impl_->onExecute(inputs, outputs, id);
    }
    std::shared_ptr<VulkanCommandBuffer> get_record() override {
        return impl_->get_record();
    }
    OpType get_type() override { return impl_->get_type(); }
    bool bda_pipeline_ready() const override {
        return impl_->bda_pipeline_ready();
    }
    bool bda_dispatched() const override { return impl_->bda_dispatched(); }
    void retire_dgc() override { impl_->retire_dgc(); }
    bool uses_buffer_backend() const override {
        return impl_->uses_buffer_backend();
    }
    void set_name(const std::string &name) override { impl_->set_name(name); }
    const std::string &get_name() const override { return impl_->get_name(); }
    void enable_trace() override { impl_->enable_trace(); }
    void disable_trace() override { impl_->disable_trace(); }
    void release_recorded_bindings(
        std::vector<std::shared_ptr<VulkanResource>> &keep_alive) override {
        impl_->release_recorded_bindings(keep_alive);
    }
    void set_required_subgroup_size(uint32_t size) override {
        impl_->set_required_subgroup_size(size);
    }
    void enable_replay(bool v) override { impl_->enable_replay(v); }
    bool replay_cached() const override { return impl_->replay_cached(); }
    void force_replay_refresh() override { impl_->force_replay_refresh(); }
    void invalidate_shape_cache() override { impl_->invalidate_shape_cache(); }
    void set_state_history(bool on) override { impl_->set_state_history(on); }
    bool state_history_window(VkBuffer state_buf, VkDeviceSize state_off,
                              int keep, std::shared_ptr<VulkanBuffer> &buf,
                              VkDeviceSize &offset,
                              VkDeviceSize &bytes) const override {
        return impl_->state_history_window(state_buf, state_off, keep, buf,
                                           offset, bytes);
    }
    void set_input_value_dynamic(const std::vector<bool> &vd) override {
        impl_->set_input_value_dynamic(vd);
    }
    void set_host_target_shape(const std::vector<int> &dims) override {
        impl_->set_host_target_shape(dims);
    }
    void set_prof_query(VkQueryPool pool, uint32_t base) override {
        impl_->set_prof_query(pool, base);
    }
    // Same forwarding trap as dump_fingerprint: the hook is read by the
    // impl_ that actually dispatches, so installing it on the façade would
    // leave the impl's copy null and silently profile nothing.
    void set_bind_prof_hook(BindProfHook hook) override {
        impl_->set_bind_prof_hook(std::move(hook));
    }
    void
    set_graph_cmd(const std::shared_ptr<VulkanCommandBuffer> &cmd) override {
        impl_->set_graph_cmd(cmd);
    }
    void repoint_graph_cmd(
        const std::shared_ptr<VulkanCommandBuffer> &cmd) override {
        impl_->repoint_graph_cmd(cmd);
    }
    // The façade's own fp_passes_/replay_state_ are always empty: every
    // dispatch happens inside impl_, so anything that wants to observe what
    // ran (a harness dumping the fingerprint, a test asserting the recorded
    // passes) has to read the impl's state. Without these two forwardings
    // dump_fingerprint() on a façade op prints "0 submit(s)" no matter how
    // many dispatches went into the command buffer.
    void dump_fingerprint() const override { impl_->dump_fingerprint(); }
    std::vector<PassInfo> recorded_passes() const override {
        return impl_->recorded_passes();
    }
    // Same reason as the two above: the route tag is set inside impl_'s
    // execute(), so the façade must read it there.
    std::string route_tag() const override { return impl_->route_tag(); }
    std::string route_info() const override { return impl_->route_info(); }
    // Segment replay 结构门控: has_host_side_effects() 在 impl_ 上判定.
    // Façade 默认返回 false 会让 Runtime 误以为该 op 无副作用, 错误地
    // 允许 replay.
    bool has_host_side_effects() const override {
        return impl_->has_host_side_effects();
    }
    // Same forwarding trap: a façade-level default false would let Runtime
    // replay an Attention segment whose push constants carry per-round kv_len.
    bool recording_changes_per_round() const override {
        return impl_->recording_changes_per_round();
    }
    // The instance answer lives on impl_, which runs execute(); a façade-level
    // default would keep every façade op on the conservative type answer.
    bool did_host_work_last_round() const override {
        return impl_->did_host_work_last_round();
    }
    // Same forwarding trap: the alias answer is recorded inside impl_'s
    // execute(), so a façade-level default would report "wrote" forever and
    // keep the write-site guard misfiring on the producer.
    bool did_alias_output_last_round() const override {
        return impl_->did_alias_output_last_round();
    }
    void set_did_alias_output_last_round(bool v) override {
        impl_->set_did_alias_output_last_round(v);
    }
    // Same forwarding trap as recording_changes_per_round: the parameter SSBO
    // lives on impl_, so a façade-level default would silently never refresh
    // it on a replayed segment.
    bool refresh_dynamic_params(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        return impl_->refresh_dynamic_params(inputs, outputs);
    }    // 同 route_tag 的转发陷阱: current_fingerprint() 在 impl_ 上填充.
    const std::vector<PassFingerprint> &current_fingerprint()
        const override {
        return impl_->current_fingerprint();
    }
    // Same forwarding trap as dump_fingerprint: the indirect buffer lives in
    // impl_, so a façade-level call without this would silently read nothing.
    std::vector<uint32_t> debug_indirect_grid() override {
        return impl_->debug_indirect_grid();
    }

  protected:
    std::unique_ptr<Operator> impl_;

  private:
    // PimplFacade is not itself an op — forward execute() to impl_. (The
    // runtime drives ops through onExecute, which the façade already
    // forwards; this is only needed to satisfy the pure-virtual contract
    // so the façade class is concrete when constructed standalone in tests.)
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        impl_->onExecute(inputs, outputs, 0);
    }
};

} // namespace ops
} // namespace vkop

#endif // OPS_PIMPL_FACADE_HPP_
