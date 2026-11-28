// Copyright 2025 @junka
//
// Put expert e's weights into MoE slot (layer, s).
//
// The converter (model/pypi/onnx2vkop/moe_paging.py) leaves each MoE layer
// with top_k expert "slots": ordinary initializers, one per projection, read
// by the expert MatMuls (B operand, transB=1) and loaded with experts
// 0..top_k-1. It also ships a catalog of where EVERY expert's projections live
// in the checkpoint, in exactly the slots' layout -- (out, in) 16-bit floats --
// and refuses to write the tables if a pass changed a slot's layout. So moving
// an expert in is a copy (plus bf16 <-> fp16, WeightPager's conversion), and
// this class is only the bookkeeping around WeightPager::page_in_sources:
// which file range is expert e of layer l's gate_proj, which buffer is slot s,
// and what is resident where.
//
// Like WeightPager it never touches a buffer inside Runtime::Run(): a page-in
// is a separate submit+wait, between runs (or at a level seam that has
// settled the device -- the routing driver's job, not this class's).

#ifndef CORE_MOE_EXPERT_PAGER_HPP_
#define CORE_MOE_EXPERT_PAGER_HPP_

#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/WeightPager.hpp"
#include "model/load.hpp"

namespace vkop {
namespace core {

class MoeExpertPager {
  public:
    static constexpr const char *kProjs[3] = {"gate_proj", "up_proj",
                                              "down_proj"};

    struct Assignment {
        int layer = -1;
        int slot = -1;
        int expert = -1;
    };

    // Reads and checks the model's MoE tables. Throws on a dense model (no
    // tables), and on any table that does not describe a complete, uniform
    // paging plan: every (layer, slot, proj) has a slot initializer, every
    // (layer, proj) has experts 0..E-1, and each catalog row is byte-for-byte
    // the size and shape of the slot it may be copied into.
    MoeExpertPager(const load::VkModel &model, const std::string &vkopbin_path)
        : top_k_(model.moe_top_k), num_experts_(model.moe_num_experts),
          layers_(static_cast<int>(model.moe_router_outputs.size())),
          router_(model.moe_router_outputs) {
        if (top_k_ <= 0 || num_experts_ < top_k_ || layers_ <= 0) {
            throw std::runtime_error(
                "MoeExpertPager: the model has no MoE paging tables (top_k=" +
                std::to_string(top_k_) + ", experts=" +
                std::to_string(num_experts_) + ", layers=" +
                std::to_string(layers_) + ")");
        }
        std::string dir;
        const auto slash = vkopbin_path.find_last_of('/');
        if (slash != std::string::npos) dir = vkopbin_path.substr(0, slash + 1);

        for (const auto &e : model.moe_experts) {
            const int p = proj_index_(e.proj);
            check_lpe_(e.layer, p, e.expert_id, "catalog row");
            auto key = std::make_tuple(e.layer, p, e.expert_id);
            if (catalog_.count(key)) {
                throw std::runtime_error("MoeExpertPager: duplicate catalog "
                                         "row for layer " +
                                         std::to_string(e.layer) + " " +
                                         e.proj + " expert " +
                                         std::to_string(e.expert_id));
            }
            PagedSource s;
            s.path = dir + e.source;
            s.offset = e.offset;
            s.size = e.size;
            s.src_dtype = e.dtype;
            s.group = std::to_string(e.layer) + "." + e.proj;
            catalog_.emplace(key, std::make_pair(std::move(s), e.dims));
        }
        if (catalog_.size() != static_cast<size_t>(layers_) * 3 * num_experts_) {
            throw std::runtime_error(
                "MoeExpertPager: catalog has " +
                std::to_string(catalog_.size()) + " row(s), want layers x 3 x "
                "experts = " +
                std::to_string(static_cast<size_t>(layers_) * 3 * num_experts_));
        }

        resident_.assign(static_cast<size_t>(layers_) * top_k_, -1);
        for (const auto &s : model.moe_slots) {
            const int p = proj_index_(s.proj);
            if (s.slot < 0 || s.slot >= top_k_) {
                throw std::runtime_error("MoeExpertPager: slot " + s.name +
                                         " index " + std::to_string(s.slot) +
                                         " outside top_k");
            }
            check_lpe_(s.layer, p, s.expert_id, "slot " + s.name);
            auto key = std::make_tuple(s.layer, s.slot, p);
            if (slots_.count(key)) {
                throw std::runtime_error("MoeExpertPager: two initializers "
                                         "for one slot (" + s.name + ")");
            }
            auto it = model.initializers.find(s.name);
            if (it == model.initializers.end()) {
                throw std::runtime_error("MoeExpertPager: slot initializer " +
                                         s.name + " is not in the model");
            }
            const auto &init = it->second;
            if (init.dtype != "float16" && init.dtype != "bfloat16") {
                throw std::runtime_error("MoeExpertPager: slot " + s.name +
                                         " is " + init.dtype +
                                         "; experts page into 16-bit floats");
            }
            // Every expert of this (layer, proj) must fit the slot exactly:
            // a smaller source would leave the tail of the previous expert.
            for (int e = 0; e < num_experts_; ++e) {
                const auto &row = catalog_.at(std::make_tuple(s.layer, p, e));
                if (row.second != init.dims || row.first.size != init.size) {
                    throw std::runtime_error(
                        "MoeExpertPager: expert " + std::to_string(e) + " of " +
                        row.first.group + " (" +
                        std::to_string(row.first.size) +
                        " bytes) does not match slot " + s.name + " (" +
                        std::to_string(init.size) + " bytes)");
                }
            }
            slots_.emplace(key, s.name);
            auto &r = resident_[idx_(s.layer, s.slot)];
            if (r != -1 && r != s.expert_id) {
                throw std::runtime_error("MoeExpertPager: slot " + s.name +
                                         " disagrees with its siblings on "
                                         "the resident expert");
            }
            r = s.expert_id;
        }
        if (slots_.size() != static_cast<size_t>(layers_) * top_k_ * 3) {
            throw std::runtime_error(
                "MoeExpertPager: " + std::to_string(slots_.size()) +
                " slot initializer(s), want layers x top_k x 3 = " +
                std::to_string(static_cast<size_t>(layers_) * top_k_ * 3));
        }
    }

    int layers() const { return layers_; }
    int top_k() const { return top_k_; }
    int num_experts() const { return num_experts_; }
    // Layer l's router TopK indices output (int32 [tokens, top_k]).
    const std::string &router_output(int layer) const {
        return router_.at(static_cast<size_t>(layer));
    }
    // The expert whose weights slot (layer, slot) holds now.
    int resident(int layer, int slot) const {
        return resident_.at(idx_(layer, slot));
    }

    // Move the assigned experts in: one submit for all of them. An assignment
    // whose expert is already resident costs nothing. The resident table is
    // updated only after the copy has completed, so a failed page-in leaves it
    // describing what the buffers held before.
    PageStats page(WeightPager &pager, const std::vector<Assignment> &todo) {
        std::vector<PagedSource> srcs;
        std::vector<std::pair<size_t, int>> moved;
        for (const auto &a : todo) {
            if (a.slot < 0 || a.slot >= top_k_) {
                throw std::runtime_error("MoeExpertPager: slot " +
                                         std::to_string(a.slot) +
                                         " outside top_k");
            }
            check_lpe_(a.layer, 0, a.expert, "assignment");
            if (resident(a.layer, a.slot) == a.expert) continue;
            for (int p = 0; p < 3; ++p) {
                PagedSource s =
                    catalog_.at(std::make_tuple(a.layer, p, a.expert)).first;
                s.name = slots_.at(std::make_tuple(a.layer, a.slot, p));
                srcs.push_back(std::move(s));
            }
            moved.emplace_back(idx_(a.layer, a.slot), a.expert);
        }
        PageStats st = pager.page_in_sources(srcs);
        for (const auto &m : moved) resident_[m.first] = m.second;
        return st;
    }

    PageStats page(WeightPager &pager, int layer, int slot, int expert) {
        return page(pager, {{layer, slot, expert}});
    }

  private:
    size_t idx_(int layer, int slot) const {
        return static_cast<size_t>(layer) * top_k_ + slot;
    }

    static int proj_index_(const std::string &proj) {
        for (int i = 0; i < 3; ++i) {
            if (proj == kProjs[i]) return i;
        }
        throw std::runtime_error("MoeExpertPager: unknown projection '" + proj +
                                 "'");
    }

    void check_lpe_(int layer, int proj, int expert,
                    const std::string &what) const {
        if (layer < 0 || layer >= layers_ || proj < 0 || proj >= 3 ||
            expert < 0 || expert >= num_experts_) {
            throw std::runtime_error(
                "MoeExpertPager: " + what + " out of range (layer " +
                std::to_string(layer) + ", expert " + std::to_string(expert) +
                "; model has " + std::to_string(layers_) + " layer(s), " +
                std::to_string(num_experts_) + " expert(s))");
        }
    }

    int top_k_ = 0;
    int num_experts_ = 0;
    int layers_ = 0;
    std::vector<std::string> router_;
    // (layer, proj, expert) -> (source, stored dims)
    std::map<std::tuple<int, int, int>,
             std::pair<PagedSource, std::vector<uint32_t>>>
        catalog_;
    // (layer, slot, proj) -> initializer name
    std::map<std::tuple<int, int, int>, std::string> slots_;
    std::vector<int> resident_;
};

} // namespace core
} // namespace vkop

#endif // CORE_MOE_EXPERT_PAGER_HPP_
