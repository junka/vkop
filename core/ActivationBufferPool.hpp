// Copyright 2026
#ifndef CORE_ACTIVATION_BUFFER_POOL_HPP_
#define CORE_ACTIVATION_BUFFER_POOL_HPP_

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <string>
#include <memory>
#include <unordered_map>
#include <vector>

#include "vulkan/VulkanBuffer.hpp"

namespace vkop {
namespace core {

// Runtime-owned activation buffer pool, active (on this thread) only while
// that Runtime records a round with VKOP_ACTIVATION_REUSE.
//
// Ownership. The pool keeps a strong reference to every buffer it allocates,
// so no pool buffer is ever destroyed in the middle of a round: dropping the
// last tensor/view/binding reference only makes it "unowned" (use_count 1),
// never frees a VkBuffer that already-recorded, not-yet-executed commands
// still access. Unowned buffers return to the free list when the Runtime
// collects them (per level for the buffers it just released, and once per
// round for everything), and only buffers idle for kTrimRounds completed
// rounds are destroyed -- after the round's final wait.
//
// Ordering. A buffer freed at level L is handed out while recording a later
// level; the Runtime separates levels with a barrier that orders shader and
// transfer reads/writes, so the new writer runs after every earlier access.
// Such a buffer is marked reuse_pending until the next device-wide sync,
// because a host write or a separate queue submit into it is NOT ordered by
// that barrier; Tensor::copyToGPUBuffer calls sync_for_host() first.
class ActivationBufferPool {
  public:
    static constexpr uint32_t kTrimRounds = 2;

    class Scope {
      public:
        explicit Scope(ActivationBufferPool *pool) : previous_(current()) {
            current() = pool;
        }
        ~Scope() { current() = previous_; }
        Scope(const Scope &) = delete;
        Scope &operator=(const Scope &) = delete;

      private:
        ActivationBufferPool *previous_;
    };

    static ActivationBufferPool *active() { return current(); }

    ActivationBufferPool() = default;
    ActivationBufferPool(const ActivationBufferPool &) = delete;
    ActivationBufferPool &operator=(const ActivationBufferPool &) = delete;

    std::shared_ptr<VulkanBuffer> acquire(
        std::shared_ptr<VulkanDevice> &dev, size_t bytes,
        VkBufferUsageFlags flags, VkMemoryPropertyFlags properties,
        const void *owner = nullptr) {
        if (pending_build_) {
            pending_build_ = false;
            build_plan(/*save=*/false);
        }
        // Stable id of the requesting tensor (node output), -1 if unknown.
        int id = -1;
        if (owner && ids_ptr_) {
            auto it = ids_ptr_->find(owner);
            if (it != ids_ptr_->end()) id = it->second;
        }
        bool grow = false;
        if (planned_ && id >= 0) {
            auto it = plan_by_id_.find(id);
            if (it == plan_by_id_.end()) {
                grow = true;  // never recorded: pool now, add to the plan
            } else {
                size_t &cur = cursor_[id];
                if (cur < it->second.size()) {
                    const Slot &sl = plan_[it->second[cur]];
                    if (sl.bytes == bytes && sl.flags == flags &&
                        sl.properties == properties &&
                        sl.device == dev.get()) {
                        ++cur;
                        ++plan_hits_;
                        return std::make_shared<VulkanBuffer>(
                            arenas_[sl.arena].buffer, sl.offset, bytes);
                    }
                }
                ++plan_misses_;  // a planned tensor changed: re-record
            }
        }
        auto buf = acquire_pooled(dev, bytes, flags, properties);
        if (grow) grew_ = true;
        if ((recording_ || grow) && id >= 0) {
            Entry &e = *entries_.at(buf->is_view_range() ? buf->parent().get()
                                                          : buf.get());
            e.rec = static_cast<int>(recs_.size());
            recs_.push_back({bytes, flags, properties, level_,
                             static_cast<size_t>(-1), id});
        }
        return buf;
    }
    // Runtime: tensor -> stable id (node index * 16 + output index). The
    // Runtime's table is static for a loaded graph and outlives this pool
    // instance, so the pool borrows it instead of copying the map each round.
    void set_ids(const std::unordered_map<const void *, int> *ids) {
        ids_ptr_ = ids;
    }

    // Ownership overload for callers that build a table per round (tests).
    void set_ids(std::unordered_map<const void *, int> ids) {
        ids_owned_ = std::move(ids);
        ids_ptr_ = &ids_owned_;
    }

    // Runtime: the level now being recorded (lifetimes for the plan).
    void set_level(size_t level) { level_ = level; }
    // Runtime: the device arenas are created on, and where a plan is kept
    // between processes (empty: plan in-process only, from round 1 on).
    void set_device(const std::shared_ptr<VulkanDevice> &dev) { plan_dev_ = dev; }
    void set_plan_path(const std::string &path) {
        if (path == plan_path_) return;
        plan_path_ = path;
        if (!plan_enabled() || path.empty()) return;
        // A plan saved for this input signature replaces the current one
        // (e.g. a sampler's first step has fewer distinct timesteps, so its
        // tensors differ from the later steps').
        FILE *f = std::fopen(path.c_str(), "r");
        if (!f) return;
        std::vector<Rec> recs;
        unsigned long long b = 0, fl = 0, pr = 0, lo = 0, hi = 0;
        int id = 0;
        while (std::fscanf(f, "%llu %llx %llx %llu %llu %d", &b, &fl, &pr, &lo,
                           &hi, &id) == 6)
            recs.push_back({size_t(b), VkBufferUsageFlags(fl),
                            VkMemoryPropertyFlags(pr), size_t(lo), size_t(hi), id});
        std::fclose(f);
        if (recs.empty()) return;
        if (planned_) drop_plan(/*keep_arenas=*/true);
        pending_build_ = false;
        recs_ = std::move(recs);
        recording_ = false;
        build_plan(/*save=*/false);
    }
    bool is_arena(const VulkanBuffer *b) const {
        for (const auto &a : arenas_)
            if (a.buffer.get() == b) return true;
        return false;
    }

  private:
    std::shared_ptr<VulkanBuffer> acquire_pooled(
        std::shared_ptr<VulkanDevice> &dev, size_t bytes,
        VkBufferUsageFlags flags, VkMemoryPropertyFlags properties) {
        const Key key{dev.get(), bytes, flags, properties};
        auto list = free_.find(key);
        if (list != free_.end() && !list->second.empty()) {
            Entry *entry = list->second.back();
            list->second.pop_back();
            take(*entry, bytes);
            ++hits_;
            return entry->buffer;
        }
        // Best fit: the smallest free buffer of the same usage/memory that
        // holds `bytes` and wastes at most fit_slack() x, handed out as an
        // exact-length view so no consumer sees a larger buffer. The view
        // keeps the root alive; the root is free again once the view dies.
        if (best_fit_enabled()) {
            Entry *best = nullptr;
            std::vector<Entry *> *best_list = nullptr;
            const double cap = static_cast<double>(bytes) * fit_slack();
            for (auto &item : free_) {
                const Key &k = item.first;
                if (k.device != dev.get() || k.flags != flags ||
                    k.properties != properties || k.bytes < bytes ||
                    static_cast<double>(k.bytes) > cap || item.second.empty())
                    continue;
                if (!best || k.bytes < best->key.bytes) {
                    best = item.second.back();
                    best_list = &item.second;
                }
            }
            if (best) {
                best_list->pop_back();
                take(*best, bytes);
                ++fit_hits_;
                return std::make_shared<VulkanBuffer>(best->buffer, 0, bytes);
            }
        }
        auto buffer =
            std::make_shared<VulkanBuffer>(dev, bytes, flags, properties);
        auto entry = std::make_unique<Entry>();
        entry->buffer = buffer;
        entry->key = key;
        Entry *e = entry.get();
        entries_.emplace(buffer.get(), std::move(entry));
        ++allocations_;
        e->in_use_bytes = bytes;
        note_in_use(static_cast<int64_t>(bytes));
        return buffer;
    }

  public:
    bool owns(const VulkanBuffer *buffer) const {
        return buffer && entries_.count(buffer) != 0;
    }

    // The Runtime dropped its references to `buffer` (a pool buffer) at a
    // level end. It is free once nothing else owns it; otherwise it is
    // retried at later level ends (a view of it may be the next to die).
    void release(const VulkanBuffer *buffer) {
        auto it = entries_.find(buffer);
        Entry &entry = *it->second;
        if (entry.free || entry.held) return;
        if (!try_free(entry, /*pending=*/true)) {
            entry.held = true;
            held_.push_back(&entry);
        }
    }

    // Level end: retry the buffers still owned by someone at their release.
    void collect_held() {
        size_t keep = 0;
        for (Entry *entry : held_) {
            if (!entry->free && !try_free(*entry, /*pending=*/true)) {
                held_[keep++] = entry;
            } else {
                entry->held = false;
            }
        }
        held_.resize(keep);
    }

    // Scratch leases may be shared by operators of different levels, never
    // within one level; finish_level() ends this level's leases.
    //
    // host_visible: true for a caller that MAPS the buffer on the host (the
    // tile-split-K control header). False -- the default -- for a pure
    // GPU-in/GPU-out scratch (an fp32 GEMM product read only by a pack pass).
    //
    // The distinction is not cosmetic on a discrete GPU. A HOST_VISIBLE|
    // HOST_COHERENT request with no DEVICE_LOCAL resolves to SYSTEM MEMORY
    // behind PCIe (b3: 46 GB heap, memory type 3), so a kernel that deposits
    // M*N*4 bytes per dispatch pays the whole product as a bus transfer.
    // Measured on b3's fp8 cooperative matrix at 2048^3, same SPIR-V and grid:
    //   scratch in VRAM (DEVICE_LOCAL)      16.23 TF/s
    //   scratch in system RAM (HOST only)    1.02 TF/s
    // A 16x difference, and the second number is what every coopmat/int8
    // route was silently getting. Keep host_visible only where it is used.
    std::shared_ptr<VulkanBuffer>
    acquire_scratch(std::shared_ptr<VulkanDevice> &dev, size_t bytes,
                    bool host_visible = false) {
        Scratch *best = nullptr;
        for (auto &entry : scratch_) {
            if (!entry.busy && entry.device == dev.get() &&
                entry.host_visible == host_visible &&
                entry.buffer->getSize() >= bytes &&
                (!best || entry.buffer->getSize() < best->buffer->getSize())) {
                best = &entry;
            }
        }
        if (best) {
            best->busy = true;
            ++scratch_hits_;
            return best->buffer;
        }
        auto buffer = std::make_shared<VulkanBuffer>(
            dev, bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            host_visible ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                         : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        scratch_.push_back({buffer, dev.get(), true, host_visible});
        ++scratch_allocations_;
        return buffer;
    }

    void finish_level() {
        for (auto &entry : scratch_) entry.busy = false;
    }

    // The Runtime's "submit everything recorded so far and wait for the
    // device" for the current round; empty outside a round.
    void set_host_sync(std::function<void()> sync) {
        host_sync_ = std::move(sync);
    }
    // A host write / separate submit is about to touch a reuse_pending buffer.
    void sync_for_host() {
        ++host_syncs_;
        if (host_sync_) host_sync_();
        mark_device_idle();
    }

    // Everything recorded so far has executed: nothing handed out or free is
    // pending any more.
    void mark_device_idle() {
        for (VulkanBuffer *buffer : pending_out_) {
            buffer->set_reuse_pending(false);
        }
        pending_out_.clear();
        for (auto &item : entries_) item.second->pending = false;
    }

    // After the round's final device wait: free every unowned buffer, then
    // destroy the ones that stayed free for kTrimRounds rounds (shapes that
    // stopped occurring) so the cache cannot grow without bound.
    void finish_round() {
        // still held at round end: lives to the last level
        for (auto &r : recs_)
            if (r.free_level == static_cast<size_t>(-1)) r.free_level = level_ + 1;
        mark_device_idle();
        for (Entry *entry : held_) entry->held = false;
        held_.clear();
        for (auto it = entries_.begin(); it != entries_.end();) {
            Entry &entry = *it->second;
            if (!entry.free) {
                try_free(entry, /*pending=*/false);
            } else if (++entry.idle_rounds >= kTrimRounds &&
                       entry.buffer.use_count() == 1) {
                auto &list = free_[entry.key];
                for (size_t i = 0; i < list.size(); ++i) {
                    if (list[i] == &entry) {
                        list[i] = list.back();
                        list.pop_back();
                        break;
                    }
                }
                ++trimmed_;
                it = entries_.erase(it);
                continue;
            }
            ++it;
        }
        level_ = 0;
        cursor_.clear();
        if (recording_) {
            // Save now, build when the next round asks: a last round would
            // otherwise allocate an arena nobody uses.
            recording_ = false;
            save_plan();
            pending_build_ = true;
        } else if (planned_ && plan_misses_ > 0) {
            // a planned tensor changed size: plan again from a pooled round
            drop_plan(/*keep_arenas=*/false);
            recording_ = true;
            recs_.clear();
        } else if (planned_ && grew_) {
            save_plan();  // fold the new tensors in next round
            pending_build_ = true;
        } else if (!planned_ && plan_enabled()) {
            recording_ = true;  // record the next round
            recs_.clear();
        }
        grew_ = false;
        plan_misses_ = 0;
    }

    size_t available_count() const {
        size_t n = 0;
        for (const auto &item : free_) n += item.second.size();
        return n;
    }
    size_t hit_count() const { return hits_; }
    size_t allocation_count() const { return allocations_; }
    size_t owned_count() const { return entries_.size(); }

    void report() const {
        size_t free_bytes = 0, owned_bytes = 0, scratch_bytes = 0;
        for (const auto &item : entries_) {
            owned_bytes += item.second->key.bytes;
            if (item.second->free) free_bytes += item.second->key.bytes;
        }
        for (const auto &entry : scratch_)
            scratch_bytes += entry.buffer->getSize();
        std::fprintf(stderr,
                     "[activation-reuse] alloc=%zu hit=%zu freed=%zu "
                     "trimmed=%zu host_sync=%zu owned=%zu (%.2f MiB) "
                     "free=%.2f MiB scratch_alloc=%zu scratch_hit=%zu "
                     "scratch=%.2f MiB\n",
                     allocations_, hits_, freed_, trimmed_, host_syncs_,
                     entries_.size(), owned_bytes / 1048576.0,
                     free_bytes / 1048576.0, scratch_allocations_,
                     scratch_hits_, scratch_bytes / 1048576.0);
        std::fprintf(stderr,
                     "[activation-reuse] best-fit hits=%zu, live peak %.2f MiB "
                     "(requested bytes in use at once) vs owned %.2f MiB; "
                     "plan %s hits=%zu misses=%zu drops=%zu arenas %.2f MiB\n",
                     fit_hits_, in_use_peak_ / 1048576.0,
                     owned_bytes / 1048576.0, planned_ ? "on" : "off",
                     plan_hits_, plan_misses_, plan_drops_,
                     plan_bytes_ / 1048576.0);
        for (size_t i = 0; i < arenas_.size(); ++i)
            std::fprintf(stderr, "[activation-reuse]   arena %zu: %.2f MiB, %ld view(s) outstanding\n",
                         i, arenas_[i].bytes / 1048576.0,
                         static_cast<long>(arenas_[i].buffer.use_count()) - 1);
        // VKOP_ACTIVATION_REUSE_STATS=2: owned buffers by size (exact-size
        // keying means each size's own concurrent maximum is what stays).
        const char *lv = std::getenv("VKOP_ACTIVATION_REUSE_STATS");
        if (lv && lv[0] == '2') {
            std::unordered_map<size_t, size_t> by_size;
            for (const auto &item : entries_) ++by_size[item.second->key.bytes];
            std::vector<std::pair<size_t, size_t>> v(by_size.begin(),
                                                     by_size.end());
            std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) {
                return a.first * a.second > b.first * b.second;
            });
            for (size_t i = 0; i < v.size() && i < 25; ++i)
                std::fprintf(stderr,
                             "[activation-reuse]   %10.2f MiB x %4zu = %8.1f MiB\n",
                             v[i].first / 1048576.0, v[i].second,
                             v[i].first * v[i].second / 1048576.0);
            std::fprintf(stderr, "[activation-reuse]   %zu distinct sizes\n",
                         v.size());
        }
    }

  private:
    struct Key {
        const VulkanDevice *device;
        size_t bytes;
        VkBufferUsageFlags flags;
        VkMemoryPropertyFlags properties;
        bool operator==(const Key &o) const {
            return device == o.device && bytes == o.bytes &&
                   flags == o.flags && properties == o.properties;
        }
    };
    struct KeyHash {
        size_t operator()(const Key &k) const {
            size_t h = std::hash<const void *>()(k.device);
            h ^= std::hash<size_t>()(k.bytes) + 0x9e3779b97f4a7c15ULL +
                 (h << 6) + (h >> 2);
            h ^= (static_cast<size_t>(k.flags) << 32) ^ k.properties;
            return h;
        }
    };
    struct Entry {
        std::shared_ptr<VulkanBuffer> buffer;
        Key key{};
        bool free = false;
        // Freed during the current round (see the class comment).
        bool pending = false;
        // Waiting in held_ for its other owners to let go.
        bool held = false;
        uint32_t idle_rounds = 0;
        // bytes the current holder asked for (<= key.bytes under best fit)
        size_t in_use_bytes = 0;
        // index into recs_ of the acquire this entry currently serves
        int rec = -1;
    };
    struct Scratch {
        std::shared_ptr<VulkanBuffer> buffer;
        const VulkanDevice *device;
        bool busy;
        // Distinguishes the two placement classes, so a device-local lease is
        // never handed to a caller that maps the bytes (and vice versa).
        bool host_visible;
    };

    struct Rec {
        size_t bytes;
        VkBufferUsageFlags flags;
        VkMemoryPropertyFlags properties;
        size_t first_level;
        size_t free_level;  // freed at the END of this level (exclusive after)
        int id;             // requesting tensor's stable id
    };
    struct Slot {
        const VulkanDevice *device;
        size_t bytes;
        VkBufferUsageFlags flags;
        VkMemoryPropertyFlags properties;
        size_t arena;
        VkDeviceSize offset;
    };
    struct Arena {
        std::shared_ptr<VulkanBuffer> buffer;
        size_t bytes;
        VkBufferUsageFlags flags = 0;
        VkMemoryPropertyFlags props = 0;
    };
    static bool plan_enabled() {
        static const bool on = [] {
            const char *e = std::getenv("VKOP_REUSE_PLAN");
            return !(e && e[0] == '0');
        }();
        return on;
    }
    void save_plan() const {
        if (plan_path_.empty() || recs_.empty()) return;
        if (FILE *f = std::fopen(plan_path_.c_str(), "w")) {
            for (const auto &r : recs_)
                std::fprintf(f, "%zu %llx %llx %zu %zu %d\n", r.bytes,
                             (unsigned long long)r.flags,
                             (unsigned long long)r.properties,
                             r.first_level, r.free_level, r.id);
            std::fclose(f);
        }
    }
    // Drop the plan but keep the arenas: the next build_plan reuses them
    // when they fit (see there), and frees them otherwise.
    void drop_plan(bool keep_arenas) {
        planned_ = false;
        plan_.clear();
        plan_by_id_.clear();
        if (!keep_arenas) arenas_.clear();
        ++plan_drops_;
    }
    // Offline placement of the recorded round (greedy by size): each
    // acquire gets an offset in an arena of its usage/memory class such that
    // no two acquires whose level intervals overlap share bytes. A buffer
    // freed at level f is free from level f+1 on -- the same rule (and the
    // same level barrier) the pool relies on.
    void build_plan(bool save) {
        if (recs_.empty() || !plan_dev_) return;
        const VulkanDevice *dv = plan_dev_.get();
        constexpr VkDeviceSize kAlign = 256;
        constexpr VkDeviceSize kArenaCap = VkDeviceSize(2) << 30;
        struct Placed { size_t lo, hi; VkDeviceSize off, end; };
        std::vector<size_t> order(recs_.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return recs_[a].bytes != recs_[b].bytes ? recs_[a].bytes > recs_[b].bytes
                                                    : a < b;
        });
        struct Class {
            const VulkanDevice *device; VkBufferUsageFlags flags;
            VkMemoryPropertyFlags props; std::vector<std::vector<Placed>> arenas;
            std::vector<VkDeviceSize> sizes; std::vector<size_t> global;
        };
        std::vector<Class> classes;
        std::vector<Slot> plan(recs_.size());
        for (size_t idx : order) {
            const Rec &r = recs_[idx];
            Class *c = nullptr;
            for (auto &k : classes)
                if (k.flags == r.flags && k.props == r.properties) c = &k;
            if (!c) {
                classes.push_back({dv, r.flags, r.properties, {}, {}, {}});
                c = &classes.back();
            }
            const VkDeviceSize need = (r.bytes + kAlign - 1) / kAlign * kAlign;
            size_t ai = 0;
            VkDeviceSize off = 0;
            for (;; ++ai) {
                if (ai == c->arenas.size()) {
                    c->arenas.emplace_back();
                    c->sizes.push_back(0);
                }
                // lowest gap among live-overlapping placements
                std::vector<std::pair<VkDeviceSize, VkDeviceSize>> busy;
                for (const auto &p : c->arenas[ai])
                    if (p.lo <= r.free_level && r.first_level <= p.hi)
                        busy.emplace_back(p.off, p.end);
                std::sort(busy.begin(), busy.end());
                off = 0;
                for (const auto &b : busy) {
                    if (off + need <= b.first) break;
                    off = std::max(off, b.second);
                }
                // The 2 GiB cap keeps a single arena from growing without
                // bound, but a record larger than the cap (the H3 1080p fc1
                // output is 4.15 GiB bf16) cannot be split: without the
                // `max(kArenaCap, size)` floor it is placed alone in a fresh
                // arena, so every live-overlapping large tensor buys another
                // ~4 GiB and the recorded plan needs hundreds of them (OOM on
                // the next round). Once an arena holds such a record its cap
                // rises to the arena's own high-water mark, so the other
                // large tensors reuse the gaps of the ones that do fit.
                const VkDeviceSize cap =
                    std::max(kArenaCap, c->sizes[ai]);
                if (off + need <= cap || c->arenas[ai].empty()) break;
            }
            c->arenas[ai].push_back({r.first_level, r.free_level, off, off + need});
            c->sizes[ai] = std::max(c->sizes[ai], off + need);
            plan[idx] = {dv, r.bytes, r.flags, r.properties, 0, off};
            plan[idx].arena = ai;  // class-local for now
            c->global.resize(c->arenas.size());
        }
        // release the pool's idle buffers (and the old arenas) BEFORE the new
        // arenas exist, so the two never coexist at the peak
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->second->free && it->second->buffer.use_count() == 1) {
                auto &list = free_[it->second->key];
                list.erase(std::remove(list.begin(), list.end(), it->second.get()),
                           list.end());
                it = entries_.erase(it);
            } else {
                ++it;
            }
        }
        // materialize arenas, one VkBuffer each, sizes rounded up to 64 MiB
        // so the next plan (another input signature, a grown plan) usually
        // fits the arena it replaces and reuses its memory instead of
        // allocating a second one: a stale binding may still reference the
        // old arena, which would otherwise double the arena footprint.
        constexpr VkDeviceSize kGran = VkDeviceSize(64) << 20;
        std::vector<Arena> old = std::move(arenas_);
        arenas_.clear();
        std::vector<bool> taken(old.size(), false);
        std::vector<Arena> arenas;
        for (auto &c : classes) {
            for (size_t ai = 0; ai < c.arenas.size(); ++ai) {
                c.global[ai] = arenas.size();
                const VkDeviceSize want = (c.sizes[ai] + kGran - 1) / kGran * kGran;
                int reuse = -1;
                for (size_t oi = 0; oi < old.size(); ++oi)
                    if (!taken[oi] && old[oi].flags == c.flags &&
                        old[oi].props == c.props && old[oi].bytes >= c.sizes[ai] &&
                        (reuse < 0 || old[oi].bytes < old[reuse].bytes))
                        reuse = static_cast<int>(oi);
                if (reuse >= 0) {
                    taken[reuse] = true;
                    arenas.push_back(old[reuse]);
                } else {
                    arenas.push_back({std::make_shared<VulkanBuffer>(
                                          plan_dev_, want, c.flags, c.props),
                                      static_cast<size_t>(want), c.flags, c.props});
                }
            }
        }
        old.clear();
        for (size_t i = 0; i < plan.size(); ++i) {
            for (auto &c : classes)
                if (c.flags == plan[i].flags && c.props == plan[i].properties) {
                    plan[i].arena = c.global[plan[i].arena];
                    break;
                }
        }
        plan_ = std::move(plan);
        arenas_ = std::move(arenas);
        planned_ = true;
        plan_by_id_.clear();
        for (size_t i = 0; i < recs_.size(); ++i)
            plan_by_id_[recs_[i].id].push_back(i);
        if (save) save_plan();
        size_t total = 0;
        for (const auto &a : arenas_) total += a.bytes;
        plan_bytes_ = total;
        if (std::getenv("VKOP_ACTIVATION_REUSE_STATS"))
            std::fprintf(stderr,
                         "[activation-reuse] plan: %zu acquires -> %zu arena(s), "
                         "%.2f MiB\n",
                         plan_.size(), arenas_.size(), total / 1048576.0);
    }

  private:
    static bool best_fit_enabled() {
        static const bool on = [] {
            const char *e = std::getenv("VKOP_REUSE_BESTFIT");
            return !(e && e[0] == '0');
        }();
        return on;
    }
    static double fit_slack() {
        static const double v = [] {
            const char *e = std::getenv("VKOP_REUSE_FIT_SLACK");
            const double d = e ? std::atof(e) : 2.0;
            return d >= 1.0 ? d : 2.0;
        }();
        return v;
    }
    void take(Entry &entry, size_t bytes) {
        entry.free = false;
        entry.idle_rounds = 0;
        if (entry.pending) {
            entry.buffer->set_reuse_pending(true);
            pending_out_.push_back(entry.buffer.get());
        }
        entry.in_use_bytes = bytes;
        note_in_use(static_cast<int64_t>(bytes));
    }
    void note_in_use(int64_t delta) {
        in_use_ += delta;
        if (in_use_ > in_use_peak_) in_use_peak_ = in_use_;
    }

    bool try_free(Entry &entry, bool pending) {
        if (entry.buffer.use_count() != 1) return false;
        note_in_use(-static_cast<int64_t>(entry.in_use_bytes));
        entry.in_use_bytes = 0;
        if (entry.rec >= 0) {
            recs_[entry.rec].free_level = level_;
            entry.rec = -1;
        }
        entry.free = true;
        entry.pending = pending;
        entry.idle_rounds = 0;
        entry.buffer->reset_view_tracking();
        free_[entry.key].push_back(&entry);
        ++freed_;
        return true;
    }

    static ActivationBufferPool *&current() {
        static thread_local ActivationBufferPool *pool = nullptr;
        return pool;
    }

    std::unordered_map<const VulkanBuffer *, std::unique_ptr<Entry>> entries_;
    std::unordered_map<Key, std::vector<Entry *>, KeyHash> free_;
    std::vector<Entry *> held_;
    std::vector<VulkanBuffer *> pending_out_;
    std::vector<Scratch> scratch_;
    std::function<void()> host_sync_;
    size_t allocations_ = 0, hits_ = 0, freed_ = 0, trimmed_ = 0;
    size_t fit_hits_ = 0;
    // offline plan (see build_plan)
    // record the first round unless VKOP_REUSE_PLAN=0
    bool recording_ = plan_enabled(), planned_ = false;
    size_t level_ = 0, plan_hits_ = 0, plan_drops_ = 0, plan_bytes_ = 0,
           plan_misses_ = 0;
    bool grew_ = false;
    bool pending_build_ = false;
    const std::unordered_map<const void *, int> *ids_ptr_ = nullptr;
    std::unordered_map<const void *, int> ids_owned_;
    std::unordered_map<int, std::vector<size_t>> plan_by_id_;
    std::unordered_map<int, size_t> cursor_;
    std::vector<Rec> recs_;
    std::vector<Slot> plan_;
    std::vector<Arena> arenas_;
    std::shared_ptr<VulkanDevice> plan_dev_;
    std::string plan_path_;
    int64_t in_use_ = 0, in_use_peak_ = 0;
    size_t host_syncs_ = 0;
    size_t scratch_allocations_ = 0, scratch_hits_ = 0;
};

} // namespace core
} // namespace vkop
#endif
