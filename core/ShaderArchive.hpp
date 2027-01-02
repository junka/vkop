// Copyright 2025 @junka
#ifndef CORE_SHADER_ARCHIVE_HPP_
#define CORE_SHADER_ARCHIVE_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "model/load.hpp"

namespace vkop {
namespace core {

// Loads a VKSP archive: either the whole vkop_shaders.bin the CMake build
// produces (tools/spv_to_archive.py), or the per-model subset embedded in a
// .vkopbin (onnx2vkop writes one by default). Keys are the folder_name
// convention CMakeLists.txt uses for the .spv files it compiles
// (buffer/add.comp -> "buffer_add"), which is exactly what
// core::shader_key_for() returns for an op.
//
// The file form is mapped through load::FileMapping, so only the pages an
// actually-loaded shader touches fault into RSS. A model that fires 26
// shaders out of the ~95 in the build tree sees ~26 blob ranges resident, not
// the whole file. The embedded form is a bounded copy out of the vkopbin mmap
// (the mapping is released when LoadModel returns) and is small by
// construction: it holds only the keys that graph can dispatch.
//
// Failure mode: `open()` / `open_from_memory()` return nullptr on any
// structural problem (missing file, bad magic, version mismatch, corrupt
// index). Runtime treats that as "this model has no shaders", and Operator
// turns the resulting lookup miss into a named error instead of a null
// pipeline.
class ShaderArchive {
  public:
    static std::unique_ptr<ShaderArchive> open(const std::string &path);

    // Open an archive that lives inside another file's mapping -- the
    // `shader_archive` blob a .vkopbin carries (Runtime::LoadModel). `data`
    // must point at a VKSP header and `size` covers the whole archive; the
    // bytes are copied into an owned buffer, so the caller's mapping (the
    // transient load::VkModel) may be released immediately after. Returns
    // nullptr on a structural problem, exactly like open().
    static std::unique_ptr<ShaderArchive> open_from_memory(const uint8_t *data,
                                                           size_t size);

    // Install a process-wide archive for ops built outside
    // Runtime::LoadModel. Runtime hands its own handle to every op it builds,
    // but the unit-test fixtures, the probes and bench_matmul construct
    // operators straight through ops::create_from_type(), so they never pass
    // through that hook: libvkop links in no SPIR-V, so without an archive they
    // would have nothing to build a pipeline from. Operator falls back to this
    // when its own pointer is null.
    //
    // Dev-only, and deliberately not driven by an environment variable: this
    // is the build tree's own archive, installed by a header the shipping
    // binaries do not include (include/dev_shaders.hpp). A runtime override
    // would let a profiled run quietly execute kernels other than the ones
    // the model carries, which is exactly what the single-file design is
    // meant to rule out.
    static void set_process_default(const std::string &path);

    // The archive installed above, or nullptr.
    static const ShaderArchive *process_default();

    // Returns (nullptr, 0) on miss. On hit, the returned pointer is a stable
    // address inside the mapping and remains valid for the archive's
    // lifetime. `size` is in bytes and is always 4-byte aligned so a
    // reinterpret_cast<const uint32_t *> is a well-formed SPIR-V module.
    std::pair<const uint32_t *, uint32_t> lookup(const std::string &key) const;

    // Reports how many shader entries the archive contains. Used by
    // VKOP_SHADER_DEBUG diagnostics; not on any hot path.
    size_t entry_count() const { return index_.size(); }

  private:
    ShaderArchive() = default;
    struct Entry {
        uint64_t offset;
        uint32_t size;
    };

    // Parse a VKSP archive at `base`. Shared by both open paths so the
    // mmap'd and the copied-into-memory case validate identically. Returns
    // false (leaving index_ empty) on any structural problem.
    bool parse(const uint8_t *base, size_t total);

    // Only one of these is populated: open() maps a file, open_from_memory()
    // owns a copy of bytes that live in someone else's mapping. base_/size_
    // are what parse() and lookup() actually read.
    load::FileMapping mapping_;
    std::vector<uint8_t> owned_;
    const uint8_t *base_ = nullptr;
    size_t size_ = 0;
    std::unordered_map<std::string, Entry> index_;
};

// Shared-memory tier variants: a shader source that wants to spend more shared
// memory for speed on larger devices can be compiled into several archive keys
// suffixed `_sm32`, `_sm48`, `_sm64`, `_sm96`, `_sm128`, ... (the tier in KiB).
// This picks the largest tier the device's effective shared-memory budget
// covers; when none exists it returns `key` unchanged, so variants are purely
// an optimization and an older archive cannot fail a load. The base key must
// fit the smallest supported device. Combine with `_sg` by listing the tier
// and subgroup suffixes together (`key_sm64_sg`) when a source ships both.
//
// No source ships a tier variant today, so every key resolves to the base one
// and this is a no-op until a shader is actually compiled at several tiers.
inline std::string shared_budget_variant_key(const ShaderArchive &archive,
                                             uint32_t budget_bytes,
                                             const std::string &key) {
    if (key.empty() || budget_bytes == 0) {
        return key;
    }
    static constexpr uint32_t kTiersKb[] = {256, 224, 192, 160,
                                            128, 96,  64,  48,  32};
    for (uint32_t kb : kTiersKb) {
        if (budget_bytes < kb * 1024u) {
            continue;
        }
        std::string cand = key + "_sm" + std::to_string(kb);
        if (archive.lookup(cand).first != nullptr) {
            return cand;
        }
    }
    return key;
}

} // namespace core
} // namespace vkop

#endif // CORE_SHADER_ARCHIVE_HPP_
