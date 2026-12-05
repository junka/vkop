// Copyright 2025 @junka
#ifndef CORE_PROFILE_FILE_HPP_
#define CORE_PROFILE_FILE_HPP_

#include <optional>
#include <string>
#include <vector>

#include "core/KernelSelect.hpp"

namespace vkop {
namespace core {

// One CSV device row. `profile` is already fully resolved at load time (the
// `base` profile with the non-empty cells applied), so the runtime lookup in
// device_profile_for() is the same walk as the built-in table.
struct ProfileDeviceRow {
    std::string name;
    DeviceMatch match;
    std::optional<DeviceClass> device_class; // log label override only
    DeviceProfile profile;
};

struct DeviceProfileTable {
    std::vector<ProfileDeviceRow> rows;
};

// Parse a CSV table. Pure: no getenv, no global state. On failure returns
// false, fills `err` with a "line N: ..." message and leaves *out untouched
// (the caller keeps its current table, i.e. the built-in defaults).
bool parse_device_profile_csv(const std::string &text, DeviceProfileTable *out,
                              std::string *err);

// Same, from a file. Returns false when the file cannot be opened or parsed.
bool load_device_profile_csv(const std::string &path, DeviceProfileTable *out,
                             std::string *err);

// Test/bench injection, mirroring set_matmul_knobs_override(). The pointee must
// outlive its use; nullptr means "no CSV rows, built-in table only". Not
// thread-safe and not for production paths.
void set_device_profile_table_override(const DeviceProfileTable *table);

// The table device_profile_for() consults: the override when one was set, else
// the lazily loaded VKOP_PROFILE / ./vkop_profile.csv rows, else nullptr.
const DeviceProfileTable *active_device_profile_table();

} // namespace core
} // namespace vkop

#endif // CORE_PROFILE_FILE_HPP_
