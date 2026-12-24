// Copyright 2025 @junka

#include "core/ProfileFile.hpp"

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vkop {
namespace core {
namespace {

std::string trim(const std::string &s) {
    size_t begin = 0;
    size_t end = s.size();
    while (begin < end &&
           std::isspace(static_cast<unsigned char>(s[begin]))) {
        ++begin;
    }
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(begin, end - begin);
}

std::string lower(std::string s) {
    for (char &c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::vector<std::string> split_row(const std::string &line) {
    std::vector<std::string> cells;
    size_t start = 0;
    for (;;) {
        const size_t comma = line.find(',', start);
        if (comma == std::string::npos) {
            cells.push_back(trim(line.substr(start)));
            break;
        }
        cells.push_back(trim(line.substr(start, comma - start)));
        start = comma + 1;
    }
    return cells;
}

bool parse_bool(const std::string &text, bool *out) {
    const std::string s = lower(trim(text));
    if (s == "1" || s == "true" || s == "yes" || s == "on") {
        *out = true;
        return true;
    }
    if (s == "0" || s == "false" || s == "no" || s == "off") {
        *out = false;
        return true;
    }
    return false;
}

bool parse_int(const std::string &text, int *out) {
    const std::string s = trim(text);
    if (s.empty()) {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0' ||
        v < std::numeric_limits<int>::min() ||
        v > std::numeric_limits<int>::max()) {
        return false;
    }
    *out = static_cast<int>(v);
    return true;
}

bool parse_u32(const std::string &text, uint32_t *out) {
    const std::string s = trim(text);
    if (s.empty()) {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    // base 0 so 0x1002 reads as hex.
    const unsigned long v = std::strtoul(s.c_str(), &end, 0);
    if (errno != 0 || end == nullptr || *end != '\0' ||
        v > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    *out = static_cast<uint32_t>(v);
    return true;
}

bool parse_u64(const std::string &text, uint64_t *out) {
    const std::string s = trim(text);
    if (s.empty()) {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0') {
        return false;
    }
    *out = static_cast<uint64_t>(v);
    return true;
}

// Byte counts accept a K/M/G suffix (binary multiples), e.g. 32M.
bool parse_bytes(const std::string &text, uint64_t *out) {
    std::string s = trim(text);
    if (s.empty()) {
        return false;
    }
    uint64_t mult = 1;
    const char last =
        static_cast<char>(std::tolower(static_cast<unsigned char>(s.back())));
    if (last == 'k' || last == 'm' || last == 'g') {
        mult = last == 'k' ? (1ull << 10)
               : last == 'm' ? (1ull << 20)
                             : (1ull << 30);
        s.pop_back();
        s = trim(s);
    }
    uint64_t v = 0;
    if (!parse_u64(s, &v) || v > std::numeric_limits<uint64_t>::max() / mult) {
        return false;
    }
    *out = v * mult;
    return true;
}

bool parse_driver(const std::string &text, DriverKind *out) {
    const std::string s = lower(trim(text));
    if (s.empty()) {
        *out = DriverKind::kAny;
        return true;
    }
    if (s == "moltenvk") {
        *out = DriverKind::kMoltenVk;
        return true;
    }
    if (s == "native" || s == "other") {
        *out = DriverKind::kOther;
        return true;
    }
    return false;
}

const char *const kKnownColumns[] = {
    "name",
    "base",
    "class",
    "driver",
    "vendor_id",
    "device_id",
    "unified_memory",
    "coopmat",
    "coopmat_fp16_8x8x16",
    "coopmat_fp16_16x16x16",
    "coopmat_sint8_8x8x32",
    "coopmat_sint8_16x16x32",
    "coopmat_sint8_any",
    "byte_min_m",
    "fp16_min_m",
    "wide_n",
    "byte_wide_min_m",
    "fp16_wide_min_m",
    "ks_target_blocks",
    "ksplit_floor",
    "wide_threshold_fp16",
    "wide_threshold_byte",
    "wide_threshold_w4",
    "cache_resident_bytes",
    "ksplit512_byte",
    "byte_wide_deep_k",
    "byte_wide_deep_q",
    "quant_wide_q_max",
    "wide_q_floor",
    "wide_q_min",
    "wide_q_floor_k",
    "wide_q_floor_n",
    "wide_q_max_mid",
    "wide_q_m_floor_blocks",
    "wide_q_m_floor_n",
    "w4_wide_q_m_floor_blocks",
    "w4_wide_q_m_floor_n",
    "byte_wide_q_floor_blocks",
    "byte_wide_q_max",
    "w4_wide512_max_n",
    "w4_wide512_max_rows",
    "byte_wide_q8_max_n",
    "byte_ksplit512_max_n",
    "ksplit512_floor",
    "ksplit512_floor_m2",
    "ksplit512_w8_wide",
    "ksplit512_fp16_wide",
    "coop_i8_min_m",
    "coop_fp16_auto",
    "coop_big_geo",
    "coop_wide_geo",
    "coop_shared_stride_align",
    "attn_split_target_wgs",
    "attn_flash_min_rows",
    "cuda_min_rows",
    "cuda_min_rows_wide",
    "cuda_wide_n",
};

bool is_known_column(const std::string &name) {
    for (const char *known : kKnownColumns) {
        if (name == known) {
            return true;
        }
    }
    return false;
}

struct IntColumn {
    const char *name;
    int *slot;
};

struct TriColumn {
    const char *name;
    int8_t *slot;
};

} // namespace

bool parse_device_profile_csv(const std::string &text, DeviceProfileTable *out,
                              std::string *err) {
    if (out == nullptr) {
        if (err != nullptr) {
            *err = "null output table";
        }
        return false;
    }

    const auto fail = [err](int line, const std::string &msg) {
        if (err != nullptr) {
            *err = "line " + std::to_string(line) + ": " + msg;
        }
        return false;
    };

    std::istringstream in(text);
    std::string raw;
    int lineno = 0;
    bool have_header = false;
    std::vector<std::string> header;
    std::unordered_map<std::string, int> columns;
    DeviceProfileTable table;

    while (std::getline(in, raw)) {
        ++lineno;
        if (!raw.empty() && raw.back() == '\r') {
            raw.pop_back();
        }
        const std::string line = trim(raw);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const std::vector<std::string> cells = split_row(line);

        if (!have_header) {
            header = cells;
            for (size_t i = 0; i < cells.size(); ++i) {
                const std::string name = lower(trim(cells[i]));
                if (name.empty()) {
                    return fail(lineno, "empty column name");
                }
                if (!is_known_column(name)) {
                    return fail(lineno, "unknown column '" + cells[i] + "'");
                }
                if (columns.count(name) != 0) {
                    return fail(lineno, "duplicate column '" + cells[i] + "'");
                }
                columns[name] = static_cast<int>(i);
            }
            have_header = true;
            continue;
        }

        if (cells.size() != header.size()) {
            return fail(lineno, "expected " + std::to_string(header.size()) +
                                    " columns, got " +
                                    std::to_string(cells.size()));
        }

        const auto cell = [&](const char *name) -> std::string {
            const auto it = columns.find(name);
            return it == columns.end() ? std::string() : cells[it->second];
        };

        ProfileDeviceRow row;
        row.name = cell("name");

        std::string base = cell("base");
        if (base.empty()) {
            base = "generic";
        }
        const DeviceProfile *base_profile = builtin_device_profile(lower(base));
        if (base_profile == nullptr) {
            return fail(lineno, "unknown base '" + base + "'");
        }
        row.profile = *base_profile;
        row.profile.name = row.name.empty() ? "custom" : row.name;

        const std::string cls = cell("class");
        if (!cls.empty()) {
            DeviceClass resolved = DeviceClass::kGeneric;
            if (!device_class_from_name(lower(cls), &resolved)) {
                return fail(lineno, "unknown class '" + cls + "'");
            }
            row.device_class = resolved;
            row.profile.device_class = resolved;
        }

        bool has_match = false;

        const std::string drv = cell("driver");
        if (!parse_driver(drv, &row.match.driver)) {
            return fail(lineno, "bad driver '" + drv + "'");
        }
        has_match = has_match || !drv.empty();

        std::string value = cell("vendor_id");
        if (!value.empty()) {
            if (!parse_u32(value, &row.match.vendor_id)) {
                return fail(lineno, "bad vendor_id '" + value + "'");
            }
            has_match = true;
        }
        value = cell("device_id");
        if (!value.empty()) {
            if (!parse_u32(value, &row.match.device_id)) {
                return fail(lineno, "bad device_id '" + value + "'");
            }
            has_match = true;
        }

        const TriColumn tri_columns[] = {
            {"unified_memory", &row.match.unified_memory},
            {"coopmat", &row.match.coopmat},
            {"coopmat_fp16_8x8x16", &row.match.coopmat_fp16_8x8x16},
            {"coopmat_fp16_16x16x16", &row.match.coopmat_fp16_16x16x16},
            {"coopmat_sint8_8x8x32", &row.match.coopmat_sint8_8x8x32},
            {"coopmat_sint8_16x16x32", &row.match.coopmat_sint8_16x16x32},
            {"coopmat_sint8_any", &row.match.coopmat_sint8_any},
        };
        for (const TriColumn &col : tri_columns) {
            const std::string v = cell(col.name);
            if (v.empty()) {
                continue;
            }
            bool b = false;
            if (!parse_bool(v, &b)) {
                return fail(lineno, std::string("bad ") + col.name + " '" + v +
                                        "'");
            }
            *col.slot = b ? 1 : 0;
            has_match = true;
        }

        if (!has_match) {
            return fail(lineno, "row has no match conditions");
        }

        const IntColumn int_columns[] = {
            {"byte_min_m", &row.profile.byte_min_m},
            {"fp16_min_m", &row.profile.fp16_min_m},
            {"wide_n", &row.profile.wide_n},
            {"byte_wide_min_m", &row.profile.byte_wide_min_m},
            {"fp16_wide_min_m", &row.profile.fp16_wide_min_m},
            {"ks_target_blocks", &row.profile.ks_target_blocks},
            {"ksplit_floor", &row.profile.ksplit_floor},
            {"wide_threshold_fp16", &row.profile.wide_threshold_fp16},
            {"wide_threshold_byte", &row.profile.wide_threshold_byte},
            {"wide_threshold_w4", &row.profile.wide_threshold_w4},
            {"byte_wide_deep_k", &row.profile.byte_wide_deep_k},
            {"byte_wide_deep_q", &row.profile.byte_wide_deep_q},
            {"quant_wide_q_max", &row.profile.quant_wide_q_max},
            {"wide_q_floor", &row.profile.wide_q_floor},
            {"wide_q_min", &row.profile.wide_q_min},
            {"wide_q_floor_k", &row.profile.wide_q_floor_k},
            {"wide_q_floor_n", &row.profile.wide_q_floor_n},
            {"wide_q_max_mid", &row.profile.wide_q_max_mid},
            {"wide_q_m_floor_blocks", &row.profile.wide_q_m_floor_blocks},
            {"wide_q_m_floor_n", &row.profile.wide_q_m_floor_n},
            {"w4_wide_q_m_floor_blocks",
             &row.profile.w4_wide_q_m_floor_blocks},
            {"w4_wide_q_m_floor_n", &row.profile.w4_wide_q_m_floor_n},
            {"byte_wide_q_floor_blocks",
             &row.profile.byte_wide_q_floor_blocks},
            {"byte_wide_q_max", &row.profile.byte_wide_q_max},
            {"w4_wide512_max_n", &row.profile.w4_wide512_max_n},
            {"w4_wide512_max_rows", &row.profile.w4_wide512_max_rows},
            {"byte_wide_q8_max_n", &row.profile.byte_wide_q8_max_n},
            {"byte_ksplit512_max_n", &row.profile.byte_ksplit512_max_n},
            {"ksplit512_floor", &row.profile.ksplit512_floor},
            {"coop_i8_min_m", &row.profile.coop_i8_min_m},
            {"coop_big_geo", &row.profile.coop_big_geo},
            {"coop_wide_geo", &row.profile.coop_wide_geo},
            {"coop_shared_stride_align",
             &row.profile.coop_shared_stride_align},
            {"attn_split_target_wgs", &row.profile.attn_split_target_wgs},
            {"attn_flash_min_rows", &row.profile.attn_flash_min_rows},
            {"cuda_min_rows", &row.profile.cuda_min_rows},
            {"cuda_min_rows_wide", &row.profile.cuda_min_rows_wide},
            {"cuda_wide_n", &row.profile.cuda_wide_n},
        };
        for (const IntColumn &col : int_columns) {
            const std::string v = cell(col.name);
            if (v.empty()) {
                continue;
            }
            int parsed = 0;
            if (!parse_int(v, &parsed)) {
                return fail(lineno, std::string("bad ") + col.name + " '" + v +
                                        "'");
            }
            *col.slot = parsed;
        }

        value = cell("cache_resident_bytes");
        if (!value.empty()) {
            if (!parse_bytes(value, &row.profile.cache_resident_bytes)) {
                return fail(lineno, "bad cache_resident_bytes '" + value + "'");
            }
        }
        value = cell("ksplit512_byte");
        if (!value.empty()) {
            bool b = false;
            if (!parse_bool(value, &b)) {
                return fail(lineno, "bad ksplit512_byte '" + value + "'");
            }
            row.profile.ksplit512_byte = b;
        }
        const char *bool_cols[] = {"ksplit512_w8_wide", "ksplit512_fp16_wide",
                                   "ksplit512_floor_m2", "coop_fp16_auto"};
        bool *bool_slots[] = {&row.profile.ksplit512_w8_wide,
                              &row.profile.ksplit512_fp16_wide,
                              &row.profile.ksplit512_floor_m2,
                              &row.profile.coop_fp16_auto};
        for (int i = 0; i < 4; ++i) {
            value = cell(bool_cols[i]);
            if (value.empty()) {
                continue;
            }
            bool b = false;
            if (!parse_bool(value, &b)) {
                return fail(lineno,
                            std::string("bad ") + bool_cols[i] + " '" + value +
                                "'");
            }
            *bool_slots[i] = b;
        }

        table.rows.push_back(std::move(row));
    }

    if (!have_header) {
        if (err != nullptr) {
            *err = "missing header row";
        }
        return false;
    }

    *out = std::move(table);
    if (err != nullptr) {
        err->clear();
    }
    return true;
}

bool load_device_profile_csv(const std::string &path, DeviceProfileTable *out,
                             std::string *err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (err != nullptr) {
            *err = "cannot open " + path;
        }
        return false;
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return parse_device_profile_csv(buffer.str(), out, err);
}

namespace {
const DeviceProfileTable *g_override = nullptr;
bool g_override_set = false;
DeviceProfileTable g_file_table;
} // namespace

void set_device_profile_table_override(const DeviceProfileTable *table) {
    g_override = table;
    g_override_set = true;
}

const DeviceProfileTable *active_device_profile_table() {
    if (g_override_set) {
        return g_override;
    }
    static std::once_flag once;
    std::call_once(once, [] {
        const char *env = std::getenv("VKOP_PROFILE");
        const bool explicit_path = env != nullptr && env[0] != '\0';
        const std::string path = explicit_path ? env : "vkop_profile.csv";
        {
            std::ifstream probe(path, std::ios::binary);
            if (!probe) {
                if (explicit_path) {
                    std::fprintf(stderr,
                                 "[profile] cannot open %s; using built-ins\n",
                                 path.c_str());
                }
                return;
            }
        }
        DeviceProfileTable table;
        std::string err;
        if (!load_device_profile_csv(path, &table, &err)) {
            std::fprintf(stderr, "[profile] %s: %s; using built-ins\n",
                         path.c_str(), err.c_str());
            return;
        }
        g_file_table = std::move(table);
        if (!g_file_table.rows.empty()) {
            std::fprintf(stderr, "[profile] loaded %zu rows from %s\n",
                         g_file_table.rows.size(), path.c_str());
        }
    });
    return g_file_table.rows.empty() ? nullptr : &g_file_table;
}

} // namespace core
} // namespace vkop
