// Copyright 2025 @junka
#ifndef SRC_VULKAN_SPIRVINFO_HPP_
#define SRC_VULKAN_SPIRVINFO_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vkop {

// Reserved specialization constant ID for the vkop shared-memory budget ABI.
//
// A shader that wants to adapt its workgroup shared memory to the device
// declares:
//
//   layout(constant_id = 255) const int SC_SMEM_BYTES = <safe default>;
//
// (bytes of workgroup shared memory the module may use). VulkanPipeline
// detects the declaration and appends the device's effective shared-memory
// budget to VkSpecializationInfo at pipeline creation, so one SPIR-V module
// serves every device without a recompile. Specialization constants can size
// workgroup arrays directly:
//
//   shared uint stage[SC_SMEM_BYTES / 4];
//
// Existing shaders use specialization constant IDs up to 146; 255 is
// reserved and must not be reused by a kernel for another purpose.
constexpr uint32_t kSharedBudgetSpecId = 255;

// What a SPIR-V module's workgroup shared memory looks like without
// specialization. `static_bytes` sums the default-value sizes of every
// Workgroup variable; it is the number compared against
// maxComputeSharedMemorySize (and is what a driver sees when no
// specialization is supplied). `uses_budget_spec` is true when the module
// declares kSharedBudgetSpecId, in which case the actual size is only known
// after specialization.
struct SpirvSharedInfo {
    uint32_t static_bytes = 0;
    uint32_t workgroup_variables = 0;
    bool uses_budget_spec = false;
    int32_t budget_spec_default = 0;
};

namespace detail {

// Evaluate the scalar specialization-constant operations glslc emits for
// array lengths such as `SC_SMEM_BYTES / 4`. Anything unrecognized resolves
// to 0, which keeps the analyzer best-effort and side-effect free.
inline uint64_t eval_spec_const_op(
    uint32_t opcode, const std::vector<uint32_t> &operand_ids,
    const std::unordered_map<uint32_t, uint64_t> &values,
    const std::function<bool(uint32_t, uint64_t &)> &resolve) {
    if (operand_ids.empty()) {
        return 0;
    }
    uint64_t a = 0;
    if (!resolve(operand_ids[0], a)) {
        return 0;
    }
    if (operand_ids.size() < 2) {
        return 0;
    }
    uint64_t b = 0;
    if (!resolve(operand_ids[1], b)) {
        return 0;
    }
    switch (opcode) {
    case 126: // OpSNegate
        return static_cast<uint32_t>(-static_cast<int32_t>(a));
    case 128: // OpIAdd
        return static_cast<uint32_t>(a) + static_cast<uint32_t>(b);
    case 130: // OpISub
        return static_cast<uint32_t>(a) - static_cast<uint32_t>(b);
    case 132: // OpIMul
        return static_cast<uint32_t>(a) * static_cast<uint32_t>(b);
    case 134: // OpUDiv
        return static_cast<uint32_t>(b) ? static_cast<uint32_t>(a) /
                                              static_cast<uint32_t>(b)
                                        : 0;
    case 135: // OpSDiv
        return static_cast<int32_t>(b)
                   ? static_cast<uint32_t>(static_cast<int32_t>(a) /
                                           static_cast<int32_t>(b))
                   : 0;
    case 136: // OpUMod
        return static_cast<uint32_t>(b) ? static_cast<uint32_t>(a) %
                                              static_cast<uint32_t>(b)
                                        : 0;
    case 137: // OpSRem
        return static_cast<int32_t>(b)
                   ? static_cast<uint32_t>(static_cast<int32_t>(a) %
                                           static_cast<int32_t>(b))
                   : 0;
    case 194: // OpShiftRightLogical
        return static_cast<uint32_t>(a) >> (static_cast<uint32_t>(b) & 31u);
    case 195: // OpShiftRightArithmetic
        return static_cast<uint32_t>(static_cast<int32_t>(a) >>
                                     (static_cast<uint32_t>(b) & 31u));
    case 196: // OpShiftLeftLogical
        return static_cast<uint32_t>(a) << (static_cast<uint32_t>(b) & 31u);
    case 197: // OpBitwiseOr
        return static_cast<uint32_t>(a) | static_cast<uint32_t>(b);
    case 198: // OpBitwiseXor
        return static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b);
    case 199: // OpBitwiseAnd
        return static_cast<uint32_t>(a) & static_cast<uint32_t>(b);
    default:
        (void)values;
        return 0;
    }
}

} // namespace detail

inline SpirvSharedInfo analyze_spirv_shared(const uint32_t *code,
                                            size_t byte_len) {
    SpirvSharedInfo out;
    if (code == nullptr || byte_len < 20) {
        return out;
    }
    const size_t word_count = byte_len / 4;
    // SPIR-V header: magic, version, generator, bound, schema (5 words).
    const uint32_t magic = code[0];
    if (magic != 0x07230203u) {
        return out;
    }

    enum class Kind { kUnknown, kScalar, kVector, kMatrix, kArray, kPointer, kStruct, kRuntimeArray };
    struct TypeInfo {
        Kind kind = Kind::kUnknown;
        uint32_t width_bits = 0;
        uint32_t count = 0; // vector/matrix count, or pointer storage class
        uint32_t elem = 0;  // element/pointee type id
        uint32_t length_id = 0;
        std::vector<uint32_t> members;
    };
    std::unordered_map<uint32_t, TypeInfo> types;
    std::unordered_map<uint32_t, uint64_t> consts;
    std::unordered_map<uint64_t, uint32_t> member_offsets;
    struct SpecOpInfo {
        uint32_t opcode = 0;
        std::vector<uint32_t> operands;
    };
    std::unordered_map<uint32_t, SpecOpInfo> spec_ops;
    std::vector<uint32_t> wg_vars;
    std::vector<uint32_t> spec_budget_entries;

    size_t i = 5;
    while (i < word_count) {
        const uint32_t w = code[i];
        const uint32_t opcode = w & 0xFFFFu;
        const uint32_t wc = w >> 16;
        if (wc == 0 || i + wc > word_count) {
            break;
        }
        const uint32_t *o = code + i + 1;
        const uint32_t n = wc - 1;
        switch (opcode) {
        case 21: // OpTypeInt: result, width, signedness
            if (n >= 2) {
                TypeInfo t;
                t.kind = Kind::kScalar;
                t.width_bits = o[1];
                types[o[0]] = t;
            }
            break;
        case 22: // OpTypeFloat: result, width
            if (n >= 2) {
                TypeInfo t;
                t.kind = Kind::kScalar;
                t.width_bits = o[1];
                types[o[0]] = t;
            }
            break;
        case 23: // OpTypeVector: result, component type, component count
            if (n >= 3) {
                TypeInfo t;
                t.kind = Kind::kVector;
                t.elem = o[1];
                t.count = o[2];
                types[o[0]] = t;
            }
            break;
        case 24: // OpTypeMatrix: result, column type, column count
            if (n >= 3) {
                TypeInfo t;
                t.kind = Kind::kMatrix;
                t.elem = o[1];
                t.count = o[2];
                types[o[0]] = t;
            }
            break;
        case 28: // OpTypeArray: result, element type, length id
            if (n >= 3) {
                TypeInfo t;
                t.kind = Kind::kArray;
                t.elem = o[1];
                t.length_id = o[2];
                types[o[0]] = t;
            }
            break;
        case 29: // OpTypeRuntimeArray: result, element type
            if (n >= 2) {
                TypeInfo t;
                t.kind = Kind::kRuntimeArray;
                t.elem = o[1];
                types[o[0]] = t;
            }
            break;
        case 30: // OpTypeStruct: result, member types...
            if (n >= 1) {
                TypeInfo t;
                t.kind = Kind::kStruct;
                t.members.assign(o + 1, o + n);
                types[o[0]] = t;
            }
            break;
        case 32: // OpTypePointer: result, storage class, type
            if (n >= 3) {
                TypeInfo t;
                t.kind = Kind::kPointer;
                t.count = o[1];
                t.elem = o[2];
                types[o[0]] = t;
            }
            break;
        case 43: // OpConstant: type, result, value...
        case 50: // OpSpecConstant: type, result, value...
        {
            if (n >= 3) {
                auto it = types.find(o[0]);
                if (it != types.end() && it->second.kind == Kind::kScalar) {
                    uint64_t v = o[2];
                    if (it->second.width_bits > 32 && n >= 4) {
                        v |= static_cast<uint64_t>(o[3]) << 32;
                    }
                    consts[o[1]] = v;
                }
            }
            break;
        }
        case 52: // OpSpecConstantOp: type, result, opcode, operands...
        {
            if (n >= 3) {
                SpecOpInfo s;
                s.opcode = o[2];
                s.operands.assign(o + 3, o + n);
                spec_ops[o[1]] = std::move(s);
            }
            break;
        }
        case 59: // OpVariable: result type, result id, storage class, ...
            if (n >= 3 && o[2] == 4 /* Workgroup */) {
                wg_vars.push_back(o[0]);
            }
            break;
        case 71: // OpDecorate: target, decoration, literals...
            if (n >= 3 && o[1] == 1 /* SpecId */ &&
                o[2] == kSharedBudgetSpecId) {
                spec_budget_entries.push_back(o[0]);
            }
            break;
        case 72: // OpMemberDecorate: struct, member, decoration, literals...
            if (n >= 4 && o[2] == 35 /* Offset */) {
                member_offsets[(static_cast<uint64_t>(o[0]) << 32) |
                               o[1]] = o[3];
            }
            break;
        default:
            break;
        }
        i += wc;
    }

    // Resolve OpSpecConstantOp defaults, recursively.
    std::unordered_map<uint32_t, uint64_t> memo = consts;
    std::unordered_map<uint32_t, bool> visiting;
    std::function<bool(uint32_t, uint64_t &)> resolve =
        [&](uint32_t id, uint64_t &value) -> bool {
        auto c = consts.find(id);
        if (c != consts.end()) {
            value = c->second;
            return true;
        }
        auto s = spec_ops.find(id);
        if (s == spec_ops.end()) {
            return false;
        }
        if (memo.find(id) != memo.end()) {
            value = memo[id];
            return true;
        }
        if (visiting[id]) {
            return false;
        }
        visiting[id] = true;
        value = detail::eval_spec_const_op(s->second.opcode, s->second.operands,
                                           consts, resolve);
        visiting[id] = false;
        memo[id] = value;
        return true;
    };
    for (const auto &kv : spec_ops) {
        uint64_t v = 0;
        if (resolve(kv.first, v)) {
            memo[kv.first] = v;
        }
    }

    for (uint32_t id : spec_budget_entries) {
        out.uses_budget_spec = true;
        auto it = memo.find(id);
        if (it != memo.end()) {
            out.budget_spec_default = static_cast<int32_t>(it->second);
        }
        break;
    }

    std::function<uint64_t(uint32_t, int)> size_of =
        [&](uint32_t type_id, int depth) -> uint64_t {
        if (depth > 32) {
            return 0;
        }
        auto it = types.find(type_id);
        if (it == types.end()) {
            return 0;
        }
        const TypeInfo &t = it->second;
        switch (t.kind) {
        case Kind::kScalar:
            return t.width_bits / 8;
        case Kind::kVector:
            return static_cast<uint64_t>(std::max(1u, t.count)) *
                   size_of(t.elem, depth + 1);
        case Kind::kMatrix:
            return static_cast<uint64_t>(std::max(1u, t.count)) *
                   size_of(t.elem, depth + 1);
        case Kind::kArray: {
            uint64_t len = 0;
            resolve(t.length_id, len);
            return len * size_of(t.elem, depth + 1);
        }
        case Kind::kRuntimeArray:
            return 0;
        case Kind::kPointer:
            return size_of(t.elem, depth + 1);
        case Kind::kStruct: {
            uint64_t sum = 0;
            uint64_t end = 0;
            bool have_offsets = false;
            for (size_t m = 0; m < t.members.size(); ++m) {
                const uint64_t msize = size_of(t.members[m], depth + 1);
                auto off = member_offsets.find(
                    (static_cast<uint64_t>(type_id) << 32) | m);
                if (off != member_offsets.end()) {
                    have_offsets = true;
                    end = std::max(end, static_cast<uint64_t>(off->second) + msize);
                }
                sum += msize;
            }
            return have_offsets ? end : sum;
        }
        default:
            return 0;
        }
    };

    uint64_t total = 0;
    for (uint32_t var_type : wg_vars) {
        auto it = types.find(var_type);
        if (it == types.end()) {
            continue;
        }
        // OpVariable's result type is the pointer type (storage class
        // Workgroup, pointee = the declared variable type).
        const uint64_t sz = it->second.kind == Kind::kPointer
                                ? size_of(it->second.elem, 0)
                                : size_of(var_type, 0);
        total += sz;
        ++out.workgroup_variables;
    }
    out.static_bytes = static_cast<uint32_t>(
        total > 0xFFFFFFFFull ? 0xFFFFFFFFull : total);
    return out;
}

} // namespace vkop

#endif // SRC_VULKAN_SPIRVINFO_HPP_
