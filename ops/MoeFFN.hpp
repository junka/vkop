// Copyright 2025 @junka
//
// Routed MoE experts (hf_builders/qwen2_moe.py emits them):
//
//   MoeGateUp(x [T,H], ids [T,K] int32, W_gu [E,2I,H])           -> h [T,K,I]
//       h[t,s,n] = silu(x[t] . W_gu[e,n]) * (x[t] . W_gu[e,I+n]),  e = ids[t,s]
//   MoeDown(h [T,K,I], ids [T,K] int32, w [T,K], W_d [E,H,I])     -> y [T,H]
//       y[t,m]   = sum_s w[t,s] * (h[t,s] . W_d[e,m])
//
// Every expert of a layer is resident (W_* is the whole [E,...] pool) and the
// expert is picked on the GPU from the router's ids, so a token's experts cost
// no host round trip and no copy. Weights are stored (out, in) -- HF's layout
// -- so each output is a dot product over contiguous memory.
//
// Paths, picked by the token count T (VKOP_MOE_GROUPED_MIN_T, default 8):
//   decode (T small): row GEMVs, one workgroup per (token[, slot], band of 8
//     outputs), each reading its expert's rows directly;
//   prefill: a routing pass sorts the T*K rows by expert into op-owned
//     scratch, then a grouped GEMM reads each expert's weight tile once per
//     row tile. On Apple (MoltenVK) the GEMM is the MatMul op's own coop8
//     simdgroup-matrix kernel, built with -DMOE_GROUPED (route-table rows,
//     per-expert B; matmul_coop8.comp's header), 64-row tiles; elsewhere, or
//     with VKOP_MOE_COOP8=0, a SIMT 32x32 tile in the MoE shaders. MoeDown
//     writes unweighted per-slot products to scratch and folds the slots in a
//     fixed order (a third pass), which keeps the sum deterministic.
// See shaders/common/moe_common.comp for the route table layout.
//
// Two builds each, chosen by the data dtype: fp32 and native fp16 (float16_t
// storage, fp32 accumulation). x, h, y and w share that dtype; ids are int32
// (vkop's TopK writes int32); bf16 is refused. The expert pool is either the
// same width, or int8 codes (onnx2vkop --expert-quant int8) with an fp32
// scale per pool row as one more input: [E, 2I] for MoeGateUp, [E, H] for
// MoeDown, or K-major affine kq2/kq3/kq4 codes (onnx2vkop --expert-quant
// kq<b>; core::ElemKind::kKq2) whose extra input is an fp16 (scale, zero)
// table [E, R, C / group, 2] (R pool rows of C inputs; w = scale * (q -
// zero)). A kq pool row is laid out like one output column of the kq MatMul
// (shaders/buffer/matmul_lowbit.comp): the decode GEMV gives each lane whole
// 32-k blocks, the coop8 grouped GEMM dequantizes while staging B, and the
// SIMT grouped tile decodes per element.
#ifndef OPS_MOE_FFN_HPP_
#define OPS_MOE_FFN_HPP_

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <typeinfo>

#include "Operator.hpp"
#include "core/KernelSelect.hpp"
#include "ops/BufferBase.hpp"
#include "ops/Matmul.hpp"
#include "ops/PimplFacade.hpp"

namespace vkop {
namespace ops {

namespace moe_detail {

// GEMV: outputs per workgroup (BAND in the shaders: 8 rows x 32 lanes).
constexpr int kBand = 8;
// SIMT grouped tile (MOE_TM x MOE_TN in moe_common.comp).
constexpr int kSimtRows = 32;
constexpr int kSimtCols = 32;
// coop8 grouped tile (BM x BN in matmul_coop8.comp) and its K step. Four row
// heights: buffer_matmul_coop8_moe (64), ..._moe32 (-DSG_M=1, 32), ..._moe16
// (-DSG_M=1 -DWM=2, 16) and ..._moe8 (-DSG_M=1 -DWM=1, 8).
constexpr int kCoop8Rows = 64;
constexpr int kCoop8RowsSmall = 32;
constexpr int kCoop8Heights[4] = {64, 32, 16, 8};
inline int coop8_slot(int tile_rows) {
    for (int i = 0; i < 4; ++i)
        if (kCoop8Heights[i] == tile_rows) return i;
    return 0;
}
inline const char *coop8_key(int tile_rows) {
    switch (tile_rows) {
    case 32: return "buffer_matmul_coop8_moe32";
    case 16: return "buffer_matmul_coop8_moe16";
    case 8: return "buffer_matmul_coop8_moe8";
    default: return "buffer_matmul_coop8_moe";
    }
}
constexpr int kCoop8Cols = 64;
constexpr int kCoop8K = 16;
// K step of the 16- and 8-row builds (-DBK=32): a short tile's MMA is too
// small to hide a 16-deep step's global-load round trip (8-row tiles, real
// Qwen1.5-MoE T=44 prefill, MoeGateUp: BK 16 -> 32 = 2.04 -> 1.05 ms/layer
// int8, 1.36 -> 1.14 kq4; BK 64 no better). The 32- and 64-row builds stay
// at 16 (MMA-bound; 32 measured slightly slower there).
constexpr int kCoop8KShort = 32;
constexpr int kMaxExperts = 256;

// Below this many tokens the GEMV path wins: each (token, slot) then reads
// its expert's rows once anyway, and the route pass is pure overhead.
// Read per execute, not cached: a test switches paths within one process.
inline int grouped_min_tokens() {
    const char *e = std::getenv("VKOP_MOE_GROUPED_MIN_T");
    return e ? std::max(1, std::atoi(e)) : 8;
}

// VKOP_MOE_COOP8=0 keeps the SIMT grouped GEMM on Apple (A/B, tests).
inline bool coop8_allowed() {
    const char *e = std::getenv("VKOP_MOE_COOP8");
    return e == nullptr || std::atoi(e) != 0;
}

// Tile height by the mean rows per expert. A route tile never straddles two
// experts, so an expert with r rows runs ceil(r / tr) tiles of tr rows and
// the MMA work is ~ experts * tr while r < tr: short prefills spend almost
// all of it on padding rows, and the shorter tiles (16 / 8 rows, BK 32)
// cut that. Taller tiles read each expert's weights fewer times once r
// grows. Earlier idle sweep, 32 vs 64 rows (60 experts, top-4, H 2048,
// I 1408; MoeGateUp + MoeDown, min of 3):
//   tokens   64     128    256    512    1024   2048
//   32/64    0.56   0.56   0.59   0.75   0.84   0.88   (fp16 pools)
//            0.52   0.51   0.56   0.74   0.82   0.88   (int8 pools)
// Qwen1.5-MoE-A2.7B-Chat, warm second-turn prefill wall ms, tile 32/16/8:
//   new tokens (rows/expert)  44 (2.9)       84 (5.6)       224 (15)       524 (35)
//   int8 pools                118/95/89      125/103/98     167/153/161    298/296/331
//   kq4 pools (GPTQ)          130/103/98-112 136/113/106    161/149/160    244/255/300
// so 8 rows up to a mean of 8 per expert, 16 up to 24, then 32 (64 never
// won).
inline int choose_coop8_rows(int rows, int experts) {
    const int per = rows / std::max(1, experts);
    if (per <= 8) return 8;
    if (per <= 24) return 16;
    return kCoop8RowsSmall;
}

// coop8 tile height for `rows` (token, slot) rows over `experts` experts.
// VKOP_MOE_COOP8_ROWS=8|16|32|64 forces one (measurement, tests).
inline int coop8_rows(int rows, int experts) {
    if (const char *e = std::getenv("VKOP_MOE_COOP8_ROWS")) {
        const int v = std::atoi(e);
        return v == 8 || v == 16 || v == 32 ? v : kCoop8Rows;
    }
    return choose_coop8_rows(rows, experts);
}

// Route tiles for `rows` (token, slot) rows over E experts, `tr` rows a tile
// (moe_common.comp layout: a tile never straddles two experts).
inline int max_tiles(int rows, int experts, int tr) {
    return (rows + tr - 1) / tr + experts;
}

inline int elements(const std::shared_ptr<core::ITensor> &t) {
    int n = 1;
    for (int d : t->getShape()) n *= d;
    return n;
}

inline void require_float_like(const std::shared_ptr<core::ITensor> &t,
                               const std::type_info &want, const char *op,
                               const char *what) {
    if (!t) {
        throw std::runtime_error(std::string(op) + ": " + what + " is unbound");
    }
    if (t->dtype() != want || t->elem_kind() == core::ElemKind::kBFloat16) {
        throw std::runtime_error(
            std::string(op) + ": " + what + " must be " +
            (want == typeid(uint16_t) ? "float16" : "float32") +
            " like the activations (got " + t->dtype().name() +
            (t->elem_kind() == core::ElemKind::kBFloat16 ? ", bfloat16" : "") +
            "); the activations and routing weights share one width");
    }
}

inline void require_ids(const std::shared_ptr<core::ITensor> &t, int tokens,
                        int top_k, const char *op) {
    if (!t || t->dtype() != typeid(int)) {
        throw std::runtime_error(std::string(op) +
                                 ": ids must be int32 (the router TopK's "
                                 "indices)");
    }
    if (elements(t) != tokens * top_k) {
        throw std::runtime_error(
            std::string(op) + ": ids hold " + std::to_string(elements(t)) +
            " element(s), want T x K = " + std::to_string(tokens) + " x " +
            std::to_string(top_k));
    }
}

template <typename T>
void shape_output(const std::shared_ptr<core::ITensor> &out,
                  const std::vector<int> &shape) {
    auto o = core::as_tensor<T>(out);
    int n = 1;
    for (int d : shape) n *= d;
    if (o->num_elements() != n) {
        o->resize(shape);
    } else if (o->getShape() != shape) {
        o->reshape_view(shape);
    }
}

// A pool's format (MoePC.w_fmt): 0 the activation width, 1 int8, 2/3/4 kq
// bits; group = the kq K group (0 otherwise).
struct PoolFmt {
    int fmt = 0;
    int group = 0;
};

// An int8 pool needs fp32 row scales [E, rows]; a kq pool an fp16 (scale,
// zero) table [E, rows, cols / group, 2]; a same-width pool takes none.
inline PoolFmt check_pool(const std::shared_ptr<core::ITensor> &pool,
                          const std::shared_ptr<core::ITensor> &scale,
                          const std::type_info &act, int experts, int rows,
                          int cols, const char *name) {
    const core::ElemKind pk = pool->elem_kind();
    if (core::elem_kind_kmajor(pk)) {
        const int bits = pk == core::ElemKind::kKq2   ? 2
                         : pk == core::ElemKind::kKq3 ? 3
                                                      : 4;
        const std::string what = std::string(name) + ": a kq" +
                                 std::to_string(bits) + " expert pool ";
        if (cols % 32 != 0) {
            throw std::runtime_error(what + "needs its row width (" +
                                     std::to_string(cols) +
                                     ") to be a multiple of 32");
        }
        const long long per = static_cast<long long>(experts) * rows * 2;
        const long long n = scale ? elements(scale) : 0;
        if (!scale || scale->dtype() != typeid(uint16_t) ||
            scale->elem_kind() == core::ElemKind::kBFloat16 || n == 0 ||
            n % per != 0) {
            throw std::runtime_error(
                what + "needs an fp16 (scale, zero) table [" +
                std::to_string(experts) + ", " + std::to_string(rows) +
                ", cols / group, 2]");
        }
        const int groups = static_cast<int>(n / per);
        if (cols % groups != 0 || (cols / groups) % 32 != 0) {
            throw std::runtime_error(what + "group " +
                                     std::to_string(cols / groups) +
                                     " must divide " + std::to_string(cols) +
                                     " and be a multiple of 32");
        }
        return {bits, cols / groups};
    }
    if (pool->dtype() == typeid(int8_t)) {
        if (!scale || scale->dtype() != typeid(float) ||
            elements(scale) != experts * rows) {
            throw std::runtime_error(
                std::string(name) + ": an int8 expert pool needs an fp32 "
                "scale per pool row (" + std::to_string(experts) + " x " +
                std::to_string(rows) + ")");
        }
        return {1, 0};
    }
    require_float_like(pool, act, name, "the expert pool");
    if (scale) {
        throw std::runtime_error(std::string(name) +
                                 ": a scale input with a float expert pool");
    }
    return {};
}

} // namespace moe_detail

// What both MoE ops share: scratch, the pool binding, and the coop8 grouped
// GEMM (a secondary pipeline over matmul_coop8.comp -DMOE_GROUPED).
class MoeBuffer : public BufferFactory {
  protected:
    using BufferFactory::BufferFactory;

    // Grow-only op scratch: shapes repeat across rounds, so reallocating per
    // execute would only churn.
    void ensure_scratch(std::shared_ptr<VulkanBuffer> &buf, size_t &have,
                        size_t bytes) {
        bytes = std::max<size_t>(bytes, 16);
        if (buf && have >= bytes) return;
        buf = std::make_shared<VulkanBuffer>(
            m_dev_, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        have = bytes;
    }

    // Bind the pool (raw words, decoded in the shader) and its scale slot; a
    // same-width pool binds itself again there (the binding has to exist, the
    // shader never reads it then). Returns {pool, scale-slot} buffers.
    template <typename T>
    std::pair<std::shared_ptr<VulkanBuffer>, std::shared_ptr<VulkanBuffer>>
    bind_pool(const std::shared_ptr<core::ITensor> &pool,
              const std::shared_ptr<core::ITensor> &scale, int w_fmt) {
        if (w_fmt >= 2) { // kq codes + fp16 (scale, zero) words
            auto p = bind_ssbo<int8_t>(pool, false);
            return {p, bind_ssbo<uint16_t>(scale, false)};
        }
        if (w_fmt == 1) {
            auto p = bind_ssbo<int8_t>(pool, false);
            return {p, bind_ssbo<float>(scale, false)};
        }
        auto p = bind_ssbo<T>(pool, false);
        return {p, bind_ssbo<T>(pool, false)};
    }

    // The coop8 grouped GEMM takes fp16 activations, transB pools with
    // K % 16 == 0 (32 for the 16- and 8-row tiles) and N % 64 == 0, on
    // Apple only. Returns its tile height (64, 32, 16 or 8), or 0 when it
    // cannot run.
    int coop8_usable(const std::type_info &act, int n, int k, int rows,
                     int experts) {
        if (act != typeid(uint16_t) || n % moe_detail::kCoop8Cols != 0 ||
            k % moe_detail::kCoop8K != 0 || !moe_detail::coop8_allowed()) {
            return 0;
        }
        int want = moe_detail::coop8_rows(rows, experts);
        // The short tiles step K by 32 (kCoop8KShort).
        if (want < moe_detail::kCoop8RowsSmall &&
            k % moe_detail::kCoop8KShort != 0) {
            want = moe_detail::kCoop8RowsSmall;
        }
        if (coop8_pipeline(want) != nullptr) return want;
        // An artifact converted before the shorter keys existed: the next
        // taller tile that it carries.
        for (int tr : moe_detail::kCoop8Heights) {
            if (tr > want && coop8_pipeline(tr) != nullptr) return tr;
        }
        return 0;
    }

    // One grouped GEMM over the route table: out[rid] = A[rid / a_div] .
    // pool[e]^T (wide == 2: the SwiGLU of its gate/up halves). Bindings
    // follow matmul_coop8.comp: 0 out, 1 A, 2 pool, 3 unused, 4 scale,
    // 5 route. A kq pool rides a_dim (its code width; a field the MoE build
    // never reads otherwise) and group, and is dequantized while staging.
    void run_coop8(const std::shared_ptr<VulkanBuffer> &out,
                   const std::shared_ptr<VulkanBuffer> &a,
                   const std::shared_ptr<VulkanBuffer> &pool,
                   const std::shared_ptr<VulkanBuffer> &scale,
                   const std::shared_ptr<VulkanBuffer> &route, int rows,
                   int n, int k, int a_div, int tiles,
                   const moe_detail::PoolFmt &fmt, int wide, int tile_rows) {
        Coop8 &c = c8_[moe_detail::coop8_slot(tile_rows)];
        matmul::GpuMatMulParam p{};
        p.M = rows;
        p.N = n;
        p.K = k;
        p.C = tiles;          // uPC.batch: the route table's tile count
        p.fp32 = 0;
        p.transB = 1;
        p.tile = 2;
        p.weight_int8 = fmt.fmt == 1 ? 1 : 0;
        p.a_dim = fmt.fmt >= 2 ? fmt.fmt : 0;
        p.group = fmt.fmt >= 2 ? fmt.group : 0;
        p.wide = wide;
        p.rep = a_div;        // uPC.rep: A row = route row id / a_div
        c.pc = p;
        VkDescriptorSet ds = c.ds[m_id_];
        const std::shared_ptr<VulkanBuffer> res[6] = {out, a, pool,
                                                      a, scale, route};
        std::vector<VkWriteDescriptorSet> w(6);
        for (int i = 0; i < 6; ++i) {
            w[i] = {};
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = ds;
            w[i].dstBinding = static_cast<uint32_t>(i);
            w[i].descriptorCount = 1;
            w[i].descriptorType = DESCRIPTOR_TYPE_STORAGE;
            w[i].pBufferInfo = std::get<VkDescriptorBufferInfo *>(
                res[i]->getDescriptorInfo());
        }
        c.pipe->updateDescriptorSets(w);
        m_cmd_->bind(*c.pipe, ds);
        m_cmd_->push_constants(*c.pipe, sizeof(c.pc), &c.pc);
        dispatch_and_record(n / moe_detail::kCoop8Cols, tiles, 1, &c.pc,
                            sizeof(c.pc));
    }

    std::shared_ptr<VulkanBuffer> route_;
    size_t route_bytes_ = 0;

  private:
    // One pipeline per tile height, built on first use.
    struct Coop8 {
        std::unique_ptr<VulkanPipeline> pipe;
        VkDescriptorSet ds[vkop::kInflight] = {nullptr};
        int state = 0;
        matmul::GpuMatMulParam pc{};
    };

    VulkanPipeline *coop8_pipeline(int tile_rows) {
        Coop8 &c = c8_[moe_detail::coop8_slot(tile_rows)];
        if (c.state != 0) return c.state > 0 ? c.pipe.get() : nullptr;
        c.state = -1;
        if (!core::device_supports_apple_coop8(m_dev_->device_traits())) {
            return nullptr;
        }
        std::pair<const uint32_t *, uint32_t> spv;
        try {
            spv = resolve_spv(moe_detail::coop8_key(tile_rows));
        } catch (const std::exception &) {
            return nullptr; // an artifact converted before the key existed
        }
        try {
            c.pipe = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>(6, DESCRIPTOR_TYPE_STORAGE),
                sizeof(matmul::GpuMatMulParam), spv.first,
                static_cast<int>(spv.second), false, 0, nullptr);
            for (auto &ds : c.ds) ds = c.pipe->allocDescriptorSets();
        } catch (const std::exception &e) {
            std::fprintf(stderr,
                         "[vkop] MoE coop8 module rejected (%s); keeping the "
                         "SIMT grouped GEMM\n",
                         e.what());
            c.pipe.reset();
            return nullptr;
        }
        c.state = 1;
        return c.pipe.get();
    }

    Coop8 c8_[4]; // by moe_detail::coop8_slot: 64-, 32-, 16-, 8-row tiles
};

class MoeGateUpBuffer : public MoeBuffer {
  public:
    explicit MoeGateUpBuffer(int fp16)
        : MoeBuffer(OpType::MOE_GATE_UP,
                    std::vector<VkDescriptorType>{
                        DESCRIPTOR_TYPE_STORAGE, // h (out)
                        DESCRIPTOR_TYPE_STORAGE, // x
                        DESCRIPTOR_TYPE_STORAGE, // ids
                        DESCRIPTOR_TYPE_STORAGE, // W_gu
                        DESCRIPTOR_TYPE_STORAGE, // row scales (int8 pool)
                        DESCRIPTOR_TYPE_STORAGE, // route table (scratch)
                    },
                    sizeof(MoePC), fp16) {}

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        static const char *kOp = "MoeGateUp";
        if (inputs.size() < 3 || outputs.empty()) {
            throw std::runtime_error("MoeGateUp: needs x, ids, W_gu -> h");
        }
        const auto &x = inputs[0];
        const auto &w = inputs[2];
        if (!x || !w) throw std::runtime_error("MoeGateUp: x / W_gu unbound");
        const auto xs = x->getShape();
        const auto ws = w->getShape();
        if (xs.size() != 2 || ws.size() != 3 || ws[1] % 2 != 0 ||
            ws[2] != xs[1]) {
            throw std::runtime_error(
                "MoeGateUp: want x [T,H] and W_gu [E,2I,H]");
        }
        const int tokens = xs[0], hidden = xs[1];
        const int experts = ws[0], inter = ws[1] / 2;
        const auto is = inputs[1] ? inputs[1]->getShape() : std::vector<int>{};
        const int top_k = is.empty() ? 0 : is.back();
        if (tokens <= 0 || top_k <= 0 || top_k > experts) {
            throw std::runtime_error("MoeGateUp: empty or bad extent (T=" +
                                     std::to_string(tokens) + ", K=" +
                                     std::to_string(top_k) + ")");
        }
        if (experts > moe_detail::kMaxExperts) {
            throw std::runtime_error("MoeGateUp: more than 256 experts");
        }
        moe_detail::require_ids(inputs[1], tokens, top_k, kOp);
        const auto &want = x->dtype();
        moe_detail::require_float_like(x, want, kOp, "x");
        moe_detail::require_float_like(outputs[0], want, kOp, "h");
        const auto scale = inputs.size() > 3 ? inputs[3] : nullptr;
        const moe_detail::PoolFmt fmt = moe_detail::check_pool(
            w, scale, want, experts, 2 * inter, hidden, kOp);

        const bool grouped = tokens >= moe_detail::grouped_min_tokens();
        const int rows = tokens * top_k;
        const int c8_rows =
            grouped ? coop8_usable(want, 2 * inter, hidden, rows, experts) : 0;
        const bool coop8 = c8_rows != 0;
        const int tr = coop8 ? c8_rows : moe_detail::kSimtRows;
        const int tiles = moe_detail::max_tiles(rows, experts, tr);
        ensure_scratch(route_, route_bytes_,
                       grouped ? sizeof(int) * static_cast<size_t>(tiles) *
                                     (1 + tr)
                               : 0);

        std::shared_ptr<VulkanBuffer> out_b, x_b, pool_b, scale_b;
        dispatch_by_dtype(want, [&](auto tag) {
            using T = decltype(tag);
            moe_detail::shape_output<T>(outputs[0], {tokens, top_k, inter});
            out_b = bind_ssbo<T>(outputs[0], /*is_output=*/true);
            x_b = bind_ssbo<T>(x, false);
            bind_ssbo<int>(inputs[1], false);
            std::tie(pool_b, scale_b) = bind_pool<T>(w, scale, fmt.fmt);
        });
        objs_.emplace_back(route_);
        MoePC pc{};
        pc.w_fmt = fmt.fmt;
        pc.group = fmt.group;
        pc.tokens = tokens;
        pc.top_k = top_k;
        pc.hidden = hidden;
        pc.inter = inter;
        pc.num_experts = experts;
        pc.max_tiles = tiles;
        pc.tile_rows = tr;
        if (!grouped) {
            pc.mode = 0;
            submit(&pc, rows, UP_DIV(inter, moe_detail::kBand), 1);
            return;
        }
        pc.mode = 1;
        submit(&pc, 1, 1, 1);
        route_->shaderWriteBarrier(m_cmd_->get());
        if (coop8) {
            run_coop8(out_b, x_b, pool_b, scale_b, route_, rows, 2 * inter,
                      hidden, /*a_div=*/top_k, tiles, fmt, /*wide=*/2, tr);
            return;
        }
        pc.mode = 2;
        submit(&pc, tiles, UP_DIV(inter, moe_detail::kSimtCols), 1);
    }
};

class MoeDownBuffer : public MoeBuffer {
  public:
    explicit MoeDownBuffer(int fp16)
        : MoeBuffer(OpType::MOE_DOWN,
                    std::vector<VkDescriptorType>{
                        DESCRIPTOR_TYPE_STORAGE, // y (out)
                        DESCRIPTOR_TYPE_STORAGE, // h
                        DESCRIPTOR_TYPE_STORAGE, // ids
                        DESCRIPTOR_TYPE_STORAGE, // routing weights
                        DESCRIPTOR_TYPE_STORAGE, // W_d
                        DESCRIPTOR_TYPE_STORAGE, // row scales (int8 pool)
                        DESCRIPTOR_TYPE_STORAGE, // route table (scratch)
                        DESCRIPTOR_TYPE_STORAGE, // per-slot ys (scratch)
                    },
                    sizeof(MoePC), fp16) {}

  private:
    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        static const char *kOp = "MoeDown";
        if (inputs.size() < 4 || outputs.empty()) {
            throw std::runtime_error("MoeDown: needs h, ids, w, W_d -> y");
        }
        const auto &h = inputs[0];
        const auto &rw = inputs[2];
        const auto &w = inputs[3];
        if (!h || !rw || !w) {
            throw std::runtime_error("MoeDown: h / w / W_d unbound");
        }
        const auto hs = h->getShape();
        const auto ws = w->getShape();
        if (hs.size() != 3 || ws.size() != 3 || ws[2] != hs[2]) {
            throw std::runtime_error(
                "MoeDown: want h [T,K,I] and W_d [E,H,I]");
        }
        const int tokens = hs[0], top_k = hs[1], inter = hs[2];
        const int experts = ws[0], hidden = ws[1];
        if (tokens <= 0 || top_k <= 0 || top_k > experts) {
            throw std::runtime_error("MoeDown: empty or bad extent");
        }
        if (experts > moe_detail::kMaxExperts) {
            throw std::runtime_error("MoeDown: more than 256 experts");
        }
        moe_detail::require_ids(inputs[1], tokens, top_k, kOp);
        if (moe_detail::elements(rw) != tokens * top_k) {
            throw std::runtime_error("MoeDown: routing weights are not T x K");
        }
        const auto &want = h->dtype();
        moe_detail::require_float_like(h, want, kOp, "h");
        moe_detail::require_float_like(rw, want, kOp, "routing weights");
        moe_detail::require_float_like(outputs[0], want, kOp, "y");
        const auto scale = inputs.size() > 4 ? inputs[4] : nullptr;
        const moe_detail::PoolFmt fmt = moe_detail::check_pool(
            w, scale, want, experts, hidden, inter, kOp);

        const bool grouped = tokens >= moe_detail::grouped_min_tokens();
        const int rows = tokens * top_k;
        const int c8_rows =
            grouped ? coop8_usable(want, hidden, inter, rows, experts) : 0;
        const bool coop8 = c8_rows != 0;
        const int tr = coop8 ? c8_rows : moe_detail::kSimtRows;
        const int tiles = moe_detail::max_tiles(rows, experts, tr);
        const size_t act_bytes = want == typeid(uint16_t) ? 2 : 4;
        ensure_scratch(route_, route_bytes_,
                       grouped ? sizeof(int) * static_cast<size_t>(tiles) *
                                     (1 + tr)
                               : 0);
        ensure_scratch(ys_, ys_bytes_,
                       grouped ? act_bytes * static_cast<size_t>(rows) *
                                     hidden
                               : 0);

        std::shared_ptr<VulkanBuffer> h_b, pool_b, scale_b;
        dispatch_by_dtype(want, [&](auto tag) {
            using T = decltype(tag);
            moe_detail::shape_output<T>(outputs[0], {tokens, hidden});
            bind_ssbo<T>(outputs[0], /*is_output=*/true);
            h_b = bind_ssbo<T>(h, false);
            bind_ssbo<int>(inputs[1], false);
            bind_ssbo<T>(rw, false);
            std::tie(pool_b, scale_b) = bind_pool<T>(w, scale, fmt.fmt);
        });
        objs_.emplace_back(route_);
        objs_.emplace_back(ys_);
        MoePC pc{};
        pc.w_fmt = fmt.fmt;
        pc.group = fmt.group;
        pc.tokens = tokens;
        pc.top_k = top_k;
        pc.hidden = hidden;
        pc.inter = inter;
        pc.num_experts = experts;
        pc.max_tiles = tiles;
        pc.tile_rows = tr;
        if (!grouped) {
            pc.mode = 0;
            submit(&pc, tokens, UP_DIV(hidden, moe_detail::kBand), 1);
            return;
        }
        pc.mode = 1;
        submit(&pc, 1, 1, 1);
        route_->shaderWriteBarrier(m_cmd_->get());
        if (coop8) {
            run_coop8(ys_, h_b, pool_b, scale_b, route_, rows, hidden, inter,
                      /*a_div=*/1, tiles, fmt, /*wide=*/0, tr);
        } else {
            pc.mode = 2;
            submit(&pc, tiles, UP_DIV(hidden, moe_detail::kSimtCols), 1);
        }
        ys_->shaderWriteBarrier(m_cmd_->get());
        pc.mode = 3;
        submit(&pc, UP_DIV(tokens * hidden, 256), 1, 1);
    }

    std::shared_ptr<VulkanBuffer> ys_;
    size_t ys_bytes_ = 0;
};

class MoeGateUp : public PimplFacade {
  public:
    MoeGateUp(int fp16, bool /*backend_buffer*/)
        : PimplFacade(OpType::MOE_GATE_UP) {
        impl_ = std::make_unique<MoeGateUpBuffer>(fp16);
    }
};

class MoeDown : public PimplFacade {
  public:
    MoeDown(int fp16, bool /*backend_buffer*/)
        : PimplFacade(OpType::MOE_DOWN) {
        impl_ = std::make_unique<MoeDownBuffer>(fp16);
    }
};

} // namespace ops
} // namespace vkop

#endif // OPS_MOE_FFN_HPP_
