// MoeGateUp / MoeDown (ops/MoeFFN.hpp) against a torch reference.
//
// Shapes are chosen to hit the kernels' edges: H and I that are not multiples
// of the 32-lane stride or the 4-row band (tail lanes and tail rows), one
// token (decode) and many (prefill), top_k from 1 to 4, and routing that
// picks distinct experts per token in arbitrary order, so a kernel that
// ignored the ids, read slot s as expert s, or swapped the gate and up halves
// of the fused [E, 2I, H] pool would be caught. Each op is checked on its own
// (MoeDown is fed the reference h), fp32 and fp16, with a same-width pool,
// with an int8 pool plus per-row scales, and with K-major kq2/kq3/kq4 pools
// plus their fp16 (scale, zero) tables.
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "core/Tensor.hpp"
#include "ops/OperatorFactory.hpp"
#include "ops/Ops.hpp"
#include "setup.hpp"

using vkop::core::Tensor;
using vkop::tests::TestCase;

namespace {

struct MoeShape {
    int tokens, top_k, experts, hidden, inter;
};

// Distinct expert ids per token, in random order.
torch::Tensor routing(const MoeShape &s) {
    std::vector<torch::Tensor> rows;
    for (int t = 0; t < s.tokens; ++t)
        rows.push_back(torch::randperm(s.experts).slice(0, 0, s.top_k));
    return torch::stack(rows).to(torch::kInt32);
}

template <typename T> class MoeFfnCase : public TestCase<T> {
  public:
    explicit MoeFfnCase(const char *op) : TestCase<T>(op) {}

    // Round through the test dtype so the reference sees what the GPU sees.
    torch::Tensor as_dev(const torch::Tensor &t) const {
        return t.to(this->getTorchConf().dtype()).to(torch::kFloat32);
    }

    std::shared_ptr<Tensor<T>> dev_tensor(const torch::Tensor &t) {
        std::vector<int> shape(t.sizes().begin(), t.sizes().end());
        auto out = std::make_shared<Tensor<T>>(shape);
        this->fillTensorFromTorch(out, t.to(this->getTorchConf().dtype()));
        return out;
    }

    // Per-row symmetric int8 (onnx2vkop moe_quant): codes and fp32 scales of
    // a [E, R, C] pool, plus the dequantized pool the reference must use.
    struct Int8Pool {
        std::shared_ptr<Tensor<int8_t>> codes;
        std::shared_ptr<Tensor<float>> scales;
        torch::Tensor dequant;
    };
    static Int8Pool int8_pool(const torch::Tensor &w) {
        auto scale = w.abs().amax(2) / 127.0;                    // [E, R]
        auto q = torch::round(w / scale.unsqueeze(2)).clamp(-127, 127);
        Int8Pool p;
        p.dequant = q * scale.unsqueeze(2);
        auto q8 = q.to(torch::kInt8).contiguous();
        std::vector<int> shape(w.sizes().begin(), w.sizes().end());
        p.codes = std::make_shared<Tensor<int8_t>>(shape);
        std::vector<int8_t> cv(q8.data_ptr<int8_t>(),
                               q8.data_ptr<int8_t>() + q8.numel());
        p.codes->fillToCPU(cv);
        auto sc = scale.to(torch::kFloat32).contiguous();
        p.scales = std::make_shared<Tensor<float>>(
            std::vector<int>{shape[0], shape[1]});
        std::vector<float> sv(sc.data_ptr<float>(),
                              sc.data_ptr<float>() + sc.numel());
        p.scales->fillToCPU(sv);
        return p;
    }

    // K-major affine kq<bits> (onnx2vkop --expert-quant kq<b>): per (row,
    // group of C) min/max RTN, w = s * (q - z) with s and z stored fp16 (z
    // fractional, s of either sign); each row packed as matmul_lowbit.comp's
    // column blocks.
    struct KqPool {
        std::shared_ptr<Tensor<int8_t>> codes;
        std::shared_ptr<Tensor<uint16_t>> table;
        torch::Tensor dequant;
    };
    static KqPool kq_pool(const torch::Tensor &w, int bits, int group) {
        const int E = w.size(0), R = w.size(1), C = w.size(2);
        const int ng = C / group;
        const int levels = (1 << bits) - 1;
        auto g = w.reshape({E, R, ng, group});
        auto mn = std::get<0>(g.min(3));
        auto mx = std::get<0>(g.max(3));
        auto sc = ((mx - mn) / levels).clamp_min(1e-6);
        auto z = -mn / sc;
        // Half the groups with a NEGATIVE scale (sym GPTQ / AutoRound exports
        // carry them): s' = -s, z' = levels - z decodes the same range.
        auto neg = torch::rand(sc.sizes()) < 0.5;
        sc = torch::where(neg, -sc, sc);
        z = torch::where(neg, levels - z, z);
        // what the kernel decodes with
        auto sh = sc.to(torch::kHalf).to(torch::kFloat32);
        auto zh = z.to(torch::kHalf).to(torch::kFloat32);
        auto q = torch::round(g / sh.unsqueeze(3) + zh.unsqueeze(3))
                     .clamp(0, levels);
        KqPool p;
        p.dequant = (sh.unsqueeze(3) * (q - zh.unsqueeze(3)))
                        .reshape({E, R, C});
        auto qc = q.reshape({E * R, C}).to(torch::kUInt8).contiguous();
        const uint8_t *qp = qc.data_ptr<uint8_t>();
        const int nb = C / 32;
        std::vector<uint32_t> words(static_cast<size_t>(E) * R * nb * bits, 0u);
        for (int r = 0; r < E * R; ++r) {
            for (int kb = 0; kb < nb; ++kb) {
                uint32_t *b = &words[(static_cast<size_t>(r) * nb + kb) * bits];
                for (int kk = 0; kk < 32; ++kk) {
                    const uint32_t c = qp[static_cast<size_t>(r) * C + kb * 32 + kk];
                    if (bits == 4) {
                        const int j = kk / 8, x = kk % 8;
                        b[j] |= (c & 15u) << (8 * (x % 4) + 4 * (x / 4));
                    } else {
                        const int j = kk / 16, x = kk % 16;
                        b[j] |= (c & 3u) << (8 * (x % 4) + 2 * (x / 4));
                        if (bits == 3) {
                            b[2] |= ((c >> 2) & 1u) << (8 * (kk % 4) + kk / 4);
                        }
                    }
                }
            }
        }
        std::vector<int8_t> bytes(words.size() * 4);
        std::memcpy(bytes.data(), words.data(), bytes.size());
        p.codes = std::make_shared<Tensor<int8_t>>(std::vector<int>{E, R, C});
        p.codes->set_elem_kind(bits == 2   ? vkop::core::ElemKind::kKq2
                               : bits == 3 ? vkop::core::ElemKind::kKq3
                                           : vkop::core::ElemKind::kKq4);
        p.codes->set_payload_bytes(static_cast<int>(bytes.size()));
        p.codes->fillToCPU(bytes);
        auto tab = torch::stack({sc, z}, 3).to(torch::kHalf).contiguous();
        const auto *tp = reinterpret_cast<const uint16_t *>(tab.data_ptr());
        std::vector<uint16_t> tv(tp, tp + tab.numel());
        p.table = std::make_shared<Tensor<uint16_t>>(
            std::vector<int>{E, R, ng, 2});
        p.table->fillToCPU(tv);
        return p;
    }

    static std::shared_ptr<Tensor<int>> id_tensor(const torch::Tensor &ids) {
        std::vector<int> shape(ids.sizes().begin(), ids.sizes().end());
        auto out = std::make_shared<Tensor<int>>(shape);
        auto c = ids.contiguous();
        std::vector<int> v(c.data_ptr<int>(), c.data_ptr<int>() + c.numel());
        out->fillToCPU(v);
        return out;
    }
};

// pool: 0 same width, 1 int8, 2/3/4 kq<pool> with K group `group`.
template <typename T>
bool gate_up_matches(const MoeShape &s, int pool, int group = 32) {
    MoeFfnCase<T> c("MoeGateUp");
    auto x = c.as_dev(torch::randn({s.tokens, s.hidden}));
    auto w = c.as_dev(torch::randn({s.experts, 2 * s.inter, s.hidden}) /
                      std::sqrt(static_cast<double>(s.hidden)));
    auto ids = routing(s);
    std::vector<std::shared_ptr<vkop::core::ITensor>> in{
        c.dev_tensor(x), MoeFfnCase<T>::id_tensor(ids)};
    if (pool >= 2) {
        auto p = MoeFfnCase<T>::kq_pool(w, pool, group);
        w = p.dequant;
        in.push_back(p.codes);
        in.push_back(p.table);
    } else if (pool == 1) {
        auto p = MoeFfnCase<T>::int8_pool(w);
        w = p.dequant;
        in.push_back(p.codes);
        in.push_back(p.scales);
    } else {
        in.push_back(c.dev_tensor(w));
    }
    auto sel = w.index({ids.to(torch::kLong)});            // [T,K,2I,H]
    auto gu = torch::einsum("th,tknh->tkn", {x, sel});
    auto h = torch::silu(gu.slice(2, 0, s.inter)) * gu.slice(2, s.inter);
    return c.run_test(in, {c.dev_tensor(h)});
}

template <typename T>
bool down_matches(const MoeShape &s, int pool, int group = 32) {
    MoeFfnCase<T> c("MoeDown");
    auto h = c.as_dev(torch::randn({s.tokens, s.top_k, s.inter}));
    auto rw = c.as_dev(torch::softmax(torch::randn({s.tokens, s.top_k}), 1));
    auto w = c.as_dev(torch::randn({s.experts, s.hidden, s.inter}) /
                      std::sqrt(static_cast<double>(s.inter)));
    auto ids = routing(s);
    std::vector<std::shared_ptr<vkop::core::ITensor>> in{
        c.dev_tensor(h), MoeFfnCase<T>::id_tensor(ids), c.dev_tensor(rw)};
    if (pool >= 2) {
        auto p = MoeFfnCase<T>::kq_pool(w, pool, group);
        w = p.dequant;
        in.push_back(p.codes);
        in.push_back(p.table);
    } else if (pool == 1) {
        auto p = MoeFfnCase<T>::int8_pool(w);
        w = p.dequant;
        in.push_back(p.codes);
        in.push_back(p.scales);
    } else {
        in.push_back(c.dev_tensor(w));
    }
    auto sel = w.index({ids.to(torch::kLong)});            // [T,K,H,I]
    auto y = (torch::einsum("tki,tkhi->tkh", {h, sel}) * rw.unsqueeze(-1))
                 .sum(1);
    return c.run_test(in, {c.dev_tensor(y)});
}

const std::vector<MoeShape> kShapes = {
    {1, 2, 6, 96, 40},   // decode, tail lanes (96 % 32 == 0 but 40 % 32 != 0)
    {5, 4, 6, 100, 42},  // tails in both H and I, top-4
    {33, 1, 3, 64, 30},  // top-1, I not a multiple of the 8-row band
    {70, 4, 7, 72, 50},  // 280 rows: several full + partial 32-row tiles per
                         // expert, and H / I tails inside a 32x32 tile
    {3, 2, 40, 64, 32},  // more experts than rows: most experts get none
    {2, 2, 4, 67, 33},   // odd H and I: the decode GEMV's per-element walk
                         // (rows not word-aligned for any pool format)
    // coop8-eligible (gate_up N = 2I % 64 and K = H % 16; down N = H % 64,
    // K = I % 16), so the Apple grouped GEMM runs on these:
    {40, 4, 9, 128, 64},   // 160 rows: partial 64-row tiles per expert
    {130, 2, 5, 64, 96},   // H = one 64-column tile; I = 96 (3 x 32 pairs)
    {24, 2, 3, 48, 64},    // gate_up K = H = 48: coop8-eligible (% 16) but
                           // not for the 16- / 8-row tiles' 32-deep K step,
                           // which must fall back to the 32-row build
};

// Every execution path for every shape: the decode GEMV (forced by a
// threshold no shape reaches), the SIMT grouped GEMM (threshold 1,
// VKOP_MOE_COOP8=0) and the coop8 grouped GEMM with 64-, 32-, 16- and 8-row
// tiles
// (threshold 1; taken on Apple for the eligible shapes, else the same SIMT
// kernel), so none is only exercised by the shapes that happen to cross the
// defaults.
struct Path {
    const char *min_t;
    const char *coop8;
    const char *rows;
};
const Path kPaths[] = {{"100000", "1", "64"},
                       {"1", "0", "64"},
                       {"1", "1", "64"},
                       {"1", "1", "32"},
                       {"1", "1", "16"},
                       {"1", "1", "8"}};

class MoeFfnTest : public ::testing::Test {
  protected:
    void SetUp() override {
        // Buffer-only ops: make the harness bind SSBOs, not images.
        setenv("VKOP_BUFFER_BACKEND", "1", 1);
        torch::manual_seed(7);
    }
    void TearDown() override {
        unsetenv("VKOP_MOE_GROUPED_MIN_T");
        unsetenv("VKOP_MOE_COOP8");
        unsetenv("VKOP_MOE_COOP8_ROWS");
    }
};

#define FOR_EACH_PATH_AND_SHAPE(body)                                      \
    FOR_EACH_PATH_AND_SHAPE_IN(kShapes, body)

#define FOR_EACH_PATH_AND_SHAPE_IN(shapes, body)                           \
    for (const Path &path : kPaths) {                                      \
        setenv("VKOP_MOE_GROUPED_MIN_T", path.min_t, 1);                   \
        setenv("VKOP_MOE_COOP8", path.coop8, 1);                           \
        setenv("VKOP_MOE_COOP8_ROWS", path.rows, 1);                       \
        for (const auto &s : shapes) {                                     \
            SCOPED_TRACE(std::string("grouped_min_t=") + path.min_t +      \
                         " coop8=" + path.coop8 + "/" + path.rows +        \
                         " T=" + std::to_string(s.tokens) +                \
                         " K=" + std::to_string(s.top_k));                 \
            body;                                                          \
        }                                                                  \
    }

TEST_F(MoeFfnTest, GateUpFp32) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(gate_up_matches<float>(s, 0)));
}
TEST_F(MoeFfnTest, GateUpFp16) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(gate_up_matches<uint16_t>(s, 0)));
}
TEST_F(MoeFfnTest, DownFp32) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(down_matches<float>(s, 0)));
}
TEST_F(MoeFfnTest, DownFp16) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(down_matches<uint16_t>(s, 0)));
}
// int8 pools (per-row codes + fp32 scales) against the DEQUANTIZED pool, so
// the tolerance is the kernel's, not the quantizer's. The odd row widths put
// rows at byte offsets that are not word aligned.
TEST_F(MoeFfnTest, GateUpInt8PoolFp32) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(gate_up_matches<float>(s, 1)));
}
TEST_F(MoeFfnTest, GateUpInt8PoolFp16) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(gate_up_matches<uint16_t>(s, 1)));
}
TEST_F(MoeFfnTest, DownInt8PoolFp32) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(down_matches<float>(s, 1)));
}
TEST_F(MoeFfnTest, DownInt8PoolFp16) {
    FOR_EACH_PATH_AND_SHAPE(EXPECT_TRUE(down_matches<uint16_t>(s, 1)));
}

// kq pools need H and I % 32 (whole 32-k blocks). Decode (T = 1, 2),
// grouped SIMT and coop8 (the last two shapes are coop8-eligible), groups
// 32 and 64, every code width; checked against the DEQUANTIZED pool.
const std::vector<MoeShape> kKqShapes = {
    {1, 2, 6, 96, 64},    // decode, 3 / 2 blocks per row (lane tails)
    {2, 4, 6, 128, 32},   // decode, top-4, I = one block
    {3, 2, 40, 64, 32},   // more experts than rows
    {40, 4, 9, 128, 64},  // 160 rows: partial 64-row tiles per expert
    {130, 2, 5, 64, 96},  // I = 3 blocks
};

TEST_F(MoeFfnTest, GateUpKqPool) {
    for (int bits : {2, 3, 4}) {
        for (int group : {32, 64}) {
            SCOPED_TRACE("kq" + std::to_string(bits) + " g" +
                         std::to_string(group));
            FOR_EACH_PATH_AND_SHAPE_IN(
                kKqShapes,
                if (s.hidden % group == 0) {
                    EXPECT_TRUE(gate_up_matches<uint16_t>(s, bits, group));
                    EXPECT_TRUE(gate_up_matches<float>(s, bits, group));
                });
        }
    }
}
TEST_F(MoeFfnTest, DownKqPool) {
    for (int bits : {2, 3, 4}) {
        for (int group : {32, 64}) {
            SCOPED_TRACE("kq" + std::to_string(bits) + " g" +
                         std::to_string(group));
            FOR_EACH_PATH_AND_SHAPE_IN(
                kKqShapes,
                if (s.inter % group == 0) {
                    EXPECT_TRUE(down_matches<uint16_t>(s, bits, group));
                    EXPECT_TRUE(down_matches<float>(s, bits, group));
                });
        }
    }
}

} // namespace
