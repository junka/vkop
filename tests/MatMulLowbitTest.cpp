// K-major affine low-bit weight-only MatMul (core::ElemKind::kKq2/3/4,
// shaders/buffer/matmul_lowbit.comp) against a double-precision reference of
// the same codes: [A, W_kq, scale_zero fp16 [N, K/group, 2]], w = s * (q - z).
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <random>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "setup.hpp"
#include "core/Tensor.hpp"
#include "include/logger.hpp"

using vkop::core::Tensor;
using vkop::tests::TestCase;

namespace lowbit_test {

// The payload layout matmul_lowbit.comp documents: column n is a run of K/32
// blocks of `bits` words; within a block one unpackUnorm4x8 covers 4
// consecutive k. Also the reference for onnx2vkop's packer.
std::vector<uint32_t> pack_kq(int bits, const std::vector<uint8_t> &codes,
                              int K, int N) {
    const int nb = K / 32;
    std::vector<uint32_t> out(static_cast<size_t>(N) * nb * bits, 0u);
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < nb; ++kb) {
            uint32_t *b = &out[(static_cast<size_t>(n) * nb + kb) * bits];
            for (int kk = 0; kk < 32; ++kk) {
                const uint32_t q =
                    codes[static_cast<size_t>(kb * 32 + kk) * N + n];
                if (bits == 4) {
                    const int j = kk / 8, r = kk % 8;
                    b[j] |= (q & 15u) << (8 * (r % 4) + 4 * (r / 4));
                } else {
                    const int j = kk / 16, r = kk % 16;
                    b[j] |= (q & 3u) << (8 * (r % 4) + 2 * (r / 4));
                    if (bits == 3) {
                        b[2] |= ((q >> 2) & 1u) << (8 * (kk % 4) + kk / 4);
                    }
                }
            }
        }
    }
    return out;
}

float half_round(float f) {
    return vkop::core::ITensor::fp16_to_fp32(vkop::core::ITensor::fp32_to_fp16(f));
}

template <typename T>
class MatMulLowbitTest : public TestCase<T> {
  public:
    // kq2/kq3/kq4 weights have kernels only on the buffer (SSBO) backend; the
    // image MatMul refuses them ("does not read that format"). Held for the
    // case's lifetime so every run_test on it takes the buffer path on a
    // device with image support too, not only under VKOP_BUFFER_BACKEND=1.
    vkop::tests::ScopedBufferBackend buffer_backend_;
    std::shared_ptr<Tensor<T>> inputa;
    std::shared_ptr<Tensor<int8_t>> weight;
    std::shared_ptr<Tensor<uint16_t>> scale_min;
    std::shared_ptr<Tensor<T>> output;

    std::unordered_map<std::string, std::string> attr;

    // swiglu: n is the INTERLEAVED width (gate g0..g3 then up u0..u3 per
    // 8 columns, the converter's fold layout) and the output is
    // silu(g) * u, [.., n / 2], with g and u rounded to the activation type
    // first as the unfused graph would.
    // neg_scales: about half the (scale, zero) groups get a negative scale.
    MatMulLowbitTest(int bits, int m, int k, int n, int group,
                     bool swiglu = false, bool neg_scales = false)
        : TestCase<T>("MatMul"), bits_(bits), m_(m), k_(k), n_(n),
          group_(group), swiglu_(swiglu), neg_(neg_scales) {
        if (swiglu_) attr["swiglu"] = "1";
        init();
    }

    std::string route; // the op's route tag, set by verify_output

    bool verify_output(const std::unique_ptr<vkop::ops::Operator> &op, int,
                       const std::shared_ptr<vkop::core::ITensor> &output,
                       const std::shared_ptr<vkop::core::ITensor> &expect)
        override {
        route = op ? op->route_tag() : std::string();
        auto out = vkop::core::as_tensor<T>(output);
        auto exp = vkop::core::as_tensor<T>(expect);
        for (int i = 0; i < out->num_elements(); i++) {
            const float ov = to_float((*out)[i]);
            const float ev = to_float((*exp)[i]);
            const float thr = std::max(0.02F, std::abs(ev) * 0.01F);
            if (!(std::abs(ov - ev) <= thr)) {
                LOG_ERROR("kq%d MatMul m%d k%d n%d g%d (%s) fail at %d: %f vs %f",
                          bits_, m_, k_, n_, group_, route.c_str(), i, ov, ev);
                return false;
            }
        }
        return true;
    }

  private:
    int bits_, m_, k_, n_, group_;
    bool swiglu_ = false;
    bool neg_ = false;

    static float to_float(T v) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return vkop::core::ITensor::fp16_to_fp32(v);
        } else {
            return v;
        }
    }
    static T from_float(float f) {
        if constexpr (std::is_same_v<T, uint16_t>) {
            return vkop::core::ITensor::fp32_to_fp16(f);
        } else {
            return f;
        }
    }

    void init() {
        std::mt19937 rng(1234 + bits_ * 7 + m_ + k_ + n_);
        std::uniform_real_distribution<float> ud(-1.F, 1.F);
        std::uniform_real_distribution<float> sd(0.01F, 0.05F);
        // zero in code units, fractional (an RTN group) -- the kernel must not
        // assume an integer.
        std::uniform_real_distribution<float> md(0.0F, float((1 << bits_) - 1));
        const int levels = 1 << bits_;
        const int ng = k_ / group_;

        std::vector<T> a(static_cast<size_t>(m_) * k_);
        std::vector<float> af(a.size());
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = from_float(ud(rng));
            af[i] = to_float(a[i]);
        }
        std::vector<uint8_t> codes(static_cast<size_t>(k_) * n_);
        for (auto &c : codes) c = static_cast<uint8_t>(rng() % levels);
        std::vector<uint16_t> sm(static_cast<size_t>(n_) * ng * 2);
        std::vector<float> sf(sm.size());
        for (size_t i = 0; i < sm.size(); ++i) {
            float v = (i % 2 == 0) ? sd(rng) : md(rng);
            if (neg_ && i % 2 == 0 && (rng() & 1u)) v = -v;
            sm[i] = vkop::core::ITensor::fp32_to_fp16(v);
            sf[i] = half_round(v);
        }
        std::vector<T> y(static_cast<size_t>(m_) * n_);
        for (int i = 0; i < m_; ++i) {
            for (int n = 0; n < n_; ++n) {
                double acc = 0.0;
                for (int kk = 0; kk < k_; ++kk) {
                    const size_t gi = (static_cast<size_t>(n) * ng + kk / group_) * 2;
                    const double w = double(sf[gi]) *
                                     (codes[static_cast<size_t>(kk) * n_ + n] - double(sf[gi + 1]));
                    acc += double(af[static_cast<size_t>(i) * k_ + kk]) * w;
                }
                y[static_cast<size_t>(i) * n_ + n] = from_float(static_cast<float>(acc));
            }
        }

        inputa = std::make_shared<Tensor<T>>(std::vector<int>{1, m_, k_});
        inputa->fillToCPU(a);
        const auto words = pack_kq(bits_, codes, k_, n_);
        std::vector<int8_t> bytes(words.size() * 4);
        std::memcpy(bytes.data(), words.data(), bytes.size());
        weight = std::make_shared<Tensor<int8_t>>(std::vector<int>{k_, n_});
        weight->set_elem_kind(bits_ == 2   ? vkop::core::ElemKind::kKq2
                              : bits_ == 3 ? vkop::core::ElemKind::kKq3
                                           : vkop::core::ElemKind::kKq4);
        weight->set_payload_bytes(static_cast<int>(bytes.size()));
        weight->fillToCPU(bytes);
        scale_min = std::make_shared<Tensor<uint16_t>>(std::vector<int>{n_, ng, 2});
        scale_min->fillToCPU(sm);
        if (swiglu_) {
            const int nu = n_ / 2;
            std::vector<T> ys(static_cast<size_t>(m_) * nu);
            for (int i = 0; i < m_; ++i) {
                for (int c = 0; c < nu; ++c) {
                    const size_t base = static_cast<size_t>(i) * n_ + (c / 4) * 8 + c % 4;
                    const float g = to_float(y[base]);
                    const float u = to_float(y[base + 4]);
                    ys[static_cast<size_t>(i) * nu + c] =
                        from_float(g / (1.0F + std::exp(-g)) * u);
                }
            }
            output = std::make_shared<Tensor<T>>(std::vector<int>{1, m_, nu});
            output->fillToCPU(ys);
            return;
        }
        output = std::make_shared<Tensor<T>>(std::vector<int>{1, m_, n_});
        output->fillToCPU(y);
    }
};

template <typename T>
void run_lowbit(const std::vector<std::tuple<int, int, int, int>> &cases) {
    for (int bits : {2, 3, 4}) {
        for (const auto &[m, k, n, group] : cases) {
            MatMulLowbitTest<T> t(bits, m, k, n, group);
            EXPECT_TRUE(t.run_test({t.inputa, t.weight, t.scale_min}, {t.output}))
                << "kq" << bits << " m" << m << " k" << k << " n" << n << " g" << group;
        }
    }
}

// Shapes: one K block per lane and fewer (K < 32 * 32), a partial last
// workgroup in N (n % 32 != 0), the single-row decode build (m 1, 3) and the
// 4-row build with a ragged last row block (m 17), and group 32 / 64 / 128.
const std::vector<std::tuple<int, int, int, int>> kCases = {
    {1, 256, 64, 128}, {1, 2048, 40, 128}, {3, 512, 96, 64},
    {17, 1024, 72, 32}, {5, 128, 8, 128},
};

// The SwiGLU gate/up fold's epilogue: the decode build (m 1, 3) and the
// 4-row build (m 6, 17, a ragged last row block).
void run_lowbit_swiglu() {
    for (int bits : {2, 3, 4}) {
        for (const auto &[m, k, n, group] :
             std::vector<std::tuple<int, int, int, int>>{
                 {1, 256, 64, 128}, {3, 512, 128, 64}, {6, 256, 64, 32},
                 {17, 1024, 96, 128}}) {
            MatMulLowbitTest<uint16_t> t(bits, m, k, n, group, true);
            EXPECT_TRUE(t.run_test(
                {t.inputa, t.weight, t.scale_min}, {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(t.attr);
                }))
                << "swiglu kq" << bits << " m" << m << " k" << k << " n" << n;
        }
    }
}

} // namespace lowbit_test

TEST(MatMulLowbitTest, Fp16Activations) { lowbit_test::run_lowbit<uint16_t>(lowbit_test::kCases); }
TEST(MatMulLowbitTest, Fp32Activations) { lowbit_test::run_lowbit<float>(lowbit_test::kCases); }
TEST(MatMulLowbitTest, SwigluEpilogue) { lowbit_test::run_lowbit_swiglu(); }
// Prefill-sized row counts: the cooperative-matrix GEMM (try_lowbit_coop:
// Apple 8x8 via MoltenVK, KHR 16x16 where listed; else the GEMV), with a
// ragged last 64-row tile and N not a multiple of the 64-column tile.
TEST(MatMulLowbitTest, PrefillRows) {
    lowbit_test::run_lowbit<uint16_t>(
        {{24, 512, 200, 32}, {100, 1024, 328, 128}, {300, 256, 72, 64}});
}
TEST(MatMulLowbitTest, PrefillRowsSwiglu) {
    for (int bits : {2, 3, 4}) {
        for (const auto &[m, k, n, group] :
             std::vector<std::tuple<int, int, int, int>>{
                 {64, 384, 136, 128}, {130, 512, 64, 32}}) {
            lowbit_test::MatMulLowbitTest<uint16_t> t(bits, m, k, n, group, true);
            EXPECT_TRUE(t.run_test(
                {t.inputa, t.weight, t.scale_min}, {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(t.attr);
                }))
                << "swiglu kq" << bits << " m" << m << " k" << k << " n" << n;
        }
    }
}
// Large-M cases for the SIMT tiled GEMM (try_lowbit_tiled, 64x64 and 32x64
// two-K-slice tiles; taken from 12 / 20 rows up). On a device with coopmat or
// Metal 4 those routes win; force this one with VKOP_LOWBIT_COOP=0
// VKOP_METAL4_KQ_MIN_ROWS=100000 (and VKOP_LOWBIT_TILED_CFG=64|32 to pin a
// tile). Ragged rows against both tile heights, N not a multiple of 64, an
// odd K block count (the two-slice split), groups 32 / 64 / 128.
namespace lowbit_test {
const std::vector<std::tuple<int, int, int, int>> kTiledCases = {
    {31, 512, 200, 64}, {64, 160, 136, 32}, {100, 640, 328, 128},
    {300, 384, 72, 64}, {5, 256, 64, 32},
};
} // namespace lowbit_test
TEST(MatMulLowbitTest, TiledRowsFp16) { lowbit_test::run_lowbit<uint16_t>(lowbit_test::kTiledCases); }
TEST(MatMulLowbitTest, TiledRowsFp32) { lowbit_test::run_lowbit<float>(lowbit_test::kTiledCases); }
TEST(MatMulLowbitTest, TiledRowsSwiglu) {
    for (int bits : {2, 3, 4}) {
        for (const auto &[m, k, n, group] :
             std::vector<std::tuple<int, int, int, int>>{
                 {31, 352, 200, 32}, {300, 256, 136, 128}}) {
            lowbit_test::MatMulLowbitTest<uint16_t> t(bits, m, k, n, group, true);
            EXPECT_TRUE(t.run_test(
                {t.inputa, t.weight, t.scale_min}, {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(t.attr);
                }))
                << "tiled swiglu kq" << bits << " m" << m << " k" << k << " n" << n;
        }
    }
}

// Split-K (grid K slices + reduce pass) of the coop and tile GEMMs at small
// row counts, M = 2..63: K block counts 11 / 17 / 33 / 65 (not divisible by
// the forced S = 3 or the automatic S), N not a multiple of 64, negative
// scales, swiglu, fp32 activations on the tile. The env knobs are read per
// record, so each case pins its route; Metal 4 may still take a case on M5
// (VKOP_METAL4_KQ_MIN_ROWS=100000 keeps it off), any route must be correct.
namespace lowbit_test {
struct EnvScope {
    std::vector<std::pair<std::string, std::string>> saved;
    void set(const char *k, const char *v) {
        const char *o = std::getenv(k);
        saved.emplace_back(k, o ? o : "\x01");
        setenv(k, v, 1);
    }
    ~EnvScope() {
        for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
            if (it->second == "\x01") {
                unsetenv(it->first.c_str());
            } else {
                setenv(it->first.c_str(), it->second.c_str(), 1);
            }
        }
    }
};
const std::vector<std::tuple<int, int, int, int>> kSplitCases = {
    {2, 352, 200, 32},  {5, 1056, 72, 96},   {12, 2080, 136, 32},
    {17, 544, 264, 32}, {31, 2080, 200, 160}, {33, 1056, 72, 32},
    {47, 352, 136, 32}, {63, 2080, 328, 160},
};
// K <= 1056 here: the reference uses exact weights, the coop route fp16-
// rounded ones, and silu(g) * u with |u| ~ sqrt(K) turns that rounding into
// > 1% at kq4 K = 2080 on EVERY coop route, split or not.
const std::vector<std::tuple<int, int, int, int>> kSplitSwigluCases = {
    {3, 352, 136, 32}, {20, 1056, 64, 96}, {40, 544, 200, 32}, {63, 1056, 72, 32},
};
// route: "coop" (64- or 32-row tile by M), "coop64" (VKOP_LOWBIT_COOP_M32=0)
// or "tile" (VKOP_LOWBIT_COOP=0); ksplit "3" or "0" (= the host's pick).
template <typename T>
void run_split(const char *route, const char *ksplit, bool swiglu) {
    EnvScope env;
    env.set("VKOP_LOWBIT_COOP_MIN_ROWS", "1");
    env.set("VKOP_LOWBIT_TILED_MIN_ROWS", "1");
    env.set("VKOP_LOWBIT_COOP_KSPLIT", ksplit);
    env.set("VKOP_LOWBIT_TILED_KSPLIT", ksplit);
    if (std::string(route) == "coop64") env.set("VKOP_LOWBIT_COOP_M32", "0");
    if (std::string(route) == "tile") env.set("VKOP_LOWBIT_COOP", "0");
    for (int bits : {2, 3, 4}) {
        for (const auto &[m, k, n, group] : swiglu ? kSplitSwigluCases : kSplitCases) {
            MatMulLowbitTest<T> t(bits, m, k, n, group, swiglu, /*neg=*/true);
            EXPECT_TRUE(t.run_test(
                {t.inputa, t.weight, t.scale_min}, {t.output},
                [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                    op->setAttribute(t.attr);
                }))
                << route << " ksplit " << ksplit << (swiglu ? " swiglu" : "")
                << " kq" << bits << " m" << m << " k" << k << " n" << n
                << " g" << group << " route " << t.route;
        }
    }
}
} // namespace lowbit_test
TEST(MatMulLowbitTest, SplitKCoopFp16) {
    for (const char *ks : {"3", "0"}) {
        lowbit_test::run_split<uint16_t>("coop", ks, false);
        lowbit_test::run_split<uint16_t>("coop64", ks, false);
    }
}
TEST(MatMulLowbitTest, SplitKCoopSwiglu) {
    for (const char *ks : {"3", "0"}) {
        lowbit_test::run_split<uint16_t>("coop", ks, true);
        lowbit_test::run_split<uint16_t>("coop64", ks, true);
    }
}
TEST(MatMulLowbitTest, SplitKTiledFp16) {
    for (const char *ks : {"3", "0"}) lowbit_test::run_split<uint16_t>("tile", ks, false);
    lowbit_test::run_split<uint16_t>("tile", "3", true);
}
TEST(MatMulLowbitTest, SplitKTiledFp32) {
    for (const char *ks : {"3", "0"}) lowbit_test::run_split<float>("tile", ks, false);
}
// A model converted before the split-K keys (_ks / _m32) carries only the
// unsuffixed ones, built with the original 24-byte push constants: the host
// must fall back to the direct dispatch even when it wants a split (sending
// mode 1 there made the shader write C into the scratch -> garbage).
// VKOP_LOWBIT_SPLIT_KEYS=0 hides those keys.
TEST(MatMulLowbitTest, SplitKeysMissingFallsBackToDirect) {
    for (const char *route : {"coop", "tile"}) {
        lowbit_test::EnvScope env;
        env.set("VKOP_LOWBIT_SPLIT_KEYS", "0");
        env.set("VKOP_LOWBIT_COOP_MIN_ROWS", "1");
        env.set("VKOP_LOWBIT_TILED_MIN_ROWS", "1");
        env.set("VKOP_LOWBIT_COOP_KSPLIT", "4");
        env.set("VKOP_LOWBIT_TILED_KSPLIT", "4");
        if (std::string(route) == "tile") env.set("VKOP_LOWBIT_COOP", "0");
        for (const auto &[m, k, n, group] :
             std::vector<std::tuple<int, int, int, int>>{
                 {20, 1056, 200, 32}, {48, 2080, 72, 160}}) {
            for (bool sw : {false, true}) {
                lowbit_test::MatMulLowbitTest<uint16_t> t(3, m, k, n, group, sw, true);
                EXPECT_TRUE(t.run_test(
                    {t.inputa, t.weight, t.scale_min}, {t.output},
                    [&t](std::unique_ptr<vkop::ops::Operator> &op) {
                        op->setAttribute(t.attr);
                    }))
                    << route << " m" << m << " route " << t.route;
                EXPECT_EQ(t.route.find("_ks"), std::string::npos) << t.route;
            }
        }
    }
}
