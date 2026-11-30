// Sampler::pick_topk claims to be exact: given the row's K largest logits
// (what the GPU TopK post-process hands back), it returns what pick() on the
// whole row would. Host-only -- no device, no graph.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "llm/exporter/driver/llm_common.hpp"

namespace sampler_test {

using vkop::core::ITensor;
using vkop::llm::SampleParams;
using vkop::llm::Sampler;

struct Row {
    std::vector<uint16_t> logits;  // fp16, whole vocabulary
    std::vector<uint16_t> vals;    // the K largest, as TopK returns them
    std::vector<int> ids;
};

Row make_row(std::mt19937 &rng, int vocab, int K) {
    std::normal_distribution<float> n(0.0f, 3.0f);
    Row r;
    r.logits.resize(static_cast<size_t>(vocab));
    for (auto &v : r.logits) v = ITensor::fp32_to_fp16(n(rng));
    std::vector<int> order(static_cast<size_t>(vocab));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + K, order.end(),
                      [&](int a, int b) {
                          return ITensor::fp16_to_fp32(r.logits[a]) >
                                 ITensor::fp16_to_fp32(r.logits[b]);
                      });
    for (int i = 0; i < K; ++i) {
        r.ids.push_back(order[i]);
        r.vals.push_back(r.logits[order[i]]);
    }
    return r;
}

// Same seed for both samplers: the exact paths consume the RNG identically.
void expect_same(const Row &r, int vocab, const std::vector<uint32_t> &hist,
                 const SampleParams &sp, int trial) {
    Sampler full(7 + trial), fast(7 + trial);
    const int want = full.pick(r.logits.data(), vocab, hist, sp);
    const int got = fast.pick_topk(
        r.vals.data(), r.ids.data(), static_cast<int>(r.ids.size()), vocab,
        hist, sp, [&] { return r.logits.data(); });
    EXPECT_EQ(got, want) << "trial " << trial << " T=" << sp.temperature
                         << " top_k=" << sp.top_k
                         << " pen=" << sp.repetition_penalty;
}

TEST(Sampler, TopKGreedyMatchesFullRow) {
    std::mt19937 rng(1);
    const int vocab = 2000, K = 64;
    for (int t = 0; t < 200; ++t) {
        const Row r = make_row(rng, vocab, K);
        SampleParams sp;
        expect_same(r, vocab, {}, sp, t);
    }
}

TEST(Sampler, TopKSamplingMatchesFullRow) {
    std::mt19937 rng(2);
    const int vocab = 2000, K = 64;
    for (int t = 0; t < 200; ++t) {
        const Row r = make_row(rng, vocab, K);
        SampleParams sp;
        sp.temperature = 0.7f;
        sp.top_k = 20;
        expect_same(r, vocab, {}, sp, t);
    }
}

// A repetition penalty below 1 RAISES a positive logit. A history token just
// outside the K candidates can then overtake every candidate, so the
// candidates alone do not settle the pick.
TEST(Sampler, PenaltyBelowOneLiftsTokenOutsideCandidates) {
    const int vocab = 256, K = 4;
    Row r;
    r.logits.assign(vocab, ITensor::fp32_to_fp16(-5.0f));
    const float top[K] = {4.0f, 3.9f, 3.8f, 3.7f};
    for (int i = 0; i < K; ++i) {
        r.logits[10 + i] = ITensor::fp32_to_fp16(top[i]);
        r.ids.push_back(10 + i);
        r.vals.push_back(r.logits[10 + i]);
    }
    r.logits[200] = ITensor::fp32_to_fp16(3.5f);  // 3.5 / 0.5 = 7 > 4
    SampleParams sp;
    sp.repetition_penalty = 0.5f;
    expect_same(r, vocab, {200u}, sp, 0);
    sp.temperature = 0.8f;
    sp.top_k = 2;
    expect_same(r, vocab, {200u}, sp, 1);
}

TEST(Sampler, PenaltyRandomRowsMatchFullRow) {
    std::mt19937 rng(3);
    const int vocab = 2000, K = 64;
    for (float pen : {0.7f, 1.3f}) {
        for (int t = 0; t < 100; ++t) {
            const Row r = make_row(rng, vocab, K);
            // History: some candidates, some tokens just outside them.
            std::vector<uint32_t> hist = {static_cast<uint32_t>(r.ids[0]),
                                          static_cast<uint32_t>(r.ids[5])};
            std::vector<int> order(static_cast<size_t>(vocab));
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return ITensor::fp16_to_fp32(r.logits[a]) >
                       ITensor::fp16_to_fp32(r.logits[b]);
            });
            for (int j = K; j < K + 4; ++j)
                hist.push_back(static_cast<uint32_t>(order[j]));
            SampleParams sp;
            sp.repetition_penalty = pen;
            expect_same(r, vocab, hist, sp, t);
            sp.temperature = 0.9f;
            sp.top_k = 10;
            expect_same(r, vocab, hist, sp, t);
        }
    }
}

}  // namespace sampler_test
