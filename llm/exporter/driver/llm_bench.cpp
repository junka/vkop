// junka @ 2026
// llm_bench -- measurement modes over the shared engine (llm_engine.hpp),
// moved out of llm_chat so the interactive driver carries no bench knobs.
//
//   llm_bench <llm.vkopbin> <embed_tokens.bin> <tokenizer.bin> verify
//             [--qs 1,2,4,8] [--reps 20] [--hist] [--max-kv N] [--prompt TEXT]
//
// verify: prefill the prompt (rendered with the tokenizer's chat template),
// then time a speculative-verify Run of q rows on top of it for each q --
// all-rows top-1 read back, the graph-segment tuner warmed up per q. Needs a
// graph converted with --all-logits-rows. --hist also records the
// per-position linear-state history (what a real verify round on a hybrid
// model pays). Replaces llm_chat's VKOP_VERIFY_BENCH / VKOP_VERIFY_REPS /
// VKOP_VERIFY_HIST.

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "llm_engine.hpp"

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr,
                     "usage: %s <llm.vkopbin> <embed_tokens.bin> "
                     "<tokenizer.bin> verify [--qs 1,2,4,8] [--reps 20] "
                     "[--hist] [--max-kv N] [--prompt TEXT]\n",
                     argv[0]);
        return 1;
    }
    const std::string mode = argv[4];
    if (mode != "verify") {
        std::fprintf(stderr, "unknown mode %s (have: verify)\n", mode.c_str());
        return 1;
    }
    std::vector<int> qs = {1, 2, 4, 8};
    int reps = 20, max_kv = 2048;
    bool hist = false;
    std::string prompt = "Write a C function that computes the dot product of "
                         "two float arrays.";
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--qs" && i + 1 < argc) {
            qs.clear();
            for (const char *p = argv[++i]; *p;) {
                qs.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        } else if (a == "--reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else if (a == "--hist") {
            hist = true;
        } else if (a == "--max-kv" && i + 1 < argc) {
            max_kv = std::atoi(argv[++i]);
        } else if (a == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else {
            std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
            return 1;
        }
    }
    try {
        vkop::llm::EngineOptions eo;
        eo.model = argv[1];
        eo.embed = argv[2];
        eo.tokenizer = argv[3];
        eo.max_kv = max_kv;
        eo.sample_topk = 1;
        eo.tag = "bench";
        vkop::llm::Engine eng(eo);
        vkop::export_::Conversation conv(eng.tok());
        conv.addUserTurn(prompt, /*block_first=*/0, /*n_img=*/0);
        vkop::llm::Prompt p;
        p.ids = conv.has_template() ? conv.render().ids : eng.tok().encode(prompt);
        std::vector<uint32_t> out;
        vkop::llm::SampleParams sp;
        // One token: the prefill fills the KV, bench_verify times on top.
        eng.generate(p, 1, out, sp);
        std::printf("[bench] prompt %zu tokens, first token %u\n", p.ids.size(),
                    out.empty() ? 0u : out[0]);
        eng.bench_verify(qs, reps, hist);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[bench] %s\n", e.what());
        return 1;
    }
    return 0;
}
