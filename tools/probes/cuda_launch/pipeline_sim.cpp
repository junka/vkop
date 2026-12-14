// Host simulator for the tcgen05 cp.async + UMMA pipeline. Models cp.async
// groups (FIFO completion), stage slots, and MMA-completion barriers, and
// asserts two invariants for every chunk c:
//   (D) chunk c's SMEM data has landed before MMA(c) is issued;
//   (S) the slot MMA(c) writes is not refilled by a cp.async until MMA(c) done.
// A violation of (D) makes the MMA read garbage; of (S) makes it read a buffer
// being overwritten. Either wedged the board in practice. Running the logic
// here first means we only touch the GPU once the model is clean.
//
// Build: g++ -O2 -std=c++17 pipeline_sim.cpp -o pipeline_sim
#include <cassert>
#include <cstdio>
#include <deque>
#include <vector>
#include <cstdlib>

struct Sim {
    int S;                 // stage count
    int slots_loaded[8]{};   // per slot: which chunk occupies it
    bool slot_ready[8]{};    // data in slot is complete
    bool slot_mma_busy[8]{}; // MMA reading slot still in flight
    std::deque<int> groups;  // FIFO of chunks whose cp.async group is pending

    explicit Sim(int s) : S(s) { assert(s <= 8); }

    // cp.async for chunk c into slot c%S: requires slot free (invariant S).
    void stage(int c) {
        int sl = c % S;
        if (slot_mma_busy[sl]) {
            printf("  VIOLATION (S): stage chunk %d into slot %d but its MMA busy\n", c, sl);
            exit(1);
        }
        // only one chunk per slot until its group completes+consumed
        slots_loaded[sl] = c;
        slot_ready[sl] = false;
        groups.push_back(c); // group completes FIFO; landed when popped by wait_group
    }
    // cp.async.wait_group N: wait until <= N groups still pending; the rest land.
    void wait_group(int N) {
        while ((int)groups.size() > N) {
            int c = groups.front(); groups.pop_front();
            slot_ready[c % S] = true;
        }
    }
    // MMA(c): requires data ready (invariant D); slot becomes busy until done.
    void mma(int c) {
        int sl = c % S;
        if (!slot_ready[sl] || slots_loaded[sl] != c) {
            printf("  VIOLATION (D): MMA chunk %d slot %d not ready (has %d ready=%d)\n",
                   c, sl, slots_loaded[sl], slot_ready[sl]);
            exit(1);
        }
        slot_ready[sl] = false;
        slot_mma_busy[sl] = true;
    }
    void mma_done(int c) {
        int sl = c % S;
        slot_mma_busy[sl] = false;
    }
};

// Working 2-stage logic (mirrors gemm_tcgen05_256.cu), single barrier but we
// model MMA completion as in-order. Verified baseline.
void run_two_stage(int nchunks) {
    printf("2-stage, nchunks=%d\n", nchunks);
    Sim sim(2);
    sim.stage(0);
    for (int c = 0; c < nchunks; ++c) {
        if (c >= 1) sim.mma_done(c - 1);            // wait MMA(c-1) before reuse
        if (c + 1 < nchunks) { sim.stage(c + 1); sim.wait_group(1); }
        else                   { sim.wait_group(0); }
        sim.mma(c);
    }
    sim.mma_done(nchunks - 1);
    printf("  OK\n");
}

// Candidate 3-stage, revised: minimal change from the working 2-stage --
// prefetch distance 2, S=3, single logical MMA-completion stream (in-order),
// wait MMA(c-1) every iteration before reusing slot (c-1)%3. This mirrors the
// 2-stage kernel's discipline (which is proven) with one more stage.
void run_three_stage(int nchunks) {
    printf("3-stage, nchunks=%d\n", nchunks);
    Sim sim(3);
    // prologue: prefetch chunks 0 and 1 into slots 0,1
    int pro = nchunks < 2 ? nchunks : 2;
    for (int c = 0; c < pro; ++c) sim.stage(c);
    int inflight = pro;
    for (int c = 0; c < nchunks; ++c) {
        // wait chunk c's data; keep up to (inflight-1) younger groups flying
        sim.wait_group(inflight > 0 ? inflight - 1 : 0);
        if (inflight > 0) inflight--;
        // chunk c-1's MMA frees slot (c-1)%3 before we refill it below
        if (c >= 1) sim.mma_done(c - 1);
        // prefetch chunk c+2 into slot (c+2)%3 -- same slot as (c-1)%3
        if (c + 2 < nchunks) {
            sim.stage(c + 2);
            inflight++;
        }
        sim.mma(c);
    }
    // drain: remaining MMAs complete in order
    for (int c = (nchunks > 3 ? nchunks - 3 : 0) + 1; c < nchunks; ++c) sim.mma_done(c);
    printf("  OK\n");
}

// Target: keep MULTIPLE MMAs in flight. The 2-stage kernel waits MMA(c-1) every
// iteration, so only one MMA is ever outstanding and the engine drains -- that
// is the measured 2.1 TF/s/CTA vs the 12.4 instruction ceiling. With S slots and
// PER-SLOT mbarriers, chunk c's MMA is only waited when its slot is about to be
// refilled (at chunk c+S), so up to S-1 MMAs are queued. The key correctness
// point that wedged the board before: a single barrier cannot express "S-1
// outstanding" (two commits advance parity by 2, same bit). Per-slot barriers
// give one arrival each, waited in issue order -> parity is unambiguous.
//
// Model: slot_mma_busy[s] is set when MMA(c) is issued into slot s and cleared
// when that specific MMA is waited. MMA completion is in-order (hardware issues
// UMMA in order into the same accumulator), so waiting MMA(j) implies MMA(i<j)
// done; we model that explicitly and assert we never refill a slot whose MMA is
// still busy.
void run_per_slot_multi(int nchunks) {
    printf("per-slot multi-inflight (S=3), nchunks=%d\n", nchunks);
    Sim sim(3);
    int pro = nchunks < 2 ? nchunks : 2;      // prefetch 0,1
    for (int c = 0; c < pro; ++c) sim.stage(c);
    int inflight = pro;
    int issued = 0, retired = 0;              // MMA issue/completion counters (in order)
    for (int c = 0; c < nchunks; ++c) {
        // Land chunk c's data (keep up to inflight-1 younger groups flying).
        sim.wait_group(inflight > 0 ? inflight - 1 : 0);
        if (inflight > 0) inflight--;
        sim.mma(c); issued++;                 // issue MMA(c) into slot c%3
        // Refill slot (c+2)%3 with chunk c+2: requires slot free, i.e. MMA of the
        // chunk that last used that slot (c-1) is done. Wait it before staging.
        if (c + 2 < nchunks) {
            int prev = (c - 1 + 3) % 3;       // chunk c-1 used slot (c-1)%3 == (c+2)%3
            if (c >= 1) {                     // wait MMA(c-1): retires in order
                while (retired < c) { sim.mma_done(retired); retired++; }
            }
            sim.stage(c + 2);
            inflight++;
        }
    }
    // Drain: everything still in flight completes in order.
    while (retired < issued) { sim.mma_done(retired); retired++; }
    printf("  OK (max outstanding MMAs ~%d)\n", 3 - 1);
}

int main() {
    for (int n : {1, 2, 3, 4, 5, 8, 64}) run_two_stage(n);
    for (int n : {1, 2, 3, 4, 5, 8, 64}) run_three_stage(n);
    for (int n : {1, 2, 3, 4, 5, 8, 64}) run_per_slot_multi(n);
    return 0;
}
