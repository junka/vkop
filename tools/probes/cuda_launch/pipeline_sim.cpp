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

int main() {
    for (int n : {1, 2, 3, 4, 5, 8, 64}) run_two_stage(n);
    for (int n : {1, 2, 3, 4, 5, 8, 64}) run_three_stage(n);
    return 0;
}
