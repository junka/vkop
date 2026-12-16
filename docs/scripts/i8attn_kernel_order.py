#!/usr/bin/env python3
"""Does the kernel's exact instruction order match the reference derivation?

/tmp/i8attn_sim2.py established WHICH P scheme to use (per-tile absmax, flat
1.5-1.9%). This one mirrors attention_flash_i8_coop.comp line by line -- the
log2 domain, the lazy reference, the rescale placement, the quantize into
int8, the per-tile flush in absolute units -- and compares three variants:

  kernel    the shipped order: rescale osum by alpha BEFORE the tile's P.V,
            quantize this tile against its own max, flush at the SAME tile's
            psc.
  buggy     the first draft's order: no rescale before the tile, and the flush
            multiplied by alpha AFTER adding -- i.e. the newly computed (and
            largest) tile gets scaled down by a factor meant for the stale one.
  fixed_psc a fixed int8 P grid of 1/127, for the regression the test guards.

Only the kernel variant should land near the measured 1.5-1.9%.
"""
import numpy as np

LOG2E = 1.4426950408889634
RESCALE_LOG2 = 8.0  # ATTN_RESCALE_LOG2


def attn_ref(q, k, v, scale, causal):
    S, kv = q.shape[0], k.shape[0]
    s = (q @ k.T) * scale
    if causal:
        past = kv - S
        m = np.arange(kv)[None, :] <= past + np.arange(S)[:, None]
        s = np.where(m, s, -np.inf)
    mx = s.max(-1, keepdims=True)
    p = np.exp(s - mx)
    return (p / p.sum(-1, keepdims=True)) @ v


def quant(x, s):
    return np.clip(np.rint(x / s), -127, 127)


def kernel(q, k, v, scale, causal, mode="kernel"):
    """Mirrors the .comp. `mode` switches only the two orderings under test."""
    S, kv, D = q.shape[0], k.shape[0], v.shape[1]
    past = kv - S
    rows = np.arange(S)[:, None]
    BIG = -3.402823466e38

    m_ref = np.full((S, 1), BIG)
    l = np.zeros((S, 1))
    O = np.zeros((S, D))   # osum, fp32 registers holding ABSOLUTE units

    for t0 in range(0, kv, 32):
        sl = slice(t0, min(t0 + 32, kv))
        # S = Q K^T, exactly as the int32 MMA computes it
        s_acc = quant(q, qs_) @ quant(k[sl], ks_).T
        # The HOST folds q_scale * k_scale into pc.scale (ops/Attention.hpp:
        # pc.scale = scale * q_scale * k_scale), and the kernel multiplies the
        # int32 result by it. Modeling the integer product without those two
        # factors inflates the score by their reciprocal (~2500x here).
        s_qk = scale * qs_ * ks_
        x = s_acc * s_qk * LOG2E   # kernel: (x * s_qk) * ATTN_LOG2E
        if causal:
            j = np.arange(sl.start, sl.stop)[None, :]
            x = np.where(j <= past + rows, x, -np.inf)

        tmax = x.max(1, keepdims=True)
        # The kernel clamps the tile max BEFORE the reference update, so m_ref
        # never becomes -inf (a fully masked row would then get alpha = 0 on
        # every later tile and zero itself).
        tmax_ok = np.where(tmax > -3.0e38, tmax, 0.0)

        need = tmax_ok > m_ref + RESCALE_LOG2
        # First non-empty tile initializes the reference (the -FLT_MAX sentinel
        # is exceeded by any finite tile max).
        first = m_ref <= -3.0e38
        need = np.where(first, True, need)
        alpha = np.where(need, np.exp2(np.where(first, 0.0, m_ref) - tmax_ok), 1.0)

        if mode == "kernel":
            # Rescale what came BEFORE, then add this tile below.
            l = l * alpha
            O = O * alpha
        m_ref = np.where(need, tmax_ok, m_ref)

        pmax = np.exp2(tmax_ok - m_ref)
        psc = np.where(pmax > 0.0, pmax / 127.0, 1.0)
        if mode == "fixed_psc":
            psc = np.full_like(psc, 1.0 / 127.0)

        p = np.exp2(x - m_ref)
        p = np.where(np.isfinite(p), p, 0.0)
        pq = np.clip(np.rint(p / psc), 0, 127)      # int8 P (non-negative)
        l = l + pq.sum(1, keepdims=True) * psc
        tile = pq @ quant(v[sl], vs_)               # int32 MMA result
        # v_scale is folded into the epilogue only (pc.cache_scale), so it
        # cancels in O / l -- see the final divide.

        if mode == "kernel":
            # Flush in THIS tile's absolute units; alpha already applied above.
            O = O + tile * psc
        else:
            # The buggy draft: scale the freshly added tile by alpha.
            O = O + tile * psc * alpha

    # The kernel's epilogue: inv = s_v / (l + 1e-30), y = osum * inv. The
    # v_scale lands here, NOT in the int32 product -- so it must be applied or
    # every value is off by 1/v_scale.
    return O * (vs_ / (l + 1e-30))


def run(mode, S, kv, D, causal, seed=0, H=4):
    global qs_, ks_, vs_
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(H):
        q = rng.standard_normal((S, D))
        k = rng.standard_normal((kv, D))
        v = rng.standard_normal((kv, D))
        scale = 1.0 / np.sqrt(D)
        ref = attn_ref(q, k, v, scale, causal)
        qs_, ks_, vs_ = (np.abs(a).max() / 127.0 for a in (q, k, v))
        got = kernel(q, k, v, scale, causal, mode)
        d = np.abs(got - ref)
        worst = max(worst, d.max() / np.abs(ref).max())
    return worst


if __name__ == "__main__":
    cases = [(128, 128, 128, False), (128, 256, 128, False),
             (128, 512, 128, True), (128, 1024, 128, True),
             (512, 512, 128, True), (64, 512, 64, True)]
    print(f"{'case':<26}{'kernel':>10}{'buggy':>10}{'fixed_psc':>11}")
    for S, kv, D, c in cases:
        tag = f"S{S} kv{kv} D{D} c={int(c)}"
        row = [run(m, S, kv, D, c) for m in ("kernel", "buggy", "fixed_psc")]
        print(f"{tag:<26}" + "".join(f"{x:>10.4f}" for x in row))
