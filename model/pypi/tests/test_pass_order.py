"""The optimizer's pass order is a contract, not an accident of registration.

The registry used to order 55 passes by one integer `priority`, which carried
only 33 distinct values: 100 was claimed by five passes, 75 by five more, 90
and 72 and 63 and 62 by two each. On a collision the effective order was
whatever order `register_pass` happened to see, so the sequence a conversion
actually ran could not be read off the registration site -- the only record of
it was the prose above each pass ("must run before fuse_elemwise_chain (60)").

`PassTier` fixes the order BETWEEN passes that need different things to be
true about the graph, and priority only orders passes inside one tier. These
tests pin both halves:

  * every dependency the code asserts in prose is true of the real ordering,
    so a future re-tier fails here instead of silently losing a fold;
  * the ordering is a total, deterministic function of the registry (two
    builds on the same source produce the same list).
"""
import itertools

import pytest

from onnx2vkop.optimizer import FusionOptimizer, PassTier


@pytest.fixture(scope="module")
def order():
    reg = FusionOptimizer.create_default_optimizer()
    return {p.name: i for i, p in enumerate(reg.passes)}


@pytest.fixture(scope="module")
def passes():
    return FusionOptimizer.create_default_optimizer().passes


# (first, second, why). Each pair is asserted somewhere in optimizer.py, either
# in the comment above the registration or in the matcher's own docstring. They
# are the dependencies a re-tier must not break.
DEPENDENCIES = [
    # The elementwise chain fuser is the catch-all: every specific fold above it
    # has to have run, or the chain swallows the pattern first.
    ("fuse_rms_norm", "fuse_elemwise_chain",
     "the RMSNorm decomposition is 9 chainable ops"),
    ("fuse_decomposed_layernorm", "fuse_elemwise_chain",
     "the affine Mul/Add must still be separate nodes for the fold's walk"),
    ("fuse_residual_rmsnorm", "fuse_elemwise_chain",
     "the residual Add would otherwise be the chain's tail"),
    ("fuse_skip_layernorm", "fuse_elemwise_chain", ""),
    ("fuse_layernorm_scale", "fuse_elemwise_chain", "the LN*scale Mul"),
    ("fuse_swiglu_gate_up", "fuse_elemwise_chain", ""),
    ("fuse_swiglu_down_proj", "fuse_elemwise_chain", ""),
    ("fuse_col_bias", "fuse_elemwise_chain", ""),
    ("lower_gemm_to_matmul", "fuse_elemwise_chain",
     "the lowering emits Add(bias) for the chain to consume"),
    ("fold_single_patch_conv", "fuse_elemwise_chain",
     "the bias Add must be visible to the chain matcher"),
    ("fold_deepstack_scatter", "fuse_elemwise_chain",
     "the Add(Gather, emb) must still be a plain Add for the deepstack fold"),
    ("fold_deepstack_scatter", "fold_scatter_rows_add",
     "the deepstack fold must set reduction=add before the rows fold"),
    ("fold_scatter_rows_add", "fuse_elemwise_chain",
     "the rows fold consumes the pre/post Reshapes around the scatter"),
    ("fold_visual_grid_embed", "fold_sincos",
     "the grid fold leaves the phase Reshape feeding Concat/Cos/Sin"),
    ("fold_visual_grid_embed", "fuse_elemwise_chain",
     "the bilinear blend Add chain must stay unfused for the grid fold"),
    ("fold_sincos", "fuse_elemwise_chain",
     "the SinCos fold consumes Concat/Cos/Sin/Mul/Cast before the chain "
     "fuser swallows the branch"),
    # ... and one fold that runs AFTER it, because it reads the FusedElemwise
    # the chain fuser produced.
    ("fuse_elemwise_chain", "fuse_scale_bias_into_matmul",
     "folds the (MatMul * scalar + bias) FusedElemwise into the MatMul"),
    ("fuse_elemwise_chain", "fuse_gelu_into_matmul",
     "reads the GELU FusedElemwise the chain fuser produced"),
    ("fuse_elemwise_chain", "fuse_convtranspose_snake",
     "folds the Snake FusedElemwise the chain fuser produced into the "
     "ConvTranspose epilogue"),
    ("fuse_col_bias", "fuse_gelu_into_matmul",
     "the GELU fold lands on the col_bias MatMul form"),
    # Attention reads what the norm/rope tier produced.
    ("fuse_transpose_into_matmul", "fuse_into_attention",
     "K's transpose is folded to transB first"),
    # repeat_kv must read a K whose B is already the bare Reshape. On the K side
    # the repeat chain sits UNDER a Transpose([0,1,3,2]), so until that becomes
    # transB=1 the matcher sees a Transpose and declines. This pair is the one
    # that regressed silently: they were in different tiers with transB in
    # ATTENTION and repeat_kv in LAYOUT, so the tier order ran repeat_kv FIRST
    # and contradicted the comment above its own registration.
    ("fuse_transpose_into_matmul", "eliminate_repeat_kv_expand",
     "K's repeat chain is hidden under a Transpose until transB folds it"),
    ("fuse_rms_norm", "fuse_into_attention", "q/k norms are RMSNorm by then"),
    ("fuse_rotary_embedding", "fuse_rmsnorm_into_rotary",
     "the RE node must exist before a norm feeding it is folded into it"),
    ("fuse_transpose_into_rotary", "fuse_rmsnorm_into_rotary",
     "RE's X must already be the untransposed tensor when the norm is folded"),
    ("fuse_rmsnorm_into_rotary", "fuse_qkv_components",
     "the qkv component fold rewrites RE's input[0] after the norm is folded"),
    ("fuse_rmsnorm_into_rotary", "fuse_partial_rope_norm",
     "the direct norm->RE fold must see a direct pair before the partial "
     "slice form is tried"),
    ("fuse_rmsnorm_into_rotary", "fuse_parallel_qkv_components",
     "the parallel qkv component fold needs RE already carrying its norm"),
    ("fuse_qkv_components", "fuse_parallel_qkv_components",
     "the merged-projection fold runs after the vision component fold"),
    ("fuse_kv_cache_append", "fuse_parallel_qkv_components",
     "the cache rewire leaves the Attention form the fold rewrites"),
    ("fuse_conv_scalar_mul", "annotate_conv_weight_layout",
     "the scalar scale is folded into the weight before the layout is labeled"),
    ("fold_edge_pad", "annotate_conv_weight_layout",
     "the folded edge pads ride on the Conv the layout is labeled for"),
    ("fuse_into_attention", "fuse_kv_cache_append",
     "the cache rewire rewrites the Attention node the fold just made"),
    ("fuse_into_attention", "fuse_attention_seq_major", ""),
    ("fuse_attention_seq_major", "fuse_attention_flat_output",
     "the flat-output fold needs Y's seq_major bit set"),
    ("fuse_parallel_qkv_components", "fuse_attention_flat_output", ""),
    ("fuse_kv_cache_append", "fold_const_index_gather",
     "the KV round's Gather(cache, 0/1) must reach the cache fold first"),
    # Conv folds finish before their weight layout is annotated.
    ("fuse_conv_bn", "fold_single_patch_conv", "serial BN -> conv compose"),
    ("fuse_conv_activation", "fold_single_patch_conv", ""),
    ("fuse_conv_bn", "annotate_conv_weight_layout", "labels the survivors"),
    ("fold_single_patch_conv", "annotate_conv_weight_layout", ""),
    ("replace_globalaveragepool_conv_with_gemm",
     "annotate_conv_weight_layout", ""),
    # Same tier, same priority: only registration order keeps them apart.
    ("fuse_swiglu_down_proj", "fuse_col_scale",
     "a column scale adds a third MatMul input and the down fold declines it"),
    # dtypes are settled before the folds that read a payload's dtype.
    ("eliminate_redundant_cast", "fold_cast_into_rotary", ""),
    ("fuse_qdq_weight_into_matmul", "fuse_swiglu_gate_up",
     "the streamed QDQ pair is what the swiglu fold inspects"),
    ("fuse_qdq_weight_into_matmul", "fuse_col_bias",
     "col_bias only folds a weight that is already a quantized payload"),
    # The declared form is materialized by the prune.
    ("logits_last_row", "prune_and_materialize", ""),
]


@pytest.mark.parametrize("first,second,why", DEPENDENCIES)
def test_documented_dependency_holds(order, first, second, why):
    assert first in order, f"{first} is not registered"
    assert second in order, f"{second} is not registered"
    assert order[first] < order[second], (
        f"{first} must run before {second}: {why or 'see optimizer.py'}")


def test_every_pass_names_a_real_tier(passes):
    """A tier typo is a KeyError at registration; a tier that exists but is
    not in ORDER would sort nowhere. Both are caught here."""
    for p in passes:
        assert p.tier in PassTier._RANK, f"{p.name} has tier {p.tier!r}"


def test_tiers_are_ordered_in_the_declared_sequence(passes):
    """Passes run in tier order: no pass of a later tier precedes an earlier
    one. That is the whole point of the split -- the tier, not the integer,
    decides the cross-pass order."""
    ranks = [PassTier.rank(p.tier) for p in passes]
    assert ranks == sorted(ranks), (
        "passes are not in tier order: "
        f"{[(p.name, p.tier) for p in passes]}")


def test_priorities_only_reorder_within_a_tier(passes):
    """Within one tier, priority is non-increasing (register_pass sorts by
    -priority). Across tiers, priority is meaningless and is NOT expected to be
    monotonic -- that is the bug this replaced."""
    by_tier = {}
    for p in passes:
        by_tier.setdefault(p.tier, []).append(p.priority)
    for tier, prios in by_tier.items():
        assert prios == sorted(prios, reverse=True), (
            f"tier {tier!r} is not priority-ordered: {prios}")


def test_order_is_deterministic():
    """Two independent builds produce the same sequence. The old key was a
    single colliding integer, so ties fell back to append order; the order is
    now a total function of (tier, priority, registry position)."""
    a = [p.name for p in FusionOptimizer.create_default_optimizer().passes]
    b = [p.name for p in FusionOptimizer.create_default_optimizer().passes]
    assert a == b


def test_no_two_passes_share_a_name(passes):
    names = [p.name for p in passes]
    assert len(names) == len(set(names))


def test_same_tier_same_priority_is_not_ambiguous(passes):
    """The specific hazard: two passes in one tier with one priority used to
    have their order decided invisibly. `seq` now makes it explicit, and this
    test enumerates the pairs so a reader can check they are all harmless or
    covered by DEPENDENCIES."""
    collisions = []
    for a, b in itertools.combinations(passes, 2):
        if a.tier == b.tier and a.priority == b.priority:
            collisions.append((a.name, b.name))
    # The list is informational; the assertion is that each collision is either
    # ordered by seq (always true) or named in DEPENDENCIES (where it matters).
    named = {frozenset((f, s)) for f, s, _ in DEPENDENCIES}
    unpaired = [c for c in collisions if frozenset(c) not in named]
    for a, b in collisions:
        pa = next(p for p in passes if p.name == a)
        pb = next(p for p in passes if p.name == b)
        assert pa.seq != pb.seq, f"{a} and {b} share a registry slot"
        assert (pa.seq < pb.seq) == (
            [p.name for p in passes].index(a) < [p.name for p in passes].index(b))
    # No assertion on `unpaired`: those collisions are real but harmless today.
    # Printing them keeps the inventory visible when the set changes.
    if unpaired:
        print("same tier+priority, unordered by dependency:", unpaired)
