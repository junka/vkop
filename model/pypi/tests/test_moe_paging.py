#!/usr/bin/env python3
"""MoE expert paging: the `vkop_moe` declaration and the Model.moe_* tables.

The runtime (core/MoeExpertPager.hpp) swaps an expert into a slot by copying
the catalog row's bytes into the slot's buffer, with no re-layout. That is
only right while each slot is still a streamed (out, in) pass-through of its
declared expert, read as the B of a transB=1 MatMul, so `check_slots` refuses
anything else. These tests pin each refusal on a hand-built DAG. (No builder
emits slots any more -- qwen2_moe routes on the GPU -- so the end-to-end path
is MoeExpertPagerTest's converted fixture.)
"""
import json
from types import SimpleNamespace

import pytest
from onnx import TensorProto, helper

from onnx2vkop import moe_paging


L, E, K = 1, 3, 2
SHAPES = {"gate_proj": [4, 8], "up_proj": [4, 8], "down_proj": [8, 4]}


def _decl():
    slots, experts = [], []
    for s in range(K):
        for proj in moe_paging.PROJS:
            slots.append([f"w.{proj}.{s}", 0, s, proj, s])
    off = 100
    for proj in moe_paging.PROJS:
        for e in range(E):
            d = SHAPES[proj]
            experts.append([0, proj, e, "ckpt/a.safetensors", off,
                            d[0] * d[1] * 2, "bfloat16", d])
            off += d[0] * d[1] * 2 + 16
    return {"version": 1, "top_k": K, "num_experts": E, "layers": L,
            "router": ["router0"], "slots": slots, "experts": experts}


def _model(decl):
    m = helper.make_model(helper.make_graph([], "g", [], []))
    m.metadata_props.add(key=moe_paging.META_KEY, value=json.dumps(decl))
    return m


def _dag(tmp_path, decl=None):
    """A final graph in which every slot is exactly what the runtime needs."""
    decl = moe_paging.read_declaration(_model(decl or _decl()))
    inits, deferred, nodes = {}, {}, {}
    for name, l, s, proj, eid in decl["slots"]:
        loc, off, size, dt, dims = decl["_catalog"][(l, proj, eid)]
        inits[name] = SimpleNamespace(dims=list(dims))
        deferred[name] = {"name": name, "location": loc, "offset": off,
                          "length": size, "data_type": TensorProto.FLOAT16,
                          "src_dtype": TensorProto.BFLOAT16,
                          "base_dir": str(tmp_path)}
        nodes["mm_" + name] = SimpleNamespace(
            op_type="MatMul", name="mm_" + name, attributes={"transB": [1]},
            inputs=[{"name": "x"}, {"name": name}])
    return SimpleNamespace(moe_decl=decl, moe_decl_dir=str(tmp_path),
                           initializers=inits, deferred_weights=deferred,
                           nodes=nodes, outputs=[{"name": "router0"}])


def test_declaration_round_trip(tmp_path):
    rows = moe_paging.check_slots(_dag(tmp_path))
    assert len(rows) == K * 3
    assert {(r["slot"], r["proj"], r["expert_id"]) for r in rows} == {
        (s, p, s) for s in range(K) for p in moe_paging.PROJS}


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d["slots"].pop(), "slot"),
    (lambda d: d["experts"].pop(), "does not cover"),
    (lambda d: d["experts"][0].__setitem__(6, "float32"), "16-bit"),
    (lambda d: d["experts"][0].__setitem__(5, 7), "size"),
    (lambda d: d.__setitem__("router", []), "router"),
    (lambda d: d.__setitem__("version", 2), "version"),
])
def test_bad_declaration_refused(mutate, match):
    d = _decl()
    mutate(d)
    with pytest.raises(moe_paging.MoePagingError, match=match):
        moe_paging.read_declaration(_model(d))


def _first(dag):
    return dag.moe_decl["slots"][0][0]


@pytest.mark.parametrize("break_it,match", [
    # Constant-folded / renamed away: nothing left to page into.
    (lambda g, n: g.initializers.pop(n), "gone from the final graph"),
    # Folded to [K, N]: a copy of (out, in) bytes would be transposed.
    (lambda g, n: setattr(g.initializers[n], "dims",
                          g.initializers[n].dims[::-1]), "final dims"),
    # Read into memory: the payload is no longer provably the checkpoint's.
    (lambda g, n: g.deferred_weights.pop(n), "not streamed"),
    # Fused into the SwiGLU interleave / quantized: re-encoded payload.
    (lambda g, n: g.deferred_weights[n].__setitem__("interleave", {}),
     "re-encoded"),
    (lambda g, n: g.deferred_weights[n].__setitem__("quant", "int8"),
     "re-encoded"),
    # Streams another expert than the one declared resident.
    (lambda g, n: g.deferred_weights[n].__setitem__("offset", 1),
     "the catalog says"),
    # Read as [K, N] (transB dropped) or by a fused MatMul.
    (lambda g, n: g.nodes["mm_" + n].attributes.pop("transB"),
     "plain transB=1 MatMul"),
    (lambda g, n: g.nodes["mm_" + n].attributes.__setitem__("swiglu", [1]),
     "plain transB=1 MatMul"),
    (lambda g, n: g.nodes.pop("mm_" + n), "nothing reads it"),
    (lambda g, n: g.outputs.clear(), "router output"),
])
def test_slot_changed_by_a_pass_is_refused(tmp_path, break_it, match):
    g = _dag(tmp_path)
    break_it(g, _first(g))
    with pytest.raises(moe_paging.MoePagingError, match=match):
        moe_paging.check_slots(g)
