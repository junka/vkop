"""MoE expert paging: the converter's half of the slot contract.

An exporter (hf_builders/qwen2_moe.declare_paging) wires top_k expert
"slots" per layer -- ordinary weights read by the expert MatMuls -- and
declares, on model-level metadata `vkop_moe`:

    slots    [[initializer, layer, slot, proj, expert_id_at_load], ...]
    experts  [[layer, proj, expert_id, location, offset, size, dtype, dims]]
    router   [layer l's TopK indices output, ...]

The runtime (core/MoeExpertPager.hpp) swaps experts by copying a catalog
row's bytes into a slot's buffer. That copy is only correct if the slot's
buffer holds exactly the catalog's layout -- the checkpoint's (out, in) --
in a 16-bit float, read by a MatMul through transB. Nothing in the
optimizer knows about slots, so instead of teaching every pass, this module
checks the FINAL graph: each slot must still be a streamed pass-through of
its declared expert, under its own name, read only as a transB=1 B operand.
Anything else (constant-folded into [K, N], fused into a SwiGLU interleave,
quantized, renamed) fails the conversion rather than shipping a slot the
runtime would fill with the wrong layout.
"""
import json
import os
from typing import Dict, List, Optional

from onnx import TensorProto

META_KEY = "vkop_moe"
PROJS = ("gate_proj", "up_proj", "down_proj")
_HALF = {"bfloat16": TensorProto.BFLOAT16, "float16": TensorProto.FLOAT16}


class MoePagingError(RuntimeError):
    pass


def read_declaration(model) -> Optional[dict]:
    """The `vkop_moe` declaration on `model`, structurally checked, or None."""
    raw = None
    for p in getattr(model, "metadata_props", []):
        if p.key == META_KEY:
            raw = p.value
    if raw is None:
        return None
    try:
        decl = json.loads(raw)
    except ValueError as e:
        raise MoePagingError(f"{META_KEY}: not JSON ({e})")
    if decl.get("version") != 1:
        raise MoePagingError(f"{META_KEY}: version {decl.get('version')!r}, "
                             f"this converter writes 1")
    L, E, K = int(decl["layers"]), int(decl["num_experts"]), int(decl["top_k"])
    if not (L > 0 and E > 0 and 0 < K <= E):
        raise MoePagingError(f"{META_KEY}: layers={L} experts={E} top_k={K}")
    if len(decl["router"]) != L:
        raise MoePagingError(f"{META_KEY}: {len(decl['router'])} router "
                             f"output(s) for {L} layer(s)")
    seen = set()
    for name, l, s, proj, eid in decl["slots"]:
        key = (int(l), int(s), proj)
        if key in seen or proj not in PROJS or not 0 <= int(s) < K \
                or not 0 <= int(l) < L or not 0 <= int(eid) < E:
            raise MoePagingError(f"{META_KEY}: bad slot row {name}")
        seen.add(key)
    if len(seen) != L * K * len(PROJS):
        raise MoePagingError(f"{META_KEY}: {len(seen)} slot(s), want "
                             f"{L * K * len(PROJS)} (layers x top_k x 3)")
    cat = {}
    for l, proj, e, loc, off, size, dt, dims in decl["experts"]:
        if dt not in _HALF:
            raise MoePagingError(f"{META_KEY}: expert {l}.{proj}.{e} dtype "
                                 f"{dt}; only 16-bit floats page")
        if len(dims) != 2 or int(size) != int(dims[0]) * int(dims[1]) * 2:
            raise MoePagingError(f"{META_KEY}: expert {l}.{proj}.{e} size "
                                 f"{size} != dims {dims} x 2")
        cat[(int(l), proj, int(e))] = (loc, int(off), int(size), dt,
                                       [int(d) for d in dims])
    for l in range(L):
        for proj in PROJS:
            rows = [cat.get((l, proj, e)) for e in range(E)]
            if any(r is None for r in rows):
                raise MoePagingError(f"{META_KEY}: layer {l} {proj} catalog "
                                     f"does not cover experts 0..{E - 1}")
            if len({tuple(r[4]) for r in rows}) != 1:
                raise MoePagingError(f"{META_KEY}: layer {l} {proj} experts "
                                     f"differ in shape")
    decl["_catalog"] = cat
    return decl


def _attr_int(v) -> int:
    """A DAG attribute as an int: the DAG keeps ints as [v] or v."""
    if isinstance(v, (list, tuple)):
        v = v[0] if v else 0
    return int(v or 0)


def _abs(loc: str, base: str) -> str:
    return os.path.realpath(loc if os.path.isabs(loc)
                            else os.path.join(base, loc))


def check_slots(dag_model) -> List[dict]:
    """Check every declared slot against the final graph; return slot rows.

    Raises MoePagingError naming the first slot whose final form is not a
    pass-through of its declared expert (see the module docstring)."""
    decl = dag_model.moe_decl
    base = dag_model.moe_decl_dir
    cat = decl["_catalog"]
    deferred = getattr(dag_model, "deferred_weights", None) or {}
    readers: Dict[str, list] = {}
    for node in dag_model.nodes.values():
        for i, inp in enumerate(node.inputs):
            readers.setdefault(inp.get("name"), []).append((node, i))
    rows = []
    for name, l, s, proj, eid in decl["slots"]:
        l, s, eid = int(l), int(s), int(eid)
        loc, off, size, dt, dims = cat[(l, proj, eid)]
        where = f"MoE slot {name} (layer {l} slot {s} {proj})"
        init = dag_model.initializers.get(name)
        if init is None:
            raise MoePagingError(
                f"{where}: gone from the final graph -- a pass folded or "
                f"renamed it, so the runtime would have nothing to page into")
        if [int(d) for d in init.dims] != dims:
            raise MoePagingError(f"{where}: final dims {list(init.dims)}, the "
                                 f"catalog stores {dims} (out, in)")
        entry = deferred.get(name)
        if entry is None:
            raise MoePagingError(
                f"{where}: not streamed (read into memory), so its payload "
                f"is not provably the checkpoint bytes; streaming refused by "
                f"another gate (--exclude-*, unify, rgba?)")
        for k in ("quant", "lane_major", "transpose_payload", "interleave",
                  "src_dims"):
            # Present at all means re-laid (weight_stream tests `is not None`
            # too): an empty interleave spec is still an interleave row.
            if entry.get(k) is not None and entry.get(k) is not False:
                raise MoePagingError(
                    f"{where}: payload is re-encoded ({k}); paging copies "
                    f"(out, in) 16-bit floats only")
        if entry.get("data_type") not in (TensorProto.FLOAT16,
                                          TensorProto.BFLOAT16):
            raise MoePagingError(f"{where}: payload dtype "
                                 f"{entry.get('data_type')}")
        if (_abs(entry["location"], entry.get("base_dir") or base)
                != _abs(loc, base) or int(entry["offset"]) != off
                or int(entry["length"]) != size):
            raise MoePagingError(
                f"{where}: streams from {entry['location']}@{entry['offset']}"
                f", the catalog says expert {eid} is {loc}@{off}")
        uses = readers.get(name, [])
        if not uses:
            raise MoePagingError(f"{where}: nothing reads it")
        for node, i in uses:
            extra = set(node.attributes) - {"transB"}
            if (node.op_type != "MatMul" or i != 1
                    or _attr_int(node.attributes.get("transB")) != 1
                    or extra):
                raise MoePagingError(
                    f"{where}: read by {node.op_type} {node.name} (input {i}, "
                    f"attributes {sorted(node.attributes)}); a slot must be "
                    f"the B of a plain transB=1 MatMul")
        rows.append({"name": name, "layer": l, "slot": s, "proj": proj,
                     "expert_id": eid})
    outs = {o["name"] for o in dag_model.outputs}
    for r in decl["router"]:
        if r not in outs:
            raise MoePagingError(f"MoE router output {r} is not a graph "
                                 f"output of the final model")
    return rows


def write_tables(builder, dag_model, vkopbin_path: str) -> dict:
    """Build the Model.moe_* vectors; returns {field: offset or value}."""
    try:
        from .generated.vkop.model import Model, MoeExpert, MoeSlot
    except ImportError:  # flat-module layout
        from generated.vkop.model import Model, MoeExpert, MoeSlot
    decl = dag_model.moe_decl
    rows = check_slots(dag_model)
    out_dir = os.path.dirname(os.path.abspath(vkopbin_path))
    base = dag_model.moe_decl_dir

    def strings(vals):
        return [builder.CreateString(v) for v in vals]

    def vec(start, offs):
        start(builder, len(offs))
        for o in reversed(offs):
            builder.PrependUOffsetTRelative(o)
        return builder.EndVector()

    expert_offs = []
    for (l, proj, e), (loc, off, size, dt, dims) in sorted(
            decl["_catalog"].items(),
            key=lambda kv: (kv[0][0], PROJS.index(kv[0][1]), kv[0][2])):
        src = os.path.relpath(_abs(loc, base), out_dir)
        proj_o, src_o, dt_o = strings([proj, src, dt])
        MoeExpert.StartDimsVector(builder, len(dims))
        for d in reversed(dims):
            builder.PrependUint32(int(d))
        dims_o = builder.EndVector()
        MoeExpert.Start(builder)
        MoeExpert.AddLayer(builder, l)
        MoeExpert.AddProj(builder, proj_o)
        MoeExpert.AddExpertId(builder, e)
        MoeExpert.AddSource(builder, src_o)
        MoeExpert.AddOffset(builder, off)
        MoeExpert.AddSize(builder, size)
        MoeExpert.AddDtype(builder, dt_o)
        MoeExpert.AddDims(builder, dims_o)
        expert_offs.append(MoeExpert.End(builder))
    slot_offs = []
    for r in rows:
        name_o, proj_o = strings([r["name"], r["proj"]])
        MoeSlot.Start(builder)
        MoeSlot.AddName(builder, name_o)
        MoeSlot.AddLayer(builder, r["layer"])
        MoeSlot.AddSlot(builder, r["slot"])
        MoeSlot.AddProj(builder, proj_o)
        MoeSlot.AddExpertId(builder, r["expert_id"])
        slot_offs.append(MoeSlot.End(builder))
    print(f"[moe] {len(rows)} slot(s) checked (streamed (out, in) "
          f"pass-through, transB MatMul); {len(expert_offs)} catalog row(s)")
    return {
        "top_k": int(decl["top_k"]),
        "num_experts": int(decl["num_experts"]),
        "router": vec(Model.StartMoeRouterOutputsVector,
                      strings(decl["router"])),
        "experts": vec(Model.StartMoeExpertsVector, expert_offs),
        "slots": vec(Model.StartMoeSlotsVector, slot_offs),
    }


def add_to_model(builder, tables: dict) -> None:
    try:
        from .generated.vkop.model import Model
    except ImportError:  # flat-module layout
        from generated.vkop.model import Model
    Model.AddMoeTopK(builder, tables["top_k"])
    Model.AddMoeNumExperts(builder, tables["num_experts"])
    Model.AddMoeRouterOutputs(builder, tables["router"])
    Model.AddMoeExperts(builder, tables["experts"])
    Model.AddMoeSlots(builder, tables["slots"])
