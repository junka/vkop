"""Write the MoeExpertPagerTest fixture through the real converter.

    moe_pager/moe_pager.vkopbin    one layer, top_k 1, three experts
    moe_pager/ckpt/experts.bin     the "checkpoint": every expert, bf16

The graph is one gated expert MLP, y = ((x Wg^T) * (x Wu^T)) Wd^T, whose three
weights are the slot initializers `layers.0.mlp.wired_{gate,up,down}_0`. Like
an `--hf-checkpoint` export, they are bf16 (out, in) references into the
checkpoint, read through a Transpose, and the model carries the `vkop_moe`
declaration -- so the conversion exercises force_stream and check_slots
exactly as a real Qwen2-MoE does. The weights are far below the stream cap:
without force_stream they would be folded to [K, N] and check_slots would
refuse to write the tables.

The checkpoint stores each expert's projections in name order (down, gate,
up) with gaps between tensors, as safetensors shards do, so expert e is not at
`first + e * size`. The router output is declared as `h` -- the fixture has
no router; the runtime only needs the name to exist.

usage: make_moe_pager_fixture.py OUT_DIR MASTER_ARCHIVE
"""
import json
import os
import subprocess
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

H, I, E = 8, 4, 3
SHAPES = {"gate_proj": (I, H), "up_proj": (I, H), "down_proj": (H, I)}


def bf16_bits(a):
    """fp32 -> bf16 bits, round to nearest even."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)


def expert_values(e, proj):
    """Deterministic, sign-mixed, distinct per expert; bf16-exact."""
    n, k = SHAPES[proj]
    i = np.arange(n * k, dtype=np.float32).reshape(n, k)
    p = ("gate_proj", "up_proj", "down_proj").index(proj)
    v = ((i * 7 + e * 13 + p * 5) % 17 - 8) / 16.0
    return v.astype(np.float32)


def main(out_dir, master):
    out_dir = os.path.abspath(out_dir)
    ckpt = os.path.join(out_dir, "ckpt")
    os.makedirs(ckpt, exist_ok=True)
    catalog = []
    with open(os.path.join(ckpt, "experts.bin"), "wb") as f:
        f.write(b"\xa5" * 24)                  # a header, as safetensors has
        for e in range(E):
            for proj in ("down_proj", "gate_proj", "up_proj"):
                b = bf16_bits(expert_values(e, proj)).tobytes()
                catalog.append([0, proj, e, "ckpt/experts.bin", f.tell(),
                                len(b), "bfloat16", list(SHAPES[proj])])
                f.write(b)
                f.write(b"\x5a" * 8)           # a gap between tensors
    where = {(r[1], r[2]): r for r in catalog}

    inits, nodes = [], []
    for kind, proj in (("gate", "gate_proj"), ("up", "up_proj"),
                       ("down", "down_proj")):
        r = where[(proj, 0)]
        t = TensorProto()
        t.name = f"layers.0.mlp.wired_{kind}_0"
        t.data_type = TensorProto.BFLOAT16
        t.dims.extend(SHAPES[proj])
        t.data_location = TensorProto.EXTERNAL
        for k, v in (("location", r[3]), ("offset", str(r[4])),
                     ("length", str(r[5]))):
            kv = t.external_data.add()
            kv.key, kv.value = k, v
        inits.append(t)
        nodes.append(helper.make_node("Transpose", [t.name], [kind + "_t"],
                                      perm=[1, 0]))
    nodes += [
        helper.make_node("MatMul", ["x", "gate_t"], ["g"]),
        helper.make_node("MatMul", ["x", "up_t"], ["u"]),
        helper.make_node("Mul", ["g", "u"], ["h"]),
        helper.make_node("MatMul", ["h", "down_t"], ["y"]),
    ]
    g = helper.make_graph(
        nodes, "moe_pager",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, H])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, H]),
         helper.make_tensor_value_info("h", TensorProto.FLOAT16, [1, I])],
        inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    slots = [[f"layers.0.mlp.wired_{k}_0", 0, 0, p, 0]
             for k, p in (("gate", "gate_proj"), ("up", "up_proj"),
                          ("down", "down_proj"))]
    m.metadata_props.add(key="vkop_moe", value=json.dumps({
        "version": 1, "top_k": 1, "num_experts": E, "layers": 1,
        "router": ["h"], "slots": slots, "experts": catalog}))
    onnx_path = os.path.join(out_dir, "moe_pager.onnx")
    onnx.save(m, onnx_path)

    out = os.path.join(out_dir, "moe_pager.vkopbin")
    cmd = [sys.executable, "-m", "onnx2vkop.cli", "-i", onnx_path, "-o", out,
           "-q", "fp16", "--master-archive", master]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or "[moe] 3 slot(s) checked" not in p.stdout:
        sys.stderr.write(p.stdout[-4000:] + p.stderr[-4000:])
        raise SystemExit("make_moe_pager_fixture: conversion failed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
