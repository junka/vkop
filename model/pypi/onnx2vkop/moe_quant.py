"""int8 MoE expert pools (`--expert-quant int8`).

A routed MoE's expert pools are most of the model (Qwen1.5-MoE-A2.7B: 24.9 GB
of 28.4 GB at fp16), and the pools are what the MoeGateUp / MoeDown kernels
stream per token, so they alone are worth narrowing: int8 halves both the
footprint and the decode bandwidth while the dense part keeps its width.

Format: symmetric per-ROW int8. Each pool is [E, R, C] with rows stored
(out, in), so a row is one output channel of one expert, contiguous in the
source; its scale is absmax / 127, kept fp32 as a [E, R] initializer the op
takes as an extra input (MoeGateUp input 3, MoeDown input 4). The kernel
dequantizes as int8 * scale after the row's dot product.

Both passes over a pool stream it from the checkpoint ranges the stacked entry
lists (weight_stream.stack_sources): one here for the scales, one at trailer
time for the codes (weight_stream._write_moe_int8). Neither holds more than a
band of rows. The scales are computed from the SOURCE values (bf16/fp16), and
the codes from the same values, so the two passes agree exactly.
"""
from typing import Dict

import numpy as np
from onnx import TensorProto, numpy_helper

#: deferred-entry `quant` tag for a per-row int8 pool. Distinct from the
#: 2-D MatMul formats so no per-column code path ever takes it for one.
MOE_INT8 = "moe_int8"

#: op type -> index of its expert pool input
POOL_INPUT = {"MoeGateUp": 2, "MoeDown": 3}

_BAND_BYTES = 64 << 20


def _rows_f32(block: bytes, src_dtype: int, width: int) -> np.ndarray:
    u16 = np.frombuffer(block, dtype=np.uint16)
    if src_dtype == TensorProto.BFLOAT16:
        f = (u16.astype(np.uint32) << 16).view(np.float32)
    else:
        f = u16.view(np.float16).astype(np.float32)
    return f.reshape(-1, width)


def iter_rows(entry: dict, base_dir: str, width: int):
    """Yield the pool's rows as fp32 [n, width] bands, in storage order."""
    import os
    src_dtype = entry.get("src_dtype", entry.get("data_type"))
    row_bytes = width * 2
    band = max(1, _BAND_BYTES // row_bytes) * row_bytes
    for loc, off, n in entry["stack"]:
        path = loc if os.path.isabs(loc) else os.path.join(
            entry.get("base_dir") or base_dir, loc)
        if n % row_bytes:
            raise ValueError(f"{entry['name']}: source range of {n} bytes is "
                             f"not whole rows of {width}")
        with open(path, "rb") as f:
            f.seek(off)
            left = n
            while left:
                take = min(band, left)
                block = f.read(take)
                if len(block) != take:
                    raise ValueError(f"{entry['name']}: {path} ends early")
                yield _rows_f32(block, src_dtype, width)
                left -= take


def quantize_pools(model, deferred: Dict[str, dict], base_dir: str,
                   verbose: bool = True) -> int:
    """Mark every MoE pool int8 and give its op the scale input.

    Runs on the proto right after weight_stream.prepare (the pools are stacked
    deferred entries by then). Returns how many pools were quantized."""
    g = model.graph
    inits = {t.name: t for t in g.initializer}
    done = {}
    n_bytes = 0
    for node in g.node:
        idx = POOL_INPUT.get(node.op_type)
        if idx is None:
            continue
        pool = node.input[idx]
        entry = deferred.get(pool)
        if entry is None or entry.get("stack") is None:
            raise ValueError(f"{node.op_type} {node.name}: pool {pool} is not "
                             f"a stacked streamed weight; --expert-quant int8 "
                             f"needs the --hf-checkpoint pools")
        if len(node.input) > idx + 1:
            raise ValueError(f"{node.op_type} {node.name} already has a scale")
        if pool not in done:
            if entry.get("quant") is not None:
                raise ValueError(f"pool {pool} is already quantized "
                                 f"({entry['quant']})")
            dims = [int(d) for d in inits[pool].dims]
            if len(dims) != 3:
                raise ValueError(f"pool {pool} dims {dims}, want [E, R, C]")
            scales = np.concatenate(
                [np.abs(b).max(axis=1) for b in iter_rows(entry, base_dir,
                                                          dims[2])])
            if scales.size != dims[0] * dims[1]:
                raise ValueError(f"pool {pool}: {scales.size} rows streamed, "
                                 f"dims say {dims[0] * dims[1]}")
            scales = (scales / 127.0).astype(np.float32).reshape(dims[:2])
            name = pool + "_scale"
            g.initializer.append(numpy_helper.from_array(scales, name))
            entry.setdefault("src_dtype", entry["data_type"])
            entry["quant"] = MOE_INT8
            entry["data_type"] = TensorProto.INT8
            entry["row_scales"] = scales.reshape(-1)
            entry["scale"] = name
            done[pool] = name
            n_bytes += dims[0] * dims[1] * dims[2]
        node.input.append(done[pool])
    if verbose and done:
        print(f"[moe] {len(done)} expert pool(s) -> per-row int8 "
              f"({n_bytes / 2**30:.2f} GiB of codes, fp32 row scales)")
    return len(done)


def write_codes(entry: dict, out_f, base_dir: str) -> int:
    """Stream a marked pool's int8 codes into the trailer; returns bytes."""
    scales = entry["row_scales"]
    width = int(entry["dims"][-1])
    row = 0
    written = 0
    for band in iter_rows(entry, base_dir, width):
        s = scales[row:row + band.shape[0], None]
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(s > 0, np.rint(band / s), 0.0)
        codes = np.clip(q, -127, 127).astype(np.int8)
        out_f.write(codes.tobytes())
        written += codes.size
        row += band.shape[0]
    if row != scales.size:
        raise ValueError(f"{entry['name']}: wrote {row} rows, have "
                         f"{scales.size} scales")
    return written
