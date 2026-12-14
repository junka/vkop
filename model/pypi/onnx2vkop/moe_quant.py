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

`--expert-quant kq2|kq3|kq4` (with --group-size G, a multiple of 32) writes
each pool as K-major affine low-bit codes instead (core::ElemKind::kKq2; the
MatMul kq payload, one pool row = one output column): per (pool row, K group)
an fp16 (scale, zero) pair, w = scale * (q - zero), as an fp16
[E, R, C / G, 2] table in the same extra op input. The table is min/max RTN
(quant_payload.kq_scale_zero, which keeps a group's own grid when its values
sit on one), except that a range streamed from a GPTQ checkpoint trio of the
same width and group (gptq_source virtual tensor) takes the checkpoint's own
(scale, zero) -- so its codes come back exactly.
"""
from typing import Dict

import json

import numpy as np
from onnx import TensorProto, numpy_helper

try:
    from .gptq_source import (PREFIX as _GPTQ_PREFIX, gptq_scale_zero,
                              is_virtual, open_source)
    from . import quant_format
except ImportError:  # flat-module layout
    from gptq_source import (PREFIX as _GPTQ_PREFIX, gptq_scale_zero,
                             is_virtual, open_source)
    import quant_format

#: deferred-entry `quant` tag for a per-row int8 pool. Distinct from the
#: 2-D MatMul formats so no per-column code path ever takes it for one.
MOE_INT8 = "moe_int8"
#: deferred-entry `quant` tag for a K-major kq pool (entry["kq_bits"]).
MOE_KQ = "moe_kq"
#: --expert-quant spelling -> code width (quant_format's table: a pool's code
#: bytes land in the same deferred payload as a MatMul weight's).
KQ_BITS = quant_format.KQ_BITS_BY_NAME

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


def _source_path(entry: dict, base_dir: str, loc: str) -> str:
    import os
    if os.path.isabs(loc) or is_virtual(loc):
        return loc
    return os.path.join(entry.get("base_dir") or base_dir, loc)


def iter_rows(entry: dict, base_dir: str, width: int):
    """Yield the pool's rows as fp32 [n, width] bands, in storage order.

    A range may be a virtual GPTQ tensor (gptq_source), read dequantized."""
    src_dtype = entry.get("src_dtype", entry.get("data_type"))
    row_bytes = width * 2
    band = max(1, _BAND_BYTES // row_bytes) * row_bytes
    for loc, off, n in entry["stack"]:
        path = _source_path(entry, base_dir, loc)
        if n % row_bytes:
            raise ValueError(f"{entry['name']}: source range of {n} bytes is "
                             f"not whole rows of {width}")
        with open_source(path, "rb") as f:
            f.seek(off)
            left = n
            while left:
                take = min(band, left)
                block = f.read(take)
                if len(block) != take:
                    raise ValueError(f"{entry['name']}: {path} ends early")
                yield _rows_f32(block, src_dtype, width)
                left -= take


def _gptq_desc(loc: str, off: int, n: int, width: int, bits: int,
               group: int):
    """The GPTQ trio behind stack range (loc, off, n) when its codes and table
    can be kept as they are (same width and group, the whole tensor), else
    None."""
    if not is_virtual(loc):
        return None
    desc = json.loads(loc[len(_GPTQ_PREFIX):])
    if (int(desc["bits"]) == bits and int(desc["group"]) == group
            and int(desc["k"]) == width and int(off) == 0
            and int(desc["n"]) * width * 2 == int(n)):
        return desc
    return None


def _kq_pool_table(entry: dict, base_dir: str, dims, bits: int, group: int):
    """fp16 [E * R, C / group, 2] (scale, zero) of a pool, streamed range by
    range; plus (groups on an exact grid, groups taken from a GPTQ
    checkpoint). A range that is a same-width-and-group GPTQ trio takes the
    checkpoint's own table (and is never dequantized here); any other is
    min/max RTN of its values (quant_payload.kq_scale_zero)."""
    try:
        from . import quant_payload
    except ImportError:  # flat-module layout
        import quant_payload
    rows, width = dims[0] * dims[1], dims[2]
    ng = width // group
    table = np.empty((rows, ng, 2), dtype=np.float16)
    row = 0
    snapped = 0
    exact = 0
    for loc, off, n in entry["stack"]:
        r = int(n) // (width * 2)
        desc = _gptq_desc(loc, off, n, width, bits, group)
        if desc is not None:
            sc, z = gptq_scale_zero(desc)
            table[row:row + r, :, 0] = sc.astype(np.float16)
            table[row:row + r, :, 1] = z.astype(np.float16)
            exact += r * ng
            row += r
            continue
        part = dict(entry, stack=[[loc, off, n]])
        for band in iter_rows(part, base_dir, width):
            b = band.shape[0]
            sc, z, on = quant_payload.kq_scale_zero(
                band.reshape(b, ng, group), bits)
            table[row:row + b, :, 0] = sc.astype(np.float16)
            table[row:row + b, :, 1] = z.astype(np.float16)
            snapped += int(on.sum())
            row += b
    if row != rows:
        raise ValueError(f"{entry['name']}: {row} rows streamed, dims say "
                         f"{rows}")
    return table, snapped, exact


def quantize_pools(model, deferred: Dict[str, dict], base_dir: str,
                   verbose: bool = True, fmt: str = "int8",
                   group_size: int = 128) -> int:
    """Mark every MoE pool int8 (or kq2/kq3/kq4) and give its op the scale
    input (fp32 [E, R] row scales, or the fp16 [E, R, C / G, 2] kq table).

    Runs on the proto right after weight_stream.prepare (the pools are stacked
    deferred entries by then). Returns how many pools were quantized."""
    if fmt != "int8" and fmt not in KQ_BITS:
        raise ValueError(f"--expert-quant {fmt!r}: want int8 or kq2/kq3/kq4")
    bits = KQ_BITS.get(fmt, 0)
    if bits and (group_size <= 0
                 or group_size % quant_format.KQ_GROUP_ALIGN):
        raise ValueError(f"--expert-quant {fmt}: --group-size {group_size} "
                         f"must be a positive multiple of "
                         f"{quant_format.KQ_GROUP_ALIGN}")
    from_ckpt = 0
    total_groups = 0
    on_grid = 0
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
            if bits:
                if dims[2] % group_size:
                    raise ValueError(f"pool {pool}: row width {dims[2]} is "
                                     f"not a multiple of --group-size "
                                     f"{group_size}")
                table, snapped, exact = _kq_pool_table(
                    entry, base_dir, dims, bits, group_size)
                on_grid += snapped
                from_ckpt += exact
                total_groups += table.shape[0] * table.shape[1]
                name = pool + "_kq_table"
                g.initializer.append(numpy_helper.from_array(
                    table.reshape(dims[0], dims[1], -1, 2), name))
                del table
                entry.setdefault("src_dtype", entry["data_type"])
                entry["quant"] = MOE_KQ
                entry["kq_bits"] = bits
                entry["group"] = int(group_size)
                entry["data_type"] = quant_format.KQ_DATA_TYPES[fmt]
                entry["scale"] = name
                done[pool] = name
                n_bytes += dims[0] * dims[1] * dims[2] * bits // 8
                node.input.append(name)
                continue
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
    if verbose and done and bits:
        print(f"[moe] {len(done)} expert pool(s) -> K-major {fmt} g{group_size} "
              f"({n_bytes / 2**30:.2f} GiB of codes, fp16 (scale, zero) "
              f"tables); {from_ckpt}/{total_groups} group(s) take a GPTQ "
              f"checkpoint's table, {on_grid} sit on an exact grid")
    elif verbose and done:
        print(f"[moe] {len(done)} expert pool(s) -> per-row int8 "
              f"({n_bytes / 2**30:.2f} GiB of codes, fp32 row scales)")
    return len(done)


def write_kq_codes(entry: dict, out_f, base_dir: str, dag_model) -> int:
    """Stream a kq pool's packed codes into the trailer; returns bytes. Each
    pool row is encoded against the fp16 table quantize_pools stored (read
    back from the graph, the values the kernel decodes with)."""
    try:
        from . import quant_payload
    except ImportError:  # flat-module layout
        import quant_payload
    if dag_model is None or entry.get("scale") not in dag_model.initializers:
        raise ValueError(f"{entry['name']}: kq pool table "
                         f"{entry.get('scale')!r} not in the graph")
    bits = int(entry["kq_bits"])
    group = int(entry["group"])
    dims = [int(d) for d in entry["dims"]]
    width = dims[-1]
    ng = width // group
    table = numpy_helper.to_array(
        dag_model.initializers[entry["scale"]]).reshape(-1, ng, 2)
    try:
        from . import gptq_source
    except ImportError:  # flat-module layout
        import gptq_source
    row = 0
    written = 0
    for loc, off, nbytes in entry["stack"]:
        desc = _gptq_desc(loc, off, nbytes, width, bits, group)
        if desc is not None:
            # The checkpoint's own codes, unpacked straight from qweight
            # (its table is what quantize_pools stored for these rows).
            q = gptq_source.unpack_bitstream(
                gptq_source._read_ref(desc["qweight"], np.int32), bits, 0)
            words = quant_payload.kq_pack_rows(np.ascontiguousarray(q.T),
                                               bits)
            out_f.write(np.ascontiguousarray(words, dtype="<u4").tobytes())
            written += words.nbytes
            row += q.shape[1]
            continue
        part = dict(entry, stack=[[loc, off, nbytes]])
        for band in iter_rows(part, base_dir, width):
            n = band.shape[0]
            codes = quant_payload.kq_codes(band.reshape(n, ng, group),
                                           table[row:row + n], bits)
            words = quant_payload.kq_pack_rows(codes.reshape(n, width), bits)
            out_f.write(np.ascontiguousarray(words, dtype="<u4").tobytes())
            written += words.nbytes
            row += n
    if row != table.shape[0]:
        raise ValueError(f"{entry['name']}: wrote {row} rows, table has "
                         f"{table.shape[0]}")
    return written


def write_codes(entry: dict, out_f, base_dir: str, dag_model=None) -> int:
    """Stream a marked pool's int8 (or kq) codes into the trailer; returns
    bytes."""
    if entry.get("quant") == MOE_KQ:
        return write_kq_codes(entry, out_f, base_dir, dag_model)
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
