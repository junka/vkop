"""Constants and helpers the fusion passes share across their mixin modules.

`NP_DTYPE` and `concat_axis_ok` used to live at module level in optimizer.py.
They moved here so the mixin modules can reach them without importing
optimizer.py, which imports the mixins in turn and would be a cycle. optimizer.py
re-exports both under their original private names, so every existing reference
keeps working.

This is also where the per-pass trace lives (`fuse_trace_on` / `fuse_trace`).
"""

import os

import numpy as np
from onnx import TensorProto

NP_DTYPE = {
    TensorProto.FLOAT: np.float32, TensorProto.FLOAT16: np.float16,
    TensorProto.DOUBLE: np.float64, TensorProto.INT32: np.int32,
    TensorProto.INT64: np.int64, TensorProto.UINT8: np.uint8,
    TensorProto.INT8: np.int8, TensorProto.BOOL: np.bool_,
    TensorProto.UINT32: np.uint32, TensorProto.UINT64: np.uint64,
}


# --- per-pass trace -----------------------------------------------------------
#
# `OptimizationStats.patterns_fused` answers "what fused, and how much" for
# every pass. It cannot answer the other half -- "why did this pass not match
# my graph" -- which is the question a real conversion actually asks when a
# model comes out slower than expected. Each pass that has something to say
# about a miss used to expose its own ad-hoc env var (VKOP_RMSNORM_DEBUG,
# VKOP_SWIGLU_DEBUG), which meant a new pass meant a new variable, a new
# print prefix, and a new thing to remember. Both now route through here.
#
#   VKOP_FUSE_TRACE=1                 every pass that traces, traces
#   VKOP_FUSE_TRACE=fuse_swiglu_gate_up,fuse_rms_norm   just those
#
# The old variables still work; they are looked up as per-pass aliases so any
# recipe or spec written against them keeps converting the same way. The
# message text is unchanged too -- `matches=28` is still in the log -- only the
# prefix is uniform, so one grep picks up every pass.
_TRACE_ENV = "VKOP_FUSE_TRACE"
_TRACE_ALIASES = {
    "fuse_rms_norm": "VKOP_RMSNORM_DEBUG",
    "fuse_swiglu_gate_up": "VKOP_SWIGLU_DEBUG",
}


def fuse_trace_on(pass_name: str) -> bool:
    """Is the per-pass trace on for `pass_name`? Read per call, not cached:
    callers flip it with `os.environ[...] = ...` in tests and expect it live."""
    spec = os.environ.get(_TRACE_ENV, "").strip()
    if spec:
        wanted = {s.strip() for s in spec.split(",") if s.strip()}
        if wanted & {"1", "all", "*"} or pass_name in wanted:
            return True
    alias = _TRACE_ALIASES.get(pass_name)
    return bool(alias and os.environ.get(alias))


def fuse_trace(pass_name: str, message: str) -> None:
    """One trace line, prefixed so every pass's output sorts together."""
    print(f"[fuse-trace:{pass_name}] {message}")


def concat_axis_ok(node, out_rank: int, u_ax: int) -> bool:
    """Unsqueeze(axes=[u_ax]) 能否折进 Concat `node`。

    `node.attributes["axis"]` 是在 view **后**的秩 out_rank 上记录的。折掉
    Unsqueeze 后 Concat 实际拿到的是 view **前**的张量（秩少 1），所以只有
    当插入轴严格晚于拼接轴（a < u_ax）时，轴 a 在 view 前后才指向同一个维，
    各输入在输出 buffer 里的先后顺序也不变。注意 Concat 的记录输出形状保持
    不变（仍是 view 后的形状），所以下游拿到的形状标签依然是图推断的真值。
    """
    a = node.attributes.get("axis", 0)
    try:
        a = int(a)
    except (TypeError, ValueError):
        return False
    if a < 0:
        a += out_rank
    return 0 <= a < u_ax
