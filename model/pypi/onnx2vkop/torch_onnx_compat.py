"""Locate torch's LEGACY (TorchScript) ONNX exporter helpers across versions.

`stream_export` and `hf_import` drive the TorchScript exporter by hand --
`_create_jit_graph` / `_optimize_graph` / `Graph._export_onnx` -- because
`torch.onnx.export` insists on materializing every parameter. Those helpers
moved between releases:

  * torch <= 2.8  (`2.8.0+cu128` on b3): `torch.onnx.utils`, no
    `_trigger_symbolic_function_registration` (importing `torch.onnx` already
    pulls in every `symbolic_opset*` module, which is what registers them).
  * torch >= 2.9: `torch.onnx._internal.torchscript_exporter.utils`, with the
    explicit trigger.

The call sequence itself is unchanged: `_export_onnx` takes the same ten
positional arguments in both (`_export` vs `_export_onnx` call site), so only
the module has to be resolved. Importing the wrong one raises
`ModuleNotFoundError: No module named 'torch.onnx._internal.torchscript_exporter'`
before any graph is traced.
"""
from __future__ import annotations

try:  # torch >= 2.9
    from torch.onnx._internal.torchscript_exporter import utils as exporter_utils
except ImportError:  # torch <= 2.8
    from torch.onnx import utils as exporter_utils


def trigger_symbolic_registration() -> None:
    """Register the opset symbolics the trace needs (`aten::unflatten`, ...).

    Missing them shows up as a misleading `UnsupportedOperatorError ... to ONNX
    opset version 20`; the trace never reached the requested opset. On torch
    <= 2.8 the import of `torch.onnx` does this as a side effect, so there is
    nothing to call.
    """
    trigger = getattr(
        exporter_utils, "_trigger_symbolic_function_registration", None)
    if trigger is not None:
        trigger()
    else:  # torch <= 2.8
        import torch.onnx  # noqa: F401  (registers every symbolic_opset*)
