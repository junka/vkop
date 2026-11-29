"""Streamed int8/int4 SwiGLU gate/up fold of an --hf-checkpoint pair.

The checkpoint's gate/up are [N, K] rows; the fold interleaves ROWS four at
a time ([2N, K]), quantizes on the way into the trailer, and KnWeightLayout
flips it to the [K, 2N] column interleave the kernels read. The result must
be byte-identical to interleaving the unfused build's two payloads (and
their scales) four columns at a time.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from onnx2vkop.inspect import ModelView  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import test_hf_import as hfi  # noqa: E402

_PYPI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _convert(ckpt, out, quant, extra=()):
    p = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "--hf-checkpoint", ckpt,
         "-o", str(out), "-q", quant, *extra],
        cwd=_PYPI, capture_output=True, text=True,
        env={**os.environ, "VKOP_STREAM_MIN_MIB": "0"})
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]


def _rows(path):
    v = ModelView(str(path))
    data = open(path, "rb").read()
    blob = None if v.external_blob_trailer is not None else \
        v.root.InitializerBlobAsNumpy().tobytes()
    out = {}
    for r in v.initializers():
        if blob is None:
            o = v.external_blob_trailer + r["offset"]
            raw = data[o:o + r["size"]]
        else:
            raw = blob[r["offset"]:r["offset"] + r["size"]]
        out[r["name"]] = (r["dtype"], r["dims"], raw)
    return out, v


@pytest.mark.parametrize("quant,bytes_per_quad", [("int8", 4), ("int4", 2)])
def test_streamed_quant_swiglu_fold_is_the_interleave(tmp_path, quant,
                                                      bytes_per_quad):
    ckpt = hfi._tiny("qwen3", torch.bfloat16, str(tmp_path / "ck"))
    _convert(ckpt, tmp_path / "f.vkopbin", quant)
    _convert(ckpt, tmp_path / "u.vkopbin", quant,
             ["--no-fusions=fuse_swiglu_gate_up"])
    F, vf = _rows(tmp_path / "f.vkopbin")
    U, _ = _rows(tmp_path / "u.vkopbin")
    sw = [n for n in vf.nodes() if n["op_type"] == "MatMul"
          and n["attributes"].get("swiglu")]
    assert len(sw) == 2
    for n in sw:   # flipped to [K, 2N], so no transB
        assert int(n["attributes"].get("transB", 0) or 0) == 0
    for L in range(2):
        g = f"layers.{L}.mlp.gate_proj.weight"
        u = f"layers.{L}.mlp.up_proj.weight"
        fdt, fdims, fb = F[g + "__swiglu_gu"]
        gdt, (K, N), gb = U[g]
        assert fdt == gdt == quant and list(fdims) == [K, 2 * N]
        ga = np.frombuffer(gb, np.uint8).reshape(K, N // 4, bytes_per_quad)
        ua = np.frombuffer(U[u][2], np.uint8).reshape(K, N // 4,
                                                      bytes_per_quad)
        assert fb == np.concatenate([ga, ua], axis=2).tobytes()
        gs = np.frombuffer(U[g + "_scale"][2], np.float32)
        us = np.frombuffer(U[u + "_scale"][2], np.float32)
        lead = gs.size // N
        want = np.concatenate([gs.reshape(lead, N // 4, 4),
                               us.reshape(lead, N // 4, 4)], axis=2)
        assert F[g + "__swiglu_gu_scale"][2] == want.tobytes()
