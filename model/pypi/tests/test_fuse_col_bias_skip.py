"""fuse_col_bias / fuse_col_scale are skipped under --act fp32 and image.

Both folds finish in matmul_swiglu_pack.comp (or the kq kernel's 16-bit pack
path), which reads and writes fp16/bf16 words only. A streamed quantized
MatMul on an fp32 activation used to fold its trailing Add(bias) and Mul(scale)
into one MatMul with col_bias=1 anyway: the quantized match has no activation
dtype check because the fp16/bf16 domain pass runs after the fusions. The
H3 prelude (50 fp32 AdaLN MatMuls) shipped that way, did not defect in the
converter, and produced garbage output at runtime.

The converter now drops both passes for --act fp32 and the image backend; the
unfolded MatMul + Add/Mul chain stays and runs everywhere. A half activation
still folds both passes into the single MatMul + 16-bit pack path.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

PYPI = str(Path(__file__).resolve().parents[1])
K, N = 64, 16


def col_bias_model(path, m=2):
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((K, N)) / 8).astype(np.float32)
    bias = (rng.standard_normal((N,)) / 8).astype(np.float32)
    scale = rng.uniform(0.5, 1.5, (N,)).astype(np.float32)
    nodes = [
        h.make_node("MatMul", ["x", "W"], ["mm"]),
        h.make_node("Add", ["mm", "bias"], ["with_bias"]),
        h.make_node("Mul", ["with_bias", "scale"], ["y"]),
    ]
    g = h.make_graph(
        nodes, "col_bias",
        [h.make_tensor_value_info("x", T.FLOAT, [m, K])],
        [h.make_tensor_value_info("y", T.FLOAT, [m, N])],
        [nh.from_array(w, "W"), nh.from_array(bias, "bias"),
         nh.from_array(scale, "scale")])
    model = h.make_model(g, opset_imports=[h.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save_model(model, path, save_as_external_data=True,
                    all_tensors_to_one_file=True, location="w.bin",
                    size_threshold=0)


def convert(src, out, *extra):
    p = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.cli", "-i", src, "-o", out,
         "-q", "int4", "--group-size", "64", "--external-blob-mb", "0",
         "--stream-min-mib", "0", *extra],
        capture_output=True, text=True, cwd=PYPI)
    log = p.stdout + p.stderr
    assert p.returncode == 0, log[-2000:]
    return log


def nodes(path):
    p = subprocess.run(
        [sys.executable, "-m", "onnx2vkop.inspect", path, "--json"],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": PYPI})
    assert p.returncode == 0, p.stderr[-400:]
    return json.loads(p.stdout)["nodes"]


@pytest.mark.parametrize("flags", [["--act", "fp32"],
                                   ["--target-backend", "image"]],
                         ids=["act-fp32", "image"])
def test_quantized_col_bias_and_scale_are_skipped(tmp_path, flags):
    src = str(tmp_path / "m.onnx")
    out = str(tmp_path / "m.vkopbin")
    col_bias_model(src)
    log = convert(src, out, *flags)
    assert "[fusions] fuse_col_bias skipped" in log
    assert "[fusions] fuse_col_scale skipped" in log
    assert "[fuse_col_bias] 1 MatMul" not in log
    assert "[fuse_col_scale] 1 MatMul" not in log
    got = nodes(out)
    matmuls = [n for n in got if n["op_type"] == "MatMul"]
    assert len(matmuls) == 1
    assert "col_bias" not in matmuls[0].get("attributes", {})


def test_half_activation_still_folds_both(tmp_path):
    src = str(tmp_path / "m.onnx")
    out = str(tmp_path / "m.vkopbin")
    col_bias_model(src)
    log = convert(src, out, "--act", "fp16")
    assert "[fusions] fuse_col_bias skipped" not in log
    assert "[fusions] fuse_col_scale skipped" not in log
    assert "[fuse_col_bias] 1 MatMul + column bias" in log
    assert "[fuse_col_scale] 1 MatMul * column scale" in log
    got = nodes(out)
    matmuls = [n for n in got if n["op_type"] == "MatMul"]
    assert len(matmuls) == 1
    assert matmuls[0].get("attributes", {}).get("col_bias") == [1]
