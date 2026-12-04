"""DecodeTransbLayout: the opt-in [K, N] -> [N, K] + transB=1 re-lay.

The pass is the inverse of KnWeightLayout. These cases pin the three things
that would otherwise fail silently: the payload orientation, the node's
declared input shape (the runtime reshapes to it), and the deferred writers
that re-lay a streamed source without ever hydrating it.
"""
import contextlib
import io

import numpy
from onnx import TensorProto

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import DecodeTransbLayout


def tref(name, shape=None):
    return {"name": name, "shape": list(shape) if shape else [-1]}


def build(weight_name, weight, input_names, attrs=None):
    m = DAGBasedModel()
    m.initializers[weight_name] = numpy_helper_from(weight, weight_name)
    m.nodes["mm"] = Node(
        "MatMul", "mm", dict(attrs or {}),
        [tref(n, [-1, weight.shape[0]] if i else [-1, weight.shape[0]])
         for i, n in enumerate(input_names)],
        [tref("out")],
    )
    return m


def numpy_helper_from(weight, name):
    from onnx import numpy_helper
    return numpy_helper.from_array(numpy.asarray(weight, dtype=numpy.float16),
                                   name)


def run(m, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return DecodeTransbLayout.apply(m, **kw)


def test_fp16_payload_and_declared_shape_are_transposed():
    k, n = 16, 2048
    w = numpy.arange(k * n, dtype=numpy.float32).reshape(k, n)
    w = (w % 37).astype(numpy.float32)
    m = build("W", w * 0.25, ["A", "W"])
    moved = run(m, min_n=2048, max_n_fp16=12288)
    assert moved == 1
    assert m.nodes["mm"].attributes["transB"] == 1
    # The node input shape is what the runtime reshapes to.
    b = [i for i in m.nodes["mm"].inputs if i["name"] == "W"][0]
    assert b["shape"] == [n, k], b["shape"]
    from onnx import numpy_helper
    got = numpy_helper.to_array(m.initializers["W"])
    assert got.shape == (n, k)
    assert numpy.array_equal(got, (w.astype(numpy.float16) * numpy.float16(0.25)).T)


def test_outside_the_band_is_left_alone():
    k, n = 16, 1024
    m = build("W", numpy.ones((k, n)), ["A", "W"])
    assert run(m, min_n=2048) == 0
    assert "transB" not in m.nodes["mm"].attributes
    assert list(m.initializers["W"].dims) == [k, n]


def test_shared_weight_is_left_alone():
    k, n = 16, 2048
    m = build("W", numpy.ones((k, n)), ["A", "W"])
    m.nodes["mm2"] = Node(
        "MatMul", "mm2", {}, [tref("A", [-1, k]), tref("W", [k, n])],
        [tref("out2")])
    assert run(m, min_n=2048) == 0
    assert "transB" not in m.nodes["mm"].attributes


def test_deferred_fp16_writer_is_the_transpose(tmp_path):
    from onnx2vkop import weight_stream as ws
    k, n = 16, 2048
    w = numpy.arange(k * n, dtype=numpy.float32).reshape(k, n) % 41
    src = w.astype(numpy.float16)
    (tmp_path / "w.bin").write_bytes(src.tobytes())
    entry = {"name": "W", "location": "w.bin", "offset": 0,
             "length": k * n * 2, "data_type": TensorProto.FLOAT16,
             "dims": [n, k], "src_dims": [k, n],
             "transpose_payload_to_nk": True}
    out = tmp_path / "out.bin"
    with open(out, "wb") as f:
        assert ws.write_payload(entry, f, str(tmp_path)) == k * n * 2
    got = numpy.frombuffer(out.read_bytes(), dtype=numpy.float16).reshape(n, k)
    assert numpy.array_equal(got, src.T)


def test_deferred_int8_writer_is_the_transpose_of_the_codes(tmp_path):
    from onnx2vkop import weight_stream as ws
    k, n = 16, 2048
    w = (numpy.arange(k * n, dtype=numpy.float32).reshape(k, n) % 23) - 11
    src = w.astype(numpy.float16).astype(numpy.float32)
    (tmp_path / "w.bin").write_bytes(
        src.astype(numpy.float16).tobytes())
    scale = numpy.full(n, 4.0, dtype=numpy.float32)
    entry = {"name": "W", "location": "w.bin", "offset": 0,
             "length": k * n * 2, "data_type": TensorProto.INT8,
             "src_dtype": TensorProto.FLOAT16, "quant": "int8",
             "scale_values": scale, "transposed": False,
             "dims": [n, k], "src_dims": [k, n],
             "transpose_payload_to_nk": True}
    out = tmp_path / "out.bin"
    with open(out, "wb") as f:
        assert ws.write_payload(entry, f, str(tmp_path)) == k * n
    got = numpy.frombuffer(out.read_bytes(), dtype=numpy.uint8).reshape(n, k)
    want = (numpy.round(src / scale.reshape(1, -1))
            .astype(numpy.int8).astype(numpy.uint8).T)
    assert numpy.array_equal(got, want)
