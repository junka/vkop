"""ConvTranspose output crop folded from a following Slice."""
import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer as Opt

F32 = TensorProto.FLOAT
I64 = TensorProto.INT64


def t(name, shape, dtype=F32):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def _model(starts=15, ends=-15, axis=2, steps=1, rank=3, op="ConvTranspose"):
    m = DAGBasedModel()
    # ConvTranspose weight is [IC, OCG, K]; rank-4 is [IC, OCG, KH, KW].
    if rank == 3:
        w_shape = [8, 1, 12]
        in_shape = [1, 8, 10]
    else:
        w_shape = [8, 1, 3, 3]
        in_shape = [1, 8, 6, 6]
    m.initializers["W"] = numpy_helper.from_array(
        np.zeros(w_shape, dtype=np.float32), "W")
    for nm, val in (("starts", [starts]), ("ends", [ends]), ("axes", [axis]),
                    ("steps", [steps])):
        m.initializers[nm] = numpy_helper.from_array(
            np.array(val, dtype=np.int64), nm)
    m.nodes["ct"] = Node(op, "ct", {"strides": [2], "pads": [5, 5],
                                    "pad_mode": 1},
                         [t("x", in_shape), t("W", w_shape)],
                         [t("ct_out", in_shape)])
    m.nodes["sl"] = Node("Slice", "sl", {},
                         [t("ct_out", in_shape), t("starts", [1], I64),
                          t("ends", [1], I64), t("axes", [1], I64),
                          t("steps", [1], I64)],
                         [t("out", in_shape)])
    m.inputs = [t("x", in_shape)]
    m.outputs = [t("out", in_shape)]
    m.build_dependencies()
    return m


def test_exact_vae_crop_folds():
    m = _model()
    ms = Opt.match_convtranspose_slice(m)
    assert len(ms) == 1
    assert Opt.fold_convtranspose_slice(m, ms[0])
    assert "sl" not in m.nodes
    ct = m.nodes["ct"]
    assert ct.attributes["out_crop"] == [15, 15]
    assert [o["name"] for o in ct.outputs] == ["out"]


def test_2d_crop_folds_with_static_end():
    m = _model(starts=2, ends=4, axis=3, rank=4)
    # make ct output dim static for the positive end
    m.nodes["ct"].outputs[0]["shape"] = [1, 8, 6, 16]
    m.nodes["sl"].inputs[0]["shape"] = [1, 8, 6, 16]
    ms = Opt.match_convtranspose_slice(m)
    assert len(ms) == 1
    assert ms[0]["crop"] == [0, 2, 0, 12]


def test_steps_not_one_declined():
    assert Opt.match_convtranspose_slice(_model(steps=2)) == []


def test_non_constant_params_declined():
    m = _model()
    m.nodes["sl"].inputs[1] = t("dyn_starts", [1], I64)
    assert Opt.match_convtranspose_slice(m) == []


def test_slice_output_used_by_multiple_consumers_still_folds():
    m = _model()
    m.nodes["use"] = Node("Relu", "use", {}, [t("out", [1, 8, 10])],
                          [t("y", [1, 8, 10])])
    m.outputs = [t("out", [1, 8, 10]), t("y", [1, 8, 10])]
    m.build_dependencies()
    ms = Opt.match_convtranspose_slice(m)
    assert len(ms) == 1
    assert Opt.fold_convtranspose_slice(m, ms[0])
