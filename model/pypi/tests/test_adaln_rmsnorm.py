"""fuse_adaln_rmsnorm: RMSNorm + modulate FusedElemwise + Gather(scale/shift)
(and the Gather(gate) -> Mul -> residual RMSNorm pair) fold into one RMSNorm
with adaln=1 / gate=1 (ops/RMSNorm.hpp), reading the table rows by index."""
import numpy as np
import pytest
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer
from onnx2vkop.ort_lower import lower_dag

F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
H = 300   # inner > 256: the shader's AdaLN path


def t(name, shape, dtype=F32):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def init_int(m, name, vals, shape=(1,)):
    m.initializers[name] = numpy_helper.from_array(
        np.array(vals, dtype=np.int64).reshape(shape), name)


def build(rows=3, cues=2, gate=False, residual=False):
    """One modulated RMSNorm over [cues, H]; the table is [rows, 6*H] already
    reshaped from [rows, 6, H] (the exporter's form).

    shift at columns [0, H), scale at [H, 2H), gate at [2H, 3H).
    """
    m = DAGBasedModel()
    m.inputs = [t("x", (cues, H)), t("table", (rows, 6 * H))]
    m.initializers["w"] = numpy_helper.from_array(
        np.ones(H, np.float32), "w")
    m.initializers["idx"] = numpy_helper.from_array(
        np.array([0, 1][:cues], dtype=np.int64), "idx")
    init_int(m, "s0", [0])
    init_int(m, "s1", [H])
    init_int(m, "e0", [H])
    init_int(m, "e1", [2 * H])
    init_int(m, "g0", [2 * H])
    init_int(m, "g1", [3 * H])
    init_int(m, "ax", [-1])
    if gate:
        m.inputs.append(t("sub", (cues, H)))
    m.nodes["sl_shift"] = Node(
        "Slice", "sl_shift", {},
        [t("table", (rows, 6 * H)), t("s0", (1,), I64), t("e0", (1,), I64),
         t("ax", (1,), I64)], [t("t_shift", (rows, H))])
    m.nodes["sl_scale"] = Node(
        "Slice", "sl_scale", {},
        [t("table", (rows, 6 * H)), t("s1", (1,), I64), t("e1", (1,), I64),
         t("ax", (1,), I64)], [t("t_scale", (rows, H))])
    m.nodes["g_shift"] = Node(
        "Gather", "g_shift", {"axis": 0},
        [t("t_shift", (rows, H)), t("idx", (cues,), I64)],
        [t("shift", (cues, H))])
    m.nodes["g_scale"] = Node(
        "Gather", "g_scale", {"axis": 0},
        [t("t_scale", (rows, H)), t("idx", (cues,), I64)],
        [t("scale", (cues, H))])
    ins = [t("x", (cues, H)), t("w", (H,))]
    outs = [t("y", (cues, H))]
    attrs = {"eps": 1e-6, "axis": -1}
    if residual:
        m.nodes["sl_gate"] = Node(
            "Slice", "sl_gate", {},
            [t("table", (rows, 6 * H)), t("g0", (1,), I64),
             t("g1", (1,), I64), t("ax", (1,), I64)],
            [t("t_gate", (rows, H))])
        m.nodes["g_gate"] = Node(
            "Gather", "g_gate", {"axis": 0},
            [t("t_gate", (rows, H)), t("idx", (cues,), I64)],
            [t("gate", (cues, H))])
        if gate:
            m.nodes["mul"] = Node(
                "Mul", "mul", {}, [t("gate", (cues, H)), t("sub", (cues, H))],
                [t("r", (cues, H))])
            ins.append(t("r", (cues, H)))
            outs.append(t("s", (cues, H)))
        else:
            ins.append(t("gate", (cues, H)))
            outs.append(t("s", (cues, H)))
        attrs["residual"] = 1
    m.nodes["rn"] = Node("RMSNorm", "rn", attrs, ins, outs)
    m.nodes["fe"] = Node(
        "FusedElemwise", "fe",
        {"ops": [1, 4, 0, 100, 3, 5, 2, 4, 1, 0, 5, 3],
         "scalars": [1.0],
         "input_shapes": [1, H, 1, 1, 1, 1, 1, 1, H, 1, H, 1],
         "out_shape": [1, 1, H], "rank": 3},
        [t("scale", (cues, H)), t("one", (), F32), t("y", (cues, H)),
         t("shift", (cues, H))],
        [t("out", (cues, H))])
    m.initializers["one"] = numpy_helper.from_array(np.array(1.0, np.float32),
                                                    "one")
    m.outputs = [t("out", (cues, H))]
    if residual:
        m.outputs.append(t("s", (cues, H)))
    return m


def fold_all(m):
    n = 0
    for mt in FusionOptimizer.match_fuse_adaln_rmsnorm(m):
        assert FusionOptimizer.fold_fuse_adaln_rmsnorm(m, mt)
        n += 1
    return n


def ref(m, feeds):
    out = lower_dag(m)
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(out.SerializeToString(), so,
                                providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    return dict(zip(names, sess.run(None, feeds)))


def test_plain_modulate_folds_to_one_rmsnorm():
    m = build()
    assert fold_all(m) == 1
    rn = m.nodes["rn"]
    assert rn.attributes["adaln"] == 1
    assert "fe" not in m.nodes and "g_scale" not in m.nodes and \
        "sl_shift" not in m.nodes and "g_shift" not in m.nodes
    assert [i["name"] for i in rn.inputs] == ["x", "w", "table", "idx"]
    assert [o["name"] for o in rn.outputs] == ["out"]
    assert rn.attributes["shift_off"] == 0
    assert rn.attributes["scale_off"] == H
    assert fold_all(m) == 0            # idempotent


def test_gated_residual_folds():
    m = build(gate=True, residual=True)
    assert fold_all(m) == 1
    rn = m.nodes["rn"]
    assert rn.attributes["adaln"] == 1 and rn.attributes["gate"] == 1
    assert rn.attributes["residual"] == 1
    assert "mul" not in m.nodes and "g_gate" not in m.nodes
    assert [i["name"] for i in rn.inputs] == \
        ["x", "w", "sub", "table", "idx", "table", "idx"]
    assert [o["name"] for o in rn.outputs] == ["out", "s"]
    assert rn.attributes["gate_off"] == 2 * H


def test_residual_without_gate_folds_too():
    m = build(gate=False, residual=True)
    assert fold_all(m) == 1
    rn = m.nodes["rn"]
    assert rn.attributes["adaln"] == 1 and "gate" not in rn.attributes
    assert [i["name"] for i in rn.inputs] == ["x", "w", "gate", "table", "idx"]
    assert [o["name"] for o in rn.outputs] == ["out", "s"]


def test_shared_gather_declines():
    m = build()
    # A second consumer of the shift gather means the gather cannot vanish.
    m.nodes["other"] = Node("Add", "other", {}, [t("shift", (2, H)),
                                                 t("shift", (2, H))],
                            [t("z", (2, H))])
    m.outputs.append(t("z", (2, H)))
    assert fold_all(m) == 0


def test_short_rows_decline():
    m = build()
    m.nodes["rn"].outputs[0] = t("y", (2, 128))
    m.nodes["fe"].inputs[2] = t("y", (2, 128))
    assert fold_all(m) == 0


def test_ort_lowering_matches_unfused_math():
    rng = np.random.default_rng(0)
    for gate, residual in ((False, False), (True, True)):
        m = build(gate=gate, residual=residual)
        x = rng.standard_normal((2, H)).astype(np.float32)
        table = rng.standard_normal((3, 6 * H)).astype(np.float32)
        feeds = {"x": x, "table": table}
        if gate:
            feeds["sub"] = rng.standard_normal((2, H)).astype(np.float32)
        ref_out = ref(m, feeds)
        assert fold_all(m) == 1
        got = ref(m, feeds)
        y = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
        idx = np.array([0, 1])
        shift = table[:, 0:H][idx]
        scale = table[:, H:2 * H][idx]
        expect = y * (1 + scale) + shift
        if residual:
            s = x + table[:, 2 * H:3 * H][idx] * (feeds["sub"] if gate else 1)
            np.testing.assert_allclose(got["s"], s, rtol=1e-4, atol=1e-4)
            y2 = s / np.sqrt((s * s).mean(-1, keepdims=True) + 1e-6)
            expect = y2 * (1 + scale) + shift
        np.testing.assert_allclose(got["out"], expect, rtol=1e-4, atol=1e-4)
