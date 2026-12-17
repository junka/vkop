"""Standalone test for Pad(mode=edge) folded into Conv / ConvTranspose.

The diffusion VAE decoders wrap almost every Conv/ConvTranspose in a Pad with
mode=edge and spatial pads only. `Conv(edge_pad(x, [b..., e...]))` is the same
kernel with out-of-range taps replicating the border, so the pass moves the
Pad's spatial pads into the consumer as `pads` + `pad_mode=1` and drops the
Pad node.

Positive: 1-D Conv (rank 3, 6-entry pads), 2-D ConvTranspose (rank 4, 8-entry
pads), a Pad shared by three ConvTransposes (VAE 3-way upsample), a Pad whose
pads are still input[1] initializer rather than an attribute.
Negative: constant/non-edge mode, nonzero batch or channel pads, all-zero
spatial pads, a consumer with nonzero existing `pads`, `auto_pad` not NOTSET,
an already-folded consumer (`pad_mode=1`), the Pad feeding the graph output,
a reader that is not a Conv/ConvTranspose (the CastLike dtype probe), and a
Pad whose data is consumed in a non-input slot.
"""
import numpy as np
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer as Opt

F32 = TensorProto.FLOAT


def t(name, shape, dtype=F32):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def _conv_model(op_type="Conv", pad_attrs=None, pad_inputs_shape=None,
                data_shape=(1, 4, 10), consumers=1, consumer_attrs=None,
                pad_is_input=False, rank=3):
    """x -> Pad -> [Conv|ConvTranspose]* -> out(s)."""
    m = DAGBasedModel()
    m.initializers["W"] = numpy_helper.from_array(
        np.zeros((4, 4, 3) if rank == 3 else (4, 4, 3, 3), dtype=np.float32),
        "W")
    spatial = rank - 2
    pads = pad_attrs if pad_attrs is not None else [0, 0, 5, 0, 0, 6][:2 * rank]
    if pad_is_input:
        m.initializers["pads"] = numpy_helper.from_array(
            np.array(pads, dtype=np.int64), "pads")
        pad_ins = [t("x", list(data_shape)), t("pads", [2 * rank], 7)]
        pad_a = {"mode": "edge"}
    else:
        pad_ins = [t("x", list(data_shape))]
        pad_a = {"mode": "edge", "pads": list(pads)}
    pad_out_shape = list(data_shape)
    sp_begin = pads[2:rank]
    sp_end = pads[rank + 2:]
    for d in range(rank - 2):
        pad_out_shape[-1 - d] += sp_begin[rank - 3 - d] + sp_end[rank - 3 - d]
    m.nodes["pad"] = Node("Pad", "pad", pad_a, pad_ins,
                          [t("xp", pad_out_shape)])
    outs = []
    for i in range(consumers):
        a = dict(consumer_attrs or {})
        if i > 0:
            a.setdefault("pads", [0, 0])
        w_shape = [4, 4, 3] if rank == 3 else [4, 4, 3, 3]
        cin = [t("xp", pad_out_shape), t("W", w_shape)]
        c = Node(op_type, f"c{i}", a, cin, [t(f"y{i}", pad_out_shape)])
        m.nodes[c.name] = c
        outs.append(t(f"y{i}", pad_out_shape))
    m.inputs = [t("x", list(data_shape))]
    m.outputs = outs
    m.build_dependencies()
    return m


def test_conv1d_folds_pads_and_repoints_input():
    m = _conv_model(op_type="Conv", pad_attrs=[0, 0, 5, 0, 0, 6])
    matches = Opt.match_edge_pad(m)
    assert len(matches) == 1
    assert Opt.fold_edge_pad(m, matches[0])
    assert "pad" not in m.nodes
    c = m.nodes["c0"]
    assert c.inputs[0]["name"] == "x"
    assert c.attributes["pad_mode"] == 1
    assert c.attributes["pads"] == [5, 6]


def test_convtranpose_2d_folds():
    pads = [0, 0, 1, 2, 0, 0, 0, 3]
    m = _conv_model(op_type="ConvTranspose", pad_attrs=pads, rank=4,
                    data_shape=(1, 4, 8, 9))
    matches = Opt.match_edge_pad(m)
    assert len(matches) == 1
    assert Opt.fold_edge_pad(m, matches[0])
    c = m.nodes["c0"]
    assert c.attributes["pad_mode"] == 1
    assert c.attributes["pads"] == [1, 2, 0, 3]


def test_shared_pad_across_three_convtranposes():
    pads = [0, 0, 5, 0, 0, 5]
    m = _conv_model(op_type="ConvTranspose", pad_attrs=pads, consumers=3)
    matches = Opt.match_edge_pad(m)
    assert len(matches) == 1
    assert Opt.fold_edge_pad(m, matches[0])
    assert "pad" not in m.nodes
    for i in range(3):
        c = m.nodes[f"c{i}"]
        assert c.inputs[0]["name"] == "x"
        assert c.attributes["pad_mode"] == 1
        assert c.attributes["pads"] == [5, 5]


def test_pads_still_input_initializer_is_folded():
    m = _conv_model(pad_is_input=True)
    matches = Opt.match_edge_pad(m)
    assert len(matches) == 1
    assert Opt.fold_edge_pad(m, matches[0])
    c = m.nodes["c0"]
    assert c.attributes["pad_mode"] == 1
    assert c.attributes["pads"] == [5, 6]


def test_mode_not_edge_is_refused():
    m = _conv_model(pad_attrs=[0, 0, 1, 0, 0, 1])
    m.nodes["pad"].attributes["mode"] = "constant"
    assert Opt.match_edge_pad(m) == []


def test_nonzero_batch_or_channel_pad_is_refused():
    # 6-entry pads [b, c, l_b, b, c, l_e] with a nonzero channel pad.
    m = _conv_model(pad_attrs=[0, 1, 1, 0, 0, 1])
    assert Opt.match_edge_pad(m) == []


def test_all_zero_spatial_pad_is_refused():
    m = _conv_model(pad_attrs=[0, 0, 0, 0, 0, 0])
    assert Opt.match_edge_pad(m) == []


def test_consumer_with_existing_pads_is_refused():
    m = _conv_model(consumer_attrs={"pads": [1, 1]})
    assert Opt.match_edge_pad(m) == []


def test_consumer_with_zero_pads_is_accepted():
    m = _conv_model(consumer_attrs={"pads": [0, 0]})
    assert len(Opt.match_edge_pad(m)) == 1


def test_consumer_with_auto_pad_is_refused():
    m = _conv_model(consumer_attrs={"auto_pad": "SAME_UPPER"})
    assert Opt.match_edge_pad(m) == []


def test_already_folded_consumer_is_refused():
    m = _conv_model(consumer_attrs={"pad_mode": 1})
    assert Opt.match_edge_pad(m) == []


def test_graph_output_pad_is_refused():
    m = _conv_model()
    m.outputs = [t("xp", m.nodes["pad"].outputs[0]["shape"])]
    m.nodes["c0"].outputs = [t("y", m.nodes["pad"].outputs[0]["shape"])]
    m.build_dependencies()
    assert Opt.match_edge_pad(m) == []


def test_non_conv_reader_is_refused():
    m = _conv_model()
    m.nodes["cast"] = Node("Cast", "cast", {"to": F32},
                           [t("xp", [1, 4, 10])], [t("cast_out", [1, 4, 10])])
    m.outputs.append(t("cast_out", [1, 4, 10]))
    m.build_dependencies()
    assert Opt.match_edge_pad(m) == []
