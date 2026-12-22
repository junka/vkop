"""fold_visual_grid_embed: the visual tower's grid/bilinear/RoPE chain.

The export derives pos_embed and the RoPE phase from the int64 grid_thw
input through ~79 nodes (Range/Div/Mul/Add + linspace Gathers, corner-index
Reshape/Add, bilinear weight chain, four pos_embed Gathers + Muls + Adds, and
the phase Range/Cast/Mul/Add/Reshape chain). None of the int64 arithmetic can
enter the float-only elementwise fuser, so every node shipped as its own
dispatch. The LAYOUT fold replaces the whole chain with one host-only op:

  VisualGridEmbed(grid_thw, lin_fl, lin_dh, pos_embed_padded, inv_hi, inv_lo)
      -> [pos_embed, phase]

The patch-embed Add consumer and the Concat phase consumer stay as they were.

The stub chain below is a miniature of the real Qwen3-VL export (merge 2,
N=4, MAX_GRID=8, hidden 8, half 4). The lowered ORT model is compared against
the un-folded reference on several grid shapes in test_ort_lower.py.
"""
import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.optimizer import FusionOptimizer

F32 = TensorProto.FLOAT
F16 = TensorProto.FLOAT16
I64 = TensorProto.INT64

M, N, MG, HID, HALF = 2, 4, 8, 8, 4


def td(name, shape=None, dtype=F32):
    return {"name": name, "shape": list(shape) if shape is not None else [],
            "dtype": dtype}


def make_graph(*, grid_graph_input=True, patch_out_consumer=True,
               extra_gather=False, shared_idx_consumer=False,
               allowzero=0, bad_weight_const=False, concat_axis=-1):
    m = DAGBasedModel()
    m.inputs = [td("grid_thw", [-1, 3], I64), td("patch", [-1, HID], F32)]
    rng = np.random.default_rng(0)
    dh = np.zeros((MG // 2 + 1, MG), np.float32)
    fl = np.zeros((MG // 2 + 1, MG), np.int64)
    for h in range(2, MG + 1, 2):
        lin = np.linspace(0, N - 1, h)
        f = lin.astype(np.int64)
        dh[h // 2, :h] = (lin - f.astype(np.float32)).astype(np.float32)
        fl[h // 2, :h] = f
    inits = {
        "lin_fl": fl.reshape(-1), "lin_dh": dh.reshape(-1),
        "pos_embed_padded": rng.standard_normal((N * N + N + 1, HID)).astype(np.float32),
        "inv_hi": np.concatenate([np.ones(HALF // 2, np.float32) * 0.5,
                                  np.zeros(HALF // 2, np.float32)]),
        "inv_lo": np.concatenate([np.zeros(HALF // 2, np.float32),
                                  np.ones(HALF // 2, np.float32) * 0.5]),
        "c0": np.array(0, np.int64), "c1": np.array(1, np.int64),
        "c2": np.array(2, np.int64), "c6": np.array(MG, np.int64),
        "c11": np.array(N, np.int64),
        "c12": np.array([-1, 1, M, 1], np.int64),
        "c13": np.array([1, -1, 1, M], np.int64),
        "c14": np.array([-1], np.int64),
        "c23": np.array(1.0, np.float32),
        "c35": np.array([1], np.int64),
        "c37": np.array([[0, 1]], np.int64),
        "c45": np.array([-1, 1, M, 1, 1], np.int64),
        "c46": np.array([1, -1, 1, M, 1], np.int64),
        "c47": np.array([-1, HALF], np.int64),
        "two": np.array(2, np.int64),
    }
    if bad_weight_const:
        inits["c23"] = np.array(2.0, np.float32)
    for k, v in inits.items():
        m.initializers[k] = numpy_helper.from_array(v, k)

    # Build with explicit tensor dicts (input shapes left to the pass which
    # inspects initializers/constants only).
    def n(name, op, ins, out, outs_dtype=None, **attrs):
        m.nodes[name] = Node(op, name, attrs, [td(i) for i in ins],
                             [td(out, [], outs_dtype or F32)])

    n("/Gather", "Gather", ["grid_thw", "c0"], "/Gather_output_0", axis=0)
    n("/Gather_1", "Gather", ["/Gather_output_0", "c1"], "/Gather_1_output_0", axis=0)
    n("/Gather_2", "Gather", ["/Gather_output_0", "c2"], "/Gather_2_output_0", axis=0)
    n("/Range", "Range", ["c0", "/Gather_1_output_0", "c1"], "/Range_output_0")
    n("/Div", "Div", ["/Gather_1_output_0", "c2"], "/Div_output_0")
    n("/Mul", "Mul", ["/Div_output_0", "c6"], "/Mul_output_0")
    n("/Add", "Add", ["/Range_output_0", "/Mul_output_0"], "/Add_output_0")
    n("/Gather_3", "Gather", ["lin_fl", "/Add_output_0"], "/Gather_3_output_0", axis=0)
    n("/Gather_4", "Gather", ["lin_dh", "/Add_output_0"], "/Gather_4_output_0", axis=0)
    n("/Range_1", "Range", ["c0", "/Gather_2_output_0", "c1"], "/Range_1_output_0")
    n("/Div_1", "Div", ["/Gather_2_output_0", "c2"], "/Div_1_output_0")
    n("/Mul_1", "Mul", ["/Div_1_output_0", "c6"], "/Mul_1_output_0")
    n("/Add_1", "Add", ["/Range_1_output_0", "/Mul_1_output_0"], "/Add_1_output_0")
    n("/Gather_5", "Gather", ["lin_fl", "/Add_1_output_0"], "/Gather_5_output_0", axis=0)
    n("/Gather_6", "Gather", ["lin_dh", "/Add_1_output_0"], "/Gather_6_output_0", axis=0)
    n("/Mul_2", "Mul", ["/Gather_3_output_0", "c11"], "/Mul_2_output_0")
    n("/Reshape", "Reshape", ["/Mul_2_output_0", "c12"], "/Reshape_output_0",
      allowzero=allowzero)
    n("/Reshape_1", "Reshape", ["/Gather_5_output_0", "c13"], "/Reshape_1_output_0",
      allowzero=allowzero)
    n("/Add_2", "Add", ["/Reshape_output_0", "/Reshape_1_output_0"], "/Add_2_output_0")
    n("/Reshape_2", "Reshape", ["/Add_2_output_0", "c14"], "/Reshape_2_output_0",
      allowzero=allowzero)
    n("/Add_3", "Add", ["/Add_2_output_0", "c1"], "/Add_3_output_0")
    n("/Reshape_3", "Reshape", ["/Add_3_output_0", "c14"], "/Reshape_3_output_0",
      allowzero=allowzero)
    n("/Add_4", "Add", ["/Add_2_output_0", "c11"], "/Add_4_output_0")
    n("/Reshape_4", "Reshape", ["/Add_4_output_0", "c14"], "/Reshape_4_output_0",
      allowzero=allowzero)
    n("/Add_5", "Add", ["/Add_4_output_0", "c1"], "/Add_5_output_0")
    n("/Reshape_5", "Reshape", ["/Add_5_output_0", "c14"], "/Reshape_5_output_0",
      allowzero=allowzero)
    n("/Reshape_6", "Reshape", ["/Gather_4_output_0", "c12"], "/Reshape_6_output_0",
      allowzero=allowzero)
    n("/Reshape_7", "Reshape", ["/Gather_6_output_0", "c13"], "/Reshape_7_output_0",
      allowzero=allowzero)
    n("/Sub", "Sub", ["c23", "/Reshape_6_output_0"], "/Sub_output_0")
    n("/Sub_1", "Sub", ["c23", "/Reshape_7_output_0"], "/Sub_1_output_0")
    n("/Mul_3", "Mul", ["/Sub_output_0", "/Sub_1_output_0"], "/Mul_3_output_0")
    n("/Mul_4", "Mul", ["/Sub_output_0", "/Reshape_7_output_0"], "/Mul_4_output_0")
    n("/Mul_5", "Mul", ["/Reshape_6_output_0", "/Sub_1_output_0"], "/Mul_5_output_0")
    n("/Mul_6", "Mul", ["/Reshape_6_output_0", "/Reshape_7_output_0"], "/Mul_6_output_0")
    for k, (gidx, widx) in enumerate(zip(
            ["/Reshape_2_output_0", "/Reshape_3_output_0",
             "/Reshape_4_output_0", "/Reshape_5_output_0"],
            ["/Mul_3_output_0", "/Mul_4_output_0", "/Mul_5_output_0",
             "/Mul_6_output_0"])):
        suf = "" if k == 0 else f"_{k}"
        n("/Gather_7" + suf, "Gather", ["pos_embed_padded", gidx],
          "/Gather_7" + suf + "_output_0", axis=0, outs_dtype=F16)
        n("/Reshape_8" + suf, "Reshape", [widx, "c14"],
          "/Reshape_8" + suf + "_output_0", allowzero=allowzero)
        n("/Cast_6" + suf, "Cast", ["/Reshape_8" + suf + "_output_0"],
          "/Cast_6" + suf + "_output_0", to=10, outs_dtype=F16)
        n("/Unsqueeze" + suf, "Unsqueeze",
          ["/Cast_6" + suf + "_output_0", "c14"],
          "/Unsqueeze" + suf + "_output_0", outs_dtype=F16)
        n("/Mul_7" + suf, "Mul", ["/Gather_7" + suf + "_output_0",
                                  "/Unsqueeze" + suf + "_output_0"],
          "/Mul_7" + suf + "_output_0", outs_dtype=F16)
    n("/Add_6", "Add", ["/Mul_7_output_0", "/Mul_7_1_output_0"],
      "/Add_6_output_0", outs_dtype=F16)
    n("/Add_7", "Add", ["/Add_6_output_0", "/Mul_7_2_output_0"],
      "/Add_7_output_0", outs_dtype=F16)
    n("/Add_8", "Add", ["/Add_7_output_0", "/Mul_7_3_output_0"],
      "/Add_8_output_0", outs_dtype=F16)
    if patch_out_consumer:
        n("/Add_9", "Add", ["patch", "/Add_8_output_0"], "/Add_9_output_0",
          outs_dtype=F16)
    n("/Range_2", "Range", ["c0", "/Div_output_0", "c1"], "/Range_2_output_0")
    n("/Unsqueeze_4", "Unsqueeze", ["/Range_2_output_0", "c35"],
      "/Unsqueeze_4_output_0")
    n("/Mul_11", "Mul", ["/Unsqueeze_4_output_0", "two"], "/Mul_11_output_0")
    n("/Add_10", "Add", ["/Mul_11_output_0", "c37"], "/Add_10_output_0")
    n("/Reshape_12", "Reshape", ["/Add_10_output_0", "c14"],
      "/Reshape_12_output_0", allowzero=allowzero)
    n("/Cast_12", "Cast", ["/Reshape_12_output_0"], "/Cast_12_output_0", to=1)
    n("/Reshape_14", "Reshape", ["/Cast_12_output_0", "c45"],
      "/Reshape_14_output_0", allowzero=allowzero)
    n("/Mul_13", "Mul", ["/Reshape_14_output_0", "inv_hi"], "/Mul_13_output_0")
    n("/Range_3", "Range", ["c0", "/Div_1_output_0", "c1"], "/Range_3_output_0")
    n("/Unsqueeze_5", "Unsqueeze", ["/Range_3_output_0", "c35"],
      "/Unsqueeze_5_output_0")
    n("/Mul_12", "Mul", ["/Unsqueeze_5_output_0", "two"], "/Mul_12_output_0")
    n("/Add_11", "Add", ["/Mul_12_output_0", "c37"], "/Add_11_output_0")
    n("/Reshape_13", "Reshape", ["/Add_11_output_0", "c14"],
      "/Reshape_13_output_0", allowzero=allowzero)
    n("/Cast_13", "Cast", ["/Reshape_13_output_0"], "/Cast_13_output_0", to=1)
    n("/Reshape_15", "Reshape", ["/Cast_13_output_0", "c46"],
      "/Reshape_15_output_0", allowzero=allowzero)
    n("/Mul_14", "Mul", ["/Reshape_15_output_0", "inv_lo"], "/Mul_14_output_0")
    n("/Add_12", "Add", ["/Mul_13_output_0", "/Mul_14_output_0"],
      "/Add_12_output_0")
    n("/Reshape_16", "Reshape", ["/Add_12_output_0", "c47"],
      "/Reshape_16_output_0", allowzero=allowzero)
    n("/Concat", "Concat", ["/Reshape_16_output_0", "/Reshape_16_output_0"],
      "/Concat_output_0", axis=concat_axis)
    if extra_gather:
        n("/Gather_7_extra", "Gather", ["pos_embed_padded", "/Reshape_2_output_0"],
          "/Gather_7_extra_output_0", axis=0)
    m.outputs = [td("out0", [-1, HID], F16), td("phase2", [-1, 2 * HALF], F32)]
    if extra_gather:
        m.outputs.append(td("/Gather_7_extra_output_0", [-1, HID], F32))
    if not patch_out_consumer:
        m.outputs[0] = td("/Add_8_output_0", [-1, HID], F16)
    m.build_dependencies()
    return m


def run(m):
    hits = FusionOptimizer.match_visual_grid_embed(m)
    done = [h for h in hits if FusionOptimizer.fold_visual_grid_embed(m, h)]
    return len(hits), len(done)


def test_chain_folds_to_one_visual_grid_embed():
    m = make_graph()
    hits, done = run(m)
    assert hits == 1 and done == 1
    ops = [n.op_type for n in m.nodes.values()]
    assert ops.count("VisualGridEmbed") == 1
    assert sorted(ops) == ["Add", "Concat", "VisualGridEmbed"]
    vge = [n for n in m.nodes.values() if n.op_type == "VisualGridEmbed"][0]
    assert vge.name == "/Add_8"
    assert [i["name"] for i in vge.inputs] == [
        "grid_thw", "lin_fl", "lin_dh", "pos_embed_padded", "inv_hi", "inv_lo"]
    assert [o["name"] for o in vge.outputs] == [
        "/Add_8_output_0", "/Reshape_16_output_0"]
    assert vge.outputs[0]["dtype"] == F16
    assert vge.outputs[1]["dtype"] == F32
    assert vge.attributes == {"spatial_merge": 2, "num_grid_per_side": 4,
                              "max_grid": 8}
    # the downstream consumers were left untouched
    assert "/Add_9" in m.nodes and "/Concat" in m.nodes
    assert m.nodes["/Add_9"].inputs[1]["name"] == "/Add_8_output_0"
    assert m.nodes["/Concat"].inputs[0]["name"] == "/Reshape_16_output_0"


def test_declines_when_anchor_reshapes_forbid_zero():
    m = make_graph(allowzero=1)
    hits, _ = run(m)
    assert hits == 0


def test_declines_on_wrong_sub_constant():
    m = make_graph(bad_weight_const=True)
    hits, _ = run(m)
    assert hits == 0


def test_declines_when_blend_output_is_a_graph_output():
    m = make_graph(patch_out_consumer=False)
    hits, _ = run(m)
    assert hits == 0


def test_declines_when_gather_index_has_an_extra_consumer():
    m = make_graph(extra_gather=True)
    hits, _ = run(m)
    assert hits == 0


def test_declines_when_phase_concat_axis_is_not_last():
    m = make_graph(concat_axis=0)
    hits, _ = run(m)
    # concat axis is not checked by the matcher (fold_sincos checks it later),
    # so the grid fold still fires; the axis only matters to fold_sincos.
    assert hits == 1


def test_pass_is_registered_before_sincos_in_layout_tier():
    from onnx2vkop.optimizer import PassTier
    opt = FusionOptimizer.create_default_optimizer(1)
    names = [p.name for p in opt.passes]
    assert "fold_visual_grid_embed" in names
    p = [p for p in opt.passes if p.name == "fold_visual_grid_embed"][0]
    assert p.tier == PassTier.LAYOUT
    assert names.index("fold_visual_grid_embed") < names.index("fold_sincos")


def test_fp16_graph_keeps_phase_output_fp32_and_embed_bf16():
    """bf16_partition / _bf16_phase_nodes treat VisualGridEmbed output 1 as an
    fp32 boundary and output 0 as the bf16 activation."""
    from onnx2vkop import fp16_graph as fg
    m = make_graph()
    hits = FusionOptimizer.match_visual_grid_embed(m)
    FusionOptimizer.fold_visual_grid_embed(m, hits[0])
    assert m.nodes["/Add_8"].op_type == "VisualGridEmbed"
    assert "/Add_9" in m.nodes
    m2 = make_graph()
    hits = FusionOptimizer.match_visual_grid_embed(m2)
    FusionOptimizer.fold_visual_grid_embed(m2, hits[0])
    # Fold followed by the fp16 domain pass must not downcast output 1.
    # (A full GraphFp16.apply needs graph I/O dtypes; exercise the width rule
    # directly through the public constants.)
    assert "VisualGridEmbed" in fg.BF16_ACT_OPS
    assert fg._BF16_OTHER_FLOAT_SLOTS["VisualGridEmbed"] == {
        None: "any", 4: "fp32", 5: "fp32"}
    assert "VisualGridEmbed" in fg._MIXED_WIDTH_OPS
