"""Folding int8 Q/DQ pairs into an Attention's Q, K and V (w8a8 attention).

The sibling of test_fp8a8_attention_fold.py. ``I8AttentionFold`` lives in the
same module and shares its walker, so most of the interesting behaviour is
already pinned there; what this file adds is the part where the two DIFFER,
because those are the ways a shared body can go wrong silently:

  * the accepted element type (INT8, not FLOAT8E4M3FN). The two folds run back
    to back inside one ``--w8a8`` guard, so a shared test that accepted either
    would fold the same node twice and record the wrong grid;
  * UINT8 is declined even though it is a byte quantization type: the grid is
    [0,255], not symmetric, and the SINT8 MMA has no zero-point term;
  * which log tag a run reports under, so a conversion log says which route it
    took (``[w8a8]`` vs ``[fp8a8]``) -- they are different kernels and a user
    debugging accuracy needs to know which one shipped.

The scale assertions are load-bearing for the same reason as fp8's: the kernel
reads the score factor from ``pc.scale = scale * q_scale * k_scale`` and V's
from ``pc.cache_scale``, so a dropped or swapped attribute is off by a factor.
"""
import contextlib
import io

import numpy as np
import pytest
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.fp8_attention import (Fp8A8AttentionFold, I8AttentionFold,
                                     _ByteAttentionFold)

Q_SCALE = 0.25   # all exact in float32, so the attribute text is stable
K_SCALE = 0.5
V_SCALE = 2.0
I8 = TensorProto.INT8
U8 = TensorProto.UINT8
E4M3 = TensorProto.FLOAT8E4M3FN


def ref(name, shape, dtype=None):
    d = {"name": name, "shape": list(shape)}
    if dtype is not None:
        d["dtype"] = dtype
    return d


def qdq(mx, prefix, shape, scale, elem=I8):
    """Add scale -> QuantizeLinear -> DequantizeLinear for one operand and
    return the DQ output's name. The zero point is a genuine symmetric 0 (the
    kernel applies no zero-point term)."""
    s = f"{prefix}_s"
    mx.initializers[s] = numpy_helper.from_array(
        np.array(scale, np.float32), s)
    zp = np.array(0, np.uint8).view(np.int8) if elem == I8 else \
        np.array(0, np.uint8)
    mx.initializers[f"{prefix}_zp"] = numpy_helper.from_array(
        zp, f"{prefix}_zp")
    mx.initializers[f"{prefix}_zp"].data_type = elem
    mx.nodes[f"{prefix}_q"] = Node(
        "QuantizeLinear", f"{prefix}_q", {},
        [ref(f"{prefix}_in", shape), ref(s, ()), ref(f"{prefix}_zp", ())],
        [ref(f"{prefix}_q_out", shape, elem)],
    )
    mx.nodes[f"{prefix}_dq"] = Node(
        "DequantizeLinear", f"{prefix}_dq", {},
        [ref(f"{prefix}_q_out", shape), ref(s, ()), ref(f"{prefix}_zp", ())],
        [ref(f"{prefix}_dq_out", shape, TensorProto.FLOAT16)],
    )
    return f"{prefix}_dq_out"


def build(
    *,
    b=1,
    h=4,
    hkv=4,
    s=64,
    kv=64,
    d=64,
    out_dtype=TensorProto.FLOAT16,
    elem=I8,
    q_scale=Q_SCALE,
    k_scale=K_SCALE,
    v_scale=V_SCALE,
    v_elem=None,
    k_nonzero_zp=False,
    k_per_channel=False,
    attrs=None,
    with_mask=False,
    dq_scale_override=None,
    with_view=False,
):
    mx = DAGBasedModel()
    q = qdq(mx, "q", (b, h, s, d), q_scale, elem)
    k = qdq(mx, "k", (b, hkv, kv, d), k_scale, elem)
    v = qdq(mx, "v", (b, hkv, kv, d), v_scale,
            elem if v_elem is None else v_elem)
    if k_nonzero_zp:
        mx.initializers["k_zp"] = numpy_helper.from_array(
            np.array(3, np.uint8).view(np.int8), "k_zp")
        mx.initializers["k_zp"].data_type = elem
        mx.nodes["k_q"].inputs[2] = ref("k_zp", ())
        mx.nodes["k_dq"].inputs[2] = ref("k_zp", ())
    if k_per_channel:
        mx.initializers["k_s"] = numpy_helper.from_array(
            np.full((hkv,), k_scale, np.float32), "k_s")
        mx.nodes["k_q"].inputs[1] = ref("k_s", (hkv,))
        mx.nodes["k_dq"].inputs[1] = ref("k_s", (hkv,))
    if dq_scale_override is not None:
        mx.initializers["q_s_dq"] = numpy_helper.from_array(
            np.array(dq_scale_override, np.float32), "q_s_dq")
        mx.nodes["q_dq"].inputs[1] = ref("q_s_dq", ())

    qin = ref(q, (b, h, s, d))
    if with_view:
        # A pure shape view between the pair and the consumer: the pair moves
        # in front of it and the view keeps aliasing bytes (ops/Reshape.hpp's
        # int8 branch is a view). It must preserve RANK: the gate reads
        # head_dim off a 4-D Q, so a view that flattens to 3-D is declined
        # (see test_a_rank_changing_view_is_declined).
        mx.nodes["q_view"] = Node(
            "Reshape", "q_view", {},
            [ref(q, (b, h, s, d)), ref("q_shape", (1,))],
            [ref("q_view_out", (b, h, s, d), elem)],
        )
        mx.initializers["q_shape"] = numpy_helper.from_array(
            np.array([b, h, s, d], np.int64), "q_shape")
        qin = ref("q_view_out", (b, h, s, d), elem)

    inputs = [qin, ref(k, (b, hkv, kv, d)), ref(v, (b, hkv, kv, d))]
    if with_mask:
        inputs.append(ref("mask", (b, 1, s, kv), TensorProto.FLOAT16))
    a = {"num_heads": h, "num_kv_heads": hkv}
    if attrs:
        a.update(attrs)
    mx.nodes["attn"] = Node("Attention", "attn", a, inputs,
                            [ref("y", (b, s, h, d), out_dtype)])
    mx.build_dependencies()
    return mx


def fold(mx, cls=I8AttentionFold):
    with contextlib.redirect_stdout(io.StringIO()):
        return cls.fold(mx)


# ---- the positive case -----------------------------------------------------

def test_folds_qkv_and_records_three_scales():
    mx = build()
    assert fold(mx) == 1

    attn = mx.nodes["attn"]
    assert [i["name"] for i in attn.inputs] == [
        "q_q_out", "k_q_out", "v_q_out"]
    assert all(i["dtype"] == I8 for i in attn.inputs)
    assert float(attn.attributes["q_scale"]) == pytest.approx(Q_SCALE)
    assert float(attn.attributes["k_scale"]) == pytest.approx(K_SCALE)
    # V's is separate: it multiplies the PV product, not the scores.
    assert float(attn.attributes["v_scale"]) == pytest.approx(V_SCALE)


def test_the_dequantize_and_cast_become_dead_and_are_pruned():
    mx = build()
    fold(mx)
    for prefix in ("q", "k", "v"):
        assert f"{prefix}_dq" not in mx.nodes


def test_a_shape_view_stays_and_now_aliases_bytes():
    mx = build(with_view=True)
    assert fold(mx) == 1
    assert "q_view" in mx.nodes
    view = mx.nodes["q_view"]
    assert view.inputs[0]["name"] == "q_q_out"
    assert view.outputs[0]["dtype"] == I8
    assert mx.nodes["attn"].inputs[0]["name"] == "q_view_out"


# ---- element-type gates: the part this file exists for ---------------------

def test_fp8_operands_are_not_folded_by_the_int8_pass():
    """The two folds run back to back inside one --w8a8 guard. If the int8 pass
    accepted E4M3 it would re-point an already-folded node at the same tensor
    and record the SAME scale twice, which is harmless -- but it would also
    stamp a route whose kernel is not compiled for E4M3. Disjointness is what
    makes the guard order-independent."""
    mx = build(elem=E4M3)
    assert fold(mx, I8AttentionFold) == 0
    assert mx.nodes["attn"].inputs[0]["name"] == "q_dq_out"


def test_int8_operands_are_not_folded_by_the_fp8_pass():
    mx = build(elem=I8)
    assert fold(mx, Fp8A8AttentionFold) == 0
    assert mx.nodes["attn"].inputs[0]["name"] == "q_dq_out"


def test_uint8_is_declined():
    """[0,255] is not a symmetric grid, and the SINT8 MMA has no zero-point
    term -- folding it would compute with a grid that is off by half a range."""
    mx = build(elem=U8)
    assert fold(mx) == 0


def test_a_mixed_grid_is_declined():
    """V on a different element type: one module build reads one operand
    contract, so the three must agree."""
    mx = build(v_elem=E4M3)
    assert fold(mx) == 0


# ---- the same gates as fp8, pinned here too (they share a body) -------------

def test_a_nonzero_zero_point_is_declined():
    mx = build(k_nonzero_zp=True)
    assert fold(mx) == 0


def test_a_per_channel_scale_is_declined():
    mx = build(k_per_channel=True)
    assert fold(mx) == 0


def test_a_q_dq_scale_mismatch_is_declined():
    mx = build(dq_scale_override=Q_SCALE * 2.0)
    assert fold(mx) == 0


@pytest.mark.parametrize("d", [32, 64, 96, 128])
def test_the_head_dim_envelope_is_accepted(d):
    mx = build(d=d)
    assert fold(mx) == 1


def test_a_rank_changing_view_is_declined():
    """head_dim is Q's last axis on a 4-D tensor. A view that flattens Q to
    another rank is not folded: the shape is not proof of an admissible
    head_dim, and the runtime gate is this same expression."""
    mx = build()
    mx.nodes["q_flat"] = Node(
        "Reshape", "q_flat", {},
        [ref("q_dq_out", (1, 4, 64, 64)), ref("q_shape", (1,))],
        [ref("q_flat_out", (1, 64, 256), I8)],
    )
    mx.initializers["q_shape"] = numpy_helper.from_array(
        np.array([1, 64, 256], np.int64), "q_shape")
    mx.nodes["attn"].inputs[0] = ref("q_flat_out", (1, 64, 256), I8)
    mx.build_dependencies()
    assert fold(mx) == 0


@pytest.mark.parametrize("d", [16, 48, 160, 256])
def test_other_head_dims_are_declined(d):
    mx = build(d=d)
    assert fold(mx) == 0


def test_a_kv_cache_is_declined():
    mx = build(attrs={"has_cache": 1})
    assert fold(mx) == 0


@pytest.mark.parametrize("attr", ["seq_major", "v_component",
                                  "h3_self_attention"])
def test_a_non_native_layout_is_declined(attr):
    mx = build(attrs={attr: 1})
    assert fold(mx) == 0


@pytest.mark.parametrize("out", [TensorProto.FLOAT, TensorProto.INT8])
def test_a_non_16_bit_output_is_declined(out):
    mx = build(out_dtype=out)
    assert fold(mx) == 0


def test_a_mask_beside_byte_operands_is_fine():
    """The mask keeps the activation width by design: an additive bias spans
    0 .. -65504 and cannot live on a 1/127 grid."""
    mx = build(with_mask=True)
    assert fold(mx) == 1
    assert mx.nodes["attn"].inputs[3]["name"] == "mask"


def test_already_folded_is_left_alone():
    mx = build()
    assert fold(mx) == 1
    assert fold(mx) == 0


def test_a_second_unfolded_attention_folds_in_the_same_pass():
    mx = build()
    attn2 = Node("Attention", "attn2", dict(mx.nodes["attn"].attributes),
                 [dict(i) for i in mx.nodes["attn"].inputs],
                 [ref("y2", (1, 64, 4, 64), TensorProto.FLOAT16)])
    mx.nodes["attn2"] = attn2
    mx.build_dependencies()
    # Two consumers of one shared Q/K/V: the walker requires the pair's output
    # to have ONE dependent, so a shared DQ is why this is worth pinning --
    # both nodes still see their own Q/DQ chain here, and both fold.
    assert fold(mx) == 2
    assert mx.nodes["attn2"].inputs[0]["dtype"] == I8


# ---- logging ---------------------------------------------------------------

def test_the_log_tag_names_the_route():
    """A conversion log has to say WHICH route shipped: they are different
    kernels with different accuracy, and a user chasing a regression reads
    this line."""
    mx = build()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        I8AttentionFold.fold(mx)
    out = buf.getvalue()
    assert "[w8a8]" in out and "int8 (SINT8)" in out
    assert "[fp8a8]" not in out


def test_the_fp8_tag_still_says_fp8():
    mx = build(elem=E4M3)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        Fp8A8AttentionFold.fold(mx)
    out = buf.getvalue()
    assert "[fp8a8]" in out and "fp8 (E4M3)" in out
    assert "[w8a8]" not in out


def test_the_shared_base_symbol_is_not_instantiable_as_a_route():
    """`_ByteAttentionFold` is the body, not a route: an empty ELEMS means it
    folds nothing, so an accidental import of the base class cannot silently
    accept a graph."""
    assert _ByteAttentionFold.ELEMS == ()
    mx = build()
    assert fold(mx, _ByteAttentionFold) == 0
