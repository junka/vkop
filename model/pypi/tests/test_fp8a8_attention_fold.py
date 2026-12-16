"""Folding fp8 Q/DQ pairs into an Attention's Q, K and V (fp8a8 attention).

The sibling of test_fp8a8_activation_fold.py, for the attention half of the
route. ops/Attention.hpp has no fallback for an E4M3 Q/K/V either -- when the
operands are fp8 bytes the route must be the fp8 cooperative-matrix flash
module or execute() throws -- so the converter has to ship a graph whose
attention already satisfies every gate in flash_route() / flash_pipeline()
before it re-points Q/K/V at their QuantizeLinear outputs.

The gate that most needs pinning is the one this pass adds on top of the
MatMul fold: E4M3 ONLY. matmul_coop_fp8.comp has an -DFP8_E5M2 build; the
attention kernel is written for floate4m3_t alone, so an E5M2 pair that the
MatMul fold happily takes must be left alone here. Folding it would ship a
graph the runtime throws on at the first prompt.

The scale assertions are load-bearing the same way they are for the MatMul
fold, but split three ways: the kernel reads the score factor from
``pc.scale = scale * q_scale * k_scale`` and V's from ``pc.cache_scale``, so a
dropped or swapped attribute is off by a factor, not merely a little wrong.
"""
import contextlib
import io

import numpy as np
import pytest
from onnx import TensorProto, numpy_helper

from onnx2vkop.dag import DAGBasedModel, Node
from onnx2vkop.fp8_attention import Fp8A8AttentionFold

Q_SCALE = 0.25   # all exact in float32, so the attribute text is stable
K_SCALE = 0.5
V_SCALE = 2.0
E4M3 = TensorProto.FLOAT8E4M3FN
E5M2 = TensorProto.FLOAT8E5M2


def ref(name, shape, dtype=None):
    d = {"name": name, "shape": list(shape)}
    if dtype is not None:
        d["dtype"] = dtype
    return d


def qdq(mx, prefix, shape, scale, elem=E4M3):
    """Add scale -> QuantizeLinear -> DequantizeLinear for one operand and
    return the DQ output's name. The Q/DQ scale pair is the symmetric
    per-tensor form the kernel's epilogue can represent."""
    s = f"{prefix}_s"
    mx.initializers[s] = numpy_helper.from_array(
        np.array(scale, np.float32), s)
    mx.initializers[f"{prefix}_zp"] = numpy_helper.from_array(
        np.array(0, np.uint8).view(np.int8), f"{prefix}_zp")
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
    elem=E4M3,
    q_scale=Q_SCALE,
    k_scale=K_SCALE,
    v_scale=V_SCALE,
    k_nonzero_zp=False,
    k_per_channel=False,
    dtype_mismatch=False,
    attrs=None,
    with_mask=False,
    dq_scale_override=None,
):
    mx = DAGBasedModel()
    q = qdq(mx, "q", (b, h, s, d), q_scale, elem)
    k = qdq(mx, "k", (b, hkv, kv, d), k_scale, elem)
    v = qdq(mx, "v", (b, hkv, kv, d), v_scale,
            E5M2 if dtype_mismatch else elem)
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

    inputs = [ref(q, (b, h, s, d)), ref(k, (b, hkv, kv, d)),
              ref(v, (b, hkv, kv, d))]
    if with_mask:
        inputs.append(ref("mask", (b, 1, s, kv), TensorProto.FLOAT16))
    a = {"num_heads": h, "num_kv_heads": hkv}
    if attrs:
        a.update(attrs)
    mx.nodes["attn"] = Node("Attention", "attn", a, inputs,
                            [ref("y", (b, s, h, d), out_dtype)])
    mx.build_dependencies()
    return mx


def fold(mx):
    with contextlib.redirect_stdout(io.StringIO()):
        return Fp8A8AttentionFold.fold(mx)


def test_folds_qkv_and_records_three_scales():
    mx = build()
    assert fold(mx) == 1

    attn = mx.nodes["attn"]
    assert [i["name"] for i in attn.inputs] == [
        "q_q_out", "k_q_out", "v_q_out"]
    assert all(i["dtype"] == E4M3 for i in attn.inputs)
    # The kernel computes scores * q_scale * k_scale and O * v_scale; a
    # dropped attribute is off by that factor.
    assert float(attn.attributes["q_scale"]) == pytest.approx(Q_SCALE)
    assert float(attn.attributes["k_scale"]) == pytest.approx(K_SCALE)
    assert float(attn.attributes["v_scale"]) == pytest.approx(V_SCALE)
    # The DQs are dead and pruned; the Qs stay (they produce the bytes).
    assert "q_dq" not in mx.nodes and "k_dq" not in mx.nodes
    assert "v_dq" not in mx.nodes
    assert "q_q" in mx.nodes and "k_q" in mx.nodes and "v_q" in mx.nodes


def test_scales_are_independent_per_operand():
    # Not "one activation scale": Q, K and V are three separate tensors with
    # three separate grids, and swapping two would still typecheck.
    mx = build(q_scale=0.125, k_scale=0.75, v_scale=3.5)
    assert fold(mx) == 1
    a = mx.nodes["attn"].attributes
    assert (float(a["q_scale"]), float(a["k_scale"]), float(a["v_scale"])) == (
        pytest.approx(0.125), pytest.approx(0.75), pytest.approx(3.5))


def test_e5m2_is_refused_though_the_matmul_fold_takes_it():
    """The attention kernel is E4M3-only (floate4m3_t, no -DFP8_E5M2 build),
    so an E5M2 Q/K/V must not fold even though Fp8A8ActivationFold accepts
    E5M2 weights."""
    mx = build(elem=E5M2)
    assert fold(mx) == 0
    assert mx.nodes["attn"].inputs[0]["name"] == "q_dq_out"
    assert "q_scale" not in mx.nodes["attn"].attributes


def test_mixed_fp8_formats_are_refused():
    # Q/K E4M3 but V E5M2: one module build, one operand grid in the kernel.
    mx = build(dtype_mismatch=True)
    assert fold(mx) == 0


def test_nonzero_zero_point_is_refused():
    mx = build(k_nonzero_zp=True)
    assert fold(mx) == 0


def test_per_channel_scale_is_refused():
    # One dequant factor for the whole operand; a per-head table has no
    # representation in the kernel's epilogue.
    mx = build(k_per_channel=True)
    assert fold(mx) == 0


def test_mismatched_q_and_dq_scale_is_refused():
    mx = build(dq_scale_override=Q_SCALE * 2)
    assert fold(mx) == 0


@pytest.mark.parametrize("d", [32, 64, 96, 128])
def test_head_dims_the_kernel_is_built_for_fold(d):
    assert fold(build(d=d)) == 1


@pytest.mark.parametrize("d", [16, 48, 80, 160, 256])
def test_other_head_dims_are_refused(d):
    # The kernel walks D in 32-element blocks and its P.V consumes a whole
    # BC = 32 tile, and it is capped at the <= 128 envelope.
    mx = build(d=d)
    assert fold(mx) == 0
    assert mx.nodes["attn"].inputs[0]["name"] == "q_dq_out"


def test_symbolic_head_dim_is_refused():
    # -1/0 is "unknown", not proof, and the runtime gate is the same
    # expression; folding on a guess would ship a node the runtime throws on.
    mx = build()
    for i in range(3):
        mx.nodes["attn"].inputs[i]["shape"][-1] = -1
    assert fold(mx) == 0


def test_kv_cache_is_refused():
    # The fp8 kernel has no cache path at all.
    mx = build(attrs={"has_cache": 1})
    assert fold(mx) == 0


@pytest.mark.parametrize("attr", ["seq_major", "v_component",
                                 "h3_self_attention"])
def test_non_native_layouts_are_refused(attr):
    # Each re-points the op at a different addressing scheme; the fp8 kernel
    # stages the native [B,H,S,D] one.
    mx = build(attrs={attr: 1})
    assert fold(mx) == 0


def test_the_mask_stays_at_the_activation_width():
    # The additive bias spans 0 .. -65504 and cannot be E4M3, so it keeps its
    # own dtype and its own (unfolded) producer.
    mx = build(with_mask=True)
    assert fold(mx) == 1
    attn = mx.nodes["attn"]
    assert len(attn.inputs) == 4
    assert attn.inputs[3]["name"] == "mask"
    assert attn.inputs[3]["dtype"] == TensorProto.FLOAT16


def test_bf16_output_folds():
    mx = build(out_dtype=TensorProto.BFLOAT16)
    assert fold(mx) == 1


def test_fp32_output_is_refused():
    # The kernel packs a 16-bit activation; Y is uint16 storage either way.
    mx = build(out_dtype=TensorProto.FLOAT)
    assert fold(mx) == 0


def test_looks_through_fp16_cast_and_moves_it_to_the_bytes():
    mx = build()
    # insert Casts between each DQ and the attention, as the fp16 domain pass
    # leaves them
    for p in ("q", "k", "v"):
        mx.nodes[f"{p}_cast"] = Node(
            "Cast", f"{p}_cast", {"to": TensorProto.FLOAT16},
            [ref(f"{p}_dq_out", (1, 4, 64, 64))],
            [ref(f"{p}_cast_out", (1, 4, 64, 64), TensorProto.FLOAT16)],
        )
        mx.nodes["attn"].inputs[{"q": 0, "k": 1, "v": 2}[p]] = ref(
            f"{p}_cast_out", (1, 4, 64, 64))
    mx.build_dependencies()

    assert fold(mx) == 1
    assert [i["name"] for i in mx.nodes["attn"].inputs] == [
        "q_q_out", "k_q_out", "v_q_out"]
    for p in ("q", "k", "v"):
        assert f"{p}_cast" not in mx.nodes
        assert f"{p}_dq" not in mx.nodes


def test_a_non_fp8_attention_is_untouched():
    mx = DAGBasedModel()
    mx.nodes["attn"] = Node(
        "Attention", "attn", {"num_heads": 4, "num_kv_heads": 4},
        [ref("q", (1, 4, 64, 64), TensorProto.FLOAT16),
         ref("k", (1, 4, 64, 64), TensorProto.FLOAT16),
         ref("v", (1, 4, 64, 64), TensorProto.FLOAT16)],
        [ref("y", (1, 64, 4, 64), TensorProto.FLOAT16)],
    )
    mx.build_dependencies()
    before = [i["name"] for i in mx.nodes["attn"].inputs]
    assert fold(mx) == 0
    assert [i["name"] for i in mx.nodes["attn"].inputs] == before
    assert "q_scale" not in mx.nodes["attn"].attributes


def test_an_already_folded_attention_is_not_folded_again():
    mx = build()
    assert fold(mx) == 1
    attrs = dict(mx.nodes["attn"].attributes)
    assert fold(mx) == 0
    assert mx.nodes["attn"].attributes == attrs


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
