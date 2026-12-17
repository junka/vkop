"""Fold byte-operand Q/DQ pairs into an Attention's Q, K and V -- the attention
half of the fp8a8 and w8a8 routes.

Two classes live here, ``Fp8A8AttentionFold`` (E4M3) and ``I8AttentionFold``
(SINT8), because they share every gate and differ only in which element type
they accept and which archive key the runtime resolves. The walker, the
zero-point/scale checks and the re-pointing are one implementation.

The sibling of ``Fp8A8ActivationFold``, which does the same for a MatMul's A.
Both exist for one reason: an fp8 operand has NO float fallback at run time.
``ops/Matmul.hpp`` and ``ops/Attention.hpp`` both throw when they are handed
E4M3 bytes on a route that cannot read them, rather than reinterpreting the
bytes as halves, so the converter has to ship a graph whose consumer already
satisfies every gate of the kernel before it re-points the operand -- a graph
folded without them is a model that loads and then dies on the first dispatch.

This pass lives in its own module rather than beside ``Fp8A8ActivationFold``
in optimizer.py for a mundane reason: optimizer.py is being concurrently
refactored, and a class added to it keeps getting lost. Nothing here depends
on optimizer.py beyond two helpers that are passed in, so the module stands on
its own and ``converter.py`` imports it directly.

The kernel is ``shaders/buffer/attention_flash_fp8_coop.comp`` (route
``flash_fp8_coop``): Q, K and V are one E4M3 byte per element, Q.K^T and P.V
both run on the 16x16x32 fp8 cooperative matrix, and the additive mask stays
at the activation width (it spans 0 .. -65504 and cannot be E4M3).

What it costs, measured: an fp64-vs-E4M3 simulation and a device probe both
put the max relative element error at 5e-2 .. 1.2e-1 with cosine >= 0.9988,
against 3e-3 .. 6e-3 for the bf16 control. Q alone is 6.6e-2, K alone 6.2e-2,
V alone 4.9e-2, all three 1.26e-1, and quantizing P adds 1.8-3.8% on top. That
is a generation-quality budget rather than a perplexity one, which is why the
pass rides the same ``--w8a8`` switch as the MatMul fold instead of being
automatic.

Gates, all checked here because the runtime has no fallback. Mirrored from
``flash_route()`` / ``flash_pipeline()`` in ops/Attention.hpp:

  * symmetric per-tensor scale, zero_point == 0 (the kernel has no
    zero-point term), and Q's and DQ's scales must agree;
  * E4M3 only. The kernel is written for ``floate4m3_t`` alone -- there is no
    E5M2 build of it, unlike matmul_coop_fp8.comp -- so an E5M2 pair is left
    alone even though the MatMul fold accepts one;
  * head_dim % 32 == 0 and head_dim <= 128 (the kernel walks D in 32-element
    blocks and its P.V consumes a whole BC = 32 tile as one A fragment);
  * no KV cache: the kernel has no cache path at all;
  * the native [B,H,S,D] addressing the fusion produced -- no seq_major, no
    v_component, no h3_self_attention, each of which re-points the op at a
    different layout scheme;
  * fp16 or bf16 Y (the kernel packs a 16-bit activation).

The scales travel as ``q_scale`` / ``k_scale`` / ``v_scale`` and the runtime
folds them into the score scale and the output:
``pc.scale = scale * q_scale * k_scale`` and ``pc.cache_scale = v_scale``
(see the fp8 binding block in ops/Attention.hpp). q_scale and k_scale commute
into one factor because Q.K^T is linear in each; v_scale is separate because
it multiplies the PV product, not the scores.
"""
import numpy as np
from onnx import TensorProto, numpy_helper

# A pure shape view: byte-preserving alias once the Q/DQ pair moves in front
# of it (ops/Reshape.hpp's int8 branch is a view for a 1-byte element).
SHAPE_VIEWS = frozenset(("Reshape", "Squeeze", "Unsqueeze"))

# The fp8 element type the attention kernel is compiled for. Deliberately
# narrower than Fp8A8ActivationFold's set: matmul_coop_fp8.comp has an
# -DFP8_E5M2 build, the attention kernel does not.
FP8_ELEM = TensorProto.FLOAT8E4M3FN

# Attributes that mean the op addresses its operands some other way than the
# [B,H,S,D] layout the fp8 kernel stages.
NATIVE_LAYOUT_ONLY = ("seq_major", "v_component", "v_combined",
                      "h3_self_attention")

HALF_OUTPUTS = (TensorProto.FLOAT16, TensorProto.BFLOAT16)


def _is_all_zero(init):
    """Every zero_point entry is zero? Read from the proto's own fields,
    because an fp8 zero point cannot be decoded through numpy without an
    optional dependency."""
    if init.raw_data:
        return all(b == 0 for b in init.raw_data)
    for field in ("int32_data", "int64_data", "uint64_data"):
        values = getattr(init, field, None)
        if values:
            return all(int(v) == 0 for v in values)
    # No data at all is not a zero point to assume.
    return False


def _scalar_scale(dag_model, name):
    """One positive finite float value, or None.

    Per-tensor only: the kernel applies one dequant factor to a whole operand,
    so a per-channel scale (one value per head or per token) has no
    representation there."""
    init = dag_model.initializers.get(name)
    if init is None or init.data_type != TensorProto.FLOAT:
        return None
    arr = numpy_helper.to_array(init).astype(np.float64).reshape(-1)
    if arr.size != 1 or not np.all(np.isfinite(arr)):
        return None
    val = float(arr[0])
    return val if val > 0.0 else None


def _find_pair(dag_model, producer, graph_outputs, inp, elems):
    """Walk `inp` up through Casts and pure shape views to its byte Q/DQ pair
    and return what the fold needs to re-point at it, or None.

    `elems` is the set of quantization element types this route accepts (one
    type in practice: the kernel has a single build per route).

    The dict carries ``feed_name`` (the tensor the consumer should read: the
    outermost shape view's output if there were views -- they stay in the graph
    as byte aliases -- else the QuantizeLinear's own output), ``elem``,
    ``scale``, and ``dead`` (the nodes to prune once unused).
    """
    absorbed = []
    upstream = producer.get(inp.get("name"))
    while upstream is not None and len(upstream.dependents) == 1:
        if len(upstream.outputs) != 1 or not upstream.inputs:
            break
        if upstream.outputs[0].get("name") in graph_outputs:
            break
        if upstream.op_type in SHAPE_VIEWS:
            absorbed.append(upstream)
        elif upstream.op_type == "Cast":
            # The DQ's output crossing into the model's float domain. A bf16
            # activation graph casts to BFLOAT16; both are byte-preserving
            # aliases once the pair moves in front of them.
            if int(upstream.attributes.get("to", -1)) not in HALF_OUTPUTS:
                break
            absorbed.append(upstream)
        else:
            break
        upstream = producer.get(upstream.inputs[0].get("name"))
    dq = upstream
    if dq is None or dq.op_type != "DequantizeLinear" or len(dq.inputs) < 2:
        return None
    q = producer.get(dq.inputs[0].get("name"))
    if q is None or q.op_type != "QuantizeLinear" or len(q.inputs) < 2:
        return None
    if not q.outputs:
        return None
    elem = int(q.outputs[0].get("dtype", -1))
    if elem == -1:
        # An untyped graph: the DQ's own value is what matters, and the pair's
        # element kind is only ever read back here, so assume the sole type the
        # route serves. (A node this pass cannot type is one it cannot fold.)
        elem = next(iter(elems))
    if elem not in elems:
        return None
    # The zero point must exist and be zero: the kernel applies no zero-point
    # term, so a non-symmetric grid would be silently wrong.
    for half in (q, dq):
        if len(half.inputs) > 2:
            zp = dag_model.initializers.get(half.inputs[2].get("name"))
            if zp is None or not _is_all_zero(zp):
                return None
    # Per-tensor scale, and both halves must agree.
    scale = _scalar_scale(dag_model, q.inputs[1].get("name"))
    if scale is None:
        return None
    if _scalar_scale(dag_model, dq.inputs[1].get("name")) != scale:
        return None

    views = [n for n in absorbed if n.op_type in SHAPE_VIEWS]
    casts = [n for n in absorbed if n.op_type == "Cast"]
    q_out = q.outputs[0]
    feed = {
        "name": q_out["name"],
        "shape": list(q_out.get("shape") or inp.get("shape") or []),
        "dtype": elem,
        "value_dynamic": inp.get("value_dynamic", False),
    }
    for i, view in enumerate(views):
        src = views[i + 1].outputs[0] if i + 1 < len(views) else feed
        view.inputs[0] = dict(src)
        view.inputs[0]["dtype"] = elem
        view.outputs[0]["dtype"] = elem
    feed_name = views[0].outputs[0]["name"] if views else q_out["name"]
    return {
        "feed_name": feed_name,
        "elem": elem,
        "scale": scale,
        # The DQ and any Cast are dead: nothing reads the float side any more.
        # A shape view stays -- it is the tensor the node now names.
        "dead": [dq] + casts,
    }


class _ByteAttentionFold:
    """The shared body: every gate except "which element type", which the
    subclass names. See Fp8A8AttentionFold / I8AttentionFold."""

    # The quantization element types this route accepts. One element in
    # practice -- the kernel has a single build per route -- but a set rather
    # than a value so a future E5M2 build does not need a new class.
    ELEMS = ()
    # For the log lines.
    TAG = ""
    NAME = ""

    @classmethod
    def fold(cls, dag_model) -> int:
        elems = frozenset(cls.ELEMS)
        return cls._fold(dag_model, elems, cls.TAG, cls.NAME)

    @staticmethod
    def _fold(dag_model, elems, tag, name) -> int:
        producer = {}
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
        graph_outputs = {o.get("name")
                         for o in getattr(dag_model, "outputs", [])}

        folded = []
        dead = []
        for node in list(dag_model.nodes.values()):
            if node.op_type != "Attention" or len(node.inputs) < 3:
                continue
            if any(int(node.attributes.get(a, 0) or 0)
                   for a in NATIVE_LAYOUT_ONLY):
                continue
            if int(node.attributes.get("has_cache", 0) or 0):
                continue
            if "q_scale" in node.attributes:
                continue  # already folded
            out_dtype = (int(node.outputs[0].get("dtype", -1))
                         if node.outputs else -1)
            if out_dtype not in HALF_OUTPUTS + (-1,):
                continue

            # head_dim is Q's last axis. A symbolic dim (-1/0) is not proof
            # either way, and the runtime gate is this same expression, so only
            # a concrete in-range value is folded.
            q_shape = [int(d) for d in (node.inputs[0].get("shape") or [])]
            if len(q_shape) != 4:
                continue
            head_dim = q_shape[-1]
            if head_dim <= 0 or head_dim > 128 or (head_dim % 32) != 0:
                continue

            # Each of Q/K/V must be a byte Q/DQ pair of its own.
            pairs = []
            for slot in range(3):
                found = _find_pair(dag_model, producer, graph_outputs,
                                   node.inputs[slot], elems)
                if found is None:
                    break
                pairs.append(found)
            if len(pairs) != 3:
                continue
            # One module build, one operand grid: all three the same type.
            if len({p["elem"] for p in pairs}) != 1:
                continue
            if pairs[0]["elem"] not in elems:
                continue

            # Re-point Q/K/V at their byte tensors. The mask (input 3) and the
            # cache are untouched: the mask keeps the activation width by
            # design, and a cache was refused above.
            for slot, found in enumerate(pairs):
                old = node.inputs[slot]
                node.inputs[slot] = {
                    "name": found["feed_name"],
                    "shape": list(old.get("shape") or []),
                    "dtype": found["elem"],
                    "value_dynamic": old.get("value_dynamic", False),
                }
                dead.extend(found["dead"])
            node.attributes["q_scale"] = format(pairs[0]["scale"], ".9g")
            node.attributes["k_scale"] = format(pairs[1]["scale"], ".9g")
            node.attributes["v_scale"] = format(pairs[2]["scale"], ".9g")
            folded.append((node.name, head_dim, pairs[0]["scale"],
                           pairs[1]["scale"], pairs[2]["scale"]))

        if not folded:
            print(f"[{tag}] no Attention satisfied the {name} Q/K/V gates "
                  f"(all three of Q/K/V on a symmetric per-tensor Q/DQ pair, "
                  f"head_dim % 32 == 0 and <= 128, no KV cache, native "
                  f"[B,H,S,D] layout, 16-bit Y); the graph is unchanged")
            return 0

        dag_model.build_dependencies()
        for _ in range(4):
            dag_model.build_dependencies()
            removed = False
            for node in dead:
                if (node.name in dag_model.nodes and not node.dependents
                        and node.outputs[0].get("name") not in graph_outputs):
                    dag_model.nodes.pop(node.name, None)
                    removed = True
            if not removed:
                break

        print(f"[{tag}] folded {len(folded)} Attention node(s) to an "
              f"{name} Q/K/V:")
        for n_name, hd, q_s, k_s, v_s in folded:
            print(f"[{tag}]   {n_name}: head_dim={hd}  "
                  f"q/k/v scale={q_s:.9g}/{k_s:.9g}/{v_s:.9g}")
        return len(folded)


class Fp8A8AttentionFold(_ByteAttentionFold):
    """Fold fp8 (E4M3) Q/DQ pairs into an Attention's Q, K and V. See the
    module docstring for the gates and the measured accuracy budget."""

    ELEMS = (TensorProto.FLOAT8E4M3FN,)
    TAG = "fp8a8"
    NAME = "fp8 (E4M3)"


class I8AttentionFold(_ByteAttentionFold):
    """Fold int8 (SINT8) Q/DQ pairs into an Attention's Q, K and V -- the
    attention half of the w8a8 route.

    Identical to the fp8 fold in every gate: the kernel
    (``shaders/buffer/attention_flash_i8_coop.comp``, route ``flash_i8_coop``)
    takes the same bindings, the same three ``q_scale``/``k_scale``/``v_scale``
    attributes and the same head_dim envelope, so the runtime needs no new
    attribute to tell the two apart -- the operands' element kind does that.

    What IS different is the accuracy, and it is the reason this one is
    measured rather than inherited. Q/K/V quantization is the same kind of
    error (SINT8's symmetric 1/127 grid vs E4M3's 6.25 % relative step, both
    about 1 % of full scale on the projections). P is where int8 wins: this
    kernel re-scales P per tile to a 1/127 grid over [0,1] with a per-tile
    absmax, which a line-by-line simulation puts at 1.7-3.0 % max relative
    error at KV 32..1024 -- flat in KV length. A FIXED int8 P grid measures
    60-98 % at the same shapes, because P is all-positive so rint's error does
    not cancel and the bias compounds tile after tile. (The fp8 kernel's
    constant E4M3 grid does not suffer this: its error is relative to each
    value, and softmax normalizes a common factor away.) See the kernel header
    for the ordering rule that keeps the rescale honest.

    ``TensorProto.INT8`` only. A ``UINT8`` grid is NOT folded: it is [0,255],
    not symmetric, and the MMA has no zero-point term. (RTN symmetric weights
    with a zero_point of 0 are folded to INT8 by the weight quantizer, so the
    normal path produces INT8.)
    """

    ELEMS = (TensorProto.INT8,)
    TAG = "w8a8"
    NAME = "int8 (SINT8)"
