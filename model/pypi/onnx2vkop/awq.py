"""AWQ: activation-aware weight quantization.

AWQ (arXiv 2306.00978) does not change the quantization grid — it changes the
*weight*. Before quantizing it rescales each input channel (the K axis of a
MatMul's B weight) by s, and folds 1/s into whatever computes that MatMul's A:

    W' = W · diag(s)        A' = diag(1/s) · A        W'·A' = W·A  (exact)

The product is unchanged, but a channel whose activations are large now lands
on a smaller weight grid, and a channel with a large weight now sees a larger
activation — the quantization error moves to where it costs least. s is chosen
from activation and weight magnitudes:

    s_j = act_amax_j^alpha / w_amax_j^(1-alpha),  normalized to mean 1

This module only computes s and rewrites the graph's weights / norm scales
around it. The int4 or nf4 encode itself is the ordinary symmetric per-group
grid (`quant_format.quantize_w3`), so everything the runtime does afterward — the
[K/group, N] scale table, the packed nibbles, the W4A16 kernel — is unchanged.

Two sources of s:

  * calibration stats (--awq-stats), per-MatMul activation absmax read off a
    few real forwards. This is the paper's recipe at its useful end;
  * a weight-only proxy (`act_amax ≡ 1`), the paper's `w_only` variant. Zero
    setup, weaker signal — it can only see that some input channels carry much
    bigger weights than others.

Where 1/s can be folded (anything else leaves that weight on the plain grid,
reported):

  * a norm weight (RMSNorm / LayerNormalization) reaching the MatMul through
    metadata-only views. Scaling the norm's per-channel weight by 1/s is exact:
    the norm output IS the MatMul's A;
  * a graph input that feeds the MatMul directly: a constant Mul goes in.

Every fold is gated on the exact shape the runtime will hand the kernel. A
fold the graph cannot carry is skipped, never approximated: a weight scaled by
s with no 1/s consumed anywhere is a silent wrong answer, so those weights are
left unscaled instead.
"""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
from onnx import TensorProto, numpy_helper

try:
    from . import quant_format
    from .bf16_weights import bf16_bits_to_fp32, fp32_to_bf16_bits
except ImportError:  # flat-module layout
    import quant_format
    from bf16_weights import bf16_bits_to_fp32, fp32_to_bf16_bits

# Views that do not move data, only reshape it (or re-tag its dtype). Walking
# through one means the tensor the fold lands on carries the same channel
# values the MatMul sees, possibly permuted.
_VIEW_OPS = frozenset(
    {"Reshape", "Transpose", "Squeeze", "Unsqueeze", "Identity", "Flatten",
     "Cast"})

_NORM_OPS = frozenset({"RMSNorm", "LayerNormalization", "LayerNorm"})

# How many K axes the walk will cross before giving up. Real LLM graphs are
# two or three (norm -> view -> MatMul); a longer chain is a structural oddity
# worth skipping rather than unbounded walking.
_MAX_DEPTH = 8

_EPS = 1e-12


# --------------------------------------------------------------------------
# scale search
# --------------------------------------------------------------------------

def _normalize(s):
    """Rescale so the geometric mean is 1: the W·A product is invariant to a
    constant multiplying s, so only the *relative* channel weights matter, and
    keeping s near 1 leaves the norm weight and W in their original range."""
    s = np.asarray(s, dtype=np.float64)
    if s.size == 0:
        return s.astype(np.float32)
    s = np.maximum(s, _EPS)
    return (s / np.exp(np.mean(np.log(s)))).astype(np.float32)


def w_amax(w):
    """Per-input-channel (K row) weight absmax of a [K, N] weight."""
    return np.maximum(np.max(np.abs(np.asarray(w, dtype=np.float32)), axis=1),
                      _EPS)


def _conv_quant_error(w, scaled, s, fmt, layout, groups):
    """Mean output-side squared error of quantizing a scaled Conv or
    ConvTranspose weight on its real per-output-channel grid.

    `w` and `scaled` have the stored layout; `s` is the per-input-channel
    scale. The error is divided by the input-channel scale the way the model
    sees it (activation carries 1/s), matching `_group_error`'s objective.
    """
    w = np.asarray(w, dtype=np.float32)
    scaled = np.asarray(scaled, dtype=np.float32)
    s = np.asarray(s, dtype=np.float32).reshape(-1)
    if layout == "conv":
        # [OC, ICG, *K] with groups splitting OC into group-major blocks:
        # view [G, OCG, ICG, *K] so the input-channel scale aligns with ICG.
        oc, icg = w.shape[0], w.shape[1]
        if oc % groups or s.size != icg * groups:
            return None
        ocg = oc // groups
        v = scaled.reshape((groups, ocg, icg) + w.shape[2:])
        amax = np.max(np.abs(v), axis=(2,) + tuple(range(3, v.ndim)),
                      keepdims=True)
        s_b = s.reshape((groups, 1, icg) + (1,) * (w.ndim - 2))
    else:
        # [IC, OCG, *K] with groups splitting IC into group-major blocks:
        # view [G, ICG, OCG, *K] so the input-channel scale aligns with ICG
        # and the output-channel reduce axes are (1,) + spatial.
        ic = w.shape[0]
        if ic % groups or s.size != ic:
            return None
        icg = ic // groups
        v = scaled.reshape((groups, icg) + w.shape[1:])
        amax = np.max(np.abs(v), axis=(1,) + tuple(range(3, v.ndim)),
                      keepdims=True)
        s_b = s.reshape((groups, icg) + (1,) * (w.ndim - 1))
    if fmt == "int8":
        sc = np.where(amax == 0, 1.0, amax / 127.0)
        q = np.clip(np.round(v / sc), -127, 127)
        deq = q * sc
    else:
        mf, eb, mb = quant_format.FP8_FORMATS[fmt]
        sc = np.where(amax == 0, 1.0, amax / mf)
        codes = quant_format.fp8_encode(np.clip(v / sc, -mf, mf), eb, mb)
        lut, _ = quant_format.fp8_lut(eb, mb, mf)
        mag = lut[codes & 0x7F]
        deq = np.where(codes & 0x80, -mag, mag).astype(np.float32) * sc
    err = (deq - v) / s_b
    return err


def _input_channel_amax(w, layout, groups):
    """Per-input-channel weight absmax in activation channel order."""
    w = np.asarray(w, dtype=np.float32)
    if layout == "conv":
        oc, icg = w.shape[0], w.shape[1]
        ocg = oc // groups
        v = w.reshape((groups, ocg, icg) + w.shape[2:])
        return np.max(np.abs(v), axis=(1,) + tuple(range(3, v.ndim))).reshape(-1)
    if layout == "conv_transpose":
        return np.max(np.abs(w), axis=tuple(range(1, w.ndim))).reshape(-1)
    return np.max(np.abs(w), axis=tuple(range(1, w.ndim))).reshape(-1)


def solve_scales(w, act_amax=None, alpha: float = 0.5,
                 n_grid: int = 20, group_size: int = 64,
                 fmt: str = "int4", calib_ratio: float = 0.0,
                 error_fn=None):
    """The per-input-channel scale s (length K) for a [K, N] weight.

    Without `act_amax` this is the paper's `w_only` form: s ∝ w_amax^-alpha,
    i.e. channels that carry large weights are scaled up so the group grid can
    spend its codes where the weight actually is. The objective has no local
    minimum in alpha, so a closed form is enough.

    With `act_amax` (per-channel activation absmax, length K) the alpha grid is
    searched the way the paper does: each candidate is scored by the
    *output-side* group reconstruction error of the scaled weight,

        e(alpha) = || (W·diag(s) - Q(W·diag(s))) · diag(1/s) ||

    — the error the model actually sees, after 1/s has been folded back into
    the activation. `calib_ratio` (0..1) narrows the grid to
    [1-calib_ratio, 1+calib_ratio] x grid around the best exponent, which is
    AWQ's two-round "search twice, best-of" refinement without the memory cost
    of a full second sweep over a wider grid (both rounds use the same
    quantizer, so a finer grid over a narrower window is the same search).

    The quantizer used for scoring is the real symmetric per-group grid from
    `optimizer.Quantizer`, so the exponent picked is the one that minimizes
    the error the shipped kernels will make.
    """
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"solve_scales wants a [K, N] weight, got {w.shape}")
    k, n = w.shape
    w_a = w_amax(w) if error_fn is None else np.asarray(
        error_fn["w_amax"], dtype=np.float32).reshape(-1)
    if act_amax is None:
        return _normalize(np.power(w_a, -float(alpha)))

    a = np.asarray(act_amax, dtype=np.float32).reshape(-1)
    if a.size != k:
        raise ValueError(
            f"activation stats have {a.size} channels but the weight's K is {k}")
    a = np.maximum(a, _EPS)
    # A constant activation profile carries no relative information: fall back
    # to the weight-only form rather than searching a flat objective.
    if float(np.ptp(a)) <= _EPS * float(np.max(a)):
        return _normalize(np.power(w_a, -float(alpha)))

    def score(alpha_value):
        s = _normalize(a ** alpha_value * w_a ** (-(1.0 - alpha_value)))
        # s is per input channel, i.e. per ROW of the [K, N] weight.
        if error_fn is not None:
            out = error_fn["error"](s)
        else:
            out = _group_error(w * s[:, None], s, group_size, fmt)
        return out, s

    if n_grid <= 1:
        return score(float(alpha))[1]

    grid = np.linspace(0.0, 1.0, int(n_grid))
    errs = [score(float(x))[0] for x in grid]
    best = int(np.argmin(errs))
    if calib_ratio > 0.0:
        lo = max(0.0, grid[best] - calib_ratio)
        hi = min(1.0, grid[best] + calib_ratio)
        if hi > lo:
            fine = np.linspace(lo, hi, max(3, int(n_grid)))
            errs2 = [score(float(x))[0] for x in fine]
            if errs2 and min(errs2) < errs[best]:
                return score(float(fine[int(np.argmin(errs2))]))[1]
    return score(float(grid[best]))[1]


def _group_error(scaled, s, group_size, fmt):
    """Output-side reconstruction error of quantize(scaled) dequantized back
    through diag(1/s): the function the alpha search minimizes."""
    k, n = scaled.shape
    # A channel format has exactly ONE scale per output column, whatever
    # group_size says: the byte kernels index one fp32 table by output
    # channel. Using k rows per group scores the grid the model will
    # actually run, not a grouped one that never ships.
    if fmt in quant_format.CHANNEL:
        g = k
    else:
        g = group_size if k % group_size == 0 else k
    codes, scale = quant_format.quantize_w3(
        scaled.reshape(k // g, g, n), fmt)
    deq = quant_format.dequantize_w3(codes, scale, fmt).reshape(k, n)
    err = (deq - scaled) / s[:, None]
    return float(np.mean(err * err))


# --------------------------------------------------------------------------
# activation statistics
# --------------------------------------------------------------------------

def _per_channel_reduce(arr, how, chan_axis=-1):
    """Reduce a calibration dump to one magnitude per channel.

    `absmax` is the AWQ paper's rule and what every existing `--awq-stats`
    file holds. It is also the fragile one: a single outlier token in a few
    million rows sets the channel's range, and the scale search then moves
    quantization error off a channel whose *typical* activation is ordinary.
    That is the failure percentile calibration exists to fix (TensorRT's
    `--calibrate-percentile`, ModelOpt's default), so it is offered here.

    `chan_axis` is the channel axis of the dumped tensor: the last axis for
    MatMul/Gemm activations, axis 1 for Conv/ConvTranspose NCHW.

    Returns `(values, was_reduced)`; a value that is already 1-D is returned
    as-is (it is an absmax by contract, see the docstring of load_stats), and
    `was_reduced` lets the caller say which rule actually ran.
    """
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim <= 1:
        return np.abs(arr).reshape(-1), False
    if chan_axis < 0:
        chan_axis += arr.ndim
    arr = np.moveaxis(arr, chan_axis, -1)
    chan_axes = tuple(range(arr.ndim - 1))
    mag = np.abs(arr)
    if how is None or how == "absmax":
        return np.max(mag, axis=chan_axes), True
    # percentile: P(how) of |x| over every axis but the channel one.
    q = float(how)
    if not 0.0 < q <= 100.0:
        raise ValueError(f"calibration percentile must be in (0, 100], got {q}")
    out = np.percentile(mag, q, axis=chan_axes)
    # A percentile can land on 0 for an all-zero channel; the scale search
    # clamps at _EPS, but a zero here would make log() useless one step later.
    return np.maximum(out, _EPS), True


def load_stats(path: str, percentile=None):
    """Read a `.npz` of per-tensor activation magnitudes.

    Keys are tensor names. A value may carry any trailing shape (a raw
    [samples, K] dump, or a [K] absmax) — it is reduced to its per-channel
    magnitude here, along every axis but the last: the channel axis of these
    graphs is the last one (inputs_embeds / hidden_states are [B, S, H]).
    A value that is already 1-D is taken as-is.

    `percentile` selects the reduction for the >1-D case: None/"absmax" keeps
    the maximum (every file written before this option existed), a number in
    (0, 100] takes that percentile of |x| instead. See `_per_channel_reduce`
    for why the maximum alone is not a calibration rule.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"--awq-stats: {path!r} does not exist")
    data = np.load(path)
    stats = {}
    for key in data.files:
        values, reduced = _per_channel_reduce(data[key], percentile)
        stats[key] = values
    return stats


# How many input rows the collector runs before folding its partial results
# into the running statistics. A calibration set is a few thousand rows, and
# holding every MatMul input of all of them at once is what makes calibration
# an OOM on a multi-GB model; chunking caps the peak at one chunk.
_COLLECT_CHUNK_ROWS = 32
# Rows a floating-point percentile keeps per tensor, per chunk, so the
# requested quantile is exact-ish without storing the whole dump. 4095 is the
# reservoir size TensorRT uses for the same reason (a power of two minus one,
# so `size // 2` splits evenly in its GPU sampler).
_RESERVOIR_ROWS = 4095


def collect_stats(model_path: str, input_names=None, rows: int = 256,
                  percentile=None, seed: int = 0, feed=None,
                  providers=None):
    """Run `rows` forward passes and return per-tensor per-channel magnitudes.

    This is the piece `--awq-stats` always assumed somebody else had produced:
    a `.npz` of activation magnitudes keyed by tensor name. Nothing in this
    repo wrote one, so AWQ's calibrated form needed a hand-built file. The
    collector is deliberately ONNX Runtime rather than a vkop runner: the
    numbers only choose a scale, so the cheapest correct executor wins, and
    calibration has to work on a model this backend cannot load.

    What it records is the A operand of every MatMul/Gemm -- the K-axis
    profile the scale search consumes -- plus any tensor named in
    `input_names`. Those are usually intermediates (a MatMul's A is rarely a
    graph output), and ORT only returns what the graph declares, so the model
    is first rewritten in memory to expose them. The rewrite is on a copy:
    the file on disk is not touched.

    `feed` supplies the input data: a dict of name -> array, or None in which
    case every float input is filled with seeded noise. All-zero input is not
    a neutral case for calibration -- a flat activation profile is exactly what
    `solve_scales` refuses and falls back to the weight-only form for -- so the
    default is random, and a caller who wants a meaningful scale passes real
    rows.

    `percentile` picks the reduction over the accumulated rows: None/"absmax"
    keeps the maximum (exact, and what the existing option did), a number in
    (0, 100] returns that percentile of |x| through a per-channel reservoir,
    so one outlier token cannot set a whole channel's range.

    The result is directly usable as `awq.apply(..., stats=...)`; `save_stats`
    writes the `.npz` `--awq-stats` reads.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "calibration needs onnxruntime (pip install onnxruntime)") from exc
    import onnx

    model = onnx.load(model_path, load_external_data=False)
    graph = model.graph
    init_names = {i.name for i in graph.initializer}
    graph_inputs = {i.name for i in graph.input}
    producers = {o: n for n in graph.node for o in n.output}
    hooked = set(input_names or [])
    # A MatMul's A is input 0; Gemm's is too. Conv/ConvTranspose's data is
    # input 0 with its channel axis at index 1 (NCHW) -- the per-channel scale
    # SmoothQuant/AWQ folds into a Conv is solved on that profile too.
    hooked_axes = {}
    for node in graph.node:
        if node.op_type in ("MatMul", "Gemm") and node.input:
            hooked.add(node.input[0])
            hooked_axes.setdefault(node.input[0], -1)
        elif node.op_type in ("Conv", "ConvTranspose") and node.input:
            hooked.add(node.input[0])
            hooked_axes.setdefault(node.input[0], 1)
    # A name that is a graph input or an initializer is a source, not an
    # activation: it has no profile to collect (and ORT will not return it as
    # a value we can hook).
    hooked = {n for n in hooked
              if n not in init_names and n not in graph_inputs
              and n in producers}

    if not hooked:
        raise RuntimeError(
            "calibration found no MatMul/Gemm activation to record: the "
            "graph's A operands are all graph inputs or initializers")
    _expose_as_outputs(model, hooked)

    # ORT runs from the in-memory ModelProto, which is where the rewrite
    # lives; the external weights still resolve from the file's directory.
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(
        model.SerializeToString(),
        providers=providers or ["CPUExecutionProvider"],
        sess_options=so)

    run_names = sorted(hooked)
    acc = {}
    for feed_chunk in _calib_feeds(sess, feed, rows, seed):
        outs = sess.run(run_names, feed_chunk)
        for name, arr in zip(run_names, outs):
            _acc_channels(acc, name, np.asarray(arr), percentile,
                          hooked_axes.get(name, -1))
    stats = {}
    for name, (amax, reservoir) in acc.items():
        stats[name] = _finish_stat(amax, reservoir, percentile)
    return stats


def _expose_as_outputs(model, names):
    """Append `names` to the graph's outputs so ORT returns them.

    ORT only returns values the graph declares as outputs. A MatMul's A is
    normally an intermediate, so it must be promoted; the element type and
    shape come from the graph's own value_info after shape inference (guessing
    FLOAT would refuse a legitimate fp16 graph). The model is mutated in
    memory only -- the file on disk is not touched.
    """
    import onnx
    from onnx import helper

    inferred = onnx.shape_inference.infer_shapes(model)
    info = {}
    g = inferred.graph
    for v in list(g.value_info) + list(g.output) + list(g.input):
        info[v.name] = v
    have = {o.name for o in model.graph.output}
    for name in sorted(names):
        if name in have:
            continue
        vi = info.get(name)
        if vi is None:
            raise RuntimeError(
                f"calibration: shape inference gave no type for '{name}'")
        model.graph.output.append(
            helper.make_tensor_value_info(name, vi.type.tensor_type.elem_type,
                                          None))


def _calib_feeds(sess, feed, rows, seed):
    """Chunked input dicts. `feed` given: one chunk, its own batch. Else
    seeded noise sized from the session's input metadata, symbolic dims 1
    except a leading axis, which carries the chunk's rows."""
    import numpy as _np

    if feed is not None:
        yield {k: _np.asarray(v) for k, v in feed.items()}
        return
    rng = _np.random.default_rng(seed)
    made = 0
    batch = min(rows, _COLLECT_CHUNK_ROWS)
    while made < rows:
        b = min(batch, rows - made)
        chunk = {}
        for inp in sess.get_inputs():
            shape = []
            for i, d in enumerate(inp.shape):
                if isinstance(d, int) and d > 0:
                    shape.append(d)
                elif i == 0:
                    shape.append(b)
                else:
                    shape.append(1)
            if inp.type == "tensor(float16)":
                chunk[inp.name] = rng.standard_normal(shape).astype(_np.float16)
            elif inp.type == "tensor(float)":
                chunk[inp.name] = rng.standard_normal(shape).astype(_np.float32)
            elif inp.type.startswith("tensor(int") or inp.type == "tensor(bool":
                chunk[inp.name] = _np.zeros(shape, _np.int64)
            else:
                chunk[inp.name] = rng.standard_normal(shape).astype(_np.float32)
        yield chunk
        made += b


def _acc_channels(acc, name, arr, percentile, chan_axis=-1):
    """Fold one tensor's rows into the running per-channel statistics.

    `absmax` keeps a running maximum. A percentile needs the distribution, so
    a bounded per-channel reservoir of row values is kept instead (see
    `_RESERVOIR_ROWS`); the reservoir is over flattened leading axes, i.e. it
    samples rows for each channel independently. `chan_axis` is the channel
    axis of `arr` (-1 for MatMul/Gemm activations, 1 for Conv NCHW).
    """
    if arr.ndim == 0 or arr.size == 0:
        return
    if chan_axis < 0:
        chan_axis += arr.ndim
    mag = np.abs(arr.astype(np.float32, copy=False))
    mag = np.moveaxis(mag, chan_axis, -1)
    axes = tuple(range(mag.ndim - 1))
    amax = np.max(mag, axis=axes) if axes else mag
    chans = amax.reshape(-1)
    if percentile is not None and percentile != "absmax":
        # Rows of this channel profile: [rows, K] after the reduce axes merge.
        rows_here = int(np.prod([mag.shape[a] for a in axes])) if axes else 1
        flat = mag.reshape(rows_here, -1)
        if name in acc:
            amax_prev, res = acc[name]
            chans = np.maximum(amax_prev.reshape(-1), chans)
        else:
            res = np.empty((0, flat.shape[1]), np.float32)
        room = _RESERVOIR_ROWS - res.shape[0]
        if room > 0:
            res = np.concatenate([res, flat[:room]], axis=0)
        acc[name] = (chans, res)
        return
    if name in acc:
        prev, _ = acc[name]
        if prev.shape != chans.shape:
            return  # a shape that moved between rounds is not one profile
        amax = np.maximum(prev, chans)
    acc[name] = (amax.reshape(-1), None)


def _finish_stat(amax, reservoir, percentile):
    """The per-channel magnitude the scale search consumes."""
    if percentile is None or percentile == "absmax" or reservoir is None:
        return np.maximum(amax.reshape(-1), _EPS).astype(np.float32)
    q = float(percentile)
    if not 0.0 < q <= 100.0:
        raise ValueError(f"calibration percentile must be in (0, 100], got {q}")
    out = np.percentile(reservoir, q, axis=0)
    return np.maximum(out, _EPS).reshape(-1).astype(np.float32)


def save_stats(stats, path: str):
    """Write the `.npz` `--awq-stats` reads (a `load_stats` round trip)."""
    np.savez(os.path.abspath(path),
             **{k: np.asarray(v) for k, v in stats.items()})
    return path


# --------------------------------------------------------------------------
# graph rewriting
# --------------------------------------------------------------------------

class _Site:
    """Where one MatMul's 1/s would be folded: a norm, or one edge off a graph
    input. `key` identifies the site, so MatMuls that read the same norm output
    share one; `reason` is set instead when there is nowhere exact to fold."""

    def __init__(self, kind=None, key=None, node=None, idx=0, name=None,
                 reason=None, chan_axis=-1):
        self.kind = kind          # "norm" | "input"
        self.key = key
        self.node = node          # the norm, or the consumer of the input
        self.idx = idx
        self.name = name          # the graph input's name (kind == "input")
        self.reason = reason
        # Which axis of the activation's shape carries the weight's input
        # channels: -1 (last) for MatMul/Gemm, 1 (C) for Conv/ConvTranspose.
        self.chan_axis = chan_axis


def _producers(dag_model):
    """tensor name -> the node that produces it (None for graph inputs /
    initializers, i.e. a name nobody in the node map writes)."""
    prod = {}
    for node in dag_model.nodes.values():
        for out in node.outputs:
            prod[out["name"]] = node
    return prod


def _readers(dag_model):
    """tensor name -> [(node, input index)]."""
    out = defaultdict(list)
    for node in dag_model.nodes.values():
        for i, inp in enumerate(node.inputs):
            out[inp["name"]].append((node, i))
    return out


def _moves_channel_axis(node, chan_axis=-1) -> bool:
    """A Transpose whose output channel axis is not the input's puts a
    different axis where the channel was: the per-channel 1/s would land on
    the wrong values (the length checks miss it when two axes are equally
    long). `chan_axis` is the input's channel axis (-1 for MatMul's last
    axis, 1 for Conv/ConvTranspose NCHW). A view that can change rank or
    reorder axes without saying so is treated as moving it for a Conv
    channel: a wrong 1/s is silent, a skipped weight only costs accuracy."""
    if node.op_type != "Transpose":
        if chan_axis != -1 and node.op_type not in ("Identity", "Cast"):
            return True
        return False
    perm = node.attributes.get("perm")
    if not perm:
        return True  # the default perm reverses every axis
    if chan_axis < 0:
        return int(perm[-1]) != len(perm) - 1
    return int(perm[chan_axis]) != chan_axis


def _find_site(dag_model, mm_node, producers, chan_axis=-1) -> _Site:
    """Walk up from the MatMul/Conv's data input to a norm or a graph input.

    The walk crosses only metadata-only views that keep the channel axis in
    place. Anything else -- an op that is not a view, a Transpose that moves
    the channel axis -- is reported, not approximated: a misaligned 1/s is a
    silently wrong model, the one outcome a fold must never produce.
    """
    node = mm_node
    idx = 0
    depth = 0
    while depth <= _MAX_DEPTH:
        depth += 1
        name = node.inputs[idx]["name"]
        if name in dag_model.initializers:
            return _Site(reason=f"input '{name}' is an initializer")
        producer = producers.get(name)
        if producer is None:
            return _Site(kind="input", key=("input", node.name, idx, chan_axis),
                         node=node, idx=idx, name=name, chan_axis=chan_axis)
        if producer.op_type in _NORM_OPS:
            if producer.outputs[0]["name"] != name:
                # A skip-LayerNorm's residual-sum output is not scaled by the
                # norm weight.
                return _Site(reason=f"input is a secondary output of "
                                    f"{producer.op_type} '{producer.name}'")
            if chan_axis != -1:
                # RMSNorm/LayerNorm in this tree normalize the last axis
                # (the feature axis); on an NCHW Conv input the channel axis
                # is not last, so a 1-D gamma of length C would be applied
                # along the wrong dimension. Leave the weight unscaled.
                return _Site(reason=f"{producer.op_type} '{producer.name}' "
                                    f"normalizes a different axis than a "
                                    f"Conv channel")
            return _Site(kind="norm", key=("norm", producer.name, chan_axis),
                         node=producer, chan_axis=chan_axis)
        if producer.op_type not in _VIEW_OPS:
            return _Site(
                reason=f"input comes from {producer.op_type} '{producer.name}'")
        if _moves_channel_axis(producer, chan_axis):
            return _Site(reason=f"Transpose '{producer.name}' moves the "
                                f"channel axis" if producer.op_type == "Transpose"
                                else f"view '{producer.name}' may move the "
                                     f"channel axis")
        node = producer
        idx = 0
    return _Site(reason="view chain too long")


def _scaled_readers(dag_model, site, readers):
    """Every MatMul/Gemm whose A carries the site's 1/s, or a reason.

    For a norm that is every reader of its output, through views; for a graph
    input it is the one edge the Mul is inserted on (and, if that edge is a
    view, everything downstream of it). Each has to be a MatMul reading it as
    A whose weight is scaled by the SAME s -- any other reader (a residual
    Add, a graph output, a MatMul whose weight could not be scaled) would see
    1/s with nothing undoing it.
    """
    graph_outputs = {o["name"] for o in (dag_model.outputs or [])}
    if site.kind == "norm":
        first = site.node.outputs[0]["name"]
        if first in graph_outputs:
            return None, f"norm output '{first}' is a graph output"
        edges = list(readers.get(first, []))
    else:
        edges = [(site.node, site.idx)]
    found = {}
    seen = set()
    while edges:
        node, i = edges.pop()
        if (node.name, i) in seen:
            continue
        seen.add((node.name, i))
        if node.op_type in ("MatMul", "Gemm") and i == 0:
            found[node.name] = node
            continue
        if node.op_type in ("Conv", "ConvTranspose") and i == 0:
            found[node.name] = node
            continue
        if node.op_type in _VIEW_OPS and i == 0 \
                and not _moves_channel_axis(node, site.chan_axis):
            for out in node.outputs:
                if out["name"] in graph_outputs:
                    return None, f"'{out['name']}' is a graph output"
                edges.extend(readers.get(out["name"], []))
            continue
        return None, (f"{node.op_type} '{node.name}' also reads the scaled "
                      f"activation")
    return found, None


def _bf16_init_to_f32(init) -> np.ndarray:
    """A BFLOAT16 initializer's values as float32 -- exact (bf16 is fp32's
    high half), from raw_data or int32_data, whatever numpy_helper's bf16
    support on the installed onnx."""
    if init.raw_data:
        bits = np.frombuffer(init.raw_data, dtype="<u2")
    else:
        bits = np.asarray(init.int32_data, dtype=np.uint32).astype(np.uint16)
    return bf16_bits_to_fp32(bits).reshape(tuple(int(d) for d in init.dims))


def _f32_to_bf16_init(values, name):
    from onnx import helper
    bits = fp32_to_bf16_bits(np.asarray(values, dtype=np.float32))
    return helper.make_tensor(name, TensorProto.BFLOAT16, list(bits.shape),
                              np.ascontiguousarray(bits).astype("<u2")
                              .tobytes(), raw=True)


def _float_init_as_f32(init):
    """A FLOAT/FLOAT16/BFLOAT16 initializer's values as float32 (exact), or
    None for any other dtype."""
    if init.data_type == TensorProto.BFLOAT16:
        # BFLOAT16 is what the --act bf16 domain pass (which runs before AWQ)
        # makes of a norm scale, as the fp16 pass makes FLOAT16 of it.
        return _bf16_init_to_f32(init)
    if init.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16):
        return np.asarray(numpy_helper.to_array(init), dtype=np.float32)
    return None


def _same_dtype_init(values, like, name):
    """`values` stored in `like`'s float dtype, rounded once (RNE)."""
    if like.data_type == TensorProto.BFLOAT16:
        return _f32_to_bf16_init(values, name)
    return numpy_helper.from_array(
        np.asarray(values, dtype=np.float16
                   if like.data_type == TensorProto.FLOAT16 else np.float32),
        name)


def _norm_fold(dag_model, norm, k):
    """The norm's per-channel initializers 1/s multiplies, or a reason.

    The norm emits normalize(x) * gamma (+ beta for LayerNorm): its output --
    the MatMul's A -- is scaled by 1/s per channel exactly when gamma AND
    beta are. Scaling gamma alone leaves beta's share of A unscaled.
    """
    if len(norm.inputs) < 2:
        return None, f"{norm.op_type} '{norm.name}' has no scale input"
    names = [norm.inputs[1]["name"]]
    if norm.op_type != "RMSNorm" and len(norm.inputs) > 2 \
            and norm.inputs[2].get("name"):
        names.append(norm.inputs[2]["name"])
    for nm in names:
        init = dag_model.initializers.get(nm)
        if init is None:
            return None, f"{norm.op_type} input '{nm}' is not constant"
        vals = _float_init_as_f32(init)
        if vals is None:
            return None, f"{norm.op_type} input '{nm}' is not float"
        if vals.ndim != 1:
            return None, f"{norm.op_type} input '{nm}' is not 1-D"
        if vals.size != k:
            return None, (f"{norm.op_type} scale has {vals.size} channels, "
                          f"weight K is {k}")
    return names, None


def _apply_norm_fold(dag_model, names, s):
    """Divide each of the norm's per-channel initializers by s, keeping its
    dtype (an fp16 or bf16 scale stays that width, rounded once)."""
    inv = (1.0 / np.asarray(s, dtype=np.float32)).astype(np.float32)
    for nm in names:
        init = dag_model.initializers[nm]
        vals = _float_init_as_f32(init)
        dag_model.initializers[nm] = _same_dtype_init(vals * inv, init, nm)


def _input_fold_refusal(site, k):
    shape = site.node.inputs[site.idx].get("shape") or []
    if len(shape) == 0:
        return f"input '{site.name}' has unknown rank"
    ca = site.chan_axis
    axis = ca if ca >= 0 else len(shape) + ca
    if axis >= len(shape):
        return (f"input '{site.name}' has rank {len(shape)}, too small for "
                f"channel axis {ca}")
    if isinstance(shape[axis], int) and shape[axis] > 0 and shape[axis] != k:
        label = "last dim" if ca < 0 else f"channel dim {axis}"
        return f"input '{site.name}' {label} is {shape[axis]}, weight K is {k}"
    return None


def _apply_input_fold(dag_model, site, s):
    """1/s into a graph input via a constant Mul on the one edge.

    The constant is 1 everywhere but the channel axis, where it is 1/s. The
    runtime applies an elementwise Mul over the flat tensor with numpy-style
    right-aligned broadcasting, so the const's rank must equal the input's
    rank for the broadcast to line up with the channel axis.
    """
    from .dag import Node

    consumer, idx, name = site.node, site.idx, site.name
    shape = consumer.inputs[idx].get("shape") or []
    rank = len(shape)
    k = s.size
    ca = site.chan_axis
    axis = ca if ca >= 0 else rank + ca
    axis = max(0, min(rank - 1, axis))
    inv_shape = [1] * rank
    inv_shape[axis] = k
    inv = (1.0 / np.asarray(s, dtype=np.float32)).reshape(inv_shape)
    # The MLIR-shape declaration for a graph input carries no dtype, and the
    # Mul shader is chosen from its operands: without one, a half activation
    # meets an fp32 const and the runtime either downcasts the constant (wrong
    # on a half grid) or refuses the pair.
    act_dtype = consumer.inputs[idx].get("dtype")
    mul_name = f"{name}_awq_scale"
    const_name = f"{name}_awq_inv_scale"
    out_name = f"{name}_awq_scaled"
    if mul_name in dag_model.nodes:
        # A second edge off the same graph input: its own Mul and constant.
        suffix = f"_{consumer.name}_{idx}"
        mul_name += suffix
        const_name += suffix
        out_name += suffix
    if act_dtype == TensorProto.BFLOAT16:
        dag_model.initializers[const_name] = _f32_to_bf16_init(inv, const_name)
    else:
        dag_model.initializers[const_name] = numpy_helper.from_array(
            np.ascontiguousarray(
                inv, dtype=np.float16 if act_dtype == TensorProto.FLOAT16
                else np.float32), const_name)
    mul = Node(
        op_type="Mul",
        name=mul_name,
        attributes={},
        inputs=[{"name": name, "shape": list(shape)},
                {"name": const_name, "shape": list(inv.shape)}],
        outputs=[{"name": out_name, "shape": list(shape), "dtype": act_dtype}],
    )
    dag_model.nodes[mul.name] = mul
    consumer.inputs[idx] = dict(mul.outputs[0])


def _eligible(dag_model, name, consumers, fmt, group_size):
    """Which format's gate applies, delegated to the quantizer's own predicate.

    AWQ scales a weight by s and folds 1/s into its input; that transform is
    format-independent (a real weight stays a real weight), but whether the
    quantizer will then accept the weight is not. Calling the same
    `Quantizer._match_weight_only` the -q passes call means the two sets are
    identical by construction: AWQ never puts s on a weight that would then be
    left float (an unscaled 1/s, a silently wrong model), and never skips one
    the quantizer would have taken.

    4-bit and the byte formats disagree on `group_size`, so it is passed
    through only where the format has a notion of one.
    """
    from .optimizer import Quantizer

    gate_fmt = "int4" if fmt in quant_format.FOUR_BIT else fmt
    gate_group = group_size if gate_fmt == "int4" else 0
    return Quantizer._match_weight_only(
        name, dag_model.initializers[name], consumers, gate_fmt, gate_group)


def _as_kn(w, transb):
    """A stored B weight in [K, N] orientation (a transB=1 weight is [N, K])."""
    return w.T if transb else w


def scale_weight(w, s, transb=0, layout="mm"):
    """W' = W * diag(s) along the INPUT-channel axis of a stored weight:

      * MatMul/Gemm: rows of a [K, N] weight, columns of a transB=1 [N, K] one;
      * Conv [OC, IC/group, *K]: per input channel, which for a grouped weight
        is the exact channel `ic` inside its group (`ic = g*ICG + kic`);
      * ConvTranspose [IC, OC/group, *K]: axis 0 (input channels) directly.

    That is the axis the input's activation channels -- which carry 1/s --
    are contracted with.
    """
    w = np.asarray(w, dtype=np.float32)
    s = np.asarray(s, dtype=np.float32).reshape(-1)
    if layout == "conv":
        if w.ndim < 3:
            raise ValueError(f"Conv weight needs rank >= 3, got {w.shape}")
        oc, icg = w.shape[0], w.shape[1]
        if s.size == icg:
            groups = 1
        elif icg and s.size % icg == 0:
            groups = s.size // icg
        else:
            raise ValueError(
                f"Conv weight {w.shape} and scale length {s.size} disagree "
                f"on the input-channel layout")
        if oc % groups:
            raise ValueError(
                f"Conv weight {w.shape} and scale length {s.size} disagree "
                f"on the group count {groups}")
        ocg = oc // groups
        v = w.reshape((groups, ocg, icg) + w.shape[2:])
        v = v * s.reshape((groups, 1, icg) + (1,) * (w.ndim - 2))
        return v.reshape(w.shape)
    if layout == "conv_transpose":
        if s.size != w.shape[0]:
            raise ValueError(
                f"ConvTranspose weight {w.shape} wants {w.shape[0]} input "
                f"channel scales, got {s.size}")
        return w * s.reshape((-1,) + (1,) * (w.ndim - 1))
    return w * (s[None, :] if transb else s[:, None])


def apply(dag_model, group_size: int, fmt: str = "int4",
          stats=None, alpha: float = 0.5, n_grid: int = 20,
          calib_ratio: float = 0.0, names=None, exclude=None):
    """Scale MatMul weights by s and fold 1/s into each one's input.

    Returns the set of weight initializer names that now carry an s factor.
    Only those go through the quantizer; a weight whose 1/s cannot be folded
    is left untouched here and encoded by the plain quantizer exactly as
    `-q <fmt>` would -- never scaled without its 1/s.

    One s per fold SITE, not per weight: a transformer's q/k/v projections
    (or gate/up) all read the same norm output, and that norm has one gamma.
    Solving each weight on its own and folding each 1/s into the shared gamma
    leaves projection i scaled by s_i but its input by 1/(s_q s_k s_v). So the
    weights behind one site are solved together (their [K, N_i] matrices side
    by side) and share the one s the site carries. A site that any other
    reader also sees -- a residual Add, a MatMul whose weight is excluded or
    ineligible -- is left alone.

    `fmt` selects which quantizer's gate decides eligibility (int8, fp8e4m3,
    fp8e5m2, int4, nf4, nvfp4). The scale search itself does not depend on it
    except for the grouping used when scoring candidates.

    `stats` maps a MatMul *input tensor name* to its per-channel absmax; a
    site none of whose MatMul A names is in it falls back to the weight-only
    proxy. `names`, when given, restricts the pass to those initializers.

    `exclude` drops initializers from the pass entirely. It has to be honoured
    here and not by filtering the return value: a weight already multiplied by
    s and missing the 1/s that went into its input is a wrong model, not a
    smaller one.
    """
    stats = stats or {}
    readers = _readers(dag_model)
    producers = _producers(dag_model)
    consumers_of = {nm: [n for n, _ in rs] for nm, rs in readers.items()}

    skipped = []

    def _skip(name, node, reason):
        skipped.append((name, node, reason))
        print(f"AWQ: leaving '{name}' (MatMul '{node}') on the plain grid: "
              f"{reason}")

    # 1. Every eligible weight, its layout, and the fold site of its consumers.
    cands = {}          # weight name -> {"transb", "k", "dims", "key", ...}
    sites = {}          # site key -> _Site
    for name in list(dag_model.initializers.keys()):
        if exclude is not None and name in exclude:
            print(f"AWQ: leaving '{name}' alone -- --exclude-* names it")
            continue
        if names is not None and name not in names:
            continue
        consumers = consumers_of.get(name, [])
        gate = _eligible(dag_model, name, consumers, fmt, group_size)
        if not gate["eligible"]:
            continue
        dims = list(gate["dims"])
        layout = gate.get("layout", "mm")
        chan_axis = int(gate.get("chan_axis", -1))
        groups = int(gate.get("groups", 1) or 1)
        if layout == "mm":
            transb = int(gate.get("transb") or 0)
            k = int(dims[1] if transb else dims[0])
        else:
            transb = 0
            k = int(gate["k"])
        keys = set()
        reason = None
        for node in consumers:
            if layout == "mm" and int(node.attributes.get("transA", 0) or 0):
                reason = "transA=1 (A's channel axis is not its last)"
                break
            a_shape = node.inputs[0].get("shape") or []
            if layout == "mm":
                if a_shape and isinstance(a_shape[-1], int) \
                        and a_shape[-1] > 0 and a_shape[-1] != k:
                    # The B weight's K is not the A's last axis: a transposed A,
                    # or a batched weight. No fold this pass can place.
                    reason = f"A's last dim {a_shape[-1]} is not K={k}"
                    break
            elif len(a_shape) >= 2 and isinstance(a_shape[1], int) \
                    and a_shape[1] > 0 and a_shape[1] != k:
                reason = f"Conv input channels {a_shape[1]} are not K={k}"
                break
            site = _find_site(dag_model, node, producers, chan_axis=chan_axis)
            if site.reason is not None:
                reason = site.reason
                break
            keys.add(site.key)
            sites[site.key] = site
        if reason is None and len(keys) != 1:
            reason = "its consumers read differently-scaled inputs"
        if reason is not None:
            _skip(name, consumers[0].name, reason)
            continue
        cands[name] = {"transb": transb, "k": k, "dims": dims,
                       "key": next(iter(keys)), "layout": layout,
                       "groups": groups, "chan_axis": chan_axis,
                       "ocg": (dims[1] if layout == "conv_transpose"
                               else (dims[0] // groups if layout == "conv"
                                     else dims[1]))}

    # 2. Group by site. A site is folded only if every MatMul its 1/s reaches
    #    has a candidate weight solved with it.
    groups = defaultdict(list)
    for name in sorted(cands):
        groups[cands[name]["key"]].append(name)

    scaled_names = set()
    for key, members in groups.items():
        site = sites[key]
        ks = {cands[m]["k"] for m in members}
        k = ks.pop() if len(ks) == 1 else None
        reason = None
        norm_names = None
        if k is None:
            reason = "weights behind one input disagree on K"
        else:
            found, reason = _scaled_readers(dag_model, site, readers)
            if reason is None:
                member_nodes = {n.name for m in members
                                for n in consumers_of[m]}
                stray = sorted(set(found) - member_nodes)
                if stray:
                    reason = (f"'{stray[0]}' reads the same input and its "
                              f"weight is not AWQ-scaled")
        if reason is None:
            if site.kind == "norm":
                norm_names, reason = _norm_fold(dag_model, site.node, k)
            else:
                reason = _input_fold_refusal(site, k)
        if reason is not None:
            for m in members:
                _skip(m, consumers_of[m][0].name, reason)
            continue

        weights = {m: np.asarray(numpy_helper.to_array(
            dag_model.initializers[m]), dtype=np.float32) for m in members}
        is_conv_site = cands[members[0]]["layout"] != "mm"
        # Build the [K, N] scoring matrix. Conv/ConvTranspose layouts have no
        # K axis of their own: each weight is viewed as [K, M] (K = input
        # channels, M = its other weight axes), and the channel quantizer
        # errors the SAME original [K, M] view rather than a grouped 4-bit
        # grid. A grouped Conv's view has the group channels on rows in
        # channel order: its last dim is the group-major OC*K layout, which
        # error scoring only sees through the reshape below.
        if is_conv_site:
            k = int(k)
            # solve_scales only reads the row count from `w` here; the
            # per-channel profile comes from error_fn["w_amax"] and the error
            # from the real per-output-channel grid.
            if len(members) == 1:
                w_kn = weights[members[0]].reshape(k, -1)
            else:
                w_kn = np.concatenate(
                    [weights[m].reshape(cands[m]["k"], -1) for m in members],
                    axis=1)
            # Per-input-channel absmax in activation channel order.
            w_amax_vec = np.maximum.reduce(
                [_input_channel_amax(weights[m], cands[m]["layout"],
                                     cands[m]["groups"]) for m in members])

            def _conv_error(s):
                err = 0.0
                total = 0
                for m in members:
                    w = weights[m]
                    layout, groups = cands[m]["layout"], cands[m]["groups"]
                    sc = scale_weight(w, s, 0, layout=layout)
                    e = _conv_quant_error(w, sc, s, fmt, layout, groups)
                    if e is None:
                        return float("inf")
                    err += float(np.sum(e * e))
                    total += e.size
                return err / max(1, total)

            error_fn = {"w_amax": w_amax_vec, "error": _conv_error}
        else:
            w_kn = np.concatenate(
                [_as_kn(weights[m], cands[m]["transb"]) for m in members],
                axis=1)
            error_fn = None
        act = None
        for m in members:
            for node in consumers_of[m]:
                act = stats.get(node.inputs[0]["name"])
                if act is not None:
                    break
            if act is not None:
                break
        s = solve_scales(w_kn, act, alpha=alpha, n_grid=n_grid,
                         group_size=group_size, fmt=fmt,
                         calib_ratio=calib_ratio, error_fn=error_fn)
        del w_kn

        if site.kind == "norm":
            _apply_norm_fold(dag_model, norm_names, s)
            consumed = f"norm '{site.node.name}'"
        else:
            _apply_input_fold(dag_model, site, s)
            consumed = f"graph input '{site.name}'"
        for m in members:
            init = dag_model.initializers[m]
            new_w = scale_weight(weights[m], s, cands[m]["transb"],
                                 layout=cands[m]["layout"])
            if init.data_type == TensorProto.FLOAT16:
                # A half weight stays half: the kernels read it at that width,
                # and the fold's (W·s)·(1/s) identity has to hold in the same
                # arithmetic the model runs in.
                new_w = new_w.astype(np.float16)
            dag_model.initializers[m] = numpy_helper.from_array(new_w, m)
            scaled_names.add(m)
            print(f"AWQ: scaled '{m}' {cands[m]['dims']} (1/s -> {consumed})")

    print(f"AWQ: scaled {len(scaled_names)} weight(s), "
          f"{len(skipped)} weight(s) left on the plain grid")
    return scaled_names
