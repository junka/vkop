"""Model optimization utilities."""

import os
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np
import onnx
import onnxoptimizer as optimizer
from onnx import numpy_helper, shape_inference, TensorProto, helper
from onnx.external_data_helper import uses_external_data

try:
    from onnxsim import simplify as _onnxsim_simplify
except ImportError:  # onnxsim 可选；缺失则退回 ConstantFolder
    _onnxsim_simplify = None

try:
    from .dag import Node, _init_byte_len
    from . import numeric_audit
    from . import quant_format
    from .bf16_weights import bf16_bits_to_fp32, fp32_to_bf16_bits
except ImportError:  # flat-module layout
    from dag import Node, _init_byte_len
    import numeric_audit
    import quant_format
    from bf16_weights import bf16_bits_to_fp32, fp32_to_bf16_bits


def _env_int(name: str, default: int) -> int:
    """Read an int from env with a fallback. Empty or unparsable values
    return `default` so `VKOP_MAX_FOLD_ROUNDS=` is a no-op, not a crash.
    onnx2vkop's CLI writes the same env names to plumb its flags without
    threading knobs through every function signature; library callers can
    also just set them before invoking."""
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    try:
        return int(v)
    except ValueError:
        return default


# ONNX TensorProto elem_type -> numpy dtype，常量折叠算值用。
_NP_DTYPE = {
    TensorProto.FLOAT: np.float32, TensorProto.FLOAT16: np.float16,
    TensorProto.DOUBLE: np.float64, TensorProto.INT32: np.int32,
    TensorProto.INT64: np.int64, TensorProto.UINT8: np.uint8,
    TensorProto.INT8: np.int8, TensorProto.BOOL: np.bool_,
    TensorProto.UINT32: np.uint32, TensorProto.UINT64: np.uint64,
}


def _round_through_bf16(arr) -> np.ndarray:
    """`arr` rounded to bfloat16 (RNE, as ONNX's Cast(to=BFLOAT16) does) and
    held as float32, which carries every bf16 value exactly.

    numpy has no native bf16, and a BFLOAT16 constant is not something the
    normalized graph may hold (converter._downcast_bfloat16 has already
    rewritten every bf16 tensor to fp16 -- or fp32 under --act bf16 -- before
    any pass runs). float32 is the one form both targets take without a second
    rounding: bf16 -> fp16 is exact in fp16's range, bf16 -> fp32 always is."""
    return bf16_bits_to_fp32(fp32_to_bf16_bits(
        np.asarray(arr, dtype=np.float32))).reshape(np.shape(arr))


def _float_init_to_f32(init) -> np.ndarray:
    """A FLOAT / FLOAT16 / BFLOAT16 initializer's values as float32 (exact for
    all three: bf16 is fp32's high half). Decoded from the bits, so it does not
    depend on what numpy_helper.to_array returns for bf16 on this onnx."""
    if init.data_type == TensorProto.BFLOAT16:
        if init.raw_data:
            bits = np.frombuffer(init.raw_data, dtype=np.uint16)
        else:
            bits = np.asarray(init.int32_data, dtype=np.uint16)
        return bf16_bits_to_fp32(bits).reshape([int(d) for d in init.dims])
    return numpy_helper.to_array(init).astype(np.float32)


def _concat_axis_ok(node, out_rank: int, u_ax: int) -> bool:
    """Unsqueeze(axes=[u_ax]) 能否折进 Concat `node`。

    `node.attributes["axis"]` 是在 view **后**的秩 out_rank 上记录的。折掉
    Unsqueeze 后 Concat 实际拿到的是 view **前**的张量（秩少 1），所以只有
    当插入轴严格晚于拼接轴（a < u_ax）时，轴 a 在 view 前后才指向同一个维，
    各输入在输出 buffer 里的先后顺序也不变。注意 Concat 的记录输出形状保持
    不变（仍是 view 后的形状），所以下游拿到的形状标签依然是图推断的真值。
    """
    a = node.attributes.get("axis", 0)
    try:
        a = int(a)
    except (TypeError, ValueError):
        return False
    if a < 0:
        a += out_rank
    return 0 <= a < u_ax


# ConstantFolder.fold's closing dead-code passes (see its `cleaned` flag).
_FOLD_CLEANUP_PASS_LIST = [
    "eliminate_deadend", "eliminate_unused_initializer", "eliminate_identity"]
_FOLD_CLEANUP_PASSES = frozenset(_FOLD_CLEANUP_PASS_LIST)


class ConstantFolder:
    """ONNX 常量折叠器：纯 numpy 实现，不依赖 onnxsim。

    策略（与 onnxsim 等价）：
      1. shape_inference(data_prop=True) 先把所有中间张量的形状推出来
         （含 data propagation，给 Shape/ConstantOfShape 等填 dim_value）。
      2. 构造「已知常量」集合：graph.initializer + Constant 节点的 value。
         Constant 节点本身折叠成 initializer（删除节点）。
      3. 迭代折叠：对每个「所有输入都是已知常量」的纯计算节点，用 numpy 算出
         结果，固化为新 initializer，删除节点；新常量可能解锁更多节点，多轮直到不动点。
      4. Shape 特殊：输入张量本身不必是常量，只要其形状在 value_info 里全部已知
         （dim_value>0），就把 Shape 折成形状的 int64 数组（这是 Qwen3-VL rotary
         pos_embed/cos/sin 链能整段折叠的关键）。
      5. 走到不动点后，跑一遍 eliminate_deadend 删掉折叠产生的悬空节点与无用 initializer。
    """

    # 支持用 numpy 折叠的算子（输入全常量时输出可静态确定）。
    _FOLDABLE_OPS = {
        "Constant", "Shape", "Gather", "ConstantOfShape", "Tile", "Expand",
        "Concat", "Reshape", "Flatten", "Transpose", "Unsqueeze", "Squeeze",
        "Cast", "Slice", "ScatterND", "Range", "Where",
        "Mul", "Add", "Div", "Sub", "Pow", "Neg", "Sin", "Cos", "Sqrt",
        "Floor", "Mod",
    }

    @staticmethod
    def _collect_constants(model):
        """收集所有已知常量值：initializer + Constant 节点。返回 {name: ndarray}。"""
        const = {}
        for init in model.graph.initializer:
            try:
                const[init.name] = numpy_helper.to_array(init)
            except Exception:
                # 大权重（>1MB）在 fold() 里剥离了 raw_data 以绕开 proto 2GB
                # 上限，无法 to_array；它们只喂 MatMul/Softmax 等不可折叠算子，
                # 跳过即可。
                pass
        for n in model.graph.node:
            if n.op_type == "Constant":
                for a in n.attribute:
                    if a.name == "value":
                        const[n.output[0]] = numpy_helper.to_array(a.t)
        return const

    @staticmethod
    def _shape_known(model, name):
        """该张量的形状是否在 value_info/input 里全部已知（dim_value>0）。

        "Known" means a CONCRETE rank with every dim a positive constant. Two
        distinct ONNX states must not be confused here, which is why the
        `owns_dims` check comes first:

          * no `shape` field      -> rank unknown, nothing can be folded from
                                     it (the gate must say False);
          * `shape` with 0 dims   -> a genuine rank-0 scalar, and `Shape` of it
                                     is legitimately `[]`.

        The second case used to be reached by the first too: `all(...)` over an
        empty dim list is vacuously True, so `Shape(x)` on a tensor whose shape
        inference produced no shape field folded to an EMPTY int64 array
        instead of a shape vector. Everything downstream then folded to empty
        and the consuming Mul recorded a 0 in its output dims, which made the
        runtime allocate a zero-length axis -- Softmax then divided by zero
        (`total / axis_size`). Measured on the MiniMax-H3 denoiser and video VAE
        (both have `Shape(Transpose(q)) -> Slice -> ... -> Mul` scale chains).
        """
        v = ConstantFolder._value_info(model, name)
        if v is None:
            return False
        tt = v.type.tensor_type
        if not tt.HasField("shape"):
            return False  # rank unknown -> not a known shape
        dims = tt.shape.dim
        return all(d.HasField("dim_value") and d.dim_value > 0 for d in dims)

    # (model, {name: ValueInfoProto}) while fold() runs: value_info / input /
    # output do not change inside its round loop (only nodes and initializers
    # do), and rescanning them per Shape node was O(nodes x tensors).
    _vi_cache = None

    @staticmethod
    def _value_info(model, name):
        cache = ConstantFolder._vi_cache
        if cache is not None and cache[0] is model:
            return cache[1].get(name)
        for v in list(model.graph.value_info) + list(model.graph.input) \
                 + list(model.graph.output):
            if v.name == name:
                return v
        return None

    @staticmethod
    def _shape_of(model, name):
        v = ConstantFolder._value_info(model, name)
        if v is None:
            return None
        return [d.dim_value for d in v.type.tensor_type.shape.dim]

    @staticmethod
    def _eval(node, const, model):
        """用 numpy 计算单个节点的输出。返回 list[ndarray]（按 output 顺序）。"""
        ins = [const[i] for i in node.input if i and i in const]
        op = node.op_type

        def _attr_i(name, default=None):
            for a in node.attribute:
                if a.name == name:
                    return a.i
            return default

        def _attr_ints(name, default=None):
            for a in node.attribute:
                if a.name == name:
                    return list(a.ints)
            return default

        if op == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    return [numpy_helper.to_array(a.t)]
            return [np.array(0)]
        if op == "Shape":
            return [np.array(ConstantFolder._shape_of(model, node.input[0]),
                            dtype=np.int64)]
        if op == "Gather":
            axis = _attr_i("axis", 0)
            return [np.take(const[node.input[0]], const[node.input[1]], axis=axis)]
        if op == "ConstantOfShape":
            val = numpy_helper.to_array(
                next(a.t for a in node.attribute if a.name == "value"))
            shp = const[node.input[0]].astype(np.int64).tolist()
            return [np.full(shp, val.item())]
        if op == "Tile":
            return [np.tile(const[node.input[0]],
                            const[node.input[1]].astype(int).tolist())]
        if op == "Expand":
            return [np.broadcast_to(
                const[node.input[0]],
                const[node.input[1]].astype(int).tolist()).copy()]
        if op == "Concat":
            axis = _attr_i("axis", 0)
            return [np.concatenate(ins, axis=axis)]
        if op == "Mod":
            # fmod=0（默认）为符号随除数的取模（np.mod），fmod=1 为 C 风格余数
            fmod = _attr_i("fmod", 0)
            a, b = const[node.input[0]], const[node.input[1]]
            return [np.fmod(a, b) if fmod else np.mod(a, b)]
        if op == "Reshape":
            return [const[node.input[0]].reshape(
                const[node.input[1]].astype(int).tolist())]
        if op == "Flatten":
            axis = _attr_i("axis", 1)
            x = const[node.input[0]]
            if axis == 0:
                return [x.reshape(x.shape[0], -1)]
            if axis == x.ndim:
                return [x.reshape(1, -1)]
            return [x.reshape(int(np.prod(x.shape[:axis])), -1)]
        if op == "Transpose":
            perm = _attr_ints("perm", None)
            return [np.transpose(const[node.input[0]], perm)]
        if op == "Unsqueeze":
            axes = (const[node.input[1]].tolist() if len(node.input) > 1
                     else _attr_ints("axes", []))
            x = const[node.input[0]]
            for ax in sorted(axes):
                x = np.expand_dims(x, ax)
            return [x]
        if op == "Squeeze":
            axes = (const[node.input[1]].tolist() if len(node.input) > 1
                     else _attr_ints("axes", []))
            return [np.squeeze(const[node.input[0]],
                               axis=tuple(axes) if axes else None)]
        if op == "Cast":
            to = node.attribute[0].i
            if to == TensorProto.BFLOAT16:
                # Folded to its bf16 VALUE, held as float32 (see
                # _round_through_bf16): the plain `.get(to, float32)` dropped
                # the rounding the Cast exists to apply.
                return [_round_through_bf16(const[node.input[0]])]
            return [const[node.input[0]].astype(_NP_DTYPE.get(to, np.float32))]
        if op == "Slice":
            x = const[node.input[0]]
            starts = const[node.input[1]]
            ends = const[node.input[2]]
            axes = (const[node.input[3]].tolist() if len(node.input) > 3
                    else list(range(x.ndim)))
            steps = (const[node.input[4]].tolist() if len(node.input) > 4
                     else [1] * len(axes))
            idx = [slice(None)] * x.ndim
            for a, s, e, st in zip(axes, starts, ends, steps):
                idx[a] = slice(int(s), int(e), int(st))
            return [x[tuple(idx)]]
        if op == "ScatterND":
            data = const[node.input[0]].copy()
            idx = const[node.input[1]]
            upd = const[node.input[2]]
            red = None
            for a in node.attribute:
                if a.name == "reduction":
                    red = a.s.decode()
            if red == "add":
                np.add.at(data, tuple(idx.T), upd)
            else:
                for i in range(idx.shape[0]):
                    data[tuple(idx[i])] = upd[i]
            return [data]
        if op == "Range":
            return [np.arange(const[node.input[0]],
                              const[node.input[1]],
                              const[node.input[2]])]
        if op == "Where":
            return [np.where(const[node.input[0]],
                             const[node.input[1]],
                             const[node.input[2]])]
        # elementwise binary
        if op in ("Mul", "Add", "Div", "Sub", "Pow"):
            f = {"Mul": np.multiply, "Add": np.add, "Div": np.divide,
                 "Sub": np.subtract, "Pow": np.power}[op]
            out = f(ins[0], ins[1])
            # ONNX integer Div truncates toward zero, but np.divide promotes
            # int64/int64 to float64. That float64 then leaks into a shape
            # chain (Shape -> Gather -> Div -> Cast -> Unsqueeze) as an
            # initializer the runtime rejects ("unrecognized dtype
            # 'float64'"). A redundant int64 Cast downstream used to hide it;
            # eliminate_nop_cast drops that Cast the moment shape/dtype info
            # exists, exposing the wrong dtype.
            if op == "Div" and np.issubdtype(ins[0].dtype, np.integer) \
                    and np.issubdtype(ins[1].dtype, np.integer):
                out = np.trunc(out).astype(ins[0].dtype)
            return [out]
        if op in ("Neg", "Sin", "Cos", "Sqrt", "Floor"):
            f = {"Neg": np.negative, "Sin": np.sin, "Cos": np.cos,
                 "Sqrt": np.sqrt, "Floor": np.floor}[op]
            return [f(const[node.input[0]])]
        raise NotImplementedError(op)

    @staticmethod
    def _add_initializer(model, name, array, existing=None):
        """把 ndarray 作为 initializer 追加进 graph。返回是否真正物化。

        `existing` is the caller's live set of initializer names (fold keeps
        one instead of rebuilding it per call); it is updated here."""
        if existing is None:
            existing = {i.name for i in model.graph.initializer}
        if name in existing:
            return True
        if array.size * array.itemsize > (1 << 20):
            # 折叠产物 >1MB 不固化为 initializer：对 >2GB 模型会触发 proto
            # 序列化上限；直接给依赖它的下游算子当「已知常量」缓存即可。
            return False
        model.graph.initializer.append(
            numpy_helper.from_array(array, name=name))
        existing.add(name)
        return True

    @staticmethod
    def fold(model, max_rounds: int = None, verbose: bool = True,
             cleaned: bool = False):
        """迭代常量折叠，直到不动点或 max_rounds。原地修改 model。

        max_rounds defaults to VKOP_MAX_FOLD_ROUNDS env, or 25. A caller
        (onnx2vkop --max-fold-rounds) overrides both.

        cleaned=True: the caller has just run onnxoptimizer with (at least)
        this method's dead-code passes on `model`. When nothing folds, the
        closing onnxoptimizer + shape-inference round would then reproduce the
        model this method already shape-inferred on entry, and is skipped
        (~1 s per call on a 2 B LLM).
        """
        if max_rounds is None:
            max_rounds = _env_int("VKOP_MAX_FOLD_ROUNDS", 25)
        # 1a. 剥离大 initializer 的 raw_data：对大模型（>2GB proto 上限）shape
        #     inference 内部会 SerializeToString 整个 model 而失败。形状推断只
        #     需要形状/类型信息，权重字节无用。但小 initializer（int64 形状轴、
        #     常量标量，通常 <1MB）的值是 shape 链（Shape/Gather/Slice/Reshape）
        #     折叠的输入，剥掉会让下游 _eval 拿到空数组而静默失败，只剥大块。
        # Size from dims/dtype and presence from HasField: len(raw_data)
        # would copy every weight just to measure it.
        for init in model.graph.initializer:
            if init.HasField("raw_data") and _init_byte_len(init) > (1 << 20):
                init.raw_data = b""

        # 1. 形状推断（data propagation），给 Shape/ConstantOfShape 填 dim_value。
        try:
            model = shape_inference.infer_shapes(model, data_prop=True)
        except Exception as e:
            if verbose:
                print(f"[ConstantFolder] shape_inference failed ({e}), "
                      f"shape-based folding (Shape op) may be limited")

        const = ConstantFolder._collect_constants(model)
        total_folded = 0
        # >1MB 未物化、节点被保留的输出名：值已在 const 里，后续轮次不再
        # 重复求值（Constant 分支每轮都会被重新处理，大张量的外部数据
        # 重读一遍就是十几 GB IO）。
        kept_big = set()
        init_names = {i.name for i in model.graph.initializer}
        vi_map = {}
        for v in list(model.graph.value_info) + list(model.graph.input) \
                 + list(model.graph.output):
            vi_map.setdefault(v.name, v)  # first match, as the scan did
        ConstantFolder._vi_cache = (model, vi_map)
        try:
            for round_i in range(max_rounds):
                changed = False
                for node in list(model.graph.node):
                    if node.op_type not in ConstantFolder._FOLDABLE_OPS:
                        continue
                    if not node.output:
                        continue
                    # Constant 例外：_collect_constants 已把它的值收进 const 字典供
                    # 下游折叠使用，但节点本身仍要走一遍流程——物化成 initializer 并
                    # 删除。否则常量永远停留在 Constant 形态，DAG 阶段的按名查表
                    # （如 ReduceSum 从 inputs[1] 取 axes initializer）全部落空，
                    # 把 axes 静默当成空值处理。
                    if node.op_type != "Constant" and node.output[0] in const:
                        continue
                    if node.output[0] in kept_big:
                        continue
                    # 判定输入是否全部「已知常量」。
                    # Shape 特殊：输入本身不必是常量，只要形状在 value_info 全已知即可。
                    if node.op_type == "Shape":
                        ok = bool(node.input[0]) and \
                             ConstantFolder._shape_known(model, node.input[0])
                    elif node.op_type == "Constant":
                        ok = True
                    else:
                        ok = all(i in const for i in node.input if i)
                    if not ok:
                        continue
                    try:
                        outs = ConstantFolder._eval(node, const, model)
                    except Exception:
                        continue
                    materialized = True
                    for nm, arr in zip(node.output, outs):
                        const[nm] = arr
                        if not ConstantFolder._add_initializer(
                                model, nm, arr, init_names):
                            materialized = False
                            kept_big.add(nm)
                    # 有输出 >1MB 没物化成 initializer 时必须保留节点，否则下游
                    # 不可折叠算子（MatMul/Conv 等）的输入会悬空，图直接残废。
                    if materialized:
                        model.graph.node.remove(node)
                    changed = True
                    total_folded += 1
                if not changed:
                    break
        finally:
            ConstantFolder._vi_cache = None

        # 折叠后清死代码：删悬空节点 + 无用 initializer（eliminate_deadend 等）。
        # 只在模型能通过 proto 序列化（小模型）时跑；大模型直接跳过。
        # ByteSize() measures without building the serialized string (which
        # was a full copy of the model just to test the 2 GiB limit).
        try:
            fits = model.ByteSize() < (1 << 31)
        except Exception:
            fits = False
        if not fits or (cleaned and total_folded == 0):
            pass  # >2GB 模型无法序列化，跳过 onnxoptimizer 死代码清除
        else:
            try:
                model = optimizer.optimize(model, list(_FOLD_CLEANUP_PASS_LIST))
                # data_prop=True：折叠后 shape 链已变成带值的 initializer，
                # 不开 data_prop 的话 Reshape/Concat 等读不到值，形状推断
                # 会把刚折出来的具体形状又丢回 unknown。
                model = shape_inference.infer_shapes(model, data_prop=True)
            except Exception as e:
                # Not fatal (the folded graph is still valid), but the
                # dead-code cleanup did not run, so leftover chains cost ops.
                # An initializer type onnxoptimizer has no case for (fp8 /
                # int4 / fp4: "no supported data type: N") is the usual cause.
                print(f"[ConstantFolder] warning: post-fold cleanup skipped "
                      f"({type(e).__name__}: {e}); dead nodes may remain")

        if verbose:
            print(f"[ConstantFolder] folded {total_folded} nodes "
                  f"in {round_i + 1} rounds")
        return model


# onnxoptimizer's C++ backend serializes the whole proto. A model whose weights
# are loaded from external data holds them as raw_data in memory, so the
# serialized size blows past protobuf's 2 GiB limit -- and onnxoptimizer does
# not even raise, it silently returns a 0-node graph. Feeding it a value-free
# view (big initializers temporarily demoted to graph inputs) keeps the proto
# small enough to parse, which is what unlocks the structural passes on
# llm.onnx / DiT. ConstantFolder only folds tensors <= 1 MiB, so demoting above
# that cap costs it nothing.
_VIEW_DEMOTE_CAP = 1 << 20
_VIEW_MIN_INIT_BYTES = 3 * (1 << 30) // 2
# View-chain folding rounds. Env-overridable so a caller chasing a fold
# that doesn't quite converge can bump it without editing code.
_MAX_VIEW_ROUNDS = _env_int("VKOP_MAX_VIEW_ROUNDS", 3)


# Initializer element types onnxoptimizer's IR has no case for (measured on
# onnxoptimizer with onnx 1.19: each raises "no supported data type: N" as an
# initializer, and each is accepted as a graph input).
_ONNXOPT_UNSUPPORTED_INIT_TYPES = frozenset((
    TensorProto.FLOAT8E4M3FN, TensorProto.FLOAT8E4M3FNUZ,
    TensorProto.FLOAT8E5M2, TensorProto.FLOAT8E5M2FNUZ,
    TensorProto.UINT4, TensorProto.INT4, TensorProto.FLOAT4E2M1))


def _demote_large_initializers(model, pinned=(), by_size=True):
    """Move initializers carrying >= _VIEW_DEMOTE_CAP raw bytes out of the graph.

    `by_size=False` demotes only `pinned`. `pinned` names inline
    initializers demoted whatever their size: tensors
    whose identity matters to a later stage, which `eliminate_duplicate_
    initializer` must not merge into a lookalike. The quantizer's scale tables
    for streamed weights are the case: weight_stream finds each by NAME, and an
    nvfp4 per-tensor global is one fp32 value -- two weights with the same fp16
    absmax get the same one, the pass kept one name, and the writer then found
    no initializer for the other.

    Returns [(name, data_type, dims)] plus the list of graph inputs we had to
    synthesize, so _reattach_initializers can put everything back exactly.
    Initializers whose values live in the typed fields instead of raw_data are
    left in place -- we can only restore what we can byte-copy.

    The size test reads dims and dtype, never the payload: `len(init.raw_data)`
    would copy the weight to measure it, and on a model whose weights are in RAM
    (rather than an external file) that is a full pass over the model -- done
    twice, since the selection and the deletion were separate scans. One pass,
    collecting indices, replaces both.
    """
    graph = model.graph
    demoted = []
    big = []
    for idx, init in enumerate(graph.initializer):
        if not init.HasField("raw_data"):
            # Typed-field storage (float_data / int64_data): not byte-copyable,
            # so it is never demoted, whatever its size.
            continue
        if (init.name in pinned
                or (by_size and _init_byte_len(init) >= _VIEW_DEMOTE_CAP)):
            demoted.append((init.name, init.data_type, tuple(init.dims)))
            big.append(idx)
    for idx in reversed(big):
        del graph.initializer[idx]

    existing = {inp.name for inp in graph.input}
    added = []
    for name, dtype, dims in demoted:
        if name in existing:
            continue
        vi = graph.input.add()
        vi.name = name
        vi.type.tensor_type.elem_type = dtype
        for d in dims:
            vi.type.tensor_type.shape.dim.add().dim_value = d
        added.append(name)
    return demoted, added


def _raw_payload_of(src):
    """The payload bytes of a raw_map entry, or b"" when it has none.

    Accepts a TensorProto (the cheap form) or bytes (what callers passed
    before). This is the one place a weight-sized Python object is created, so
    it is only called for an initializer that actually needs restoring -- after
    fold() has emptied it, never as a guard.
    """
    if src is None:
        return b""
    if isinstance(src, (bytes, bytearray)):
        return bytes(src)
    return bytes(src.raw_data) if src.HasField("raw_data") else b""


def _has_raw_payload(src) -> bool:
    """Does a raw_map entry carry bytes, without copying them?

    The entry is either a TensorProto (the cheap form -- protobuf's bytes
    accessor returns a COPY, so holding messages instead of payloads is what
    keeps a hydrated 4-bit model from being doubled) or a plain bytes object
    (what every caller passed before, and what the small-tensor path still
    uses). `HasField` is a flag read; `len(src.raw_data)` would copy the weight.
    """
    if src is None:
        return False
    if isinstance(src, (bytes, bytearray)):
        return len(src) > 0
    return src.HasField("raw_data") and src.ByteSize() > 0


def _reattach_initializers(model, demoted, added_inputs, raw_map):
    """Undo _demote_large_initializers on the optimized graph.

    Only tensors a surviving node still reads come back (eliminate_deadend and
    eliminate_unused_initializer may legitimately have dropped the rest), and
    the synthetic inputs are removed so the graph contract the converter sees
    is unchanged.

    `raw_map` values are TensorProto messages when the caller held them (see
    optimize_model) and bytes otherwise; both are accepted. Reattaching from a
    message is a CopyFrom, which is the whole point: no Python bytes object the
    size of the weight is ever created.
    """
    graph = model.graph
    used = {inp for node in graph.node for inp in node.input}
    have = {init.name for init in graph.initializer}
    for name, dtype, dims in demoted:
        src = raw_map.get(name)
        if src is None or name in have or name not in used:
            continue
        if not _has_raw_payload(src):
            # Nothing to restore: fold already emptied it, or the bytes live in
            # a typed field (which the demote gate never selects).
            continue
        if isinstance(src, (bytes, bytearray)):
            init = graph.initializer.add()
            init.name = name
            init.data_type = dtype
            for d in dims:
                init.dims.append(d)
            init.raw_data = bytes(src)
        else:
            graph.initializer.add().CopyFrom(src)
        del raw_map[name]

    if added_inputs:
        keep = [inp for inp in graph.input if inp.name not in added_inputs]
        del graph.input[:]
        graph.input.extend(keep)


def _demote_external_initializers(model):
    """Move every initializer whose payload lives in an external file out of the graph.

    weight_stream leaves a large pass-through weight as an external reference,
    so it arrives here with no bytes. The structural passes do not care, except
    the ones that compare initializer *content*: to
    `eliminate_duplicate_initializer` two different 96 MB weights both look like
    the empty string, and it merges them (measured on text_encoder_tiny: 14
    distinct layer weights became 4, silently corrupting the model). Demoted to
    graph inputs for the duration of the passes they cannot be merged, and the
    dedup of the genuinely inline constants keeps working exactly as before --
    which is why this is a demotion and not a switch that turns the pass off.

    Returns `([(name, data_type, dims, [(key, value)])], added_input_names)`,
    enough for `_reattach_external_initializers` to restore the reference
    verbatim. Where it lands in the list does not matter: the side table records
    every blob offset, and appending is what `_reattach_initializers` already
    does for the inline-demoted weights, so the streamed and the hydrated
    conversion lay the blob out the same way.
    """
    graph = model.graph
    demoted = []
    for init in graph.initializer:
        if uses_external_data(init):
            demoted.append((init.name, init.data_type, tuple(init.dims),
                            [(e.key, e.value) for e in init.external_data]))
    for idx in reversed([i for i, init in enumerate(graph.initializer)
                         if uses_external_data(init)]):
        del graph.initializer[idx]

    existing = {inp.name for inp in graph.input}
    added = []
    for name, dtype, dims, entries in demoted:
        if name in existing:
            continue
        vi = graph.input.add()
        vi.name = name
        vi.type.tensor_type.elem_type = dtype
        for d in dims:
            vi.type.tensor_type.shape.dim.add().dim_value = d
        added.append(name)
    return demoted, added


def _reattach_external_initializers(model, demoted, added_inputs):
    """Undo _demote_external_initializers, with the payload still in its file.

    Which tensors come back follows `_reattach_initializers`: only what a
    surviving node still reads. A deferred weight no node reads is not an error
    here (a fusion that stopped needing a weight is a byte saving) -- the check
    that a *live* node still names a tensor the writer promised to stream is
    `weight_stream.verify_deferred`, which sees the finished DAG.
    """
    graph = model.graph
    used = {inp for node in graph.node for inp in node.input}
    have = {init.name for init in graph.initializer}
    for name, dtype, dims, entries in demoted:
        if name in have or name not in used:
            continue
        init = graph.initializer.add()
        init.name = name
        init.data_type = dtype
        for d in dims:
            init.dims.append(d)
        for key, value in entries:
            entry = init.external_data.add()
            entry.key, entry.value = key, value
        init.data_location = TensorProto.EXTERNAL

    if added_inputs:
        keep = [inp for inp in graph.input if inp.name not in added_inputs]
        del graph.input[:]
        graph.input.extend(keep)


# onnxoptimizer pass list. A module constant so tools/ablate.py can enumerate
# the same list it subtracts from via VKOP_NO_PASSES (mirrored by VKOP_NO_FUSIONS
# for the DAG passes) -- which pass pays for which model is a measurement, not
# a property of the pass.
ONNXOPTIMIZER_PASSES = [
    "eliminate_nop_cast",
    "eliminate_deadend",
    "eliminate_identity",
    "eliminate_nop_dropout",
    "eliminate_nop_monotone_argmax",
    "eliminate_nop_pad",
    "eliminate_nop_transpose",
    "eliminate_unused_initializer",
    "fuse_consecutive_squeezes",
    "fuse_consecutive_unsqueezes",
    "fuse_consecutive_transposes",
    "fuse_add_bias_into_conv",
    "fuse_bn_into_conv",
    # 形状/常量相关 pass（onnxoptimizer 原生，先尽力折叠 Shape/Gather/Slice-after-Shape）。
    # 注意：不要加 extract_constant_to_initializer——它把 Constant 节点的
    # value 属性搬成 initializer，而 fold() 会为绕开 proto 2GB 上限原地剥掉
    # 所有 initializer 的 raw_data；这些搬运来的字节不在调用方的 raw_map
    # （按原始 initializer 建）里，折叠后无法还原，最终在 save_to_binary
    # 的 to_array 处报 "cannot reshape array of size 0"。Constant 节点由
    # ConstantFolder 直接折进 const 字典，活着的常量在 DAG 落盘前由
    # prune_and_materialize 物化（读属性原始字节，无损）。
    "eliminate_shape_gather",
    "eliminate_slice_after_shape",
    "eliminate_shape_op",
    "eliminate_nop_reshape",
    # 折叠 Shape/Slice 链会产出大量内容相同的 int64 常量，且 llm 的 rotary 分支
    # 里整段重复子图成对出现。value-free view 上实测：节点 3813->3408、初始器条目
    # 2541->689，重挂权重后无悬空输入。llm 的 decode 是权重带宽受限（3.205 GiB/步），
    # 所以这两条在 llm 上只是"不伤害"；它们省的是重复计算与重复字节，在
    # 非带宽受限的模型（小 CNN、visual、大 batch prefill）和带 tied/复制权重的
    # 模型上是真收益，且节点更少 = descriptor/VMA 分片更少、大图转换更快。
    "eliminate_common_subexpression",
    "eliminate_duplicate_initializer",
]


# Fusions the converter is not allowed to skip. Attention is one of them: the
# fold is what turns the MatMul/Softmax/MatMul chain into the single Attention
# op the runtime schedules, so an "ablated attention" build is not a slower
# baseline but a different graph with an untracked numerics path (the old
# llm_noattn control was exactly that). A VKOP_NO_FUSIONS entry naming one of
# these is reported and ignored.
ALWAYS_ON_FUSIONS = frozenset({"fuse_into_attention"})


def _disabled_passes(env_var):
    """Names subtracted from a pass list by an env var (comma separated)."""
    return {p.strip() for p in os.environ.get(env_var, "").split(",") if p.strip()}


def _disabled_split(env_var, universe):
    """Split an ablation list into names that exist and names that do not.

    The notices used to echo the requested list back, so an ablation list with
    one letter transposed printed as though it had disabled something while it
    disabled nothing -- the resulting A/B number measures the same pipeline
    twice. Callers keep subtracting the whole set (unknown names can only ever
    match nothing); this exists so the log can say which is which.
    """
    off = _disabled_passes(env_var)
    return sorted(off & universe), sorted(off - universe)


class ONNXOptimizer:
    """Class for optimizing ONNX models."""

    @staticmethod
    def optimize_model(onnx_model, batch_size: int = 1, pinned=()):
        """Optimize the ONNX model using ONNX's built-in optimizer.

        `pinned`: inline initializers kept out of the passes (demoted to inputs
        and restored verbatim), see _demote_large_initializers.

        先跑 onnxoptimizer 的结构化 pass，再做常量折叠：
          优先用内置 ConstantFolder（纯 numpy，无外部依赖，与 onnxsim 等价地
          把 Constant/ConstantOfShape/Shape/Tile/ScatterND/Expand/常量 Gather
          等元算子整段折叠成 initializer）。若装了 onnxsim 也作为可选增强。
        失败自动回退到 onnxoptimizer + shape_inference。
        """
        matching, stray = _disabled_split("VKOP_NO_PASSES", set(ONNXOPTIMIZER_PASSES))
        off = set(matching) | set(stray)
        passes = [p for p in ONNXOPTIMIZER_PASSES if p not in off]
        if off:
            print(f"[ablate] onnxoptimizer passes disabled: {matching}")
            if stray:
                print(f"[ablate] VKOP_NO_PASSES names no onnxoptimizer pass: {stray}")
        initializer_names = {init.name for init in onnx_model.graph.initializer}
        actual_inputs = [inp for inp in onnx_model.graph.input if inp.name not in initializer_names]

        input_shapes = {}
        for inp in actual_inputs:
            name = inp.name
            tensor_type = inp.type.tensor_type
            dim = tensor_type.shape.dim
            # assert len(dim) == 4, "Input shape must be 4D"
            fixed_shape = []
            for _axis, d in enumerate(dim):
                if d.HasField("dim_value"):
                    fixed_shape.append(d.dim_value)
                elif d.HasField("dim_param"):
                    # Only the BATCH axis (0) gets the concrete batch_size; any
                    # other symbolic dim stays dynamic (-1). Substituting
                    # batch_size for EVERY dim_param fabricated seq=1 (and
                    # kv_len=1) on a dynamic graph, and onnxsim's shape
                    # inference then believed the fabricated size: the
                    # unit-axis Transpose pass saw [1,1,4,128] for an H3 K
                    # transpose whose real shape is [1,seq,4,128], "proved" it
                    # moved only size-1 axes, and rewrote a real transpose into
                    # a Reshape -- breaking the opt-in H3 attention fusion
                    # (test_h3_attention::test_cli_opt_in_runs_after_bf16_domain).
                    # A concrete dim the model never declared is a wrong answer
                    # waiting to happen; -1 keeps onnxsim from folding on a lie.
                    fixed_shape.append(batch_size if _axis == 0 else -1)
                else:
                    fixed_shape.append(1)
            input_shapes[name] = fixed_shape

        # raw_map is the byte source for everything fold() strips; build it
        # before the view demotes initializers out of the graph.
        #
        # It holds the TensorProto MESSAGES, not their bytes. `init.raw_data`
        # returns a copy -- protobuf cannot hand out a view of a bytes field --
        # so the obvious `{init.name: init.raw_data}` doubles every weight held
        # in the proto. On a streamed model that is free (the bytes are in the
        # external file and raw_data is empty), which is why it went unnoticed;
        # under `-q int4` every weight is hydrated first, and the copy turned
        # 47.7 GiB into 95 GiB on a 62 GB machine. A message reference costs
        # nothing (measured: +0.000 GiB for 2 GiB of weights), and the bytes are
        # reached through `.raw_data` at the few points that need them.
        raw_map = {init.name: init for init in onnx_model.graph.initializer}
        # From dims and dtype, not by summing the payloads: this only needs the
        # total, and reading raw_data here would copy every weight again.
        total_init_bytes = sum(_init_byte_len(init)
                               for init in onnx_model.graph.initializer)

        demoted: List = []
        added_inputs: List = []
        # Tensors whose payload weight_stream left in the external data file have
        # no bytes here for any pass to compare, so they come out of the graph for
        # the duration of the passes and go back (still as references) at the end.
        ext_demoted, ext_added = _demote_external_initializers(onnx_model)
        if ext_demoted:
            print(f"[optimize] external-payload view: {len(ext_demoted)} "
                  f"initializer(s) whose bytes are still in the data file "
                  f"demoted to inputs for the passes")
        pinned = {name for name in pinned}
        # onnxoptimizer refuses a whole model that holds one initializer of a
        # type it has no case for ("no supported data type: 23"), and the
        # caller then runs NONE of its structural passes: an imported NVFP4 /
        # int4 / fp8 checkpoint, or a streamed nvfp4 scale table, came out with
        # every Shape/Gather/Concat chain unfolded (GLM-Edge: 1804 ops instead
        # of 1020, decode 15.6 -> 8.1 ms/token once fixed). The same tensors
        # are accepted as graph INPUTS, so they sit the passes out that way,
        # with their real type, and come back verbatim.
        unsupported = {init.name for init in onnx_model.graph.initializer
                       if init.data_type in _ONNXOPT_UNSUPPORTED_INIT_TYPES}
        if unsupported:
            print(f"[optimize] {len(unsupported)} initializer(s) of a type "
                  f"onnxoptimizer cannot hold (fp8/int4/uint4/fp4) kept out "
                  f"of the passes")
        pinned |= unsupported
        by_size = total_init_bytes >= _VIEW_MIN_INIT_BYTES
        if by_size or pinned:
            demoted, added_inputs = _demote_large_initializers(
                onnx_model, pinned, by_size=by_size)
            print(f"[optimize] value-free view for onnxoptimizer: "
                  f"{len(demoted)} initializer(s) demoted to inputs "
                  f"({total_init_bytes >> 20} MiB of weights)")

        optimized_model = None
        # The interleaved rounds are for a value-free view, whatever made it
        # value-free: folding a Shape/Slice/Gather chain is what creates the dead
        # ends eliminate_deadend then cleans, and one round before folding finds
        # nothing. Keying this only on the 1.5 GiB inline-bytes gate silently
        # cost a streamed model 33 folded nodes (llm.onnx: 819 nodes instead of
        # 786, three fewer constants) because its weights were never in RAM to
        # be counted.
        if demoted or ext_demoted:
            # Interleave structural passes with constant folding until the node
            # count stops moving: folding a Shape/Slice chain is what creates
            # the dead ends and nop Reshape/Concat that eliminate_deadend and
            # friends clean up, so one pass round before folding finds nothing.
            optimized_model = onnx_model
            prev_nodes = -1
            for round_i in range(_MAX_VIEW_ROUNDS):
                cur_nodes = len(optimized_model.graph.node)
                if cur_nodes == prev_nodes:
                    break
                prev_nodes = cur_nodes
                cleaned = False
                try:
                    nxt = optimizer.optimize(optimized_model, passes)
                    if nxt is not None and len(nxt.graph.node) > 0:
                        optimized_model = nxt
                        cleaned = _FOLD_CLEANUP_PASSES.issubset(passes)
                    else:
                        print("[optimize] onnxoptimizer returned an empty graph; "
                              "keeping the folded view")
                except Exception as e:
                    print(f"[optimize] onnxoptimizer skipped ({e})")
                optimized_model = ConstantFolder.fold(
                    optimized_model, verbose=(round_i == 0), cleaned=cleaned)
            _reattach_initializers(optimized_model, demoted, added_inputs, raw_map)
            # fold() strips raw_data from anything above its own 1 MiB cap; the
            # demoted weights are back, the survivors just need their bytes.
            # _raw_payload_of is read only for an initializer that is actually
            # empty, so the copy is bounded by what fold stripped.
            for init in optimized_model.graph.initializer:
                if init.raw_data:
                    continue
                data = _raw_payload_of(raw_map.get(init.name))
                if data:
                    init.raw_data = data

        else:
            try:
                optimized_model = optimizer.optimize(onnx_model, passes)
            except Exception as e:
                # Large models (>2GB serialized proto, e.g. llm.onnx) cannot pass
                # through onnxoptimizer's C++ backend which serializes the model.
                # Fall back to ConstantFolder-only (pure numpy, no serialization).
                print(f"[optimize] onnxoptimizer skipped ({e}); using ConstantFolder only")
                optimized_model = onnx_model

            # onnxoptimizer's C++ backend serializes the model internally; for a
            # >2GB model (weights loaded as external data → raw_data in memory) it
            # does NOT raise but silently returns a degenerate graph with 0 nodes
            # (only the "IR version too old" warning is printed). Detect that and
            # fall back to the un-optimized model so ConstantFolder still sees the
            # full graph. Without this guard the converter writes a 96-byte empty
            # vkopbin and the runtime sees no graph inputs.
            if optimized_model is not None and len(onnx_model.graph.node) > 0 and \
                    len(optimized_model.graph.node) == 0:
                print("[optimize] onnxoptimizer returned an empty graph "
                      "(model too large to serialize); using ConstantFolder only")
                optimized_model = onnx_model

            # 常量折叠：内置 ConstantFolder（纯 numpy，无外部依赖）。
            # 把 Constant/ConstantOfShape/Shape/Tile/ScatterND/Expand/常量 Gather/
            # Sin/Cos/Reshape/Concat 等输入全常量的算子整段折叠成 initializer。
            # fold() 内部会剥离 initializer 的 raw_data 以绕开 proto 2GB 上限，
            # 这里在折叠后按名字把权重字节还原，保证返回的 model 权重完整可用。
            #
            # fold() clears raw_data IN PLACE, and on these paths it may be
            # running on the very object raw_map points at (both fallbacks below
            # assign `optimized_model = onnx_model`). Clearing a message clears
            # every reference to it, so the bytes must be taken before fold --
            # but only then. When onnxoptimizer succeeded it handed back a
            # rebuilt model, fold clears that copy's messages, and raw_map's
            # still hold theirs.
            pre_fold: Dict[str, bytes] = {}
            if optimized_model is onnx_model:
                for init in optimized_model.graph.initializer:
                    # Size from dims/dtype first: reading raw_data to measure it
                    # would copy the weight, which is the thing being avoided.
                    if _init_byte_len(init) > (1 << 20):
                        pre_fold[init.name] = init.raw_data
            optimized_model = ConstantFolder.fold(optimized_model, verbose=True)
            for init in optimized_model.graph.initializer:
                data = pre_fold.get(init.name) or _raw_payload_of(
                    raw_map.get(init.name))
                if data and not init.raw_data:
                    init.raw_data = data

        # 若装了 onnxsim，再跑一遍作为增强（兜底 ConstantFolder 未覆盖的算子，
        # 如更复杂的 data-dependent 折叠）。失败则忽略——ConstantFolder 已覆盖主路径。
        #
        # 大模型（initializer 权重 >1GB）跳过 onnxsim：它对 LLM 这种动态 shape
        # 模型几乎无收益，却要额外拷一份 stripped dict（数 GB）+ 内部序列化，
        # 叠加 raw_map 的权重副本导致 OOM。ConstantFolder 已是主路径，跳过安全。
        _total_init_bytes = sum(_init_byte_len(init)
                                for init in optimized_model.graph.initializer
                                if init.HasField("raw_data"))
        if _onnxsim_simplify is not None and _total_init_bytes < (1 << 30):
            # onnxsim 同样会在内部序列化整个 model（>2GB 直接崩），所以权重不进它
            # 的视图。
            #
            # The weights are DEMOTED to graph inputs for the run, not blanked
            # in place. A blanked initializer is still a constant to onnxsim:
            # its fuse passes (BN->Conv, Add->bias, ...) and the duplicate-
            # initializer pass read the empty payload as the tensor's value,
            # and a node they rewrite gets a NEW initializer computed from
            # nothing, which the name-keyed restore below can never repair.
            # As an input the tensor has a dtype and a shape and no value, so
            # onnxsim can neither fold nor fuse it -- the same reason the
            # onnxoptimizer passes get a value-free view
            # (_demote_large_initializers). The view is a copy, so a failed
            # run leaves optimized_model exactly as it was.
            weighted = {init.name for init in optimized_model.graph.initializer
                        if init.HasField("raw_data")
                        and _init_byte_len(init) > 0}
            view = onnx.ModelProto()
            view.CopyFrom(optimized_model)
            sim_demoted, sim_added = _demote_large_initializers(
                view, pinned=weighted, by_size=False)
            try:
                simplified, check = _onnxsim_simplify(
                    view, overwrite_input_shapes=input_shapes)
                if check:
                    _reattach_initializers(
                        simplified, sim_demoted, sim_added,
                        {init.name: init
                         for init in optimized_model.graph.initializer
                         if init.name in weighted})
                    optimized_model = simplified
                    print("[optimize] onnxsim enhancement OK")
                else:
                    print("[optimize] onnxsim check failed; result discarded")
            except Exception as e:
                # ConstantFolder 已是主路径，onnxsim 失败不影响 -- but say why.
                print(f"[optimize] onnxsim skipped "
                      f"({type(e).__name__}: {e})")
            del view
        elif _onnxsim_simplify is not None:
            print(f"[optimize] onnxsim skipped (large model, "
                  f"{_total_init_bytes >> 20} MB initializers)")

        # The external-payload view closes here, after every pass that could
        # compare initializer content. Restoring the reference (not the bytes --
        # those never entered this process) is what makes the caller's graph
        # contract identical to the non-streamed one.
        if ext_demoted:
            _reattach_external_initializers(optimized_model, ext_demoted,
                                            ext_added)

        return optimized_model

    @staticmethod
    def is_topologically_sortable(graph):
        """Check if the graph is topologically sortable."""
        nodes = list(graph.node)
        n = len(nodes)

        # Step 1: 构建 tensor -> producing node index 映射
        produced_by = {}
        for idx, node in enumerate(nodes):
            for out in node.output:
                if out == "":  # 跳过空输出（虽然罕见）
                    continue
                if out in produced_by:
                    raise ValueError(f"Tensor '{out}' is produced by multiple nodes!")
                produced_by[out] = idx  # 记录生产者索引

        # 初始可用张量: inputs + initializers
        initial_tensors = {inp.name for inp in graph.input}
        initial_tensors.update(init.name for init in graph.initializer)

        # Step 2: 计算每个节点的入度（依赖的未满足输入数）
        in_degree = [0] * n
        dependents = defaultdict(list)  # idx -> list of dependent node indices

        for idx, node in enumerate(nodes):
            unmet = 0
            for inp in node.input:
                if inp == "":
                    continue
                if inp in initial_tensors:
                    continue
                if inp in produced_by:
                    producer_idx = produced_by[inp]
                    dependents[producer_idx].append(idx)
                    unmet += 1
                else:
                    raise ValueError(f"Input tensor '{inp}' is not defined in the graph!")
            in_degree[idx] = unmet

        # Step 3: Kahn's algorithm using indices
        queue = deque()
        for i in range(n):
            if in_degree[i] == 0:
                queue.append(i)

        executed = 0
        while queue:
            u = queue.popleft()
            executed += 1
            for v in dependents[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    queue.append(v)

        if executed != n:
            raise ValueError("Graph has a cycle or unresolved dependencies!")
        return True


# Names ops/Ops.hpp::convert_opstring_to_enum resolves to a real OpType.
# Anything else resolves to OpType::UNKNOWN, and core/runtime.cpp:702 then skips
# the node outright ("make it as input for next ops") — so a fusion pass that
# invents an op name does not fail, it silently deletes the node and every
# consumer reads an unwritten buffer. Four passes shipped that way
# (SkipLayerNormalization / BiasGelu / MatMulGelu / EmbeddingLayerNormalization /
# BertEncoder; fuse_into_attention's "Attention" was a fifth, dormant until
# ops/Attention.hpp gave it a real runtime op).
# _check_no_unknown_op below turns that class into a hard conversion error.
# tests/test_fusion_op_types.py re-derives this set from ops/Ops.hpp, so it
# cannot rot silently.
RUNTIME_OPS = frozenset({
    "Add", "ArgmaxEmbed", "Atan", "Attention", "AveragePool", "BatchNorm", "BatchNormalization", "Cast",
    "Clip", "Concat", "Conv", "Conv1D", "Conv1d", "Conv2d", "ConvTranspose",
    "Cos", "CumSum", "Cumsum", "DequantizeLinear", "Div",
    "EmbeddingForward", "Equal", "Erf", "Expand", "Floor", "FusedElemwise",
    "Gather", "GatedDeltaNet", "Gemm", "GlobalAveragePool", "GridSample",
    "InstanceNorm", "InstanceNormalization", "LayerNorm", "LayerNormalization",
    "LinearAttention", "MatMul", "Max",
    "MaxPool", "MaxPool2d", "Min", "Mod", "MoeDown", "MoeGateUp",
    "Mul", "Neg", "Nms", "NonZero", "Pad", "Pow", "PRelu", "QuantizeLinear",
    "RMSNorm", "Range", "Reduce", "ReduceMean", "Relu", "Reshape", "Resize",
    "RotaryEmbedding", "ScatterElements", "ScatterND", "Shape", "Sigmoid",
    "Sin", "Slice", "Softmax", "Softplus", "Split", "Sqrt", "Squeeze", "Sub",
    "Tanh", "TopK", "Transpose", "Unsqueeze", "Where", "KVCompact",
})


class UnknownFusedOpError(RuntimeError):
    """A fusion pass emitted an op type the runtime cannot build.

    Deliberately fatal: MultiRoundOptimizer re-raises it instead of logging and
    continuing, because by the time it is raised the pass has already rewritten
    the graph — continuing would ship the broken artifact.
    """


class GraphIntegrityError(RuntimeError):
    """A pass left the graph unsound (stranded input/output/op type).

    Raised by MultiRoundOptimizer._audit_graph straight after the pass that did
    it, so the message can name the pass. Deliberately fatal: unlike an
    exception thrown out of a folder (which is rolled back and the pass skipped,
    because that pass declared itself unable to match), this is a pass that
    REPORTED success while having broken the graph -- carrying on would hide
    that.
    """


@dataclass
class OptimizationStats:
    """Class for storing optimization statistics."""

    nodes_before: int = 0
    nodes_after: int = 0
    initializers_before: int = 0
    initializers_after: int = 0
    rounds_executed: int = 0
    patterns_fused: Dict[str, int] = field(default_factory=dict)
    passes_applied: List[str] = field(default_factory=list)

    def report(self):
        print("=== Optimization Report ===")
        print(
            f"Node :{self.nodes_before} → {self.nodes_after} (reduce {self.nodes_before - self.nodes_after})"
        )
        print(
            f"Initializer :{self.initializers_before} → {self.initializers_after} "
            f"(reduce {self.initializers_before - self.initializers_after})"
        )
        print(f"Rounds :{self.rounds_executed}")
        if self.patterns_fused:
            print("Fused Pattern:")
            for pattern, count in sorted(self.patterns_fused.items(),
                                         key=lambda kv: (-kv[1], kv[0])):
                print(f"  - {pattern}: {count}")


def _check_no_unknown_op(pass_name, dag_model, nodes_before):
    """Fail the conversion if a pass just added a node the runtime can't build.

    Only nodes the pass *added* are checked: unknown op types already present in
    the input graph are the runtime's long-standing "skip and continue" behavior
    and not this guard's business.
    """
    for name in set(dag_model.nodes) - nodes_before:
        op_type = dag_model.nodes[name].op_type
        if op_type not in RUNTIME_OPS:
            raise UnknownFusedOpError(
                f"pass '{pass_name}' emitted op type '{op_type}', which "
                f"ops/Ops.hpp::convert_opstring_to_enum does not know. The "
                f"runtime would resolve it to OpType::UNKNOWN and skip the node "
                f"(core/runtime.cpp:702), leaving its output uninitialized. "
                f"Either fold the pattern onto an existing runtime op or add "
                f"the op to the runtime before registering this pass."
            )


# Pass ordering, in two levels.
#
# The registry used to order passes purely by an integer `priority`, and the
# integers collided: 55 registrations carried 33 distinct values, with 100
# claimed by five passes and 75 by five more. On a collision the effective
# order was whatever order register_pass happened to see, so the sequence a
# conversion actually ran was not readable from the registration site -- the
# only record of it was the prose above each pass ("must run before
# fuse_elemwise_chain (60)").
#
# A `PassTier` names the intent (what a pass needs to be true about the graph
# when it runs) and fixes the order BETWEEN intents; `priority` now only
# breaks ties INSIDE one tier, which is the one place a fine-grained number
# still makes sense and where it no longer silently reorders unrelated passes.
#
# Tiers run in the order they are listed below. `priority` orders passes
# *inside* one tier and nothing else, so two passes whose priorities collide
# can no longer swap each other's position across the whole pipeline.
#
# The names are plain strings rather than enum members so a mis-spelled tier is
# a KeyError at registration (loud, immediate) instead of an accidental new
# tier sorting somewhere arbitrary.
class PassTier:
    """Graph-shape contract a pass needs, and its place in the fixed order."""

    # Drop no-op structure. Nothing has been rewritten yet, so every later
    # tier may assume the graph has been through a pass that deletes Identity
    # / redundant Cast / a nop Reshape.
    CLEANUP = "cleanup"

    # dtype-domain surgery: fp32 islands, cast-wrapped inner ops. Runs after
    # CLEANUP so a Cast that only existed to undo a deleted nop is already
    # gone, and before the fusions that would otherwise swallow the island's
    # boundary Casts.
    DTYPE_DOMAIN = "dtype-domain"

    # Layout/alias folds -- Transpose into an attribute, Expand that only
    # broadcasts, unit-axis Transpose -> Reshape, redundant Shape. These change
    # what a tensor *is* (rank/stride) without changing what it computes, and
    # the pattern fusions read ranks off the folded form.
    LAYOUT = "layout"

    # Conv-family folds. They consume the Conv/BN/Add/activation chain and must
    # be complete (including the whole-input Conv -> MatMul lowering) before
    # CONV_LAYOUT labels whatever Convs survive.
    CONV = "conv"

    # Conv weight-image layout: an annotation over the survivors, not a
    # rewrite. Must see every Conv that will ship, and nothing after it may
    # create one.
    CONV_LAYOUT = "conv-layout"

    # Norm / rope / reduce / Gemm lowerings: the "one math op per dispatch"
    # folds that the attention and matmul-epilogue tiers then read.
    NORM_ROPE = "norm-rope"

    # Attention: the MatMul/Softmax/MatMul fold, the KV-cache rewire, the
    # seq-major head fold, the QKV component split. Needs NORM_ROPE's RMSNorm
    # and RotaryEmbedding nodes to exist, and the K Transpose already folded
    # into transB.
    ATTENTION = "attention"

    # MatMul epilogue folds -- swiglu gate/up/down, column bias/scale.
    # Attach to a MatMul already in its final shape (transB set, any QDQ
    # payload folded in). Before ELEMWISE because the gate/up/down matchers
    # need to see the Sigmoid/Mul chain as separate nodes; after it, those
    # nodes are one FusedElemwise and the pattern is gone.
    MATMUL_EPILOGUE = "matmul-epilogue"

    # The generic elemwise chain fuser. Deliberately LAST among the rewrites
    # that SWALLOW patterns: it will consume anything the more specific passes
    # above failed to claim, so running it earlier would starve them.
    ELEMWISE = "elemwise"

    # Folds that read a FusedElemwise ELEMWISE produced (the scale+bias
    # epilogue attaches to a MatMul once the Mul/Add chain around it has
    # collapsed into one node). Must sort after ELEMWISE for that reason --
    # merging it into MATMUL_EPILOGUE would run it before the chain exists.
    POST_ELEMWISE = "post-elemwise"

    # Delete-dead-node bookkeeping, after every rewrite, so it sees the
    # orphans they created.
    PRUNE = "prune"

    # Declared-form insertions that happen once the graph is final (logits
    # last-row). Before PRUNE: the three initializers the declared form
    # inserts have to be in place for the same round's materialization, and
    # the slice must be inserted while the LM head MatMul is still the last
    # node that wants to fold into it.
    DECLARED_FORM = "declared-form"

    ORDER = (CLEANUP, DTYPE_DOMAIN, LAYOUT, CONV, CONV_LAYOUT, NORM_ROPE,
             ATTENTION, MATMUL_EPILOGUE, ELEMWISE, POST_ELEMWISE, DECLARED_FORM,
             PRUNE)
    _RANK = {tier: rank for rank, tier in enumerate(ORDER)}

    @classmethod
    def rank(cls, tier: str) -> int:
        """Position of a tier in the fixed order (lower runs first)."""
        return cls._RANK[tier]


class OptimizationPass:
    def __init__(self, name: str, priority: int = 0, tier: str = "cleanup"):
        self.name = name
        self.priority = priority
        # Which graph-shape contract this pass needs. Ordered by PassTier.rank,
        # NOT by `priority` -- see the PassTier comment. The default is the
        # tier that makes the fewest assumptions, so a pass registered without
        # naming one can only remove no-op nodes, never reorder the fusions.
        self.tier = tier
        # Registry position, filled by register_pass. It is the FINAL sort key,
        # so two passes with the same tier and priority keep the order the
        # registry lists them in -- which is the order this pipeline had before
        # tiers existed. That matters where the order is load-bearing but the
        # priority never said so: fuse_swiglu_down_proj must run before
        # fuse_col_scale (both were 62), because a column scale attached to the
        # down-projection MatMul gives it a third input and the down fold then
        # declines it (`len(inputs) != 2`), silently losing the fold.
        self.seq = 0

    @property
    def order_key(self):
        """(tier rank, -priority, registry position): the optimizer's sort key.

        Tier decides the order BETWEEN passes with different graph-shape
        requirements; priority and then registry position order passes that
        share one. All three components are visible at the registration site,
        which is the whole point -- the old key was a single colliding integer,
        so the real order was an accident of append order.
        """
        return (PassTier.rank(self.tier), -self.priority, self.seq)

    def apply(self, dag_model) -> bool:
        raise NotImplementedError("Subclass must implement this method")

    def __repr__(self):
        return f"OptimizationPass({self.name}, priority={self.priority})"


class PatternBasedFusionPass(OptimizationPass):
    def __init__(self, name: str, pattern_matcher: Callable, folder: Callable,
                 priority: int = 0, tier: str = "cleanup"):
        super().__init__(name, priority, tier)
        self.pattern_matcher = pattern_matcher
        self.folder = folder

    def apply(self, dag_model) -> int:
        """Number of matches fused (0 = graph unchanged)."""
        fused = 0
        for match in self.pattern_matcher(dag_model):
            before = set(dag_model.nodes)
            if self.folder(dag_model, match):
                _check_no_unknown_op(self.name, dag_model, before)
                fused += 1
        return fused


class ConvWeightLayoutPass(OptimizationPass):
    """Annotate every Conv with the weight-image layout its consumer reads.

    A Conv weight is uploaded as an image, and the image conv shader addresses
    it through two push-constant fields, `transpose` and `pack`
    (ops/Conv2d.hpp GPUConv2dParam, shaders/image/conv2d.comp). The runtime used
    to decide both at load time from a name -> op_type map plus the weight's
    geometry (core/runtime.cpp:313-319 and the two initializer loaders). That
    map is a plain unordered_map assigned last-writer-wins, so a weight shared
    by two consumers took whichever node was walked last, and the transpose flag
    was applied without a rank guard -- a rank-5 Conv3d weight got transpose=1
    and Tensor::getGPUShape then invented a batch/chan for it.

    This pass decides the same layout where the rest of them are decided (the
    converter), and writes it on the node as `weight_transpose` / `weight_pack`,
    so the runtime only reads it. The rule matches what the runtime computed for
    a 4-D weight, and stops claiming a layout for a rank the image path cannot
    address at all (Conv2dImage::execute indexes weight_shape[0..3] and throws
    below rank 4).

    Inert on the buffer backend: Conv2dBufferPC has no transpose/pack field, so
    a model that runs its Convs as SSBOs is unaffected by either value.
    """

    _OPS = ("Conv", "Conv2d")

    def __init__(self, priority: int = 71):
        super().__init__("annotate_conv_weight_layout", priority,
                         tier=PassTier.CONV_LAYOUT)

    @staticmethod
    def _weight_rank(dag_model, producer, weight_name):
        """Rank of a Conv weight, or None if it is not (yet) a constant.

        A weight may still be a Constant *node* when this runs: the pass sits at
        priority 71 and prune_and_materialize, which folds a live Constant into
        an initializer, runs at 0. Reading the rank off the node keeps the
        annotation independent of the round count -- otherwise
        VKOP_MAX_FUSE_ROUNDS=1 would leave the Conv unannotated and the
        converter's fail-closed check would reject an otherwise fine model.
        """
        init = dag_model.initializers.get(weight_name)
        if init is not None:
            return len(init.dims)
        node = producer.get(weight_name)
        if node is not None and node.op_type == "Constant":
            value = node.attributes.get("value")
            # Scalar Constant forms materialize as shape [1]; a scalar Conv
            # weight is meaningless but must not slip past the rank rule.
            return value.ndim if isinstance(value, np.ndarray) else 1
        return None

    def apply(self, dag_model) -> int:
        producer, _ = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        changed = 0
        for node in list(dag_model.nodes.values()):
            if node.op_type not in self._OPS or len(node.inputs) < 2:
                continue
            rank = self._weight_rank(dag_model, producer, node.inputs[1]["name"])
            if rank is None:
                # A non-constant weight carries no image (the runtime's flags
                # only ever landed on initializer tensors). Leave it alone.
                continue
            # 4-D weights pack their channel group into the image width; any
            # other rank has no folded addressing and no correct transpose, so
            # claim neither.
            want = {"weight_transpose": 1 if rank == 4 else 0,
                    "weight_pack": 1 if rank == 4 else 0}
            if node.attributes is None:
                node.attributes = {}
            if any(node.attributes.get(k) != v for k, v in want.items()):
                node.attributes.update(want)
                changed += 1
        return changed


class MultiRoundOptimizer:
    def __init__(self, max_rounds: int = None, skip: dict = None):
        self.passes: List[OptimizationPass] = []
        # name -> reason: passes the converter drops because the artifact it
        # is building cannot run their output (e.g. the SwiGLU folds under
        # --act fp32, see ModelConverter._fusions_the_target_cannot_run).
        # Unlike VKOP_NO_FUSIONS this is not an ablation: it is decided from
        # the conversion's own settings, and each skip says why.
        self.skip = dict(skip or {})
        # Every name this optimizer was asked to register, including the ones
        # VKOP_NO_FUSIONS dropped. warn_unknown_disabled needs the full set: a
        # disabled pass is absent from self.passes, so judging the ablation
        # list against self.passes would call a correct --no-fusions a typo.
        self.known_passes: set = set()
        # None -> VKOP_MAX_FUSE_ROUNDS env (default 10). A caller that
        # explicitly passes an int wins over the env.
        self.max_rounds = (
            max_rounds if max_rounds is not None
            else _env_int("VKOP_MAX_FUSE_ROUNDS", 10)
        )
        self.stats = OptimizationStats()

    def register_pass(self, pass_instance: OptimizationPass):
        self.known_passes.add(pass_instance.name)
        # VKOP_NO_FUSIONS=<comma list> drops named passes. Which fusion pays off
        # is model-dependent (a rope fusion that removes 200 nodes on an LLM is
        # dead weight on a CNN), so ablation is done by env rather than by
        # editing this list -- see tools/ablate.py.
        if (pass_instance.name in self.skip
                and pass_instance.name not in ALWAYS_ON_FUSIONS):
            print(f"[fusions] {pass_instance.name} skipped: "
                  f"{self.skip[pass_instance.name]}")
            return
        if pass_instance.name in _disabled_passes("VKOP_NO_FUSIONS"):
            if pass_instance.name in ALWAYS_ON_FUSIONS:
                print(f"[ablate] {pass_instance.name} is always on (fused "
                      f"attention); ignoring the VKOP_NO_FUSIONS entry")
            else:
                print(f"[ablate] fusion pass disabled by VKOP_NO_FUSIONS: {pass_instance.name}")
                return
        pass_instance.seq = len(self.passes)
        self.passes.append(pass_instance)
        # Tier first, then priority within it, then registry position. See
        # PassTier: priority used to be the sole key and collided across
        # unrelated passes, so the effective order was whatever order appends
        # happened in. Now the tier states the cross-pass dependency and the
        # registry order only settles ties, exactly as it effectively did
        # before -- but now every component is visible at the call site.
        self.passes.sort(key=lambda p: p.order_key)

    def warn_unknown_disabled(self, env_var="VKOP_NO_FUSIONS"):
        """Name the ablation entries that match no pass, and return them.

        Called once the registry is complete (see
        FusionOptimizer.create_default_optimizer), because a single
        register_pass cannot tell a typo from a pass registered later.
        """
        _matched, stray = _disabled_split(env_var, self.known_passes)
        if stray:
            print(f"[ablate] {env_var} names no registered pass: {stray}")
        return stray

    def _audit_graph(self, dag_model, pass_name, before):
        """Fail the conversion if `pass_name` left the graph unsound.

        Three invariants, all of which the runtime would otherwise absorb
        silently or the writer would only report at the very end:

          * no input reads a tensor nothing produces. The runtime binds such an
            input to an empty buffer and the kernel reads zeros -- the wrong
            answer, with no failure anywhere.
          * every graph output still has a producer. Otherwise the liveness
            prune seeds from an empty set and drops the WHOLE graph.
          * every node the pass ADDED has an op_type ops/Ops.hpp knows. An
            unknown name resolves to OpType::UNKNOWN and the runtime skips the
            node, which is how a delete-only fusion pass used to silently remove
            real computation.

        Both "stranded" checks report only strands this pass INTRODUCED, by
        diffing the tensor NAMES against the same check taken before it ran. A
        hand-built DAG can name a tensor nothing produces (a test fixture's `w`,
        an input the caller simply did not register); that is the fixture's
        shape, not the pass's doing, and the write-time integrity check still
        reports it. Comparing names rather than (node, tensor) pairs matters for
        a fold that re-parents a read: logits_last_row inserts a Slice that
        consumes the LM head's input, so the same already-unproduced `act`
        simply acquired a new reader -- not a new strand.

        The op check is scoped to added nodes, matching `_check_no_unknown_op`:
        an unknown op already present in the input graph is the runtime's
        long-standing skip-and-continue behaviour and not this audit's business
        (a traced HF graph legitimately carries Exp, which has no kernel).

        All three are hard errors. An earlier version printed the first one and
        carried on, on the theory that a bug in one fusion should not fail a
        conversion that might otherwise be fine -- but a graph with a stranded
        input or output is never fine, and the cost of finding out later (a
        wrong-number artifact, or a failure at write time naming no pass) is far
        higher than a conversion that stops and says which pass did it.
        """
        struct_before, out_before, nodes_before = before[:3]
        views_before = before[3] if len(before) > 3 else frozenset()
        stranded = [s for s in dag_model.dangling_inputs()
                    if s[1] not in struct_before]
        if stranded:
            node_name, input_name = stranded[0]
            raise GraphIntegrityError(
                f"pass '{pass_name}' left {len(stranded)} input(s) reading a "
                f"tensor nothing produces, e.g. {node_name} <- {input_name}. "
                f"The runtime binds such an input to an empty buffer and the "
                f"kernel reads zeros, so this is a silent wrong answer, not a "
                f"crash. The pass must rebind every consumer of a tensor whose "
                f"producer it deletes.")
        stranded_out = [o for o in dag_model.dangling_outputs()
                        if o not in out_before]
        if stranded_out:
            raise GraphIntegrityError(
                f"pass '{pass_name}' deleted the producer of "
                f"{len(stranded_out)} graph output(s): {stranded_out[:5]}. The "
                f"liveness prune would then drop the whole graph and the "
                f"conversion would ship an artifact with no nodes. A fold must "
                f"either keep the node writing that name or hand the name to "
                f"its replacement.")
        unknown = sorted({dag_model.nodes[n].op_type
                          for n in set(dag_model.nodes) - before[2]
                          if dag_model.nodes[n].op_type not in RUNTIME_OPS})
        if unknown:
            raise GraphIntegrityError(
                f"pass '{pass_name}' added node(s) of op type(s) the runtime "
                f"cannot build: {unknown}. They would resolve to "
                f"OpType::UNKNOWN and be skipped at load, leaving their outputs "
                f"uninitialized.")
        # A consumer's recorded input shape must describe the same number of
        # elements the producer writes. Ranks may differ (an aliasing pass
        # re-spells a view on purpose and reshape_view honours it), but a
        # different element count means the kernel walks the buffer at the wrong
        # stride and reads the wrong numbers -- silently. Only strands this pass
        # INTRODUCED are reported, so a hand-built fixture's own inconsistency
        # is not attributed to it.
        bad_views = [v for v in FusionOptimizer.audit_view_contract(dag_model)
                     if (v[0], v[2], tuple(v[3]), tuple(v[4]))
                     not in views_before]
        if bad_views:
            node_name, idx, tensor, want, have = bad_views[0]
            raise GraphIntegrityError(
                f"pass '{pass_name}' left {len(bad_views)} input reference(s) "
                f"whose element count disagrees with the producer, e.g. "
                f"{node_name} input {idx} '{tensor}' declares {want} but its "
                f"producer writes {have}. The runtime reshapes each input to "
                f"the shape its consumer recorded, and a mismatched element "
                f"count makes that a wrong-stride read (a silent wrong answer).")

    def optimize(self, dag_model, verbose: bool = True) -> OptimizationStats:
        self.stats = OptimizationStats()
        self.stats.nodes_before = len(dag_model.nodes)
        self.stats.initializers_before = len(dag_model.initializers)

        if verbose:
            print(f"Multi round optimize, Initial Nodes: {self.stats.nodes_before}")
            print(f"Register {len(self.passes)} optimizer pass")

        for round_idx in range(self.max_rounds):
            round_changed = False
            self.stats.rounds_executed = round_idx + 1

            if verbose:
                print(f"\n=== {round_idx + 1} round Optimization ===")

            for opt_pass in self.passes:
                before = (frozenset(n for _, n in dag_model.dangling_inputs()),
                          frozenset(dag_model.dangling_outputs()),
                          frozenset(dag_model.nodes),
                          frozenset((v[0], v[2], tuple(v[3]), tuple(v[4]))
                                    for v in
                                    FusionOptimizer.audit_view_contract(
                                        dag_model)))
                snapshot = dag_model.snapshot_nodes()
                try:
                    fused = opt_pass.apply(dag_model)
                except UnknownFusedOpError:
                    # Not recoverable by skipping the pass: the message names an
                    # op the runtime cannot build, and quietly continuing would
                    # ship a graph missing whatever that op was meant to compute.
                    # It is still raised (not swallowed) -- but from a graph
                    # rolled back to the pass's entry state, so the error does
                    # not also look like a corrupted graph when it is reported.
                    dag_model.restore_nodes(snapshot)
                    raise
                except Exception as e:
                    # A folder that raises is a folder that may have got
                    # half-way: 79 of the DELETEs in this file are unguarded, so
                    # a node can already be gone when the exception escapes (the
                    # old code swallowed the traceback and carried on with the
                    # mutated graph, which is how a bug turns into a silently
                    # wrong artifact instead of a failed conversion).
                    #
                    # The pass's contract is all-or-nothing, so undo whatever it
                    # did: restore every node it removed from its own snapshot
                    # and drop whatever it added. That is cheaper and far more
                    # reliable than asking 55 folders to be transactional.
                    dag_model.restore_nodes(snapshot)
                    if verbose:
                        print(f"  ✗ {opt_pass.name} failed, graph rolled back: "
                              f"{e}")
                        import traceback
                        traceback.print_exc()
                    continue

                if fused:
                    round_changed = True
                    self.stats.passes_applied.append(opt_pass.name)
                    self.stats.patterns_fused[opt_pass.name] = (
                        self.stats.patterns_fused.get(opt_pass.name, 0) + fused)

                    if verbose:
                        current_nodes = len(dag_model.nodes)
                        print(
                            f"  ✓ {opt_pass.name} match "
                            f"({fused} fused, Current Nodes: {current_nodes})"
                        )
                # Audit after every pass that changed the graph -- including one
                # that reported 0 but touched something. A fold that deletes a
                # producer without rebinding its consumers binds those inputs to
                # an empty buffer at run time (the kernel reads zeros), and a
                # fold that deletes the producer of a graph output makes the
                # conversion fail much later, at write time, with nothing
                # pointing at the pass that did it. Both are hard errors here so
                # they name the pass.
                if fused or set(dag_model.nodes) != before[2]:
                    self._audit_graph(dag_model, opt_pass.name, before)

            if not round_changed:
                if verbose:
                    print(f"\nOptimization done, total {round_idx + 1} rounds")
                break

        self.stats.nodes_after = len(dag_model.nodes)
        self.stats.initializers_after = len(dag_model.initializers)

        if verbose:
            self.stats.report()

        return self.stats


# A Slice's `ends` value that means "to the end of the axis". ONNX has no
# dedicated spelling for it; exporters write INT32_MAX or INT64_MAX, both far
# above any sequence length, so a large value is the signal and a real length
# is not. Only used to recognise an already-written last-row Slice.
_LAST_ROW_END_MIN = 1 << 31


# dag.py's private payload codes for the kq formats (not ONNX DataTypes).
_KQ_PRIVATE_DTYPES = {1002: "kq2", 1003: "kq3", 1004: "kq4"}


def _dtype_name(data_type):
    """DataType.Name that also names vkop's private kq codes."""
    if data_type in _KQ_PRIVATE_DTYPES:
        return _KQ_PRIVATE_DTYPES[data_type]
    try:
        return onnx.TensorProto.DataType.Name(data_type)
    except (KeyError, ValueError):
        return f"elem_type {data_type}"


class FusionOptimizer:
    """Class for fusing operators in the model."""

    # 只看数、不看输入秩的逐元素一元 op（out shape == in shape）。
    # 升秩 Unsqueeze 只对这类消费者可以无条件折叠；要加新 op 先确认它的
    # host 侧实现不读 inputs[0]->getShape()。RotaryEmbedding 由专用 pass
    # （fuse_unsqueeze_into_rotary / fuse_transpose_into_rotary）处理，别放进来。
    _UNSQUEEZE_RANK_TRANSPARENT = {
        "Cast", "Relu", "Sigmoid", "Tanh", "Neg", "Floor", "Erf", "Sqrt",
        "Cos", "Sin", "Atan", "Softplus", "Identity",
    }

    @staticmethod
    def create_default_optimizer(max_rounds: int = None,
                                 skip: dict = None) -> MultiRoundOptimizer:
        optimizer = MultiRoundOptimizer(max_rounds=max_rounds, skip=skip)

        optimizer.register_pass(
            PatternBasedFusionPass(
                "eliminate_identity",
                FusionOptimizer.match_identity,
                FusionOptimizer.fold_identity,
                priority=100,
                tier=PassTier.CLEANUP,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "eliminate_redundant_cast",
                FusionOptimizer.match_redundant_cast,
                FusionOptimizer.fold_redundant_cast,
                priority=100,
                tier=PassTier.CLEANUP,
            )
        )
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_cast_cast_chain",
                FusionOptimizer.match_cast_cast_chain,
                FusionOptimizer.fold_cast_cast_chain,
                priority=99,
                tier=PassTier.DTYPE_DOMAIN,
            )
        )
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_cast_wrapped_softmax",
                FusionOptimizer.match_cast_wrapped_softmax,
                FusionOptimizer.fold_cast_wrapped_softmax,
                priority=98,
                tier=PassTier.DTYPE_DOMAIN,
            )
        )
        # The MoE router's island: Cast(f16->f32) -> Softmax -> TopK, values
        # -> Cast(f32->f16) (HF's softmax(router_logits, dtype=float)). Same
        # priority and reasoning as the plain island below.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_fp32_router_island",
                FusionOptimizer.match_fp32_router_island,
                FusionOptimizer.fold_fp32_router_island,
                priority=97,
                tier=PassTier.DTYPE_DOMAIN,
            )
        )
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_softmax_topk",
                FusionOptimizer.match_softmax_topk,
                FusionOptimizer.fold_softmax_topk,
                priority=96,
                tier=PassTier.NORM_ROPE,
            )
        )
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_fp32_softmax_island",
                FusionOptimizer.match_fp32_softmax_island,
                FusionOptimizer.fold_fp32_softmax_island,
                # Before fuse_into_attention (75): with the Casts gone the
                # MatMul/Softmax/MatMul chain fuses into Attention, whose tiled
                # many-row kernel (attention_flash.comp) matches the unfused
                # chain on Qwen-Image's 32x1024x1088 layers (2.17 ms/layer,
                # ~1.43 s/step either way) without materializing the scores.
                # (On the old one-workgroup-per-row kernel this ordering cost
                # 332 vs ~72 ms per step.) Also before fuse_elemwise_chain
                # (60), which would otherwise swallow the up-cast.
                priority=97,
                tier=PassTier.DTYPE_DOMAIN,
            )
        )
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_cast_wrapped_layernorm",
                FusionOptimizer.match_cast_wrapped_layernorm,
                FusionOptimizer.fold_cast_wrapped_layernorm,
                priority=98,
                tier=PassTier.DTYPE_DOMAIN,
            )
        )
        optimizer.register_pass(
            PatternBasedFusionPass(
                "eliminate_redundant_shape",
                FusionOptimizer.match_redundant_shape,
                FusionOptimizer.fold_redundant_shape,
                priority=97,
                tier=PassTier.LAYOUT,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "eliminate_expand_negone_guard",
                FusionOptimizer.match_expand_negone_guard,
                FusionOptimizer.fold_expand_negone_guard,
                priority=96,
                tier=PassTier.LAYOUT,
            )
        )

        # repeat_kv Expand 消除：MatMul B 侧改接 KV cache 本体，GQA head 复制
        # 下沉到 MatMul（host grouped-batch 检测 + shader bmap）。必须在
        # fuse_transpose_into_matmul (85) 之后——k 链的 Transpose 折成
        # transB=1 后 B 侧才是 Reshape 输出；在 fuse_unsqueeze_eliminate (76)
        # 之前——整链结构完整时才能匹配消除。
        optimizer.register_pass(
            PatternBasedFusionPass(
                "eliminate_repeat_kv_expand",
                FusionOptimizer.match_repeat_kv_expand,
                FusionOptimizer.fold_repeat_kv_expand,
                priority=84,
                tier=PassTier.LAYOUT,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_aliasable_squeeze_unsqueeze",
                FusionOptimizer.match_aliasable_squeeze_unsqueeze,
                FusionOptimizer.fold_aliasable_squeeze_unsqueeze,
                priority=95,
                tier=PassTier.LAYOUT,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_unsqueeze",
                FusionOptimizer.match_unsqueeze,
                FusionOptimizer.fold_unsqueeze,
                priority=100,
                tier=PassTier.CLEANUP,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_squeeze",
                FusionOptimizer.match_squeeze,
                FusionOptimizer.fold_squeeze,
                priority=100,
                tier=PassTier.CLEANUP,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "remove_redundant_reshape",
                FusionOptimizer.match_redundant_reshape,
                FusionOptimizer.fold_redundant_reshape,
                priority=100,
                tier=PassTier.CLEANUP,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_conv_bn",
                FusionOptimizer.match_conv_bn,
                FusionOptimizer.fold_conv_bn,
                priority=90,
                tier=PassTier.CONV,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_add_bias_into_conv",
                FusionOptimizer.match_add_bias,
                FusionOptimizer.fold_add_bias,
                priority=88,
                tier=PassTier.CONV,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_gated_conv",
                FusionOptimizer.match_gated_conv,
                FusionOptimizer.fold_gated_conv,
                priority=90,
                tier=PassTier.CONV,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_conv_activation",
                FusionOptimizer.match_conv_activation,
                FusionOptimizer.fold_conv_activation,
                priority=85,
                tier=PassTier.CONV,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "replace_reducemean_reshape_with_globalaveragepool",
                FusionOptimizer.match_reducemean_reshape,
                FusionOptimizer.fold_reducemean_reshape,
                priority=75,
                tier=PassTier.CONV,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "unify_reduce_operators",
                FusionOptimizer.match_reduce_ops,
                FusionOptimizer.fold_reduce_ops,
                priority=75,
                tier=PassTier.NORM_ROPE,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "replace_globalaveragepool_conv_with_gemm",
                FusionOptimizer.match_gap_conv,
                FusionOptimizer.fold_gap_conv,
                priority=75,
                tier=PassTier.CONV,
            )
        )

        # Lower Gemm -> MatMul (+ Add for bias). Runs below the GAP+Conv fusion
        # (75) so the Gemm it creates is caught in the same multi-round sweep,
        # and above weight-only quantization (a separate converter step that
        # treats Gemm and MatMul identically). Lets the runtime keep a single
        # set of MatMul kernels and drop the Gemm shader.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "lower_gemm_to_matmul",
                FusionOptimizer.match_gemm_to_matmul,
                FusionOptimizer.fold_gemm_to_matmul,
                priority=70,
                tier=PassTier.NORM_ROPE,
            )
        )

        # Whole-input Conv (the ViT/CLIP patch_embed: kernel == stride == the
        # input's spatial extent) -> Reshape + MatMul(+Add). Same intent as the
        # Gemm lowering above -- one set of high-performance kernels instead of
        # a naive op -- but a much bigger multiple: the direct convolution runs
        # at ~8 GFLOP/s where the coopmat/tiled MatMul reaches ~270 GFLOP/s on
        # the Qwen3-VL vision tower (75.9 ms -> ~2.3 ms for the patch_embed,
        # ~11% of a 224x224 image). Runs below every Conv pass (83-90) so a
        # fused BN/bias/activation is already on the node and travels with the
        # Add, and above fuse_elemwise_chain (60) so the bias Add is visible to
        # the chain matcher.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_single_patch_conv",
                FusionOptimizer.match_single_patch_conv,
                FusionOptimizer.fold_single_patch_conv_to_matmul,
                priority=73,
                tier=PassTier.CONV,
            )
        )

        # Sits below every pass that rewrites a Conv or turns one into a MatMul
        # (fuse_conv_bn / fuse_gated_conv 90, fuse_add_bias_into_conv 88,
        # fuse_conv_activation 85, replace_globalaveragepool_conv_with_gemm 75,
        # fold_single_patch_conv 73) so the survivors are final, and well above
        # prune_and_materialize (0). Idempotent: it returns 0 once each Conv
        # carries the right values, so the fixpoint converges immediately.
        optimizer.register_pass(ConvWeightLayoutPass(priority=71))

        # 常量索引 Gather：单位轴 + 标量索引 → Squeeze（下一轮被别名成 view，
        # 0 dispatch），索引恰是 [0..n-1] → Identity，常量表切片 → 转换期物化成
        # initializer（表随之消失）。排在 fuse_kv_cache_append 之下：KV 轮的
        # Gather(cache, 0/1, axis=1) 也是常量索引，但必须先让那条融合拿到手
        # —— 它把整轮 KV 拷贝折成 0 dispatch（长上下文下占一轮的 48-71%），
        # 早折就把它拆散了。这也是它属于 ATTENTION 层而不属于 NORM_ROPE 的
        # 原因：优先级只能在同一层内排序，跨层的先后由 PassTier.ORDER 决定。
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_const_index_gather",
                FusionOptimizer.match_const_index_gather,
                FusionOptimizer.fold_const_index_gather,
                priority=72,
                tier=PassTier.ATTENTION,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_isnan_where_softmax",
                FusionOptimizer.match_isnan_where_softmax,
                FusionOptimizer.fold_isnan_where_softmax,
                priority=75,
                tier=PassTier.NORM_ROPE,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_rotary_embedding",
                FusionOptimizer.match_rotary_embedding,
                FusionOptimizer.fold_rotary_embedding,
                priority=80,
                tier=PassTier.NORM_ROPE,
            )
        )

        # Split-half partial RoPE written out per term (MiniMax-H3 VAE's
        # kitchen rms_rope): Concat(a*cos - b*sin, b*cos + a*sin, rest) over
        # three Slices of X with half-width cos/sin -> one RotaryEmbedding
        # with the cos/sin doubled once per graph.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_split_rope",
                FusionOptimizer.match_split_rope,
                FusionOptimizer.fold_split_rope,
                priority=79,
                tier=PassTier.NORM_ROPE,
            )
        )

        # Transpose-into-RotaryEmbedding: fold Transpose(perm=[0,2,1,3]) ->
        # RotaryEmbedding(X) into RE with input_untransposed=1 (56 instances in
        # Qwen3-VL attention, all Q/K head-reorder before RoPE). RE reads the
        # untransposed [B,seq,heads,head_dim] layout directly (swapped h/s decode
        # in the shader), eliminating the Transpose dispatch. Must run AFTER
        # fuse_rotary_embedding (80) so the RotaryEmbedding node already exists.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_transpose_into_rotary",
                FusionOptimizer.match_transpose_into_rotary,
                FusionOptimizer.fold_transpose_into_rotary,
                priority=79,
                tier=PassTier.NORM_ROPE,
            )
        )

        # Unsqueeze(cos/sin) -> RotaryEmbedding: skip the size-1-adding Unsqueeze
        # that broadcasts cos/sin from [B,S,HD] to [B,1,S,HD]. A size-1 axis does
        # not change the linear layout so RE reads the upstream tensor directly.
        # Runs after fuse_transpose_into_rotary (79) — the Transpose path may add
        # new consumers of the Unsqueeze output that we need to observe.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_unsqueeze_into_rotary",
                FusionOptimizer.match_unsqueeze_into_rotary,
                FusionOptimizer.fold_unsqueeze_into_rotary,
                priority=78,
                tier=PassTier.NORM_ROPE,
            )
        )

        # Cast pair around RotaryEmbedding: the vision tower's exporter puts a
        # Cast(f16->f32) / Cast(f32->f16) pair around every RE (HF's
        # apply_rotary_pos_emb_vision does .float() ... .to(orig_dtype)), so the
        # op runs fp32 while the rest of the tower runs fp16. The fold is
        # bit-identical (see match_cast_into_rotary) and removes 96 dispatches
        # on the 24-block tower. Must run after fuse_rotary_embedding (80), which
        # is what creates the RE node the pair wraps.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_cast_into_rotary",
                FusionOptimizer.match_cast_into_rotary,
                FusionOptimizer.fold_cast_into_rotary,
                priority=77,
                tier=PassTier.NORM_ROPE,
            )
        )

        # Generic Unsqueeze elimination: skip single-axis Unsqueeze nodes
        # whose consumers are all the same op type (Concat, Expand, Cast, ...).
        # A size-1 axis is a linear-layout no-op — downstream ops read the
        # upstream tensor directly. Collapses 124 remaining Unsqueeze nodes
        # after fuse_unsqueeze_into_rotary (2 already fused). Runs AFTER the
        # dedicated RE pass so that RE-bound Unsqueeze are handled first.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_unsqueeze_eliminate",
                FusionOptimizer.match_unsqueeze_eliminate,
                FusionOptimizer.fold_unsqueeze_eliminate,
                priority=76,
                tier=PassTier.LAYOUT,
            )
        )

        # RMSNorm fusion: collapse the 9-op Cast->Pow->ReduceMean->Add->Sqrt->
        # Div->Mul->Cast->Mul decomposition into one RMSNorm op (113 instances
        # in Qwen3-VL). Must run BEFORE fuse_elemwise_chain (priority 60) —
        # otherwise the trailing Add->Sqrt->Div->Mul->Cast->Mul chain gets
        # consumed by the elemwise fuser first.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_rms_norm",
                FusionOptimizer.match_rms_norm,
                FusionOptimizer.fold_rms_norm,
                priority=82,
                tier=PassTier.NORM_ROPE,
            )
        )
        # After fuse_rms_norm (needs its RMSNorm nodes), before
        # fuse_elemwise_chain (which would otherwise take the Add as the tail
        # of a chain and leave RMSNorm reading the chain's output).
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_residual_rmsnorm",
                FusionOptimizer.match_residual_rmsnorm,
                FusionOptimizer.fold_residual_rmsnorm,
                priority=81,
                tier=PassTier.NORM_ROPE,
            )
        )

        # Transpose-into-MatMul (transB): fold Transpose(last-2-swap) -> MatMul(B)
        # into a MatMul with transB=1 (28 instances in Qwen3-VL attention).
        # Saves a Transpose dispatch per instance; the matmul shader reads B
        # transposed inline.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_transpose_into_matmul",
                FusionOptimizer.match_transpose_into_matmul,
                FusionOptimizer.fold_transpose_into_matmul,
                priority=85,
                tier=PassTier.ATTENTION,
            )
        )

        # QDQ weight-into-MatMul: fold an externally-quantized weight's
        # DequantizeLinear(-> Cast) -> MatMul chain into the runtime's existing
        # weight-only int8 MatMul [A, B_int8, scale], so the weight stays one
        # byte per value in VRAM instead of being DQ-expanded to fp16. Runs
        # after the cast/unsqueeze cleanup (100..76) so the chain it matches is
        # already in canonical DequantizeLinear[->Cast] -> MatMul form.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_qdq_weight_into_matmul",
                FusionOptimizer.match_qdq_weight_into_matmul,
                FusionOptimizer.fold_qdq_weight_into_matmul,
                priority=86,
                tier=PassTier.MATMUL_EPILOGUE,
            )
        )

        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_into_attention",
                FusionOptimizer.match_attention,
                FusionOptimizer.fold_attention,
                priority=75,
                tier=PassTier.ATTENTION,
            )
        )

        # KV-cache append: fold the per-layer Gather/Concat/Unsqueeze rotation
        # into the Attention op's cache form (has_cache=1) — the op reads the
        # preallocated past in place and appends only the S fresh rows, which is
        # what collapses 196 copy dispatches/round (48-71% of a decode round at
        # kv_len 1024..4096) to zero. Runs *after* fuse_into_attention so its
        # anchor — the Attention node — already exists. Disable with
        # VKOP_NO_FUSIONS=fuse_kv_cache_append for an A/B of the decode path.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_kv_cache_append",
                FusionOptimizer.match_kv_cache_append,
                FusionOptimizer.fold_kv_cache_append,
                priority=74,
                tier=PassTier.ATTENTION,
            )
        )

        # Q/K/V head-reorder: drop the Squeeze/Transpose/Unsqueeze chain that
        # only exists to hand Attention its native [B,H,S,D] order, and the
        # Transpose that undoes it, declaring seq_major=1 instead. Runs after
        # both attention fusions so the anchor exists and already has its final
        # Q/K/V wiring. 96 Transposes + 72 Unsqueezes on the ViT vision tower,
        # measured at -12.7 ms of Transpose GPU time and -168 dispatches
        # (876 -> 708) on a 49-token run; a no-op on every graph that exports in
        # the native order (all of Q/K/V must match, so a partial fold cannot
        # happen).
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_attention_seq_major",
                FusionOptimizer.match_attention_seq_major,
                FusionOptimizer.fold_attention_seq_major,
                priority=73,
                tier=PassTier.ATTENTION,
            )
        )

        # Q/K/V component read: the vision tower Transposes its [N,3,H,D] qkv
        # projection to [3,N,H,D] only so the following Split(axis=0) yields
        # three contiguous (zero-copy) slices, then Squeezes each back to
        # [N,H,D] for RE(Q)/RE(K)/Attention(V). Point the three consumers at the
        # pre-Transpose tensor with a component index each and the whole chain
        # goes: 120 dispatches (24 blocks x 5) on the ViT tower, of which the 24
        # Transposes are 9.4 ms. Needs the Attention to already carry seq_major
        # (it is what makes the rank-3 Q/K addressing the component read builds
        # on), so it runs right after fuse_attention_seq_major.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_qkv_components",
                FusionOptimizer.match_qkv_components,
                FusionOptimizer.fold_qkv_components,
                priority=72,
                tier=PassTier.ATTENTION,
            )
        )

        # SwiGLU down-projection fold. A Qwen3-MLP tail is
        #     gate = MatMul(x, Wg)
        #     up   = MatMul(x, Wu)
        #     down = MatMul(Mul(Mul(gate, Sigmoid(gate)), up), Wd)
        # and the two up projections materialize TWO [M, N_up] activation
        # tensors (N_up = 2..3x hidden) plus two dispatches and the elementwise
        # glue, only for the result to be contracted away by Wd in the very next
        # op. Folding them into the down MatMul means neither tensor is ever
        # written: the runtime's -DDOWN_ACT kernel accumulates
        #     s += silu(x . Wg) * (x . Wu)
        # over its K slice and stores that straight into the epilogue of the
        # down GEMM.
        #
        # Wd is [N_up, hidden], so Wd's own contract dim is exactly the N of
        # the gate/up GEMMs. The runtime takes Wd as the folded MatMul's B, the
        # two up weights as bindings 7/8, and x as A. Runs well before
        # fuse_elemwise_chain (60) so the Sigmoid/Mul chain is still visible;
        # afterwards the four nodes are gone.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_swiglu_down_proj",
                FusionOptimizer.match_swiglu_down_proj,
                FusionOptimizer.fold_swiglu_down_proj,
                priority=62,
                tier=PassTier.MATMUL_EPILOGUE,
            )
        )

        # An Expand whose every reader is a broadcasting binary op is a full
        # materialization of a value the reader would broadcast anyway (the
        # VAE's RMS norm expands its [1,1,1,H,W] norm to [1,C,1,H,W] just to
        # divide by it). Read the small tensor directly.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "drop_broadcast_expand",
                FusionOptimizer.match_broadcast_expand,
                FusionOptimizer.fold_broadcast_expand,
                priority=89,
                tier=PassTier.LAYOUT,
            )
        )
        # A Transpose that only moves size-1 axes does not move a byte: the
        # non-unit axes keep their order, so the output is a view of the
        # input. The runtime aliases a Reshape, so become one.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "transpose_unit_axes_to_reshape",
                FusionOptimizer.match_unit_axis_transpose,
                FusionOptimizer.fold_unit_axis_transpose,
                priority=89,
                tier=PassTier.LAYOUT,
            )
        )

        # SwiGLU gate/up fold: the gate and up GEMMs plus silu(g) * u become
        # ONE MatMul over Wg/Wu interleaved four columns at a time, and the
        # down projection stays a plain MatMul. Runs before the down fold
        # (63 > 62), so by default the MLP is folded this way; pass
        # --no-fusions=fuse_swiglu_gate_up to get the three-GEMM down fold
        # back. The down fold reads Wd once per 16-row tile and serializes
        # the up half per row block, which at prefill sizes (M ~ 1400) was
        # 2.7x slower than three plain GEMMs; this form keeps every GEMM on
        # the normal kernels and only removes the activation's traffic and
        # dispatches.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_swiglu_gate_up",
                FusionOptimizer.match_swiglu_gate_up,
                FusionOptimizer.fold_swiglu_gate_up,
                priority=63,
                tier=PassTier.MATMUL_EPILOGUE,
            )
        )

        # MatMul(x[.., 256], H) with H the normalized regular Hadamard of
        # order 256 (MiniMax-H3 --convrot): tag it hadamard=256 so the runtime
        # runs the fast transform (hadamard256.comp) instead of a GEMM. Only a
        # tag -- B stays, and a runtime without the key runs the GEMM.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "tag_hadamard_matmul",
                FusionOptimizer.match_hadamard_matmul,
                FusionOptimizer.fold_hadamard_matmul,
                priority=64,
                tier=PassTier.MATMUL_EPILOGUE,
            )
        )

        # SwiGLU over a pre-interleaved fc1 (MiniMax-H3 --swiglu-interleave):
        # ONE MatMul whose [K, 2F] weight the exporter already stored gate/up
        # four columns at a time, followed by Reshape[-1, F/4, 2, 4] ->
        # Gather(axis 2, 0 | 1) -> silu(g) * u -> Reshape[-1, F]. That is the
        # swiglu=1 epilogue's own layout, so the tail folds into the MatMul
        # with the weight (and any streamed 4-bit payload) untouched.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_swiglu_interleaved",
                FusionOptimizer.match_swiglu_interleaved,
                FusionOptimizer.fold_swiglu_interleaved,
                priority=64,
                tier=PassTier.MATMUL_EPILOGUE,
            )
        )

        # Column bias into a quantized MatMul: MatMul(A, W int8/int4 streamed)
        # -> Add(bias[N]) becomes MatMul col_bias=1 [A, W, bias, scale] (the
        # MiniMax-H3 VAE's qkv projection). Runs after the SwiGLU folds, which
        # take their own biased form, and before the elemwise chain grabs the
        # Add. converter._fusions_the_target_cannot_run limits it to --act
        # bf16, where the Metal 4 epilogue adds the bias for free.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_col_bias",
                FusionOptimizer.match_col_bias,
                FusionOptimizer.fold_col_bias,
                priority=63,
                tier=PassTier.MATMUL_EPILOGUE,
            )
        )

        # Per-column constant scale into a quantized MatMul's column scale:
        # MatMul(A, W int8/int4 streamed, ..., scale) -> Mul(s[N]) is the same
        # codes with scale * s (and col_bias * s) -- exact, so the Mul pass
        # goes (the H3 VAE's layer scales scale1/scale2). After
        # fuse_col_bias, which takes the bias Add between the two.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_col_scale",
                FusionOptimizer.match_col_scale,
                FusionOptimizer.fold_col_scale,
                priority=62,
                tier=PassTier.MATMUL_EPILOGUE,
            )
        )

        # Elemwise chain fusion (kernel-fusion engine): collapse single-
        # consumer pointwise chains (Add/Sub/Mul/Div/Pow/Sqrt/Sigmoid/Neg/
        # Exp/Tanh) into one FusedElemwise dispatch. Runs late (after all
        # structural fusions + cast elimination) so chains are maximally long.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_elemwise_chain",
                FusionOptimizer.match_fuse_elemwise_chain,
                FusionOptimizer.fold_fuse_elemwise_chain,
                priority=60,
                tier=PassTier.ELEMWISE,
            )
        )

        # Fold a FusedElemwise that is exactly (MatMul * scalar + bias) into the
        # MatMul as an epilogue: the scalar scale and the bias tensor become a
        # MatMul attribute (epi_scale) and an appended input (epi_bias=1). The
        # MatMul shader applies `s = s*scale + bias[col]` at the store, so the
        # QK^T→scale→+mask chain that every attention layer emits collapses from
        # 2 dispatches (MatMul + FusedElemwise) into 1. Runs AFTER
        # fuse_elemwise_chain (60) so the scale+bias chain is already a single
        # FusedElemwise node. Pure structural fold; only the canonical 2-op
        # MUL(MM,scalar)+ADD(bias) program matches — anything else is left alone.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_scale_bias_into_matmul",
                FusionOptimizer.match_scale_bias_into_matmul,
                FusionOptimizer.fold_scale_bias_into_matmul,
                priority=59,
                tier=PassTier.POST_ELEMWISE,
            )
        )

        # Post-norm residual folding. Needs a single-consumer Add (see the
        # matcher); it is a no-op on pre-norm graphs, which is most of them.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_skip_layernorm",
                FusionOptimizer.match_skip_layernorm,
                FusionOptimizer.fold_skip_layernorm,
                priority=90,
                tier=PassTier.NORM_ROPE,
            )
        )

        # adaLN modulation: LayerNormalization(x, ones, zeros) * s with a
        # runtime per-channel s becomes LayerNormalization(x, s, zeros). Runs
        # before fuse_elemwise_chain (60) so the Mul is still a plain node.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_layernorm_scale",
                FusionOptimizer.match_layernorm_scale,
                FusionOptimizer.fold_layernorm_scale,
                priority=61,
                tier=PassTier.NORM_ROPE,
            )
        )

        # Decomposed LayerNorm: the opset<17 / tf2onnx spelling
        # ReduceMean -> Sub -> Mul/Pow -> ReduceMean -> [Add(eps)] -> Sqrt ->
        # Div -> [Mul(w)] -> [Add(b)] collapses to one LayerNormalization.
        # Runs high in NORM_ROPE so the affine Mul/Add are still separate nodes
        # for the walk to see (fuse_elemwise_chain at 60 would otherwise have
        # already fused the tail into a FusedElemwise). Below fuse_skip_layernorm
        # / fuse_layernorm_scale: those match a real LayerNormalization, so this
        # pass creating one lets them fold the residual or the adaLN scale in
        # the same multi-round sweep.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_decomposed_layernorm",
                FusionOptimizer.match_decomposed_layernorm,
                FusionOptimizer.fold_decomposed_layernorm,
                priority=88,
                tier=PassTier.NORM_ROPE,
            )
        )

        # fuse_bias_gelu / fuse_embedding_layernorm / fuse_bert_encoder used to
        # be registered here (priorities 85/80/75). They are deleted rather than
        # ported:
        #
        #   * They emitted BiasGelu / MatMulGelu / EmbeddingLayerNormalization /
        #     BertEncoder, none of which exist in ops/Ops.hpp. The runtime
        #     resolves those to OpType::UNKNOWN and skips the node outright
        #     (core/runtime.cpp:702), so the fold silently deleted real
        #     computation. _check_no_unknown_op now makes that a hard error.
        #   * Add(bias) -> Gelu needs no pass at all: Erf is in
        #     _FUSED_OP_CODES, so the ordinary kernel-fusion engine collapses the
        #     whole pair (and any gelu decomposition around it) into one
        #     FusedElemwise dispatch. A dedicated op would only duplicate it.
        #   * Gather(table) -> LayerNormalization is already one dispatch for the
        #     lookup; ONNX Runtime's EmbedLayerNormalization also folds position
        #     and segment embeddings, which this runtime has no form of.
        #   * BertEncoder fused nothing real: it hardcoded BERT-base
        #     num_heads/hidden_size, deleted 4 of the ~25 nodes it claimed, and
        #     rewired the layer output to the layer input. ONNX Runtime's
        #     transformer optimizer does not fuse whole encoder layers either.

        optimizer.register_pass(
            PatternBasedFusionPass(
                "prune_and_materialize",
                FusionOptimizer.match_prune_and_materialize,
                FusionOptimizer.fold_prune_and_materialize,
                priority=0,
                tier=PassTier.PRUNE,
            )
        )

        # Priority 1: after every pass that could still want to fold something
        # *into* the LM head MatMul, and before prune_and_materialize
        # materializes the three initializers the declared form inserts. Fires
        # on a declaration (metadata prop or VKOP_LOGITS_LAST_ROW) or on a
        # graph that already carries the last-row Slice — see the matcher.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "logits_last_row",
                FusionOptimizer.match_logits_last_row,
                FusionOptimizer.fold_logits_last_row,
                priority=1,
                tier=PassTier.DECLARED_FORM,
            )
        )

        # Registry is complete now, so this is the first point where an
        # unmatched VKOP_NO_FUSIONS name can be recognised as one.
        optimizer.warn_unknown_disabled()

        return optimizer

    @staticmethod
    def optimize(dag_model, max_rounds: int = None, skip: dict = None):
        # None -> VKOP_MAX_FUSE_ROUNDS env (default 10), same source the
        # MultiRoundOptimizer ctor uses; a caller passing an explicit int
        # still wins. `skip` is {pass name: reason} (MultiRoundOptimizer).
        optimizer = FusionOptimizer.create_default_optimizer(max_rounds, skip)
        optimizer.optimize(dag_model, verbose=True)
        return dag_model

    def get_producer_consumer_from_dag(dag_model):
        """Extract producer and consumer mappings from DAG."""
        producer = {}
        consumers = defaultdict(list)

        for node in dag_model.nodes.values():
            for output in node.outputs:
                producer[output["name"]] = node

        for node in dag_model.nodes.values():
            for idx, input_tensor in enumerate(node.inputs):
                consumers[input_tensor["name"]].append((node, idx))

        return producer, consumers

    @staticmethod
    def single_consumer(dag_model, consumers, name):
        """The one node that reads `name`, or None if zero or several do.

        A graph OUTPUT counts as a reader. Every fold here deletes the node that
        wrote some tensor, and a graph output's name is not something a deleted
        producer can hand to a replacement: the artifact's I/O contract says
        that name must still be produced. Counting only node inputs therefore
        made "single consumer" mean "only one *node* reads it", which is not the
        same thing once the tensor is also exported.

        The failure that motivated this: an `Add(A,B) -> mid`, `Mul(mid,A) ->
        out` chain with `mid` also declared a graph output. fuse_elemwise_chain
        saw a single consumer, folded both ops into one FusedElemwise, and the
        conversion then died in check_graph_not_hollow ("graph output 'mid' has
        no producer"). That is a loud failure, but it is a fold that should
        never have matched -- and it costs a whole conversion run to find out.

        Callers that want the raw node-index-list shape keep using the
        consumers table directly; this helper exists so the "a graph output is
        also a reader" rule has ONE implementation instead of being re-derived
        (or forgotten) inside every matcher.
        """
        cs = consumers.get(name, [])
        if len(cs) != 1:
            return None
        if any(o.get("name") == name
               for o in getattr(dag_model, "outputs", [])):
            return None
        return cs[0][0]

    # ---- Shape reads: ask the producer, not the copy on the consumer ----
    # Every node stores a COPY of its inputs' tensor dicts (`{"name", "shape",
    # "dtype"}`). A fold that rewrites a producer's own `outputs[i]["shape"]`
    # therefore leaves every consumer holding the old value, and each matcher
    # that wants a shape has to remember to look through the producer itself --
    # some do, most do not. The failure mode is the one behind
    # `shape-fold-unknown-rank-zero-dim` and `visual-static-grid-tile-unlowered`:
    # a matcher reads a stale rank, decides the pattern does not apply, and the
    # fold is silently lost (or, worse, applies against the wrong rank).
    #
    # These two helpers are the single place that answers "what shape does this
    # tensor have", and they pierce through to the producer.
    #
    # They do NOT force the consumer's copy to equal the producer's: aliasing
    # passes (fold_aliasable_squeeze_unsqueeze) deliberately give a reader a
    # different RANK for the same tensor, and the runtime's reshape_view then
    # reads it at that rank. Measured on the three DiT/text-encoder exports,
    # every consumer/producer shape disagreement after fusion had the same
    # element count and a different rank -- exactly that aliasing, and all of it
    # from the aliasing pass. Element count is what a view must preserve, and
    # that is what `audit_view_contract` checks.
    @staticmethod
    def producer_of(dag_model):
        """{tensor name: (node, output index)} for every node output."""
        out = {}
        for node in dag_model.nodes.values():
            for i, t in enumerate(node.outputs):
                out[t["name"]] = (node, i)
        return out

    @staticmethod
    def output_td(dag_model, producers, tensor_name):
        """The tensor dict the PRODUCER declares for `tensor_name`.

        Falls back to None when nothing produces it (a graph input, an
        initializer, or a genuinely unproduced tensor). Callers that also want
        graph inputs should use `tensor_shape`.
        """
        entry = producers.get(tensor_name)
        return entry[0].outputs[entry[1]] if entry else None

    @staticmethod
    def tensor_shape(dag_model, producers, td):
        """The shape of tensor dict `td`, read from its producer when there is
        one, else from `td` itself (a graph input or an initializer reference).

        Never returns the consumer's stale copy when a producer exists.
        """
        name = td["name"] if isinstance(td, dict) else str(td)
        src = FusionOptimizer.output_td(dag_model, producers, name) or td
        s = src.get("shape") if isinstance(src, dict) else None
        return list(s) if isinstance(s, (list, tuple)) and s else None

    @staticmethod
    def _numel(shape):
        """Element count of a static shape, or None if any dim is unknown."""
        if not shape:
            return None
        n = 1
        for d in shape:
            if not isinstance(d, int) or d <= 0:
                return None
            n *= d
        return n

    @staticmethod
    def audit_view_contract(dag_model):
        """Input references that disagree with their producer's element count.

        A consumer holds a copy of its input's shape, and a fold that re-spells
        a tensor (a Reshape, a Squeeze alias) rewrites that copy. The runtime
        binds each input by `reshape_view` to the shape its consumer recorded,
        so the ONE thing that must hold is that both describe the same number of
        elements -- a rank or dim split may legitimately differ. A disagreement
        is a silent wrong answer (the kernel walks the buffer at the wrong
        stride), so it is worth failing on rather than discovering later.

        Returns [(consumer, input index, tensor, consumer shape, producer
        shape)], empty when every reference is consistent. Shapes with an
        unknown dim are skipped: nothing can be said about them here, and the
        live tensor decides at run time.
        """
        producers = FusionOptimizer.producer_of(dag_model)
        bad = []
        for node in dag_model.nodes.values():
            for i, td in enumerate(node.inputs):
                entry = producers.get(td["name"])
                if entry is None:
                    continue
                produced = entry[0].outputs[entry[1]]
                want = FusionOptimizer._numel(
                    td.get("shape") if isinstance(td, dict) else None)
                have = FusionOptimizer._numel(
                    produced.get("shape") if isinstance(produced, dict) else None)
                if want is None or have is None or want == have:
                    continue
                bad.append((node.name, i, td["name"],
                            list(td.get("shape") or []),
                            list(produced.get("shape") or [])))
        return bad

    @staticmethod
    def _bypass_value(dag_model, old: str, new: str) -> bool:
        """Make every reader of `old` read `new`, the same value under another
        name, so the node producing `old` can be deleted.

        A graph OUTPUT is not a reader the input loop can re-point: its name is
        the artifact's I/O contract, and a deleted producer would leave it
        dangling -- the liveness prune then finds nothing reaching an output
        and removes the whole graph, and the conversion "succeeds" with zero
        nodes. So when `old` is a graph output the rename goes the other way:
        `new`'s producer takes over the name `old` (the graph output entry, and
        with it the declared dtype, stays as it was). That is only possible
        when `new` is a plain node output; a graph input, an initializer or a
        second graph output cannot be renamed, and the caller must keep its
        node (returns False, nothing changed)."""
        graph_outputs = {o.get("name") for o in getattr(dag_model, "outputs", [])}
        if old not in graph_outputs:
            for other in dag_model.nodes.values():
                for inp in other.inputs:
                    if inp.get("name") == old:
                        inp["name"] = new
            return True
        if (new in graph_outputs or new in dag_model.initializers
                or any(i.get("name") == new
                       for i in getattr(dag_model, "inputs", []))):
            return False
        if not any(o.get("name") == new for n in dag_model.nodes.values()
                   for o in n.outputs):
            return False
        for other in dag_model.nodes.values():
            for entry in list(other.inputs) + list(other.outputs):
                if entry.get("name") == new:
                    entry["name"] = old
        return True

    @staticmethod
    def match_identity(dag_model):
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type == "Identity" and len(node.inputs) == 1 and len(node.outputs) == 1:
                matches.append({"node": node})
        return matches

    @staticmethod
    def fold_identity(dag_model, match) -> bool:
        node = match["node"]
        input_name = node.inputs[0]["name"]
        output_name = node.outputs[0]["name"]

        if not FusionOptimizer._bypass_value(dag_model, output_name, input_name):
            return False

        del dag_model.nodes[node.name]
        return True

    @staticmethod
    def match_redundant_cast(dag_model):
        matches = []

        # ONNX elem_type int <-> onnx2vkop graph-input dtype string. Cast's
        # `to` attribute is the ONNX elem_type int (1=float32, 10=float16, ...),
        # but dag_model.inputs carry a string dtype, so normalize both sides
        # to the int code before comparing.
        _DTYPE_STR_TO_INT = {
            "float32": 1, "uint8": 2, "int8": 3, "uint16": 4, "int16": 5,
            "int32": 6, "int64": 7, "bool": 9, "float16": 10, "float64": 11,
            "bfloat16": 16,
        }
        # Map a graph-input/initializer/producer-output dtype (str OR int) to
        # the ONNX elem_type int, or None if unknown.
        def _dtype_to_int(d):
            if d is None:
                return None
            if isinstance(d, int):
                return d
            if isinstance(d, str):
                return _DTYPE_STR_TO_INT.get(d)
            return None

        # Build a name -> elem_type-int lookup covering graph inputs AND
        # initializers AND node outputs, so a Cast whose input is a graph
        # input (e.g. RMSNorm's Cast(to=1) fed by the fp16 `inputs_embeds`)
        # resolves its input dtype instead of falling through to the old
        # "None + to=1 => redundant" heuristic (which wrongly deleted the
        # required fp16->fp32 upcast and collapsed the RMSNorm fp32 domain).
        name_to_dtype = {}
        for gi in getattr(dag_model, "inputs", []):
            name_to_dtype[gi["name"]] = _dtype_to_int(gi.get("dtype"))
        for init_name, init in getattr(dag_model, "initializers", {}).items():
            name_to_dtype[init_name] = (
                init.dtype if isinstance(getattr(init, "dtype", None), int)
                else _dtype_to_int(getattr(init, "dtype", None))
            )
        for other_node in dag_model.nodes.values():
            for out in other_node.outputs:
                if "name" in out:
                    name_to_dtype.setdefault(
                        out["name"], _dtype_to_int(out.get("dtype")))

        # 匹配单个冗余Cast（输入输出类型相同）
        for node in dag_model.nodes.values():
            if node.op_type == "Cast":
                input_name = node.inputs[0]["name"]
                input_dtype = name_to_dtype.get(input_name)
                output_dtype = node.attributes.get("to")

                if input_dtype is not None and input_dtype == output_dtype:
                    matches.append({"node": node, "type": "redundant_single"})
                    continue

                # input dtype genuinely unknown: do NOT assume to=1 is
                # redundant. The old heuristic deleted required fp16->fp32
                # upcasts (e.g. RMSNorm's leading Cast) and broke numerics.

        # 匹配连续的Cast，找到可以直接删除的Cast（因为后续Cast会覆盖它的效果）
        # 构建Cast链，找到可以被跳过的Cast节点
        for node in dag_model.nodes.values():
            if node.op_type == "Cast":
                output_name = node.outputs[0]["name"]

                # 查找下一个连接的Cast节点
                for other_node in dag_model.nodes.values():
                    if other_node.op_type == "Cast":
                        for inp in other_node.inputs:
                            if inp["name"] == output_name:
                                # 检查other_node的to类型是否与node的输入类型相同
                                # 如果是这样，那么node是多余的，因为other_node直接将node的输入类型转换为目标类型
                                first_input_name = node.inputs[0]["name"]
                                # 用共享的 name_to_dtype 表（覆盖 graph
                                # inputs/initializers/node outputs），避免
                                # graph-input-fed Cast 链查不到 dtype。
                                first_input_dtype = name_to_dtype.get(
                                    first_input_name)

                                second_output_dtype = other_node.attributes.get("to")

                                # 如果第一个Cast的输入类型与第二个Cast的输出类型相同，则第一个Cast是冗余的
                                if first_input_dtype and first_input_dtype == second_output_dtype:
                                    matches.append(
                                        {
                                            "redundant_node": node,  # 第一个Cast是冗余的
                                            "following_node": other_node,
                                            "type": "redundant_cast_then_cast",
                                        }
                                    )

        # 找到直接将数据转换为其自身类型的Cast（后续Cast覆盖前面的）
        all_cast_nodes = [node for node in dag_model.nodes.values() if node.op_type == "Cast"]

        # 遍历所有Cast节点，检查是否有后续Cast覆盖了它的转换
        for cast_node in all_cast_nodes:
            # 找到所有从这个Cast输出出来的路径
            output_name = cast_node.outputs[0]["name"]

            # 找到所有使用此输出的Cast节点
            connected_cast_nodes = []
            for node in all_cast_nodes:
                for inp in node.inputs:
                    if inp["name"] == output_name:
                        connected_cast_nodes.append(node)

            # 检查连接的Cast节点
            for connected_node in connected_cast_nodes:
                # 获取cast_node的输入类型（用共享查找表，覆盖 graph inputs）
                input_name = cast_node.inputs[0]["name"]
                input_dtype = name_to_dtype.get(input_name)

                # 获取connected_node的目标类型
                target_dtype = connected_node.attributes.get("to")

                # 如果cast_node的输入类型与connected_node的目标类型相同，则cast_node是冗余的
                if input_dtype and input_dtype == target_dtype:
                    matches.append(
                        {
                            "redundant_node": cast_node,
                            "following_node": connected_node,
                            "type": "redundant_cast_then_cast",
                        }
                    )
        print(f"Matched redundant casts: {len(matches)}")
        return matches

    @staticmethod
    def fold_redundant_cast(dag_model, match) -> bool:
        match_type = match["type"]

        if match_type == "redundant_single":
            node = match["node"]
            input_name = node.inputs[0]["name"]
            output_name = node.outputs[0]["name"]

            # 将后续节点的输入从output_name重定向到input_name
            # A Cast that produces a graph output hands that name to its
            # source instead, or stays when the source cannot be renamed
            # (_bypass_value).
            if not FusionOptimizer._bypass_value(dag_model, output_name,
                                                 input_name):
                return False

            # 删除此冗余节点
            to_remove_initializers = []
            for inp in node.inputs[1:]:
                if inp["name"] in dag_model.initializers:
                    to_remove_initializers.append(inp["name"])

            del dag_model.nodes[node.name]
            for init_name in to_remove_initializers:
                if init_name in dag_model.initializers:
                    del dag_model.initializers[init_name]

            return True

        elif match_type == "redundant_chain":
            first_node = match["first_node"]
            second_node = match["second_node"]

            initial_input_name = first_node.inputs[0]["name"]
            final_output_name = second_node.outputs[0]["name"]

            # 将使用最终输出的节点重定向到初始输入
            if not FusionOptimizer._bypass_value(
                    dag_model, final_output_name, initial_input_name):
                return False

            # 删除两个冗余的Cast节点
            del dag_model.nodes[first_node.name]
            del dag_model.nodes[second_node.name]

            return True

        return False

    # ---- nop Cast chains (Cast A→B 紧接 Cast B→A，中间无其他消费者）----
    # HF eager attention/layernorm 常产出 f16→f32→f16 的空转 Cast 对。ONNX optimizer
    # 的 eliminate_nop_cast 只处理单 Cast 输入输出同型；这里是「两 Cast 互抵」链，
    # 需把第二个 Cast 的所有消费者重定向到第一个 Cast 的输入，删两个节点。
    @staticmethod
    def match_cast_cast_chain(dag_model):
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        for cast1 in dag_model.nodes.values():
            if cast1.op_type != "Cast":
                continue
            out1 = cast1.outputs[0]["name"]
            # 第一个 Cast 的唯一消费者也必须是 Cast（无其他分叉）
            cons = consumers.get(out1, [])
            if len(cons) != 1:
                continue
            cast2, _ = cons[0]
            if cast2.op_type != "Cast":
                continue
            # 互抵条件：cast1.to == cast2 的输入 dtype（即 B->A 回到 A）
            # 简化判定：cast1 的输入 dtype == cast2.to
            in1 = cast1.inputs[0]["name"]
            in1_dtype = FusionOptimizer._tensor_dtype(dag_model, in1)
            to2 = cast2.attributes.get("to")
            if in1_dtype is not None and to2 is not None and in1_dtype == to2:
                matches.append({"cast1": cast1, "cast2": cast2})
        return matches

    @staticmethod
    def _tensor_dtype(dag_model, name):
        """取某张量的 elem_type（ONNX TensorProto int）。initializer 或节点输出。"""
        if name in dag_model.initializers:
            return dag_model.initializers[name].data_type
        for n in dag_model.nodes.values():
            for o in n.outputs:
                if o["name"] == name:
                    return o.get("dtype")
        for i in dag_model.inputs:
            if i["name"] == name:
                return i.get("dtype", i.get("elem_type"))
        return None

    @staticmethod
    def fold_cast_cast_chain(dag_model, match) -> bool:
        c1, c2 = match["cast1"], match["cast2"]
        src = c1.inputs[0]["name"]   # 原 dtype A
        dst = c2.outputs[0]["name"]  # 末尾 dtype A
        if not FusionOptimizer._bypass_value(dag_model, dst, src):
            return False
        if c1.name in dag_model.nodes:
            del dag_model.nodes[c1.name]
        if c2.name in dag_model.nodes:
            del dag_model.nodes[c2.name]
        return True

    # ---- Softmax / LayerNormalization 后置 upcast 吸收 ----
    # 实测模式（Qwen3-VL visual）：Softmax 的输入是 Mul 的 fp16 输出（无前置 Cast），
    # 但 Softmax 输出 fp16 后接 Cast(f16→f32)，再走后续 fp32 运算，最后再 Cast 回 f16。
    # VKOP 的 Softmax shader 内部按 fp32 计算且 fp16 进出，所以紧跟 Softmax 的
    # Cast(f16→f32) 是冗余的——吸收它，让下游直接用 Softmax 的 fp16 输出。
    # 这里只吸收「紧跟在 Softmax/LayerNorm 后、且把 fp16 升到 fp32 的单 Cast」，
    # 下游 Cast(f32→f16) 的对由 fold_cast_cast_chain 在下一轮统一处理。
    @staticmethod
    def match_post_unary_upcast(dag_model, inner_op):
        """匹配 inner_op(op) → Cast(f16→f32)，且该 Cast 唯一消费者。"""
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        F16, F32 = 10, 1
        for inner in dag_model.nodes.values():
            if inner.op_type != inner_op:
                continue
            # inner 输出必须是 fp16（softmax/LN 直接 fp16 输出）
            if FusionOptimizer._tensor_dtype(dag_model, inner.outputs[0]["name"]) != F16:
                continue
            inner_out = inner.outputs[0]["name"]
            cons = consumers.get(inner_out, [])
            if len(cons) != 1:
                continue
            post, _ = cons[0]
            if post.op_type != "Cast":
                continue
            if post.attributes.get("to") != F32:
                continue
            # 该 Cast 的输入应是 inner 的 fp16 输出（已满足），输出 f32 喂下游
            matches.append({"inner": inner, "post": post})
        return matches

    # ---- fp32 softmax island ----
    # Exports that keep softmax in fp32 write Cast(f16->f32) -> Softmax ->
    # Cast(f32->f16) (Qwen-Image attention: 32 x [1,32,1024,1088] per step).
    # The fp16 Softmax kernel already reduces and exponentiates in fp32
    # registers, so the island only adds memory traffic: the scores are
    # written and read as fp32 (2x the bytes) and the down-cast is a dispatch
    # of its own. Drop both Casts and run Softmax on the fp16 tensor. The
    # only numeric change is that the input is no longer widened before the
    # kernel reads it, which the kernel does itself.
    @staticmethod
    def match_fp32_softmax_island(dag_model):
        F16, F32 = 10, 1
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        matches = []
        for sm in dag_model.nodes.values():
            if sm.op_type != "Softmax" or len(sm.inputs) != 1 or len(sm.outputs) != 1:
                continue
            up = producer.get(sm.inputs[0]["name"])
            if up is None or up.op_type != "Cast" or up.attributes.get("to") != F32:
                continue
            if FusionOptimizer._tensor_dtype(dag_model, up.inputs[0]["name"]) != F16:
                continue
            up_cons = consumers.get(up.outputs[0]["name"], [])
            if len(up_cons) != 1 or up_cons[0][0].name != sm.name:
                continue
            sm_cons = consumers.get(sm.outputs[0]["name"], [])
            if len(sm_cons) != 1:
                continue
            down = sm_cons[0][0]
            if down.op_type != "Cast" or down.attributes.get("to") != F16:
                continue
            matches.append({"up": up, "softmax": sm, "down": down})
        print(f"Found {len(matches)} fp32 Softmax islands for potential fusion")
        return matches

    @staticmethod
    def fold_fp32_softmax_island(dag_model, match) -> bool:
        up, sm, down = match["up"], match["softmax"], match["down"]
        for n in (up, sm, down):
            if n.name not in dag_model.nodes:
                return False
        fused = Node(
            op_type="Softmax",
            name=sm.name,
            attributes=dict(sm.attributes),
            inputs=[up.inputs[0]],
            outputs=down.outputs[:],
        )
        del dag_model.nodes[up.name]
        del dag_model.nodes[down.name]
        dag_model.nodes[sm.name] = fused
        return True

    # ---- fp32 router island (MoE) ----
    # HF routers compute softmax(router_logits, dtype=float) and cast the
    # top-k weights back to the model dtype:
    #     Cast(f16->f32) -> Softmax -> TopK -> values: Cast(f32->f16)
    #                                       -> indices (the expert ids)
    # Two of the layer's dispatches do nothing the kernels do not already do:
    # the fp16 Softmax reduces and exponentiates in fp32 registers and rounds
    # once to fp16, which is exactly the fp32 softmax followed by the
    # down-cast, so the routing weights come out bit-identical. What changes
    # is only that TopK ranks the fp16-ROUNDED probabilities: two experts
    # whose fp32 probabilities round to the same half tie, and TopK keeps the
    # lower index. Such a pair carries the same weight to fp16 precision.
    @staticmethod
    def match_fp32_router_island(dag_model):
        F16, F32 = 10, 1
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        matches = []
        for tk in dag_model.nodes.values():
            if tk.op_type != "TopK" or len(tk.outputs) != 2:
                continue
            sm = producer.get(tk.inputs[0]["name"])
            if (sm is None or sm.op_type != "Softmax" or len(sm.inputs) != 1
                    or len(sm.outputs) != 1):
                continue
            sm_cons = consumers.get(sm.outputs[0]["name"], [])
            if len(sm_cons) != 1 or sm_cons[0][0].name != tk.name:
                continue
            up = producer.get(sm.inputs[0]["name"])
            if up is None or up.op_type != "Cast" or up.attributes.get("to") != F32:
                continue
            if FusionOptimizer._tensor_dtype(dag_model, up.inputs[0]["name"]) != F16:
                continue
            up_cons = consumers.get(up.outputs[0]["name"], [])
            if len(up_cons) != 1 or up_cons[0][0].name != sm.name:
                continue
            v_cons = consumers.get(tk.outputs[0]["name"], [])
            if len(v_cons) != 1:
                continue
            down = v_cons[0][0]
            if down.op_type != "Cast" or down.attributes.get("to") != F16:
                continue
            if tk.outputs[0]["name"] in {o["name"] for o in dag_model.outputs}:
                continue
            matches.append({"up": up, "softmax": sm, "topk": tk, "down": down})
        print(f"Found {len(matches)} fp32 router islands for potential fusion")
        return matches

    @staticmethod
    def fold_fp32_router_island(dag_model, match) -> bool:
        up, sm, tk, down = (match["up"], match["softmax"], match["topk"],
                            match["down"])
        for n in (up, sm, tk, down):
            if n.name not in dag_model.nodes:
                return False
        probs = dict(sm.outputs[0], dtype=10)
        dag_model.nodes[sm.name] = Node(
            op_type="Softmax", name=sm.name, attributes=dict(sm.attributes),
            inputs=[up.inputs[0]], outputs=[probs])
        dag_model.nodes[tk.name] = Node(
            op_type="TopK", name=tk.name, attributes=dict(tk.attributes),
            inputs=[dict(probs)] + tk.inputs[1:],
            outputs=[down.outputs[0], tk.outputs[1]])
        del dag_model.nodes[up.name]
        del dag_model.nodes[down.name]
        return True

    @staticmethod
    def match_cast_wrapped_softmax(dag_model):
        return FusionOptimizer.match_post_unary_upcast(dag_model, "Softmax")

    @staticmethod
    def match_cast_wrapped_layernorm(dag_model):
        return FusionOptimizer.match_post_unary_upcast(dag_model, "LayerNormalization")

    @staticmethod
    def fold_post_unary_upcast(dag_model, match) -> bool:
        """删掉紧跟 inner(Softmax/LN) 的 Cast(f16→f32)：把 Cast 的所有消费者
        重定向到 inner 的 fp16 输出。下游本应吃 fp32 的算子（如 Add/Mul/Transpose）
        在 fp16 下数值等价（除 Softmax 已在内部 fp32）。保留 Cast 的输出名以维持
        下游连接，仅删 Cast 节点。"""
        inner, post = match["inner"], match["post"]
        out_name = post.outputs[0]["name"]   # f32 名
        in_name = inner.outputs[0]["name"]   # f16 名
        for n in dag_model.nodes.values():
            for inp in n.inputs:
                if inp["name"] == out_name:
                    inp["name"] = in_name
        if post.name in dag_model.nodes:
            del dag_model.nodes[post.name]
        return True

    @staticmethod
    def fold_cast_wrapped_softmax(dag_model, match) -> bool:
        return FusionOptimizer.fold_post_unary_upcast(dag_model, match)

    @staticmethod
    def fold_cast_wrapped_layernorm(dag_model, match) -> bool:
        return FusionOptimizer.fold_post_unary_upcast(dag_model, match)

    @staticmethod
    def _dim_matches(got, want):
        """A recorded dim matches unless both are concrete and differ. A
        symbolic dim is a non-positive int (or a dim_param string, which also
        fails the isinstance), and matches anything."""
        if not isinstance(got, int) or not isinstance(want, int):
            return True
        return got <= 0 or want <= 0 or got == want

    # ---- Squeeze/Unsqueeze 在转换期 fuse 掉（纯 view，不进 GPU）----
    # Squeeze/Unsqueeze 是 view 算子：只改逻辑 shape，不搬数据。在 VKOP 的 4D
    # image 抽象下硬实现会踩 dims_ 残留 / 2D 崩溃 / 空转 kernel 等坑，故应在
    # onnx2vkop 阶段 fuse：把输出名别名到输入名，并把「压缩后 shape」传播给所有
    # 下游消费者的输入 shape 字段，删节点。这样 Squeeze 不进 vkopbin、零 dispatch。
    @staticmethod
    def _axes_as_list(dag_model, node):
        """解析 Squeeze/Unsqueeze 的 axes（第二个输入），常量 initializer 时返回 list。"""
        if len(node.inputs) < 2:
            # ONNX opset<13 axes 在 attribute 里
            ax = node.attributes.get("axes")
            return list(ax) if ax is not None else None
        ax_name = node.inputs[1]["name"]
        if ax_name in dag_model.initializers:
            arr = numpy_helper.to_array(dag_model.initializers[ax_name])
            return arr.tolist()
        return None

    @staticmethod
    def _compute_squeezed_shape(in_shape, axes):
        """按 axes 移除 in_shape 中对应维（归一化负轴、排序去重）。"""
        if not in_shape:
            return in_shape
        nd = len(in_shape)
        norm = sorted({(a + nd if a < 0 else a) for a in axes})
        return [in_shape[i] for i in range(nd) if i not in set(norm)]

    @staticmethod
    def _compute_unsqueezed_shape(in_shape, axes):
        """按 axes 在 in_shape 插入大小为 1 的维（归一化负轴、排序）。

        负轴按 ONNX 语义相对于 OUTPUT rank（len(in_shape)+len(axes)）归一化，
        不是输入 rank。例如 Unsqueeze([1,1,20], axes=[-1]) -> output rank 4,
        axis -1 -> 3 -> [1,1,20,1]（不是 [1,1,1,20]）。
        """
        nd = len(in_shape)
        out_rank = nd + len(axes)
        norm = sorted({(a + out_rank if a < 0 else a) for a in axes})
        out = []
        ai = 0
        for i in range(out_rank):
            if i in set(norm):
                out.append(1)
            else:
                out.append(in_shape[ai]); ai += 1
        return out

    @staticmethod
    def match_aliasable_squeeze_unsqueeze(dag_model):
        """匹配所有 axes 可解析为常量、且输入 shape 完全 concrete 的 Squeeze/Unsqueeze。

        不再要求单消费者——fold 会把压缩后 shape 传播给全部下游输入，多分叉也安全。
        唯一排除：输出直接是 graph output（别名会改 graph 输出名，破坏契约）。

        关键：输入 shape 必须完全 concrete（无 -1 dynamic sentinel）。fold 通过把
        view 后的 shape 写进下游消费者的 recorded shape 字段来生效，但 runtime 的
        has_dyn 守卫一旦看到 recorded shape 里有 -1 就会跳过 reshape_view，于是下游
        读到的是输入的 live（view 前）shape —— rank 错位 → 广播错（rotary Expand
        [1,8,1,128]→[1,8,2,1,128] 被算成 [1,8,8,1,128]）。动态输入必须保留节点，
        让 runtime 的 Squeeze/Unsqueeze op 真正执行 view。
        """
        matches = []
        graph_outputs = {o["name"] for o in dag_model.outputs}
        for node in dag_model.nodes.values():
            if node.op_type not in ("Squeeze", "Unsqueeze"):
                continue
            axes = FusionOptimizer._axes_as_list(dag_model, node)
            if axes is None:
                continue
            # 输出不能是 graph output（别名会改外部可见名）
            if any(o["name"] in graph_outputs for o in node.outputs):
                continue
            # 输入 shape 必须完全 concrete：含 -1 dynamic sentinel 的不 fold
            in_shape = node.inputs[0].get("shape", [])
            if any(d == -1 for d in in_shape):
                continue
            matches.append({"node": node})
        return matches

    @staticmethod
    def fold_aliasable_squeeze_unsqueeze(dag_model, match) -> bool:
        """别名 Squeeze/Unsqueeze 输出到输入，并把压缩/扩展后 shape 传播给所有
        下游消费者的输入 shape 字段。删节点。"""
        node = match["node"]
        in_name = node.inputs[0]["name"]
        out_name = node.outputs[0]["name"]

        # 算出 view 后的 shape，用于传播给下游。
        in_shape = node.inputs[0].get("shape", [])
        axes = FusionOptimizer._axes_as_list(dag_model, node)
        if node.op_type == "Squeeze":
            new_shape = FusionOptimizer._compute_squeezed_shape(in_shape, axes)
        else:
            new_shape = FusionOptimizer._compute_unsqueezed_shape(in_shape, axes)

        # 别名：下游所有指向 out_name 的输入改指 in_name，并更新其 shape 为 view 后值。
        for n in dag_model.nodes.values():
            for inp in n.inputs:
                if inp["name"] == out_name:
                    inp["name"] = in_name
                    inp["shape"] = list(new_shape)

        # 同步把 graph output 里若引用了 out_name 也改指（上面已排除 graph output，
        # 但保险起见仍处理——理论上不会触发）。
        if node.name in dag_model.nodes:
            del dag_model.nodes[node.name]
        return True

    @staticmethod
    def match_unsqueeze(dag_model):
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type == "Unsqueeze":
                if (
                    len(node.inputs) >= 1
                    and len(node.outputs) >= 1
                    and node.inputs[0]["shape"] == node.outputs[0]["shape"]
                ):
                    matches.append({"node": node})
        return matches

    @staticmethod
    def fold_unsqueeze(dag_model, match) -> bool:
        node = match["node"]
        input_name = node.inputs[0]["name"]
        output_name = node.outputs[0]["name"]

        if not FusionOptimizer._bypass_value(dag_model, output_name, input_name):
            return False

        del dag_model.nodes[node.name]
        return True

    @staticmethod
    def match_squeeze(dag_model):
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type == "Squeeze":
                if (
                    len(node.inputs) >= 1
                    and len(node.outputs) >= 1
                    and node.inputs[0]["shape"] == node.outputs[0]["shape"]
                ):
                    matches.append({"node": node})
        return matches

    @staticmethod
    def fold_squeeze(dag_model, match) -> bool:
        node = match["node"]
        input_name = node.inputs[0]["name"]
        output_name = node.outputs[0]["name"]

        if not FusionOptimizer._bypass_value(dag_model, output_name, input_name):
            return False

        del dag_model.nodes[node.name]
        return True

    @staticmethod
    def match_redundant_reshape(dag_model):
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type == "Reshape":
                if (
                    len(node.inputs) >= 1
                    and len(node.outputs) >= 1
                    and node.inputs[0]["shape"] == node.outputs[0]["shape"]
                ):
                    matches.append({"node": node})
        return matches

    @staticmethod
    def fold_redundant_reshape(dag_model, match) -> bool:
        node = match["node"]
        input_name = node.inputs[0]["name"]
        output_name = node.outputs[0]["name"]

        if not FusionOptimizer._bypass_value(dag_model, output_name, input_name):
            return False

        to_remove_initializers = []
        for inp in node.inputs[1:]:
            if inp["name"] in dag_model.initializers:
                to_remove_initializers.append(inp["name"])

        del dag_model.nodes[node.name]
        for init_name in to_remove_initializers:
            del dag_model.initializers[init_name]

        return True

    # ---- Redundant Shape elimination (shape-vector CSE) ----
    # The exporter emits Shape(x) once per consumer chain even when several
    # chains read the *same* tensor, so one runtime shape gets recomputed a
    # dozen times: post-fusion the LLM graph carries 241 Shape nodes over only
    # 4 distinct declared input shapes. Shape's output is a pure function of
    # its input's runtime shape, so two Shape nodes reading the same upstream
    # tensor necessarily produce bit-identical int64 vectors -- the later one's
    # consumers can be rebound onto the first and the node deleted.
    #
    # Soundness: the merge key is the **producer identity** (same input tensor
    # name => same byte buffer => same runtime shape), which is provable from
    # the graph alone. The declared shape is deliberately NOT used as a key:
    # ONNX shape inference runs earlier in optimize_model and rewrites the
    # exporter's 4 dim_params into ~991 per-dim junk symbols (unk__N), and the
    # DAG drops symbol names altogether (dynamic dims collapse to a -1
    # sentinel). A prototype that keyed on those symbols "collapsed" ~980
    # nodes, but 236 of the 241 shapes carry junk symbols after inference, and
    # the -1 dims cannot distinguish `seq` from `kv_len` -- so that reach
    # silently mis-merges distinct runtime dims. Keying on producer identity
    # reaches 241 -> 73 names (168 merges); "all dims concrete" adds nothing
    # because only 3 of the 241 shapes are fully static. That bound is real,
    # not an artifact of the key.
    @staticmethod
    def match_redundant_shape(dag_model):
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        initializer_names = set(getattr(dag_model, "initializers", {}))

        groups: Dict[str, List] = {}
        for node in dag_model.nodes.values():
            if node.op_type != "Shape" or len(node.inputs) != 1 or len(node.outputs) != 1:
                continue
            in_name = node.inputs[0]["name"]
            out_name = node.outputs[0]["name"]
            if not in_name or not out_name:
                continue
            # Never delete a node that produces a graph output, and stay
            # explicitly inside the int64 domain (Shape is int64 by
            # definition; a mis-typed graph must not merge across dtypes).
            if out_name in graph_outputs or out_name in initializer_names:
                continue
            if node.outputs[0].get("dtype") != 7:
                continue
            groups.setdefault(in_name, []).append(node)

        matches = []
        for in_name, nodes in groups.items():
            if len(nodes) < 2:
                continue
            canonical = nodes[0]
            duplicates = [n for n in nodes[1:]
                          if n.name in dag_model.nodes
                          and n.outputs[0]["name"] != in_name]
            if not duplicates:
                continue
            matches.append({"canonical": canonical, "duplicates": duplicates})
        return matches

    @staticmethod
    def fold_redundant_shape(dag_model, match) -> bool:
        canonical = match["canonical"]
        if canonical.name not in dag_model.nodes:
            return False
        canon_out = canonical.outputs[0]["name"]
        changed = False
        for dup in match["duplicates"]:
            if dup.name not in dag_model.nodes:
                continue
            dup_out = dup.outputs[0]["name"]
            # Rebind every consumer of the duplicate's shape vector onto the
            # canonical one, then drop the duplicate.
            if dup_out != canon_out:
                for other in dag_model.nodes.values():
                    if other.name == dup.name:
                        continue
                    for inp in other.inputs:
                        if inp["name"] == dup_out:
                            inp["name"] = canon_out
            del dag_model.nodes[dup.name]
            changed = True
        return changed

    # ---- Expand(-1) 守卫消除（Where(Equal(S, -ones), ones, S)） ----
    # torch 导出器把 expand(..., -1) 写成运行时守卫（LLM 图 59 处）：
    #   S = Concat(Shape 链…, ones)          # expand 的目标 shape 向量
    #   Where(Equal(S, Mul(ConstantOfShape(S), -1)), COS, S)
    # 语义：若调用方传 -1 则用 1 补维；静态导出图里 -1 永不流入 S（S 的元素
    # 全部来自 Shape/非负常量），Equal 恒 False，Where 恒取 Y=S。上游的
    # Mul/ConstantOfShape 已被 ConstantFolder 折叠，DAG 层残留形态为
    # Where(Equal(S, 全负 int 常量), 常量, S)。
    #
    # 折叠 = 纯 rewire（Where 的消费者改接 Y），不重建上游链、不新增节点；
    # 孤儿 Equal/常量由 prune_and_materialize 清理，被链外复用的维度 Gather
    # 自然保留。对比 ONNX 层 patch：DAG 层折叠不需要重建形状链，还省掉
    # 重建引入的新 dispatch。
    #
    # 可靠性论证：Equal 一侧被数据流证明「逐元素 ≥0」（shape 值域），另一侧
    # 是全负 int 常量 → 逐元素相等不可能 → Equal 输出全 False → Where ≡ Y，
    # 与 X 无关。非负传播取保守闭包（值语义逐元素拷贝）：
    #   Shape → 恒非负（张量维度定义非负）
    #   Concat → 所有输入非负才非负
    #   Gather/Unsqueeze/Squeeze/Reshape/Expand/Transpose/Slice/Identity/Cast
    #     → 取值来自 inputs[0]（其余输入只管选位/定形，不影响值域）
    #   initializer/Constant → 逐值判断；graph 输入与其余 op → UNKNOWN
    _VALUE_FROM_INPUT0_OPS = {
        "Gather", "Unsqueeze", "Squeeze", "Reshape", "Expand",
        "Transpose", "Slice", "Identity", "Cast",
    }

    @staticmethod
    def _guard_const_array(tname, dag_model, producer):
        """取张量名的常量载荷（initializer 或 Constant 节点），否则 None。"""
        if tname in dag_model.initializers:
            return numpy_helper.to_array(dag_model.initializers[tname])
        node = producer.get(tname)
        if node is not None and node.op_type == "Constant":
            v = node.attributes.get("value")
            return v if isinstance(v, np.ndarray) else None
        return None

    @staticmethod
    def match_expand_negone_guard(dag_model):
        producer, _ = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        initializers = getattr(dag_model, "initializers", {})

        nonneg_cache = {}

        def is_nonneg(tname, visiting=None):
            """tname 的值是否被证明逐元素 ≥0（shape 值域）。证不出即否。"""
            if tname in nonneg_cache:
                return nonneg_cache[tname]
            if visiting is None:
                visiting = set()
            if tname in visiting:
                return False  # 环 → 保守 UNKNOWN
            visiting = visiting | {tname}
            res = False
            node = producer.get(tname)
            if node is None:
                if tname in initializers:
                    arr = numpy_helper.to_array(initializers[tname])
                    # 数值 dtype 均可（int/float）：值是字面量，>=0 即非负
                    res = (arr.dtype.kind in "iuf" and arr.size > 0
                           and bool((arr >= 0).all()))
                # graph 输入等其他来源 → UNKNOWN
            elif node.op_type == "Shape":
                res = True  # 张量维度定义非负
            elif node.op_type == "Concat":
                res = all(is_nonneg(i["name"], visiting)
                          for i in node.inputs if i["name"])
            elif node.op_type in FusionOptimizer._VALUE_FROM_INPUT0_OPS:
                res = is_nonneg(node.inputs[0]["name"], visiting)
            elif node.op_type == "Constant":
                arr = node.attributes.get("value")
                res = (isinstance(arr, np.ndarray) and arr.dtype.kind in "iuf"
                       and arr.size > 0 and bool((arr >= 0).all()))
            nonneg_cache[tname] = res
            return res

        matches = []
        for node in dag_model.nodes.values():
            if node.op_type != "Where" or len(node.inputs) != 3:
                continue
            out_name = node.outputs[0]["name"]
            if not out_name or out_name in graph_outputs:
                continue
            cond = producer.get(node.inputs[0]["name"])
            if cond is None or cond.op_type != "Equal" or len(cond.inputs) != 2:
                continue
            neg_name = shape_name = None
            for inp in cond.inputs:
                nm = inp["name"]
                arr = FusionOptimizer._guard_const_array(nm, dag_model, producer)
                if (arr is not None and arr.dtype.kind in "iuf" and arr.size > 0
                        and bool((arr < 0).all())):
                    neg_name = nm
                elif not shape_name:
                    shape_name = nm
            if neg_name is None or shape_name is None:
                continue
            if not is_nonneg(shape_name):
                continue
            matches.append({"where": node, "equal": cond,
                            "y_name": node.inputs[2]["name"]})
        return matches

    @staticmethod
    def fold_expand_negone_guard(dag_model, match) -> bool:
        where = match["where"]
        if where.name not in dag_model.nodes:
            return False
        out_name = where.outputs[0]["name"]
        y_name = match["y_name"]
        # Where 的消费者全部改接 Y（Equal 恒 False → Where ≡ Y）
        _, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        for consumer, idx in consumers.get(out_name, []):
            consumer.inputs[idx]["name"] = y_name
        del dag_model.nodes[where.name]
        # Equal 无剩余消费者（且非图输出）才删；否则留给 prune
        equal = match["equal"]
        if equal.name in dag_model.nodes:
            equal_out = equal.outputs[0]["name"]
            graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
            still_used = (equal_out in graph_outputs
                          or any(inp["name"] == equal_out
                                 for n in dag_model.nodes.values()
                                 for inp in n.inputs))
            if not still_used:
                del dag_model.nodes[equal.name]
        return True

    # ---- repeat_kv Expand 消除（grouped MatMul 的转换器前置 pass）----
    # HF GQA 的 repeat_interleave 在导出图为每层 k/v 各一条链：
    #   R = Reshape(Expand(Unsqueeze(X)))
    #   X (b,hkv,S,D) → U (b,hkv,1,S,D) → E (b,hkv,rep,S,D) → R (b,hkv*rep,S,D)
    # R 直接作 attention 两个 MatMul 的 B 侧（k 链尾 Transpose 已被
    # fuse_transpose_into_matmul 折成 transB=1）。Expand+Reshape 纯为把 B 的
    # head 轴复制 rep 倍以对齐 A 的 head 轴——运行期逐字节复制 dispatch，还
    # 把动态 kv 维拖进 Expand 的 target-shape 解析（每轮 host↔GPU 往返）。
    #
    # 消除 = MatMul 的 B 侧整体改接 X 本体（含 shape/dtype 的 dict，A 侧不
    # 动），复制语义下沉到 MatMul：host 侧 lead 维检测 B == A/rep
    # （MatMulBuffer::execute），shader 用 bmap() 把 A 批索引映射到 B 批索引
    # （interleave 语义：head h 共享 kv head h//rep）。链上 U/E/R 变孤儿，
    # 其上游形状链由 prune_and_materialize 统一清理。
    #
    # 匹配条件全部为静态可证：hkv 与 rep 必须是静态注解值（rep>=2），形状
    # 契约逐轴核对。在 fuse_transpose_into_matmul (85) 之后运行——k 链的
    # Transpose 折进 transB=1 后，MatMul 的 B 侧才是 Reshape 输出。
    @staticmethod
    def match_repeat_kv_expand(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}

        def sole_consumer(out_name, expected):
            lst = consumers.get(out_name, [])
            return len(lst) == 1 and lst[0][0].name == expected.name

        matches = []
        for node in dag_model.nodes.values():
            if node.op_type != "MatMul" or len(node.inputs) < 2:
                continue
            a_dict, b_dict = node.inputs[0], node.inputs[1]
            ashape = a_dict.get("shape")
            rshape = b_dict.get("shape")
            # An input whose rank is not known yet (a deferred weight, a tensor
            # a previous pass produced without metadata) simply cannot be this
            # pattern; `[]` mirrors how the other rank-4 guards read an absent
            # shape and falls out at the same `continue`.
            ashape, rshape = ashape or [], rshape or []
            if len(ashape) != 4 or len(rshape) != 4:
                continue
            # B 侧链：R(Reshape) ← E(Expand) ← U(Unsqueeze) ← X，逐环单消费者
            r_node = producer.get(b_dict["name"])
            if (r_node is None or r_node.op_type != "Reshape"
                    or b_dict["name"] in graph_outputs
                    or not sole_consumer(b_dict["name"], node)):
                continue
            e_node = producer.get(r_node.inputs[0]["name"])
            if e_node is None or e_node.op_type != "Expand":
                continue
            e_out = e_node.outputs[0]["name"]
            if e_out in graph_outputs or not sole_consumer(e_out, r_node):
                continue
            u_node = producer.get(e_node.inputs[0]["name"])
            if u_node is None or u_node.op_type != "Unsqueeze":
                continue
            u_out = u_node.outputs[0]["name"]
            if u_out in graph_outputs or not sole_consumer(u_out, e_node):
                continue
            x_dict = u_node.inputs[0]
            xshape = x_dict.get("shape")
            ushape = u_node.outputs[0].get("shape")
            eshape = e_node.outputs[0].get("shape")
            if len(xshape or ()) != 4 or len(ushape or ()) != 5 or len(eshape or ()) != 5:
                continue
            hkv = xshape[1]
            if hkv in (-1, 0):
                continue
            # U = X 在轴 2 插 1（-1 动态轴按逐位相等核对）
            if not (ushape[0] == xshape[0] and ushape[1] == xshape[1]
                    and ushape[2] == 1 and ushape[3] == xshape[2]
                    and ushape[4] == xshape[3]):
                continue
            # E 与 U 除轴 2 外同形。E[2] 注解可为 -1（target shape 走动态
            # Concat 链，转换期解析不出 rep）——rep 改由 R/A 侧静态 head 数
            # 唯一确定：Reshape 元素数守恒要求 8*E[2] = R[1]，MatMul 批广播
            # 要求 A[1] = R[1]，故 rep = R[1]/hkv = A[1]/hkv。
            if not (eshape[0] == ushape[0] and eshape[1] == ushape[1]
                    and eshape[3] == ushape[3] and eshape[4] == ushape[4]):
                continue
            # R 轴结构：(b, hkv*rep, S, D)
            if not (rshape[0] == xshape[0] and rshape[2] == xshape[2]
                    and rshape[3] == xshape[3]):
                continue
            # rep 静态来源取交集（存在即须一致且 >=2；至少一处静态可证）
            reps = []
            if eshape[2] != -1:
                reps.append(eshape[2])
            if rshape[1] != -1:
                if rshape[1] % hkv != 0:
                    continue
                reps.append(rshape[1] // hkv)
            if ashape[1] != -1:
                if ashape[1] % hkv != 0:
                    continue
                reps.append(ashape[1] // hkv)
            if (not reps or reps[0] < 2
                    or any(r != reps[0] for r in reps)):
                continue
            if x_dict["dtype"] != b_dict["dtype"]:
                continue
            matches.append({
                "mm": node,
                "x_dict": dict(x_dict),
                "chain": [r_node, e_node, u_node],
            })
        return matches

    @staticmethod
    def fold_repeat_kv_expand(dag_model, match) -> bool:
        mm = match["mm"]
        if mm.name not in dag_model.nodes:
            return False
        # B 侧整体改接 X 的输出 dict（A 侧不动）；grouped 复制语义由
        # runtime 的 host lead 维检测 + shader bmap 接管
        mm.inputs[1] = match["x_dict"]
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        _, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        for nd in match["chain"]:
            if nd.name not in dag_model.nodes:
                continue
            out = nd.outputs[0]["name"]
            # 匹配时已验单消费者，此处必为孤儿；防御式保留仍有消费者的节点。
            # consumers 表是 rewiring 后一次性算的，链内下游（R）先删后，
            # 上游（E/U）名下仍挂着已出图的消费者——按「仍在图中」过滤后再判。
            if out in graph_outputs or any(
                    c.name in dag_model.nodes
                    for c, _ in consumers.get(out, [])):
                continue
            del dag_model.nodes[nd.name]
        return True

    @staticmethod
    def match_conv_bn(dag_model):
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        for node in dag_model.nodes.values():
            if node.op_type != "Conv":
                continue

            conv_out = node.outputs[0]["name"]
            conv_consumers = consumers.get(conv_out, [])

            if len(conv_consumers) != 1:
                continue

            bn_node, _ = conv_consumers[0]
            if bn_node.op_type != "BatchNormalization":
                continue

            matches.append(
                {
                    "conv_node": node,
                    "bn_node": bn_node,
                }
            )

        return matches

    @staticmethod
    def fold_conv_bn(dag_model, match) -> bool:
        node = match["conv_node"]
        bn_node = match["bn_node"]

        # inputs[1] are merged scale, bias, mean, variance respectively
        tensor_name = bn_node.inputs[1]["name"]
        if tensor_name not in dag_model.initializers:
            print(
                f"Warning: BatchNormalization parameters {tensor_name} not found, skipping fusion"
            )
            return False

        tensor_array = numpy_helper.to_array(dag_model.initializers[tensor_name])
        total_elements = len(tensor_array)
        padded_N = total_elements // 4

        scale_array = np.zeros(padded_N, dtype=np.float32)
        bias_array = np.zeros(padded_N, dtype=np.float32)
        mean_array = np.zeros(padded_N, dtype=np.float32)
        var_array = np.zeros(padded_N, dtype=np.float32)
        for i in range(padded_N // 4):
            base_idx = i * 16
            for j in range(4):
                scale_array[i * 4 + j] = tensor_array[base_idx + j]  # scale
                bias_array[i * 4 + j] = tensor_array[base_idx + 4 + j]  # bias
                mean_array[i * 4 + j] = tensor_array[base_idx + 8 + j]  # mean
                var_array[i * 4 + j] = tensor_array[base_idx + 12 + j]

        eps = float(bn_node.attributes.get("epsilon", 1e-5))

        has_conv_bias = len(node.inputs) > 2  # 输入0是data, 输入1是weights, 输入2是bias(如果有)

        conv_weight_name = node.inputs[1]["name"]
        if conv_weight_name not in dag_model.initializers:
            print(f"Warning: Conv weight {conv_weight_name} not found, skipping fusion")
            return False

        conv_weight = numpy_helper.to_array(dag_model.initializers[conv_weight_name])

        if has_conv_bias:
            conv_bias_name = node.inputs[2]["name"]
            if conv_bias_name not in dag_model.initializers:
                print(f"Warning: Conv bias {conv_bias_name} not found, skipping fusion")
                return False
            conv_bias = numpy_helper.to_array(dag_model.initializers[conv_bias_name])
        else:
            conv_bias = np.zeros(scale_array.shape, dtype=scale_array.dtype)

        print("Fusing Conv node", node.name, "with BN node", bn_node.name)
        # 执行参数融合
        # 计算: gamma / sqrt(var + eps)
        inv_std = scale_array / np.sqrt(var_array + eps)

        # 新权重 = 旧权重 * (gamma / sqrt(var + eps))
        # 对于卷积，我们需要正确处理维度
        fused_weight = conv_weight * inv_std.reshape(
            -1, 1, 1, 1
        )  # reshape to match conv weight shape

        # 新偏置 = (旧偏置 - mean) * (gamma / sqrt(var + eps)) + beta
        fused_bias = (conv_bias - mean_array) * inv_std + bias_array

        # 直接更新dag_model.initializers中的权重和偏置
        # 更新权重为融合后的权重
        fused_weight_tensor = numpy_helper.from_array(fused_weight, conv_weight_name)
        dag_model.initializers[conv_weight_name] = fused_weight_tensor

        # 为偏置创建名称（如果原来没有bias，现在添加）
        if has_conv_bias:
            conv_bias_name = node.inputs[2]["name"]
        else:
            conv_bias_name = f"{node.name}_fused_bias"

        fused_bias_tensor = numpy_helper.from_array(fused_bias, conv_bias_name)
        dag_model.initializers[conv_bias_name] = fused_bias_tensor

        fused = Node(
            op_type=node.op_type,
            name=node.name,
            attributes=dict(node.attributes),
            inputs=[
                node.inputs[0],  # 输入数据
                node.inputs[1],  # 权重（名称不变，但数值已更新）
                {"name": conv_bias_name, "shape": list(fused_bias.shape)},
            ],
            outputs=bn_node.outputs,
        )

        del dag_model.nodes[node.name]
        del dag_model.nodes[bn_node.name]
        dag_model.nodes[fused.name] = fused

        print("Fusing Conv+BN patterns...")
        return True

    @staticmethod
    def match_gated_conv(dag_model):
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        for node in dag_model.nodes.values():
            if node.op_type != "Mul" or len(node.inputs) != 2:
                continue

            inp0, inp1 = node.inputs[0]["name"], node.inputs[1]["name"]
            candidates = [(inp0, inp1), (inp1, inp0)]

            matched = False
            for conv_out, sig_out in candidates:
                if conv_out not in producer or sig_out not in producer:
                    continue

                conv_node = producer[conv_out]
                sig_node = producer[sig_out]

                if conv_node.op_type != "Conv" or sig_node.op_type != "Sigmoid":
                    continue

                if len(sig_node.inputs) != 1:
                    continue

                if sig_node.inputs[0]["name"] != conv_out:
                    continue

                conv_consumers = consumers[conv_out]
                if len(conv_consumers) != 2:
                    continue

                consumer_names = {c[0].op_type for c in conv_consumers}
                if consumer_names != {"Sigmoid", "Mul"}:
                    continue

                matches.append(
                    {
                        "conv_node": conv_node,
                        "sig_node": sig_node,
                        "mul_node": node,
                    }
                )
                matched = True
                break

            if matched:
                continue

        return matches

    @staticmethod
    def fold_gated_conv(dag_model, match) -> bool:
        conv_node = match["conv_node"]
        sig_node = match["sig_node"]
        mul_node = match["mul_node"]

        fused = Node(
            op_type=conv_node.op_type,
            name=conv_node.name,
            attributes=dict(conv_node.attributes),
            inputs=conv_node.inputs,
            outputs=mul_node.outputs,
        )
        fused.attributes["activation"] = "Swish"

        del dag_model.nodes[conv_node.name]
        del dag_model.nodes[sig_node.name]
        del dag_model.nodes[mul_node.name]
        dag_model.nodes[fused.name] = fused

        return True

    @staticmethod
    def match_conv_activation(dag_model):
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        ACTIVATIONS = {"Relu", "Sigmoid", "Tanh", "HardSwish", "Mish"}

        for node in dag_model.nodes.values():
            if node.op_type not in ["Conv", "BatchNormalization", "Add", "Gemm"]:
                continue

            if len(node.outputs) != 1:
                continue

            out_name = node.outputs[0]["name"]
            outs = consumers.get(out_name, [])

            if len(outs) != 1:
                continue

            next_node, _ = outs[0]

            if next_node.op_type not in ACTIVATIONS:
                continue

            if len(next_node.inputs) != 1:
                continue

            if next_node.inputs[0]["name"] != out_name:
                continue

            matches.append(
                {
                    "base_node": node,
                    "activation_node": next_node,
                }
            )

        return matches

    @staticmethod
    def fold_conv_activation(dag_model, match) -> bool:
        base_node = match["base_node"]
        activation_node = match["activation_node"]

        fused = Node(
            op_type=base_node.op_type,
            name=base_node.name,
            attributes=dict(base_node.attributes),
            inputs=base_node.inputs,
            outputs=activation_node.outputs,
        )
        fused.attributes["activation"] = activation_node.op_type

        del dag_model.nodes[base_node.name]
        del dag_model.nodes[activation_node.name]
        dag_model.nodes[fused.name] = fused

        return True

    @staticmethod
    def match_gap_conv(dag_model):
        """
        Match Conv that follows GlobalAveragePool for GEMM replacement.

        Conditions:
        1. GlobalAveragePool output shape is [N, C, 1, 1]
        2. Conv has kernel size 1x1 and stride 1x1
        3. Conv has no padding or padding that maintains the 1x1 output
        """
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        for node in dag_model.nodes.values():
            if node.op_type != "Conv":
                continue

            conv_input_name = node.inputs[0]["name"]

            if conv_input_name not in producer:
                continue

            gap_node = producer[conv_input_name]

            if gap_node.op_type != "GlobalAveragePool":
                continue

            kernel_shape = node.attributes.get("kernel_shape", [1, 1])
            strides = node.attributes.get("strides", [1, 1])
            pads = node.attributes.get("pads", [0, 0, 0, 0])

            if kernel_shape == [1, 1] and strides == [1, 1]:
                if pads == [0, 0, 0, 0] or (
                    pads[0] == pads[2] and pads[1] == pads[3] and pads[0] <= 1 and pads[1] <= 1
                ):
                    weight_name = node.inputs[1]["name"]
                    weight_tensor = None

                    if weight_name in dag_model.initializers:
                        weight_tensor = dag_model.initializers[weight_name]
                        original_shape = list(weight_tensor.dims)

                        if not (
                            len(original_shape) == 4
                            and original_shape[2] == 1
                            and original_shape[3] == 1
                        ):
                            continue

                    matches.append(
                        {
                            "gap_node": gap_node,
                            "conv_node": node,
                            "weight_tensor": weight_tensor,
                        }
                    )

        return matches

    @staticmethod
    def fold_gap_conv(dag_model, match) -> bool:
        """Fold matched GAP + Conv pattern into GEMM."""
        gap_node = match["gap_node"]
        conv_node = match["conv_node"]
        weight_tensor = match["weight_tensor"]

        weight_name = conv_node.inputs[1]["name"]

        if weight_tensor and weight_name in dag_model.initializers:
            original_shape = list(weight_tensor.dims)
            new_shape = [original_shape[0], original_shape[1]]

            weight_data = numpy_helper.to_array(weight_tensor)
            reshaped_weight = weight_data.reshape(new_shape)

            new_weight_tensor = numpy_helper.from_array(reshaped_weight, weight_name)
            new_weight_tensor.data_type = weight_tensor.data_type

            dag_model.initializers[weight_name] = new_weight_tensor

        gemm_attributes = {
            "alpha": 1.0,
            "beta": 1.0,
            "transA": 0,
            "transB": 0,
        }

        gemm_inputs = [
            gap_node.outputs[0],
            {
                "name": weight_name,
                "shape": (
                    [original_shape[0], original_shape[1]]
                    if weight_tensor
                    else conv_node.inputs[1]["shape"][:2]
                ),
            },
        ]

        if len(conv_node.inputs) > 2:
            gemm_inputs.append(conv_node.inputs[2])

        gemm_outputs = []
        for output in conv_node.outputs:
            orig_shape = output["shape"]
            new_shape = orig_shape[:]
            if len(new_shape) >= 2 and new_shape[-2:] == [1, 1]:
                new_shape = new_shape[:-2]

            gemm_outputs.append({"name": output["name"], "shape": new_shape})

            if hasattr(dag_model, "outputs"):
                for model_output in dag_model.outputs:
                    if model_output["name"] == output["name"]:
                        model_output["shape"] = new_shape

        gemm_node = Node(
            op_type="Gemm",
            name=f"Gemm_after_GAP_{conv_node.name}",
            attributes=gemm_attributes,
            inputs=gemm_inputs,
            outputs=gemm_outputs,
        )

        del dag_model.nodes[conv_node.name]
        dag_model.nodes[gemm_node.name] = gemm_node

        print(f"Replaced Conv '{conv_node.name}' after GlobalAveragePool with GEMM")
        return True

    @staticmethod
    def match_single_patch_conv(dag_model):
        """Match a Conv whose kernel covers the whole input -- a plain GEMM.

        The ViT/CLIP patch_embed is this shape: kernel == stride == the input's
        whole spatial extent, no pad, no dilation, group 1. Every batch item
        then has exactly one output pixel whose receptive field is the entire
        input, so

            out[b, oc] = sum_{ic,kd,kh,kw} X[b, ic, kd, kh, kw]
                                           * W[oc, ic, kd, kh, kw]

        is a MatMul with A = X flattened to [B, C*KD*KH*KW] (row-major identity
        -- the ONNX element order of X already is that flattening) and
        B = W flattened to [OC, C*KD*KH*KW] read transposed. No im2col
        permutation is needed because there is only one window.

        Worth doing: the SSBO direct convolution is one thread per output
        element with two scalar loads per FMA and no output-channel reuse --
        measured 8 GFLOP/s (75.9 ms) on the Qwen3-VL patch_embed, the single
        largest non-MatMul node of the vision tower, while the graph's own
        MatMuls run at ~270 GFLOP/s.

        Fail-closed on everything that would need a real im2col: overlapping
        windows (stride != kernel), padding, dilation, groups != 1, an input
        spatial dim that is not statically known, a weight that is not a
        constant, a weight shared with another node, or a consumer that would
        read the dropped all-ones output axes (only Reshape/Flatten are
        accepted -- the fold removes the [B, OC, 1, .., 1] -> [B, OC] unit
        dims, which a Concat/Reduce/broadcast consumer would see).
        """
        matches = []
        used = {}
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                used.setdefault(inp["name"], []).append(node.name)
        # Consumers of the Conv output, by tensor name.
        consumers = {}
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                consumers.setdefault(inp["name"], []).append(node)
        for node in dag_model.nodes.values():
            if node.op_type != "Conv" or len(node.inputs) < 2:
                continue
            attrs = node.attributes or {}
            if int(attrs.get("group", 1)) != 1:
                continue
            kernel = [int(k) for k in attrs.get("kernel_shape", [])]
            ndim = len(kernel)
            if ndim not in (2, 3):
                continue
            strides = [int(s) for s in attrs.get("strides", [1] * ndim)]
            dilations = [int(d) for d in attrs.get("dilations", [1] * ndim)]
            pads = [int(p) for p in attrs.get("pads", [0] * (2 * ndim))]
            if len(strides) != ndim or len(dilations) != ndim:
                continue
            if len(pads) != 2 * ndim or any(pads):
                continue
            if any(d != 1 for d in dilations):
                continue
            # Non-overlapping: the windows tile the input exactly.
            if strides != kernel:
                continue
            in_shape = node.inputs[0].get("shape") or []
            if len(in_shape) != ndim + 2 or any(
                not isinstance(d, int) or d <= 0 for d in in_shape[2:]
            ):
                continue
            # One window per batch item: the input *is* the receptive field.
            if [int(s) for s in in_shape[2:]] != kernel:
                continue
            weight_name = node.inputs[1]["name"]
            if weight_name not in dag_model.initializers:
                continue
            if len(used.get(weight_name, [])) != 1:
                # Sharing the constant would make the reshape below a lie for
                # the other consumer.
                continue
            weight_dims = [int(d) for d in dag_model.initializers[weight_name].dims]
            if len(weight_dims) != ndim + 2:
                continue
            if weight_dims[1] != int(in_shape[1]) or weight_dims[2:] != kernel:
                continue
            if any(c.op_type not in ("Reshape", "Flatten")
                   for c in consumers.get(node.outputs[0]["name"], [])):
                continue
            matches.append({
                "conv": node,
                "weight_name": weight_name,
                "kernel": kernel,
                "in_shape": [int(d) for d in in_shape],
                "out_channels": weight_dims[0],
                "has_bias": len(node.inputs) > 2,
            })
        if matches:
            print(f"[fold_single_patch_conv] {len(matches)} whole-input Conv -> "
                  f"MatMul candidate(s)")
        return matches

    @staticmethod
    def fold_single_patch_conv_to_matmul(dag_model, match) -> bool:
        """Rewrite a matched whole-input Conv as Reshape -> MatMul (-> Add).

        The Conv's output lost its all-ones spatial dims, so the tensor the
        consumers see is [B, OC] instead of [B, OC, 1, .., 1] -- the same bytes
        in the same order, and anything down the line either reshapes it (the
        Qwen3-VL tower reshapes it to [B, hidden] immediately) or reads no
        spatial axis. Every consumer's input ref and any graph-output
        declaration are updated to the new rank so shape-based passes
        downstream agree.
        """
        conv = match["conv"]
        weight_name = match["weight_name"]
        in_shape = match["in_shape"]
        out_channels = match["out_channels"]

        weight = dag_model.initializers[weight_name]
        arr = numpy_helper.to_array(weight)
        k = 1
        for d in arr.shape[1:]:
            k *= int(d)
        flat_weight = numpy_helper.from_array(arr.reshape(int(arr.shape[0]), k),
                                              weight_name)
        flat_weight.data_type = weight.data_type
        dag_model.initializers[weight_name] = flat_weight

        orig_output = conv.outputs[0]
        out_name = orig_output["name"]
        dtype = orig_output.get("dtype")
        out_shape = [in_shape[0], out_channels]
        new_nodes = []

        # A must be rank 2. ONNX guarantees a Conv input is [N, C, D, ..], so
        # there is always a flattening Reshape to insert; it is a 1:1 view of
        # the same bytes, which the runtime aliases (no copy).
        a_ref = conv.inputs[0]
        flat_name = f"{conv.name}_patch_flat"
        shape_name = f"{conv.name}_patch_flat_shape"
        shape_arr = np.array([-1, k], dtype=np.int64)
        dag_model.initializers[shape_name] = numpy_helper.from_array(
            shape_arr, shape_name)
        flat_ref = {"name": flat_name, "shape": [-1, k], "dtype": dtype,
                    "value_dynamic": a_ref.get("value_dynamic", False)}
        new_nodes.append(Node(
            op_type="Reshape",
            name=f"{conv.name}_patch_flatten",
            attributes={},
            inputs=[a_ref, {"name": shape_name, "shape": [2],
                            "dtype": TensorProto.INT64}],
            outputs=[flat_ref],
        ))
        a_ref = flat_ref

        if match["has_bias"]:
            mm_ref = {"name": f"{out_name}_mm", "shape": out_shape, "dtype": dtype,
                      "value_dynamic": orig_output.get("value_dynamic", False)}
        else:
            mm_ref = {"name": out_name, "shape": out_shape, "dtype": dtype,
                      "value_dynamic": orig_output.get("value_dynamic", False)}

        # transB: the ONNX weight is [OC, K] -- already the transposed B layout,
        # so nothing has to be materialized.
        new_nodes.append(Node(
            op_type="MatMul",
            name=f"{conv.name}_mm",
            attributes={"transB": 1},
            inputs=[a_ref, {"name": weight_name, "shape": [out_channels, k],
                            "dtype": dtype}],
            outputs=[mm_ref],
        ))

        if match["has_bias"]:
            bias_ref = dict(conv.inputs[2])
            bias_ref["shape"] = list(bias_ref.get("shape") or [out_channels])
            new_nodes.append(Node(
                op_type="Add",
                name=f"{conv.name}_bias",
                attributes={},
                inputs=[dict(mm_ref), bias_ref],
                outputs=[{"name": out_name, "shape": out_shape, "dtype": dtype,
                          "value_dynamic": orig_output.get("value_dynamic", False)}],
            ))

        # The produced tensor really is rank 2 now: repoint every reference to
        # the old rank-5 declaration, including a graph-output declaration.
        for other in dag_model.nodes.values():
            if other is conv:
                continue
            for inp in other.inputs:
                if inp["name"] == out_name:
                    inp["shape"] = list(out_shape)
        if hasattr(dag_model, "outputs"):
            for model_output in dag_model.outputs:
                if model_output["name"] == out_name:
                    model_output["shape"] = list(out_shape)

        del dag_model.nodes[conv.name]
        for node in new_nodes:
            dag_model.nodes[node.name] = node

        print(f"Folded whole-input Conv '{conv.name}' -> Reshape+MatMul"
              f"{'+Add' if match['has_bias'] else ''} "
              f"(K={k}, OC={out_channels}, weight {list(weight.dims)} -> "
              f"[{out_channels}, {k}])")
        return True

    # ---- 常量索引 Gather 折叠（priority 72） ----
    #
    # Gather(data, indices=常量, axis=a) 的索引常常是导出器写死的：ViT 的
    # grid_thw 分解、KV 轮里 K/V 的选择、shape 链的维度抽取。三条**等价**改写，
    # 一律 fail-closed（形状或索引证不出常量就原样留着，这次不折）：
    #
    #   (1) 沿 axis 长度为 1 + 标量索引 → Squeeze(data, axes=[a])。输出名与
    #       声明形状都不变，只是换了个算子；下一轮
    #       fold_aliasable_squeeze_unsqueeze (priority 95) 会把它别名成 view
    #       → 0 dispatch。
    #   (2) 索引恰是 [0..n-1] → 语义即 Identity：删节点，消费者直接改接 data
    #       （rank 与 shape 都不变，别名安全）。
    #   (3) data 是常量表（initializer / Constant 节点）且**只有本节点引用** →
    #       转换期把 np.take 的结果物化成新 initializer（沿用 Gather 的输出名，
    #       消费者一个都不用改），删节点、删原表。
    #
    # 为什么需要 (3)：ONNX 层的 ConstantFolder 只物化 ≤1MiB 的折叠结果
    # （_add_initializer 的 proto 2GB 上限保护）。更大的表折不动 —— 值进了 const
    # 字典当「已知常量」缓存，Gather 节点却原地保留，于是整张表以权重形态留在
    # vkopbin/VRAM 里，每轮还多一次 dispatch。这条补上 >1MiB 那块，且因为只在
    # 表的唯一消费者就是本节点时才折，blob 只会变小（表被删、切片 ≤ 表）。
    #
    # 不做：data 是运行期张量、索引是常量**向量**且选的是非单位轴的一段 —— 那是
    # 真切片，Slice 不见得比 Gather 便宜（还多一个 Squeeze 去维），收益为负；
    # 索引 >1 维（会升秩）也不覆盖。
    @staticmethod
    def _gather_axis(node, rank):
        """Gather 的 axis 归一化到 [0, rank)。"""
        axis = node.attributes.get("axis", 0)
        return axis + rank if axis < 0 else axis

    @staticmethod
    def _tensor_refs_elsewhere(dag_model, name, skip_node_name):
        """除 skip_node_name 外，是否还有节点输入或 graph 输出引用张量 name。"""
        for other in dag_model.nodes.values():
            if other.name == skip_node_name:
                continue
            for inp in other.inputs:
                if inp["name"] == name:
                    return True
        return any(o["name"] == name for o in getattr(dag_model, "outputs", []))

    @staticmethod
    def match_const_index_gather(dag_model):
        matches = []
        producer, _consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        for node in dag_model.nodes.values():
            if node.op_type != "Gather" or len(node.inputs) < 2 or not node.outputs:
                continue
            # 三条改写都会改这个张量的来源（换算子 / 变初始器），graph 输出的
            # 声明对它敏感，不碰。
            if any(o["name"] in graph_outputs for o in node.outputs):
                continue
            idx = FusionOptimizer._guard_const_array(
                node.inputs[1]["name"], dag_model, producer)
            if idx is None or idx.dtype.kind not in "iu" or idx.ndim > 1:
                continue
            in_shape = list(node.inputs[0].get("shape") or [])
            if not in_shape or len(idx.reshape(-1)) != idx.size:
                continue
            axis = FusionOptimizer._gather_axis(node, len(in_shape))
            if not (0 <= axis < len(in_shape)):
                continue
            matches.append({"node": node})
        return matches

    class _ProducerLookup:
        """producer.get(name) by a scan that stops at the first hit. A fold
        that needs the producer of one or two names (and mutates the graph,
        so a map built once per pass would go stale) paid for the full
        producer + consumer maps on every call: 842 calls, 1.4 s of a 19 s
        GLM-Edge conversion."""

        def __init__(self, dag_model):
            self._dag = dag_model

        def get(self, name, default=None):
            for n in self._dag.nodes.values():
                for o in n.outputs:
                    if o["name"] == name:
                        return n
            return default

    @staticmethod
    def fold_const_index_gather(dag_model, match) -> bool:
        node = match["node"]
        if node.name not in dag_model.nodes:
            return False
        producer = FusionOptimizer._ProducerLookup(dag_model)
        data_ref = node.inputs[0]
        data_name = data_ref["name"]
        out_name = node.outputs[0]["name"]
        in_shape = list(data_ref.get("shape") or [])
        idx = FusionOptimizer._guard_const_array(
            node.inputs[1]["name"], dag_model, producer)
        if idx is None or idx.dtype.kind not in "iu" or idx.ndim > 1 or not in_shape:
            return False
        axis = FusionOptimizer._gather_axis(node, len(in_shape))
        if not (0 <= axis < len(in_shape)):
            return False

        # (3) 常量表：转换期切片物化，表和节点一起消失。
        #     标量索引 + 一维表 → 结果是 rank-0，而 0 维初始器在 C++ 端
        #     Tensor<T> 里 size_ = 0（数据会丢），这种形状留给 (1)/(2) 与
        #     ConstantFolder。
        if not (idx.ndim == 0 and len(in_shape) == 1) \
                and out_name not in dag_model.initializers:
            try:
                table = FusionOptimizer._guard_const_array(
                    data_name, dag_model, producer)
            except Exception as e:
                table = None
                print(f"[fold_const_index_gather] table '{data_name}' "
                      f"undecodable ({e}); keeping Gather '{node.name}'")
            graph_inputs = {i["name"] for i in getattr(dag_model, "inputs", [])}
            if (table is not None and table.size
                    and data_name not in graph_inputs
                    and not FusionOptimizer._tensor_refs_elsewhere(
                        dag_model, data_name, node.name)):
                taken = np.ascontiguousarray(np.take(table, idx, axis=axis))
                dag_model.initializers[out_name] = numpy_helper.from_array(
                    taken, out_name)
                del dag_model.nodes[node.name]
                if data_name in dag_model.initializers:
                    del dag_model.initializers[data_name]
                else:
                    src = producer.get(data_name)
                    if src is not None and src.name in dag_model.nodes:
                        del dag_model.nodes[src.name]
                print(f"Materialized const-index Gather '{node.name}' -> "
                      f"initializer '{out_name}' ({list(table.shape)} "
                      f"{table.dtype} -> {list(taken.shape)}; table "
                      f"'{data_name}' dropped)")
                return True

        # (1) 单位长度 axis + 标量索引 → Squeeze（唯一的等价去维）。
        if idx.ndim == 0 and in_shape[axis] == 1:
            axes_name = f"{node.name}/squeeze_axes"
            if axes_name not in dag_model.initializers:
                dag_model.initializers[axes_name] = numpy_helper.from_array(
                    np.array([axis], dtype=np.int64), axes_name)
            dag_model.nodes[node.name] = Node(
                op_type="Squeeze",
                name=node.name,
                attributes={},
                inputs=[dict(data_ref),
                        {"name": axes_name, "shape": [1],
                         "dtype": TensorProto.INT64}],
                outputs=[node.outputs[0]],
            )
            print(f"Folded const-index Gather '{node.name}' -> Squeeze"
                  f"(axes=[{axis}]) (axis {axis} of {in_shape} has extent 1)")
            return True

        # (2) 索引恰是 [0..n-1] → Identity：删节点，消费者改接 data。
        if (idx.ndim == 1 and in_shape[axis] == int(idx.size)
                and np.array_equal(np.arange(idx.size, dtype=idx.dtype),
                                   idx.reshape(-1))
                and out_name not in getattr(dag_model, "causal_mask_inputs", ())):
            for other in dag_model.nodes.values():
                if other.name == node.name:
                    continue
                for inp in other.inputs:
                    if inp["name"] == out_name:
                        inp["name"] = data_name
            del dag_model.nodes[node.name]
            print(f"Folded identity Gather '{node.name}' (indices "
                  f"0..{idx.size - 1} over axis {axis}) -> '{data_name}'")
            return True

        return False

    @staticmethod
    def match_gemm_to_matmul(dag_model):
        """Lower every ONNX Gemm to MatMul (+ Add for the bias).

        Gemm and MatMul compute the same matrix product; the runtime only has
        high-performance kernels behind MatMul (split-K GEMV, WIDE, coopmat,
        tiled). Gemm's extras -- alpha, beta, transA, fused activation -- are
        unused on every model this converter sees (the GAP+Conv fusion emits
        alpha=1, beta=1, transA=0, transB=0, no activation; no other path
        produces a Gemm). Lowering here routes the image classifier head
        through the same kernels as the LLM MatMuls and lets Gemm's op/shader
        be deleted downstream.

        Supported: alpha==1, beta in {0,1}, transA==0, no activation.
        transB!=0 is carried as a MatMul attribute (the runtime reads B
        transposed, same convention as the Transpose->MatMul fusion). beta==1
        with a bias C becomes MatMul -> Add(C). Anything else is left alone
        (fail-closed) so a future Gemm with a real alpha/activation is not
        silently mis-compiled.
        """
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type != "Gemm":
                continue
            attrs = node.attributes or {}
            alpha = attrs.get("alpha", 1.0)
            beta = attrs.get("beta", 1.0)
            trans_a = attrs.get("transA", 0)
            activation = attrs.get("activation")
            # A quantized weight's scale rides in the slot right after the
            # bias, or right after B when there is no bias -- so the input
            # COUNT alone cannot say whether input 2 is C or a scale. The
            # runtime keys it off the weight's format (ops/Gemm.hpp:
            # `weight_int8 ? (inputs.size() == 4) : (inputs.size() > 2)`), and
            # this pass has to agree or it turns `[A, B, scale]` into
            # MatMul + Add(scale).
            weight_quantized = False
            if len(node.inputs) > 1:
                _w = dag_model.initializers.get(node.inputs[1]["name"])
                if _w is not None and _w.data_type in (
                        onnx.TensorProto.INT8, onnx.TensorProto.INT4,
                        onnx.TensorProto.UINT8, onnx.TensorProto.UINT4,
                        onnx.TensorProto.FLOAT8E4M3FN,
                        onnx.TensorProto.FLOAT8E5M2):
                    weight_quantized = True
            if weight_quantized:
                has_bias = len(node.inputs) >= 4
            else:
                has_bias = len(node.inputs) >= 3
            if trans_a != 0 or alpha != 1.0 or activation:
                # Not equivalent to a plain MatMul(+Add); leave for the Gemm
                # runtime op if it ever exists. Print so the gap is visible.
                print(f"  skip Gemm->MatMul for '{node.name}': "
                      f"alpha={alpha}, transA={trans_a}, activation={activation}")
                continue
            if beta == 1.0 and not has_bias:
                # beta defaults to 1 but there is no C to apply it to -- a no-op.
                beta = 0.0
            if beta not in (0.0, 1.0):
                print(f"  skip Gemm->MatMul for '{node.name}': beta={beta}")
                continue
            matches.append({"node": node, "beta": beta,
                            "has_bias": has_bias})
        return matches

    @staticmethod
    def fold_gemm_to_matmul(dag_model, match) -> bool:
        node = match["node"]
        beta = match["beta"]
        has_bias = match["has_bias"]
        trans_b = (node.attributes or {}).get("transB", 0)
        orig_output = node.outputs[0]
        out_name = orig_output["name"]

        # A weight-only quantized Gemm carries its dequant scale as the LAST
        # input: [A, B_int8, C, scale] with a bias, [A, B_int8, scale] without
        # (ops/Gemm.hpp derives which with `weight_int8 ? (size == 4) : (size >
        # 2)`). Lowering rebuilds the node as a MatMul, so the scale has to
        # travel with it -- MatMul's spelling is [A, B, scale]. Dropping it left
        # the weight with no table, which the runtime rejects, and a deferred
        # int4 weight would have been encoded without one.
        #
        # The bias, when present, is consumed by the Add below and must NOT be
        # carried; when absent, input 2 is already the scale and rides along.
        scale = node.inputs[3:] if (has_bias and len(node.inputs) > 3) else (
            node.inputs[2:] if (not has_bias and len(node.inputs) > 2) else [])
        bias = node.inputs[2] if has_bias else None

        if beta == 1.0:
            # MatMul writes a fresh tensor; Add reads it + the bias, writes the
            # Gemm's original output. Keeps every downstream consumer intact.
            mm_out_name = f"{out_name}_mm"
            mm_out = {"name": mm_out_name,
                      "shape": list(orig_output.get("shape", [])),
                      "dtype": orig_output.get("dtype"),
                      "value_dynamic": orig_output.get("value_dynamic", False)}
            mm_node = Node(
                op_type="MatMul",
                name=f"{node.name}_mm",
                attributes={"transB": trans_b} if trans_b else {},
                inputs=[node.inputs[0], node.inputs[1]] + list(scale),
                outputs=[mm_out],
            )
            # The Add's first operand references the MatMul's output. Node input
            # dicts are {name, shape, dtype, value_dynamic} everywhere else (the
            # parser builds them that way, and writes an explicit "shape": [] for
            # a tensor it cannot resolve), so mirror mm_out rather than passing a
            # bare {"name": ...}: that ref saved an empty ShapeRef, and
            # dag.build_shape_vec then raised KeyError('shape') *at save time* --
            # after the whole 4-minute conversion, with no .vkopbin written.
            mm_in = {"name": mm_out_name,
                     "shape": list(mm_out["shape"]),
                     "dtype": mm_out["dtype"],
                     "value_dynamic": mm_out["value_dynamic"]}
            add_node = Node(
                op_type="Add",
                name=f"{node.name}_bias",
                attributes={},
                inputs=[mm_in, bias],
                outputs=[orig_output],
            )
            dag_model.nodes[mm_node.name] = mm_node
            dag_model.nodes[add_node.name] = add_node
            del dag_model.nodes[node.name]
            print(f"Lowered Gemm '{node.name}' -> MatMul + Add(bias)")
        else:
            mm_node = Node(
                op_type="MatMul",
                name=node.name,
                attributes={"transB": trans_b} if trans_b else {},
                inputs=[node.inputs[0], node.inputs[1]] + list(scale),
                outputs=[orig_output],
            )
            dag_model.nodes[node.name] = mm_node
            print(f"Lowered Gemm '{node.name}' -> MatMul")
        return True

    @staticmethod
    def match_reducemean_reshape(dag_model):
        """
        Match ReduceMean + Reshape pattern for GlobalAveragePool replacement.

        Conditions:
        1. ReduceMean operates on HW dimensions (axes=[2, 3] or [-2, -1])
        2. Either:
           - Reshape removes trailing 1x1 dimensions (keepdims=1), OR
           - No reshape needed (keepdims=0 produces desired output shape)
        """
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        for node in dag_model.nodes.values():
            if node.op_type != "ReduceMean":
                continue

            axes = []
            keepdims = node.attributes.get("keepdims", 1)
            noop_with_empty_axes = node.attributes.get("noop_with_empty_axes", 0)

            if "axes" in node.attributes:
                axes = node.attributes["axes"]
            else:
                if len(node.inputs) > 1:
                    axes_input_name = node.inputs[1]["name"]
                    if axes_input_name in dag_model.initializers:
                        axes_tensor = dag_model.initializers[axes_input_name]
                        axes_array = numpy_helper.to_array(axes_tensor)
                        axes = (
                            axes_array.tolist()
                            if hasattr(axes_array, "tolist")
                            else list(axes_array)
                        )

            if len(axes) == 0 and noop_with_empty_axes == 1:
                continue
            elif len(axes) == 0 and noop_with_empty_axes == 0:
                continue

            input_shape = node.inputs[0]["shape"]
            normalized_axes = []
            for ax in axes:
                if ax < 0:
                    normalized_axes.append(len(input_shape) + ax)
                else:
                    normalized_axes.append(ax)

            if sorted(normalized_axes) != [2, 3]:
                continue

            output_after_reduce = node.outputs[0]["shape"]

            if keepdims == 1:
                reducemean_output_name = node.outputs[0]["name"]
                reducemean_consumers = consumers.get(reducemean_output_name, [])

                if len(reducemean_consumers) != 1:
                    continue

                reshape_node, _ = reducemean_consumers[0]

                if reshape_node.op_type != "Reshape":
                    continue

                reshape_node = dag_model.nodes.get(reshape_node.name)
                if not reshape_node:
                    continue

                output_after_reshape = reshape_node.outputs[0]["shape"]

                if (
                    len(output_after_reduce) == 4
                    and output_after_reduce[2] == 1
                    and output_after_reduce[3] == 1
                    and len(output_after_reshape) == len(input_shape) - 2
                    and output_after_reshape[:2] == output_after_reduce[:2]
                ):
                    matches.append(
                        {
                            "reducemean_node": node,
                            "reshape_node": reshape_node,
                            "case": "keepdims_1",
                        }
                    )

            elif keepdims == 0:
                if (
                    len(input_shape) == 4
                    and len(output_after_reduce) == 2
                    and input_shape[0] == output_after_reduce[0]
                    and input_shape[1] == output_after_reduce[1]
                ):
                    matches.append(
                        {
                            "reducemean_node": node,
                            "reshape_node": None,
                            "case": "keepdims_0",
                        }
                    )

        return matches

    @staticmethod
    def fold_reducemean_reshape(dag_model, match) -> bool:
        """Fold matched ReduceMean + Reshape pattern into GlobalAveragePool."""
        reducemean_node = match["reducemean_node"]
        reshape_node = match["reshape_node"]
        case = match["case"]

        globalavgpool_node = Node(
            op_type="GlobalAveragePool",
            name=f"GlobalAveragePool_from_{reducemean_node.name}"
            + (f"_to_{reshape_node.name}" if reshape_node else "_keepdims0"),
            attributes={},
            inputs=[reducemean_node.inputs[0]],
            outputs=[],
        )

        if case == "keepdims_1" and reshape_node:
            globalavgpool_node.outputs = [
                {
                    "name": reshape_node.outputs[0]["name"],
                    "shape": reshape_node.outputs[0]["shape"],
                }
            ]
            del dag_model.nodes[reshape_node.name]
        elif case == "keepdims_0":
            globalavgpool_node.outputs = [reducemean_node.outputs[0]]

        del dag_model.nodes[reducemean_node.name]
        dag_model.nodes[globalavgpool_node.name] = globalavgpool_node

        print(
            f"Replaced ReduceMean '{reducemean_node.name}'"
            + (f" and Reshape '{reshape_node.name}'" if reshape_node else "")
            + " with GlobalAveragePool"
        )
        return True

    @staticmethod
    def match_reduce_ops(dag_model):
        """Match all reduceXX operators for unification."""
        matches = []

        reduce_ops_map = {
            "ReduceSum": "sum",
            "ReduceMean": "mean",
            "ReduceMax": "max",
            "ReduceMin": "min",
            "ReduceProd": "prod",
            "ReduceSumSquare": "sum_square",
            "ReduceL1": "l1_norm",
            "ReduceL2": "l2_norm",
            "ReduceLogSum": "log_sum",
            "ReduceLogSumExp": "log_sum_exp",
        }

        for node in dag_model.nodes.values():
            op_type = node.op_type

            if op_type not in reduce_ops_map:
                continue

            axes = []
            noop_with_empty_axes = node.attributes.get("noop_with_empty_axes", 0)

            if "axes" in node.attributes:
                axes = node.attributes["axes"]
            else:
                if len(node.inputs) > 1:
                    axes_input_name = node.inputs[1]["name"]
                    if axes_input_name in dag_model.initializers:
                        axes_tensor = dag_model.initializers[axes_input_name]
                        axes_array = numpy_helper.to_array(axes_tensor)
                        axes = (
                            axes_array.tolist()
                            if hasattr(axes_array, "tolist")
                            else list(axes_array)
                        )

            if len(axes) == 0:
                if noop_with_empty_axes == 1:
                    continue
                elif noop_with_empty_axes == 0:
                    input_shape = node.inputs[0]["shape"]
                    axes = list(range(len(input_shape)))

            input_shape = node.inputs[0]["shape"]
            normalized_axes = []
            for ax in axes:
                if ax < 0:
                    normalized_axes.append(len(input_shape) + ax)
                else:
                    normalized_axes.append(ax)

            matches.append(
                {
                    "node": node,
                    "reduce_op": reduce_ops_map[op_type],
                    "normalized_axes": normalized_axes,
                }
            )

        return matches

    @staticmethod
    def fold_reduce_ops(dag_model, match) -> bool:
        """Fold matched reduce operator into unified Reduce node."""
        node = match["node"]
        reduce_op = match["reduce_op"]
        normalized_axes = match["normalized_axes"]

        reduce_attributes = {
            "reduce_op": reduce_op,
            "axes": normalized_axes,
            "keepdims": node.attributes.get("keepdims", 1),
        }

        reduce_inputs = [node.inputs[0]]

        reduce_node = Node(
            op_type="Reduce",
            name=node.name,
            attributes=reduce_attributes,
            inputs=reduce_inputs,
            outputs=node.outputs[:],
        )

        del dag_model.nodes[node.name]
        dag_model.nodes[reduce_node.name] = reduce_node

        print(f"Unified {node.op_type} '{node.name}' into Reduce node")
        return True

    @staticmethod
    def match_add_bias(dag_model):
        """
        Match Conv + Add pattern where Add adds bias to Conv output.

        Conditions:
        1. Conv has no bias (only 2 inputs: data and weights)
        2. Add's second input is a 1D constant tensor (bias)
        3. Add has only one consumer or the Conv output is only used by Add
        """
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        for node in dag_model.nodes.values():
            if node.op_type != "Conv":
                continue

            if len(node.inputs) != 2:
                continue

            conv_out_name = node.outputs[0]["name"]
            conv_consumers = consumers.get(conv_out_name, [])

            if len(conv_consumers) != 1:
                continue

            add_node, _ = conv_consumers[0]

            if add_node.op_type != "Add":
                continue

            if len(add_node.inputs) != 2:
                continue

            bias_input = None
            for inp in add_node.inputs:
                if inp["name"] != conv_out_name:
                    bias_input = inp
                    break

            if not bias_input:
                continue

            bias_name = bias_input["name"]
            if bias_name not in dag_model.initializers:
                continue

            bias_tensor = dag_model.initializers[bias_name]
            bias_array = numpy_helper.to_array(bias_tensor)

            if len(bias_array.shape) != 1:
                continue

            matches.append(
                {
                    "conv_node": node,
                    "add_node": add_node,
                    "bias_name": bias_name,
                    "bias_array": bias_array,
                }
            )

        return matches

    @staticmethod
    def fold_add_bias(dag_model, match) -> bool:
        """Fold Conv + Add(bias) into Conv with bias."""
        conv_node = match["conv_node"]
        add_node = match["add_node"]
        # bias_name = match["bias_name"]
        bias_array = match["bias_array"]

        new_bias_name = f"{conv_node.name}_bias"
        bias_tensor = numpy_helper.from_array(bias_array, new_bias_name)
        dag_model.initializers[new_bias_name] = bias_tensor

        fused = Node(
            op_type=conv_node.op_type,
            name=conv_node.name,
            attributes=dict(conv_node.attributes),
            inputs=[
                conv_node.inputs[0],
                conv_node.inputs[1],
                {"name": new_bias_name, "shape": list(bias_array.shape)},
            ],
            outputs=add_node.outputs,
        )

        del dag_model.nodes[conv_node.name]
        del dag_model.nodes[add_node.name]
        dag_model.nodes[fused.name] = fused

        print(f"Fused Conv '{conv_node.name}' + Add bias into Conv with bias")
        return True

    @staticmethod
    def match_isnan_where_softmax(dag_model):
        """
        Match pattern where IsNaN + Where is used to create a mask for Softmax.

        The pattern to match:
            softmax
            |     |
        IsNaN     |
            |     |
            Where
            |
        """
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        # 遍历所有Softmax节点
        for softmax_node in dag_model.nodes.values():
            if softmax_node.op_type != "Softmax":
                continue

            # 检查Softmax的输出是否同时连接到IsNaN和Where节点
            softmax_output_name = softmax_node.outputs[0]["name"]
            
            # 获取使用这个输出的所有消费者节点
            softmax_consumers = consumers.get(softmax_output_name, [])
            
            # 分离IsNaN和Where节点
            isnan_node = None
            where_node = None
            
            for consumer_node, _ in softmax_consumers:
                if consumer_node.op_type == "IsNaN":
                    isnan_node = consumer_node
                elif consumer_node.op_type == "Where":
                    where_node = consumer_node
            
            # 如果同时找到了IsNaN和Where节点
            if isnan_node and where_node:
                # 检查IsNaN的输出是否也连接到Where节点
                isnan_output_name = isnan_node.outputs[0]["name"]
                isnan_consumers = consumers.get(isnan_output_name, [])
                
                # 检查Where节点是否消费了IsNaN的输出
                isnan_output_used_by_where = any(
                    consumer_node == where_node for consumer_node, _ in isnan_consumers
                )
                
                if not isnan_output_used_by_where:
                    continue
                    
                # 验证Where节点有三个输入：condition, X, Y
                if len(where_node.inputs) == 3:
                    # 找到三个输入：条件、X值、Y值
                    condition_input = None
                    x_input = None
                    y_input = None

                    for i, inp in enumerate(where_node.inputs):
                        if inp["name"] == isnan_output_name:  # IsNaN的输出
                            condition_input = inp
                        elif inp["name"] == softmax_output_name:  # Softmax的输出
                            if x_input is None:
                                x_input = inp
                            else:
                                y_input = inp
                        else:  # 其他输入（通常是常量）
                            if x_input is None:
                                x_input = inp
                            elif y_input is None:
                                y_input = inp

                    # 确保找到了所有输入
                    if condition_input and x_input and y_input:
                        matches.append(
                            {
                                "softmax_node": softmax_node,
                                "isnan_node": isnan_node,
                                "where_node": where_node,
                                "condition_input": condition_input,
                                "x_input": x_input,
                                "y_input": y_input,
                            }
                        )
        return matches

    @staticmethod
    def fold_isnan_where_softmax(dag_model, match) -> bool:
        """
        Fold the IsNaN + Where pattern after Softmax into a modified Softmax operator.
        """
        softmax_node = match["softmax_node"]
        isnan_node = match["isnan_node"]
        where_node = match["where_node"]

        # 检查Where的Y输入是否是常量（通常是0）
        y_input = match["y_input"]
        replacement_value = 0.0

        if y_input["name"] in dag_model.initializers:
            # 如果Y输入是初始化器（常量），获取其值
            initializer = dag_model.initializers[y_input["name"]]
            tensor_array = numpy_helper.to_array(initializer)
            replacement_value = tensor_array.item() if tensor_array.size == 1 else 0.0

        # 获取Softmax的属性
        softmax_attrs = dict(softmax_node.attributes)
        softmax_attrs["nan_optimization"] = True
        softmax_attrs["nan_replacement_value"] = float(replacement_value)

        # 创建融合后的Softmax节点
        fused_softmax_node = Node(
            op_type="Softmax",
            name=f"{softmax_node.name}_nan_handled",
            attributes=softmax_attrs,
            inputs=softmax_node.inputs[:],  # 使用原始Softmax的输入
            outputs=where_node.outputs[:],  # 输出使用Where的输出
        )

        # 删除旧的节点
        nodes_to_delete = [isnan_node, where_node]
        for node in nodes_to_delete:
            if node.name in dag_model.nodes:
                del dag_model.nodes[node.name]

        # 替换Softmax节点
        if softmax_node.name in dag_model.nodes:
            del dag_model.nodes[softmax_node.name]

        # 添加融合后的节点
        dag_model.nodes[fused_softmax_node.name] = fused_softmax_node

        print(
            f"Fused Softmax + IsNaN + Where pattern into enhanced Softmax: {fused_softmax_node.name}"
        )
        return True

    @staticmethod
    def match_attention(dag_model):
        """Match the *post-fold* fused-attention subgraph.

        The pattern (scale and mask optional; the scale must be *inside* the
        mask Add, which is the order every real export uses):

              Q         K          V
              |         |          |
              |     [Transpose]?   |
              \\        |          |
               MatMul_qk           |
                  |                |
              [Mul/Div(scale)]     |    (HF: QK^T * head_dim**-0.5)
              [Add(att_mask)]      |    (HF: + attention_bias)
                  |                |
               Softmax             |
                  \\               /
                   -----MatMul_v--
                          |
                          Y

        Emits ``Attention(Q, K, V[, mask]) -> Y``, deleting the scale Mul/Div,
        the mask Add, the Softmax, both MatMuls and an unfolded K Transpose.
        ``softmax((QK^T + mask) * s)`` is *not* this pattern — the kernel
        scales QK^T only, so it declines and the MatMul epilogue keeps it.

        Two properties this matcher must have:

        * **Sound.** Every node it deletes is checked single-consumer first.
          The version this replaced checked none of that, required a scale-only
          Q path *and* a scale+transpose K path (so it never matched a modern
          graph, which scales QK^T after the MatMul), and emitted an op the
          runtime did not have. A fold here rewrites a live subgraph, so the
          single-consumer invariant is what makes the deletion safe.
        * **Bounded by what the kernel actually needs.** rank-4 ``[B,H,s,D]``
          inputs, a static even head_dim <= 256 (the shader's compile-time
          envelope), and consistent head counts. Everything else — batch, seq,
          kv_len — is read from the bound tensors at execute() time, so the
          decoder graph's symbolic ``[-1,16,-1,128]`` Q is fine and its 28
          attention blocks route through this op. (The previous kernel staged
          the whole KV row in shared memory and so declined anything symbolic;
          the tiled/online-softmax kernel lifted that.)
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        def _single_consumer(name):
            cs = consumers.get(name, [])
            return cs[0][0] if len(cs) == 1 else None

        def _to_float(v):
            """A 1-element scalar as a python float, or None. Initializers
            arrive as TensorProtos and folded Constants as ndarrays, but a
            plain numpy scalar (np.float32) is neither an ndarray nor a
            TensorProto, so fall back to float() rather than failing."""
            if v is None:
                return None
            try:
                import numpy as np

                arr = v if isinstance(v, np.ndarray) else None
                if arr is None:
                    from onnx import numpy_helper

                    arr = numpy_helper.to_array(v)
                if arr.size == 1:
                    return float(arr.reshape(-1)[0])
            except Exception:
                try:
                    return float(v)
                except Exception:
                    return None
            return None

        def _scalar_const(node):
            """(value, input_index) if node is a Mul/Div with a scalar
            initializer/Constant operand, else None. Constant `value` attrs are
            stored as ndarrays by the loader while initializers stay
            TensorProtos — _to_float accepts both."""
            for i, inp in enumerate(node.inputs):
                v = _to_float(dag_model.initializers.get(inp["name"]))
                if v is not None:
                    return v, i
                p = producer.get(inp["name"])
                if p is not None and p.op_type == "Constant":
                    val = p.attributes.get("value")
                    if val is not None:
                        v = _to_float(val)
                        if v is not None:
                            return v, i
                    if "value_float" in p.attributes:
                        return float(p.attributes["value_float"]), i
            return None

        def _is_scale_node(node):
            return (node is not None and node.op_type in ("Mul", "Div")
                    and len(node.inputs) == 2 and _scalar_const(node) is not None)

        def _add_side(inp):
            """Classify an Add operand: the QK data side feeds a MatMul or a
            scale node; the mask side feeds anything else."""
            p = producer.get(inp["name"])
            if p is None:
                return "mask"
            if p.op_type == "MatMul" or _is_scale_node(p):
                return "data"
            return "mask"

        def _dim_ok(got, want):
            """A recorded dim matches unless both are concrete and differ
            (<= 0 is the symbolic/unknown sentinel)."""
            return got <= 0 or want <= 0 or got == want

        matches = []
        for softmax_node in list(dag_model.nodes.values()):
            if softmax_node.op_type != "Softmax":
                continue
            if len(softmax_node.inputs) != 1 or len(softmax_node.outputs) != 1:
                continue
            sx_out = softmax_node.outputs[0]

            # Softmax feeds exactly one MatMul: P @ V.
            mm_v = _single_consumer(sx_out["name"])
            if mm_v is None or mm_v.op_type != "MatMul":
                continue
            if int(mm_v.attributes.get("transB", 0) or 0) != 0:
                continue
            if len(mm_v.inputs) != 2:
                continue
            v_side = [i for i in mm_v.inputs if i["name"] != sx_out["name"]]
            if len(v_side) != 1:
                continue
            v_input = v_side[0]

            # Peel the optional scale / mask back down to the QK MatMul.
            scale_val = 1.0
            scale_node = None
            add_node = None
            mask_input = None
            matmul_qk = None
            data_name = softmax_node.inputs[0]["name"]
            for _ in range(3):
                p = producer.get(data_name)
                if p is None:
                    break
                if p.op_type == "MatMul":
                    matmul_qk = p
                    break
                if len(p.inputs) != 2:
                    break
                # p's output has at least one consumer (the node below); a
                # _single_consumer() of None means zero *or* several, and
                # deleting a node with several is the unsound case.
                if _single_consumer(p.outputs[0]["name"]) is None:
                    break
                if p.op_type in ("Mul", "Div"):
                    if scale_node is not None:
                        break
                    sc = _scalar_const(p)
                    if sc is None:
                        break
                    val, idx = sc
                    if p.op_type == "Div" and idx != 1:
                        break  # Div(const, x) is not a scale
                    scale_val = (scale_val * val if p.op_type == "Mul"
                                 else scale_val / val)
                    scale_node = p
                    data_name = p.inputs[1 - idx]["name"]
                elif p.op_type == "Add":
                    # The kernel applies scale to QK^T only. Once a scale has
                    # been peeled, this Add is *outside* it — softmax((QK^T +
                    # mask) * s) scales the mask too, which this op cannot
                    # reproduce (the mask is a runtime tensor). Decline; the
                    # scale+bias MatMul epilogue keeps that form.
                    if add_node is not None or scale_node is not None:
                        break
                    data = [i for i in p.inputs if _add_side(i) == "data"]
                    masks = [i for i in p.inputs if _add_side(i) == "mask"]
                    if len(data) != 1 or len(masks) != 1:
                        break  # ambiguous: both look like data, or neither does
                    add_node = p
                    mask_input = masks[0]
                    data_name = data[0]["name"]
                else:
                    break

            if matmul_qk is None or len(matmul_qk.inputs) != 2:
                continue
            if _single_consumer(matmul_qk.outputs[0]["name"]) is None:
                continue
            # The kernel reads A in [.., rows, dim] and B in [.., dim, rows];
            # a transA would hand it one of these already transposed and the
            # head_dim check below would read the wrong axis.
            if int(matmul_qk.attributes.get("transA", 0) or 0) != 0:
                continue
            if int(mm_v.attributes.get("transA", 0) or 0) != 0:
                continue

            # Q and K. transB=1 (fuse_transpose_into_matmul@85 folded K's
            # transpose away) means B is the un-transposed [B,Hkv,kv,D] K —
            # exactly what the op wants. Otherwise accept an explicit 4-D
            # last-two-dims Transpose on B.
            q_in = k_in = transpose_k = None
            if int(matmul_qk.attributes.get("transB", 0) or 0) == 1:
                q_in, k_in = matmul_qk.inputs[0], matmul_qk.inputs[1]
            else:
                tp = producer.get(matmul_qk.inputs[1]["name"])
                if (tp is not None and tp.op_type == "Transpose"
                        and len(tp.inputs) == 1
                        and _single_consumer(tp.outputs[0]["name"]) is not None
                        and list(tp.attributes.get("perm", [])) == [0, 1, 3, 2]):
                    q_in, k_in, transpose_k = matmul_qk.inputs[0], tp.inputs[0], tp
            if q_in is None:
                continue
            # The kernel reads Q/K/V in [B,H,s,D] with no further permute; a
            # Transpose feeding any of them means the memory layout is
            # something else, so decline.
            if any(producer.get(t["name"]) is not None
                   and producer[t["name"]].op_type == "Transpose"
                   for t in (q_in, k_in, v_input)):
                continue

            q_shape = list(q_in.get("shape") or [])
            k_shape = list(k_in.get("shape") or [])
            v_shape = list(v_input.get("shape") or [])
            if len(q_shape) != 4 or len(k_shape) != 4 or len(v_shape) != 4:
                continue
            # Batch/seq/kv may be symbolic (recorded as -1): the kernel reads
            # them from the bound tensors at execute() time, so the decoder
            # graph's [-1,16,-1,128] Q reaches the op. What must be static is
            # what the shader's compile-time envelope depends on: head_dim
            # (MAX_HD, even-for-half2) and the head counts' divisibility.
            batch, num_heads, _seq, head_dim = q_shape
            kb, num_kv_heads, kv_len, kd = k_shape
            vb, vhkv, vkv, vd = v_shape
            if head_dim <= 0 or head_dim > 256 or head_dim % 2 != 0:
                continue
            if kd != head_dim or vd != head_dim:
                continue
            if kb != batch or vb != batch:
                continue
            if vhkv != num_kv_heads or vkv != kv_len:
                continue
            if num_heads == 0 or num_kv_heads == 0 or kv_len == 0:
                continue  # a genuinely empty dim, not a symbolic one
            if (num_heads > 0 and num_kv_heads > 0
                    and num_heads % num_kv_heads != 0):
                continue

            # The fused kernel reads the additive bias as ONE flat [B,S,kv]
            # block, indexed (b*S+s)*kv + j. Only a [B,1,S,kv] bias (which is
            # what HF exports and what the drivers ResizeInput per round) or a
            # batch-1 [S,kv] matrix lives in that layout. A per-head
            # [B,H,S,kv] bias, a [1,1,1,kv] row broadcast, or anything else
            # addresses the wrong element — or runs off the end — and no later
            # pass can see it. Declining the fusion keeps the graph's own
            # QK^T + mask Add, which is correct. (Dims the converter baked to
            # 1 are placeholders the driver resizes at run time, so this
            # compares the *recorded* dims; the runtime re-checks the real
            # element count and both are non-negative-or-unknown.)
            if mask_input is not None:
                m_shape = list(mask_input.get("shape") or [])
                ok = False
                if len(m_shape) == 4:
                    mb, mh, ms, mkv = m_shape
                    ok = (mh in (1, -1, 0) and _dim_ok(mb, batch)
                          and _dim_ok(ms, _seq) and _dim_ok(mkv, kv_len))
                elif len(m_shape) == 2 and batch == 1:
                    ok = _dim_ok(m_shape[0], _seq) and _dim_ok(m_shape[1], kv_len)
                if not ok:
                    continue

            nodes_to_delete = [matmul_qk, softmax_node, mm_v]
            for extra in (add_node, scale_node, transpose_k):
                if extra is not None:
                    nodes_to_delete.append(extra)

            matches.append({
                "q_input": q_in,
                "k_input": k_in,
                "v_input": v_input,
                "mask_input": mask_input,
                "scale_val": scale_val,
                "num_heads": num_heads,
                "num_kv_heads": num_kv_heads,
                "matmul_v": mm_v,
                "nodes_to_delete": nodes_to_delete,
            })

        print(f"Found {len(matches)} attention patterns for potential fusion")
        return matches

    @staticmethod
    def fold_attention(dag_model, match) -> bool:
        """Emit Attention(Q, K, V[, mask]) -> Y, reusing the final MatMul's
        output tensor. Q/K/V and the mask are shared tensors (or graph inputs)
        and are NOT deleted — only the per-layer op chain is."""
        mm_v = match["matmul_v"]

        inputs = [match["q_input"], match["k_input"], match["v_input"]]
        if match["mask_input"] is not None:
            inputs.append(match["mask_input"])

        attrs = {
            "num_heads": match["num_heads"],
            "num_kv_heads": match["num_kv_heads"],
            # Causality rides the additive mask the graph already exports (HF
            # materializes attention_bias as [B,1,S,kv]) — the kernel does not
            # synthesize it. Whether that mask is the *standard causal* one
            # (0 at j <= kv - q + i, fp16 min above) is the one thing the
            # graph cannot show, so it is taken from the model's declaration
            # (`vkop_causal_mask:<tensor>` metadata, or VKOP_CAUSAL_MASK at
            # conversion time). With it the kernel stops a causal row's KV
            # sweep at its diagonal, which halves a causal prefill; without
            # it the whole row is swept. The mask itself is applied either
            # way, so the flag can only change the speed, never the answer.
            "causal": 0,
        }
        if match["mask_input"] is not None and match["mask_input"].get(
            "name"
        ) in getattr(dag_model, "causal_mask_inputs", ()):
            attrs["mask_causal"] = 1
        if match["scale_val"] != 1.0:
            attrs["scale"] = match["scale_val"]

        fused = Node(
            op_type="Attention",
            name=f"Attention_fused_{mm_v.name}",
            attributes=attrs,
            inputs=inputs,
            outputs=mm_v.outputs[:],
        )
        for n in match["nodes_to_delete"]:
            if n is not None and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused

        print(f"Fused Attention pattern into '{fused.name}'")
        return True

    @staticmethod
    def match_kv_cache_append(dag_model):
        """Match the KV-cache rotation around an already-fused Attention.

        HF's cached decode path never keeps one KV tensor; every layer rotates
        it with a 7-node chain whose cost is linear in the context:

            past_key_values_L [1,2,Hkv,kv_past,D]        (graph input, driver-
                |             |                            preallocated to max_kv)
            Gather(axis=1,0) Gather(axis=1,1)             K history / V history
                 |               |
                 |          Transpose_2   Add_1          this round's projections
                 |               |         |
              Concat_5(ax=2)  Concat_6(ax=2)              K_full / V_full
                 |    |          |    |
                 |    Unsqueeze_32  Unsqueeze_33          (both axes=[1])
                 |        |             |
                 |        ---Concat_12(ax=1)---           present_key_values_L
                 |                            |
            Attention(Q,K_full,V_full,mask)  |           (both K_full/V_full feed
                 |                           |            it *and* the rotation)
                 Y                  present_key_values_L  (graph output)

        Every round both Concats *copy the entire past*, and the two Gathers copy
        it again: 2 Gather + 2 Concat + 2 Unsqueeze + 1 Concat = 7 dispatches per
        layer, 196 per round, moving ~4x the cache. Measured on Qwen3-VL that is
        48-50% of a decode round at kv_len=1024 and 69-71% at 4096.

        The Attention op's cache form subsumes all of it: it takes the history
        straight from `past` (a preallocated [1,2,Hkv,cap,D] SSBO it reads at the
        buffer's own row pitch — appending S rows never moves the past) plus the
        S fresh rows, and appends them to `present` in the same dispatch. So this
        fold rewires K_full/V_full to their *new-rows* operands, hands `past` to
        the op as input 3, makes `present` its output 1, and deletes all 7 nodes.

        Every deleted node is checked single-consumer first: K_full and V_full
        are the only tensors here with two consumers (the Attention and its
        Unsqueeze), and a fold that mis-deletes one would rewrite a live
        subgraph. The Gather index must be 0 for K and 1 for V — that is the
        [1,2,...] layout the op hardcodes — and both gathers must read the *same*
        graph input, which is what makes it a cache rather than two unrelated
        slices.
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        graph_inputs = {i["name"] for i in dag_model.inputs}
        graph_outputs = {o["name"] for o in dag_model.outputs}

        def _int_scalar(name):
            """The value of a scalar initializer / Constant output, or None.
            The loader folds Constants into initializers, but a pass that ran
            earlier may have left the node, so check both."""
            v = dag_model.initializers.get(name)
            if v is None:
                p = producer.get(name)
                if p is not None and p.op_type == "Constant":
                    v = p.attributes.get("value")
            if v is None:
                return None
            try:
                import numpy as np

                if not isinstance(v, np.ndarray):
                    from onnx import numpy_helper

                    v = numpy_helper.to_array(v)
                if v.size != 1:
                    return None
                return int(v.reshape(-1)[0])
            except Exception:
                return None

        def _float_scalar(name):
            """_int_scalar's float twin: the value of a scalar fp32 initializer
            (an fp8 cache's per-tensor Q/DQ scale), or None."""
            v = dag_model.initializers.get(name)
            if v is None:
                p = producer.get(name)
                if p is not None and p.op_type == "Constant":
                    v = p.attributes.get("value")
            if v is None:
                return None
            try:
                import numpy as np

                if not isinstance(v, np.ndarray):
                    from onnx import numpy_helper

                    v = numpy_helper.to_array(v)
                if v.size != 1:
                    return None
                return float(v.reshape(-1)[0])
            except Exception:
                return None

        def _axis(node, default=0):
            v = node.attributes.get("axis", default)
            try:
                return int(v)
            except Exception:
                return default

        def _single_consumer(name):
            cs = consumers.get(name, [])
            return cs[0][0] if len(cs) == 1 else None

        def _unsqueezed_at_1(node, src_shape):
            """`node` is Unsqueeze(src) -> a tensor of one higher rank with the
            new axis at 1 and every other dim preserved. Reads the shape rather
            than the axes operand: opset>=13 carries axes as an input, older
            ones as an attribute, and both mean the same thing here."""
            if node is None or node.op_type != "Unsqueeze" or len(node.inputs) < 1:
                return False
            if _single_consumer(node.outputs[0]["name"]) is None:
                return False
            out = list(node.outputs[0].get("shape") or [])
            if len(out) != len(src_shape) + 1 or out[1] != 1:
                return False
            return out[0] == src_shape[0] and out[2:] == list(src_shape[1:])

        matches = []
        for att in list(dag_model.nodes.values()):
            if att.op_type != "Attention" or len(att.inputs) < 3:
                continue
            k_full, v_full = att.inputs[1], att.inputs[2]
            kc = producer.get(k_full["name"])
            vc = producer.get(v_full["name"])
            if kc is None or vc is None:
                continue
            if kc.op_type != "Concat" or vc.op_type != "Concat":
                continue
            if _axis(kc) not in (2, -2) or _axis(vc) not in (2, -2):
                continue
            if len(kc.inputs) != 2 or len(vc.inputs) != 2:
                continue
            # [history, fresh rows] — the order the kernel indexes from kv_past.
            g_k, k_new = producer.get(kc.inputs[0]["name"]), kc.inputs[1]
            g_v, v_new = producer.get(vc.inputs[0]["name"]), vc.inputs[1]
            if g_k is None or g_v is None:
                continue
            if g_k.op_type != "Gather" or g_v.op_type != "Gather":
                continue
            if len(g_k.inputs) != 2 or len(g_v.inputs) != 2:
                continue
            if _axis(g_k, 1) != 1 or _axis(g_v, 1) != 1:
                continue
            past_k, past_v = g_k.inputs[0], g_v.inputs[0]
            if past_k["name"] != past_v["name"]:
                continue
            # An fp8 cache stores the graph's past/present as E4M3 bytes and
            # wraps the boundary in a DequantizeLinear (past -> fp16) /
            # QuantizeLinear (fp16 -> present), so the Gathers read the DQ's
            # output rather than the graph input. Follow that pair: folding it
            # into the op is what lets an fp8 cache stay in place (past ==
            # present) instead of routing the whole history through an fp16
            # intermediate every round — and it is the only way an fp8 cache can
            # take the ring, which requires the history not to move.
            cache_scale = None
            dq_node = producer.get(past_k["name"])
            if dq_node is not None and dq_node.op_type == "DequantizeLinear":
                if len(dq_node.inputs) < 2:
                    continue
                cache_scale = _float_scalar(dq_node.inputs[1]["name"])
                if cache_scale is None or cache_scale <= 0.0:
                    continue
                # The DQ must feed nothing but the two Gathers, or deleting it
                # would strand a live consumer.
                dq_cons = consumers.get(past_k["name"], [])
                if len(dq_cons) != 2:
                    continue
                if not ((dq_cons[0][0] is g_k and dq_cons[1][0] is g_v) or
                        (dq_cons[0][0] is g_v and dq_cons[1][0] is g_k)):
                    continue
                past_k = dq_node.inputs[0]
            if past_k["name"] not in graph_inputs:
                continue  # a cache the driver did not allocate is not a cache
            if past_k["name"] in graph_outputs:
                continue
            # K on dim-1 index 0, V on 1 — the op's layout, and the layout the
            # driver's KVCache::feedback() reads back.
            if _int_scalar(g_k.inputs[1]["name"]) != 0:
                continue
            if _int_scalar(g_v.inputs[1]["name"]) != 1:
                continue
            # The history slices must feed nothing but their Concat; otherwise
            # some other consumer is reading the past and would keep doing so
            # against a tensor this fold stops producing.
            if _single_consumer(g_k.outputs[0]["name"]) is not kc:
                continue
            if _single_consumer(g_v.outputs[0]["name"]) is not vc:
                continue
            # K_full/V_full feed exactly the Attention and their Unsqueeze.
            k_cons = consumers.get(k_full["name"], [])
            v_cons = consumers.get(v_full["name"], [])
            if len(k_cons) != 2 or len(v_cons) != 2:
                continue
            usq_k = next((c[0] for c in k_cons
                          if c[0].op_type == "Unsqueeze" and c[1] == 0), None)
            usq_v = next((c[0] for c in v_cons
                          if c[0].op_type == "Unsqueeze" and c[1] == 0), None)
            if usq_k is None or usq_v is None:
                continue
            if not any(c[0] is att for c in k_cons):
                continue
            if not any(c[0] is att for c in v_cons):
                continue
            k_shape = list(k_full.get("shape") or [])
            v_shape = list(v_full.get("shape") or [])
            if not _unsqueezed_at_1(usq_k, k_shape):
                continue
            if not _unsqueezed_at_1(usq_v, v_shape):
                continue
            # Both Unsqueezes feed one Concat(axis=1) — the `present` tensor,
            # which must be the graph output the driver preallocates.
            present_node = _single_consumer(usq_k.outputs[0]["name"])
            if present_node is None or present_node is not _single_consumer(
                    usq_v.outputs[0]["name"]):
                continue
            if present_node.op_type != "Concat" or len(present_node.inputs) != 2:
                continue
            if _axis(present_node) not in (1, -4):
                continue
            present_out = present_node.outputs[0]
            q_node = None
            if present_out["name"] not in graph_outputs:
                # fp8 cache: the present Concat feeds a QuantizeLinear whose fp8
                # output is the graph output. Both sides must share one scale —
                # the exporter emits a single per-tensor initializer — or the
                # round trip would not be the one the graph describes.
                if cache_scale is None:
                    continue
                q_node = _single_consumer(present_out["name"])
                if (q_node is None or q_node.op_type != "QuantizeLinear" or
                        len(q_node.inputs) < 2):
                    continue
                q_scale = _float_scalar(q_node.inputs[1]["name"])
                if q_scale is None or q_scale != cache_scale:
                    continue
                if q_node.outputs[0]["name"] not in graph_outputs:
                    continue
                present_out = q_node.outputs[0]

            matches.append({
                "attention": att,
                "k_new": k_new,
                "v_new": v_new,
                "past": past_k,
                "present": present_out,
                "cache_scale": cache_scale,
                "nodes_to_delete": [g_k, g_v, kc, vc, usq_k, usq_v,
                                    present_node] +
                                   ([dq_node] if dq_node is not None else []) +
                                   ([q_node] if q_node is not None else []),
            })

        print(f"Found {len(matches)} KV-cache append patterns for potential fusion")
        return matches

    @staticmethod
    def _widen_nvfp4_cache(dag_model, att, match):
        """Rewrite an NVFP4 cache's last axis from D to 9*D/8 (see the
        caller). A no-op for any other cache dtype. D must be a static multiple
        of 64 -- the op's writer lanes own 64-value quads -- or the cache cannot
        be laid out and the conversion fails here rather than at run time."""
        past_name = match["past"]["name"]
        pres_name = match["present"]["name"]
        entry = next((i for i in dag_model.inputs if i["name"] == past_name),
                     None)
        dt = (entry or {}).get("dtype", match["past"].get("dtype"))
        if dt not in ("float4e2m1fn", 23):
            return
        shape = list((entry or match["past"]).get("shape") or [])
        if len(shape) != 5 or not isinstance(shape[4], int) or \
                shape[4] <= 0 or shape[4] % 64 != 0:
            raise ValueError(
                f"nvfp4 KV cache {past_name}: head_dim must be a static "
                f"multiple of 64, got shape {shape}")
        width = shape[4] * 9 // 8

        def widen(t):
            s = list(t.get("shape") or [])
            if len(s) == 5:
                s[4] = width
                t["shape"] = s

        for coll, name in ((dag_model.inputs, past_name),
                           (dag_model.outputs, pres_name)):
            for t in coll:
                if t["name"] == name:
                    widen(t)
        widen(att.inputs[3])
        widen(att.outputs[1])

    @staticmethod
    def fold_kv_cache_append(dag_model, match) -> bool:
        """Rewire an Attention to the cache form and drop the rotation.

        `past` and `present` are graph inputs/outputs the driver allocated, so
        they are NOT deleted — only the 7-node rotation between them. Output 0
        keeps the MatMul's tensor name; output 1 takes `present`'s, which is how
        the runtime resolves it back to the preallocated buffer.
        """
        att = match["attention"]
        inputs = [att.inputs[0], match["k_new"], match["v_new"], match["past"]]
        inputs += att.inputs[3:]  # the additive mask, when the graph has one
        # A sliding-window ring needs the slot of logical row 0, which no shape
        # carries. The exporter declares it as a 1-element int32 graph input
        # `kv_ring_head`; when present, hand it to the op as a trailing input
        # (after the mask — the op finds it by dtype) and declare the ring. A
        # graph without it converts exactly as before.
        has_ring = any(i["name"] == "kv_ring_head"
                       for i in getattr(dag_model, "inputs", []))
        if has_ring:
            inputs.append({"name": "kv_ring_head"})
        att.inputs = inputs
        att.outputs = att.outputs[:1] + [match["present"]]
        # The cache replaces the mask-carried causality *and* the Concat-chain
        # present tensor; both are attributes the op reads at execute() time.
        att.attributes = dict(att.attributes)
        att.attributes["has_cache"] = 1
        if has_ring:
            att.attributes["has_ring"] = 1
        # fp8 cache: the Q/DQ pair that used to wrap the boundary is gone, so
        # the op owns the scale (it decodes on read, encodes on write). Present
        # only when the matcher followed that pair, so an fp16 cache is
        # unaffected.
        if match.get("cache_scale") is not None:
            att.attributes["cache_scale"] = float(match["cache_scale"])
            # NVFP4 cache: the op stores each D-value head-row as D/2 nibble
            # bytes plus D/16 E4M3 block scales (attention.comp NV_ROW_WORDS),
            # so past/present are 4-bit slot arrays whose last axis is 9*D/8,
            # not D. Declared here, where the format stops being a graph Q/DQ
            # pair and becomes the op's storage, so the runtime allocates and
            # the driver pitches the cache at the real row size.
            FusionOptimizer._widen_nvfp4_cache(dag_model, att, match)
        for n in match["nodes_to_delete"]:
            del dag_model.nodes[n.name]
        print(f"Fused KV-cache append into '{att.name}' "
              f"(present={match['present']['name']})")
        return True

    # ---- Attention: fold the Q/K/V head-reorder into the op (seq_major) -----
    #
    # The ViT vision encoder projects Q/K/V in seq-major order ([B,S,H,D]) and
    # then spends a Transpose per operand swapping heads and seq into the
    # [B,H,S,D] the Attention kernel was written for, plus one more to swap the
    # output back:
    #
    #     Split(axis=0) -> [1,N,H,D]        (a zero-copy range view)
    #       Squeeze -> [N,H,D]              (free view)
    #       ... fp16->fp32 Cast, RotaryEmbedding, fp32->fp16 Cast, for Q/K ...
    #       Transpose([1,0,2]) -> [H,N,D]   (a real permutation of the whole
    #       Unsqueeze(0) -> [1,H,N,D]        tensor -- ~0.13 ms, not a view)
    #       Attention -> [1,H,N,D]
    #     Transpose([0,2,1,3]) -> [1,N,H,D] (the same permutation, back)
    #
    # The kernel reads Q/K/V in D-long rows whichever way the H and S axes are
    # ordered -- only a row's base address and the step between consecutive kv
    # positions change -- so the op can read the Transpose's own input, the
    # rank-3 seq-major [N,H,D], and write the rank-4 [1,N,H,D] the undo
    # Transpose used to produce. That is `seq_major=1`; see ops/Attention.hpp.
    #
    # Nothing *before* the Transpose moves. That is the point: the vision tower
    # puts the RotaryEmbedding (and its Cast pair) between the Squeeze and the
    # Transpose, so the fold cannot rewire Q/K back to the Split output -- it
    # relabels where the op reads from, and the whole RoPE path stays wired to
    # the tensor it already had. Deleting the pair removes 3 real Transpose
    # dispatches and 3 Unsqueezes per block, plus the undo Transpose: on the
    # 24-block tower that is 96 + 72 dispatches gone, measured against the same
    # graph converted with VKOP_NO_FUSIONS=fuse_attention_seq_major as -12.7 ms
    # of Transpose GPU time (21.2 -> 8.6 ms) with the four outputs bit-identical.
    #
    # Sound because every deleted node is bound to exactly one consumer, the
    # pair's net effect is exactly Transpose([0,2,1,3]) on the rank-4 view
    # (squeeze(0)/unsqueeze(0) cancel, and [1,0,2] on the rank-3 inner axes is
    # that same swap), and all of Q/K/V must match -- a partial fold would leave
    # one operand in the other order. The output side is checked too: the undo
    # Transpose must be that exact permutation and single-consumer, or the
    # result would come out swapped twice. An Attention with a KV cache is
    # skipped: its fresh rows are read by the cache copy at the native pitch,
    # and the op rejects the combination.
    @staticmethod
    def _attn_head_reorder(dag_model, producer, consumers, tdict):
        """{"unsqueeze", "transpose", "src"} when `tdict` is the rank-4
        [1,H,S,D] view reached from a rank-3 [S,H,D] tensor by a
        Transpose(perm=[1,0,2]) plus the Unsqueeze(0) that restores the batch
        axis, else None. Only the two hops that turn the layout are inspected;
        whatever produced the Transpose's input stays where it is."""
        if len(consumers.get(tdict["name"], [])) != 1:
            return None
        unsq = producer.get(tdict["name"])
        if unsq is None or unsq.op_type != "Unsqueeze" or len(unsq.outputs) != 1:
            return None
        if not unsq.inputs:
            return None
        tr = producer.get(unsq.inputs[0]["name"])
        if (tr is None or tr.op_type != "Transpose" or len(tr.outputs) != 1
                or len(consumers.get(tr.outputs[0]["name"], [])) != 1):
            return None
        # The perm must swap exactly the seq and head axes of the rank-3 inner
        # form: [S,H,D] -> [H,S,D].
        perm = tr.attributes.get("perm")
        if not isinstance(perm, list) or [int(p) for p in perm] != [1, 0, 2]:
            return None
        if len(tr.inputs) != 1:
            return None
        # The Unsqueeze must put the batch axis back at the front, exactly
        # undoing the Squeeze upstream, or the pair is not a pure rank no-op.
        if FusionOptimizer._axes_as_list(dag_model, unsq) != [0]:
            return None
        src = tr.inputs[0]
        sdims = src.get("shape")
        # Rank 3, [S,H,D]: the form the op reads under seq_major (batch 1).
        # Rank 4 here would mean the transpose was not the head/seq swap at all.
        # The leading dim stays symbolic in the exported graph, so only the rank
        # is checked here.
        if sdims is None or len(sdims) != 3:
            return None
        return {"unsqueeze": unsq, "transpose": tr, "src": src}

    @staticmethod
    def match_attention_seq_major(dag_model):
        """Match a fused Attention whose Q/K/V are all wrapped in the
        head-reorder pair and whose output is transposed straight back."""
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        matches = []
        for node in list(dag_model.nodes.values()):
            if node.op_type != "Attention" or node.attributes.get("has_cache"):
                continue
            if len(node.inputs) < 3 or len(node.outputs) != 1:
                continue
            chains = []
            for i in (0, 1, 2):
                c = FusionOptimizer._attn_head_reorder(
                    dag_model, producer, consumers, node.inputs[i])
                if c is None:
                    break
                chains.append(c)
            else:
                # The head counts the op will derive from the shapes must be the
                # ones this graph was built for; a mismatch means the operands
                # were reordered somewhere upstream and the pairing is wrong.
                want = [node.attributes.get("num_heads"),
                        node.attributes.get("num_kv_heads"),
                        node.attributes.get("num_kv_heads")]
                if any(w is not None
                       and not FusionOptimizer._dim_matches(
                           chains[i]["src"]["shape"][1], int(w))
                       for i, w in enumerate(want)):
                    continue
                # The undo Transpose: Y is written in seq-major order too, so it
                # must go, or the result comes out swapped twice.
                y_name = node.outputs[0]["name"]
                cs = consumers.get(y_name, [])
                if len(cs) != 1:
                    continue
                otr = cs[0][0]
                # Rank-3 form: Squeeze(0) -> Transpose([1,0,2]) back to
                # [S,H,D] (MiniMax-H3 DiT/VAE); Y is then written rank-3.
                osq = None
                if (otr.op_type == "Squeeze" and len(otr.outputs) == 1
                        and FusionOptimizer._axes_as_list(dag_model, otr)
                        == [0]):
                    sq_cs = consumers.get(otr.outputs[0]["name"], [])
                    if len(sq_cs) != 1:
                        continue
                    osq, otr = otr, sq_cs[0][0]
                    want_perm = [1, 0, 2]
                else:
                    want_perm = [0, 2, 1, 3]
                if otr.op_type != "Transpose" or len(otr.outputs) != 1:
                    continue
                operm = otr.attributes.get("perm")
                if not isinstance(operm, list) or [int(p) for p in operm] != want_perm:
                    continue
                matches.append({
                    "attention": node,
                    "chains": chains,
                    "out_transpose": otr,
                    "out_tensor": otr.outputs[0],
                    "nodes_to_delete": [c["unsqueeze"] for c in chains]
                    + [c["transpose"] for c in chains]
                    + [otr] + ([osq] if osq is not None else []),
                })
        return matches

    @staticmethod
    def fold_attention_seq_major(dag_model, match) -> bool:
        """Move the op's read point onto the pre-permute rank-3 operands, take
        over the undo Transpose's output tensor, and declare seq_major=1."""
        att = match["attention"]
        att.inputs = list(att.inputs)
        for i, chain in enumerate(match["chains"]):
            att.inputs[i] = chain["src"]
        # Y now carries the layout the undo Transpose used to produce, so it
        # takes over that tensor: the consumers that named it keep resolving.
        att.outputs = [match["out_tensor"]] + list(att.outputs[1:])
        att.attributes = dict(att.attributes)
        att.attributes["seq_major"] = 1
        for n in match["nodes_to_delete"]:
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        print(f"Folded the Q/K/V head-reorder into '{att.name}' (seq_major=1)")
        return True

    # ---- Q/K/V component read (vision tower) -------------------------------
    # The vision tower computes one qkv projection per block as a single
    # MatMul -> [N, 3*H*D], Reshapes it to [N, 3, H, D], and then Transposes
    # ([1,0,2,3]) to [3, N, H, D] for exactly one reason: the following
    # Split(axis=0) then takes three *contiguous* slices, each a zero-copy
    # range view ([[zero-copy-range-views]]). Without it the split would be on
    # axis 1 and each slice would be strided (row pitch 3*H*D).
    #
    #     Transpose([N,C,H,D] -> [C,N,H,D])
    #       Split(axis=0) -> C x [1,N,H,D]   (range views)
    #       C x Squeeze   -> C x [N,H,D]
    #       -> RotaryEmbedding(Q), RotaryEmbedding(K), Attention(V)
    #
    # 5 dispatches per block, 24 blocks: the Transpose is a real kernel at
    # 9.4 ms (median, 8 interleaved rounds) and the Split/Squeezes are views.
    #
    # Neither obvious fold works: a Reshape is metadata-only and this is a real
    # permutation, and a row-major [M,N] MatMul output has the token axis
    # outermost while [C,N,H,D] needs it in the middle -- no weight permutation
    # moves where the token stride falls. So the three consumers read their
    # component straight out of the pre-Transpose tensor instead: RE gains
    # `input_component` and Attention gains `v_component`, each shifting the
    # read point by a constant stride. head_dim stays the innermost axis in
    # both layouts, so every existing access pattern (RE's real/imag pair at
    # d +/- half_dim, Attention's D-long V row) is untouched -- see
    # ops/RotaryEmbedding.hpp and ops/Attention.hpp.
    #
    # Sound because every deleted node has exactly one consumer and one output,
    # all three roles must match, and the two REs must be that same Attention's
    # Q and K -- a partial fold would leave an operand naming a tensor that no
    # longer exists, or silently pair one component with the wrong role. The
    # component index comes from the Split's output position (mapped by role,
    # not by the order the consumers are discovered), so a graph that packs
    # qkv differently still gets the right component.
    @staticmethod
    def _split_sizes(dag_model, split, count):
        """The Split's per-output sizes as a list, or None when they are not
        statically known (a missing input means ONNX's even split, which is
        [1]*count here and worth returning rather than declining)."""
        if len(split.inputs) < 2:
            return None
        name = split.inputs[1]["name"]
        init = dag_model.initializers.get(name)
        if init is None:
            return []
        try:
            arr = numpy_helper.to_array(init)
        except Exception:
            return []
        return [int(v) for v in arr.flatten().tolist()]

    @staticmethod
    def match_qkv_components(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])}
        matches = []
        for tr in list(dag_model.nodes.values()):
            if (tr.op_type != "Transpose" or len(tr.inputs) != 1
                    or len(tr.outputs) != 1):
                continue
            perm = tr.attributes.get("perm")
            if not isinstance(perm, list) or [int(p) for p in perm] != [1, 0, 2, 3]:
                continue
            src = tr.inputs[0]
            dims = src.get("shape")
            if dims is None or len(dims) != 4:
                continue
            count = dims[1] if isinstance(dims[1], int) else 0
            if count <= 1:
                continue
            # The Transpose's only consumer is the Split ...
            cs = consumers.get(tr.outputs[0]["name"], [])
            if len(cs) != 1:
                continue
            split = cs[0][0]
            if (split.op_type != "Split" or len(split.outputs) != count
                    or int(split.attributes.get("axis", 0)) != 0):
                continue
            # ... and its slices are the even ones: the fold hands each
            # consumer a component *index*, which only describes an equal split.
            sizes = FusionOptimizer._split_sizes(dag_model, split, count)
            if sizes is None:
                sizes = [1] * count
            if sizes != [1] * count:
                continue
            # Each slice: exactly one consumer, a Squeeze that drops the leading
            # size-1 axis (so what the role below reads is the rank-3 tensor its
            # addressing assumes), itself single-consumer.
            entries = []
            for comp, out in enumerate(split.outputs):
                if out["name"] in graph_outputs:
                    break
                cs2 = consumers.get(out["name"], [])
                if len(cs2) != 1:
                    break
                sq = cs2[0][0]
                if (sq.op_type != "Squeeze" or len(sq.inputs) != 2
                        or len(sq.outputs) != 1
                        or FusionOptimizer._axes_as_list(dag_model, sq) != [0]):
                    break
                if sq.outputs[0]["name"] in graph_outputs:
                    break
                cs3 = consumers.get(sq.outputs[0]["name"], [])
                if len(cs3) != 1:
                    break
                role, slot = cs3[0]
                entries.append({"comp": comp, "squeeze": sq, "role": role,
                                "slot": slot})
            else:
                qk = [e for e in entries
                      if e["role"].op_type == "RotaryEmbedding" and e["slot"] == 0
                      and len(e["role"].outputs) == 1]
                vs = [e for e in entries
                      if e["role"].op_type == "Attention" and e["slot"] == 2]
                if len(qk) != 2 or len(vs) != 1:
                    continue
                if len(qk) + len(vs) != count:
                    continue
                att = vs[0]["role"]
                if att.attributes.get("has_cache"):
                    continue
                # The two REs must be this same Attention's Q and K: the fold
                # assumes the tensor's components are the q/k/v of one op, and
                # an RE whose rotated output went elsewhere would mean it is
                # not that operand.
                att_slots = []
                ok = True
                for e in qk:
                    if e["role"].attributes.get("input_untransposed"):
                        ok = False
                        break
                    ocs = consumers.get(e["role"].outputs[0]["name"], [])
                    if (len(ocs) != 1 or ocs[0][0] is not att
                            or ocs[0][1] not in (0, 1)):
                        ok = False
                        break
                    att_slots.append(ocs[0][1])
                if not ok or sorted(att_slots) != [0, 1]:
                    continue
                matches.append({
                    "transpose": tr,
                    "split": split,
                    "src": src,
                    "qk": qk,
                    "v": vs[0],
                    "attention": att,
                    "nodes_to_delete": [tr, split]
                    + [e["squeeze"] for e in entries],
                })
        return matches

    @staticmethod
    def fold_qkv_components(dag_model, match) -> bool:
        """Point Q's and K's RotaryEmbedding and the Attention's V at the
        pre-Transpose [N,C,H,D] tensor, each declaring which component it
        reads, and drop the Transpose/Split/Squeezes."""
        for e in match["qk"]:
            e["role"].inputs = list(e["role"].inputs)
            e["role"].inputs[0] = match["src"]
            e["role"].attributes = dict(e["role"].attributes)
            e["role"].attributes["input_component"] = e["comp"]
        v = match["v"]
        v["role"].inputs = list(v["role"].inputs)
        v["role"].inputs[2] = match["src"]
        v["role"].attributes = dict(v["role"].attributes)
        v["role"].attributes["v_component"] = v["comp"]
        for n in match["nodes_to_delete"]:
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        att = match["attention"]
        print(f"Folded the qkv Transpose/Split/Squeeze chain into '{att.name}' "
              f"(components {[e['comp'] for e in match['qk']]} for Q/K, "
              f"{v['comp']} for V)")
        return True

    @staticmethod
    def match_rotary_embedding(dag_model):
        """Match the decomposed HF apply_rotary_pos_emb per-layer subgraph:

            X (Q/K, 4D [B,heads,seq,head_dim])
           / \\
         Slice  Slice_1          (first_half / second_half, axis=-1)
           |       |
           |      Neg
           |       |
           ---Concat---             (rotate_half = Concat(Neg(Slice_1), Slice))
               |
         Mul(cos)  Mul_1(sin)       (cos/sin from /rotary_emb/*, pre-broadcast)
               \\    /
                Add                 (q_rot = X*cos + rotate_half(X)*sin)
                 |
                 Y

        Bottom-up from each Add whose two inputs are both Mul outputs. cos/sin
        may pass through a Cast (fp16<->fp32); we follow a single Cast hop to
        find the rotary cos/sin tensor (the shared /Unsqueeze_6 / /Unsqueeze_7
        broadcast output), which becomes the fused node's cos/sin input.
        """
        producer = {}
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n

        def _other_input(node, exclude_name):
            for inp in node.inputs:
                if inp["name"] != exclude_name:
                    return inp
            return None

        def _follow_cast(tdict):
            """If tdict is produced by a Cast, return the Cast's input dict;
            otherwise return tdict unchanged. (cos/sin sometimes Cast hop.)"""
            pn = producer.get(tdict["name"])
            if pn is not None and pn.op_type == "Cast" and len(pn.inputs) >= 1:
                return pn.inputs[0]
            return tdict

        matches = []
        for add_node in list(dag_model.nodes.values()):
            if add_node.op_type != "Add" or len(add_node.inputs) != 2:
                continue
            mul_a = producer.get(add_node.inputs[0]["name"])
            mul_b = producer.get(add_node.inputs[1]["name"])
            if (mul_a is None or mul_b is None or
                    mul_a.op_type != "Mul" or mul_b.op_type != "Mul"):
                continue
            # One Mul is X*cos, the other is rotate_half(X)*sin. The rotate_half
            # Mul's non-cos input is a Concat; the X*cos Mul's non-cos input is
            # X directly.
            def _classify(mul):
                # Returns (x_input, cos_sin_input, is_rotate_half) or None.
                ia = mul.inputs[0]
                ib = mul.inputs[1]
                pa = producer.get(ia["name"])
                # rotate_half branch: one input produced by Concat.
                if pa is not None and pa.op_type == "Concat":
                    return ib, ia, True   # other is sin, this is rotate_half
                pb = producer.get(ib["name"])
                if pb is not None and pb.op_type == "Concat":
                    return ia, ib, True
                # X*cos branch: neither input is a Concat (X + cos).
                return None, None, False
            ca = _classify(mul_a)
            cb = _classify(mul_b)
            if ca[2] and not cb[2]:
                rot_mul, x_mul = mul_a, mul_b
                rot_other = ca[1]      # the sin input (Concat) for rot_mul
            elif cb[2] and not ca[2]:
                rot_mul, x_mul = mul_b, mul_a
                rot_other = cb[1]
            else:
                continue  # need exactly one rotate_half Mul

            # rotate_half Concat: Concat(Neg(Slice_1), Slice)
            concat_node = producer.get(rot_other["name"])
            if (concat_node is None or concat_node.op_type != "Concat" or
                    len(concat_node.inputs) != 2):
                continue
            in0 = concat_node.inputs[0]
            in1 = concat_node.inputs[1]
            neg_node = producer.get(in0["name"])
            slice_first = in1
            if neg_node is None or neg_node.op_type != "Neg":
                # try the other ordering
                neg_node = producer.get(in1["name"])
                slice_first = in0
                if neg_node is None or neg_node.op_type != "Neg":
                    continue
            # Neg's input is Slice_1 (second half).
            slice_1_node = producer.get(neg_node.inputs[0]["name"])
            if slice_1_node is None or slice_1_node.op_type != "Slice":
                continue
            # slice_first must be a Slice on the same X.
            slice_node = producer.get(slice_first["name"])
            if slice_node is None or slice_node.op_type != "Slice":
                continue
            # Both slices share the same data input X.
            if slice_node.inputs[0]["name"] != slice_1_node.inputs[0]["name"]:
                continue
            x_name = slice_node.inputs[0]["name"]
            # x_mul's X input must equal x_name; the other input is cos.
            x_in_xmul = None
            cos_in = None
            for inp in x_mul.inputs:
                if inp["name"] == x_name:
                    x_in_xmul = inp
                else:
                    cos_in = inp
            if x_in_xmul is None or cos_in is None:
                continue
            # rot_mul's sin input is the non-Concat input.
            sin_in = _other_input(rot_mul, rot_other["name"])
            if sin_in is None:
                continue
            # Follow a Cast hop on cos/sin to reach the rotary broadcast tensor.
            cos_in = _follow_cast(cos_in)
            sin_in = _follow_cast(sin_in)

            matches.append({
                "x_name": x_name,
                "x_input": slice_node.inputs[0],  # X tensor dict
                "cos_input": cos_in,
                "sin_input": sin_in,
                "add_node": add_node,
                "mul_cos": x_mul,
                "mul_sin": rot_mul,
                "concat_node": concat_node,
                "neg_node": neg_node,
                "slice_node": slice_node,
                "slice_1_node": slice_1_node,
            })
        print(f"Found {len(matches)} rotary-embedding patterns for potential fusion")
        return matches

    @staticmethod
    def match_split_rope(dag_model):
        """Concat([a*c - b*s, b*c + a*s, rest], axis=-1) where a, b, rest are
        Slices X[..., :R], X[..., R:2R], X[..., 2R:] and c/s are [.., R]
        tables shared by both products. Rank-3 seq-major X ([S, H, D]) only:
        RotaryEmbedding's seq_major form, cos/sin [S, 1, 2R] after the fold."""
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        P = lambda t: producer.get(t["name"])

        def mul_parts(node):
            if node is None or node.op_type != "Mul" or len(node.inputs) != 2:
                return None
            return node.inputs[0]["name"], node.inputs[1]["name"]

        def single(name, node):
            cs = consumers.get(name, [])
            return len(cs) == 1 and cs[0][0] is node

        matches = []
        for cat in list(dag_model.nodes.values()):
            if cat.op_type != "Concat" or len(cat.inputs) != 3:
                continue
            if int(cat.attributes.get("axis", 0)) not in (-1, 2):
                continue
            sub, add, rest = P(cat.inputs[0]), P(cat.inputs[1]), P(cat.inputs[2])
            if (sub is None or sub.op_type != "Sub" or add is None
                    or add.op_type != "Add" or rest is None
                    or rest.op_type != "Slice"):
                continue
            m1, m2 = P(sub.inputs[0]), P(sub.inputs[1])
            m3, m4 = P(add.inputs[0]), P(add.inputs[1])
            parts = [mul_parts(m) for m in (m1, m2, m3, m4)]
            if any(p is None for p in parts):
                continue
            # m1 = a*c, m2 = b*s, m3 = b*c, m4 = a*s (operands in any order)
            sl = {}
            tab = {}
            ok = True
            for m, (x0, x1) in zip(("ac", "bs", "bc", "as"), parts):
                p0 = producer.get(x0)
                if p0 is not None and p0.op_type == "Slice":
                    sname, tname = x0, x1
                else:
                    sname, tname = x1, x0
                if sl.setdefault(m[0], sname) != sname or \
                        tab.setdefault(m[1], tname) != tname:
                    ok = False
                    break
            if not ok or len(sl) != 2 or len(tab) != 2 or tab["c"] == tab["s"]:
                continue
            sa, sb = producer.get(sl["a"]), producer.get(sl["b"])
            if sa is None or sb is None or sa.op_type != "Slice" or \
                    sb.op_type != "Slice":
                continue
            x = sa.inputs[0]
            if sb.inputs[0]["name"] != x["name"] or \
                    rest.inputs[0]["name"] != x["name"]:
                continue
            xs = list(x.get("shape") or [])
            if len(xs) != 3 or not isinstance(xs[-1], int):
                continue
            D = xs[-1]
            got = []
            for s_ in (sa, sb, rest):
                v = FusionOptimizer._const_scalar_ints(dag_model, producer, s_,
                                                       [1, 2, 3])
                st = (FusionOptimizer._const_scalar_ints(
                    dag_model, producer, s_, [4])
                      if len(s_.inputs) > 4 and s_.inputs[4]["name"] else [1])
                if v is None or st is None or st[0] != 1 or \
                        v[2] not in (-1, 2):
                    got = None
                    break
                got.append((v[0], min(v[1], D)))
            if not got:
                continue
            (a0, a1), (b0, b1), (r0, r1) = got
            R = a1
            if not (a0 == 0 and b0 == R and b1 == 2 * R and r0 == 2 * R
                    and r1 == D and 0 < 2 * R <= D):
                continue
            # every intermediate read once (Slices: a and b twice, by design)
            inner = [m1, m2, m3, m4, sub, add]
            if not all(single(n.outputs[0]["name"], c) for n, c in
                       ((m1, sub), (m2, sub), (m3, add), (m4, add),
                        (sub, cat), (add, cat))):
                continue
            if not single(rest.outputs[0]["name"], cat):
                continue
            if len(consumers.get(sa.outputs[0]["name"], [])) != 2 or \
                    len(consumers.get(sb.outputs[0]["name"], [])) != 2:
                continue
            ct = next(i for i in m1.inputs if i["name"] == tab["c"])
            st_ = next(i for i in m2.inputs if i["name"] == tab["s"])
            cs = list(ct.get("shape") or [])
            if not cs or cs[-1] != R:
                continue
            matches.append({"cat": cat, "x": x, "cos": ct, "sin": st_,
                            "R": R,
                            "dead": inner + [sa, sb, rest]})
        if matches:
            print(f"[fuse_split_rope] {len(matches)} split-half partial RoPE")
        return matches

    @staticmethod
    def fold_split_rope(dag_model, match) -> bool:
        if any(n.name not in dag_model.nodes for n in match["dead"]) or \
                match["cat"].name not in dag_model.nodes:
            return False
        R = match["R"]
        tabs = []
        for key in ("cos", "sin"):
            t = match[key]
            dname = f"{t['name']}__rope2x"
            if not any(o["name"] == dname for n in dag_model.nodes.values()
                       for o in n.outputs):
                shape = list(t.get("shape") or [])
                shape2 = shape[:-1] + [2 * R]
                dag_model.nodes[f"Concat_{dname}"] = Node(
                    op_type="Concat", name=f"Concat_{dname}",
                    attributes={"axis": -1}, inputs=[dict(t), dict(t)],
                    outputs=[{"name": dname, "shape": shape2,
                              "dtype": t.get("dtype"),
                              "value_dynamic": t.get("value_dynamic", False)}])
            tabs.append({"name": dname,
                         "shape": list(t.get("shape") or [])[:-1] + [2 * R],
                         "dtype": t.get("dtype"),
                         "value_dynamic": t.get("value_dynamic", False)})
        cat = match["cat"]
        fused = Node(op_type="RotaryEmbedding",
                     name=f"RotaryEmbedding_split_{cat.name}", attributes={},
                     inputs=[dict(match["x"])] + tabs,
                     outputs=cat.outputs[:])
        for n in match["dead"] + [cat]:
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        dag_model.build_dependencies()
        return True

    @staticmethod
    def fold_rotary_embedding(dag_model, match) -> bool:
        """Fold the 7-node rotate_half subgraph into one RotaryEmbedding node.

        New node: RotaryEmbedding(X, cos, sin) -> Add's output. cos/sin are the
        pre-broadcast [B,1,S,head_dim] tensors (shared across layers, NOT
        deleted). Only the per-layer apply nodes (Slice, Slice_1, Neg, Concat,
        Mul(cos), Mul_1(sin), Add) are removed.
        """
        add_node = match["add_node"]
        x_input = match["x_input"]
        cos_input = match["cos_input"]
        sin_input = match["sin_input"]

        fused = Node(
            op_type="RotaryEmbedding",
            name=f"RotaryEmbedding_fused_{add_node.name}",
            attributes={},
            inputs=[x_input, cos_input, sin_input],
            outputs=add_node.outputs[:],  # reuse the Add's output tensor
        )

        nodes_to_delete = [
            match["slice_node"], match["slice_1_node"], match["neg_node"],
            match["concat_node"], match["mul_cos"], match["mul_sin"],
            match["add_node"],
        ]
        for n in nodes_to_delete:
            if n and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]

        dag_model.nodes[fused.name] = fused
        return True

    # ---- RMSNorm fusion ----
    # Collapses the 9-op HF RMSNorm decomposition into one RMSNorm op:
    #   Cast0(fp16->fp32) -> Pow(2) -> ReduceMean(axes=[-1]) -> Add(eps)
    #     -> Sqrt -> Div(1,.) -> Mul(x,.) -> Cast1(->fp16) -> Mul(weight) -> OUT
    # The leading Cast0 has 2 consumers (Pow for variance, Mul for x*inv_rms),
    # which is why fuse_elemwise_chain can't take it (single-consumer invariant).
    # Must run BEFORE fuse_elemwise_chain (priority 60); registered at 82.
    @staticmethod
    def match_rms_norm(dag_model):
        producer = {}
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
        consumers = {}
        for n in dag_model.nodes.values():
            for i in n.inputs:
                consumers.setdefault(i["name"], []).append(n)

        def _single_consumer(name):
            cs = consumers.get(name, [])
            return cs[0] if len(cs) == 1 else None

        def _resolve_eps(eps_input):
            """eps is a scalar Constant (folded to initializer) or Constant
            node with a value/value_float attr. Return a python float or None.
            The dag_model stores Constant `value` attrs as ndarrays (converter
            applies numpy_helper.to_array at load), while initializers remain
            TensorProtos — handle both."""
            def _to_float(v):
                try:
                    import numpy as np
                    if isinstance(v, np.ndarray):
                        return float(v.reshape(-1)[0])
                except Exception:
                    pass
                try:
                    from onnx import numpy_helper
                    return float(numpy_helper.to_array(v).reshape(-1)[0])
                except Exception:
                    return None

            name = eps_input["name"]
            # initializer (ConstantFolder folds Constants into initializers).
            init = dag_model.initializers.get(name)
            if init is not None:
                f = _to_float(init)
                if f is not None:
                    return f
            # Constant node (value or value_float attr).
            cn = producer.get(name)
            if cn is not None and cn.op_type == "Constant":
                v = cn.attributes.get("value")
                if v is not None:
                    f = _to_float(v)
                    if f is not None:
                        return f
                if "value_float" in cn.attributes:
                    return float(cn.attributes["value_float"])
            return None

        matches = []
        # VKOP_RMSNORM_DEBUG: one line per reduction arm, so a real conversion
        # can say WHY its norms did not fuse. Off by default (it allocates a
        # Counter per call and the matcher runs once per optimization round).
        _dbg = bool(os.environ.get("VKOP_RMSNORM_DEBUG"))
        _why = {}
        def _miss(reason, node=None):
            if _dbg:
                _why[reason] = _why.get(reason, 0) + 1
                if _why[reason] == 1 and node is not None:
                    print(f"[rmsnorm-debug] first '{reason}': {node.name}")
            return None
        for rm_node in list(dag_model.nodes.values()):
            if rm_node.op_type != "ReduceMean":
                continue
            pow_node = producer.get(rm_node.inputs[0]["name"])
            if pow_node is None or pow_node.op_type != "Pow":
                if _dbg:
                    _miss(f"pow is {pow_node.op_type if pow_node else None}")
                continue
            cast0 = producer.get(pow_node.inputs[0]["name"])
            if cast0 is None:
                # No producer at all: `Pow` reads a graph input or a constant,
                # which is not a norm of an activation. Keep the old refusal.
                continue
            # The fp32-promotion Cast is OPTIONAL. It is only how the export
            # spells `x.float() ** 2`; an optimizer pass that proves it a
            # no-op (onnxoptimizer's eliminate_nop_cast does exactly that once
            # the residual Add feeding it is fp32) leaves `Pow` reading the
            # activation through a Reshape/Add/Gather instead. Requiring the
            # Cast by shape silently dropped EVERY norm in the graph --
            # measured on the MiniMax-H3 DiT (bf16): 210 of 210, at 268 ms per
            # denoising step, while the same model's fp16 text tower kept all
            # 200 of its fusions. So: a Cast here means x is its input, and
            # anything else means x is `Pow`'s input itself.
            if cast0.op_type != "Cast":
                cast0 = None
            # x is the activation the norm scales: the promotion Cast's input
            # when that Cast survived, else whatever `Pow` reads directly.
            x_input = (cast0.inputs[0] if cast0 is not None
                       else pow_node.inputs[0])
            # ... and the tensor the inverse-RMS multiply sees is the Cast's
            # OUTPUT when there is one (the promotion happens before the
            # multiply), else that same direct input.
            mul1_x = (cast0.outputs[0]["name"] if cast0 is not None
                      else pow_node.inputs[0]["name"])
            # Walk the forward chain. The head is fixed --
            #     ReduceMean -> Add(eps) -> Sqrt -> Div(1/x) -> Mul(x * inv)
            # -- and so is the tail's weight multiply, but BOTH Casts in the
            # export's spelling are optional:
            #
            #   Cast(x -> fp32) Pow ReduceMean Add Sqrt Div Mul[1]
            #   [Cast(narrow to act width)] Mul[2](weight)
            #
            # `Mul1` produces fp32 (or whatever width the promotion made it).
            # The narrowing Cast back to the activation width is what Mul2
            # consumes. Which of the two Casts survive is up to the exporter's
            # and the optimizer's dtype inference, and requiring either one by
            # shape silently drops norms: on the MiniMax-H3 DiT (bf16) every
            # one of its 210 norms inferred Mul1's output as bf16 already, the
            # narrowing Cast folded away, and the chain walk broke exactly
            # there ("chain broke at Cast (got Mul)"), while the same model's
            # fp16 text tower kept all 200. So the walk takes the fixed
            # skeleton and treats a Cast as an optional narrowing step.
            chain = []
            cur = rm_node
            broken = None
            for op_type in ["Add", "Sqrt", "Div", "Mul"]:
                nxt = _single_consumer(cur.outputs[0]["name"])
                if nxt is None or nxt.op_type != op_type:
                    broken = (f"{op_type} (got "
                              f"{nxt.op_type if nxt is not None else 'none'})")
                    break
                chain.append(nxt)
                cur = nxt
            if broken is not None:
                if _dbg:
                    _miss(f"chain broke at {broken}", rm_node)
                continue
            add_node, sqrt_node, div_node, mul1_node = chain

            # Optional narrowing Cast, then the weight multiply.
            nxt = _single_consumer(mul1_node.outputs[0]["name"])
            cast1_node = None
            if nxt is not None and nxt.op_type == "Cast":
                cast1_node = nxt
                nxt = _single_consumer(cast1_node.outputs[0]["name"])
            mul2_node = nxt if (nxt is not None and nxt.op_type == "Mul") \
                else None
            # Weightless (q/k norm, `rms(x, None)`): the chain ends at the
            # narrowing Cast and the fused node gets a ones weight of the
            # normalized axis. A `Mul1` with no consumer at all is NOT that --
            # its result is dead, and fusing it would resurrect the norm.
            weightless = cast1_node is not None and mul2_node is None
            if mul2_node is None and not weightless:
                if _dbg:
                    _miss(f"tail is {nxt.op_type if nxt is not None else 'none'}"
                          f" after mul1", rm_node)
                continue

            # eps: Add's non-ReduceMean input.
            eps_val = None
            for inp in add_node.inputs:
                if inp["name"] == rm_node.outputs[0]["name"]:
                    continue
                eps_val = _resolve_eps(inp)
                if eps_val is not None:
                    break
            if eps_val is None:
                if _dbg:
                    _miss("eps unresolved", rm_node)
                continue

            # Div must be 1/sqrt (numerator is a scalar Constant, denom is Sqrt).
            # Mul1 must multiply x (the norm's input, through the promotion Cast
            # when there is one) by Div (inv_rms): one input is x's output, the
            # other is Div's output.
            cast0_out = mul1_x
            div_out = div_node.outputs[0]["name"]
            mul1_ins = {i["name"] for i in mul1_node.inputs}
            if cast0_out not in mul1_ins or div_out not in mul1_ins:
                if _dbg:
                    _miss(f"mul1 missing x({mul1_x in mul1_ins}) "
                          f"or div({div_out in mul1_ins})", rm_node)
                continue

            # Mul2 (final): one input is the normalized x (through the
            # narrowing Cast when it survived), the other is the weight. A
            # weightless norm has no Mul2 at all -- its result is the cast
            # output, or Mul1's when even the Cast folded away.
            norm_out = (cast1_node.outputs[0]["name"] if cast1_node is not None
                        else mul1_node.outputs[0]["name"])
            weight_input = None
            ones_dim = None
            if mul2_node is not None:
                for inp in mul2_node.inputs:
                    if inp["name"] != norm_out:
                        weight_input = inp
                        break
                if weight_input is None:
                    if _dbg:
                        _miss("mul2 has no weight input", rm_node)
                    continue
            elif not weightless:
                # A Mul1 that feeds something else entirely: not a norm.
                if _dbg:
                    _miss("mul1 does not end the norm", rm_node)
                continue

            # x_input is the activation the norm scales (assigned above, next
            # to the optional-Cast handling).

            # axis from ReduceMean.axes (default [-1]).
            axis = -1
            axes_attr = rm_node.attributes.get("axes")
            if isinstance(axes_attr, list) and len(axes_attr) == 1:
                axis = int(axes_attr[0])
            if weightless:
                xs = list(x_input.get("shape") or [])
                if (not xs or axis not in (-1, len(xs) - 1)
                        or not isinstance(xs[-1], int) or xs[-1] <= 0
                        or rm_node.attributes.get("keepdims", 1) in (0, [0])):
                    if _dbg:
                        _miss(f"weightless shape axis={axis} xs={xs} "
                              f"keepdims={rm_node.attributes.get('keepdims', 1)}",
                              rm_node)
                    continue
                ones_dim = int(xs[-1])

            matches.append({
                "x_input": x_input,
                "weight_input": weight_input,
                "ones_dim": ones_dim,
                "eps_val": eps_val,
                "axis": axis,
                "mul2_node": mul2_node if mul2_node is not None else (
                    cast1_node if cast1_node is not None else mul1_node),
                "nodes_to_delete": [
                    cast0, pow_node, rm_node, add_node, sqrt_node,
                    div_node, mul1_node, cast1_node, mul2_node,
                ],
            })
        if _dbg and _why:
            print(f"[rmsnorm-debug] missed: {_why}")
        print(f"Found {len(matches)} RMSNorm patterns for potential fusion")
        return matches

    @staticmethod
    def fold_rms_norm(dag_model, match) -> bool:
        """Emit RMSNorm(x, weight) -> Mul2's output. Delete the 9 source nodes."""
        mul2_node = match["mul2_node"]
        weight_input = match["weight_input"]
        if weight_input is None:
            d = match["ones_dim"]
            wname = f"rmsnorm_ones_{d}"
            if wname not in dag_model.initializers:
                dag_model.initializers[wname] = numpy_helper.from_array(
                    np.ones(d, dtype=np.float32), wname)
            weight_input = {"name": wname, "shape": [d],
                            "dtype": TensorProto.FLOAT}
        fused = Node(
            op_type="RMSNorm",
            name=f"RMSNorm_fused_{mul2_node.name}",
            attributes={"eps": match["eps_val"], "axis": match["axis"]},
            inputs=[match["x_input"], weight_input],
            outputs=mul2_node.outputs[:],  # reuse the final Mul's output tensor
        )
        for n in match["nodes_to_delete"]:
            if n and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        return True

    # ---- Decomposed LayerNorm ----
    # opset<17 / tf2onnx / onnxsim-rerun exports write LayerNorm out as
    # primitives instead of the fused op:
    #
    #   mean = ReduceMean(x, [-1], keepdims=1)
    #   sub  = Sub(x, mean)
    #   var  = ReduceMean(Mul(sub, sub), [-1], keepdims=1)
    #   std  = Sqrt(Add(var, eps))
    #   y    = Add(Mul(Div(sub, std), w), b)
    #
    # BERT / T5 / Whisper exports are all this shape, and skip_layernorm and
    # layernorm_scale only fire on a real LayerNormalization node — so none of
    # it used to fuse. Measured on a synthetic tf2onnx-style block, the other
    # 55 passes left `Sub / Mul / Reduce / Reduce / FusedElemwise`: two full
    # reductions plus three dispatches where one LayerNorm kernel does the job
    # (ops/LayerNorm.hpp computes mean and var in one reduction pass).
    #
    # The spelling varies and every variant below is accepted:
    #   * Sub(x, mean) and Sub(mean, x) (the latter negates the weight);
    #   * Pow(sub, 2) and Mul(sub, sub) for the square;
    #   * Div(sub, std) and Mul(sub, Reciprocal(std));
    #   * optional fp32-promotion Cast at the head and narrowing Cast(s) at the
    #     tail (promotion is exact, and the kernel accumulates in fp32 anyway);
    #   * optional Mul(weight) / Add(bias) — a missing one becomes ones/zeros;
    #   * ReduceMean, or the "Reduce" spelling unify_reduce_operators emits.
    @staticmethod
    def _const_float(dag_model, producer, tname):
        """The value of a single-element float constant, or None.

        Reads both an initializer (a TensorProto) and a `Constant` node, whose
        `value` attribute the loader stores as an ndarray.
        """
        init = dag_model.initializers.get(tname)
        if init is not None:
            try:
                arr = numpy_helper.to_array(init)
                if arr.size == 1:
                    return float(arr.reshape(-1)[0])
            except Exception:
                pass
        cn = producer.get(tname)
        if cn is not None and cn.op_type == "Constant":
            v = cn.attributes.get("value")
            if v is not None:
                try:
                    arr = np.asarray(v)
                    if arr.size == 1:
                        return float(arr.reshape(-1)[0])
                except Exception:
                    pass
            if "value_float" in cn.attributes:
                return float(cn.attributes["value_float"])
        return None

    @staticmethod
    def _reduce_mean_axis(dag_model, node):
        """(axis, ok) for a mean-reduction node, or (None, False).

        Accepts both ReduceMean and the unified `Reduce` spelling, and both the
        attribute and the initializer-input forms of `axes`.
        """
        if node.op_type == "Reduce":
            if node.attributes.get("reduce_op") != "mean":
                return None, False
        elif node.op_type != "ReduceMean":
            return None, False
        if int(node.attributes.get("keepdims", 1)) != 1:
            return None, False
        axes = node.attributes.get("axes")
        if axes is None and len(node.inputs) > 1:
            arr = dag_model.initializers.get(node.inputs[1]["name"])
            if arr is not None:
                try:
                    axes = numpy_helper.to_array(arr).tolist()
                except Exception:
                    axes = None
        if axes is None:
            axes = [-1]
        if not isinstance(axes, (list, tuple)) or len(axes) != 1:
            return None, False
        return int(axes[0]), True

    @staticmethod
    def match_decomposed_layernorm(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)

        def only(name):
            return FusionOptimizer.single_consumer(dag_model, consumers, name)

        def shape_of(td):
            s = td.get("shape") if isinstance(td, dict) else None
            return list(s) if isinstance(s, (list, tuple)) and s else None

        matches = []
        for rm in list(dag_model.nodes.values()):
            axis, ok = FusionOptimizer._reduce_mean_axis(dag_model, rm)
            if not ok or len(rm.outputs) != 1:
                continue
            # A mean over the trailing dims of a rank>=1 tensor whose width the
            # export recorded concretely; without that the fold cannot build the
            # ones/zeros weight (or check the affine's shape).
            rm_in_shape = shape_of(rm.inputs[0])
            if not rm_in_shape or not isinstance(rm_in_shape[-1], int) or \
                    rm_in_shape[-1] <= 0:
                continue
            if axis not in (-1, len(rm_in_shape) - 1):
                continue

            # sub = Sub(x, mean) — or Sub(mean, x), which is the same thing
            # negated. Anything else is not a centred activation.
            sub = only(rm.outputs[0]["name"])
            if sub is None or sub.op_type != "Sub" or len(sub.inputs) != 2:
                continue
            mean_name = rm.outputs[0]["name"]
            others = [t for t in sub.inputs if t["name"] != mean_name]
            if len(others) != 1:
                continue
            x_td = others[0]
            reversed_sub = sub.inputs[0]["name"] != x_td["name"]
            # The reduction must centre that same tensor.
            if rm.inputs[0]["name"] != x_td["name"]:
                continue

            # The centred tensor `sub_out` feeds BOTH the square (for the
            # variance) and the normalise step — two readers, so it is not a
            # single-consumer tensor. What the fold needs is instead that every
            # reader of it is part of the match, which the explicit walk below
            # establishes: `sq` must be one of its readers, and `norm` must
            # consume nothing but it and the std.
            sub_out = sub.outputs[0]["name"]
            # Dedup: Mul(sub, sub) reads it twice, and that is one reader.
            sub_cons = list({id(c): c for c, _ in consumers.get(sub_out, [])}
                            .values())
            if not sub_cons:
                continue

            # var = ReduceMean(Mul(sub, sub)) or ReduceMean(Pow(sub, 2)).
            sq = next((c for c in sub_cons if c.op_type in ("Mul", "Pow")), None)
            if sq is None:
                continue
            if sq.op_type == "Mul":
                if len(sq.inputs) != 2 or not all(
                        t["name"] == sub_out for t in sq.inputs):
                    continue
            elif sq.op_type == "Pow":
                if len(sq.inputs) != 2 or sq.inputs[0]["name"] != sub_out:
                    continue
                if FusionOptimizer._const_float(
                        dag_model, producer, sq.inputs[1]["name"]) != 2.0:
                    continue
            else:
                continue

            var = only(sq.outputs[0]["name"])
            if var is None:
                continue
            v_axis, ok = FusionOptimizer._reduce_mean_axis(dag_model, var)
            if not ok or v_axis != axis:
                continue

            # eps: Add(var, c) then Sqrt, or Sqrt(var) directly (eps == 0).
            eps = 0.0
            cur = var.outputs[0]["name"]
            add_eps = only(cur)
            tail = [rm, sub, sq, var]
            if add_eps is not None and add_eps.op_type == "Add" and \
                    len(add_eps.inputs) == 2:
                eps_val = None
                for t in add_eps.inputs:
                    if t["name"] == cur:
                        continue
                    eps_val = FusionOptimizer._const_float(
                        dag_model, producer, t["name"])
                    if eps_val is not None:
                        break
                if eps_val is not None:
                    eps = eps_val
                    cur = add_eps.outputs[0]["name"]
                    tail.append(add_eps)

            sqrt = only(cur)
            if sqrt is None or sqrt.op_type != "Sqrt":
                continue
            tail.append(sqrt)

            # normalise: Div(sub, std), or Mul(sub, Reciprocal(std)). The
            # reciprocal spelling puts one more node between Sqrt and the Mul,
            # so look at what READS std, not at what produces it.
            std_name = sqrt.outputs[0]["name"]
            nxt = only(std_name)
            if nxt is not None and nxt.op_type == "Reciprocal" and \
                    len(nxt.inputs) == 1:
                # Reciprocal is not a runtime op, and 1/sqrt is what the Div
                # expresses anyway — fold it into the same LayerNormalization.
                tail.append(nxt)
                std_name = nxt.outputs[0]["name"]
            norm = only(std_name)
            if norm is None:
                continue
            if norm.op_type == "Div":
                # Order matters: Div(std, sub) is not (x - mean)/std.
                if norm.inputs[0]["name"] != sub_out or \
                        norm.inputs[1]["name"] != std_name:
                    continue
            elif norm.op_type == "Mul":
                if {t["name"] for t in norm.inputs} != {sub_out, std_name}:
                    continue
            else:
                continue
            # Every reader of the centred tensor must be part of this match;
            # a third one would be left reading a tensor the fold deletes.
            if any(c is not sq and c is not norm for c in sub_cons):
                continue
            tail.append(norm)

            # Optional narrowing Cast, then the affine, in either order.
            cur = norm.outputs[0]["name"]
            weight = bias = None
            seen_mul = seen_add = False
            while True:
                nxt = only(cur)
                if nxt is None:
                    break
                if nxt.op_type == "Cast" and len(nxt.inputs) == 1:
                    tail.append(nxt)
                    cur = nxt.outputs[0]["name"]
                    continue
                if nxt.op_type == "Mul" and not seen_mul and len(nxt.inputs) == 2:
                    other = [t for t in nxt.inputs if t["name"] != cur]
                    if len(other) != 1:
                        break
                    weight, seen_mul = other[0], True
                elif nxt.op_type == "Add" and not seen_add and len(nxt.inputs) == 2:
                    other = [t for t in nxt.inputs if t["name"] != cur]
                    if len(other) != 1:
                        break
                    bias, seen_add = other[0], True
                else:
                    break
                tail.append(nxt)
                cur = nxt.outputs[0]["name"]
            # A trailing Cast after the affine (the down-cast).
            nxt = only(cur)
            if nxt is not None and nxt.op_type == "Cast" and len(nxt.inputs) == 1:
                tail.append(nxt)
                cur = nxt.outputs[0]["name"]
            # No affine at all is LayerNorm(x, 1, 0) -- the fold synthesizes
            # both, so this is still one kernel instead of two reductions.

            chans = rm_in_shape[-1]
            # A runtime affine tensor cannot be negated, and the affine, when it
            # is an initializer, must be one value per normalized channel.
            if reversed_sub and weight is not None and \
                    weight["name"] not in dag_model.initializers:
                continue
            bad = False
            x_dtype = x_td.get("dtype")
            for w in (weight, bias):
                if w is None:
                    continue
                ws = shape_of(w)
                if ws is not None and (len(ws) != 1 or ws[0] != chans):
                    bad = True
                    break
                # ops/LayerNorm.hpp requires weight/bias at x's own width --
                # it binds all three through the same dtype switch and throws
                # otherwise. The affine rides through unmodified, so a width
                # difference here would reach execute() as a hard error.
                wd = w.get("dtype")
                if x_dtype is not None and wd is not None and wd != x_dtype:
                    bad = True
                    break
            if bad:
                continue

            matches.append({
                "x_input": x_td,
                "weight": weight,
                "bias": bias,
                "negate_weight": reversed_sub,
                "chans": chans,
                "eps": eps,
                "axis": axis,
                # The last node of the tail writes the result: a trailing Cast
                # when there is one, otherwise the affine Add/Mul.
                "nodes_to_delete": tail,
                "output": tail[-1].outputs[:],
            })
        print(f"Found {len(matches)} decomposed LayerNorm patterns "
              f"for potential fusion")
        return matches

    @staticmethod
    def fold_decomposed_layernorm(dag_model, match) -> bool:
        """Emit LayerNormalization(x, w, b); delete every matched node."""
        chans = match["chans"]
        x_dtype = match["x_input"].get("dtype", TensorProto.FLOAT)
        # ops/LayerNorm.hpp binds x, weight and bias through one dtype switch
        # and throws if they disagree, so a synthesized affine is at x's own
        # width, not fp32.
        np_dtype = _NP_DTYPE.get(x_dtype, np.float32)

        def synth_affine(prefix, fill):
            name = f"{prefix}_{chans}_{x_dtype}"
            if name not in dag_model.initializers:
                dag_model.initializers[name] = numpy_helper.from_array(
                    np.full(chans, fill, dtype=np_dtype), name)
            return {"name": name, "shape": [chans], "dtype": x_dtype}

        weight = match["weight"]
        if weight is None:
            weight = synth_affine("layernorm_ones", 1.0)
        elif match["negate_weight"]:
            src = dag_model.initializers[weight["name"]]
            arr = numpy_helper.to_array(src)
            wname = f"{weight['name']}_neg"
            if wname not in dag_model.initializers:
                dag_model.initializers[wname] = numpy_helper.from_array(
                    -arr, wname)
            weight = dict(weight, name=wname)
        bias = match["bias"]
        if bias is None:
            bias = synth_affine("layernorm_zeros", 0.0)

        out_td = match["output"]
        fused = Node(
            op_type="LayerNormalization",
            name=f"LayerNorm_fused_{match['nodes_to_delete'][-1].name}",
            attributes={"epsilon": match["eps"], "axis": match["axis"]},
            inputs=[match["x_input"], weight, bias],
            outputs=out_td,
        )
        for n in match["nodes_to_delete"]:
            if n is not None and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        # A Constant node backing eps/2 is now unused; leave it to the DCE
        # round (match_prune_and_materialize) so this fold stays purely local.
        return True

    # ---- Router Softmax into TopK ----
    # An MoE router's `p = Softmax(logits); v, i = TopK(p, k)`: Softmax is
    # monotonic, so TopK over the logits picks the same experts, and the
    # TopK kernel (softmax=1, ops/Topk.hpp) turns the k chosen logits into
    # their probabilities from the row max and exp-sum it already holds in
    # shared memory. One dispatch and graph level per layer.
    _SOFTMAX_TOPK_MAX = 256   # one TopK workgroup holds the whole row

    @staticmethod
    def match_softmax_topk(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        matches = []
        for tk in list(dag_model.nodes.values()):
            if tk.op_type != "TopK" or tk.attributes.get("softmax"):
                continue
            sm = producer.get(tk.inputs[0]["name"])
            if sm is None or sm.op_type != "Softmax" or len(sm.outputs) != 1:
                continue
            cons = consumers.get(sm.outputs[0]["name"], [])
            if len(cons) != 1 or cons[0][0].name != tk.name:
                continue
            if int(tk.attributes.get("largest", 1)) != 1:
                continue
            shape = sm.inputs[0].get("shape")
            if not shape:
                continue
            rank = len(shape)
            sm_axis = int(sm.attributes.get("axis", -1))
            tk_axis = int(tk.attributes.get("axis", -1))
            if (sm_axis % rank) != rank - 1 or (tk_axis % rank) != rank - 1:
                continue
            n = shape[-1]
            if not isinstance(n, int) or not 0 < n <= \
                    FusionOptimizer._SOFTMAX_TOPK_MAX:
                continue
            matches.append({"softmax": sm, "topk": tk})
        if matches:
            print(f"[fuse_softmax_topk] {len(matches)} Softmax -> TopK "
                  f"router(s)")
        return matches

    @staticmethod
    def fold_softmax_topk(dag_model, match) -> bool:
        sm, tk = match["softmax"], match["topk"]
        if sm.name not in dag_model.nodes or tk.name not in dag_model.nodes:
            return False
        logits = dict(sm.inputs[0])
        if logits.get("dtype") is not None and tk.outputs[0].get("dtype") \
                is not None and logits["dtype"] != tk.outputs[0]["dtype"]:
            return False    # the kernel writes values in the input's dtype
        fused = Node(
            op_type="TopK",
            name=tk.name,
            attributes={**tk.attributes, "softmax": 1},
            inputs=[logits] + [dict(t) for t in tk.inputs[1:]],
            outputs=tk.outputs,
        )
        del dag_model.nodes[sm.name]
        dag_model.nodes[tk.name] = fused
        return True

    # ---- Residual add into RMSNorm ----
    # A pre-norm decoder writes, twice per layer,
    #     h = residual + sublayer_out ;  n = RMSNorm(h)
    # and h is read again by the next residual add. RMSNorm(residual=1)
    # (ops/RMSNorm.hpp) takes both addends, writes n AND h, so the Add -- its
    # own dispatch and graph level -- disappears. h keeps its tensor name
    # (RMSNorm's second output), so every other reader is untouched.
    @staticmethod
    def match_residual_rmsnorm(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        matches = []
        for rn in list(dag_model.nodes.values()):
            if rn.op_type != "RMSNorm" or len(rn.inputs) != 2 or \
                    len(rn.outputs) != 1 or rn.attributes.get("residual"):
                continue
            add = producer.get(rn.inputs[0]["name"])
            if add is None or add.op_type != "Add" or \
                    len(add.inputs) != 2 or len(add.outputs) != 1:
                continue
            out = add.outputs[0]
            # Two activations of the sum's exact shape and dtype: the kernel
            # adds word for word, with no broadcast and no constant operand.
            ok = True
            for t in add.inputs:
                if t["name"] in dag_model.initializers or \
                        producer.get(t["name"]) is None and \
                        t["name"] not in {i["name"] for i in dag_model.inputs}:
                    ok = False
                    break
                if t.get("shape") is None or out.get("shape") is None or \
                        list(t["shape"]) != list(out["shape"]):
                    ok = False
                    break
                if t.get("dtype") is not None and out.get("dtype") is not None \
                        and t["dtype"] != out["dtype"]:
                    ok = False
                    break
            if not ok:
                continue
            matches.append({"rmsnorm": rn, "add": add})
        if matches:
            print(f"[fuse_residual_rmsnorm] {len(matches)} residual Add -> "
                  f"RMSNorm pair(s)")
        return matches

    @staticmethod
    def fold_residual_rmsnorm(dag_model, match) -> bool:
        rn, add = match["rmsnorm"], match["add"]
        if rn.name not in dag_model.nodes or add.name not in dag_model.nodes:
            return False
        fused = Node(
            op_type="RMSNorm",
            name=rn.name,
            attributes={**rn.attributes, "residual": 1},
            inputs=[dict(add.inputs[0]), dict(rn.inputs[1]),
                    dict(add.inputs[1])],
            outputs=[rn.outputs[0], add.outputs[0]],
        )
        del dag_model.nodes[add.name]
        dag_model.nodes[rn.name] = fused
        return True

    # ---- SkipLayerNormalization fusion ----
    # Folds `Add(x, skip) -> LayerNormalization(A, scale, bias)` into ONE
    # LayerNormalization node with the skip appended as a 4th input:
    #   input_x ──┐
    #             ├→ Add → LayerNormalization(X, scale, bias)   ──►
    #   skip ─────┘
    #   LayerNormalization(X, scale, bias, skip)   [= LN(x + skip)]
    #
    # Why not a SkipLayerNormalization op: the runtime has no such op and adding
    # one would mean a second LayerNorm kernel to keep numerically in sync with
    # the fp16/fp32 pair in ops/LayerNorm.hpp. LayerNormBuffer instead takes an
    # optional 4th input (see its class comment), so the fused node still
    # resolves to LAYERNORM through convert_opstring_to_enum and the no-skip
    # path pays one uniform scalar test per element.
    #
    # Soundness — the invariant that matters is the single-consumer one, and it
    # is what makes this pattern *rare* rather than pervasive:
    #
    #   * Post-norm (BERT-style) `LN(x + Attn(x))`: the Add's output feeds only
    #     the LayerNormalization, so it fuses — and that is exactly ONNX
    #     Runtime's SkipLayerNormalization pattern.
    #   * Pre-norm (GPT/Qwen/ViT-style) `x = x + Attn(LN(x))`: the residual
    #     stream also feeds the NEXT sub-layer's Add, so the Add has two
    #     consumers and folding it would strand the second one on a tensor
    #     nobody writes (converter._cleanup_orphan_inputs only rewrites
    #     pass-through ops, and Add is not one). visual.onnx has 48 Add -> LN
    #     pairs; 47 are multi-consumer and only 1 is fusable.
    #
    # The previous version of this matcher checked none of that, emitted an op
    # the runtime does not have, and dropped the LayerNormalization's scale and
    # bias — on visual.onnx it would have deleted 48 Adds and 48 LayerNorms.
    @staticmethod
    def match_skip_layernorm(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        matches = []
        for ln_node in list(dag_model.nodes.values()):
            if ln_node.op_type != "LayerNormalization":
                continue
            # Exactly X, Scale, Bias. A 2-input LayerNormalization would put the
            # fused skip at index 2, where the runtime reads bias.
            if len(ln_node.inputs) != 3:
                continue
            add_node = producer.get(ln_node.inputs[0]["name"])
            if add_node is None or add_node.op_type != "Add":
                continue
            if len(add_node.inputs) != 2 or len(add_node.outputs) != 1:
                continue
            # The Add's output must have exactly one consumer: this
            # LayerNormalization. Otherwise the residual is still live and
            # deleting the Add strands it.
            cons = consumers.get(add_node.outputs[0]["name"], [])
            if len(cons) != 1 or cons[0][0].name != ln_node.name:
                continue

            matches.append({
                "add_node": add_node,
                "ln_node": ln_node,
                # LayerNormalization's own scale/bias are carried through, not
                # dropped. Order is the runtime's: [X, scale, bias, skip] —
                # LayerNormBuffer reads weight at binding 2 and bias at 3, so
                # the skip has to be appended, not inserted. Which Add operand
                # is the residual does not matter (both are summed), so
                # inputs[0] stays X.
                "inputs": ([add_node.inputs[0]] + ln_node.inputs[1:]
                           + [add_node.inputs[1]]),
                "output": ln_node.outputs[:],
                "epsilon": ln_node.attributes.get("epsilon", 1e-5),
                "axis": ln_node.attributes.get("axis", -1),
            })
        print(f"Found {len(matches)} SkipLayerNorm patterns for potential fusion")
        return matches

    @staticmethod
    def fold_skip_layernorm(dag_model, match) -> bool:
        """Fold Add -> LayerNormalization into a 4-input LayerNormalization."""
        add_node = match["add_node"]
        ln_node = match["ln_node"]

        fused = Node(
            op_type="LayerNormalization",
            name=f"SkipLayerNorm_fused_{ln_node.name}",
            attributes={"epsilon": match["epsilon"], "axis": match["axis"]},
            inputs=match["inputs"],
            outputs=match["output"],
        )
        for n in (add_node, ln_node):
            if n is not None and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        return True

    # ---- LayerNorm runtime-scale fusion (adaLN modulation) ----
    # Folds `LayerNormalization(x, 1, 0) -> Mul(., s)`, where s is a runtime
    # tensor holding one value per normalized channel (shape [1, .., 1, C]),
    # into `LayerNormalization(x, s, 0)`: with gamma = 1 and beta = 0,
    # LN(x) * s == (x - mu) / sigma * s, which is exactly LN with weight s.
    # The runtime LayerNorm binds its weight as an ordinary SSBO of C
    # elements, so a runtime weight needs no kernel change. Qwen-Image's DiT
    # has 64 of these (norm1/norm2 per block, scaled by 1 + scale_msa/mlp).
    @staticmethod
    def match_layernorm_scale(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)

        def const_all(tname, value):
            init = dag_model.initializers.get(tname)
            if init is None:
                return False
            arr = numpy_helper.to_array(init)
            return arr.size > 0 and bool(np.all(arr == value))

        def numel(shape):
            n = 1
            for d in shape:
                if not isinstance(d, int) or d <= 0:
                    return None
                n *= d
            return n

        matches = []
        for ln in list(dag_model.nodes.values()):
            if ln.op_type != "LayerNormalization" or len(ln.inputs) != 3:
                continue
            if len(ln.outputs) != 1:
                continue
            axis = ln.attributes.get("axis", -1)
            x_shape = ln.inputs[0].get("shape") or []
            if not x_shape or axis not in (-1, len(x_shape) - 1):
                continue
            chans = x_shape[-1]
            if not isinstance(chans, int) or chans <= 0:
                continue
            if not (const_all(ln.inputs[1]["name"], 1.0)
                    and const_all(ln.inputs[2]["name"], 0.0)):
                continue
            cons = consumers.get(ln.outputs[0]["name"], [])
            if len(cons) != 1 or cons[0][0].op_type != "Mul":
                continue
            mul = cons[0][0]
            if len(mul.inputs) != 2 or len(mul.outputs) != 1:
                continue
            others = [t for t in mul.inputs if t["name"] != ln.outputs[0]["name"]]
            if len(others) != 1:
                continue
            sc = others[0]
            # A runtime tensor (an initializer scale would be folded by the
            # generic constant passes, and the LN weight dtype must match x).
            if sc["name"] in dag_model.initializers:
                continue
            sc_shape = sc.get("shape") or []
            if not sc_shape or sc_shape[-1] != chans or numel(sc_shape) != chans:
                continue
            if sc.get("dtype") != ln.inputs[0].get("dtype"):
                continue
            # The Mul must not broadcast x up (its output keeps x's shape).
            if (mul.outputs[0].get("shape") or x_shape) != x_shape:
                continue
            matches.append({"ln": ln, "mul": mul, "scale": sc})
        print(f"Found {len(matches)} LayerNorm*scale patterns for potential fusion")
        return matches

    @staticmethod
    def fold_layernorm_scale(dag_model, match) -> bool:
        ln, mul = match["ln"], match["mul"]
        if ln.name not in dag_model.nodes or mul.name not in dag_model.nodes:
            return False
        fused = Node(
            op_type="LayerNormalization",
            name=f"LayerNormScale_fused_{ln.name}",
            attributes=dict(ln.attributes),
            inputs=[ln.inputs[0], match["scale"], ln.inputs[2]],
            outputs=mul.outputs[:],
        )
        del dag_model.nodes[ln.name]
        del dag_model.nodes[mul.name]
        dag_model.nodes[fused.name] = fused
        return True

    # ---- Transpose-into-MatMul (transB) fusion ----
    # Folds Transpose(perm=[..., last two swapped]) -> MatMul(B) into the
    # MatMul with a transB attribute, so the matmul shader reads B transposed
    # inline (B[j*K+k] instead of B[k*N+j]). The Qwen3-VL attention has 28
    # instances (K-cache transpose before Q@K^T), all perm=[0,1,3,2].
    # Only folds a pure last-two-dims swap (the transB shader flag handles
    # exactly that); other perms are left as a real Transpose dispatch.
    @staticmethod
    def match_transpose_into_matmul(dag_model):
        producer = {}
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
        consumers = {}
        for n in dag_model.nodes.values():
            for i in n.inputs:
                consumers.setdefault(i["name"], []).append(n)

        def _is_last_two_swap(perm):
            # perm must be identity except the last two dims swapped:
            # [0,1,2,...,r-1] with [r-2,r-1] -> [r-1,r-2].
            r = len(perm)
            if r < 2:
                return False
            for i in range(r - 2):
                if perm[i] != i:
                    return False
            return perm[r - 2] == r - 1 and perm[r - 1] == r - 2

        matches = []
        for t_node in list(dag_model.nodes.values()):
            if t_node.op_type != "Transpose":
                continue
            perm_attr = t_node.attributes.get("perm")
            if not isinstance(perm_attr, list) or not _is_last_two_swap(perm_attr):
                continue
            # Every consumer must be a MatMul reading it as B (input[1]);
            # folding into A would need a transA flag the shader doesn't have.
            # Several MatMuls may share one transposed weight -- a tied
            # lm_head read by both the tower and a Qwen3.5 MTP head -- and each
            # gets its own transB fold. Left unfolded, the Transpose re-copies
            # the 508 MB table every round (44 ms of a 10 ms decode step).
            out_name = t_node.outputs[0]["name"]
            cs = consumers.get(out_name, [])
            if not cs or any(c.op_type != "MatMul" or
                             c.inputs[1]["name"] != out_name or
                             c.inputs[0]["name"] == out_name for c in cs):
                continue
            # Transpose's input becomes MatMul's B; mark MatMul transB=1.
            new_b = t_node.inputs[0]
            for mm in cs:
                matches.append({
                    "matmul_node": mm,
                    "transpose_node": t_node,
                    "new_b_input": new_b,
                })
        print(f"Found {len(matches)} Transpose->MatMul(transB) patterns for potential fusion")
        return matches

    @staticmethod
    def fold_transpose_into_matmul(dag_model, match) -> bool:
        mm = match["matmul_node"]
        t = match["transpose_node"]
        # Replace MatMul's B input with the Transpose's input, set transB=1.
        # Anything the two nodes carried past their first two inputs rides
        # along: a weight-only quantized MatMul is [A, B, scale]. finalize now
        # puts that scale on the MatMul itself (its terminal consumer), but an
        # artifact converted before that fix carries it on the Transpose -- and
        # a graph the exporter quantized some other way may still. Reading both
        # slots costs nothing and is what keeps those artifacts folding
        # correctly: rebuilding as [A, B] alone stranded 401 scales on nodes
        # that then no longer existed, and the runtime rejected every weight
        # with "MatMul with a int8 weight needs exactly [A, B, scale], got 2
        # inputs". One of the two lists is always empty.
        extra = list(t.inputs[1:]) + list(mm.inputs[2:])
        new_inputs = [mm.inputs[0], match["new_b_input"]] + extra
        fused = Node(
            op_type="MatMul",
            name=mm.name,  # keep MatMul's name (its output tensor stays)
            attributes=dict(mm.attributes),
            inputs=new_inputs,
            outputs=mm.outputs[:],
        )
        fused.attributes["transB"] = 1
        if mm.name not in dag_model.nodes:
            return False
        del dag_model.nodes[mm.name]
        dag_model.nodes[fused.name] = fused
        # Drop the Transpose once nothing reads it any more (a shared weight's
        # other MatMuls are folded by their own matches).
        t_out = t.outputs[0]["name"]
        if t.name in dag_model.nodes and not any(
                i["name"] == t_out for n in dag_model.nodes.values()
                for i in n.inputs):
            del dag_model.nodes[t.name]
        return True

    # ---- SwiGLU down-projection fold (MatMul(Mul(Mul(g,S),u), Wd)) ----
    # Matches the Qwen3-MLP tail
    #     gate = MatMul(x, Wg)         one consumer
    #     up   = MatMul(x, Wu)         one consumer
    #     s    = Sigmoid(gate)         one consumer
    #     m1   = Mul(gate, s)          one consumer
    #     m2   = Mul(m1, up)           one consumer
    #     down = MatMul(m2, Wd)        [N_up, hidden]
    # and folds the whole thing into `down` with inputs [x, Wd, Wg, Wu] and
    # down_act=1. Everything in the chain has to be single-consumer: the fold
    # deletes gate/up/Sigmoid/Mul, and any other reader of gate or up would be
    # reading a tensor that no longer exists.
    #
    # The rates are the runtime's: A and both up weights fp16, Wd non-transposed
    # (Wd's rows are the contraction, which is the plain [K, N] layout), and
    # the gate's two up weights not constants of a different author -- a
    # weight-only int8 model keeps Wg/Wu as f16 after the QDQ fold (priority
    # 86), so this matches on op structure only and leaves precision to the
    # dtype the converter assigns.
    # ---- SwiGLU down-projection fold (MatMul(Mul(Mul(g,S),u), Wd)) ----
    # Matches the Qwen3-MLP tail
    #     gate = MatMul(x, Wg)         one consumer
    #     up   = MatMul(x, Wu)         one consumer
    #     s    = Sigmoid(gate)         one consumer
    #     m1   = Mul(gate, s)          one consumer
    #     m2   = Mul(m1, up)           one consumer
    #     down = MatMul(m2, Wd)        Wd [N_up, hidden]
    # and folds the whole thing into `down` with inputs [x, Wd, Wg, Wu] and
    # down_act=1 (see ops/Matmul.hpp: MatMulBuffer::execute). Everything in the
    # chain has to be single-consumer: the fold deletes gate/up/Sigmoid/Mul, so
    # any other reader would be reading a tensor that no longer exists.
    #
    # The rates are the runtime's: A and both up weights fp16, Wd non-transposed
    # (its ROWS are the contraction, which is exactly the plain [K, N] layout
    # the MatMul kernel already reads, so the fold needs no new B form).
    @staticmethod
    def match_swiglu_down_proj(dag_model):
        producer = {}
        consumers = defaultdict(list)
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
            for i in n.inputs:
                consumers[i["name"]].append(n)
        inits = dag_model.initializers

        def _single(name):
            cs = consumers.get(name, [])
            return cs[0] if len(cs) == 1 else None

        def _other(node, keep):
            # The input of `node` that is not `keep` (None if ambiguous).
            rest = [i for i in node.inputs if i["name"] != keep]
            return rest[0] if len(rest) == 1 else None

        matches = []
        for down in dag_model.nodes.values():
            if down.op_type != "MatMul" or len(down.inputs) != 2:
                continue
            wd = down.inputs[1]["name"]
            if wd not in inits or down.attributes.get("transB", 0):
                continue
            m2 = producer.get(down.inputs[0]["name"])
            if m2 is None or m2.op_type != "Mul" or len(m2.inputs) != 2:
                continue
            # m2 = Mul(m1, up): one operand is the silu product, the other the
            # up projection.
            m1 = None
            up = None
            for a, b in ((m2.inputs[0], m2.inputs[1]), (m2.inputs[1], m2.inputs[0])):
                p = producer.get(b["name"])
                if p is not None and p.op_type == "Mul":
                    m1, up = p, producer.get(a["name"])
            if m1 is None or up is None or up.op_type != "MatMul":
                continue
            if len(m1.inputs) != 2 or len(up.inputs) != 2:
                continue
            # m1 = Mul(gate, Sigmoid(gate)).
            gate = None
            mul_self = None
            for a, b in ((m1.inputs[0], m1.inputs[1]), (m1.inputs[1], m1.inputs[0])):
                p = producer.get(b["name"])
                if p is not None and p.op_type == "Sigmoid":
                    cand = producer.get(a["name"])
                    if cand is not None and cand.op_type == "MatMul":
                        gate, mul_self = cand, p
                        break
            if gate is None or len(gate.inputs) != 2:
                continue
            x, wg = gate.inputs
            if wg["name"] not in inits:
                x, wg = wg, x
            if wg["name"] not in inits:
                continue
            wx, wu = up.inputs
            if wu["name"] not in inits:
                wx, wu = wu, wx
            if wu["name"] not in inits or wx["name"] != x["name"]:
                continue
            # Every tensor in the chain is read exactly once: the fold deletes
            # the four nodes, and the down MatMul is the chain's only exit.
            # gate feeds both m1 and the Sigmoid, which is part of the pattern,
            # so it is allowed one reader on each side and nothing else.
            chain = (up.outputs[0]["name"], mul_self.outputs[0]["name"],
                     m1.outputs[0]["name"], m2.outputs[0]["name"])
            if any(_single(t) is None for t in chain):
                continue
            gname = gate.outputs[0]["name"]
            greaders = consumers.get(gname, [])
            if not (len(greaders) == 2 and mul_self in greaders and m1 in greaders):
                continue
            # Shapes: Wd [N_up, hidden], Wg/Wu [K_out, N_up].
            wdt = inits[wd]
            wgt = inits[wg["name"]]
            wut = inits[wu["name"]]
            if min(len(wdt.dims), len(wgt.dims), len(wut.dims)) != 2:
                continue
            if wgt.dims != wut.dims or wgt.dims[1] != wdt.dims[0]:
                continue
            matches.append({
                "down": down,
                "gate": gate,
                "up": up,
                "sigmoid": mul_self,
                "m1": m1,
                "m2": m2,
                "x": x,
                "wd": wd,
                "wg": wg["name"],
                "wu": wu["name"],
                "wd_dims": wdt.dims,
            })
        if os.environ.get("VKOP_SWIGLU_DEBUG"):
            print(f"SWIGLU-DEBUG matches={len(matches)}")
            for down in dag_model.nodes.values():
                if down.op_type == "MatMul" and len(down.inputs) == 2:
                    wd = down.inputs[1]["name"]
                    print("  cand", down.name, "wd_init", wd in inits,
                          "transB", down.attributes.get("transB", 0),
                          "wd_dims", list(inits[wd].dims) if wd in inits else None)
        return matches

    @staticmethod
    def _fold_weight_entry(name, *sources, init=None):
        """A folded node's input entry for weight `name`, WITH a dtype.

        GraphFp16._decls (fp16_graph.py) only sees a tensor through a dtype'd
        entry, so a bare {"name": ...} kept a fold's weight out of the FP16
        domain: an fp32 export's folded weight shipped as fp32 bytes that the
        fold kernels (fp16-only) then read as halves -- all-NaN output on a
        D=256/F=512 SwiGLU MLP. Real LLM exports store fp16 weights already,
        which is why they never showed it.

        The dtype is the one the graph DECLARED for the source weight (the
        first entry in `sources` that has one), exactly what an unfolded
        MatMul's weight entry carries -- not the payload's current type, which
        a streamed 4-bit weight already holds as its placeholder. With no
        declared dtype, a FLOAT-family payload (`init`) stands in for one."""
        for entry in sources:
            if entry is not None and "dtype" in entry:
                return {"name": name, "dtype": entry["dtype"]}
        if init is not None and int(init.data_type) in (
                TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16):
            return {"name": name, "dtype": int(init.data_type)}
        return {"name": name}

    @staticmethod
    def _input_entry(node, name):
        return next((i for i in node.inputs if i.get("name") == name), None)

    @staticmethod
    def fold_swiglu_down_proj(dag_model, match) -> bool:
        down = match["down"]
        entry = FusionOptimizer._input_entry
        weight = FusionOptimizer._fold_weight_entry
        fused = Node(
            op_type="MatMul",
            name=down.name,
            attributes=dict(down.attributes),
            inputs=[
                match["x"],
                weight(match["wd"], entry(down, match["wd"]),
                       init=dag_model.initializers.get(match["wd"])),
                weight(match["wg"], entry(match["gate"], match["wg"]),
                       init=dag_model.initializers.get(match["wg"])),
                weight(match["wu"], entry(match["up"], match["wu"]),
                       init=dag_model.initializers.get(match["wu"])),
            ],
            outputs=down.outputs[:],
        )
        fused.attributes["down_act"] = [1]
        # The fold's stage 1 walks one lane per up column, so in the source's
        # [K_out, N_up] layout every load is a 2-byte access a whole row apart.
        # Reorder Wg/Wu to [K_out][ceil(N_up/8)][8] so a lane reads its eight
        # columns as one 16-byte word -- the same density the plain GEMV gets,
        # for free, and the same numel. A deferred (streamed) weight is
        # reordered on the way into the trailer instead of in RAM here.
        n_up = int(match["wd_dims"][0])
        pad = (n_up + 7) // 8 * 8
        for key in ("wg", "wu"):
            src = match[key]
            entry = getattr(dag_model, "deferred_weights", {}).get(src)
            if entry is not None:
                entry["lane_major"] = (int(entry["dims"][0]), n_up, pad)
            elif src in dag_model.initializers:
                arr = numpy_helper.to_array(dag_model.initializers[src])
                k_dim = int(arr.shape[0])
                flat = np.zeros((k_dim, pad), dtype=arr.dtype)
                flat[:, :n_up] = arr
                grouped = flat.reshape(k_dim, pad // 8, 8)
                dag_model.initializers[src] = numpy_helper.from_array(
                    np.ascontiguousarray(grouped), src)
        del dag_model.nodes[down.name]
        for k in ("gate", "up", "sigmoid", "m1", "m2"):
            n = match.get(k)
            if n is not None and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        return True

    # ---- Expand feeding only broadcasting binary ops ----
    _BROADCAST_BINARY = ("Add", "Sub", "Mul", "Div", "Max", "Min", "Pow")

    @staticmethod
    def match_broadcast_expand(dag_model):
        consumers = defaultdict(list)
        for n in dag_model.nodes.values():
            for i in n.inputs:
                consumers[i["name"]].append(n)
        graph_outputs = {o["name"] for o in getattr(dag_model, "outputs", [])
                         if isinstance(o, dict)}

        def static(shape):
            return (shape is not None and len(shape) > 0
                    and all(isinstance(d, int) and d > 0 for d in shape))

        matches = []
        for ex in dag_model.nodes.values():
            if ex.op_type != "Expand" or len(ex.outputs) != 1:
                continue
            src, out = ex.inputs[0], ex.outputs[0]
            if out["name"] in graph_outputs:
                continue
            s_in, s_out = src.get("shape"), out.get("shape")
            if not (static(s_in) and static(s_out)):
                continue
            readers = consumers.get(out["name"], [])
            if not readers:
                continue
            ok = True
            for r in readers:
                if (r.op_type not in FusionOptimizer._BROADCAST_BINARY
                        or len(r.inputs) != 2 or len(r.outputs) != 1):
                    ok = False
                    break
                if r.inputs[0]["name"] == r.inputs[1]["name"]:
                    ok = False
                    break
                other = r.inputs[1] if r.inputs[0]["name"] == out["name"] \
                    else r.inputs[0]
                s_other, s_r = other.get("shape"), r.outputs[0].get("shape")
                if not (static(s_other) and static(s_r)):
                    ok = False
                    break
                # Dropping the Expand must not change what the reader
                # produces: the broadcast of its two operands without the
                # Expand still has to be the reader's output shape.
                try:
                    b = list(np.broadcast_shapes(tuple(s_other), tuple(s_in)))
                except ValueError:
                    ok = False
                    break
                if b != list(s_r):
                    ok = False
                    break
            if ok:
                matches.append({"expand": ex, "readers": readers})
        return matches

    @staticmethod
    def fold_broadcast_expand(dag_model, match) -> bool:
        ex = match["expand"]
        if ex.name not in dag_model.nodes:
            return False
        src, out_name = ex.inputs[0], ex.outputs[0]["name"]
        for r in match["readers"]:
            r.inputs = [dict(src) if i["name"] == out_name else i
                        for i in r.inputs]
        del dag_model.nodes[ex.name]
        return True

    # ---- Transpose that only moves size-1 axes -> Reshape ----
    @staticmethod
    def match_unit_axis_transpose(dag_model):
        matches = []
        for t in dag_model.nodes.values():
            if t.op_type != "Transpose" or len(t.inputs) != 1:
                continue
            shape = t.inputs[0].get("shape")
            out_shape = t.outputs[0].get("shape")
            perm = t.attributes.get("perm")
            if not shape or not out_shape or perm is None:
                continue
            if not all(isinstance(d, int) and d > 0 for d in shape):
                continue
            perm = [int(p) for p in perm]
            if sorted(perm) != list(range(len(shape))) or perm == sorted(perm):
                continue
            moved = [p for p in perm if shape[p] != 1]
            if moved != sorted(moved):
                continue
            if [shape[p] for p in perm] != list(out_shape):
                continue
            matches.append({"node": t})
        return matches

    @staticmethod
    def fold_unit_axis_transpose(dag_model, match) -> bool:
        t = match["node"]
        if t.name not in dag_model.nodes:
            return False
        out = t.outputs[0]
        shape_name = f"{t.name}_unit_reshape_shape"
        dag_model.initializers[shape_name] = numpy_helper.from_array(
            np.array(out["shape"], dtype=np.int64), shape_name)
        dag_model.nodes[t.name] = Node(
            op_type="Reshape",
            name=t.name,
            attributes={},
            inputs=[t.inputs[0], {"name": shape_name,
                                  "shape": [len(out["shape"])],
                                  "dtype": TensorProto.INT64}],
            outputs=t.outputs[:],
        )
        return True

    # ---- SwiGLU gate/up fold (silu(x . Wg) * (x . Wu)) ----
    # Matches
    #     gate = MatMul(x, Wg)     read by the Sigmoid and m1 only
    #     up   = MatMul(x, Wu)     one consumer
    #     s    = Sigmoid(gate)     one consumer
    #     m1   = Mul(gate, s)      one consumer
    #     m2   = Mul(m1, up)
    # and replaces all five with MatMul(x, Wgu) swiglu=1 producing m2. Wgu is
    # [K, 2*N] with Wg and Wu interleaved four columns at a time
    # (g0..g3 u0..u3 g4..), so a kernel lane that owns eight consecutive
    # columns holds a gate quartet and its up quartet and can apply the
    # activation in its own epilogue (ops/Matmul.hpp, swiglu). fp16 weights,
    # plus one quantized form: a pair streamed under -q int4/nf4, which the
    # in-memory path would fold as fp16 and then encode as one 4-bit [K, 2N]
    # weight (the nibble epilogue carries the swiglu arm). The streamed pair
    # already carries its finalize-appended scales, [x, W, W_scale]; it folds
    # to [x, Wgu, Wgu_scale] with the two tables interleaved like the columns.
    # Any other quantized pair keeps the unfused graph.
    @staticmethod
    def _streamed_4bit_pair(dag_model, gate, up, trans_b=False):
        """(eg, eu) when gate/up are a foldable streamed 4-bit pair, else None.

        Both B operands deferred under the same grouped 4-bit format and group,
        both [K, N] sources (no Transpose behind them -- the fold needs the
        stored rows to BE the K axis), and each MatMul's third input is that
        weight's own scale table: exactly the [x, W, W_scale] quant_payload
        .finalize builds and nothing else -- or, for nvfp4, the four-input
        [x, W, W_scale, W_scale_global] it builds for that format."""
        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        eg = deferred.get(gate.inputs[1]["name"]) if len(gate.inputs) > 1 \
            else None
        eu = deferred.get(up.inputs[1]["name"]) if len(up.inputs) > 1 \
            else None
        if eg is None or eu is None:
            return None
        want = 4 if eg.get("quant") == "nvfp4" else 3
        if len(gate.inputs) != want or len(up.inputs) != want:
            return None
        # trans_b: both sources the checkpoint's [N, K] rows (an
        # --hf-checkpoint graph). The fold interleaves ROWS, and the [K, N]
        # flip (KnWeightLayout) later turns that into the column interleave
        # the kernels read; int8 joins the 4-bit formats there. nvfp4 re-derives
        # its two scale levels from the [K, N] interleave, so it stays [K, N]
        # only.
        # kq (K-major affine low-bit) is streamed only from [N, K] rows, so it
        # joins the transB form: its [N, K/group, 2] tables interleave by row
        # exactly like the payload.
        allowed = ("int4", "nf4", "int8", "kq2", "kq3", "kq4") if trans_b \
            else ("int4", "nf4", "nvfp4")
        for e, node in ((eg, gate), (eu, up)):
            if (e.get("quant") not in allowed
                    or bool(e.get("transposed")) != bool(trans_b)
                    or e.get("transpose_payload") or e.get("interleave")
                    or e.get("lane_major") or not e.get("scale")
                    or node.inputs[2]["name"] != e["scale"]
                    or e["scale"] not in dag_model.initializers):
                return None
            if e["quant"] == "nvfp4" and (
                    not e.get("scale_global")
                    or node.inputs[3]["name"] != e["scale_global"]
                    or e["scale_global"] not in dag_model.initializers):
                return None
        grouped = eg["quant"] != "int8"
        if (eg["quant"] != eu["quant"]
                or int(eg.get("group") or 0) != int(eu.get("group") or 0)
                or (grouped and int(eg.get("group") or 0) <= 0)
                or eg.get("src_dtype") != eu.get("src_dtype")):
            return None
        return eg, eu

    @staticmethod
    def match_swiglu_gate_up(dag_model):
        producer = {}
        consumers = defaultdict(list)
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
            for i in n.inputs:
                consumers[i["name"]].append(n)
        inits = dag_model.initializers
        deferred = getattr(dag_model, "deferred_weights", {}) or {}

        def _single(name):
            cs = consumers.get(name, [])
            return cs[0] if len(cs) == 1 else None

        def _plain_fp16(name):
            t = inits.get(name)
            if t is None or len(t.dims) != 2:
                return False
            e = deferred.get(name)
            if e is not None:
                return (e.get("quant") is None and e.get("lane_major") is None
                        and e.get("transpose_payload") is None
                        and e.get("interleave") is None
                        and e.get("data_type") == TensorProto.FLOAT16
                        and t.data_type == TensorProto.FLOAT16)
            return t.data_type in (TensorProto.FLOAT16, TensorProto.FLOAT)

        matches = []
        for m2 in dag_model.nodes.values():
            if m2.op_type != "Mul" or len(m2.inputs) != 2:
                continue
            m1 = up = None
            for a, b in ((m2.inputs[0], m2.inputs[1]),
                         (m2.inputs[1], m2.inputs[0])):
                p = producer.get(b["name"])
                q = producer.get(a["name"])
                if (p is not None and p.op_type == "Mul" and q is not None
                        and q.op_type == "MatMul"):
                    m1, up = p, q
                    break
            if (m1 is None or len(m1.inputs) != 2
                    or len(up.inputs) not in (2, 3, 4)):
                continue
            gate = sig = None
            for a, b in ((m1.inputs[0], m1.inputs[1]),
                         (m1.inputs[1], m1.inputs[0])):
                p = producer.get(b["name"])
                if p is not None and p.op_type == "Sigmoid":
                    cand = producer.get(a["name"])
                    if (cand is not None and cand.op_type == "MatMul"
                            and p.inputs[0]["name"] == a["name"]):
                        gate, sig = cand, p
                        break
            if gate is None or gate is up or len(gate.inputs) not in (2, 3, 4):
                continue
            # transB: both weights the checkpoint's [N, K] rows (an
            # --hf-checkpoint graph references them in place). The fold's B
            # is then [2N, K] with ROWS interleaved four at a time; a streamed
            # int8/int4 pair keeps that order (InterleavedReader rows mode)
            # until KnWeightLayout flips it to the [K, 2N] column interleave.
            tb_g = int(gate.attributes.get("transB", 0) or 0)
            tb_u = int(up.attributes.get("transB", 0) or 0)
            if tb_g != tb_u:
                continue
            quant_pair = None
            if len(gate.inputs) >= 3 or len(up.inputs) >= 3:
                quant_pair = FusionOptimizer._streamed_4bit_pair(
                    dag_model, gate, up, trans_b=bool(tb_g))
                if quant_pair is None:
                    continue
            if any(k != "transB" for k in list(gate.attributes) + list(up.attributes)):
                continue
            x, wg = gate.inputs[:2]
            xu, wu = up.inputs[:2]
            if x["name"] != xu["name"] or wg["name"] == wu["name"]:
                continue
            if quant_pair is None and not (_plain_fp16(wg["name"])
                                           and _plain_fp16(wu["name"])):
                continue
            if (wg["name"] in deferred) != (wu["name"] in deferred):
                continue
            tg, tu = inits[wg["name"]], inits[wu["name"]]
            if list(tg.dims) != list(tu.dims) or tg.data_type != tu.data_type:
                continue
            if tb_g:
                n_dim, k_dim = int(tg.dims[0]), int(tg.dims[1])
            else:
                k_dim, n_dim = int(tg.dims[0]), int(tg.dims[1])
            if n_dim % 4 != 0:
                continue
            if tb_g and wg["name"] in deferred:
                eg_, eu_ = deferred[wg["name"]], deferred[wu["name"]]
                # The row writer reads both sources band by band from their
                # files: same 16-bit source type, one row = K elements each.
                if (eg_.get("stack") is not None or eu_.get("stack") is not None
                        or eg_.get("src_dtype", eg_.get("data_type"))
                        != eu_.get("src_dtype", eu_.get("data_type"))
                        or bool(eg_.get("out_bf16")) != bool(eu_.get("out_bf16"))
                        or int(eg_["length"]) != k_dim * n_dim * 2
                        or int(eu_["length"]) != k_dim * n_dim * 2):
                    continue
            if quant_pair is not None:
                # Each scale table is [K/group, N] for its own weight; the
                # interleave needs the two to line up row for row.
                sg = inits[quant_pair[0]["scale"]]
                su = inits[quant_pair[1]["scale"]]
                if quant_pair[0]["quant"] in ("kq2", "kq3", "kq4"):
                    # kq: fp16 [N, K/group, 2] (scale, min), one row per
                    # output column.
                    if list(sg.dims) != list(su.dims) or len(sg.dims) != 3 \
                            or int(sg.dims[0]) != n_dim \
                            or int(sg.dims[2]) != 2:
                        continue
                # int8: one scale per output column, [N].
                elif list(sg.dims) != list(su.dims) \
                        or int(sg.dims[-1]) != n_dim \
                        or len(sg.dims) != (1 if quant_pair[0]["quant"] ==
                                            "int8" else 2):
                    continue
                # Each scale must be read by its MatMul alone: the fold
                # replaces both tables with the interleaved one.
                if (len(consumers.get(quant_pair[0]["scale"], [])) != 1
                        or len(consumers.get(quant_pair[1]["scale"], [])) != 1):
                    continue
                if any(len(consumers.get(e["scale_global"], [])) != 1
                       for e in quant_pair if e.get("quant") == "nvfp4"):
                    continue
            if any(_single(t) is None for t in (up.outputs[0]["name"],
                                               sig.outputs[0]["name"],
                                               m1.outputs[0]["name"])):
                continue
            greaders = consumers.get(gate.outputs[0]["name"], [])
            if not (len(greaders) == 2 and sig in greaders and m1 in greaders):
                continue
            # Both weights must be read by this pair alone: the fold replaces
            # them with the interleaved one.
            if (len(consumers.get(wg["name"], [])) != 1
                    or len(consumers.get(wu["name"], [])) != 1):
                continue
            matches.append({"gate": gate, "up": up, "sigmoid": sig, "m1": m1,
                            "m2": m2, "x": x, "wg": wg["name"],
                            "wu": wu["name"], "k": k_dim, "n": n_dim,
                            "quant": quant_pair is not None,
                            "trans_b": bool(tb_g)})
        return matches

    _HADAMARD256 = None

    @staticmethod
    def _hadamard256():
        if FusionOptimizer._HADAMARD256 is None:
            h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1],
                           [-1, 1, 1, 1]], np.float32)
            h = h4
            while h.shape[0] < 256:
                h = np.kron(h, h4)
            FusionOptimizer._HADAMARD256 = h / np.float32(16.0)
        return FusionOptimizer._HADAMARD256

    @staticmethod
    def match_hadamard_matmul(dag_model):
        matches = []
        for mm in dag_model.nodes.values():
            if mm.op_type != "MatMul" or len(mm.inputs) != 2:
                continue
            if "hadamard" in mm.attributes or any(
                    k != "transB" for k in mm.attributes) or \
                    mm.attributes.get("transB", 0):
                continue
            ad = list(mm.inputs[0].get("shape") or [])
            if not ad or ad[-1] != 256:
                continue
            t = dag_model.initializers.get(mm.inputs[1]["name"])
            if t is None or list(t.dims) != [256, 256]:
                continue
            try:
                if t.data_type == TensorProto.BFLOAT16:
                    from .bf16_weights import bf16_bits_to_fp32
                    raw = np.frombuffer(t.raw_data, "<u2") if t.raw_data else \
                        np.array(t.int32_data, np.uint32).astype("<u2")
                    w = bf16_bits_to_fp32(raw).reshape(256, 256)
                else:
                    w = numpy_helper.to_array(t).astype(np.float32)
            except Exception:
                continue
            if w.shape != (256, 256) or not np.array_equal(
                    w, FusionOptimizer._hadamard256()):
                continue
            matches.append({"mm": mm})
        return matches

    @staticmethod
    def fold_hadamard_matmul(dag_model, match) -> bool:
        match["mm"].attributes["hadamard"] = [256]
        return True

    @staticmethod
    def match_swiglu_interleaved(dag_model):
        producer = {}
        consumers = defaultdict(list)
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
            for i in n.inputs:
                consumers[i["name"]].append(n)

        def only(name):
            cs = consumers.get(name, [])
            return cs[0] if len(cs) == 1 else None

        def dims(entry):
            return list(entry.get("shape") or [])

        matches = []
        for mm in dag_model.nodes.values():
            if mm.op_type != "MatMul" or len(mm.inputs) not in (2, 3):
                continue
            # transB is allowed: a streamed [N, K] weight is relaid as [K, N]
            # by a later pass, which keeps the node's other attributes.
            if any(k != "transB" for k in mm.attributes):
                continue
            # The weight may still sit behind its Transpose here (folded at a
            # lower priority); N comes from the product's shape, and
            # _validate_folded_weights checks the final B.
            od = list(mm.outputs[0].get("shape") or [])
            if len(od) != 2 or not isinstance(od[-1], int) or od[-1] <= 0:
                continue
            n2 = int(od[-1])
            if n2 % 16 != 0:
                continue
            r1 = only(mm.outputs[0]["name"])
            # A biased linear (Gemm lowered to MatMul + Add): the bias rides
            # into the fused MatMul as col_bias=1, [A, B, bias(, scale)].
            # Only a weight streamed as int8/int4 takes it -- those are the
            # formats ops/Matmul.hpp accepts a column bias for.
            bias_add, bias_arr = None, None
            if r1 is not None and r1.op_type == "Add" and len(r1.inputs) == 2:
                other = [i for i in r1.inputs
                         if i["name"] != mm.outputs[0]["name"]]
                bias_arr = (FusionOptimizer._swiglu_bias_array(
                    dag_model, other[0]["name"]) if len(other) == 1 else None)
                wname = mm.inputs[1]["name"]
                wp = producer.get(wname)
                if wp is not None and wp.op_type == "Transpose":
                    wname = wp.inputs[0]["name"]
                entry = getattr(dag_model, "deferred_weights", {}).get(wname)
                if (bias_arr is None or bias_arr.shape != (n2,)
                        or len(mm.inputs) not in (2, 3) or entry is None
                        or entry.get("quant") not in ("int8", "int4")):
                    continue
                bias_add = r1
                r1 = only(r1.outputs[0]["name"])
            if r1 is None or r1.op_type != "Reshape":
                continue
            d1 = dims(r1.outputs[0])
            if len(d1) != 4 or d1[2:] != [2, 4] or d1[1] * 8 != n2:
                continue
            gs = consumers.get(r1.outputs[0]["name"], [])
            if len(gs) != 2 or any(g.op_type != "Gather" for g in gs):
                continue
            sel = {}
            for g in gs:
                ax = int(g.attributes.get("axis", 0))
                if ax not in (2, -2):
                    break
                v = FusionOptimizer._const_scalar_ints(
                    dag_model, producer, g, [1])
                arr = FusionOptimizer._guard_const_array(
                    g.inputs[1]["name"], dag_model, producer)
                if v is None or arr is None or arr.ndim != 0:
                    break
                sel[v[0]] = g
            if set(sel) != {0, 1}:
                continue
            gate, up = sel[0], sel[1]
            greaders = consumers.get(gate.outputs[0]["name"], [])
            sig = next((c for c in greaders if c.op_type == "Sigmoid"), None)
            m1 = next((c for c in greaders if c.op_type == "Mul"), None)
            if sig is None or m1 is None or len(greaders) != 2:
                continue
            gname, sname = gate.outputs[0]["name"], sig.outputs[0]["name"]
            if sorted(i["name"] for i in m1.inputs) != sorted([gname, sname]):
                continue
            if only(sname) is not m1:
                continue
            m2 = only(m1.outputs[0]["name"])
            if m2 is None or m2.op_type != "Mul" or len(m2.inputs) != 2:
                continue
            if sorted(i["name"] for i in m2.inputs) != sorted(
                    [m1.outputs[0]["name"], up.outputs[0]["name"]]):
                continue
            if only(up.outputs[0]["name"]) is not m2:
                continue
            r2 = only(m2.outputs[0]["name"])
            if r2 is None or r2.op_type != "Reshape":
                continue
            d2 = dims(r2.outputs[0])
            if len(d2) != 2 or d2[1] * 2 != n2:
                continue
            matches.append({"mm": mm, "r1": r1, "gate": gate, "up": up,
                            "sig": sig, "m1": m1, "m2": m2, "r2": r2,
                            "bias_add": bias_add, "bias_arr": bias_arr})
        return matches

    @staticmethod
    def match_col_bias(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        matches = []
        for mm in dag_model.nodes.values():
            if mm.op_type != "MatMul" or len(mm.inputs) not in (2, 3):
                continue
            if any(k != "transB" for k in mm.attributes):
                continue
            od = list(mm.outputs[0].get("shape") or [])
            if not od or not isinstance(od[-1], int) or od[-1] <= 0:
                continue
            n = int(od[-1])
            cs = consumers.get(mm.outputs[0]["name"], [])
            if len(cs) != 1 or cs[0][0].op_type != "Add":
                continue
            add = cs[0][0]
            if len(add.inputs) != 2:
                continue
            other = [i for i in add.inputs if i["name"] != mm.outputs[0]["name"]]
            if len(other) != 1:
                continue
            arr = FusionOptimizer._swiglu_bias_array(dag_model, other[0]["name"])
            if arr is None or arr.shape != (n,):
                continue
            wname = mm.inputs[1]["name"]
            wp = producer.get(wname)
            if wp is not None and wp.op_type == "Transpose":
                wname = wp.inputs[0]["name"]
            e = deferred.get(wname)
            if e is None or e.get("quant") not in ("int8", "int4"):
                continue
            matches.append({"mm": mm, "add": add, "bias_arr": arr})
        if matches:
            print(f"[fuse_col_bias] {len(matches)} MatMul + column bias")
        return matches

    @staticmethod
    def fold_col_bias(dag_model, match) -> bool:
        mm, add = match["mm"], match["add"]
        if mm.name not in dag_model.nodes or add.name not in dag_model.nodes:
            return False
        bname = mm.name + "_col_bias"
        dag_model.initializers[bname] = numpy_helper.from_array(
            np.ascontiguousarray(match["bias_arr"], dtype=np.float32), bname)
        n = int(match["bias_arr"].shape[0])
        fused = Node(
            op_type="MatMul", name=mm.name + "_cb",
            attributes=dict(mm.attributes, col_bias=[1]),
            inputs=mm.inputs[:2] + [{"name": bname, "shape": [n],
                                     "dtype": TensorProto.FLOAT}]
            + mm.inputs[2:],
            outputs=add.outputs[:])
        del dag_model.nodes[mm.name]
        del dag_model.nodes[add.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def match_col_scale(dag_model):
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        matches = []
        for mm in dag_model.nodes.values():
            if mm.op_type != "MatMul":
                continue
            if any(k not in ("transB", "col_bias") for k in mm.attributes):
                continue
            cb = mm.attributes.get("col_bias")
            cb = int((cb[0] if isinstance(cb, list) and cb else cb) or 0)
            sidx = 3 if cb else 2
            if len(mm.inputs) != sidx + 1:
                continue
            od = list(mm.outputs[0].get("shape") or [])
            if not od or not isinstance(od[-1], int) or od[-1] <= 0:
                continue
            n = int(od[-1])
            cs = consumers.get(mm.outputs[0]["name"], [])
            if len(cs) != 1 or cs[0][0].op_type != "Mul" or \
                    len(cs[0][0].inputs) != 2:
                continue
            mul = cs[0][0]
            other = [i for i in mul.inputs if i["name"] != mm.outputs[0]["name"]]
            if len(other) != 1:
                continue
            arr = FusionOptimizer._swiglu_bias_array(dag_model, other[0]["name"])
            if arr is None or arr.shape != (n,):
                continue
            wname = mm.inputs[1]["name"]
            wp = producer.get(wname)
            if wp is not None and wp.op_type == "Transpose":
                wname = wp.inputs[0]["name"]
            e = deferred.get(wname)
            if (e is None or e.get("quant") not in ("int8", "int4")
                    or e.get("scale") != mm.inputs[sidx]["name"]
                    or e.get("scale") not in dag_model.initializers):
                continue
            matches.append({"mm": mm, "mul": mul, "s": arr, "entry": e,
                            "sidx": sidx, "cb": cb})
        if matches:
            print(f"[fuse_col_scale] {len(matches)} MatMul * column scale")
        return matches

    @staticmethod
    def fold_col_scale(dag_model, match) -> bool:
        mm, mul, s_, e = match["mm"], match["mul"], match["s"], match["entry"]
        if mm.name not in dag_model.nodes or mul.name not in dag_model.nodes:
            return False
        sname = e["scale"]
        orig = np.asarray(numpy_helper.to_array(dag_model.initializers[sname]),
                          dtype=np.float32)
        # The payload writer quantizes with the ORIGINAL table (codes stay
        # what they were); the graph's table becomes scale * s.
        if e.get("scale_values") is None:
            e["scale_values"] = orig.copy()
        new_s = numpy_helper.from_array(
            np.ascontiguousarray(orig * s_[None, :] if orig.ndim == 2
                                 else orig * s_, dtype=np.float32), sname + "_cs")
        dag_model.initializers[sname + "_cs"] = new_s
        inputs = mm.inputs[:]
        inputs[match["sidx"]] = dict(inputs[match["sidx"]], name=sname + "_cs")
        if match["cb"]:
            bname = inputs[2]["name"]
            b = np.asarray(numpy_helper.to_array(dag_model.initializers[bname]),
                           dtype=np.float32)
            dag_model.initializers[bname] = numpy_helper.from_array(
                np.ascontiguousarray(b * s_, dtype=np.float32), bname)
        fused = Node(op_type="MatMul", name=mm.name + "_cs",
                     attributes=dict(mm.attributes), inputs=inputs,
                     outputs=mul.outputs[:])
        del dag_model.nodes[mm.name]
        del dag_model.nodes[mul.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def _swiglu_bias_array(dag_model, name):
        """A 1-D float initializer as fp32 (bf16/fp16/fp32), else None."""
        t = dag_model.initializers.get(name)
        if t is None or len(t.dims) != 1:
            return None
        if t.data_type == TensorProto.BFLOAT16:
            if t.raw_data:
                bits = np.frombuffer(t.raw_data, dtype=np.uint16)
            else:
                bits = np.asarray(t.int32_data, dtype=np.uint16)
            return bf16_bits_to_fp32(bits).astype(np.float32)
        if t.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16):
            return numpy_helper.to_array(t).astype(np.float32)
        return None

    @staticmethod
    def fold_swiglu_interleaved(dag_model, match) -> bool:
        mm = match["mm"]
        attrs = dict(mm.attributes, swiglu=[1])
        inputs = mm.inputs[:]
        if match.get("bias_add") is not None:
            # fp32 bias: the Metal epilogue and the pack pass read floats.
            bname = mm.name + "_col_bias"
            dag_model.initializers[bname] = numpy_helper.from_array(
                np.ascontiguousarray(match["bias_arr"], dtype=np.float32),
                bname)
            n2 = int(match["bias_arr"].shape[0])
            inputs = inputs[:2] + [{"name": bname, "shape": [n2],
                                    "dtype": TensorProto.FLOAT}] + inputs[2:]
            attrs["col_bias"] = [1]
        fused = Node(
            op_type="MatMul",
            name=mm.name + "_swiglu",
            attributes=attrs,
            inputs=inputs,
            outputs=match["r2"].outputs[:],
        )
        for key in ("mm", "bias_add", "r1", "gate", "up", "sig", "m1", "m2",
                    "r2"):
            n = match.get(key)
            if n is not None and n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def fold_swiglu_gate_up(dag_model, match) -> bool:
        wg, wu = match["wg"], match["wu"]
        k_dim, n_dim = match["k"], match["n"]
        name = wg + "__swiglu_gu"
        inits = dag_model.initializers
        deferred = getattr(dag_model, "deferred_weights", None)
        tg = inits[wg]
        if deferred is not None and wg in deferred:
            eg, eu = deferred[wg], deferred[wu]
            t = TensorProto()
            t.CopyFrom(tg)
            t.name = name
            del t.dims[:]
            t.dims.extend([2 * n_dim, k_dim] if match.get("trans_b")
                          else [k_dim, 2 * n_dim])
            for kv in t.external_data:
                if kv.key == "length":
                    kv.value = str(2 * int(eg["length"]))
            entry = dict(eg)
            entry["name"] = name
            entry["length"] = 2 * int(eg["length"])
            entry["dims"] = ((2 * n_dim, k_dim) if match.get("trans_b")
                             else (k_dim, 2 * n_dim))
            entry["consumers"] = 1
            entry["interleave"] = {"g": dict(eg), "u": dict(eu),
                                   "k": k_dim, "n": n_dim}
            if match.get("trans_b"):
                entry["interleave"]["rows"] = True
            if match.get("quant") and eg.get("quant") == "nvfp4":
                # One [K, 2N] nvfp4 payload, like the in-memory pass encodes
                # the fp16 fold -- but its scales cannot be interleaved from
                # the two weights' own: the in-memory encode takes ONE global
                # factor over gate and up together, and every e4m3 block byte
                # is relative to it. So the two levels are re-derived from the
                # interleaved matrix itself: one more band-at-a-time sweep of
                # the two sources (InterleavedReader), the same grouped absmax
                # and the same Quantizer._nvfp4_scales -- byte for byte what
                # the in-memory pass computes.
                from . import quant_payload, weight_stream as _ws
                scale_name = name + "_scale"
                global_name = name + "_scale_global"
                reader = quant_payload.reader_for(
                    entry, name,
                    path_for=lambda e: _ws.source_read_path(
                        e, None, e.get("base_dir") or ""))
                codes_t, global_scale, _deq, dead = quant_payload.nvfp4_tables(
                    reader, False, name)
                del _deq
                groups = codes_t.shape[0]
                for old in (eg["scale"], eu["scale"],
                            eg["scale_global"], eu["scale_global"]):
                    del inits[old]
                inits[scale_name] = helper.make_tensor(
                    scale_name, TensorProto.FLOAT8E4M3FN,
                    [groups, 2 * n_dim], codes_t.reshape(-1).tobytes(),
                    raw=True)
                inits[global_name] = numpy_helper.from_array(
                    np.array([global_scale], dtype=np.float32), global_name)
                entry["scale"] = scale_name
                entry["scale_global"] = global_name
                entry["nvfp4_dead"] = int(dead)
                entry.pop("scale_values", None)
                quant_scale = {"name": scale_name,
                               "shape": [groups, 2 * n_dim]}
                quant_global = {"name": global_name, "shape": [1]}
            elif match.get("quant") and eg.get("quant") in (
                    "kq2", "kq3", "kq4"):
                # kq: the writer re-encodes the interleaved [2N, K] rows
                # (InterleavedReader rows mode) against a table whose rows
                # interleave the same way, four at a time -- every row keeps
                # its own fp16 (scale, min), so the codes are the unfused
                # weights' codes, moved.
                scale_name = name + "_scale"
                sg = numpy_helper.to_array(inits[eg["scale"]])
                su = numpy_helper.to_array(inits[eu["scale"]])
                ng = sg.shape[1]
                sgu = np.concatenate(
                    [sg.reshape(n_dim // 4, 4, ng, 2),
                     su.reshape(n_dim // 4, 4, ng, 2)],
                    axis=1).reshape(2 * n_dim, ng, 2)
                del inits[eg["scale"]]
                del inits[eu["scale"]]
                inits[scale_name] = numpy_helper.from_array(
                    np.ascontiguousarray(sgu, dtype=np.float16), scale_name)
                entry["scale"] = scale_name
                entry.pop("scale_values", None)
                quant_scale = {"name": scale_name,
                               "shape": list(sgu.shape)}
            elif match.get("quant"):
                # The fused weight is encoded as ONE [K, 2N] 4-bit payload,
                # exactly as the in-memory pass encodes the fp16 fold: the
                # writer reads the interleaved bands
                # (quant_payload.InterleavedReader). A group's absmax runs
                # along K, so the interleaved matrix's table is the two
                # tables' columns interleaved the same way -- the same fp32
                # values the in-memory quantizer computes, in the same order.
                scale_name = name + "_scale"
                sg = numpy_helper.to_array(inits[eg["scale"]])
                su = numpy_helper.to_array(inits[eu["scale"]])
                # int8's per-column [N] scale is one row of the same table.
                flat = sg.ndim == 1
                groups = 1 if flat else sg.shape[0]
                sgu = np.concatenate(
                    [sg.reshape(groups, n_dim // 4, 4),
                     su.reshape(groups, n_dim // 4, 4)], axis=2)
                sgu = sgu.reshape((2 * n_dim,) if flat
                                  else (groups, 2 * n_dim))
                scale_init = numpy_helper.from_array(
                    np.ascontiguousarray(sgu, dtype=np.float32),
                    scale_name)
                scale_init.data_type = TensorProto.FLOAT
                del inits[eg["scale"]]
                del inits[eu["scale"]]
                inits[scale_name] = scale_init
                entry["scale"] = scale_name
                entry.pop("scale_values", None)
                quant_scale = {"name": scale_name,
                               "shape": list(sgu.shape)}
            deferred[name] = entry
            deferred.pop(wg, None)
            deferred.pop(wu, None)
        elif match.get("trans_b"):
            # [N, K] each -> [2N, K], rows interleaved four at a time: the
            # transpose of the [K, 2N] column interleave below.
            g = numpy_helper.to_array(tg)
            u = numpy_helper.to_array(inits[wu])
            gu = np.concatenate([g.reshape(n_dim // 4, 4, k_dim),
                                 u.reshape(n_dim // 4, 4, k_dim)], axis=1)
            t = numpy_helper.from_array(
                np.ascontiguousarray(gu.reshape(2 * n_dim, k_dim)), name)
        else:
            g = numpy_helper.to_array(tg)
            u = numpy_helper.to_array(inits[wu])
            gu = np.concatenate([g.reshape(k_dim, n_dim // 4, 4),
                                 u.reshape(k_dim, n_dim // 4, 4)], axis=2)
            t = numpy_helper.from_array(
                np.ascontiguousarray(gu.reshape(k_dim, 2 * n_dim)), name)
        inits[name] = t
        del inits[wg]
        del inits[wu]
        inputs = [match["x"], FusionOptimizer._fold_weight_entry(
            name, FusionOptimizer._input_entry(match["gate"], wg),
            FusionOptimizer._input_entry(match["up"], wu), init=t)]
        if match.get("quant"):
            inputs.append(quant_scale)
            if deferred is not None and \
                    deferred.get(name, {}).get("quant") == "nvfp4":
                inputs.append(quant_global)
        fused = Node(
            op_type="MatMul",
            name=match["gate"].name + "_swiglu",
            attributes=({"swiglu": [1], "transB": 1} if match.get("trans_b")
                        else {"swiglu": [1]}),
            inputs=inputs,
            outputs=match["m2"].outputs[:],
        )
        for key in ("gate", "up", "sigmoid", "m1", "m2"):
            n = match[key]
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        return True

    # ---- QDQ weight-into-MatMul (weight-only int8) fusion ----
    # An externally-quantized model carries its weights as a QDQ triple:
    #     DequantizeLinear(u8_const, scalar_fp32_scale, scalar_u8_zero_point)
    #         -> Cast(to=FLOAT16) -> MatMul(A, <that>)
    # Running that verbatim DQ-expands the weight to fp16 in VRAM, which is
    # correct but saves nothing. This pass folds the whole chain into the
    # weight-only int8 MatMul form the runtime already has:
    #     MatMul(A, B_int8, scale_per_column)
    # The weight stays ONE byte per value in VRAM.
    #
    # The existing int8 kernel is symmetric-only (it decodes a byte as
    # two's complement, i.e. an implicit zero_point of 128) and cannot express
    # the injector's per-tensor asymmetric offset — measured zp runs 66..205,
    # and q-zp falls outside int8 range for 163/169 tensors, so no recentring
    # trick works. Instead the fold reconstructs the fp32 weight
    # `dec = (q - zp) * scale` and re-quantizes it symmetrically per output
    # column (`amax/127`). That mirrors `quantize_to_int8_weight_only` exactly,
    # so the graph the fold emits is one the converter could have produced
    # itself with `-q int8`.
    #
    # Measured cost (Qwen2.5-0.5B, 169 weights): the re-encode is
    # ||FOLD-ORTQ||/||DEC|| ~ 0.010 relative, ~50x the fp16 rounding of the
    # decode but well under the QDQ quantization error it sits on top of
    # (~0.036). Model level, executed through ORT on the re-encoded graph, the
    # last-token argmax matches ORT-on-QDQ exactly (608 = 608).
    @staticmethod
    def match_qdq_weight_into_matmul(dag_model):
        producer = {}
        consumers = defaultdict(list)
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
            for i in n.inputs:
                consumers[i["name"]].append(n)

        matches = []
        for mm in dag_model.nodes.values():
            if mm.op_type != "MatMul" or len(mm.inputs) != 2:
                continue
            # A must be the activation, not a constant: on the A side there is
            # no per-column scale to index, so the byte-weight kernel cannot be
            # used at all.
            if mm.inputs[0]["name"] in dag_model.initializers:
                continue
            b_name = mm.inputs[1]["name"]
            # Optional Cast between the DQ and the MatMul (the injector emits
            # fp32 DQ and casts to fp16 for the fp16 MatMul).
            cast_node = None
            chain_out = b_name
            p = producer.get(b_name)
            if p is not None and p.op_type == "Cast":
                cast_node = p
                chain_out = p.inputs[0]["name"]
            dq_node = producer.get(chain_out)
            if dq_node is None or dq_node.op_type != "DequantizeLinear":
                continue
            if len(dq_node.inputs) < 2:
                continue
            q_name = dq_node.inputs[0]["name"]
            s_name = dq_node.inputs[1]["name"]
            zp_name = dq_node.inputs[2]["name"] if len(dq_node.inputs) > 2 else None
            # Weight-only dequant: a constant quantized payload, a scalar
            # scale, and (optionally) a scalar zero_point. A DQ over an
            # activation tensor has no initializer here and is left alone.
            if q_name not in dag_model.initializers or s_name not in dag_model.initializers:
                continue
            if zp_name is not None and zp_name not in dag_model.initializers:
                continue
            q_t = dag_model.initializers[q_name]
            if q_t.data_type not in (onnx.TensorProto.UINT8, onnx.TensorProto.INT8):
                continue
            if len(q_t.dims) != 2:
                continue
            s_t = dag_model.initializers[s_name]
            # Per-axis / per-tensor scales are not what the injector emits, and
            # the fold's own per-column scale replaces it anyway; refuse
            # anything that is not a scalar so a per-axis model is never
            # silently mis-folded.
            if len(s_t.dims) != 0:
                continue
            # The DQ (and the Cast) must have exactly one consumer, otherwise
            # rewriting them to an int8 weight would corrupt the other readers.
            if len(consumers.get(chain_out, [])) != 1:
                continue
            if cast_node is not None and len(consumers.get(b_name, [])) != 1:
                continue
            matches.append({
                "matmul_node": mm,
                "dq_node": dq_node,
                "cast_node": cast_node,
                "q_name": q_name,
                "s_name": s_name,
                "zp_name": zp_name,
            })
        print(f"Found {len(matches)} DequantizeLinear(weight)->MatMul patterns for potential fusion")
        return matches

    @staticmethod
    def fold_qdq_weight_into_matmul(dag_model, match) -> bool:
        mm = match["matmul_node"]
        dq = match["dq_node"]
        cast_node = match.get("cast_node")

        q = numpy_helper.to_array(dag_model.initializers[match["q_name"]]).astype(np.float32)
        s_arr = np.asarray(numpy_helper.to_array(dag_model.initializers[match["s_name"]])).reshape(-1)
        s = float(s_arr[0]) if s_arr.size else 1.0
        zp = 0.0
        if match["zp_name"] is not None:
            zp_arr = np.asarray(
                numpy_helper.to_array(dag_model.initializers[match["zp_name"]])).reshape(-1)
            if zp_arr.size:
                zp = float(zp_arr[0])

        # Reconstruct the fp32 weight ORT would have fed MatMul, then re-encode
        # it symmetrically per output column. transB says which physical axis
        # carries the output columns: transB=0 stores B as [K, N] (reduce
        # axis 0 -> length N), transB=1 as [N, K] (reduce axis 1 -> length N).
        dec = (q - zp) * s
        trans_b = int(mm.attributes.get("transB", 0) or 0)
        axis = 1 if trans_b else 0
        amax = np.amax(np.abs(dec), axis=axis, keepdims=True)
        scale_kd = np.where(amax == 0, 1.0, amax / 127.0)
        q_i8 = np.clip(np.round(dec / scale_kd), -127, 127).astype(np.int8)
        scale = np.squeeze(scale_kd, axis=axis).astype(np.float32).reshape(-1)

        # The byte payload and the scale keep their original initializer names
        # (the MatMul is about to point at them). The zp initializer is what the
        # fold absorbs, so it goes away.
        int8_init = numpy_helper.from_array(q_i8, match["q_name"])
        int8_init.data_type = onnx.TensorProto.INT8
        dag_model.initializers[match["q_name"]] = int8_init

        scale_init = numpy_helper.from_array(scale, match["s_name"])
        scale_init.data_type = onnx.TensorProto.FLOAT
        dag_model.initializers[match["s_name"]] = scale_init

        if match["zp_name"] is not None:
            dag_model.initializers.pop(match["zp_name"], None)

        new_inputs = [
            mm.inputs[0],
            {"name": match["q_name"], "shape": list(q_i8.shape)},
            {"name": match["s_name"], "shape": list(scale.shape)},
        ]
        fused = Node(
            op_type="MatMul",
            name=mm.name,  # keep MatMul's name (its output tensor stays)
            attributes=dict(mm.attributes),
            inputs=new_inputs,
            outputs=mm.outputs[:],
        )
        del dag_model.nodes[mm.name]
        if cast_node is not None and cast_node.name in dag_model.nodes:
            del dag_model.nodes[cast_node.name]
        if dq.name in dag_model.nodes:
            del dag_model.nodes[dq.name]
        dag_model.nodes[fused.name] = fused
        return True

    @staticmethod
    def match_transpose_into_rotary(dag_model):
        """Fold Transpose(perm=[0,2,1,3]) -> RotaryEmbedding(X) into RE with
        input_untransposed=1. The Transpose is the Q/K head-reorder
        ([B,seq,heads,head_dim] -> [B,heads,seq,head_dim]) that precedes RoPE;
        RE can read the untransposed layout directly (the shader swaps the h/s
        decode for its input reads). Only folds when the Transpose feeds RE's X
        input (input[0]) and is its single consumer."""
        consumers = {}
        for n in dag_model.nodes.values():
            for i in n.inputs:
                consumers.setdefault(i["name"], []).append(n)

        def _is_head_reorder_perm(perm):
            # perm == [0, 2, 1, 3] (swap dims 1 and 2 of a 4-D tensor). This is
            # the Q/K head-reorder: [B, seq, heads, head_dim] -> [B, heads, seq, head_dim].
            return list(perm) == [0, 2, 1, 3]

        matches = []
        for t_node in list(dag_model.nodes.values()):
            if t_node.op_type != "Transpose":
                continue
            perm_attr = t_node.attributes.get("perm")
            if not isinstance(perm_attr, list) or not _is_head_reorder_perm(perm_attr):
                continue
            cs = consumers.get(t_node.outputs[0]["name"], [])
            if len(cs) != 1 or cs[0].op_type != "RotaryEmbedding":
                continue
            re_node = cs[0]
            # Only fold when the Transpose feeds RE's X (input[0]).
            if re_node.inputs[0]["name"] != t_node.outputs[0]["name"]:
                continue
            matches.append({
                "rotary_node": re_node,
                "transpose_node": t_node,
                "new_x_input": t_node.inputs[0],
            })
        print(f"Found {len(matches)} Transpose->RotaryEmbedding patterns for potential fusion")
        return matches

    @staticmethod
    def fold_transpose_into_rotary(dag_model, match) -> bool:
        re_node = match["rotary_node"]
        t = match["transpose_node"]
        # Replace RE's X input with the Transpose's input, set input_untransposed=1.
        new_inputs = [match["new_x_input"]] + re_node.inputs[1:]
        fused = Node(
            op_type="RotaryEmbedding",
            name=re_node.name,  # keep RE's name (its output tensor stays)
            attributes=dict(re_node.attributes),
            inputs=new_inputs,
            outputs=re_node.outputs[:],
        )
        fused.attributes["input_untransposed"] = 1
        del dag_model.nodes[re_node.name]
        if t.name in dag_model.nodes:
            del dag_model.nodes[t.name]
        dag_model.nodes[fused.name] = fused
        return True

    # ---- Unsqueeze -> RotaryEmbedding(cos/sin) fusion ----
    # Unsqueeze adds a size-1 axis (typically axis=1) to broadcast cos/sin
    # from [B,S,HD] to [B,1,S,HD]. Adding a size-1 axis does not change the
    # linear index layout (stride×1 = no-op), so RE can read the upstream
    # tensor directly. Collapses 112 Unsqueeze nodes across 56 RE ops
    # (cos+sin per layer) for zero runtime cost.
    @staticmethod
    def match_unsqueeze_into_rotary(dag_model):
        consumers = {}
        for n in dag_model.nodes.values():
            for i in n.inputs:
                name = i["name"] if isinstance(i, dict) else i
                consumers.setdefault(name, []).append(n)
        matches = []
        for u_node in list(dag_model.nodes.values()):
            if u_node.op_type != "Unsqueeze":
                continue
            # axes may be an attribute (opset ≤11) or input tensor (opset ≥13)
            axes = u_node.attributes.get("axes")
            if not isinstance(axes, list):
                axes = None
                if len(u_node.inputs) >= 2:
                    axes_name = (u_node.inputs[1]["name"]
                                 if isinstance(u_node.inputs[1], dict)
                                 else u_node.inputs[1])
                    axes_init = dag_model.initializers.get(axes_name)
                    if axes_init is not None:
                        try:
                            import onnx.numpy_helper as _nh
                            axes_arr = _nh.to_array(axes_init)
                            axes = axes_arr.flatten().tolist()
                        except Exception:
                            axes = None
            if not isinstance(axes, list) or len(axes) != 1:
                continue
            cs = consumers.get(u_node.outputs[0]["name"], [])
            # Allow shared Unsqueeze (e.g. a single Unsqueeze feeds all 56
            # RE ops' cos or sin input) — every consumer must be RE.
            if not cs or any(c.op_type != "RotaryEmbedding" for c in cs):
                continue
            # One match per Unsqueeze — fold will update ALL RE consumers then
            # delete the Unsqueeze once. Each consumer maps to "cos" or "sin".
            u_out = (u_node.outputs[0]["name"] if isinstance(u_node.outputs[0], dict)
                     else u_node.outputs[0])
            re_updates = []
            for re_node in cs:
                re_cos = (re_node.inputs[1]["name"] if isinstance(re_node.inputs[1], dict)
                          else re_node.inputs[1])
                re_sin = (re_node.inputs[2]["name"] if isinstance(re_node.inputs[2], dict)
                          else re_node.inputs[2])
                which = None
                if re_cos == u_out:
                    which = "cos"
                elif re_sin == u_out:
                    which = "sin"
                if which is None:
                    continue
                re_updates.append({"re_node": re_node, "which_input": which})
            if not re_updates:
                continue
            matches.append({
                "unsqueeze_node": u_node,
                "re_updates": re_updates,
                "new_input": u_node.inputs[0],
            })
        print(f"Found {len(matches)} Unsqueeze->RotaryEmbedding patterns ({sum(len(m['re_updates']) for m in matches)} RE updates)")
        return matches

    @staticmethod
    def fold_unsqueeze_into_rotary(dag_model, match) -> bool:
        u = match["unsqueeze_node"]
        new_input = match["new_input"]
        for upd in match["re_updates"]:
            re_node = upd["re_node"]
            which = upd["which_input"]
            # re_node may already have been replaced by a prior iteration
            # (unlikely since each match covers one Unsqueeze, but safe).
            if re_node.name not in dag_model.nodes:
                continue
            cur = dag_model.nodes[re_node.name]
            inputs = list(cur.inputs)
            idx = 1 if which == "cos" else 2
            inputs[idx] = new_input
            fused = Node(
                op_type="RotaryEmbedding",
                name=cur.name,
                attributes=dict(cur.attributes),
                inputs=inputs,
                outputs=cur.outputs[:],
            )
            dag_model.nodes[cur.name] = fused
        if u.name in dag_model.nodes:
            del dag_model.nodes[u.name]
        return True

    # ---- Cast 对包裹 RotaryEmbedding 的 fp16 化吸收 ----
    # The vision tower exports HF's apply_rotary_pos_emb_vision verbatim, whose
    # `tensor = tensor.float()` / `return tensor.to(orig_dtype)` the tracer
    # turned into a real Cast pair around every one of the 48 Q/K rotations:
    #
    #     Squeeze [f16] -> Cast(to=f32) -> RotaryEmbedding -> Cast(to=f16)
    #
    # vkop's RE runs the whole rotation in fp32 in BOTH shader builds — the
    # fp16 build unpacks each half to float, does the same arithmetic, and packs
    # the result back for its output word — so deleting the pair is not merely
    # equivalent, it is bit-identical: the up-Cast is exact (every half is
    # exactly representable in float) and the down-Cast's rounding is the same
    # packHalf2x16 the fp16 build ends on. cos/sin stay fp32, which is how the
    # exporter computes them; the op forwards that as pc.cs_fp32 so the fp16
    # build loads them at their own (fp32) stride instead of the half2 one.
    #
    # Neither deleted node may have a second consumer: the tensors it read/wrote
    # change dtype, and an op still declaring the old one would read half2-packed
    # words as fp32 ([[fp32-buffer-op-built-with-fp16-shader]]).
    @staticmethod
    def match_cast_into_rotary(dag_model):
        F16, F32 = 10, 1
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type != "RotaryEmbedding" or len(node.inputs) < 1:
                continue
            if len(node.outputs) != 1:
                continue
            up = producer.get(node.inputs[0]["name"])
            if (up is None or up.op_type != "Cast" or len(up.inputs) != 1
                    or len(up.outputs) != 1 or up.attributes.get("to") != F32):
                continue
            if len(consumers.get(up.outputs[0]["name"], [])) != 1:
                continue
            src = up.inputs[0]
            # X is fp16 on the far side of the up-Cast, or there is nothing to
            # fold — a fp32->fp32 Cast is eliminate_redundant_cast's business.
            if FusionOptimizer._tensor_dtype(dag_model, src["name"]) != F16:
                continue
            cons = consumers.get(node.outputs[0]["name"], [])
            if len(cons) != 1:
                continue
            down, _ = cons[0]
            if (down.op_type != "Cast" or len(down.outputs) != 1
                    or down.attributes.get("to") != F16):
                continue
            matches.append({"rotary": node, "src": src, "up": up,
                            "down": down, "out": down.outputs[0]})
        return matches

    @staticmethod
    def fold_cast_into_rotary(dag_model, match) -> bool:
        """RE reads the fp16 tensor the up-Cast promoted and writes the fp16
        tensor the down-Cast produced; both Casts go away."""
        node = match["rotary"]
        node.inputs = [match["src"]] + list(node.inputs[1:])
        # Y takes over the down-Cast's output tensor so the consumers that named
        # it keep resolving — the same relabelling fuse_attention_seq_major does.
        node.outputs = [match["out"]]
        for n in (match["up"], match["down"]):
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        print(f"Folded the fp16<->fp32 Cast pair around '{node.name}'")
        return True

    # ---- generic Unsqueeze elimination (Concat, Expand, Cast, ...) ----
    # Any Unsqueeze with a single-element axis that feeds only one op type
    # can be skipped — adding a size-1 axis never changes the linear buffer
    # layout, so downstream ops can read the upstream tensor directly.
    @staticmethod
    def match_unsqueeze_eliminate(dag_model):
        consumers = {}
        for n in dag_model.nodes.values():
            for i in n.inputs:
                name = i["name"] if isinstance(i, dict) else i
                consumers.setdefault(name, []).append(n)
        import onnx.numpy_helper as _nh
        matches = []
        for u_node in list(dag_model.nodes.values()):
            if u_node.op_type != "Unsqueeze":
                continue
            axes = u_node.attributes.get("axes")
            if not isinstance(axes, list):
                axes = None
                if len(u_node.inputs) >= 2:
                    axes_name = (u_node.inputs[1]["name"]
                                 if isinstance(u_node.inputs[1], dict)
                                 else u_node.inputs[1])
                    axes_init = dag_model.initializers.get(axes_name)
                    if axes_init is not None:
                        try:
                            axes_arr = _nh.to_array(axes_init)
                            axes = axes_arr.flatten().tolist()
                        except Exception:
                            axes = None
            if not isinstance(axes, list) or len(axes) != 1:
                continue
            u_out = (u_node.outputs[0]["name"] if isinstance(u_node.outputs[0], dict)
                     else u_node.outputs[0])
            cs = consumers.get(u_out, [])
            if not cs:
                continue
            # All consumers must be the same op type (so fold logic is uniform)
            ctype = cs[0].op_type
            if any(c.op_type != ctype for c in cs):
                continue
            # 升秩 Unsqueeze 删掉之后，消费者读到的是 view **前**的秩（fold 只能
            # 改输入名，改不了生产者的 live shape），所以只有「证明不拿输入秩做
            # 文章」的消费者能折叠。默认拒绝（fail closed）：新 op 要人工确认。
            #   - 逐元素一元 op：out = in 的 shape，只搬数，秩对结果无影响；
            #   - Concat：见下面的轴序条件；
            #   - 其余（Expand 右对齐广播、Gather/ScatterND 用 shape[-1] 当轴/元组
            #     长度、Reshape/Shape/Slice/Reduce/Transpose 读秩……）静默算错，
            #     节点留给 runtime 的 SqueezeUnsqueeze —— 它现在是纯 GPU 别名，
            #     不读回，成本近乎为零。
            if ctype not in FusionOptimizer._UNSQUEEZE_RANK_TRANSPARENT:
                if ctype != "Concat":
                    continue
                # 只有「插入轴严格晚于拼接轴」才安全：那时 Concat 的 axis 在
                # view 前后指向同一个维，输出字节的先后顺序也不变。插入轴等于
                # 或早于拼接轴，axis 会指到隔壁维 —— Qwen3-VL 的 /rotary_emb
                # 就是 Unsqueeze(axes=[-1])x3 → Concat(axis=-1) 被折成 [1,1,21]
                # 而不是 [1,1,20,3]，下游 ScatterND 拿 indices.shape[-1]=21 当
                # index_rank，每个 scatter 目标都越出 256B 的输出 buffer，把
                # fp32 的 rope cos/sin 按数据决定的地址写进相邻的 fp16 权重显存
                # （权重里出现 0xfffa = NaN，decode 从某轮起全 NaN）。
                # 只需要**秩**（轴序比较用的是 len），所以含 -1 的动态形状也能判。
                # 没有记录形状（[]）就判不了秩 → 保留节点。
                in_shape = u_node.inputs[0].get("shape", []) \
                    if isinstance(u_node.inputs[0], dict) else []
                if not in_shape:
                    continue
                out_rank = len(in_shape) + 1
                u_ax = int(axes[0])
                if u_ax < 0:
                    u_ax += out_rank
                if not (0 <= u_ax < out_rank):
                    continue
                if not all(_concat_axis_ok(c, out_rank, u_ax) for c in cs):
                    continue
            # One match per Unsqueeze — fold updates all consumer inputs, then
            # deletes the Unsqueeze once (handles shared consumers correctly).
            consumer_updates = []
            for c in cs:
                new_inputs = []
                replaced_any = False
                for inp in c.inputs:
                    iname = inp["name"] if isinstance(inp, dict) else inp
                    if iname == u_out:
                        new_inputs.append(u_node.inputs[0])
                        replaced_any = True
                    else:
                        new_inputs.append(inp)
                if replaced_any:
                    consumer_updates.append({
                        "consumer_name": c.name,
                        "consumer_type": ctype,
                        "new_inputs": new_inputs,
                        "attributes": dict(c.attributes),
                        "outputs": c.outputs[:],
                    })
            if not consumer_updates:
                continue
            matches.append({
                "unsqueeze_node": u_node,
                "consumer_updates": consumer_updates,
            })
        print(f"Found {len(matches)} generic Unsqueeze elimination patterns ({sum(len(m['consumer_updates']) for m in matches)} consumers)")
        return matches

    @staticmethod
    def fold_unsqueeze_eliminate(dag_model, match) -> bool:
        u = match["unsqueeze_node"]
        for upd in match["consumer_updates"]:
            cname = upd["consumer_name"]
            if cname not in dag_model.nodes:
                continue
            fused = Node(
                op_type=upd["consumer_type"],
                name=cname,
                attributes=upd["attributes"],
                inputs=upd["new_inputs"],
                outputs=upd["outputs"],
            )
            dag_model.nodes[cname] = fused
        if u.name in dag_model.nodes:
            del dag_model.nodes[u.name]
        return True

    # ---- elemwise chain fusion (kernel-fusion engine) ----
    # Op codes — must match shaders/buffer/fused_elemwise.comp + ops/FusedElemwise.hpp.
    _FUSED_OP_CODES = {
        "Add": 1, "Sub": 2, "Mul": 3, "Div": 4, "Pow": 5,
        "Sqrt": 6, "Sigmoid": 7, "Neg": 8, "Exp": 9, "Tanh": 10,
        # Erf (OP_ERF=13): the primitive exact GELU is built from. Exports write
        # gelu as 0.5*x*(1+erf(x/sqrt(2))) rather than a Gelu node, so without
        # Erf the chain fuser stops at the erf and the rest of the FFN's
        # pointwise tail stays a separate dispatch each. Adding it here is what
        # makes an Add(bias) -> Gelu pair fold into ONE dispatch — which is the
        # job the (deleted) fuse_bias_gelu pass was trying to do with an op the
        # runtime does not have.
        "Erf": 13,
        # Cast (OP_CAST=11) is now chainable: fusion across a dtype-crossing
        # Cast. The shader computes in fp32 registers and loads each leaf input
        # at its native dtype (per-input dtype flag in the program SSBO), so a
        # Cast inside the chain is a register no-op — the conversion happens at
        # the load/store boundary. A Cast is only folded when its output has a
        # single consumer (the next chain op), which the chain-growth invariant
        # already enforces. This collapses e.g. Cast(fp32->fp16)+Mul(weight)
        # pairs that previously broke chains, cutting dispatch count.
        "Cast": 11,
        # Min/Max (OP_MIN=15 / OP_MAX=16): the fp16 overflow clamp exports
        # write after a residual add (Qwen-Image: Add -> Min(65500) ->
        # Max(-65500) per block). Without them the clamp ran as two separate
        # dispatches behind every residual chain.
        "Min": 15, "Max": 16,
        # The unary ops an ordinary export decomposes almost everything into.
        # Each was a separate dispatch before, and unlike the arithmetic ops they
        # appear in normalisation / clamping code that is otherwise already one
        # fused chain, so the chain used to break right at them.
        # tests/test_fused_op_codes.py holds this table to the shader's defines.
        "Abs": 17, "Log": 18, "Floor": 19, "Round": 20, "Sign": 23,
        "Softplus": 22,
        # LeakyRelu reads its alpha from b's slot; the folder appends the
        # attribute value to the scalars block, so it is NOT a plain unary here
        # (see _FUSED_SCALAR_ATTR and fold_fuse_elemwise_chain).
        "LeakyRelu": 21,
    }
    # Codes the chain fuser emits that map to NO ONNX op_type (they are
    # rewrites of a sub-pattern, not a rename). Kept out of _FUSED_OP_CODES so
    # a matcher can never mistake one for an input op.
    _FUSED_OP_CODES_SILU = 14      # x*sigmoid(x), from Sigmoid + Mul(x, sigmoid)
    _FUSED_OP_CODES_WHERE = 12     # select, handled specially below (ternary)
    # Codes that read a scalar operand from the scalars block even when the
    # ONNX node had no constant input (LeakyRelu's alpha is an attribute).
    _FUSED_SCALAR_ATTR = {"LeakyRelu": "alpha"}
    # A Cast folded into a chain is a no-op at the register level (the dtype
    # conversion is realized by the per-input load stride + the output store
    # stride). The shader defines OP_CAST=11 as `r = av`.
    _FUSED_MAX_INPUTS = 8
    _FUSED_MAX_REGS = 16
    _FUSED_MAX_OPS = 32
    _FUSED_MIN_CHAIN = 2  # don't fuse trivial 1-op chains (no dispatch saving)

    @staticmethod
    def match_fuse_elemwise_chain(dag_model):
        """Match maximal single-consumer elemwise chains for kernel fusion.

        A chain is a sequence of pointwise elemwise ops (Add/Sub/Mul/Div/Pow/
        Sqrt/Sigmoid/Neg/Exp/Tanh) where every non-terminal op's output is
        consumed by EXACTLY ONE node — the next op in the chain. This is the
        validity invariant for fusion: no intermediate tensor is shared with
        an external consumer (fusing would not delete its producer).

        Chains are grown bottom-up from each chainable op treated as a
        terminal, walking backward through inputs that are produced by a
        chainable op whose output has a single consumer (the current op).
        Maximal chains are kept; sub-chains of a longer chain are dropped.

        Returns one match per maximal chain (length >= _FUSED_MIN_CHAIN).
        """
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        chainable = FusionOptimizer._FUSED_OP_CODES.keys()

        # FusedElemwise has fp16/fp32 kernels only: the shader loads each leaf
        # input as fp16 or fp32 off a 1-bit flag, chosen at execute() from the
        # live input's dtype (ops/FusedElemwise.hpp:226 -- uint16_t -> 1, else
        # 0). A non-float tensor would therefore be read with the wrong stride
        # and element width: an int64 chain -- the shape-meta arithmetic over
        # Shape/Gather/Range results -- came out of the fp16 kernel as garbage,
        # and the garbage then null-cast its int64 reader (as_tensor<int64_t>
        # returns nullptr, so e.g. the Gather indexing the pos_embed
        # interpolation table segfaulted inside copyToCPU).
        #
        # Nothing is lost by not fusing them: int64 Add/Mul/Div run on the CPU
        # path, Shape/Gather/Concat/Cast are the ops the host-shape resolver
        # understands, and these chains have no dispatch to save (they are a
        # handful of nodes either way).
        _FLOAT_ELEM_TYPES = {1, 10, 11, 16}  # float32/float16/float64/bfloat16

        def is_scalar_init(tname) -> bool:
            """A single-element initializer among the leaves.

            Its value is carried in the fused node's `scalars` program block
            and read from there (operand code >= 100), never from its bytes,
            so its storage dtype is irrelevant to the kernel.
            """
            init = dag_model.initializers.get(tname)
            if init is None:
                return False
            n = 1
            for d in init.dims:
                n *= d
            return len(init.dims) == 0 or n == 1

        def float_typed(td) -> bool:
            """False only for a tensor that DECLARES a non-float dtype.

            A dict with no dtype (a tensor the converter could not resolve) is
            allowed through: that is the pre-existing behaviour, and missing a
            fusion is a far cheaper error than fusing a tensor we cannot read.
            """
            code = td.get("dtype") if isinstance(td, dict) else None
            if not isinstance(code, int) or code == 0:  # 0 = UNDEFINED
                return True
            return code in _FLOAT_ELEM_TYPES or is_scalar_init(td.get("name"))

        def is_chainable(node):
            # ONNX Min/Max are variadic; a program word takes two operands.
            if node is not None and node.op_type in ("Min", "Max") and \
                    len(node.inputs) != 2:
                return False
            # LeakyRelu carries alpha as an ATTRIBUTE, so the program word gets
            # its scalar from the attribute rather than from an input (see
            # _FUSED_SCALAR_ATTR). Any other arity is not the shape we encode.
            if node is not None and node.op_type in FusionOptimizer._FUSED_SCALAR_ATTR:
                if len(node.inputs) != 1:
                    return False
            return node is not None and node.op_type in chainable and \
                len(node.inputs) >= 1 and len(node.outputs) == 1 and \
                float_typed(node.outputs[0]) and \
                all(float_typed(td) for td in node.inputs)

        def single_consumer(tensor_name, exclude_node):
            """True if tensor_name's ONLY reader is exclude_node.

            A graph output is a reader (see FusionOptimizer.single_consumer):
            folding a chain across a tensor the artifact exports deletes the
            node that writes it, and check_graph_not_hollow then refuses the
            conversion. The chain must stop at such a tensor and treat it as a
            leaf input instead.
            """
            cons = consumers.get(tensor_name, [])
            return (len(cons) == 1 and cons[0][0].name == exclude_node.name
                    and not any(
                        o.get("name") == tensor_name
                        for o in getattr(dag_model, "outputs", [])))

        # Grow the chain backward from `terminal`. Returns the ordered list of
        # chain ops [first, ..., terminal] or None if a cycle/inconsistency.
        visited = set()

        def grow(op):
            if op.name in visited:
                return None
            visited.add(op.name)
            chain = [op]
            # Walk backward through this op's inputs; any input produced by a
            # chainable op whose output is consumed ONLY by `op` extends the
            # chain (recurse). An input may be produced by a chain op that is
            # shared — then it's a leaf (chain input), not a predecessor.
            for inp in op.inputs:
                pred = producer.get(inp["name"])
                if not is_chainable(pred):
                    continue
                # The predecessor's output must be consumed only by `op`.
                if not single_consumer(pred.outputs[0]["name"], op):
                    continue
                sub = grow(pred)
                if sub is None:
                    continue
                # Merge: predecessor chain goes before current op.
                chain = sub + chain
            return chain

        # Collect all maximal chains. Start a grow from every chainable op
        # (as a potential terminal), then keep only maximal ones (not a
        # strict sub-sequence of another). A terminal is an op whose output
        # is NOT consumed solely by another chainable op extending it — but
        # to keep this simple, grow from every op and dedup maximal below.
        all_chains = []
        for node in list(dag_model.nodes.values()):
            if not is_chainable(node):
                continue
            visited = set()
            chain = grow(node)
            if chain and len(chain) >= FusionOptimizer._FUSED_MIN_CHAIN:
                all_chains.append(chain)

        # Keep maximal chains: drop a chain whose op-name set is a subset of a
        # longer chain's set. (grow() from a mid-chain op yields a sub-chain.)
        def names_set(chain):
            return {n.name for n in chain}

        maximal = []
        name_sets = [names_set(c) for c in all_chains]
        for i, ci in enumerate(all_chains):
            is_sub = False
            for j, cj in enumerate(all_chains):
                if i == j:
                    continue
                if name_sets[i] < name_sets[j]:
                    is_sub = True
                    break
            if not is_sub:
                maximal.append(ci)
        # Dedup identical chains (same op-name set) keeping one.
        seen = set()
        unique = []
        for c in maximal:
            key = tuple(sorted(names_set(c)))
            if key in seen:
                continue
            seen.add(key)
            unique.append(c)

        matches = []
        for chain in unique:
            matches.append({"chain": chain, "producer": producer,
                            "consumers": consumers})
        print(f"[fuse_elemwise_chain] {len(matches)} maximal chains "
              f"(min length {FusionOptimizer._FUSED_MIN_CHAIN})")
        if matches:
            lens = [len(c) for c in unique]
            hist = {}
            for L in lens:
                hist[L] = hist.get(L, 0) + 1
            print(f"[fuse_elemwise_chain] length histogram: {dict(sorted(hist.items()))}")
        return matches

    @staticmethod
    def fold_fuse_elemwise_chain(dag_model, match) -> bool:
        """Fold a single-consumer elemwise chain into one FusedElemwise node.

        Builds the register-machine program:
          - Chain leaf inputs (not produced by a chain op) → registers 0..K-1.
            Dedup by tensor name (same input reused → same register).
          - Each chain op emits one program word {op, dst, a, b}:
              * dst = a fresh register (allocate sequentially, reuse freed
                registers via a simple free-list so long chains stay within
                MAX_REGS).
              * a/b = the register holding the operand. Binary op operands
                are the two input-producing chain ops' dst registers, or a
                leaf input register, or a scalar constant (encoded >= 100).
              * For unary ops, b is unused (0).
          - The terminal op's dst is reassigned to register 0 (the output
            register the shader stores). If the terminal's allocated dst != 0,
            rewrite the final op's dst to 0 (and rewrite any later references
            — there are none, since terminal output goes external).
          - Scalar constant operands (single-element initializer) are appended
            to the scalars list and referenced as 100 + scalar_index.

        Input shapes: each leaf input's shape (rank = max input rank; each
        input left-aligned its dims and pads to rank). Slot 0 of the dims
        block is the output shape (the terminal op's output shape).
        """
        chain = match["chain"]
        producer = match["producer"]
        consumers = match["consumers"]
        chainable = FusionOptimizer._FUSED_OP_CODES.keys()
        MAX_IN = FusionOptimizer._FUSED_MAX_INPUTS
        MAX_REG = FusionOptimizer._FUSED_MAX_REGS
        MAX_OPS = FusionOptimizer._FUSED_MAX_OPS

        if len(chain) > MAX_OPS:
            return False

        chain_names = {n.name for n in chain}

        # --- Collect leaf inputs (chain inputs not produced by a chain op) ---
        # Ordered by first appearance; dedup by tensor name → one register.
        leaf_inputs = []  # list of tensor-name
        leaf_reg = {}     # tensor-name -> register index
        for op in chain:
            for inp in op.inputs:
                tname = inp["name"]
                if tname in leaf_reg:
                    continue
                pred = producer.get(tname)
                # A leaf if not produced by a chain op in THIS chain.
                if pred is not None and pred.name in chain_names:
                    continue
                if len(leaf_inputs) >= MAX_IN:
                    return False  # too many distinct inputs
                leaf_reg[tname] = len(leaf_inputs)
                leaf_inputs.append(tname)

        if not leaf_inputs:
            return False

        # --- Scalar constants: single-element initializers among leaves ---
        # Operand encoding: 100 + scalar_index. Non-scalar leaves are registers.
        scalars = []  # list of float
        leaf_scalar_idx = {}  # tensor-name -> scalar index (if scalar)
        for tname in leaf_inputs:
            arr = dag_model.initializers.get(tname)
            if arr is None:
                continue
            np_arr = numpy_helper.to_array(arr)
            if np_arr.size == 1:
                idx = len(scalars)
                scalars.append(float(np_arr.item()))
                leaf_scalar_idx[tname] = idx

        # --- Register for each chain op's output ---
        # op_out_reg: op.name -> register holding its output.
        # Allocate from a free-list so a register is reclaimed once its last
        # consumer op is emitted. Leaves occupy 0..K-1 (K = nLeafRegs);
        # chain ops allocate from K upward.
        n_leaf_regs = len(leaf_inputs)
        # Free list starts empty; allocated on demand. reg 0 is reserved for
        # the terminal output, but leaf inputs may use it too (the terminal
        # rewrite below reassigns the final op's dst to 0 regardless).
        op_out_reg = {}
        # Track remaining uses of each register to know when to free it.
        # A register produced by op X is consumed by ops that read X's output.
        # Build use counts per producing-op (how many chain ops read it).
        use_count = {n.name: 0 for n in chain}
        for op in chain:
            for inp in op.inputs:
                pred = producer.get(inp["name"])
                if pred is not None and pred.name in chain_names:
                    use_count[pred.name] += 1

        next_reg = n_leaf_regs
        free_regs = []
        consumed_so_far = {n.name: 0 for n in chain}
        chain_index = {n.name: i for i, n in enumerate(chain)}

        def alloc_reg():
            nonlocal next_reg
            if free_regs:
                return free_regs.pop()
            r = next_reg
            next_reg += 1
            return r

        # Operand resolution: given an input tensor of `op`, return its value
        # source — either a register index (int < MAX_REG) or a scalar code
        # (>= 100), or None if it's a leaf register.
        def operand_code(op, inp, chain_name=None):
            tname = inp["name"]
            if tname in leaf_scalar_idx:
                return 100 + leaf_scalar_idx[tname]
            if tname in leaf_reg:
                return leaf_reg[tname]
            pred = producer.get(tname)
            if pred is not None and pred.name in chain_names:
                return op_out_reg[chain_name or pred.name]
            return None

        program = []  # flat int list, 4 per op
        collapsible = None  # (sigmoid_op_name, dst) or None
        # Sigmoid ops already folded into an OP_SILU word. Their dst was
        # returned to the free list at the fold, and the SILU word immediately
        # re-allocated it -- so the sigmoid must NOT be freed again by the
        # generic "last consumer" sweep below. Double-freeing it hands the
        # SILU's own output register to the next op, which overwrites the gate
        # before anything reads it: measured on Qwen3.5-27B layer 0, the
        # norm-gated fuse emitted
        #     SILU r6, r0      ; r6 = silu(z)   <- the gate
        #     ADD  r6, r1, eps ; r6 clobbered
        #     ...
        #     MUL  r7, r6, r6  ; self-multiply instead of r6 * gate
        # so the output was (normed*(1+w))^2 -- all-non-negative, max 456.75
        # where HF gives [-5.66, 3.69].
        folded_sigmoids = set()
        chain_sigmoid_input = {}  # sigmoid op name -> its input tensor name
        # sigmoid op name -> its OUTPUT TENSOR name. The collapse below must
        # find the MUL operand that carries the sigmoid's RESULT; that operand
        # is named by the tensor, not by the node. Node and tensor names only
        # coincided in older exports -- a graph whose node names differ from
        # its output names (Qwen3-VL's qwen3vl_export_onnx.py) made the old
        # node-name match find nothing, and the SIGMOID word had already been
        # dropped by the deferred-drop below, so the MUL kept reading the
        # freed register and the chain evaluated silu as 0.
        chain_sigmoid_out = {}  # sigmoid op name -> its output tensor name
        for op in chain:
            oc = FusionOptimizer._FUSED_OP_CODES[op.op_type]
            # silu(x) = x*sigmoid(x): a SIGMOID read only by MUL(x, sigmoid) --
            # x being the very tensor the SIGMOID read -- collapses the pair
            # into ONE OP_SILU word (one fewer program word and register, and
            # the shared operand is read once). Deferred by one iteration: the
            # MUL's dst is the word that carries the fused result.
            if (collapsible is not None and op.op_type == "Mul"
                    and len(op.inputs) == 2):
                sig_name = collapsible
                collapsible = None
                idx = next((i for i, t in enumerate(op.inputs)
                            if t["name"] == chain_sigmoid_out.get(sig_name)),
                           None)
                if idx is not None and \
                        op.inputs[1 - idx]["name"] == chain_sigmoid_input[sig_name]:
                    sig_op = next(n for n in chain if n.name == sig_name)
                    # The SIGMOID's operand must resolve to a register (a leaf
                    # input or an upstream chain op) -- the collapse emits
                    # SILU(a=<that register>, ...) and never re-derives a
                    # scalar constant. It is also the SILU operand itself, so
                    # op_out_reg[sig_name] (the SIGMOID word's dst) is NOT it.
                    sig_operand = operand_code(sig_op, sig_op.inputs[0],
                                              chain_name=sig_name)
                    if sig_operand is not None and sig_operand < 100:
                        # Drop the SIGMOID word only now that the SILU word
                        # is actually replacing it. For the adjacent pair the
                        # SIGMOID word is the immediately preceding program
                        # word; freeing its dst before the alloc lets the
                        # SILU word reuse the same register. When any collapse
                        # condition fails the SIGMOID word must STAY -- the
                        # MUL below then reads its live output register, and
                        # dropping the word here would leave that read on a
                        # freed (zero-initialized) register, i.e. silu == 0.
                        if (program[-4] == FusionOptimizer._FUSED_OP_CODES["Sigmoid"]
                                and program[-3] == op_out_reg[sig_name]):
                            program = program[:-4]
                            free_regs.append(op_out_reg[sig_name])
                            folded_sigmoids.add(sig_name)
                        dst = alloc_reg()
                        op_out_reg[op.name] = dst
                        program.extend([FusionOptimizer._FUSED_OP_CODES_SILU, dst,
                                        sig_operand, 0])
                        for inp in op.inputs:
                            pred = producer.get(inp["name"])
                            if pred is not None and pred.name in chain_names:
                                if pred.name in folded_sigmoids:
                                    continue  # already freed at the fold
                                consumed_so_far[pred.name] += 1
                                if consumed_so_far[pred.name] >= use_count[pred.name]:
                                    r = op_out_reg.get(pred.name)
                                    if r is not None and r >= n_leaf_regs:
                                        free_regs.append(r)
                        continue
            dst = alloc_reg()
            op_out_reg[op.name] = dst
            # Resolve operands.
            a_val = operand_code(op, op.inputs[0])
            if a_val is None:
                return False
            b_val = 0
            if op.op_type in ("Add", "Sub", "Mul", "Div", "Pow", "Min", "Max"):
                if len(op.inputs) < 2:
                    return False
                b_val = operand_code(op, op.inputs[1])
                if b_val is None:
                    return False
            # An op whose scalar rides in an ATTRIBUTE rather than an input
            # (LeakyRelu's alpha) gets that value appended to the scalars block
            # and referenced by the same 100+ index a constant input would use.
            # ONNX defaults apply when the attribute is absent (alpha=0.01).
            attr_name = FusionOptimizer._FUSED_SCALAR_ATTR.get(op.op_type)
            if attr_name is not None:
                default = 0.01 if op.op_type == "LeakyRelu" else 0.0
                alpha = float((op.attributes or {}).get(attr_name, default))
                b_val = 100 + len(scalars)
                scalars.append(alpha)
            program.extend([oc, dst, a_val, b_val])
            # Free predecessor registers whose uses are exhausted.
            for inp in op.inputs:
                pred = producer.get(inp["name"])
                if pred is not None and pred.name in chain_names:
                    consumed_so_far[pred.name] += 1
                    if consumed_so_far[pred.name] >= use_count[pred.name]:
                        r = op_out_reg.get(pred.name)
                        if r is not None and r >= n_leaf_regs:
                            free_regs.append(r)
            if op.op_type == "Sigmoid":
                collapsible = op.name
                chain_sigmoid_input[op.name] = op.inputs[0]["name"]
                chain_sigmoid_out[op.name] = op.outputs[0]["name"]

        if max(next_reg, max(free_regs, default=0) + 1) > MAX_REG:
            return False

        # --- Rewrite the terminal op's dst to register 0 (the output reg). ---
        terminal = chain[-1]
        term_old_reg = op_out_reg[terminal.name]
        # The terminal op is the LAST program word; rewrite its dst field.
        program[-3] = 0  # dst of the last op -> 0
        # No downstream chain op references the terminal's output (it's the
        # terminal — its output goes external), so no further rewrite needed.

        # --- Output shape + input shapes + rank ---
        # Output shape = terminal's output tensor shape. Input shapes = each
        # leaf input's shape (left-aligned, padded to rank).
        #
        # IMPORTANT: converter-time shapes may carry -1 (dynamic-dim sentinel
        # for kv_len, which grows each decode round). These attributes are
        # serialized as AttrType.Ints (uint32) — a -1 would fail serialization
        # ("bad number -1 for type uint32"). The runtime FusedElemwise op
        # derives the REAL shapes from the LIVE input/output tensors at execute
        # time (build_program), so the converter-time shapes here are ONLY a
        # fallback used when the live output shape is empty. We sanitize every
        # dim to >= 1 (replacing -1 and any non-positive with 1) so the
        # attributes serialize cleanly and the fallback is broadcast-neutral.
        term_out = terminal.outputs[0]
        out_shape = list(term_out.get("shape", [])) if isinstance(term_out, dict) \
            else list(getattr(term_out, "shape", []))
        if not out_shape:
            out_shape = [1]
        out_shape = [d if (isinstance(d, int) and d > 0) else 1 for d in out_shape]

        # Gather each leaf input's shape. Leaves are tensor dicts {"name":...};
        # their dims live in dag_model shape info — look up via the producing
        # node's output dims or the value_info. Use the dims attached to the
        # tensor dict if present, else [1].
        def tensor_dims(tname):
            # Check leaf input tensor dict (stored in the chain op's inputs).
            # The converter stores dims under the "shape" key (may contain -1
            # for dynamic dims like kv_len; -1 is left as-is — the runtime's
            # FusedElemwise op resolves the real output shape from out_shape_
            # and the shader only uses input dims for broadcast math, where a
            # -1 would be wrong. But elemwise chains are pointwise on the
            # FULL kv_len tensor, so all inputs share the output shape; a -1
            # in a broadcast input dim is replaced by the output's concrete
            # value at runtime via the dims block. For scalar/1-D bias inputs
            # the dims are concrete. We pass dims verbatim; the host pads.)
            for op in chain:
                for inp in op.inputs:
                    if inp["name"] == tname:
                        d = inp.get("shape")
                        if d:
                            return list(d)
            # Fall back to initializer dims.
            arr = dag_model.initializers.get(tname)
            if arr is not None:
                return list(numpy_helper.to_array(arr).shape)
            return [1]

        input_shapes = []
        max_rank = len(out_shape)
        for tname in leaf_inputs:
            d = tensor_dims(tname)
            if not d:
                d = [1]
            # Sanitize: dynamic -1 sentinels -> 1 (see note above; runtime uses
            # live shapes, so the converter value is just a fallback).
            d = [x if (isinstance(x, int) and x > 0) else 1 for x in d]
            max_rank = max(max_rank, len(d))
        rank = max_rank
        # Left-align each input's shape padded to rank with 1.
        for tname in leaf_inputs:
            d = tensor_dims(tname)
            if not d:
                d = [1]
            d = [x if (isinstance(x, int) and x > 0) else 1 for x in d]
            padded = list(d) + [1] * (rank - len(d))
            input_shapes.extend(padded[:rank])

        # --- Build the fused node ---
        # Inputs: the leaf input tensor dicts (in register order). Reuse the
        # actual tensor dict objects from the chain so ShapeRef wiring stays
        # valid. Scalar constant leaves are still passed as inputs (the shader
        # reads element 0); the program just also encodes them as scalars for
        # the operand path — but to avoid double-encoding, scalar leaves are
        # referenced via the 100+ path and the shader reads from the program,
        # NOT the SSBO. So we must NOT bind a scalar leaf as a register input
        # that the shader preloads. Resolution: bind ALL leaf inputs as SSBOs
        # (the shader preloads reg[0..nInputs-1]); for scalar leaves the
        # preload reads element 0 (correct), AND the operand path uses the
        # 100+ scalar (also correct, same value). To keep nInputs consistent
        # with the program's register indices, scalar leaves still occupy a
        # register slot — but their operand_code returns 100+idx, so the
        # register is never read. That's fine (harmless preload).
        leaf_tdicts = []
        for tname in leaf_inputs:
            # Find the tensor dict in the chain op inputs.
            td = None
            for op in chain:
                for inp in op.inputs:
                    if inp["name"] == tname:
                        td = inp
                        break
                if td:
                    break
            if td is None:
                return False
            leaf_tdicts.append(td)

        n_inputs = len(leaf_tdicts)
        fused = Node(
            op_type="FusedElemwise",
            name=f"FusedElemwise_fused_{terminal.name}",
            attributes={
                "ops": program,
                "input_shapes": input_shapes,
                "out_shape": out_shape,
                "rank": rank,
                "scalars": scalars,
            },
            inputs=leaf_tdicts,
            outputs=terminal.outputs[:],  # reuse the terminal's output tensor
        )

        for n in chain:
            if n.name in dag_model.nodes:
                del dag_model.nodes[n.name]
        dag_model.nodes[fused.name] = fused
        return True

    # ---- Scale+bias epilogue fold into MatMul (attention QK^T * scale + mask) ----
    # A FusedElemwise whose register program is exactly
    #   op0: MUL(reg[MatMul_out], scalar)   -> dst0
    #   op1: ADD(dst0, reg[bias_tensor])    -> reg0 (output)
    # is the post-attention-MatMul scale+mask chain. Fold the scalar into a
    # MatMul attribute `epi_scale` and the bias tensor into an appended MatMul
    # input with attribute `epi_bias=1`; the MatMul shader applies the epilogue
    # at the store. The FusedElemwise is then dead and removed.
    _EPI_MUL = 3   # OP_MUL
    _EPI_ADD = 1   # OP_ADD

    @staticmethod
    def _fe_program(fe):
        """Decode a FusedElemwise node's `ops` attribute into a list of
        (op_code, dst, a, b) words. Returns ([words], scalars_list)."""
        ops = fe.attributes.get("ops", [])
        scalars = fe.attributes.get("scalars", [])
        words = [tuple(ops[i:i + 4]) for i in range(0, len(ops), 4)]
        return words, scalars

    @staticmethod
    def match_scale_bias_into_matmul(dag_model):
        matches = []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        for fe in dag_model.nodes.values():
            if fe.op_type != "FusedElemwise":
                continue
            words, scalars = FusionOptimizer._fe_program(fe)
            if len(words) != 2:
                continue
            (oc0, dst0, a0, b0), (oc1, dst1, a1, b1) = words
            if oc0 != FusionOptimizer._EPI_MUL or oc1 != FusionOptimizer._EPI_ADD:
                continue
            # op0: a0 = leaf register (MatMul output), b0 = scalar (>=100)
            if a0 >= 100 or b0 < 100:
                continue
            if a0 >= len(fe.inputs):
                continue
            mm_name = fe.inputs[a0]["name"]
            mm_node = producer.get(mm_name)
            if mm_node is None or mm_node.op_type != "MatMul":
                continue
            sidx = b0 - 100
            if sidx >= len(scalars):
                continue
            scale_val = float(scalars[sidx])
            # op1: a1 must be op0's dst, b1 a leaf register (bias tensor, not scalar)
            if a1 != dst0:
                continue
            if b1 >= 100 or b1 >= len(fe.inputs):
                continue
            bias_name = fe.inputs[b1]["name"]
            # bias must be a real tensor, not a scalar initializer
            if bias_name in dag_model.initializers:
                arr = numpy_helper.to_array(dag_model.initializers[bias_name])
                if arr.size == 1:
                    continue
            # The MatMul must currently be a plain 2-input (A,B) MatMul: a
            # quantized weight MatMul already uses binding 4/5 for its scale
            # table, and folding an epilogue onto it would collide. The
            # attention QK^T is plain fp16 A/B.
            if len(mm_node.inputs) != 2:
                continue
            # FE output must be the only consumer path (single external output):
            # the FE has exactly one output and we are replacing it with the
            # MatMul, so its output name is what downstream (Softmax) reads.
            fe_out_name = fe.outputs[0]["name"] if fe.outputs else None
            fold_softmax = False
            if fe_out_name is not None:
                cs = consumers.get(fe_out_name, [])
                # Single Softmax consumer of the scaled+bias QK^T: Plan B fuses
                # the softmax into the MatMul kernel (online row reduction).
                if len(cs) == 1 and cs[0][0].op_type == "Softmax":
                    # Safety gate: the kernel reduces one row in a single
                    # workgroup, so it can only fire when N (the row length =
                    # the FE output's last dim) is STATICALLY known and within
                    # the kernel's coverage (<= 16384 cols). Attention QK^T's N
                    # is the dynamic kv_len, so this guard keeps the Softmax in
                    # place there and only folds when N is provably bounded --
                    # deleting the Softmax over a dynamic-N tensor would leave
                    # the runtime no fallback if the kernel's N gate tripped.
                    fe_shape = fe.outputs[0].get("shape")
                    n_static = (isinstance(fe_shape, list) and len(fe_shape) >= 1
                                and isinstance(fe_shape[-1], int)
                                and 0 < fe_shape[-1] <= 16384
                                # The runtime's attn_softmax kernel only fires
                                # on EVEN N (half2 row stores) — folding with a
                                # static odd N would delete the Softmax while
                                # the host silently skips the fusion, leaving
                                # raw logits where probabilities belong.
                                and fe_shape[-1] % 2 == 0)
                    fold_softmax = n_static
            matches.append({
                "fe": fe,
                "matmul": mm_node,
                "scale": scale_val,
                "bias_input": fe.inputs[b1],
                "fold_softmax": fold_softmax,
            })
        if matches:
            print(f"[fuse_scale_bias_into_matmul] {len(matches)} "
                  f"MatMul*scale+bias epilogue patterns")
        return matches

    @staticmethod
    def fold_scale_bias_into_matmul(dag_model, match) -> bool:
        mm = match["matmul"]
        fe = match["fe"]
        scale = match["scale"]
        bias_input = match["bias_input"]
        fold_softmax = match.get("fold_softmax", False)

        # Append the bias as a third input and mark the epilogue in attributes.
        new_attrs = dict(mm.attributes)
        new_attrs["epi_scale"] = scale
        new_attrs["epi_bias"] = 1
        new_inputs = list(mm.inputs) + [dict(bias_input)]

        # The MatMul output is the FE's output (so the downstream consumer of
        # scale+bias, normally Softmax, still resolves).
        out_name = fe.outputs[0]["name"]
        out_shape = fe.outputs[0].get("shape") if fe.outputs else None
        out_dtype = fe.outputs[0].get("dtype") if fe.outputs else None

        softmax_node = None
        if fold_softmax:
            # Plan B: the single Softmax consumer is folded into the MatMul
            # kernel (attn_softmax=1 → online row reduction). The MatMul now
            # produces the Softmax's output tensor name so the ·V MatMul reads
            # the normalized attention probabilities directly.
            cs = FusionOptimizer.get_producer_consumer_from_dag(dag_model)[1]
            consumers_of_fe = cs.get(out_name, [])
            if len(consumers_of_fe) == 1 and \
                    consumers_of_fe[0][0].op_type == "Softmax":
                softmax_node = consumers_of_fe[0][0]
                new_attrs["attn_softmax"] = 1
                if softmax_node.outputs:
                    out_name = softmax_node.outputs[0]["name"]
                    out_shape = softmax_node.outputs[0].get("shape", out_shape)
                    out_dtype = softmax_node.outputs[0].get("dtype", out_dtype)

        fused = Node(
            op_type="MatMul",
            name=mm.name,  # keep the MatMul name; its output tensor is the FE's
            attributes=new_attrs,
            inputs=new_inputs,
            outputs=[{
                "name": out_name,
                **({"shape": out_shape} if out_shape is not None else {}),
                **({"dtype": out_dtype} if out_dtype is not None else {}),
            }],
        )
        del dag_model.nodes[mm.name]
        if fe.name in dag_model.nodes:
            del dag_model.nodes[fe.name]
        if softmax_node is not None and softmax_node.name in dag_model.nodes:
            del dag_model.nodes[softmax_node.name]
        dag_model.nodes[fused.name] = fused
        return True

    # --------------------------------- logits: last position only (opt-in)
    #
    # A greedy loop reads exactly one row of the LM head's output, the last
    # one; every other row is computed and thrown away. `logits` has no
    # in-graph consumer at all — the runtime hands it straight to the driver —
    # so on the L=1860 prefill that waste is the whole of /lm_head/MatMul's
    # 2505 ms (14% of the round, linear in M: S=15 costs 26.6 ms and S=1860
    # costs 2505 ms on the same 622 MB of weights), and the discarded
    # [1,L,151936] fp16 buffer is 1.13 GB — the allocation that fails first on
    # a small iGPU, long before anything else does.
    #
    # The fix needs no kernel work: a Slice on the LM head's activation input,
    # so the MatMul only ever sees one row and runs with M=1. `starts=[-1]` is
    # ONNX's last-element slice and SliceCalc resolves it against the live seq
    # dim, so nothing about a prompt length is baked in.
    #
    # It changes what a graph OUTPUT means — row L-1 only — so a caller that
    # wants all L rows (perplexity, prompt logprobs, an ORT-diffing driver)
    # must keep getting them, and "this caller only wants the last row" is not
    # something the graph can show. Two ways to say it, and one way not to:
    #
    #   * declared — the model-level metadata prop `vkop_logits_last_row:<out>`
    #     (carrier) or the conversion-time env var VKOP_LOGITS_LAST_ROW
    #     (bridge for an .onnx that cannot be re-exported). See converter.py.
    #   * self-described — the graph already contains the last-row Slice. Then
    #     no declaration is needed at all: the export said which rows it wants,
    #     and a Slice commutes with a MatMul (rows are independent — no
    #     reduction crosses them), so pushing it in front is a plain peephole:
    #
    #         Slice(MatMul(a, B), last, axis=k) == MatMul(Slice(a, last, axis=k), B)
    #
    # Silence (neither form present) leaves the graph exactly as exported.
    @staticmethod
    def _const_scalar_ints(dag_model, producer, node, indices):
        """The listed inputs of `node` as Python ints, or None if any is not a
        constant scalar (an initializer or a Constant node)."""
        out = []
        for i in indices:
            if i >= len(node.inputs):
                return None
            arr = FusionOptimizer._guard_const_array(
                node.inputs[i]["name"], dag_model, producer)
            if arr is None or arr.size != 1:
                return None
            out.append(int(arr.flatten()[0]))
        return out

    @staticmethod
    def _is_last_row_slice(dag_model, producer, node, axis, rank):
        """Is `node` a Slice(x, starts=[-1], ends=[to the end], axes=[axis])
        with a unit step — i.e. ONNX's "last element along axis"?"""
        if node.op_type != "Slice" or len(node.inputs) < 4:
            return False
        # A blank optional input is ONNX's "not supplied"; only `steps` may be
        # omitted, and an omitted step is 1.
        if len(node.inputs) >= 5 and node.inputs[4]["name"]:
            steps = FusionOptimizer._const_scalar_ints(
                dag_model, producer, node, [4])
            if steps is None or steps[0] != 1:
                return False
        vals = FusionOptimizer._const_scalar_ints(
            dag_model, producer, node, [1, 2, 3])
        if vals is None:
            return False
        start, end, ax = vals
        if ax < 0:
            ax += rank
        return start == -1 and end >= _LAST_ROW_END_MIN and ax == axis

    @staticmethod
    def match_logits_last_row(dag_model):
        wanted = getattr(dag_model, "logits_last_row", ())
        wildcard = "*" in wanted
        graph_outputs = {o["name"]: o for o in getattr(dag_model, "outputs", [])}
        if not graph_outputs:
            return []
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        matches = []
        for node in dag_model.nodes.values():
            if node.op_type != "MatMul" or len(node.inputs) < 2:
                continue
            if len(node.outputs) != 1:
                continue
            a = node.inputs[0]
            b_shape = node.inputs[1].get("shape") or []
            if b_shape and len(b_shape) != 2:
                continue
            # Idempotence: the multi-round loop re-runs every matcher, and a
            # second Slice in front of the same MatMul would cut the row out
            # of a tensor that is already one row.
            prev = producer.get(a["name"])
            if prev is not None and prev.op_type == "Slice":
                continue
            raw = node.outputs[0]

            # (A) declared: the MatMul's own output IS the named graph output.
            target = graph_outputs.get(raw["name"])
            if target is not None and (wildcard or raw["name"] in wanted):
                dims = target.get("shape") or []
                if len(dims) >= 3:
                    matches.append({
                        "kind": "declared",
                        "node": node,
                        "a": a,
                        "out": target,
                        "node_out": raw,
                        "axis": len(dims) - 2,
                    })
                continue

            # (B) self-described: MatMul -> Slice(last row) -> graph output.
            # Nothing has to be declared — the Slice IS the declaration. Only a
            # graph output's tail is taken, so the fold can never start walking
            # the Slice back through the operators behind this MatMul (a Slice
            # pushed through e.g. a softmax would be wrong: the rows there are
            # not independent).
            if raw["name"] in graph_outputs:
                continue  # a MatMul with two graph outputs is not this pattern
            consumers_of_raw = consumers.get(raw["name"], [])
            if len(consumers_of_raw) != 1:
                continue
            sl = consumers_of_raw[0][0]
            if sl.op_type != "Slice" or len(sl.outputs) != 1:
                continue
            target = graph_outputs.get(sl.outputs[0]["name"])
            # Only a graph output's tail: `logits` has no consumer, so nothing
            # downstream can depend on the pre-slice shape.
            if target is None:
                continue
            dims = target.get("shape") or []
            if len(dims) < 3:
                continue
            if not FusionOptimizer._is_last_row_slice(
                    dag_model, producer, sl, len(dims) - 2, len(dims)):
                continue
            matches.append({
                "kind": "self",
                "node": node,
                "a": a,
                "out": target,
                "node_out": raw,
                "slice": sl,
                "axis": len(dims) - 2,
            })
        return matches

    @staticmethod
    def fold_logits_last_row(dag_model, match) -> bool:
        """Put a Slice(activation, last row) in front of the LM head MatMul and
        shrink the graph output to match. The MatMul node itself is only
        rewired — no kernel, no attribute, nothing the runtime has to know.
        When the graph already carried the Slice (match['kind'] == 'self') it
        is the same rewrite seen from the other side: the Slice moves in front
        and the MatMul takes over the tensor name downstream was reading."""
        node = match["node"]
        axis = match["axis"]
        embedded = match.get("slice")
        max64 = np.iinfo(np.int64).max

        taken = {o["name"] for n in dag_model.nodes.values() for o in n.outputs}
        taken.update(dag_model.initializers)
        base = f"{node.name}__lastrow"
        k = 0
        while base in taken:
            k += 1
            base = f"{node.name}__lastrow_{k}"

        if embedded is not None:
            # The bounds are already exactly right, so the existing Slice keeps
            # them; it only changes which side of the MatMul it is on.
            bound_inputs = list(embedded.inputs[1:])
            dag_model.nodes.pop(embedded.name, None)
        else:
            for suffix, axis_value in (("starts", -1), ("ends", max64),
                                       ("axes", axis)):
                init_name = f"{base}_{suffix}"
                dag_model.initializers[init_name] = numpy_helper.from_array(
                    np.array([axis_value], dtype=np.int64), init_name
                )
            bound_inputs = [
                {"name": f"{base}_{suffix}", "shape": [1], "dtype": TensorProto.INT64}
                for suffix in ("starts", "ends", "axes")
            ]

        # The Slice cuts the activation, so its output is the activation's
        # shape with the seq axis collapsed. The activation's recorded shape is
        # often missing (an intermediate the exporter left out of value_info),
        # but the weight's is always there and pins the hidden dim; with
        # neither, an empty shape is the same "unknown" the parser writes for
        # a tensor it cannot find, and the Slice op resizes from the live
        # shape at execute time anyway.
        # For the self-described form the graph output is already [.., 1, ..]
        # and the write below is the no-op it looks like.
        out_shape = list(match["out"].get("shape") or [])
        out_shape[axis] = 1
        a_shape = list(match["a"].get("shape") or [])
        b_shape = list(node.inputs[1].get("shape") or [])
        if len(a_shape) == len(out_shape):
            slice_shape = list(a_shape)
            slice_shape[axis] = 1
        elif len(b_shape) == 2:
            slice_shape = list(out_shape)
            slice_shape[-1] = b_shape[0]
        else:
            slice_shape = []
        slice_out = {
            "name": base,
            "shape": slice_shape,
            "dtype": match["node_out"].get("dtype", ""),
        }

        slice_name = f"Slice_last_row_{node.name}"
        if slice_name in dag_model.nodes:
            k = 0
            while f"{slice_name}_{k}" in dag_model.nodes:
                k += 1
            slice_name = f"{slice_name}_{k}"
        slice_node = Node(
            op_type="Slice",
            name=slice_name,
            attributes={},
            inputs=[match["a"]] + bound_inputs,
            outputs=[slice_out],
        )
        # Keyed by node name, like every other node: build_dependencies
        # resolves a tensor's producer through self.nodes[node.name].
        dag_model.nodes[slice_node.name] = slice_node
        node.inputs[0] = slice_out
        # Last-position only: the graph output's seq axis becomes 1, and so
        # does the MatMul's own recorded view (same tensor at runtime).
        for entry in (match["out"], match["node_out"]):
            entry["shape"] = list(out_shape)
        if embedded is not None:
            # The MatMul now writes what downstream was already reading; the
            # Slice's old output tensor disappears with its node.
            match["node_out"]["name"] = embedded.outputs[0]["name"]

        print(
            f"Kept only the last position of '{match['out']['name']}' "
            f"(axis {axis}) via '{base}'"
        )
        return True

    @staticmethod
    def match_prune_and_materialize(dag_model):
        """DCE + 常量物化的占位匹配器：单次执行（见 fold），返回单元素列表。"""
        if getattr(dag_model, "_prune_materialize_done", False):
            return []
        return [{"node": None}]

    @staticmethod
    def fold_prune_and_materialize(dag_model, match) -> bool:
        """把剪枝与物化委托给 DAG 自身；无脏活可做时返回 False（终止多轮循环）。"""
        before = len(dag_model.nodes)
        dag_model.prune_dead_and_materialize_constants()
        return len(dag_model.nodes) != before


class InitializerMerger:
    """Class for merging and manipulating initializers."""

    @staticmethod
    def merge_initializers(dag_model):
        """
        Merge batch normalization parameters into a single tensor [4, N]
        where N is the number of channels.

        Layout:
        Row 0: scale/weight (default: 1.0)
        Row 1: bias (default: 0.0)
        Row 2: mean (required)
        Row 3: variance (required)

        This modifies the dag_model by:
        1. Finding batch normalization nodes
        2. Merging their 4 input parameters into one
        3. Updating the nodes and initializers accordingly
        """

        # Find all batch normalization nodes
        bn_nodes = []
        for node_name, node in dag_model.nodes.items():
            if node.op_type == "BatchNormalization":
                bn_nodes.append((node_name, node))

        # Keep track of which initializers have been merged
        merged_initializers = set()
        merged_count = 0

        for node_name, node in bn_nodes:
            # BatchNormalization typically has 5 inputs:
            # input, scale, bias, mean, variance
            if len(node.inputs) < 5:
                print(f"Warning: BatchNormalization node {node.name} has less than 5 inputs")
                continue

            # Get the names of the parameters
            # input[0] is the actual input data
            # inputs[1-4] are scale, bias, mean, variance respectively
            input_data = node.inputs[0]  # input data
            scale_name = node.inputs[1]["name"]  # scale/weight
            bias_name = node.inputs[2]["name"]  # bias
            mean_name = node.inputs[3]["name"]  # mean
            var_name = node.inputs[4]["name"]  # variance

            # Mean and variance are required. (This used to `continue` from
            # the inner loop over the two names, which skipped nothing: the
            # missing name then raised KeyError below and was reported as a
            # generic processing error.)
            missing = [p for p in (mean_name, var_name)
                       if p not in dag_model.initializers]
            if missing:
                for param_name in missing:
                    print(f"Error: Required parameter {param_name} not found in initializers")
                continue

            # Get the parameter arrays
            try:
                mean_array = numpy_helper.to_array(dag_model.initializers[mean_name])
                var_array = numpy_helper.to_array(dag_model.initializers[var_name])

                # Validate that mean and variance have the same shape
                if mean_array.shape != var_array.shape:
                    print(
                        f"Error: Mean {mean_array.shape} and variance {var_array.shape} have different shapes"
                    )
                    continue

                # Handle optional parameters with defaults
                if scale_name in dag_model.initializers:
                    scale_array = numpy_helper.to_array(dag_model.initializers[scale_name])
                else:
                    scale_array = np.ones_like(mean_array, dtype=mean_array.dtype)

                if bias_name in dag_model.initializers:
                    bias_array = numpy_helper.to_array(dag_model.initializers[bias_name])
                else:
                    bias_array = np.zeros_like(mean_array, dtype=mean_array.dtype)

                # where N is the number of elements in each parameter
                N = mean_array.size
                padded_N = ((N + 3) // 4) * 4

                def padded(a, fill):
                    flat = np.asarray(a, dtype=mean_array.dtype).reshape(-1)[:N]
                    return np.pad(flat, (0, padded_N - flat.size),
                                  constant_values=fill)

                # Interleaved layout the C++ kernel reads: per group of 4
                # channels, 4 vec4s = scale, bias, mean, variance; channels
                # past N take the identity defaults (1, 0, 0, 1).
                rows = np.stack([padded(scale_array, 1.0),
                                 padded(bias_array, 0.0),
                                 padded(mean_array, 0.0),
                                 padded(var_array, 1.0)])
                merged_data = np.ascontiguousarray(
                    rows.reshape(4, padded_N // 4, 4).transpose(1, 0, 2)
                ).reshape(-1)
                # Create a new initializer name
                merged_name = f"{node.name}_bn_params"

                # Convert back to ONNX tensor
                merged_tensor = numpy_helper.from_array(merged_data, merged_name)

                # Add the merged tensor to initializers
                dag_model.initializers[merged_name] = merged_tensor

                # Update the node to use the merged parameter
                # Change inputs from 5 to 2: [input, merged_params]
                new_inputs = [
                    input_data,  # Original input data (index 0)
                    {"name": merged_name, "shape": [4 * padded_N]},  # Merged parameters
                ]

                node.inputs = new_inputs

                # Candidates for removal (dropped below only if unused)
                merged_initializers.update([scale_name, bias_name, mean_name, var_name])
                merged_count += 1

                print(
                    f"Merged batchnorm for {node.name}: "
                    f"scale({scale_name}), bias({bias_name}), mean({mean_name}), var({var_name}) "
                    f"-> merged({merged_name})"
                )

            except Exception as e:
                print(f"Error processing BatchNormalization node {node.name}: {e}")
                continue

        # Remove the original individual initializers, but only those no
        # remaining node still reads (two BN nodes, or a BN and another op,
        # can share a parameter tensor).
        still_read = set()
        for other in dag_model.nodes.values():
            for inp in other.inputs:
                name = inp.get("name") if isinstance(inp, dict) else inp
                if name in merged_initializers:
                    still_read.add(name)
        removed = 0
        for initializer_name in merged_initializers - still_read:
            if initializer_name in dag_model.initializers:
                del dag_model.initializers[initializer_name]
                removed += 1

        print(
            f"Merged {merged_count} of {len(bn_nodes)} BatchNormalization nodes, "
            f"removed {removed} initializers"
        )

    @staticmethod
    def convert_flat_to_reshape(dag_model):
        """
        Convert Flat nodes to Reshape nodes with explicit shapes.

        Flatten operation flattens the input tensor into a 2D tensor, keeping dimensions
        up to axis-1 and flattening the rest into the second dimension.
        """
        nodes_to_update = []

        for node_name, node in dag_model.nodes.items():
            if node.op_type == "Flatten":
                # Get input shape
                if len(node.inputs) > 0 and len(node.inputs[0]["shape"]) > 0:
                    input_shape = node.inputs[0]["shape"]
                    print(f"Flatten node {node.name} input shape: {input_shape}")

                    # Get axis attribute (default is 1 according to ONNX spec)
                    axis = node.attributes.get("axis", 1)

                    # Calculate output shape for flatten:
                    # First part: product of dimensions from 0 to axis-1
                    # Second part: product of dimensions from axis to end
                    if axis == 0:
                        first_part = 1
                    else:
                        first_part = 1
                        for i in range(axis):
                            first_part *= input_shape[i]

                    second_part = 1
                    for i in range(axis, len(input_shape)):
                        second_part *= input_shape[i]

                    output_shape = [first_part, second_part]

                    # Create new reshape node
                    reshape_node = Node(
                        op_type="Reshape",
                        name=node.name,
                        attributes={},
                        inputs=node.inputs[:],  # Copy original inputs
                        outputs=node.outputs[:],  # Copy original outputs
                    )

                    # Add shape tensor as second input
                    shape_tensor_name = node.name + "_shape"
                    shape_tensor = np.array(output_shape, dtype=np.int64)
                    shape_initializer = numpy_helper.from_array(shape_tensor, shape_tensor_name)
                    dag_model.initializers[shape_tensor_name] = shape_initializer

                    # Add the shape tensor as the second input to reshape
                    reshape_node.inputs.append(
                        {"name": shape_tensor_name, "shape": list(shape_tensor.shape)}
                    )

                    nodes_to_update.append((node_name, reshape_node))
                    print(
                        f"Converted Flatten node '{node.name}' to Reshape with shape {output_shape} (axis={axis})"
                    )
                else:
                    # If we can't determine the shape, keep the original node
                    print(
                        f"Warning: Could not convert Flatten node '{node.name}' - missing shape info"
                    )

        # Apply updates
        for old_name, new_node in nodes_to_update:
            del dag_model.nodes[old_name]
            dag_model.nodes[new_node.name] = new_node

    @staticmethod
    def remove_redundant_reshape(dag_model):
        """
        Remove redundant reshape nodes where input and output shapes are the same.
        Updates connections so that the reshape's input becomes the next node's input.
        Also cleans up unused initializers.
        """
        # Build mapping of output names to producing nodes
        producer = {}
        for node in dag_model.nodes.values():
            for out in node.outputs:
                producer[out["name"]] = node

        # Track which nodes to remove
        to_remove = []
        # Map from reshape output names to their input names
        reshape_remap = {}
        # Track initializers used by redundant reshapes
        redundant_initializer_names = set()

        # First pass: identify redundant reshapes and build remapping
        for node_name, node in dag_model.nodes.items():
            if node.op_type == "Reshape":
                # Check if input and output shapes are the same
                if (
                    len(node.inputs) >= 1
                    and len(node.outputs) >= 1
                    and node.inputs[0]["shape"] == node.outputs[0]["shape"]
                ):

                    # This is a redundant reshape node
                    input_name = node.inputs[0]["name"]
                    output_name = node.outputs[0]["name"]

                    # Record the mapping for remapping
                    reshape_remap[output_name] = input_name
                    # Mark this reshape node for removal
                    to_remove.append(node_name)

                    # Collect initializers used by this reshape node (typically the shape tensor)
                    for inp in node.inputs[
                        1:
                    ]:  # Skip the first input (data), consider the shape input
                        if inp["name"] in dag_model.initializers:
                            redundant_initializer_names.add(inp["name"])

                    print(f"Identified redundant Reshape node: {node.name}")

        # Check if the collected initializers are used by any other nodes
        # If not, they should be removed
        initializers_to_remove = set()
        if redundant_initializer_names:
            # Build a set of all tensor names used by all nodes (except the ones we're removing)
            used_tensors = set()
            for node_name, node in dag_model.nodes.items():
                if node_name not in to_remove:  # Skip nodes we're going to remove
                    for inp in node.inputs:
                        used_tensors.add(inp["name"])
                    for out in node.outputs:
                        used_tensors.add(out["name"])

            # Check if any of our redundant initializers are actually used elsewhere
            for initializer_name in redundant_initializer_names:
                if initializer_name not in used_tensors:
                    initializers_to_remove.add(initializer_name)

        # Second pass: update all nodes that reference the removed reshape outputs
        for node in dag_model.nodes.values():
            if node.name in to_remove:
                continue  # Skip the nodes we're removing

            # Update inputs that reference removed reshape outputs
            for inp in node.inputs:
                if inp["name"] in reshape_remap:
                    old_name = inp["name"]
                    inp["name"] = reshape_remap[old_name]
                    # Also update the shape if needed (should be the same)
                    # Find the source node/input to get the correct shape
                    print(f"Remapped input {old_name} to {inp['name']} in node {node.name}")

        # Remove the marked nodes
        if to_remove:
            for node_name in to_remove:
                if node_name in dag_model.nodes:
                    del dag_model.nodes[node_name]
            print(f"Removed {len(to_remove)} redundant reshape nodes")

        # Remove unused initializers
        if initializers_to_remove:
            for initializer_name in initializers_to_remove:
                if initializer_name in dag_model.initializers:
                    del dag_model.initializers[initializer_name]
            print(
                f"Removed {len(initializers_to_remove)} unused initializers: {initializers_to_remove}"
            )

    @staticmethod
    def move_input_tensor_to_attr(dag_model):
        """
        将一些算子input中包含的仅rank长度的tensor转换为attribute。
        比如resize算子中的scales、sizes, pad算子中的pads等, 这些都是小型一维张量，
        对于这类tensor可以直接转为attribute, 同时将node inputs中对应tensor置为空,
        对应的initializer也删除.
        """
        initializers_to_remove = set()

        SPECIAL_OPS = {
            "Resize": [(2, "scales"), (3, "sizes")],  # inputs[2]=scales, inputs[3]=sizes
            "Pad": [(1, "pads")],  # inputs[1]=pads
            # 'Slice': [(1, 'starts'), (2, 'ends'), (3, 'axes'), (4, 'steps')],  # 多个参数
        }

        for node in dag_model.nodes.values():
            op_type = node.op_type
            if op_type not in SPECIAL_OPS:
                continue

            target_inputs = SPECIAL_OPS[op_type]

            for idx, attr_name in target_inputs:
                if idx >= len(node.inputs):
                    continue

                input_tensor = node.inputs[idx]
                tensor_name = input_tensor["name"]
                print("Checking input tensor: ", tensor_name)

                if not tensor_name or tensor_name not in dag_model.initializers:
                    continue

                initializer = dag_model.initializers[tensor_name]

                # 检查是否为一维数组且长度较短（通常是rank长度，一般不超过8）
                if len(initializer.dims) == 1 and 0 < initializer.dims[0] <= 8:
                    tensor_data = numpy_helper.to_array(initializer)

                    if not hasattr(node, "attributes") or node.attributes is None:
                        node.attributes = {}

                    if tensor_data.dtype in [np.float32, np.float64]:
                        node.attributes[attr_name] = tensor_data.tolist()
                    elif tensor_data.dtype in [np.int32, np.int64]:
                        node.attributes[attr_name] = tensor_data.tolist()
                    else:
                        node.attributes[attr_name] = tensor_data.tolist()

                    del node.inputs[idx]

                    initializers_to_remove.add(tensor_name)
            print(node)

        for initializer_name in initializers_to_remove:
            if initializer_name in dag_model.initializers:
                del dag_model.initializers[initializer_name]

        print(f"Converted {len(initializers_to_remove)} tensor inputs to attributes")


# The ONNX element types a 4-bit weight-only payload can carry. INT4 is the
# signed nibble, UINT4 is the storage for nf4 (its meaning rides vkop_dtype
# metadata) and float4e2m1fn is NVFP4's E2M1 code. `_validate_folded_weights`
# asks whether a folded MatMul's weight is one of these, which is a property of
# the payload the converter emitted, not of any one quantizer.
_FOUR_BIT_KINDS = (onnx.TensorProto.INT4, onnx.TensorProto.UINT4,
                   onnx.TensorProto.FLOAT4E2M1)


class Quantizer:
    """Class for quantizing model weights."""

    @staticmethod
    def quantize_to_fp16_selective(dag_model, target_backend="buffer"):
        """
        Selectively quantize model weights to FP16 based on operator type and parameter sensitivity.

        This function converts only appropriate FP32 initializers to FP16, considering:
        1. Which operator uses the initializer
        2. What role the initializer plays (weights vs. batch norm parameters)
        3. Sensitivity of different parameter types to quantization
        4. Whether the consuming op actually RUNS in fp16 (see the dtype note
           below — a weight whose op runs fp32 must stay fp32)

        Generally safe to convert:
        - Convolution weights
        - Gemm/Linear weights
        - Recurrent weights

        Usually NOT safe to convert:
        - BatchNorm parameters (scale, bias, mean, var)
        - Small embedding tables
        - Weights of an op the runtime will run with its fp32 shader

        `target_backend` mirrors the driver's `set_backend_buffer()`: the dtype
        the file declares for a tensor is what the runtime actually holds only
        on the buffer (SSBO) backend. The legacy image backend forces fp16
        input images regardless of the declaration, so there the declared dtype
        says nothing and the guard below is skipped.

        On the -q path this runs AFTER fp16_graph.GraphFp16.apply, which is the
        pass that turns an FP32 export into an FP16 artifact by rewriting the
        activations' declarations together with their weights' bytes. What is
        left for this pass is the export that already declares FP16 activations
        and ships its weights FP32, and the weights of any FP32 island the
        domain pass had to leave wide.
        """
        print("Selectively quantizing model to FP16...")

        converted_count = 0
        skipped_count = 0
        # True when at least one FLOAT weight was refused because the op that
        # reads it runs an fp32 shader. Only that verdict makes a zero-conversion
        # run mean "this graph is fp32 through and through"; the other reasons
        # (bn params, small tensors) refuse selectively and leave a real fp16
        # model behind.
        saw_fp32_shader_refusal = False
        # Weights the FP16 domain pass already stored as halves, counted before
        # the loop below can add more. A zero-conversion census next to a pile of
        # FP16 payloads is not "the FP32 model under a different name" -- it is a
        # graph that is already FP16 apart from an island that has to stay wide.
        already_fp16 = sum(1 for init in dag_model.initializers.values()
                           if init.data_type == onnx.TensorProto.FLOAT16)
        fp32_cast_outputs = set()  # lazily filled (see precision_tracking branch)

        # Build mapping from initializer names to their consumers
        initializer_consumers = defaultdict(list)
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                initializer_consumers[inp["name"]].append(node)

        # fp32-domain tensor set: Cast(to=1) outputs propagate through the
        # RMSNorm chain (Pow/ReduceMean/Add/Sqrt/Div/Mul) — every tensor fed
        # by a fp32-domain producer along that chain is itself fp32-domain.
        # A scalar Constant whose consumer's sibling data input is fp32-domain
        # must STAY fp32 (the runtime picks the shader by the data input's
        # dtype, so a fp32 op reading a fp16 scalar SSBO gets garbage).
        _FP32_PROPAGATING = {
            "Pow", "Add", "Sub", "Mul", "Div", "Sqrt", "Exp", "Log",
            "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin",
            # fusion's match_reduce_ops renames ReduceMean/ReduceSum/... to a
            # unified "Reduce" op, so the propagated tensor's producer.op_type
            # is "Reduce" by the time quantize runs. Include it or the RMSNorm
            # chain breaks at ReduceMean and eps/one get mis-quantized to fp16.
            "Reduce",
            "Sigmoid", "Tanh", "Gelu", "Erf", "Neg", "Sin", "Cos",
        }
        tensor_producer = {}
        for node in dag_model.nodes.values():
            for o in node.outputs:
                tensor_producer[o["name"]] = node
        # Seed: Cast(to=1) outputs.
        for node in dag_model.nodes.values():
            if node.op_type == "Cast":
                _to = node.attributes.get("to")
                if _to is not None and int(_to) == 1:
                    for o in node.outputs:
                        fp32_cast_outputs.add(o["name"])
        # Seed: Cos/Sin outputs. The rotary-emb cos/sin chain
        # (inv_freq[fp32] -> Expand -> MatMul(positions) -> ... -> Cos/Sin ->
        # Mul(scalar) -> Cast(to=10)) runs entirely in fp32, but unlike the
        # RMSNorm chain it is NOT introduced by a Cast(to=1) — it starts from
        # fp32 initializers/constants — so the fp32-domain propagation above
        # never reaches it. Without this seed, the scalar multipliers
        # (Constant 1.0 next to Cos/Sin) get quantized to fp16, and the fp32
        # Mul reads the fp16 scalar SSBO as fp32 -> cos*1 == 0 -> RoPE zeros
        # q,k -> attention output is all-zero everywhere.
        for node in dag_model.nodes.values():
            if node.op_type in ("Cos", "Sin"):
                for o in node.outputs:
                    fp32_cast_outputs.add(o["name"])
        # Propagate to fixed point.
        changed = True
        while changed:
            changed = False
            for tname, producer in tensor_producer.items():
                if tname in fp32_cast_outputs:
                    continue
                if producer.op_type not in _FP32_PROPAGATING:
                    continue
                if any(inp["name"] in fp32_cast_outputs for inp in producer.inputs):
                    fp32_cast_outputs.add(tname)
                    changed = True


        # Data types that should remain unchanged
        preserve_types = {
            onnx.TensorProto.UINT8,
            onnx.TensorProto.INT8,
            onnx.TensorProto.UINT16,
            onnx.TensorProto.INT16,
            onnx.TensorProto.INT32,
            onnx.TensorProto.INT64,
            onnx.TensorProto.UINT32,
            onnx.TensorProto.UINT64,
            onnx.TensorProto.BOOL,
        }

        # Operators whose weights are usually safe to quantize
        safe_weight_operators = {"Conv", "Gemm", "MatMul", "ConvTranspose", "LSTM", "GRU", "RNN"}

        # Elementwise / reduce / activation ops whose float scalars/vectors
        # MUST track the model precision: in an fp16 model the runtime binds
        # these initializers straight to an fp16 SSBO shader (Pow/Add/Div/
        # Mul/Sqrt/Reduce/...). If the initializer is left as float32, the
        # fp16 shader reads the float32 bit pattern via unpackHalf2x16 and
        # gets garbage (e.g. float32 2.0 == 0x40000000 -> low half 0x0000 ==
        # 0.0), so Pow(x, 2) becomes Pow(x, 0) == 1 and RMSNorm collapses.
        # These small float Constants have to be quantized with the model.
        precision_tracking_operators = {
            "Pow", "Add", "Sub", "Mul", "Div", "Sqrt", "Exp", "Log",
            "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "Softmax",
            "LayerNormalization", "Sigmoid", "Tanh", "Gelu", "Erf",
        }

        # Parameters that are usually sensitive to FP16 quantization
        sensitive_parameters = {"BatchNormalization"}

        # The shader dtype of an op is decided by its DATA input, not by its
        # weight: core/runtime.cpp propagates the dtype along the data flow
        # (`node_inputs[0]->dtype() == uint16_t` -> fp16, `== float` -> fp32)
        # and only falls back to precision_ when no input is typed. The weight
        # is then bound to that same shader, so a weight stored in the wrong
        # dtype is not an accuracy loss — a fp32 Conv/MatMul shader reading a
        # fp16 buffer walks past the end of a half-length operand and the whole
        # graph is silently wrong.
        #
        # The file's declaration is the signal: the parser records each node
        # input's ONNX elem_type (shape_inference in optimize_model fills it in
        # for every intermediate), so a data input declared FLOAT means the
        # runtime holds fp32 bytes there. Only an explicit float32 blocks the
        # downcast — an input with no recorded dtype follows precision_ at
        # runtime, i.e. stays fp16.
        #
        # Caught by this on llm.onnx: mrope_static.M is the model's only FLOAT
        # initializer, and its consumer /mrope_static/MatMul reads
        # /mrope_static/Transpose_output_0 — a Cast(to=float) chain, genuinely
        # fp32. Storing M as fp16 left the node declaring float32 x float32
        # while the table was 384 bytes for a 768-byte operand, corrupting
        # every position after 0 of the whole prefill.
        fp32_elem_types = {onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE}

        def consumer_runs_fp32(node, name):
            """True when a non-initializer data input of `node` is fp32.

            Skipping the initializers leaves the op's data operand (x in
            MatMul(x, W) / Gemm(x, W, B)); an op all of whose inputs are
            initializers has no data flow to read the dtype from.
            """
            for inp in node.inputs:
                if inp["name"] == name or inp["name"] in dag_model.initializers:
                    continue
                if inp.get("dtype") in fp32_elem_types:
                    return True
            return False

        deferred_names = getattr(dag_model, 'deferred_weights', {})
        for name, initializer in dag_model.initializers.items():
            if name in deferred_names:
                # Left in its source file. weight_stream rewrites its bytes
                # on the way into the trailer (an fp16 downcast, or a byte
                # format's payload) and announces the payload dtype in the
                # side table; retyping it here would demand bytes it does
                # not have and turn a byte payload's FLOAT placeholder
                # into fp16.
                print(f"[fp16] '{name}' is streamed; its payload dtype is "
                      f"decided at write time")
                skipped_count += 1
                continue
            # Skip non-FP32 tensors
            if initializer.data_type != onnx.TensorProto.FLOAT:
                if initializer.data_type in preserve_types:
                    print(
                        f"Preserving {onnx.TensorProto.DataType.Name(initializer.data_type)} tensor '{name}'"
                    )
                elif initializer.data_type == onnx.TensorProto.FLOAT16:
                    print(f"Skipping already FP16 tensor '{name}'")
                else:
                    data_type_name = (
                        onnx.TensorProto.DataType.Name(initializer.data_type)
                        if initializer.data_type <= 16
                        else "UNKNOWN"
                    )
                    print(
                        f"Preserving {data_type_name} tensor '{name}' (type: {initializer.data_type})"
                    )
                skipped_count += 1
                continue

            # Check who consumes this initializer
            consumers = initializer_consumers.get(name, [])
            consumer_ops = {node.op_type for node in consumers}

            # Determine if this initializer should be quantized
            should_quantize = False
            reason = ""

            arr = numpy_helper.to_array(initializer)
            if any(op in safe_weight_operators for op in consumer_ops):
                # This initializer is consumed by operators known to be safe
                # for FP16 — but only if the op really runs fp16. An op whose
                # data input is fp32 keeps its fp32 shader (see the dtype note
                # above), and the weight has to be stored the way that shader
                # reads it.
                if target_backend == "buffer" and any(
                    consumer_runs_fp32(c, name) for c in consumers
                ):
                    should_quantize = False
                    reason = f"fp32 data input to {consumer_ops} (fp32 shader)"
                    saw_fp32_shader_refusal = True
                else:
                    should_quantize = True
                    reason = f"consumed by safe operators {consumer_ops}"
            elif not consumers:
                # Orphaned initializer - better to preserve
                should_quantize = False
                reason = "no consumers"
            elif any(op in sensitive_parameters for op in consumer_ops):
                # Consumed by sensitive operators like BatchNormalization
                should_quantize = False
                reason = f"consumed by sensitive operators {consumer_ops}"
            elif consumer_ops and consumer_ops.issubset(precision_tracking_operators):
                # Small float scalar/vector feeding fp16-capable elementwise /
                # reduce ops. In an fp16 model the runtime reads this via an
                # fp16 SSBO shader, so the bit pattern must be float16 — see
                # the long note on precision_tracking_operators above.
                #
                # EXCEPTION 1: if every consumer's sibling (data) input is in
                # the fp32 domain (Cast-to=1 output propagated through the
                # RMSNorm chain — see fp32_cast_outputs above), the op runs fp32
                # and the scalar must STAY fp32: a fp32 shader reading a fp16
                # scalar SSBO re-introduces the unpackHalf2x16 garbage.
                all_fp32_domain = bool(consumers) and all(
                    any(inp["name"] != name and inp["name"] in fp32_cast_outputs
                        for inp in c.inputs)
                    for c in consumers)
                # EXCEPTION 2: same verdict read straight off the declared
                # dtypes — a consumer with a non-initializer input declared
                # FLOAT runs fp32 no matter how that input was produced.
                #
                # The premise above ("the runtime reads this via an fp16
                # shader") is SELF-FULFILLING when the initializer is the
                # consumer's inputs[0]: the runtime picks the shader from
                # inputs[0]->dtype(), so quantizing a leading scalar flips the
                # whole op to fp16 and the fp16 kernel then reads the genuinely
                # fp32 sibling operand as half2 garbage. EXCEPTION 1 misses
                # this whenever the fps sibling is fp32 by construction rather
                # than by a Cast(to=1) — the dynamic-grid pos_embed weight
                # `1 - dh` (Sub(Constant 1.0, Reshape(lin_dh))): lin_dh is an
                # fp32 initializer, so the sibling is fp32 with no Cast in
                # sight, the scalar went fp16, and /Sub became an fp16 op over
                # fp32 bytes — weights came out as [-26, 1.006] instead of
                # [0.077, 1] and image_features was off by max 6.3.
                runs_fp32 = target_backend == "buffer" and any(
                    consumer_runs_fp32(c, name) for c in consumers
                )
                if all_fp32_domain or runs_fp32:
                    should_quantize = False
                    reason = (
                        f"fp32-domain scalar for {consumer_ops} (sibling is fp32-domain)"
                        if all_fp32_domain
                        else f"fp32 data input to {consumer_ops} (fp32 shader)"
                    )
                    saw_fp32_shader_refusal = saw_fp32_shader_refusal or runs_fp32
                else:
                    should_quantize = True
                    reason = f"precision-tracking scalar/vector for {consumer_ops}"
            else:
                # Default behavior - check size (small tensors might be sensitive)
                should_quantize = False
                reason = f"small tensor ({arr.size} elements)"

            if should_quantize:
                # Convert to numpy array
                arr = numpy_helper.to_array(initializer)

                # Convert to FP16
                arr_fp16 = arr.astype(np.float16)

                # Convert back to ONNX tensor with FP16 data type
                fp16_initializer = numpy_helper.from_array(arr_fp16, name)

                # Update the initializer in the model
                dag_model.initializers[name] = fp16_initializer
                numeric_audit.record_roundtrip(
                    name, "fp16", arr, arr_fp16.astype(np.float32),
                    via=numeric_audit.consumer_tag(consumers))
                print(f"Converted FP32 tensor '{name}' to FP16 ({reason})")
                print(f"New shape: {fp16_initializer.dims}")
                converted_count += 1
            else:
                # The reason is computed on every path above and used to be
                # dropped: `-q fp16` on a convnet printed "Preserved 42 tensors"
                # and gave no way to see that every Conv was refused because its
                # data input is declared FLOAT -- which is exactly the decision
                # the word "selectively" promises to report.
                print(f"Preserving FP32 tensor '{name}': {reason}")
                skipped_count += 1

        print(f"Converted {converted_count} FP32 tensors to FP16")
        print(f"Preserved {skipped_count} tensors")
        if converted_count == 0 and saw_fp32_shader_refusal and not already_fp16:
            # Without this the run reads as a selective decision on a model that
            # was never eligible: the runtime takes each op's shader from its
            # DATA input, so an op whose data input is declared FLOAT keeps its
            # weight in fp32 no matter what -q fp16 was asked for. The FP16
            # domain pass exists to change that declaration along with the
            # bytes; when it could not (an op that cannot follow the declared
            # dtype, or a graph that mixes the two widths without a Cast between
            # them) this is the message that says the artifact stayed FP32.
            print("[fp16] WARNING: no weight became FP16, so this artifact is "
                  "the FP32 model under a different name. Every float weight "
                  "here feeds an op the FP16 domain pass left at FP32 -- see "
                  "the [fp16-domain] lines above for the op and why. An FP16 "
                  "weight behind an FP32 shader is a wrong model, not a "
                  "smaller one.")

    @staticmethod
    def _is_excluded(name, exclude):
        """True, with the reason printed, when --exclude-* named this weight.

        An excluded weight is PRESERVED, so the caller counts it with the gate
        rejections: converted + preserved is the weight census, and a separate
        tally would read as a third category of failure. The name is what makes
        the A/B arithmetic checkable -- this line, plus the layer the flag
        quoted, is the whole record of the mixed-precision decision.
        """
        if exclude is None or name not in exclude:
            return False
        print(f"Excluded '{name}': --exclude-* holds it at its source dtype")
        return True

    @staticmethod
    def quantize_to_int8_weight_only(dag_model, only=None, exclude=None):
        """
        Quantize model weights to INT8 using weight-only quantization.
        This function converts appropriate FP32 initializers to INT8, preserving scale information.

        For each tensor that is quantized:
        - The original FP32 weights are quantized to INT8
        - A scale tensor is created and stored as a separate initializer
        - The scale is calculated per-channel or per-tensor depending on tensor size

        Generally safe to convert:
        - Convolution weights
        - Gemm/Linear weights
        - Recurrent weights

        `exclude` is the weight set the --exclude-* flags resolved to: those
        names stay exactly as they are, with no scale appended, so their node
        keeps the wide kernel. See exclusion.py for why the flags are per node
        and not per op type.
        """
        print("Applying weight-only INT8 quantization...")

        converted_count = 0
        skipped_count = 0

        # Build mapping from initializer names to their consumers
        initializer_consumers = defaultdict(list)
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                initializer_consumers[inp["name"]].append(node)

        # Data types that should remain unchanged
        preserve_types = {
            onnx.TensorProto.UINT8,
            onnx.TensorProto.INT8,
            onnx.TensorProto.UINT16,
            onnx.TensorProto.INT16,
            onnx.TensorProto.INT32,
            onnx.TensorProto.INT64,
            onnx.TensorProto.UINT32,
            onnx.TensorProto.UINT64,
            onnx.TensorProto.BOOL,
        }

        # Operators whose weights are usually safe to quantize to INT8
        safe_weight_operators = set(Quantizer._WEIGHT_OPS["int8"])

        # Parameters that are usually sensitive to INT8 quantization
        sensitive_parameters = set(Quantizer._SENSITIVE_WEIGHT_CONSUMERS)

        # Get a list of keys to iterate over, to avoid modifying the dict during iteration
        initializers_keys = list(dag_model.initializers.keys())

        # SwiGLU-down-fold weights quantize as a SET, not one at a time. A
        # folded MatMul is [x, Wd, Wg, Wu] (fold_swiglu_down_proj) and the
        # runtime's byte path wants [x, Wd, Wg, Wu, scale] with ONE fp32 table
        # for all three per-column scales. The per-initializer path below only
        # ever sees Wd as a B operand: it would quantize Wd, append Wd's own
        # scale, and leave Wg/Wu fp16 -- a node the runtime rejects outright.
        # Every fold weight is therefore skipped here and converted as a unit
        # at the end of this pass (_quantize_down_act_weights).
        down_act_weight_names = set()
        for node in dag_model.nodes.values():
            if node.attributes.get("down_act") and len(node.inputs) >= 4:
                down_act_weight_names.update(
                    inp["name"] for inp in node.inputs[1:4])
            # The SwiGLU gate/up fold's interleaved weight stays fp16: the
            # runtime's swiglu epilogue exists only on the fp16 kernels.
            if node.attributes.get("swiglu") and len(node.inputs) >= 2:
                down_act_weight_names.add(node.inputs[1]["name"])

        for name in initializers_keys:
            if Quantizer._is_excluded(name, exclude):
                skipped_count += 1
                continue
            if only is not None and name not in only:
                continue
            if name in down_act_weight_names:
                continue
            if name in getattr(dag_model, "deferred_weights", {}):
                # Left in its source file: the scale and the payload are built
                # by weight_stream on the way into the trailer, so there is
                # nothing here to decode and nothing here to rewrite.
                continue
            initializer = dag_model.initializers[name]

            # A half weight is a quantization source, not something to skip:
            # every LLM export stores its initializers as FLOAT16, and the
            # weight-only kernels that read them are buffer (SSBO) ops — which
            # is exactly where those models run. The math below promotes to fp32
            # first, so a half weight quantizes identically to its fp32 twin.
            if initializer.data_type not in (
                onnx.TensorProto.FLOAT,
                onnx.TensorProto.FLOAT16,
            ):
                if initializer.data_type in preserve_types:
                    print(
                        f"Preserving {onnx.TensorProto.DataType.Name(initializer.data_type)} tensor '{name}'"
                    )
                else:
                    data_type_name = (
                        onnx.TensorProto.DataType.Name(initializer.data_type)
                        if initializer.data_type <= 16
                        else "UNKNOWN"
                    )
                    print(
                        f"Preserving {data_type_name} tensor '{name}' (type: {initializer.data_type})"
                    )
                skipped_count += 1
                continue

            source_dtype = onnx.TensorProto.DataType.Name(initializer.data_type)

            # Check who consumes this initializer
            consumers = initializer_consumers.get(name, [])
            consumer_ops = {node.op_type for node in consumers}

            # Gemm/MatMul weights are quantizable only as long as the kernel can
            # put every scale entry on an output column:
            #   * the tensor has to be the B operand (inputs[1]) — on the A side
            #     there is no per-column scale to index;
            #   * it has to be a plain 2-D matrix — a batched weight would need
            #     one scale vector per batch, which the shaders do not read;
            #   * all consuming nodes must agree on transB, because transB is
            #     what says whether the physical layout is [K, N] or [N, K] and
            #     therefore which axis holds the output columns.
            # Anything else stays fp32; emitting it anyway would produce a graph
            # whose only possible answer is a wrong one.
            mm_consumers = [
                node
                for node in consumers
                if node.op_type in ("Gemm", "MatMul")
            ]
            if mm_consumers:
                mm_gate = Quantizer._match_weight_only(
                    name, initializer, consumers, "int8")
                if not mm_gate["eligible"]:
                    print(
                        f"Preserving '{name}' as FP32: "
                        f"{', '.join(mm_gate['reasons'])}"
                    )
                    skipped_count += 1
                    continue

            # Determine if this initializer should be quantized
            should_quantize = False
            reason = ""

            if any(op in safe_weight_operators for op in consumer_ops):
                # This initializer is consumed by operators known to be safe for INT8 quantization
                should_quantize = True
                reason = f"consumed by safe operators {consumer_ops}"
            elif not consumers:
                # Orphaned initializer - better to preserve
                should_quantize = False
                reason = "no consumers"
            elif any(op in sensitive_parameters for op in consumer_ops):
                # Consumed by sensitive operators like BatchNormalization
                should_quantize = False
                reason = f"consumed by sensitive operators {consumer_ops}"
            else:
                # Default behavior - check size (small tensors might be sensitive)
                should_quantize = False
            # Additional check: skip bias tensors
            # Bias tensors are typically 1D and have small sizes
            arr = numpy_helper.to_array(initializer)
            if len(arr.shape) == 1:  # Common bias tensor characteristics
                # Check if it's connected to a bias input in operations like Conv, Gemm, etc.
                is_bias = False
                for node in consumers:
                    op_type = node.op_type
                    if op_type in ["Conv", "ConvTranspose"]:
                        # Check if this tensor is the bias input (usually the 3rd input for Conv, 2nd for Gemm)
                        for idx, inp in enumerate(node.inputs):
                            if inp["name"] == name:
                                # For Conv: 0=inputs, 1=weights, 2=bias
                                if (op_type == "Conv" and idx == 2) or (
                                    op_type == "ConvTranspose" and idx == 2
                                ):
                                    is_bias = True
                                    break
                if is_bias:
                    print(f"Preserving bias tensor '{name}' as FP32")
                    skipped_count += 1
                    should_quantize = False
            if should_quantize:
                # fp16 -> fp32 is lossless, so the quantization math and the
                # error metrics below see exactly what an fp32 source would give.
                # Read-only from here on (every step below builds a new
                # array), so the "original" is arr itself, not a second copy.
                arr = numpy_helper.to_array(initializer).astype(np.float32, copy=False)
                original_fp32 = arr

                # Determine quantization axis based on operator type and tensor shape
                if len(arr.shape) >= 2:
                    # The same axis the shared gate resolved, so the scale this
                    # pass stores and the scale AWQ assumes it can scale by 1/s
                    # can never disagree.
                    axis = mm_gate["axis"] if mm_consumers else \
                        Quantizer._int8_conv_axis(consumers, list(arr.shape))
                    if axis is None:
                        axis = 0
                else:
                    # For 1D or smaller tensors, use per-tensor quantization
                    axis = None

                # Perform INT8 quantization
                if axis is not None:
                    # Calculate scale per specified axis
                    amax = np.amax(np.abs(arr), axis=axis, keepdims=True)
                    scale_keepdims = amax / 127.0  # INT8 range is [-128, 127]

                    # Avoid division by zero
                    scale_keepdims = np.where(scale_keepdims == 0, 1.0, scale_keepdims)

                    arr_int8 = np.round(arr / scale_keepdims).astype(np.int8)

                    # For most operators (except LSTM/GRU), create 1D scale for storage
                    if not any(op in ["LSTM", "GRU"] for op in consumer_ops):
                        # Calculate scale per axis but flatten to 1D for storage
                        amax_1d = np.amax(np.abs(arr), axis=axis, keepdims=False)  # Flatten scale
                        scale = amax_1d / 127.0

                        # Avoid division by zero
                        scale = np.where(scale == 0, 1.0, scale)

                        # For different operator types, ensure correct shape.
                        # One entry per output channel, from the shared helper so
                        # the stored table is the one the gate promised.
                        if "Conv" in consumer_ops and len(arr.shape) == 4:
                            scale = scale.reshape(arr.shape[0])
                        elif "ConvTranspose" in consumer_ops and len(arr.shape) == 4:
                            scale = scale.reshape(arr.shape[1])
                        elif ("Gemm" in consumer_ops or "MatMul" in consumer_ops) and len(arr.shape) == 2:
                            scale = scale.reshape(Quantizer._int8_scale_shape(
                                consumers, list(arr.shape), axis))
                        else:
                            # For other cases, flatten to 1D
                            scale = scale.flatten()
                    else:
                        # For LSTM/GRU, keep the reduced scale but not the original shape
                        scale = amax_1d / 127.0
                        scale = np.where(scale == 0, 1.0, scale)
                else:
                    # For 1D or smaller tensors, use per-tensor quantization
                    amax = np.amax(np.abs(arr))
                    scale_keepdims = amax / 127.0 if amax != 0 else 1.0
                    scale = scale_keepdims  # For per-tensor, scale is scalar
                    arr_int8 = np.round(arr / scale_keepdims).astype(np.int8)

                # === 反量化: INT8 -> FP32 ===
                if axis is not None:
                    # Broadcast scale back to original shape for dequantization
                    scale_broadcast = (
                        np.expand_dims(scale, axis=axis) if np.ndim(scale) > 0 else scale
                    )
                    dequantized = arr_int8.astype(np.float32) * scale_broadcast
                else:
                    dequantized = arr_int8.astype(np.float32) * scale
                # === 计算误差指标 ===
                diff = dequantized - original_fp32
                mse = np.mean(diff**2)
                mae = np.mean(np.abs(diff))
                max_abs_error = np.max(np.abs(diff))
                # Relative error (avoid division by zero)
                rel_error = np.abs(diff) / (np.abs(original_fp32) + 1e-8)
                mean_rel_error = np.mean(rel_error)
                max_rel_error = np.max(rel_error)
                print(f"Quantized '{name}':")
                print(f"  Shape: {original_fp32.shape}")
                print(f"  Scale shape: {scale.shape if hasattr(scale, 'shape') else 'scalar'}")
                print(f"  MSE: {mse:.6e}, MAE: {mae:.6e}")
                print(f"  Max Abs Error: {max_abs_error:.6e}")
                print(f"  Mean Rel Error: {mean_rel_error:.2%}, Max Rel Error: {max_rel_error:.2%}")
                numeric_audit.record_roundtrip(
                    name, "int8", original_fp32, dequantized,
                    dead_slices=int(np.count_nonzero(np.asarray(amax) == 0)),
                    via=numeric_audit.consumer_tag(consumers))

                # Create INT8 initializer for quantized weights
                int8_initializer = numpy_helper.from_array(arr_int8.astype(np.int8), name)
                int8_initializer.data_type = onnx.TensorProto.INT8

                # Create scale initializer
                scale_name = f"{name}_scale"
                scale_initializer = numpy_helper.from_array(scale, scale_name)
                scale_initializer.data_type = onnx.TensorProto.FLOAT

                # Update the model: replace original with INT8 weights and add scale
                dag_model.initializers[name] = int8_initializer

                scale_name = f"{name}_scale"
                scale_initializer = numpy_helper.from_array(scale, scale_name)
                scale_initializer.data_type = onnx.TensorProto.FLOAT
                dag_model.initializers[scale_name] = scale_initializer

                # Add scale as input to the nodes that consume the original initializer
                for node in consumers:
                    # Add scale tensor as an additional input
                    scale_input = {
                        "name": scale_name,
                        "shape": list(scale.shape) if hasattr(scale, "shape") else [],
                    }
                    node.inputs.append(scale_input)

                print(
                    f"Converted {source_dtype} tensor '{name}' to INT8 with scale tensor '{scale_name}' ({reason})"
                )
                print(f"Original shape: {initializer.dims}, scale shape: {scale_initializer.dims}")
                converted_count += 1
            else:
                skipped_count += 1

        converted_count += Quantizer._quantize_down_act_weights(
            dag_model, only, exclude)

        print(
            f"Converted {converted_count} FP32/FP16 tensors to INT8 with scale information"
        )
        print(f"Preserved {skipped_count} tensors")
        print(f"Total initializers after quantization: {len(dag_model.initializers)}")

    # ------------------------------------------------------------------
    # Weight-only eligibility: ONE gate per format, shared by the -q
    # quantizers and by AWQ.
    #
    # Every weight-only kernel binds a scale table whose *length* is what the
    # host reads the grouping back from (ops/Matmul.hpp checks scale bytes ==
    # rows * N for the blocked formats, == N for the byte ones), and every
    # kernel indexes that table by output column. So "may this weight be
    # quantized to format F" is a property of the weight + its consumers
    # alone — not of who is asking. Keeping one copy here is what stops AWQ
    # from scaling a weight the quantizer will then refuse (an unscaled-1/s
    # model, which is a silently wrong one) or refusing a weight the
    # quantizer would have taken (a needless precision loss).
    # ------------------------------------------------------------------

    # The ops each format has a kernel for. gemm.comp and conv2d.comp decode
    # int8 and nothing else; the nibble and fp8 kernels are MatMul-only.
    _WEIGHT_OPS = {
        "int8": ("MatMul", "Gemm", "Conv", "ConvTranspose", "LSTM", "GRU",
                 "RNN"),
        # fp8 reaches Conv but not ConvTranspose/LSTM/GRU: buffer/conv2d.comp
        # decodes both grids (the same per-output-channel scale as int8), while
        # the other three still only have the int8 kernel. Listing only the ops
        # that have one keeps the gate honest -- a fp8 payload on a ConvTranspose
        # would be refused here rather than read as exponents.
        "fp8": ("MatMul", "Conv"),
        "4bit": ("MatMul",),
    }

    # Ops whose weights must stay float whatever format is asked for.
    _SENSITIVE_WEIGHT_CONSUMERS = frozenset(
        {"BatchNormalization", "LayerNormalization", "LayerNorm",
         "GroupNormalization"})

    @staticmethod
    def _gate_family(fmt: str) -> str:
        if fmt == "int8":
            return "int8"
        if fmt in ("fp8e4m3", "fp8e5m2"):
            return "fp8"
        if fmt in ("int4", "nf4", "nvfp4"):
            return "4bit"
        raise ValueError(f"unknown weight-only format: {fmt!r}")

    @staticmethod
    def _match_weight_only(name, initializer, consumers, fmt, group_size=0):
        """Can this initializer be quantized to `fmt`? The one gate.

        Returns a dict:
          eligible  bool
          reasons   list[str], empty iff eligible
          family    "int8" | "fp8" | "4bit"
          dims      list[int]   (as declared on the initializer)
          k, n      int         (only when the weight is a 2-D B operand)
          n_groups  int         (blocked families only; K / group)
          group     int         (blocked families only)
          axis      int|tuple|None  (per-column families: the output-column
                     axis the scale reduces along; None for a per-tensor 1-D
                     weight)
          transb    int|None
        """
        family = Quantizer._gate_family(fmt)
        dims = list(initializer.dims)
        out = {
            "eligible": False, "reasons": [], "family": family, "dims": dims,
            "k": 0, "n": 0, "n_groups": 0, "group": group_size, "axis": None,
            "transb": None,
        }
        reasons = out["reasons"]

        if initializer.data_type not in (onnx.TensorProto.FLOAT,
                                         onnx.TensorProto.FLOAT16):
            reasons.append("not a float weight")
            return out
        if not consumers:
            reasons.append("no consumers")
            return out

        op_types = {node.op_type for node in consumers}
        allowed = Quantizer._WEIGHT_OPS[family]
        if not op_types <= set(allowed):
            reasons.append(
                f"consumed by {sorted(op_types)} — only {sorted(allowed)} "
                f"have a {fmt} kernel")
            return out
        if op_types & Quantizer._SENSITIVE_WEIGHT_CONSUMERS:
            reasons.append(
                f"consumed by sensitive operators "
                f"{sorted(op_types & Quantizer._SENSITIVE_WEIGHT_CONSUMERS)}")
            return out

        per_column = [node for node in consumers
                      if node.op_type in ("MatMul", "Gemm")]
        if not per_column:
            # int8 and fp8 reach Conv weights. Those have their own
            # per-output-channel axis and no transB, and both kernels index the
            # scale by output channel -- buffer/conv2d.comp decodes either byte
            # grid. The other non-MatMul consumers (ConvTranspose/LSTM/GRU) have
            # no fp8 kernel, and _WEIGHT_OPS["fp8"] excludes them before this
            # point.
            if family not in ("int8", "fp8"):
                reasons.append("no Gemm/MatMul consumer")
                return out
            out["axis"] = Quantizer._int8_conv_axis(consumers, dims)
            if out["axis"] is None and len(dims) > 1:
                reasons.append(f"dims={dims} has no output-channel axis")
                return out
            out["eligible"] = True
            return out

        if len(per_column) != len(consumers):
            reasons.append(
                f"consumed by both Gemm/MatMul and "
                f"{sorted(op_types - {'MatMul', 'Gemm'})}")
            return out

        # A FOLDED MatMul is not a plain one, and a quantized weight must not
        # reach either fold: both carry a weight ABI the weight-only kernels do
        # not implement, and both failures land after the conversion has
        # reported success.
        #
        #   down_act  -- three weights ([x, Wd, Wg, Wu]) read through ONE
        #       concatenated [Sd | Sg | Su] scale table. ops/Matmul.hpp builds
        #       that shape only for one-byte weights (`down_act_ &&
        #       weight_byte`), so an fp8/int4/nvfp4 member produces a
        #       five-input node no route accepts.
        #   swiglu    -- one INTERLEAVED [K, 2*N_up] weight applied in the
        #       kernel's epilogue. The kernel implements two weight forms: a
        #       float [x, W], and a 4-bit [x, W, group_scale] (the nibble WIDE
        #       GEMV stores through ks_store_wide, which carries the swiglu
        #       arm). A BYTE weight is not one of them -- the int8/fp8 WIDE
        #       kernels store through ks_store_wide_w8, whose epilogue has no
        #       activation -- so int8/fp8 would silently write the plain
        #       [M, 2*N] product.
        #
        # This used to be checked for 4-bit-only and for down_act-only, and
        # int8 had its own copy in the pass; the byte formats had nothing, so
        # `-q fp8e4m3` on a SwiGLU model shipped a graph that could not load.
        # One check here covers every format that goes through this gate (the
        # 4-bit, fp8/nvfp4 and AWQ passes all call it).
        folded = set()
        for node in per_column:
            if node.attributes.get("down_act"):
                folded.add("down_act")
            elif node.attributes.get("swiglu"):
                folded.add("swiglu")
        if "down_act" in folded:
            reasons.append(
                "weight of a down_act fold (its kernel ABI reads a float "
                "weight and has no dequant scale slot)")
        if "swiglu" in folded and family != "4bit":
            # In memory, 4-bit is the one quantized form this pass encodes for
            # a folded weight. int8 has a runtime swiglu arm too (the int8
            # WIDE store, ks_store_wide_w8, under wide == 2), but it reaches it
            # only through the STREAMED fold, which quantizes gate and up
            # before interleaving them (weight_stream / quant_payload); a
            # hydrated folded weight stays float under int8. fp8 has no arm.
            reasons.append(
                "weight of a swiglu fold (in memory only the float and 4-bit "
                "forms are encoded; streamed int8 folds are quantized "
                "upstream)")

        is_b_operand = all(
            len(node.inputs) > 1 and node.inputs[1]["name"] == name
            for node in per_column)
        transb_flags = {int(node.attributes.get("transB", 0) or 0)
                        for node in per_column}
        if not is_b_operand:
            reasons.append("not the B operand")
        if len(dims) != 2:
            reasons.append(f"dims={dims} is not a plain 2-D matrix")
        if len(transb_flags) != 1:
            reasons.append(f"consumers disagree on transB={sorted(transb_flags)}")
        if reasons:
            return out

        if family == "4bit":
            # Only the [K, N] layout unpacks: the nibble walk and the
            # four-columns-per-word addressing both fall apart when N is not
            # the row's minor axis.
            if transb_flags != {0}:
                reasons.append("transB != 0 (only the [K, N] layout unpacks)")
            k, n = dims
            if n % 8 != 0:
                reasons.append(f"N={n} is not a multiple of 8 (a packed row "
                               f"must start on a 32-bit word)")
            if group_size <= 0 or group_size % 2 != 0:
                reasons.append(f"group_size={group_size} must be a positive "
                               f"even number of K values")
            elif k % group_size != 0:
                reasons.append(f"K={k} is not a multiple of "
                               f"group_size={group_size}")
            if reasons:
                return out
            out.update(k=k, n=n, n_groups=k // group_size, group=group_size,
                       transb=0)
            out["eligible"] = True
            return out

        # Byte formats: one scale per output column, whatever transB says.
        out["transb"] = next(iter(transb_flags))
        out["axis"] = 1 if out["transb"] == 1 else 0
        # k is the reduction (input-channel) axis: a transB=1 weight is
        # stored [N, K], so its K is the SECOND dim. AWQ reads k to size the
        # per-input-channel scale it multiplies into the weight.
        if out["transb"] == 1:
            out["n"], out["k"] = dims
        else:
            out["k"], out["n"] = dims
        out["eligible"] = True
        return out

    @staticmethod
    def _quantize_down_act_weights(dag_model, only=None, exclude=None):
        """Convert the three weights of every SwiGLU-fold node as one set.

        A folded down_proj MatMul is [x, Wd, Wg, Wu] (fold_swiglu_down_proj) and
        the runtime's byte path reads all three per-output-column dequant scales
        from ONE concatenated fp32 table:

            [ Sd (N) | Sg (N_up) | Su (N_up) ]

        (the DOWN_ACT module header in shaders/buffer/matmul.comp and
        MatMulBuffer::execute's length check are the other two halves of that
        ABI). All three weights are quantized here or none is: a partially
        converted node -- only Wd became int8 and got its own appended scale,
        which was the behaviour before this pass existed -- is a five-input
        MatMul with two fp16 weights, and the operator rejects it.

        Returns the number of nodes converted; 0 means every fold stayed fp16,
        which the fp16 fold kernel still runs correctly.
        """
        converted = 0
        for node in dag_model.nodes.values():
            if not node.attributes.get("down_act"):
                continue
            if len(node.inputs) != 4:
                continue  # already converted (5 inputs), or not the fold shape
            names = [inp["name"] for inp in node.inputs[1:4]]
            if only is not None and any(n not in only for n in names):
                continue
            if exclude is not None and any(n in exclude for n in names):
                # One of the three is excluded, so all three stay wide: the
                # runtime reads one concatenated scale table for the whole
                # node, and a two-of-three conversion is a five-input MatMul it
                # rejects. The pre-fusion graph has a MatMul per member, so a
                # scope that names the layer excludes all three names at once
                # and this branch is the belt for a pattern that names only one.
                print(f"Excluded {names}: --exclude-* holds the whole "
                      "SwiGLU down fold at its source dtype")
                continue
            if int(node.attributes.get("transB", 0) or 0) != 0:
                continue
            inits = [dag_model.initializers.get(n) for n in names]
            if any(
                init is None
                or init.data_type
                not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16)
                for init in inits
            ):
                continue
            deferred_names = getattr(dag_model, "deferred_weights", {})
            if any(n in deferred_names for n in names):
                # Streamed weights have no bytes in this process. Under a byte
                # format they are already quantized on the way into the trailer
                # (weight_stream + quant_payload), each with its own appended
                # per-column scale -- which is not the single concatenated
                # table the fold kernel reads, so this node must stay on the
                # three-separate-weights form instead of being folded.
                #
                # Leaving it unfolded is correct, not a degradation: the fold
                # only exists to save a dispatch, and the pre-fusion graph has
                # one ordinary int8 MatMul per member.
                print(f"[down_act] fold {names} stays unfolded: its weights "
                      f"are streamed (quantized at write time)")
                continue
            arrays = [numpy_helper.to_array(init).astype(np.float32)
                      for init in inits]
            # Wd is [N_up, N]. Wg and Wu are [K_out, N_up] in the plain layout,
            # or the lane-major [K_out, ceil(N_up/8), 8] that
            # fold_swiglu_down_proj emits for the byte path. Both layouts keep
            # K_out first and the per-column axis last, so only the middle axes
            # differ and a rank check must not reject the 3-D form.
            if arrays[0].ndim != 2:
                continue
            # A transpose or a shape mismatch leaves the node fp16 instead of
            # producing a wrong answer; the kernel reads all three weights
            # densely, with the leading dim as the contraction length.
            n_up, n = arrays[0].shape
            gate, up = arrays[1], arrays[2]
            if gate.shape != up.shape:
                continue
            if gate.ndim == 2:
                if gate.shape[1] != n_up:
                    continue
            elif gate.ndim == 3 and gate.shape[2] == 8:
                # The lane-major column order is n = band * 8 + lane, so the
                # scale reduce over axis 0 must flatten in that same order.
                if gate.shape[1] * 8 != n_up:
                    continue
            else:
                continue
            # A byte payload is read four elements at a time (one 32-bit word),
            # so the last word must be fully populated.
            if arrays[0].size % 4 or arrays[1].size % 4:
                continue
            payloads = []
            scales = []
            for arr in arrays:
                amax = np.amax(np.abs(arr), axis=0)
                scale = amax / 127.0
                scale = np.where(scale == 0, 1.0, scale)
                payloads.append(np.round(arr / scale).astype(np.int8))
                # (bands, 8) -> one entry per up column, in n order.
                scales.append(scale.reshape(-1).astype(np.float32))
            for name, payload in zip(names, payloads):
                init = numpy_helper.from_array(payload, name)
                init.data_type = onnx.TensorProto.INT8
                dag_model.initializers[name] = init
            scale_name = f"{names[0]}_down_act_scale"
            scale = np.concatenate(scales).astype(np.float32)
            scale_init = numpy_helper.from_array(scale, scale_name)
            scale_init.data_type = onnx.TensorProto.FLOAT
            dag_model.initializers[scale_name] = scale_init
            node.inputs.append(
                {"name": scale_name, "shape": [int(scale.size)]})
            print(
                f"Converted SwiGLU fold '{names[0]}' to int8 "
                f"(Wd {list(arrays[0].shape)}, Wg/Wu {list(arrays[1].shape)}, "
                f"merged scale {int(scale.size)})"
            )
            converted += 1
        # Mid-pipeline: a weight this pass declined is still at its source
        # width; the converter's final check (allow_fp32=False) decides
        # whether that width is one the kernel reads.
        Quantizer._validate_down_act_nodes(dag_model, allow_fp32=True)
        return converted

    @staticmethod
    def _validate_folded_weights(dag_model, allow_fp32=False):
        """Refuse to emit a FOLDED MatMul whose weight the kernel cannot read.

        Two folds exist and each has a weight ABI the quantizers do not
        implement (see `_match_weight_only`, which is what keeps a `-q` run
        from producing one):

          down_act  -- [x, Wd, Wg, Wu] (or + one concatenated [Sd|Sg|Su] fp32
              table for the int8 form). Three floats, or three int8 + scale.
          swiglu    -- [x, W] with an interleaved [K, 2*N_up] B, applied in the
              kernel epilogue; the admission gate in ops/Matmul.hpp requires a
              float B with exactly two inputs.

        Checked here rather than only inside the quantizer because a weight can
        reach a fold on a quantization grid by a route the gate never sees:
        PreQuantizedWeights imports somebody else's payload, and a streamed
        weight is encoded on the way into the trailer. Both would otherwise
        ship a graph that loads and then throws at the first execute.

        `_validate_down_act_nodes` is the historical name and the shape of this
        check; it grew the swiglu arm because that fold arrived later and had
        no equivalent.
        """
        # 16-bit floats only: the fold kernels read B as 16-bit words, and the
        # runtime has no fp32 build of either fold (MatMul swiglu needs fp16_,
        # matmul_down_act exists only as _fp16). An fp32 weight here used to
        # pass and decode as pairs of halves -- all-NaN output -- either from a
        # -q fp32 conversion or from the half-domain pass missing the fold's
        # weight (its entry carried no dtype; see _fold_weight_entry).
        float_kinds = (onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16)
        if allow_fp32:
            float_kinds += (onnx.TensorProto.FLOAT,)
        fp32_hint = (
            " An fp32 weight means the graph never entered the FP16 domain "
            "(--act fp32 / -q fp32, or a non-buffer --target-backend): "
            "reconvert with --act fp16/bf16, or with --no-fusions "
            "fuse_swiglu_gate_up,fuse_swiglu_down_proj.")
        for node in dag_model.nodes.values():
            if node.attributes.get("down_act"):
                kinds = []
                for inp in node.inputs[1:4]:
                    init = dag_model.initializers.get(inp["name"])
                    kinds.append(None if init is None else init.data_type)
                if len(node.inputs) == 5:
                    scale_init = dag_model.initializers.get(
                        node.inputs[4]["name"])
                    ok = (
                        all(k == onnx.TensorProto.INT8 for k in kinds)
                        and scale_init is not None
                        and scale_init.data_type == onnx.TensorProto.FLOAT
                    )
                    want = "three int8 weights plus one fp32 scale table"
                else:
                    ok = all(k in float_kinds for k in kinds)
                    want = "three fp16/bf16 weights"
                if not ok:
                    out_name = node.outputs[0]["name"] if node.outputs else "?"
                    got = [_dtype_name(k) if k is not None
                           else "?" for k in kinds]
                    raise ValueError(
                        f"vkop: SwiGLU-fold MatMul '{out_name}' has weight "
                        f"types {got} but the runtime expects {want} "
                        f"(see ops/Matmul.hpp's down_act gate)"
                        + (fp32_hint if onnx.TensorProto.FLOAT in kinds
                           else ""))
                continue
            if not node.attributes.get("swiglu"):
                continue
            # The swiglu epilogue applies silu(g) * u while it stores, so the
            # weight it accepts is exactly one of two forms:
            #   float  -- [x, W]                (where the fold started);
            #   4-bit  -- [x, W, group_scale]   (the nibble WIDE GEMV stores
            #             through ks_store_wide, which carries the same
            #             swiglu arm; an nvfp4 node adds its global factor).
            # A byte weight is neither: int8/fp8 store through
            # ks_store_wide_w8, whose epilogue applies a per-column scale and
            # no activation, so it would silently write the plain [M, 2*N].
            payload = dag_model.initializers.get(node.inputs[1]["name"]) \
                if len(node.inputs) > 1 else None
            # col_bias=1: [x, W, bias(fp32), scale] -- int8/int4 only.
            cbv = node.attributes.get("col_bias")
            cbv = cbv[0] if isinstance(cbv, (list, tuple)) and cbv else cbv
            nb = 1 if int(cbv or 0) else 0
            if nb:
                b_init = dag_model.initializers.get(node.inputs[2]["name"]) \
                    if len(node.inputs) > 2 else None
                if (payload is None or b_init is None
                        or b_init.data_type != onnx.TensorProto.FLOAT
                        or payload.data_type not in (onnx.TensorProto.INT8,
                                                     onnx.TensorProto.INT4)
                        or len(node.inputs) != 4):
                    raise ValueError(
                        f"vkop: col_bias SwiGLU MatMul "
                        f"'{node.outputs[0]['name']}' must be [x, W int8/int4, "
                        f"bias fp32, scale], got {len(node.inputs)} inputs")
                continue
            kinds_ok = payload is not None and payload.data_type in float_kinds
            if (len(node.inputs) == 2 and kinds_ok) or (
                    payload is not None
                    and payload.data_type in _FOUR_BIT_KINDS
                    and len(node.inputs) ==
                    (4 if payload.data_type == onnx.TensorProto.FLOAT4E2M1
                     else 3)):
                continue
            # kq [x, W_kq, scale_min fp16 [2N, K/group, 2]]: the streamed
            # kq fold's output; matmul_lowbit.comp's store applies silu(g)*u.
            if (payload is not None
                    and payload.data_type in _KQ_PRIVATE_DTYPES
                    and len(node.inputs) == 3):
                s_init = dag_model.initializers.get(node.inputs[2]["name"])
                if s_init is not None and \
                        s_init.data_type == onnx.TensorProto.FLOAT16:
                    continue
            # int8 [x, W, column_scale]: the streamed fold's output; the int8
            # WIDE GEMV stores it through ks_store_wide_w8's swiglu arm and
            # every other int8 route through the scratch+pack pass.
            if (payload is not None
                    and payload.data_type == onnx.TensorProto.INT8
                    and len(node.inputs) == 3):
                continue
            out_name = node.outputs[0]["name"] if node.outputs else "?"
            got = (_dtype_name(payload.data_type)
                   if payload is not None else "?")
            if got == "FLOAT":
                raise ValueError(
                    f"vkop: SwiGLU-fold MatMul '{out_name}' has an fp32 "
                    f"interleaved weight, but the swiglu kernels read B as "
                    f"fp16/bf16 only (ops/Matmul.hpp's swiglu gate)." +
                    fp32_hint)
            raise ValueError(
                f"vkop: SwiGLU-fold MatMul '{out_name}' has "
                f"{len(node.inputs)} input(s) and a {got} weight, but the "
                f"runtime's swiglu epilogue reads exactly [x, W] (float) or "
                f"[x, W, group_scale] (4-bit; see ops/Matmul.hpp's swiglu "
                f"gate). A byte format (int8/fp8) has no dequant scale slot "
                f"there -- its store applies a per-column scale and no "
                f"activation -- so a folded gate/up weight must stay float "
                f"under those formats."
            )

    # Back-compat alias: callers and tests written before the swiglu arm.
    _validate_down_act_nodes = _validate_folded_weights

    @staticmethod
    def _int8_conv_axis(consumers, dims):
        """The output-channel axis an int8 Conv/ConvTranspose weight reduces
        along, or None when the shape has no such axis."""
        rank = len(dims)
        for node in consumers:
            if node.op_type == "Conv":
                return (1, 2, 3) if rank == 4 else ((1, 2) if rank == 3 else 0)
            if node.op_type == "ConvTranspose":
                return (0, 2, 3) if rank == 4 else 1
            if node.op_type in ("LSTM", "GRU", "RNN"):
                return 2 if rank == 3 else 0
        return None

    @staticmethod
    def _int8_scale_shape(consumers, dims, axis):
        """The 1-D shape an int8 scale is stored with: one entry per output
        channel, which is the axis the reduce kept."""
        op_types = {node.op_type for node in consumers}
        if "Conv" in op_types and len(dims) == 4:
            return dims[0]
        if "ConvTranspose" in op_types and len(dims) == 4:
            return dims[1]
        if ("Gemm" in op_types or "MatMul" in op_types) and len(dims) == 2:
            return dims[1] if axis == 0 else dims[0]
        if axis is None:
            return 1
        survived = [d for i, d in enumerate(dims) if i not in np.atleast_1d(axis)]
        return int(np.prod(survived)) if survived else 1

    # The pure encoders and the format facts now live in `quant_format`, so the
    # streamed writer, dag's extent rule and the CLI's scheme table read the
    # SAME table as this pass. These names stay as aliases: callers (AWQ,
    # quant_payload, tests) reach them as `Quantizer._x`, and a rename would
    # move a byte contract for no reason.
    _NF4_CODEBOOK = quant_format.NF4_CODEBOOK
    _NF4_THRESHOLDS = None          # mirrors quant_format's cache, see below
    _FP8_FORMATS = quant_format.FP8_FORMATS
    _E2M1_MAX = quant_format.E2M1_MAX
    _E2M1_GRID = quant_format.E2M1_GRID
    _NVFP4_BLOCK = quant_format.NVFP4_BLOCK

    _quantize_w3 = staticmethod(quant_format.quantize_w3)
    _dequantize_w3 = staticmethod(quant_format.dequantize_w3)
    _fp8_lut = staticmethod(quant_format.fp8_lut)
    _fp8_encode = staticmethod(quant_format.fp8_encode)
    _e2m1_encode = staticmethod(quant_format.e2m1_encode)
    _e2m1_decode = staticmethod(quant_format.e2m1_decode)
    _nvfp4_scales = staticmethod(quant_format.nvfp4_scales)
    _nvfp4_dequant_table = staticmethod(quant_format.nvfp4_dequant_table)
    _nvfp4_encode = staticmethod(quant_format.nvfp4_encode)

    # `_nf4_encode` reads the threshold table through this class's attribute
    # (`Quantizer._NF4_THRESHOLDS` is what tests reset and what the cache
    # consults), so it stays a thin wrapper rather than a bare alias.
    @staticmethod
    def _nf4_encode(normalized, chunk: int = 1 << 18):
        return quant_format.nf4_encode(normalized, chunk)

    @staticmethod
    def _nf4_thresholds():
        return quant_format.nf4_thresholds()

    @staticmethod
    def _nf4_pool():
        return quant_format.nf4_pool()

    @staticmethod
    def _pack_4bit_weight(dag_model, name, consumers, dims, codes, scale, fmt):
        """Write a 4-bit payload + its [K/group, N] scale table into the graph.

        Replaces the float initializer `name` with the packed nibbles, adds
        `{name}_scale`, and appends the scale as the consumer's third input —
        the [A, W, scale] list the buffer MatMul decodes. Both -q int4/nf4 and
        AWQ land here, so their bytes are the same contract. Returns the scale
        initializer's name.

        The nibble packing is `quant_format.pack_nibbles` — the same call the
        streamed writer makes, so the two paths' bytes cannot drift.
        """
        signed = fmt == "int4"
        packed = quant_format.pack_nibbles(codes.reshape(-1))
        packed_init = helper.make_tensor(
            name,
            TensorProto.INT4 if signed else TensorProto.UINT4,
            dims,
            packed.tobytes(),
            raw=True,
        )
        if not signed:
            # UINT4 is the nibble's *storage*; NF4 is what it means. ONNX
            # has no NF4 element type, so the name rides in the tensor's
            # metadata and the writer emits it as the initializer dtype.
            packed_init.metadata_props.add(key="vkop_dtype", value="nf4")

        scale_name = f"{name}_scale"
        scale_init = numpy_helper.from_array(
            np.ascontiguousarray(scale, dtype=np.float32), scale_name)
        scale_init.data_type = onnx.TensorProto.FLOAT

        dag_model.initializers[name] = packed_init
        dag_model.initializers[scale_name] = scale_init

        for node in consumers:
            node.inputs.append({"name": scale_name, "shape": list(scale.shape)})
        return scale_name

    @staticmethod
    def _report_qerror(name, w3, codes, scale_keepdims, fmt, k, n, n_groups,
                       group_size, via=""):
        """MSE / MAE / relative error of a grouped 4-bit encode, printed once
        per weight. Compared in the grouped view: dequantized carries the
        [n_groups, group_size, N] shape the scale broadcasts over.

        Accumulated one slice of groups at a time. Everything below is
        elementwise, so holding the whole weight's worth of temporaries buys
        nothing -- and they are not small. For lm_head ([5120, 248320]) the
        `rel_error` line alone was three more 4.7 GiB arrays on top of the 4.7
        GiB `dequantized`, which is how a diagnostic came to set a conversion's
        peak memory. The stats object is the same one the audit row is built
        from, and its chunk size is numeric_audit's.
        """
        stats = numeric_audit.RoundTrip(fmt)
        # One slice of groups at a time, sized so the float64 working set stays
        # inside the audit's chunk budget.
        per_group = max(1, group_size * n)
        step = max(1, numeric_audit._CHUNK_ELEMS // per_group)
        for g0 in range(0, n_groups, step):
            g1 = min(g0 + step, n_groups)
            part = Quantizer._dequantize_w3(
                codes[g0:g1], scale_keepdims[g0:g1], fmt)
            stats.add(w3[g0:g1], part)
            del part
        Quantizer._print_qerror(
            name, stats, fmt, k, n, n_groups, group_size,
            int(np.count_nonzero(scale_keepdims == 0)), via)

    @staticmethod
    def _print_qerror(name, stats, fmt, k, n, n_groups, group_size,
                      dead_slices, via=""):
        """The per-weight 4-bit report and its audit row, from a RoundTrip.

        Shared by the in-memory pass (_report_qerror) and the streamed one
        (_stream_4bit_rows), so a weight reports the same lines whichever path
        encoded it."""
        print(f"Quantized '{name}':")
        print(f"  Shape: [{k}, {n}], groups: {n_groups} x {group_size}")
        print(f"  Scale shape: [{n_groups}, {n}]")
        print(f"  MSE: {stats.mse:.6e}, MAE: {stats.mae:.6e}")
        print(f"  Mean Rel Error: {stats.mean_rel:.2%}, "
              f"Max Rel Error: {stats.max_rel:.2%}")
        numeric_audit.record(name, fmt, stats,
                             dead_slices=int(dead_slices), via=via)

    @staticmethod
    def _stream_4bit_rows(dag_model, name, entry, consumers, fmt, group_size):
        """Finish a streamed 4-bit weight on the DAG side.

        weight_stream writes its nibbles and quant_payload.finalize already put
        its scale table in the graph, so what is left is what the in-memory
        pass would have done to the graph around them:

          * nf4's meaning: ONNX has no NF4 type, so the payload is UINT4 storage
            and the `vkop_dtype` metadata names it, exactly as
            _pack_4bit_weight stamps an in-memory payload. Without it the side
            table says "uint4" and the loader has no such weight kernel.
          * the per-weight report and audit row (_print_qerror), from one more
            band-at-a-time sweep of the source (quant_payload.audit_4bit) --
            skipped under VKOP_NUMERIC_AUDIT=off, the one mode that does not
            want the numbers, since it costs a read of the weight.
          * the scale's position: the in-memory pass appends `{name}_scale` to
            the initializer list as it encodes each weight, and the writer lays
            the blob out in that order. Moving the streamed scale to the end
            here, in the same weight order, gives both paths the same blob
            layout -- the same file, not just the same payloads.
        """
        from . import quant_payload, weight_stream

        init = dag_model.initializers[name]
        if fmt == "nf4":
            if not any(kv.key == "vkop_dtype" for kv in init.metadata_props):
                init.metadata_props.add(key="vkop_dtype", value="nf4")

        scale_name = entry.get("scale")
        # nvfp4 carries a second scale level, the per-tensor fp32 factor, as
        # its own initializer and its own (fourth) consumer input.
        global_name = entry.get("scale_global") if fmt == "nvfp4" else None
        if (numeric_audit.numeric_audit_mode() != "off"
                and entry.get("location") and scale_name
                and scale_name in dag_model.initializers):
            reader = quant_payload.reader_for(
                entry, name,
                path_for=lambda e: weight_stream.source_read_path(
                    e, None, e.get("base_dir") or ""))
            transposed = bool(entry.get("transposed"))
            group = int(entry.get("group") or group_size)
            scale = weight_stream.scale_values_for(entry, dag_model)
            stats, dead = quant_payload.audit_4bit(
                fmt, reader, scale, group, transposed)
            k, n = (int(d) for d in entry["dims"])
            if transposed and not entry.get("transpose_payload"):
                n, k = k, n
            if fmt == "nvfp4":
                # `dead` from the table would count zero scales, including
                # all-zero blocks; the in-memory report counts only blocks that
                # held values, which finalize knew and recorded.
                Quantizer._print_nvfp4_qerror(
                    name, stats, k, n,
                    weight_stream.nvfp4_global_for(entry, dag_model),
                    int(entry.get("nvfp4_dead") or 0),
                    via=numeric_audit.consumer_tag(consumers))
            else:
                Quantizer._print_qerror(
                    name, stats, fmt, k, n, k // group, group, dead,
                    via=numeric_audit.consumer_tag(consumers))

        for moved in (scale_name, global_name):
            if moved and moved in dag_model.initializers:
                dag_model.initializers[moved] = (
                    dag_model.initializers.pop(moved))

        # The consumer's input references, as the in-memory pass leaves them.
        # There the weight was a float initializer when the graph was parsed,
        # so its reference carries that float type (FLOAT16 once the FP16
        # domain pass has run over it), and the scale is appended afterwards
        # with no declared type. A streamed weight was already its payload
        # type (UINT4/INT4) at parse time, which the parser has no name for
        # (dtype 0), while its scale was a parsed FLOAT initializer that the
        # domain pass then re-declared FLOAT16 -- a declaration the fp32
        # table does not have. Both are normalized to the in-memory form.
        src_float = entry.get("src_dtype", onnx.TensorProto.FLOAT)
        for node in consumers:
            scale_dt = None
            for inp in node.inputs:
                if scale_name and inp.get("name") == scale_name:
                    scale_dt = inp.pop("dtype", None)
                elif global_name and inp.get("name") == global_name:
                    inp.pop("dtype", None)
            for inp in node.inputs:
                if inp.get("name") == name and inp.get("dtype", None) == 0:
                    if src_float in (onnx.TensorProto.FLOAT16,
                                     onnx.TensorProto.BFLOAT16):
                        inp["dtype"] = onnx.TensorProto.FLOAT16
                    elif scale_dt == onnx.TensorProto.FLOAT16:
                        # fp32 source, and the domain pass flipped this node.
                        inp["dtype"] = onnx.TensorProto.FLOAT16
                    else:
                        inp["dtype"] = onnx.TensorProto.FLOAT
        src = entry.get("src_dtype", entry.get("data_type"))
        what = (f"block scale '{scale_name}' and global scale '{global_name}'"
                if fmt == "nvfp4" else f"group scale '{scale_name}'")
        print(f"Converted {onnx.TensorProto.DataType.Name(src)} tensor "
              f"'{name}' to {fmt} with {what} (streamed: "
              f"encoded on the way into the trailer)")



    @staticmethod
    def _flip_transposed_4bit_weights(dag_model, group_size: int,
                                      exclude=None):
        """Re-lay every Transpose-fed 4-bit candidate as [K, N] with transB=0.

        The nibble kernels unpack only a [K, N] payload and ops/Matmul.hpp
        refuses transB for them, so a weight the exporter left in the
        checkpoint's [N, K] behind a Transpose has to be flipped before it can
        be quantized at all. Doing it here, on the hydrated bytes, is what makes
        the in-memory path agree with the streamed one (which reorders in
        `weight_stream._write_int4`): the flip is applied to the *matrix*, and
        because a group's absmax covers the same set of values either way, the
        codes and the `[n_groups, N]` scale table come out identical.

        This is deliberately not left to KnWeightLayout: that pass runs after
        quantization and re-lays a PACKED payload, which for 4-bit would mean
        unpacking, transposing and repacking — and, more importantly, would
        reduce the group absmax over the wrong axis if the flip happened first.
        The order here is transpose-then-quantize on values, which for a
        symmetric per-group grid is the same arithmetic as
        quantize-then-transpose on codes.

        Only a weight that this pass is about to ENCODE is flipped -- the exact
        shape the gate will accept (a plain 2-D B operand of a MatMul with
        transB=1, read by nothing else, N % 8, K % group), and not one the
        --exclude-* set holds. A weight that is flipped and then rejected for
        some other reason would still compute correctly (B[k][n] is the same
        number in either layout), but it would churn the artifact for nothing
        and, for an excluded weight, contradict what the flag asked for.
        """
        uses = defaultdict(list)
        for n in dag_model.nodes.values():
            for i, inp in enumerate(n.inputs):
                uses[inp["name"]].append((n, i))

        flipped = 0
        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        for name, init in list(dag_model.initializers.items()):
            if name in deferred:
                # No bytes in this process, and the streamed path flips the
                # PACKED payload in weight_stream._write_int4 (from the
                # `transposed`/`transpose_payload` fields prepare recorded).
                # Reading the values here would raise.
                continue
            if exclude is not None and name in exclude:
                continue
            if init.data_type not in (onnx.TensorProto.FLOAT,
                                      onnx.TensorProto.FLOAT16):
                continue
            readers = uses.get(name, [])
            if len(readers) != 1 or readers[0][1] != 1:
                continue
            node = readers[0][0]
            if node.op_type != "MatMul":
                continue
            if node.attributes.get("down_act"):
                continue
            if int(node.attributes.get("transB", 0) or 0) != 1:
                continue
            if len(init.dims) != 2:
                continue
            # Post-flip [K, N]. Check the remaining gates here so a weight the
            # encoder would refuse keeps the layout it was exported in.
            n_dim, k_dim = (int(d) for d in init.dims)
            if n_dim % 8 or k_dim % group_size or group_size % 2:
                continue
            arr = numpy_helper.to_array(init)
            if arr.ndim != 2:
                continue
            new_dims = [int(arr.shape[1]), int(arr.shape[0])]
            new_init = numpy_helper.from_array(
                np.ascontiguousarray(arr.T), name)
            new_init.data_type = init.data_type
            dag_model.initializers[name] = new_init
            node.attributes.pop("transB", None)
            for inp in node.inputs:
                if inp["name"] == name:
                    inp["shape"] = list(new_dims)
            flipped += 1
        return flipped

    @staticmethod
    def collect_quantizable_names(dag_model, fmt: str, group_size: int = 64,
                                  exclude=None) -> set:
        """Names a weight-only pass will replace the payload of.

        Used to keep the FP16 domain pass off those bytes: quantization reads
        the stored values, so re-rounding them to fp16 first moves every code
        that sits on a boundary (measured: one int8 code 33 -> 34). The
        declaration can still flip -- the op runs fp16 and the payload is
        replaced outright -- only the bytes must be left alone.

        Mirrors the loops in the per-format passes: the same exclusion filter,
        the same deferral (a streamed weight has no bytes here at all, and
        weight_stream encodes it from the source file), and the same
        `_match_weight_only` gate.
        """
        family = {"fp8e4m3": "fp8", "fp8e5m2": "fp8",
                  "int4": "4bit", "nf4": "4bit", "nvfp4": "4bit",
                  "int8": "int8", "awq": "4bit",
                  "kq2": "kq", "kq3": "kq", "kq4": "kq"}.get(fmt)
        if family is None:
            return set()
        gate_fmt = "int4" if fmt == "awq" else fmt
        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        consumers = defaultdict(list)
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                consumers[inp["name"]].append(node)

        out = set()
        for name, init in dag_model.initializers.items():
            if Quantizer._is_excluded(name, exclude):
                continue
            if name in deferred:
                # A streamed weight still carries its source bytes in the DAG
                # at this point (prepare has recorded where they live, not
                # removed them), and the trailer payload is encoded from that
                # source. Re-rounding it to fp16 here would change what
                # weight_stream reads, so the bytes must be left alone even
                # though the quantizer itself has nothing to decode.
                # Its scale table is already in the graph (prepare appended
                # it) and is part of the same payload ABI -- also fp32.
                out.add(name)
                out.add(name + "_scale")
                # nvfp4's per-tensor factor: ops/Matmul.hpp refuses a global
                # scale that is not fp32, and the domain pass would halve it.
                if deferred[name].get("scale_global"):
                    out.add(deferred[name]["scale_global"])
                continue
            if family == "kq":
                continue  # kq is streamed-only: an in-memory weight stays float
            try:
                gate = Quantizer._match_weight_only(
                    name, init, consumers.get(name, []), gate_fmt, group_size)
            except ValueError:
                continue
            if gate["eligible"]:
                out.add(name)
                # The per-column/per-group scale initializer the quantizer
                # appends is part of the payload ABI: the kernels read it as
                # fp32 (`scale4`/`scale1` do uintBitsToFloat). It is a 1-D
                # tensor, so `_match_weight_only` refuses it as "not the B
                # operand", which would leave it in the FP16 domain and halve
                # the table under the kernel. Names follow `_pack_*` below:
                # "<weight>_scale".
                out.add(name + "_scale")
        return out

    @staticmethod
    def quantize_to_4bit_weight_only(dag_model, group_size: int = 64,
                                     fmt: str = "int4", exclude=None):
        """
        Quantize MatMul weights to a 4-bit weight-only payload with a
        per-(K group, output column) fp32 scale.

        For each quantized tensor [K, N]:
        - codes: int4 (signed nibble, scale = amax/7) or nf4 (unsigned nibble
          indexing _NF4_CODEBOOK, scale = amax), grouped along K so a group of
          `group_size` rows shares one scale per column;
        - payload: two nibbles per byte, the even element in the LOW nibble, in
          row-major [K, N] order — an ONNX INT4/UINT4 tensor's packed raw_data,
          which is the same layout;
        - scale: a separate FLOAT initializer [K/group_size, N], appended as the
          consuming node's third input.

        Unlike INT8 this covers only the buffer MatMul kernel, and only for a
        [K, N] payload: the nibble unpack and the four-columns-per-word
        addressing both fall apart for a transposed layout, an odd N (a row
        that does not start on a 32-bit word), or a group that is not a whole
        number of rows. Every one of those is a gate here rather than a kernel
        fallback — a graph the runtime cannot read correctly has to fail here,
        where the reason is nameable, instead of computing plausible numbers.

        A weight behind a Transpose (the checkpoint's [N, K], which is what an
        exporter with folding off emits for every linear) is NOT skipped: this
        pass reaches through the view chain, quantizes the source's own shape
        where the output columns are ROWS, and then re-lays the packed grid as
        [K, N] with the consumer's transB cleared. That is the same
        "quantize first, transpose second" order KnWeightLayout uses for the
        byte formats and for the same reason: the group absmax is over the
        stored rows, so quantizing before the flip keeps every code on its own
        output column. The streamed path lands on the identical bytes
        (weight_stream._write_int4), which is the invariant a test compares.

        `exclude` is the --exclude-* weight set: a name in it is neither gated
        nor encoded, so it keeps the dtype it arrived with and its MatMul runs
        the wide kernel.
        """
        if fmt not in ("int4", "nf4"):
            raise ValueError(f"unknown 4-bit weight-only format: {fmt!r}")
        if group_size <= 0 or group_size % 2 != 0:
            # Even because the fp16 kernels walk A two halves per word: a group
            # of odd length would leave a tap straddling a word.
            raise ValueError(f"group_size must be a positive even number, got {group_size}")

        print(f"Applying weight-only {fmt} quantization (group_size={group_size})...")

        flipped = Quantizer._flip_transposed_4bit_weights(
            dag_model, group_size, exclude)
        if flipped:
            print(f"[{fmt}] {flipped} weight(s) behind a Transpose re-laid as "
                  f"[K, N] with transB=0 before encoding")

        converted_count = 0
        skipped_count = 0
        # Weights whose payload is produced by weight_stream on the way into
        # the trailer are encoded by this format exactly like the in-memory
        # ones, but the loop below skips them before the counter can see them.
        # Counting them here is what makes the summary line honest: a fully
        # streamed `-q int4` conversion used to report "Converted 0 tensors",
        # which reads as "nothing was quantized" when in fact every weight was.
        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        streamed_count = sum(
            1 for e in deferred.values() if e.get("quant") == fmt)
        # The scale tables quant_payload.finalize put in the graph for those.
        # The in-memory pass appends its tables after the snapshot below and
        # never visits them; these are already there, and are not weights.
        streamed_scales = {e.get("scale") for e in deferred.values()
                           if e.get("quant") == fmt and e.get("scale")}

        initializer_consumers = defaultdict(list)
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                initializer_consumers[inp["name"]].append(node)

        for name in list(dag_model.initializers.keys()):
            if name in streamed_scales:
                continue
            if Quantizer._is_excluded(name, exclude):
                skipped_count += 1
                continue
            if name in deferred:
                # Left in its source file: the nibbles and the scale table are
                # built by weight_stream on the way into the trailer, and this
                # pass could not produce them anyway -- the tensor has no
                # bytes. Deferral is only granted to a weight this gate would
                # have accepted (weight_stream._int4_layout_ok), so skipping is
                # the same set of weights, reached from the other side. What
                # the in-memory branch below does to the GRAPH around the
                # payload (dtype name, report, scale position) still happens.
                if deferred[name].get("quant") == fmt:
                    Quantizer._stream_4bit_rows(
                        dag_model, name, deferred[name],
                        initializer_consumers.get(name, []), fmt, group_size)
                continue
            initializer = dag_model.initializers[name]
            consumers = initializer_consumers.get(name, [])

            gate = Quantizer._match_weight_only(
                name, initializer, consumers, fmt, group_size)
            if not gate["eligible"]:
                print(f"Preserving '{name}': {', '.join(gate['reasons'])}")
                skipped_count += 1
                continue

            dims = gate["dims"]
            k, n = gate["k"], gate["n"]

            arr = numpy_helper.to_array(initializer).astype(np.float32, copy=False)
            n_groups = k // group_size
            w3 = arr.reshape(n_groups, group_size, n)

            codes, scale_keepdims = Quantizer._quantize_w3(w3, fmt)
            scale = scale_keepdims.reshape(n_groups, n).astype(np.float32)

            # Compare in the grouped view: dequantized carries the
            # [n_groups, group_size, N] shape the scale broadcasts over.
            Quantizer._report_qerror(name, w3, codes, scale_keepdims, fmt,
                                     k, n, n_groups, group_size,
                                     via=numeric_audit.consumer_tag(consumers))

            source_dt = initializer.data_type
            scale_name = Quantizer._pack_4bit_weight(
                dag_model, name, consumers, dims, codes, scale, fmt
            )
            print(
                f"Converted {onnx.TensorProto.DataType.Name(source_dt)} "
                f"tensor '{name}' to {fmt} with group scale '{scale_name}'"
            )
            converted_count += 1

        total = converted_count + streamed_count
        if streamed_count:
            print(f"Converted {total} tensors to {fmt} weight-only "
                  f"({converted_count} in memory, {streamed_count} streamed "
                  f"and encoded on the way into the trailer)")
        else:
            print(f"Converted {total} tensors to {fmt} weight-only")
        print(f"Preserved {skipped_count} tensors")
        print(f"Total initializers after quantization: {len(dag_model.initializers)}")

    # name -> (largest finite value, exponent bits, mantissa bits). f8_val in
    # shaders/buffer/matmul.comp decodes the same two fields out of the same
    # byte, so this table and that bit arithmetic are one contract: the largest
    # finite value is what a column's scale divides by, and it is also the clip
    # that keeps an encoded weight out of the layout's Inf/NaN encodings.

    @staticmethod
    def quantize_to_fp8_weight_only(dag_model, fmt: str = "fp8e4m3", only=None,
                                    exclude=None):
        """
        Quantize MatMul weights to an fp8 weight-only payload with a
        per-output-column fp32 scale.

        For each quantized tensor:
        - codes: one byte per value, the layout's sign/exponent/mantissa fields,
          rounded to nearest from value / scale;
        - scale: amax / largest_finite_value per column, a FLOAT initializer of
          length N appended as the consuming node's third input;
        - dequant: the shader decodes the byte to float and multiplies by that
          column's scale.

        fp8's step is relative to each value instead of absolute, so at one byte
        per weight it trades int8's uniform quantization noise for a uniform
        *relative* error -- which is what a weight matrix made of values spanning
        several orders of magnitude wants. The encoding is the same cost, and the
        byte count is the same, so this buys accuracy and not volume.

        Same input contract as INT8 (one scale per output channel, whatever
        transB says), and the same consumer set for the ops that have a kernel:
        MatMul and Conv. Conv weights are 4-D [OC, IC, KH, KW] and take the
        per-output-channel axis INT8 already uses (``_int8_conv_axis``), so both
        formats quantize along the same axis and the runtime indexes the scale by
        output channel either way. ConvTranspose/LSTM/GRU still dequantize int8
        only and are excluded by ``_WEIGHT_OPS["fp8"]`` rather than being handed
        a payload whose bytes they would read as two's complement.

        `exclude` is the --exclude-* weight set, honoured here exactly as in the
        other byte passes: the name keeps its dtype and no scale input is
        appended, so the node runs the wide MatMul kernel it ran before.
        """
        if fmt not in Quantizer._FP8_FORMATS:
            raise ValueError(
                f"unknown fp8 weight-only format: {fmt!r}, expected one of "
                f"{sorted(Quantizer._FP8_FORMATS)}"
            )
        max_finite, exp_bits, mant_bits = Quantizer._FP8_FORMATS[fmt]
        values_lut, first_bad = Quantizer._fp8_lut(exp_bits, mant_bits, max_finite)
        print(f"Applying weight-only {fmt} quantization...")

        converted_count = 0
        skipped_count = 0

        initializer_consumers = defaultdict(list)
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                initializer_consumers[inp["name"]].append(node)

        for name in list(dag_model.initializers.keys()):
            if Quantizer._is_excluded(name, exclude):
                skipped_count += 1
                continue
            if only is not None and name not in only:
                continue
            initializer = dag_model.initializers[name]
            consumers = initializer_consumers.get(name, [])

            gate = Quantizer._match_weight_only(name, initializer, consumers, fmt)
            if not gate["eligible"]:
                print(f"Preserving '{name}': {', '.join(gate['reasons'])}")
                skipped_count += 1
                continue

            dims = gate["dims"]
            # The scale indexes output columns; which physical axis those sit on
            # is transB's answer, the same one INT8 takes.
            axis = gate["axis"]

            arr = numpy_helper.to_array(initializer).astype(np.float32, copy=False)
            amax = np.amax(np.abs(arr), axis=axis, keepdims=False)
            scale = np.where(amax == 0, 1.0, amax / max_finite).astype(np.float32)
            broadcast = np.expand_dims(scale, axis=axis)

            clipped = np.clip(arr / broadcast, -max_finite, max_finite)
            codes = Quantizer._fp8_encode(clipped, exp_bits, mant_bits)

            # A magnitude byte at or past the Inf/NaN encodings means the clip or
            # the encoder is wrong, and a weight that decodes as NaN is worse
            # than aborting the conversion.
            overflow = int(np.count_nonzero((codes & 0x7F) >= first_bad))
            if overflow:
                raise ValueError(
                    f"{fmt}: quantized weight '{name}' encoded {overflow} byte(s) "
                    f"at or past 0x{first_bad:x}, which is Inf or NaN"
                )

            # What the kernel will read back, for the error metrics below.
            mag = values_lut[codes & 0x7F]
            dequantized = np.where(codes & 0x80, -mag, mag) * broadcast

            diff = dequantized - arr
            rel_error = np.abs(diff) / (np.abs(arr) + 1e-8)
            print(f"Quantized '{name}':")
            print(f"  Shape: {list(dims)}, scale axis: {axis}")
            print(f"  Scale shape: {list(scale.shape)}")
            print(f"  MSE: {np.mean(diff**2):.6e}, MAE: {np.mean(np.abs(diff)):.6e}")
            print(
                f"  Mean Rel Error: {np.mean(rel_error):.2%}, "
                f"Max Rel Error: {np.max(rel_error):.2%}"
            )
            numeric_audit.record_roundtrip(
                name, fmt, arr, dequantized,
                dead_slices=int(np.count_nonzero(scale == 0)),
                via=numeric_audit.consumer_tag(consumers))

            payload = helper.make_tensor(
                name,
                onnx.TensorProto.FLOAT8E4M3FN if fmt == "fp8e4m3"
                else onnx.TensorProto.FLOAT8E5M2,
                dims,
                codes.tobytes(),
                raw=True,
            )

            scale_name = f"{name}_scale"
            scale_init = numpy_helper.from_array(scale, scale_name)
            scale_init.data_type = onnx.TensorProto.FLOAT

            dag_model.initializers[name] = payload
            dag_model.initializers[scale_name] = scale_init
            for node in consumers:
                node.inputs.append({"name": scale_name, "shape": list(scale.shape)})

            print(
                f"Converted {onnx.TensorProto.DataType.Name(initializer.data_type)} "
                f"tensor '{name}' to {fmt} with column scale '{scale_name}'"
            )
            converted_count += 1

    # NVFP4's payload: E2M1 -- sign, 2 exponent bits, 1 mantissa bit -- whose
    # eight magnitudes are 0, .5, 1, 1.5, 2, 3, 4, 6. There is no Inf or NaN
    # encoding, so every nibble is a value and the largest finite one, 6, is what
    # a block's absmax is divided by to get its scale.

    # NVFP4's arithmetic, split into the pieces a streamed weight needs one at a
    # time. The in-memory pass (quantize_to_nvfp4_weight_only) and the streamed
    # one (quant_payload.finalize -> weight_stream._write_int4) both call these,
    # so the two produce the same bytes by construction rather than by keeping
    # two copies of the formulas in step.
    #
    # What makes NVFP4 streamable at all: its per-tensor factor is
    # amax_tensor / (448 * 6), and amax_tensor is just the max of the per-block
    # absmax table -- the same [K/16, N] table int4's grouped_amax already
    # accumulates one band at a time. So one sweep gives both scale levels; no
    # second whole-matrix pass is needed.


    @staticmethod
    def _print_nvfp4_qerror(name, stats, k, n, global_scale, dead, via=""):
        """The per-weight nvfp4 report and audit row, from a RoundTrip.

        Shared by the in-memory pass and the streamed one
        (_stream_4bit_rows), so a weight reports the same lines whichever path
        encoded it."""
        n_blocks = k // Quantizer._NVFP4_BLOCK
        print(f"Quantized '{name}':")
        print(f"  Shape: [{k}, {n}], blocks: {n_blocks} x "
              f"{Quantizer._NVFP4_BLOCK}")
        print(f"  Global scale: {float(global_scale):.6e} fp32, "
              f"block scale table [{n_blocks}, {n}] fp8e4m3")
        print(f"  Blocks whose scale rounded to 0 with nonzero values: {dead}")
        print(f"  MSE: {stats.mse:.6e}, MAE: {stats.mae:.6e}")
        print(f"  Mean Rel Error: {stats.mean_rel:.2%}, "
              f"Max Rel Error: {stats.max_rel:.2%}")
        numeric_audit.record(name, "nvfp4", stats, dead_slices=int(dead),
                             via=via)

    # ------------------------------------------------------------------
    # AWQ: a real-valued weight transform, so it pairs with every low-bit
    # format. The transform (W·diag(s), 1/s folded upstream) is
    # format-independent; only the eligibility gate differs, and that gate is
    # _match_weight_only -- the same one the -q passes use.
    # ------------------------------------------------------------------

    @staticmethod
    def quantize_to_awq_weight_only(dag_model, group_size: int = 64,
                                    fmt: str = "int4", stats_path=None,
                                    alpha: float = 0.5, n_grid: int = 20,
                                    exclude=None):
        """AWQ-scale the weights, then quantize each to `fmt`.

        `fmt` is any of -q's weight-only values (int8, fp8e4m3, fp8e5m2,
        int4, nf4, nvfp4). The steps are:

          1. awq.apply -- solve s per weight, multiply W by s, and fold 1/s
             into the producing norm (or a constant Mul on a graph input).
             A weight whose 1/s has nowhere to go is left untouched and
             reported: scaling it without the matching 1/s would be wrong.
          2. The plain -q quantizer for `fmt`, restricted to the weights step 1
             actually scaled. Those already carry s, so the quantizer's own
             per-column / per-group absmax comes out of the scaled weight and
             the AWQ benefit rides through untouched; every other weight takes
             the ordinary path.

        `exclude` is the --exclude-* weight set, and it belongs on step 1, not
        step 2: filtering the returned set would leave a weight that already
        carries s and lost its 1/s, which is the wrong model. A name in it is
        never multiplied, never folded, and therefore never in `scaled` -- so it
        stays at its source dtype and runs the wide kernel, AWQ included.
        """
        from . import awq as awq_mod

        stats = awq_mod.load_stats(stats_path) if stats_path else None
        scaled = awq_mod.apply(dag_model, group_size, fmt=fmt, stats=stats,
                               alpha=alpha, n_grid=n_grid, exclude=exclude)
        print(f"AWQ: {len(scaled)} weight(s) carry an AWQ scale; quantizing "
              f"them to {fmt}...")

        if fmt in ("int4", "nf4"):
            Quantizer._quantize_selected(dag_model, group_size, fmt, scaled)
        elif fmt in ("fp8e4m3", "fp8e5m2"):
            Quantizer.quantize_to_fp8_weight_only(dag_model, fmt, only=scaled)
        elif fmt == "int8":
            Quantizer.quantize_to_int8_weight_only(dag_model, only=scaled)
        elif fmt == "nvfp4":
            Quantizer.quantize_to_nvfp4_weight_only(dag_model, only=scaled)
        else:
            raise ValueError(f"unquantizable AWQ target: {fmt!r}")
        return scaled

    @staticmethod
    def _quantize_selected(dag_model, group_size, fmt, only):
        """The 4-bit encode, restricted to `only`.

        Same gate, same math, same packer as quantize_to_4bit_weight_only. The
        AWQ path needs a restricted pass because one format's weights get
        split in two: those it scaled (encoded here) and those it could not
        fold 1/s for (encoded by the ordinary call). Encoding one twice would
        reject the second time -- the initializer is already packed nibbles,
        not a float weight. Writes no summary; the ordinary quantizer prints
        the model-wide counts.
        """
        initializer_consumers = defaultdict(list)
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                initializer_consumers[inp["name"]].append(node)
        for name in list(dag_model.initializers.keys()):
            if name not in only:
                continue
            initializer = dag_model.initializers[name]
            consumers = initializer_consumers.get(name, [])
            gate = Quantizer._match_weight_only(
                name, initializer, consumers, fmt, group_size)
            if not gate["eligible"]:
                continue
            dims, k, n = gate["dims"], gate["k"], gate["n"]
            n_groups = gate["n_groups"]
            arr = numpy_helper.to_array(initializer).astype(np.float32, copy=False)
            w3 = arr.reshape(n_groups, group_size, n)
            codes, scale_keepdims = Quantizer._quantize_w3(w3, fmt)
            scale = scale_keepdims.reshape(n_groups, n).astype(np.float32)
            Quantizer._pack_4bit_weight(
                dag_model, name, consumers, dims, codes, scale, fmt)

    @staticmethod
    def quantize_to_nvfp4_weight_only(dag_model, group_size: int = _NVFP4_BLOCK,
                                      only=None, exclude=None):
        """
        Quantize MatMul weights to NVFP4: an E2M1 nibble per value, an fp8 E4M3
        block scale per 16 contiguous values of K, and one fp32 scale per tensor.

        Two levels because one is not enough. A block's scale has to cover that
        block's absmax and reach e4m3's range without underflowing to zero, which
        would erase the whole block; dividing the tensor's absmax by 6 * 448 gives
        a per-tensor factor that puts the largest block scale exactly on e4m3's
        largest finite value, so every block's scale lands inside the layout:
        - global = amax_tensor / (448 * 6), stored fp32;
        - block_scale = e4m3_round(amax_block / (6 * global)), one byte per
          (block, output column), laid out [K/16, N] row-major;
        - codes = e2m1_round(w / (block_scale * global)), two per byte, the even
          element in the low nibble (ONNX's FLOAT4E2M1 packing);
        - dequant, in the kernel: code * block_scale * global.

        Rounding the block scale to nearest rather than up is deliberate: rounding
        up costs accuracy (measured 1.01% of the weights' variance against 0.90%
        on GLM-Edge) to buy nothing, because the values it would saturate are
        already within one quantization step of the top of the block. Saturation
        to +-6 is therefore expected and bounded, not a defect.

        The graph carries both scales as inputs (3rd and 4th) so the runtime never
        has to read a value back to the host to build a push constant. Gates are
        the 4-bit ones -- MatMul only, plain 2-D B operand, transB == 0, N % 8 --
        plus the block length, which this format fixes at 16.

        A weight behind a Transpose (the checkpoint's [N, K] with transB=1) is
        re-laid as [K, N] first, by the same `_flip_transposed_4bit_weights`
        int4/nf4 use. Flip-then-encode gives the codes encode-then-flip would:
        a 16-value block is one output column's run of K in either layout, and
        the per-tensor amax does not care about the layout at all. Without the
        flip every such weight -- every linear of an export with Transpose
        folding off -- failed the transB gate and silently stayed float. The
        AWQ call (`only` set) is left as it was, matching the int4/nf4
        `_quantize_selected` path.

        `exclude` is the --exclude-* weight set, honoured as in the other byte
        passes: the name keeps its dtype and no scale input is appended.
        """
        if group_size != Quantizer._NVFP4_BLOCK:
            raise ValueError(
                f"nvfp4 blocks {Quantizer._NVFP4_BLOCK} values of K, got "
                f"group_size={group_size}"
            )
        block = Quantizer._NVFP4_BLOCK
        print("Applying weight-only nvfp4 quantization "
              f"(block={block}, e4m3 block scale)...")

        if only is None:
            flipped = Quantizer._flip_transposed_4bit_weights(
                dag_model, block, exclude)
            if flipped:
                print(f"[nvfp4] {flipped} weight(s) behind a Transpose re-laid "
                      f"as [K, N] with transB=0 before encoding")

        converted_count = 0
        skipped_count = 0
        # Weights weight_stream encodes on the way into the trailer (see
        # quantize_to_4bit_weight_only for the same bookkeeping): counted here,
        # their two scale initializers are not weights, and the loop below
        # only finishes the graph around them.
        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        streamed_count = sum(
            1 for e in deferred.values() if e.get("quant") == "nvfp4")
        streamed_scales = set()
        for e in deferred.values():
            if e.get("quant") == "nvfp4":
                streamed_scales.update(
                    x for x in (e.get("scale"), e.get("scale_global")) if x)

        initializer_consumers = defaultdict(list)
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                initializer_consumers[inp["name"]].append(node)

        for name in list(dag_model.initializers.keys()):
            if name in streamed_scales:
                continue
            if Quantizer._is_excluded(name, exclude):
                skipped_count += 1
                continue
            if only is not None and name not in only:
                continue
            if name in deferred:
                if deferred[name].get("quant") == "nvfp4":
                    Quantizer._stream_4bit_rows(
                        dag_model, name, deferred[name],
                        initializer_consumers.get(name, []), "nvfp4", block)
                continue
            initializer = dag_model.initializers[name]
            consumers = initializer_consumers.get(name, [])

            gate = Quantizer._match_weight_only(
                name, initializer, consumers, "nvfp4", block)
            if not gate["eligible"]:
                print(f"Preserving '{name}': {', '.join(gate['reasons'])}")
                skipped_count += 1
                continue

            dims = gate["dims"]
            k, n = gate["k"], gate["n"]

            arr = numpy_helper.to_array(initializer).astype(np.float32, copy=False)
            n_blocks = k // block
            w3 = arr.reshape(n_blocks, block, n)
            del arr

            amax_b = np.max(np.abs(w3), axis=1)  # [n_blocks, n]
            scale_codes, global_scale, dequant_scale, dead = \
                Quantizer._nvfp4_scales(amax_b, name)
            del amax_b
            codes = Quantizer._nvfp4_encode(w3, dequant_scale[:, None, :])

            # The report, a slice of blocks at a time (see _report_qerror):
            # the same RoundTrip the streamed audit accumulates, so both paths
            # print the same numbers.
            stats = numeric_audit.RoundTrip("nvfp4")
            step = max(1, numeric_audit._CHUNK_ELEMS // max(1, block * n))
            for g0 in range(0, n_blocks, step):
                g1 = min(g0 + step, n_blocks)
                stats.add(w3[g0:g1],
                          Quantizer._e2m1_decode(codes[g0:g1])
                          * dequant_scale[g0:g1, None, :])
            Quantizer._print_nvfp4_qerror(
                name, stats, k, n, global_scale, dead,
                via=numeric_audit.consumer_tag(consumers))
            del w3, dequant_scale

            nib = codes.reshape(-1)
            packed = (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8)
            del codes, nib
            payload = helper.make_tensor(
                name,
                TensorProto.FLOAT4E2M1,
                dims,
                packed.tobytes(),
                raw=True,
            )

            scale_name = f"{name}_scale"
            scale_init = helper.make_tensor(
                scale_name,
                TensorProto.FLOAT8E4M3FN,
                [n_blocks, n],
                scale_codes.reshape(-1).tobytes(),
                raw=True,
            )
            global_name = f"{name}_scale_global"
            global_init = numpy_helper.from_array(
                np.array([global_scale], dtype=np.float32), global_name
            )

            dag_model.initializers[name] = payload
            dag_model.initializers[scale_name] = scale_init
            dag_model.initializers[global_name] = global_init
            for node in consumers:
                node.inputs.append({"name": scale_name,
                                    "shape": [n_blocks, n]})
                node.inputs.append({"name": global_name, "shape": [1]})

            print(
                f"Converted {onnx.TensorProto.DataType.Name(initializer.data_type)} "
                f"tensor '{name}' to nvfp4 with block scale '{scale_name}' and "
                f"global scale '{global_name}'"
            )
            converted_count += 1

        total = converted_count + streamed_count
        if streamed_count:
            print(f"Converted {total} tensors to nvfp4 weight-only "
                  f"({converted_count} in memory, {streamed_count} streamed "
                  f"and encoded on the way into the trailer)")
        else:
            print(f"Converted {total} tensors to nvfp4 weight-only")
        print(f"Preserved {skipped_count} tensors")
        print(f"Total initializers after quantization: {len(dag_model.initializers)}")


class KnWeightLayout:
    """Store every byte-format MatMul weight as [K, N] and clear its transB.

    # Why the runtime wants this

    An ONNX export keeps a Linear's weight in the checkpoint layout, [OC, K],
    and emits the transpose as a node. `fold_transpose_into_matmul` folds that
    node into the MatMul as `transB=1` instead of materializing the transpose,
    which is the right call for fp16 -- the tile stages the weight into shared
    memory once per (m, n) block, so a transposed read costs little.

    A *byte* weight's GEMV reads it once per output row out of L2/DRAM, so the
    layout is the whole story. Under transB=1 the split-K kernel has a narrow
    form: four columns per lane, and consecutive lanes `K` bytes apart, which
    makes every warp touch 32 separate cache lines. Measaured on the 27B at
    K=5120/N=10240 that is 33 GB/s on a 360 GB/s card. The same bytes as
    [K, N] let the WIDE form read 16 consecutive columns per lane: 213 GB/s,
    same kernel family, same instruction count otherwise.

    So for a byte-format weight (int8 or fp8) whose consumers all ask for
    transB=1, this pass rewrites the payload to [K, N] and sets transB=0. The
    product is unchanged -- B[k][n] is the same number either way -- and every
    scale entry keeps its output column.

    # The decision is about the PRODUCT, not the source shape

    "Does this need transposing?" is answered from the MatMul's own geometry,
    never from "the first dim looks like OC":

      1. A is [.., M, K]: K is A's last dim, which the runtime reads directly
         (ops/Matmul.hpp) and which ONNX's own shape rule guarantees. If A's
         last dim is not known (a symbolic/dynamic graph) the weight is left
         alone -- there is nothing to check the result against.
      2. B_operand is [.., N, K] under transB=1 and [.., K, N] under transB=0.
         Under transB=0 the weight is already what this pass wants; it is
         checked (B's first matrix dim == K) and left alone.
      3. Under transB=1 the payload is [N, K] on disk. After the flip it is
         [K, N], and the check that this is the right orientation is that the
         *other* dim is the one the MatMul uses as N: `B_dims[-2]` is the
         output-column count, which must match what the consumer computes.

    That is what keeps the two shapes the 27B exports that look like neither
    case straight: `(5120, 6144)` and `(5120, 17408)` feed MatMuls whose A is
    `[.., 6144]` / `[.., 17408]`, so K is the last dim of the *weight* and the
    graph already asks for transB=0. Rule 2 recognises them as [K, N] and the
    pass leaves them alone -- a rule based on "transpose anything whose first
    dim is bigger" would corrupt them.

    # Scope

    Only MatMul weights that reach their consumer as a 2-D B operand with
    transB=1 -- the same gate `Quantizer._match_weight_only` uses, and for the
    same reason: one initializer shared by two MatMuls with different transB has
    no single layout. A weight with a non-constant producer, a batched B, a Conv
    consumer, or a Gemm that survived lower_gemm_to_matmul is skipped. fp16 and
    4-bit weights are not touched at all; their kernels have their own layouts
    and their own gates.

    # Where the bytes move

    A deferred weight (the only way a 25 GB model converts at all) is
    reordered by weight_stream._write_quantized_transposed on its way into the
    trailer -- one band in RAM, the file positioned per row, peak RSS
    unchanged. A hydrated weight is reordered in memory here, which is fine
    because a model small enough to hold its weights is small enough to
    transpose one of them.

    Both paths quantize FIRST and transpose SECOND. That order is not a
    preference: the scale is a per-output-column absmax, and in the source
    [N, K] those columns are ROWS. Quantizing in the source layout lets the
    existing `quant_payload._amax` reduce the axis it was already written for,
    and every code keeps the scale of the column it belongs to. Transposing
    first would leave the absmax to run over K (a 5120-entry table for a
    10240-column weight), which is silent: the payload keeps its size, the
    artifact loads, and every weight decodes with a scale from the wrong
    direction.
    """

    # The element types whose kernels have a layout preference. Everything else
    # (fp16, fp32) keeps whatever the export chose.
    #
    # int4 IS here, and for the same reason the byte formats are: its kernel
    # unpacks only a [K, N] payload (`uInputB.data[(b_row + k * uPC.N) >> 3]`
    # walks columns within a K row) and ops/Matmul.hpp refuses transB for it.
    # The flip this pass performs is therefore not an optimization for 4-bit,
    # it is the only layout the format can be read in -- which is why
    # `_match_weight_only`'s "transB != 0" refusal is satisfiable at all on a
    # graph whose exporter emits the transpose as a node.
    _BYTE_TYPES = (onnx.TensorProto.INT8, onnx.TensorProto.FLOAT8E4M3FN,
                   onnx.TensorProto.FLOAT8E5M2, onnx.TensorProto.INT4)

    @staticmethod
    def is_byte_value_type(data_type) -> bool:
        return data_type in KnWeightLayout._BYTE_TYPES

    @staticmethod
    def _activation_k(dag_model, node, producer):
        """K as the MatMul sees it: the last dim of its A operand.

        Returns None when A's shape is unknown (a symbolic dim the converter
        could not resolve) -- the caller skips rather than guesses, because a
        wrong K here is a silently transposed weight.
        """
        if not node.inputs:
            return None
        ref = node.inputs[0]
        dims = list(ref.get("shape") or [])
        if not dims:
            # A node input may carry no shape when its producer is a graph
            # input or an op whose value_info the parser could not find (see
            # converter's "Input tensor not found" path). The producer's
            # recorded output shape is the same fact from the other side.
            src = producer.get(ref["name"])
            if src is not None:
                for out in src.outputs:
                    if out.get("name") == ref["name"]:
                        dims = list(out.get("shape") or [])
                        break
        if len(dims) < 2:
            return None
        k = int(dims[-1])
        return k if k > 0 else None

    @staticmethod
    def _output_n(node):
        """The MatMul's output last dim (N), or None when it is symbolic.

        The second witness to the orientation, for the case `_activation_k`
        cannot answer: under transB=1 the MatMul computes A @ B^T, so its
        output is [.., M, N] and the last dim is the weight's leading (N) dim.
        An o_proj weight arrives with A as `Reshape(..)` whose last dim the
        parser leaves symbolic (`[-1, -1, -1]`), so `_activation_k` returns None
        there while this still resolves -- the 50 weights MiniMax-H3's text
        encoder otherwise loses.

        What this does and does not prove. `fold_transpose_into_matmul` built
        transB=1 from `MatMul(A, Transpose(W))`, so shape inference had already
        derived the output's last dim from W's leading dim; a match is therefore
        NOT independent proof that `dims[0]` is N. It is still a real
        discriminator against the failure that matters -- a payload actually
        stored [K, N] under a spurious transB -- because then the output's last
        dim would be derived from `dims[1]` and the two would not line up. It
        cannot catch a graph whose shape inference is itself wrong, which is why
        the caller keeps the flip fail-closed (weight_stream._write_int4 raises
        rather than writing an orientation it was not told to produce).

        Read from the node's own output declaration.
        """
        outs = getattr(node, "outputs", None) or []
        if not outs:
            return None
        dims = list(outs[0].get("shape") or [])
        if not dims:
            return None
        n = dims[-1]
        try:
            n = int(n)
        except (TypeError, ValueError):
            return None
        return n if n > 0 else None

    @staticmethod
    def classify(node, weight_name, weight_dims, activation_k, output_n=None):
        """Should this weight be flipped? Returns (action, reason).

        action is one of
          "transpose"  -- payload is [N, K] and transB says so; flip it
          "keep"       -- the weight is already [K, N] and transB agrees
          "skip"       -- not this pass's business (unknown shape, not a plain
                          2-D B operand, ...)

        The decision reads the CONSUMER, never the source shape: the question
        is "what matrix does this MatMul want", and only the MatMul can say.
        `activation_k` is A's last dim (KnWeightLayout._activation_k), or None
        when the graph does not pin it. `output_n` is the MatMul's own output
        last dim, consulted only when `activation_k` is unknown -- see the
        transB=1 branch and `_output_n` for what it does and does not prove.
        """
        attrs = node.attributes or {}
        tb = int(attrs.get("transB", 0) or 0)
        if node.op_type != "MatMul":
            # MatMul only. A Gemm that survives lower_gemm_to_matmul carries an
            # alpha/beta/activation the MatMul lowering cannot express, and
            # gemm.comp is a different kernel whose transB handling this pass
            # has no measurement for. Every LLM Linear is a MatMul by this
            # point, so the restriction costs nothing and keeps an untested
            # code path untouched.
            return "skip", "not a MatMul"
        if len(node.inputs) < 2 or node.inputs[1]["name"] != weight_name:
            return "skip", "not the B operand"
        dims = [int(d) for d in weight_dims]
        if len(dims) != 2:
            return "skip", f"{dims} is not a plain 2-D matrix"
        k = activation_k
        if k is None:
            # A's K is symbolic (a Reshape/Mul chain whose last dim the parser
            # could not resolve), so the [dim == A.K] check cannot run. The
            # ORIENTATION is still decidable from the other side of the same
            # MatMul: under transB=1 the output is A @ B^T, so its last dim is
            # B's N, i.e. the weight's FIRST dim. That is the same "the *other*
            # dim is the one the MatMul uses as N" confirmation the class
            # docstring describes, and it is what lets an o_proj weight -- whose
            # A comes from a fully symbolic Reshape -- be flipped at all.
            #
            # Only transB=1 is answered this way. transB=0 would mean the
            # payload is already [K, N] and needs no flip, so an unverifiable K
            # there changes nothing; it stays "skip" rather than "keep" so the
            # pass never reports a layout it did not check.
            if tb == 1 and output_n is not None and dims[0] == output_n:
                return "transpose", (
                    f"[N, K]={dims} -> [K, N] with transB=0 (A's K symbolic; "
                    f"confirmed by output N={output_n} == {dims[0]})")
            return "skip", "A's K is not statically known"
        if tb == 0:
            # Already [K, N]; the transB=0 kernels index it that way. Confirm
            # the orientation instead of trusting it: a [N, K] payload sitting
            # under transB=0 would compute garbage, and no downstream check
            # would notice.
            if dims[0] != k:
                return "skip", (f"transB=0 but {dims} does not have K={k} "
                                f"leading; left as exported")
            return "keep", f"already [K, N] ({dims[0]}x{dims[1]}, K={k})"
        # transB=1: on disk the payload is [N, K], so its last dim is K.
        if dims[1] != k:
            return "skip", (f"transB=1 but {dims} does not have K={k} trailing; "
                            f"left as exported")
        return "transpose", f"[N, K]={dims} -> [K, N] with transB=0"

    @staticmethod
    def apply(dag_model, verbose=True) -> int:
        """Flip every byte weight whose consumers all ask for transB=1.

        Runs after the -q quantizers have fixed each weight's element type (it
        keys on the payload dtype, which the quantizer is what sets) and before
        the writer, which is where a deferred payload's bytes are produced.
        """
        producer = {}
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
        uses = defaultdict(list)
        for n in dag_model.nodes.values():
            for i, inp in enumerate(n.inputs):
                uses[inp["name"]].append((n, i))

        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        flipped = 0
        kept = 0
        skipped = Counter()
        for name, init in list(dag_model.initializers.items()):
            dtype = init.data_type
            entry = deferred.get(name)
            if entry is not None and entry.get("quant"):
                # A quantizing entry's payload type is the format's, not the
                # tensor's -- the tensor still spells the float it came from.
                dtype = entry.get("data_type", dtype)
            # A streamed nf4 weight is UINT4 storage with int4's layout
            # contract (the nibble kernel reads only [K, N]), so its [N, K]
            # source needs this flip for the same reason. Only the DEFERRED one:
            # an in-memory nf4 payload is already packed [K, N] by the
            # quantizer (and a UINT4 that is not nf4 is not ours to move).
            # A streamed nvfp4 weight (FLOAT4E2M1 storage, same nibble layout
            # and [K, N]-only contract) needs it for the same reason.
            streamed_nf4 = entry is not None and (
                (entry.get("quant") in ("kq2", "kq3", "kq4")
                 and dtype in (1002, 1003, 1004))
                or (entry.get("quant") == "nf4"
                 and dtype == onnx.TensorProto.UINT4)
                or (entry.get("quant") == "nvfp4"
                    and dtype == onnx.TensorProto.FLOAT4E2M1))
            if not (KnWeightLayout.is_byte_value_type(dtype) or streamed_nf4):
                continue
            readers = uses.get(name, [])
            if not readers:
                continue
            # Follow the pure-VIEW chain before asking about the consumer.
            #
            # The checkpoint's weights are stored [N, K] and reach their MatMul
            # either directly (constant folding folded the Transpose away) or
            # through an explicit `Transpose`. Both spell the SAME matrix, and
            # the 4-bit encoder handles both -- but this gate used to look only
            # at the direct consumer, so a weight whose Transpose survived (any
            # graph that did not come out of the folder: the sliced adaLN
            # prelude, `model.proj_out`, a hand-edited export) was rejected as
            # "consumed by ['Transpose']" and its deferred entry never got the
            # flip recorded. `weight_stream` then refused to encode it, so
            # `-q int4` aborted on a graph whose parts are individually fine.
            from . import weight_stream as _ws
            chain = _ws.view_chain_to_weight(uses, name)
            if chain is None:
                ops = {n.op_type for n, _ in readers}
                skipped[f"consumed by {sorted(ops - {'MatMul', 'Gemm'})}"] += 1
                continue
            node, operand = chain[-1]
            ops = {node.op_type}
            if not ops <= {"MatMul", "Gemm"}:
                skipped[f"consumed by {sorted(ops - {'MatMul', 'Gemm'})}"] += 1
                continue
            if operand != 1:
                # One initializer read in several places (or from A) has no
                # single B layout to choose.
                skipped["shared or not the B operand"] += 1
                continue
            if node.attributes.get("down_act"):
                skipped["SwiGLU fold (its own scale table ABI)"] += 1
                continue
            action, reason = KnWeightLayout.classify(
                node, name, init.dims,
                KnWeightLayout._activation_k(dag_model, node, producer),
                KnWeightLayout._output_n(node))
            if action == "skip":
                skipped[reason] += 1
                continue
            if action == "keep":
                kept += 1
                continue

            src_dims = [int(d) for d in init.dims]      # [N, K]
            new_dims = [src_dims[1], src_dims[0]]       # [K, N]
            if entry is not None and entry.get("quant"):
                # Deferred: the bytes are produced by the writer. Record where
                # the source is laid out and what the payload will be, and
                # leave the tensor alone -- nothing may read its values.
                if entry.get("transposed") is not True:
                    skipped["deferred entry is not a [N, K] source"] += 1
                    continue
                entry["src_dims"] = tuple(src_dims)
                entry["dims"] = tuple(new_dims)
                entry["transpose_payload"] = True
            elif entry is not None:
                skipped["deferred pass-through (no quantizer ran)"] += 1
                continue
            else:
                if dtype == onnx.TensorProto.INT4:
                    # An in-memory 4-bit payload is already PACKED nibbles, in
                    # the [K, N] order the quantizer wrote. `to_array(...).T`
                    # would transpose decoded values and then be re-packed as
                    # one byte per value -- a payload of the wrong size that
                    # the loader would refuse, or worse, a right-sized one full
                    # of nonsense. The quantizer only packs a weight whose
                    # consumer says transB=0, so this is unreachable; it is a
                    # skip rather than an assert so a graph from elsewhere
                    # degrades to "left as exported" instead of crashing.
                    skipped["in-memory 4-bit payload (already packed)"] += 1
                    continue
                arr = numpy_helper.to_array(init)
                if arr.ndim != 2 or arr.shape != tuple(src_dims):
                    skipped["payload does not match its declared dims"] += 1
                    continue
                new_init = numpy_helper.from_array(
                    np.ascontiguousarray(arr.T), name)
                new_init.data_type = dtype
                dag_model.initializers[name] = new_init
            # transB=0 is the [K, N] form. Deleting the key rather than writing
            # 0 keeps a weight that never had one (a direct export) identical
            # to itself across a reconvert.
            node.attributes.pop("transB", None)
            KnWeightLayout._retag_input(dag_model, node, name, new_dims)
            flipped += 1

        if verbose:
            print(f"[kn] {flipped} byte weight(s) rewritten as [K, N] with "
                  f"transB=0; {kept} already [K, N]")
            for reason, count in sorted(skipped.items(), key=lambda kv: -kv[1]):
                print(f"[kn]   {count} left as exported: {reason}")
        return flipped

    @staticmethod
    def _retag_input(dag_model, node, name, dims):
        """Update the shape the node records for the weight it reads.

        The runtime reshapes each input to the shape its consumer recorded
        (core/runtime.cpp's per-node reshape_view pre-pass), so a flipped
        payload must be re-declared as [K, N] on every node that reads it. The
        element count is unchanged, which is what reshape_view requires, and
        the alternative -- leaving [N, K] on the node -- is a silent wrong
        answer, not a cosmetic mismatch.
        """
        for inp in node.inputs:
            if inp["name"] == name:
                inp["shape"] = list(dims)


class DecodeTransbLayout:
    """Opt-in: re-lay small/mid-N linears as [N, K] with transB=1.

    KnWeightLayout deliberately lands every byte weight in [K, N] because the
    WIDE split-K GEMV reads 16 columns per lane there. That wins whenever a
    block covers a wide enough column stripe, but at decode (M=1) the small
    projections (hidden-sized N) cover only 128-256 B of each K row and the
    DRAM row buffer is mostly wasted. The same weight stored [N, K] lets the
    transB GEMV walk K contiguously instead: measured on the 560X, 1.4-2x
    faster for fp16 N>=2048 and int8 N in [2048, 6144].

    This pass is the reverse of KnWeightLayout: it takes an exported [K, N]
    weight that the kernels read with transB=0, transposes the payload to
    [N, K] and sets transB=1. It is OFF by default and device-tuned through
    the N band, because the crossover moves with the memory system (Apple's
    much wider bus prefers the WIDE form at large N).

    Only plain Linears qualify: one B consumer, no epilogue/fold attributes,
    a statically known K, and A's K leading the payload (the check that the
    matrix is really [K, N] and not a mis-declared transB=0). Deferred payloads
    are re-laid band-wise by weight_stream at write time, so a 1.6 GB artifact
    never enters RAM.
    """

    @staticmethod
    def apply(dag_model, min_n=2048, max_n_fp16=12288, max_n_byte=6144,
              verbose=True) -> int:
        producer = {}
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
        uses = defaultdict(list)
        for n in dag_model.nodes.values():
            for i, inp in enumerate(n.inputs):
                uses[inp["name"]].append((n, i))

        deferred = getattr(dag_model, "deferred_weights", {}) or {}
        moved = 0
        kept = 0
        skipped = Counter()
        from . import weight_stream as _ws
        for name, init in list(dag_model.initializers.items()):
            dtype = init.data_type
            entry = deferred.get(name)
            if entry is not None and entry.get("quant"):
                dtype = entry.get("data_type", dtype)
            byte = KnWeightLayout.is_byte_value_type(dtype)
            if not (byte or dtype == onnx.TensorProto.FLOAT16):
                continue
            if entry is not None:
                if entry.get("transposed") is True:
                    skipped["deferred source is already [N, K]"] += 1
                    continue
                if entry.get("out_bf16") or entry.get("keep_bf16"):
                    # The fp16 reverse writer re-lays raw 2-byte elements and
                    # has no bf16 rounding step; mixing the two would silently
                    # store fp16 bits where the reader expects bf16.
                    skipped["payload is re-encoded as bf16"] += 1
                    continue
                if any(entry.get(k) for k in
                       ("lane_major", "interleave", "stack", "kq_group",
                        "transpose_payload")):
                    skipped["deferred entry already re-laid"] += 1
                    continue
            readers = uses.get(name, [])
            if not readers:
                continue
            chain = _ws.view_chain_to_weight(uses, name)
            if chain is None:
                ops = {n.op_type for n, _ in readers}
                skipped[f"consumed by {sorted(ops - {'MatMul'})}"] += 1
                continue
            node, operand = chain[-1]
            if node.op_type != "MatMul":
                skipped[f"consumed by {node.op_type}"] += 1
                continue
            if operand != 1:
                skipped["shared or not the B operand"] += 1
                continue
            attrs = node.attributes or {}
            if set(attrs) - {"transB"}:
                # Anything else (epilogue, col_bias, down_act, ...) selects a
                # kernel path this pass has no measurements for.
                skipped[f"has attributes {sorted(set(attrs) - {'transB'})}"] += 1
                continue
            dims = [int(d) for d in init.dims]
            if len(dims) != 2:
                skipped[f"{dims} is not a plain 2-D matrix"] += 1
                continue
            kk, n = dims
            if int(attrs.get("transB", 0) or 0) == 1:
                kept += 1
                continue
            k = KnWeightLayout._activation_k(dag_model, node, producer)
            if k is None:
                skipped["A's K is not statically known"] += 1
                continue
            if kk != k:
                skipped[f"{dims} does not have K={k} leading"] += 1
                continue
            if not (min_n <= n <= (max_n_byte if byte else max_n_fp16)):
                skipped[f"N={n} outside the measured band"] += 1
                continue
            if byte and (kk % 4 or n % 4):
                skipped["byte payload needs K%4==0 and N%4==0"] += 1
                continue
            if not byte and (kk % 16 or n % 8):
                skipped["fp16 payload needs K%16==0 and N%8==0"] += 1
                continue

            new_dims = [n, kk]
            if entry is not None:
                entry["src_dims"] = (kk, n)
                entry["dims"] = (n, kk)
                entry["transpose_payload_to_nk"] = True
            else:
                arr = numpy_helper.to_array(init)
                if arr.ndim != 2 or arr.shape != (kk, n):
                    skipped["payload does not match its declared dims"] += 1
                    continue
                new_init = numpy_helper.from_array(
                    np.ascontiguousarray(arr.T), name)
                new_init.data_type = dtype
                dag_model.initializers[name] = new_init
            node.attributes["transB"] = 1
            KnWeightLayout._retag_input(dag_model, node, name, new_dims)
            moved += 1

        if verbose:
            print(f"[transb] {moved} weight(s) re-laid as [N, K] with transB=1; "
                  f"{kept} already [N, K]")
            for reason, count in sorted(skipped.items(), key=lambda kv: -kv[1]):
                print(f"[transb]   {count} left as exported: {reason}")
        return moved


class PreQuantizedWeights:
    """Import weights that arrive ALREADY quantized, as ONNX DequantizeLinear.

    A third-party quantized graph spells a Linear weight as
    `MatMul(X, DequantizeLinear(W_q, s[, zp]))`: the payload and the scale are
    initializers and the node is the only thing that makes them readable. vkop's
    buffer MatMul/Gemm/Conv kernels ARE that dequantizer, fed from the same two
    initializers with the scale appended last — the exact input shape Quantizer
    emits — so importing means deleting the node and re-pointing its consumers:

      INT8     + 1-D fp32 per-column scale  -> [A, W, s]   (MatMul, Gemm)
      INT8     + 1-D per-output-channel scale -> [X, W, (b), s]   (Conv)
      fp8 e4m3/e5m2 + the same              -> [A, W, s]   (MatMul)
      int4/nf4 + fp32 [K/g, N] group table  -> [A, W, s]   (MatMul)
      nvfp4 (e2m1 + e4m3 block + fp32 global) -> [A, W, s_e4m3, g] (MatMul)

    NVFP4 has two scale levels and an opset-23 DequantizeLinear scale is a
    float, so the format is spelled as a CHAIN of two nodes (NVIDIA ModelOpt's
    NVFP4QuantExporter writes exactly this, opset 23):

      s_f32 = DequantizeLinear(s_e4m3 [FLOAT8E4M3FN], g [fp32, one value])
      W_f   = DequantizeLinear(W [FLOAT4E2M1], s_f32, axis=-1, block_size=16)
      MatMul(X, [Cast(fp16)] [Transpose] W_f)

    Both levels are kept byte for byte: the e2m1 nibbles and the e4m3 bytes are
    only permuted (into [K, N] / [K/16, N] when the source is [N, K]) and the
    global is the source's fp32. A Transpose or an fp16/fp32 Cast between the
    second DQ and the MatMul is a view of the weight and is absorbed -- ModelOpt
    inserts the Cast to make the MatMul run in the model's half type. A graph
    whose first DQ was already evaluated (an fp32 block table on a single DQ) is
    imported only when every entry is exactly `e4m3 * g` for one fp32 g, which
    is what makes the split lossless; anything else is refused.

    External data: weight_stream.prepare never defers a pre-quantized payload
    (an int4/e2m1/e4m3 tensor is not a pass-through dtype and its reader is a
    DequantizeLinear, not a weight op), so it is hydrated and this pass sees its
    bytes whatever --stream-weights says. The cost is that such a payload sits
    in RAM during conversion -- for NVFP4 a quarter of the fp16 size.

    A [N, K] 4-bit weight is normalized rather than rejected: the packed payload
    and the scale table are both transposed and the consumer's transB flipped to
    0, because the nibble kernel walks a column down K (ops/MatMul.hpp refuses
    transB for 4-bit), and a [N, K] export with a folded Transpose is what a
    third-party Linear actually looks like by the time this pass runs.

    A DequantizeLinear whose payload a QuantizeLinear in the same graph produces
    is the exporter's ACTIVATION quantization, not a weight. That pair is left
    exactly as written: ops/QuantizeLinear.hpp runs both halves on the buffer
    backend, so such a graph converts and executes without this pass touching it.
    A per-axis activation scale or zero_point is the form refused here, because
    the kernel applies one value to every element and would otherwise fail on the
    first inference instead of at conversion.

    A payload of an integer width no vkop kernel decodes -- ORT's QDQ exporter
    writes the Conv/Gemm bias as QInt32 with a per-channel scale, into a slot that
    takes a float -- is a value, not storage, so the fold evaluates the node's own
    formula on the host and re-points its consumers at the result. That is the one
    case where dequantizing here costs nothing: no kernel loses a byte path.

    Everything the spec leaves undetermined is an error, not a guess:
      * a non-zero zero_point on a weight — every vkop weight format is
        symmetric (value = code * scale), so an offset payload belongs to the
        a8w8 family of operators, not to a fold (the offset of an integer
        CONSTANT is evaluated, because there is no kernel to misread it);
      * a payload that is a graph value with no QuantizeLinear producing it — a
        DQ over a bare value has no quantized bytes behind it, and no kernel can
        invent them;
      * a per-tensor or blocked scale for the byte formats, and a per-column
        scale for 4-bit — a kernel binds exactly the table its shader walks;
      * FLOAT4E2M1 on a single DequantizeLinear whose fp32 block table does not
        split exactly into e4m3 bytes times one fp32 global -- that is a
        different format from the one the kernel decodes, and rounding it onto
        NVFP4 would be re-quantizing; so is any NVFP4 chain whose block is not
        16, whose global is not one value, or whose consumer is not a MatMul;
      * a UINT4 payload that does not name itself nf4 in its vkop_dtype metadata
        — the ONNX element type says how the nibbles are stored, not what they
        mean, and only the codebook kernel reads a nibble as an index.
        A real NF4 checkpoint arrives as onnxruntime's MatMulBnb4 instead (ONNX
        has no NF4 type), which _fold_bnb4 imports code-for-code.

    Constant folding runs before this on the ONNX proto and does NOT evaluate
    DequantizeLinear (ConstantFolder._FOLDABLE_OPS), so the payload arrives as
    the initializer this pass needs. onnxsim, when installed, does evaluate it:
    that graph reaches the converter as a dequantized float weight, which is the
    same numbers without the quantized storage.
    """

    # ONNX element type -> (name for messages, the ops whose kernels dequantize
    # it). int8 is the only byte format Gemm reads, and the only one with a Conv
    # kernel: gemm.comp/conv2d.comp decode int8 and nothing else.
    _BYTE_WEIGHTS = {
        TensorProto.INT8: ("int8", ("MatMul", "Gemm", "Conv")),
        TensorProto.FLOAT8E4M3FN: ("float8e4m3fn", ("MatMul",)),
        TensorProto.FLOAT8E5M2: ("float8e5m2", ("MatMul",)),
    }
    _4BIT_WEIGHTS = (TensorProto.INT4, TensorProto.UINT4)

    # Integer widths ONNX permits as a DequantizeLinear payload that no vkop
    # weight kernel decodes -- so a constant on one of them is a value to
    # evaluate, not a payload to bind. ORT's QDQ exporter puts the Conv/Gemm bias
    # here (QInt32), in a slot that takes a float anyway.
    _CONSTANT_INT_TYPES = (TensorProto.INT32, TensorProto.UINT32,
                           TensorProto.INT16, TensorProto.UINT16)

    @staticmethod
    def _readers_for(data_type):
        """The op types whose kernel can read a payload of this element type."""
        readers = {"MatMul", "Gemm"}
        if data_type == TensorProto.INT8:
            readers.add("Conv")
        return readers

    @staticmethod
    def fold(dag_model) -> int:
        """Import every DequantizeLinear that describes a weight, leave the ones
        that describe an activation.

        Runs after fusion (so a DQ -> Transpose -> MatMul has already become a
        transB=1 operand) and before the -q dispatch, which is what keeps a graph
        that is already on a quantization grid from being re-quantized from the
        float its DQ node would have produced. Auto-detected: a graph with no
        DequantizeLinear is untouched.

        Returns the number of weights imported. An activation QDQ pair is not a
        weight and is not counted: it stays in the graph, and the runtime executes
        both halves (ops/QuantizeLinear.hpp).

        onnxruntime's com.microsoft::MatMulBnb4 (the bitsandbytes 4-bit export)
        is imported here too, first: it is the one way an ONNX file can carry
        NF4 codes, since ONNX has no NF4 element type. See _fold_bnb4.

        Every imported payload's FORMAT is recorded on
        `dag_model.prequantized_formats` (a Counter of "int8"/"float8e4m3fn"/
        "int4"/"nf4"/"nvfp4"), so apply_optimizations can tell the user when an
        explicit -q disagrees with what the graph already carries: the fold keeps
        the source bytes, so `-q int4` on an int8-pre-quantized file does not
        re-encode them and used to say nothing."""
        imported = PreQuantizedWeights._fold_bnb4(dag_model)
        return imported + PreQuantizedWeights._fold_dq(dag_model)

    @staticmethod
    def _note_format(dag_model, fmt):
        """Record one imported payload's on-disk format (see fold)."""
        counts = getattr(dag_model, "prequantized_formats", None)
        if counts is None:
            counts = Counter()
            dag_model.prequantized_formats = counts
        counts[fmt] += 1

    @staticmethod
    def _fold_dq(dag_model) -> int:
        dq_nodes = [
            node for node in dag_model.nodes.values()
            if node.op_type == "DequantizeLinear"
        ]
        if not dq_nodes:
            return 0

        producers = {}
        for node in dag_model.nodes.values():
            for out in node.outputs:
                producers[out["name"]] = node

        consumers = defaultdict(list)
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                consumers[inp["name"]].append(node)

        pairs = [
            node for node in dq_nodes
            if PreQuantizedWeights._is_activation_pair(node, producers)
        ]
        for node in pairs:
            PreQuantizedWeights._check_activation_pair(node, dag_model, producers)
        pair_names = {node.name for node in pairs}
        # NVFP4's first level -- DequantizeLinear(e4m3 block bytes, fp32 global)
        # -- is not a weight of its own: it is the scale input of an e2m1 DQ, and
        # the nvfp4 fold consumes both nodes. Found up front so the generic
        # weight loop does not reject it for feeding a DequantizeLinear.
        scale_dqs = PreQuantizedWeights._nvfp4_scale_dqs(
            dag_model, dq_nodes, pair_names, producers, consumers)
        weights = [node for node in dq_nodes
                   if node.name not in pair_names and node.name not in scale_dqs]
        if pair_names:
            print(
                f"Kept {len(pair_names)} activation QuantizeLinear/"
                f"DequantizeLinear pair(s) in the graph for the runtime"
            )
        if not weights:
            return 0

        for node in weights:
            PreQuantizedWeights._fold_one(dag_model, node, consumers, producers)
            del dag_model.nodes[node.name]
            if len(node.inputs) > 2:
                zp_name = node.inputs[2]["name"]
                # The zero point was only ever this node's input; once the node is
                # gone it is dead weight in the blob, so drop it.
                if all(c is node for c in consumers.get(zp_name, [])):
                    dag_model.initializers.pop(zp_name, None)

        if scale_dqs:
            # Every reader of each first-level DQ was an e2m1 DQ that has just
            # been folded (checked in _nvfp4_scale_dqs), so the node is dead;
            # its e4m3 source and fp32 global were copied into the MatMul's own
            # inputs and go too unless something else still names them.
            dead_inputs = set()
            for dq1 in scale_dqs.values():
                del dag_model.nodes[dq1.name]
                dead_inputs.update(inp["name"] for inp in dq1.inputs)
            live = {inp["name"] for n in dag_model.nodes.values()
                    for inp in n.inputs}
            live.update(o["name"] for o in dag_model.outputs)
            for name in dead_inputs - live:
                dag_model.initializers.pop(name, None)

        # The deleted nodes are still named in every dependency set built before
        # this pass.
        dag_model.build_dependencies()
        print(
            f"Imported {len(weights)} quantized weight(s) as weight-only "
            f"MatMul/Gemm/Conv inputs"
        )
        return len(weights)

    # onnxruntime's MatMulBnb4 `quant_type` values (Bnb_DataType_t in
    # blockwise_quant_block_bnb4.h; MatMulBnb4Quantizer.FP4 / .NF4).
    _BNB_FP4 = 0
    _BNB_NF4 = 1

    @staticmethod
    def _fold_bnb4(dag_model) -> int:
        """Import every com.microsoft::MatMulBnb4 as vkop's native nf4 MatMul.

        This is the 4-bit analog of --keep-bf16: the codes a bitsandbytes NF4
        checkpoint ships are COPIED (re-ordered, never re-quantized), and the
        node lands on exactly the [A, W_nf4, scale] input list `-q nf4` emits.

        The MatMulBnb4 contract, as onnxruntime 1.19 defines and executes it
        (verified against the CPU kernel; tests/test_bnb4_import.py pins each
        point against a session):

          * B is uint8 [ceil(N*K/2)]: the weight TRANSPOSED to [N, K] (what a
            torch Linear stores), flattened row-major and packed two codes per
            byte with the FIRST element in the HIGH nibble -- the opposite of an
            ONNX INT4/UINT4 tensor, whose even element is the low nibble.
          * absmax is [ceil(N*K/block_size)], element type T1 (= A's: float,
            float16 or bfloat16), one per block_size-run of that flattened
            [N, K] stream. With K % block_size == 0 a block is one output
            column's run of K -- exactly a vkop group -- so absmax[n*K/bs + g]
            is vkop's scale[g, n].
          * a weight is codebook[q] * absmax with bitsandbytes' NF4 codebook,
            which is Quantizer._NF4_CODEBOOK bit-for-bit (float32).
          * Y = A @ W for W the [K, N] matrix; A may carry leading batch dims.

        Every value the import has to trust is checked and every shape vkop's
        nibble kernel cannot read raises (see _fold_one_bnb4). Returns the number
        of nodes imported.

        External data: a uint8 B is not a pass-through dtype for weight_stream,
        so it is hydrated (read into memory, one tensor at a time) like every
        other 4-bit import, never streamed from its file -- the re-lay needs the
        bytes. The nf4 payload is half the size of the fp16 weight it replaces.
        """
        nodes = [n for n in dag_model.nodes.values()
                 if n.op_type == "MatMulBnb4"]
        if not nodes:
            return 0
        consumers = defaultdict(list)
        for node in dag_model.nodes.values():
            for inp in node.inputs:
                consumers[inp["name"]].append(node)

        # payload name -> (contract signature, scale name), so a B shared by two
        # MatMulBnb4 nodes is re-laid once and both point at the result.
        done = {}
        for node in nodes:
            PreQuantizedWeights._fold_one_bnb4(dag_model, node, consumers, done)

        # absmax tables were only ever these nodes' inputs; the scale table each
        # import wrote replaces them.
        for absmax_name in {sig[3] for sig, _ in done.values()}:
            readers = consumers.get(absmax_name, [])
            if all(r in nodes for r in readers):
                dag_model.initializers.pop(absmax_name, None)

        dag_model.build_dependencies()
        print(f"Imported {len(nodes)} MatMulBnb4 NF4 weight(s) as nf4 "
              f"weight-only MatMul inputs (codes copied, not re-quantized)")
        for _ in nodes:
            PreQuantizedWeights._note_format(dag_model, "nf4")
        return len(nodes)

    @staticmethod
    def _fold_one_bnb4(dag_model, node, consumers, done):
        attrs = node.attributes
        where = f"MatMulBnb4 '{node.name}'"
        missing = [a for a in ("K", "N", "block_size", "quant_type")
                   if attrs.get(a) is None]
        if missing:
            raise ValueError(
                f"{where} is missing required attribute(s) {missing}; the "
                f"packed stream cannot be laid out without them.")
        k, n = int(attrs["K"]), int(attrs["N"])
        block = int(attrs["block_size"])
        qt = int(attrs["quant_type"])

        if qt == PreQuantizedWeights._BNB_FP4:
            raise ValueError(
                f"{where}: quant_type=0 is bitsandbytes FP4, which has no vkop "
                f"kernel. It is NOT the E2M1 grid the nvfp4 kernel decodes: "
                f"bnb's FP4 table (normalized to absmax) is {{0, 1/192, 1/6, "
                f"1/4, 1/3, 1/2, 2/3, 1}} in its own code order -- E2M1/6's "
                f"smallest non-zero is 1/12, not 1/192 -- and nvfp4 also needs "
                f"16-value e4m3 block scales plus a per-tensor fp32 scale. Only "
                f"quant_type=1 (NF4) imports; re-export the checkpoint as NF4 "
                f"or convert the float weights with -q nf4.")
        if qt != PreQuantizedWeights._BNB_NF4:
            raise ValueError(
                f"{where}: quant_type={qt} is neither bitsandbytes FP4 (0) nor "
                f"NF4 (1).")
        transb = int(attrs.get("transB", 1))
        if transb != 1:
            # The schema defaults transB to 1 and onnxruntime's shape inference
            # refuses transB=0 for a [M, K] A; whatever a 0 would mean is a
            # layout nobody has run, so it is not guessed at.
            raise ValueError(
                f"{where}: transB={transb}. Only the schema default (1: B packs "
                f"the [N, K] transposed weight) is a layout onnxruntime "
                f"executes.")
        if len(node.inputs) != 3:
            raise ValueError(
                f"{where} has {len(node.inputs)} inputs; the op is [A, B, "
                f"absmax].")
        if k <= 0 or n <= 0:
            raise ValueError(f"{where}: K={k}, N={n} is not a matrix.")

        a_shape = node.inputs[0].get("shape") or []
        if a_shape and isinstance(a_shape[-1], int) and a_shape[-1] > 0 \
                and a_shape[-1] != k:
            raise ValueError(
                f"{where}: A's last dim is {a_shape[-1]} but K={k}.")

        b_name = node.inputs[1]["name"]
        s_name = node.inputs[2]["name"]
        payload = dag_model.initializers.get(b_name)
        if payload is None:
            raise ValueError(
                f"{where}: B '{b_name}' is computed at run time; only a constant "
                f"packed payload can be imported.")
        absmax_init = dag_model.initializers.get(s_name)
        if absmax_init is None:
            raise ValueError(
                f"{where}: absmax '{s_name}' is computed at run time; the nf4 "
                f"kernel binds a constant scale table.")

        signature = (k, n, block, s_name)
        if b_name in done:
            if done[b_name][0] != signature:
                raise ValueError(
                    f"{where}: B '{b_name}' is shared with another MatMulBnb4 "
                    f"that reads it as (K, N, block_size, absmax)="
                    f"{done[b_name][0]}, not {signature}; one payload cannot "
                    f"be re-laid two ways.")
            PreQuantizedWeights._bnb4_rewire(dag_model, node, b_name, k, n,
                                             done[b_name][1], n_groups=k // block)
            return
        others = [c for c in consumers.get(b_name, [])
                  if c.op_type != "MatMulBnb4"]
        if others:
            raise ValueError(
                f"{where}: B '{b_name}' is also read by "
                f"{sorted({c.op_type for c in others})}; the import re-lays the "
                f"payload in place, which those readers would then misread.")

        if payload.data_type != TensorProto.UINT8:
            raise ValueError(
                f"{where}: B is {PreQuantizedWeights._dt_name(payload.data_type)}"
                f"; MatMulBnb4 packs its codes into uint8.")
        # Gates the nibble kernel applies (ops/Matmul.hpp, Quantizer.
        # _match_weight_only): a group is a run of K inside ONE output column,
        # even, and a packed [K, N] row starts on a 32-bit word.
        if block <= 0 or block % 2:
            raise ValueError(
                f"{where}: block_size={block}; a vkop 4-bit group must be a "
                f"positive EVEN number of K values (the fp16 kernels read A two "
                f"halves per word).")
        if k % block:
            raise ValueError(
                f"{where}: K={k} is not a multiple of block_size={block}, so a "
                f"bnb block (a run of the flattened [N, K] stream) spans the end "
                f"of one output column and the start of the next. A vkop group "
                f"scales one column's run of K; such a block has no equivalent "
                f"scale table.")
        if n % 8:
            raise ValueError(
                f"{where}: N={n} is not a multiple of 8, so a packed [K, N] row "
                f"would not start on a 32-bit word (the nibble kernel's unit).")

        raw = numpy_helper.to_array(payload).reshape(-1)
        want_bytes = (n * k + 1) // 2
        if raw.size != want_bytes:
            raise ValueError(
                f"{where}: B holds {raw.size} bytes, but K={k} x N={n} at two "
                f"codes per byte is {want_bytes}.")
        n_groups = k // block
        if absmax_init.data_type == TensorProto.BFLOAT16:
            # bf16 IS the top half of an fp32, so widening is exact.
            bits = np.frombuffer(absmax_init.raw_data, dtype=np.uint16) \
                if absmax_init.raw_data else \
                np.asarray(absmax_init.int32_data, dtype=np.uint16)
            absmax = (bits.astype(np.uint32) << 16).view(np.float32)
        elif absmax_init.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16):
            # fp16 -> fp32 is exact as well.
            absmax = numpy_helper.to_array(absmax_init).astype(np.float32)
        else:
            raise ValueError(
                f"{where}: absmax is "
                f"{PreQuantizedWeights._dt_name(absmax_init.data_type)}; the op "
                f"types it as A's float/float16/bfloat16.")
        absmax = absmax.reshape(-1)
        if absmax.size != n * n_groups:
            raise ValueError(
                f"{where}: absmax has {absmax.size} entries, but N={n} x "
                f"K/block_size={n_groups} blocks is {n * n_groups}.")
        PreQuantizedWeights._require_finite(absmax, b_name, "MatMulBnb4 nf4")

        if f"{b_name}_scale" in dag_model.initializers:
            raise ValueError(
                f"{where}: the scale table's name '{b_name}_scale' is already "
                f"an initializer in this graph.")

        codes = PreQuantizedWeights._bnb4_codes_kn(raw, k, n)
        scale = np.ascontiguousarray(absmax.reshape(n, n_groups).T)

        # Same writer -q nf4 uses, so the payload bytes, the UINT4 + vkop_dtype
        # declaration and the `<B>_scale` table are one contract by construction.
        node.op_type = "MatMul"
        node.attributes = {}
        node.inputs = node.inputs[:2]
        node.inputs[1] = {"name": b_name, "shape": [k, n],
                          "dtype": TensorProto.UINT4, "value_dynamic": False}
        scale_name = Quantizer._pack_4bit_weight(
            dag_model, b_name, [node], [k, n], codes, scale, "nf4")
        done[b_name] = (signature, scale_name)

    @staticmethod
    def _bnb4_rewire(dag_model, node, b_name, k, n, scale_name, n_groups):
        """A second MatMulBnb4 over an already-imported payload."""
        node.op_type = "MatMul"
        node.attributes = {}
        node.inputs = [
            node.inputs[0],
            {"name": b_name, "shape": [k, n], "dtype": TensorProto.UINT4,
             "value_dynamic": False},
            {"name": scale_name, "shape": [n_groups, n]},
        ]

    @staticmethod
    def _bnb4_codes_kn(raw, k, n):
        """bnb's packed [N, K] stream -> the [K, N] grid of NF4 indices.

        The first element of each byte is its HIGH nibble (bitsandbytes'
        order). The transpose moves each code to its [K, N] slot; the values are
        untouched, which is the whole point of the import."""
        raw = np.asarray(raw, dtype=np.uint8)
        nib = np.empty(raw.size * 2, dtype=np.uint8)
        nib[0::2] = raw >> 4
        nib[1::2] = raw & 0x0F
        return np.ascontiguousarray(nib[: n * k].reshape(n, k).T)

    @staticmethod
    def _is_activation_pair(node, producers) -> bool:
        """Is this DequantizeLinear the float side of a QuantizeLinear in THIS
        graph? That is what an exporter's activation quantization looks like --
        `producer -> QuantizeLinear -> DequantizeLinear -> consumer` -- and it is
        a different thing from a quantized weight, whose payload is an initializer
        and whose DQ node the fold deletes. Only a pair with its Q in the graph
        counts, because a DQ over a bare graph value has no quantized producer to
        execute and no meaning; that one stays the error it was."""
        if len(node.inputs) < 2:
            return False
        q = producers.get(node.inputs[0]["name"])
        return q is not None and q.op_type == "QuantizeLinear"

    @staticmethod
    def _check_activation_pair(node, dag_model, producers):
        """Reject a pair the runtime op refuses, at conversion instead of at the
        first execute().

        ops/QuantizeLinear.hpp applies inputs[1][0] to every element and throws
        when that table has more than one entry, so a per-axis activation scale is
        a model that loads and then fails on its first inference. Say which node
        is the problem."""
        q = producers[node.inputs[0]["name"]]
        for pair in (q, node):
            for side, index in (("scale", 1), ("zero_point", 2)):
                if len(pair.inputs) <= index:
                    continue
                name = pair.inputs[index]["name"]
                init = dag_model.initializers.get(name)
                if init is None:
                    continue
                entries = 1
                for d in init.dims:
                    entries *= int(d)
                if entries > 1:
                    raise ValueError(
                        f"'{pair.name}': per-axis activation {side} '{name}' has "
                        f"{entries} entries, and the QuantizeLinear kernel applies "
                        f"one per-tensor value to every element."
                    )

    @staticmethod
    def _fold_one(dag_model, node, consumers, producers=None):
        out_name = node.outputs[0]["name"]
        if len(node.inputs) < 2:
            raise ValueError(
                f"DequantizeLinear '{node.name}' has {len(node.inputs)} input(s); "
                f"the op needs a quantized tensor and its scale"
            )
        x_name = node.inputs[0]["name"]
        s_name = node.inputs[1]["name"]

        payload = dag_model.initializers.get(x_name)
        if payload is None:
            src = (producers or {}).get(x_name)
            if src is None:
                origin = "it is a graph input"
            else:
                origin = f"it is produced by {src.op_type} '{src.name}'"
            hint = ""
            if src is not None and src.op_type.endswith("FP4DynamicQuantize"):
                # trt::TRT_FP4DynamicQuantize: ModelOpt's NVFP4 activation
                # quantizer (NVFP4_DEFAULT_CFG, i.e. W4A4). A TensorRT plugin
                # with no ONNX definition and no vkop kernel.
                hint = (" That is TensorRT's dynamic NVFP4 ACTIVATION quantizer "
                        "(W4A4, e.g. ModelOpt's NVFP4_DEFAULT_CFG); vkop imports "
                        "NVFP4 weights only, so re-export weight-only "
                        "(W4A16_NVFP4_CFG) or without input quantizers.")
            raise ValueError(
                f"DequantizeLinear '{node.name}': '{x_name}' is a graph value with "
                f"no QuantizeLinear producing it ({origin}). A QDQ pair on an "
                f"activation is left for ops/QuantizeLinear.hpp to run; a bare "
                f"value has no quantized bytes behind it, so there is nothing to "
                f"import.{hint}"
            )
        # NVFP4's scale is normally a graph VALUE (the first DQ of the chain),
        # so it is dispatched before the constant-scale requirement below.
        if payload.data_type == TensorProto.FLOAT4E2M1:
            PreQuantizedWeights._fold_nvfp4(
                dag_model, node, consumers, producers or {})
            PreQuantizedWeights._note_format(dag_model, "nvfp4")
            return
        scale_init = dag_model.initializers.get(s_name)
        if scale_init is None:
            raise ValueError(
                f"DequantizeLinear '{node.name}': scale '{s_name}' is computed at "
                f"run time, and a weight-only kernel binds a constant scale table."
            )

        # An integer constant no vkop kernel decodes. ORT's QDQ exporter writes a
        # quantized Conv/Gemm BIAS this way (QInt32 payload, per-channel scale),
        # and the slot it feeds takes a float, not a weight -- so the only honest
        # import is the node's own definition, evaluated on the host. This cannot
        # cost bandwidth or change a kernel's contract, which is why it is not a
        # judgement call the way an int8 weight is.
        if payload.data_type in PreQuantizedWeights._CONSTANT_INT_TYPES:
            PreQuantizedWeights._fold_dequantized_constant(
                dag_model, node, payload, scale_init, consumers
            )
            return

        PreQuantizedWeights._check_zero_point(dag_model, node, payload)
        PreQuantizedWeights._check_output_dtype(node)

        cs = consumers.get(out_name, [])
        if not cs:
            raise ValueError(
                f"DequantizeLinear '{node.name}': nothing reads '{out_name}', so "
                f"there is no weight to import"
            )
        ops = {c.op_type for c in cs}
        readers = PreQuantizedWeights._readers_for(payload.data_type)
        if not ops <= readers:
            raise ValueError(
                f"DequantizeLinear '{node.name}' feeds {sorted(ops)}; a quantized "
                f"payload is only readable by MatMul/Gemm weight-only kernels"
                f"{'' if 'Conv' in readers else ' (only int8 has a Conv kernel)'}."
            )
        for c in cs:
            uses = [i for i, inp in enumerate(c.inputs) if inp["name"] == out_name]
            if uses != [1]:
                raise ValueError(
                    f"'{c.name}' reads the dequantized weight '{out_name}' at "
                    f"input(s) {uses}; it has to be the single B operand, because "
                    f"on the A side there is no per-column scale to index."
                )
        transb = {int(c.attributes.get("transB", 0) or 0) for c in cs}
        if len(transb) != 1:
            raise ValueError(
                f"DequantizeLinear '{node.name}': its consumers disagree on "
                f"transB={sorted(transb)}, and transB is what says which physical "
                f"axis holds the output columns the scale indexes."
            )
        tb = transb.pop()
        dims = [int(d) for d in payload.dims]
        # A Conv weight is the kernel itself, [OC, IC/group, KH, KW], so it has
        # no transB and its scale is per output channel rather than per output
        # column -- a different enough contract that it gets its own branch.
        conv_weight = "Conv" in ops
        if conv_weight and ops != {"Conv"}:
            raise ValueError(
                f"'{x_name}': the payload is read by {sorted(ops)}. A Conv weight "
                f"is a 4-D kernel and cannot be shared with a GEMM-family reader, "
                f"which indexes the same table by output column."
            )
        if not conv_weight and len(dims) != 2:
            raise ValueError(
                f"DequantizeLinear '{node.name}': payload '{x_name}' has rank "
                f"{len(dims)} ({dims}); a batched weight would need one scale "
                f"table per batch, which the shaders do not read."
            )

        if payload.data_type in PreQuantizedWeights._BYTE_WEIGHTS:
            label, kernels = PreQuantizedWeights._BYTE_WEIGHTS[payload.data_type]
            if not ops <= set(kernels):
                raise ValueError(
                    f"'{x_name}': {label} is dequantized by "
                    f"{'/'.join(kernels)} only, but its consumers are "
                    f"{sorted(ops)}"
                )
            if conv_weight:
                PreQuantizedWeights._fold_conv_int8(
                    dag_model, node, cs, payload, scale_init, dims, label
                )
            else:
                PreQuantizedWeights._fold_per_axis(
                    dag_model, node, cs, payload, scale_init, dims, tb, label
                )
            PreQuantizedWeights._note_format(dag_model, label)
        elif payload.data_type in PreQuantizedWeights._4BIT_WEIGHTS:
            label = PreQuantizedWeights._nibble_name(payload, node)
            if ops != {"MatMul"}:
                raise ValueError(
                    f"'{x_name}': {label} is dequantized by MatMul only, but its "
                    f"consumers are {sorted(ops)}"
                )
            PreQuantizedWeights._fold_blocked_4bit(
                dag_model, node, cs, payload, scale_init, dims, tb, label
            )
            PreQuantizedWeights._note_format(dag_model, label)
        else:
            raise ValueError(
                f"'{x_name}': payload type "
                f"{PreQuantizedWeights._dt_name(payload.data_type)} has no vkop "
                f"dequantization kernel (int8, fp8 e4m3/e5m2, int4, nf4 and nvfp4 only)."
            )

    @staticmethod
    def _check_zero_point(dag_model, node, payload):
        """A weight's zero point has to be a constant of the payload's type that
        is zero everywhere: every vkop weight kernel is symmetric."""
        if len(node.inputs) <= 2:
            return
        x_name = payload.name
        zp_name = node.inputs[2]["name"]
        zp = dag_model.initializers.get(zp_name)
        if zp is None:
            raise ValueError(
                f"DequantizeLinear '{node.name}': zero_point '{zp_name}' is "
                f"computed at run time; a constant offset the shader never "
                f"subtracts is a wrong answer by construction."
            )
        if zp.data_type != payload.data_type:
            raise ValueError(
                f"DequantizeLinear '{node.name}': zero_point '{zp_name}' is "
                f"{PreQuantizedWeights._dt_name(zp.data_type)} while the payload "
                f"is {PreQuantizedWeights._dt_name(payload.data_type)}; ONNX "
                f"requires them to match, and reading one as the other is "
                f"silent corruption."
            )
        if not PreQuantizedWeights._is_all_zero(zp):
            raise ValueError(
                f"DequantizeLinear '{node.name}': non-zero zero_point on "
                f"'{x_name}'. Every vkop weight format is symmetric "
                f"(value = code * scale), so an offset payload is the "
                f"a8w8/GPTQ family of kernels, not a fold."
            )

    @staticmethod
    def _check_output_dtype(node):
        """The dequantized product's type. The fold leaves the multiply to the
        shader, which does it in fp32, so a float target is equal-or-better
        precision: fp16 and bf16 alike only round the dequantized weight, and
        neither rounding is reproduced (bf16 is the coarser of the two, which
        makes the kernel's fp32 product the closer to the exact q * s). Anything
        else (an int output) says the exporter rounded the weight through a
        layout the kernel does not reproduce."""
        out_dtype = int(node.attributes.get("output_dtype", 0) or 0)
        if out_dtype not in (
            0,
            TensorProto.FLOAT,
            TensorProto.FLOAT16,
            TensorProto.BFLOAT16,
            TensorProto.DOUBLE,
        ):
            raise ValueError(
                f"DequantizeLinear '{node.name}' declares output_dtype "
                f"{PreQuantizedWeights._dt_name(out_dtype)}; the weight-only "
                f"kernels produce a float (fp32/fp16/bf16) and cannot "
                f"reproduce that rounding."
            )

    @staticmethod
    def _block_size(node, payload_name, what):
        """The blocked-quantization length. ONNX declares `block_size` as ONE
        int, and that is what the importer reads off a real graph; a
        one-element list is accepted too (the attribute arrives that way from
        code that builds a DAG by hand). Anything else names no single block."""
        block = node.attributes.get("block_size")
        if isinstance(block, (list, tuple)):
            block = block[0] if len(block) == 1 else None
        if isinstance(block, bool) or not isinstance(block, (int, np.integer)):
            raise ValueError(
                f"'{payload_name}': {what} weight is blocked, so the op needs "
                f"exactly one block_size; got "
                f"{node.attributes.get('block_size')!r}"
            )
        return int(block)

    # ------------------------------------------------------------------
    # NVFP4: DequantizeLinear(e4m3 block bytes, fp32 global) feeding the scale
    # of DequantizeLinear(e2m1 payload, ., block_size=16), read by MatMul.
    # ------------------------------------------------------------------

    # bf16 is a view like fp16: it only rounds the dequantized weight, which
    # the kernel's fp32 multiply does at least as precisely. A bf16 ModelOpt
    # export writes exactly this Cast(to=BFLOAT16) between DQ and MatMul.
    _NVFP4_VIEW_CASTS = (TensorProto.FLOAT, TensorProto.FLOAT16,
                         TensorProto.BFLOAT16)

    @staticmethod
    def _nvfp4_scale_dqs(dag_model, dq_nodes, pair_names, producers, consumers):
        """The first-level DQs of every NVFP4 chain, by name.

        A DQ qualifies when it produces the scale of an e2m1-payload DQ. Every
        reader of its output has to be such a DQ, because the fold deletes it:
        a second reader -- something that wants the fp32 block table itself --
        would be left reading a value nobody computes any more."""
        e2m1 = []
        for node in dq_nodes:
            if node.name in pair_names or len(node.inputs) < 2:
                continue
            payload = dag_model.initializers.get(node.inputs[0]["name"])
            if payload is not None and payload.data_type == TensorProto.FLOAT4E2M1:
                e2m1.append(node)
        e2m1_names = {node.name for node in e2m1}
        found = {}
        for node in e2m1:
            dq1 = producers.get(node.inputs[1]["name"])
            if dq1 is None or dq1.op_type != "DequantizeLinear":
                continue
            out = dq1.outputs[0]["name"]
            for reader in consumers.get(out, []):
                uses = [i for i, inp in enumerate(reader.inputs)
                        if inp["name"] == out]
                if reader.name not in e2m1_names or uses != [1]:
                    raise ValueError(
                        f"DequantizeLinear '{dq1.name}' is the e4m3 block scale "
                        f"of NVFP4 weight '{node.inputs[0]['name']}', but "
                        f"'{reader.name}' ({reader.op_type}) also reads its "
                        f"output '{out}' at input(s) {uses}. The import moves the "
                        f"e4m3 bytes into the MatMul and deletes this node, so "
                        f"only e2m1 DequantizeLinear scale inputs may read it."
                    )
            if any(o["name"] == out for o in dag_model.outputs):
                raise ValueError(
                    f"DequantizeLinear '{dq1.name}': its block scale '{out}' is "
                    f"a graph output, and the NVFP4 import deletes the node.")
            found[dq1.name] = dq1
        return found

    @staticmethod
    def strip_fp4_operand_casts(model) -> int:
        """Undo the ACTIVATION half of ModelOpt's fp4-GEMM operand casts, on
        the proto, before any fusion can swallow the Cast.

        NVFP4QuantExporter.post_process (`_cast_input_dtypes`, ModelOpt 0.48)
        puts a Cast(to=FLOAT16) on input 0 AND input 1 of every Gemm/MatMul
        whose weight it rewrote into the two-DQ chain -- TensorRT's fp4 GEMM
        runs in half -- also in an fp32 model, where the node's output and a
        Gemm bias stay FLOAT. The weight-side Cast is a view _nvfp4_readers
        absorbs. The activation-side one makes the consumer take an FP16 A and
        produce a FLOAT output; under -q fp32 (no FP16-domain pass) that
        artifact converts and then produces all-NaN output (measured on a real
        ModelOpt export), and under the default domain it is a no-op Cast
        dispatch. Only a Cast whose source is a FLOAT tensor and whose consumer
        reads an E2M1 DequantizeLinear (through Cast/Transpose views) as input
        1, and whose own output is declared FLOAT (or, undeclared, whose Gemm
        bias is FLOAT), is bypassed; the Cast node itself goes when nothing
        else reads it. A source of unknown width is left alone: under -q fp32
        the converter's mixed-width check then refuses the node rather than
        shipping it (GraphFp16.mixed_width_conflicts).
        Returns the number of operands re-pointed."""
        g = model.graph
        inits = {i.name: i for i in g.initializer}
        prod = {o: n for n in g.node for o in n.output}
        elem = {v.name: v.type.tensor_type.elem_type
                for v in list(g.input) + list(g.value_info) + list(g.output)}
        for i in g.initializer:
            elem.setdefault(i.name, i.data_type)

        def fp4_weight(name):
            n = prod.get(name)
            while n is not None and n.op_type in ("Cast", "Transpose"):
                n = prod.get(n.input[0])
            if n is None or n.op_type != "DequantizeLinear":
                return False
            w = inits.get(n.input[0])
            return w is not None and w.data_type == TensorProto.FLOAT4E2M1

        changed, casts = 0, set()
        for node in g.node:
            if node.op_type not in ("Gemm", "MatMul") or len(node.input) < 2:
                continue
            if not fp4_weight(node.input[1]):
                continue
            c = prod.get(node.input[0])
            if c is None or c.op_type != "Cast":
                continue
            to = next((a.i for a in c.attribute if a.name == "to"), None)
            # A bf16 operand Cast is the same exporter artifact as the fp16
            # one: the GEMM is declared FLOAT either way (checked below).
            if (to not in (TensorProto.FLOAT16, TensorProto.BFLOAT16)
                    or elem.get(c.input[0]) != TensorProto.FLOAT):
                continue
            # Only where the GEMM itself is declared FLOAT (an fp32 model): a
            # half-typed GEMM inside fp32 I/O is a coherent fp16 island and its
            # Cast is a real domain boundary, not an exporter artifact.
            # An export without value_info leaves the output undeclared until
            # shape inference (which runs later, in optimize_model); a Gemm's
            # FLOAT bias -- which ModelOpt leaves alone -- says the same thing.
            out_elem = elem.get(node.output[0])
            if not out_elem and node.op_type == "Gemm" and len(node.input) > 2:
                out_elem = elem.get(node.input[2])
            if out_elem != TensorProto.FLOAT:
                continue
            node.input[0] = c.input[0]
            casts.add(c.output[0]); changed += 1
        if changed:
            read = {i for n in g.node for i in n.input} | {o.name for o in g.output}
            dead = [n for n in g.node if n.op_type == "Cast" and n.output[0] in casts
                    and n.output[0] not in read]
            for n in dead:
                g.node.remove(n)
            gone = {n.output[0] for n in dead}
            for vi in [v for v in g.value_info if v.name in gone]:
                g.value_info.remove(vi)
            print(f"[nvfp4] bypassed {changed} fp16 activation Cast(s) the "
                  f"exporter put in front of fp4 GEMMs ({len(dead)} removed)")
        return changed

    @staticmethod
    def _nvfp4_readers(dag_model, node, consumers):
        """The MatMuls that read this DQ's output, through any Transpose/Cast
        views, with the layout each one sees.

        Returns ([(matmul, tb)], [view nodes]) where tb is 1 when the MatMul's
        effective B is the TRANSPOSE of the payload as stored: an odd number of
        Transposes on the way, XOR the MatMul's own transB. A Cast to
        fp16/bf16/fp32 only rounds the dequantized weight, which the kernel's fp32 multiply
        does at least as precisely (the same rule as output_dtype); a Cast to
        anything else is a rounding the kernel does not reproduce."""
        out_names = {o["name"] for o in dag_model.outputs}
        matmuls, views = [], []
        stack = [(node.outputs[0]["name"], 0)]
        while stack:
            name, parity = stack.pop()
            if name in out_names:
                raise ValueError(
                    f"'{name}', the dequantized NVFP4 weight of "
                    f"'{node.name}', is a graph output; the import replaces it "
                    f"with MatMul inputs, so nothing could produce it.")
            readers = consumers.get(name, [])
            if not readers:
                raise ValueError(
                    f"DequantizeLinear '{node.name}': nothing reads '{name}', so "
                    f"there is no weight to import")
            for c in readers:
                uses = [i for i, inp in enumerate(c.inputs) if inp["name"] == name]
                if c.op_type == "Transpose":
                    perm = c.attributes.get("perm")
                    if perm is not None and list(perm) != [1, 0]:
                        raise ValueError(
                            f"'{c.name}' permutes the NVFP4 weight with perm="
                            f"{list(perm)}; only the 2-D transpose is a layout "
                            f"the import can absorb.")
                    views.append(c)
                    stack.append((c.outputs[0]["name"], parity ^ 1))
                elif c.op_type == "Cast":
                    to = int(c.attributes.get("to", 0) or 0)
                    if to not in PreQuantizedWeights._NVFP4_VIEW_CASTS:
                        raise ValueError(
                            f"'{c.name}' casts the NVFP4 weight to "
                            f"{PreQuantizedWeights._dt_name(to)}; the kernel "
                            f"multiplies in fp32 and hands fp16/fp32 on, and "
                            f"cannot reproduce that rounding.")
                    views.append(c)
                    stack.append((c.outputs[0]["name"], parity))
                elif c.op_type == "MatMul":
                    if uses != [1]:
                        raise ValueError(
                            f"'{c.name}' reads the NVFP4 weight '{name}' at "
                            f"input(s) {uses}; it has to be the single B operand, "
                            f"because on the A side there is no per-column scale "
                            f"to index.")
                    tb = int(c.attributes.get("transB", 0) or 0)
                    matmuls.append((c, parity ^ tb))
                else:
                    raise ValueError(
                        f"'{name}' (from DequantizeLinear '{node.name}') feeds "
                        f"{c.op_type} '{c.name}'; an NVFP4 payload is dequantized "
                        f"by MatMul only (through Transpose/Cast views at most).")
        return matmuls, views

    @staticmethod
    def _fp8_bytes(init):
        """An fp8 initializer's bytes. ONNX allows raw_data or int32_data (one
        byte per int32 entry); either way each entry is one e4m3 bit pattern."""
        if init.raw_data:
            return np.frombuffer(init.raw_data, dtype=np.uint8).copy()
        return np.asarray(list(init.int32_data), dtype=np.int64).astype(np.uint8)

    @staticmethod
    def _e4m3_decode(codes):
        """Signed e4m3 bytes as float32 (the shader's e4m3_val)."""
        lut, _ = Quantizer._fp8_lut(4, 3, 448.0)
        mag = lut[codes & 0x7F]
        return np.where(codes & 0x80, -mag, mag).astype(np.float32)

    @staticmethod
    def _nvfp4_two_level(dag_model, dq1, x_name, want):
        """(e4m3 bytes shaped `want`, fp32 global) from the chain's first DQ."""
        if len(dq1.inputs) < 2:
            raise ValueError(
                f"DequantizeLinear '{dq1.name}' has {len(dq1.inputs)} input(s); "
                f"NVFP4's first level is DequantizeLinear(e4m3 block scale, "
                f"fp32 global)")
        b_name, g_name = dq1.inputs[0]["name"], dq1.inputs[1]["name"]
        b_init = dag_model.initializers.get(b_name)
        g_init = dag_model.initializers.get(g_name)
        if b_init is None or g_init is None:
            raise ValueError(
                f"DequantizeLinear '{dq1.name}': the NVFP4 block scale of "
                f"'{x_name}' is computed at run time ('{b_name}', '{g_name}' must "
                f"both be constants); a weight-only kernel binds constant "
                f"tables.")
        if b_init.data_type != TensorProto.FLOAT8E4M3FN:
            raise ValueError(
                f"'{x_name}': NVFP4 block scale '{b_name}' is "
                f"{PreQuantizedWeights._dt_name(b_init.data_type)}; the format "
                f"stores one FLOAT8E4M3FN byte per 16-value block.")
        PreQuantizedWeights._check_zero_point(dag_model, dq1, b_init)
        if dq1.attributes.get("block_size"):
            raise ValueError(
                f"DequantizeLinear '{dq1.name}' is blocked; NVFP4's second scale "
                f"level is ONE fp32 per tensor.")
        if list(int(d) for d in b_init.dims) != list(want):
            raise ValueError(
                f"'{x_name}': NVFP4 block scale '{b_name}' is "
                f"{list(b_init.dims)}, expected {list(want)} (one e4m3 byte per "
                f"(16-value K block, output column))")
        if g_init.data_type not in (TensorProto.FLOAT, TensorProto.FLOAT16,
                                    TensorProto.BFLOAT16):
            raise ValueError(
                f"'{x_name}': NVFP4 global scale '{g_name}' is "
                f"{PreQuantizedWeights._dt_name(g_init.data_type)}; the kernel "
                f"binds one fp32 (fp16/bf16 are widened exactly).")
        g = _float_init_to_f32(g_init)
        if g.size != 1:
            raise ValueError(
                f"'{x_name}': NVFP4 global scale '{g_name}' has {g.size} entries "
                f"({list(g.shape)}); the format's second level is one value per "
                f"tensor, and a per-axis table there has no kernel slot.")
        g32 = np.float32(g.reshape(-1)[0])
        if not np.isfinite(g32):
            raise ValueError(
                f"'{x_name}': NVFP4 global scale '{g_name}' is {float(g32)}")
        out_dt = int(dq1.attributes.get("output_dtype", 0) or 0) or g_init.data_type
        if out_dt not in (TensorProto.FLOAT, TensorProto.FLOAT16,
                          TensorProto.BFLOAT16):
            raise ValueError(
                f"DequantizeLinear '{dq1.name}' produces "
                f"{PreQuantizedWeights._dt_name(out_dt)} block scales; the kernel "
                f"forms e4m3 * global in fp32 and cannot reproduce that rounding.")
        codes = PreQuantizedWeights._fp8_bytes(b_init)
        if codes.size != int(np.prod(want)):
            raise ValueError(
                f"'{x_name}': NVFP4 block scale '{b_name}' carries {codes.size} "
                f"bytes for a {list(want)} table")
        PreQuantizedWeights._check_e4m3_finite(codes, b_name, x_name)
        if out_dt in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            # ONNX rounds the first DQ's product to the half type; the kernel
            # keeps it in fp32. Equal only when no product needs the rounding.
            prod = PreQuantizedWeights._e4m3_decode(codes) * g32
            if out_dt == TensorProto.FLOAT16:
                with np.errstate(over="ignore"):
                    rounded = prod.astype(np.float16).astype(np.float32)
                half = "fp16"
            else:
                rounded = _round_through_bf16(prod)
                half = "bf16"
            if not np.array_equal(rounded, prod):
                raise ValueError(
                    f"DequantizeLinear '{dq1.name}' rounds e4m3 * global to "
                    f"{half} and that rounding changes some block scales; the "
                    f"kernel's fp32 product would not match the graph.")
        return codes.reshape(want), g32

    @staticmethod
    def _check_e4m3_finite(codes, b_name, x_name):
        _, first_bad = Quantizer._fp8_lut(4, 3, 448.0)
        bad = int(np.count_nonzero((codes & 0x7F) >= first_bad))
        if bad:
            raise ValueError(
                f"'{x_name}': NVFP4 block scale '{b_name}' holds {bad} NaN "
                f"byte(s) (e4m3 0x7f/0xff); every value of such a block is NaN.")

    @staticmethod
    def _split_e4m3_global(s):
        """Split an fp32 block table into (e4m3 bytes, fp32 g) with
        float32(e4m3 * g) == s bit for bit, or None.

        This is the import of a graph whose first DQ was evaluated already:
        the product is all that survives, and it splits back losslessly only
        when every entry is an e4m3 value times one shared fp32. If such a g
        exists, the largest |entry| is float32(v * g) for some e4m3 v, so g is
        within an ulp or two of float32(max / v) -- trying every v (largest
        first, which is where both ModelOpt's and vkop's global put the top
        block) with a few ulps either side finds it. Any g that reproduces the
        whole table is exact by construction, so the search needs no other
        acceptance rule."""
        lut, first_bad = Quantizer._fp8_lut(4, 3, 448.0)
        finite = lut[:first_bad]
        mag = np.abs(s).astype(np.float32)
        sign = np.signbit(s)
        smax = float(mag.max()) if mag.size else 0.0
        if smax == 0.0:
            codes = np.where(sign, 0x80, 0).astype(np.uint8)
            return codes, np.float32(1.0)
        q64 = mag.astype(np.float64)
        for v in finite[::-1]:
            if v == 0:
                break
            g0 = np.float32(smax / float(v))
            cands = [g0]
            up = down = g0
            for _ in range(2):
                up = np.nextafter(up, np.float32(np.inf))
                down = np.nextafter(down, np.float32(0))
                cands += [up, down]
            for g in cands:
                if not np.isfinite(g) or g <= 0:
                    continue
                q = q64 / float(g)
                idx = np.clip(np.searchsorted(finite, q), 1, finite.size - 1)
                lo = finite[idx - 1].astype(np.float64)
                hi = finite[idx].astype(np.float64)
                pick = np.where(q - lo <= hi - q, idx - 1, idx)
                if np.array_equal(finite[pick] * g, mag):
                    codes = (pick | np.where(sign, 0x80, 0)).astype(np.uint8)
                    return codes, np.float32(g)
        return None

    @staticmethod
    def _fresh_name(dag_model, base):
        taken = set(dag_model.initializers)
        taken.update(o["name"] for n in dag_model.nodes.values()
                     for o in n.outputs)
        taken.update(i["name"] for i in dag_model.inputs)
        name, i = base, 1
        while name in taken:
            name, i = f"{base}_{i}", i + 1
        return name

    @staticmethod
    def _fold_nvfp4(dag_model, node, consumers, producers):
        """FLOAT4E2M1 payload -> [A, W, block_scale e4m3 [K/16, N], global fp32]
        on every MatMul that reads it: Quantizer.quantize_to_nvfp4_weight_only's
        exact input list, dtypes and layout, from the source's own bits."""
        x_name = node.inputs[0]["name"]
        payload = dag_model.initializers[x_name]
        if x_name in dag_model.deferred_weights:
            raise ValueError(
                f"'{x_name}': an NVFP4 payload left in its source file cannot be "
                f"imported; the fold re-lays its nibbles in memory.")
        PreQuantizedWeights._check_zero_point(dag_model, node, payload)
        PreQuantizedWeights._check_output_dtype(node)
        shared = [c.name for c in consumers.get(x_name, []) if c is not node]
        if shared:
            raise ValueError(
                f"'{x_name}': the NVFP4 payload is also read by {shared}; the "
                f"import re-lays it for this DequantizeLinear's MatMul and "
                f"cannot serve a second reader from the same bytes.")
        dims = [int(d) for d in payload.dims]
        if len(dims) != 2:
            raise ValueError(
                f"DequantizeLinear '{node.name}': NVFP4 payload '{x_name}' has "
                f"rank {len(dims)} ({dims}); the kernel reads a plain 2-D B.")

        matmuls, views = PreQuantizedWeights._nvfp4_readers(
            dag_model, node, consumers)
        layouts = {tb for _, tb in matmuls}
        if len(layouts) != 1:
            raise ValueError(
                f"DequantizeLinear '{node.name}': its MatMuls see the NVFP4 "
                f"weight in both layouts (transB/Transpose disagree), and one "
                f"payload can be laid out only one way.")
        tb = layouts.pop()
        cols_axis = 1 if tb == 0 else 0
        k_axis = 1 - cols_axis
        k, n = dims[k_axis], dims[cols_axis]
        layout = "[K, N]" if tb == 0 else "[N, K]"

        block = PreQuantizedWeights._block_size(node, x_name, "an NVFP4")
        nv_block = Quantizer._NVFP4_BLOCK
        if block != nv_block:
            raise ValueError(
                f"'{x_name}': NVFP4 block_size={block}; the format (and the "
                f"kernel) block {nv_block} values of K per e4m3 scale byte.")
        axis = PreQuantizedWeights._axis(node, 1, len(dims))
        if axis != k_axis:
            raise ValueError(
                f"'{x_name}': NVFP4 blocks cut dim {axis}, but the kernel's "
                f"blocks cut the K axis -- dim {k_axis} of a {dims} {layout} "
                f"weight.")
        if k % nv_block:
            raise ValueError(
                f"'{x_name}': K={k} is not a multiple of {nv_block}, so the last "
                f"NVFP4 block would cover a partial slice")
        if n % 8:
            raise ValueError(
                f"'{x_name}': N={n} is not a multiple of 8, so a packed row "
                f"would not start on a 32-bit word")
        raw = payload.raw_data
        if len(raw) != k * n // 2:
            raise ValueError(
                f"'{x_name}': packed NVFP4 payload carries {len(raw)} bytes but "
                f"{dims} x 4 bits is {k * n // 2} (two nibbles per byte)")

        want = list(dims)
        want[k_axis] = k // nv_block
        s_name = node.inputs[1]["name"]
        dq1 = producers.get(s_name)
        if dq1 is not None and dq1.op_type == "DequantizeLinear":
            codes, g32 = PreQuantizedWeights._nvfp4_two_level(
                dag_model, dq1, x_name, want)
        else:
            scale_init = dag_model.initializers.get(s_name)
            if scale_init is None:
                raise ValueError(
                    f"DequantizeLinear '{node.name}': NVFP4 scale '{s_name}' is "
                    f"computed at run time by "
                    f"{dq1.op_type if dq1 is not None else 'nothing'}; the "
                    f"importable form is s = DequantizeLinear(e4m3 block bytes, "
                    f"fp32 global) feeding this node's scale.")
            scale = PreQuantizedWeights._scale_array(scale_init, x_name, "NVFP4")
            if list(scale.shape) != want:
                raise ValueError(
                    f"'{x_name}': NVFP4 scale is {list(scale.shape)}, expected "
                    f"{want} (one entry per (16-value K block, output column)); "
                    f"a per-tensor or per-column scale is not NVFP4.")
            PreQuantizedWeights._require_finite(scale, x_name, "NVFP4")
            split = PreQuantizedWeights._split_e4m3_global(
                scale.astype(np.float32))
            if split is None:
                raise ValueError(
                    f"'{x_name}': an e2m1 payload is NVFP4, whose block scale is "
                    f"an e4m3 byte times one fp32 global. This graph gives a "
                    f"single DequantizeLinear an fp32 table that is not "
                    f"e4m3 * g for any one g, so the bytes the kernel decodes do "
                    f"not exist. Export the two-level form instead: "
                    f"s = DequantizeLinear(e4m3 [FLOAT8E4M3FN], g fp32 scalar); "
                    f"W = DequantizeLinear(e2m1, s, axis=K, block_size=16).")
            codes, g32 = split
            codes = codes.reshape(want)

        if tb == 1:
            # [N, K] -> [K, N] and [N, K/16] -> [K/16, N]: a permutation of the
            # nibbles and of the scale bytes, every bit unchanged.
            raw = PreQuantizedWeights._transpose_packed(raw, dims)
            codes = codes.T
        codes = np.ascontiguousarray(codes, dtype=np.uint8)

        dag_model.initializers[x_name] = helper.make_tensor(
            x_name, TensorProto.FLOAT4E2M1, [k, n], raw, raw=True)
        scale_name = PreQuantizedWeights._fresh_name(dag_model, f"{x_name}_scale")
        dag_model.initializers[scale_name] = helper.make_tensor(
            scale_name, TensorProto.FLOAT8E4M3FN, [k // nv_block, n],
            codes.tobytes(), raw=True)
        global_name = PreQuantizedWeights._fresh_name(
            dag_model, f"{x_name}_scale_global")
        dag_model.initializers[global_name] = numpy_helper.from_array(
            np.array([g32], dtype=np.float32), global_name)

        for v in views:
            del dag_model.nodes[v.name]
        for c, _ in matmuls:
            if c.attributes.get("transB"):
                c.attributes["transB"] = 0
            c.inputs[1] = {
                "name": x_name,
                "shape": [k, n],
                "dtype": TensorProto.FLOAT4E2M1,
                "value_dynamic": False,
            }
            c.inputs.append({"name": scale_name, "shape": [k // nv_block, n]})
            c.inputs.append({"name": global_name, "shape": [1]})

    @staticmethod
    def _fold_per_axis(dag_model, node, cs, payload, scale_init, dims, tb, label):
        """One fp32 scale per output column — the INT8/fp8 weight-only contract."""
        # Which physical axis holds the output columns is transB's answer, the
        # same one Quantizer takes for the byte formats.
        cols_axis = 1 if tb == 0 else 0
        n = dims[cols_axis]
        scale = PreQuantizedWeights._scale_array(scale_init, payload.name, label)
        if scale.ndim != 1:
            raise ValueError(
                f"'{payload.name}': {label} scale has rank {scale.ndim}. The "
                f"{label} kernel walks one fp32 scale per output column, so neither "
                f"a per-tensor scalar nor a blocked table has a kernel here."
            )
        axis = PreQuantizedWeights._axis(node, 1, len(dims))
        if axis != cols_axis or scale.shape[0] != n:
            raise ValueError(
                f"'{payload.name}': per-axis {label} scale indexes dim {axis} "
                f"(length {scale.shape[0]}), but the kernel's scale indexes the "
                f"output columns — dim {cols_axis} (length {n}) of a {dims} "
                f"{'[K, N]' if tb == 0 else '[N, K]'} weight."
            )
        PreQuantizedWeights._require_finite(scale, payload.name, label)

        # fp16 -> fp32 is exact, and the kernels demand a float32 table.
        if scale_init.data_type != TensorProto.FLOAT:
            dag_model.initializers[scale_init.name] = numpy_helper.from_array(
                np.ascontiguousarray(scale, dtype=np.float32), scale_init.name
            )
        PreQuantizedWeights._rewire(cs, node, payload, dims, scale_init.name, [n])

    @staticmethod
    def _fold_dequantized_constant(dag_model, node, payload, scale_init,
                                   consumers):
        """Evaluate `DequantizeLinear(int_constant, scale[, zero_point])` here.

        The node's own definition in numpy: `(q - zero_point) * scale`, with the
        tables broadcast along the `axis` attribute (ONNX defaults it to 1). The
        answer goes into a fresh float initializer named in the slot the DQ fed,
        so the graph the fold emits is one an exporter could have written without
        quantizing the constant at all -- which is what a Conv/Gemm bias slot
        reads.

        Deliberately narrower than it could be: an int8 weight is never evaluated
        even though it could. There the choice is a byte in VRAM against a kernel
        that reads it, and the fold's job is to hand the weight to the kernel.
        """
        out_name = node.outputs[0]["name"]
        q = numpy_helper.to_array(payload).astype(np.float32)
        rank = len(q.shape)
        if rank == 0:
            raise ValueError(
                f"'{payload.name}': a rank-0 integer constant has no axis for the "
                f"DequantizeLinear scale to index."
            )

        zp_name = node.inputs[2]["name"] if len(node.inputs) > 2 else None
        zp_init = dag_model.initializers.get(zp_name) if zp_name else None
        if zp_name and zp_init is None:
            raise ValueError(
                f"DequantizeLinear '{node.name}': zero_point '{zp_name}' is "
                f"computed at run time, and a host-side dequantization needs the "
                f"constant to subtract."
            )

        axis = int(node.attributes.get("axis", 1))
        axis = axis + rank if axis < 0 else axis
        out_dtype = PreQuantizedWeights._constant_output_type(node, scale_init)
        # Offset first, then scale: that is the ONNX formula, and the other order
        # would leave a per-channel zero point multiplied by the wrong column.
        deq = q
        for label, table_init in (("zero_point", zp_init), ("scale", scale_init)):
            if table_init is None:
                continue
            if label == "scale" and table_init.data_type not in (
                    TensorProto.FLOAT, TensorProto.FLOAT16,
                    TensorProto.BFLOAT16):
                raise ValueError(
                    f"'{payload.name}': the constant's scale '{table_init.name}' "
                    f"is {PreQuantizedWeights._dt_name(table_init.data_type)}; a "
                    f"DequantizeLinear scale is float or half (fp16/bf16)."
                )
            table = (_float_init_to_f32(table_init) if label == "scale"
                     else numpy_helper.to_array(table_init).astype(np.float32))
            view = PreQuantizedWeights._broadcast_view(
                table, q.shape, axis, label, payload.name)
            deq = deq - view if label == "zero_point" else deq * view

        if out_dtype == TensorProto.BFLOAT16:
            # ONNX rounds the product to bf16. The graph holds no bf16 tensor
            # (converter._downcast_bfloat16 normalized them all away before the
            # passes), so the constant keeps that VALUE in the width its scale
            # was normalized to -- the same bf16 -> fp16/fp32 rewrite the
            # downcast applies to a bf16 initializer, and exact for both.
            deq = _round_through_bf16(deq)
            out_dtype = (scale_init.data_type
                         if scale_init.data_type == TensorProto.FLOAT16
                         else TensorProto.FLOAT)
        name = f"{payload.name}_dequant"
        dag_model.initializers[name] = numpy_helper.from_array(
            deq.astype(np.float32 if out_dtype == TensorProto.FLOAT
                       else np.float16), name)

        for c in consumers.get(out_name, []):
            for i, inp in enumerate(c.inputs):
                if inp["name"] == out_name:
                    c.inputs[i] = {"name": name, "shape": list(q.shape),
                                   "dtype": out_dtype, "value_dynamic": False}

        # The quantized payload, its scale and its zero point were this node's
        # inputs alone; a host-evaluated constant leaves nothing that reads them.
        for dead in (payload.name, scale_init.name, *( (zp_name,) if zp_name else () )):
            if all(c is node for c in consumers.get(dead, [])):
                dag_model.initializers.pop(dead, None)

    @staticmethod
    def _broadcast_view(table, shape, axis, label, payload_name):
        """ONNX's per-axis broadcast: a 1-D table of length shape[axis] laid out
        against the payload's rank. A scalar table needs no view."""
        if table.ndim == 0 or table.size == 1:
            return table
        if table.ndim != 1:
            raise ValueError(
                f"'{payload_name}': the {label} table has rank {table.ndim}; a "
                f"DequantizeLinear broadcasts a 1-D table along one axis."
            )
        if not 0 <= axis < len(shape) or table.shape[0] != shape[axis]:
            raise ValueError(
                f"'{payload_name}': the {label} table is {table.shape[0]} long but "
                f"indexes dim {axis} of a {list(shape)} constant."
            )
        view = [1] * len(shape)
        view[axis] = table.shape[0]
        return table.reshape(view)

    @staticmethod
    def _constant_output_type(node, scale_init):
        """What the dequantized constant is declared to be: ONNX says the output
        type is the scale's, unless `output_dtype` overrides it. BFLOAT16 is
        returned as such; the caller rounds through it and stores the value in
        the scale's normalized width."""
        out = int(node.attributes.get("output_dtype", 0) or 0)
        if out in (0, TensorProto.FLOAT, TensorProto.FLOAT16,
                   TensorProto.BFLOAT16):
            return out or scale_init.data_type
        raise ValueError(
            f"DequantizeLinear '{node.name}' declares output_dtype "
            f"{PreQuantizedWeights._dt_name(out)}; a host-evaluated constant is "
            f"float or half (fp16/bf16)."
        )

    @staticmethod
    def _fold_conv_int8(dag_model, node, cs, payload, scale_init, dims, label):
        """One fp32 scale per output channel — the INT8 Conv contract.

        conv2d.comp reads the weight as a 4-D kernel and indexes the table by
        output channel (ops/Conv2d.hpp:557-566), so the ONNX axis has to be dim 0
        and the table has to be OC long. The scale rides last, after the optional
        bias, which is the slot order `quantize_to_int8_weight_only` emits for a
        Conv: [X, W, scale] and [X, W, bias, scale]. An imported graph therefore
        lands on the same bytes the converter could have produced itself.
        """
        if len(dims) != 4:
            raise ValueError(
                f"'{payload.name}': a Conv weight is {dims}; conv2d.comp reads a "
                f"4-D [OC, IC/group, KH, KW] kernel and nothing else."
            )
        scale = PreQuantizedWeights._scale_array(scale_init, payload.name, label)
        if scale.ndim != 1:
            raise ValueError(
                f"'{payload.name}': {label} Conv scale has rank {scale.ndim}; the "
                f"Conv kernel walks one fp32 scale per output channel, so a "
                f"per-tensor scalar has no kernel here."
            )
        # ONNX defaults DequantizeLinear's axis to 1, not 0, and the default
        # matters here: a Conv weight's per-output-channel table indexes dim 0,
        # so a graph that omits axis is saying "per input channel" (which the
        # kernel cannot read). Keep the spec default so the axis check below
        # rejects it instead of silently reinterpreting the table when
        # OC happens to equal IC.
        axis = PreQuantizedWeights._axis(node, 1, len(dims))
        if axis != 0 or scale.shape[0] != dims[0]:
            raise ValueError(
                f"'{payload.name}': per-axis {label} Conv scale indexes dim {axis} "
                f"(length {scale.shape[0]}), but the kernel's scale is per output "
                f"channel — dim 0 (length {dims[0]}) of a {dims} kernel. A Conv "
                f"weight must spell out axis=0; ONNX defaults DequantizeLinear's "
                f"axis to 1, which is the input-channel axis here."
            )
        PreQuantizedWeights._require_finite(scale, payload.name, label)

        if scale_init.data_type != TensorProto.FLOAT:
            dag_model.initializers[scale_init.name] = numpy_helper.from_array(
                np.ascontiguousarray(scale, dtype=np.float32), scale_init.name
            )
        PreQuantizedWeights._rewire(cs, node, payload, dims, scale_init.name,
                                    [dims[0]])

    @staticmethod
    def _fold_blocked_4bit(dag_model, node, cs, payload, scale_init, dims, tb, label):
        """One fp32 scale per (group of K, output column) — the int4/nf4 contract,
        always delivered as a [K/group, N] row-major table over a [K, N] payload."""
        cols_axis = 1 if tb == 0 else 0
        k_axis = 1 - cols_axis
        k, n = dims[k_axis], dims[cols_axis]

        scale = PreQuantizedWeights._scale_array(scale_init, payload.name, label)
        if scale.ndim != 2:
            raise ValueError(
                f"'{payload.name}': a 4-bit weight's scale has to be a blocked "
                f"table with one entry per (K group, output column), got rank "
                f"{scale.ndim}. The per-column table the byte formats use has no "
                f"nibble kernel, because a 4-bit grid cannot carry one scale over "
                f"a whole span of K."
            )
        group = PreQuantizedWeights._block_size(node, payload.name, "a 4-bit")
        if group <= 0 or group % 2:
            raise ValueError(
                f"'{payload.name}': block_size={group}; a 4-bit group must be a "
                f"positive EVEN number of K values, because the fp16 kernels read A "
                f"two halves per word."
            )
        axis = PreQuantizedWeights._axis(node, 1, len(dims))
        if axis != k_axis:
            raise ValueError(
                f"'{payload.name}': blocked along dim {axis}, but a 4-bit weight's "
                f"groups cut the K axis — dim {k_axis} of a {dims} "
                f"{'[K, N]' if tb == 0 else '[N, K]'} weight."
            )
        if k % group:
            raise ValueError(
                f"'{payload.name}': K={k} is not a multiple of block_size={group}, "
                f"so the last group's scale would cover a partial slice"
            )
        n_groups = k // group
        want = list(dims)
        want[k_axis] = n_groups
        if list(scale.shape) != want:
            raise ValueError(
                f"'{payload.name}': {label} scale is {list(scale.shape)}, expected "
                f"{want} (one entry per (K group, output column))"
            )
        if n % 8:
            raise ValueError(
                f"'{payload.name}': N={n} is not a multiple of 8, so a packed row "
                f"would not start on a 32-bit word"
            )
        PreQuantizedWeights._require_finite(scale, payload.name, label)

        raw = payload.raw_data
        want_bytes = (k * n + 1) // 2
        if len(raw) != want_bytes:
            raise ValueError(
                f"'{payload.name}': packed payload carries {len(raw)} bytes but "
                f"{dims} x 4 bits is {want_bytes} (two nibbles per byte)"
            )

        if tb == 1:
            # [N, K] -> [K, N]: the nibble kernel addresses a column by walking
            # K, so both the payload grid and the scale table get transposed and
            # the consumers' transB flipped to 0 (the product is unchanged).
            packed = PreQuantizedWeights._transpose_packed(raw, dims)
            new_payload = helper.make_tensor(
                payload.name, payload.data_type, [k, n], packed, raw=True
            )
            # The name the loader reads (nf4 rides on UINT4 storage through this
            # metadata entry) must survive the rewrite.
            for entry in payload.metadata_props:
                new_payload.metadata_props.append(entry)
            dag_model.initializers[payload.name] = new_payload
            scale = np.ascontiguousarray(scale.T)
            for c in cs:
                c.attributes["transB"] = 0
            dims = [k, n]

        # Written back as float32 either way: the kernels bind a fp32 table, and
        # the transposed view above is not what the initializer held.
        dag_model.initializers[scale_init.name] = numpy_helper.from_array(
            np.ascontiguousarray(scale, dtype=np.float32), scale_init.name
        )
        PreQuantizedWeights._rewire(
            cs, node, dag_model.initializers[payload.name], dims,
            scale_init.name, list(scale.shape),
        )

    @staticmethod
    def _rewire(cs, node, payload, dims, scale_name, scale_shape):
        """Point every consumer at the payload where it read the DQ's output, and
        append the scale last — the slot order the weight-only kernels index."""
        out_name = node.outputs[0]["name"]
        for c in cs:
            for i, inp in enumerate(c.inputs):
                if inp["name"] == out_name:
                    # The input metadata now describes the payload, not the
                    # dequantized float the deleted node emitted.
                    c.inputs[i] = {
                        "name": payload.name,
                        "shape": list(dims),
                        "dtype": payload.data_type,
                        "value_dynamic": False,
                    }
                    break
            c.inputs.append({"name": scale_name, "shape": list(scale_shape)})

    @staticmethod
    def _axis(node, default, rank):
        """ONNX's axis attribute, normalized to a non-negative index."""
        axis = int(node.attributes.get("axis", default))
        return axis + rank if axis < 0 else axis

    @staticmethod
    def _scale_array(scale_init, payload_name, label):
        """The scale table as an ndarray, in whatever rank the graph declared.

        Only fp32, fp16 and bf16 get through: the kernels bind a float32 table,
        and fp16 -> fp32 and bf16 -> fp32 are both exact (bf16 IS fp32's high
        half). A wider table (double) would have to be re-rounded by the
        converter to reach the shader's precision, which is a numerical claim
        this pass has no business making."""
        if scale_init.data_type not in (
            TensorProto.FLOAT,
            TensorProto.FLOAT16,
            TensorProto.BFLOAT16,
        ):
            raise ValueError(
                f"'{payload_name}': {label} dequant scale is "
                f"{PreQuantizedWeights._dt_name(scale_init.data_type)}; the "
                f"weight-only kernels bind a float32 table (fp16/bf16 are "
                f"accepted and widened exactly)."
            )
        if scale_init.data_type == TensorProto.BFLOAT16:
            return _float_init_to_f32(scale_init)
        return numpy_helper.to_array(scale_init)

    @staticmethod
    def _require_finite(scale, payload_name, label):
        if not np.all(np.isfinite(scale)):
            raise ValueError(
                f"'{payload_name}': {label} scale holds {int(np.count_nonzero(~np.isfinite(scale)))} "
                f"non-finite entries, which every output column it touches would "
                f"inherit."
            )

    @staticmethod
    def _nibble_name(payload, node):
        """'int4' or 'nf4' from the payload's element type plus its vkop_dtype
        metadata — the channel ONNX has for a nibble whose type only says how it
        is stored."""
        names = [(e.key, e.value) for e in payload.metadata_props]
        if payload.data_type == TensorProto.INT4:
            for key, value in names:
                if key == "vkop_dtype" and value != "int4":
                    raise ValueError(
                        f"'{payload.name}': an INT4 payload names itself "
                        f"'{value}' in its {key} metadata; the signed nibble is "
                        f"int4."
                    )
            return "int4"
        if ("vkop_dtype", "nf4") in names:
            return "nf4"
        raise ValueError(
            f"'{payload.name}': a UINT4 payload names itself nf4 in its vkop_dtype "
            f"metadata or nothing does. ONNX's element type records the nibbles' "
            f"storage, not their meaning, and a plain 0..15 grid has no kernel. "
            f"An NF4 checkpoint from bitsandbytes is spelled "
            f"com.microsoft::MatMulBnb4 (quant_type=1) in ONNX, and that op "
            f"imports as nf4 directly. (metadata: {names})"
        )

    @staticmethod
    def _transpose_packed(raw, dims):
        """Packed-nibble grid transpose: unpack, transpose, repack.

        Element order inside a byte is part of the contract (even element in the
        LOW nibble, row-major), so it is restated here rather than reused from
        the writer: a test compares this against the bytes the -q path emits for
        the same weight laid out the other way."""
        byte_arr = np.frombuffer(raw, dtype=np.uint8)
        nib = np.empty(byte_arr.size * 2, dtype=np.uint8)
        nib[0::2] = byte_arr & 0x0F
        nib[1::2] = byte_arr >> 4
        grid = np.ascontiguousarray(nib.reshape(dims).T)
        flat = grid.reshape(-1)
        packed = (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8)
        return packed.tobytes()

    @staticmethod
    def _is_all_zero(init):
        """Is every zero_point entry zero? Read from the proto's own fields,
        because a 4-bit or fp8 payload's zero point has the same element type and
        numpy cannot decode those without an optional dependency."""
        if init.raw_data:
            return all(b == 0 for b in init.raw_data)
        for field in ("int32_data", "int64_data", "uint64_data"):
            values = getattr(init, field, None)
            if values:
                return all(int(v) == 0 for v in values)
        # No data at all is not a zero point to assume.
        return False

    @staticmethod
    def _dt_name(data_type):
        try:
            return onnx.TensorProto.DataType.Name(data_type)
        except (KeyError, ValueError):
            return f"elem_type {data_type}"


class W8A8ActivationFold:
    """Fold an int8 activation Q/DQ pair into a MatMul's A operand.

    The DP4A kernel (shaders/buffer/matmul.comp, VKOP_DP4A) reads A as int8
    bytes and computes ``acc * a_scale * weight_scale``. Every other route
    needs a float A, so this rewrite is what makes an int8 x int8 MatMul
    reachable from a converted model at all: ``-q int8`` alone only turns the
    weight into a byte payload.

    The pass is deliberately conservative, because the runtime does NOT fall
    back for an int8 A: ops/Matmul.hpp throws when the DP4A route is not
    selected. It therefore rewrites a MatMul only when the gates in
    core/KernelSelect.cpp can be met. A static shape is checked at
    conversion time (batch*m <= 8, K >= 256, K % 4 == 0, N % 4 == 0,
    transB == 0, int8 weight, fp16 output); a symbolic m (every LLM geometry
    is [-1, -1, K]) cannot be, because batch*m is a PER-ROUND shape -- decode
    passes and prefill does not -- so it is folded only when the fp16 fallback
    below is constructible, and those prefill rounds take a float kernel off
    that trailing input. Anything else keeps its Q/DQ pair and runs the float
    route.

    The A operand is re-pointed at the QuantizeLinear output, so the runtime
    still does the float -> int8 quantization on the GPU. The activation scale
    travels as the ``a_scale`` attribute and Matmul.hpp folds it into the
    epilogue. A symmetric grid (zero point == 0) is required: the kernel has
    no zero-point correction term. (This matches TensorRT's explicit-
    quantization contract, where Q/DQ zero_point must be 0; a non-zero zp is
    ORT's asymmetric static quantize and stays on the float route.)

    Pure shape views (Reshape / Squeeze / Unsqueeze) may sit between the pair
    and the MatMul: they are buffer aliases with no element math, so the pair
    moves in front of them and they run on the int8 bytes instead.
    """

    MAX_M = 8
    MIN_K = 256
    # Storage aliases, not element movers: ops/Reshape.hpp's int8 branch is a
    # byte-preserving view. Everything else that moves elements (Transpose /
    # Slice / Concat / Gather / Split / Expand) calls
    # core::require_word_movable_elem, which rejects a 1-byte element.
    SHAPE_VIEWS = frozenset(("Reshape", "Squeeze", "Unsqueeze"))

    @staticmethod
    def fold(dag_model) -> int:
        producer = {}
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
        graph_outputs = {o.get("name") for o in getattr(dag_model, "outputs", [])}

        folded = []
        # Nodes that also carry the pre-quantization fp16 A as a trailing
        # input, so a round the DP4A gate cannot serve (prefill's batch*m > 8)
        # still has a float A. See the append site.
        folded_with_fallback = []
        dead_dq = []
        for node in list(dag_model.nodes.values()):
            # A plain quantized MatMul is [A, W, weight_scale]; anything else
            # was claimed by an earlier fusion. The SwiGLU down fold keeps its
            # Wg/Wu at inputs 2 and 3, and core/KernelSelect.cpp's table puts
            # both the down_act row and the attn_softmax row ABOVE the DP4A
            # row -- an int8 A on either one selects a float kernel and
            # ops/Matmul.hpp throws. So the fold only ever touches the
            # three-input form.
            if node.op_type != "MatMul" or len(node.inputs) != 3:
                continue
            if (node.attributes.get("down_act")
                    or node.attributes.get("attn_softmax")):
                continue
            if "a_scale" in node.attributes:
                continue
            weight = dag_model.initializers.get(node.inputs[1].get("name"))
            if weight is None or weight.data_type != TensorProto.INT8:
                continue

            a = node.inputs[0]
            # Two kinds of glue can sit between the pair and the MatMul: the
            # fp16 Cast ONNX needs because the DQ returns the model's float
            # dtype (which follows the scale), and pure shape views. Both are
            # absorbed while they are the sole reader of their input and are
            # not a graph output -- the rewrite re-dtypes the views to int8,
            # which would corrupt any other consumer or a declared output.
            absorbed = []  # nearest to the MatMul first
            upstream = producer.get(a.get("name"))
            while upstream is not None and len(upstream.dependents) == 1:
                if len(upstream.outputs) != 1 or not upstream.inputs:
                    break
                if upstream.outputs[0].get("name") in graph_outputs:
                    break
                if upstream.op_type in W8A8ActivationFold.SHAPE_VIEWS:
                    absorbed.append(upstream)
                elif upstream.op_type == "Cast":
                    if (int(upstream.attributes.get("to", -1))
                            != TensorProto.FLOAT16):
                        break
                    absorbed.append(upstream)
                else:
                    break
                upstream = producer.get(upstream.inputs[0].get("name"))
            dq = upstream
            if dq is None or dq.op_type != "DequantizeLinear" or len(dq.inputs) < 2:
                continue
            q = producer.get(dq.inputs[0].get("name"))
            if q is None or q.op_type != "QuantizeLinear" or len(q.inputs) < 2:
                continue
            if not q.outputs:
                continue
            q_out = q.outputs[0]
            q_elem = int(q_out.get("dtype", -1))
            if q_elem not in (-1, TensorProto.INT8):
                continue
            if q_elem == -1:
                # No declaration: the zero point's element type is the only
                # remaining proof that this pair produced an int8 tensor.
                zp = (dag_model.initializers.get(q.inputs[2].get("name"))
                      if len(q.inputs) > 2 else None)
                if zp is None or zp.data_type != TensorProto.INT8:
                    continue

            # Symmetric grid only, on BOTH halves of the pair.
            # `_is_all_zero` reads the proto fields, so it also handles a
            # payload numpy cannot decode.
            if len(q.inputs) > 2:
                q_zp = dag_model.initializers.get(q.inputs[2].get("name"))
                if q_zp is None or not PreQuantizedWeights._is_all_zero(q_zp):
                    continue
            if len(dq.inputs) > 2:
                dq_zp = dag_model.initializers.get(dq.inputs[2].get("name"))
                if dq_zp is None or not PreQuantizedWeights._is_all_zero(dq_zp):
                    continue

            scale_init = dag_model.initializers.get(q.inputs[1].get("name"))
            if scale_init is None or scale_init.data_type != TensorProto.FLOAT:
                continue
            scale_arr = numpy_helper.to_array(scale_init).astype(np.float64).reshape(-1)
            if scale_arr.size != 1 or not np.all(np.isfinite(scale_arr)):
                continue
            a_scale = float(scale_arr[0])
            if a_scale <= 0.0:
                continue
            # The pair must agree; folding a mismatched DQ would silently
            # change the value the graph used to produce.
            dq_scale = dag_model.initializers.get(dq.inputs[1].get("name"))
            if dq_scale is None or dq_scale.data_type != TensorProto.FLOAT:
                continue
            dq_scale_arr = numpy_helper.to_array(dq_scale).astype(np.float64).reshape(-1)
            if dq_scale_arr.size != 1 or dq_scale_arr[0] != a_scale:
                continue

            a_shape = [int(d) for d in (a.get("shape") or [])]
            out_shape = [int(d) for d in (node.outputs[0].get("shape") or [])]
            if len(a_shape) < 2 or len(out_shape) < 2:
                continue
            k = a_shape[-1]
            n = out_shape[-1]
            if k <= 0 or n <= 0:
                continue
            m = 1
            dynamic_m = False
            for d in a_shape[:-1]:
                if d <= 0:
                    dynamic_m = True
                    m = -1
                    break
                m *= d
            if dynamic_m:
                # The export's m is symbolic (every LLM geometry: [-1, -1, K]).
                # The DP4A gate is a PER-ROUND shape -- decode's batch*m <= 8
                # passes and prefill's does not -- so a conversion-time unknown
                # is the normal case, not a reason to refuse. What the fold must
                # then guarantee is the fp16 fallback: a round the gate cannot
                # serve has no other float A, and ops/Matmul.hpp throws rather
                # than run a float kernel over int8 bytes. So only fold when the
                # pair quantized an FLOAT16 (or undeclared) tensor, which is
                # exactly what the append site below can turn into that fallback.
                pre_dtype_m = int(q.inputs[0].get("dtype", -1))
                if pre_dtype_m not in (-1, TensorProto.FLOAT16):
                    continue
            elif m > W8A8ActivationFold.MAX_M:
                continue
            if k < W8A8ActivationFold.MIN_K or k % 4 or n % 4:
                continue
            if int(node.attributes.get("transB", 0)) != 0:
                continue
            # The split-K DP4A epilogue applies the weight scale and writes;
            # it has no bias slot. A fused epi_bias would be silently dropped,
            # so leave such a MatMul on the float route.
            if int(node.attributes.get("epi_bias", 0)) != 0:
                continue
            # The DP4A route is the fp16 "fused" form of the split-K GEMV.
            if int(node.outputs[0].get("dtype", -1)) != TensorProto.FLOAT16:
                continue

            # Re-chain the shape views straight onto the Q output. The Casts
            # were only the fp16 crossing and go away with the DQ.
            views = [n for n in absorbed
                     if n.op_type in W8A8ActivationFold.SHAPE_VIEWS]
            casts = [n for n in absorbed if n.op_type == "Cast"]
            feed = {
                "name": q_out["name"],
                "shape": list(q_out.get("shape") or a_shape),
                "dtype": TensorProto.INT8,
                "value_dynamic": a.get("value_dynamic", False),
            }
            for i, view in enumerate(views):
                src = views[i + 1].outputs[0] if i + 1 < len(views) else feed
                view.inputs[0] = dict(src)
                view.inputs[0]["dtype"] = TensorProto.INT8
                view.outputs[0]["dtype"] = TensorProto.INT8
            node.inputs[0] = {
                "name": (views[0].outputs[0]["name"] if views
                         else q_out["name"]),
                "shape": list(a_shape),
                "dtype": TensorProto.INT8,
                "value_dynamic": a.get("value_dynamic", False),
            }
            # Carry the fp16 tensor the pair quantized as a TRAILING input.
            #
            # The DP4A gate (`batch*m <= 8`) is a shape the runtime decides per
            # round, and it holds for decode but NOT for prefill: the DP4A GEMV
            # reads the whole weight once per output row, so a prefill chunk's
            # row count would multiply the weight traffic by that count. Those
            # rounds take an ordinary float kernel, and A being int8 would make
            # ops/Matmul.hpp throw -- a model that loads and then refuses to run
            # the first prompt. Keeping the pre-quantization tensor lets the
            # runtime bind it for exactly those rounds.
            #
            # Nothing extra is computed or stored: q.inputs[0] is the producer's
            # output, already live and consumed by this node's own QuantizeLinear
            # (it is that node's only consumer in every graph the pass fires on).
            # Its shape is restated as a_shape because the pair may sit behind
            # shape views, which are metadata-only for an unchanged element
            # count; the runtime re-views per consumer anyway.
            pre_dtype = int(q.inputs[0].get("dtype", -1))
            if pre_dtype in (-1, TensorProto.FLOAT16):
                node.inputs.append({
                    "name": q.inputs[0]["name"],
                    "shape": list(a_shape),
                    "dtype": TensorProto.FLOAT16,
                    "value_dynamic": q.inputs[0].get("value_dynamic", False),
                })
                folded_with_fallback.append(node.name)
            node.attributes["a_scale"] = format(a_scale, ".9g")
            folded.append((node.name, m, k, n, a_scale))
            dead_dq.append((dq, graph_outputs))
            dead_dq.extend((cast, graph_outputs) for cast in casts)

        if not folded:
            print("[w8a8] no MatMul satisfied the DP4A gates (batch*m<=8 static "
                  "or symbolic-m with an fp16 fallback, K>=256, K%4==0, N%4==0, "
                  "transB=0, int8 weight, symmetric zp, fp16 output); the graph "
                  "is unchanged")
            return 0

        dag_model.build_dependencies()
        # The DQ only fed the MatMul we just rewired in the common case. Drop
        # it when nothing else reads it and it is not a graph output; the
        # remaining Q keeps quantizing once, now straight into the kernel.
        # Repeat until stable so a bypassed Cast (which depends on the DQ)
        # cannot keep the DQ alive just by being visited first.
        for _ in range(4):
            dag_model.build_dependencies()
            removed = False
            for dead, outputs in dead_dq:
                if (dead.name in dag_model.nodes and not dead.dependents
                        and dead.outputs[0].get("name") not in outputs):
                    dag_model.nodes.pop(dead.name, None)
                    removed = True
            if not removed:
                break

        print(f"[w8a8] folded {len(folded)} MatMul activation Q/DQ pair(s) to int8 A:")
        for name, m, k, n, s in folded:
            a_desc = "A[?,%d]" % k if m < 0 else "A[%d,%d]" % (m, k)
            print(f"[w8a8]   {name}: {a_desc} x W[{k},{n}]  a_scale={s:.9g}")
        if folded_with_fallback:
            print(f"[w8a8] {len(folded_with_fallback)} of them also carry the "
                  f"fp16 A as a trailing input, for the rounds the DP4A "
                  f"gate cannot serve (prefill)")
        return len(folded)


class Fp8A8ActivationFold:
    """Fold an fp8 activation Q/DQ pair into a MatMul's A operand (fp8a8).

    The fp8 sibling of :class:`W8A8ActivationFold`. The kernel
    (shaders/buffer/matmul_coop_fp8.comp, route kCoopmatFp8) reads BOTH A and B
    as one fp8 byte per element and computes ``acc * a_scale * weight_scale`` in
    an fp32 accumulator -- the same epilogue contract as DP4A, on the fp8
    cooperative matrix instead of the packed int8 dot product.

    What differs from the int8 fold, and why this is a separate pass rather
    than a parameter on that one:

    * The weight is fp8 (E4M3/E5M2), not int8. The int8 fold's weight gate and
      its ``-q int8`` provenance do not apply.
    * There is NO fp16 fallback. The int8 fold keeps the pre-quantization
      tensor as a trailing input because its DP4A gate is a per-round shape
      (decode only) and prefill must run a float kernel. fp8's dynamic range
      makes the fp8 A the intended operand on EVERY round, and the fp8 MMA is a
      prefill primitive, so folding is unconditional on shape: a node that
      cannot reach the kernel should NOT be folded, which is why the gates below
      are checked at conversion time.
    * Symmetric, per-tensor, zero_point == 0 -- identical to the int8 fold, for
      the identical reason (the kernel has no zero-point term).

    Gates (mirrored from core/KernelSelect.cpp's ``coopmat_fp8_applies``, so a
    graph folded here is one the runtime can actually run): transB either way
    (the kernel stages both layouts), N % 8 == 0, K % 4 == 0 (word staging),
    an fp8 weight, an fp16 output, and no down_act / epi_bias fold (the kernel
    has neither epilogue). Weight granularity is per-column, matching the fp8
    weight-only import that already exists (WeightKind::kFp8).

    The A operand is re-pointed at the QuantizeLinear output; the activation
    scale travels as ``a_scale`` and the runtime multiplies it in the epilogue,
    exactly as for DP4A.
    """

    SHAPE_VIEWS = frozenset(("Reshape", "Squeeze", "Unsqueeze"))
    # fp8 element types whose bytes the kernel can stage. The weight's format
    # and the activation's must be the same family for a given build (the module
    # is compiled with one FP8_T); the runtime refuses a mismatch, so the fold
    # only proceeds when both halves agree.
    _FP8_TYPES = (TensorProto.FLOAT8E4M3FN, TensorProto.FLOAT8E5M2)

    @staticmethod
    def fold(dag_model) -> int:
        producer = {}
        for n in dag_model.nodes.values():
            for o in n.outputs:
                producer[o["name"]] = n
        graph_outputs = {o.get("name") for o in getattr(dag_model, "outputs", [])}

        folded = []
        dead_dq = []
        for node in list(dag_model.nodes.values()):
            # A plain quantized MatMul is [A, W, weight_scale]; anything else was
            # claimed by an earlier fusion, and the down/attn folds have no fp8
            # epilogue (the kernel would drop them).
            if node.op_type != "MatMul" or len(node.inputs) != 3:
                continue
            if (node.attributes.get("down_act")
                    or node.attributes.get("attn_softmax")
                    or node.attributes.get("epi_bias")):
                continue
            if "a_scale" in node.attributes:
                continue
            weight = dag_model.initializers.get(node.inputs[1].get("name"))
            if weight is None or weight.data_type not in Fp8A8ActivationFold._FP8_TYPES:
                continue
            weight_elem = weight.data_type

            a = node.inputs[0]
            # Absorb the Cast (the DQ's output crosses to the model's float
            # dtype) and pure shape views, exactly as the int8 fold does: both
            # are byte-preserving aliases once the pair moves in front of them.
            absorbed = []
            upstream = producer.get(a.get("name"))
            while upstream is not None and len(upstream.dependents) == 1:
                if len(upstream.outputs) != 1 or not upstream.inputs:
                    break
                if upstream.outputs[0].get("name") in graph_outputs:
                    break
                if upstream.op_type in Fp8A8ActivationFold.SHAPE_VIEWS:
                    absorbed.append(upstream)
                elif upstream.op_type == "Cast":
                    if int(upstream.attributes.get("to", -1)) != TensorProto.FLOAT16:
                        break
                    absorbed.append(upstream)
                else:
                    break
                upstream = producer.get(upstream.inputs[0].get("name"))
            dq = upstream
            if dq is None or dq.op_type != "DequantizeLinear" or len(dq.inputs) < 2:
                continue
            q = producer.get(dq.inputs[0].get("name"))
            if q is None or q.op_type != "QuantizeLinear" or len(q.inputs) < 2:
                continue
            if not q.outputs:
                continue
            q_elem = int(q.outputs[0].get("dtype", -1))
            if q_elem not in (-1,) + Fp8A8ActivationFold._FP8_TYPES:
                continue
            if q_elem != -1 and q_elem != weight_elem:
                # A and B must be the same fp8 format for one module build.
                continue
            if q_elem == -1:
                # The zero point's element type is the only remaining proof of
                # the Q output's dtype.
                zp = (dag_model.initializers.get(q.inputs[2].get("name"))
                      if len(q.inputs) > 2 else None)
                if zp is None or zp.data_type != weight_elem:
                    continue

            # Symmetric grid on both halves (no zero-point term in the kernel).
            if len(q.inputs) > 2:
                q_zp = dag_model.initializers.get(q.inputs[2].get("name"))
                if q_zp is None or not PreQuantizedWeights._is_all_zero(q_zp):
                    continue
            if len(dq.inputs) > 2:
                dq_zp = dag_model.initializers.get(dq.inputs[2].get("name"))
                if dq_zp is None or not PreQuantizedWeights._is_all_zero(dq_zp):
                    continue

            # Per-tensor activation scale (one value), and the pair must agree.
            scale_init = dag_model.initializers.get(q.inputs[1].get("name"))
            if scale_init is None or scale_init.data_type != TensorProto.FLOAT:
                continue
            scale_arr = numpy_helper.to_array(scale_init).astype(np.float64).reshape(-1)
            if scale_arr.size != 1 or not np.all(np.isfinite(scale_arr)):
                continue
            a_scale = float(scale_arr[0])
            if a_scale <= 0.0:
                continue
            dq_scale = dag_model.initializers.get(dq.inputs[1].get("name"))
            if dq_scale is None or dq_scale.data_type != TensorProto.FLOAT:
                continue
            dq_scale_arr = numpy_helper.to_array(dq_scale).astype(np.float64).reshape(-1)
            if dq_scale_arr.size != 1 or dq_scale_arr[0] != a_scale:
                continue

            a_shape = [int(d) for d in (a.get("shape") or [])]
            out_shape = [int(d) for d in (node.outputs[0].get("shape") or [])]
            if len(a_shape) < 2 or len(out_shape) < 2:
                continue
            k = a_shape[-1]
            n = out_shape[-1]
            if k <= 0 or n <= 0:
                continue
            # Gates mirrored from coopmat_fp8_applies: byte-word staging needs
            # K % 4 == 0 and n % 8 == 0; the kernel has no bias/act epilogue.
            if k % 4 or n % 8:
                continue
            if int(node.outputs[0].get("dtype", -1)) != TensorProto.FLOAT16:
                continue

            # Re-chain the shape views straight onto the Q output (the Casts
            # were the fp16 crossing and go away with the DQ).
            views = [n for n in absorbed
                     if n.op_type in Fp8A8ActivationFold.SHAPE_VIEWS]
            casts = [n for n in absorbed if n.op_type == "Cast"]
            q_out = q.outputs[0]
            feed = {
                "name": q_out["name"],
                "shape": list(q_out.get("shape") or a_shape),
                "dtype": weight_elem,
                "value_dynamic": a.get("value_dynamic", False),
            }
            for i, view in enumerate(views):
                src = views[i + 1].outputs[0] if i + 1 < len(views) else feed
                view.inputs[0] = dict(src)
                view.inputs[0]["dtype"] = weight_elem
                view.outputs[0]["dtype"] = weight_elem
            node.inputs[0] = {
                "name": (views[0].outputs[0]["name"] if views else q_out["name"]),
                "shape": list(a_shape),
                "dtype": weight_elem,
                "value_dynamic": a.get("value_dynamic", False),
            }
            node.attributes["a_scale"] = format(a_scale, ".9g")
            folded.append((node.name, k, n, a_scale))
            dead_dq.append((dq, graph_outputs))
            dead_dq.extend((cast, graph_outputs) for cast in casts)

        if not folded:
            print("[fp8a8] no MatMul satisfied the fp8 cooperative-matrix gates "
                  "(fp8 weight, fp8 symmetric per-tensor A Q/DQ pair, K%4==0, "
                  "N%8==0, fp16 output, no down_act/epi_bias); the graph is "
                  "unchanged")
            return 0

        dag_model.build_dependencies()
        for _ in range(4):
            dag_model.build_dependencies()
            removed = False
            for dead, outputs in dead_dq:
                if (dead.name in dag_model.nodes and not dead.dependents
                        and dead.outputs[0].get("name") not in outputs):
                    dag_model.nodes.pop(dead.name, None)
                    removed = True
            if not removed:
                break

        print(f"[fp8a8] folded {len(folded)} MatMul fp8 activation Q/DQ "
              f"pair(s) to an fp8 A:")
        for name, k, n, s in folded:
            print(f"[fp8a8]   {name}: A[?,{k}] x W[{k},{n}]  a_scale={s:.9g}")
        return len(folded)


class Unifier:
    """Collapse eligible initializers into a single 64-byte-aligned sub-region
    of the model's initializer blob, described by a UnifiedMeta side table.

    The C++ runtime uploads this sub-region as one shared GPU uniform buffer
    and sub-allocates a VulkanBufferView per tensor at ``meta.offset``. This
    replaces the legacy ``unified_metadata`` / ``unified_names`` /
    ``unified_tensors`` magic-initializer hack.

    Eligible: float32 / float16 / int8 initializers consumed as <=2-D tensors
    (weights, biases, BN params) — i.e. the ones the runtime uploads as uniform
    buffer views. 4-D image weights stay in the regular blob path.

    The rank test alone is not enough, and the consumer is what says so. The
    runtime only reaches the unified sub-allocation for a tensor whose consumer
    op reads it through a uniform buffer view (core/runtime.cpp:632-634 gates on
    Conv/BatchNormalization; the 2-D case is the MatMul/Gemm weight), while a
    rank<=2 initializer read by a Shape / Gather / arithmetic op is data, not a
    weight, and does not want to be in the region. Every admitted member is
    therefore required to also have a consumer in _WEIGHT_CONSUMERS.
    """

    # Consumers whose operand is a weight. This is what makes "<=2-D" mean
    # "weight" rather than "small": the runtime's uniform-view gate
    # (core/runtime.cpp:632-634) covers Conv/BatchNormalization for the image
    # side, and Gemm/MatMul/ConvTranspose are the same shape of consumer on the
    # 2-D side. Deliberately a small, explicit set: a rank<=2 Shape/Gather/Add
    # operand is graph data, and putting it in the region would only spend
    # region bytes and move a tensor the runtime would have read from the
    # ordinary path anyway. Kept in the same order the runtime's own gate does
    # so the two lists can be compared at a glance.
    _WEIGHT_CONSUMERS = frozenset(
        {
            "Conv",
            "Conv2d",
            "ConvTranspose",
            "BatchNormalization",
            "Gemm",
            "MatMul",
        }
    )

    _DTYPE_TO_ONNX = {
        "float32": 1,
        "float16": 10,
        "int8": 3,
    }

    @staticmethod
    def _is_eligible(init, consumers_by_name):
        """Eligible iff the dtype is one the region carries, the rank fits the
        runtime's <=2-D uniform view, and at least one consumer reads it as a
        weight.

        The consumer list is passed in rather than derived per tensor because
        building it is a whole-graph walk; ``unify`` builds it once. A missing
        entry (a weight no node consumes) is ineligible: its bytes would be
        appended to the region and never read, and — worse — the region's member
        list would then grow with tensors the runtime's own gate would refuse.
        """
        if init.data_type not in (1, 10, 3):
            return False
        if len(init.dims) > 2:
            return False
        for consumer, idx in consumers_by_name:
            # idx 0 is the data operand for every consumer in _WEIGHT_CONSUMERS;
            # an initializer in the weight slot of Conv/BatchNormalization is
            # no longer a weight.
            if consumer.op_type in Unifier._WEIGHT_CONSUMERS and idx > 0:
                return True
        return False

    @staticmethod
    def unify(dag_model: "DAGBasedModel"):
        _, consumers = FusionOptimizer.get_producer_consumer_from_dag(dag_model)
        eligible = []
        for name, init in list(dag_model.initializers.items()):
            if Unifier._is_eligible(init, consumers.get(name, ())):
                eligible.append(name)
        if not eligible:
            return 0

        # Build the unified sub-region with 64-byte alignment, matching the
        # blob layout the writer uses for the top-level initializer_blob.
        ALIGN = 64
        unified_bytes = bytearray()
        metas = []
        names_table = bytearray()
        for name in eligible:
            init = dag_model.initializers[name]
            arr = np.ascontiguousarray(numpy_helper.to_array(init))
            data = arr.tobytes()
            data_size = len(data)
            offset = (len(unified_bytes) + ALIGN - 1) & ~(ALIGN - 1)
            if offset > len(unified_bytes):
                unified_bytes.extend(b"\x00" * (offset - len(unified_bytes)))
            unified_bytes.extend(data)

            # Record name into the concatenated name table.
            name_b = name.encode("utf-8")
            name_len = len(name_b)
            name_offset_in_names = len(names_table)
            names_table.extend(name_b)

            dims = list(init.dims) + [0, 0, 0, 0]
            dims = dims[:4]
            dtype_map = {1: 1, 10: 10, 3: 3}
            metas.append(
                {
                    "dtype": dtype_map[init.data_type],
                    "name_len": name_len,
                    "name_offset": name_offset_in_names,
                    # offset is relative to the unified sub-region, which is how
                    # the runtime indexes the shared unified buffer; save_to_binary
                    # adds unified_blob_offset only for the absolute
                    # InitializerEntry rows.
                    "offset": offset,
                    "size": data_size,
                    "dims": dims,
                    "_name": name,
                }
            )

        dag_model.unified = True
        dag_model.unified_meta = metas
        dag_model.unified_names = names_table.decode("utf-8", errors="replace")
        # The unified region bytes are carried separately; save_to_binary will
        # append them to the main blob and set unified_blob_offset accordingly.
        dag_model._unified_bytes = bytes(unified_bytes)

        # The unified members STAY in dag_model.initializers: the runtime reads
        # each one's dtype/dims out of the InitializerEntry side table before
        # sub-allocating it (core/runtime.cpp:419), and erases it there once
        # handled. save_to_binary writes their bytes once, into the unified
        # region, and points the side-table entry at that region.

        print(f"Unified {len(eligible)} initializers into a {len(unified_bytes)}-byte region")
        return len(eligible)


class RGBAConverter:
    """Convert eligible 4-D NCHW initializers to RGBA layout.

    Records a RGBAConversionMeta side table (original dtype, dims, blob offset)
    so the C++ loader can restore the logical NCHW dims for tensor allocation
    while the on-disk bytes are already RGBA-packed. This replaces the legacy
    ``rgba_conversion_metadata`` / ``rgba_conversion_names`` magic-initializer
    hack.
    """

    @staticmethod
    def convert(dag_model: "DAGBasedModel"):
        count = 0
        metas = []
        names_table = bytearray()
        for name, init in list(dag_model.initializers.items()):
            if len(init.dims) != 4:
                continue
            if init.data_type not in (1, 10):
                continue
            arr = np.ascontiguousarray(numpy_helper.to_array(init))
            n, c, h, w = init.dims
            # Pack NCHW -> RGBA: requires C % 4 == 0 so channels group into
            # RGBA quads. This mirrors the runtime's copyToGPUImage RGBA path.
            if c % 4 != 0:
                continue
            rgba = arr.reshape(n, c // 4, 4, h, w)
            rgba = np.transpose(rgba, (0, 1, 3, 4, 2))  # N, C/4, H, W, 4
            rgba = np.ascontiguousarray(rgba).reshape(n, c // 4, h, w, 4)
            new_arr = rgba
            new_init = numpy_helper.from_array(new_arr, name)
            new_init.data_type = init.data_type

            name_b = name.encode("utf-8")
            name_len = len(name_b)
            names_table.extend(name_b)

            dims = [int(d) for d in init.dims]
            metas.append(
                {
                    "dtype": int(init.data_type),
                    "name_len": name_len,
                    "offset": 0,  # filled by writer from blob offset
                    "size": int(new_arr.nbytes),
                    "dims": (dims + [0, 0, 0, 0])[:4],
                    "_name": name,
                }
            )
            dag_model.initializers[name] = new_init
            count += 1

        if count:
            dag_model.rgba = True
            dag_model.rgba_meta = metas
            dag_model.rgba_names = names_table.decode("utf-8", errors="replace")
            print(f"RGBA-converted {count} initializers")
        return count
