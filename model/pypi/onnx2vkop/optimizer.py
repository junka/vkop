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
    from ._fuse import fuse_const_weight
    from ._fuse import fuse_parallel_matmul
except ImportError:  # flat-module layout
    from dag import Node, _init_byte_len
    import numeric_audit
    import quant_format
    from bf16_weights import bf16_bits_to_fp32, fp32_to_bf16_bits
    from _fuse import fuse_const_weight
    from _fuse import fuse_parallel_matmul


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
    def _constant_value(node):
        """The value of an ONNX Constant node as an ndarray, in EVERY form.

        ONNX spells a Constant eight ways and the tensor form (`value`) is only
        the common one. The exporter picks `value_ints` for every small integer
        list it emits -- Reshape targets, Reduce axes, Squeeze axes, Slice
        bounds -- so reading `value` alone made those constants UNKNOWN: the
        consumer simply never folded.

        The H3 audio VAE is where this showed: all 33 weight-norm chains start
        `Reshape(weight_v, Constant(value_ints=[-1]))`, so the norm's axis list
        never resolved and 135 ReduceL2/Div/Mul weight expressions stayed in the
        graph as live ops over 232 MiB of weights. `_eval`'s fallback made it
        worse than not folding: it returned `np.array(0)` for a Constant it
        could not read, and a *wrong* constant folds silently -- a test built
        from the same spellings had `Reshape(W, [-1])` come out as the scalar 0.
        """
        for a in node.attribute:
            if a.name == "value":
                return numpy_helper.to_array(a.t)
            # The scalar/list spellings below carry the dtype implicitly, which
            # is why they are decoded to the type ONNX assigns (int64 / float32
            # / string) rather than to whatever numpy picks.
            if a.name == "value_int":
                return np.array(a.i, dtype=np.int64)
            if a.name == "value_ints":
                return np.array(list(a.ints), dtype=np.int64)
            if a.name == "value_float":
                return np.array(a.f, dtype=np.float32)
            if a.name == "value_floats":
                return np.array(list(a.floats), dtype=np.float32)
        return None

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
                value = ConstantFolder._constant_value(n)
                if value is not None:
                    const[n.output[0]] = value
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
            value = ConstantFolder._constant_value(node)
            if value is None:
                # Every other form (sparse_value, value_string, value_strings)
                # is either unreadable here or has no consumer that folds.
                raise NotImplementedError("Constant without a readable value")
            return [value]
        if op == "Shape":
            # Opset 15 added the `start` / `end` attributes: Shape returns a
            # SLICE of the dims, not always all of them. Ignoring them folded
            # Shape(x, start=0, end=1) to the full shape vector -- a silently
            # wrong constant feeding every downstream shape computation.
            dims = ConstantFolder._shape_of(model, node.input[0])
            if dims is None:
                raise NotImplementedError("Shape of unknown shape")
            start = _attr_i("start", 0)
            end = _attr_i("end", None)
            return [np.array(dims[start:end], dtype=np.int64)]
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
            # ONNX Expand's result is the BROADCAST of the input shape with the
            # target, not the target: `Expand([1,1,12], [512,1,1])` is
            # `[512,1,12]`. Using the target alone raised on every case where the
            # two differ in rank-alignment, which is the majority shape of a
            # filter broadcast, and where they happened to align it produced a
            # WRONG value with no exception at all.
            target = const[node.input[1]].astype(int).tolist()
            return [np.broadcast_to(
                const[node.input[0]],
                np.broadcast_shapes(const[node.input[0]].shape, target)
            ).copy()]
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
    "RotaryEmbedding", "ScatterElements", "ScatterRowsAdd", "ScatterND", "Shape", "Sigmoid",
    "Sin", "SinCos", "Slice", "Softmax", "Softplus", "Split", "Sqrt", "Squeeze", "Sub",
    "Tanh", "TopK", "Transpose", "Unsqueeze", "VisualGridEmbed", "Where", "KVCompact",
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


class ConstWeightFoldPass(OptimizationPass):
    """Evaluate a pure-constant weight subgraph into one initializer.

    The engine is `_fuse/fuse_const_weight.py`; this class is only the
    registration. Read that module's docstring for the contract and the
    measurement that motivated it (the H3 audio VAE's 135 weight-norm
    expressions, which read 232 MiB of weights three times per forward).

    Highest priority in CLEANUP, i.e. before every fusion: `fuse_conv_bn` skips
    a Conv whose weight is not an initializer, `ConvWeightLayoutPass` annotates
    nothing for one, and quantization -- after all passes -- cannot read one.
    Folding first is what puts the weight where all three can see it.
    """

    def __init__(self, priority: int = 99):
        super().__init__("fold_const_weight", priority, tier=PassTier.CLEANUP)

    def apply(self, dag_model) -> int:
        folded = fuse_const_weight.fold_weight_islands(dag_model)
        if folded:
            dag_model.build_dependencies()
        return folded


class CombineParallelMatMulPass(OptimizationPass):
    """Merge sibling MatMuls that share an activation into one MatMul + Split.

    The engine is `_fuse/fuse_parallel_matmul.py`; this class is only the
    registration. Read that module's docstring for the contract, and
    `tests/test_combine_parallel_matmul.py` for the alignment check that keeps
    the merged weight's column order in step with the Split's widths.

    Registered in MATMUL_EPILOGUE, i.e. after every epilogue fold has decided
    what each MatMul's inputs mean and after quantization's own folds have run
    their course: only a BARE two-input float MatMul is mergeable, so running
    earlier would either merge a node that later grows a bias or decline a node
    that later loses one.
    """

    def __init__(self, priority: int = 50):
        super().__init__("combine_parallel_matmul", priority,
                         tier=PassTier.MATMUL_EPILOGUE)

    def apply(self, dag_model) -> int:
        return fuse_parallel_matmul.combine_parallel_matmul(dag_model)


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


from ._fuse.fuse_layout import LayoutFusionPasses
from ._fuse.fuse_conv import ConvFusionPasses
from ._fuse.fuse_norm import NormFusionPasses
from ._fuse.fuse_attention import AttentionFusionPasses
from ._fuse.fuse_matmul_epilogue import MatMulEpilogueFusionPasses
from ._fuse.fuse_elemwise import ElemwiseFusionPasses
from ._fuse.fuse_shared import (NP_DTYPE as _NP_DTYPE,
                                concat_axis_ok as _concat_axis_ok)


class FusionOptimizer(LayoutFusionPasses, ConvFusionPasses,
                      NormFusionPasses, AttentionFusionPasses,
                      MatMulEpilogueFusionPasses,
                      ElemwiseFusionPasses):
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

        # Weight-space constant folding, first in CLEANUP so it lands before
        # every pass that reads a weight VALUE: fuse_conv_bn skips a Conv whose
        # weight is not an initializer, ConvWeightLayoutPass annotates nothing
        # for one, and quantization (after all passes) cannot read one. See
        # _fuse/fuse_const_weight.py for the contract and the measurement.
        optimizer.register_pass(ConstWeightFoldPass())

        # Sibling projections (q/k/v, gate/up) -> one wide product + Split.
        # MATMUL_EPILOGUE, so every epilogue fold has already decided what each
        # MatMul's inputs mean: only a bare two-input float MatMul is mergeable.
        optimizer.register_pass(CombineParallelMatMulPass())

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

        # Generic algebraic cleanups: a Cast whose input already carries the
        # type its `to` names (the dtype a producer declares after an earlier
        # pass rewrote it), and x*1 / x+0 / x-0 / x/1 with a scalar constant.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "eliminate_cast_to_own_dtype",
                FusionOptimizer.match_cast_to_own_dtype,
                FusionOptimizer.fold_cast_to_own_dtype,
                priority=99,
                tier=PassTier.CLEANUP,
            )
        )
        optimizer.register_pass(
            PatternBasedFusionPass(
                "eliminate_algebraic_noop",
                FusionOptimizer.match_algebraic_noop,
                FusionOptimizer.fold_algebraic_noop,
                priority=98,
                tier=PassTier.CLEANUP,
            )
        )
        # DAG-level CSE: identical pure nodes (Expand/Cast/Concat/... over the
        # same inputs and attributes) collapse onto one producer. Runs last in
        # PRUNE so it sees the graph every rewrite left behind.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "eliminate_common_subexpression_dag",
                FusionOptimizer.match_common_subexpression,
                FusionOptimizer.fold_common_subexpression,
                priority=50,
                tier=PassTier.PRUNE,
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

        # Transpose-into-MatMul (transB): fold Transpose(last-2-swap) -> MatMul(B)
        # into a MatMul with transB=1 (28 instances in Qwen3-VL attention).
        # Saves a Transpose dispatch per instance; the matmul shader reads B
        # transposed inline.
        #
        # LAYOUT, not ATTENTION. This is a pure "what layout is this tensor"
        # fold -- exactly what this tier is for -- and eliminate_repeat_kv_expand
        # below DEPENDS on it having run: on the K side the repeat chain sits
        # under a Transpose([0,1,3,2]), so B is only a Reshape once the
        # Transpose has become transB=1. It was registered under ATTENTION
        # while repeat_kv sat in LAYOUT, i.e. *after* its own dependency, and
        # the tier order silently overrode the prose. The cost was 28 of 28
        # attention blocks on Qwen3-VL: repeat_kv rewired V in round 0, K only
        # in round 1 (after transB folded), and fuse_into_attention --
        # which runs once per round -- never saw both sides in KV-head form.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_transpose_into_matmul",
                FusionOptimizer.match_transpose_into_matmul,
                FusionOptimizer.fold_transpose_into_matmul,
                priority=85,
                tier=PassTier.LAYOUT,
            )
        )

        # repeat_kv Expand 消除：MatMul B 侧改接 KV cache 本体，GQA head 复制
        # 下沉到 MatMul（host grouped-batch 检测 + shader bmap）。必须在
        # fuse_transpose_into_matmul (85) 之后——k 链的 Transpose 折成
        # transB=1 后 B 侧才是 Reshape 输出；在 fuse_unsqueeze_eliminate (76)
        # 之前——整链结构完整时才能匹配消除。（两者现在同在 LAYOUT 层，靠
        # priority 85 > 84 表达这个先后；tier 顺序不会再把它反过来。）
        optimizer.register_pass(
            PatternBasedFusionPass(
                "eliminate_repeat_kv_expand",
                FusionOptimizer.match_repeat_kv_expand,
                FusionOptimizer.fold_repeat_kv_expand,
                priority=84,
                tier=PassTier.LAYOUT,
            )
        )

        # NonZero -> Transpose(perm=[1,0]) -> Squeeze(axes=[1]) -> row indices.
        # Squeeze can read NonZero's [1, count] output directly with axes [0];
        # the Transpose is pure layout and goes away. LAYOUT, priority 96 so it
        # sees the Transpose before fold_aliasable_squeeze_unsqueeze (95) could
        # alias/replace the Squeeze (or its dynamic-shaped input) out from under
        # the pattern, and before PRUNE drops the now-dead Transpose.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_nonzero_transpose_squeeze",
                FusionOptimizer.match_nonzero_transpose_squeeze,
                FusionOptimizer.fold_nonzero_transpose_squeeze,
                priority=96,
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

        # Deepstack injection: ScatterElements(X, Expand(idx), Gather(X,idx)+emb)
        # == ScatterElements(X, Expand(idx), emb, reduction="add") when idx is a
        # unique row index vector (NonZero-derived). Saves the Gather and Add
        # per deepstack layer. LAYOUT (priority 94), before fuse_elemwise_chain
        # (ELEMWISE tier): the Add(Gather, emb) must still be a plain Add node
        # when this matcher inspects it, not a fused FusedElemwise.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_deepstack_scatter",
                FusionOptimizer.match_deepstack_scatter,
                FusionOptimizer.fold_deepstack_scatter,
                priority=94,
                tier=PassTier.LAYOUT,
            )
        )

        # Deepstack row-scatter chain: Add -> Reshape -> ScatterElements(
        # axis=0, add) -> Reshape becomes one ScatterRowsAdd(data, idx1d,
        # updates, inner), dropping the 6 Reshapes, the Expand of the 1-D row
        # index and (when data has no other data consumer) the full data copy.
        # LAYOUT (priority 93), after fold_deepstack_scatter (94) has made the
        # reduction "add" with the gathered embedding as updates.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_scatter_rows_add",
                FusionOptimizer.match_scatter_rows_add,
                FusionOptimizer.fold_scatter_rows_add,
                priority=93,
                tier=PassTier.LAYOUT,
            )
        )

        # Visual tower grid/bilinear/RoPE chain (int64 grid_thw -> interpolated
        # pos_embed + RoPE phase, ~75 nodes that fuse_elemwise_chain cannot
        # touch because the grid arithmetic is int64) becomes one host-only
        # dual-output op. LAYOUT (priority 98): before fold_sincos (92) which
        # expects the Concat/Cos/Sin consumer of the phase Reshape output.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_visual_grid_embed",
                FusionOptimizer.match_visual_grid_embed,
                FusionOptimizer.fold_visual_grid_embed,
                priority=98,
                tier=PassTier.LAYOUT,
            )
        )

        # Duplicate-Concat + Cos/Sin (both the visual tower's phase form and
        # the LLM mrope table form) becomes one dual-output SinCos op. LAYOUT
        # (priority 92): before fuse_elemwise_chain (60) would swallow the
        # casts on the branch, and after fold_algebraic_noop (CLEANUP) has
        # removed the Mul(*1.0) scalings the exports put after Cos/Sin.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_sincos",
                FusionOptimizer.match_sincos,
                FusionOptimizer.fold_sincos,
                priority=92,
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
                "fuse_conv_scalar_mul",
                FusionOptimizer.match_conv_scalar_mul,
                FusionOptimizer.fold_conv_scalar_mul,
                priority=84,
                tier=PassTier.CONV,
            )
        )

        # Edge Pad folded into the Conv/ConvTranspose kernel: pad_mode=1 plus
        # the aggregate spatial pads. Sits below the weight/bias/activation
        # folds (90-84) so they see the original Conv leaves, and above
        # annotate_conv_weight_layout (71) so the weight layout is labeled on
        # the survivors.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_edge_pad",
                FusionOptimizer.match_edge_pad,
                FusionOptimizer.fold_edge_pad,
                priority=82,
                tier=PassTier.CONV,
            )
        )

        # ConvTranspose output crop folded from a following Slice
        # (audio VAE: 127 upsamplers each end in Slice(15:-15) along L).
        # Runs after fuse_conv_scalar_mul (84) and fold_edge_pad (82) so the
        # Slice sees the renamed ConvTranspose output and pads are folded.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fold_convtranspose_slice",
                FusionOptimizer.match_convtranspose_slice,
                FusionOptimizer.fold_convtranspose_slice,
                priority=81,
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

        # RMSNorm -> RotaryEmbedding: the per-head q_norm/k_norm sits directly
        # in front of RoPE on every attention block (Qwen3). Fold the norm into
        # the RE dispatch (norm_eps + a 4th weight input) so the head row is
        # normalized and rotated in one pass. Runs after fuse_rotary_embedding
        # (80) / fuse_transpose_into_rotary (79) / fold_cast_into_rotary (77)
        # so X is already the RE's direct input, and before the ATTENTION-tier
        # qkv component fold which rewrites RE's input[0].
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_rmsnorm_into_rotary",
                FusionOptimizer.match_rmsnorm_into_rotary,
                FusionOptimizer.fold_rmsnorm_into_rotary,
                priority=76,
                tier=PassTier.NORM_ROPE,
            )
        )

        # H3 partial RoPE: Concat(RotaryEmbedding(Slice(norm(x), 0, .96)),
        # Slice(norm(x), 96, end)) where norm is the same qk RMSNorm. Fold the
        # two Slices + Concat + RMSNorm into one RotaryEmbedding over the
        # [B,S,H,D] input: rotary.comp already supports partial rotary
        # (cos/sin row width < head_dim) plus the fused norm and the rank-4
        # seq-leading decode. Runs after fuse_rmsnorm_into_rotary (76): the
        # qk norm here feeds slices, not RE directly, so the two match
        # disjoint shapes. Before fuse_attention_seq_major so the folded RE
        # output is what the Attention seq_major fold sees.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_partial_rope_norm",
                FusionOptimizer.match_partial_rope_norm,
                FusionOptimizer.fold_partial_rope_norm,
                priority=75,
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

        # Merged QKV projection: CombineParallelMatMulPass (MATMUL_EPILOGUE,
        # after this tier in round N) leaves one wide MatMul + Split(axis=-1)
        # feeding three Reshapes into RE(Q)/RE(K)/Attention(V). Point those
        # three at the merged [B,S,C_total] tensor with an explicit
        # [offset, heads, head_dim, stride] window and drop the Split + three
        # Reshapes in round N+1. Runs after fuse_qkv_components (72) because
        # the vision-tower component read is a different layout and declines
        # these shapes; both declare disjoint operands.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_parallel_qkv_components",
                FusionOptimizer.match_parallel_qkv_components,
                FusionOptimizer.fold_parallel_qkv_components,
                priority=71,
                tier=PassTier.ATTENTION,
            )
        )

        # Attention flat output: fuse_attention_seq_major leaves Y seq-major
        # [B,S,H,D], whose bytes are already the [B,S,H*D] row-major layout the
        # o_proj MatMul reads, and the graph still has a Reshape per layer to
        # relabel it (28 on the LLM, 24 on the vision tower). Declaring
        # `y_flat` lets execute() publish the flat shape directly (and refresh
        # it on a replayed segment) and the Reshape node -- plus its host-side
        # shape resolution and graph level -- disappears.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_attention_flat_output",
                FusionOptimizer.match_attention_flat_output,
                FusionOptimizer.fold_attention_flat_output,
                priority=70,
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
        # Add. converter._fusions_the_target_cannot_run drops it for --act
        # fp32 and the image backend: the pack pass reads/writes 16-bit
        # activations only, and the image backend has no col_bias path.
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

        # GELU epilogue into a column-biased MatMul: the pointwise tail
        # fuse_elemwise_chain left as one FusedElemwise over a
        # MatMul(col_bias) output is folded into the MatMul (gelu=1 tanh /
        # gelu=2 erf, constants from the program). Runs AFTER the chain fuser
        # (60) so the program is visible, and reads the col_bias node
        # fuse_col_bias (63) produced. The pack pass applies bias + GELU in
        # the same dispatch the bias alone took.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_gelu_into_matmul",
                FusionOptimizer.match_gelu_into_matmul,
                FusionOptimizer.fold_gelu_into_matmul,
                priority=58,
                tier=PassTier.POST_ELEMWISE,
            )
        )

        # Snake epilogue into ConvTranspose: the elementwise chain fuser has
        # collapsed the BigVGAN `x + sin^2(alpha*x) * ib` chain into one
        # FusedElemwise over a ConvTranspose; fold it into the ConvTranspose
        # kernel (activation=Snake, [2, OC] parameter table). Runs after the
        # chain fuser (60) so the 5-word program is visible, and after all and
        # the Conv-family folds (CONV tier) that own the ConvTranspose inputs.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_convtranspose_snake",
                FusionOptimizer.match_convtranspose_snake,
                FusionOptimizer.fold_convtranspose_snake,
                priority=57,
                tier=PassTier.POST_ELEMWISE,
            )
        )

        # AdaLN modulation into RMSNorm (DiT blocks: MiniMax-H3): the chain
        #   RMSNorm(x, w) -> FusedElemwise(y * (1 + gather(scale)) +
        #                                  gather(shift))
        # where each gather is Gather(axis 0)(Slice(last axis)(table, s, e),
        # idx), and the residual path Mul(gather(gate), sublayer_out) feeding
        # RMSNorm(residual=1), fold into ONE RMSNorm (ops/RMSNorm.hpp,
        # adaln=1[, gate=1]). The [S, H] modulation tensors are never
        # materialized: the kernel reads the few table rows the index selects.
        # POST_ELEMWISE because the modulate chain only becomes one
        # FusedElemwise once fuse_elemwise_chain (60) has run.
        optimizer.register_pass(
            PatternBasedFusionPass(
                "fuse_adaln_rmsnorm",
                FusionOptimizer.match_fuse_adaln_rmsnorm,
                FusionOptimizer.fold_fuse_adaln_rmsnorm,
                priority=56,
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





    # ---- nop Cast chains (Cast A→B 紧接 Cast B→A，中间无其他消费者）----
    # HF eager attention/layernorm 常产出 f16→f32→f16 的空转 Cast 对。ONNX optimizer
    # 的 eliminate_nop_cast 只处理单 Cast 输入输出同型；这里是「两 Cast 互抵」链，
    # 需把第二个 Cast 的所有消费者重定向到第一个 Cast 的输入，删两个节点。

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







    # ---- RMSNorm fusion ----
    # Collapses the 9-op HF RMSNorm decomposition into one RMSNorm op:
    #   Cast0(fp16->fp32) -> Pow(2) -> ReduceMean(axes=[-1]) -> Add(eps)
    #     -> Sqrt -> Div(1,.) -> Mul(x,.) -> Cast1(->fp16) -> Mul(weight) -> OUT
    # The leading Cast0 has 2 consumers (Pow for variance, Mul for x*inv_rms),
    # which is why fuse_elemwise_chain can't take it (single-consumer invariant).
    # Must run BEFORE fuse_elemwise_chain (priority 60); registered at 82.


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



    # ---- Router Softmax into TopK ----
    # An MoE router's `p = Softmax(logits); v, i = TopK(p, k)`: Softmax is
    # monotonic, so TopK over the logits picks the same experts, and the
    # TopK kernel (softmax=1, ops/Topk.hpp) turns the k chosen logits into
    # their probabilities from the row max and exp-sum it already holds in
    # shared memory. One dispatch and graph level per layer.
    _SOFTMAX_TOPK_MAX = 256   # one TopK workgroup holds the whole row



    # ---- Residual add into RMSNorm ----
    # A pre-norm decoder writes, twice per layer,
    #     h = residual + sublayer_out ;  n = RMSNorm(h)
    # and h is read again by the next residual add. RMSNorm(residual=1)
    # (ops/RMSNorm.hpp) takes both addends, writes n AND h, so the Add -- its
    # own dispatch and graph level -- disappears. h keeps its tensor name
    # (RMSNorm's second output), so every other reader is untouched.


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


    # ---- LayerNorm runtime-scale fusion (adaLN modulation) ----
    # Folds `LayerNormalization(x, 1, 0) -> Mul(., s)`, where s is a runtime
    # tensor holding one value per normalized channel (shape [1, .., 1, C]),
    # into `LayerNormalization(x, s, 0)`: with gamma = 1 and beta = 0,
    # LN(x) * s == (x - mu) / sigma * s, which is exactly LN with weight s.
    # The runtime LayerNorm binds its weight as an ordinary SSBO of C
    # elements, so a runtime weight needs no kernel change. Qwen-Image's DiT
    # has 64 of these (norm1/norm2 per block, scaled by 1 + scale_msa/mlp).


    # ---- Transpose-into-MatMul (transB) fusion ----
    # Folds Transpose(perm=[..., last two swapped]) -> MatMul(B) into the
    # MatMul with a transB attribute, so the matmul shader reads B transposed
    # inline (B[j*K+k] instead of B[k*N+j]). The Qwen3-VL attention has 28
    # instances (K-cache transpose before Q@K^T), all perm=[0,1,3,2].
    # Only folds a pure last-two-dims swap (the transB shader flag handles
    # exactly that); other perms are left as a real Transpose dispatch.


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


    # ---- Expand feeding only broadcasting binary ops ----
    _BROADCAST_BINARY = ("Add", "Sub", "Mul", "Div", "Max", "Min", "Pow")



    # ---- Transpose that only moves size-1 axes -> Reshape ----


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




    # ---- Unsqueeze -> RotaryEmbedding(cos/sin) fusion ----
    # Unsqueeze adds a size-1 axis (typically axis=1) to broadcast cos/sin
    # from [B,S,HD] to [B,1,S,HD]. Adding a size-1 axis does not change the
    # linear index layout (stride×1 = no-op), so RE can read the upstream
    # tensor directly. Collapses 112 Unsqueeze nodes across 56 RE ops
    # (cos+sin per layer) for zero runtime cost.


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


    # ---- generic Unsqueeze elimination (Concat, Expand, Cast, ...) ----
    # Any Unsqueeze with a single-element axis that feeds only one op type
    # can be skipped — adding a size-1 axis never changes the linear buffer
    # layout, so downstream ops can read the upstream tensor directly.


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
        "Ceil": 26,
        "Softplus": 22,
        # Sin/Cos: Snake (BigVGAN's `x + sin^2(ax)/a`, 127 sites on the audio
        # VAE decoder) and every hand-written positional-encoding table are
        # built from them, and without a code here the chain fuser stops at the
        # sin -- each one stays its own dispatch and the
        # `1 + 2*sin^2(ax)` half of Snake never joins it. The phase-chain rule
        # in fp16_graph (a Sin/Cos phase stays fp32) reads the graph BEFORE the
        # fusions, so it still sees the Sin/Cos nodes it must protect.
        "Sin": 24, "Cos": 25, "Ceil": 26,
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
    # Ops with an OP_ code but NO standalone runtime kernel (no entry in
    # shader_map.runtime_op_names(), so OpType::UNKNOWN and a refused
    # conversion). A one-op chain is allowed for these: without it the op has
    # nowhere to run at all. model/pypi/tests/test_fused_op_codes.py derives
    # the set from shader_map, so a later kernel landing here fails loudly
    # rather than keeping a pointless indirection.
    _FUSED_ONLY_OP_CODES = frozenset(
        {"Abs", "Exp", "Log", "Round", "Sign", "Ceil", "LeakyRelu"})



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
            "Sigmoid", "Tanh", "Gelu", "Erf", "Neg", "Sin", "Cos", "SinCos",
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
            if node.op_type in ("Cos", "Sin", "SinCos"):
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

            # Every per-output-channel byte kernel (MatMul/Gemm B, Conv,
            # ConvTranspose) is gated by the shared helper: it validates the
            # weight slot, rank, layout and grouping, and returns the exact
            # reduce/broadcast/scale shapes the kernel indexes. Anything else
            # -- a bias, a Snake table, an LSTM/GRU weight, a mixed-op reader,
            # a rank this kernel does not take -- stays float instead of
            # producing a graph whose only possible answer is a wrong one.
            if not consumers:
                # Orphaned initializer: nothing reads it, keep it as is.
                skipped_count += 1
                continue
            if not consumer_ops <= safe_weight_operators:
                if consumer_ops & sensitive_parameters:
                    print(
                        f"Preserving '{name}' as FP32: consumed by sensitive "
                        f"operators {sorted(consumer_ops & sensitive_parameters)}"
                    )
                skipped_count += 1
                continue
            gate = Quantizer._match_weight_only(
                name, initializer, consumers, "int8")
            if not gate["eligible"]:
                print(
                    f"Preserving '{name}' as FP32: "
                    f"{', '.join(gate['reasons'])}"
                )
                skipped_count += 1
                continue

            reason = f"consumed by safe operators {consumer_ops}"
            # fp16 -> fp32 is lossless, so the quantization math and the
            # error metrics below see exactly what an fp32 source would give.
            # Read-only from here on (every step below builds a new
            # array), so the "original" is arr itself, not a second copy.
            arr = numpy_helper.to_array(initializer).astype(np.float32, copy=False)
            original_fp32 = arr

            # Per-output-channel reduction in the view the gate described
            # (Conv/ConvTranspose reshape [G, ICG, OCG, *K] for grouped CT;
            # MatMul/Gemm reduce transB's K axis).
            view = arr.reshape(gate["view_shape"])
            reduce_axes = gate["reduce_axes"]
            amax_keep = np.amax(np.abs(view), axis=reduce_axes, keepdims=True)
            scale_keepdims = amax_keep / 127.0
            scale_keepdims = np.where(scale_keepdims == 0, 1.0, scale_keepdims)
            arr_int8 = np.round(view / scale_keepdims).astype(np.int8)

            amax = np.amax(np.abs(view), axis=reduce_axes, keepdims=False)
            scale = amax / 127.0
            scale = np.where(scale == 0, 1.0, scale)
            # One entry per output channel, flattened for storage.
            scale = np.ascontiguousarray(scale).reshape(gate["scale_shape"])
            arr_int8 = arr_int8.reshape(arr.shape)

            # === 反量化: INT8 -> FP32 ===
            # Broadcast the stored scale back over the reduction axes in the
            # same view the quantizer used, then back to the stored shape.
            scale_broadcast = np.asarray(scale, dtype=np.float32).reshape(
                gate["broadcast_shape"])
            dequantized = (arr_int8.reshape(view.shape).astype(np.float32)
                           * scale_broadcast).reshape(arr.shape)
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

    # The ops each format has a kernel for. gemm.comp and conv2d.comp/
    # convtranspose.comp all decode int8 and fp8 (the same two byte grids with
    # one per-output-channel fp32 scale); the nibble and nvfp4 kernels are
    # MatMul-only. LSTM/GRU/RNN have no weight-only kernel in this tree, so
    # they are not listed -- a weight they own stays float instead of landing
    # in a graph no route can execute.
    _WEIGHT_OPS = {
        "int8": ("MatMul", "Gemm", "Conv", "ConvTranspose"),
        # fp8 reaches MatMul, Conv and ConvTranspose: buffer/conv2d.comp and
        # buffer/convtranspose.comp decode both grids (the same per-output-
        # channel scale as int8).
        "fp8": ("MatMul", "Conv", "ConvTranspose"),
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
            "transb": None, "view_shape": dims, "reduce_axes": (),
            "broadcast_shape": (), "scale_shape": (), "layout": "mm",
            "chan_axis": -1, "groups": 1,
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
            # Conv / ConvTranspose weights: per-output-channel reduction with
            # no transB. Both kernels index the scale by output channel, so the
            # weight has to sit in the single weight slot (input 1) of every
            # consumer: a bias (idx 2), a Snake table (idx 3) or any other
            # shared initializer is not a weight and appending a scale would
            # shift the node's slots.
            if family not in ("int8", "fp8"):
                reasons.append("no Gemm/MatMul consumer")
                return out
            if len(per_column) != 0 and len(op_types) != 1:
                reasons.append(
                    f"consumed by more than one weight op {sorted(op_types)}")
                return out
            for node in consumers:
                uses = [i for i, inp in enumerate(node.inputs)
                        if inp.get("name") == name]
                if uses != [1]:
                    reasons.append(
                        f"{node.op_type} reads '{name}' at input(s) {uses}; "
                        f"only the weight slot (input 1) is quantizable")
                    return out
            layout = Quantizer._conv_weight_layout(consumers, dims)
            if layout is None:
                reasons.append(
                    f"dims={dims} has no supported Conv/ConvTranspose "
                    f"output-channel layout")
                return out
            out.update(layout)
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
        out["view_shape"] = list(dims)
        out["reduce_axes"] = (out["axis"],)
        out["broadcast_shape"] = tuple(
            1 if i == out["axis"] else d for i, d in enumerate(dims))
        # k is the reduction (input-channel) axis: a transB=1 weight is
        # stored [N, K], so its K is the SECOND dim. AWQ reads k to size the
        # per-input-channel scale it multiplies into the weight.
        if out["transb"] == 1:
            out["n"], out["k"] = dims
        else:
            out["k"], out["n"] = dims
        out["scale_shape"] = (out["n"],)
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
            # fp8 [x, W_e4m3, row_scale fp32]: only the --matmul-quant
            # fp8row448 CUDA arm has an fp8 swiglu epilogue (silu(g)*u) and
            # its contract requires E4M3 + fp32 scale + the stamped
            # matmul_quant attribute (ops/Matmul.hpp's swiglu_fp8 gate).
            mq = node.attributes.get("matmul_quant")
            if isinstance(mq, (list, tuple)) and len(mq) == 1:
                mq = mq[0]
            if isinstance(mq, bytes):
                mq = mq.decode("utf-8", "replace")
            if (payload is not None
                    and payload.data_type == onnx.TensorProto.FLOAT8E4M3FN
                    and len(node.inputs) == 3
                    and mq == "fp8row448"):
                s_init = dag_model.initializers.get(node.inputs[2]["name"])
                if (s_init is not None
                        and s_init.data_type == onnx.TensorProto.FLOAT):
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
                f"under those formats (the one exception is an E4M3 weight "
                f"with a matmul_quant=\"fp8row448\" attribute and an fp32 "
                f"scale, which the CUDA fp8row448 arm folds)."
            )

    # Back-compat alias: callers and tests written before the swiglu arm.
    _validate_down_act_nodes = _validate_folded_weights

    @staticmethod
    def _conv_weight_layout(consumers, dims):
        """How a Conv/ConvTranspose weight is quantized per output channel.

        Returns dict(view_shape, reduce_axes, broadcast_shape, scale_shape,
        axis) or None when the shape/op is not one the runtime kernels read:

          * Conv weight [OC, IC/group, *K] (rank 3/4/5; buffer/conv2d.comp
            supports 1-D, 2-D and 3-D): reduce the input channels and kernel
            axes, keep one scale per OC.
          * ConvTranspose weight [IC, OC/group, *K], with `group` = G from the
            node: reshape to [G, IC/group, OC/group, *K] (group-major, the
            order the kernel walks: `oc = g*ocg + j`) and reduce the IC/group
            and kernel axes, leaving [G, OC/group] flattened to [OC]. A
            rank-3 [IC, OC, K] 1-D upsampler is the same formula with one
            kernel axis, which is where the old per-rank special cases crashed.

        The reduce axes live in `view_shape` space; `axis` is an alias for
        them so callers that only know `axis` (fp8 pass, docs) still work.
        """
        if len(consumers) != 1:
            return None
        node = consumers[0]
        rank = len(dims)
        if rank == 0:
            return None
        if node.op_type == "Conv":
            if rank not in (3, 4, 5):
                return None
            try:
                groups = int(node.attributes.get("group", 1) or 1)
            except (TypeError, ValueError):
                return None
            if groups < 1 or dims[1] < 1:
                return None
            oc = dims[0]
            if oc % groups:
                return None
            ocg = oc // groups
            icg = dims[1]
            k = icg * groups
            n = ocg * int(np.prod(dims[2:])) if rank > 2 else ocg
            view = list(dims)
            reduce_axes = (1,) + tuple(range(2, rank))
            bcast = [oc] + [1] * (rank - 1)
            scale_shape = (oc,)
            layout = "conv"
        elif node.op_type == "ConvTranspose":
            if rank not in (3, 4):
                return None
            try:
                groups = int(node.attributes.get("group", 1) or 1)
            except (TypeError, ValueError):
                return None
            if groups < 1 or dims[0] % groups:
                return None
            icg = dims[0] // groups
            if icg < 1:
                return None
            ocg = dims[1]
            oc = ocg * groups
            k = dims[0]
            n = ocg * int(np.prod(dims[2:]))
            view = [groups, icg, ocg] + list(dims[2:])
            vrank = len(view)
            reduce_axes = (1,) + tuple(range(3, vrank))
            bcast = [groups, 1, ocg] + [1] * (rank - 2)
            scale_shape = (oc,)
            layout = "conv_transpose"
        else:
            return None
        if oc <= 0 or icg <= 0 or ocg <= 0:
            return None
        return {
            "layout": layout,
            "groups": groups,
            "k": k,
            "n": n,
            "chan_axis": 1,
            "view_shape": view,
            "reduce_axes": reduce_axes,
            "broadcast_shape": bcast,
            "scale_shape": scale_shape,
            "axis": reduce_axes,
        }

    @staticmethod
    def _int8_conv_axis(consumers, dims):
        """Back-compat: the reduce axes a Conv/ConvTranspose weight uses, or
        None when the shape has no supported layout."""
        layout = Quantizer._conv_weight_layout(consumers, dims)
        return None if layout is None else layout["axis"]

    @staticmethod
    def _int8_scale_shape(consumers, dims, axis):
        """Back-compat: the 1-D scale length a Conv/ConvTranspose weight
        stores (one entry per output channel), or the old generic fallback for
        a caller that has already reduced some other axis."""
        layout = Quantizer._conv_weight_layout(consumers, dims)
        if layout is not None:
            return int(layout["scale_shape"][0])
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
        MatMul, Conv and ConvTranspose (``_WEIGHT_OPS["fp8"]``). Conv weights
        are [OC, IC/group, *K] and take the per-output-channel layout INT8
        already uses; ConvTranspose weights are [IC, OC/group, *K] with the
        group's output channels reduced together, exactly as its int8 kernel
        indexes the table by output channel. Both runtimes decode either grid
        with the same per-channel scale.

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
            if name in getattr(dag_model, "deferred_weights", {}):
                # Streamed weight: its bytes and scale are written by
                # weight_stream; nothing to decode here.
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
            # is transB's answer (or the gate's Conv layout).
            axis = gate["axis"]

            arr = numpy_helper.to_array(initializer).astype(np.float32, copy=False)
            view = arr.reshape(gate["view_shape"])
            reduce_axes = gate["reduce_axes"]
            amax = np.amax(np.abs(view), axis=reduce_axes, keepdims=False)
            scale = np.where(amax == 0, 1.0, amax / max_finite).astype(np.float32)
            scale = np.ascontiguousarray(scale).reshape(gate["scale_shape"])
            broadcast = np.asarray(scale, dtype=np.float32).reshape(
                gate["broadcast_shape"])

            clipped = np.clip(view / broadcast, -max_finite, max_finite)
            codes = Quantizer._fp8_encode(clipped, exp_bits, mant_bits).reshape(
                arr.shape)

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
            dequantized = (
                np.where(codes & 0x80, -mag, mag).reshape(gate["view_shape"])
                * broadcast).reshape(arr.shape)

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
                                    exclude=None, calib_percentile=None):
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

        `calib_percentile` --awq-stats-percentile: which reduction over the
        dumped rows produces each channel's magnitude. None/"absmax" is the
        maximum (what every existing stats file holds); a number in (0, 100]
        takes that percentile, so one outlier token cannot set the range.
        """
        from . import awq as awq_mod

        stats = (awq_mod.load_stats(stats_path, calib_percentile)
                 if stats_path else None)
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
                        "transpose_payload", "col_concat")):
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
        per_tensor = (scale.ndim == 0
                      or (scale.ndim == 1 and scale.shape[0] == 1))
        if scale.ndim > 1:
            raise ValueError(
                f"'{payload.name}': {label} scale has rank {scale.ndim}. The "
                f"{label} kernel walks one fp32 scale per output column, so a "
                f"blocked table has no kernel here."
            )
        if per_tensor:
            # A per-tensor scale is broadcast to the per-column table the
            # kernel reads. onnxruntime's quantize_static emits this by
            # default (per_channel defaults to False), so refusing it would
            # reject a default ORT QDQ export while accepting only the
            # non-default per-channel one. Broadcasting one value over n
            # columns is lossless.
            PreQuantizedWeights._require_finite(scale, payload.name, label)
            val = np.float32(scale.reshape(-1)[0])
            dag_model.initializers[scale_init.name] = numpy_helper.from_array(
                np.full((n,), val, dtype=np.float32), scale_init.name
            )
            PreQuantizedWeights._rewire(cs, node, payload, dims,
                                        scale_init.name, [n])
            return
        axis = PreQuantizedWeights._axis(node, 1, len(dims))
        if axis != cols_axis:
            raise ValueError(
                f"'{payload.name}': per-axis {label} scale indexes dim {axis} "
                f"(length {scale.shape[0]}), but the kernel's scale indexes the "
                f"output columns — dim {cols_axis} (length {n}) of a {dims} "
                f"{'[K, N]' if tb == 0 else '[N, K]'} weight."
            )
        if scale.shape[0] != n:
            raise ValueError(
                f"'{payload.name}': per-axis {label} scale has "
                f"{scale.shape[0]} entries, but the kernel's scale indexes the "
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
            # no longer a weight. A Snake-fused ConvTranspose's [2, OC]
            # epilogue table at idx 3 is read as an ordinary SSBO by the
            # buffer shader, and the unified region would turn it into a
            # uniform BufferView the shader cannot bind.
            if consumer.op_type == "ConvTranspose":
                act = consumer.attributes.get("activation")
                if act not in (None, "", "None"):
                    if idx == 1:
                        return True
                    continue
                if idx > 2:
                    continue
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


# The pass bodies in the mixin modules refer to shared helpers as
# `FusionOptimizer.<helper>`. That is a module-global lookup in each of
# those modules, so the finished class is bound there once, here, after
# it exists. This is what keeps the split free of circular imports.
from ._fuse import (fuse_layout as _fl, fuse_conv as _fc,
                    fuse_norm as _fn, fuse_attention as _fa,
                    fuse_matmul_epilogue as _fme,
                    fuse_elemwise as _fe)  # noqa: E402
for _mixin in (_fl, _fc, _fn, _fa, _fme, _fe):
    _mixin.FusionOptimizer = FusionOptimizer
