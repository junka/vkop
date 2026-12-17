"""The generic elemwise engine, and the epilogue that reads it.

fuse_elemwise_chain collapses single-consumer pointwise chains into one
FusedElemwise dispatch. It runs last among the pattern fusions by design: it
consumes whatever the specific passes above left. fuse_scale_bias_into_matmul
then folds the (MatMul * scalar + bias) program it produced back into the MatMul.
"""

import numpy as np
from onnx import numpy_helper

try:
    from ..dag import Node
except ImportError:  # flat-module layout
    from dag import Node

# `FusionOptimizer` is bound into this module's globals by optimizer.py once the
# aggregate class exists (see the bottom of that file). The pass bodies below
# spell shared helpers as `FusionOptimizer.<helper>`, which is a global lookup
# here, so that binding is all they need.


class ElemwiseFusionPasses:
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
            if not chain:
                continue
            # A single-op chain buys no dispatch saving for an op that already
            # has its own kernel -- that is what _FUSED_MIN_CHAIN protects. But
            # for an op with NO standalone kernel (Abs/Exp/Log/Round/Sign/
            # Ceil/LeakyRelu: the shader defines their opcodes, the runtime has
            # no op_type for them) a one-op FusedElemwise is the difference
            # between "runs" and "conversion refused" -- measured on a graph
            # whose only op was a lone Log. It costs exactly what the missing
            # kernel would have cost, so the floor does not apply.
            floor = 1 if (len(chain) == 1 and chain[0].op_type
                          in FusionOptimizer._FUSED_ONLY_OP_CODES) \
                else FusionOptimizer._FUSED_MIN_CHAIN
            if len(chain) >= floor:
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

    # ---- GELU epilogue fold into a column-biased MatMul ----
    # A single-consumer pointwise tail the chain fuser turned into one
    # FusedElemwise over a MatMul(col_bias) output is the ViT MLP's GELU
    # (tanh approximation: 0.5*x*(1+tanh(c0*(x + c1*x^3))), or the exact
    # erf form: 0.5*x*(1+erf(x/c0))). Folding it into the MatMul makes the
    # pack pass add the bias and apply the activation in the same dispatch
    # the bias alone took, deleting one FusedElemwise per site (24 + 4 on
    # the Qwen3-VL vision tower).
    #
    # The MatMul must already carry col_bias=1 on a dense 16-bit [A, W, bias]
    # contract (fuse_col_bias runs at priority 63, before this). The GELU
    # constants are copied from the FusedElemwise program's scalars block and
    # written as exact decimal strings: the generic attribute serializer
    # prints a float32 with std::to_string (6 decimals), while the string
    # form carries the full value the exported program used.
    @staticmethod
    def _fe_gelu_kind(words, scalars):
        """(kind, c0, c1) if the FusedElemwise program is one of the two GELU
        forms, else None. kind 1 = tanh form, 2 = erf form.

        Evaluated symbolically through the register machine (leaf registers
        are ('r', i), scalars ('s', idx), the result of an op is a nested
        tuple) and matched against the two target expression trees, with the
        operand order of commutative ops ignored. This does not depend on
        which registers the chain fuser happened to allocate."""
        def norm(e):
            if not isinstance(e, tuple):
                return e
            if len(e) == 3 and e[0] in ("mul", "add"):
                a, b = norm(e[1]), norm(e[2])
                return (e[0],) + tuple(sorted((a, b), key=repr))
            return (e[0],) + tuple(norm(x) for x in e[1:])

        def val(code, regs):
            if code >= 100:
                return ("s", code - 100)
            return regs.get(code)

        regs = {}
        n_inputs = 1 + sum(1 for _ in range(0))  # not known here; leaf regs
        # Leaf registers are whatever the programs reference below 100 but
        # never wrote; treat every unwritten register code as a leaf.
        for w in words:
            op, dst, a, b = w
            av = val(a, regs)
            bv = val(b, regs)
            if av is None:
                av = ("r", a)
            if bv is None:
                bv = ("r", b)
            if op == 1:
                e = ("add", av, bv)
            elif op == 3:
                e = ("mul", av, bv)
            elif op == 4:
                e = ("div", av, bv)
            elif op == 10:
                e = ("tanh", av)
            elif op == 13:
                e = ("erf", av)
            else:
                return None
            regs[dst] = e
        if not words or 0 not in regs:
            return None
        tree = norm(regs[0])

        def const_of(e, want):
            if isinstance(e, tuple) and e[0] == "s":
                v = float(scalars[e[1]])
                if abs(v - want) < 1e-6:
                    return True
            return False

        def scalar_val(e):
            return float(scalars[e[1]]) if isinstance(e, tuple) and \
                e[0] == "s" else None

        # Find the single leaf register in the expression.
        leaves = set()

        def collect(e):
            if isinstance(e, tuple):
                if e[0] == "r":
                    leaves.add(e[1])
                else:
                    for x in e[1:]:
                        collect(x)
        collect(tree)
        if len(leaves) != 1:
            return None
        lreg = next(iter(leaves))
        X = ("r", lreg)

        # tanh form: 0.5 * (x * (1 + tanh(c0 * (x + c1 * x^3))))
        def is_s(e, want):
            return const_of(e, want)

        # top: mul(s0.5, mul(X, add(s1, tanh(...))))  (any order inside mul)
        def split_mul(e):
            return (e[1], e[2]) if isinstance(e, tuple) and e[0] == "mul" else None

        def split_add(e):
            return (e[1], e[2]) if isinstance(e, tuple) and e[0] == "add" else None

        def match_scale_of(e, want, other):
            p = split_mul(e)
            if not p:
                return False
            a, b = p
            return (is_s(a, want) and b == other) or (is_s(b, want) and a == other)

        top = split_mul(tree)
        if top:
            # 0.5 * inner
            for c, inner in (top, top[::-1]):
                if is_s(c, 0.5):
                    # inner = X * (1 + tanh(t))
                    im = split_mul(inner)
                    if im:
                        for (i1, i2) in (im, im[::-1]):
                            ad = split_add(i2)
                            if i1 == X and ad:
                                for s1, th in (ad, ad[::-1]):
                                    if isinstance(th, tuple) and th[0] == "tanh" \
                                            and is_s(s1, 1.0):
                                        tm = split_mul(th[1])
                                        if tm:
                                            for (a1, targ) in (tm, tm[::-1]):
                                                c0v = scalar_val(a1)
                                                if c0v is None:
                                                    continue
                                                tadd = split_add(targ)
                                                if not tadd:
                                                    continue
                                                for x1, x3t in (tadd, tadd[::-1]):
                                                    if x1 != X:
                                                        continue
                                                    x3m = split_mul(x3t)
                                                    if not x3m:
                                                        continue
                                                    for c1e, cube in (x3m,
                                                                      x3m[::-1]):
                                                        c1v = scalar_val(c1e)
                                                        if c1v is None:
                                                            continue
                                                        cm = split_mul(cube)
                                                        if cm and (
                                                                (cm[0] == X and cm[1] == ("mul", X, X)) or
                                                                (cm[1] == X and cm[0] == ("mul", X, X))):
                                                            return (1, c0v, c1v)
        # erf form: 0.5 * (x * (1 + erf(x / c0)))
        if top:
            for c, inner in (top, top[::-1]):
                if is_s(c, 0.5):
                    im = split_mul(inner)
                    if im:
                        for (i1, i2) in (im, im[::-1]):
                            ad = split_add(i2)
                            if i1 == X and ad:
                                for s1, er in (ad, ad[::-1]):
                                    if isinstance(er, tuple) and er[0] == "erf" \
                                            and is_s(s1, 1.0):
                                        dv = er[1]
                                        if isinstance(dv, tuple) and dv[0] == "div":
                                            if dv[1] == X:
                                                c0v = scalar_val(dv[2])
                                                if c0v is not None:
                                                    return (2, c0v, 0.0)
        return None

    @staticmethod
    def match_gelu_into_matmul(dag_model):
        from onnx import TensorProto
        producer, consumers = FusionOptimizer.get_producer_consumer_from_dag(
            dag_model)
        matches = []
        for fe in dag_model.nodes.values():
            if fe.op_type != "FusedElemwise":
                continue
            out_name = fe.outputs[0]["name"]
            if any(o["name"] == out_name for o in getattr(dag_model, "outputs", [])
                   if isinstance(o, dict)):
                continue
            words, scalars = FusionOptimizer._fe_program(fe)
            kind = FusionOptimizer._fe_gelu_kind(words, scalars)
            if kind is None:
                continue
            # Exactly one non-scalar leaf input, and it must be a MatMul
            # output; scalar leaves must be single-element constants.
            mm = None
            ok = True
            for i, inp in enumerate(fe.inputs):
                arr = FusionOptimizer._guard_const_array(inp["name"], dag_model,
                                                         producer)
                if arr is not None and arr.size == 1:
                    continue
                p = producer.get(inp["name"])
                if p is None or p.op_type != "MatMul":
                    ok = False
                    break
                if mm is not None:
                    ok = False
                    break
                mm = p
            if not ok or mm is None:
                continue
            # The MatMul must be the dense col_bias form: transB allowed,
            # col_bias=1, 3 inputs [A, W, bias], 16-bit activation and weight.
            attrs = mm.attributes or {}
            if any(k not in ("transB", "col_bias") for k in attrs):
                continue
            cb = attrs.get("col_bias")
            cb = int((cb[0] if isinstance(cb, list) and cb else cb) or 0)
            if not cb or len(mm.inputs) != 3:
                continue
            if mm.inputs[1].get("dtype") not in (TensorProto.FLOAT16,
                                                 TensorProto.BFLOAT16):
                continue
            if mm.inputs[0].get("dtype") not in (TensorProto.FLOAT16,
                                                 TensorProto.BFLOAT16,
                                                 None):
                continue
            if FusionOptimizer._guard_const_array(
                    mm.inputs[2]["name"], dag_model, producer) is None:
                continue
            od = list(mm.outputs[0].get("shape") or [])
            if len(od) != 2 or not isinstance(od[-1], int) or od[-1] <= 0:
                continue
            if od[-1] % 8 != 0:
                continue
            # The FusedElemwise is the MatMul output's only consumer.
            cs = consumers.get(mm.outputs[0]["name"], [])
            if len(cs) != 1 or cs[0][0] is not fe:
                continue
            matches.append({"mm": mm, "fe": fe, "kind": kind[0],
                            "c0": kind[1], "c1": kind[2]})
        if matches:
            print(f"[fuse_gelu_into_matmul] {len(matches)} MatMul + GELU "
                  f"epilogue fold(s)")
        return matches

    @staticmethod
    def fold_gelu_into_matmul(dag_model, match) -> bool:
        mm, fe = match["mm"], match["fe"]
        if mm.name not in dag_model.nodes or fe.name not in dag_model.nodes:
            return False
        attrs = dict(mm.attributes)
        attrs["gelu"] = [int(match["kind"])]
        # Full-precision decimal strings (the flat serializers truncate a
        # float32 to 6 decimals; std::stof reads the string exactly).
        attrs["gelu_c0"] = repr(float(np.float32(match["c0"])))
        if match["kind"] == 1:
            attrs["gelu_c1"] = repr(float(np.float32(match["c1"])))
        mm.attributes = attrs
        mm.outputs = fe.outputs[:]
        del dag_model.nodes[fe.name]
        return True

