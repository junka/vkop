"""Shader-key manifest for onnx2vkop's per-model archive selection.

Mirrors core/ShaderKeys.hpp on the C++ side. The Python copy is what a
per-model vkop_shaders.bin is filtered by; the C++ copy is what a running
Runtime looks each op up in. They MUST agree — a mismatch means the archive
either lacks a shader the graph will ask for (Runtime falls back to an
embedded pointer, defeating strip mode) or ships shaders the graph never
touches (wasted bytes). model/pypi/tests/test_shader_map_agrees.py parses
both sides and fails on drift.

Since the kernel plan landed, agreement is no longer something the two sides
have to *re-derive* at run time: `plan_for_op` is written into the .vkopbin
as `Model.kernel_plans` and Node.plan points at it, so the runtime reads the
answer the converter committed to (C++'s table is the fallback for files
written before the field existed, and for the host-side post-process ops).
The same plans drive the archive filter above, so "what the file says" and
"what the file carries" cannot disagree.

Keys are the ONNX-style op_type strings a vkopbin actually stores (Conv,
MaxPool, BatchNormalization, ...) — the same inputs C++'s
convert_opstring_to_enum() accepts. Where the vkop-internal name differs
("Conv2d", "Maxpool2d", ...) we accept both spellings so a converter pass
that writes the internal name still maps cleanly.

Selection at conversion time is intentionally wider than what the C++
Runtime actually dispatches on a given GPU. Two kinds of over-inclusion:

  · fp16 variants even for fp32 graphs — a driver that runs the model on a
    GPU with only fp32 shader support picks the fp32 key at load time; a
    GPU that supports fp16 might pick the fp16 key. Emitting both keeps the
    archive portable across targets without a reconvert.
  · Secondary pipelines (Matmul's coop / coop16 / coop_i8 / pack / w8_wide,
    Conv2d's
    pack, the int64 twin of Expand/Concat/Gather/Equal/Where). These are
    built lazily inside each op's set_runtime_device() based on device
    features and input dtype. Conversion time cannot know them, so we ship
    all of them for any op whose class has secondaries.

Backend selection IS knowable at conversion time — the `-r/--rgba` flag
picks image vs buffer, and that flag decides what the whole graph runs on.
Callers pass it through.
"""
from typing import Dict, Iterable, List, Set

# Each OpType string (as it appears in the vkopbin's Node.op_type) maps to
# the shader basename per backend. None means "no such variant"; the runtime
# falls back to whichever side exists. `_fp16` and `_int64` suffixes are
# applied by the helper functions below, not stored here.
_PRIMARY: Dict[str, Dict[str, object]] = {
    # op: (image_basename, buffer_basename, image_has_fp16, buffer_has_fp16)
    "Add": ("add", "add", True, True),
    "Atan": ("atan", "atan", False, True),
    "AveragePool": ("averagepool", "averagepool", False, False),
    "BatchNorm": ("batchnorm", "batchnorm", False, False),
    "BatchNormalization": ("batchnorm", "batchnorm", False, False),
    "Clip": (None, "clip", False, True),
    "Concat": ("concat", "concat", False, True),
    "Conv": ("conv2d", "conv2d", True, True),
    "Conv2d": ("conv2d", "conv2d", True, True),
    "Cos": ("cos", "cos", False, True),
    "CumSum": (None, "cumsum", False, True),
    "Cumsum": (None, "cumsum", False, True),
    "ConvTranspose": (None, "convtranspose", False, True),
    "Conv1d": (None, "conv1d", False, True),
    "Conv1D": (None, "conv1d", False, True),
    "Div": ("div", "div", False, True),
    "EmbeddingForward": (None, "embedding_forward", False, False),
    "Erf": ("erf", "erf", False, True),
    "Equal": (None, "equal", False, False),
    "Expand": (None, "expand", False, True),
    "Floor": ("floor", "floor", False, True),
    "FusedElemwise": (None, "fused_elemwise", False, True),
    "Gather": (None, "gather", False, True),
    "Gemm": (None, "gemm", False, False),
    "GlobalAveragePool": ("globalaveragepool", "globalaveragepool", False, True),
    "GridSample": ("gridsample", "gridsample", False, False),
    "InstanceNorm": (None, "instance_norm", False, True),
    "InstanceNormalization": (None, "instance_norm", False, True),
    "LayerNorm": ("layernorm", "layernorm", False, True),
    "LayerNormalization": ("layernorm", "layernorm", False, True),
    "LinearAttention": (None, "linear_attention", False, True),
    # MTP head token pick + embedding row (ops/ArgmaxEmbed.hpp), fp16 only.
    "ArgmaxEmbed": (None, "argmax_embed", False, False),
    # Strided KV cache window -> contiguous (ops/KVCompact.hpp), fp16 only.
    "KVCompact": (None, "kv_compact", False, False),
    "GatedDeltaNet": (None, "linear_attention", False, True),
    "MatMul": ("matmul", "matmul", False, True),
    # MoE experts selected by the router's ids (ops/MoeFFN.hpp): fp32 and
    # native-fp16 builds, chosen by the data dtype like LinearAttention.
    "MoeGateUp": (None, "moe_gate_up", False, True),
    "MoeDown": (None, "moe_down", False, True),
    "Max": (None, "max", False, True),
    "MaxPool": ("maxpool2d", "maxpool2d", True, True),
    "MaxPool2d": ("maxpool2d", "maxpool2d", True, True),
    "Maxpool2d": ("maxpool2d", "maxpool2d", True, True),
    "Min": (None, "min", False, True),
    "Mod": (None, "mod", False, True),
    "Mul": ("mul", "mul", False, True),
    "Neg": ("neg", "neg", False, True),
    "Nms": ("nms", "nms", False, True),
    "NonZero": (None, "nonzero", False, False),
    "Pad": (None, "pad", False, True),
    "Pow": ("pow", "pow", False, True),
    "PRelu": ("prelu", "prelu", False, True),
    # One format-polymorphic module covers both directions and every byte
    # format; its float side's width comes from the push constant's
    # in_fp32/out_fp32, which ops/QuantizeLinear.hpp derives from the actual
    # tensor dtype. So there is no -DFP16 build to point at (keep the dual
    # flag False -- asking for "..._fp16" would resolve to the fp32 key), but
    # the op IS dtype-driven and may sit inside an FP16 domain. Without that
    # second half an external QDQ graph could never enter the domain at all,
    # which in turn made every --w8a8 DP4A gate (fp16 output) unreachable.
    # tests/QuantizeLinearTest.cpp pins the fp16 float side (RoundTripFp16Fp8Fp16,
    # Int8AsymmetricRoundTrip); core/runtime.cpp's op_shader_fp16 lists the op.
    "QuantizeLinear": (None, "quantize_linear", False, False),
    "DequantizeLinear": (None, "quantize_linear", False, False),
    "Range": (None, "range", False, False),
    "Reduce": ("reduce", "reduce", False, True),
    "ReduceMean": ("reduce", "reduce", False, True),
    "Relu": ("relu", "relu", False, True),
    "Reshape": ("reshape", "reshape", False, True),
    "Resize": ("resize", "resize", False, True),
    "RMSNorm": (None, "rmsnorm", False, True),
    "RotaryEmbedding": (None, "rotary", False, True),
    "ScatterElements": (None, "scatter_elements", False, True),
    "ScatterRowsAdd": (None, "scatter_rows_add", False, True),
    "ScatterND": (None, "scatternd", False, False),
    "Sigmoid": ("sigmoid", "sigmoid", False, True),
    "Sin": ("sin", "sin", False, True),
    "SinCos": (None, "sincos", False, True),
    "Slice": ("slice", "slice", False, True),
    "Softmax": ("softmax", "softmax", True, True),
    "Softplus": ("softplus", "softplus", False, True),
    "Split": ("split", "split", False, True),
    "Sqrt": ("sqrt", "sqrt", False, True),
    "Sub": ("sub", "sub", False, True),
    "Tanh": ("tanh", "tanh", False, True),
    "TopK": (None, "topk", False, False),
    "Topk": (None, "topk", False, False),
    "Transpose": ("transpose", "transpose", False, True),
    "Attention": (None, "attention", False, True),
    "Cast": (None, "cast", False, False),
    "Where": (None, "where", False, False),
    # Host-only ops (Shape / Squeeze / Unsqueeze / Identity) have no shader
    # and are absent from this table.
}

# Ops whose set_runtime_device() builds a SECONDARY VulkanPipeline that
# override_spv() does not reach — those extras go through Operator::
# resolve_spv() with a hard-coded key. Every key listed here is emitted
# unconditionally when the op appears in the graph, because whether the
# runtime picks one (e.g. coop16 vs coop) is a device-feature query the
# converter cannot make.
_SECONDARY: Dict[tuple, List[str]] = {
    # Keyed by (op, backend). Buffer and image paths never share a shader,
    # so listing them under the wrong backend just ships dead bytes.
    # MoE prefill on Apple: the coop8 GEMM's grouped build (MoeFFN.hpp).
    # The _sg builds fold the decode GEMV's 32-lane team with subgroupAdd; the
    # runtime swaps the primary key for <key>_sg when the device advertises
    # subgroup arithmetic, so they ship with the op.
    ("MoeGateUp", "buffer"): ["buffer_matmul_coop8_moe",
                              "buffer_matmul_coop8_moe32",
                              "buffer_matmul_coop8_moe16",
                              "buffer_matmul_coop8_moe8",
                              "buffer_moe_gate_up_sg",
                              "buffer_moe_gate_up_fp16_sg"],
    ("MoeDown", "buffer"): ["buffer_matmul_coop8_moe",
                            "buffer_matmul_coop8_moe32",
                            "buffer_matmul_coop8_moe16",
                            "buffer_matmul_coop8_moe8",
                            "buffer_moe_down_sg",
                            "buffer_moe_down_fp16_sg"],
    ("MatMul", "buffer"): [
        "buffer_matmul_bf16_w4_coop",
        # MatMul hadamard=256 (tag_hadamard_matmul): the fast transform that
        # replaces a GEMM against the normalized regular Hadamard of order 256.
        "buffer_hadamard256",
        "buffer_matmul_coop",
        # Apple 8x8x8 coopmat GEMM; only the MoltenVK driver builds it.
        "buffer_matmul_coop8",
        # Its bf16-activation build (-DACT_BF16, scaled bf16 staging).
        "buffer_matmul_coop8_bf16",
        # Pack pass of the SwiGLU gate/up fold (swiglu=1) on routes without
        # the swiglu epilogue.
        "buffer_matmul_swiglu_pack",
        # K-major affine low-bit weights (kq2/kq3/kq4,
        # shaders/buffer/matmul_lowbit.comp): one module per code width, a
        # single-row (decode) and a 4-row build each. MatMulBuffer picks by
        # the weight's element kind and the row count.
        "buffer_matmul_lowbit_kq2", "buffer_matmul_lowbit_kq2_r4",
        "buffer_matmul_lowbit_kq3", "buffer_matmul_lowbit_kq3_r4",
        "buffer_matmul_lowbit_kq4", "buffer_matmul_lowbit_kq4_r4",
        # Their cooperative-matrix prefill GEMM (matmul_lowbit_coop.comp):
        # Apple 8x8 / KHR 16x16 builds, fp16 and bf16 activations; the host
        # picks by device (MatMulBuffer::try_lowbit_coop).
        "buffer_matmul_lowbit_coop8_kq2", "buffer_matmul_lowbit_coop8_kq2_bf16",
        "buffer_matmul_lowbit_coop16_kq2", "buffer_matmul_lowbit_coop16_kq2_bf16",
        "buffer_matmul_lowbit_coop8_kq3", "buffer_matmul_lowbit_coop8_kq3_bf16",
        "buffer_matmul_lowbit_coop16_kq3", "buffer_matmul_lowbit_coop16_kq3_bf16",
        "buffer_matmul_lowbit_coop8_kq4", "buffer_matmul_lowbit_coop8_kq4_bf16",
        "buffer_matmul_lowbit_coop16_kq4", "buffer_matmul_lowbit_coop16_kq4_bf16",
        # ... their split-K builds (_ks: 64 x 64, _m32: 32 x 64 tile for
        # <= 32 rows; the unsuffixed keys keep the original push constants).
        "buffer_matmul_lowbit_coop8_kq2_ks", "buffer_matmul_lowbit_coop8_kq2_bf16_ks",
        "buffer_matmul_lowbit_coop16_kq2_ks", "buffer_matmul_lowbit_coop16_kq2_bf16_ks",
        "buffer_matmul_lowbit_coop8_kq3_ks", "buffer_matmul_lowbit_coop8_kq3_bf16_ks",
        "buffer_matmul_lowbit_coop16_kq3_ks", "buffer_matmul_lowbit_coop16_kq3_bf16_ks",
        "buffer_matmul_lowbit_coop8_kq4_ks", "buffer_matmul_lowbit_coop8_kq4_bf16_ks",
        "buffer_matmul_lowbit_coop16_kq4_ks", "buffer_matmul_lowbit_coop16_kq4_bf16_ks",
        "buffer_matmul_lowbit_coop8_kq2_m32", "buffer_matmul_lowbit_coop8_kq2_bf16_m32",
        "buffer_matmul_lowbit_coop16_kq2_m32", "buffer_matmul_lowbit_coop16_kq2_bf16_m32",
        "buffer_matmul_lowbit_coop8_kq3_m32", "buffer_matmul_lowbit_coop8_kq3_bf16_m32",
        "buffer_matmul_lowbit_coop16_kq3_m32", "buffer_matmul_lowbit_coop16_kq3_bf16_m32",
        "buffer_matmul_lowbit_coop8_kq4_m32", "buffer_matmul_lowbit_coop8_kq4_bf16_m32",
        "buffer_matmul_lowbit_coop16_kq4_m32", "buffer_matmul_lowbit_coop16_kq4_bf16_m32",
        # Their portable SIMT tiled GEMM (matmul_lowbit_tile.comp): a 64x64
        # tile and a 32x64 two-K-slice tile per code width
        # (MatMulBuffer::try_lowbit_tiled, any device).
        "buffer_matmul_lowbit_tile_kq2", "buffer_matmul_lowbit_tile_kq2_m32s",
        "buffer_matmul_lowbit_tile_kq3", "buffer_matmul_lowbit_tile_kq3_m32s",
        "buffer_matmul_lowbit_tile_kq4", "buffer_matmul_lowbit_tile_kq4_m32s",
        # ... and their split-K builds (_ks).
        "buffer_matmul_lowbit_tile_kq2_ks", "buffer_matmul_lowbit_tile_kq2_m32s_ks",
        "buffer_matmul_lowbit_tile_kq3_ks", "buffer_matmul_lowbit_tile_kq3_m32s_ks",
        "buffer_matmul_lowbit_tile_kq4_ks", "buffer_matmul_lowbit_tile_kq4_m32s_ks",
        "buffer_matmul_coop16",
        # Larger 16x16x16 workgroups of the same coop16 source (-DACC_M/-DACC_N):
        # 64x64 and 64x128 output footprints. Which one a MatMul dispatches is a
        # host-side shape decision, so like the coop split itself every MatMul
        # must carry both.
        "buffer_matmul_coop16_2x1",
        "buffer_matmul_coop16_2x2",
        # 256x128 footprint (8 accumulator rows x 2 columns per subgroup), the
        # PPU optimum: 16 MMAs per K tile amortize the staging.
        "buffer_matmul_coop16_8x2",
        "buffer_matmul_coop16_4x2",
        # SELF_PACK builds of the same two: the epilogue writes packed half2
        # straight to the output, dropping the flat-scratch deposit and the
        # separate pack dispatch. The host picks between them per node (N must
        # be even), so both must travel with every MatMul.
        "buffer_matmul_coop16_8x2_selfpack",
        "buffer_matmul_coop16_4x2_selfpack",
    "buffer_matmul_coop16_4x4i",
        # BDA table builds of the two ACC geometries.
        "buffer_matmul_coop16_2x1_bda",
        "buffer_matmul_coop16_2x2_bda",
        # The other fp16 tiles the same source can declare (-DCM/-DCN/-DCK).
        # The runtime probes the device's cooperative-matrix table and only a
        # listed shape is ever dispatched, but which shapes are listed is
        # decided at load time, so every MatMul carries the ones it may need:
        # 16x8x16 is the Ada half-width tile (Ada does not list 8x8x16, and
        # the ARL 8x8x16 tile stays on buffer_matmul_coop which is faster
        # there). 16x8x8 is NOT listed — it has the same BM=32/BN=32 footprint
        # and CK=16 (16x8x16) always wins the alt-geo lookup on both hardware
        # and perf; we removed it from the archive entirely.
        "buffer_matmul_coop16_16x8x16",
        # Legacy GL_NV_cooperative_matrix builds (-DCOOP_NV) of the same two
        # fp16 tiles. A pre-KHR driver (NVIDIA L20 / 535.x) exposes only the
        # NV extension and SEGFAULTs creating KHR coopmat pipelines; the host
        # picks this key family when DeviceTraits::coopmat_nv is set, and
        # probes the _bda twin when BDA is ready. Conditional group in the
        # master (NV_COOP_KEYS).
        "buffer_matmul_coop16_nv",
        "buffer_matmul_coop16_nv_bda",
        "buffer_matmul_coop16_16x8x16_nv",
        "buffer_matmul_coop16_16x8x16_nv_bda",
        "buffer_matmul_coop_i8",
        # 16x16x32 SINT8 tile (Ada). 4x the per-MMA output area of the 8x8x32
        # default build, and the only int8 shape Ada lists.
        "buffer_matmul_coop_i8_16x16x32",
        # 16x8x32 SINT8: the half-width tile of the same source (-DCN=8).
        # ops/Matmul.hpp's kI8Modules probes it and CMake builds it, but it was
        # only ever listed here in its _bda spelling — a non-BDA device (Ada,
        # ARL) never asks for that one, so the probe logged "needs the shader
        # variant" for every MatMul and fell through to the next listed tile.
        # Output stayed correct (16x16x32 or 8x8x32 caught it), which is why
        # this survived; the cost was a failed lookup per op and losing the
        # tile the device does list.
        "buffer_matmul_coop_i8_16x8x32",
        # The fp8 x fp8 cooperative-matrix kernel (shaders/buffer/
        # matmul_coop_fp8.comp, route kCoopmatFp8). ops/Matmul.hpp's
        # kFp8Modules probes these two, and CMake builds them only when the
        # configure-time glslc accepts GL_EXT_float_e4m3 AT
        # --target-env=vulkan1.3 (VKOP_GLSLC_HAS_FLOAT8_COOPMAT -- a narrower
        # probe than VKOP_GLSLC_HAS_FLOAT8, which rejects GL_EXT_float_e4m3
        # under the spv1.3 target the generic loop uses). So they are
        # CONDITIONAL in the master as their own group -- see FP8_COOP_KEYS.
        # Without the key the fp8a8 route logs a failed lookup and the node
        # throws, which is the correct failure for an archive that never built
        # the kernel, but the archive must carry it when it did.
        "buffer_matmul_coop_fp8",
        "buffer_matmul_coop_fp8_e5m2",
        "buffer_matmul_pack",
        # The int8/fp8 weight-only WIDE GEMV: a second fp16 build of
        # buffer/matmul.comp (-DW8_WIDE), not its own .comp, so nothing derives
        # this key from a file name. MatMulBuffer::w8_wide_pipeline builds it
        # lazily only for a byte weight with N >= 896 and one A row, which the
        # converter cannot know, so it ships with every MatMul.
        "buffer_matmul_w8_wide_fp16",
        # The 512-lane split-K GEMV builds of the same file (-DKSPLIT512,
        # VKOP_KSPLIT512=1 host switch): ksplit-only general module plus the
        # int8 WIDE module. Probed lazily like the WIDE one; each falls back
        # to the 256-lane kernel where the driver or this archive refuses.
        "buffer_matmul_ksplit512_fp16",
        "buffer_matmul_ksplit512_w8_wide_fp16",
        # The VK_EXT_shader_float8 builds of the same file (-DFP8_HW): the
        # fp8 weight decode becomes one hardware conversion per 32-bit word
        # instead of a field reassembly. Five routes, because OpCapability
        # Float8EXT is module-wide -- a device without the extension rejects
        # the module at pipeline creation, so this cannot be a runtime branch
        # inside the software module. Listed here for the same reason as the
        # WIDE key above: MatMulBuffer builds each lazily behind a device gate
        # (`device_traits().shader_float8`), which the converter cannot query,
        # so every MatMul carries them and a non-supporting device simply
        # never resolves them.
        #
        # These are CONDITIONAL in the master archive: CMake emits them only
        # when the build's glslc understands GL_EXT_float_e4m3 (shaderc
        # < 2024 rejects the source outright), so a master built with an old
        # shaderc has none of them. That is the expected state on a 1.3.275
        # box and is handled as a group -- see FP8_HW_KEYS.
        "buffer_matmul_fp8_hw_fp16",
        "buffer_matmul_w8_wide_fp8_hw_fp16",
        "buffer_matmul_w8_wide_bda_fp8_hw_fp16",
        "buffer_matmul_ksplit512_w8_wide_fp8_hw_fp16",
        "buffer_matmul_ksplit512_w8_wide_bda_fp8_hw_fp16",
        # The packed 4x8 integer-dot-product int8 GEMV (-DDP4A, opt-in
        # VKOP_DP4A). Same module-level constraint as the fp8 group -- a
        # device without VK_KHR_shader_integer_dot_product rejects the module
        # at pipeline creation -- and the same converter-blind gate:
        # MatMulBuffer::dp4a_pipeline probes it lazily behind
        # DeviceTraits::integer_dot_product_packed, which the converter cannot
        # query, so every MatMul carries it and a non-supporting device never
        # resolves it. CONDITIONAL in the master archive for a reason
        # unrelated to the device: GL_EXT_integer_dot_product postdates
        # shaderc 2023.8, so an old glslc has no such key. Handled as a group
        # -- see DP4A_KEYS.
        "buffer_matmul_ksplit_w8a8_dp4a",
        # The three prefill halves of the same -DDP4A source: the 64-row motif
        # tile (-DDP4A_TILED), its 32-k stage (-DDP4A_K32), and the 128-row
        # double-buffered twin (-DDP4A_TILED2). Each is probed lazily by its
        # own MatMulBuffer::dp4a_tiled*_pipeline behind the same device gate as
        # the GEMV, so a converted model must carry all of them or the only
        # --w8a8 route that reaches a real graph is the decode GEMV: prefill
        # would log "VKOP_DP4A is on but <key> is not in this model's archive"
        # and silently keep the fp32 tile. All three are in DP4A_KEYS, so the
        # glslc gate that can omit the GEMV omits them together.
        "buffer_matmul_dp4a_tiled_fp16",
        "buffer_matmul_dp4a_tiled32_fp16",
        "buffer_matmul_dp4a_tiled2_fp16",
        # The -DSUBGROUP build of the base module: only matmul16_softmax's row
        # reduce differs (subgroupMax/subgroupAdd instead of the two 8-round
        # shared trees). The host swaps the primary key for this one when the
        # device advertises subgroup arithmetic, so both must ship.
        "buffer_matmul_sg",
        "buffer_matmul_fp16_sg",
        "buffer_matmul_sg_bda",
        "buffer_matmul_fp16_sg_bda",
        # The SwiGLU down-projection fold (-DDOWN_ACT, a third build of the
        # same file): one module holding both the tiled and the split-K GEMV
        # entry points, and the only MatMul build that reads Wg/Wu (bindings
        # 7/8). MatMulBuffer::down_act_pipeline probes it lazily, so like the
        # WIDE and 512 keys it has to ship with every MatMul -- the operator
        # that needs it is a plain MatMul, not a distinct op_type.
        "buffer_matmul_down_act_fp16",
        # The M>1 build of the same source (no DA_M1_ONLY): keeps the
        # multi-row deposit walk that the M==1 module drops. MatMul routes
        # M==1 to _fp16 and M>1 to this key, so both must ship.
        "buffer_matmul_down_act_multi_fp16",
        # BDA table builds of the same two fold modules.
        "buffer_matmul_down_act_bda_fp16",
        "buffer_matmul_down_act_multi_bda_fp16",
        # Device-address table builds (one table descriptor + data pointers in
        # the table). The host only uses these for the base submit() routes.
        "buffer_matmul_bda",
        "buffer_matmul_bda_fp16",
        # Table builds of the secondary same-source variants: WIDE GEMV,
        # 512-lane split-K, and the tiled split/fold pair.
        "buffer_matmul_w8_wide_bda_fp16",
        "buffer_matmul_ksplit512_bda_fp16",
        "buffer_matmul_ksplit512_w8_wide_bda_fp16",
        "buffer_matmul_tiled_ks_split_bda_fp16",
        "buffer_matmul_tiled_ks_fold_bda_fp16",
        # Pack pass (direct addresses in the push constant).
        "buffer_matmul_pack_bda",
        # Coop pipelines: primary + alternative tile geometries.
        "buffer_matmul_coop_bda",
        "buffer_matmul_coop16_bda",
        # Alternative coop tile geometries. The descriptor (non-BDA) forms are
        # what MatMulBuffer's coop probe actually asks for on a device that
        # runs without VKOP_BDA -- the _bda twins below are a separate set and
        # do not substitute for them. Both spellings must ship: a missing
        # descriptor key makes every MatMul fail at pipeline creation with
        # "needs the shader variant ... and nothing supplied it", which is how
        # this gap was found (the master archive had all six; the model did
        # not, because only the _bda ones were listed here).
        "buffer_matmul_coop_fp16_8x8x16_bm8bn64",
        "buffer_matmul_coop_fp16_8x8x16_bm32bn16",
        "buffer_matmul_coop_fp16_8x8x16_bm64bn8",
        "buffer_matmul_coop_fp16_8x8x16_bm8bn64_bda",
        "buffer_matmul_coop_fp16_8x8x16_bm32bn16_bda",
        "buffer_matmul_coop_fp16_8x8x16_bm64bn8_bda",
        "buffer_matmul_coop16_16x8x16_bda",
        # SINT8/UINT8 coop modules. As above, the descriptor spellings are the
        # ones a non-BDA device probes; the _bda twins are additional.
        "buffer_matmul_coop_u8",
        "buffer_matmul_coop_u8_16x16x32",
        "buffer_matmul_coop_u8_16x8x32",
        "buffer_matmul_coop_i8_bda",
        "buffer_matmul_coop_i8_16x16x32_bda",
        "buffer_matmul_coop_i8_16x8x32_bda",
        # The legacy NV integer cooperative-matrix builds of the same tiles.
        "buffer_matmul_coop_i8_nv",
        "buffer_matmul_coop_i8_nv_bda",
        "buffer_matmul_coop_i8_16x16x32_nv",
        "buffer_matmul_coop_i8_16x16x32_nv_bda",
        "buffer_matmul_coop_i8_16x8x32_nv",
        "buffer_matmul_coop_i8_16x8x32_nv_bda",
        # The BDA twins of the fp8 cooperative-matrix kernel. As above, the
        # descriptor spellings are what a non-BDA device probes; these are the
        # additional device-address builds. Same conditional group.
        "buffer_matmul_coop_fp8_bda",
        "buffer_matmul_coop_fp8_e5m2_bda",
        "buffer_matmul_coop_u8_bda",
        "buffer_matmul_coop_u8_16x16x32_bda",
        "buffer_matmul_coop_u8_16x8x32_bda",
        "buffer_matmul_coop_u8_nv",
        "buffer_matmul_coop_u8_nv_bda",
        "buffer_matmul_coop_u8_16x16x32_nv",
        "buffer_matmul_coop_u8_16x16x32_nv_bda",
        "buffer_matmul_coop_u8_16x8x32_nv",
        "buffer_matmul_coop_u8_16x8x32_nv_bda",
        # The tile-split-K pair for the tiled fp16 kernel (-DTILED_KS_SPLIT
        # deposit pass, -DTILED_KS_FOLD fold pass; one source, two modules,
        # because a pipeline binds a single entry point and the split half is
        # barrier-free). MatMulBuffer::ks_split_pipeline/ks_fold_pipeline probe
        # them lazily and only the host's per-device routing knows whether the
        # K cut is used, so both ship with every MatMul. With either key
        # absent the archive cannot answer and the op falls back to the plain
        # tiled kernel.
        "buffer_matmul_tiled_ks_split_fp16",
        "buffer_matmul_tiled_ks_fold_fp16",
        # The bf16-activation (--act bf16) builds of the 512-lane split-K and
        # the tile-split-K pair (-DFP16 -DBF16): the _bf16 MatMul resolves
        # these by name in place of the _fp16 keys above.
        "buffer_matmul_ksplit512_bf16",
        "buffer_matmul_tiled_ks_split_bf16",
        "buffer_matmul_tiled_ks_fold_bf16",
        # coopmat + split-K hybrid: SPLITK_DEPOSIT main pass (fp32 partial to
        # scratch) and SPLITK_FOLD reduce pass (fp32-sum partials, pack half2
        # to binding 0). ARL's 8x8x16 source (matmul_coop.comp) and Ada's
        # 16x16x16 source (matmul_coop16.comp) each ship both builds; runtime
        # picks coop vs coop16 the same way it always did, then resolves the
        # matching *splitk_{deposit,fold} key.
        "buffer_matmul_coop_splitk_deposit",
        "buffer_matmul_coop_splitk_fold",
        # coopmat + split-K in-workgroup: SPLITK_INWG runs cs serial K-slice
        # passes inside one workgroup, cross-pass fp32 accumulate in shared
        # memory, single dispatch, no global scratch. coop_split (uPC.ksplit)
        # clamped to 1..8 on the host. Guard: ACC_M==ACC_N==1 + N even + K/cs
        # >= 2*K_BLOCK. Only the coop build exists -- the coop16 INWG variant
        # was never shipped (CMakeLists builds coop only) and KernelSelect's
        # kCoopmatInwg route treats it as unavailable, so no coop16 key ships.
        "buffer_matmul_coop_inwg",
        # coopmat + split-K grid-parallel "last block reduce": grid.z = batch
        # * SK, single dispatch, fp32 partials in binding 4, per-tile arrival
        # counter in binding 5 (host vkCmdFillBuffer 0 before dispatch). Host
        # guard: SK ∈ [2, 8], K/SK >= 2*K_BLOCK, N even, ACC_M==ACC_N==1.
        # Only fp32 builds exist (the half2 builds were byte-identical and
        # dropped from CMake; MatMul.hpp still probes the half2 keys but they
        # are optional). Per-cs modules bake SK_CS in at compile time; the
        # runtime picks by cs and falls back to the default (cs=1) module, so
        # all four must ship.
        "buffer_matmul_coop16_sklast_fp32",
        "buffer_matmul_coop16_sklast_fp32_cs2",
        "buffer_matmul_coop16_sklast_fp32_cs4",
        "buffer_matmul_coop16_sklast_fp32_cs8",
        # BDA table builds of the four cs variants (Ada-only route).
        "buffer_matmul_coop16_sklast_fp32_bda",
        "buffer_matmul_coop16_sklast_fp32_cs2_bda",
        "buffer_matmul_coop16_sklast_fp32_cs4_bda",
        "buffer_matmul_coop16_sklast_fp32_cs8_bda",
    ],
    ("MatMul", "image"): [
        "image_matmul_nv",
        "image_matmul_coop",
    ],
    # Conv2d's fp16 pack pass reuses buffer_matmul_pack (same shader), but
    # ship it explicitly so removing that shader from MatMul would trip a
    # loud test failure here rather than a silent miss at load time.
    #
    # The two fp8 keys are the -DFP8_HW builds of buffer/conv2d.comp, selected
    # by Conv2dBuffer::ensure_fp8_hw_pipeline behind the same device gate as
    # MatMul's (device_traits().shader_float8), which the converter cannot
    # query. They are CONDITIONAL in the master -- see FP8_HW_KEYS.
    ("Conv2d", "buffer"): [
        "buffer_matmul_pack",
        "buffer_matmul_pack_bda",
        "buffer_conv2d_bda",
        "buffer_conv2d_bda_fp16",
        "buffer_conv2d_fp8_hw",
        "buffer_conv2d_fp8_hw_fp16",
        # Apple coopmat 3x3 implicit GEMM; only MoltenVK builds it.
        "buffer_conv_coop8",
        "buffer_conv_coop8_p128",
        "buffer_conv_coop8_p64",
    ],
    ("Conv", "buffer"): [
        "buffer_matmul_pack",
        "buffer_matmul_pack_bda",
        "buffer_conv2d_bda",
        "buffer_conv2d_bda_fp16",
        "buffer_conv2d_fp8_hw",
        "buffer_conv2d_fp8_hw_fp16",
        # Apple coopmat 3x3 implicit GEMM; only MoltenVK builds it.
        "buffer_conv_coop8",
        "buffer_conv_coop8_p128",
        "buffer_conv_coop8_p64",
    ],
    # int64 shape-meta chains built by Expand/Concat/Gather/Equal/Where on
    # an int64 input; their set_runtime_device() creates a second pipeline
    # keyed by *_int64. Only present on the buffer backend -- the image
    # backend has no int64 path.
    # NOTE: the int64 key and the BDA builds share this row -- a second
    # ("Expand", "buffer") dict-literal key would silently overwrite it.
    ("Expand", "buffer"): [
        "buffer_expand_int64",
        "buffer_expand_int64_bda",
        "buffer_expand_bda",
        "buffer_expand_bda_fp16",
    ],
    ("Concat", "buffer"): [
        "buffer_concat_int64",
        "buffer_concat_int64_bda",
        "buffer_concat_bda",
        "buffer_concat_bda_fp16",
    ],
    ("Gather", "buffer"): [
        "buffer_gather_int64",
        "buffer_gather_int64_bda",
        "buffer_gather_bda",
        "buffer_gather_bda_fp16",
        # bf16 embedding table (-DBF16_TABLE), fp32 / fp16 output. Gather picks
        # these from the table's elem_kind at load, which the op-type plan
        # cannot see, so they ride along with every buffer Gather.
        "buffer_gather_bf16",
        "buffer_gather_bf16_fp16",
        # bf16 OUTPUT (--act bf16; -DBF16_OUT), from a bf16 / fp16 / fp32
        # table. Same reason: the choice is the tensors' elem_kind at load.
        "buffer_gather_bf16_out_bf16",
        "buffer_gather_fp16_out_bf16",
        "buffer_gather_fp32_out_bf16",
    ],
    ("Equal", "buffer"): [
        "buffer_equal_int64",
        "buffer_equal_int64_bda",
        "buffer_dispatch_from_shape",
        "buffer_dispatch_from_shape_bda",
        "buffer_equal_bda",
    ],
    ("Where", "buffer"): [
        "buffer_where_int64",
        "buffer_where_int64_bda",
        "buffer_where_bda",
    ],
    # The GPU-shape indirect dispatch pre-pass (VKOP_GPU_SHAPE):
    # dispatch_from_shape.comp turns the out shape SSBO into a
    # VkDispatchIndirectCommand so BufferBinaryFactory's broadcast==2 path can
    # dispatch via vkCmdDispatchIndirect. Built lazily inside
    # execute_gpu_shape's ensure_indirect_prepass(); whether the env flag is
    # on is unknowable at conversion time, so it ships with every op whose
    # class routes through execute_gpu_shape.
    # NOTE: Equal's entry is merged with its int64 entry above — a second
    # ("Equal", "buffer") dict-literal key would silently overwrite it.
    # Range's int64 kernel. A SEPARATE KEY from buffer_range on purpose: that
    # module is the old host-era stub (four bound param buffers, 4-byte PC),
    # and a model carries the archive it was converted against. Host code that
    # dispatches one layout at the other's module produces all-zero output with
    # no error. A distinct key means an old .vkopbin simply has no
    # buffer_range_int64 and Range keeps its host generator, correct for both.
    # Resolved by name (Range::build_int64_pipeline), not through _PRIMARY.
    ("Range", "buffer"): [
        "buffer_range_int64",
        "buffer_range_int64_bda",
    ],
    ("Add", "buffer"): [
        "buffer_add_int64",
        "buffer_add_int64_bda",
        "buffer_dispatch_from_shape",
        "buffer_dispatch_from_shape_bda",
        "buffer_add_bda",
        "buffer_add_bda_fp16",
    ],
    ("Sub", "buffer"): [
        "buffer_sub_int64",
        "buffer_sub_int64_bda",
        "buffer_dispatch_from_shape",
        "buffer_dispatch_from_shape_bda",
        "buffer_sub_bda",
        "buffer_sub_bda_fp16",
    ],
    ("Mul", "buffer"): [
        "buffer_mul_int64",
        "buffer_mul_int64_bda",
        "buffer_dispatch_from_shape",
        "buffer_dispatch_from_shape_bda",
        "buffer_mul_bda",
        "buffer_mul_bda_fp16",
    ],
    ("Div", "buffer"): [
        "buffer_div_int64",
        "buffer_div_int64_bda",
        "buffer_dispatch_from_shape",
        "buffer_dispatch_from_shape_bda",
        "buffer_div_bda",
        "buffer_div_bda_fp16",
    ],
    ("Pow", "buffer"): [
        "buffer_dispatch_from_shape",
        "buffer_dispatch_from_shape_bda",
        "buffer_pow_bda",
        "buffer_pow_bda_fp16",
    ],
    ("Min", "buffer"): [
        "buffer_dispatch_from_shape",
        "buffer_dispatch_from_shape_bda",
        "buffer_min_bda",
        "buffer_min_bda_fp16",
    ],
    ("Max", "buffer"): [
        "buffer_dispatch_from_shape",
        "buffer_dispatch_from_shape_bda",
        "buffer_max_bda",
        "buffer_max_bda_fp16",
    ],
    ("Mod", "buffer"): [
        "buffer_dispatch_from_shape",
        "buffer_dispatch_from_shape_bda",
        "buffer_mod_bda",
        "buffer_mod_bda_fp16",
    ],
    # The subgroup-arithmetic builds of the hot workgroup reductions
    # (-DSUBGROUP: attention's per-tile max/sum, the norm passes, softmax).
    # Which module runs is a device-feature query at load time
    # (VK_SUBGROUP_FEATURE_ARITHMETIC_BIT), which the converter cannot make; the
    # runtime swaps the primary key for <key>_sg and falls back to the base
    # module when this archive lacks it. Both must therefore ship whenever the
    # op does.
    ("Attention", "buffer"): [
        "buffer_attention_sg",
        "buffer_attention_fp16_sg",
        "buffer_attention_bda",
        "buffer_attention_bda_fp16",
        "buffer_attention_sg_bda",
        "buffer_attention_fp16_sg_bda",
        # The tiled many-row kernel (shaders/buffer/attention_flash.comp).
        # AttentionBuffer::flash_route picks it from the live query length,
        # which the converter cannot know, so it ships with every Attention;
        # an archive without it keeps the row kernel.
        "buffer_attention_flash_fp16",
        # The default 32-row tile (2 rows per lane) for head_dim <= 128: it is
        # what AttentionBuffer selects, so a converted model must ship it too.
        "buffer_attention_flash_fp16_br32",
        # Short chunks (S <= 16) use the 16-row tile (1 row per lane), so the
        # 32-row block does not compute dead rows.
        "buffer_attention_flash_fp16_br16",
        "buffer_attention_flash_fp16_br16_split",
        # KV-split tiled route: one KV slice per workgroup plus the existing
        # split-KV combine pass.
        "buffer_attention_flash_fp16_split",
        # Its wide head-dim envelope (-DATTN_HD_MAX=256): the output tile and
        # V stage are compile-time sized, so head_dim 256 (Qwen3.5-27B) needs
        # this build. The host picks it by D; a model converted before it
        # shipped keeps the row kernel for that shape.
        "buffer_attention_flash_fp16_hd256",
        "buffer_attention_flash_bf16_hd256",
        # Its 8x8x8 coopmat build; only the MoltenVK driver builds it.
        "buffer_attention_flash_coop8",
        # Split-KV decode (attention.comp -DKV_SPLIT): routed by
        # AttentionBuffer::split_route for few-row cache-form rounds.
        "buffer_attention_split_fp16",
        "buffer_attention_split_fp16_sg",
        # The bf16-activation (--act bf16) builds of the tiled and split-KV
        # kernels; the _bf16 Attention resolves these in place of the _fp16
        # keys, and the coop8 flash build's -DACT_BF16 form on MoltenVK.
        "buffer_attention_flash_bf16",
        "buffer_attention_flash_coop8_bf16",
        # Its bf16 -> fp16 K/V pre-pass (AttentionBuffer::prepare_kv16).
        "buffer_attention_kv_f16",
        "buffer_attention_split_bf16",
        "buffer_attention_split_bf16_sg",
        # Native BF16 16x16x16 cooperative-matrix flash build (NVIDIA). Gated
        # at RUN time on VK_KHR_cooperative_matrix + VK_KHR_shader_bfloat16 and
        # its coopmat 16x16x16 tile, so the key ships optionally with the op
        # (it is compiled only when the build's glslc can emit it; see
        # BF16_COOP_KEYS and CMakeLists).
        "buffer_attention_flash_bf16_coop",
        # Wider query-row tiles of the same kernel (-DATTN_BR=128): half the
        # K/V DRAM traffic per query row, selected by bf16_br / VKOP_ATTN_BF16_BR.
        "buffer_attention_flash_bf16_coop_br128",
        # In-fragment softmax builds (-DATTN_FRAG_SOFTMAX), which need
        # VK_EXT_cooperative_matrix_maintenance1 on top of the bf16 coopmat
        # capabilities (see BF16_FRAG_KEYS). BR=256 has only this build: its
        # shared-softmax pool would exceed the 48 KiB workgroup limit.
        "buffer_attention_flash_bf16_coop_frag",
        "buffer_attention_flash_bf16_coop_frag_br128",
        "buffer_attention_flash_bf16_coop_frag_br256",
        # BC=64 KV tile of the fragment build (-DATTN_BC=64); opt-in via
        # bf16_bc / VKOP_ATTN_BF16_BC.
        "buffer_attention_flash_bf16_coop_frag_bc64",
        "buffer_attention_flash_bf16_coop_frag_br128_bc64",
    ],
    ("FusedElemwise", "buffer"): [
        "buffer_fused_elemwise_bda",
        "buffer_fused_elemwise_bda_fp16",
        "buffer_fused_elemwise_bda_bf16",
    ],
    ("Gemm", "buffer"): ["buffer_gemm_bda"],
    ("MaxPool", "buffer"): [
        "buffer_maxpool2d_bda",
        "buffer_maxpool2d_bda_fp16",
    ],
    ("MaxPool2d", "buffer"): [
        "buffer_maxpool2d_bda",
        "buffer_maxpool2d_bda_fp16",
    ],
    ("Maxpool2d", "buffer"): [
        "buffer_maxpool2d_bda",
        "buffer_maxpool2d_bda_fp16",
    ],
    ("Reshape", "buffer"): ["buffer_reshape_bda", "buffer_reshape_bda_fp16"],
    ("ScatterElements", "buffer"): [
        "buffer_scatter_elements_bda",
        "buffer_scatter_elements_bda_fp16",
    ],
    ("ScatterRowsAdd", "buffer"): [
        "buffer_scatter_rows_add_bda",
        "buffer_scatter_rows_add_bda_fp16",
    ],
    ("SinCos", "buffer"): [
        "buffer_sincos_bda",
        "buffer_sincos_bda_fp16",
        "buffer_sincos_bda_bf16",
    ],
    ("ScatterND", "buffer"): ["buffer_scatternd_bda"],
    ("Slice", "buffer"): [
        "buffer_slice_bda",
        "buffer_slice_bda_fp16",
        "buffer_slice_bda_bf16",
    ],
    ("Split", "buffer"): [
        "buffer_split_bda",
        "buffer_split_bda_fp16",
        # one-dispatch multi-output split; optional at run time
        "buffer_split_multi",
    ],
    # Both spellings: the descriptor form is what a non-BDA device resolves,
    # and the runtime's post-process TopK registers through the same key
    # lookup. Listing only _bda left a model converted with this table with no
    # buffer_topk at all, which fails at LoadModel rather than at dispatch.
    ("TopK", "buffer"): ["buffer_topk", "buffer_topk_bda"],
    ("Topk", "buffer"): ["buffer_topk", "buffer_topk_bda"],
    ("LayerNorm", "buffer"): [
        "buffer_layernorm_sg",
        "buffer_layernorm_fp16_sg",
        "buffer_layernorm_bda",
        "buffer_layernorm_bda_fp16",
        "buffer_layernorm_sg_bda",
        "buffer_layernorm_fp16_sg_bda",
    ],
    ("LayerNormalization", "buffer"): [
        "buffer_layernorm_sg",
        "buffer_layernorm_fp16_sg",
        "buffer_layernorm_bda",
        "buffer_layernorm_bda_fp16",
        "buffer_layernorm_sg_bda",
        "buffer_layernorm_fp16_sg_bda",
    ],
    ("RMSNorm", "buffer"): [
        "buffer_rmsnorm_sg",
        "buffer_rmsnorm_fp16_sg",
        "buffer_rmsnorm_bda",
        "buffer_rmsnorm_bda_fp16",
        "buffer_rmsnorm_sg_bda",
        "buffer_rmsnorm_fp16_sg_bda",
    ],
    ("Reduce", "buffer"): ["buffer_reduce_bda", "buffer_reduce_bda_fp16"],
    ("ReduceMean", "buffer"): [
        "buffer_reduce_bda",
        "buffer_reduce_bda_fp16",
    ],
    ("Transpose", "buffer"): [
        "buffer_transpose_int64",
        "buffer_transpose_int64_bda",
        "buffer_transpose_bda",
        "buffer_transpose_bda_fp16",
    ],
    ("GlobalAveragePool", "buffer"): [
        "buffer_globalaveragepool_bda",
        "buffer_globalaveragepool_bda_fp16",
    ],
    ("RotaryEmbedding", "buffer"): [
        "buffer_rotary_bda",
        "buffer_rotary_bda_fp16",
    ],
    ("EmbeddingForward", "buffer"): ["buffer_embedding_forward_bda"],
    ("PRelu", "buffer"): ["buffer_prelu_bda", "buffer_prelu_bda_fp16"],
    ("Resize", "buffer"): ["buffer_resize_bda", "buffer_resize_bda_fp16"],
    ("Softmax", "buffer"): [
        "buffer_softmax_sg",
        "buffer_softmax_fp16_sg",
        "buffer_softmax_bda",
        "buffer_softmax_bda_fp16",
        "buffer_softmax_sg_bda",
        "buffer_softmax_fp16_sg_bda",
    ],
    # The image backend's LayerNorm has no fp16 build, so there is a single
    # subgroup module to carry (its three shapes -- W / HW / CHW -- all fold
    # through the vec4 reduce).
    ("LayerNorm", "image"): ["image_layernorm_sg"],
    ("LayerNormalization", "image"): ["image_layernorm_sg"],
    # Buffer-device-address variants. The runtime builds this pipeline only
    # when the device advertises BDA and the key is present, and always keeps
    # the descriptor pipeline as the per-dispatch fallback; shipping both
    # therefore cannot break a non-BDA target. The unary ops below all share
    # shaders/common/unary_elementwise_body.comp; add each new one here so a converted
    # model actually embeds it instead of silently falling back.
    ("Neg", "buffer"): ["buffer_neg_bda", "buffer_neg_bda_fp16"],
    ("Sigmoid", "buffer"): ["buffer_sigmoid_bda", "buffer_sigmoid_bda_fp16"],
    ("Tanh", "buffer"): ["buffer_tanh_bda", "buffer_tanh_bda_fp16"],
    ("Erf", "buffer"): ["buffer_erf_bda", "buffer_erf_bda_fp16"],
    ("Sqrt", "buffer"): ["buffer_sqrt_bda", "buffer_sqrt_bda_fp16"],
    ("Atan", "buffer"): ["buffer_atan_bda", "buffer_atan_bda_fp16"],
    ("Cos", "buffer"): ["buffer_cos_bda", "buffer_cos_bda_fp16"],
    ("Sin", "buffer"): ["buffer_sin_bda", "buffer_sin_bda_fp16"],
    ("Softplus", "buffer"): [
        "buffer_softplus_bda",
        "buffer_softplus_bda_fp16",
    ],
    ("Relu", "buffer"): ["buffer_relu_bda", "buffer_relu_bda_fp16"],
    ("Floor", "buffer"): ["buffer_floor_bda", "buffer_floor_bda_fp16"],
    # Cast's single module handles both directions, so only the fp32 key.
    ("Cast", "buffer"): [
        "buffer_cast_int64",
        "buffer_cast_int64_bda",
        "buffer_cast_bda",
    ],
    # QuantizeLinear/DequantizeLinear share one format-polymorphic module.
    ("QuantizeLinear", "buffer"): ["buffer_quantize_linear_bda"],
    ("DequantizeLinear", "buffer"): ["buffer_quantize_linear_bda"],
}

# Keys the master archive may legitimately lack, as a group.
#
# CMake builds the -DFP8_HW modules only when the configure-time glslc accepts
# GL_EXT_float_e4m3 (VKOP_GLSLC_HAS_FLOAT8); shaderc before 2024 rejects the
# source, so a master built on the system 1.3.275 SDK has none of them. Every
# other _SECONDARY key is unconditional, which is why
# test_secondary_keys_exist_in_master_archive treats a miss as a build error.
#
# All of them are emitted or none are: they are every route of one build gate,
# so a master that has some of them is a genuine inconsistency (a partial
# rebuild, or a hand-edited archive) and the test still fails on it.
FP8_HW_KEYS: tuple = (
    "buffer_matmul_fp8_hw_fp16",
    "buffer_matmul_w8_wide_fp8_hw_fp16",
    "buffer_matmul_w8_wide_bda_fp8_hw_fp16",
    "buffer_matmul_ksplit512_w8_wide_fp8_hw_fp16",
    "buffer_matmul_ksplit512_w8_wide_bda_fp8_hw_fp16",
    "buffer_conv2d_fp8_hw",
    "buffer_conv2d_fp8_hw_fp16",
)

# The fp8 COOPERATIVE-MATRIX kernel (route kCoopmatFp8, shaders/buffer/
# matmul_coop_fp8.comp). A separate conditional group from FP8_HW_KEYS above,
# because it is a narrower build gate: VKOP_GLSLC_HAS_FLOAT8_COOPMAT requires the
# configure-time glslc to accept GL_EXT_float_e4m3 under --target-env=vulkan1.3
# (the generic vkop_shader_variant loop pins --target-spv=spv1.3, which rejects
# the extension), where FP8_HW_KEYS only needs the spv1.3 float8 storage decode.
# All-or-nothing on that one gate, so a partial group is a stale archive.
#
# These DO ship in a converted model -- unlike FP8_HW_KEYS, which a non-fp8
# device never resolves -- whenever the master carries them, because the fp8a8
# fold only fires on a graph with an fp8 weight AND an fp8 activation, and the
# node throws (no silent fallback) if the archive lacks the kernel.
FP8_COOP_KEYS: tuple = (
    "buffer_matmul_coop_fp8",
    "buffer_matmul_coop_fp8_bda",
    "buffer_matmul_coop_fp8_e5m2",
    "buffer_matmul_coop_fp8_e5m2_bda",
)

# The DP4A int8 routes, conditional on a DIFFERENT build gate than the fp8 group
# above and for a different reason: CMake emits them only when the configure-time
# glslc accepts GL_EXT_integer_dot_product (VKOP_GLSLC_HAS_INTEGER_DOT_PRODUCT),
# which shaderc before ~2024 does not. It is all-or-nothing: the decode GEMV
# (`ksplit_w8a8_dp4a`) and the three prefill tiles (`dp4a_tiled`, `_tiled32`,
# `_tiled2`) are emitted under that one gate, so a master with some of them is a
# partial rebuild and fails the archive test. Unlike FP8_HW_KEYS it is also
# gated at RUN time on VKOP_DP4A, so a model that carries them and a device that
# lacks the feature are both harmless: the route simply is not selected.
DP4A_KEYS: tuple = (
    "buffer_matmul_ksplit_w8a8_dp4a",
    "buffer_matmul_dp4a_tiled_fp16",
    "buffer_matmul_dp4a_tiled32_fp16",
    "buffer_matmul_dp4a_tiled2_fp16",
)

# The RETIRED two-variant int8 coopmat builds (`_p16`), kept alive in the master
# archive and in ops/Matmul.hpp's kI8Modules table only so one binary can A/B
# them against the runtime-stride form behind VKOP_COOP_FORCE_P16 (see the
# comment above CMakeLists' vkop_shader_variant(buffer_matmul_coop_i8_p16 ...)).
# Nothing selects them by default, so a converted model must NOT carry them:
# they are six ~41 KiB modules that no graph would ever dispatch. The coopmat
# probe test in tests/test_shader_map_agrees.py excludes this group explicitly
# rather than declaring them, which is why they are named here (the test imports
# this tuple) instead of living only in a test-local literal.
COOP_P16_CONTROL_KEYS: tuple = (
    "buffer_matmul_coop_i8_p16",
    "buffer_matmul_coop_i8_16x16x32_p16",
    "buffer_matmul_coop_i8_16x8x32_p16",
    "buffer_matmul_coop_u8_p16",
    "buffer_matmul_coop_u8_16x16x32_p16",
    "buffer_matmul_coop_u8_16x8x32_p16",
)
# Compiled only when glslc supports native BF16 cooperative matrices
# (BFloat16CooperativeMatrixKHR), which needs Vulkan headers that declare
# VK_KHR_shader_bfloat16 and a shaderc that accepts GL_EXT_bfloat16 inside a
# coopmat. Same conditional group treatment as FP8_HW_KEYS and DP4A_KEYS: a
# master built with an older toolchain has none, which is a configuration
# rather than a gap. The route is additionally gated at RUN time on
# VK_KHR_shader_bfloat16, its coopmat feature, the 16x16x16 BF16 tile and
# vulkanMemoryModel, so a model that carries the key on a device that lacks
# them simply keeps the software BF16 MatMul (and, for the flash Attention key,
# the SIMT tiled kernel).
BF16_COOP_KEYS: tuple = (
    "buffer_matmul_bf16_w4_coop",
    "buffer_attention_flash_bf16_coop",
    "buffer_attention_flash_bf16_coop_br128",
)
# The in-fragment softmax (maintenance1) builds of the bf16 coopmat Attention.
# Conditional on a SECOND probe (glslc emitting GL_EXT_cooperative_matrix_
# maintenance1 at --target-env=vulkan1.3), so a master can carry BF16_COOP_KEYS
# without these. All present or all absent, checked the same way.
BF16_FRAG_KEYS: tuple = (
    "buffer_attention_flash_bf16_coop_frag",
    "buffer_attention_flash_bf16_coop_frag_br128",
    "buffer_attention_flash_bf16_coop_frag_br256",
    "buffer_attention_flash_bf16_coop_frag_bc64",
    "buffer_attention_flash_bf16_coop_frag_br128_bc64",
)
# Legacy GL_NV_cooperative_matrix builds of the fp16/int8 MatMul coop tiles
# (-DCOOP_NV, CMake gate VKOP_GLSLC_HAS_NV_COOP). A separate conditional group
# for the same reason as the fp8/BF16 groups: shaderc before ~2024 cannot emit
# GL_NV_cooperative_matrix / GL_NV_integer_cooperative_matrix, so an old-SDK
# master legitimately lacks the whole set. All present or all absent, checked
# as a group by test_secondary_keys_exist_in_master_archive; the host only
# resolves them when DeviceTraits::coopmat_nv is set (NV-only driver, e.g.
# L20/535.x), so a device that cannot use them never asks for one.
NV_COOP_KEYS: tuple = (
    "buffer_matmul_coop16_nv",
    "buffer_matmul_coop16_nv_bda",
    "buffer_matmul_coop16_16x8x16_nv",
    "buffer_matmul_coop16_16x8x16_nv_bda",
    "buffer_matmul_coop_i8_nv",
    "buffer_matmul_coop_i8_nv_bda",
    "buffer_matmul_coop_i8_16x16x32_nv",
    "buffer_matmul_coop_i8_16x16x32_nv_bda",
    "buffer_matmul_coop_i8_16x8x32_nv",
    "buffer_matmul_coop_i8_16x8x32_nv_bda",
    "buffer_matmul_coop_u8_nv",
    "buffer_matmul_coop_u8_nv_bda",
    "buffer_matmul_coop_u8_16x16x32_nv",
    "buffer_matmul_coop_u8_16x16x32_nv_bda",
    "buffer_matmul_coop_u8_16x8x32_nv",
    "buffer_matmul_coop_u8_16x8x32_nv_bda",
)


def _primary_keys(op: str, backend: str, emit_fp16: bool) -> Iterable[str]:
    spec = _PRIMARY.get(op)
    if spec is None:
        return ()
    image, buffer_, img_fp16, buf_fp16 = spec
    if backend == "buffer":
        base, has_fp16 = buffer_, buf_fp16
        prefix = "buffer_"
    else:
        base, has_fp16 = image, img_fp16
        prefix = "image_"
    if base is None:
        # The op has no variant for this backend; if it has a variant on the
        # other one, ship that too. Runtime falls back to the same symbol.
        base = image or buffer_
        prefix = "image_" if image else "buffer_"
        has_fp16 = (image and img_fp16) or (buffer_ and buf_fp16)
        if base is None:
            return ()
    keys = [f"{prefix}{base}"]
    if emit_fp16 and has_fp16:
        keys.append(f"{prefix}{base}_fp16")
    return keys


def shader_keys_for_model(
    op_types: Iterable[str],
    backend: str = "buffer",
    emit_fp16: bool = True,
) -> Set[str]:
    """Return the archive keys a model built from `op_types` may load.

    `op_types` is any iterable of ONNX-style op-type strings — the same
    strings written to `Node.op_type` in the vkopbin. Unknown names are
    silently skipped (a converter pass that emits a not-yet-registered op is
    a shader_map maintenance failure, not a conversion crash; the C++ side
    has the same policy in `convert_opstring_to_enum`).

    `backend` picks image or buffer primary (plus "auto" for both); the
    secondary table is emitted regardless because those pipelines are selected
    on device features the converter cannot know. `emit_fp16` broadens primary
    keys to include the fp16 dual build; False keeps the archive minimal when
    the target is known to be fp32.

    Derived from `kernel_plans_for_model`, which is the same table written
    into the .vkopbin as `Model.kernel_plans`. That is the point: the file
    records the keys, and the archive is filtered to exactly those keys, so
    the two can no longer drift apart (with no built-in SPIR-V in libvkop a
    drift is a hard failure at pipeline creation, not a fallback).
    """
    if backend not in ("buffer", "image", "auto"):
        raise ValueError(f"unknown backend {backend!r}, want buffer|image|auto")
    keys: Set[str] = set()
    for op in set(op_types):
        plan = plan_for_op(op)
        if plan is None:
            continue
        columns = ("image", "buffer") if backend == "auto" else (backend,)
        for col in columns:
            cells = (col, col + "_fp16") if emit_fp16 else (col,)
            for cell in cells:
                if plan[cell]:
                    keys.add(plan[cell])
            # Buffer only: the image backend has no bf16 path at all (the
            # runtime refuses a bf16 tensor there), so no image_*_bf16 key is
            # ever asked for.
            if emit_fp16 and col == "buffer" and plan[col + "_fp16"]:
                # The bf16 build of a dual shader: same source, -DFP16 -DBF16,
                # one entry per DUAL_FP16_SHADERS member (see the loop in
                # CMakeLists.txt). It ships whenever the fp16 one does, because
                # the artifact's activation width is a converter decision the
                # runtime reads off the tensors -- a bf16 graph that embedded
                # only the fp16 keys would fail at pipeline creation with no
                # SPIR-V to fall back on.
                bf16 = plan[col + "_fp16"].replace("_fp16", "_bf16")
                if bf16 != plan[col + "_fp16"]:
                    keys.add(bf16)
        for v in plan["variants"]:
            # Variants carry their backend's prefix (enforced by
            # test_shader_map_agrees), so a pinned backend takes only its own
            # half -- the same selection _SECONDARY used to make.
            if backend == "auto" or v.startswith(backend + "_"):
                keys.add(v)
    return keys


def _column(op: str, backend: str) -> tuple:
    """(fp32 key, fp16 key) for one op on one backend.

    The fp16 key IS the fp32 key when the op's variant is not in
    DUAL_FP16_SHADERS: the runtime asks for "..._fp16" only when the op
    actually has one, so recording the fallback here keeps the cell
    meaningful ("what key does fp16 resolve to") instead of empty.
    """
    keys = tuple(_primary_keys(op, backend, emit_fp16=True))
    if not keys:
        return "", ""
    return keys[0], (keys[1] if len(keys) > 1 else keys[0])


def plan_for_op(op: str, available: Set[str] = None):
    """The kernel plan for one op_type, or None when it has no GPU shader.

    None covers the host-only ops (Shape / Squeeze / Unsqueeze / Identity) and
    any name the tables do not know; both mean "no key for this op", which is
    also what the C++ fallback table returns for them, so a planless node
    behaves exactly as it did before plans existed.

    `available` is the key set of the master archive the model's embedded
    subset is filtered from. When given, a declared variant the master does
    not carry is dropped from the row, because the plan's contract (see
    core/KernelPlan.hpp and tests/KernelPlanTest.cpp) is "what the embedded
    archive was built from": a planned-but-absent key would be a lie about
    the file. This is what the fp8 hardware-decode group needs -- those keys
    exist only in a master built by a glslc that knows
    GL_EXT_float_e4m3, so on a 1.3.275 build machine they are declared here
    but not shipped, and the plan must say so. None keeps every declared key
    (a bare .vkopbin with no archive has no target set to prune against).

    The returned dict mirrors the KernelPlan flatbuffer table field for field.
    """
    if op not in _PRIMARY:
        return None
    img, img16 = _column(op, "image")
    buf, buf16 = _column(op, "buffer")
    if not (img or buf):
        return None
    variants = set(_SECONDARY.get((op, "image"), ())) | set(
        _SECONDARY.get((op, "buffer"), ())
    )
    if available is not None:
        variants = {v for v in variants if v in available}
    return {
        "op_type": op,
        "image": img,
        "image_fp16": img16,
        "buffer": buf,
        "buffer_fp16": buf16,
        "variants": sorted(variants),
    }


def kernel_plans_for_model(op_types: Iterable[str], available: Set[str] = None):
    """Return (rows, index) for a graph's op census.

    `rows` is the deduplicated KernelPlan list to write into Model.kernel_plans
    (first-appearance order, so two conversions of the same graph produce the
    same table) and `index` maps op_type -> row index for Node.plan. An
    op_type with no plan is absent from `index`, i.e. its nodes carry -1.

    `available` (the master archive's key set) prunes variant rows to what the
    embedded subset actually carries -- see plan_for_op. Callers that convert
    against a master pass it so the plan cannot promise a key the file lacks.
    """
    rows: List[dict] = []
    index: Dict[str, int] = {}
    for op in op_types:
        if op in index:
            continue
        plan = plan_for_op(op, available)
        if plan is None:
            continue
        index[op] = len(rows)
        rows.append(plan)
    return rows, index


def known_ops() -> Set[str]:
    """Every op_type string the shader map carries a shader for. Tests use
    this to catch drift when a new operator lands on one side but not the
    other. (`_SECONDARY` is keyed by (op, backend) tuples, not names, so it
    contributes nothing here.)"""
    return set(_PRIMARY.keys())


# The ops whose buffer shader build follows the DTYPE OF THE TENSORS they are
# handed, rather than the --precision flag: exactly the case list of
# core/runtime.cpp's `op_shader_fp16`, spelled with the ONNX op_type strings
# this table is keyed by (all aliases of an enum, e.g. Conv and Conv2d, are
# listed). Every name here returns
# `data_input->dtype() == typeid(uint16_t) ? 1 : 0` for its fp16 choice; an op
# NOT here falls through to `default: return precision;`, so its build is
# picked from the flag while its buffers are allocated 2-bytes-per-element from
# the declaration -- an fp32 kernel over half-typed storage is garbage, not an
# error. That asymmetry is why an fp16 artifact can only be built out of ops
# on this list (see fp16_graph.py).
#
# The shipped converter cannot read C++, so this is a copy, guarded in both
# directions by test_shader_map_agrees.py, which parses the switch out of
# core/runtime.cpp and the enum→string map out of ops/Ops.hpp.
# The list is the switch's case labels translated verbatim, including TopK. It
# is the necessary half only: `fp16_dtype_driven` below adds the build half,
# which is where TopK -- in the switch, but with a single buffer shader -- is
# put back outside the domain.
_FP16_DTYPE_DRIVEN: Set[str] = {
    "Add", "Atan", "Attention", "Clip", "Concat", "Conv", "ConvTranspose",
    "Conv2d", "Cos", "Div",
    "Erf", "Expand", "Floor", "FusedElemwise", "Gather", "GlobalAveragePool",
    "InstanceNorm", "InstanceNormalization", "LayerNorm",
    "LayerNormalization", "MatMul", "Max", "MaxPool", "MaxPool2d",
    "Maxpool2d", "Min", "Mod", "Mul", "Neg", "Nms", "Pad", "PRelu", "Pow",
    "Reduce", "ReduceMean", "Relu", "Reshape", "Resize", "RMSNorm", "RotaryEmbedding",
    "ScatterElements", "ScatterRowsAdd", "Sigmoid", "Sin", "SinCos", "Slice", "Softmax", "Softplus",
    "VisualGridEmbed",
    "Split", "Sqrt", "Sub", "Tanh", "TopK", "Topk", "Transpose",
    # The qwen3_5 linear-attention ops: their data tensors follow the dtype
    # (three builds: fp32, native fp16, packed half2), while their recurrent
    # state stays fp32. Without these entries an fp16 artifact would be forced
    # back to FP32 around every one of them, which on a hybrid model is 3 of
    # every 4 layers.
    "CumSum", "Cumsum", "Conv1d", "Conv1D", "LinearAttention",
    "GatedDeltaNet", "ArgmaxEmbed", "KVCompact",
    # MoE expert ops: x / h / y and the expert pools share one float width.
    "MoeGateUp", "MoeDown",
    # Q/DQ read their float side's width from the push constant, which
    # ops/QuantizeLinear.hpp derives from the live tensor dtype. The module is
    # format-polymorphic, so it has no -DFP16 build -- see
    # _SINGLE_BUILD_DTYPE_DRIVEN below for why that is still an FP16-domain op.
    "QuantizeLinear", "DequantizeLinear",
}

# Ops whose ONE build covers both float widths, so `_PRIMARY` carries no
# `_fp16` key for them and `plan_for_op` repeats the base key in its
# `buffer_fp16` cell. They are nevertheless dtype-driven: the shader reads
# `in_fp32`/`out_fp32` from its push constant, which the op sets from the
# tensor's actual dtype at execute time (ops/QuantizeLinear.hpp). Treating a
# missing dual build as "cannot enter the FP16 domain" (the default below) is
# right for an op whose fp16 path is a separate module, and wrong here: it held
# every external QDQ graph in FP32, which in turn made every --w8a8 DP4A gate
# (they all require an fp16 output) provably unreachable.
_SINGLE_BUILD_DTYPE_DRIVEN: Set[str] = {"QuantizeLinear", "DequantizeLinear"}


def fp16_dtype_driven(op_type: str) -> bool:
    """Can an fp16 artifact put this op inside its FP16 domain?

    True needs both halves: the runtime must choose this op's build from the
    tensor dtype (the list above), and the op must actually HAVE a distinct
    fp16 buffer build -- or one build that handles both widths itself
    (_SINGLE_BUILD_DTYPE_DRIVEN). Either one missing means the graph stays in
    the FP32 domain at this node.

    TopK is the case the second half exists for: it IS in the dispatch switch,
    so declaring its tensors fp16 sends the runtime looking for a build the
    archive never carried -- `plan_for_op` returns the fp32 key in its
    `buffer_fp16` cell when the op has no dual build, and an op that reads
    half-typed storage through the fp32 kernel is the failure this whole
    question is trying to avoid. Q/DQ are not that case: their single module
    reads the width from a push constant, so the repeated key is the correct
    one rather than a fallback that decodes halves as floats.
    """
    spec = _PRIMARY.get(op_type)
    if spec is None:
        return False
    if op_type not in _FP16_DTYPE_DRIVEN:
        return False
    return bool(spec[3]) or op_type in _SINGLE_BUILD_DTYPE_DRIVEN


# Spellings `_PRIMARY` accepts for the archive filter but that the runtime's
# convert_opstring_to_enum does NOT resolve (it wants TopK / MaxPool2d). A
# graph node written with one of these maps to OpType::UNKNOWN at load time, so
# they must not be offered as accepted names to front-end validation.
_ARCHIVE_ONLY_SPELLINGS = {"Topk", "Maxpool2d"}

# Host-only ops: real OpType values the runtime handles on the host with no
# shader, hence absent from `_PRIMARY` (see the closing comment there).
HOST_ONLY_OPS = {"Shape", "Squeeze", "Unsqueeze", "VisualGridEmbed"}


def runtime_op_names() -> Set[str]:
    """Every op_type string core/runtime.cpp resolves to a real OpType.

    This is the single source of truth for "what a converted graph may
    contain": converter-side validation, the coverage tools, and Ops.hpp's
    convert_opstring_to_enum must all agree on it. It is deliberately NOT
    `known_ops()` — that set carries archive-filter aliases the runtime
    rejects (see `_ARCHIVE_ONLY_SPELLINGS`), and omits the host-only ops.

    test_runtime_op_names.py parses Ops.hpp and fails if this drifts.
    """
    return (set(_PRIMARY) - _ARCHIVE_ONLY_SPELLINGS) | set(HOST_ONLY_OPS)
