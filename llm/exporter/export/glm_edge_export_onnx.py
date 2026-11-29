#!/usr/bin/env python3
"""导出 GLM-Edge-1.5B-Chat (`GlmForCausalLM`, model_type=glm) 的 LLM 到 ONNX。

与 qwen3_export_onnx.py / phi4_export_onnx.py 保持**完全相同的张量 I/O 契约**，
这样 C++ 驱动 (llm_chat) 不用为第三个架构改加载逻辑：

  入：inputs_embeds      (B, q, HIDDEN)   fp16
      position_ids       (B, q)           int64
      attention_bias     (B, 1, q, kv)    fp16      # 加法 bias，仅 causal
      past_key_values_{0..NLAYERS-1}       (B, 2, NKV, kv, HD)   fp16
  出：logits             (B, q, VOCAB)   fp16
      present_key_values_{0..NLAYERS-1}    (B, 2, NKV, kv, HD)   fp16

GLM-Edge 的结构（已对着 safetensors 头逐张量核过，227 个张量、每层 8 个）：
朴素 pre-norm decoder-only —— 分离 q/k/v 投影（**无** QK-norm、**无** norm_head、
**无** rel-position）、fused gate_up_proj（同 Phi）、SiLU、RMSNorm、tied embeddings、
head_dim 128 且 hidden 2048 / 16 q 头 / 4 kv 头（GQA 4 组）、max_ctx 8192、
config 里没有 sliding_window / layer_types 字段 → 纯 causal。

与 Qwen3 / Phi-4 的唯一实质差异：**RoPE 的配对方式是交错（interleaved）的**。
`modeling_glm.apply_rotary_pos_emb` 用 `x[..., 0::2] / x[..., 1::2]` 配对，并把
cos/sin `repeat_interleave(2)`，即维度 (2i, 2i+1) 共享角度 i；而 Qwen/Phi 的
`rotate_half` 配对的是 (i, i+64)。runtime 的 RotaryEmbedding 内核和转换器的
fuse_rotary_embedding pattern 都按半切约定实现，所以这里把交错形式**改写成半切
形式 + 固定列置换**（脚本会先自证两者逐位等价再导出）：

    对 x 施加置换 P = [偶数列 ‖ 奇数列]，做半切 RoPE，再施加 P⁻¹。
    HF 的 rotary_emb 输出 cos = cat(f, f) 正好等于半切形式所需的 cos 宽度，
    所以不需要动权重、也不需要给内核加新模式。
代价是 q/k 各多两个 Reshape+Transpose（成对抵消，present_key_values 与 HF 同基，
逐层 KV 对齐检查照常可比）。

上下文：max_position_embeddings 8192，与驱动侧 KV 预分配上界一致；rotary 是
`rope_type=default`（无 longrope/llama3 那种数据相关分支），inv_freq 常量，
attention_scaling 1.0 —— 脚本在导出前逐条断言，不接受「大概是默认」这类假设。

注意力按 HF 的 repeat_kv 写成 expand（`attention_repeat_kv`，与 llama builder
同形）：转换器把它融合成一个带 cache 的 GQA Attention 节点（num_heads=16,
num_kv_heads=4），直接读 attention_bias，K/V 的展开不会真的物化。早先的
`attention_gqa`（把 g 个 q 头并进 m 维）是在这个融合之前写的，它留下一个按 KV 长度
算形状的派生 bias，graph 模式 decode 第 2 步不再重新解析，触发
"Attention: the additive bias ... got 48 elements, expected 52"。

用法:
  python3 export/glm_edge_export_onnx.py            # → text_glm_edge/llm.onnx + llm.weights.bin
  MODEL_PATH=/path/to/glm-edge-1.5b-chat EXPORT_PATH=llm.onnx python3 export/glm_edge_export_onnx.py
"""

import json
import os
import sys
import torch

MODEL_PATH = os.environ.get("MODEL_PATH") or os.path.join(
    os.path.expanduser("~"), ".cache/modelscope/models/"
    "ZhipuAI--glm-edge-1.5b-chat/snapshots/master")

# 产物目录与 text_qwen3/ text_phi4/ 平级，避免多套模型的 llm.onnx 互相覆盖
_DEFAULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "text_glm_edge")
EXPORT_PATH = os.environ.get("EXPORT_PATH") or os.path.join(_DEFAULT_DIR, "llm.onnx")
WEIGHTS_BIN = os.path.basename(EXPORT_PATH).replace(".onnx", ".weights.bin")

print(f"[load] model = {MODEL_PATH}")

from transformers.models.glm.modeling_glm import GlmForCausalLM  # noqa: E402

OPSET = 17

model = GlmForCausalLM.from_pretrained(
    MODEL_PATH,
    attn_implementation="eager",
    torch_dtype=torch.float16,
    local_files_only=os.path.isdir(os.path.expanduser(MODEL_PATH)),
)
model.eval()

config = model.config
NLAYERS = config.num_hidden_layers           # 28
HIDDEN = config.hidden_size                  # 2048
NUM_HEADS = config.num_attention_heads       # 16
NUM_KV_HEADS = config.num_key_value_heads    # 4
HEAD_DIM = getattr(config, "head_dim", None) or HIDDEN // NUM_HEADS   # 128
NUM_KV_GROUPS = NUM_HEADS // NUM_KV_HEADS    # 4
INTERMEDIATE = config.intermediate_size      # 6144
VOCAB = config.vocab_size                    # 59264
SCALING = model.model.layers[0].self_attn.scaling          # 128**-0.5

print(f"[config] layers={NLAYERS} hidden={HIDDEN} heads={NUM_HEADS} "
      f"kv_heads={NUM_KV_HEADS} head_dim={HEAD_DIM} groups={NUM_KV_GROUPS} "
      f"scaling={SCALING:.6f} vocab={VOCAB} inter={INTERMEDIATE}")

# ---------------------------------------------------------------------------
# 导出前置校验：把「这份 checkpoint 就是朴素 decoder-only + 默认 RoPE」变成硬约束
# ---------------------------------------------------------------------------
raw_cfg = json.load(open(os.path.join(MODEL_PATH, "config.json")))
rop = config.rope_parameters or {}
partial = float(rop.get("partial_rotary_factor", 1.0))

assert rop.get("rope_type", "default") == "default", \
    f"预期默认 RoPE，得到 {rop}"
assert partial == 1.0, f"partial_rotary_factor={partial}：RoPE 只旋转部分维度，" \
    f"下面的置换改写（rotary_dim==head_dim）不再成立，需要按 Phi 的 partial 路径处理"
assert HEAD_DIM % 2 == 0, f"head_dim {HEAD_DIM} 必须是偶数（半切/交错都要成对）"
assert NUM_HEADS % NUM_KV_HEADS == 0, "GQA 组数不整除"
assert "sliding_window" not in raw_cfg and "layer_types" not in raw_cfg, \
    "config 里出现了滑窗字段：纯 causal 的 attention_bias 契约不再成立，需要重做 mask"
assert raw_cfg.get("attention_bias") is False, "attention_bias 预期 False（投影无 bias）"
assert config.hidden_act == "silu", f"hidden_act={config.hidden_act}"

attn0 = model.model.layers[0].self_attn
assert not hasattr(attn0, "q_norm") and not hasattr(attn0, "k_norm"), \
    "出现了 QK-norm，需要按 Qwen3 的路径加 norm"
for mod in (attn0.q_proj, attn0.k_proj, attn0.v_proj, attn0.o_proj,
            model.model.layers[0].mlp.gate_up_proj, model.lm_head):
    assert mod.bias is None, "投影带 bias，契约里没有它"

rotary = model.model.rotary_emb
assert rotary.attention_scaling == 1.0, \
    f"attention_scaling={rotary.attention_scaling} 会乘进 cos/sin，必须复用 HF rotary_emb"
assert rotary.inv_freq.numel() == HEAD_DIM // 2, \
    f"inv_freq 长度 {rotary.inv_freq.numel()} != head_dim/2"
_manual_inv = 1.0 / (rop["rope_theta"] **
                     (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
assert torch.allclose(rotary.inv_freq.detach().float().cpu(), _manual_inv, atol=1e-9), \
    "inv_freq 与默认 RoPE 不一致"
print(f"[rope] 默认分支已确认：inv_freq == 1/theta^(2i/d)，attention_scaling=1.0，"
      f"配对方式=交错")

# tied embeddings：驱动侧只取一张 embed 表，图里的 lm_head 用的是它自己的副本
with torch.no_grad():
    _tied = torch.equal(model.lm_head.weight, model.model.embed_tokens.weight)
assert raw_cfg["tie_word_embeddings"] == _tied, \
    f"config 说 tie={raw_cfg['tie_word_embeddings']}，实际张量比较结果 {_tied}"
print(f"[tie] lm_head == embed_tokens: {_tied}")


# The wrapper lives in onnx2vkop/hf_builders/ so this script and
# `onnx2vkop --hf-checkpoint` export the same graph from one implementation.
_PYPI = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "..", "..", "..", "model", "pypi"))
if _PYPI not in sys.path:
    sys.path.insert(0, _PYPI)
from onnx2vkop.hf_builders import glm as glm_builder  # noqa: E402

# Wrapper, the interleaved->half-split RoPE rewrite and the repeat_kv-free GQA
# live in onnx2vkop/hf_builders/glm.py; make_wrapper re-checks the block and
# runs both equivalence self-checks (_selfcheck_rope / _selfcheck_gqa) first.
wrapper = glm_builder.make_wrapper(model)
assert torch.allclose(wrapper.rope.value, rotary.inv_freq.detach().float().cpu()), \
    "StaticRope.inv_freq != rotary_emb.inv_freq"

# ---------------------------------------------------------------------------
# 构造 prefill dummy inputs
# ---------------------------------------------------------------------------
B = 1
L = int(os.environ.get("PREFILL_LEN", "32"))
q_len = kv_len = L

inputs_embeds = torch.randn(B, q_len, HIDDEN, dtype=torch.float16)
position_ids = torch.arange(L, dtype=torch.long).unsqueeze(0).expand(B, -1)
# causal mask：上三角填 finfo(fp16).min（-65504），与 HF create_causal_mask 实测一致；
# 不用 -inf —— fp16 softmax 需要留一点区分度
causal = torch.triu(
    torch.full((q_len, kv_len), torch.finfo(torch.float16).min, dtype=torch.float16),
    diagonal=1)
attention_bias = causal.unsqueeze(0).unsqueeze(0)  # (1, 1, q, kv)

past_kvs = tuple(
    torch.zeros(B, 2, NUM_KV_HEADS, 0, HEAD_DIM, dtype=torch.float16)
    for _ in range(NLAYERS))

inputs = (inputs_embeds, position_ids, attention_bias, *past_kvs)

input_names = ["inputs_embeds", "position_ids", "attention_bias"]
input_names += [f"past_key_values_{i}" for i in range(NLAYERS)]
output_names = ["logits"] + [f"present_key_values_{i}" for i in range(NLAYERS)]

dynamic_axes = {
    "inputs_embeds": {0: "batch", 1: "seq"},
    "position_ids": {0: "batch", 1: "seq"},
    "attention_bias": {0: "batch", 2: "q_len", 3: "kv_len"},
    "logits": {0: "batch", 1: "seq"},
}
for i in range(NLAYERS):
    dynamic_axes[f"past_key_values_{i}"] = {0: "batch", 3: "kv_len"}
    dynamic_axes[f"present_key_values_{i}"] = {0: "batch", 3: "kv_len"}

print(f"[export] GlmEdge-onnx: {NLAYERS} layers, {len(input_names)} inputs / "
      f"{len(output_names)} outputs, opset={OPSET} ...")

os.makedirs(os.path.dirname(os.path.abspath(EXPORT_PATH)), exist_ok=True)

with torch.no_grad():
    torch.onnx.export(
        wrapper, inputs, EXPORT_PATH,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,  # legacy TorchScript 导出器，与 qwen3/phi4 保持一致
    )
print(f"[✓] exported → {EXPORT_PATH}")

# ---------------------------------------------------------------------------
# 合并散权重
# ---------------------------------------------------------------------------
import onnx  # noqa: E402

out_dir = os.path.dirname(os.path.abspath(EXPORT_PATH))
print("[consolidate] checking external data ...")
# 先不带外部数据读一遍，只为了拿到 torch.onnx.export 撒下来的散文件名单（合并后要删掉，
# 否则目录里同时留着 226 个散文件和一份单文件权重，下一步转换时容易拿错）。
m_refs = onnx.load(EXPORT_PATH, load_external_data=False)
def _ext_loc(t):
    for kv in t.external_data:
        if kv.key == "location":
            return kv.value
    return None


m_refs = onnx.load(EXPORT_PATH, load_external_data=False)
old_locs = sorted({_ext_loc(t) for t in m_refs.graph.initializer} - {None})

m = onnx.load(EXPORT_PATH, load_external_data=True)
n_init = len(m.graph.initializer)
n_ext = sum(1 for t in m.graph.initializer
            if t.HasField("data_location") and t.data_location == 1)
print(f"[consolidate] initializers={n_init} external={n_ext}")

# onnx 的 location 是**相对模型文件**的路径，但它内部用 os.path.exists(location) 查重，
# 那是相对 cwd 的 —— 不切到产物目录就会撞上别处同名的 llm.weights.bin（FileExistsError）。
os.chdir(out_dir)
onnx.save_model(
    m, os.path.basename(EXPORT_PATH),
    save_as_external_data=True,
    all_tensors_to_one_file=True,
    location=WEIGHTS_BIN,
    convert_attribute=True,
)
removed = 0
for f in old_locs:
    if f != WEIGHTS_BIN and os.path.exists(f):
        os.remove(f)
        removed += 1
print(f"[✓] consolidated → {out_dir}/{os.path.basename(EXPORT_PATH)} + {WEIGHTS_BIN} "
      f"(删掉 {removed}/{len(old_locs)} 个散权重文件)")
