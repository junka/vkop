#!/usr/bin/env python3
"""Every hf_builders builder emits a byte-identical graph to a recorded one.

A guard for refactors of onnx2vkop/hf_builders (shared helpers, attention
core, ...): the graph-only ONNX `--hf-checkpoint` writes for a tiny synthetic
checkpoint is reduced to a canonical digest -- nodes (names, op types,
edges, attributes), graph inputs/outputs/value_info, initializer
names/dtypes/dims and their external-data references (shard, offset, length,
fused-stack JSON) or inline bytes, metadata -- plus the converted side file. Only the tracer's debug names of
internal values are normalized (see `_canonical`).
Any change to what a builder traces changes the digest.

The digests were recorded with the pre-refactor builders; they depend on the
torch / transformers / onnx versions that trace them, so on any other
versions the test skips rather than report a false change. Re-record with
VKOP_REGEN_GRAPH_GOLDEN=1 (prints the new table) -- only after checking that
the graph change is intended.
"""
import hashlib
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
onnx = pytest.importorskip("onnx")

from onnx2vkop import hf_import  # noqa: E402

RECORDED_WITH = ("2.15.0", "5.24.1", "1.19.1")   # torch, transformers, onnx

# case -> (graph digest, side-file digest or "", node count)
GOLDEN = {
    "glm": ("69bc48806f1a7374154bccb04cff0c35180833ca0d6337598146502c9c8d0fec", "", 924),
    "llama_mha": ("49feab6f53a1775cb7911e546f6904dad3b9d28d2777e63dc701ac650362fcce", "", 397),
    "llama_qwen2": ("a37c7dc3a6cabc64ac53fa39e9298d54d05ba23da222f831e25d59b18156d81f", "", 556),
    "llama_qwen3": ("1ee581f87038146d04d99556db3da10b65b452ab42bb5c3bfd74a2edd9d256ed", "", 602),
    "phi3": ("76445ae7a36d5ee1dfcacb8eb411ae8cc938d39003e7482c33d5a675aebf2236", "", 746),
    "qwen2_moe": ("6722bf990ac660a24c4e1f944b6221e8617b481f82b715301bbc49b87986a604", "", 650),
    "qwen3_5": ("7d4425fe8c5ac14e93fa17db93404650934da3a4eb5964a281e0652f93813a35",
               "ba743058cc3e6d3739599670172ad4453f89220233f1e5193a8c2e1c274c5a51", 798),
    "qwen3_5_mtp2": ("01dc375d5e9df9ff68d3a525fe87197e5ecf54af7fa9bb485b8c87f8e5389f60",
                    "141c135b5dc6edd2f0755b6590b47ca6ba58bf1b4ddd43f2ecc015de5b894d81", 1568),
    "qwen3vl": ("0c71f68b5d54f7e95caa1917c6396636690e37ac6b152e346b7579e15ef3ffee", "", 1307),
}  # noqa: E501

_GRAPH_ENV = ("VKOP_MTP", "VKOP_MTP_DEPTH", "VKOP_MTP_VOCAB",
              "VKOP_MTP_HIDDEN", "VKOP_MTP_CAT")


def _versions():
    return (torch.__version__.split("+")[0], transformers.__version__,
            onnx.__version__)


def _perturb_norms(m, scale=0.2):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n:
                p.add_(torch.randn_like(p) * scale)


def _save(m, out, dtype=torch.float16, shard="200KB"):
    _perturb_norms(m)
    m.to(dtype).save_pretrained(out, safe_serialization=True,
                                max_shard_size=shard)


def _llama_qwen3(out):
    _save(transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=128, tie_word_embeddings=True)),
        out, dtype=torch.bfloat16, shard="100KB")


def _llama_qwen2(out):
    # q/k/v biases (fused bias stack), GQA groups 2, untied head
    _save(transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, tie_word_embeddings=False)), out)


def _llama_mha(out):
    # groups == 1 (no repeat), llama3 rope
    _save(transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=128, tie_word_embeddings=False,
        rope_scaling={"rope_type": "llama3", "factor": 8.0,
                      "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                      "original_max_position_embeddings": 32})), out,
        shard="100KB")


def _phi3(out):
    _save(transformers.Phi3ForCausalLM(transformers.Phi3Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=1024, original_max_position_embeddings=256,
        partial_rotary_factor=0.75, tie_word_embeddings=True, pad_token_id=0,
        rope_scaling={"type": "longrope", "short_factor": [1.0] * 12,
                      "long_factor": [2.0] * 12})), out)


def _glm(out):
    _save(transformers.GlmForCausalLM(transformers.GlmConfig(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, max_position_embeddings=256, tie_word_embeddings=True,
        attention_bias=False, pad_token_id=0, partial_rotary_factor=1.0)),
        out)


def _qwen2_moe(out):
    cfg = transformers.Qwen2MoeConfig(
        vocab_size=128, hidden_size=64, moe_intermediate_size=32,
        shared_expert_intermediate_size=48, num_experts=4,
        num_experts_per_tok=2, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, tie_word_embeddings=False)
    m = transformers.Qwen2MoeForCausalLM(cfg)
    m.to(torch.bfloat16).save_pretrained(out, safe_serialization=True,
                                         max_shard_size="60KB")


def _qwen3vl(out):
    cfg = transformers.Qwen3VLConfig(
        text_config=dict(
            vocab_size=1024, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=4096,
            rope_parameters={"rope_type": "default", "rope_theta": 500000.0,
                             "mrope_section": [4, 2, 2],
                             "mrope_interleaved": True}),
        vision_config=dict(
            depth=4, hidden_size=32, intermediate_size=64, num_heads=2,
            patch_size=16, temporal_patch_size=2, spatial_merge_size=2,
            out_hidden_size=64, deepstack_visual_indexes=[1, 2, 3],
            num_position_embeddings=64, in_channels=3),
        image_token_id=1000, video_token_id=1001, vision_start_token_id=1002,
        tie_word_embeddings=True)
    _save(transformers.Qwen3VLForConditionalGeneration(cfg), out)


def _qwen3_5(out, mtp=False):
    from safetensors.torch import save_file
    text = dict(num_hidden_layers=4, hidden_size=64, intermediate_size=128,
                num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=16, linear_value_head_dim=16,
                vocab_size=256, max_position_embeddings=256,
                tie_word_embeddings=False,
                rope_parameters={"rope_type": "default", "rope_theta": 1e4,
                                 "partial_rotary_factor": 0.25,
                                 "mrope_section": [2, 1, 1],
                                 "mrope_interleaved": True})
    if mtp:
        text["mtp_num_hidden_layers"] = 1
    cfg = transformers.Qwen3_5Config(
        text_config=text, vision_config=dict(
            depth=1, hidden_size=32, num_heads=2, intermediate_size=64,
            out_hidden_size=64))
    m = transformers.Qwen3_5ForConditionalGeneration(cfg).eval()
    _perturb_norms(m, 0.3)
    m.to(torch.bfloat16).save_pretrained(out, safe_serialization=True,
                                         max_shard_size="200KB")
    if mtp:
        # The head: fc + one full-attention layer (a copy of the tower's
        # layer 3) + three norms, at the checkpoint's top level.
        sd = m.state_dict()
        pre = "model.language_model.layers.3."
        mt = {"mtp.layers.0." + k[len(pre):]: v.clone()
              for k, v in sd.items() if k.startswith(pre)}
        H = text["hidden_size"]
        mt["mtp.fc.weight"] = torch.randn(H, 2 * H).to(torch.bfloat16)
        for n in ("norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"):
            mt[f"mtp.{n}.weight"] = (torch.randn(H) * 0.1).to(torch.bfloat16)
        save_file(mt, os.path.join(out, "mtp.safetensors"))


def _qwen3_5_mtp2(out):
    _qwen3_5(out, mtp=True)


CASES = {
    "llama_qwen3": (_llama_qwen3, {}),
    "llama_qwen2": (_llama_qwen2, {}),
    "llama_mha": (_llama_mha, {}),
    "phi3": (_phi3, {}),
    "glm": (_glm, {}),
    "qwen2_moe": (_qwen2_moe, {}),
    "qwen3vl": (_qwen3vl, {}),
    "qwen3_5": (_qwen3_5, {}),
    "qwen3_5_mtp2": (_qwen3_5_mtp2, {"VKOP_MTP": "1", "VKOP_MTP_DEPTH": "2"}),
}


def _canonical(proto) -> bytes:
    """The serialized model with two things that are not the graph removed:
    the producer stamp, and the debug names of INTERNAL values.

    The TorchScript tracer names an intermediate value after a Python local
    that holds it when it is first used (`k_new`, `q.3`) or by a counter
    otherwise, so moving traced code into a shared helper renames edges
    without changing the graph. Internal values are renumbered in order of
    definition; graph inputs/outputs and initializers keep their names, and
    node names, op types, attributes, edge topology, value_info, initializer
    dtypes/dims/external refs and metadata all stay in the digest.
    """
    m = onnx.ModelProto()
    m.CopyFrom(proto)
    m.ClearField("producer_name")
    m.ClearField("producer_version")
    g = m.graph
    keep = ({v.name for v in g.input} | {v.name for v in g.output}
            | {i.name for i in g.initializer} | {""})
    ren = {}
    for n in g.node:
        for o in n.output:
            if o not in keep and o not in ren:
                ren[o] = f"%{len(ren)}"
    for n in g.node:
        n.input[:] = [ren.get(x, x) for x in n.input]
        n.output[:] = [ren.get(x, x) for x in n.output]
    for vi in g.value_info:
        vi.name = ren.get(vi.name, vi.name)
    return m.SerializeToString(deterministic=True)


def _digest(case, tmp_path, monkeypatch):
    make, env = CASES[case]
    for k in _GRAPH_ENV:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    torch.manual_seed(0)
    ckpt = str(tmp_path / "ckpt")
    make(ckpt)
    onnx_path = os.path.join(ckpt, "graph.onnx")
    hf_import.export_graph_onnx(ckpt, onnx_path, trace_dtype="fp16")
    proto = onnx.load(onnx_path, load_external_data=False)
    g = hashlib.sha256(_canonical(proto)).hexdigest()
    side = os.path.join(ckpt, "graph.side.bin")
    s = ""
    if os.path.exists(side):
        with open(side, "rb") as f:
            s = hashlib.sha256(f.read()).hexdigest()
    return g, s, len(proto.graph.node)


@pytest.mark.parametrize("case", sorted(CASES))
def test_builder_graph_is_unchanged(case, tmp_path, monkeypatch):
    if case.startswith("qwen3_5") and not hasattr(
            transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip("transformers has no Qwen3.5")
    regen = os.environ.get("VKOP_REGEN_GRAPH_GOLDEN") == "1"
    if _versions() != RECORDED_WITH and not regen:
        pytest.skip(f"golden graphs recorded with torch/transformers/onnx "
                    f"{RECORDED_WITH}, running {_versions()}")
    got = _digest(case, tmp_path, monkeypatch)
    if regen:
        print(f"\nGOLDEN {case!r}: {got!r},")
        return
    assert case in GOLDEN, f"no golden digest for {case}: {got}"
    want = GOLDEN[case]
    assert got[2] == want[2], (f"{case}: {got[2]} nodes, recorded {want[2]}")
    assert got[0] == want[0], f"{case}: graph changed ({got[0]})"
    assert got[1] == want[1], f"{case}: side-file payload changed ({got[1]})"
