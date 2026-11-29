"""CPU tests: LLaDA2's router computes its logits in float32, as the reference model does.

The checkpoint stores the gate weight in bf16, its config says ``router_dtype: fp32``, and the reference
``LLaDA2MoeGate`` casts the hidden states and the weight to float32 before the product. The loader keeps the gate
in float32 by the model's own list of float32 parameters (``llada2_float32_parameter``), so ``LLaDA2Gate`` gives
that product exactly.
"""

import json
import os
import types

import pytest
import torch
import torch.nn.functional as F

from fluxserve.backend.models.llada2 import LLaDA2Gate, llada2_float32_parameter

CONFIG = types.SimpleNamespace(router_dtype="fp32", num_experts=64, hidden_size=128,
                               moe_router_enable_expert_bias=True)


def test_float32_parameters():
    keep = lambda name: llada2_float32_parameter(CONFIG, name)  # noqa: E731
    assert keep("model.layers.3.mlp.gate.weight")
    assert keep("model.layers.3.mlp.correction_bias")
    assert keep("model.layers.3.input_layernorm.weight")
    assert keep("model.layers.3.post_attention_layernorm.weight")
    assert keep("model.layers.3.attention.query_layernorm.weight")
    for name in ("model.layers.3.mlp.experts.w13_weight", "model.layers.3.mlp.shared_experts.gate_up_proj.weight",
                 "model.layers.0.mlp.gate_up_proj.weight", "model.layers.3.attention.query_key_value.weight",
                 "model.word_embeddings.weight", "lm_head.weight", "model.norm.weight"):
        assert not keep(name), name
    # A config without router_dtype fp32 keeps its gate in the serving dtype
    assert not llada2_float32_parameter(types.SimpleNamespace(router_dtype=None), "model.layers.3.mlp.gate.weight")


def _reference_logits(hidden, weight):
    # modeling_llada2_moe.LLaDA2MoeGate.forward of LLaDA2.0 / 2.1 / 2.2-mini
    return F.linear(hidden.type(torch.float32), weight.type(torch.float32))


def test_gate_logits_are_the_reference_product():
    torch.manual_seed(0)
    w_checkpoint = torch.randn(64, 128).to(torch.bfloat16)
    gate = LLaDA2Gate(CONFIG, params_dtype=torch.float32)
    gate.weight.data = w_checkpoint.to(torch.float32)      # what the loader keeps
    hidden = torch.randn(32, 128).to(torch.bfloat16)
    logits = gate(hidden)
    assert logits.dtype == torch.float32
    assert torch.equal(logits, _reference_logits(hidden, w_checkpoint))
    # The bf16 product rounds the logits
    assert not torch.equal(F.linear(hidden, w_checkpoint).float(), logits)


def _llada20_snapshot():
    override = os.environ.get("FLUXSERVE_LLADA20_DIR")
    if override:
        return override if os.path.isfile(os.path.join(override, "model.safetensors.index.json")) else None
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download("inclusionAI/LLaDA2.0-mini", allow_patterns=["*.json"], local_files_only=True)
    except Exception:
        return None
    return path if os.path.isfile(os.path.join(path, "model.safetensors.index.json")) else None


def _read_tensor(path, name):
    # One tensor by byte range: safetensors' safe_open maps the whole multi-GB shard, which a login node's
    # address-space limit refuses
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        entry = json.loads(f.read(size))[name]
        begin, end = entry["data_offsets"]
        f.seek(8 + size + begin)
        data = bytearray(f.read(end - begin))
    dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[entry["dtype"]]
    return torch.frombuffer(data, dtype=dtype).reshape(entry["shape"]).clone()


def test_real_gate_rows_match_the_reference():
    """Layer 1 of LLaDA2.0-mini: the gate's logits equal the reference product on unit-RMS inputs scaled by the
    layer's post-attention norm, and the bf16 product changes some tokens' expert sets (skipped without the
    checkpoint)."""
    snapshot = _llada20_snapshot()
    if snapshot is None:
        pytest.skip("LLaDA2.0-mini is not cached; set FLUXSERVE_LLADA20_DIR to its snapshot")
    weight_map = json.load(open(os.path.join(snapshot, "model.safetensors.index.json")))["weight_map"]
    tensors = {}
    for name in ("model.layers.1.mlp.gate.weight", "model.layers.1.mlp.gate.expert_bias",
                 "model.layers.1.post_attention_layernorm.weight"):
        path = os.path.join(snapshot, weight_map[name])
        if not os.path.isfile(path):
            pytest.skip(f"{weight_map[name]} is not cached")
        tensors[name] = _read_tensor(path, name)
    w = tensors["model.layers.1.mlp.gate.weight"]
    bias = tensors["model.layers.1.mlp.gate.expert_bias"].float()
    norm = tensors["model.layers.1.post_attention_layernorm.weight"].float()
    experts, hidden_size = w.shape
    config = types.SimpleNamespace(router_dtype="fp32", num_experts=experts, hidden_size=hidden_size,
                                   moe_router_enable_expert_bias=True)
    gate = LLaDA2Gate(config, params_dtype=torch.float32)
    gate.weight.data = w.to(torch.float32)
    torch.manual_seed(1)
    x = torch.randn(512, hidden_size)
    hidden = (x / x.pow(2).mean(-1, keepdim=True).sqrt() * norm).to(torch.bfloat16)
    logits = gate(hidden)
    assert torch.equal(logits, _reference_logits(hidden, w))

    def experts_of(lg):
        scores = torch.sigmoid(lg.float()) + bias
        groups = scores.view(len(lg), 8, -1).topk(2, dim=-1)[0].sum(-1).topk(4, dim=-1)[1]
        allowed = torch.zeros(len(lg), 8, dtype=torch.bool).scatter_(1, groups, True)
        allowed = allowed.unsqueeze(-1).expand(-1, -1, experts // 8).reshape(len(lg), -1)
        return scores.masked_fill(~allowed, float("-inf")).topk(8, dim=-1)[1].sort(-1).values

    changed = (experts_of(logits) != experts_of(F.linear(hidden, w))).any(-1).float().mean().item()
    assert 0.0 <= changed < 0.2
