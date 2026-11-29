"""CPU tests of the LLaDA2 loader on a two-layer model with the checkpoint's own tensor names.

The state dict has every tensor name pattern of the LLaDA2.0 / 2.2-mini checkpoints (a dense layer, then an MoE
layer with routed experts, shared experts, a gate and its expert bias) at small sizes. The loader must load every
parameter, keep the float32 set in float32, and refuse a checkpoint that leaves a parameter without a tensor.
Skipped without the LLaDA2.0-mini config (set FLUXSERVE_LLADA20_DIR to its snapshot).
"""

import os
import re

import pytest
import torch

from test_llada2_router_fp32 import _llada20_snapshot


@pytest.fixture(scope="module")
def tiny():
    snapshot = _llada20_snapshot()
    if snapshot is None or not os.path.isfile(os.path.join(snapshot, "config.json")):
        pytest.skip("LLaDA2.0-mini's config is not cached")
    from transformers import AutoConfig

    from fluxserve.backend import distributed
    from fluxserve.backend.layers.dp_attention import initialize_dp_attention
    from fluxserve.backend.layers.moe.utils import initialize_moe_config
    from fluxserve.backend.utils.server_args import ServerArgs

    cfg = AutoConfig.from_pretrained(snapshot, trust_remote_code=True)
    for key, value in dict(num_hidden_layers=2, hidden_size=64, intermediate_size=64, moe_intermediate_size=32,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=128, num_experts=16,
                           num_experts_per_tok=2, n_group=4, topk_group=2).items():
        setattr(cfg, key, value)
    distributed.initialize_model_parallel(1, 1, 1, backend="gloo")
    args = ServerArgs()
    initialize_dp_attention(server_args=args, model_config=cfg)
    initialize_moe_config(args)
    return cfg


def _model(cfg):
    from fluxserve.backend.models.llada2 import LLaDA2LLM

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        return LLaDA2LLM(cfg)
    finally:
        torch.set_default_dtype(old)


def _checkpoint(cfg):
    torch.manual_seed(0)
    H, I, MI, E = cfg.hidden_size, cfg.intermediate_size, cfg.moe_intermediate_size, cfg.num_experts
    heads, kv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    shared = MI * cfg.num_shared_experts
    sd = {"model.word_embeddings.weight": torch.randn(cfg.vocab_size, H), "lm_head.weight": torch.randn(cfg.vocab_size, H),
          "model.norm.weight": torch.ones(H)}
    for layer in range(cfg.num_hidden_layers):
        p = f"model.layers.{layer}."
        sd.update({p + "attention.query_key_value.weight": torch.randn((heads + 2 * kv) * d, H),
                   p + "attention.dense.weight": torch.randn(H, heads * d),
                   p + "attention.query_layernorm.weight": torch.ones(d), p + "attention.key_layernorm.weight": torch.ones(d),
                   p + "input_layernorm.weight": torch.ones(H), p + "post_attention_layernorm.weight": torch.ones(H)})
        if layer < cfg.first_k_dense_replace:
            sd.update({p + "mlp.gate_proj.weight": torch.randn(I, H), p + "mlp.up_proj.weight": torch.randn(I, H),
                       p + "mlp.down_proj.weight": torch.randn(H, I)})
            continue
        for e in range(E):
            sd.update({p + f"mlp.experts.{e}.gate_proj.weight": torch.randn(MI, H),
                       p + f"mlp.experts.{e}.up_proj.weight": torch.randn(MI, H),
                       p + f"mlp.experts.{e}.down_proj.weight": torch.randn(H, MI)})
        sd.update({p + "mlp.gate.weight": torch.randn(E, H), p + "mlp.gate.expert_bias": torch.randn(E) * 0.1,
                   p + "mlp.shared_experts.gate_proj.weight": torch.randn(shared, H),
                   p + "mlp.shared_experts.up_proj.weight": torch.randn(shared, H),
                   p + "mlp.shared_experts.down_proj.weight": torch.randn(H, shared)})
    return {k: v.to(torch.bfloat16) for k, v in sd.items()}


def _load(cfg, model, sd):
    from fluxserve.backend.model_loader.loader import DefaultModelLoader
    from fluxserve.backend.model_loader.weight_utils import load_expert_mappings

    maps = load_expert_mappings(config=cfg, expert_map_path="", ep_rank=0, ep_size=1)
    DefaultModelLoader()._update_state_dict_for_fusemoe(model, sd, cfg.num_hidden_layers, torch.bfloat16,
                                                       maps.per_gpu_expert_mapping, maps.per_gpu_inverse_mapping, "cpu")


def test_every_parameter_is_loaded_and_the_float32_set_stays_float32(tiny):
    model, sd = _model(tiny), _checkpoint(tiny)
    _load(tiny, model, sd)
    fp32 = {re.sub(r"\.\d+\.", ".N.", name) for name, p in model.named_parameters() if p.dtype == torch.float32}
    assert fp32 == {"model.layers.N.input_layernorm.weight", "model.layers.N.post_attention_layernorm.weight",
                    "model.layers.N.attention.query_layernorm.weight", "model.layers.N.attention.key_layernorm.weight",
                    "model.layers.N.mlp.correction_bias", "model.layers.N.mlp.gate.weight"}
    gate = model.model.layers[1].mlp.gate.weight
    assert torch.equal(gate, sd["model.layers.1.mlp.gate.weight"].float())
    assert all(p.dtype in (torch.float32, torch.bfloat16) for p in model.parameters())


def test_a_parameter_without_a_tensor_is_refused(tiny):
    model, sd = _model(tiny), _checkpoint(tiny)
    del sd["model.layers.1.attention.dense.weight"]
    with pytest.raises(ValueError, match="no tensor for 1 parameters"):
        _load(tiny, model, sd)


def test_an_empty_batch_returns_what_the_layer_returns(tiny):
    # DP-attention idle batches: the attention returns its (output, presents) pair, and a single-rank MLP skips
    # its projections
    model = _model(tiny)
    empty = torch.empty(0, 4, tiny.hidden_size, dtype=torch.bfloat16)
    out, presents = model.model.layers[0].attention(torch.empty(0, 4, dtype=torch.long), empty, use_cache=True)
    assert out.shape[0] == 0 and presents == (None, None)
    assert model.model.layers[0].mlp(empty) is empty
