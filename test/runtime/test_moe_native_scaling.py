"""CPU tests: the torch-native MoE paths apply routed_scaling_factor as the CUDA runners do.

LLaDA2's experts are summed with the router weights times routed_scaling_factor (2.5); the Triton runner and
the NVFP4 experts apply it in their combine, and the native paths, which every MoE layer takes without CUDA,
must too.
"""

from types import SimpleNamespace

import torch

from fluxserve.backend.layers.moe.fused_moe_native import fused_moe_forward_native, moe_forward_native
from fluxserve.backend.layers.moe.moe_runner import MoeRunnerConfig
from fluxserve.backend.layers.moe.topk import StandardTopKOutput


def _case(factor):
    torch.manual_seed(0)
    experts, hidden, inter, tokens, top_k = 4, 8, 6, 5, 2
    layer = SimpleNamespace(w13_weight=torch.randn(experts, 2 * inter, hidden),
                            w2_weight=torch.randn(experts, hidden, inter))
    config = MoeRunnerConfig(activation="silu", routed_scaling_factor=factor)
    layer.moe_runner_config = config
    x = torch.randn(tokens, hidden)
    ids = torch.tensor([[0, 1], [2, 3], [1, 2], [3, 0], [0, 2]])
    weights = torch.softmax(torch.randn(tokens, top_k), -1)
    return layer, config, x, StandardTopKOutput(weights, ids, torch.zeros(tokens, experts))


def test_both_native_paths_scale_the_combine():
    for factor in (None, 1.0, 2.5):
        layer, config, x, topk = _case(factor)
        scale = 1.0 if factor is None else factor
        base_layer, base_config, _, _ = _case(None)
        sorted_out = moe_forward_native(layer, x, topk, config)
        torch.testing.assert_close(sorted_out, scale * moe_forward_native(base_layer, x, topk, base_config))
        einsum_out = fused_moe_forward_native(layer, (x, topk))
        torch.testing.assert_close(einsum_out, scale * fused_moe_forward_native(base_layer, (x, topk)))
        torch.testing.assert_close(einsum_out, sorted_out, rtol=1e-4, atol=1e-4)
