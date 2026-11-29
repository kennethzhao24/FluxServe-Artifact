"""CPU tests for the expert router's top-k selection (layers/moe/topk.py)."""

import pytest
import torch

from fluxserve.backend.layers.moe.topk import TopK, TopKOutputChecker


def test_plain_top_k_refuses_an_expert_bias():
    # an expert bias belongs to sigmoid scoring with grouped top-k (LLaDA2.0 / 2.1) or a custom routing function
    # (LLaDA2.2's block routing); plain softmax top-k would route without it
    with pytest.raises(NotImplementedError, match="expert bias"):
        TopK(top_k=2, correction_bias=torch.zeros(4))
    TopK(top_k=2, use_grouped_topk=True, num_expert_group=2, topk_group=1, correction_bias=torch.zeros(4))
    TopK(top_k=2, correction_bias=torch.zeros(4), custom_routing_function=lambda **kw: None)


def test_plain_top_k_is_softmax_top_k():
    torch.manual_seed(0)
    logits = torch.randn(6, 8)
    out = TopK(top_k=3, renormalize=True)(torch.zeros(6, 4), logits)
    assert TopKOutputChecker.format_is_standard(out)
    probs = torch.softmax(logits, -1)
    weights, ids = probs.topk(3, -1)
    assert torch.equal(out.topk_ids.long(), ids)
    torch.testing.assert_close(out.topk_weights, weights / weights.sum(-1, keepdim=True))
