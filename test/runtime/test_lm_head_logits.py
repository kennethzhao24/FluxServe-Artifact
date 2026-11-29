"""CPU test of the LM-head logits helper the LLaDA, Nemotron, I-DLM and Diffusion-Gemma models share."""

from types import SimpleNamespace

import torch

from fluxserve.backend.layers.vocab_parallel_embedding import lm_head_full_index, lm_head_logits


def test_one_rank_logits_in_the_heads_dtype_with_and_without_out():
    torch.manual_seed(0)
    head = SimpleNamespace(weight=torch.randn(12, 8).to(torch.bfloat16),          # 12 rows: 10 tokens and 2 pads
                           get_sharded_to_full_mapping=lambda: None)
    hidden = torch.randn(2, 3, 8)
    expected = torch.matmul(hidden.to(torch.bfloat16), head.weight.T)[..., :10]
    logits = lm_head_logits(head, hidden, 10)
    assert logits.dtype == torch.bfloat16 and torch.equal(logits, expected)
    out = torch.empty(2, 3, 12, dtype=torch.bfloat16)
    written = lm_head_logits(head, hidden, 10, out=out)
    assert written.data_ptr() == out.data_ptr() and torch.equal(written, expected)
    assert lm_head_full_index(head, torch.device("cpu"), None) is None
