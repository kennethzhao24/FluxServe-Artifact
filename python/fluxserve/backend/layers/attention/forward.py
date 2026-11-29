# Copyright (c) 2026 FLUX-OSS

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
    Attention forward path.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any, Optional

import torch

from fluxserve.backend.execution.forward_batch_info import ForwardBatch
from fluxserve.backend.layers.attention.base import (
    AttentionForwardConfig,
    DenseAttention,
)
from fluxserve.backend.layers.attention.flashinfer import (
    FlashInferPagedAttention,
    FlashInferPagedPrefillAttention,
    FlashInferRaggedAttention,
    FlashInferRaggedPrefillAttention,
)
from fluxserve.backend.layers.attention.fa4 import FA4PagedAttention
from fluxserve.backend.layers.attention.nemotron_flashinfer import FlashInferTokenPagedAttention


# A paged layer's presents: its K and V live in the paged cache
_PAGED_PRESENTS = (None, None)


class AttentionForward:
    """Routes one attention call to a paged kernel, ragged FlashInfer or dense attention.

    The paged paths write K and V into the paged cache, and nothing reads K and V back from the forward: they
    return the placeholder ``(None, None)`` as their layer's presents when ``use_cache`` is set (the shape the
    fused qkv paths return), so that a forward does not keep every layer's K and V alive until it ends (about
    1 GiB at an 8,192-token LLaDA prefill). The dense paths return the K and V that their cache is made of.
    """

    def __init__(self, config: AttentionForwardConfig):
        self.config = config

    # Each layer builds an adapter at its first use: a model serves through one or two of them (Diffusion-Gemma's
    # layers only the dense one, on the offline path)
    @cached_property
    def dense(self):
        return DenseAttention(self.config)

    @cached_property
    def fa4_paged(self):
        return FA4PagedAttention(self.config)

    @cached_property
    def flashinfer_token_paged(self):
        return FlashInferTokenPagedAttention(self.config)

    @cached_property
    def flashinfer_ragged_prefill(self):
        return FlashInferRaggedPrefillAttention(self.config)

    @cached_property
    def flashinfer_paged_prefill(self):
        return FlashInferPagedPrefillAttention(self.config)

    @cached_property
    def flashinfer_paged(self):
        return FlashInferPagedAttention(self.config)

    @cached_property
    def flashinfer_ragged(self):
        return FlashInferRaggedAttention(self.config)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        past_key_values: Any = None,
        use_cache: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        metadata = getattr(forward_batch, "paged_attention_metadata", None)
        if metadata is not None and metadata.backend == "flashinfer":
            if not self.flashinfer_token_paged.can_run(
                q, k, v, past_key_values, attention_mask, forward_batch
            ):
                raise RuntimeError("FlashInfer token paged attention was requested but cannot run.")
            return (
                self.flashinfer_token_paged.forward(q, k, v, past_key_values, metadata),
                _PAGED_PRESENTS if use_cache else None,
            )
        if self.fa4_paged.can_run(
            q,
            k,
            v,
            past_key_values,
            attention_mask,
            forward_batch,
        ):
            present_key_values = _PAGED_PRESENTS if use_cache else None
            return (
                self.fa4_paged.forward(
                    q,
                    k,
                    v,
                    past_key_values,
                    forward_batch.paged_attention_metadata,
                ),
                present_key_values,
            )
        if (
            forward_batch is not None
            and getattr(forward_batch, "paged_attention_metadata", None) is not None
        ):
            raise RuntimeError("FA4 paged attention was requested but cannot run.")

        if self.flashinfer_paged_prefill.can_run(
            q,
            k,
            past_key_values,
            attention_mask,
            forward_batch,
        ):
            present_key_values = _PAGED_PRESENTS if use_cache else None
            return (
                self.flashinfer_paged_prefill.forward(
                    q,
                    k,
                    v,
                    past_key_values,
                    forward_batch,
                ),
                present_key_values,
            )
        if (
            forward_batch is not None
            and getattr(forward_batch, "use_flashinfer_paged_prefill", False)
        ):
            raise RuntimeError(
                "FlashInfer paged prefill was requested but cannot run."
            )

        if self.flashinfer_ragged_prefill.can_run(q, k, attention_mask, forward_batch):
            present_key_values = (k, v) if use_cache else None
            return (
                self.flashinfer_ragged_prefill.forward(q, k, v, forward_batch),
                present_key_values,
            )
        if (
            forward_batch is not None
            and getattr(forward_batch, "use_flashinfer_prefill", False)
        ):
            raise RuntimeError(
                "FlashInfer ragged prefill was requested but cannot run."
            )

        if self.flashinfer_paged.can_run(q, past_key_values, attention_mask, forward_batch):
            present_key_values = _PAGED_PRESENTS if use_cache else None
            return (
                self.flashinfer_paged.forward(q, k, v, past_key_values, forward_batch),
                present_key_values,
            )
        if (
            forward_batch is not None
            and getattr(forward_batch, "use_flashinfer_paged_decode", False)
        ):
            raise RuntimeError("FlashInfer paged decode was requested but cannot run.")

        k, v = self.dense.splice_cache(k, v, past_key_values)
        present_key_values = (k, v) if use_cache else None

        if self.flashinfer_ragged.can_run(
            q,
            k,
            past_key_values,
            attention_mask,
            forward_batch,
        ):
            return (
                self.flashinfer_ragged.forward(q, k, v, forward_batch),
                present_key_values,
            )

        return self.dense.forward(q, k, v, attention_mask), present_key_values
