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
    Nemotron runner helpers: the row states, the per-request block state and the paged attention metadata
    of the runner's forwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from fluxserve.backend.execution.runners.nemotron.block_diffusion import BlockStats
from fluxserve.backend.layers.attention.metadata import PagedAttentionMetadata

DENOISE = "denoise"
COMMIT = "commit"
DONE = "done"


def terminal_block(tokens, mask_id: int, eos_ids) -> bool:
    """``NemotronThresholdDecoder.eos_is_terminal`` on a host block: an EOS, and nothing masked before the first."""
    for token in tokens:
        if token in eos_ids:
            return True
        if token == mask_id:
            return False
    return False


def build_nemotron_paged_metadata(
    *,
    phase: str,
    q_offsets: torch.Tensor,
    q_lens: torch.Tensor,
    page_table: torch.Tensor,
    max_input_len: int,
    block_length: int,
    page_size: int,
    causal: bool,
    row_causal=None,
    num_splits: int = 1,
) -> PagedAttentionMetadata:
    """One varlen task per request, rather than one per block.

    ``build_block_diffusion_paged_metadata`` decomposes each request into
    block-sized virtual sequences, which is how LLaDA gets block-causal
    semantics out of a non-causal kernel call. It therefore requires
    block-aligned query offsets and lengths.

    Neither holds here. A Nemotron block starts at the prompt length, which is
    an arbitrary number, and the causal prefill covers the whole prompt rather
    than a whole number of blocks. The decomposition is also unnecessary:
    ``causal`` gives token-level causality inside one task directly, and a
    single non-causal task over prefix-plus-block is exactly the denoising
    attention pattern. So Nemotron builds one task per request and lets the
    kernel flag carry the semantics.

    ``row_causal`` (one flag per request) mixes the two in one forward: plans
    of a fixed number of forwards commit some rows' blocks while the others
    denoise (``PagedAttentionMetadata.row_causal``; FA4 only).

    ``num_splits`` > 1 splits each task's KV in FA4 (SplitKV, --fa4-split-kv-min-len).
    """
    if q_offsets.ndim != 1 or q_lens.ndim != 1:
        raise ValueError("q_offsets and q_lens must be one-dimensional")
    if q_offsets.numel() != q_lens.numel():
        raise ValueError("q_offsets and q_lens must contain one value per request")
    if page_size % 16:
        raise ValueError(f"paged FA4 requires page_size % 16 == 0, got {page_size}")
    batch_size = int(q_lens.numel())
    if page_table.ndim != 2 or page_table.shape[0] != batch_size:
        raise ValueError(
            "page_table must have one row per request, got "
            f"{tuple(page_table.shape)} for batch_size={batch_size}"
        )

    q_lens_cpu = tuple(int(value) for value in q_lens.detach().cpu().tolist())
    q_offsets_cpu = tuple(int(value) for value in q_offsets.detach().cpu().tolist())
    if any(length <= 0 for length in q_lens_cpu):
        raise ValueError(f"query lengths must be positive, got {q_lens_cpu}")
    if any(length > max_input_len for length in q_lens_cpu):
        raise ValueError(
            f"query length exceeds max_input_len={max_input_len}: {q_lens_cpu}"
        )
    if any(offset < 0 for offset in q_offsets_cpu):
        raise ValueError(f"query offsets must be non-negative: {q_offsets_cpu}")

    device = page_table.device
    selected = page_table.to(device=device, dtype=torch.int32).contiguous()
    q_indices: list[int] = []
    qo_values = [0]
    kv_lens: list[int] = []
    slot_parts: list[torch.Tensor] = []

    for row, (offset, length) in enumerate(zip(q_offsets_cpu, q_lens_cpu, strict=True)):
        kv_len = offset + length
        required_pages = (kv_len + page_size - 1) // page_size
        if required_pages > selected.shape[1]:
            raise ValueError(
                f"request {row} needs {required_pages} pages for kv_len={kv_len}, "
                f"but page_table has {selected.shape[1]} columns"
            )
        if torch.any(selected[row, :required_pages] < 0):
            raise ValueError(f"request {row} contains an invalid negative page id")
        positions = torch.arange(offset, kv_len, device=device, dtype=torch.long)
        physical = selected[row, positions // page_size].long()
        slot_parts.append(physical * page_size + positions % page_size)
        q_indices.extend(range(row * max_input_len, row * max_input_len + length))
        qo_values.append(qo_values[-1] + length)
        kv_lens.append(kv_len)

    max_pages = (max(kv_lens) + page_size - 1) // page_size
    return PagedAttentionMetadata(
        phase="prefill" if phase == "prefill" else "decode",
        batch_size=batch_size,
        max_input_len=int(max_input_len),
        block_length=int(block_length),
        page_size=int(page_size),
        q_lens_cpu=q_lens_cpu,
        q_offsets_cpu=q_offsets_cpu,
        q_token_indices=torch.tensor(q_indices, device=device, dtype=torch.long),
        qo_indptr=torch.tensor(qo_values, device=device, dtype=torch.int32),
        kv_lens=torch.tensor(kv_lens, device=device, dtype=torch.int32),
        page_table=selected[:, :max_pages].contiguous(),
        slot_mapping=torch.cat(slot_parts).contiguous(),
        max_q_len=max(q_lens_cpu),
        max_kv_len=max(kv_lens),
        causal=bool(causal),
        row_causal=(
            None if row_causal is None
            else torch.as_tensor(row_causal, dtype=torch.bool).to(device)
        ),
        num_splits=int(num_splits),
    )


@dataclass
class RowState:
    """Per-request block state. Nothing here is shared across rows."""

    index: int
    seq_id: int
    prompt_length: int
    generation_length: int
    padded_generation: int
    prefix_length: int
    block_budget: int
    block: torch.Tensor
    seed: int
    state: str = DENOISE
    denoise_steps: int = 0
    terminal: bool = False
    emitted: list = None
    stats: BlockStats = None
    sampling: object = None
    stop_on_eos: bool = True
    # Per-step statistics of the open block, kept when a request policy or the decode trace needs them
    # (online path): one record per denoising forward and one for the commit forward, in the decode
    # trace's format. A committed block leaves them in ``block_records`` and its (forwards, features)
    # in ``block_stats``.
    records: list | None = None
    block_records: list | None = None
    block_stats: tuple | None = None
    # The request's first output block (its first denoising forward yields the request policy's mask vector)
    # and that vector, [hidden] float32 on the host.
    first_block: bool = False
    mask_vector: object = None
    # The open block's masked positions as the host last read them (--decode-head-masked: the plan's head product has
    # that many rows of a greedy row, known without a wait); None until counted
    masked_count: int | None = None

    def __post_init__(self):
        if self.emitted is None:
            self.emitted = []
        if self.stats is None:
            self.stats = BlockStats()


__all__ = [
    "COMMIT",
    "DENOISE",
    "DONE",
    "RowState",
    "build_nemotron_paged_metadata",
]
