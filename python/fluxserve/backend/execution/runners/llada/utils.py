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

import torch


class DecodeEditBudget:
    """Per-row state of a decode loop for LLaDA2.1 joint (editing) decoding. The block-synchronous loop makes one
    for each call; plans of a fixed number of forwards keep one per KV slot across plans (``plan_decode.PlanState``).

    Indexed by global seq_id, never by position within a sub-batch, so it
    survives CUDA-graph batch decomposition. ``post_steps`` counts mask-free
    iterations that still changed the block (T2T edits); once it reaches
    ``max_post_steps`` the row's T2T is disabled via ``allow_edit`` and the
    next iteration finishes the block with pre-update == post-update tokens,
    keeping the committed KV consistent with the final tokens.

    ``block_iters`` bounds the per-block iteration count
    (``block_length + max_post_steps + 1``); exceeding it means the decode
    loop is not converging and is reported instead of spinning forever. The
    stuck check reads GPU state, so it runs only every ``max_block_iters``
    calls to ``update`` — a per-call check would force a GPU->CPU sync on
    every decode iteration. Detection is therefore delayed by at most one
    check interval; a row can never exceed the budget without eventually
    tripping a periodic check, because a stuck row keeps the decode loop
    (and this counter) running. ``bounded = False`` leaves the bound to the
    caller: plans of a fixed number of forwards bound each row's block on the
    host and fail that row alone.
    """

    bounded = True

    def __init__(
        self,
        num_rows: int,
        max_post_steps: int,
        block_length: int,
        device,
        max_block_iters_override: int | None = None,
    ):
        self.max_post_steps = int(max_post_steps)
        self.block_length = int(block_length)
        self._max_block_iters_override = max_block_iters_override
        self.post_steps = torch.zeros(num_rows, dtype=torch.long, device=device)
        self.block_iters = torch.zeros(num_rows, dtype=torch.long, device=device)
        self._update_calls = 0

    @property
    def max_block_iters(self) -> int:
        # levenshtein_joint decoding is bounded by max_steps_per_block, not by
        # the mask count; the runner passes an override in that case.
        if self._max_block_iters_override is not None:
            return int(self._max_block_iters_override)
        return self.block_length + self.max_post_steps + 1

    def copy_rows(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        """Rows ``dst`` take the counters of rows ``src`` (a block that began in a lane goes on in its slot)."""
        self.post_steps.index_copy_(0, dst, self.post_steps.index_select(0, src))
        self.block_iters.index_copy_(0, dst, self.block_iters.index_select(0, src))

    def allow_edit(self, seq_ids: torch.Tensor) -> torch.Tensor:
        return self.post_steps[seq_ids] < self.max_post_steps

    def update(
        self,
        seq_ids: torch.Tensor,
        had_mask: torch.Tensor,
        changed: torch.Tensor,
        block_finished: torch.Tensor,
    ) -> None:
        # A finished row starts its next block from zero. torch.where, not the
        # rows picked by the mask (``seq_ids[block_finished]``), whose size the
        # host would have to wait for after every forward.
        post = self.post_steps[seq_ids] + ((~had_mask) & changed).long()
        iters = self.block_iters[seq_ids] + 1
        self.post_steps.index_copy_(0, seq_ids, torch.where(block_finished, 0, post))
        self.block_iters.index_copy_(0, seq_ids, torch.where(block_finished, 0, iters))
        # A row that finishes on the last budgeted iteration was reset above;
        # any row still counting at the full budget is genuinely stuck. The
        # check syncs the GPU, so run it only periodically (see class doc).
        self._update_calls += 1
        if self.bounded and self._update_calls % self.max_block_iters == 0:
            over = self.block_iters >= self.max_block_iters
            if bool(over.any()):
                stuck = torch.nonzero(over, as_tuple=True)[0]
                raise RuntimeError(
                    "decode block did not finish within "
                    f"block_length + max_post_steps + 1 = {self.max_block_iters} "
                    f"iterations for seq_ids {stuck.tolist()} "
                    f"(post_steps={self.post_steps[stuck].tolist()})."
                )


def align_exp2(x: torch.Tensor | int):
    if isinstance(x, torch.Tensor):
        assert x.ndim == 0
        x = int(x.item())
    assert x >= 0
    shift = 0 if x == 0 else x.bit_length()
    return 1 << shift


def gather_blocks(x: torch.Tensor, idx: torch.Tensor, block_length: int) -> torch.Tensor:
    offsets = torch.arange(block_length, device=x.device).unsqueeze(0)
    indices = idx.unsqueeze(1) + offsets
    return torch.gather(x, dim=1, index=indices)


def select_batch_sequences_by_mask_number(x, valid_flag, mask_id, batch_size):
    cand_idx = torch.nonzero(valid_flag, as_tuple=False).squeeze(1)
    _, sorted_order = torch.sort(
        -((x.data[cand_idx] == mask_id).sum(dim=1)),
        stable=True,
    )
    return cand_idx[sorted_order[:batch_size]]


def select_batch_sequences_by_order(x, valid_flag, mask_id, batch_size):
    del x, mask_id
    return torch.nonzero(valid_flag, as_tuple=True)[0][:batch_size]


select_prefilling_batch_sequences = select_batch_sequences_by_mask_number
select_decoding_batch_sequences = select_batch_sequences_by_mask_number


def generated_eos_hit(tokens, eos_ids, prompt_lengths, block_ends):
    """Scan only generated, committed positions; prompt EOS is ordinary context."""
    positions = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
    valid = positions < block_ends.unsqueeze(1)
    if prompt_lengths is not None:
        valid &= positions >= prompt_lengths.unsqueeze(1)
    hit = torch.zeros_like(tokens, dtype=torch.bool)
    for eos_id in eos_ids:
        hit |= tokens == eos_id
    return (hit & valid).any(dim=1)


def mask_vectors(tap, ids, mask_id: int):
    """Per row, the mean of the tapped residual stream (``LLaDA2Model.tap``: [rows * length, H] or
    [rows, length, H]) over the positions of ``ids`` [rows, length] that hold the mask token: [rows, H] in
    fp32, zeros for a row without masks. For a row at the first denoising step of its first block this is
    the request's mask vector (FLUX_TRACE_LAYERS ``block0_layers``)."""
    hidden = tap.reshape(ids.shape[0], ids.shape[1], -1).float()
    masked = ids == mask_id
    return (hidden * masked.unsqueeze(-1)).sum(1) / masked.sum(1, keepdim=True).clamp_min(1)

