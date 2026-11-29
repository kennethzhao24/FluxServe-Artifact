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

"""Forced block plans (the synthetic benchmark, ``fluxserve bench_synthetic``).

A request may carry ``block_steps``: the forwards each of its blocks takes, counted as the block statistics count them
(the forwards that commit tokens and the one that finds the block converged, whose KV the commit refreshes). With
random weights the model's own decisions mean nothing, so for such a request the decoder's commits are replaced: in
forward k (from 0) of a block planned for n forwards, the first floor(m / (n - 1 - k)) of its m masked positions are
committed, and all that remain in forward n - 2, so forward n - 1 finds the block converged (n is at least 2; the
threshold rule commits at least one position a forward, so a real block takes at most L + 1). Committed positions
take ``FILLER_TOKEN``, which is neither the mask nor an EOS token of LLaDA2 (a request with a plan ignores EOS anyway).
Every forward costs what it costs with the model's own commits: the rows, the positions and the KV are the same.

The plan lives with the plan state (``plan_decode.PlanState``), one row per KV slot: ``forced_steps`` [slots, cap]
(0: no plan), the slot's current block ``forced_block`` and the forwards spent in it ``forced_iter``. A request that
takes a slot loads its plan from its next block (``RequestState.current_decode_block``); a block that is decoded again
after its row was lost starts over, as its tokens do. Rows without a plan keep the decoder's commits."""

from __future__ import annotations

import torch

FILLER_TOKEN = 100


def has_forced_rows(ps) -> bool:
    return ps is not None and bool(getattr(ps, "forced_slots", None))


@torch.no_grad()
def forced_commit(ps, seq_ids, block, after, mask_id: int, filler: int = FILLER_TOKEN):
    """``after`` (the decoder's block after this forward's commits, [rows, L]) with the rows of ``seq_ids`` that carry a
    block plan replaced by the plan's commits on ``block`` (the block before the forward). No host read."""
    if not has_forced_rows(ps):
        return after
    seq_ids = seq_ids.to(ps.forced_block.device)
    index = ps.forced_block.index_select(0, seq_ids).clamp(max=ps.forced_cap - 1)
    target = ps.forced_steps.index_select(0, seq_ids).gather(1, index[:, None]).squeeze(1).long()
    on = target > 0
    masked = block == mask_id
    count = masked.sum(dim=1)
    left = (target.clamp(min=2) - 1 - ps.forced_iter.index_select(0, seq_ids)).clamp(min=1)
    take = torch.where(left <= 1, count, torch.div(count, left, rounding_mode="floor"))
    rank = masked.long().cumsum(dim=1) - 1
    commit = masked & (rank < take[:, None])
    forced = torch.where(commit, torch.full_like(block, int(filler)), block)
    return torch.where(on[:, None], forced, after)


@torch.no_grad()
def forced_advance(ps, seq_ids, finished) -> None:
    """After the forward: a row's forwards in its block, or its next block when the block finished."""
    if not has_forced_rows(ps):
        return
    seq_ids = seq_ids.to(ps.forced_block.device)
    finished = finished.to(ps.forced_block.device)
    spent = ps.forced_iter.index_select(0, seq_ids)
    ps.forced_iter.index_copy_(0, seq_ids, torch.where(finished, torch.zeros_like(spent), spent + 1))
    ps.forced_block.index_copy_(0, seq_ids, ps.forced_block.index_select(0, seq_ids) + finished.long())


def validate_block_steps(steps, block_length: int) -> list[int]:
    """A request's ``block_steps`` as a list of ints in [2, block_length + 1]; ValueError otherwise."""
    if not isinstance(steps, (list, tuple)) or not steps:
        raise ValueError("block_steps must be a non-empty list of integers")
    out = []
    for s in steps:
        if isinstance(s, bool) or not isinstance(s, int):
            raise ValueError(f"block_steps must hold integers, got {s!r}")
        if not 2 <= s <= int(block_length) + 1:
            raise ValueError(f"each of block_steps must be in [2, {int(block_length) + 1}] (the forwards of a block "
                             f"of {int(block_length)} positions, its converged forward included), got {s}")
        out.append(int(s))
    return out


def planned_new_tokens(prompt_len: int, blocks: int, block_length: int) -> int:
    """The completion tokens of ``blocks`` blocks after a prompt of ``prompt_len`` tokens: the first block starts at the
    prompt's last whole block (LLaDA folds the prompt's unaligned tail into it), so it adds L - (prompt_len mod L)."""
    L = int(block_length)
    return (L - int(prompt_len) % L) + (int(blocks) - 1) * L
