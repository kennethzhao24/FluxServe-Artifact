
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

"""The threshold decoder's step from one read of the logits.

``ThresholdParallelDecoder.batch_decode`` reads the fp32 logits of a block three times: ``argmax``, a
``softmax`` into a second tensor of the same size, and ``gather`` of the chosen token's probability. A decode
step needs two numbers per masked position, the most likely token and its probability, and both come out
of one pass that keeps the running maximum, its index and the normalizer (``metrics.block_stats.vocab_pass``;
the kernel follows sglang#18810, reading the logits in the head's dtype follows sglang#33161). Positions that
are not masked are not read at all.

The pass sums in another order than ``torch.softmax``, so its confidences differ from the reference in the
last bits (about 1e-7). The commit rule compares confidences with a threshold, and most forwards commit the
single most confident position, so a difference of that size could change which token is committed. To keep
every decision of the reference:

- a position is *near* when its confidence is within ``EPS`` of the row's decision value;
- for rows with a near position, the positions that can be the row's maximum are needed as well (the
  decision value is the maximum minus 1e-5 unless that exceeds the threshold);
- the confidences of up to ``EXACT_ROWS`` such positions are computed again by the reference expression
  (``softmax`` of the gathered rows, a few megabytes) and replace the pass's values.

With the true error far below ``EPS / 2``, every position that is not recomputed is on the same side of the
decision value in both computations, and the recomputed ones and the decision value are the reference's own.
The shapes are static and nothing is read on the host. More than ``EXACT_ROWS`` needed positions in one
forward are counted (``overflow``); the step is then still a valid decode, only not guaranteed to be the
reference's.

Temperature 0 only (with a temperature the token is drawn from noisy logits)."""

from __future__ import annotations

import math

import torch

from fluxserve.backend.metrics.block_stats import vocab_pass, vocab_pass_masked

def threshold_step_supported(decoder) -> bool:
    """``threshold_step`` is the threshold rule at temperature 0 in fp32; any other decoder keeps its own step."""
    from fluxserve.backend.execution.decoders.llada.threshold import ThresholdParallelDecoder

    return (type(decoder) is ThresholdParallelDecoder and math.isclose(float(decoder.temperature), 0.0)
            and not decoder.use_float64)


EPS = 4e-6
EXACT_ROWS = 16


@torch.no_grad()
def threshold_step(block, logits, mask_id: int, threshold: float, exact_rows: int = EXACT_ROWS, eps: float = EPS):
    """One decode step of the threshold rule on ``block`` [rows, L] (token ids, masks included) from ``logits``
    [rows, L, V] in any float dtype. Returns ``(new_block, vocab, overflow)``: the block after the commits,
    the result of ``vocab_pass`` (for the block statistics) and a 0-dim bool tensor."""
    return _decide(block, vocab_pass(block, logits, mask_id), mask_id, threshold, exact_rows, eps)


@torch.no_grad()
def masked_positions(masked, n: int):
    """The flat positions of the first ``n`` True entries of ``masked``, in order, without a host wait (``nonzero``
    reads the size of its result on the host): each True entry's rank from a cumulative sum, scattered into a
    buffer. The plan loop knows ``n`` already; entries past the true count read 0."""
    flat = masked.reshape(-1)
    size = flat.numel()
    rank = torch.cumsum(flat, 0) - 1
    out = torch.zeros(size + 1, dtype=torch.long, device=flat.device)
    out.scatter_(0, torch.where(flat, rank, torch.full_like(rank, size)), torch.arange(size, device=flat.device))
    return out[:n]


def threshold_step_masked(block, hidden, head, mask_id: int, threshold: float, exact_rows: int = EXACT_ROWS,
                          eps: float = EPS, min_rows: int = 2, n: int | None = None, mismatch=None):
    """``threshold_step`` with the vocabulary head applied to the masked positions only:
    ``hidden`` [>= rows, L, H] are the final hidden states of the forward, the block's rows first, and
    ``head`` maps [n, H] to
    logits [n, V]. A decode step reads no logits of a position that is not masked, and on average less than
    half of the positions of a forward are masked, so the product and the logits it writes shrink with them.

    The number of masked positions is the number of rows of the product, so the host reads it: one wait for
    the forward per step (``threshold_step`` reads nothing), unless the caller knows it (``n``: the plan loop reads
    it with the previous forward's done flags); the positions are then found on the
    device and the product has the same rows. ``mismatch``, a device integer, gets 1 added when ``n`` is not the
    block's count (the caller reads it at its next host read). Such a step decides nothing: with fewer rows than
    masked positions the positions left out would read no logits (confidence 1e30, token 0) and commit, so the
    block comes back unchanged and the caller's next count, taken from the device, is right again. Returns
    ``(new_block, vocab, overflow, n)`` with ``n`` that number; with n = 0 the head is not called.

    ``min_rows``: the head is never given fewer rows (other positions fill up; their logits are dropped). A
    matrix product can take another code path for very few rows and then give other last bits for the same
    row: with one row it does on the CPU, and on the GPU the sizes where it happens are found by measurement."""
    rows, length = block.shape
    masked = block == mask_id
    agree = None
    if n is None:
        index = masked.reshape(-1).nonzero().squeeze(1)
        n = int(index.numel())
    else:
        n = int(n)
        index = masked_positions(masked, n)
        agree = masked.sum() == n
        if mismatch is not None:
            mismatch += (~agree).long()
    if n == 0:                                      # nothing to decide: the forward only refreshed the KV
        vocab = vocab_pass_masked(masked, hidden.new_zeros((0, 1)), index)
        return block, vocab, torch.zeros((), dtype=torch.bool, device=block.device), 0
    flat = hidden.reshape(-1, hidden.shape[-1])     # the block's rows come first
    if n < min_rows:
        fill = torch.arange(min(int(min_rows), flat.shape[0]) - n, device=index.device)
        data = head(flat.index_select(0, torch.cat([index, fill])))[:n]
    else:
        data = head(flat.index_select(0, index))
    after, vocab, overflow = _decide(block, vocab_pass_masked(masked, data, index), mask_id, threshold, exact_rows, eps)
    if agree is not None:                           # a count the device disagrees with decides nothing (docstring)
        after = torch.where(agree, after, block)
    return after, vocab, overflow, n


def _decide(block, vocab, mask_id: int, threshold: float, exact_rows: int, eps: float):
    """The commit rule on the result of a vocabulary pass; see ``threshold_step``."""
    rows, length = block.shape
    masked, flat, _, s, _, arg = vocab
    x0 = arg.view(rows, length)
    live = masked & (x0 != mask_id)                 # a position that predicts the mask token stays masked
    conf = (1.0 / s.clamp_min(1e-30)).view(rows, length)
    neg_inf = torch.full_like(conf, float("-inf"))

    def decision(c):
        confidence = torch.where(live, c, neg_inf)
        top = confidence.max(dim=1).values
        return confidence, top, (top - 1e-5).clamp(-1000, threshold)

    confidence, top, level = decision(conf)
    near = live & ((confidence - level[:, None]).abs() <= eps)
    need = near | (near.any(dim=1, keepdim=True) & live & (confidence >= top[:, None] - eps))
    need = need.reshape(-1)
    k = min(int(exact_rows), rows * length)
    pick = torch.topk(need.to(torch.float32), k).indices
    exact = torch.softmax(flat.index_select(0, pick).float(), dim=-1).gather(1, arg.index_select(0, pick)[:, None])
    conf = conf.reshape(-1).scatter(0, pick, exact.squeeze(1)).view(rows, length)
    overflow = need.sum() > k

    confidence, _, level = decision(conf)
    transfer = (confidence >= level[:, None]) & masked
    return torch.where(transfer, x0, block), vocab, overflow
