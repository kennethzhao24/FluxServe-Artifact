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

"""The editing decoders' steps from one read of the logits (``--decode-fused-vocab``).

LLaDA2.1's joint threshold (``joint_threshold_graph_step``) and LLaDA2.2's Levenshtein joint
(``levenshtein_graph_step``) run inside the decode graph on the head's logits copied to fp32, and read [rows, L, V]
three (2.1) to seven (2.2) times: ``argmax``, a ``softmax`` into a second tensor of that size, ``gather``, and for 2.2
two more ``argmax`` with a ``scatter`` and its restore. The block statistics read the logits once more. At 128 rows of
64 positions and 157,184 tokens that is 5 GB per read. Every number the steps take from the vocabulary comes out of one
pass per position (``joint_vocab_pass``), with the mask token's column at -inf as the reference sets it:

- the largest logit, s = sum exp(l - max) and t = sum exp(l - max) * l (the online softmax of
  ``block_stats._vocab_pass_kernel``; ``fused_step.py`` does the same for LLaDA2.0's threshold step);
- the first three indices in the order (logit descending, index ascending), the order ``argmax`` breaks ties in.

From them: x0 = argmax = top[0] and its probability 1 / s; 2.2's top2 (argmax with top1 removed) = top[1]; 2.2's
alt_x0 (argmax with DELETE and SPLIT removed) = the first of top[0..2] that is neither; and the block statistics
(``block_stats.stats_from_pass``), so the decode graph no longer returns the logits.

The pass sums in another order than ``torch.softmax``, so 1 / s differs from the reference in the last bits (about
1e-7). As in ``fused_step.py``, every comparison a step makes with a confidence keeps the reference's outcome: a
position within ``EPS`` of a decision boundary (a threshold, 2.1's decision level and the row maximum that sets it,
2.2's rank cut of the schedule floor, a near tie among the positions 2.2's anti-loop escape can pick) gets its
confidence from the reference expression (``softmax`` of its gathered row in fp32 with the mask column at -inf), up to
``EXACT_ROWS`` positions per forward and round. More are counted (``overflow``); the step is then still a valid decode,
only not guaranteed to be the reference's. Shapes are static and nothing is read on the host.

Positions no decision reads are not read: prompt positions; for 2.1 the unmasked positions of a row whose edit budget is
spent; for 2.2 every position of a finalized row (padding rows included)."""

from __future__ import annotations

import torch

from fluxserve.backend.metrics.block_stats import _MIN_LOGIT, _row_stats

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments use the torch path
    triton = None

EPS = 4e-6
EXACT_ROWS = 16
TOP = 3
BLOCK_V = 2048

if triton is not None:

    @triton.jit
    def _joint_vocab_kernel(logits_ptr, row_stride, active_ptr, out_ptr, top_ptr, V, mask_id, BLOCK_V: tl.constexpr):
        # block_stats._vocab_pass_kernel with the mask token's column skipped and a top-3 per lane; the lanes' lists
        # are merged at the end in the order (logit descending, index ascending).
        pid = tl.program_id(0).to(tl.int64)
        active = tl.load(active_ptr + pid) != 0
        span = tl.where(active, V, 0)               # positions no decision reads skip the vocab loop
        row = logits_ptr + pid * row_stride
        lanes = tl.arange(0, BLOCK_V)
        m = tl.full((BLOCK_V,), float("-inf"), tl.float32)
        s = tl.zeros((BLOCK_V,), tl.float32)
        t = tl.zeros((BLOCK_V,), tl.float32)
        v1 = tl.full((BLOCK_V,), float("-inf"), tl.float32)
        v2 = tl.full((BLOCK_V,), float("-inf"), tl.float32)
        v3 = tl.full((BLOCK_V,), float("-inf"), tl.float32)
        i1 = tl.zeros((BLOCK_V,), tl.int32)
        i2 = tl.zeros((BLOCK_V,), tl.int32)
        i3 = tl.zeros((BLOCK_V,), tl.int32)
        for start in range(0, span, BLOCK_V):
            offs = start + lanes
            valid = offs < span
            x = tl.load(row + offs, mask=valid, other=float("-inf")).to(tl.float32)
            x = tl.where(offs == mask_id, float("-inf"), x)
            # a lane sees its indices in increasing order, so "strictly greater" keeps the earlier index first
            gt1 = x > v1
            gt2 = x > v2
            gt3 = x > v3
            v3 = tl.where(gt2, v2, tl.where(gt3, x, v3))
            i3 = tl.where(gt2, i2, tl.where(gt3, offs, i3))
            v2 = tl.where(gt1, v1, tl.where(gt2, x, v2))
            i2 = tl.where(gt1, i1, tl.where(gt2, offs, i2))
            v1 = tl.where(gt1, x, v1)
            i1 = tl.where(gt1, offs, i1)
            m_new = tl.maximum(m, x)
            live = m_new > float("-inf")
            scale = tl.where(live, tl.exp(m - m_new), 0.0)
            fin = valid & (x > float("-inf"))
            e = tl.where(fin, tl.exp(x - m_new), 0.0)
            s = s * scale + e
            t = t * scale + e * tl.where(fin, x, 0.0)
            m = m_new
        big = tl.max(m, axis=0)
        f = tl.where(m > float("-inf"), tl.exp(m - big), 0.0)
        tl.store(out_ptr + pid * 3, big)
        tl.store(out_ptr + pid * 3 + 1, tl.sum(s * f, axis=0))
        tl.store(out_ptr + pid * 3 + 2, tl.sum(t * f, axis=0))
        # first: the largest head over the lanes, the smallest index among equal heads; its lane moves up its list
        b = tl.max(v1, axis=0)
        j = tl.min(tl.where(v1 == b, i1, V), axis=0)
        tl.store(top_ptr + pid * 3, j)
        hit = (v1 == b) & (i1 == j)
        v1 = tl.where(hit, v2, v1)
        i1 = tl.where(hit, i2, i1)
        v2 = tl.where(hit, v3, v2)
        i2 = tl.where(hit, i3, i2)
        b = tl.max(v1, axis=0)
        j = tl.min(tl.where(v1 == b, i1, V), axis=0)
        tl.store(top_ptr + pid * 3 + 1, j)
        hit = (v1 == b) & (i1 == j)
        v1 = tl.where(hit, v2, v1)
        i1 = tl.where(hit, i2, i1)
        b = tl.max(v1, axis=0)
        j = tl.min(tl.where(v1 == b, i1, V), axis=0)
        tl.store(top_ptr + pid * 3 + 2, j)


@torch.no_grad()
def joint_vocab_pass(flat, active, mask_id: int):
    """One read of ``flat`` [n, V] (any float dtype) for the positions where ``active`` [n] is set.

    Returns ``(big, s, t, top)``: per position the largest logit, s = sum exp(l - big), t = sum exp(l - big) * l (all
    float32) and ``top`` [n, 3] (int64), the first three indices by (logit descending, index ascending), all with the
    column ``mask_id`` at -inf. Inactive positions are not read: big = -inf, s = t = 0, top = 0."""
    n = flat.shape[0]
    if flat.is_cuda and triton is not None:
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        out = torch.zeros(n, 3, dtype=torch.float32, device=flat.device)
        top = torch.zeros(n, TOP, dtype=torch.int32, device=flat.device)
        if n:
            _joint_vocab_kernel[(n,)](flat, flat.stride(0), active.to(torch.int32), out, top, flat.shape[-1],
                                      int(mask_id), BLOCK_V=BLOCK_V, num_warps=8)
        big, s, t = out.unbind(-1)
        return big, s, t, top.long()
    return joint_vocab_torch(flat, active, mask_id)


def joint_vocab_torch(flat, active, mask_id: int, chunk: int = 256):
    """The float32 torch path (CPU, and the reference of the kernel's tests)."""
    n = flat.shape[0]
    big = torch.full((n,), float("-inf"), dtype=torch.float32, device=flat.device)
    s = torch.zeros(n, dtype=torch.float32, device=flat.device)
    t = torch.zeros(n, dtype=torch.float32, device=flat.device)
    top = torch.zeros(n, TOP, dtype=torch.long, device=flat.device)
    for lo in range(0, n, chunk):
        sel = active[lo : lo + chunk]
        lf = flat[lo : lo + chunk].float().clone()
        lf[:, mask_id] = float("-inf")
        m = lf.max(dim=-1).values
        e = torch.exp(lf - m[:, None])
        idx = []
        work = lf.clone()
        for _ in range(TOP):                        # argmax takes the first index of the maximum
            i = work.argmax(dim=-1)
            idx.append(i)
            work.scatter_(1, i[:, None], float("-inf"))
        big[lo : lo + chunk] = torch.where(sel, m, big[lo : lo + chunk])
        s[lo : lo + chunk] = torch.where(sel, e.sum(dim=-1), 0.0)
        t[lo : lo + chunk] = torch.where(sel, (e * lf.clamp_min(_MIN_LOGIT)).sum(dim=-1), 0.0)
        top[lo : lo + chunk] = torch.where(sel[:, None], torch.stack(idx, dim=1), 0)
    return big, s, t, top


def _exact(flat, token, conf, need, mask_id: int, exact_rows: int):
    """The reference's confidence (``softmax`` in fp32 with the mask column at -inf, gathered at ``token``) for up
    to ``exact_rows`` positions where ``need`` is set (others fill the static number of rows; their value is the
    reference's too). Returns the patched confidences and whether some needed position was left out."""
    shape = conf.shape
    need = need.reshape(-1)
    k = min(int(exact_rows), need.numel())
    pick = torch.topk(need.to(torch.float32), k).indices
    rows = flat.index_select(0, pick).float()
    rows[:, mask_id] = float("-inf")
    exact = torch.softmax(rows, dim=-1).gather(1, token.reshape(-1).index_select(0, pick)[:, None]).squeeze(1)
    patched = conf.reshape(-1).scatter(0, pick, exact).view(shape)
    return patched, need.sum() > k


def _stats(masked, flat, big, s, t, eos_index):
    """``block_stats.stats_from_pass`` on the pass's numbers: (n_mask [rows], stats [rows, 6])."""
    shape = masked.shape
    s = s.clamp_min(1e-30)
    lse = big + torch.log(s)
    p_eos = torch.exp(flat.index_select(1, eos_index).float() - lse[:, None]).sum(dim=-1)
    return masked.sum(dim=1), _row_stats(masked, (1.0 / s).view(shape), p_eos.view(shape), (lse - t / s).view(shape))


def _extras(rows, overflow, stats):
    """The step's additional outputs, as graph-output tensors with the rows first (the replay slices them)."""
    n_mask, block = stats
    return {"_overflow": overflow.reshape(1).expand(rows).contiguous(), "_block_stats_n": n_mask,
            "_block_stats": block}


@torch.no_grad()
def joint_threshold_graph_step_fused(logits, x_block, mask_id, threshold, editing_threshold, prompt_positions,
                                     allow_edit, eos_index, exact_rows: int = EXACT_ROWS, eps: float = EPS):
    """``joint_threshold_graph_step`` from one read of ``logits`` [rows, L, V] (any float dtype; not mutated).

    Returns ``(x_updated, had_mask, changed, block_finished, extras)``; ``extras`` holds ``_overflow`` [rows] (the same
    flag on every row) and the block statistics (``_block_stats_n`` [rows], ``_block_stats`` [rows, 6])."""
    rows, length = x_block.shape
    flat = logits[:rows].reshape(rows * length, logits.shape[-1])
    mask_index = x_block == mask_id
    editable = (~mask_index) & (~prompt_positions) & allow_edit.unsqueeze(-1)
    big, s, t, top = joint_vocab_pass(flat, (mask_index | editable).reshape(-1), mask_id)
    x0 = top[:, 0].view(rows, length)
    conf = (1.0 / s.clamp_min(1e-30)).view(rows, length)
    neg_inf = torch.full_like(conf, float("-inf"))
    candidate = editable & (x0 != x_block)

    def level_of(c):
        confidence = torch.where(mask_index, c, neg_inf)
        best = confidence.max(dim=1).values
        return confidence, best, (best - 1e-5).clamp(-1000, threshold)

    confidence, best, level = level_of(conf)
    near = mask_index & ((confidence - level[:, None]).abs() <= eps)
    need = near | (near.any(dim=1, keepdim=True) & mask_index & (confidence >= best[:, None] - eps))
    need = need | (candidate & ((conf - editing_threshold).abs() <= eps))
    conf, overflow = _exact(flat, x0, conf, need, mask_id, exact_rows)

    confidence, _, level = level_of(conf)
    m2t = confidence >= level[:, None]
    t2t = candidate & (conf > editing_threshold)
    x_updated = torch.where(m2t | t2t, x0, x_block)
    had_mask = mask_index.any(dim=1)
    changed = (x_updated != x_block).any(dim=1)
    block_finished = (~had_mask) & (~changed)
    stats = _stats(mask_index, flat, big, s, t, eos_index)
    return x_updated, had_mask, changed, block_finished, _extras(rows, overflow, stats)


@torch.no_grad()
def levenshtein_graph_step_fused(
    logits,
    x_block,
    prompt_positions,
    is_original_mask,
    initial_mask_count,
    step_id,
    post_steps,
    finalized,
    seen_blocks,
    seen_count,
    mask_id,
    delete_token_id,
    split_token_id,
    threshold,
    editing_threshold,
    steps,
    max_post_steps,
    max_steps_per_block,
    eos_index,
    escape_iters=5,
    exact_rows: int = EXACT_ROWS,
    eps: float = EPS,
):
    """``levenshtein_graph_step`` from one read of ``logits`` (not mutated); the same returns, with the step's extras
    (``_overflow``, ``_block_stats_n``, ``_block_stats``) added to ``state``. The lines below follow the reference's
    body in order; only the vocabulary reads and the exact confidences differ."""
    from fluxserve.backend.execution.decoders.llada.levenshtein import apply_edit_operations_batched, block_seen

    rows, length = x_block.shape
    flat = logits[:rows].reshape(rows * length, logits.shape[-1])
    # ---- top-of-iteration accounting, all from the pre-update block.
    mask_index = (x_block == mask_id) & (~prompt_positions)
    original_cnt = (mask_index & is_original_mask).sum(dim=1)
    new_cnt = mask_index.sum(dim=1) - original_cnt

    active = ~finalized
    stepped_post = torch.where(original_cnt == 0, post_steps + 1, torch.zeros_like(post_steps))
    post_steps = torch.where(active, stepped_post, post_steps)

    editable = (~mask_index) & (~prompt_positions)
    read = (mask_index | editable) & active.unsqueeze(1)    # a finalized row applies nothing
    big, s, t, top = joint_vocab_pass(flat, read.reshape(-1), mask_id)
    top1 = top[:, 0].view(rows, length)
    top2 = top[:, 1].view(rows, length)
    top3 = top[:, 2].view(rows, length)
    x0 = top1
    x0_p = (1.0 / s.clamp_min(1e-30)).view(rows, length)
    neg_inf = torch.full_like(x0_p, -float("inf"))

    schedule = initial_mask_count // steps + (step_id < (initial_mask_count % steps)).long()
    num_need = schedule + new_cnt
    take = torch.minimum(num_need, mask_index.sum(dim=1)).clamp(min=0)
    candidate = editable & (x0 != x_block)

    # ---- round 1: confidences near the thresholds or the schedule floor's rank cut are the reference's
    mask_conf = torch.where(mask_index, x0_p, neg_inf)
    ranked = mask_conf.sort(dim=1, descending=True).values
    cut_hi = ranked.gather(1, (take - 1).clamp(min=0).unsqueeze(1))            # the take-th largest
    cut_lo = ranked.gather(1, take.clamp(max=length - 1).unsqueeze(1))         # the one after it
    has_cut = ((take > 0) & (take < mask_index.sum(dim=1))).unsqueeze(1) & ((cut_hi - cut_lo) <= 2 * eps)
    need = mask_index & ((mask_conf - threshold).abs() <= eps)
    need = need | (has_cut & mask_index & (mask_conf >= cut_lo - eps) & (mask_conf <= cut_hi + eps))
    need = need | (candidate & ((x0_p - editing_threshold).abs() <= eps))
    x0_p, overflow = _exact(flat, top1, x0_p, need & active.unsqueeze(1), mask_id, exact_rows)

    # ---- M2T with the per-step schedule floor (strict > threshold, matching the 2.2 reference).
    mask_conf = torch.where(mask_index, x0_p, neg_inf)
    high_conf = (mask_conf > threshold) & mask_index
    order = torch.argsort(mask_conf, dim=1, descending=True, stable=True)
    rank = torch.argsort(order, dim=1)
    by_rank = rank < take.unsqueeze(1)
    m2t = torch.where((high_conf.sum(dim=1) >= num_need).unsqueeze(1), high_conf, by_rank)
    m2t = torch.where((step_id >= steps).unsqueeze(1), mask_index, m2t)
    m2t = m2t & active.unsqueeze(1) & mask_index.any(dim=1, keepdim=True)

    # ---- T2T (strict > editing_threshold, candidate differs).
    t2t = (torch.where(editable, x0_p, neg_inf) > editing_threshold) & editable & (x0 != x_block)

    # ---- final round.
    if max_post_steps > 0:
        final_round = post_steps >= max_post_steps
    else:
        remaining_original = mask_index & is_original_mask
        final_round = remaining_original.any(dim=1) & ((remaining_original & ~m2t).sum(dim=1) == 0)
    final_round = (final_round | (step_id >= max_steps_per_block - 1)) & active
    m2t = torch.where(final_round.unsqueeze(1), mask_index, m2t)

    # ---- the escape alternative and the final round's candidate without edit IDs, from the top three.
    is_edit = lambda v: (v == delete_token_id) | (v == split_token_id)  # noqa: E731
    alt_x0 = torch.where(~is_edit(top1), top1, torch.where(~is_edit(top2), top2, top3))
    x0 = torch.where(final_round.unsqueeze(1) & (m2t | t2t) & is_edit(x0), alt_x0, x0)

    # ---- apply writes.
    write = (m2t | t2t) & active.unsqueeze(1)
    blk = torch.where(write, x0, x_block)

    # ---- anti-loop escape. Round 2: the positions it can pick (the changed ones, smallest confidence first, at most
    # escape_iters picks) get the reference's confidence where they are near one another.
    escapable = active & (~final_round)
    repeating = block_seen(blk, seen_blocks, seen_count)
    changed0 = blk != x_block
    lowest = torch.where(changed0, x0_p, torch.full_like(x0_p, float("inf"))).sort(dim=1).values
    bound = lowest[:, min(int(escape_iters), length - 1)].unsqueeze(1)
    need = changed0 & (repeating & escapable).unsqueeze(1) & (x0_p <= bound + eps)
    x0_p, overflow2 = _exact(flat, top1, x0_p, need, mask_id, exact_rows)
    overflow = overflow | overflow2
    for _ in range(escape_iters):
        changed_pos = blk != x_block
        pos = torch.where(changed_pos, x0_p, torch.full_like(x0_p, float("inf"))).argmin(dim=1, keepdim=True)
        resample = (repeating & escapable & changed_pos.any(dim=1)).unsqueeze(1)
        current = blk.gather(1, pos)
        replacement = torch.where(current == top1.gather(1, pos), top2.gather(1, pos), top1.gather(1, pos))
        blk = blk.scatter(1, pos, torch.where(resample, replacement, current))
        repeating = block_seen(blk, seen_blocks, seen_count)

    # ---- edit-op consumption.
    edited, tracking = apply_edit_operations_batched(blk, x_block, is_original_mask, prompt_positions, mask_id,
                                                     delete_token_id, split_token_id)
    new_block = torch.where(active.unsqueeze(1), edited, blk)
    is_original_mask = torch.where(active.unsqueeze(1), tracking, is_original_mask)

    state = {
        "is_original_mask": is_original_mask,
        "initial_mask_count": initial_mask_count,
        "step_id": step_id + active.long(),
        "post_steps": post_steps,
        "finalized": finalized | final_round,
        "seen_blocks": seen_blocks,
        "seen_count": seen_count,
        "block_result": blk,
        "history_append": active,
    }
    # the statistics over the masked positions the pass read (a finalized real row has none; a padding row, all
    # masks, is not read and not counted). A prompt position holding the mask token (a prompt that quotes it) is
    # not decoded and not read, so it is not counted either: its unread logits would give lse = -inf.
    masked = mask_index & active.unsqueeze(1)
    state.update(_extras(rows, overflow, _stats(masked, flat, big, s, t, eos_index)))
    had_mask = (x_block == mask_id).any(dim=1)
    changed = (new_block != x_block).any(dim=1)
    return new_block, state, (had_mask, changed, (~had_mask) & (~changed))
