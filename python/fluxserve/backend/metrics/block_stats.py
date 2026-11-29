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

"""Per-block decode statistics for the request policy.

``step_stats`` is the per-step summary over a block's masked positions that the decode trace records
(``decode_trace.py``). On the GPU it reads the logits once with an online-softmax Triton kernel
(running max m, s = sum exp(l - m), t = sum exp(l - m) l per position: lse = m + log s, top-1
probability 1 / s, entropy lse - t / s) and skips positions that are no longer masked; the float32
torch path is the reference and the CPU path. ``BlockStatsAccumulator`` folds it into the per-block features of
``flux_policy.neighbors.block_features`` on the GPU, per KV slot, without synchronizing; the plan copies
them to the CPU once (``collect``). Averages and maxima run over the "live" steps (masked positions
before the step); the step count includes the KV-refresh forward.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments use the torch path
    triton = None

STAT_NAMES = ("conf_mean", "conf_min", "eos_max", "eos_mass", "ent_mean", "ent_max")
# A logit of -inf has probability 0 and adds 0 to the entropy (0 log 0 = 0). The editing decoders' step inside
# the decode graph sets the mask token's column to -inf before the statistics read the logits; in the products
# p * logit such a logit is replaced by this floor, whose exp is 0 in float32, so that 0 * -inf gives no NaN.
_MIN_LOGIT = -1.0e30
# accumulator columns
_STEPS, _LIVE, _CONF_MEAN, _CONF_MIN, _ENT_MEAN, _COMMIT, _EOS_MASS, _EOS_MAX, _ENT_MAX = range(9)


def step_record(values, *, ms: float, rows: int) -> dict:
    """The decode-trace record of one row's denoising step from its host values: the masked positions before the
    step and after it, then the step's statistics (``STAT_NAMES``); its forward had ``rows`` rows and took ``ms``."""
    record = dict(zip(STAT_NAMES, (round(v, 5) for v in values[2:])))
    record.update(ms=ms, rows=rows, masks=int(values[0]), committed=int(values[0] - values[1]))
    return record


def commit_record(ms: float, rows: int) -> dict:
    """The decode-trace record of a block's commit forward (``ms``, with ``rows`` rows): a step without masked
    positions, so without statistics."""
    return {"ms": ms, "rows": rows, "masks": 0, "committed": 0, **{name: None for name in STAT_NAMES}}


def block_summary(records) -> tuple[int, dict]:
    """A finished block's ``(steps, features)`` from its per-step records, the commit's included
    (``flux_policy.neighbors.block_features`` without its step count, which comes first)."""
    from flux_policy.neighbors import block_features

    features = block_features(records)
    features.pop("steps")
    return len(records), features


@torch.no_grad()
def step_stats(block, logits, mask_id: int, eos_ids):
    """(n_mask [rows], stats [rows, 6]) over masked positions of ``block`` [rows, L] from ``logits``
    [rows, L, V]; stats columns are ``STAT_NAMES``."""
    if logits.is_cuda and triton is not None:
        return _step_stats_fused(block, logits, mask_id, eos_ids)
    return step_stats_torch(block, logits, mask_id, eos_ids)


@torch.no_grad()
def step_stats_masked(block, logits, positions, mask_id: int, eos_ids, chunk: int = 256):
    """``step_stats`` from the logits of ``block``'s masked positions only (``logits`` [n, V] in the order of
    ``positions``, their flat indices in ``block``; ``--decode-head-masked``): the same ``(n_mask, stats)``."""
    rows, length = block.shape
    masked = block == mask_id
    conf = torch.zeros(rows * length, dtype=torch.float32, device=block.device)
    p_eos = torch.zeros_like(conf)
    entropy = torch.zeros_like(conf)
    n = int(positions.numel())
    if n and logits.is_cuda and triton is not None:
        flat = logits if logits.stride(-1) == 1 else logits.contiguous()
        out = torch.zeros(n, 3, dtype=torch.float32, device=flat.device)
        _softmax_moments_kernel[(n,)](
            flat, flat.stride(0), torch.ones(n, dtype=torch.int32, device=flat.device), out, flat.shape[-1],
            BLOCK_V=2048, num_warps=8)
        big, s, t = out.unbind(-1)
        s = s.clamp_min(1e-30)
        lse = big + torch.log(s)
        conf.index_copy_(0, positions, 1.0 / s)
        p_eos.index_copy_(0, positions,
                          torch.exp(flat.index_select(1, eos_index(eos_ids, flat.device)).float() - lse[:, None]).sum(-1))
        entropy.index_copy_(0, positions, lse - t / s)
    elif n:                                             # step_stats_torch's float32 reference, in chunks of positions
        eos = list(eos_ids)
        for lo in range(0, n, chunk):
            lf = logits[lo:lo + chunk].float()
            lse = torch.logsumexp(lf, dim=-1)
            probs = torch.exp(lf - lse.unsqueeze(-1))
            where = positions[lo:lo + chunk]
            conf.index_copy_(0, where, probs.max(dim=-1).values)
            p_eos.index_copy_(0, where, probs[..., eos].sum(dim=-1))
            entropy.index_copy_(0, where, lse - torch.matmul(
                probs.unsqueeze(-2), lf.clamp_min(_MIN_LOGIT).unsqueeze(-1)).squeeze(-1).squeeze(-1))
    shape = (rows, length)
    return masked.sum(dim=1), _row_stats(masked, conf.view(shape), p_eos.view(shape), entropy.view(shape))


def _row_stats(masked, conf, p_eos, entropy):
    denom = masked.sum(dim=1).clamp_min(1).float()
    return torch.stack(
        (
            torch.where(masked, conf, 0.0).sum(dim=1) / denom,
            torch.where(masked, conf, 2.0).min(dim=1).values,
            torch.where(masked, p_eos, 0.0).max(dim=1).values,
            torch.where(masked, p_eos, 0.0).sum(dim=1),
            torch.where(masked, entropy, 0.0).sum(dim=1) / denom,
            torch.where(masked, entropy, 0.0).max(dim=1).values,
        ),
        dim=1,
    )


if triton is not None:

    @triton.jit
    def _softmax_moments_kernel(logits_ptr, row_stride, active_ptr, out_ptr, V, BLOCK_V: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        active = tl.load(active_ptr + pid) != 0
        span = tl.where(active, V, 0)            # positions that are no longer masked skip the vocab loop
        row = logits_ptr + pid * row_stride
        m = tl.full((BLOCK_V,), float("-inf"), tl.float32)
        s = tl.zeros((BLOCK_V,), tl.float32)
        t = tl.zeros((BLOCK_V,), tl.float32)
        for start in range(0, span, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            valid = offs < V
            x = tl.load(row + offs, mask=valid, other=float("-inf")).to(tl.float32)
            m_new = tl.maximum(m, x)
            live = m_new > float("-inf")
            scale = tl.where(live, tl.exp(m - m_new), 0.0)
            e = tl.where(valid & live, tl.exp(x - m_new), 0.0)     # a lane still all -inf adds 0, not exp(NaN)
            s = s * scale + e
            t = t * scale + e * tl.where(valid & (x > float("-inf")), x, 0.0)   # 0 log 0 = 0, not 0 * -inf
            m = m_new
        big = tl.max(m, axis=0)
        f = tl.where(m > float("-inf"), tl.exp(m - big), 0.0)
        tl.store(out_ptr + pid * 3, big)
        tl.store(out_ptr + pid * 3 + 1, tl.sum(s * f, axis=0))
        tl.store(out_ptr + pid * 3 + 2, tl.sum(t * f, axis=0))


    @triton.jit
    def _vocab_pass_kernel(logits_ptr, row_stride, active_ptr, out_ptr, arg_ptr, V, BLOCK_V: tl.constexpr):
        # _softmax_moments_kernel plus the first index of the maximum: everything a decode step needs from the
        # vocabulary in one read (token = that index, confidence = 1 / s). Same arithmetic for m, s and t.
        pid = tl.program_id(0).to(tl.int64)
        active = tl.load(active_ptr + pid) != 0
        span = tl.where(active, V, 0)
        row = logits_ptr + pid * row_stride
        m = tl.full((BLOCK_V,), float("-inf"), tl.float32)
        s = tl.zeros((BLOCK_V,), tl.float32)
        t = tl.zeros((BLOCK_V,), tl.float32)
        idx = tl.zeros((BLOCK_V,), tl.int32)
        for start in range(0, span, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            valid = offs < V
            x = tl.load(row + offs, mask=valid, other=float("-inf")).to(tl.float32)
            idx = tl.where(x > m, offs, idx)        # strictly greater: the first index of a lane's maximum
            m_new = tl.maximum(m, x)
            live = m_new > float("-inf")
            scale = tl.where(live, tl.exp(m - m_new), 0.0)
            e = tl.where(valid & live, tl.exp(x - m_new), 0.0)     # a lane still all -inf adds 0, not exp(NaN)
            s = s * scale + e
            t = t * scale + e * tl.where(valid & (x > float("-inf")), x, 0.0)   # 0 log 0 = 0, not 0 * -inf
            m = m_new
        big = tl.max(m, axis=0)
        f = tl.where(m > float("-inf"), tl.exp(m - big), 0.0)
        tl.store(out_ptr + pid * 3, big)
        tl.store(out_ptr + pid * 3 + 1, tl.sum(s * f, axis=0))
        tl.store(out_ptr + pid * 3 + 2, tl.sum(t * f, axis=0))
        tl.store(arg_ptr + pid, tl.min(tl.where(m == big, idx, V), axis=0))   # the first index over all lanes


_EOS_INDEX: dict = {}


def eos_index(eos_ids, device):
    """Device tensor of the EOS ids, built once: indexing with a Python list would copy it from pageable
    host memory every step, which synchronizes the host with the device."""
    key = (tuple(int(e) for e in eos_ids), str(device))
    idx = _EOS_INDEX.get(key)
    if idx is None:
        idx = _EOS_INDEX[key] = torch.tensor(key[0], dtype=torch.long, device=device)
    return idx


def _step_stats_fused(block, logits, mask_id: int, eos_ids):
    rows, length = block.shape
    masked = block == mask_id
    flat = logits[:rows].reshape(rows * length, logits.shape[-1])
    if flat.stride(-1) != 1:
        flat = flat.contiguous()
    vocab = flat.shape[-1]
    out = torch.zeros(rows * length, 3, dtype=torch.float32, device=flat.device)
    _softmax_moments_kernel[(rows * length,)](
        flat, flat.stride(0), masked.reshape(-1).to(torch.int32), out, vocab, BLOCK_V=2048, num_warps=8
    )
    return stats_from_pass(masked, flat, *out.unbind(-1), None, eos_ids)


@torch.no_grad()
def vocab_pass(block, logits, mask_id: int):
    """One read of ``logits`` [rows, L, V] (any float dtype) for the masked positions of ``block`` [rows, L].

    Returns ``(masked [rows, L], flat [rows * L, V], big, s, t, arg)`` with, per position, the largest logit
    ``big``, its first index ``arg`` (the token ``argmax`` gives), ``s`` = sum exp(l - big) (the confidence of
    that token is 1 / s) and ``t`` = sum exp(l - big) * l, all in float32. Positions that are not masked are
    not read: big = -inf, s = t = 0, arg = 0. On the GPU this is one Triton kernel (the online softmax of
    ``step_stats`` with the index added; the design follows sglang#18810); elsewhere plain torch."""
    rows, length = block.shape
    masked = block == mask_id
    flat = logits[:rows].reshape(rows * length, logits.shape[-1])
    if flat.is_cuda and triton is not None:
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        out = torch.zeros(rows * length, 3, dtype=torch.float32, device=flat.device)
        arg = torch.zeros(rows * length, dtype=torch.int32, device=flat.device)
        _vocab_pass_kernel[(rows * length,)](
            flat, flat.stride(0), masked.reshape(-1).to(torch.int32), out, arg, flat.shape[-1], BLOCK_V=2048,
            num_warps=8,
        )
        big, s, t = out.unbind(-1)
        return masked, flat, big, s, t, arg.long()
    return (masked, flat) + _vocab_pass_torch(flat, masked.reshape(-1))


class MaskedLogits:
    """The logits of the masked positions only: ``data`` [n, V] holds the rows of
    the flat positions ``index`` [n] of ``size`` positions. It stands in for the dense ``flat`` [size, V] in the
    result of ``vocab_pass``, whose consumers select rows of positions (``index_select(0, ...)``: a position
    that is not masked gives the row of some masked position, and no consumer uses the value there) and
    columns (``index_select(1, ...)``: 0 where not masked)."""

    def __init__(self, data, index, size: int):
        self.data, self.index, self.size = data, index, int(size)
        self.slot = torch.zeros(self.size, dtype=torch.long, device=data.device)
        self.slot[index] = torch.arange(index.numel(), device=data.device)

    @property
    def device(self):
        return self.data.device

    def index_select(self, dim: int, idx):
        if dim == 0:
            return self.data.index_select(0, self.slot.index_select(0, idx))
        out = torch.zeros(self.size, idx.numel(), dtype=self.data.dtype, device=self.data.device)
        if self.data.shape[0]:
            out[self.index] = self.data.index_select(1, idx)
        return out


@torch.no_grad()
def vocab_pass_masked(masked, data, index):
    """``vocab_pass`` when the logits exist for the masked positions only: ``data`` [n, V] are the rows of the
    flat positions ``index`` [n] of ``masked`` [rows, L] (all of them, n >= 0). The same result, with a
    ``MaskedLogits`` in the place of ``flat``; every row of ``data`` is read by the same kernel."""
    size, n, device = masked.numel(), int(data.shape[0]), masked.device
    big = torch.full((size,), float("-inf"), dtype=torch.float32, device=device)
    s = torch.zeros(size, dtype=torch.float32, device=device)
    t = torch.zeros(size, dtype=torch.float32, device=device)
    arg = torch.zeros(size, dtype=torch.long, device=device)
    if n:
        if data.is_cuda and triton is not None:
            if data.stride(-1) != 1:
                data = data.contiguous()
            out = torch.zeros(n, 3, dtype=torch.float32, device=device)
            first = torch.zeros(n, dtype=torch.int32, device=device)
            _vocab_pass_kernel[(n,)](
                data, data.stride(0), torch.ones(n, dtype=torch.int32, device=device), out, first, data.shape[-1],
                BLOCK_V=2048, num_warps=8,
            )
            part = (*out.unbind(-1), first.long())
        else:
            part = _vocab_pass_torch(data, torch.ones(n, dtype=torch.bool, device=device))
        big[index], s[index], t[index], arg[index] = part
    return masked, MaskedLogits(data, index, size), big, s, t, arg


def _vocab_pass_torch(flat, active, chunk: int = 256):
    n = flat.shape[0]
    big = torch.full((n,), float("-inf"), dtype=torch.float32, device=flat.device)
    s = torch.zeros(n, dtype=torch.float32, device=flat.device)
    t = torch.zeros(n, dtype=torch.float32, device=flat.device)
    arg = torch.zeros(n, dtype=torch.long, device=flat.device)
    for lo in range(0, n, chunk):
        sel = active[lo : lo + chunk]
        lf = flat[lo : lo + chunk].float()
        m, i = lf.max(dim=-1)                       # the first index of the maximum, as argmax
        e = torch.exp(lf - m[:, None])
        big[lo : lo + chunk] = torch.where(sel, m, big[lo : lo + chunk])
        s[lo : lo + chunk] = torch.where(sel, e.sum(dim=-1), 0.0)
        t[lo : lo + chunk] = torch.where(sel, (e * lf.clamp_min(_MIN_LOGIT)).sum(dim=-1), 0.0)
        arg[lo : lo + chunk] = torch.where(sel, i, 0)
    return big, s, t, arg


def stats_from_pass(masked, flat, big, s, t, arg, eos_ids):
    """``step_stats`` from the result of ``vocab_pass`` (``arg`` is not used), or from the moments ``big``, ``s`` and
    ``t`` of ``_softmax_moments_kernel`` over ``flat``: (n_mask [rows], stats [rows, 6])."""
    shape = masked.shape
    s = s.clamp_min(1e-30)
    lse = big + torch.log(s)
    p_eos = torch.exp(flat.index_select(1, eos_index(eos_ids, flat.device)).float() - lse[:, None]).sum(dim=-1)
    return masked.sum(dim=1), _row_stats(masked, (1.0 / s).view(shape), p_eos.view(shape), (lse - t / s).view(shape))


@torch.no_grad()
def step_stats_torch(block, logits, mask_id: int, eos_ids, chunk_rows: int = 8):
    """Reference float32 softmax in chunks of ``chunk_rows`` rows (bounds the temporary memory)."""
    masked = block == mask_id
    eos = list(eos_ids)
    out = []
    for lo in range(0, block.shape[0], chunk_rows):
        m = masked[lo : lo + chunk_rows]
        lf = logits[lo : lo + chunk_rows].float()
        lse = torch.logsumexp(lf, dim=-1)
        probs = torch.exp(lf - lse.unsqueeze(-1))
        conf = probs.max(dim=-1).values
        p_eos = probs[..., eos].sum(dim=-1)
        # entropy H = logsumexp - sum_v p_v * logit_v, the dot product done by matmul (no vocab-sized temporary)
        entropy = lse - torch.matmul(probs.unsqueeze(-2), lf.clamp_min(_MIN_LOGIT).unsqueeze(-1)).squeeze(-1).squeeze(-1)
        out.append(_row_stats(m, conf, p_eos, entropy))
    return masked.sum(dim=1), torch.cat(out)


class BlockStatsAccumulator:
    def __init__(self, num_slots: int, device):
        self.acc = torch.zeros(int(num_slots), 9, dtype=torch.float32, device=device)
        self._pending = None

    def begin(self, seq_ids) -> None:
        # not ``self.acc[seq_ids] = 0.0``: on the GPU that assignment makes the host wait for the device (the
        # two CUDA tests that forbid a wait failed on it)
        if not torch.is_tensor(seq_ids):
            seq_ids = torch.as_tensor(seq_ids, dtype=torch.long, device=self.acc.device)
        self.acc.index_fill_(0, seq_ids, 0.0)
        self._pending = None

    @torch.no_grad()
    def on_logits(self, seq_ids, block, logits, mask_id: int, eos_ids) -> None:
        n_mask, stats = step_stats(block, logits[: block.shape[0]], mask_id, eos_ids)
        self._pending = (seq_ids, n_mask, stats)

    @torch.no_grad()
    def on_pass(self, seq_ids, vocab, eos_ids) -> None:
        """As ``on_logits`` when the decode step has read the vocabulary already (``vocab`` = ``vocab_pass``'s result)."""
        n_mask, stats = stats_from_pass(*vocab, eos_ids)
        self._pending = (seq_ids, n_mask, stats)

    def on_stats(self, seq_ids, n_mask, stats) -> None:
        """As ``on_logits`` when the decode step computed the statistics itself (--decode-fused-vocab, joint_vocab.py)."""
        self._pending = (seq_ids, n_mask, stats)

    @torch.no_grad()
    def on_step_end(self, block_after, mask_id: int) -> None:
        if self._pending is None:
            return
        seq_ids, n_mask, stats = self._pending
        self._pending = None
        live = (n_mask > 0).float()
        committed = (n_mask - (block_after == mask_id).sum(dim=1)).float()
        row = self.acc[seq_ids]
        row[:, _STEPS] += 1.0
        row[:, _LIVE] += live
        row[:, _CONF_MEAN] += live * stats[:, 0]
        row[:, _CONF_MIN] += live * stats[:, 1]
        row[:, _ENT_MEAN] += live * stats[:, 4]
        floor = torch.where(live > 0, 0.0, float("-inf")).to(stats.dtype)
        row[:, _COMMIT] = torch.maximum(row[:, _COMMIT], committed + floor)
        row[:, _EOS_MASS] = torch.maximum(row[:, _EOS_MASS], stats[:, 3] + floor)
        row[:, _EOS_MAX] = torch.maximum(row[:, _EOS_MAX], stats[:, 2] + floor)
        row[:, _ENT_MAX] = torch.maximum(row[:, _ENT_MAX], stats[:, 5] + floor)
        self.acc[seq_ids] = row

    def copy_rows(self, src, dst) -> None:
        """Rows ``dst`` take the accumulators of rows ``src`` (a block that began in a lane goes on in its slot)."""
        self.acc.index_copy_(0, dst, self.acc.index_select(0, src))

    def collect(self, seq_ids) -> list[tuple[int, dict]]:
        """Per slot of ``seq_ids``: (steps, features with ``block_features`` keys). One device copy."""
        return self.features(self.acc[seq_ids].cpu().tolist())

    @staticmethod
    def features(rows) -> list[tuple[int, dict]]:
        """Accumulator rows (lists of 9 floats, e.g. the device plan loop's snapshots) as ``collect`` returns them."""
        out = []
        for r in rows:
            live = max(r[_LIVE], 1.0)
            out.append((int(r[_STEPS]), {
                "conf_min": r[_CONF_MIN] / live,
                "conf_mean": r[_CONF_MEAN] / live,
                "commit_max": r[_COMMIT],
                "eos_mass_max": r[_EOS_MASS],
                "eos_max": r[_EOS_MAX],
                "ent_mean": r[_ENT_MEAN] / live,
                "ent_max": r[_ENT_MAX],
            }))
        return out
