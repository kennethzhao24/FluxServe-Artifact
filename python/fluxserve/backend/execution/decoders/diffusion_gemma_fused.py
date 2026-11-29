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

"""Diffusion-Gemma's sampler step from two reads of the head's output.

``DiffusionGemmaDecoder._step_rows`` turns every canvas position's logits into the argmax (the canvas a converged
request keeps), a categorical sample at the row's temperature, the entropy (acceptance and convergence), the step
statistics and the probability vector of self-conditioning (``probs @ E``). It does so in float32 over
[rows, 256, 262144] temporaries, a row at a time, after the model has turned the head's bfloat16 output into float32
logits with the softcap. One Triton program per canvas position here reads the head's output twice:

1. the softcap (``tanh(l / c) * c``, the checkpoint's ``final_logit_softcapping``), the division by the row's
   temperature (both rounded as torch's division: ``div_rn``), and lane by lane the running maximum and its first index (the argmax), the softmax normaliser
   (as ``metrics.block_stats.vocab_pass``) and a Gumbel-max sample;
2. the probabilities ``exp(x - max) / S``, written once in the dtype of the self-conditioning product (bfloat16;
   the product stays on cuBLAS), and the entropy ``sum p (log S - (x - max))`` from the shifted logits.

The sample follows NVIDIA TensorRT-Edge-LLM's ``diffusionSampleAndEntropyKernel`` (argmax, Gumbel-max sample and
entropy in one pass, stateless random numbers). Here the numbers come from Philox 4x32-10 (``tl.philox``) keyed by
the request's 64-bit seed: token ``v`` of a position uses output ``v % 4`` of the counter ``(v // 4, position,
canvas << 8 | step, 0)``, ``u = ((r >> 9) + 1/2) / 2^23``, and the sample is ``argmax_v x_v - log(-log u_v)``. The
uniform keeps 23 bits so that it stays strictly inside (0, 1) in float32: with 24 bits the largest value,
``(2^24 - 1 + 1/2) / 2^24``, rounds to 1.0, whose noise is +inf (a token that wins whatever its logit). The renoise
token of a position is
``((r >> 8) * V) >> 24`` of the counter ``(position, canvas << 8 | step, 0, 1)`` (uniform when V divides 2^24, as
Gemma's 2^18 does): the last word of the counter, 0 for every sample and 1 for the renoise, keeps the two streams
apart.
A request's draws depend on its seed, canvas, step and position only: independent of its batch, as the
per-request ``torch.Generator`` made them, but not the same numbers, so texts change; the checks are the sampled
distribution and accuracy (``philox_reference`` below is the same generator in numpy).
"""

from __future__ import annotations

import os

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover - CPU-only installs without Triton
    triton = None

BLOCK_V = 1024
NUM_WARPS = 4            # the sampler's block and warps, chosen by a sampler benchmark
MAX_STEPS = 256          # the counter keeps the step in its low 8 bits

if triton is not None:

    @triton.jit
    def _gumbel_scores(x, valid, seed, start, quads, c1, c2, zero, BLOCK: tl.constexpr):
        """The Gumbel-max scores ``x_v - log(-log u_v)`` of the block of tokens at ``start`` (module docstring):
        token 4c + j takes output j of the counter (c, position, canvas << 8 | step, 0)."""
        r0, r1, r2, r3 = tl.philox(seed, (start // 4 + quads).to(tl.uint32), c1, c2, zero)
        r = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BLOCK,))   # token 4c + j <- output j
        u = ((r >> 9).to(tl.float32) + 0.5) * (1.0 / 8388608.0)              # in (0, 1), never 1.0
        return tl.where(valid, x - tl.log(-tl.log(u)), float("-inf"))

    @triton.jit
    def _renoise_token(seed, pos, ctr, V: tl.constexpr):
        """A position's renoise token, from the counter (position, canvas << 8 | step, 0, 1): its last word keeps it
        out of the samples' stream (module docstring)."""
        n0, n1, n2, n3 = tl.philox(seed, pos.to(tl.uint32), ctr, 0, 1)
        return ((n0 >> 8).to(tl.int64) * V) >> 24

    @triton.jit
    def _softcap(l, cap, EXACT_TANH: tl.constexpr):
        y = tl.math.div_rn(l, cap)
        if EXACT_TANH:      # CUDA's tanhf, as torch.tanh on the GPU
            t = libdevice.tanh(y)
        else:               # Triton's interpreter has no libdevice
            a = tl.abs(y)
            t = 1.0 - 2.0 / (tl.exp(2.0 * a) + 1.0)
            t = tl.where(y < 0, -t, t)
        return t * cap

    @triton.jit
    def _gemma_sample_kernel(logits_ptr, stride_row, stride_pos, probs_ptr, temp_ptr, seed_ptr, ctr_ptr,
                             fout_ptr, iout_ptr, rows_ptr, L, cap, V: tl.constexpr,
                             HAS_CAP: tl.constexpr, WRITE_PROBS: tl.constexpr, EXACT_TANH: tl.constexpr,
                             HAS_ROWS: tl.constexpr, BLOCK: tl.constexpr):
        # V is a compile-time constant: one value per model, and Triton's interpreter cannot loop over a runtime
        # scalar with numpy 2 (the image's Triton 3.6)
        pid = tl.program_id(0).to(tl.int64)
        row = pid // L
        pos = pid - row * L
        temp = tl.load(temp_ptr + row)
        seed = tl.load(seed_ptr + row)
        ctr = tl.load(ctr_ptr + row).to(tl.uint32)
        if HAS_ROWS:        # --fused-ops rows: the logits row through the index, no copy of the rows
            src_row = tl.load(rows_ptr + row).to(tl.int64)
        else:
            src_row = row
        src = logits_ptr + src_row * stride_row + pos * stride_pos
        lanes = tl.arange(0, BLOCK)
        quads = tl.arange(0, BLOCK // 4)
        zero = (quads * 0).to(tl.uint32)
        c1 = zero + pos.to(tl.uint32)
        c2 = zero + ctr
        m = tl.full((BLOCK,), float("-inf"), tl.float32)
        s = tl.zeros((BLOCK,), tl.float32)
        idx = tl.zeros((BLOCK,), tl.int32)
        gbest = tl.full((BLOCK,), float("-inf"), tl.float32)
        gidx = tl.zeros((BLOCK,), tl.int32)
        for start in range(0, V, BLOCK):
            offs = start + lanes
            valid = offs < V
            l = tl.load(src + offs, mask=valid, other=0.0).to(tl.float32)
            if HAS_CAP:
                l = _softcap(l, cap, EXACT_TANH)
            x = tl.where(valid, tl.math.div_rn(l, temp), float("-inf"))
            idx = tl.where(x > m, offs, idx)                 # strictly greater: a lane's first maximum
            m_new = tl.maximum(m, x)
            scale = tl.where(m_new > float("-inf"), tl.exp(m - m_new), 0.0)
            s = s * scale + tl.where(valid, tl.exp(x - m_new), 0.0)
            m = m_new
            score = _gumbel_scores(x, valid, seed, start, quads, c1, c2, zero, BLOCK)
            gidx = tl.where(score > gbest, offs, gidx)
            gbest = tl.maximum(gbest, score)
        big = tl.max(m, axis=0)
        norm = tl.sum(s * tl.where(m > float("-inf"), tl.exp(m - big), 0.0), axis=0)
        arg = tl.min(tl.where(m == big, idx, V), axis=0)      # the first index over all lanes
        gtop = tl.max(gbest, axis=0)
        sample = tl.min(tl.where(gbest == gtop, gidx, V), axis=0)
        noise = _renoise_token(seed, pos, ctr, V)
        inv = 1.0 / norm
        log_norm = tl.log(norm)
        h = tl.zeros((BLOCK,), tl.float32)
        dst = probs_ptr + pid * V
        for start in range(0, V, BLOCK):
            offs = start + lanes
            valid = offs < V
            l = tl.load(src + offs, mask=valid, other=0.0).to(tl.float32)
            if HAS_CAP:
                l = _softcap(l, cap, EXACT_TANH)
            d = tl.where(valid, tl.math.div_rn(l, temp) - big, 0.0)   # <= 0; the same x as pass 1
            p = tl.where(valid, tl.exp(d) * inv, 0.0)
            h += p * (log_norm - d)                           # -p log p
            if WRITE_PROBS:
                tl.store(dst + offs, p.to(probs_ptr.dtype.element_ty), mask=valid)
        tl.store(fout_ptr + pid * 3, big)
        tl.store(fout_ptr + pid * 3 + 1, norm)
        tl.store(fout_ptr + pid * 3 + 2, tl.sum(h, axis=0))
        tl.store(iout_ptr + pid * 3, arg.to(tl.int64))
        tl.store(iout_ptr + pid * 3 + 1, sample.to(tl.int64))
        tl.store(iout_ptr + pid * 3 + 2, noise.to(tl.int64))


if triton is not None:

    @triton.jit
    def _gemma_sample1_kernel(logits_ptr, stride_row, stride_pos, probs_ptr, temp_ptr, seed_ptr, ctr_ptr,
                              fout_ptr, iout_ptr, rows_ptr, pscale_ptr, tkid_ptr, tkp_ptr, gtop_ptr, L, cap, guard,
                              voff, V: tl.constexpr, VG: tl.constexpr, WRITE_PROBS: tl.constexpr,
                              EXACT_TANH: tl.constexpr, HAS_ROWS: tl.constexpr, TOPK: tl.constexpr,
                              VPAR: tl.constexpr, BLOCK: tl.constexpr):
        # One read of the head's output: pass 1 of _gemma_sample_kernel, the entropy
        # accumulated online, and the probabilities written against a fixed reference instead of the maximum.
        # VPAR (a rank's slice of the vocabulary, tokens voff to voff + V - 1 of VG): the indices, the Gumbel noise
        # and the renoise token are the whole vocabulary's; the outputs are the slice's partial results for
        # gemma_vocab_parallel_merge (fout: max, normaliser, sum exp(x - max)(x - max); the top-k's scaled logits in
        # place of their probabilities; the best Gumbel score in gtop).
        pid = tl.program_id(0).to(tl.int64)
        row = pid // L
        pos = pid - row * L
        temp = tl.load(temp_ptr + row)
        seed = tl.load(seed_ptr + row)
        ctr = tl.load(ctr_ptr + row).to(tl.uint32)
        if HAS_ROWS:
            src_row = tl.load(rows_ptr + row).to(tl.int64)
        else:
            src_row = row
        src = logits_ptr + src_row * stride_row + pos * stride_pos
        # every scaled logit is at most cap / temp (the softcap bounds the logits): the probabilities written in
        # the pass are exp(x - ref), and self-conditioning scales its product by exp(ref - big) / S afterwards
        ref = tl.math.div_rn(cap, temp)
        lanes = tl.arange(0, BLOCK)
        quads = tl.arange(0, BLOCK // 4)
        zero = (quads * 0).to(tl.uint32)
        c1 = zero + pos.to(tl.uint32)
        c2 = zero + ctr
        m = tl.full((BLOCK,), float("-inf"), tl.float32)
        s = tl.zeros((BLOCK,), tl.float32)
        t = tl.zeros((BLOCK,), tl.float32)                # sum exp(x - m) (x - m), lane by lane
        idx = tl.zeros((BLOCK,), tl.int32)
        m2 = tl.full((BLOCK,), float("-inf"), tl.float32)  # a lane's second largest (TOPK)
        idx2 = tl.zeros((BLOCK,), tl.int32)
        gbest = tl.full((BLOCK,), float("-inf"), tl.float32)
        gidx = tl.zeros((BLOCK,), tl.int32)
        dst = probs_ptr + pid * V
        for start in range(0, V, BLOCK):
            offs = start + lanes
            valid = offs < V
            l = tl.load(src + offs, mask=valid, other=0.0).to(tl.float32)
            l = _softcap(l, cap, EXACT_TANH)
            x = tl.where(valid, tl.math.div_rn(l, temp), float("-inf"))
            gt1 = x > m                                       # strictly greater: a lane's first maximum
            if TOPK > 0:
                gt2 = (x > m2) & (gt1 == 0)
                m2 = tl.where(gt1, m, tl.where(gt2, x, m2))
                idx2 = tl.where(gt1, idx, tl.where(gt2, offs + voff, idx2))
            idx = tl.where(gt1, offs + voff, idx)
            m_new = tl.maximum(m, x)
            live = m > float("-inf")
            scale = tl.where(live, tl.exp(m - m_new), 0.0)
            shift = tl.where(live, m - m_new, 0.0)            # <= 0
            e = tl.where(valid, tl.exp(x - m_new), 0.0)
            t = scale * (t + shift * s) + tl.where(valid, e * (x - m_new), 0.0)
            s = s * scale + e
            m = m_new
            score = _gumbel_scores(x, valid, seed, start + voff, quads, c1, c2, zero, BLOCK)
            gidx = tl.where(score > gbest, offs + voff, gidx)
            gbest = tl.maximum(gbest, score)
            if WRITE_PROBS:
                tl.store(dst + offs, tl.where(valid, tl.exp(x - ref), 0.0).to(probs_ptr.dtype.element_ty),
                         mask=valid)
        big = tl.max(m, axis=0)
        w = tl.where(m > float("-inf"), tl.exp(m - big), 0.0)
        norm = tl.sum(s * w, axis=0)
        tbig = tl.sum(tl.where(m > float("-inf"), w * (t + (m - big) * s), 0.0), axis=0)   # sum exp(x-big)(x-big)
        entropy = tl.log(norm) - tbig / norm
        arg = tl.min(tl.where(m == big, idx, VG), axis=0)
        gtop = tl.max(gbest, axis=0)
        sample = tl.min(tl.where(gbest == gtop, gidx, VG), axis=0)
        noise = _renoise_token(seed, pos, ctr, VG)
        if WRITE_PROBS:
            if big - ref < -guard:     # the largest probability would be below exp(-guard): the exact probabilities
                inv = 1.0 / norm
                for start in range(0, V, BLOCK):
                    offs = start + lanes
                    valid = offs < V
                    l = tl.load(src + offs, mask=valid, other=0.0).to(tl.float32)
                    l = _softcap(l, cap, EXACT_TANH)
                    d = tl.where(valid, tl.math.div_rn(l, temp) - big, 0.0)
                    tl.store(dst + offs, tl.where(valid, tl.exp(d) * inv, 0.0).to(probs_ptr.dtype.element_ty),
                             mask=valid)
                tl.store(pscale_ptr + pid, 1.0)
            else:
                tl.store(pscale_ptr + pid, tl.exp(ref - big) / norm)
        if TOPK > 0:
            # the largest TOPK of every lane's two largest: (value, index) packed into one int64 key, the value's
            # bits made order-preserving, ties to the smaller index
            cv = tl.reshape(tl.join(m, m2), (2 * BLOCK,))
            ci = tl.reshape(tl.join(idx, idx2), (2 * BLOCK,))
            bits = cv.to(tl.int32, bitcast=True)
            ordered = bits ^ ((bits >> 31) & 0x7FFFFFFF)
            key = (ordered.to(tl.int64) << 32) | (VG - 1 - ci).to(tl.int64)
            top = tl.topk(key, TOPK)
            kk = tl.arange(0, TOPK)
            tid = (VG - 1 - (top & 0xFFFFFFFF)).to(tl.int32)
            hi = (top >> 32).to(tl.int32)
            val = (hi ^ ((hi >> 31) & 0x7FFFFFFF)).to(tl.float32, bitcast=True)
            tl.store(tkid_ptr + pid * TOPK + kk, tid)
            if VPAR:
                tl.store(tkp_ptr + pid * TOPK + kk, val)
            else:
                tp = tl.where(val > float("-inf"), tl.exp(val - big) / norm, 0.0)
                tl.store(tkp_ptr + pid * TOPK + kk, tp)
        tl.store(fout_ptr + pid * 3, big)
        tl.store(fout_ptr + pid * 3 + 1, norm)
        if VPAR:
            tl.store(fout_ptr + pid * 3 + 2, tbig)
            tl.store(gtop_ptr + pid, gtop)
        else:
            tl.store(fout_ptr + pid * 3 + 2, entropy)
        tl.store(iout_ptr + pid * 3, arg.to(tl.int64))
        tl.store(iout_ptr + pid * 3 + 1, sample.to(tl.int64))
        tl.store(iout_ptr + pid * 3 + 2, noise.to(tl.int64))

    @triton.jit
    def _topk_sc_kernel(ids_ptr, p_ptr, emb_ptr, emb_stride, tail_ptr, out_ptr, H, lo, hi, scale,
                        K: tl.constexpr, KC: tl.constexpr, BLOCK_H: tl.constexpr, HAS_TAIL: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1)
        h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        hm = h < H
        acc = tl.zeros((BLOCK_H,), tl.float32)
        mass = 0.0
        for k0 in tl.static_range(0, K, KC):
            kk = k0 + tl.arange(0, KC)
            tid = tl.load(ids_ptr + pid * K + kk).to(tl.int64)
            p = tl.load(p_ptr + pid * K + kk)
            mass += tl.sum(p, axis=0)
            mine = (tid >= lo) & (tid < hi)               # this rank's slice of the vocabulary
            e = tl.load(emb_ptr + (tid - lo)[:, None] * emb_stride + h[None, :], mask=mine[:, None] & hm[None, :],
                        other=0.0).to(tl.float32)
            acc += tl.sum(e * tl.where(mine, p, 0.0)[:, None], axis=0)
        if HAS_TAIL:
            acc += (1.0 - mass) * tl.load(tail_ptr + h, mask=hm, other=0.0)
        tl.store(out_ptr + pid * H + h, (acc * scale).to(out_ptr.dtype.element_ty), mask=hm)


SAMPLE1_GUARD = 60.0     # the one-read pass keeps exp(x - cap/T) while the largest is at least exp(-60)


def gemma_sample_pass1(logits: torch.Tensor, temperature: torch.Tensor, seeds: torch.Tensor,
                       counters: torch.Tensor, softcap: float, probs_dtype=torch.bfloat16, write_probs: bool = True,
                       topk: int = 0, block: int | None = None, row_index: torch.Tensor | None = None,
                       num_warps: int | None = None, guard: float = SAMPLE1_GUARD, vocab_offset: int = 0,
                       vocab_global: int | None = None, partial: bool = False):
    """``gemma_sample_pass`` in one read of ``logits`` (NVIDIA TensorRT-Edge-LLM's
    ``sampleDiffusionTokensAndComputeEntropy`` also takes the entropy in the sampling pass). Needs the softcap: every
    scaled logit is then at most ``ref = cap / temperature``.

    Returns ``(argmax, sample, noise, big, norm, entropy, probs, pscale, topk_ids, topk_p)``. The first six are those
    of ``gemma_sample_pass`` (argmax, sample, noise, big and norm the same numbers; the entropy accumulated online,
    equal up to float32 rounding). With ``write_probs``: ``probs`` [rows, L, V] holds ``exp(x - ref)``, and ``pscale``
    [rows, L] float32 is ``exp(ref - big) / S``, so ``probs * pscale`` are the probabilities (a position whose largest
    probability would fall below ``exp(-guard)`` gets the probabilities themselves and a scale of 1). With ``topk``
    (a power of two, at most twice the block): the ``topk`` most likely tokens of each position, [rows, L, topk]
    int32, and their probabilities, float32, from the two largest of each of the block's lanes (a token is missed
    only where two more likely ones share its lane).

    ``partial`` (tensor parallelism, ``logits`` a rank's slice of the vocabulary: tokens ``vocab_offset`` to
    ``vocab_offset + V - 1`` of ``vocab_global``): the slice's partial results for ``gemma_vocab_parallel_merge``,
    with global token ids; the Gumbel noise and the renoise token are the whole vocabulary's, so the merged argmax and
    sample are those of one rank reading every logit. Returned as above with ``entropy`` replaced by the slice's
    ``sum exp(x - big)(x - big)``, ``topk_p`` by the top-k's scaled logits, and an eleventh item, the slice's best
    Gumbel score [rows, L]; ``probs`` (``write_probs``) is ``exp(x - ref)`` over the slice and ``pscale`` is left to
    the merge."""
    if triton is None:
        raise RuntimeError("gemma_sample_pass1 needs Triton")
    if softcap is None:
        raise ValueError("gemma_sample_pass1 needs the softcap (it bounds the logits)")
    rows, length, vocab = logits.shape
    if row_index is not None:
        row_index = row_index.to(device=logits.device, dtype=torch.int64).contiguous()
        rows = int(row_index.numel())
    if logits.stride(2) != 1:
        raise ValueError("gemma_sample_pass1 needs the vocabulary dimension contiguous")
    block = int(block or BLOCK_V)
    topk = int(topk or 0)
    if topk and (topk & (topk - 1) or topk > 2 * block):
        raise ValueError("topk must be a power of two, at most twice the block")
    device = logits.device
    fout = torch.empty(rows, length, 3, dtype=torch.float32, device=device)
    iout = torch.empty(rows, length, 3, dtype=torch.int64, device=device)
    probs = (torch.empty(rows, length, vocab, dtype=probs_dtype, device=device) if write_probs
             else torch.empty(1, dtype=probs_dtype, device=device))
    pscale = torch.empty(rows, length, dtype=torch.float32, device=device) if write_probs else fout
    tk_ids = torch.empty(rows, length, max(topk, 1), dtype=torch.int32, device=device)
    tk_p = torch.empty(rows, length, max(topk, 1), dtype=torch.float32, device=device)
    gtop = torch.empty(rows, length, dtype=torch.float32, device=device) if partial else None
    if partial and int(vocab_offset) % 4:
        raise ValueError("a vocabulary slice starts at a multiple of 4 (one Philox counter covers 4 tokens)")
    if rows and length:
        _gemma_sample1_kernel[(rows * length,)](
            logits, logits.stride(0), logits.stride(1), probs,
            temperature.to(device=device, dtype=torch.float32).contiguous(),
            seeds.to(device=device, dtype=torch.int64).contiguous(),
            counters.to(device=device, dtype=torch.int32).contiguous(),
            fout, iout, row_index if row_index is not None else iout, pscale, tk_ids, tk_p,
            gtop if gtop is not None else fout, length, float(softcap),
            float("inf") if partial else float(guard), int(vocab_offset), V=vocab,   # partial: the merge scales
            VG=int(vocab_global or vocab), WRITE_PROBS=bool(write_probs),
            EXACT_TANH=os.environ.get("TRITON_INTERPRET") != "1", HAS_ROWS=row_index is not None, TOPK=topk,
            VPAR=gtop is not None, BLOCK=block, num_warps=int(num_warps or NUM_WARPS),
        )
    result = (iout[..., 0], iout[..., 1], iout[..., 2], fout[..., 0], fout[..., 1], fout[..., 2],
              probs if write_probs else None, pscale if write_probs else None,
              tk_ids if topk else None, tk_p if topk else None)
    return result + (gtop,) if partial else result


def gemma_vocab_parallel_merge(argmax, sample, big, norm, tbig, gtop, tk_ids, tk_val, group, world: int,
                               ref: torch.Tensor | None = None):
    """The ranks' ``gemma_sample_pass1(partial=True)`` results [rows, L] (and the top-k [rows, L, k]) merged into the
    whole vocabulary's: one all-gather of a [rows, L, 6 + 2k] float32 record a rank (token ids below 2^24 are exact
    in float32), then per position

        M = max_r big_r,  S = sum_r S_r e^(big_r - M),  entropy = log S - sum_r e^(big_r - M) (T_r + (big_r - M) S_r) / S,

    the argmax of the first rank holding M (ranks hold the vocabulary in order, each its first maximum: the first
    index overall), the sample of the rank with the best Gumbel score, and the k largest of the ranks' top-k by their
    scaled logits, as probabilities e^(x - M) / S. The logsumexp combination of FlashInfer's / vLLM's vocab-parallel
    sampling (``vllm/v1/sample/ops/topk_topp_sampler.py``'s gathered top-k; the merge of attention partial states).
    ``ref`` [rows, L] (the probabilities' reference cap / T): also returns ``pscale = e^(ref - M) / S``.

    Returns ``(argmax, sample, big, norm, entropy, topk_ids, topk_p[, pscale])``."""
    import torch.distributed as dist

    k = 0 if tk_ids is None else int(tk_ids.shape[-1])
    record = vocab_partial_record(argmax, sample, big, norm, tbig, gtop, tk_ids, tk_val)
    gathered = torch.empty((world, *record.shape), dtype=record.dtype, device=record.device)
    dist.all_gather_into_tensor(gathered, record, group=group)
    return merge_vocab_partials(gathered, k, ref)


def vocab_partial_record(argmax, sample, big, norm, tbig, gtop, tk_ids, tk_val) -> torch.Tensor:
    """One rank's ``gemma_sample_pass1(partial=True)`` results as the [rows, L, 6 + 2k] float32 record the ranks
    gather."""
    rows, length = big.shape
    fields = [big, norm, tbig, gtop, argmax.to(torch.float32), sample.to(torch.float32)]
    return torch.cat([f.reshape(rows, length, 1).float() for f in fields]
                     + ([tk_ids.float(), tk_val.float()] if tk_ids is not None else []), dim=-1).contiguous()


def merge_vocab_partials(gathered: torch.Tensor, k: int, ref: torch.Tensor | None = None):
    """``gemma_vocab_parallel_merge``'s merge of the gathered records [world, rows, L, 6 + 2k]."""
    world, rows, length, _ = gathered.shape
    g_big, g_norm, g_tbig, g_gtop, g_arg, g_samp = (gathered[..., i] for i in range(6))
    big_all = g_big.max(dim=0).values
    live = g_big > float("-inf")
    shift = torch.where(live, g_big - big_all, torch.zeros_like(g_big))
    w = torch.where(live, shift.exp(), torch.zeros_like(g_big))
    norm_all = (g_norm * w).sum(dim=0)
    t_all = (w * (g_tbig + shift * g_norm)).sum(dim=0)
    entropy = norm_all.log() - t_all / norm_all
    first = g_big.argmax(dim=0, keepdim=True)              # the first rank holding the maximum
    arg = g_arg.gather(0, first)[0].to(torch.int64)
    samp = g_samp.gather(0, g_gtop.argmax(dim=0, keepdim=True))[0].to(torch.int64)
    out_ids = out_p = None
    if k:
        ids = gathered[..., 6:6 + k].permute(1, 2, 0, 3).reshape(rows, length, world * k)
        vals = gathered[..., 6 + k:].permute(1, 2, 0, 3).reshape(rows, length, world * k)
        top_val, pick = vals.topk(k, dim=-1)
        out_ids = ids.gather(-1, pick).to(torch.int32)
        out_p = torch.where(top_val > float("-inf"), (top_val - big_all[..., None]).exp() / norm_all[..., None],
                            torch.zeros_like(top_val))
    result = (arg, samp, big_all, norm_all, entropy, out_ids, out_p)
    if ref is not None:
        result = result + ((ref - big_all).exp() / norm_all,)
    return result


def gemma_topk_sc(topk_ids: torch.Tensor, topk_p: torch.Tensor, weight: torch.Tensor, vocab_start: int = 0,
                  vocab_end: int | None = None, tail: torch.Tensor | None = None, scale: float = 1.0,
                  block_h: int = 256, kc: int = 16):
    """Self-conditioning from the top-k tokens: ``sum_i p_i E[id_i]`` (+ ``(1 - sum_i p_i) * tail`` with ``tail``,
    a mean-field stand-in for the rest of the vocabulary), times ``scale``; [rows, L, H] in ``weight``'s dtype,
    float32 sums. ``weight`` holds the rows ``[vocab_start, vocab_end)`` of the embedding (this rank's slice)."""
    if triton is None:
        raise RuntimeError("gemma_topk_sc needs Triton")
    rows, length, k = topk_ids.shape
    hidden = weight.shape[1]
    vocab_end = int(vocab_start + weight.shape[0]) if vocab_end is None else int(vocab_end)
    if weight.stride(1) != 1:
        raise ValueError("gemma_topk_sc needs the hidden dimension contiguous")
    out = torch.empty(rows, length, hidden, dtype=weight.dtype, device=weight.device)
    if rows and length:
        kc = min(int(kc), k)
        _topk_sc_kernel[(rows * length, triton.cdiv(hidden, block_h))](
            topk_ids.contiguous(), topk_p.contiguous(), weight, weight.stride(0),
            tail.float().contiguous() if tail is not None else topk_p, out, hidden, int(vocab_start), vocab_end,
            float(scale), K=k, KC=kc, BLOCK_H=int(block_h), HAS_TAIL=tail is not None, num_warps=4,
        )
    return out


def gemma_sample_pass(logits: torch.Tensor, temperature: torch.Tensor, seeds: torch.Tensor,
                      counters: torch.Tensor, softcap: float | None = None, probs_dtype=torch.bfloat16,
                      write_probs: bool = True, block: int | None = None, row_index: torch.Tensor | None = None,
                      num_warps: int | None = None):
    """The sampler's two passes over ``logits`` [rows, L, V] (any float dtype; the last dimension contiguous,
    the others strided, e.g. a vocabulary slice of the head's output) for ``temperature`` [rows] (float32),
    ``seeds`` [rows] (int64) and ``counters`` [rows] (int32, ``canvas << 8 | step``).

    Returns ``(argmax, sample, noise, big, norm, entropy, probs)``: [rows, L] int64 tokens (first index of the
    maximum, the Gumbel-max sample, the renoise token), [rows, L] float32 (largest scaled logit, normaliser
    ``S = sum exp(x - big)``, so the top-1 probability is ``1 / S``, and the entropy), and the probabilities
    [rows, L, V] in ``probs_dtype`` (None without ``write_probs``)."""
    if triton is None:
        raise RuntimeError("gemma_sample_pass needs Triton")
    rows, length, vocab = logits.shape
    if row_index is not None:       # row r reads logits[row_index[r]] (--fused-ops rows)
        row_index = row_index.to(device=logits.device, dtype=torch.int64).contiguous()
        rows = int(row_index.numel())
    if logits.stride(2) != 1:
        raise ValueError("gemma_sample_pass needs the vocabulary dimension contiguous")
    device = logits.device
    fout = torch.empty(rows, length, 3, dtype=torch.float32, device=device)
    iout = torch.empty(rows, length, 3, dtype=torch.int64, device=device)
    probs = (torch.empty(rows, length, vocab, dtype=probs_dtype, device=device) if write_probs
             else torch.empty(1, dtype=probs_dtype, device=device))
    if rows and length:
        _gemma_sample_kernel[(rows * length,)](
            logits, logits.stride(0), logits.stride(1), probs,
            temperature.to(device=device, dtype=torch.float32).contiguous(),
            seeds.to(device=device, dtype=torch.int64).contiguous(),
            counters.to(device=device, dtype=torch.int32).contiguous(),
            fout, iout, row_index if row_index is not None else iout, length, float(softcap or 1.0), V=vocab,
            HAS_CAP=softcap is not None, WRITE_PROBS=bool(write_probs),
            EXACT_TANH=os.environ.get("TRITON_INTERPRET") != "1", HAS_ROWS=row_index is not None,
            BLOCK=int(block or BLOCK_V), num_warps=int(num_warps or NUM_WARPS),
        )
    return (iout[..., 0], iout[..., 1], iout[..., 2], fout[..., 0], fout[..., 1], fout[..., 2],
            probs if write_probs else None)


# -- the same generator in numpy, for tests ------------------------------------------------------------------

_M32 = np.uint64(0xFFFFFFFF)


def philox_reference(seed: int, c0, c1, c2, c3, rounds: int = 10):
    """Philox 4x32 as ``triton.language.philox`` computes it (32-bit counters, key = the seed's two halves)."""
    a, b = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
    ka, kb = np.uint64(0x9E3779B9), np.uint64(0xBB67AE85)
    shape = np.broadcast(np.asarray(c0), np.asarray(c1), np.asarray(c2), np.asarray(c3)).shape
    c0, c1, c2, c3 = (np.broadcast_to(np.asarray(v, dtype=np.uint64), shape) & _M32 for v in (c0, c1, c2, c3))
    seed = int(seed) & 0xFFFFFFFFFFFFFFFF
    k0, k1 = np.uint64(seed & 0xFFFFFFFF), np.uint64(seed >> 32)
    for _ in range(rounds):
        p0, p2 = b * c2, a * c0
        c0, c2, c1, c3 = ((p0 >> np.uint64(32)) ^ c1 ^ k0) & _M32, ((p2 >> np.uint64(32)) ^ c3 ^ k1) & _M32, \
            p0 & _M32, p2 & _M32
        k0, k1 = (k0 + ka) & _M32, (k1 + kb) & _M32
    return c0, c1, c2, c3


def uniform_reference(seed: int, position: int, counter: int, vocab: int) -> np.ndarray:
    """The uniforms ``u_v`` of a position's tokens, as the kernel computes them in float32."""
    quads = np.arange((vocab + 3) // 4, dtype=np.uint64)
    r = np.stack(philox_reference(seed, quads, position, counter, 0), axis=1).reshape(-1)[:vocab]
    return uniform_from_bits(r)


def uniform_from_bits(r) -> np.ndarray:
    """``u = ((r >> 9) + 1/2) / 2^23`` in float32, the kernel's arithmetic."""
    r = np.asarray(r, dtype=np.uint64)
    return (((r >> np.uint64(9)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 8388608.0)).astype(np.float32)


def gumbel_reference(seed: int, position: int, counter: int, vocab: int) -> np.ndarray:
    """The Gumbel noise ``-log(-log u_v)`` the kernel adds to a position's scaled logits, in float64."""
    u = uniform_reference(seed, position, counter, vocab).astype(np.float64)
    return -np.log(-np.log(u))


def noise_reference(seed: int, position: int, counter: int, vocab: int) -> int:
    """The renoise token of a position."""
    r = int(philox_reference(seed, position, counter, 0, 1)[0])
    return ((r >> 8) * int(vocab)) >> 24


__all__ = ["gemma_sample_pass", "gemma_sample_pass1", "gemma_topk_sc", "philox_reference", "gumbel_reference",
           "uniform_reference", "uniform_from_bits", "noise_reference", "MAX_STEPS", "SAMPLE1_GUARD"]
