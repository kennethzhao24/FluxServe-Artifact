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
    Diffusion-Gemma decoder.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from fluxserve.backend.distributed import tensor_model_parallel_all_reduce
from fluxserve.backend.layers.fused_ops import fused as fused_op
from fluxserve.backend.metrics.block_stats import eos_index as eos_ids_on     # built once per device: no host wait

logger = logging.getLogger(__name__)


def normalize_eos_ids(value: int | Sequence[int]) -> tuple[int, ...]:
    values = (value,) if isinstance(value, int) else tuple(value)
    eos_ids = tuple(dict.fromkeys(int(item) for item in values))
    if not eos_ids:
        raise ValueError("Diffusion-Gemma requires at least one EOS token ID")
    return eos_ids


@dataclass(frozen=True)
class DiffusionGemmaSamplingConfig:
    canvas_length: int
    max_denoising_steps: int
    t_min: float
    t_max: float
    entropy_bound: float
    confidence_threshold: float
    stability_threshold: int
    vocab_size: int
    eos_ids: tuple[int, ...]
    pad_id: int


@dataclass
class DiffusionGemmaSamplingState:
    canvas: torch.Tensor
    argmax_canvas: torch.Tensor
    soft_embeds: torch.Tensor | None = None
    step: int = 0
    history: list[torch.Tensor] | None = None

    def __post_init__(self):
        if self.history is None:
            self.history = []


# Columns of DiffusionGemmaBatchSamplingState.last_stats: per row, over the canvas positions of one denoising step
# (top-1 probability mean and min, EOS probability max and sum, entropy mean and max, accepted samples), the
# decode-trace fields of the LLaDA block statistics (metrics/block_stats.py) with every position live.
STEP_STAT_NAMES = ("conf_mean", "conf_min", "eos_max", "eos_mass", "ent_mean", "ent_max", "committed")


def step_record(stats, *, ms: float, rows: int, masks: int) -> dict:
    """The decode-trace record of one row's denoising step: ``stats`` are its ``last_stats`` values on the host
    (``STEP_STAT_NAMES``'s order; values after them are not read), in a forward of ``rows`` rows that took ``ms``,
    with ``masks`` live positions (the whole canvas)."""
    record = dict(zip(STEP_STAT_NAMES, (round(v, 5) for v in stats)))
    record.update(ms=ms, rows=rows, masks=masks, committed=int(stats[6]))
    return record


@dataclass
class DiffusionGemmaBatchSamplingState:
    canvas: torch.Tensor
    argmax_canvas: torch.Tensor
    active: torch.Tensor
    steps: torch.Tensor
    soft_embeds: torch.Tensor | None = None
    history: list[torch.Tensor] | None = None
    last_stats: torch.Tensor | None = None      # [rows, len(STEP_STAT_NAMES)] of the last step (_step_rows, stats=True)

    def __post_init__(self):
        if self.history is None:
            self.history = []


class DiffusionGemmaDecoder:
    """Entropy-bound accept/renoise decoder used by Diffusion-Gemma.

    The sampler draws random numbers at three places: the initial canvas, the categorical sample of every
    position and the renoise tokens. By default they come from the global torch RNG, so what a request draws
    depends on everything drawn before it. With ``generators`` (one ``torch.Generator`` per row, e.g. seeded
    from the request's ``seed``) every row draws from its own stream, and only while it is active: a request
    then decodes the same whatever it shares a batch with and however long the others take (continuous
    batching). ``row_chunk`` bounds the rows whose vocabulary-wide float32
    temporaries (about 1 GiB per row of a 256-token canvas and a 262k vocabulary) exist at once.
    """

    def __init__(self, config: DiffusionGemmaSamplingConfig):
        if config.entropy_bound <= 0:
            raise ValueError("Diffusion-Gemma entropy_bound must be positive")
        self.config = config
        # Keep the common executor contract without giving the token mask semantics.
        self.mask_id = config.pad_id
        self.pad_id = config.pad_id
        self.eos_ids = normalize_eos_ids(config.eos_ids)
        self.eos_id = self.eos_ids[0]

    def eos_mask(self, token_ids: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros_like(token_ids, dtype=torch.bool)
        for eos_id in self.eos_ids:
            mask |= token_ids == eos_id
        return mask

    def contains_eos(self, token_ids: torch.Tensor) -> bool:
        return bool(self.eos_mask(token_ids).any())

    def first_eos_index(self, token_ids: torch.Tensor) -> int | None:
        indices = self.eos_mask(token_ids).flatten().nonzero(as_tuple=True)[0]
        return int(indices[0].item()) if indices.numel() else None

    def new_state(self, device: torch.device) -> DiffusionGemmaSamplingState:
        canvas = torch.randint(
            0,
            self.config.vocab_size,
            (1, self.config.canvas_length),
            dtype=torch.long,
            device=device,
        )
        return DiffusionGemmaSamplingState(canvas=canvas, argmax_canvas=canvas.clone())

    def new_batch_state(
        self, batch_size: int, device: torch.device, generators=None
    ) -> DiffusionGemmaBatchSamplingState:
        if generators is None:
            canvas = torch.randint(
                0,
                self.config.vocab_size,
                (int(batch_size), self.config.canvas_length),
                dtype=torch.long,
                device=device,
            )
        else:
            if len(generators) != int(batch_size):
                raise ValueError("Diffusion-Gemma needs one generator per row")
            canvas = torch.stack([
                torch.randint(0, self.config.vocab_size, (self.config.canvas_length,), dtype=torch.long,
                              device=device, generator=generator)
                for generator in generators
            ])
        return DiffusionGemmaBatchSamplingState(
            canvas=canvas,
            argmax_canvas=canvas.clone(),
            active=torch.ones(int(batch_size), dtype=torch.bool, device=device),
            steps=torch.zeros(int(batch_size), dtype=torch.int32, device=device),
        )

    def step_batch(
        self,
        logits: torch.Tensor,
        state: DiffusionGemmaBatchSamplingState,
        embed_weight: torch.Tensor,
        vocab_start: int,
        vocab_end: int,
        normalizer: float,
        generators=None,
        row_chunk: int | None = None,
        stats: bool = False,
        seeds: torch.Tensor | None = None,
        counters: torch.Tensor | None = None,
        softcap: float | None = None,
        logits_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One denoising step of the rows of ``state``. ``softcap``: ``logits`` is the head's raw output (the
        model's ``sampler_raw_logits``) and the checkpoint's final softcap is applied here. ``seeds`` and
        ``counters`` ([rows] int64 / int32, ``canvas << 8 | step``): the step from the sampler pass of
        ``diffusion_gemma_fused`` (``_step_fused``) instead of the float32 temporaries."""
        cfg = self.config
        active = state.active
        remaining = (cfg.max_denoising_steps - state.steps).clamp_min(1).float()
        temperature = cfg.t_min + (cfg.t_max - cfg.t_min) * (
            remaining / cfg.max_denoising_steps
        )
        if seeds is not None:
            return self._step_fused(logits, state, embed_weight, vocab_start, vocab_end, normalizer,
                                    temperature, seeds, counters, softcap, row_chunk, stats, logits_rows)
        if logits_rows is not None:                     # only the fused pass reads rows through the index
            logits = logits.index_select(0, logits_rows)
        if softcap is not None:                         # what the model's _get_logits does without the raw output
            logits = torch.tanh(logits.float() / softcap) * softcap
        if generators is not None:
            return self._step_rows(logits, state, embed_weight, vocab_start, vocab_end, normalizer,
                                   temperature, generators, row_chunk, stats)
        if stats:
            raise ValueError("Diffusion-Gemma step statistics need per-row generators")
        scaled = logits.float() / temperature[:, None, None].clamp_min(1e-10)
        argmax = scaled.argmax(dim=-1)
        log_probs = scaled.log_softmax(dim=-1)
        probs = log_probs.exp()
        sampled = torch.multinomial(
            probs.reshape(-1, probs.shape[-1]), num_samples=1
        ).reshape(state.canvas.shape)
        entropy = -(probs * log_probs).sum(dim=-1)
        sorted_entropy, sorted_indices = entropy.sort(dim=-1)
        cumulative = sorted_entropy.cumsum(dim=-1)
        sorted_accept = (cumulative - sorted_entropy) <= cfg.entropy_bound
        accept = torch.zeros_like(sorted_accept)
        accept.scatter_(1, sorted_indices, sorted_accept)
        random_tokens = torch.randint(
            0,
            cfg.vocab_size,
            state.canvas.shape,
            dtype=state.canvas.dtype,
            device=state.canvas.device,
        )
        proposed_canvas = torch.where(accept, sampled, random_tokens)
        local_probs = probs[..., vocab_start:vocab_end].to(embed_weight.dtype)
        local_weight = embed_weight[: vocab_end - vocab_start]
        soft = tensor_model_parallel_all_reduce(local_probs @ local_weight) * normalizer
        return self._finish_step(state, active, argmax, entropy, proposed_canvas, soft)

    def _step_rows(self, logits, state, embed_weight, vocab_start, vocab_end, normalizer, temperature,
                   generators, row_chunk, stats=False):
        """``step_batch`` with one generator per row, ``row_chunk`` rows at a time. Per row it computes what
        the batched path computes (same operations, same order: the categorical sample, then the renoise
        tokens); a row that is no longer active draws nothing and keeps its tokens."""
        cfg = self.config
        rows = state.canvas.shape[0]
        if len(generators) != rows:
            raise ValueError("Diffusion-Gemma needs one generator per row")
        chunk = max(1, int(row_chunk or rows))
        active = state.active
        active_rows = active.tolist()                   # the host draws only for the active rows
        argmax = state.argmax_canvas.clone()
        entropy = torch.zeros(state.canvas.shape, dtype=torch.float32, device=state.canvas.device)
        proposed = state.canvas.clone()
        soft = None
        local_weight = embed_weight[: vocab_end - vocab_start]
        step_stats = (torch.zeros(rows, len(STEP_STAT_NAMES), dtype=torch.float32, device=state.canvas.device)
                      if stats else None)
        eos_index = eos_ids_on(self.eos_ids, state.canvas.device) if stats else None
        for lo in range(0, rows, chunk):
            hi = min(rows, lo + chunk)
            scaled = logits[lo:hi].float() / temperature[lo:hi, None, None].clamp_min(1e-10)
            argmax[lo:hi] = scaled.argmax(dim=-1)
            log_probs = scaled.log_softmax(dim=-1)
            del scaled
            probs = log_probs.exp()
            entropy[lo:hi] = -(probs * log_probs).sum(dim=-1)
            if stats:
                top = log_probs.max(dim=-1).values.exp()
                eos = probs.index_select(-1, eos_index).sum(dim=-1)
                ent = entropy[lo:hi]
                step_stats[lo:hi, :6] = torch.stack(
                    (top.mean(-1), top.min(-1).values, eos.max(-1).values, eos.sum(-1), ent.mean(-1),
                     ent.max(-1).values), dim=1)
            del log_probs
            for row in range(lo, hi):
                if not active_rows[row]:
                    continue
                generator = generators[row]
                sampled = torch.multinomial(probs[row - lo], num_samples=1, generator=generator).squeeze(-1)
                row_entropy = entropy[row]
                sorted_entropy, sorted_indices = row_entropy.sort(dim=-1)
                cumulative = sorted_entropy.cumsum(dim=-1)
                sorted_accept = (cumulative - sorted_entropy) <= cfg.entropy_bound
                accept = torch.zeros_like(sorted_accept)
                accept.scatter_(0, sorted_indices, sorted_accept)
                random_tokens = torch.randint(0, cfg.vocab_size, (state.canvas.shape[1],),
                                              dtype=state.canvas.dtype, device=state.canvas.device,
                                              generator=generator)
                proposed[row] = torch.where(accept, sampled, random_tokens)
                if stats:
                    step_stats[row, 6] = accept.sum()
            local_probs = probs[..., vocab_start:vocab_end].to(embed_weight.dtype)
            del probs
            part = tensor_model_parallel_all_reduce(local_probs @ local_weight) * normalizer
            if soft is None:
                soft = part.new_empty((rows, *part.shape[1:]))
            soft[lo:hi] = part
        state.last_stats = step_stats
        return self._finish_step(state, active, argmax, entropy, proposed, soft)

    def _step_fused(self, logits, state, embed_weight, vocab_start, vocab_end, normalizer, temperature,
                    seeds, counters, softcap, row_chunk, stats=False, logits_rows=None):
        """``_step_rows`` from ``diffusion_gemma_fused.gemma_sample_pass``: per position the argmax, a Gumbel-max
        sample and the renoise token from the request's stateless Philox stream (seed; counter ``canvas << 8 |
        step``), the entropy and the bfloat16 probabilities, in two reads of the head's output; the
        self-conditioning product on those probabilities, ``row_chunk`` rows at a time. The acceptance (positions
        in order of entropy, each accepted while the entropy of the lower ones is within the bound) is the
        reference's expressions over all rows at once. Rows that are no longer active keep their tokens."""
        from fluxserve.backend.distributed import get_tensor_model_parallel_group, get_tensor_model_parallel_world_size
        from fluxserve.backend.execution.decoders.diffusion_gemma_fused import (
            gemma_sample_pass,
            gemma_sample_pass1,
            gemma_topk_sc,
            gemma_vocab_parallel_merge,
        )
        from fluxserve.backend.layers.fused_ops import sc_tail, sc_topk

        cfg = self.config
        rows = state.canvas.shape[0]
        if seeds.shape[0] != rows or counters is None or counters.shape[0] != rows:
            raise ValueError("Diffusion-Gemma's fused step needs one seed and one counter per row")
        chunk = max(1, int(row_chunk or rows))
        active = state.active
        temperature = temperature.clamp_min(1e-10)
        parts, soft = [], None
        local_weight = embed_weight[: vocab_end - vocab_start]
        # --gemma-sc-topk (approximate) and --fused-ops onepass (exact up to rounding) read the head's output once;
        # both need the softcap, which bounds the logits
        topk = sc_topk() if softcap is not None else 0
        onepass = softcap is not None and (topk > 0 or fused_op("onepass"))
        warps = 8 if fused_op("sampler") else None       # --fused-ops sampler
        # tensor parallelism with the head's output left on its rank (the model's vocab_parallel_logits): each rank
        # reads its slice of the vocabulary and the ranks' partial results are merged (gemma_vocab_parallel_merge)
        world = get_tensor_model_parallel_world_size()
        vocab_global = int(cfg.vocab_size)
        vpar = world > 1 and logits.shape[-1] == vocab_end - vocab_start and logits.shape[-1] < vocab_global
        if vpar and not onepass:
            raise RuntimeError("the vocabulary-parallel sampler needs the one-read pass (the softcap, with "
                               "--gemma-sc-topk or --fused-ops onepass)")
        for lo in range(0, rows, chunk):
            hi = min(rows, lo + chunk)
            src = logits if logits_rows is not None else logits[lo:hi]
            rix = None if logits_rows is None else logits_rows[lo:hi]
            if vpar:
                (argmax, sample, noise, big, norm, tbig, probs, _, tk_ids, tk_val,
                 gtop) = gemma_sample_pass1(
                    src, temperature[lo:hi], seeds[lo:hi], counters[lo:hi], softcap=softcap,
                    probs_dtype=embed_weight.dtype, write_probs=topk == 0, topk=topk, row_index=rix,
                    num_warps=warps, vocab_offset=vocab_start, vocab_global=vocab_global, partial=True)
                ref = (float(softcap) / temperature[lo:hi].float())[:, None].expand_as(big)
                argmax, sample, big, norm, entropy, tk_ids, tk_p, pscale = gemma_vocab_parallel_merge(
                    argmax, sample, big, norm, tbig, gtop, tk_ids, tk_val, get_tensor_model_parallel_group(), world,
                    ref=ref)
            elif onepass:
                argmax, sample, noise, big, norm, entropy, probs, pscale, tk_ids, tk_p = gemma_sample_pass1(
                    src, temperature[lo:hi], seeds[lo:hi], counters[lo:hi], softcap=softcap,
                    probs_dtype=embed_weight.dtype, write_probs=topk == 0, topk=topk, row_index=rix,
                    num_warps=warps)
            else:
                argmax, sample, noise, big, norm, entropy, probs = gemma_sample_pass(
                    src, temperature[lo:hi], seeds[lo:hi], counters[lo:hi], softcap=softcap,
                    probs_dtype=embed_weight.dtype, row_index=rix, num_warps=warps)
                pscale = None
            parts.append((argmax, sample, noise, big, norm, entropy))
            if topk:
                tail = (self._sc_tail_row(local_weight, vocab_global if vpar else logits.shape[-1])
                        if sc_tail() == "mean" else None)
                part = tensor_model_parallel_all_reduce(
                    gemma_topk_sc(tk_ids, tk_p, local_weight, vocab_start, vocab_end, tail=tail)) * normalizer
                if not vpar:
                    self._sc_probe(src, rix, temperature[lo:hi], seeds[lo:hi], counters[lo:hi], softcap,
                                   embed_weight, local_weight, vocab_start, vocab_end, normalizer, tk_ids, tk_p, part)
            elif pscale is not None:        # probabilities exp(x - cap/T): the product times exp(cap/T - big) / S
                local_probs = probs if vpar else probs[..., vocab_start:vocab_end]
                part = tensor_model_parallel_all_reduce(local_probs @ local_weight)
                part = (part.float() * (pscale[..., None] * normalizer)).to(part.dtype)
            else:
                part = tensor_model_parallel_all_reduce(probs[..., vocab_start:vocab_end] @ local_weight) * normalizer
            del probs
            if soft is None:
                soft = part.new_empty((rows, *part.shape[1:]))
            soft[lo:hi] = part
        argmax, sample, noise, big, norm, entropy = (torch.cat(items) for items in zip(*parts))
        sorted_entropy, order = entropy.sort(dim=-1)
        cumulative = sorted_entropy.cumsum(dim=-1)
        accept = torch.zeros_like(sorted_entropy, dtype=torch.bool)
        accept.scatter_(1, order, (cumulative - sorted_entropy) <= cfg.entropy_bound)
        proposed = torch.where(active[:, None], torch.where(accept, sample, noise), state.canvas)
        if stats:
            top = norm.reciprocal()                     # the top-1 probability of a position
            eos_index = eos_ids_on(self.eos_ids, logits.device)
            if vpar:                        # each EOS id's column from the rank that holds it
                mine = (eos_index >= vocab_start) & (eos_index < vocab_end)
                local = (eos_index - vocab_start).clamp(0, logits.shape[-1] - 1)
                eos_logits = logits.index_select(-1, local).float() * mine.to(torch.float32)
                eos_logits = tensor_model_parallel_all_reduce(eos_logits)
            else:
                eos_logits = logits.index_select(-1, eos_index)
            if logits_rows is not None:
                eos_logits = eos_logits.index_select(0, logits_rows)
            eos_logits = eos_logits.float()
            if softcap is not None:
                eos_logits = torch.tanh(eos_logits / softcap) * softcap
            eos = ((eos_logits / temperature[:, None, None] - big[..., None]).exp() / norm[..., None]).sum(-1)
            state.last_stats = torch.stack(
                (top.mean(-1), top.min(-1).values, eos.max(-1).values, eos.sum(-1), entropy.mean(-1),
                 entropy.max(-1).values, (accept & active[:, None]).sum(-1).float()), dim=1)
        else:
            state.last_stats = None
        return self._finish_step(state, active, argmax, entropy, proposed, soft)

    def _sc_tail_row(self, local_weight, vocab):
        """--gemma-sc-tail mean: this rank's share of the embedding's mean row (its rows' sum over the whole
        vocabulary, so the ranks' shares add up to the mean), float32, computed once per weight."""
        key = (local_weight.data_ptr(), tuple(local_weight.shape), int(vocab))
        cached = getattr(self, "_sc_tail_cache", None)
        if cached is None or cached[0] != key:
            cached = (key, local_weight.float().sum(0) / float(vocab))
            self._sc_tail_cache = cached
        return cached[1]

    def _sc_probe(self, src, rix, temperature, seeds, counters, softcap, embed_weight, local_weight, vocab_start,
                  vocab_end, normalizer, tk_ids, tk_p, part):
        """FLUX_SC_PROBE=N: every N-th top-k step, the same positions' exact self-conditioning (two
        reads, the whole vocabulary) beside the top-k one, logged: the positions' relative L2 errors without and
        with the mean tail, and the dropped probability mass. A measurement only; the step keeps the top-k one."""
        every = int(os.environ.get("FLUX_SC_PROBE", "0") or 0)
        if every <= 0:
            return
        self._sc_probe_calls = getattr(self, "_sc_probe_calls", 0) + 1
        if self._sc_probe_calls % every:
            return
        from fluxserve.backend.execution.decoders.diffusion_gemma_fused import gemma_sample_pass
        from fluxserve.backend.layers.fused_ops import sc_tail

        probs = gemma_sample_pass(src, temperature, seeds, counters, softcap=softcap,
                                  probs_dtype=embed_weight.dtype, row_index=rix)[6]
        exact = tensor_model_parallel_all_reduce(probs[..., vocab_start:vocab_end] @ local_weight).float() * normalizer
        del probs
        mass = tk_p.float().sum(-1)
        tail = (1.0 - mass).clamp_min(0.0)
        mean_row = tensor_model_parallel_all_reduce(self._sc_tail_row(local_weight, src.shape[-1]).clone())
        plain = part.float()
        if sc_tail() == "mean":                 # the step's own part already holds the mean tail
            plain = plain - tail[..., None] * mean_row * normalizer
        with_mean = plain + tail[..., None] * mean_row * normalizer
        ref = exact.norm(dim=-1).clamp_min(1e-30)
        e_plain = ((plain - exact).norm(dim=-1) / ref).flatten()
        e_mean = ((with_mean - exact).norm(dim=-1) / ref).flatten()
        q = torch.tensor([0.5, 0.9, 0.99], device=e_plain.device)
        stats = torch.cat((e_plain.quantile(q), e_plain.max().view(1), e_mean.quantile(q), e_mean.max().view(1),
                           tail.flatten().quantile(q), tail.max().view(1), (tail > 0.01).float().mean().view(1)))
        v = [round(float(x), 6) for x in stats.cpu()]
        logger.info("sc_probe k=%d call=%d positions=%d: rel err top-k p50/p90/p99/max %s; with mean tail %s; "
                    "dropped mass p50/p90/p99/max %s; share of positions dropping >1%% %s",
                    tk_ids.shape[-1], self._sc_probe_calls, e_plain.numel(), v[0:4], v[4:8], v[8:12], v[12])

    def _finish_step(self, state, active, argmax, entropy, proposed_canvas, soft):
        cfg = self.config
        state.canvas = torch.where(active[:, None], proposed_canvas, state.canvas)
        state.argmax_canvas = torch.where(active[:, None], argmax, state.argmax_canvas)
        state.steps += active.to(state.steps.dtype)

        state.history.append(state.argmax_canvas.clone())
        if len(state.history) > cfg.stability_threshold:
            state.history.pop(0)
        if len(state.history) >= cfg.stability_threshold:
            reference = state.history[0]
            stable = (
                torch.stack(
                    [(item == reference).all(dim=-1) for item in state.history[1:]],
                    dim=0,
                ).all(dim=0)
                if len(state.history) > 1
                else torch.ones_like(active)
            )
        else:
            stable = torch.zeros_like(active)
        confident = entropy.mean(dim=-1) < cfg.confidence_threshold
        converged = active & (
            (stable & confident) | (state.steps >= cfg.max_denoising_steps)
        )

        if state.soft_embeds is None:
            state.soft_embeds = soft
        else:
            state.soft_embeds = torch.where(
                active[:, None, None], soft, state.soft_embeds
            )
        state.canvas = torch.where(converged[:, None], state.argmax_canvas, state.canvas)
        state.active &= ~converged
        return converged

    def step(
        self,
        logits: torch.Tensor,
        state: DiffusionGemmaSamplingState,
        embed_weight: torch.Tensor,
        vocab_start: int,
        vocab_end: int,
        normalizer: float,
    ) -> bool:
        cfg = self.config
        remaining = max(cfg.max_denoising_steps - state.step, 1)
        temperature = cfg.t_min + (cfg.t_max - cfg.t_min) * (
            remaining / cfg.max_denoising_steps
        )
        scaled = logits.float() / max(temperature, 1e-10)
        argmax = scaled.argmax(dim=-1)

        log_probs = scaled.log_softmax(dim=-1)
        probs = log_probs.exp()
        sampled = torch.multinomial(
            probs.reshape(-1, probs.shape[-1]), num_samples=1
        ).reshape(state.canvas.shape)
        entropy = -(probs * log_probs).sum(dim=-1)
        sorted_entropy, sorted_indices = entropy.sort(dim=-1)
        cumulative = sorted_entropy.cumsum(dim=-1)
        # Match Transformers: each position is accepted when the entropy of
        # all lower-entropy positions is within the sampler budget.
        sorted_accept = (cumulative - sorted_entropy) <= cfg.entropy_bound
        accept = torch.zeros_like(sorted_accept)
        accept.scatter_(1, sorted_indices, sorted_accept)
        random_tokens = torch.randint(
            0,
            cfg.vocab_size,
            state.canvas.shape,
            dtype=state.canvas.dtype,
            device=state.canvas.device,
        )
        state.canvas = torch.where(accept, sampled, random_tokens)
        state.argmax_canvas = argmax
        state.step += 1

        state.history.append(argmax.clone())
        if len(state.history) > cfg.stability_threshold:
            state.history.pop(0)
        stable = len(state.history) >= cfg.stability_threshold and all(
            torch.equal(state.history[0], item) for item in state.history[1:]
        )
        confident = bool(entropy.mean().item() < cfg.confidence_threshold)
        converged = (stable and confident) or state.step >= cfg.max_denoising_steps

        local_probs = probs[..., vocab_start:vocab_end].to(embed_weight.dtype)
        local_weight = embed_weight[: vocab_end - vocab_start]
        soft = local_probs @ local_weight
        state.soft_embeds = tensor_model_parallel_all_reduce(soft) * normalizer
        if converged:
            state.canvas = state.argmax_canvas.clone()
        return converged


def select_rows(state: DiffusionGemmaBatchSamplingState, rows) -> DiffusionGemmaBatchSamplingState:
    """The rows ``rows`` of a batch state, with their acceptance history: what the decoder computes for a row
    does not depend on the other rows, so a converged row can leave the batch (continuous batching)."""
    index = torch.as_tensor(rows, dtype=torch.long, device=state.canvas.device)
    return DiffusionGemmaBatchSamplingState(
        canvas=state.canvas.index_select(0, index),
        argmax_canvas=state.argmax_canvas.index_select(0, index),
        active=state.active.index_select(0, index),
        steps=state.steps.index_select(0, index),
        soft_embeds=None if state.soft_embeds is None else state.soft_embeds.index_select(0, index),
        history=[item.index_select(0, index) for item in state.history],
    )


__all__ = [
    "DiffusionGemmaDecoder",
    "DiffusionGemmaSamplingConfig",
    "DiffusionGemmaSamplingState",
    "DiffusionGemmaBatchSamplingState",
    "normalize_eos_ids",
    "select_rows",
]
