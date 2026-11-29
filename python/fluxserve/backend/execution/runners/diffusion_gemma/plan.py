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

"""Diffusion-Gemma's part of a plan of a fixed number of forwards (``plan_loop.run_plan``).

A canvas starts as noise from the request's own generator; denoising forwards (bidirectional over the prefix and the
canvas, self-conditioning) run until the decoder accepts it; the next forward commits it, causal, next to the other
rows' denoising steps, and the request goes on with a new canvas drawn at once (kept for the next plan when the
request's pages do not cover it yet). The rows' canvases live in the runner's ``_gemma_canvases`` by request
(``serving.py``, ``_Canvas``), so a canvas that a plan leaves open goes on in the next plan that holds its request.

The decoder's step is ``step_batch``, one call per acceptance-history length (the rows of a call share the batch
state's history); its accept flags, its statistics and the committing rows' tokens come back in the plan loop's one
read, and the first canvas's mask vector is kept on the device until the plan ends.

With ``--decode-fuse-commit`` a committing row's next canvas is drawn just before the commit's forward and takes its
first denoising step in it, as a second row of the request's slot: its attention sees the commit's keys, because every
row's KV is written before any row attends, and the request's draws come in the same order (the commit draws nothing).
The commit then costs no forward of its own on the request's path, unless the canvas is the request's last (its token
limit, or an EOS in it), the next canvas has no page yet, or the forward has no free row (``--decode-fuse-rows``)."""

from __future__ import annotations

import logging
import time

import torch

from fluxserve.backend.execution.decoders.diffusion_gemma import DiffusionGemmaBatchSamplingState, step_record
from fluxserve.backend.execution.plan_loop import device_index, device_tensor, fused_forward_rows
from fluxserve.backend.layers.fused_ops import fused as fused_op
from fluxserve.backend.metrics.block_stats import block_summary, commit_record
from fluxserve.backend.metrics.step_profile import get_step_profile

logger = logging.getLogger(__name__)


class GemmaPlanModel:
    """Diffusion-Gemma's part of a plan (the module docstring)."""

    continue_last = False                               # rows stay in place (the fused mask sorts denoising first)
    check_cover = False                                 # the slot's pages are the cache's (``_covered_positions``)

    def __init__(self, runner, cache, collect: bool):
        self.runner = runner
        self.cache = cache
        self.decoder = runner.decoder
        self.unit = int(runner.decoder.config.canvas_length)
        self.page_size = int(cache.page_size)
        self.eos_ids = frozenset(int(t) for t in runner.decoder.eos_ids)
        self.drop_id = int(runner.decoder.pad_id)
        self.collect = bool(collect)
        self.collect_stats = self.collect
        self.held = runner.__dict__.setdefault("_gemma_canvases", {})
        self.generators = {}
        self.fused = bool(getattr(runner, "gemma_fused_sampler", False))
        self.seeds = runner.__dict__.get("_gemma_seeds", {})
        self.tap_layer = int(getattr(runner, "mask_vector_layer", 0) or 0)
        embed = runner.model.model.embed_tokens
        self.embed, self.shard = embed, embed.shard_indices
        self.offsets = torch.arange(self.unit, dtype=torch.long, device=runner.device)
        self.spare = runner._serving_slots()
        self.profile = get_step_profile()               # FLUX_STEP_PROFILE (metrics/step_profile.py)
        # --decode-fuse-commit (module docstring): the most rows a forward holds; 0 without the option
        self.max_rows = fused_forward_rows(runner.server_args)
        self.fuse = self.max_rows > 0
        if self.fuse:
            self.eos_t = torch.tensor(sorted(self.eos_ids), dtype=torch.long, device=runner.device)
        self.frows: list = []                           # the forward's (PlanRow, canvas) pairs
        self.fused_next: dict = {}

    def cover(self, pages, slot, page_size) -> int:
        return self.runner._covered_positions(self.cache, slot)

    def block_start(self, state) -> int:
        return len(state.input_ids) + int(state.current_decode_block) * self.unit

    def open(self, rows) -> None:
        runner = self.runner
        discard = bool(getattr(runner.server_args, "preempt_discard_canvas", False))
        for r in rows:
            key = str(r.rid)
            block = int(r.state.current_decode_block)
            generator = self.generators[id(r)] = runner._request_generator(r.state)
            row = self.held.get(key)
            if row is None or row.prefix != r.start or row.block != block:
                if (row is not None or r.begin) and not discard:
                    logger.warning("request %s: the paused canvas at %d is not held; decoding it again", r.rid, r.start)
                r.begin = 0
                r.block_fused = False                   # the canvas starts from noise again
                row = self.held[key] = runner._start_canvas(r.rid, r.slot, block, r.start, generator, self.collect)
            else:                                       # a held canvas (paused, or kept across a preemption)
                r.begin = -max(-r.begin, int(row.steps))   # has its own steps
            row.slot = int(r.slot)
            r.model = row
        self.rows = rows
        self.seeds = runner.__dict__.get("_gemma_seeds", {})
        if self.profile is not None:
            self.profile.begin_plan()

    def transitions(self, live) -> list:
        """The committing rows of this forward whose next canvas takes its first step next to the commit: the request
        goes on past this canvas (below its token limit, no EOS in it), the next canvas's pages are held, and the
        forward has a row for it."""
        room = self.max_rows - len(live)
        trans = []
        for r in live:
            row, state = r.model, r.state
            if len(trans) >= room:
                break
            if row.phase != "commit" or row.prefix + 2 * self.unit > r.cover:
                continue
            if (int(state.current_decode_block) + r.blocks + 1) * self.unit >= state.max_new_tokens:
                continue                                # this canvas may be the request's last
            if row.eos and not state.ignore_eos:
                continue
            trans.append(r)
        return trans

    def forward(self, live, forward):
        runner, cache, unit = self.runner, self.cache, self.unit
        if fused_op("mask"):                            # denoising rows first: a mixed forward's attention is two
            live.sort(key=lambda r: r.model.phase != "denoise")   # runs of FlashInfer's own modes
        frows = [(r, r.model) for r in live]
        self.fused_next = {}
        if self.fuse:
            # the next canvases, drawn now from their requests' generators (a commit draws nothing), after the
            # denoising rows: still ahead of the commits for the fused mask
            nexts = [(r, runner._start_canvas(r.rid, r.model.slot, r.model.block + 1, r.model.prefix + unit,
                                              self.generators[id(r)], self.collect)) for r in self.transitions(live)]
            self.fused_next = {id(r): nxt for r, nxt in nexts}
            denoising = sum(1 for r in live if r.model.phase == "denoise") if fused_op("mask") else len(live)
            frows = frows[:denoising] + nexts + frows[denoising:]
        self.frows = frows
        rows = [row for _, row in frows]
        n = len(rows)
        phases = [row.phase for row in rows]
        if self.profile is not None:
            self.profile.begin()
            self.profile.count("denoise_forwards")
            self.profile.count("denoise_rows", n)
        prefixes = [row.prefix for row in rows]
        self.logit_pos = None                           # set when the head runs on a subset of rows
        ids = torch.stack([row.canvas for row in rows])     # a committing row's canvas is its tokens
        positions = torch.tensor(prefixes, dtype=torch.long, device=runner.device).unsqueeze(1) + self.offsets
        meta = dict(seq_ids=[row.slot for row in rows], q_offsets=prefixes, q_lens=[unit] * n,
                    kv_lens=[p + unit for p in prefixes], max_q_len=unit)
        self.denoising = [i for i, phase in enumerate(phases) if phase == "denoise"]
        self.committing = [i for i, phase in enumerate(phases) if phase == "commit"]
        soft = None
        if self.denoising:
            softs = [rows[i].soft for i in self.denoising]
            soft = None if all(x is None for x in softs) else torch.stack(
                [x if x is not None else torch.zeros_like(next(y for y in softs if y is not None)) for x in softs])
        if not self.committing:
            output = runner._gemma_decode_forward(
                phase="denoise", input_ids=ids, inputs_embeds=runner.model.embed_with_self_conditioning(ids, soft),
                position_ids=positions, cache=cache, metadata=cache.build_metadata(phase="denoise", **meta),
                dummy_seq_id=self.spare)
        elif getattr(runner, "gemma_mixed_graphs", False):
            # --gemma-mixed-graphs: committing rows, alone or next to denoising ones, replay a mixed graph (each row's
            # causality in its attention); the embeddings are made here, the denoising rows' with self-conditioning;
            # the head covers every row, so a live row's logits row is its own (logit_pos None)
            c_index = device_index(self.committing, runner.device)
            c_embeds = runner.model.model.embed_input_ids(ids.index_select(0, c_index))
            embeds = c_embeds.new_empty((n, *c_embeds.shape[1:]))
            embeds.index_copy_(0, c_index, c_embeds)
            if self.denoising:
                d_index = device_index(self.denoising, runner.device)
                embeds.index_copy_(0, d_index, runner.model.embed_with_self_conditioning(ids.index_select(0, d_index),
                                                                                         soft))
            output = runner._gemma_decode_forward(
                phase="mixed", input_ids=ids, inputs_embeds=embeds, position_ids=positions, cache=cache,
                metadata=cache.build_metadata(phase="mixed", phases=phases, **meta), dummy_seq_id=self.spare)
        elif not self.denoising:
            output = runner._gemma_decode_forward(
                phase="commit", input_ids=ids, inputs_embeds=None, position_ids=positions, cache=cache,
                metadata=cache.build_metadata(phase="commit", **meta), dummy_seq_id=self.spare)
        else:                                           # one forward, a causal mask for the committing rows
            d_index = torch.tensor(self.denoising, dtype=torch.long, device=runner.device)
            c_index = torch.tensor(self.committing, dtype=torch.long, device=runner.device)
            d_embeds = runner.model.embed_with_self_conditioning(ids.index_select(0, d_index), soft)
            embeds = d_embeds.new_empty((n, *d_embeds.shape[1:]))
            embeds.index_copy_(0, d_index, d_embeds)
            embeds.index_copy_(0, c_index, runner.model.model.embed_input_ids(ids.index_select(0, c_index)))
            metadata = cache.build_metadata(phase="mixed", phases=phases, **meta)
            # --fused-ops rows: the head on the denoising rows only; their logits rows follow
            # ``denoising``'s order (logit_pos maps a live row to its logits row)
            rows_only = fused_op("rows")
            if rows_only:
                self.logit_pos = {row: k for k, row in enumerate(self.denoising)}
            output = runner._forward_model(
                input_ids=ids, inputs_embeds=embeds, position_ids=positions, past_key_values=cache,
                use_cache=True, attention_mask=None, forward_batch=runner._paged_batch(metadata, prefill=False),
                **({"logit_rows": d_index} if rows_only else {}))
        if self.profile is not None:
            self.profile.mark("denoise_forward")
        return output

    def first_rows(self, live, forward):
        if not self.tap_layer:
            return []
        # a request's first canvas is never a next canvas, so these positions are the live rows' too
        return [i for i in self.denoising if self.frows[i][1].block == 0 and self.frows[i][1].steps == 0]

    def vectors(self, live, output, positions):
        """The mean of the tapped layer over the first canvas' positions (``_first_canvas_vectors``), on the device."""
        replayed = hasattr(output, "tap")               # a graph replay returns its own tap buffer (or None)
        tap = output.tap if replayed else self.runner.model.model.tap
        if tap is None:
            return None
        hidden = tap.reshape(-1, self.unit, tap.shape[-1])
        return hidden.index_select(0, device_index(positions, hidden.device)).float().mean(1)

    def step(self, live, output, forward):
        """One flat float64 tensor: per history group, each member's accept flag (then its statistics); then per
        committing row its canvas."""
        runner, device = self.runner, self.runner.device
        parts = []
        self.groups = []
        if self.denoising:
            groups: dict[int, list[int]] = {}           # one acceptance-history length a group (the batch state's)
            for i in self.denoising:
                groups.setdefault(len(self.frows[i][1].history), []).append(i)
            for members in groups.values():
                index = device_index([self.logit_pos[i] for i in members] if self.logit_pos is not None else members,
                                     device)
                group = [self.frows[i][1] for i in members]
                sampling = DiffusionGemmaBatchSamplingState(
                    canvas=torch.stack([r.canvas for r in group]),
                    argmax_canvas=torch.stack([r.argmax for r in group]),
                    active=torch.ones(len(group), dtype=torch.bool, device=device),
                    steps=device_tensor([r.steps for r in group], torch.int32, device),
                    history=[torch.stack([r.history[k] for r in group]) for k in range(len(group[0].history))],
                )
                extra = {}
                if self.fused:
                    extra = dict(
                        seeds=device_tensor([self.seeds[r.rid] for r in group], torch.int64, device),
                        counters=device_tensor([r.block * 256 + r.steps for r in group], torch.int32, device))
                # --fused-ops rows: the fused pass reads the group's rows through the index
                by_index = self.fused and fused_op("rows")
                converged = self.decoder.step_batch(
                    output.logits if by_index else output.logits.index_select(0, index), sampling,
                    self.embed.weight, self.shard.org_vocab_start_index, self.shard.org_vocab_end_index,
                    runner.model.model.normalizer, generators=[self.generators[id(self.frows[i][0])] for i in members],
                    row_chunk=runner.gemma_row_chunk, stats=self.collect, softcap=runner._sampler_softcap(), **extra,
                    **({"logits_rows": index} if by_index else {}))
                for k, r in enumerate(group):
                    r.canvas, r.argmax = sampling.canvas[k], sampling.argmax_canvas[k]
                    r.steps = int(r.steps) + 1
                    r.soft = sampling.soft_embeds[k]
                    r.history = [h[k] for h in sampling.history]
                values = (torch.cat((converged.float().unsqueeze(1), sampling.last_stats), dim=1) if self.collect
                          else converged.float().unsqueeze(1))
                if self.fuse:                           # and whether the canvas the commit would write holds an EOS
                    eos = torch.isin(sampling.argmax_canvas, self.eos_t).any(1).float().unsqueeze(1)
                    values = torch.cat((values, eos), dim=1)
                parts.append(values.to(torch.float64).reshape(-1))
                self.groups.append((members, values.shape[1]))
        if self.profile is not None:
            self.profile.mark("decode_step")
        if self.committing:
            parts.append(torch.stack([self.frows[i][1].canvas for i in self.committing]).to(torch.float64).reshape(-1))
        return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float64, device=device)

    def read(self, live, host, forward, started):
        at = 0
        n = len(self.frows)
        ms = round((time.perf_counter() - started) * 1000.0, 4)
        for members, width in self.groups:
            for k, i in enumerate(members):
                values = host[at + k * width:at + (k + 1) * width]
                r = self.frows[i][1]
                if self.collect:
                    r.records.append(step_record(values[1:], ms=ms, rows=n, masks=self.unit))
                if values[0]:
                    r.phase = "commit"                  # its canvas is now the argmax canvas
                    if self.fuse:
                        r.eos = bool(values[-1])
            at += width * len(members)
        done = []
        self.done_blocks, self.done_stats = [], []
        for i in self.committing:
            r = self.frows[i][0]
            row = r.model
            block = [int(v) for v in host[at:at + self.unit]]
            at += self.unit
            stat = None
            if row.records is not None:                 # the commit forward: the step without live positions
                row.records.append(commit_record(round((time.perf_counter() - started) * 1000.0, 4), n))
                stat = block_summary(row.records)
            done.append(r)
            self.done_blocks.append(block)
            self.done_stats.append(stat)
        if self.profile is not None:
            self.profile.mark("commit_step")
        return done

    def idle(self, live, forward):
        pass

    def blocks(self, done, host):
        return self.done_blocks

    def block_stats(self, done):
        return self.done_stats

    def completion(self, r, block):
        state = r.state
        emitted = (int(state.current_decode_block) + r.blocks) * self.unit
        take = max(0, min(self.unit, state.max_new_tokens - emitted))
        return block[:take], emitted + take >= state.max_new_tokens

    def published(self, r, block):
        r.kv.extend(block)                              # what the commit wrote into the KV, pads included

    def advance(self, go_on, done, forward):
        """A finished request's canvas is done; every other committed request draws its next canvas now, from its own
        generator: the live one when it goes on, the held one for the next plan when its pages do not cover it yet.
        A next canvas that already took its first step next to the commit is the request's canvas now."""
        for r in done:
            row = r.model
            nxt = self.fused_next.pop(id(r), None)
            if r.finished:
                row.phase = "done"
                if nxt is not None:                     # its step was spent on a request that ended
                    r.dropped += 1
                continue
            if nxt is not None:
                r.begin = forward - 1
                r.block_fused = True
                r.fused += 1
            else:
                nxt = self.runner._start_canvas(r.rid, row.slot, row.block + 1, row.prefix + self.unit,
                                                self.generators[id(r)], self.collect)
            self.held[str(r.rid)] = nxt
            r.model = nxt

    def end(self, rows, live, forwards):
        pass

    def check(self, live, forwards):
        if self.profile is not None:
            self.profile.end_plan(model="gemma", rows=len(self.rows))

    def reserve(self, r, lookahead, max_forwards):
        return self.runner._reserve_tokens(r.state, r.blocks, self.held.get(str(r.rid)), max_forwards)

    def close(self, rows, live):
        for r in rows:
            row = self.held.get(str(r.rid))
            paused = row is not None and row.phase in ("denoise", "commit") and not r.finished
            if not paused:
                self.held.pop(str(r.rid), None)

    def extra(self, r):
        return {"kv_token_ids": r.kv if self.runner._gemma_paged_kv() else None}
