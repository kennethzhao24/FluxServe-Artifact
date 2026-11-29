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

"""Nemotron-Labs-Diffusion's part of a plan of a fixed number of forwards (``plan_loop.run_plan``).

A block starts with the seed token that the previous block's commit sampled, then masks (the thinking budget's marker
where due); denoising forwards resolve it; a row whose block resolves, or holds a terminal EOS, commits it in the next
forward, causal, next to the other rows' denoising steps (``NEMOTRON_MIXED``), and that commit samples the next seed.
The row's state between plans is the runner's ``RowState`` by request (``_plan_rows``).

The step is the decoder's own selection (``NemotronThresholdDecoder.select``), batched over the rows that share a
sampling: every row at temperature 0 together (argmax, no generator), a row with its own generator alone, in the
rows' order; the update is ``torch.where(transfer, predicted, block)``, the masked assignment's values without its
host wait. A forward's flags (resolved, terminal), its denoising statistics, its committing rows' tokens and their
next seeds come back in the plan loop's one read; the next block then starts on the host's copy of its seed.

With ``--decode-head-masked`` the forward returns the final hidden states and the step applies the vocabulary head where
it reads it, in one product: the masked positions of the greedy rows (their number known from the last read, so found
on the device without a wait: ``masked_positions``), every position of a row with its own generator (it draws over the
whole block), and the last position of a committing row (its next seed)."""

from __future__ import annotations

import logging
import os
import time

import torch

from fluxserve.backend.execution.decoders.llada.fused_step import masked_positions
from fluxserve.backend.execution.decoders.nemotron import sample_tokens
from fluxserve.backend.execution.plan_loop import device_index, fail
from fluxserve.backend.metrics.block_stats import (
    STAT_NAMES,
    block_summary,
    commit_record,
    step_record,
    step_stats,
    step_stats_masked,
)
from fluxserve.backend.metrics.step_profile import get_step_profile

logger = logging.getLogger(__name__)


def _greedy(row) -> bool:
    """A row at temperature 0: its tokens are argmax's and it draws from no generator."""
    return row.sampling is None or float(row.sampling.temperature) == 0


class NemotronPlanModel:
    """Nemotron's part of a plan (the module docstring)."""

    continue_last = False                               # rows stay in place

    def __init__(self, runner, collect: bool):
        from fluxserve.backend.execution.runners.nemotron.utils import COMMIT, DENOISE, DONE

        self.COMMIT, self.DENOISE, self.DONE = COMMIT, DENOISE, DONE
        self.runner = runner
        self.unit = int(runner.block_length)
        self.page_size = int(runner.past_key_values.page_size)
        decoder = runner.decoder
        self.decoder = decoder
        self.mask_id = int(decoder.mask_id)
        self.drop_id = self.mask_id
        self.eos_ids = frozenset(int(value) for value in decoder.eos_ids)
        self.collect = bool(collect)
        self.collect_stats = self.collect
        self.held = runner.__dict__.setdefault("_plan_rows", {})
        self.profile = get_step_profile()               # FLUX_STEP_PROFILE (metrics/step_profile.py)
        self.head_masked = bool(getattr(runner, "head_masked", False))
        self.checked = False                            # the step appended its masked-count check

    check_cover = True

    def cover(self, pages, slot, page_size) -> int:
        return len(pages) * page_size

    def block_start(self, state) -> int:
        return len(state.input_ids) + int(state.current_decode_block) * self.unit

    def open(self, rows) -> None:
        for r in rows:
            key = str(r.rid)
            row = self.held.get(key)
            if row is None or row.prefix_length != r.start:
                if row is not None or r.begin:
                    logger.warning("request %s: the paused block at %d is not held; decoding it again", r.rid, r.start)
                r.begin = 0
                row = self.held[key] = self.runner._fresh_block(r.rid, r.index, r.slot, r.state, r.start, self.collect)
            row.index, row.seq_id = r.index, r.slot
            r.model = row
        unknown = [r.model for r in rows if r.model.masked_count is None]
        if self.head_masked and unknown:                # blocks the runner started on the device: one read for all
            counts = torch.stack([(row.block == self.mask_id).sum() for row in unknown]).tolist()
            for row, count in zip(unknown, counts):
                row.masked_count = int(count)
        self.rows = rows
        if self.profile is not None:
            self.profile.begin_plan()

    def forward(self, live, forward):
        from fluxserve.backend.execution.fa4_cuda_graph_runner import NEMOTRON_MIXED

        rows = [r.model for r in live]
        phases = {row.state for row in rows}
        causal = NEMOTRON_MIXED if len(phases) > 1 else (rows[0].state == self.COMMIT)
        if self.profile is not None:
            self.profile.begin()
            self.profile.count("denoise_forwards")
            self.profile.count("denoise_rows", len(rows))
        logits = self.runner._launch(rows, causal=causal, hidden=self.head_masked)
        if self.profile is not None:
            self.profile.mark("denoise_forward")
        self.denoising = [p for p, row in enumerate(rows) if row.state == self.DENOISE]
        self.committing = [p for p, row in enumerate(rows) if row.state == self.COMMIT]
        return logits

    def first_rows(self, live, forward):
        return [p for p in self.denoising if live[p].model.first_block and live[p].model.denoise_steps == 0]

    def vectors(self, live, out, positions):
        vectors = getattr(self.runner, "last_mask_vector", None)
        return None if vectors is None else vectors.index_select(0, device_index(positions, vectors.device))

    def step(self, live, logits, forward):
        """One flat float64 tensor: per denoising row (resolved, terminal, masked after), then with statistics per
        denoising row (masked before, masked after, the step's statistics), then per committing row (seed, its block);
        with --decode-head-masked (``logits`` are then the hidden states) one more value, the masked-count check."""
        if self.head_masked:
            return self._step_masked(live, logits)
        parts = []
        if self.denoising:
            rows = [live[p].model for p in self.denoising]
            index = device_index(self.denoising, logits.device)
            step_logits = logits.index_select(0, index)
            before = torch.stack([row.block for row in rows])
            n_mask = stats = None
            if self.collect:                            # the statistics of the logits this step decides on
                n_mask, stats = step_stats(before, step_logits, self.mask_id, self.decoder.eos_ids)
            groups = {}                                 # rows at temperature 0 together; a generator alone
            for k, row in enumerate(rows):
                groups.setdefault("greedy" if _greedy(row) else id(row), []).append(k)
            if len(groups) == 1:                        # the usual case: every row greedy
                predicted, transfer = self.decoder.select(step_logits, before, sampling=rows[0].sampling)
                after = torch.where(transfer, predicted, before)
            else:
                after = before.clone()
                for members in groups.values():
                    pick = device_index(members, before.device)
                    block = before.index_select(0, pick)
                    predicted, transfer = self.decoder.select(step_logits.index_select(0, pick), block,
                                                              sampling=rows[members[0]].sampling)
                    after.index_copy_(0, pick, torch.where(transfer, predicted, block))
            parts += self._decided(rows, after, n_mask, stats)
        if self.committing:
            rows = [live[p].model for p in self.committing]
            index = device_index(self.committing, logits.device)
            parts.append(self._committed(rows, logits.index_select(0, index)[:, -1]))
        if self.profile is not None:
            self.profile.mark("decode_step")
        return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float64, device=logits.device)

    def _decided(self, rows, after, n_mask, stats) -> list:
        """The denoising rows' part of a step's values: each row's block becomes a view of the step's output ``after``,
        then per row (resolved, terminal, masked after) and, with statistics, (masked before, masked after, the
        step's statistics)."""
        for k, row in enumerate(rows):
            row.block = after[k]
        left = (after == self.mask_id).sum(dim=1)
        flags = torch.stack((~self.decoder.has_masks(after), self.decoder.eos_is_terminal(after), left), dim=1)
        parts = [flags.to(torch.float64).reshape(-1)]
        if self.collect:
            parts.append(torch.cat((n_mask.float().unsqueeze(1), left.float().unsqueeze(1), stats.float()),
                                   dim=1).to(torch.float64).reshape(-1))
        return parts

    def _committed(self, rows, last):
        """The committing rows' part of a step's values, per row (its next seed, its block): the seed is the argmax of
        ``last`` (the logits of the block's last position: ``sample_tokens`` at temperature 0), or for a row with its
        own generator a sample from it, the rows drawing in order."""
        seeds = last.argmax(-1)
        sampled = [k for k, row in enumerate(rows) if not _greedy(row)]
        if sampled:
            seeds = seeds.clone()
            for k in sampled:
                seeds[k] = sample_tokens(last[k], rows[k].sampling)
        blocks = torch.stack([row.block for row in rows])
        return torch.cat((seeds.unsqueeze(1), blocks), dim=1).to(torch.float64).reshape(-1)

    def _step_masked(self, live, hidden):
        """``step`` with the head applied where the step reads it (the module docstring): one product over the greedy
        rows' masked positions, the sampled rows' every position and the committing rows' last; the same layout, and a
        last value that flags greedy rows whose masked count was not the host's. Those rows then decide nothing in this
        forward (a position the product left out has no logits), and ``read`` takes their counts from the device."""
        unit, device = self.unit, hidden.device
        flat = hidden.reshape(-1, hidden.shape[-1])
        rows = [live[p].model for p in self.denoising]
        greedy = [k for k, row in enumerate(rows) if _greedy(row)]
        sampled = [k for k in range(len(rows)) if k not in set(greedy)]
        before = torch.stack([row.block for row in rows]) if rows else None
        pieces, check = [], None
        n_g = sum(int(rows[k].masked_count) for k in greedy)
        if greedy:
            pick_g = device_index(greedy, device)
            block_g = before.index_select(0, pick_g)
            masked_g = block_g == self.mask_id
            positions = masked_positions(masked_g, n_g)    # flat in block_g, in order
            forward_rows = device_index([self.denoising[k] for k in greedy], device)
            pieces.append(forward_rows[positions // unit] * unit + positions % unit)
            agree = masked_g.sum() == n_g
            check = (~agree).to(torch.float64).reshape(1)
        host = [self.denoising[k] * unit + j for k in sampled for j in range(unit)]
        host += [p * unit + unit - 1 for p in self.committing]
        if host:
            pieces.append(device_index(host, device))
        n = n_g + len(host)
        index = torch.cat(pieces) if pieces else torch.zeros(0, dtype=torch.long, device=device)
        if n < 2:                                       # a product of one row can take another path (fused_step.py)
            index = torch.cat((index, torch.zeros(2 - n, dtype=torch.long, device=device)))
        logits = self.runner.model._get_logits(flat.index_select(0, index))[:n]
        parts = []
        if rows:
            after = before.clone()
            n_mask = stats = None
            if self.collect:
                n_mask = torch.zeros(len(rows), dtype=torch.long, device=device)
                stats = torch.zeros(len(rows), len(STAT_NAMES), dtype=torch.float32, device=device)
            if greedy:
                lg = logits[:n_g]
                predicted, transfer = self.decoder.select_masked(lg, positions, block_g)
                after.index_copy_(0, pick_g, torch.where(transfer & agree, predicted, block_g))
                if self.collect:
                    count, values = step_stats_masked(block_g, lg, positions, self.mask_id, self.decoder.eos_ids)
                    n_mask.index_copy_(0, pick_g, count)
                    stats.index_copy_(0, pick_g, values.float())
            at = n_g
            for k in sampled:                           # each row with its own generator, over its whole block
                ls = logits[at:at + unit].unsqueeze(0)
                at += unit
                block = before[k:k + 1]
                predicted, transfer = self.decoder.select(ls, block, sampling=rows[k].sampling)
                after[k] = torch.where(transfer, predicted, block)[0]
                if self.collect:
                    count, values = step_stats(block, ls, self.mask_id, self.decoder.eos_ids)
                    n_mask[k], stats[k] = count[0], values[0].float()
            parts += self._decided(rows, after, n_mask, stats)
        if self.committing:
            commit = [live[p].model for p in self.committing]
            parts.append(self._committed(commit, logits[n - len(commit):]))
        parts.append(check if check is not None else torch.zeros(1, dtype=torch.float64, device=device))
        self.checked = True
        if self.profile is not None:
            self.profile.mark("decode_step")
        return torch.cat(parts)

    def read(self, live, host, forward, started):
        if self.checked:
            self.checked = False
            if host[-1]:                                # the greedy rows decided nothing (``_step_masked``)
                logger.warning("--decode-head-masked: the greedy rows' masked count differed from the device's; the "
                               "forward decided nothing for them and their counts are the device's again")
        at = 0
        n_d = len(self.denoising)
        flags = host[at:at + 3 * n_d]
        at += 3 * n_d
        records = None
        if self.collect and n_d:
            width = 2 + len(STAT_NAMES)
            records = host[at:at + width * n_d]
            at += width * n_d
            ms = round((time.perf_counter() - started) * 1000.0, 4)
        for k, p in enumerate(self.denoising):
            row = live[p].model
            row.stats.denoise_calls += 1
            row.denoise_steps += 1
            resolved, terminal = bool(flags[3 * k]), row.stop_on_eos and bool(flags[3 * k + 1])
            row.masked_count = int(flags[3 * k + 2])
            if resolved or terminal:
                row.terminal = terminal
                row.stats.denoise_per_block.append(row.denoise_steps)
                row.state = self.COMMIT
            elif row.denoise_steps >= self.runner.max_denoise_steps:
                fail(live[p], f"{row.masked_count} masked position(s) remain after {self.runner.max_denoise_steps} "
                              f"denoising steps at prefix length {row.prefix_length}")
            if records is not None and row.records is not None:
                row.records.append(step_record(records[k * width:(k + 1) * width], ms=ms, rows=len(live)))
        done = []
        self.done_blocks, self.done_stats = [], []
        for k, p in enumerate(self.committing):
            r = live[p]
            row = r.model
            seed = int(host[at])
            block = [int(v) for v in host[at + 1:at + 1 + self.unit]]
            at += 1 + self.unit
            row.stats.commit_calls += 1
            row.stats.blocks += 1
            row.prefix_length += self.unit
            # Sampling stays outside graph capture: a captured argmax must not replace a sampled seed.
            row.seed = seed
            row.denoise_steps = 0
            stat = None
            if row.records is not None:                 # the commit forward: the step without masked positions
                row.records.append(commit_record(round((time.perf_counter() - started) * 1000.0, 4), len(live)))
                stat = block_summary(row.records)
                row.records = []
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
        room = max(0, state.max_new_tokens - len(state.output_ids) - len(r.tokens))
        return block[:room], None

    def published(self, r, block):
        pass

    def advance(self, go_on, done, forward):
        keep = {id(r) for r in go_on}
        for r in done:
            row = r.model
            if id(r) not in keep:                       # finished, or no page for its next block yet
                row.state = self.DONE
                continue
            row.first_block = False
            self.runner._next_block(row, list(r.state.output_ids) + r.tokens)   # read on the host

    def end(self, rows, live, forwards):
        pass

    def check(self, live, forwards):
        if self.profile is not None:
            self.profile.end_plan(model="nemotron", rows=len(self.rows))

    def reserve(self, r, lookahead, max_forwards):
        state = r.state
        left = state.max_new_tokens - len(state.output_ids) - len(r.tokens)
        ahead = min(lookahead, -(-left // self.unit))   # no page beyond the request's last block
        return self.runner._plan_reserve(str(r.rid), r.start + max(1, ahead) * self.unit, r.cover, self.page_size)

    def close(self, rows, live):
        paused = {id(r) for r in live}
        for r in rows:
            row = r.model
            self.runner._request_seeds[str(r.rid)] = row.seed
            if id(r) not in paused:
                self.held.pop(str(r.rid), None)
            row.mask_vector = None
            if r.vector is not None and os.environ.get("FLUX_MASK_VECTOR_LOG"):
                self.runner._log_mask_vector(r.rid, r.vector)

    def extra(self, r):
        return {}
