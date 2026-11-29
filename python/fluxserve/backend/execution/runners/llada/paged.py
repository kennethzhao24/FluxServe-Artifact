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

"""What LLaDA's paged runners share, whatever their attention backend.

``FA4DiffusionRunner`` and ``FlashInferDiffusionRunner`` serve the native scheduler's plans through
``PagedPlanRunner``'s hooks, and each has its own decode forward (``_decode_selected_batch``: its KV metadata and its
decode graphs). The parts around the forward are the same and live here: the page tables and the decode rows of a
plan, the threshold decoder's step from one read of the logits (``--decode-fused-step``), and what a step that ran
outside a decode graph leaves of a block.
"""

from __future__ import annotations

import torch

from fluxserve.backend.execution.decoders.common import broadcast_if_needed
from fluxserve.backend.execution.decoders.llada.fused_step import threshold_step, threshold_step_masked
from fluxserve.backend.execution.plan_loop import plan_forwards
from fluxserve.backend.execution.runners.llada.block_diffusion import BlockDiffusionRunner
from fluxserve.backend.execution.runners.llada.forced_plan import forced_commit, has_forced_rows
from fluxserve.backend.execution.runners.llada.utils import gather_blocks
from fluxserve.backend.execution.runners.paged_plan import PagedPlanRunner
from fluxserve.backend.metrics.decode_trace import get_decode_tracer, plan_rows


class LLaDAPagedRunner(PagedPlanRunner, BlockDiffusionRunner):
    """The plan hooks and the decode-step tail of LLaDA's paged runners (the module docstring). A subclass supplies
    ``_plan_cache``, ``_plan_prefill``, ``_paged_slot``, ``_release_paged_slot`` and ``_execute_paged_decode``."""

    block_stats = None      # set per instance when the request policy needs block statistics
    fused_decode = False    # --decode-fused-step: the threshold decoder's step from one read of the logits
    fused_decode_logits = False     # and that read is of logits in the head's dtype
    fused_overflow = None   # device counter: forwards that needed more exact confidences than fused_step has rows
    head_masked = False     # --decode-head-masked: the vocabulary head after a graph, for the masked positions only
    head_positions = None   # then [masked positions that went through the head, positions of those forwards]
    head_min_rows = 2       # and the fewest rows the head's product is given (FLUX_HEAD_MIN_ROWS; fused_step.py)

    def release_paged_requests(self, request_ids) -> None:
        for request_id in request_ids:
            self._release_paged_slot(str(request_id))

    def _plan_length(self, op, decode_start_row: int) -> int:
        """The forwards this plan runs (``plan_loop.plan_forwards``, as Nemotron's and Diffusion-Gemma's plans): T
        (--decode-plan-forwards), or the length the load gives, from the plan's decode rows (-idle, -busy), the
        engine's counts that it sets on the runner before the plan (``plan_queue`` for -busy, ``plan_waiting`` for
        -queued) and the prefill rows at the head of the operation (-prefill). 0 without plans."""
        return plan_forwards(self.server_args, len(op.request_ids) - int(decode_start_row),
                             getattr(self, "plan_queue", None), getattr(self, "plan_waiting", None),
                             int(decode_start_row))

    def _plan_tables(self, op, request_ids, slots, states_by_id, cache) -> None:
        cache.set_page_tables(slots, [list(map(int, pages)) for pages in op.occupied_pages])
        tracer = get_decode_tracer()
        if tracer is not None:
            tracer.ensure_layer_hooks(self.model)

    def _plan_decode(self, op, num_prefill, slots, states_by_id, cache):
        request_ids = list(op.request_ids)
        tracer = get_decode_tracer()
        if tracer is not None:
            tracer.begin_plan(plan_rows(request_ids, slots, states_by_id, num_prefill, int(self.block_length)))
        results = (self._execute_paged_decode(op, num_prefill, slots, states_by_id, None)
                   if num_prefill < len(request_ids) else [])
        if tracer is not None:
            tracer.end_plan()
        return results

    def _masked_head(self, hidden):
        return self.model._get_logits(hidden, keep_dtype=True)

    def _fused_threshold_step(self, seq_ids, decoding_block, logits, hidden, forced_ps, decoding_x, decoding_pos_ids):
        """--decode-fused-step for the rows ``seq_ids`` of one forward: the blocks after the threshold decoder's step,
        written into ``decoding_x`` at ``decoding_pos_ids``. ``logits`` are every position's; with ``hidden`` (the
        forward ended at the hidden states, --decode-head-masked) the head runs here, for the masked positions only.
        A forced block plan's commits (``forced_ps``) are applied to the step's result."""
        # token, confidence, commits and the block statistics from one read of the logits
        if hidden is not None:                      # the head for the masked positions only
            # the count, known from the plan loop's last host read: no wait here
            known = self.__dict__.pop("_next_masked", None)
            if known is not None and self.__dict__.get("_head_mismatch") is None:
                self._head_mismatch = torch.zeros((), dtype=torch.long, device=decoding_block.device)
            after, vocab, overflow, n_masked = threshold_step_masked(
                decoding_block, hidden, self._masked_head, self.decoder.mask_id, self.decoder.threshold,
                min_rows=self.head_min_rows, n=known,
                mismatch=self.__dict__.get("_head_mismatch") if known is not None else None)
            self.head_positions[0] += n_masked
            self.head_positions[1] += decoding_block.numel()
        else:
            after, vocab, overflow = threshold_step(decoding_block, logits, self.decoder.mask_id,
                                                    self.decoder.threshold)
        if self.block_stats is not None:
            self.block_stats.on_pass(seq_ids, vocab, self.decoder.eos_ids)
        self.fused_overflow += overflow
        after = forced_commit(forced_ps, seq_ids, decoding_block, after, self.decoder.mask_id)
        broadcast_if_needed(after)                  # as batch_decode: every rank continues with rank 0's tokens
        decoding_x.data.scatter_(1, decoding_pos_ids, after)
        return after

    def _step_outcome(self, seq_ids, decoding_block, after, decoding_x, decoding_start, decoding_pos_ids, forced_ps,
                      forced_done, tracer):
        """What a step that ran outside a decode graph left of the rows' blocks: (after, had_mask, changed,
        block_finished), one flag per row. ``decoding_block`` holds the blocks the forward read and ``after`` the
        blocks after the step (None: the decoder wrote them into ``decoding_x``). A forced block plan's commits are
        applied here unless the step applied them (``forced_done``). The tracer and the block statistics are told the
        blocks after the step."""
        if after is None:
            after = gather_blocks(decoding_x.data, decoding_start[seq_ids], self.block_length)
        if not forced_done and has_forced_rows(forced_ps):
            after = forced_commit(forced_ps, seq_ids, decoding_block, after, self.decoder.mask_id)
            broadcast_if_needed(after)
            decoding_x.data.scatter_(1, decoding_pos_ids, after)
        had_mask = (decoding_block == self.decoder.mask_id).any(dim=1)
        changed = (after != decoding_block).any(dim=1)
        # Commit KV only after a forward on the final, unedited tokens.
        block_finished = (~had_mask) & (~changed)
        if tracer is not None:
            tracer.on_step_end(after, self.decoder.mask_id)
        if self.block_stats is not None:
            self.block_stats.on_step_end(after, self.decoder.mask_id)
        return after, had_mask, changed, block_finished


__all__ = ["LLaDAPagedRunner"]
