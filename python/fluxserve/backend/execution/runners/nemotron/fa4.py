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
    Nemotron FA4 block-diffusion runner.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time

import torch

from fluxserve.backend.execution.decoders.nemotron import (
    NemotronThresholdDecoder,
    load_thinking_budget,
    sample_tokens,
)
from fluxserve.backend.execution.forward_batch_info import ForwardBatch, ForwardMode
from fluxserve.backend.execution.runners.llada.fa4 import FA4DiffusionRunner
from fluxserve.backend.execution.runners.llada.utils import mask_vectors
from fluxserve.backend.execution.plan_loop import block_completion
from fluxserve.backend.execution.runners.kv_ledger import KVSpaceLedger
from fluxserve.backend.execution.runners.nemotron.block_diffusion import (
    NemotronBlockBudgetExceeded,
    NemotronSamplingMixin,
)
from fluxserve.backend.execution.runners.nemotron.utils import (
    COMMIT,
    DENOISE,
    DONE,
    RowState,
    build_nemotron_paged_metadata,
    terminal_block,
)
from fluxserve.backend.managers.kvcache import PagedKVCache
from fluxserve.backend.metrics.block_stats import block_summary, commit_record, step_record, step_stats
from fluxserve.backend.metrics.decode_trace import get_decode_tracer
from fluxserve.backend.metrics.step_profile import get_step_profile

logger = logging.getLogger(__name__)


class NemotronFA4DiffusionRunner(KVSpaceLedger, NemotronSamplingMixin, FA4DiffusionRunner):
    """Nemotron's block contract on FA4 paging."""

    fp8_family = "nemotron"             # this runner's entry in the --fp8-attention-table
    no_fused_commit = ("Nemotron-Labs-Diffusion's next block starts from a token sampled from the commit forward's "
                       "logits, so that block cannot take a step in the forward that commits")

    supported_architecture_keys = ("nemotron_labs_diffusion", "nemotronlabsdiffusion")
    supported_architecture_label = "Nemotron-Labs-Diffusion"
    requires_prompt_lengths = True
    paged_attention_backend = "fa4"
    head_masked = False     # --decode-head-masked (set in __init__; runners built without it, the tests', keep the head)
    own_masked_head = True  # the plan's step applies it (plan.py), not LLaDA's fused step: LLaDA's check is not ours

    def _init_paged_backend(self, *args, **kwargs):
        """Initialize backend resources separately from the shared block loop."""
        super().__init__(*args, **kwargs)

    def __init__(self, *args, **kwargs):
        runner_config = kwargs.get("runner_config")
        if runner_config is None and len(args) >= 3:
            runner_config = args[2]
        self._init_paged_backend(*args, **kwargs)
        # --decode-head-masked (plans of T forwards): the decode graphs end at the hidden states and the plan's step
        # applies the vocabulary head where it reads it (runners/nemotron/plan.py); set before any graph is captured
        self.head_masked = bool(getattr(getattr(self, "server_args", None), "decode_head_masked", False))
        if self.head_masked and not self._plan_forwards():
            raise ValueError("--decode-head-masked with Nemotron needs --decode-plan-forwards (the plan's step)")
        if self.runner_config.enable_decode_cuda_graph:
            # The base constructor builds a LLaDA graph runner; Nemotron needs
            # a denoise and a commit variant per bucket. Both names point at the
            # same object so the inherited capture/stats/dummy-page plumbing
            # keeps working unchanged. The FlashInfer subclass reaches here too,
            # where the base constructor never ran, so the runner is built from
            # the config rather than from whatever the base left behind.
            from fluxserve.backend.execution.fa4_cuda_graph_runner import (
                NEMOTRON_COMMIT,
                NEMOTRON_DENOISE,
                NEMOTRON_MIXED,
                NemotronCudaGraphRunner,
            )

            buckets = (
                self.runner_config.cuda_graph_capture_batch_sizes
                or self.runner_config.supported_batch_sizes
            )
            # Plans of a fixed number of forwards also run rows that commit next to rows that denoise (FA4)
            variants = (NEMOTRON_DENOISE, NEMOTRON_COMMIT)
            if self._plan_forwards() and self.paged_attention_backend == "fa4":
                variants = (NEMOTRON_DENOISE, NEMOTRON_COMMIT, NEMOTRON_MIXED)
            self.fa4_graph_runner = NemotronCudaGraphRunner(
                buckets, backend=self.paged_attention_backend, variants=variants,
                split_kv_min_len=self._split_kv_min_len(),
            )
        self.nemotron_graph_runner = self.fa4_graph_runner
        steps = int(getattr(self.runner_config, "steps", 0) or 0)
        self.max_denoise_steps = steps if steps > 0 else int(self.block_length)
        self.last_stats: list[dict] = []
        # Seeds are per request and outlive one plan call: a block's first
        # position comes from the previous causal forward.
        self.thinking_budget = load_thinking_budget(self.runner_config)
        self._request_seeds: dict[str, int] = {}
        self._last_graph_seed = None

    def init_decoder(self):
        self.decoder = NemotronThresholdDecoder(
            threshold=self.runner_config.threshold,
            mask_id=self.runner_config.mask_id,
            eos_ids=(
                tuple(self.runner_config.eos_ids)
                or (int(self.runner_config.eos_id),)
            ),
        )

    def _apply_thinking_budget(self, block, emitted=None, *, produced_tokens=None):
        """Place the end-of-thinking marker in ``block``, if it is due.

        ``emitted`` is the offline path's list of committed block tensors;
        ``produced_tokens`` is the online path's already-published tokens. Both
        answer the same question -- how many tokens came before this block, and
        did any of them carry the marker.
        """
        budget = self.thinking_budget
        if not budget.enabled:
            return
        if produced_tokens is None:
            produced_tokens = [
                int(value) for item in (emitted or []) for value in item.tolist()
            ]
        # The seed is output too: a seed that is already the marker needs no
        # second one.
        if budget.satisfied(produced_tokens) or budget.satisfied(block):
            return
        offset = budget.block_injection_offset(
            len(produced_tokens), int(block.shape[-1])
        )
        if offset is None:
            return
        block[offset] = budget.end_think_token_id

    # -- forwards ----------------------------------------------------------

    def _split_kv_min_len(self) -> int:
        """--fa4-split-kv-min-len on the FA4 backend; 0 when off or on FlashInfer."""
        if self.paged_attention_backend != "fa4":
            return 0
        return int(getattr(getattr(self, "server_args", None), "fa4_split_kv_min_len", 0) or 0)

    def _paged_forward(self, *, seq_ids, tokens, q_offsets, causal: bool,
                       is_prefill: bool, max_input_len: int, q_lens=None,
                       positions=None, logits_at=None, row_causal=None, num_splits: int = 1,
                       return_hidden: bool = False):
        """One launch over a set of rows sharing a phase, or with ``row_causal`` (one flag per row) over rows
        that commit (causal) and rows that denoise (bidirectional) at once (FA4 only).

        ``logits_at`` (one position per row) runs the vocabulary head at those positions only and returns
        [rows, 1, vocab]: the prefill needs the last prompt position's logits, and the head over every
        position of a padded batch of prompts is rows x length x vocab (131k for Nemotron, 152k for
        I-DLM), gigabytes in a burst."""
        if q_lens is None:
            q_lens = torch.full_like(q_offsets, max_input_len)
        forward_batch = self._make_forward_batch(
            len(seq_ids) * max_input_len, is_prefill=is_prefill
        )
        if forward_batch is None:
            # _make_forward_batch only speaks for DP padding, so it returns None
            # at DP=1 -- every single-GPU configuration. The metadata below
            # still needs somewhere to live, as in FA4DiffusionRunner.
            forward_batch = ForwardBatch(
                forward_mode=ForwardMode.EXTEND if is_prefill else ForwardMode.DECODE
            )
        if not isinstance(self.past_key_values, PagedKVCache):
            raise RuntimeError("Nemotron paged execution requires PagedKVCache.")
        selected_page_table = self.past_key_values.page_table.index_select(
            0, seq_ids.to(device=self.past_key_values.device, dtype=torch.long)
        )
        if row_causal is not None and self.paged_attention_backend != "fa4":
            raise RuntimeError("rows with their own causality in one forward need the FA4 backend")
        forward_batch.paged_attention_metadata = build_nemotron_paged_metadata(
            phase="prefill" if is_prefill else "decode",
            q_offsets=q_offsets,
            q_lens=q_lens,
            page_table=selected_page_table,
            max_input_len=max_input_len,
            block_length=int(self.block_length),
            page_size=int(self.past_key_values.page_size),
            causal=causal,
            row_causal=row_causal,
            num_splits=num_splits,
        )
        if self.paged_attention_backend != "fa4":
            from dataclasses import replace

            forward_batch.paged_attention_metadata = replace(
                forward_batch.paged_attention_metadata,
                backend=self.paged_attention_backend,
            )
        num_layers = self.model.model.config.num_hidden_layers
        if positions is None:
            positions = (
                torch.arange(max_input_len, device=self.device).unsqueeze(0)
                + q_offsets.unsqueeze(1)
            )
        self.num_forwards += 1
        past_key_values = [
            self.past_key_values.layer_paged_kv(layer_id)
            for layer_id in range(num_layers)
        ]
        # use_cache=False: the forward writes the paged KV itself, and every layer's K/V returned and kept to the
        # forward's end only raised the peak (about 0.5 MiB a token for a 4,096-token prefill chunk)
        if logits_at is not None or return_hidden:
            hidden, _ = self.model.model(
                tokens, positions, past_key_values, use_cache=False,
                attention_mask=None, forward_batch=forward_batch,
            )
            if return_hidden:                           # --decode-head-masked: the plan's step applies the head
                return hidden
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            return self.model._get_logits(hidden[rows, logits_at.to(hidden.device)].unsqueeze(1))
        output = self.model(
            tokens,
            use_cache=False,
            attention_mask=None,
            position_ids=positions,
            past_key_values=past_key_values,
            forward_batch=forward_batch,
        )
        return output.logits

    def _plan_forwards(self) -> int:
        """``--decode-plan-forwards``: 0 is the block loop (one block per plan), T > 0 plans of at most T forwards."""
        return int(getattr(getattr(self, "server_args", None), "decode_plan_forwards", 0) or 0)

    def _graph_replay(self, *, seq_ids, tokens, positions, causal, row_causal=None, long_kv=False):
        """Replay a captured block graph, or return ``None`` to run eagerly."""
        graph_runner = getattr(self, "nemotron_graph_runner", None)
        if graph_runner is None:
            return None
        miss = graph_runner.miss(self, batch_size=int(tokens.shape[0]), length=int(tokens.shape[1]), causal=causal)
        if miss is not None:                            # counted (decode_fallback_count) and named once
            if not graph_runner.fallback_count:
                logger.warning("Nemotron decode graphs: a forward runs eagerly (%s); further ones are counted", miss)
            graph_runner.fallback_count += 1
            return None
        self.num_forwards += 1
        return graph_runner.replay(
            self,
            input_ids=tokens,
            position_ids=positions,
            seq_ids=seq_ids,
            causal=causal,
            row_causal=row_causal,
            long_kv=long_kv,
        )

    # -- continuously scheduled paged serving ------------------------------
    #
    # Replaces rather than extends ``FA4DiffusionRunner``'s plan, which
    # implements the LLaDA block contract: it ends a block on the
    # ``(~had_mask) & (~changed)`` predicate and lets a denoising forward supply
    # the committed KV. Inheriting it would serve a different model rather than
    # fail. One plan call advances every active request by one block, or with ``--decode-plan-forwards`` runs at most
    # that many forwards (``_plan_decode_fixed``).

    def _release_paged_slot(self, request_id: str) -> None:
        super()._release_paged_slot(request_id)
        self._request_seeds.pop(str(request_id), None)
        getattr(self, "_request_sampling", {}).pop(str(request_id), None)
        self.__dict__.get("_plan_rows", {}).pop(str(request_id), None)
        self._ledger_forget(str(request_id))

    # -- the host tier of the KV cache (--kv-host-pages) --------------------------------------------------------------------
    #
    # The copy hooks and the first plan's allocation are the LLaDA FA4 runner's (copy_kv_pages, kv_host_copy_ms,
    # _ensure_host_tier) over the same PagedKVCache. A retracted request keeps its plan state here (``_plan_rows``,
    # ``_request_seeds``: by request, not by slot), its full pages go to host through the radix tree and its tail pages
    # stay on the device, and every forward rewrites the open block's KV, so a request that comes back resumes where it
    # paused.

    def _table_rows(self, request_ids, occupied_pages, states_by_id) -> list[list[int]]:
        """The rows for the page table. With the host tier, a load-back takes a page beyond the reserves
        (``ScheduleDecodeFromRetractedEvent`` acquires ``decode_input_tokens``), so a request retracted again and again
        near its window can hold pages past its table row. Those pages lie past every position the request can reach
        (its prompt and its blocks up to max_new_tokens, which the context margin keeps inside max_model_len), so they
        are left out of the row; a request whose blocks would reach past the row raises, as set_page_tables does."""
        cache = self.past_key_values
        if getattr(cache, "pages_per_sequence", None) is None:     # a stand-in cache without a fixed row
            return [[int(p) for p in pages] for pages in occupied_pages]
        cap, page, block = int(cache.pages_per_sequence), int(cache.page_size), int(self.block_length)
        rows = []
        for rid, pages in zip(request_ids, occupied_pages):
            row = [int(p) for p in pages]
            if len(row) > cap:
                state = states_by_id.get(rid)
                reach = (None if state is None
                         else len(state.input_ids) + -(-int(state.max_new_tokens) // block) * block)
                if reach is None or reach > cap * page:
                    raise RuntimeError(f"request {rid}: {len(row)} pages exceed the page table's {cap}, and its "
                                       f"blocks reach {reach} positions")
                row = row[:cap]
            rows.append(row)
        return rows

    def _plan_tables(self, op, request_ids, slots, states_by_id, cache) -> None:
        cache.set_page_tables(slots, self._table_rows(request_ids, op.occupied_pages, states_by_id))
        num_prefill = int(op.num_extends())
        page_size = int(cache.page_size)
        prefixes = [int(value) for value in op.extend_prefix_lens] if num_prefill else []
        ends = ((prefixes[index] if index < len(prefixes) else 0) + int(op.input_lengths[index])
                for index in range(num_prefill))        # a prefill row without a prefix starts at 0
        self._ledger_plan(request_ids, num_prefill, ends, getattr(op, "hist_token_lens", None), page_size)

    def _prefill_groups(self, input_lengths):
        """The rows of one plan's prefill, in launches whose padded size (rows x longest prompt) stays within
        ``nemotron_prefill_token_budget`` tokens (default 8192; 0: one launch for all rows).

        The prefill pads every prompt of a launch to the longest, so a single long prompt among many short
        ones multiplies the activations; with nothing bounding them, a burst ran out of memory in the MLP
        (628 MiB asked with 0.1 GiB free). As SGLang's ``--max-prefill-tokens``
        and vLLM's ``max_num_batched_tokens`` bound a prefill batch, the rows are taken in order of length
        and a launch closes when the next row would take it over the budget; a row longer than the budget
        runs alone. A plan within the budget keeps its single launch in the scheduler's row order, so
        nothing changes below the budget. Rows are independent (causal attention over their own pages),
        so the split changes no result beyond the batch shape."""
        budget = int(getattr(self.runner_config, "nemotron_prefill_token_budget", 8192) or 0)
        rows = list(range(len(input_lengths)))
        if budget <= 0 or len(rows) * max(input_lengths) <= budget:
            return [rows]
        groups, current = [], []
        for row in sorted(rows, key=lambda r: input_lengths[r]):
            if current and (len(current) + 1) * input_lengths[row] > budget:
                groups.append(current)
                current = []
            current.append(row)
        groups.append(current)
        return groups

    @torch.no_grad()
    def _plan_prefill(self, op, num_prefill, slot_indices, states_by_id, cache=None) -> None:
        """Causal prefill over the whole prompt, recording each request's seed.

        The scheduler is configured to prefill the full prompt for this model
        rather than its block-aligned floor, because a Nemotron block must
        begin after the entire prompt with its first position seeded. A chunked
        prefill only yields a seed on the chunk that reaches the prompt's end.
        """
        request_ids = list(op.request_ids)[:num_prefill]
        input_lengths = [int(value) for value in op.input_lengths[:num_prefill]]
        q_offsets_cpu = [int(value) for value in op.extend_prefix_lens]
        if len(q_offsets_cpu) != num_prefill:
            raise RuntimeError("paged prefill metadata does not match num_extends")
        if not input_lengths or any(length <= 0 for length in input_lengths):
            raise RuntimeError("Nemotron paged prefill requires positive lengths")

        input_ids = list(map(int, op.input_ids))
        chunks, cursor = [], 0
        for length in input_lengths:
            chunks.append(input_ids[cursor : cursor + length])
            cursor += length
        if cursor != len(input_ids):
            raise RuntimeError("paged prefill input_ids length mismatch")

        tracer = get_decode_tracer()
        started = time.perf_counter()
        for group in self._prefill_groups(input_lengths):
            max_q_len = max(input_lengths[row] for row in group)
            tokens = torch.full(
                (len(group), max_q_len), int(self.decoder.mask_id),
                dtype=torch.long, device=self.device,
            )
            for index, row in enumerate(group):
                tokens[index, : input_lengths[row]] = torch.tensor(
                    chunks[row], dtype=torch.long, device=self.device
                )
            seq_ids = torch.tensor(
                [slot_indices[row] for row in group], dtype=torch.long, device=self.device
            )
            q_offsets = torch.tensor(
                [q_offsets_cpu[row] for row in group], dtype=torch.long, device=self.device
            )
            q_lens = torch.tensor(
                [input_lengths[row] for row in group], dtype=torch.long, device=self.device
            )
            positions = q_offsets.unsqueeze(1) + torch.arange(
                max_q_len, dtype=torch.long, device=self.device
            )
            positions = torch.minimum(positions, (q_offsets + q_lens - 1).unsqueeze(1))
            logits = self._paged_forward(
                seq_ids=seq_ids, tokens=tokens, q_offsets=q_offsets,
                causal=True, is_prefill=True, max_input_len=max_q_len,
                q_lens=q_lens, positions=positions, logits_at=q_lens - 1,
            )
            for index, row in enumerate(group):
                rid = request_ids[row]
                state = states_by_id.get(rid)
                if state is None:
                    continue
                if q_offsets_cpu[row] + input_lengths[row] < len(state.input_ids):
                    continue  # an intermediate chunk carries no seed
                self._request_seeds[str(rid)] = int(sample_tokens(
                    logits[index, 0], self._sampling_for_request(state)
                ))
        if tracer is not None:
            tracer.record_prefill(request_ids, input_lengths, (time.perf_counter() - started) * 1000.0)

    @torch.no_grad()
    def _plan_decode(self, op, decode_start_row, slot_indices, states_by_id, cache=None):
        from fluxserve.backend.engine.executor import ForwardStepResult

        if self._plan_forwards() > 0:
            from fluxserve.backend.execution.plan_loop import plan_forwards
            forwards = plan_forwards(self.server_args, len(op.request_ids) - decode_start_row,   # --decode-plan-forwards-idle,
                                     getattr(self, "plan_queue", None),                         # -busy
                                     getattr(self, "plan_waiting", None),                       # -queued
                                     decode_start_row)                                          # and -prefill
            return self._plan_decode_fixed(op, decode_start_row, slot_indices, states_by_id, forwards)
        request_ids = list(op.request_ids)
        block_length = int(self.block_length)
        tracer = get_decode_tracer()
        collect = bool(getattr(self.server_args, "collect_block_stats", False)) or tracer is not None
        rows: list[RowState] = []
        for row in range(decode_start_row, len(request_ids)):
            rid = request_ids[row]
            state = states_by_id.get(rid)
            if state is None or state.finished:
                continue
            prefix_length = len(state.input_ids) + state.current_decode_block * block_length
            rows.append(self._fresh_block(rid, row, slot_indices[row], state, prefix_length, collect))

        if not rows:
            return []
        profile = get_step_profile()                # FLUX_STEP_PROFILE (metrics/step_profile.py)
        if profile is not None:
            profile.begin_plan()
        if tracer is not None and getattr(tracer, "layers_enabled", False):
            tracer.ensure_layer_hooks(self.model)   # FLUX_TRACE_LAYERS: needs eager decode (no graph replay)
        if tracer is not None:
            tracer.begin_plan({
                row.seq_id: {"rid": request_ids[row.index],
                             "block": int(states_by_id[request_ids[row.index]].current_decode_block),
                             "prompt_len": row.prompt_length, "block_start": row.prefix_length}
                for row in rows
            })
        self._run_block_loop(rows, profile)
        if tracer is not None:
            for row in rows:
                tracer.record_steps(row.seq_id, row.block_records or [])
            tracer.end_plan()
        if profile is not None:
            profile.end_plan(model="nemotron", rows=len(rows))

        results = []
        eos_ids = frozenset(int(value) for value in self.decoder.eos_ids)
        mask_id = int(self.decoder.mask_id)
        for row in rows:
            rid = request_ids[row.index]
            state = states_by_id[rid]
            self._request_seeds[str(rid)] = row.seed
            remaining = max(0, state.max_new_tokens - len(state.output_ids))
            generated = row.emitted[0].detach().cpu().tolist()[:remaining]
            generated, finish_reason = block_completion(generated, ignore_eos=state.ignore_eos, eos_ids=eos_ids,
                                                        drop_id=mask_id)
            finished = (
                finish_reason == "stop"
                or len(state.output_ids) + len(generated) >= state.max_new_tokens
            )
            if finished and finish_reason is None:
                finish_reason = "length"
            results.append(
                ForwardStepResult(
                    rid=rid,
                    token_ids=generated,
                    finished=finished,
                    finish_reason=finish_reason,
                    reserve_tokens=0 if finished else block_length,
                    decode_block_completed=True,
                    block_stats=row.block_stats,
                    forwards=row.stats.denoise_calls + row.stats.commit_calls,
                    mask_vector=row.mask_vector,
                )
            )
            if row.mask_vector is not None and os.environ.get("FLUX_MASK_VECTOR_LOG"):
                self._log_mask_vector(rid, row.mask_vector)
        return results

    # -- plans of a fixed number of forwards ---------------------------------------------------
    #
    # ``--decode-plan-forwards T`` as LLaDA's ``runners/llada/plan_decode.py``: a plan runs at most T forwards;
    # a row whose block converges is committed in the next forward, next to the other rows' denoising steps
    # (one launch, causal for the committing rows: ``_launch(rows, causal=NEMOTRON_MIXED)``), and goes on with
    # its request's next block while the request is not over and its pages cover that block; a row that is
    # inside a block when the plan ends keeps its state (``_plan_rows``, by request) for the next plan that
    # holds the request; rows join and leave between plans. A launch whose rows share a phase is the block
    # loop's launch, so a request alone decodes exactly as the block loop decodes it.

    def _fresh_block(self, rid, index, seq_id, state, prefix_length, collect) -> RowState:
        """The request's block at ``prefix_length`` as ``_plan_decode`` starts one: masks, the request's seed at
        position 0, the thinking budget's marker if it is due, and the commit at once when the seed already
        ends the request."""
        block_length = int(self.block_length)
        seed = self._request_seeds.get(str(rid))
        if seed is None:
            raise RuntimeError(
                f"request {rid} reached decode without a seed; its causal prefill did not complete"
            )
        row = RowState(
            index=index, seq_id=seq_id,
            prompt_length=len(state.input_ids),
            generation_length=state.max_new_tokens,
            padded_generation=block_length,
            prefix_length=prefix_length,
            block_budget=1,
            block=torch.full((block_length,), self.decoder.mask_id, dtype=torch.long, device=self.device),
            seed=seed, sampling=self._sampling_for_request(state),
            stop_on_eos=not state.ignore_eos, records=[] if collect else None,
            first_block=int(state.current_decode_block) == 0,
        )
        self._next_block(row, list(state.output_ids))
        return row

    def _next_block(self, row: RowState, produced_tokens) -> None:
        """Start ``row``'s block at its ``prefix_length`` from ``row.seed`` (``produced_tokens``: the request's
        published output before this block, for the thinking budget). The block's tokens, its masked count and the
        terminal test come from the host's copy of the seed, so starting a block reads nothing from the device."""
        mask_id = int(self.decoder.mask_id)
        unit = int(self.block_length)
        row.block = torch.full_like(row.block, mask_id)
        row.block[0] = row.seed
        row.denoise_steps = 0
        row.terminal = False
        host = [int(row.seed)] + [mask_id] * (unit - 1)
        budget = getattr(self, "thinking_budget", None)
        if budget is not None and budget.enabled and not (budget.satisfied(produced_tokens) or budget.satisfied(host)):
            offset = budget.block_injection_offset(len(produced_tokens), unit)
            if offset is not None:
                row.block[offset] = budget.end_think_token_id
                host[offset] = int(budget.end_think_token_id)
        row.masked_count = host.count(mask_id)
        if row.stop_on_eos and terminal_block(host, mask_id, frozenset(int(t) for t in self.decoder.eos_ids)):
            row.terminal = True
            row.state = COMMIT
            row.stats.denoise_per_block.append(0)
        else:
            row.state = DENOISE

    def _plan_decode_fixed(self, op, decode_start_row, slot_indices, states_by_id, max_forwards):
        """The plan loop every model family shares (``plan_loop.run_plan``) with
        Nemotron's part (``runners/nemotron/plan.py``)."""
        from fluxserve.backend.execution.plan_loop import run_plan
        from fluxserve.backend.execution.runners.nemotron.plan import NemotronPlanModel

        lookahead = max(1, int(getattr(self.server_args, "decode_plan_lookahead", 2) or 2))
        collect = bool(getattr(self.server_args, "collect_block_stats", False))
        return run_plan(NemotronPlanModel(self, collect), op, decode_start_row, slot_indices, states_by_id, None,
                        max_forwards=max_forwards, lookahead=lookahead)

    def _log_mask_vector(self, rid, vector) -> None:
        """FLUX_MASK_VECTOR_LOG=<path>: one line per request with the mask vector the policy received
        (float16, base64), to check the graph's vector against FLUX_TRACE_LAYERS' eager means."""
        with open(os.environ["FLUX_MASK_VECTOR_LOG"], "a") as f:
            f.write(json.dumps({"rid": str(rid), "layer": int(getattr(self, "mask_vector_layer", 0)),
                                "vec": base64.b64encode(vector.astype("float16").tobytes()).decode()}) + "\n")

    # -- batch entry point -------------------------------------------------

    @torch.no_grad()
    def generate(self, prompts, prompt_lengths=None, generation_lengths=None, sampling_params=None):
        from fluxserve.backend.models.nemotron_diffusion import (
            check_nemotron_context_limit,
        )

        batch_size, padded_prompt_len = prompts.shape
        self._offline_sampling = self._sampling_batch(batch_size, sampling_params)
        self._offline_stop_on_eos = self._stop_on_eos_batch(batch_size, sampling_params)
        mask_id = self.decoder.mask_id
        if prompt_lengths is None:
            prompt_lengths = (prompts != mask_id).sum(dim=-1).tolist()
        prompt_lengths = [int(value) for value in prompt_lengths]
        if generation_lengths is None:
            generation_lengths = [int(self.runner_config.gen_length)] * batch_size
        generation_lengths = [int(value) for value in generation_lengths]
        if len(prompt_lengths) != batch_size or len(generation_lengths) != batch_size:
            raise ValueError("prompt/generation lengths must have one value per row")
        if any(value < 0 for value in generation_lengths):
            raise ValueError("generation_lengths must be non-negative")

        block_length = int(self.block_length)
        padded = [
            ((value + block_length - 1) // block_length) * block_length
            for value in generation_lengths
        ]
        total = max(
            (prompt + generated for prompt, generated in zip(prompt_lengths, padded)),
            default=0,
        )
        check_nemotron_context_limit(
            total, getattr(self, "model_config", None),
            serving_limit=getattr(getattr(self, "server_args", None), "max_model_len", None),
        )
        if total > self.max_length:
            self.max_length = total
        self.past_key_values = self.allocate_kv_cache(batch_size)

        rows = self._prefill_rows(prompts, prompt_lengths, generation_lengths, padded)
        self._run_block_loop(rows)

        output = self._assemble(rows, prompts, prompt_lengths, generation_lengths,
                                padded_prompt_len)
        self.last_stats = [row.stats.as_dict() for row in rows]
        logger.info(
            "Nemotron paged FA4: %d request(s), denoise/commit=%s",
            batch_size,
            [(s["denoise_calls"], s["commit_calls"]) for s in self.last_stats],
        )
        return output

    def _prefill_group(self, prompts, seq_ids, length):
        chunk_size = int(getattr(self.runner_config, "nemotron_prefill_chunk_size", 1024))
        calls = 0
        for start in range(0, length, chunk_size):
            end = min(length, start + chunk_size)
            logits = self._paged_forward(
                seq_ids=seq_ids, tokens=prompts[seq_ids, start:end].contiguous(),
                q_offsets=torch.full_like(seq_ids, start), causal=True,
                is_prefill=True, max_input_len=end - start,
            )
            calls += 1
        return logits, calls

    def _prefill_rows(self, prompts, prompt_lengths, generation_lengths, padded):
        """Causal prefill, one launch per distinct prompt length."""
        rows: list[RowState] = []
        by_length: dict[int, list[int]] = {}
        for index, length in enumerate(prompt_lengths):
            by_length.setdefault(length, []).append(index)

        seeds: dict[int, int] = {}
        prefill_calls = {}
        for length, indices in sorted(by_length.items()):
            if length == 0:
                raise ValueError("Nemotron paged prefill requires a non-empty prompt")
            seq_ids = torch.tensor(indices, device=self.device, dtype=torch.long)
            logits, calls = self._prefill_group(prompts, seq_ids, length)
            for position, index in enumerate(indices):
                sampling = getattr(self, "_offline_sampling", [None] * len(prompt_lengths))[index]
                seeds[index] = int(sample_tokens(logits[position, -1], sampling))
                prefill_calls[index] = calls

        block_length = int(self.block_length)
        for index, length in enumerate(prompt_lengths):
            block = torch.full(
                (block_length,), self.decoder.mask_id,
                dtype=prompts.dtype, device=self.device,
            )
            block[0] = seeds[index]
            self._apply_thinking_budget(block, [])
            row = RowState(
                index=index,
                seq_id=index,
                prompt_length=length,
                generation_length=generation_lengths[index],
                padded_generation=padded[index],
                prefix_length=length,
                block_budget=padded[index] // block_length,
                block=block,
                seed=seeds[index],
                sampling=getattr(self, "_offline_sampling", [None] * len(prompt_lengths))[index],
                stop_on_eos=getattr(self, "_offline_stop_on_eos", [self.early_stop] * len(prompt_lengths))[index],
            )
            row.stats.prefill_calls = prefill_calls[index]
            if row.padded_generation == 0:
                row.state = DONE
            elif row.stop_on_eos and bool(self.decoder.eos_is_terminal(block.unsqueeze(0)).all()):
                # EOS as the seed: skip straight to the commit, as the dense
                # runner does, and record the zero-denoise block.
                row.terminal = True
                row.state = COMMIT
                row.stats.denoise_per_block.append(0)
            rows.append(row)
        return rows

    def _run_block_loop(self, rows: list[RowState], profile=None) -> None:
        block_length = int(self.block_length)
        while True:
            denoising = [row for row in rows if row.state == DENOISE]
            committing = [row for row in rows if row.state == COMMIT]
            if not denoising and not committing:
                break

            if denoising:
                if profile is not None:
                    profile.begin()
                    profile.count("denoise_forwards")
                    profile.count("denoise_rows", len(denoising))
                started = time.perf_counter()
                logits = self._launch(denoising, causal=False)
                if profile is not None:
                    profile.mark("denoise_forward")
                firsts = [p for p, row in enumerate(denoising) if row.first_block and row.denoise_steps == 0]
                if firsts:
                    self._first_step_vectors(denoising, firsts)
                keep = denoising[0].records is not None
                if keep:                                # the statistics of the logits this step decides on
                    before = torch.stack([row.block for row in denoising])
                    n_mask, step = step_stats(before, logits[: len(denoising)], int(self.decoder.mask_id),
                                              self.decoder.eos_ids)
                if profile is not None:
                    profile.mark("stats")
                for position, row in enumerate(denoising):
                    row.stats.denoise_calls += 1
                    row.denoise_steps += 1
                    self.decoder.step(
                        logits[position : position + 1], row.block.unsqueeze(0),
                        sampling=row.sampling,
                    )
                    resolved = not bool(
                        self.decoder.has_masks(row.block.unsqueeze(0)).any()
                    )
                    terminal = row.stop_on_eos and bool(
                        self.decoder.eos_is_terminal(row.block.unsqueeze(0)).all()
                    )
                    if resolved or terminal:
                        row.terminal = terminal
                        row.stats.denoise_per_block.append(row.denoise_steps)
                        row.state = COMMIT
                    elif row.denoise_steps >= self.max_denoise_steps:
                        remaining = int(
                            (row.block == self.decoder.mask_id).sum()
                        )
                        raise NemotronBlockBudgetExceeded(
                            f"request row {row.index}: {remaining} masked "
                            f"position(s) remain after {self.max_denoise_steps} "
                            f"denoising steps at prefix length "
                            f"{row.prefix_length}"
                        )
                if profile is not None:
                    profile.mark("decode_step")
                if keep:
                    left = (torch.stack([row.block for row in denoising]) == int(self.decoder.mask_id)).sum(dim=1)
                    host = torch.cat((n_mask.float().unsqueeze(1), left.float().unsqueeze(1), step.float()),
                                     dim=1).cpu().tolist()
                    ms = round((time.perf_counter() - started) * 1000.0, 4)
                    for row, values in zip(denoising, host, strict=True):
                        row.records.append(step_record(values, ms=ms, rows=len(denoising)))
                if profile is not None:
                    profile.mark("records")

            if committing:
                if profile is not None:
                    profile.begin()
                    profile.count("commit_forwards")
                    profile.count("commit_rows", len(committing))
                started = time.perf_counter()
                logits = self._launch(committing, causal=True)
                if profile is not None:
                    profile.mark("commit_forward")
                for position, row in enumerate(committing):
                    row.stats.commit_calls += 1
                    row.stats.blocks += 1
                    row.emitted.append(row.block.clone())
                    row.prefix_length += block_length
                    # Sampling stays outside graph capture. A captured argmax
                    # must not replace a nonzero-temperature seed.
                    row.seed = int(sample_tokens(logits[position, -1], row.sampling))
                    row.denoise_steps = 0
                    if row.terminal or (
                        len(row.emitted) >= row.block_budget
                    ):
                        row.state = DONE
                        continue
                    row.block = torch.full(
                        (block_length,), self.decoder.mask_id,
                        dtype=row.block.dtype, device=self.device,
                    )
                    row.block[0] = row.seed
                    self._apply_thinking_budget(row.block, row.emitted)
                    if row.stop_on_eos and bool(
                        self.decoder.eos_is_terminal(row.block.unsqueeze(0)).all()
                    ):
                        row.terminal = True
                        row.state = COMMIT
                        row.stats.denoise_per_block.append(0)
                    else:
                        row.state = DENOISE
                if committing[0].records is not None:   # the commit forward: the step without masked positions
                    ms = round((time.perf_counter() - started) * 1000.0, 4)   # the seeds above waited for it
                    for row in committing:
                        row.records.append(commit_record(ms, len(committing)))
                        row.block_stats, row.block_records, row.records = block_summary(row.records), row.records, []
                if profile is not None:
                    profile.mark("commit_step")

    def _launch(self, rows: list[RowState], *, causal, hidden: bool = False) -> torch.Tensor:
        """One forward over ``rows``: ``causal`` True (commit), False (denoise), or ``NEMOTRON_MIXED``: each row
        by its own phase, rows in COMMIT causal and the others bidirectional (plans of T forwards). Returns the
        logits, or with ``hidden`` the final hidden states (--decode-head-masked: the caller applies the head)."""
        from fluxserve.backend.execution.fa4_cuda_graph_runner import NEMOTRON_MIXED, split_kv_splits

        mixed = causal == NEMOTRON_MIXED
        row_causal = [row.state == COMMIT for row in rows] if mixed else None
        seq_ids = torch.tensor(
            [row.seq_id for row in rows], device=self.device, dtype=torch.long
        )
        q_offsets = torch.tensor(
            [row.prefix_length for row in rows], device=self.device, dtype=torch.long
        )
        tokens = torch.stack([row.block for row in rows], dim=0)
        positions = (
            torch.arange(int(self.block_length), device=self.device).unsqueeze(0)
            + q_offsets.unsqueeze(1)
        )
        # --fa4-split-kv-min-len: the rows' longest KV (the end of the latest block, a host int) chooses the split
        # graphs or, eagerly, split_kv_splits(rows)
        split_min = self._split_kv_min_len()
        long_kv = bool(split_min) and max(row.prefix_length for row in rows) + int(self.block_length) >= split_min
        replay = self._graph_replay(
            seq_ids=seq_ids, tokens=tokens, positions=positions, causal=causal, row_causal=row_causal,
            long_kv=long_kv,
        )
        tap = bool(getattr(self, "mask_vector_layer", 0)) and causal is not True
        if replay is not None:
            self._last_graph_seed = replay.seed
            self.last_mask_vector = getattr(replay, "mask_vector", None) if tap else None
            self._last_launch_eager = False
            states = getattr(replay, "hidden", None)
            if states is not None:                      # a graph without the head (--decode-head-masked)
                return states if hidden else self.model._get_logits(states)
            return replay.logits
        self._last_graph_seed = None
        logits = self._paged_forward(
            seq_ids=seq_ids,
            tokens=tokens,
            q_offsets=q_offsets,
            causal=False if mixed else causal,
            is_prefill=False,
            max_input_len=int(self.block_length),
            positions=positions,
            row_causal=row_causal,
            **({"num_splits": split_kv_splits(len(rows), "nemotron")} if long_kv else {}),
            **({"return_hidden": True} if hidden else {}),
        )
        # the model's tap (mask_vector_layer) holds this forward's residual stream after that layer
        self.last_mask_vector = mask_vectors(self.model.model.tap, tokens, self.decoder.mask_id) if tap else None
        self._last_launch_eager = True
        return logits

    def _first_step_vectors(self, denoising: list[RowState], firsts: list[int]) -> None:
        """Rows at the first denoising forward of their request's first block (``firsts``: positions in
        ``denoising``): keep the request policy's mask vector, the mean of the tapped layer over the block's
        masked positions, and with FLUX_TRACE_LAYERS write the per-layer means of
        this eager forward (the trace's ``block0_layers``, for the layer sweep)."""
        vectors = getattr(self, "last_mask_vector", None)
        if vectors is not None:
            index = torch.tensor(firsts, dtype=torch.long, device=vectors.device)
            picked = vectors.index_select(0, index).float().cpu().numpy()
            for k, position in enumerate(firsts):
                denoising[position].mask_vector = picked[k]
        tracer = get_decode_tracer()
        layers = tracer is not None and getattr(tracer, "layers_enabled", False)
        if layers and getattr(self, "_last_launch_eager", False):    # hooks do not fire in a graph replay
            seq_ids = torch.tensor([row.seq_id for row in denoising], dtype=torch.long)
            block = torch.stack([row.block for row in denoising])
            tracer.block0_layer_means(seq_ids, block, int(self.decoder.mask_id), rows=firsts)

    def _assemble(self, rows, prompts, prompt_lengths, generation_lengths,
                  padded_prompt_len):
        mask_id = self.decoder.mask_id
        width = padded_prompt_len + max(generation_lengths, default=0)
        output = torch.full(
            (len(rows), width), mask_id, dtype=prompts.dtype, device=prompts.device
        )
        for row in rows:
            generated = (
                torch.cat(row.emitted, dim=0)
                if row.emitted
                else prompts.new_empty((0,))
            )
            row.stats.internal_tokens = int(generated.shape[0])
            generated = generated[: row.generation_length]
            if row.stop_on_eos:
                cut = int(self.decoder.first_eos_index(generated.unsqueeze(0))[0])
                generated = generated[: min(cut + 1, generated.shape[0])]
            row.stats.returned_tokens = int(generated.shape[0])
            output[row.index, : row.prompt_length] = prompts[
                row.index, : row.prompt_length
            ]
            output[
                row.index, padded_prompt_len : padded_prompt_len + generated.shape[0]
            ] = generated
        return output


__all__ = ["NemotronFA4DiffusionRunner"]
