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
    Adapter for different scheduling policy
"""


from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.metrics import overhead as _ovh


@dataclass
class ScheduledBatch:
    request_ids: list[str]


class DefaultSchedulerAdapter:
    def __init__(self, max_batch_size: int):
        self.max_batch_size = max_batch_size
        self._queue: list[str] = []
        self._active: set[str] = set()

    def submit(self, requests: Iterable[RequestState]) -> None:
        for req in requests:
            if req.rid not in self._active:
                self._active.add(req.rid)
                self._queue.append(req.rid)

    def next_batch(self) -> ScheduledBatch | None:
        if not self._queue:
            return None
        request_ids = self._queue[: self.max_batch_size]
        del self._queue[: self.max_batch_size]
        return ScheduledBatch(request_ids=request_ids)

    def finish(self, request_id: str) -> None:
        self._active.discard(request_id)
        # A request may be finished before its queued batch is consumed.
        # Remove the stale entry so a later resubmission starts a fresh FIFO
        # position instead of scheduling the completed request again.
        self._queue = [rid for rid in self._queue if rid != request_id]

    def abort(self, request_id: str) -> None:
        self.finish(request_id)


class PrefixCacheMirror:
    """The device pages of the native prefix cache, kept from its KV events (``enable_kv_cache_events``).

    A stored block carries its parent block's hash and its tokens, so the cached prefix of a prompt is the
    longest chain of its pages, from the first, that the mirror holds. A page is keyed by its parent's hash and
    the hash of its tokens."""

    def __init__(self, page_size: int):
        self.page_size = int(page_size)
        self.children: dict[tuple, int] = {}      # (parent block hash or None, hash of the page's tokens) -> hash
        self.keys: dict[int, tuple] = {}          # block hash -> its key

    def __len__(self) -> int:
        return len(self.keys)

    def apply(self, events) -> None:
        size = self.page_size
        for event in events:
            if event.kind == "BlockStored":
                parent = event.parent_block_hash
                tokens = list(event.token_ids)
                for i, block_hash in enumerate(event.block_hashes):
                    key = (parent, hash(tuple(tokens[i * size : (i + 1) * size])))
                    self.children[key] = block_hash
                    self.keys[block_hash] = key
                    parent = block_hash
            elif event.kind == "BlockRemoved":
                for block_hash in event.block_hashes:
                    key = self.keys.pop(block_hash, None)
                    if key is not None and self.children.get(key) == block_hash:
                        del self.children[key]

    def cached_tokens(self, tokens, limit: int) -> int:
        """Tokens of ``tokens`` from the first that the device cache holds, in whole pages, at most ``limit``."""
        size, parent, n = self.page_size, None, 0
        while n + size <= limit:
            block_hash = self.children.get((parent, hash(tuple(tokens[n : n + size]))))
            if block_hash is None:
                break
            parent, n = block_hash, n + size
        return n


class PagedSchedulerAdapter:
    """Plan-oriented wrapper around the native C++ scheduler."""

    uses_execution_plans = True
    # --preempt-recompute and --kv-admission memory (__init__). Class defaults, so that an adapter built without
    # __init__ (the tests' stubs, object.__new__) runs without these options.
    preempt_recompute = False
    preemptions = 0
    memory_admission = False
    _arrival_seq: dict | None = None
    _next_arrival_seq = 0
    _spec_tokens: dict | None = None
    prefill_batch = 0
    _batch: dict = {}

    def __init__(
        self,
        max_batch_size: int,
        max_scheduled_tokens: int,
        page_size: int,
        num_device_pages: int,
        max_model_len: int,
        full_prompt_prefill: bool = False,
        max_resident_requests: int = 0,
        decode_with_prefill: bool = False,
        mixed_prefill_decode: bool = False,
        enable_prefix_cache: bool = False,
        num_host_pages: int = 0,
        retract_by_priority: bool = False,
        preempt_recompute: bool = False,
        memory_admission: bool = False,
        pinned_priority_below: float | None = None,
        keep_device_after_write_back: bool = False,
        prefill_batch: int = 0,
        prefill_batch_wait_ms: float = 200.0,
    ):
        try:
            from flux_scheduler import (
                ExecutionEvent,
                ForwardEvent,
                RequestSpec,
                Scheduler,
                SchedulerConfig,
            )
        except ImportError as exc:
            raise RuntimeError(
                "flux_scheduler is not installed. Install flux-scheduler before "
                "using scheduler_policy='paged'."
            ) from exc

        cfg = SchedulerConfig()
        cfg.max_batch_size = max_batch_size
        self.max_batch_size = int(max_batch_size)        # the forward rows (--prefill-batch reads it)
        cfg.max_resident_requests = int(max_resident_requests)
        if decode_with_prefill:  # a round with prefills still fills its decode rows
            cfg.decode_with_prefill = True
        if mixed_prefill_decode:  # upstream mixed batches: decodes first, prefills in the rows left over
            cfg.enable_mixed_prefill_decode = True
        cfg.max_scheduled_tokens = max_scheduled_tokens
        cfg.page_size = page_size
        cfg.decode_input_tokens = page_size
        cfg.num_device_pages = num_device_pages
        # --kv-host-pages N: the native host tier. A request that the device pool
        # cannot hold is written back to N host pages and loaded back later instead of being dropped, and the
        # prefix cache keeps pages it evicts there; the engine runs the copies (AsyncLLM._execute_cache_ops).
        self.num_host_pages = int(num_host_pages)
        cfg.disable_l2_cache = self.num_host_pages <= 0
        if self.num_host_pages > 0:
            cfg.num_host_pages = self.num_host_pages
        # --kv-host-keep-device: a finished request's device copy stays after its host write-back (an inclusive
        # two-tier cache), so a next request that extends it hits the device and an eviction becomes a load-back
        self.keep_device_after_write_back = bool(keep_device_after_write_back)
        if self.keep_device_after_write_back:
            if self.num_host_pages <= 0:
                raise ValueError("--kv-host-keep-device needs the host tier (--kv-host-pages)")
            if not hasattr(cfg, "keep_device_after_write_back"):
                raise RuntimeError("--kv-host-keep-device needs a flux_scheduler built with keep_device_after_write_back")
            cfg.keep_device_after_write_back = True
        # --retract-by-priority: the native scheduler retracts the worst priority first, the
        # most tokens among equals (a native build that has the field).
        if retract_by_priority:
            if not hasattr(cfg, "retract_by_priority"):
                raise RuntimeError("--retract-by-priority needs a flux_scheduler built with retract_by_priority")
            cfg.retract_by_priority = True
        # --block-boundary-rows (PolicySchedulerAdapter): a request in decode whose priority lies below this value
        # takes the plan's decode rows before every other request, also before a new request that needs no prefill
        # row and would otherwise come first
        if pinned_priority_below is not None:
            if not hasattr(cfg, "pinned_priority_below"):
                raise RuntimeError("--block-boundary-rows needs a flux_scheduler built with pinned_priority_below")
            cfg.pinned_priority_below = float(pinned_priority_below)
        # --enable-prefix-cache (LLaDA2.x, page = block): a prompt's pages that a
        # finished request left in the device cache are reused. The KV events keep the policy's mirror of it.
        cfg.disable_prefix_cache = not enable_prefix_cache
        cfg.enable_kv_cache_events = bool(enable_prefix_cache)
        self.prefix_mirror = PrefixCacheMirror(page_size) if enable_prefix_cache else None
        # per request: its prefill length, and the prompt tokens the cache served (known at its first plan)
        self._prefill_length: dict[str, int] = {}
        self.cached_tokens: dict[str, int] = {}
        self.prefix_totals = {"requests": 0, "prefill_tokens": 0, "cached_tokens": 0}
        self._request_spec_cls = RequestSpec
        self._execution_event_cls = ExecutionEvent
        self._forward_event = ForwardEvent
        self._scheduler = Scheduler(cfg)
        self.page_size = int(page_size)
        self.max_model_len = int(max_model_len)
        # LLaDA folds the prompt's unaligned tail into its first decode block,
        # so it prefills the block-aligned floor. A model whose blocks must
        # start after the whole prompt -- because the block's first position is
        # seeded by the prefill's own last logit -- needs the full length.
        self.full_prompt_prefill = bool(full_prompt_prefill)
        self._active: set[str] = set()
        # --preempt-recompute: a request the native scheduler drops when its device pool
        # runs out (no host tier) comes back (``requeue``) under its id with its prompt and the tokens its KV held
        # as one prefill. Those are the tokens of its ExtendResults (a runner sends what it wrote into the KV,
        # ForwardStepResult.kv_token_ids). A model whose blocks start after the whole prompt only: LLaDA folds the
        # prompt's unaligned tail into its first block.
        if preempt_recompute and not self.full_prompt_prefill:
            raise ValueError("--preempt-recompute needs a model that prefills its whole prompt (Diffusion-Gemma)")
        self.preempt_recompute = bool(preempt_recompute)
        self._kv_tokens: dict[str, list[int]] = {}
        self._resume: set[str] = set()              # requeued, not yet back in the native scheduler
        self._held: list[RequestState] = []        # requeued, held until the pool has room for them (_release_held)
        self.preemptions = 0
        # --kv-admission memory: a new request waits here, not in the native scheduler,
        # until the device pool has room for it (_release_new). The native scheduler schedules new prefills before
        # running decodes and loads retracted requests back last, and it retracts only when no row at all can be
        # scheduled; at R = 1024 its admission is bounded by the first chunk's pages alone, so under a burst of long
        # prompts new prefills take the pages that retractions free and the host tier fills.
        self.memory_admission = bool(memory_admission)
        self.max_residents = int(max_resident_requests)
        self._new: dict[str, RequestState] = {}    # arrived, not yet released (insertion order = arrival)
        # released, prefill not done: (the pages it needs in all, the pages its scheduled chunks hold; _note_prefill)
        self._filling: dict[str, tuple[int, int]] = {}
        # the device pool: the allocator's free pages before anything ran. Its free pages
        # later leave out the pages its tree keeps from finished requests (FinishEvent inserts them with the prefix
        # cache on or off), which an allocation evicts; the admission counts the pool less the residents' pages.
        self._pool_pages = int(self._scheduler.available_kv_pages())
        self.memory_counts = {"admitted": 0, "held_plans": 0, "held_retracted": 0}
        self._memory_last: dict = {}
        # Each request's place in arrival order, given at its first submission and kept when it is submitted again
        # (--preempt-recompute): the native scheduler breaks ties between equal priorities by it, and a requeued
        # request must not fall behind the requests that arrived after it.
        self._arrival_seq = {}
        self._next_arrival_seq = 0
        # --prefill-batch N: a new request waits here, not in the native scheduler, and the waiting ones go to it
        # together at the next plan once N wait, the oldest has waited --prefill-batch-wait-ms, or fewer than
        # max_batch_size requests are resident (free rows: nothing to win by waiting). A prefill is an eager forward
        # whose cost hardly depends on how many prompts it holds (about 20 ms of host work on a B200 for one short
        # prompt or for twenty), and with decode with prefill a plan that admits one arrival pays it for one; the
        # residents keep the rows full meanwhile. NVIDIA Triton's dynamic batcher holds requests the same way
        # (preferred batch sizes, a maximum queue delay).
        if int(prefill_batch) < 0 or float(prefill_batch_wait_ms) < 0:
            raise ValueError(f"bad --prefill-batch {prefill_batch} / --prefill-batch-wait-ms {prefill_batch_wait_ms}")
        if int(prefill_batch) > 0 and memory_admission:
            raise ValueError("--prefill-batch and --kv-admission memory both hold new requests: choose one")
        self.prefill_batch = int(prefill_batch)
        self.prefill_batch_wait_s = float(prefill_batch_wait_ms) / 1000.0
        self._batch = {}                            # rid -> (request, arrival time), in arrival order
        self.prefill_batch_counts = {"batches": 0, "released": 0}

    def submit(self, requests: Iterable[RequestState]) -> None:
        if self.memory_admission:                # --kv-admission memory: released by _release_new
            for req in requests:
                if req.rid not in self._active:
                    self._new.setdefault(req.rid, req)
            return
        if self.prefill_batch > 0:               # --prefill-batch: released together by _release_batch
            now = time.monotonic()
            for req in requests:
                if req.rid not in self._active and req.rid not in self._batch:
                    self._batch[req.rid] = (req, now)
            return
        self._submit_native(requests)

    def _release_batch(self) -> list:
        """--prefill-batch: the held new requests go to the native scheduler together (``__init__``'s notes)."""
        if not self._batch:
            return []
        oldest = next(iter(self._batch.values()))[1]
        if (len(self._batch) < self.prefill_batch and len(self._active) >= self.max_batch_size
                and time.monotonic() - oldest < self.prefill_batch_wait_s):
            return []
        reqs = [req for req, _ in self._batch.values()]
        self._batch = {}
        self._submit_native(reqs)
        self.prefill_batch_counts["batches"] += 1
        self.prefill_batch_counts["released"] += len(reqs)
        self._released(reqs)
        return reqs

    def _submit_native(self, requests: Iterable[RequestState]) -> None:
        """Submit ``requests`` to the native scheduler, each once; a request is active (``_active``) only once it is
        submitted, so that a batch that fails validation leaves nothing behind for ``take_dropped`` to report."""
        specs, resumed = {}, []
        for req in requests:
            if req.rid in self._active or req.rid in specs:
                continue
            spec = self._request_spec_cls()
            spec.request_id = req.rid
            spec.tokens = list(req.input_ids)
            spec.prefill_length = self.prefill_length(req)
            if self.preempt_recompute and req.rid in self._resume:   # a preempted request: its KV is prefilled again
                spec.tokens = spec.tokens + self._kv_tokens.get(req.rid, [])
                spec.prefill_length = len(spec.tokens)
                resumed.append(req.rid)
            if spec.prefill_length > self.max_model_len:
                raise ValueError(
                    f"aligned prefill length {spec.prefill_length} exceeds "
                    f"max_model_len={self.max_model_len}"
                )
            seq = self._arrival_seq.get(req.rid) if self._arrival_seq else None
            spec.arrival_seq = self._next_arrival_seq if seq is None else seq
            if seq is None:
                self._next_arrival_seq += 1
            specs[req.rid] = spec
        if not specs:
            return
        self._scheduler.submit_requests(list(specs.values()))
        if self._arrival_seq is None:
            self._arrival_seq = {}
        if self._spec_tokens is None:
            self._spec_tokens = {}
        for rid, spec in specs.items():
            self._active.add(rid)
            self._prefill_length[rid] = int(spec.prefill_length)
            self._arrival_seq[rid] = int(spec.arrival_seq)
            self._spec_tokens[rid] = len(spec.tokens)   # the tokens its KV holds once its (re)prefill is done
        for rid in resumed:
            self._resume.discard(rid)
            self.cached_tokens.setdefault(rid, 0)       # not its first plan: on_first_plan does not fire again

    def prefill_length(self, req: RequestState) -> int:
        return len(req.input_ids) if self.full_prompt_prefill else req.aligned_prefill_length(self.page_size)

    def cache_limit(self, req: RequestState) -> int:
        """The most prompt tokens the native cache can serve: whole pages of all tokens but the last
        (``GetFullPagedTokens(except_last=True)``), within the prefill."""
        whole = (len(req.input_ids) - 1) // self.page_size * self.page_size
        return max(0, min(whole, self.prefill_length(req)))

    def sync_prefix_mirror(self) -> None:
        if self.prefix_mirror is not None:
            self.prefix_mirror.apply(self._scheduler.drain_kv_events())

    def next_plan(self):
        with _ovh.Clock(_ovh.ADAPTER, "p_admit"):            # FLUX_OVERHEAD_TIMING (metrics/overhead.py)
            self._release_held()                             # preempted requests come back before new ones
            self._release_new()
            self._release_batch()
        with _ovh.Clock(_ovh.ADAPTER, "p_native"):
            plan = self._scheduler.next_execution_plan()
        if self._filling:
            self._note_prefill(plan)
        self.sync_prefix_mirror()
        for op in plan.forward:
            request_ids = list(op.request_ids)
            if not request_ids or all(rid in self.cached_tokens for rid in request_ids):
                continue
            num_prefill = int(op.num_extends())
            prefix_lens = list(op.extend_prefix_lens) if num_prefill else []
            for row, rid in enumerate(request_ids):
                if rid in self.cached_tokens or rid not in self._prefill_length:
                    continue
                # A request's first plan: a prefill row starts after the cached prefix; a request without a
                # prefill row had its whole prefill cached (or none to do).
                prefill = self._prefill_length[rid]
                cached = int(prefix_lens[row]) if row < num_prefill else prefill
                self.cached_tokens[rid] = cached
                self.prefix_totals["requests"] += 1
                self.prefix_totals["prefill_tokens"] += prefill
                self.prefix_totals["cached_tokens"] += cached
                self.on_first_plan(rid, cached)
        return plan

    def on_first_plan(self, rid: str, cached: int) -> None:
        """Hook: the request is in a plan for the first time; ``cached`` prompt tokens came from the cache."""

    def _forget(self, rid: str) -> None:
        self._prefill_length.pop(rid, None)
        self.cached_tokens.pop(rid, None)
        if self._spec_tokens:
            self._spec_tokens.pop(rid, None)

    def take_dropped(self) -> list[str]:
        """Requests the native scheduler ended on its own (a drop when its device pool ran out: without the host
        tier, when no retraction would free a page, when the host tier could not take a retraction); forget and
        return them. The native scheduler reports each once, in the plan that removes it."""
        dropped = [rid for rid in self._scheduler.take_dropped() if rid in self._active]
        self._active.difference_update(dropped)
        for rid in dropped:
            self._forget(rid)
        return dropped

    def cache_ops_done(self, op_ids) -> None:
        """The host tier's write-backs ``op_ids`` are copied (AsyncLLM._execute_cache_ops); the native scheduler
        frees their device pages and moves a retracted request on to Retracted."""
        from flux_scheduler import Cache

        event = self._execution_event_cls()
        for op_id in op_ids:
            done = Cache.WriteBackDoneEvent()
            done.op_id = int(op_id)
            done.success = True
            event.add_event(done)
        self._scheduler.advance(event)

    def _advance(self, events: list) -> None:
        """``events`` to the native scheduler as one ExecutionEvent, in their order; nothing when there are none."""
        if events:
            event = self._execution_event_cls()
            for ev in events:
                event.add_event(ev)
            self._scheduler.advance(event)

    def advance_forward(
        self,
        *,
        token_results: dict[str, list[int]] | None = None,
        finished_ids: Iterable[str] = (),
        reserve_tokens: dict[str, int] | None = None,
        block_stats: dict[str, tuple] | None = None,
        block_progress: dict[str, int] | None = None,
    ) -> None:
        events = []
        for rid, tokens in (token_results or {}).items():
            if tokens:
                ev = self._forward_event.ExtendResult()
                ev.request_id = rid
                ev.tokens = list(tokens)
                events.append(ev)
                if self.preempt_recompute:
                    self._kv_tokens.setdefault(rid, []).extend(int(t) for t in tokens)
        for rid, reserve in (reserve_tokens or {}).items():
            ev = self._forward_event.UpdateReserveNumTokens()
            ev.request_id = rid
            ev.reserve_num_tokens_in_next_schedule_event = int(reserve)
            events.append(ev)
        for rid in finished_ids:
            ev = self._forward_event.Finish()
            ev.request_id = rid
            events.append(ev)
            self._active.discard(rid)
            self._forget(rid)
            if self._arrival_seq:
                self._arrival_seq.pop(rid, None)
            if self.preempt_recompute:
                self._kv_tokens.pop(rid, None)
        self._advance(events)

    def kv_pages(self) -> tuple[int, int]:
        """The native scheduler's device pages: free in its allocator (pages that the prefix cache's tree holds do not
        count), and held by requests in prefill or decode (each page once), for the plan timing's ``kv_free`` and
        ``kv_active``."""
        return int(self._scheduler.available_kv_pages()), int(self._scheduler.active_kv_pages())

    def admission_pages(self, req: RequestState) -> int:
        """Device pages a new request takes before its first decode: its prefill, the block it opens and the first
        decode's reserve (as ``_release_held``)."""
        return -(-self.prefill_length(req) // int(self.page_size)) + 2

    def _admission_order(self, reqs: list) -> list:
        """The order in which held new requests are released: arrival (the request policy's in the subclass)."""
        return reqs

    def _free_pages(self) -> tuple[int, int]:
        """(free, pending) for the admission gates (``_release_new``, ``_release_held``): the device pool less the
        pages no allocation can take (``held_kv_pages``: the residents' and the retracted requests' pages, pins,
        copies in flight), less ``pending``, the pages that released requests still need for their prefill
        (``_filling``). Not the allocator's free pages: they leave out the tree's pages of finished requests, which
        allocations evict, so admission by them would hold requests back while such pages fill the pool."""
        for rid in [rid for rid in self._filling if rid not in self._active]:
            self._filling.pop(rid)                  # ended or dropped before its prefill was done
        pending = sum(max(0, need - held) for need, held in self._filling.values())
        return self._pool_pages - int(self._scheduler.held_kv_pages()) - pending, pending

    def _release_new(self) -> list:
        """--kv-admission memory: release held new requests to the native scheduler, in ``_admission_order``, while
        the free pages (``_free_pages``), less what the retracted requests need to come back, cover the next
        request's ``admission_pages`` plus one page for every resident's next block. The first request that does not
        fit stops the round (vLLM breaks there too), unless nothing is resident; at most R residents, retracted ones
        included. A retracted request's return thus comes before any new request (vLLM puts preempted requests at the
        head of its waiting queue and admits nothing in a step that preempted, vllm/v1/core/sched/scheduler.py;
        SGLang retracts to the head of its queue and raises its admission ratio, ``retract_decode``,
        ``new_token_ratio``), but admission stops only while its pages are not covered: with more residents than rows
        it comes back when the policy gives it a row, which may be long after the pool has room for it. The host tier
        thus holds what the residents outgrow, not what admission took."""
        if not self.memory_admission:
            return []
        retracted = int(self._scheduler.retracted_size())
        free, pending = self._free_pages()
        reserved = int(self._scheduler.retracted_return_pages()) if retracted else 0
        out = []
        if self._new:
            free -= reserved
            room = (self.max_residents - len(self._active)) if self.max_residents > 0 else len(self._new)
            residents = len(self._active)
            for req in self._admission_order(list(self._new.values()))[:max(room, 0)]:
                need = self.admission_pages(req)
                if free < need + residents + len(out) and (residents or out):
                    break
                out.append(req)
                free -= need
            if not out:
                self.memory_counts["held_plans"] += 1
                if reserved:
                    self.memory_counts["held_retracted"] += 1
        if out:
            for req in out:
                self._new.pop(req.rid, None)
            self._submit_native(out)
            for req in out:
                self._filling[req.rid] = (self.admission_pages(req), 0)
            self.memory_counts["admitted"] += len(out)
            self._released(out)
        self._memory_last = {"held": len(self._new), "residents": len(self._active), "retracted": retracted,
                             "reserved": reserved, "free": int(free), "pending": int(pending), "released": len(out)}
        return out

    def _note_prefill(self, plan) -> None:
        """--kv-admission memory: the pages each released request's scheduled prefill chunks hold after ``plan`` (a
        chunk ends at its prefix plus its tokens); a request whose last chunk is in the plan, or that has a decode
        row, holds its prefill's pages and leaves ``_filling``. The native token size cannot tell: it is the whole
        prompt from submission on, so by it a released request would hold no pages yet and admission would release
        nearly every waiting request at once."""
        page = int(self.page_size)
        for op in plan.forward:
            request_ids = list(op.request_ids)
            if not any(rid in self._filling for rid in request_ids):
                continue
            num_prefill = int(op.num_extends())
            lengths, prefix_lens = list(op.input_lengths), list(op.extend_prefix_lens)
            for row, rid in enumerate(request_ids):
                if rid not in self._filling:
                    continue
                done = int(prefix_lens[row]) + int(lengths[row]) if row < num_prefill else None
                if done is None or done >= self._prefill_length.get(rid, 0):
                    self._filling.pop(rid)
                else:
                    self._filling[rid] = (self._filling[rid][0], -(-done // page))

    def memory_record(self) -> dict:
        """--kv-admission memory: the state at the last plan and the counts since the start (the plan timing's
        ``memory_adm``)."""
        return {**self._memory_last, **self.memory_counts}

    def requeue(self, req: RequestState) -> None:
        """--preempt-recompute: ``req`` was dropped by the native scheduler (``take_dropped``) and its runner slot
        given back. It waits (``_park``) and is then submitted again with its prompt and the tokens its KV held as one
        prefill."""
        if not self.preempt_recompute:
            raise RuntimeError("requeue needs --preempt-recompute")
        self.preemptions += 1
        self._resume.add(req.rid)
        self._park(req)

    def _park(self, req: RequestState) -> None:
        """Where a requeued request waits: held until the pool has room for it (``_release_held``)."""
        self._held.append(req)

    # -- cross-GPU preemption: a request leaves this server with its token state, or comes in with it ----------

    def export_request(self, rid: str) -> dict:
        """What this adapter knows of a request that leaves for another server: the tokens its KV holds beyond the
        prompt (the committed canvases' raw tokens, which the other server prefills again). The caller then aborts it
        here, which frees its pages."""
        if not self.preempt_recompute:
            raise RuntimeError("cross-GPU preemption needs --preempt-recompute (the request's KV is prefilled again)")
        return {"kv_tokens": [int(t) for t in self._kv_tokens.get(rid, ())]}

    def adopt(self, req: RequestState, sched: dict) -> None:
        """A request preempted on another server comes in (``export_request`` there): it waits as a requeued request
        does, and is then submitted under its id with its prompt and its committed tokens as one prefill."""
        if not self.preempt_recompute:
            raise RuntimeError("cross-GPU preemption needs --preempt-recompute (the request's KV is prefilled again)")
        if req.rid in self._active or req.rid in self._resume:
            raise ValueError(f"request {req.rid} is already on this server")
        self._kv_tokens[req.rid] = [int(t) for t in sched.get("kv_tokens", ())]
        self._resume.add(req.rid)
        self._park(req)

    def phase(self, rid: str) -> str:
        """``run``: in the native scheduler (resident or about to be); ``wait``: held or not yet released."""
        if rid in self._resume or rid in getattr(self, "_new", ()) or rid in getattr(self, "waiting", ()):
            return "wait"
        return "run" if rid in self._active else "wait"

    def _release_held(self) -> list:
        """Requeued requests go back to the native scheduler, oldest first and before any new request, only while
        the free pages (``_free_pages``) cover a request's prefill (prompt and committed tokens, the block it opens
        and the first decode's reserve) plus one page for every resident's next block, or when nothing is resident.
        Without this hold the native scheduler admits a dropped request as soon as its own pages are free again and
        drops it before it decodes: a livelock of one drop and one requeue per plan. vLLM admits no waiting request
        in a step that preempted (vllm/v1/core/sched/scheduler.py, ``if not preempted_reqs``); SGLang raises its
        admission ratio after a retraction (``retract_decode``, ``new_token_ratio``)."""
        if not self.preempt_recompute or not self._held:
            return []
        free, _ = self._free_pages()
        out = []
        while self._held:
            req = self._held[0]
            tokens = len(req.input_ids) + len(self._kv_tokens.get(req.rid, ()))
            need = -(-tokens // int(self.page_size)) + 2
            if self._active and free < need + len(self._active):
                break
            self._held.pop(0)
            PagedSchedulerAdapter._submit_native(self, [req])
            self._filling[req.rid] = (need, 0)      # its prefill counts against the pool until it is scheduled
            free -= need
            out.append(req)
        if out:
            self._released(out)
        return out

    def _released(self, reqs) -> None:
        """Hook: ``reqs`` went to the native scheduler (``_release_held``, ``_release_new``)."""

    def update_priorities(self, priorities: dict[str, float]) -> None:
        """Set request priorities (lower runs first) for admission and decode-row choice."""
        events = []
        for rid, priority in priorities.items():
            if rid in self._active:
                ev = self._forward_event.UpdatePriority()
                ev.request_id = rid
                ev.priority = float(priority)
                events.append(ev)
        self._advance(events)

    def finish(self, request_id: str) -> None:
        self.advance_forward(finished_ids=[request_id])

    def abort(self, request_id: str) -> None:
        if self._batch and self._batch.pop(request_id, None) is not None:   # held: never in the native scheduler
            return
        if self.memory_admission:
            self._filling.pop(request_id, None)
            if self._new.pop(request_id, None) is not None:   # held: never in the native scheduler
                return
        if self.preempt_recompute:
            self._kv_tokens.pop(request_id, None)
            self._resume.discard(request_id)
            self._held = [req for req in self._held if req.rid != request_id]
        if self._arrival_seq:
            self._arrival_seq.pop(request_id, None)
        if request_id not in self._active:
            return
        ev = self._forward_event.Abort()
        ev.request_id = request_id
        self._advance([ev])
        self._active.discard(request_id)
        self._forget(request_id)


class TokenVectorizer:
    """Admission vector of a prompt: the mean of its input-embedding rows (layer 0 of the calibration
    traces). Keeps a float16 CPU copy of the embedding table so admission never waits on
    the device."""

    def __init__(self, weight):
        import torch

        self.table = weight.detach().to("cpu", dtype=torch.float16).numpy()

    def __call__(self, input_ids):
        # One gather and a float32 sum over it, without the float32 copy of every row (the
        # same additions in the same order as ``astype(np.float32).mean(axis=0)``, so the same vector, at half the
        # memory traffic of a long prompt's rows on the main thread)
        ids = np.asarray(input_ids if isinstance(input_ids, (list, tuple)) else list(input_ids), dtype=np.int64)
        return self.table.take(ids, axis=0).sum(axis=0, dtype=np.float32) / np.float32(len(ids))


def _input_embedding_layer(model):
    """The input-embedding layer: ``word_embeddings`` (LLaDA 2.x), ``embed_tokens`` (Diffusion-Gemma and other
    HF-style backbones)."""
    backbone = model.model
    for name in ("word_embeddings", "embed_tokens"):
        layer = getattr(backbone, name, None)
        if layer is not None:
            return layer
    raise RuntimeError(f"no input embedding table on {type(backbone).__name__}")


def input_embedding_table(model):
    """The input-embedding table the admission vector reads (``_input_embedding_layer``'s weight)."""
    return _input_embedding_layer(model).weight


def full_input_embedding_table(model, all_gather=None, chunk_rows: int = 8192):
    """The whole input-embedding table, on the CPU in float16. Under tensor parallelism each rank holds one shard
    of the vocabulary (``VocabParallelEmbedding``: rank r the rows r * n .. (r + 1) * n of the padded table), so the
    shards are gathered once, ``chunk_rows`` rows at a time so that the device holds no more than the ranks' chunks,
    in rank order, and the padding is cut off. A collective: every rank of the group calls
    it at the same point. ``all_gather(tensor) -> list of the ranks' tensors`` defaults to the tensor-parallel
    group's."""
    import torch                                  # this module keeps torch out of its import (numpy only)

    layer = _input_embedding_layer(model)
    weight = layer.weight.detach()
    tp = int(getattr(layer, "tp_size", 1) or 1)
    if tp <= 1:
        return weight.to("cpu", dtype=torch.float16)
    if int(getattr(layer, "num_embeddings", 0)) != int(getattr(layer, "org_vocab_size", 0)):
        raise RuntimeError("the admission vector under TP needs a table without added vocabulary")
    if all_gather is None:
        import torch.distributed as dist

        from fluxserve.backend.distributed import get_tp_group

        group = get_tp_group()
        if group.world_size != tp:
            raise RuntimeError(f"embedding sharded {tp} ways, tensor-parallel group of {group.world_size}")

        def all_gather(t):
            parts = [torch.empty_like(t) for _ in range(tp)]
            dist.all_gather(parts, t, group=group.device_group)
            return parts
    shards = [[] for _ in range(tp)]
    for i in range(0, weight.shape[0], max(1, int(chunk_rows))):
        for r, part in enumerate(all_gather(weight[i : i + chunk_rows].contiguous())):
            shards[r].append(part.to("cpu", dtype=torch.float16))
    table = torch.cat([torch.cat(rows, dim=0) for rows in shards], dim=0)
    return table[: int(layer.org_vocab_size)]


def footprint_overflow(base: int, dist, budget: int) -> float:
    """P(base + X > budget) for X with pmf ``dist`` over 0, 1, ... pages (--kv-admission predictive)."""
    first = int(budget) - int(base) + 1               # the smallest X that overflows
    if first <= 0:
        return 1.0
    return float(np.asarray(dist, dtype=float)[first:].sum()) if first < len(dist) else 0.0


# --block-boundary-rows: a request that a plan left inside a block is sent its policy value less this, which sorts it
# before every request the policy ranks, whatever the policy's scale (arrival times, forwards, seconds of service)
ROW_PIN = 1e15


class PolicySchedulerAdapter(PagedSchedulerAdapter):
    """Paged scheduler driven by a request policy: priorities from
    ``flux_policy.policy.RequestPolicy`` decide admission and the decode rows of each plan."""

    admission = None            # --kv-admission predictive (__init__); None: native admission
    defer_policy = False        # the deferred policy updates (__init__; the server's default)
    overlap_policy = False
    _deferred: tuple | list = ()
    block_boundary_rows = False  # --block-boundary-rows (__init__)
    _pinned: set | frozenset = frozenset()
    session_ttl = 0.0            # --policy-session-ttl (__init__); 0: no time-to-live

    def __init__(self, *args, policy, vectorizer=None, admission=None, defer_policy=False, block_boundary_rows=False,
                 session_ttl=0.0, **kwargs):
        super().__init__(*args, pinned_priority_below=-0.5 * ROW_PIN if block_boundary_rows else None, **kwargs)
        self.policy = policy
        self.vectorizer = vectorizer
        # --block-boundary-rows: preemption at block boundaries only. With R > B_f residents, a request whose
        # block a plan left open keeps its row in the next plans until that block ends (``_keep_rows``); the rows
        # that blocks or requests free go to the residents the policy ranks best. The engine reports every
        # unfinished row's open block after each plan (``block_open``).
        self.block_boundary_rows = bool(block_boundary_rows)
        self._pinned: set[str] = set()
        # --policy-session-ttl s (Continuum, arXiv 2511.02230: its scheduler's pins and ToolCallEstimator): when an
        # agent round that is not its session's last finishes, its session's KV is pinned on the device for s seconds
        # if the mean time of the tool the round calls (this_func_call), as measured between the session's earlier
        # rounds, is at most s (an unseen tool counts 0). The pin ends when the session's next round is in a plan
        # (its own prefix match then holds the pages), or at its deadline unless a round of the session waits. A pin is
        # a lock on the prefix cache's tree (Scheduler.pin_prefix); after it the pages may go to the host tier. Pins
        # give way only as Continuum's last resort (``_ttl_give_way``): when at most one request runs and the pool
        # cannot take the next allocation, the pin with the latest deadline goes.
        self.session_ttl = float(session_ttl)
        if self.session_ttl > 0:
            if self.prefix_mirror is None:
                raise ValueError("--policy-session-ttl needs the prefix cache (--enable-prefix-cache)")
            if not hasattr(self._scheduler, "pin_prefix"):
                raise RuntimeError("--policy-session-ttl needs a flux_scheduler built with pin_prefix")
        self._ttl_rounds: dict[str, dict] = {}         # live round -> session, last step, tool, its KV tokens
        self._ttl_waiting: dict[str, set] = {}         # session -> its rounds submitted and not yet in a plan
        self._ttl_departed: dict[str, tuple] = {}      # session -> (when its last round finished, that round's tool)
        self._ttl_tool_s: dict[str, list] = {}         # tool -> its measured times
        self._ttl_pins: dict[str, float] = {}          # session -> the pin's deadline (time.monotonic)
        self.ttl_counts = {"pins": 0, "pinned_tokens": 0, "long_tool": 0, "reused": 0, "expired": 0, "yielded": 0}
        # Deferred policy updates (the server's default): a plan's mask vectors,
        # finished blocks, progress and finished requests reach the policy while the next plan runs on the device
        # (``drain_deferred``, called by the engine while it waits for that plan), so their priorities reach the
        # native scheduler one plan later; the native scheduler itself hears of tokens, reserves and finished
        # requests at once. ``overlap_policy``: the engine drains during its plans; without it next_plan drains them
        # first.
        self.defer_policy = bool(defer_policy)
        self.overlap_policy = False
        self._deferred: list = []
        # --kv-admission predictive: admission moves into this adapter. A waiting
        # request goes to the native scheduler, in the policy's order, only while the probability
        # that the residents' KV footprints at their ends exceed the pool stays at most eps: each footprint is a
        # distribution, the request's pages now plus its remaining blocks as the policy's kNN model gives them
        # (NeighborModel.remaining_blocks_pmf), and their sum is the convolution. With --preempt-recompute what
        # the bound misses is preempted and comes back through the same queue.
        # admission: dict(pool=pages, margin=pages kept for the next plan, eps=float, block=tokens per block,
        #                 page=tokens per page, max_residents=R), or None (native admission).
        self.admission = admission
        self._requests: dict[str, RequestState] = {}   # requests in the native scheduler (prompt, token cap)
        self.admission_counts = {"admitted": 0, "held_plans": 0}
        self._admission_last: dict = {}
        self.waiting: dict[str, RequestState] = {}     # --kv-admission predictive: the requests not yet admitted
        # FLUX_POLICY_LOG=<path>: one JSON line per admission (vector) and per finished block (stats and
        # the new priority), to check the runtime inputs against calibration and the predictions online.
        path = os.environ.get("FLUX_POLICY_LOG")
        # block-buffered (line buffering made one write call per line on Lustre, about ten
        # per plan), flushed at least once a second (``_write``) and at exit
        self._log = open(path, "a", buffering=1 << 16) if path else None
        self._log_flushed = time.monotonic()
        if self._log is not None:
            import atexit

            atexit.register(lambda f=self._log: f.closed or f.flush())
        if getattr(policy, "blend_weights", None):     # --policy-blend: the calibrated weights per vector
            self._write({"kind": "blend", **policy.blend_weights})

    def _write(self, rec: dict) -> None:
        if self._log is not None:
            self._log.write(json.dumps({"t": time.time(), **rec}) + "\n")
            now = time.monotonic()
            if now - self._log_flushed >= 1.0:
                self._log.flush()
                self._log_flushed = now

    def admission_prior(self, emb):
        """The policy's admission estimate for a prompt vector, for the engine's input pool."""
        return self.policy.admission_prior(emb)

    def submit(self, requests: Iterable[RequestState]) -> None:
        requests = list(requests)
        self.sync_prefix_mirror()
        if self.session_ttl > 0:
            for req in requests:
                if getattr(req, "session", None) and req.rid not in self._ttl_rounds:
                    self._ttl_arrive(req)
        queued = self.admission is not None
        for req in requests:
            if (req.rid in self._active or (queued and req.rid in self.waiting) or req.rid in getattr(self, "_new", ())
                    or req.rid in self._batch):
                continue
            with _ovh.Clock(_ovh.SUBMIT, "s_vec"):            # FLUX_OVERHEAD_TIMING (metrics/overhead.py)
                emb = getattr(req, "admission_vector", None)   # the engine's worker thread computed it
                if emb is None and self.vectorizer is not None:
                    emb = self.vectorizer(req.input_ids)
            with _ovh.Clock(_ovh.SUBMIT, "s_admit"):
                # the prefill still to do, with the cache as it is now (--policy-prefill-cost)
                prefill = self.prefill_length(req)
                cached = self.prefix_mirror.cached_tokens(req.input_ids, self.cache_limit(req)) \
                    if self.prefix_mirror is not None else 0
                self.policy.admit(req.rid, len(req.input_ids), emb, prefill=(prefill - cached, cached),
                                  prior=getattr(req, "admission_prior", None))
            if self._log is not None:
                with _ovh.Clock(_ovh.SUBMIT, "s_log"):
                    self._write({"kind": "admit", "rid": req.rid, "prompt_tokens": len(req.input_ids),
                                 "prefill": prefill, "cached_est": cached,
                                 "priority": self.policy.base.get(req.rid),
                                 "emb": None if emb is None else base64.b64encode(
                                     emb.astype(np.float16).tobytes()).decode()})
        if not queued:
            super().submit(requests)
            return
        for req in requests:                    # admitted at the next plan, in the policy's order
            if req.rid not in self._active:     # (_admit_predictive)
                self.waiting.setdefault(req.rid, req)

    # -- --kv-admission predictive -----------------------------------------------------------

    def _remaining_blocks_pmf(self, rid: str, done: int) -> np.ndarray | None:
        """P(remaining blocks = 1, 2, ...), the open block counted, from the policy's kNN model: the model's own
        answer when its state has the request's ``done`` blocks (srpt collects block statistics), else the prompt
        neighbours' block counts conditioned on more than ``done`` (FCFS keeps no block statistics)."""
        st = self.policy.states.get(rid)
        model = self.policy.model
        if rid in getattr(self.policy, "masked", ()) and getattr(self.policy, "model_mask", None) is not None:
            model = self.policy.model_mask
        if st is None or model is None or not hasattr(model, "remaining_blocks_pmf"):
            return None
        if st.blocks_done == done:
            return np.asarray(model.remaining_blocks_pmf(st), dtype=float)
        from flux_policy.survival import RequestState as PolicyState

        total = np.asarray(model.remaining_blocks_pmf(PolicyState(prompt_tokens=st.prompt_tokens, emb=st.emb)),
                           dtype=float)               # P(total blocks = 1, 2, ...)
        tail = total[done:]
        return tail / tail.sum() if tail.sum() > 0 else None

    def _footprint(self, rid: str, tokens_now: int, req: RequestState, fresh: bool) -> tuple[int, np.ndarray]:
        """The pages the request holds at the most, by its end: (the fewest, pmf of the pages beyond them).
        ``tokens_now``: the tokens its KV holds or will hold after its prefill (prompt and committed blocks).
        ``fresh``: no block committed since its (re)prefill; the native scheduler then holds one block more than the
        open one (its prefill takes ``decode_input_tokens`` of space and its first decode schedule the same reserve
        again), until the first commit."""
        block, page = int(self.admission["block"]), int(self.admission["page"])
        done = max(0, (int(tokens_now) - len(req.input_ids)) // block)
        left = max(1, -(-(int(req.max_new_tokens) - done * block) // block))    # blocks the token cap allows
        pmf = self._remaining_blocks_pmf(rid, done)
        if pmf is None or not len(pmf):
            pmf = np.zeros(left)
            pmf[-1] = 1.0                                                       # no estimate: the cap
        if len(pmf) > left:                                                     # the cap ends it earlier
            pmf = np.concatenate([pmf[: left - 1], [pmf[left - 1:].sum()]])
        least = 2 if fresh else 1
        pages = [-(-(int(tokens_now) + block * max(r, least)) // page) for r in range(1, len(pmf) + 1)]
        out = np.zeros(pages[-1] - pages[0] + 1)
        for p, w in zip(pages, pmf):
            out[p - pages[0]] += w
        return pages[0], out / out.sum()

    def _admit_predictive(self) -> None:
        """Submit the best waiting requests (lowest priority value first, then the earlier arrival) while P(the
        footprints exceed pool - margin) <= eps, each with its current priority; the first request that does not
        fit stops the round, unless nothing is resident."""
        adm = self.admission
        # the pool without its reserved page 0 (the allocator's free pages before anything ran)
        budget = min(int(adm["pool"]), self._pool_pages) - int(adm["margin"])
        submitted = self._spec_tokens or {}
        base, dist = 0, np.ones(1)
        for rid in self._active:
            req, tokens = self._requests.get(rid), self._scheduler.get_request_token_size(rid)
            if req is None or tokens < 0:
                continue
            # fresh: nothing committed since its (re)prefill; the native token size starts at the submitted tokens
            # (the whole prompt, also where LLaDA prefills only its block-aligned floor)
            lo, pmf = self._footprint(rid, int(tokens), req, fresh=tokens <= submitted.get(rid, 0))
            base, dist = base + lo, np.convolve(dist, pmf)
        p_over = footprint_overflow(base, dist, budget)
        take = []
        room = int(adm["max_residents"]) - len(self._active)
        if self.waiting and room > 0:
            for rid in sorted(self.waiting, key=self._policy_key)[:room]:
                req = self.waiting[rid]
                lo, pmf = self._footprint(rid, len(req.input_ids) + len(self._kv_tokens.get(rid, ())), req, fresh=True)
                cand = np.convolve(dist, pmf)
                p = footprint_overflow(base + lo, cand, budget)
                if p > float(adm["eps"]) and (self._active or take):
                    break
                base, dist, p_over = base + lo, cand, p
                take.append(self.waiting.pop(rid))
            if not take:
                self.admission_counts["held_plans"] += 1
        if take:
            self._requests.update((req.rid, req) for req in take)
            PagedSchedulerAdapter._submit_native(self, take)
            priorities = {req.rid: self.policy.sent[req.rid] for req in take if req.rid in self.policy.sent}
            if priorities:
                self.update_priorities(priorities)
            self.admission_counts["admitted"] += len(take)
        self._admission_last = {"waiting": len(self.waiting), "residents": len(self._active), "budget": budget,
                                "pages_mean": round(base + float(dist @ np.arange(len(dist))), 2),
                                "p_over": round(float(p_over), 5)}

    def admission_record(self) -> dict:
        """The admission state at the last plan, and the counts since the start (the plan timing's ``admission``)."""
        return {**self._admission_last, **self.admission_counts, "preemptions": self.preemptions,
                **self.policy_record()}

    def _park(self, req: RequestState) -> None:
        """--preempt-recompute: with --kv-admission predictive a preempted request waits in the adapter's queue and is
        admitted again by the bound; otherwise it is held, and its priority goes with it when it is released
        (``_released``)."""
        if self.admission is not None:
            self.waiting[req.rid] = req
        else:
            super()._park(req)

    def export_request(self, rid: str) -> dict:
        """The base adapter's export and the request policy's state of the request: its estimate's inputs (the
        survival state: prompt vector or mask vector, finished blocks and their statistics), the time since its
        arrival, the forwards of its open block and its waiting prefill. The policy drops the request when the caller
        aborts it."""
        out = super().export_request(rid)
        pol = self.policy
        st = pol.states.get(rid)
        if st is None:
            out["policy"] = None
            return out
        out["policy"] = {
            "state": st,
            "age": float(pol.clock() - pol.arrival.get(rid, pol.clock())),
            "in_block": pol.in_block.get(rid),
            "masked": rid in getattr(pol, "masked", ()),
            "admit_emb": getattr(pol, "admit_emb", {}).get(rid),
            "prefill_rows": getattr(pol, "prefill_rows", {}).get(rid),
        }
        return out

    def adopt(self, req: RequestState, sched: dict) -> None:
        """The base adapter's adoption, with the request policy's state of the request as the other server had it:
        its estimate goes on from the blocks it finished there, its arrival keeps its age, and its priority is the one
        that state gives on this server (sent with the next plan, ``next_plan``)."""
        p = sched.get("policy")
        pol = self.policy
        if p is None:                           # it had not reached the policy there: admitted here as new
            pol.admit(req.rid, len(req.input_ids), getattr(req, "admission_vector", None),
                      prior=getattr(req, "admission_prior", None))
        else:
            pol.states[req.rid] = p["state"]
            pol.arrival[req.rid] = pol.clock() - float(p.get("age") or 0.0)
            if p.get("in_block"):
                pol.in_block[req.rid] = int(p["in_block"])
            if p.get("masked"):
                pol.masked.add(req.rid)
            if p.get("admit_emb") is not None:
                pol.admit_emb[req.rid] = p["admit_emb"]
            if p.get("prefill_rows") is not None:
                pol.prefill_rows[req.rid] = float(p["prefill_rows"])
            pol.memo.pop(req.rid, None)
            pol.base[req.rid] = pol._priority(req.rid, pol.states[req.rid])
        if self.admission is not None:
            self._requests[req.rid] = req
        super().adopt(req, sched)

    def view(self, rid: str) -> tuple[float | None, float | None]:
        """The request's priority as the native scheduler holds it (lower runs first) and its estimate before any
        aging or pinning, both None when the policy does not know it."""
        pol = self.policy
        sent, base = pol.sent.get(rid), pol.base.get(rid)
        return (None if sent is None and base is None else float(sent if sent is not None else base),
                None if base is None else float(base))

    def _policy_key(self, rid: str) -> tuple[float, float]:
        """The policy's order of a request not yet in the native scheduler: its priority value (the one last sent,
        else its estimate; lowest first), then the earlier arrival."""
        return (self._policy_value(rid), self.policy.arrival.get(rid, 0.0))

    def _admission_order(self, reqs: list) -> list:
        """--kv-admission memory: held new requests in the policy's order (``_policy_key``)."""
        return sorted(reqs, key=lambda req: self._policy_key(req.rid))

    def _released(self, reqs) -> None:
        priorities = {req.rid: self.policy.sent.get(req.rid, self.policy.base.get(req.rid)) for req in reqs}
        priorities = {rid: p for rid, p in priorities.items() if p is not None}
        if priorities:
            self.update_priorities(priorities)

    def on_first_plan(self, rid: str, cached: int) -> None:
        if self.session_ttl > 0:
            self._ttl_started(rid)
        self.policy.started(rid)
        if self._log is not None:
            self._write({"kind": "start", "rid": rid, "cached": cached, "priority": self.policy.base.get(rid)})

    def next_plan(self):
        if self.session_ttl > 0 and self._ttl_pins:
            self._ttl_expire()
            # the one running request's next block finds no free page: a pin goes before the request is retracted
            while self._ttl_pins and self._ttl_running() == 1 and self._free_pages()[0] < 1:
                self._ttl_give_way()
        if self._deferred and not self.overlap_policy:     # deferred updates without the engine's overlap
            self.drain_deferred()
        with _ovh.Clock(_ovh.ADAPTER, "p_updates"):
            updates = self.policy.updates()
            if updates and self._pinned:            # a kept row's value goes out when its block ends (_keep_rows)
                updates = {rid: p for rid, p in updates.items() if rid not in self._pinned}
            if updates:
                self.update_priorities(updates)
        if self.admission is not None:
            self._admit_predictive()
        if self._log is not None and getattr(self.policy, "boost", None) is not None:
            gamma = self.policy.gamma                 # boost by work: one line per new gamma
            if gamma != getattr(self, "_logged_gamma", None):
                self._logged_gamma = gamma
                self._write({"kind": "boost", "gamma": gamma, "work_s": self.policy.work_s,
                             "live": len(self.policy.base), "sent": len(updates)})
        plan = super().next_plan()
        # nothing could be scheduled although requests wait and at most one runs: a pin goes and the plan is made again
        # (a plan that schedules nothing still carries one forward op, without rows)
        while (self.session_ttl > 0 and self._ttl_pins and not plan.cache
               and not any(len(op.request_ids) for op in plan.forward)
               and self._ttl_running() <= 1 and self._ttl_blocked()):
            self._ttl_give_way()
            plan = super().next_plan()
        if getattr(self.policy, "row_contention", None) is not None:
            # --policy-row-contention: the decode rows of this plan (with decode with prefill its prefill rows run in a
            # forward of their own, and the contention is the decode rows' alone)
            rows = max((len(op.request_ids) - int(op.num_extends()) for op in plan.forward), default=0)
            with _ovh.Clock(_ovh.ADAPTER, "p_observe"):
                repriced = self.policy.observe_plan(rows)
            if repriced:                                # priced again: the new values go out with the next plan
                self._write({"kind": "contention", "w": round(self.policy.contention_w, 4),
                             "priced": round(self.policy.priced_w, 4), "reprices": self.policy.reprices})
        return plan

    def advance_forward(self, *, token_results=None, finished_ids=(), reserve_tokens=None, block_stats=None,
                        block_progress=None, mask_vectors=None, block_open=None) -> None:
        finished_ids = list(finished_ids)
        mask_vectors = dict(mask_vectors or {})
        if self.defer_policy:
            self._deferred.append((mask_vectors, block_stats, block_progress, finished_ids))
        else:
            self._apply_policy_events(mask_vectors, block_stats, block_progress, finished_ids)
        with _ovh.Clock(_ovh.ADAPTER, "a_native"):
            super().advance_forward(token_results=token_results, finished_ids=finished_ids,
                                    reserve_tokens=reserve_tokens)
        if self.block_boundary_rows:            # at once, not deferred: the next plan's rows depend on it
            self._keep_rows(block_open or {}, finished_ids)
        if self.session_ttl > 0:                # after the native Finish: the round's pages are in the prefix tree
            self._ttl_after_plan(token_results or {}, finished_ids)

    # -- --policy-session-ttl (Continuum's time-to-live) ------------------------------------------------------

    def _ttl_arrive(self, req: RequestState) -> None:
        """A round arrives: the time since its session's last round finished is that round's tool time."""
        fields = req.session or {}
        job = fields.get("job_id")
        if not job:
            return
        now = time.monotonic()
        departed = self._ttl_departed.pop(job, None)
        if departed is not None and departed[1] is not None:
            self._ttl_tool_s.setdefault(departed[1], []).append(now - departed[0])
        self._ttl_rounds[req.rid] = {"job": job, "last": bool(fields.get("is_last_step")),
                                     "tool": fields.get("this_func_call"), "tokens": [int(t) for t in req.input_ids]}
        self._ttl_waiting.setdefault(job, set()).add(req.rid)

    def _ttl_started(self, rid: str) -> None:
        """A round is in its first plan: its prefix match holds its session's pages, so a pin can go."""
        rnd = self._ttl_rounds.get(rid)
        if rnd is None:
            return
        self._ttl_waiting.get(rnd["job"], set()).discard(rid)
        if rnd["job"] in self._ttl_pins:
            self._ttl_unpin(rnd["job"], "reused")

    def _ttl_after_plan(self, token_results: dict, finished_ids) -> None:
        """The plan's KV tokens join their rounds; a finished round that is not its session's last pins the session's
        KV for the time-to-live if its tool's mean time is at most the time-to-live (Continuum's set_up_pin)."""
        now = time.monotonic()
        for rid, tokens in token_results.items():
            rnd = self._ttl_rounds.get(rid)
            if rnd is not None:
                rnd["tokens"].extend(int(t) for t in tokens)
        for rid in finished_ids:
            rnd = self._ttl_rounds.pop(rid, None)
            if rnd is None:
                continue
            job, tool = rnd["job"], rnd["tool"]
            self._ttl_departed[job] = (now, tool)
            if rnd["last"] or tool is None:
                continue
            seen = self._ttl_tool_s.get(tool)
            if seen and sum(seen) / len(seen) > self.session_ttl:
                self.ttl_counts["long_tool"] += 1
                continue
            held = int(self._scheduler.pin_prefix(job, rnd["tokens"]))
            if held > 0:
                self._ttl_pins[job] = now + self.session_ttl
                self.ttl_counts["pins"] += 1
                self.ttl_counts["pinned_tokens"] += held

    def _ttl_expire(self) -> None:
        """Pins past their deadline go, unless a round of their session waits for its first plan."""
        now = time.monotonic()
        for job, deadline in list(self._ttl_pins.items()):
            if now >= deadline and not self._ttl_waiting.get(job):
                self._ttl_unpin(job, "expired")

    def _ttl_running(self) -> int:
        """Requests holding device KV in prefill or decode: what Continuum's scheduler counts as running."""
        return int(self._scheduler.decoding_size()) + int(self._scheduler.prefilling_size())

    def _ttl_blocked(self) -> bool:
        """A request waits for the device pool: held by --kv-admission memory, waiting in the native scheduler, on
        the host tier, or the one running request."""
        sched = self._scheduler
        return bool(self._new) or int(sched.waiting_size()) > 0 or int(sched.retracted_size()) > 0 or \
            self._ttl_running() == 1

    def _ttl_give_way(self) -> None:
        """Continuum's last resort (vllm-continuum, ``Scheduler.pop_running_request_based_on_last_step``): when an
        allocation fails and at most one request runs, the pin with the latest deadline goes. With more requests
        running, Continuum preempts one of them instead and keeps its pins; here the native scheduler retracts."""
        self._ttl_unpin(max(self._ttl_pins, key=self._ttl_pins.get), "yielded")

    def _ttl_unpin(self, job: str, count: str) -> None:
        """The session's pin goes (Scheduler.unpin_prefix), counted in ``ttl_counts[count]``."""
        del self._ttl_pins[job]
        self._scheduler.unpin_prefix(job)
        self.ttl_counts[count] += 1

    def memory_record(self) -> dict:
        """The plan timing's ``memory_adm``, with --policy-session-ttl's counts and live pins, and the policy's table
        misses (``RequestPolicy.record``)."""
        rec = super().memory_record()
        if self.session_ttl > 0:
            rec = {**rec, "ttl": {**self.ttl_counts, "live": len(self._ttl_pins)}}
        return {**rec, **self.policy_record()}

    def policy_record(self) -> dict:
        """The request policy's own counts for the plan timing: the requests its prior or Oracle table missed."""
        record = getattr(self.policy, "record", None)
        return record() if record is not None else {}

    def _policy_value(self, rid: str) -> float:
        """The value the policy last gave the request (what the native scheduler holds without a kept row)."""
        return float(self.policy.sent.get(rid, self.policy.base.get(rid, 0.0)))

    def _keep_rows(self, block_open: dict[str, int], finished_ids) -> None:
        """--block-boundary-rows after a plan: ``block_open`` gives each of its unfinished rows the forwards spent in
        the block it was left in (0: at a block boundary). A row left inside a block is sent its policy value less
        ROW_PIN, so the native scheduler, which fills a plan's decode rows by priority, gives it a row before any
        other request and keeps the policy's order among such rows. A row at a block boundary gets its policy value
        back and competes again."""
        pinned, out = self._pinned, {}
        for rid in finished_ids:
            pinned.discard(rid)
        for rid, forwards in block_open.items():
            if int(forwards) > 0:
                if rid not in pinned:
                    pinned.add(rid)
                    out[rid] = self._policy_value(rid) - ROW_PIN
            elif rid in pinned:
                pinned.discard(rid)
                out[rid] = self._policy_value(rid)
        if out:
            self.update_priorities(out)

    def drain_deferred(self) -> None:
        """The deferred policy updates of the plans since the last drain, in their order. One that raises does not
        drop the ones after it (their finished requests must still leave the policy); the first error is raised once
        all are applied."""
        events, self._deferred = self._deferred, []
        error = None
        for ev in events:
            try:
                self._apply_policy_events(*ev)
            except Exception as exc:  # noqa: BLE001 - raised below, after the remaining updates
                error = error or exc
        if error is not None:
            raise error

    def _apply_policy_events(self, mask_vectors, block_stats, block_progress, finished_ids) -> None:
        # the finishes go through even when an update before them raises: a finished request must leave the
        # policy, or it keeps its share of the plans
        try:
            for rid, emb in mask_vectors.items():
                # before the blocks of the same plan: their prediction already uses the better prior
                with _ovh.Clock(_ovh.ADAPTER, "a_mask"):          # FLUX_OVERHEAD_TIMING (metrics/overhead.py)
                    self.policy.mask_vector(rid, emb)
                if self._log is not None:
                    with _ovh.Clock(_ovh.ADAPTER, "a_log"):
                        self._write({"kind": "mask_vector", "rid": rid, "priority": self.policy.base.get(rid),
                                     "emb": base64.b64encode(np.asarray(emb, np.float16).tobytes()).decode()})
            for rid, stats in (block_stats or {}).items():
                # one (steps, features) tuple per plan, or a list of them from a fixed-length plan
                for steps, feats in (stats if isinstance(stats, list) else [stats]):
                    with _ovh.Clock(_ovh.ADAPTER, "a_block"):
                        self.policy.block_done(rid, steps, feats)
                    with _ovh.Clock(_ovh.ADAPTER, "a_log"):
                        self._write({"kind": "block", "rid": rid, "steps": steps, "feats": feats,
                                     "priority": self.policy.base.get(rid)})
            with _ovh.Clock(_ovh.ADAPTER, "a_progress"):
                for rid, forwards in (block_progress or {}).items():
                    self.policy.block_progress(rid, forwards)
        finally:
            with _ovh.Clock(_ovh.ADAPTER, "a_finish"):
                for rid in finished_ids:
                    self.policy.finish(rid, completed=True)
                    if self.admission is not None:
                        self._requests.pop(rid, None)

    def abort(self, request_id: str) -> None:
        if self._pinned:
            self._pinned.discard(request_id)
        if self.session_ttl > 0:
            rnd = self._ttl_rounds.pop(request_id, None)
            if rnd is not None:
                self._ttl_waiting.get(rnd["job"], set()).discard(request_id)
        if self.admission is not None:
            self._requests.pop(request_id, None)
            if self.waiting.pop(request_id, None) is not None:  # --kv-admission: never back in the native scheduler
                self._kv_tokens.pop(request_id, None)
                self._resume.discard(request_id)
                self.policy.finish(request_id)
                return
        self.policy.finish(request_id)
        super().abort(request_id)

