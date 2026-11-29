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

"""One forward op of the native scheduler's plan, the same for every paged runner.

The engine hands a runner each op of a plan (``execute_paged_forward_plan``): the op's requests with their pages, its
prefill rows first (``op.num_extends()``), then its decode rows. Every family does the same around its own forwards:
the KV cache and its host tier ready, a KV slot for every request (the op's own requests keep theirs when retracted
requests hold the rest), the slots' page tables, the prefill, the decode rows, every slot given back when the op
fails, the slots of finished requests given back. A family supplies the parts in between:

    _plan_cache(op) -> cache                                  the KV cache, the op's pages checked against it
    _plan_tables(op, request_ids, slots, states_by_id, cache) page tables (and a runner's own KV bookkeeping)
    _plan_prefill(op, num_prefill, slots, states_by_id, cache)
    _plan_decode(op, num_prefill, slots, states_by_id, cache) -> [ForwardStepResult] (none without decode rows)
    _plan_done(cache)                                         after the op (default: nothing)
"""

from __future__ import annotations

import time

from fluxserve.backend.metrics import overhead as _ovh


class PagedPlanRunner:
    """``execute_paged_forward_plan`` over a family's hooks (the module docstring)."""

    async def execute_paged_forward_plan(self, op, states_by_id, tokenizer):
        """One forward op; one ``ForwardStepResult`` per prefill row and per decode row. ``tokenizer`` is not used:
        the engine detokenizes each request's output from its token ids."""
        from fluxserve.backend.engine.executor import ForwardStepResult

        if _ovh.ENABLED:                                # FLUX_OVERHEAD_TIMING (metrics/overhead.py)
            ovh_cpu0, ovh_t0 = time.thread_time(), time.perf_counter()
        cache = self._plan_cache(op)
        request_ids = list(op.request_ids)
        keep = set(request_ids)                         # (plan_decode.take_slot)
        slots = [self._paged_slot(rid, keep) for rid in request_ids]
        try:
            self._plan_tables(op, request_ids, slots, states_by_id, cache)
            num_prefill = int(op.num_extends())
            results: list[ForwardStepResult] = []
            if num_prefill:
                self._plan_prefill(op, num_prefill, slots, states_by_id, cache)
                for rid in request_ids[:num_prefill]:
                    if rid in states_by_id:
                        states_by_id[rid].plan_prefill_done = True
                        results.append(ForwardStepResult(rid=rid, token_ids=[]))
            results.extend(self._plan_decode(op, num_prefill, slots, states_by_id, cache))
        except Exception:
            for rid in request_ids:
                self._release_paged_slot(rid)
            raise
        for result in results:
            if result.finished:
                self._release_paged_slot(result.rid)
        self._plan_done(cache)
        if _ovh.ENABLED:
            _ovh.GPU.harvest()
            _ovh.WORKER.add("w_cpu", (time.thread_time() - ovh_cpu0) * 1000.0)
            _ovh.WORKER.add("w_plan", (time.perf_counter() - ovh_t0) * 1000.0)
        return results

    def _plan_pool_pages(self, op, pool: str = "the FA4 KV pool") -> int:
        """The device pages the scheduler hands out (--scheduler-num-device-pages), after checking the op's against
        them."""
        configured = int(getattr(self.server_args, "scheduler_num_device_pages", 0) or 0)
        if configured <= 0:
            raise RuntimeError("paged execution requires scheduler_num_device_pages")
        top = max((max(int(p) for p in pages) for pages in op.occupied_pages if pages), default=0)
        if top >= configured:
            raise RuntimeError(f"scheduler page id exceeds {pool}: page_id={top}, num_device_pages={configured}")
        return configured

    def _plan_done(self, cache) -> None:
        pass


__all__ = ["PagedPlanRunner"]
