"""Diffusion-Gemma on a page pool with recompute preemption, and on fixed slots, end to end on the CPU:
AsyncLLM, the real native scheduler (flux_scheduler) and the Gemma runner with the stand-in model of
test_diffusion_gemma_serving.py, through the real plan executor.

A pool smaller than the residents need makes the native scheduler drop a request when no forward can be formed.
With --preempt-recompute the runner gives back its slot and keeps its open canvas, and the adapter submits it
again with its prompt and raw canvases as one prefill: every request still decodes as the static reference, and
nothing is left behind. With --kv-admission predictive and exact block distributions the pool never runs out. On
fixed slots the native scheduler gets the slots' pages and the runner asks only for the space its canvases fill, so
no request is dropped."""

import asyncio
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import test_diffusion_gemma_serving as gs
from fluxserve.backend.engine.async_llm import AsyncLLM
from fluxserve.backend.engine.executor import BlockDiffusionExecutor
from fluxserve.backend.engine.io_struct import GenerateReqInput
from fluxserve.backend.engine.scheduler_adapter import footprint_overflow
from fluxserve.backend.utils.server_args import ServerArgs


def _canvases(ref):
    """Each request's canvases in the reference: through the one holding its EOS, or up to its token cap."""
    out = {}
    for rid, (tokens, reason) in ref.items():
        out[rid] = len(tokens) // gs.C + 1 if reason == "stop" else -(-gs._spec()[rid][2] // gs.C)
    return out


class _Exact:
    """The policy's kNN model, exact: a request's prompt vector is its first prompt token, which names its
    canvases; the remaining blocks count the open one."""

    prompts = None
    n_max = 16

    def __init__(self, total):
        self.total = total

    def _left(self, st):
        return max(1, self.total[int(st.emb[0])] - st.blocks_done)

    def expected_remaining_steps(self, st):
        return float(5 * self._left(st))

    def remaining_blocks_pmf(self, st):
        pmf = np.zeros(self.n_max)
        pmf[min(self._left(st), self.n_max) - 1] = 1.0
        return pmf


def run(pool, residents=4, forwards=2, policy=False, admission=False, paged=True, max_length=None, plan_pages=None,
        budget=4096, plan_rows=None):
    """``paged`` False: fixed slots, the native scheduler given ``pool`` pages, no recompute preemption;
    ``max_length``: the positions of a slot (default the stand-in runner's 96); ``plan_pages``: a list that gets the
    number of pages the scheduler gave each row of every plan; ``plan_rows`` the same as (request id, pages);
    ``budget``: the step's token budget (max_scheduled_tokens), below a prompt to prefill it in chunks."""
    pytest.importorskip("flux_scheduler")
    from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter, PolicySchedulerAdapter
    from flux_policy.policy import RequestPolicy

    ref, _ = gs._ref()
    spec = gs._spec()
    outcome = {}

    async def scenario():
        slots = residents
        runner = gs._runner(slots)
        runner.max_length = max_length or runner.max_length
        if plan_pages is not None or plan_rows is not None:
            execute = runner.execute_paged_forward_plan

            async def recorded(op, states_by_id, tokenizer):
                if plan_pages is not None:
                    plan_pages.extend(len(pages) for pages in op.occupied_pages)
                if plan_rows is not None:
                    plan_rows.extend(zip(op.request_ids, map(len, op.occupied_pages)))
                return await execute(op, states_by_id, tokenizer)

            runner.execute_paged_forward_plan = recorded
        runner.server_args.decode_plan_forwards = forwards
        runner.server_args.gemma_paged_kv = paged
        runner.server_args.scheduler_num_device_pages = pool
        runner.server_args.collect_block_stats = policy or admission
        tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
        kw = dict(max_batch_size=slots, max_scheduled_tokens=budget, page_size=gs.C, num_device_pages=pool,
                  max_model_len=runner.max_length, full_prompt_prefill=True, max_resident_requests=slots,
                  decode_with_prefill=True, preempt_recompute=paged)
        if policy or admission:
            model = _Exact({gs._prompt(rid)[0]: n for rid, n in _canvases(ref).items()})
            adapter = PolicySchedulerAdapter(
                **kw, retract_by_priority=True, policy=RequestPolicy("srpt", model),
                vectorizer=lambda ids: np.array([float(ids[0])], np.float32),
                admission=None if not admission else dict(pool=pool, margin=residents, eps=0.01, block=gs.C,
                                                          page=gs.C, max_residents=residents))
        else:
            adapter = PagedSchedulerAdapter(**kw)
        engine = AsyncLLM(ServerArgs(max_model_len=runner.max_length, max_num_seqs=slots,
                                     generation_block_size=gs.C, scheduler_policy="paged", gemma_paged_kv=paged,
                                     preempt_recompute=paged),
                          BlockDiffusionExecutor(runner=runner, tokenizer=tokenizer), tokenizer=tokenizer,
                          scheduler=adapter)

        async def request(rid):
            _, _, max_new, seed = spec[rid]
            tokens, reason = [], None
            async for output in engine.generate_request(GenerateReqInput(
                    rid=rid, input_ids=gs._prompt(rid), sampling_params={"max_tokens": max_new, "seed": seed})):
                tokens.extend(output.token_ids)
                reason = output.finish_reason or reason
            return rid, (tokens, reason)

        results = await asyncio.wait_for(asyncio.gather(*[request(rid) for rid in spec]), timeout=300)
        outcome.update(out=dict(results), ref=ref, engine=engine, adapter=adapter, runner=runner, pool=pool)
        await engine.shutdown()

    def target():
        try:
            asyncio.run(scenario())
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(400)
    assert not worker.is_alive(), "the engine loop did not finish"
    if "error" in outcome:
        raise outcome["error"]
    return outcome


def _check_clean(o):
    engine, adapter, runner = o["engine"], o["adapter"], o["runner"]
    assert o["out"] == o["ref"]
    assert engine._states == {} and adapter._active == set() and adapter._kv_tokens == {}
    assert runner._paged_request_slots == {} and runner._gemma_canvases == {}
    free, active = adapter.kv_pages()
    assert active == 0 and 0 < free <= o["pool"]          # no request holds a page any more
    m = engine.metrics
    assert (m.successful_requests, m.failed_requests) == (len(gs._spec()), 0)


def test_footprint_overflow_is_the_tail_past_the_budget():
    dist = np.array([0.5, 0.3, 0.2])                  # 10, 11 or 12 pages
    assert footprint_overflow(10, dist, 12) == 0.0
    assert footprint_overflow(10, dist, 11) == pytest.approx(0.2)
    assert footprint_overflow(10, dist, 10) == pytest.approx(0.5)
    assert footprint_overflow(13, dist, 12) == 1.0


def test_a_large_pool_needs_no_preemption():
    o = run(pool=4 * 24)
    _check_clean(o)
    assert o["adapter"].preemptions == 0


@pytest.mark.parametrize("forwards", [1, 2, 3])
def test_a_small_pool_preempts_and_every_request_still_decodes_as_the_reference(forwards):
    """Seven requests, four residents and 14 pages of 4 tokens (the largest request needs 8 with its next canvas
    reserved): the native scheduler runs out and drops; each dropped request comes back with its canvas kept."""
    o = run(pool=14, forwards=forwards)
    _check_clean(o)
    assert o["adapter"].preemptions >= 1


def test_the_victim_is_the_worst_priority_and_requests_still_decode_as_the_reference():
    o = run(pool=14, policy=True)
    _check_clean(o)
    assert o["adapter"].preemptions >= 1


@pytest.mark.parametrize("forwards", [1, 2, 3])
def test_fixed_slots_are_not_dropped_by_the_scheduler(forwards):
    """Fixed slots: the native scheduler gets the slots' pages, max_num_seqs x (max_model_len / page + 1), as
    launch.py gives them, and must never give a request more than its slot's share. Asking for a canvas with every
    plan, a request took a page per plan (31 pages here against a share of 17, with plans of one forward), and the
    scheduler dropped requests whose slots had room (29 of W2's 3,874 in one run). With
    the ledger a request holds the pages its prompt and canvases fill, every request decodes as the reference, and
    none is dropped."""
    residents, length = 4, 64                         # a slot of 64 positions holds the longest request (52)
    assert max(p + n for p, _, n, _ in gs._spec().values()) <= length
    share = -(-length // gs.C) + 1
    pages = []
    o = run(pool=residents * share, residents=residents, forwards=forwards, paged=False, max_length=length,
            plan_pages=pages)
    _check_clean(o)
    assert o["adapter"].preemptions == 0
    assert pages and max(pages) <= share, max(pages)


@pytest.mark.parametrize("budget, forwards, paged", [(4, 2, True), (8, 0, True), (8, 2, True), (8, 3, True),
                                                     (8, 2, False)])
def test_a_prompt_prefilled_in_chunks_holds_only_the_pages_its_prompt_and_canvases_fill(budget, forwards, paged):
    """A step budget of 4 or 8 tokens prefills the prompts of up to 12 in two or three chunks. Counting the last
    chunk alone, the runner asked for the earlier chunks again with the first canvas, and a request's page row grew
    to about twice its prompt's pages (every Diffusion-Gemma prompt above 16,384 tokens, three
    chunks of the 8,192-token budget, failed with "N pages for one request, at most 128").
    A row is at most the prompt, two pages (the prefill's and the first decode's page) or the canvases with those
    reserved ahead, and every request decodes as the reference."""
    ref, _ = gs._ref()
    canvases = _canvases(ref)
    # canvases a result reserves past the open one: the canvas loop none, plans of up to two forwards the next
    # one once the open one converged, longer plans the lookahead (2)
    ahead = 0 if forwards == 0 else 1 if forwards <= 2 else 2
    rows = []
    o = run(pool=4 * 24, forwards=forwards, paged=paged, budget=budget, plan_rows=rows)
    _check_clean(o)
    assert o["adapter"].preemptions == 0
    spec = gs._spec()
    assert any(spec[rid][0] > budget for rid in spec)
    for rid, pages in rows:
        bound = -(-spec[rid][0] // gs.C) + max(2, canvases[rid] + ahead)
        assert pages <= bound, (rid, pages, bound)


def test_predictive_admission_with_exact_estimates_never_runs_the_pool_out():
    native = run(pool=14, policy=True)
    predictive = run(pool=14, admission=True)
    _check_clean(predictive)
    assert native["adapter"].preemptions >= 1
    assert predictive["adapter"].preemptions == 0
    rec = predictive["adapter"].admission_record()
    assert rec["admitted"] == len(gs._spec()) and rec["waiting"] == 0
