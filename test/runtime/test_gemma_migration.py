"""Cross-GPU preemption of Diffusion-Gemma requests, end to end on the CPU: two engines (AsyncLLM, the real native
scheduler and the Gemma runner with the stand-in model of test_diffusion_gemma_serving.py), every request placed on
the first, some taken out of it between two plans (``AsyncLLM.migrate_out``) and continued on the second
(``AsyncLLM.migrate_in``) from their token state alone, pickled in between as the HTTP routes send it.

A moved request keeps its prompt, its committed tokens (prefilled again on the second engine), its open canvas, its
generator and its seed, so it must decode exactly as the static reference does, wherever in its generation it moved:
before its first plan, inside a canvas, at a canvas boundary, more than once, or back onto the same engine. Both
engines are left holding nothing."""

import asyncio
import pickle
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import test_diffusion_gemma_serving as gs
import test_gemma_paged_preemption as tgp
from fluxserve.backend.engine.async_llm import AsyncLLM
from fluxserve.backend.engine.executor import BlockDiffusionExecutor
from fluxserve.backend.engine.io_struct import GenerateReqInput
from fluxserve.backend.utils.server_args import ServerArgs


def _engine(pool, residents, forwards, policy):
    from flux_policy.policy import RequestPolicy
    from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter, PolicySchedulerAdapter

    runner = gs._runner(residents)
    runner.server_args.decode_plan_forwards = forwards
    runner.server_args.gemma_paged_kv = True
    runner.server_args.scheduler_num_device_pages = pool
    runner.server_args.collect_block_stats = policy
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
    kw = dict(max_batch_size=residents, max_scheduled_tokens=4096, page_size=gs.C, num_device_pages=pool,
              max_model_len=runner.max_length, full_prompt_prefill=True, max_resident_requests=residents,
              decode_with_prefill=True, preempt_recompute=True)
    if policy:
        ref, _ = gs._ref()
        model = tgp._Exact({gs._prompt(rid)[0]: n for rid, n in tgp._canvases(ref).items()})
        adapter = PolicySchedulerAdapter(**kw, retract_by_priority=True, policy=RequestPolicy("srpt", model),
                                         vectorizer=lambda ids: np.array([float(ids[0])], np.float32))
    else:
        adapter = PagedSchedulerAdapter(**kw)
    engine = AsyncLLM(ServerArgs(max_model_len=runner.max_length, max_num_seqs=residents,
                                 generation_block_size=gs.C, scheduler_policy="paged", gemma_paged_kv=True,
                                 preempt_recompute=True),
                      BlockDiffusionExecutor(runner=runner, tokenizer=tokenizer), tokenizer=tokenizer,
                      scheduler=adapter)
    plans = [0]
    execute = runner.execute_paged_forward_plan

    async def counted(op, states_by_id, tok):
        plans[0] += 1
        return await execute(op, states_by_id, tok)

    runner.execute_paged_forward_plan = counted
    return engine, adapter, runner, plans


def run(moves, pool=64, residents=4, forwards=2, policy=False, same=False):
    """``moves``: rid -> the plans of the first engine after which the request moves, one entry per move (a request
    moves back and forth when it has several). ``same``: the second engine is the first."""
    pytest.importorskip("flux_scheduler")
    ref, _ = gs._ref()
    spec = gs._spec()
    outcome = {}

    async def scenario():
        a = _engine(pool, residents, forwards, policy)
        b = a if same else _engine(pool, residents, forwards, policy)
        engines = [a, b]
        handed: dict[str, asyncio.Queue] = {rid: asyncio.Queue() for rid in spec}
        where = {rid: 0 for rid in spec}
        moved = {rid: 0 for rid in spec}
        done: set = set()

        async def request(rid):
            _, _, max_new, seed = spec[rid]
            tokens, reason = [], None
            stream = engines[0][0].generate_request(GenerateReqInput(
                rid=rid, input_ids=gs._prompt(rid), sampling_params={"max_tokens": max_new, "seed": seed}))
            while True:
                detok = None
                async for output in stream:
                    tokens.extend(output.token_ids)
                    reason = output.finish_reason or reason
                    if output.finish_reason == "migrated":
                        detok = output.meta["detok"]
                if reason != "migrated":
                    done.add(rid)
                    return rid, (tokens, reason)
                payload, dst = await handed[rid].get()
                stream = engines[dst][0].migrate_in(pickle.loads(pickle.dumps(payload)), detok)

        async def mover():
            pending = sorted((after, rid) for rid, afters in moves.items() for after in afters)
            while pending:
                await asyncio.sleep(0)
                after, rid = pending[0]
                src = where[rid]
                if engines[src][3][0] + engines[1 - src][3][0] * (not same) < after:
                    continue
                if rid not in engines[src][0]._states and rid not in done:
                    continue                            # not registered yet (or on its way to the other engine)
                pending.pop(0)
                payload = await engines[src][0].migrate_out(rid)
                if payload is None:                     # finished first
                    continue
                dst = 0 if same else 1 - src
                where[rid], moved[rid] = dst, moved[rid] + 1
                handed[rid].put_nowait((payload, dst))

        mover_task = asyncio.ensure_future(mover())
        results = await asyncio.wait_for(asyncio.gather(*[request(rid) for rid in spec]), timeout=300)
        await asyncio.wait_for(mover_task, timeout=60)
        outcome.update(out=dict(results), ref=ref, engines=engines, moved=moved, pool=pool)
        for e in ({id(x[0]): x[0] for x in engines}).values():
            await e.shutdown()

    def target():
        try:
            asyncio.run(scenario())
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(400)
    assert not worker.is_alive(), "the engine loops did not finish"
    if "error" in outcome:
        raise outcome["error"]
    return outcome


def _check(o, moves_at_least=1):
    assert o["out"] == o["ref"]
    assert sum(o["moved"].values()) >= moves_at_least
    for engine, adapter, runner, _ in o["engines"]:
        assert engine._states == {} and adapter._active == set() and adapter._kv_tokens == {}
        assert adapter._resume == set() and adapter._held == []
        assert runner._paged_request_slots == {} and runner.__dict__.get("_gemma_canvases", {}) == {}
        free, active = adapter.kv_pages()
        assert active == 0 and 0 < free <= o["pool"]
        assert engine.metrics.failed_requests == 0


@pytest.mark.parametrize("forwards", [1, 2])
def test_requests_moved_inside_their_canvases_decode_as_the_reference(forwards):
    o = run({"b": [3], "c": [5], "f": [4]}, forwards=forwards)
    _check(o, 2)


def test_a_request_moved_before_its_first_plan_decodes_as_the_reference():
    o = run({"g": [0], "f": [0]}, residents=2)
    _check(o, 1)


def test_a_request_moved_several_times_decodes_as_the_reference():
    o = run({"f": [2, 6, 10], "b": [3, 8]})
    _check(o, 3)


def test_a_request_moved_onto_its_own_engine_decodes_as_the_reference():
    o = run({"b": [3], "f": [5]}, same=True)
    _check(o, 1)


def test_moves_keep_the_policys_state_and_decode_as_the_reference():
    o = run({"b": [3], "c": [4], "f": [6]}, policy=True)
    _check(o, 2)
    for engine, adapter, _, _ in o["engines"]:
        assert adapter.policy.states == {} and adapter.policy.base == {}


def test_a_small_pool_that_preempts_and_moves_still_decodes_as_the_reference():
    o = run({"b": [4], "f": [7]}, pool=10)
    _check(o, 1)
