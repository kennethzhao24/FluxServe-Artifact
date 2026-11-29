"""Failures stay with the requests they belong to, and a dead engine says so.

- A row the runner ends with an error (``ForwardStepResult.error``) fails that request alone; the op's other rows go on.
- An exception anywhere in a plan (the scheduler's next plan, its advance, the executor) fails that plan's requests
  (every resident one when the plan's rows were not known yet), and the engine goes on serving.
- A request id already in flight is refused; the running request keeps its id and its outputs.
- A request the scheduler refuses at submission fails on its own.
- When the plan loop itself dies, queued and later requests fail at once and /health answers 503.
- A request that fails before its first plan leaves the waiting count, one that fails after it the running count.
Both with the plan loop on the HTTP loop and on the engine thread."""

import asyncio
from types import SimpleNamespace

import pytest

import test_engine_loops as tel
import test_engine_thread as tet
from fluxserve.backend.engine.executor import ForwardStepResult


@pytest.fixture(params=["loop", "thread"])
def mode(request):
    return request.param


def _executor(mode, steps=None, error=None):
    return tet._Offload(steps=steps, error=error) if mode == "thread" else tel._PlanExecutor(steps=steps, error=error)


def test_a_row_the_runner_ends_fails_alone(mode):
    executor = _executor(mode, steps={
        # a runner's failed row: finished with the reason "error" and its message
        "a": [ForwardStepResult(rid="a", token_ids=[], error="the block cannot finish", finished=True,
                                finish_reason="error")],
        "b": [ForwardStepResult(rid="b", token_ids=[5], reserve_tokens=4),
              ForwardStepResult(rid="b", token_ids=[6], finished=True, finish_reason="stop")],
    })
    scheduler = tel._PlanScheduler()
    engine = tel._engine(executor, scheduler)

    out_a, out_b = asyncio.run(tel._run(engine, ("a", [1]), ("b", [1])))

    assert [(o.error, o.finish_reason) for o in out_a] == [("the block cannot finish", "error")]
    assert [(o.token_ids, o.text) for o in out_b] == [([5], "a"), ([6], "b")]
    assert out_b[-1].finish_reason == "stop"
    assert scheduler.aborted == ["a"]
    # the failed row sends the scheduler nothing; the other row's tokens and reserve go on as usual
    assert all("a" not in adv["token_results"] and "a" not in adv["reserve_tokens"] and "a" not in adv["finished_ids"]
               for adv in scheduler.advances)
    assert {"b": [5]} in [adv["token_results"] for adv in scheduler.advances]
    assert all("a" not in adv["finished_ids"] for adv in scheduler.advances)      # aborted, never finished
    metrics = engine.get_metrics_snapshot()
    assert (metrics["failed_requests"], metrics["successful_requests"], metrics["running_requests"]) == (1, 1, 0)


class _AdvanceFails(tel._PlanScheduler):
    def __init__(self, fail_times=1):
        super().__init__()
        self.fail_times = fail_times

    def advance_forward(self, **kw):
        if self.fail_times:
            self.fail_times -= 1
            raise RuntimeError("FSM transition invalid")
        super().advance_forward(**kw)


def test_a_plan_that_fails_fails_its_requests_and_the_engine_serves_on(mode):
    executor = _executor(mode, steps={
        "a": [ForwardStepResult(rid="a", token_ids=[5], reserve_tokens=4)],
        "b": [ForwardStepResult(rid="b", token_ids=[6], finished=True, finish_reason="stop")],
    })
    scheduler = _AdvanceFails()
    engine = tel._engine(executor, scheduler)

    async def scenario():
        try:
            first = await tel._collect(engine, "a", [1])
            second = await tel._collect(engine, "b", [1])
            return first, second
        finally:
            await engine.shutdown()

    first, second = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert first[-1].finish_reason == "error" and "FSM transition invalid" in first[-1].error
    assert [(o.token_ids, o.finish_reason) for o in second] == [([6], "stop")]
    assert engine.dead is None
    assert "a" in scheduler.aborted


def test_a_row_that_finished_before_its_plan_failed_leaves_the_scheduler_and_the_runner(mode):
    executor = _executor(mode, steps={"a": [ForwardStepResult(rid="a", token_ids=[5], finished=True,
                                                               finish_reason="stop")]})
    scheduler = _AdvanceFails()
    engine = tel._engine(executor, scheduler)

    (out,) = asyncio.run(tel._run(engine, ("a", [1])))

    assert out[-1].finish_reason == "stop"            # the client already has the request's end
    assert "a" in scheduler.aborted                     # its finish never reached the scheduler
    assert ["a"] in executor.released


class _PlanFails(tel._PlanScheduler):
    def __init__(self):
        super().__init__()
        self.failed = False

    def next_plan(self):
        if not self.failed:
            self.failed = True
            raise RuntimeError("scheduler assertion")
        return super().next_plan()


def test_a_plan_that_fails_before_its_rows_fails_every_resident(mode):
    executor = _executor(mode, steps={"c": [ForwardStepResult(rid="c", token_ids=[7], finished=True,
                                                               finish_reason="stop")]})
    scheduler = _PlanFails()
    engine = tel._engine(executor, scheduler)

    async def scenario():
        try:
            first = await tel._collect(engine, "a", [1])
            later = await tel._collect(engine, "c", [1])
            return first, later
        finally:
            await engine.shutdown()

    first, later = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert first[-1].finish_reason == "error" and "scheduler assertion" in first[-1].error
    assert later[-1].finish_reason == "stop"


class _Holds:
    """Request "a" streams one chunk, then holds its row (empty results) until ``release`` is set."""

    def __init__(self, offload):
        self.offload_execution = offload
        self.release = False
        self.calls = 0

    async def execute_forward_plan(self, op, states_by_id):
        await asyncio.sleep(0)                          # the plan loop yields to the requests' coroutines
        if "a" not in states_by_id:
            return []
        self.calls += 1
        if self.calls == 1:
            return [ForwardStepResult(rid="a", token_ids=[5], reserve_tokens=4)]
        if not self.release:
            return []
        return [ForwardStepResult(rid="a", token_ids=[6], finished=True, finish_reason="stop")]

    async def release_requests(self, request_ids):
        pass


def test_a_request_id_in_flight_is_refused(mode):
    executor = _Holds(offload=mode == "thread")
    engine = tel._engine(executor, tel._PlanScheduler())

    async def scenario():
        try:
            first = asyncio.ensure_future(tel._collect(engine, "a", [1]))
            while executor.calls == 0:
                await asyncio.sleep(0.001)
            second = await tel._collect(engine, "a", [2])
            executor.release = True
            return await first, second
        finally:
            await engine.shutdown()

    first, second = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert [o.token_ids for o in first] == [[5], [6]] and first[-1].finish_reason == "stop"
    assert len(second) == 1 and "already in flight" in second[0].error


class _RefusesB(tel._PlanScheduler):
    def submit(self, states):
        if any(state.rid == "b" for state in states):
            raise ValueError("input exceeds max_model_len")
        super().submit(states)


def test_a_request_the_scheduler_refuses_fails_alone(mode):
    executor = _executor(mode, steps={"a": [ForwardStepResult(rid="a", token_ids=[5], finished=True,
                                                               finish_reason="stop")]})
    engine = tel._engine(executor, _RefusesB())

    out_a, out_b = asyncio.run(tel._run(engine, ("a", [1]), ("b", [1])))

    assert out_a[-1].finish_reason == "stop"
    assert out_b[-1].finish_reason == "error" and "refused" in out_b[-1].error
    metrics = engine.get_metrics_snapshot()
    assert metrics["waiting_requests"] == 0 and metrics["failed_requests"] == 1


def test_a_dead_engine_fails_every_request_at_once():
    executor = tet._Offload()
    scheduler = tel._PlanScheduler()
    engine = tel._engine(executor, scheduler)

    async def scenario():
        try:
            await engine.start()
            # the plan loop dies outside any plan (here: while it takes the arrivals)
            def boom():
                raise RuntimeError("engine thread crashed")
            engine._take_arrivals = boom
            first = await tel._collect(engine, "a", [1])
            for _ in range(500):
                if engine.dead is not None:
                    break
                await asyncio.sleep(0.01)
            later = await tel._collect(engine, "b", [1])
            return first, later
        finally:
            await engine.shutdown()

    first, later = asyncio.run(asyncio.wait_for(scenario(), timeout=10))
    assert "engine thread crashed" in engine.dead
    assert first[-1].finish_reason == "error"
    assert later == [later[0]] and later[0].error == engine.dead


def test_health_answers_503_for_a_dead_engine():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from fluxserve.backend.entrypoints.http_server import create_app

    engine = SimpleNamespace(dead=None, server_args=SimpleNamespace(model_name="m"), startup_executor=None)
    client = TestClient(create_app(engine))
    assert client.get("/health").status_code == 200
    engine.dead = "engine failure: boom"
    response = client.get("/health")
    assert response.status_code == 503 and response.json()["error"] == "engine failure: boom"


def test_a_request_failed_while_waiting_leaves_the_waiting_count():
    from fluxserve.backend.engine.request import RequestState
    from fluxserve.backend.metrics.engine import EngineMetrics

    metrics = EngineMetrics()
    waiting, running = RequestState(rid="w", input_ids=[1], max_new_tokens=1), \
        RequestState(rid="r", input_ids=[1], max_new_tokens=1)
    for _ in (waiting, running):
        metrics.record_submitted(1)
    metrics.record_scheduled(1)
    running.mark_scheduled()
    metrics.record_failed(waiting)
    metrics.record_failed(running)
    assert (metrics.waiting_requests, metrics.running_requests, metrics.failed_requests) == (0, 0, 2)


def test_every_way_out_updates_the_metrics_and_the_block_statistics_together(mode):
    """A finished request's block statistics are written, an aborted or failed one's forgotten, by the same step that
    counts it (AsyncLLM._retire)."""
    executor = _executor(mode, steps={
        "done": [ForwardStepResult(rid="done", token_ids=[5], finished=True, finish_reason="stop")],
        "bad": [ForwardStepResult(rid="bad", token_ids=[], error="broken block", finished=True, finish_reason="error")],
    })
    engine = tel._engine(executor, tel._PlanScheduler())
    seen = []
    engine.request_stats = SimpleNamespace(on_finish=lambda state, now: seen.append(("finish", state.rid)),
                                           forget=lambda rid: seen.append(("forget", rid)),
                                           on_blocks=lambda *a: None)

    asyncio.run(tel._run(engine, ("done", [1]), ("bad", [1])))

    assert sorted(seen) == [("finish", "done"), ("forget", "bad")]
    metrics = engine.get_metrics_snapshot()
    assert (metrics["successful_requests"], metrics["failed_requests"], metrics["running_requests"]) == (1, 1, 0)
