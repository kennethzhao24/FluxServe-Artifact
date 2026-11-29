"""The engine thread (stage A): with an executor that offloads its work,
the plan loop runs in a thread of its own and calls the executor inline. The execution-plan loop's contract
(test_engine_loops.py) must hold unchanged there; the scheduler and the executor must only ever be driven from that
thread; requests that arrive while a plan runs are submitted during the plan's wait on the device; aborts from the HTTP
loop run on the engine loop; FLUX_ENGINE_THREAD=0 keeps the plan loop on the HTTP loop."""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

import test_engine_loops as tel
from fluxserve.backend.engine.executor import ForwardStepResult


class _Recorder(tel._PlanScheduler):
    """The plan scheduler of test_engine_loops, recording the thread of every call."""

    def __init__(self, cache_ops=()):
        super().__init__(cache_ops)
        self.threads = []

    def _mark(self, what):
        self.threads.append((what, threading.current_thread().name))

    def submit(self, states):
        self._mark("submit")
        super().submit(states)

    def next_plan(self):
        self._mark("next_plan")
        return super().next_plan()

    def advance_forward(self, **kw):
        self._mark("advance")
        super().advance_forward(**kw)

    def abort(self, rid):
        self._mark("abort")
        super().abort(rid)


class _Offload(tel._PlanExecutor):
    """The scripted executor of test_engine_loops, as an executor that offloads (the real one does)."""

    offload_execution = True

    def __init__(self, steps=None, error=None, delay=0.0):
        super().__init__(steps=steps, error=error)
        self.delay = delay
        self.threads = []
        self.base_executor = SimpleNamespace(runner=SimpleNamespace(plan_wait_hook=None))

    async def execute_forward_plan(self, op, states_by_id):
        self.threads.append(threading.current_thread().name)
        runner = self.base_executor.runner
        hook, runner.plan_wait_hook = runner.plan_wait_hook, None
        if hook is not None:                    # the runner calls it after the plan's first launch
            hook()
        if self.delay:
            time.sleep(self.delay)              # the device's work; the HTTP loop is free meanwhile
        return await super().execute_forward_plan(op, states_by_id)

    async def release_requests(self, request_ids):
        self.threads.append(threading.current_thread().name)
        await super().release_requests(request_ids)


def _two_blocks(rid):
    return [ForwardStepResult(rid=rid, token_ids=[5, 6], text="ab", reserve_tokens=4, decode_block_completed=True),
            ForwardStepResult(rid=rid, token_ids=[7], text="c", finished=True, finish_reason="stop",
                              decode_block_completed=True)]


def test_the_plan_loop_contract_holds_on_the_engine_thread():
    executor, scheduler = _Offload(steps={"a": _two_blocks("a")}), _Recorder()
    engine = tel._engine(executor, scheduler)

    (out,) = asyncio.run(tel._run(engine, ("a", [1, 2, 3])))

    assert [(o.token_ids, o.text, o.finish_reason) for o in out] == [([5, 6], "ab", None), ([7], "c", "stop")]
    assert out[1].meta["completion_tokens"] == 3
    assert scheduler.advances == [
        {"token_results": {"a": [5, 6]}, "reserve_tokens": {"a": 4}, "finished_ids": []},
        {"token_results": {"a": [7]}, "reserve_tokens": {}, "finished_ids": ["a"]},
    ]
    assert executor.released == [["a"]]
    assert engine._states == {}
    metrics = engine.get_metrics_snapshot()
    assert metrics["successful_requests"] == 1 and metrics["generated_tokens"] == 3
    assert metrics["running_requests"] == 0
    assert engine._engine_thread is not None and not engine._engine_thread.is_alive()    # shut down, joined


def test_the_scheduler_and_the_executor_only_run_on_the_engine_thread():
    steps = {"a": [ForwardStepResult(rid="a", token_ids=[5], text="a", finished=True, finish_reason="stop")],
             "b": [ForwardStepResult(rid="b", token_ids=[6], text="b", reserve_tokens=4),
                   ForwardStepResult(rid="b", token_ids=[7], text="c", finished=True, finish_reason="length")]}
    executor, scheduler = _Offload(steps=steps), _Recorder()
    engine = tel._engine(executor, scheduler)

    out_a, out_b = asyncio.run(tel._run(engine, ("a", [1]), ("b", [1])))

    assert [(o.token_ids, o.finish_reason) for o in out_a] == [([5], "stop")]
    assert [(o.token_ids, o.finish_reason) for o in out_b] == [([6], None), ([7], "length")]
    names = {name for _, name in scheduler.threads} | set(executor.threads)
    assert names == {"engine-core"}
    assert threading.main_thread().name not in names


def test_an_executor_failure_fails_and_releases_on_the_engine_thread():
    executor, scheduler = _Offload(error=RuntimeError("kv exhausted")), _Recorder()
    engine = tel._engine(executor, scheduler)

    (out,) = asyncio.run(tel._run(engine, ("a", [1, 2])))

    assert len(out) == 1 and out[0].finish_reason == "error" and out[0].error == "kv exhausted"
    assert scheduler.aborted == ["a"] and executor.released == [["a"]]
    assert engine._states == {}
    assert engine.get_metrics_snapshot()["failed_requests"] == 1


def test_cache_operations_are_still_rejected_on_the_engine_thread():
    executor, scheduler = _Offload(), _Recorder(cache_ops=[object()])
    engine = tel._engine(executor, scheduler)

    (out,) = asyncio.run(tel._run(engine, ("a", [1])))

    assert out[0].finish_reason == "error" and "cache operations" in out[0].error
    assert executor.calls == [] and scheduler.aborted == ["a"] and executor.released == [["a"]]


def test_a_request_arriving_during_a_plan_is_submitted_in_the_plans_wait():
    """The first plan holds "a" and sleeps on its 'device'; "b" arrives meanwhile. The engine thread submits "b" from
    the plan's wait (the runner's hook), before the plan ends, so "b" is in the second plan."""
    log = []
    steps = {"a": [ForwardStepResult(rid="a", token_ids=[5], text="a", reserve_tokens=4),
                   ForwardStepResult(rid="a", token_ids=[6], text="b", finished=True, finish_reason="stop")],
             "b": [ForwardStepResult(rid="b", token_ids=[7], text="c", finished=True, finish_reason="stop")]}

    class Hooked(_Offload):
        async def execute_forward_plan(self, op, states_by_id):
            log.append(("plan", sorted(states_by_id)))
            runner = self.base_executor.runner
            await asyncio.sleep(0)
            time.sleep(0.15)                    # "b" is handed over while the device works
            hook, runner.plan_wait_hook = runner.plan_wait_hook, None
            if hook is not None:
                hook()
            log.append(("plan done", list(scheduler.pending)))
            return await tel._PlanExecutor.execute_forward_plan(self, op, states_by_id)

    executor, scheduler = Hooked(steps=steps), _Recorder()
    engine = tel._engine(executor, scheduler)

    async def main():
        try:
            first = asyncio.ensure_future(tel._collect(engine, "a", [1]))
            await asyncio.sleep(0.05)           # the first plan is running
            second = asyncio.ensure_future(tel._collect(engine, "b", [2]))
            return await asyncio.wait_for(asyncio.gather(first, second), timeout=5)
        finally:
            await engine.shutdown()

    out_a, out_b = asyncio.run(main())
    assert [o.finish_reason for o in out_a][-1] == "stop" and [o.finish_reason for o in out_b] == ["stop"]
    assert log[0] == ("plan", ["a"])
    assert log[1] == ("plan done", ["a", "b"])     # "b" was submitted during the first plan
    assert log[2] == ("plan", ["a", "b"])


def test_an_abort_from_the_http_loop_runs_on_the_engine_loop():
    steps = {"a": [ForwardStepResult(rid="a", token_ids=[5], text="a", reserve_tokens=4) for _ in range(200)]}
    executor, scheduler = _Offload(steps=steps, delay=0.01), _Recorder()
    engine = tel._engine(executor, scheduler)

    async def main():
        try:
            task = asyncio.ensure_future(tel._collect(engine, "a", [1]))
            await asyncio.sleep(0.1)
            await engine.abort("a", "client went away")
            return await asyncio.wait_for(task, timeout=5)
        finally:
            await engine.shutdown()

    out = asyncio.run(main())
    assert out[-1].finish_reason == "abort" or out[-1].error
    assert ("abort", "engine-core") in scheduler.threads
    assert executor.released and executor.released[-1] == ["a"]
    assert engine._states == {}


@pytest.mark.parametrize("value", ["0", "1"])
def test_flux_engine_thread_0_keeps_the_plan_loop_on_the_http_loop(monkeypatch, value):
    monkeypatch.setenv("FLUX_ENGINE_THREAD", value)
    executor, scheduler = _Offload(steps={"a": _two_blocks("a")}), _Recorder()
    engine = tel._engine(executor, scheduler)

    (out,) = asyncio.run(tel._run(engine, ("a", [1, 2, 3])))

    assert [o.finish_reason for o in out] == [None, "stop"]
    names = {name for _, name in scheduler.threads}
    if value == "0":
        assert engine._engine_thread is None and names == {threading.main_thread().name}
        assert all(name != "engine-core" for name in executor.threads)     # a worker thread per call, as before
    else:
        assert names == {"engine-core"} and set(executor.threads) == {"engine-core"}


def test_metrics_are_read_on_the_engine_thread():
    """/metrics: the snapshot reads the scheduler's prefix state and the runner's counters on the engine thread."""
    executor = _Offload()
    seen = []

    class Scheduler(_Recorder):
        @property
        def prefix_totals(self):
            seen.append(threading.current_thread().name)
            return {"hits": 1}

        prefix_mirror = {}

    engine = tel._engine(executor, Scheduler())

    async def scenario():
        try:
            await engine.start()
            return await engine.metrics_snapshot()
        finally:
            await engine.shutdown()

    snapshot = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert snapshot["prefix_cache_hits"] == 1
    assert seen and all(name == "engine-core" for name in seen)
