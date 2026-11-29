"""The plan-timing file and the host tier's counts tell what happened.

- FLUX_PLAN_TIMING's records reach the file when the server goes idle, not only on the next record a second later.
- A record that cannot be written (a full disk) is counted in /metrics and the requests go on.
- A write-back op counts one retraction per merged operation that is one (a finished request's write-back is none).
- A request the scheduler drops is told so, with what makes room (with a host tier, its size)."""

import asyncio
import io
from types import SimpleNamespace

import test_engine_loops as tel
from fluxserve.backend.engine import async_llm
from fluxserve.backend.engine.executor import ForwardStepResult


class _Scheduler(tel._PlanScheduler):
    """test_engine_loops' plan scheduler with ops that describe their prefill rows, as the native ones do."""

    def next_plan(self):
        plan = super().next_plan()
        for op in plan.forward:
            op.num_extends, op.input_lengths, op.extend_prefix_lens = (lambda: 0), [], []
        return plan


class _Recording(io.StringIO):
    def __init__(self):
        super().__init__()
        self.flushes = 0

    def flush(self):
        self.flushes += 1
        super().flush()


def test_an_idle_server_flushes_its_plan_timing(monkeypatch):
    timing = _Recording()
    monkeypatch.setattr(async_llm, "_PLAN_TIMING", timing)
    monkeypatch.setattr(async_llm, "_PLAN_TIMING_FLUSHED", [float("inf")])     # no flush by the once-a-second rule
    executor = tel._PlanExecutor(steps={"a": [ForwardStepResult(rid="a", token_ids=[5], finished=True,
                                                                 finish_reason="stop")]})
    engine = tel._engine(executor, _Scheduler())

    async def scenario():
        try:
            out = await tel._collect(engine, "a", [1])
            for _ in range(100):                      # the loop goes idle after the request
                await asyncio.sleep(0.01)
                if timing.flushes:
                    break
            return out
        finally:
            await engine.shutdown()

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert '"rows": 1' in timing.getvalue() and timing.flushes >= 1


class _Full(io.StringIO):
    def write(self, text):
        raise OSError(122, "Disk quota exceeded")


def test_a_record_that_cannot_be_written_is_counted_and_the_requests_go_on(monkeypatch):
    monkeypatch.setattr(async_llm, "_PLAN_TIMING", _Full())
    executor = tel._PlanExecutor(steps={"a": [ForwardStepResult(rid="a", token_ids=[5], reserve_tokens=4),
                                              ForwardStepResult(rid="a", token_ids=[6], finished=True,
                                                                finish_reason="stop")]})
    engine = tel._engine(executor, _Scheduler())

    (out,) = asyncio.run(tel._run(engine, ("a", [1])))

    assert [o.token_ids for o in out] == [[5], [6]] and out[-1].finish_reason == "stop"
    assert engine.get_metrics_snapshot()["timing_errors"] == 2


def test_retractions_are_counted_per_merged_operation():
    assert async_llm._retractions(SimpleNamespace(is_retract=[True, False, True])) == 2
    assert async_llm._retractions(SimpleNamespace(is_retract=[False])) == 0      # a finished request's write-back
    assert async_llm._retractions(SimpleNamespace(is_retract=True)) == 1


def test_a_dropped_request_is_told_why():
    with_tier = tel._engine(tel._PlanExecutor(), tel._PlanScheduler())
    with_tier.server_args.kv_host_pages = 4096
    assert "--kv-host-pages 4096" in with_tier._drop_reason() and "could not keep" in with_tier._drop_reason()
    without = tel._engine(tel._PlanExecutor(), tel._PlanScheduler())
    assert "no host tier" in without._drop_reason()
