"""The estimator's overhead removed: the admission
vector without the float32 copy (the same vector) and in a worker thread (always), the policy's updates
deferred to the next plan's wait on the device (the same priorities once drained; the native scheduler hears of tokens,
reserves and finished requests at once), the runner's hook before its first wait, the block-buffered policy log, and
the launch flags."""

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import test_kv_admission_memory as tkm
import test_plan_decode as tpd
from fluxserve.backend.engine import scheduler_adapter as sa
from fluxserve.backend.engine.scheduler_adapter import PolicySchedulerAdapter, TokenVectorizer
from flux_policy.neighbors import NeighborModel, PromptNeighbors
from flux_policy.policy import RequestPolicy

ORACLE = {"x": [10, 10, 10], "y": [5, 6, 7, 8], "z": [20, 20]}


def test_the_admission_vector_is_the_same_mean():
    rng = np.random.default_rng(0)
    weight = torch.from_numpy((rng.standard_normal((5000, 64)) * 0.02).astype(np.float16))
    vec = TokenVectorizer(weight)
    for n in (1, 7, 300, 4000):
        ids = rng.integers(0, 5000, n).tolist()
        old = vec.table[np.asarray(list(ids), dtype=np.int64)].astype(np.float32).mean(axis=0)
        new = vec(ids)
        assert new.dtype == np.float32 and np.array_equal(new, old)
        assert np.array_equal(vec(tuple(ids)), old) and np.array_equal(vec(iter(ids)), old)


def test_the_admission_prior_from_the_input_pool_gives_the_same_priority():
    """The input pool computes the prompt neighbours' estimate; admit with it equals admit
    without it, bitwise."""
    rng = np.random.default_rng(1)
    prompts = PromptNeighbors(rng.standard_normal((40, 16)), rng.uniform(5, 200, 40), k=5, n_pc=0)
    q = rng.standard_normal(16).astype(np.float32)
    here, pooled = (RequestPolicy("srpt", model=NeighborModel(8, 5, 5.0, prompts=prompts)) for _ in range(2))
    here.admit("r", 100, q)
    prior = pooled.admission_prior(q)
    pooled.admit("r", 100, q, prior=prior)
    assert prior == here.states["r"].prompt_prior and pooled.base["r"] == here.base["r"]
    assert RequestPolicy("srpt", model=NeighborModel(8, 5, 5.0)).admission_prior(q) is None     # no prompt profile
    assert RequestPolicy("spf").admission_prior(q) is None


def _adapter(defer):
    a = tkm._adapter(PolicySchedulerAdapter, policy=RequestPolicy("oracle", oracle=ORACLE), defer_policy=defer)
    a.update_priorities = lambda p: None
    a._scheduler.next_execution_plan = lambda: SimpleNamespace(forward=[], cache=[])
    a.submit([tkm._req("x", 300), tkm._req("y", 100), tkm._req("z", 200)])
    a._release_new()
    return a


def _plan_events(a):
    a.advance_forward(token_results={"y": [5, 6]}, finished_ids=["z"], reserve_tokens={"x": 64},
                      block_stats={"x": (10, {}), "y": [(5, {}), (6, {})]}, block_progress={"y": 3})


def test_deferred_updates_wait_for_the_drain_and_then_match():
    now, later = _adapter(False), _adapter(True)
    before = dict(later.policy.base)
    _plan_events(now)
    _plan_events(later)
    assert later._scheduler.events and len(later._scheduler.events) == len(now._scheduler.events)   # native at once
    assert later.policy.base == before and "z" in later.policy.states        # the policy has not heard of the plan
    assert now.policy.base != before and "z" not in now.policy.states
    later.drain_deferred()
    assert later.policy.base == now.policy.base and later._deferred == []
    assert "z" not in later.policy.states


def test_a_failing_deferred_update_drops_neither_the_others_nor_the_finishes():
    a = _adapter(True)
    _plan_events(a)                                                        # x and y's blocks, z finished
    a.advance_forward(token_results={}, finished_ids=["y"], reserve_tokens={}, block_stats={}, block_progress={})
    real = a.policy.block_done

    def block_done(rid, steps, feats):
        if rid == "x":
            raise RuntimeError("a broken estimate")
        real(rid, steps, feats)

    a.policy.block_done = block_done
    with pytest.raises(RuntimeError, match="a broken estimate"):
        a.drain_deferred()
    assert a._deferred == []
    assert "z" not in a.policy.states and "y" not in a.policy.states      # both plans' finishes went through


def test_next_plan_drains_first_without_the_engines_overlap():
    a = _adapter(True)
    _plan_events(a)
    a.overlap_policy = True                     # the engine drains during its plans: next_plan leaves the queue
    a.next_plan()
    assert len(a._deferred) == 1
    a.overlap_policy = False                    # no overlap: next_plan applies the queue before it plans
    a.next_plan()
    assert a._deferred == [] and "z" not in a.policy.states


def test_the_runner_calls_the_wait_hook_after_each_launch_and_decodes_the_same(monkeypatch):
    ref, _, _ = tpd._reference()                # before the hook: the reference is served by its own runner
    calls = []
    init = tpd._Runner.__init__

    def with_hook(self, *args, **kw):
        init(self, *args, **kw)
        self.plan_wait_hook = lambda: calls.append(1)

    monkeypatch.setattr(tpd._Runner, "__init__", with_hook)
    out, _, forwards = tpd._serve(3, 2)
    assert len(calls) == forwards               # after every launch; the engine clears it after each plan
    for rid in ref:
        assert out[rid]["tokens"] == ref[rid]["tokens"] and out[rid]["blocks"] == ref[rid]["blocks"], rid


def test_the_policy_log_is_block_buffered_and_flushed_each_second(tmp_path, monkeypatch):
    path = tmp_path / "policy.jsonl"
    monkeypatch.setenv("FLUX_POLICY_LOG", str(path))
    clock = {"t": 1000.0}
    monkeypatch.setattr(sa.time, "monotonic", lambda: clock["t"])
    a = tkm._adapter(PolicySchedulerAdapter, policy=RequestPolicy("spf"))
    for i in range(3):
        a._write({"kind": "x", "i": i})
    assert path.read_text() == ""               # buffered
    clock["t"] += 1.5
    a._write({"kind": "x", "i": 3})             # a second has passed: everything so far is on disk
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert [d["i"] for d in lines] == [0, 1, 2, 3]
    a._log.close()


def test_the_launch_flags():
    from fluxserve.cli.app import build_parser

    build_parser().parse_args(["launch", "--model", "m", "--request-policy", "srpt"])
    # The vector thread is the default and the switch interval had no measurable effect; the deferred
    # updates are the server's default. The three flags are gone.
    for gone in (["--policy-vector-thread"], ["--host-switch-interval-us", "500"], ["--policy-defer-updates"]):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["launch", "--model", "m", *gone])


# --------------------------------------------------------------------------
# The engine loop: the admission vector in a worker thread, the drain during the plan's wait
# --------------------------------------------------------------------------

import asyncio  # noqa: E402
import threading  # noqa: E402

import test_engine_loops as tel  # noqa: E402
from fluxserve.backend.engine.executor import ForwardStepResult  # noqa: E402


class _VectorScheduler(tel._PlanScheduler):
    def __init__(self):
        super().__init__()
        self.threads, self.vectors = [], []

    def vectorizer(self, input_ids):
        self.threads.append(threading.current_thread().name)
        return np.full(4, float(len(input_ids)), np.float32)

    def admission_prior(self, vector):
        self.threads.append(threading.current_thread().name)
        return float(vector.sum())

    def submit(self, states):
        self.vectors.extend(getattr(s, "admission_vector", None) for s in states)
        self.priors = [getattr(s, "admission_prior", None) for s in states]
        super().submit(states)


def _one_step(rid):
    return {rid: [ForwardStepResult(rid=rid, token_ids=[5], text="a", finished=True, finish_reason="stop",
                                    decode_block_completed=True)]}


@pytest.mark.parametrize("with_vectorizer", [True, False])
def test_the_admission_vector_is_computed_off_the_loop(with_vectorizer):
    scheduler = _VectorScheduler()
    if not with_vectorizer:
        scheduler.vectorizer = None             # a policy without the prompt's estimate (FCFS, SPF): no pool
    engine = tel._engine(tel._PlanExecutor(steps=_one_step("a")), scheduler)
    asyncio.run(tel._run(engine, ("a", [1, 2, 3], 4)))
    if with_vectorizer:
        assert len(scheduler.threads) == 2 and all(t.startswith("request-input") for t in scheduler.threads)  # input pool
        assert len(scheduler.vectors) == 1 and np.array_equal(scheduler.vectors[0], np.full(4, 3.0, np.float32))
        assert scheduler.priors == [12.0]       # the vector's estimate, from the same pool thread
    else:
        assert scheduler.threads == [] and scheduler.vectors == [None]


class _DeferScheduler(tel._PlanScheduler):
    defer_policy = True

    def __init__(self, log):
        super().__init__()
        self.log, self.overlap_policy = log, False

    def drain_deferred(self):
        self.log.append(("drain", threading.current_thread() is threading.main_thread()))


class _OffloadExecutor(tel._PlanExecutor):
    """A worker-thread executor whose runner waits on the 'device' after calling the engine's hook."""

    offload_execution = True

    def __init__(self, log, steps):
        super().__init__(steps=steps)
        self.log = log
        self.base_executor = SimpleNamespace(runner=SimpleNamespace(plan_wait_hook=None))

    async def execute_forward_plan(self, op, states_by_id):
        runner = self.base_executor.runner
        hook, runner.plan_wait_hook = runner.plan_wait_hook, None
        if hook is not None:
            hook()
        self.log.append(("wait", threading.current_thread() is threading.main_thread()))
        time.sleep(0.2)                         # the device's forward: the main thread is free meanwhile
        self.log.append(("plan done", False))
        return await super().execute_forward_plan(op, states_by_id)


@pytest.mark.parametrize("engine_thread", ["1", "0"])
def test_the_deferred_updates_drain_while_the_device_works(monkeypatch, engine_thread):
    """With the engine thread the engine itself drains, inline, from the runner's hook after the plan's
    first launch; without it (FLUX_ENGINE_THREAD=0) the HTTP loop drains while the worker thread waits."""
    monkeypatch.setenv("FLUX_ENGINE_THREAD", engine_thread)
    log = []
    scheduler = _DeferScheduler(log)
    engine = tel._engine(_OffloadExecutor(log, _one_step("a")), scheduler)
    asyncio.run(tel._run(engine, ("a", [1, 2, 3], 4)))
    assert scheduler.overlap_policy is True
    if engine_thread == "1":
        assert log[:3] == [("drain", False), ("wait", False), ("plan done", False)]
    else:
        assert log[:3] == [("wait", False), ("drain", True), ("plan done", False)]
