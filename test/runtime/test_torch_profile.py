"""FLUX_TORCH_PROFILE (metrics/torch_profile.py): the window of plans, the
warm-up left out by the engine's request count, one window per server, and the files it writes."""

import gzip
import json
import types

import torch

from fluxserve.backend.metrics import torch_profile
from fluxserve.backend.metrics.torch_profile import PlanProfiler, get_plan_profiler


class _Runner:
    def __init__(self):
        self.num_forwards = 0


def _plan(profiler, executor, states, rows):
    op = types.SimpleNamespace(request_ids=[f"r{i}" for i in range(rows)])
    profiler.before_plan(states, op, executor)
    x = torch.randn(64, 64)
    for _ in range(3):
        x = x @ x.T / 64.0                  # some operators for the window
    executor.runner.num_forwards += 2
    profiler.after_plan(states, op, executor)


def test_window_skips_warmup_and_writes_once(tmp_path):
    path = str(tmp_path / "prof")
    profiler = PlanProfiler(path, skip=2, plans=3, min_states=48)
    executor = types.SimpleNamespace(runner=_Runner())
    for _ in range(5):                      # a warm-up at 32 requests: never counted
        _plan(profiler, executor, 32, 32)
    assert profiler.qualified == 0 and not profiler.active
    _plan(profiler, executor, 100, 32)      # skipped (1 of 2)
    _plan(profiler, executor, 100, 32)      # skipped (2 of 2)
    assert not profiler.active and not profiler.finished
    _plan(profiler, executor, 100, 31)      # window 1 of 3
    assert profiler.active
    _plan(profiler, executor, 90, 30)
    _plan(profiler, executor, 40, 29)       # inside the window the request count no longer matters
    assert profiler.finished and not profiler.active
    summary = json.load(open(path + ".json"))
    assert summary["plans"] == 3
    assert summary["rows"] == [31, 30, 29]
    assert summary["states"] == [100, 90, 40]
    assert summary["forwards"] == 6         # the runner's counter over the window
    assert summary["ops"] == ["SimpleNamespace"]
    assert summary["wall_s"] > 0
    text = open(path + ".txt").read()
    assert text.startswith("window: 3 plans")
    assert "aten::mm" in text
    with gzip.open(path + ".trace.json.gz", "rt") as f:
        assert "traceEvents" in json.load(f)
    _plan(profiler, executor, 100, 32)      # one window per server
    assert profiler.done == 3 and not profiler.active


def test_off_unless_set(monkeypatch, tmp_path):
    monkeypatch.setattr(torch_profile, "_PROFILER", None)
    monkeypatch.setattr(torch_profile, "_INITIALIZED", False)
    monkeypatch.delenv("FLUX_TORCH_PROFILE", raising=False)
    assert get_plan_profiler() is None
    monkeypatch.setattr(torch_profile, "_INITIALIZED", False)
    monkeypatch.setenv("FLUX_TORCH_PROFILE", str(tmp_path / "p"))
    monkeypatch.setenv("FLUX_TORCH_PROFILE_SKIP", "5")
    monkeypatch.setenv("FLUX_TORCH_PROFILE_PLANS", "7")
    monkeypatch.setenv("FLUX_TORCH_PROFILE_MIN_STATES", "9")
    profiler = get_plan_profiler()
    assert (profiler.skip, profiler.plans, profiler.min_states) == (5, 7, 9)
    assert profiler.path.startswith(str(tmp_path / "p") + ".")
    assert get_plan_profiler() is profiler


def test_distributed_executor_forwards():
    inner = types.SimpleNamespace(runner=_Runner())
    inner.runner.num_forwards = 11
    outer = types.SimpleNamespace(base_executor=inner)
    assert torch_profile._forwards(outer) == 11
    assert torch_profile._forwards(types.SimpleNamespace()) is None
