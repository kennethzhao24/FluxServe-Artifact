"""FLUX_OVERHEAD_TIMING: the per-plan parts of the host time are
recorded where they happen, cost nothing when the variable is unset, and leave the scheduling unchanged."""

import sys

import pytest

import test_kv_admission_memory as tkm
from fluxserve.backend.metrics import overhead as ovh
from fluxserve.backend.engine.scheduler_adapter import PolicySchedulerAdapter
from flux_policy.policy import RequestPolicy


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(ovh, "ENABLED", True)
    for parts in (ovh.WORKER, ovh.ADAPTER, ovh.SUBMIT):
        parts.take()
    yield
    for parts in (ovh.WORKER, ovh.ADAPTER, ovh.SUBMIT):
        parts.take()


def test_parts_sum_count_and_reset():
    p = ovh.Parts()
    p.add("x", 1.5)
    p.add("x", 2.0)
    p.add("y", 0.25, count=3)
    assert p.take() == {"x": 3.5, "y": 0.25, "n_x": 2, "n_y": 3}
    assert p.take() == {}


def test_clock_is_a_no_op_unless_enabled(monkeypatch):
    monkeypatch.setattr(ovh, "ENABLED", False)
    p = ovh.Parts()
    with ovh.Clock(p, "x"):
        pass
    assert p.take() == {}
    assert ovh.GpuEvents().start() is None
    monkeypatch.setattr(ovh, "ENABLED", True)
    with ovh.Clock(p, "x"):
        pass
    out = p.take()
    assert out["n_x"] == 1 and out["x"] >= 0.0


def test_forced_mask_layer_and_switch_interval(monkeypatch):
    monkeypatch.delenv("FLUX_FORCE_MASK_VECTOR_LAYER", raising=False)
    assert ovh.forced_mask_vector_layer() == 0
    monkeypatch.setenv("FLUX_FORCE_MASK_VECTOR_LAYER", "11")
    assert ovh.forced_mask_vector_layer() == 11
    monkeypatch.setenv("FLUX_FORCE_MASK_VECTOR_LAYER", "x")
    assert ovh.forced_mask_vector_layer() == 0
    before = sys.getswitchinterval()
    try:
        monkeypatch.delenv("FLUX_GIL_SWITCH_US", raising=False)
        ovh.apply_gil_switch()
        assert sys.getswitchinterval() == before
        monkeypatch.setenv("FLUX_GIL_SWITCH_US", "500")
        ovh.apply_gil_switch()
        assert sys.getswitchinterval() == pytest.approx(0.0005)
    finally:
        sys.setswitchinterval(before)


def _run(adapter):
    """The same arrivals, plan bookkeeping and finished blocks for every adapter; returns what the policy decided."""
    adapter.update_priorities = lambda p: None
    adapter.submit([tkm._req("x", 300), tkm._req("y", 100), tkm._req("z", 200)])
    adapter.policy.updates()
    released = [r.rid for r in adapter._release_new()]
    adapter.advance_forward(token_results={"y": [5, 6]}, finished_ids=["z"], reserve_tokens={"x": 64},
                            block_stats={"y": (12, {"conf_min": 0.9})}, block_progress={"x": 3})
    return released, dict(adapter.policy.base), adapter._scheduler.events


def test_the_adapter_records_its_parts_and_decides_the_same(enabled, monkeypatch):
    timed = _run(tkm._adapter(PolicySchedulerAdapter, policy=RequestPolicy("spf")))
    submit, adapter = ovh.SUBMIT.take(), ovh.ADAPTER.take()
    assert submit["n_s_vec"] == submit["n_s_admit"] == 3
    for name in ("a_block", "a_log", "a_progress", "a_finish", "a_native"):
        assert adapter[f"n_{name}"] >= 1, name
    monkeypatch.setattr(ovh, "ENABLED", False)
    plain = _run(tkm._adapter(PolicySchedulerAdapter, policy=RequestPolicy("spf")))
    assert ovh.SUBMIT.take() == {} and ovh.ADAPTER.take() == {}
    assert timed[0] == plain[0] and timed[1] == plain[1] and len(timed[2]) == len(plain[2])
