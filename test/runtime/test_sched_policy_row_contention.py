"""The decode work priced by the rows' contention (--policy-row-contention):
a request's priority is its prefill plus w times its remaining decode forwards, w the time-weighted
share of recent plans whose rows were full (at least theta * max_rows), at least floor. Free rows: the prefill's
order (SPF); full rows: the remaining work, as without the setting."""

import math

import pytest

from flux_policy.policy import REPRICE_STEP, RequestPolicy, parse_row_contention

STEP_MS = 1.016
COST = (0.004972, 0.000371)
ROWS = 128
ORACLE = {"lo": [30] * 20, "lc": [5, 6], "short": [8, 9, 7], "a": [10] * 4, "b": [10] * 9}


def _policy(contention=(0.9, 5.0, 0.01, ROWS), **kw):
    clock = {"t": 100.0}
    policy = RequestPolicy("oracle", oracle=ORACLE, boost_step_ms=STEP_MS, prefill_cost=COST,
                           row_contention=contention, clock=lambda: clock["t"], **kw)
    return policy, clock


def _order(keys: dict) -> list:
    return sorted(keys, key=keys.get)


def _plans(policy, clock, rows: int, seconds: float, dt: float = 0.05) -> int:
    reprices = 0
    for _ in range(int(round(seconds / dt))):
        clock["t"] += dt
        reprices += policy.observe_plan(rows)
    return reprices


def _admit_mix(policy):
    policy.admit("lo", 60, prefill=(60, 0))          # a long output: a short prompt, 600 decode forwards
    policy.admit("lc", 16000, prefill=(16000, 0))    # a long context: 129 row-forwards of prefill, 11 decode forwards
    policy.admit("short", 200, prefill=(200, 0))


def test_parse_and_requirements():
    assert parse_row_contention(None, ROWS) is None
    assert parse_row_contention("0.9,5", ROWS) == (0.9, 5.0, 0.01, ROWS)
    assert parse_row_contention("0.8,10,0.05", 64) == (0.8, 10.0, 0.05, 64)
    for bad in ("0.9", "0,5", "1.5,5", "0.9,0", "0.9,5,2", "a,b", "0.9,5,0.1,3"):
        with pytest.raises(ValueError):
            parse_row_contention(bad, ROWS)
    with pytest.raises(ValueError):
        parse_row_contention("0.9,5", 0)
    with pytest.raises(ValueError):                  # needs the prefill term
        RequestPolicy("oracle", oracle=ORACLE, boost_step_ms=STEP_MS, row_contention=(0.9, 5.0, 0.01, ROWS))
    for name in ("fcfs", "spf", "mlfq"):
        with pytest.raises(ValueError):
            RequestPolicy(name, boost_step_ms=STEP_MS, prefill_cost=COST, row_contention=(0.9, 5.0, 0.01, ROWS))
    policy, _ = _policy()
    assert policy.priced_w == 0.01 and policy.contention_w == 0.0


def test_free_rows_order_by_the_prefill():
    policy, _ = _policy()
    _admit_mix(policy)
    prefill = {r: policy.prefill_rows[r] for r in ("lo", "lc", "short")}
    assert prefill["lc"] > 100 > prefill["short"] > prefill["lo"]
    for rid in ("lo", "lc", "short"):
        assert policy.base[rid] == pytest.approx(prefill[rid] + 0.01 * policy.decode_rows[rid])
    # the long output's decode work no longer puts it behind the long context
    assert _order(policy.updates()) == ["short", "lo", "lc"]


def test_full_rows_order_by_the_remaining_work_as_without_the_setting():
    policy, clock = _policy()
    plain, _ = _policy(contention=None)
    _admit_mix(policy)
    _admit_mix(plain)
    assert _plans(policy, clock, ROWS, seconds=60.0) > 0
    assert policy.priced_w > 1.0 - REPRICE_STEP
    order = _order(policy.updates())
    assert order == _order(plain.updates()) == ["short", "lc", "lo"]
    for rid in order:
        assert policy.base[rid] == pytest.approx(plain.base[rid], rel=2 * REPRICE_STEP)


def test_w_follows_the_share_of_full_plans_over_time():
    policy, clock = _policy()
    _plans(policy, clock, 120, seconds=5.0)          # 120 >= 0.9 * 128 rows: full, for one time constant
    assert policy.contention_w == pytest.approx(1.0 - math.exp(-1.0), abs=0.01)
    _plans(policy, clock, 64, seconds=5.0)           # half-full plans count as free
    assert policy.contention_w == pytest.approx((1.0 - math.exp(-1.0)) * math.exp(-1.0), abs=0.01)
    _plans(policy, clock, 0, seconds=60.0)
    assert policy.priced_w == pytest.approx(0.01, abs=REPRICE_STEP)    # never below the floor


def test_priorities_are_priced_again_only_when_w_moves():
    policy, clock = _policy()
    _admit_mix(policy)
    policy.updates()
    clock["t"] += 0.05
    assert not policy.observe_plan(ROWS)             # the first plan only starts the clock of w
    assert policy.updates() == {}
    assert _plans(policy, clock, ROWS, seconds=1.0) >= 1
    sent = policy.updates()
    assert set(sent) == {"lo", "lc", "short"}        # every repriced priority goes out
    assert sent["lo"] == pytest.approx(policy.prefill_rows["lo"] + policy.priced_w * policy.decode_rows["lo"])


def test_without_a_prefill_term_the_order_is_unchanged_for_any_w():
    # A cached prompt has no prefill to do: pricing scales every size by w, and the order stays.
    policy, clock = _policy()
    plain, _ = _policy(contention=None)
    for p in (policy, plain):
        p.admit("a", 100, prefill=(0, 100))
        p.admit("b", 100, prefill=(0, 100))
    for rows in (0, ROWS):
        _plans(policy, clock, rows, seconds=20.0)
        policy.updates()
        plain.updates()                              # unchanged after the first call: compare all values sent
        assert _order(policy.sent) == _order(plain.sent) == ["a", "b"]


def test_started_requests_keep_their_decode_order_through_the_floor():
    policy, _ = _policy()
    for rid in ("a", "b"):
        policy.admit(rid, 100, prefill=(100, 0))
        policy.started(rid)                          # the prefill is under way: decode work only
    assert policy.base["a"] == pytest.approx(0.01 * policy.decode_rows["a"])
    assert policy.base["a"] > 0
    assert _order(policy.updates()) == ["a", "b"]


def test_with_the_guard_w_is_the_unpriced_work_and_finish_forgets():
    policy, clock = _policy(boost=("work", 1.0))
    plain, _ = _policy(contention=None, boost=("work", 1.0))
    for p in (policy, plain):
        _admit_mix(p)
        sent = p.updates()
        assert all(math.isfinite(v) for v in sent.values())
    assert policy.work_s == pytest.approx(plain.work_s)        # the guard's W is the work in the system
    assert _order(policy.updates() or policy.sent)[0] == "short"
    policy.finish("lo", completed=True)
    assert "lo" not in policy.decode_rows and "lo" not in policy.base


def test_the_time_since_a_plan_counts_with_that_plans_fullness():
    policy, clock = _policy()
    policy.observe_plan(ROWS)                        # a full plan starts and runs for 10 s
    clock["t"] += 10.0
    policy.observe_plan(0)                           # then an idle poll: the 10 s were full
    assert policy.contention_w == pytest.approx(1.0 - math.exp(-2.0))
    quiet, clock = _policy()
    quiet.observe_plan(0)                            # an idle poll, then a full plan 10 s later: the 10 s were free
    clock["t"] += 10.0
    quiet.observe_plan(ROWS)
    assert quiet.contention_w == 0.0


def test_the_adapter_counts_a_plans_decode_rows_only():
    from types import SimpleNamespace

    from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter, PolicySchedulerAdapter

    seen = []
    policy, _ = _policy()
    policy.observe_plan = lambda rows: seen.append(rows) or False
    op = SimpleNamespace(request_ids=[f"p{i}" for i in range(16)] + [f"d{i}" for i in range(100)],
                         num_extends=lambda: 16)
    adapter = object.__new__(PolicySchedulerAdapter)
    adapter.policy, adapter._log, adapter._deferred, adapter._pinned = policy, None, [], set()
    adapter.defer_policy, adapter.overlap_policy, adapter.admission, adapter.session_ttl = False, False, None, 0.0
    original = PagedSchedulerAdapter.next_plan
    PagedSchedulerAdapter.next_plan = lambda self: SimpleNamespace(forward=[op])
    try:
        adapter.next_plan()
    finally:
        PagedSchedulerAdapter.next_plan = original
    assert seen == [100]                             # 16 prefill rows run in a forward of their own
