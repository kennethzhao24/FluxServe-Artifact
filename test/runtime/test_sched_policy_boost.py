"""The Boost starvation guard of the request policy:
requests in order of arrival time minus a boost that grows as the estimated remaining work shrinks
(Yu and Scully, arXiv 2404.08826), with a fixed gamma or with gamma from the estimated work in the system,
and first block first in the guard's order."""

import math

import numpy as np
import pytest

from flux_policy.policy import FIRST_BLOCK, RequestPolicy, boost, parse_boost

STEP_MS = 1.4


def _policy(steps: dict, spec, **kw):
    """Oracle policy (the priority is the true remaining forwards) with the guard ``spec``."""
    clock = {"t": 100.0}
    policy = RequestPolicy("oracle", oracle={rid: list(s) for rid, s in steps.items()}, boost=spec,
                           boost_step_ms=STEP_MS, clock=lambda: clock["t"], **kw)
    return policy, clock


def _order(keys: dict) -> list:
    return sorted(keys, key=keys.get)


def test_spec():
    assert parse_boost(None) is None and parse_boost("") is None
    assert parse_boost("2") == ("work", 2.0) and parse_boost("0.5") == ("work", 0.5)
    assert parse_boost("gamma=0.01") == ("gamma", 0.01)
    for bad in ("0", "-1", "gamma=0"):
        with pytest.raises(ValueError):
            parse_boost(bad)


def test_the_boost_function():
    # the reference's formula; about log(1 / (gamma s)) / gamma for a small product, nothing for a large one
    assert boost(1.0, 1.0) == pytest.approx(math.log(1.0 / (1.0 - math.exp(-1.0))))
    assert boost(0.01, 0.01) == pytest.approx(math.log(1.0 / 1e-4) / 0.01, rel=1e-3)
    assert boost(1e4, 1.0) == pytest.approx(0.0, abs=1e-12)
    assert boost(0.1, 0.05) > boost(1.0, 0.05) > boost(10.0, 0.05) > 0.0


def test_the_key_is_the_arrival_time_minus_the_boost():
    policy, clock = _policy({"a": [1000], "b": [10]}, ("gamma", 0.05))
    policy.admit("a", 10)
    clock["t"] += 7.0
    policy.admit("b", 10)
    sent = policy.updates()
    assert sent["a"] == pytest.approx(0.0 - boost(1000 * STEP_MS / 1e3, 0.05))
    assert sent["b"] == pytest.approx(7.0 - boost(10 * STEP_MS / 1e3, 0.05))


def test_a_large_gamma_is_arrival_order_and_a_small_one_the_order_of_the_work():
    steps = {"long": [900, 600], "mid": [200], "short": [12]}
    for gamma, want in ((1e4, ["long", "mid", "short"]), (1e-6, ["short", "mid", "long"])):
        policy, clock = _policy(steps, ("gamma", gamma))
        for rid in ("long", "mid", "short"):
            policy.admit(rid, 10)
            clock["t"] += 5.0
        assert _order(policy.updates()) == want, gamma


def test_a_short_request_passes_a_long_one_only_inside_a_window():
    # the reference's Fig. 1.1: close arrivals are reordered, distant ones are not
    gamma, long, short = 0.05, 1500, 20
    window = boost(short * STEP_MS / 1e3, gamma) - boost(long * STEP_MS / 1e3, gamma)
    assert 20.0 < window < 200.0
    for gap, first in ((0.5 * window, "short"), (1.5 * window, "long")):
        policy, clock = _policy({"long": [long], "short": [short]}, ("gamma", gamma))
        policy.admit("long", 10)
        clock["t"] += gap
        policy.admit("short", 10)
        assert _order(policy.updates())[0] == first


def test_with_a_fixed_gamma_only_a_changed_estimate_is_sent():
    policy, clock = _policy({"a": [100, 50], "b": [300]}, ("gamma", 0.02))
    policy.admit("a", 10)
    policy.admit("b", 10)
    first = policy.updates()
    assert set(first) == {"a", "b"}
    for _ in range(50):                                   # time passes, plans are made: nothing to say
        clock["t"] += 1.0
        assert policy.updates() == {}
    policy.block_done("a", 100, {})                       # 50 forwards left: a larger boost, an earlier key
    sent = policy.updates()
    assert set(sent) == {"a"} and sent["a"] < first["a"]
    policy.block_progress("b", 120)                       # 120 forwards into its block
    sent = policy.updates()
    assert set(sent) == {"b"} and sent["b"] == pytest.approx(0.0 - boost(180 * STEP_MS / 1e3, 0.02))


def test_the_order_is_that_of_multiplicative_aging_when_gamma_times_the_work_is_small():
    # p (1 - a)^(sojourn / period) ascending  <=>  arrival + log(p) / gamma ascending, gamma = -ln(1 - a) / period
    a, period = 0.1, 30.0
    gamma = -math.log(1.0 - a) / period
    steps = {f"r{i}": [int(s)] for i, s in enumerate((30, 2000, 400, 90, 1200, 15, 700, 260))}
    arrivals = (0.0, 3.0, 40.0, 41.0, 95.0, 180.0, 200.0, 420.0)
    boosted, clock = _policy(steps, ("gamma", gamma))
    aged = RequestPolicy("oracle", oracle=steps, aging=(a, period), clock=lambda: clock["t"], aging_refresh=0.0)
    for rid, t in zip(steps, arrivals):
        clock["t"] = 100.0 + t
        boosted.admit(rid, 10)
        aged.admit(rid, 10)
    keys = boosted.updates()
    for later in (0.0, 60.0, 600.0):                      # the aged order does not change with time either
        clock["t"] = 100.0 + arrivals[-1] + later
        assert _order(aged.updates() or aged.sent) == _order(keys)


def test_gamma_follows_the_work_in_the_system():
    steps = {f"r{i}": [1000] for i in range(40)}
    policy, clock = _policy(steps, ("work", 2.0), boost_floor=1.0, aging_refresh=1.0)
    policy.admit("r0", 10)
    policy.updates()
    assert policy.work_s == pytest.approx(1000 * STEP_MS / 1e3)
    assert policy.gamma == pytest.approx(2.0 / (1.4 + 1.0))
    for i in range(1, 40):
        policy.admit(f"r{i}", 10)
    clock["t"] += 0.5                                     # inside the refresh period: gamma is held
    sent = policy.updates()
    assert policy.gamma == pytest.approx(2.0 / 2.4) and set(sent) == {f"r{i}" for i in range(1, 40)}
    clock["t"] += 0.6                                     # 1.1 s after the last reading
    sent = policy.updates()
    assert policy.work_s == pytest.approx(40 * 1.4) and policy.gamma == pytest.approx(2.0 / 57.0)
    assert set(sent) == set(steps)                        # a new gamma moves every key
    clock["t"] += 0.2
    assert policy.updates() == {}
    for i in range(30):                                   # the queue drains: gamma grows again
        policy.finish(f"r{i}", completed=True)
    clock["t"] += 1.0
    sent = policy.updates()
    assert policy.gamma == pytest.approx(2.0 / (10 * 1.4 + 1.0)) and set(sent) == {f"r{i}" for i in range(30, 40)}


def test_a_long_queue_lets_requests_pass_over_a_longer_time():
    # the same two requests, 30 s apart: reordered when a long queue stands, not when the system is empty
    def first(others):
        steps = {"long": [1500], "short": [20], **{f"x{i}": [500] for i in range(others)}}
        policy, clock = _policy(steps, ("work", 2.0), aging_refresh=0.0)
        for i in range(others):
            policy.admit(f"x{i}", 10)
        policy.admit("long", 10)
        clock["t"] += 30.0
        policy.admit("short", 10)
        keys = policy.updates()
        return _order({rid: keys[rid] for rid in ("long", "short")})[0]

    assert first(0) == "long" and first(400) == "short"


def test_what_the_guard_does_not_combine_with():
    oracle = {"r": [10]}
    with pytest.raises(ValueError):
        RequestPolicy("oracle", oracle=oracle, boost=("gamma", 0.01), aging=(0.1, 30.0))
    assert RequestPolicy("oracle", oracle=oracle, boost=("gamma", 0.01), first_block_first=True).first_block_first
    for policy in ("fcfs", "mlfq"):
        with pytest.raises(ValueError):
            RequestPolicy(policy, boost=("gamma", 0.01))
    with pytest.raises(ValueError):
        RequestPolicy("oracle", oracle=oracle, boost=("gamma", 0.01), boost_step_ms=0.0)


def test_first_blocks_run_first_in_the_guards_order():
    # A started request and three new ones. The plain guard runs the started one first (little work left);
    # first block first puts the new ones before it, in the guard's order and not in arrival order (that is
    # first block first without the guard). The started request's key and the work in the system do not move.
    steps = {"old": [40, 30], "n1": [900, 600], "n2": [200], "n3": [15]}
    keys, work = {}, {}
    for fbf in (False, True):
        policy, clock = _policy(steps, ("work", 1.0), first_block_first=fbf, aging_refresh=0.0)
        policy.admit("old", 10)
        clock["t"] += 3.0
        policy.block_done("old", 40, {})
        for rid in ("n1", "n2", "n3"):
            clock["t"] += 2.0
            policy.admit(rid, 10)
        keys[fbf], work[fbf] = policy.updates(), policy.work_s
    plain, first = keys[False], keys[True]
    assert _order(plain) == ["old", "n3", "n2", "n1"]
    assert _order(first) == ["n3", "n2", "n1", "old"]
    assert work[True] == work[False] == pytest.approx((30 + 1500 + 200 + 15) * STEP_MS / 1e3)
    assert first["old"] == plain["old"]
    for rid in ("n1", "n2", "n3"):
        assert first[rid] == pytest.approx(plain[rid] + FIRST_BLOCK, abs=1e-6)


def test_the_end_of_the_first_block_is_sent_even_when_the_estimate_stays():
    # with a fixed gamma nothing is sent again as time passes, so the change of class must be sent by itself
    policy, clock = _policy({"a": [10, 1]}, ("gamma", 0.05), first_block_first=True)
    policy.admit("a", 10)
    policy.block_progress("a", 10)                        # one forward left in block 0, as after it
    before = policy.updates()["a"]
    assert before < 0.5 * FIRST_BLOCK and policy.updates() == {}
    policy.block_done("a", 10, {})
    assert policy.base["a"] == 1.0
    sent = policy.updates()
    assert set(sent) == {"a"} and sent["a"] == pytest.approx(before - FIRST_BLOCK, abs=1e-6)


def test_with_the_guard_a_refit_of_the_growing_prior_moves_first_blocks():
    # without the guard a new request's priority is FIRST_BLOCK whatever the prior says; with it the estimate
    # is the key's input, so a refit of the base must reach the requests that have not finished a block
    class _Model:
        def expected_remaining_steps(self, st):
            return 50.0

    class _Grow:
        version = 0

        def predict(self, emb):
            return float(emb[0])

        def predict_many(self, embs):
            return np.array([float(e[0]) + 1000.0 for e in embs])

    clock = {"t": 100.0}
    policy = RequestPolicy("srpt", _Model(), boost=("gamma", 0.05), boost_step_ms=STEP_MS,
                           first_block_first=True, clock=lambda: clock["t"])
    policy.grow, policy.grow_version = _Grow(), 0
    policy.admit("a", 12, np.array([300.0], np.float32))
    first = policy.updates()
    assert policy.base == {"a": 300.0}
    policy.grow.version = 1                               # the base was refitted
    sent = policy.updates()
    assert policy.base == {"a": 1300.0}
    assert sent["a"] == pytest.approx(0.0 - boost(1300 * STEP_MS / 1e3, 0.05) + FIRST_BLOCK, abs=1e-6)
    assert sent["a"] > first["a"]                         # more work, a smaller boost, a later key


def test_requests_are_forgotten():
    policy, clock = _policy({"a": [10], "b": [20]}, ("work", 1.0))
    policy.admit("a", 10)
    policy.admit("b", 10)
    policy.updates()
    policy.finish("a", completed=True)
    policy.finish("b")
    assert not policy.base and not policy.sent and not policy.sent_base and not policy.arrival


def test_the_native_scheduler_admits_in_the_boosted_order():
    """The keys are plain priorities for the native scheduler (lower first, negative values included)."""
    try:
        import flux_scheduler as flux
    except Exception as exc:                              # also a stale editable install (FileNotFoundError)
        pytest.skip(f"flux_scheduler is not importable here: {exc!r}")
    cfg = flux.SchedulerConfig()
    cfg.page_size, cfg.decode_input_tokens, cfg.max_batch_size = 64, 64, 1
    cfg.max_scheduled_tokens, cfg.num_device_pages = 4096, 64
    cfg.disable_l2_cache = cfg.disable_prefix_cache = True
    scheduler = flux.Scheduler(cfg)
    policy, clock = _policy({"long": [1500], "mid": [300], "short": [20]}, ("gamma", 0.05))
    for rid in ("long", "mid", "short"):                  # 10 s apart: inside the window, so the short one passes
        spec = flux.RequestSpec()
        spec.request_id, spec.tokens, spec.prefill_length = rid, list(range(128)), 128
        scheduler.submit_requests([spec])
        policy.admit(rid, 128)
        clock["t"] += 10.0
    keys = policy.updates()
    assert _order(keys) == ["short", "mid", "long"] and min(keys.values()) < 0.0
    event = flux.ExecutionEvent()
    for rid, key in keys.items():
        ev = flux.ForwardEvent.UpdatePriority()
        ev.request_id, ev.priority = rid, key
        event.add_event(ev)
    scheduler.advance(event)
    assert [rid for op in scheduler.next_execution_plan().forward for rid in op.request_ids] == ["short"]


def test_the_native_scheduler_keeps_the_guards_order_among_first_blocks():
    """With first block first the keys of new requests are near -1e9 and tens of seconds apart. The native
    priority is a double, so they keep the guard's order (a float32 would tie keys within 64 s and fall back
    to arrival order); a resident without a finished block then gets the decode row before a started one."""
    try:
        import flux_scheduler as flux
    except Exception as exc:                              # also a stale editable install (FileNotFoundError)
        pytest.skip(f"flux_scheduler is not importable here: {exc!r}")
    cfg = flux.SchedulerConfig()
    cfg.page_size, cfg.decode_input_tokens, cfg.max_batch_size, cfg.max_resident_requests = 64, 64, 1, 3
    cfg.max_scheduled_tokens, cfg.num_device_pages = 4096, 64
    cfg.disable_l2_cache = cfg.disable_prefix_cache = True
    scheduler = flux.Scheduler(cfg)

    def send(keys):
        event = flux.ExecutionEvent()
        for rid, key in keys.items():
            ev = flux.ForwardEvent.UpdatePriority()
            ev.request_id, ev.priority = rid, key
            event.add_event(ev)
        scheduler.advance(event)

    def plan():
        return [rid for op in scheduler.next_execution_plan().forward for rid in op.request_ids]

    policy, clock = _policy({"long": [1500], "mid": [300, 100], "short": [20, 20]}, ("gamma", 0.05),
                            first_block_first=True)
    for rid in ("long", "mid", "short"):
        spec = flux.RequestSpec()
        spec.request_id, spec.tokens, spec.prefill_length = rid, list(range(128)), 128
        scheduler.submit_requests([spec])
        policy.admit(rid, 128)
        clock["t"] += 10.0
    keys = policy.updates()
    assert max(keys.values()) < 0.5 * FIRST_BLOCK and max(keys.values()) - min(keys.values()) < 64.0
    send(keys)
    assert [plan() for _ in range(3)] == [["short"], ["mid"], ["long"]]    # admitted in the guard's order
    policy.block_done("short", 20, {})                    # started: its plain key is the earliest of the three
    sent = policy.updates()
    assert set(sent) == {"short"} and sent["short"] < keys["mid"] - FIRST_BLOCK
    send(sent)
    assert plan() == ["mid"]
