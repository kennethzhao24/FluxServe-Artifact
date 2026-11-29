"""SPF with the starvation guard: with --policy-boost, SPF's size is
its prompt's prefill in forwards of one row (--policy-prefill-cost at an empty cache), the unit the guard boosts by, so
SPF and FS can be compared with the same guard. The order of simultaneous arrivals stays the prompt's length; without
the guard SPF is unchanged."""

import pytest

from flux_policy.policy import RequestPolicy, boost

STEP_MS = 0.851
COST = (0.004516, 0.000385)


def _spf(**kw):
    clock = {"t": 100.0}
    policy = RequestPolicy("spf", boost_step_ms=STEP_MS, clock=lambda: clock["t"], **kw)
    return policy, clock


def _order(keys: dict) -> list:
    return sorted(keys, key=keys.get)


def test_spf_takes_the_guard_only_with_a_size():
    with pytest.raises(ValueError):
        RequestPolicy("spf", boost=("work", 1.0), boost_step_ms=STEP_MS)     # no size for the guard
    with pytest.raises(ValueError):
        RequestPolicy("spf", prefill_cost=COST, boost_step_ms=STEP_MS)       # a size without the guard
    policy, _ = _spf(boost=("work", 1.0), prefill_cost=COST)
    assert policy.boost == ("work", 1.0) and not policy.first_block_first
    for name in ("fcfs", "mlfq"):
        with pytest.raises(ValueError):
            RequestPolicy(name, boost=("work", 1.0), prefill_cost=COST, boost_step_ms=STEP_MS)


def test_without_the_guard_spf_is_the_prompt_length():
    policy, _ = _spf()
    for rid, n in (("a", 900), ("b", 40), ("c", 16000)):
        policy.admit(rid, n)
    assert policy.updates() == {"a": 900.0, "b": 40.0, "c": 16000.0}


def test_with_the_guard_the_size_is_the_prompts_prefill_and_it_stays():
    policy, _ = _spf(boost=("work", 1.0), prefill_cost=COST)
    policy.admit("a", 16000, prefill=(12000, 4000))      # the size ignores the cache: the prompt's length decides
    size = (COST[0] * 16000 + COST[1] * 16000 * 8000 / 1000.0) / STEP_MS
    assert policy.base["a"] == pytest.approx(size)
    policy.started("a")
    policy.block_done("a", 12, {})
    assert policy.base["a"] == pytest.approx(size)


def test_simultaneous_arrivals_run_shortest_prompt_first():
    policy, _ = _spf(boost=("work", 1.0), prefill_cost=COST)
    for rid, n in (("long", 16000), ("mid", 900), ("short", 40)):
        policy.admit(rid, n, prefill=(n, 0))
    assert _order(policy.updates()) == ["short", "mid", "long"]


def test_a_short_prompt_passes_a_long_one_only_inside_a_window():
    # Pure SPF runs a short prompt before a long one however long the long one has waited; with the guard only a
    # short prompt that arrives within a window after it passes it.
    gamma = 0.05
    size = {n: (COST[0] * n + COST[1] * n * n / 2000.0) / STEP_MS for n in (16000, 40)}
    window = boost(size[40] * STEP_MS / 1e3, gamma) - boost(size[16000] * STEP_MS / 1e3, gamma)
    assert 10.0 < window < 1000.0
    for gap, first in ((0.5 * window, "short"), (1.5 * window, "long")):
        policy, clock = _spf(boost=("gamma", gamma), prefill_cost=COST)
        policy.admit("long", 16000, prefill=(16000, 0))
        clock["t"] += gap
        policy.admit("short", 40, prefill=(40, 0))
        assert _order(policy.updates())[0] == first
    plain, clock = _spf()
    plain.admit("long", 16000)
    clock["t"] += 1.5 * window
    plain.admit("short", 40)
    assert _order(plain.updates())[0] == "short"


def test_gamma_follows_the_prompts_prefill_in_the_system():
    policy, _ = _spf(boost=("work", 1.0), prefill_cost=COST)
    for rid, n in (("a", 16000), ("b", 900), ("c", 40)):
        policy.admit(rid, n, prefill=(n, 0))
    policy.updates()
    work = sum((COST[0] * n + COST[1] * n * n / 2000.0) / STEP_MS for n in (16000, 900, 40)) * STEP_MS / 1e3
    assert policy.work_s == pytest.approx(work)
    assert policy.gamma == pytest.approx(1.0 / (work + policy.boost_floor))


def test_cli_parses_spf_with_the_guard_and_its_size():
    # launch.py's checks mirror the policy's (spf takes --policy-boost only with --policy-prefill-cost and the reverse);
    # they run inside the server's start, so the parser and the policy are what is tested here
    from fluxserve.cli.app import build_parser

    args = build_parser().parse_args(["launch", "--model", "m", "--request-policy", "spf", "--policy-boost", "1",
                                      "--policy-prefill-cost", "0.0045,0.0004"])
    assert args.request_policy == "spf" and args.policy_boost == "1" and args.policy_prefill_cost == "0.0045,0.0004"
