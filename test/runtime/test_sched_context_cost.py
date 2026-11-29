"""A request's remaining forwards priced by its context (--policy-context-cost):
with agent contexts of tens of thousands of tokens, a forward of one row costs more the longer its context."""

import pytest

from flux_policy.policy import RequestPolicy, parse_context_cost

STEP_MS = 2.0


def _policy(steps: dict, context_cost=0.05, **kw):
    clock = {"t": 100.0}
    policy = RequestPolicy("oracle", oracle={rid: list(s) for rid, s in steps.items()}, boost_step_ms=STEP_MS,
                           clock=lambda: clock["t"], context_cost=context_cost, **kw)
    return policy, clock


def test_spec():
    assert parse_context_cost(None) is None and parse_context_cost("0.05") == 0.05
    for bad in ("0", "-1", "x"):
        with pytest.raises(ValueError):
            parse_context_cost(bad)
    for policy in ("fcfs", "mlfq"):
        with pytest.raises(ValueError):
            RequestPolicy(policy, context_cost=0.05)
    with pytest.raises(ValueError):
        RequestPolicy("oracle", oracle={}, context_cost=0.05, block_tokens=0)


def test_equal_estimates_are_ranked_by_their_context():
    policy, _ = _policy({"short": [30, 20], "long": [30, 20]})
    policy.admit("short", 3000)
    policy.admit("long", 60000)
    factor = lambda k: 1.0 + 0.05 * k / (1000.0 * STEP_MS)  # noqa: E731
    assert policy.base["short"] == pytest.approx(50.0 * factor(3000))
    assert policy.base["long"] == pytest.approx(50.0 * factor(60000))
    keys = policy.updates()
    assert sorted(keys, key=keys.get) == ["short", "long"]
    plain, _ = _policy({"short": [30, 20], "long": [30, 20]}, context_cost=None)
    plain.admit("short", 3000)
    plain.admit("long", 60000)
    assert plain.base["short"] == plain.base["long"] == 50.0           # without the flag nothing changes


def test_the_context_grows_by_a_block_per_finished_block():
    policy, _ = _policy({"r": [30, 20]}, block_tokens=64)
    policy.admit("r", 1000)
    policy.block_done("r", 30, {})
    assert policy.base["r"] == pytest.approx(20.0 * (1.0 + 0.05 * (1000 + 64) / (1000.0 * STEP_MS)))
    policy.block_progress("r", 5)                    # forwards spent inside the open block come off first
    assert policy.base["r"] == pytest.approx(15.0 * (1.0 + 0.05 * (1000 + 64) / (1000.0 * STEP_MS)))


def test_the_prefill_term_is_added_unpriced_and_the_guard_sums_the_priced_work():
    policy, clock = _policy({"a": [10], "b": [10]}, prefill_cost=(0.01, 0.002), boost=("work", 1.0))
    policy.admit("a", 40000, prefill=(1000, 39000))
    policy.admit("b", 2000)
    priced_a = 10.0 * (1.0 + 0.05 * 40000 / (1000.0 * STEP_MS))
    assert policy.base["a"] == pytest.approx(priced_a + policy.prefill_ms(1000, 39000) / STEP_MS)
    policy.updates()
    assert policy.work_s == pytest.approx(STEP_MS / 1000.0 * (policy.base["a"] + policy.base["b"]))


def test_cli_accepts_the_flag():
    from fluxserve.cli.app import build_parser

    args = build_parser().parse_args(["launch", "--model", "m", "--policy-context-cost", "0.05"])
    assert args.policy_context_cost == "0.05"
    assert build_parser().parse_args(["launch", "--model", "m"]).policy_context_cost is None
