"""The mlfq request policy: a baseline that uses no prediction (FastServe)."""

import pytest

from flux_policy.policy import RequestPolicy


def _policy(quantum=64, **kw):
    clock = {"t": 0.0}
    policy = RequestPolicy("mlfq", mlfq_quantum=quantum, clock=lambda: clock["t"], **kw)
    return policy, clock


def test_queue_boundaries_are_the_sums_of_doubling_quanta():
    policy, _ = _policy(quantum=16)
    policy.admit("r", 100)
    assert policy.updates() == {"r": 0.0}
    seen = {}
    for used in range(1, 16 * 31 + 2):                    # one forward at a time, inside one block
        policy.block_progress("r", used)
        seen[used] = policy.base["r"]
    # queue k from 16 (2^k - 1) forwards: 16, 48, 112, 240, 496
    for k, start in enumerate((0, 16, 48, 112, 240, 496)):
        if start:
            assert seen[start - 1] == k - 1
        assert seen[max(start, 1)] == k
    assert sorted(set(seen.values())) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_finished_blocks_and_the_open_block_both_count():
    policy, _ = _policy(quantum=64)
    policy.admit("r", 10)
    policy.block_done("r", 40, {})
    assert policy.base["r"] == 0.0                         # 40 forwards
    policy.block_progress("r", 30)
    assert policy.base["r"] == 1.0                         # 40 + 30 = 70 >= 64
    policy.block_done("r", 45, {})                         # the open block ended after 45 forwards: 85 in total
    assert policy.base["r"] == 1.0
    policy.block_progress("r", 0)                          # at a block boundary nothing is open
    assert policy.base["r"] == 1.0
    policy.block_done("r", 107, {})                        # 192 = 64 * 3
    assert policy.base["r"] == 2.0


def test_only_a_change_of_queue_is_sent():
    """With plans of one forward the policy is asked after every forward; the native scheduler hears from it
    only when a request moves to the next queue."""
    policy, _ = _policy(quantum=8)
    policy.admit("a", 10)
    policy.admit("b", 10)
    assert policy.updates() == {"a": 0.0, "b": 0.0}
    sent = []
    for used in range(1, 25):
        policy.block_progress("a", used)
        sent.append(policy.updates())
    assert [i + 1 for i, u in enumerate(sent) if u] == [8, 24]
    assert sent[7] == {"a": 1.0} and sent[23] == {"a": 2.0}


def test_no_profile_is_needed_and_requests_are_forgotten():
    policy, _ = _policy()
    assert policy.model is None
    policy.admit("r", 10)
    policy.block_progress("r", 5)
    policy.finish("r", completed=True)
    assert not policy.states and not policy.base and not policy.in_block and not policy.sent
    policy.block_progress("r", 9)                          # a late report of a finished request is ignored
    assert not policy.base
    with pytest.raises(ValueError):
        RequestPolicy("mlfq", mlfq_quantum=0)


def test_aging_pulls_a_demoted_request_towards_queue_zero():
    """The starvation guard is the aging that the other policies use (FastServe promotes after a waiting time)."""
    policy, clock = _policy(quantum=8, aging=(0.1, 30.0))
    policy.admit("old", 10)
    policy.block_progress("old", 60)                       # queue 3
    policy.admit("new", 10)
    first = policy.updates()
    assert first == {"old": 3.0, "new": 0.0}
    clock["t"] = 300.0
    later = policy.updates()
    assert later["old"] == pytest.approx(3.0 * 0.9 ** 10) and "new" not in later


def test_aged_priorities_are_refreshed_once_per_period_not_at_every_plan():
    """With aging every positive priority moves all the time. Sending them all at each plan is one message per
    live request per plan; they go out once per ``aging_refresh`` seconds, and a request whose own estimate
    changes is sent at once with its current aged value."""
    from flux_policy.policy import RequestPolicy

    clock = {"t": 0.0}
    policy = RequestPolicy("oracle", oracle={f"r{i}": [100, 50] for i in range(5)}, aging=(0.1, 30.0),
                           clock=lambda: clock["t"], aging_refresh=1.0)
    for i in range(5):
        policy.admit(f"r{i}", 10)
    assert len(policy.updates()) == 5
    clock["t"] = 0.4                                        # a plan later: only time has passed
    assert policy.updates() == {}
    policy.block_done("r2", 100, {})                        # r2's estimate changed: 50 steps left
    clock["t"] = 0.8
    assert policy.updates() == {"r2": pytest.approx(50.0 * 0.9 ** (0.8 / 30.0))}
    clock["t"] = 1.2                                        # the refresh: everyone, with the value of now
    sent = policy.updates()
    assert set(sent) == {f"r{i}" for i in range(5)}
    assert sent["r0"] == pytest.approx(150.0 * 0.9 ** (1.2 / 30.0)) and sent["r2"] == pytest.approx(50.0 * 0.9 ** (1.2 / 30.0))
    clock["t"] = 1.5
    assert policy.updates() == {}
    policy.finish("r2", completed=True)
    assert "r2" not in policy.sent_base

    every = RequestPolicy("oracle", oracle={"r": [100]}, aging=(0.1, 30.0), clock=lambda: clock["t"], aging_refresh=0.0)
    every.admit("r", 10)
    every.updates()
    clock["t"] = 1.6
    assert set(every.updates()) == {"r"}                    # 0: at every call, as before

