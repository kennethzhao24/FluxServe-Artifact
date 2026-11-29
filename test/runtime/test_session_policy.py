"""Agent rounds ordered by their session (--policy-session): job-level FCFS
(Continuum), attained service (Autellix's PLAS), the estimated remaining rounds carried across rounds, the oracle,
and the guard over sessions."""

import json

import numpy as np
import pytest

from flux_policy.neighbors import PromptNeighbors
from flux_policy.policy import (RequestPolicy, boost, load_session_profile, load_session_rounds,
                                                 profile_vector, session_of)

STEP_MS = 4.0
ROUND_MS = 100.0
ROWS = ROUND_MS / STEP_MS                         # a round's work in forwards of one row


def _policy(session, **kw):
    clock = {"t": 50.0}
    policy = RequestPolicy("fcfs", session=session, boost_step_ms=STEP_MS, session_round_ms=ROUND_MS,
                           clock=lambda: clock["t"], **kw)
    return policy, clock


def _model():
    # two clusters of calibration rounds: near the end (2 rounds left) and far from it (40 left)
    rng = np.random.default_rng(0)
    near, far = rng.normal(0, 0.05, (10, 8)) + np.eye(8)[0], rng.normal(0, 0.05, (10, 8)) + np.eye(8)[1]
    return PromptNeighbors(np.vstack([near, far]), [2.0] * 10 + [40.0] * 10, k=5, n_pc=0)


def test_session_of():
    assert session_of("chatcmpl-ab12/r7") == ("chatcmpl-ab12", 7)
    assert session_of("s/x/r0") == ("s/x", 0)
    for rid in ("warmup/alpaca/26080", "plain", "s/r", "/r3", "s/rx"):
        assert session_of(rid) == (rid, 0)


def test_spec():
    with pytest.raises(ValueError):
        RequestPolicy("fcfs", session="lifo")
    with pytest.raises(ValueError):                  # the session order replaces the request policy's priority
        RequestPolicy("srpt", model=None, session="fcfs")
    with pytest.raises(ValueError):
        RequestPolicy("fcfs", session="fcfs", boost=("work", 1.0))
    with pytest.raises(ValueError):
        RequestPolicy("fcfs", session="srpt")         # no session profile
    with pytest.raises(ValueError):
        RequestPolicy("fcfs", session="oracle")       # no rounds
    with pytest.raises(ValueError):
        RequestPolicy("fcfs", session="fcfs", aging=(0.1, 30.0))
    RequestPolicy("fcfs", session="srpt", session_model=_model(), boost=("work", 1.0))
    RequestPolicy("fcfs", session="oracle", session_rounds={"s": 3}, boost=("work", 1.0))


def test_job_level_fcfs():
    policy, clock = _policy("fcfs")
    policy.admit("a/r0", 1000)
    clock["t"] = 51.0
    policy.admit("b/r0", 1000)
    policy.finish("a/r0", completed=True)
    clock["t"] = 52.0
    policy.admit("a/r1", 1100)                       # a's next round arrives after b's round but keeps a's start
    keys = policy.updates()
    assert keys["a/r1"] < keys["b/r0"]
    assert keys["a/r1"] == pytest.approx(0.0) and keys["b/r0"] == pytest.approx(1.0)


def test_plas_counts_the_finished_rounds_from_their_first_plan():
    policy, clock = _policy("plas")
    policy.admit("a/r0", 1000)
    policy.admit("b/r0", 1000)
    policy.started("a/r0")
    clock["t"] = 53.0
    policy.finish("a/r0", completed=True)            # 3 s of service
    policy.started("b/r0")
    clock["t"] = 54.0
    policy.finish("b/r0", completed=True)            # 1 s
    policy.admit("a/r1", 1000)
    policy.admit("b/r1", 1000)
    keys = policy.updates()
    assert policy.sessions["a"]["att"] == pytest.approx(3.0) and policy.sessions["b"]["att"] == pytest.approx(1.0)
    assert keys["b/r1"] < keys["a/r1"]               # least attained service first


def test_srpt_estimate_is_carried_across_rounds():
    model = _model()
    policy, _ = _policy("srpt", session_model=model, session_prior=60.0)
    policy.admit("a/r0", 1000)
    assert policy.base["a/r0"] == pytest.approx(60.0 * ROWS)          # before any estimate: the prior
    policy.admit("b/r5", 1000)
    assert policy.base["b/r5"] == pytest.approx(55.0 * ROWS)          # the prior less the round index
    near = np.eye(8)[0]
    policy.mask_vector("a/r0", near)
    assert policy.sessions["a"]["est"] == pytest.approx(2.0)
    assert policy.base["a/r0"] == pytest.approx(2.0 * ROWS)
    policy.mask_vector("a/r0", np.eye(8)[1])          # once per round
    assert policy.sessions["a"]["est"] == pytest.approx(2.0)
    policy.finish("a/r0", completed=True)
    policy.admit("a/r1", 1100)                        # carried: 2 - 1 rounds
    assert policy.base["a/r1"] == pytest.approx(1.0 * ROWS)
    policy.finish("a/r1", completed=True)
    policy.admit("a/r3", 1200)                        # never below one round
    assert policy.base["a/r3"] == pytest.approx(1.0 * ROWS)
    policy.mask_vector("a/r3", np.eye(8)[1])          # replaced at the round's first forward
    assert policy.base["a/r3"] == pytest.approx(40.0 * ROWS)
    keys = policy.updates()
    assert set(keys) == {"b/r5", "a/r3"}                 # the live rounds


def test_oracle_and_unknown_sessions():
    policy, _ = _policy("oracle", session_rounds={"a": 10, "b": 4}, session_prior=30.0)
    policy.admit("a/r2", 1000)
    policy.admit("b/r1", 1000)
    policy.admit("c/r0", 1000)
    assert policy.base["a/r2"] == pytest.approx(8.0 * ROWS)
    assert policy.base["b/r1"] == pytest.approx(3.0 * ROWS)
    assert policy.base["c/r0"] == pytest.approx(30.0 * ROWS)          # not in the table: the prior
    keys = policy.updates()
    assert sorted(keys, key=keys.get) == ["b/r1", "a/r2", "c/r0"]


def test_guard_boosts_from_the_session_start():
    policy, clock = _policy("oracle", session_rounds={"old": 50, "new": 2}, boost=("gamma", 0.5))
    policy.admit("old/r0", 1000)
    policy.finish("old/r0", completed=True)
    clock["t"] = 60.0
    policy.admit("new/r0", 1000)
    policy.admit("old/r1", 1000)                      # arrives last, ranked from its session's start (t = 50)
    keys = policy.updates()
    t0 = policy.t0
    assert keys["old/r1"] == pytest.approx(50.0 - t0 - boost(49 * ROWS * STEP_MS / 1000.0, 0.5))
    assert keys["new/r0"] == pytest.approx(60.0 - t0 - boost(2 * ROWS * STEP_MS / 1000.0, 0.5))
    # gamma -> infinity: the boost vanishes and the order is the sessions' starts (job-level FCFS)
    strict, clock2 = _policy("oracle", session_rounds={"old": 50, "new": 2}, boost=("gamma", 1e6))
    strict.admit("old/r0", 1000)
    strict.finish("old/r0", completed=True)
    clock2["t"] = 60.0
    strict.admit("new/r0", 1000)
    strict.admit("old/r1", 1000)
    k2 = strict.updates()
    assert k2["old/r1"] < k2["new/r0"]


def test_guard_work_sums_the_live_sessions():
    policy, _ = _policy("oracle", session_rounds={"a": 10, "b": 4}, boost=("work", 1.0))
    policy.admit("a/r0", 1000)
    policy.admit("b/r0", 1000)
    policy.updates()
    assert policy.work_s == pytest.approx(STEP_MS / 1000.0 * (10 + 4) * ROWS)


def test_finish_without_a_plan_adds_no_service():
    policy, clock = _policy("plas")
    policy.admit("a/r0", 1000)
    clock["t"] = 70.0
    policy.finish("a/r0", completed=False)            # aborted before its first plan
    assert policy.sessions["a"]["att"] == 0.0
    assert "a/r0" not in policy.round_of and "a/r0" not in policy.run_from


def test_profile_round_trip(tmp_path):
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location(
        "bsp", pathlib.Path(__file__).resolve().parents[2] / "flux-scheduler" / "tools" / "build_session_profile.py")
    bsp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bsp)
    rng = np.random.default_rng(1)
    rids = np.array(["s1/r0", "s1/r3", "s2/r0", "s2/r1"])
    mask = rng.normal(size=(4, 3, 8)).astype(np.float16)
    np.savez(tmp_path / "layers.npz", rids=rids, mask=mask, prompt=mask, n_tokens=np.arange(4))
    trace = {"sessions": [{"trajectory_id": "s1", "rounds": 5}, {"trajectory_id": "s2", "rounds": 2}]}
    (tmp_path / "t.json").write_text(json.dumps(trace))
    out = bsp.build(str(tmp_path / "layers.npz"), str(tmp_path / "t.json"), 2)
    np.savez(tmp_path / "p.npz", **out)
    assert list(out["rem"]) == [5.0, 2.0, 2.0, 1.0] and float(out["first_mean"]) == pytest.approx(3.5)
    assert profile_vector(str(tmp_path / "p.npz")) == ("mask", 2)
    model, prior = load_session_profile(str(tmp_path / "p.npz"), k=1, n_pc=0)
    assert prior == pytest.approx(3.5)
    assert model.predict_total(mask[1, 2].astype(np.float32)) == pytest.approx(2.0)
    json.dump(bsp.session_rounds(trace), open(tmp_path / "r.json", "w"))
    assert load_session_rounds(str(tmp_path / "r.json")) == {"s1": 5, "s2": 2}


def test_cli_accepts_the_flags():
    from fluxserve.cli.app import build_parser

    args = build_parser().parse_args(["launch", "--model", "m", "--request-policy", "fcfs", "--policy-session",
                                      "srpt", "--policy-session-profile", "p.npz", "--policy-session-round-ms", "90"])
    assert args.policy_session == "srpt" and args.policy_session_profile == "p.npz"
    assert args.policy_session_round_ms == 90.0
    plain = build_parser().parse_args(["launch", "--model", "m"])
    assert plain.policy_session is None and plain.policy_session_round_ms == 98.0
    with pytest.raises(SystemExit):
        build_parser().parse_args(["launch", "--model", "m", "--policy-session", "lifo"])


def test_cli_checks():
    from fluxserve.cli.app import build_parser
    from fluxserve.cli.launch import _check_session_args

    parse = lambda *a: build_parser().parse_args(["launch", "--model", "m", *a])  # noqa: E731
    _check_session_args(parse("--request-policy", "fcfs", "--policy-session", "fcfs"))
    _check_session_args(parse("--request-policy", "fcfs", "--policy-session", "srpt", "--policy-session-profile", "p",
                              "--policy-boost", "1"))
    _check_session_args(parse("--request-policy", "srpt"))                       # no session order: nothing to check
    for bad in (("--request-policy", "srpt", "--policy-session", "fcfs"),
                ("--request-policy", "fcfs", "--policy-session", "srpt"),
                ("--request-policy", "fcfs", "--policy-session", "oracle"),
                ("--request-policy", "fcfs", "--policy-session", "plas", "--policy-boost", "1"),
                ("--request-policy", "fcfs", "--policy-session", "fcfs", "--policy-aging", "0.1/30"),
                ("--request-policy", "fcfs", "--policy-session", "fcfs", "--policy-session-round-ms", "0"),
                ("--request-policy", "fcfs", "--policy-session-profile", "p")):
        with pytest.raises(ValueError):
            _check_session_args(parse(*bad))


def test_a_sessions_live_round_is_repriced_when_its_previous_round_finishes():
    # The engine hands a session's next round to the policy before its previous round's (deferred) finish: the live
    # round, admitted with the old attained service, takes the new one when that finish arrives.
    policy, clock = _policy("plas")
    policy.admit("a/r0", 1000)
    policy.admit("b/r0", 1000)
    policy.started("a/r0")
    policy.started("b/r0")
    clock["t"] = 51.0
    policy.finish("b/r0", completed=True)            # b: 1 s of service
    policy.admit("a/r1", 1000)                       # a's next round, before a/r0's finish
    policy.admit("b/r1", 1000)
    assert policy.base["a/r1"] == pytest.approx(0.0)
    clock["t"] = 54.0
    policy.finish("a/r0", completed=True)            # a: 4 s
    assert policy.base["a/r1"] == pytest.approx(4.0)
    keys = policy.updates()
    assert keys["b/r1"] < keys["a/r1"]


def test_a_new_session_estimate_reprices_the_sessions_other_live_rounds():
    policy, _ = _policy("srpt", session_model=_model(), session_prior=60.0)
    policy.admit("a/r0", 1000)
    policy.admit("a/r1", 1000)                       # two live rounds of one session
    policy.mask_vector("a/r0", np.eye(8)[0])         # 2 rounds left from r0
    assert policy.base["a/r0"] == pytest.approx(2.0 * ROWS)
    assert policy.base["a/r1"] == pytest.approx(1.0 * ROWS)
