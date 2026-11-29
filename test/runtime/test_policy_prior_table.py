"""--policy-prior-table: an external predictor's estimates
replace the prompt neighbours' admission prior of listed requests, and its out-of-fold estimates of the calibration
requests become the traces' priors, so that the retrieval and the blend are fitted on the same prior."""
import json

import numpy as np
import pytest

from flux_policy.neighbors import FEATURES, PROMPT_FEATURE, NeighborModel, neighbor_trace
from flux_policy.policy import RequestPolicy, load_prior_table, load_profile
from fluxserve.cli.launch import build_parser


def _block(rng, n_steps, conf):
    recs = [{"masks": 64 - 4 * i, "committed": 4, "conf_min": conf - 0.2, "conf_mean": conf,
             "eos_mass": float(rng.uniform(0, 5)), "eos_max": 0.5} for i in range(n_steps - 1)]
    return recs + [{"masks": 0, "committed": 0, "conf_min": None, "conf_mean": None, "eos_mass": None, "eos_max": None}]


def _varied(rng, n_requests=200):
    """As test_sched_neighbors._varied: the vector predicts each request's block cost and count only in part."""
    out = []
    for _ in range(n_requests):
        n = int(rng.integers(2, 9))
        alpha = float(rng.uniform(8, 40))
        conf = float(np.clip(0.95 - alpha / 60 + rng.normal(0, 0.05), 0.2, 0.95))
        t = neighbor_trace([_block(rng, max(2, int(alpha + rng.normal(0, 4))), conf) for _ in range(n)],
                           prompt_tokens=100)
        t["emb"] = np.array([n + rng.normal(0, 1.5), alpha / 10 + rng.normal(0, 1.0)] + list(rng.normal(size=6)))
        out.append(t)
    return out


def _fit(traces):
    return NeighborModel.fit(traces, k=20, features=FEATURES + (PROMPT_FEATURE,), prompt_k=10)


def test_trace_priors_drive_the_retrieval_feature_and_the_blend_calibration():
    """With every trace's prior equal to its true total forwards, the prior less the forwards spent is the exact
    remaining work at every boundary: the calibration must find it (tau 1, weight 0) when the traces carry the prior,
    and must not when they do not (the prompt neighbours' estimate)."""
    traces = _varied(np.random.default_rng(3))
    plain_w, plain_tab = _fit([dict(t) for t in traces]).calibrate_blend(folds=5)
    assert all(row["tau_prior"] < 0.99 for row in plain_tab)
    exact = [dict(t, prior=float(sum(t["s"]))) for t in traces]
    model = _fit(exact)
    weights, table = model.calibrate_blend(folds=5)
    assert all(row["tau_prior"] > 0.999 for row in table) and weights == [0.0] * len(weights)
    # a state whose prior was set (from the table) keeps it instead of retrieving one from its vector
    t = next(x for x in exact if len(x["s"]) >= 3)
    from flux_policy.survival import RequestState
    probe = RequestState(steps=list(t["s"][:1]), feats=list(t["f"][:1]), prompt_tokens=100, emb=t["emb"],
                         prompt_prior=t["prior"])
    assert model._prompt_prior(probe) == t["prior"]


def test_the_policy_takes_a_listed_requests_prior_from_the_table():
    """A listed request starts from the table's estimate; an unlisted one from its prompt neighbours; the mask vector
    still replaces the table's estimate after the first forward."""
    rng = np.random.default_rng(5)
    model = _fit(_varied(rng))
    emb = np.array([4.0, 2.0] + [0.0] * 6)
    pol = RequestPolicy("srpt", model, prior_table={"listed": 123.0})
    pol.admit("listed", 100, emb=emb)
    pol.admit("other", 100, emb=emb)
    assert pol.base["listed"] == pytest.approx(123.0)
    assert pol.base["other"] == pytest.approx(model.prompts.predict_total(emb))
    assert pol.base["other"] != pytest.approx(123.0)
    masked = RequestPolicy("srpt", model, model_mask=model, prior_table={"listed": 123.0})
    masked.admit("listed", 100, emb=emb)
    assert masked.base["listed"] == pytest.approx(123.0)
    emb2 = np.array([7.0, 3.5] + [0.0] * 6)
    masked.mask_vector("listed", emb2)
    assert masked.base["listed"] == pytest.approx(model.prompts.predict_total(emb2))


def test_a_prior_table_needs_srpt_a_profile_and_the_static_prior():
    model = _fit(_varied(np.random.default_rng(7), 80))
    for kwargs in (dict(policy="fcfs", model=model), dict(policy="srpt", model=None),
                   dict(policy="srpt", model=model, prior="grow")):
        with pytest.raises(ValueError):
            RequestPolicy(prior_table={"a": 1.0}, **kwargs)


def test_load_prior_table_and_the_profiles_calibration_priors(tmp_path):
    traces = _varied(np.random.default_rng(9), 60)
    records = [{"rid": f"cal/{i}", "s": t["s"], "f": t["f"], "prompt": t["prompt"]} for i, t in enumerate(traces)]
    prof = tmp_path / "profile.npz"
    np.savez(prof, traces=json.dumps(records), emb=np.stack([t["emb"] for t in traces]))
    calib = {f"cal/{i}": 10.0 + i for i in range(len(traces))}
    tab = tmp_path / "prior.json"
    tab.write_text(json.dumps({"eval": {"ev/0": 42.0}, "calib": calib}))
    ev, cal = load_prior_table(str(tab))
    assert ev == {"ev/0": 42.0} and cal == calib
    model = load_profile(str(prof), priors=cal)
    assert [t["prior"] for t in model.traces] == [calib[r["rid"]] for r in records]
    assert all("prior" not in t for t in load_profile(str(prof)).traces)
    with pytest.raises(ValueError):          # a calibration request missing from the table
        load_profile(str(prof), priors={k: v for k, v in list(calib.items())[1:]})
    for bad in ({"eval": {}, "calib": calib}, {"eval": {"a": 1.0}}, {"eval": {"a": 0.0}, "calib": calib}):
        tab.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_prior_table(str(tab))


def test_policy_prior_table_parses():
    base = ["launch", "--model", "m", "--request-policy", "srpt", "--policy-profile", "p.npz"]
    args = build_parser().parse_args(base + ["--policy-prior-table", "t.json"])
    assert args.policy_prior_table == "t.json"
    assert build_parser().parse_args(base).policy_prior_table is None


def test_requests_missing_from_the_prior_table_are_counted_and_reported(caplog):
    rng = np.random.default_rng(3)
    model = _fit(_varied(rng, 60))
    policy = RequestPolicy("srpt", model=model, prior_table={"listed": 12.0})
    with caplog.at_level("WARNING"):
        policy.admit("listed", 100, emb=np.zeros(8))
        policy.admit("missing", 100, emb=np.zeros(8))
        policy.admit("missing2", 100, emb=np.zeros(8))
    assert policy.misses["prior_table"] == 2 and policy.record() == {"misses": {"prior_table": 2}}
    assert sum("prior table" in r.message for r in caplog.records) == 1      # logged once, then counted


def test_requests_missing_from_the_oracle_table_are_counted_once_each():
    policy = RequestPolicy("oracle", oracle={"known": [5, 5]})
    policy.admit("known", 10)
    policy.admit("unknown", 10)
    policy.block_done("unknown", 4, {})
    assert policy.record() == {"misses": {"oracle": 1}}
    assert RequestPolicy("oracle", oracle={"known": [5]}).record() == {}


def test_the_growing_priors_refresh_keeps_the_prefill_term():
    # prior="grow": after a refit the waiting requests are estimated again; their priority stays the prefill plus the
    # remaining forwards (it used to become the bare prediction)
    rng = np.random.default_rng(5)
    model = _fit(_varied(rng, 60))
    policy = RequestPolicy("srpt", model=model, prior="grow", prefill_cost=(0.01, 0.0), boost_step_ms=1.0)
    emb = np.asarray(_varied(rng, 1)[0]["emb"], dtype=np.float32)
    policy.admit("w", 100, emb=emb, prefill=(500, 0))
    assert policy.prefill_rows["w"] == pytest.approx(5.0)
    policy.grow.refit = 1
    policy.grow.add(emb, 400.0)                      # a refit: version moves
    policy.updates()
    predicted = policy.grow.predict(emb)
    assert policy.base["w"] == pytest.approx(5.0 + predicted)
