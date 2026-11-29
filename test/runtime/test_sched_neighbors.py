import numpy as np

from flux_policy.gittins import GittinsPolicy
from flux_policy.neighbors import NeighborModel, block_features, neighbor_trace
from flux_policy.survival import RequestState


def _block(rng, n_steps, conf):
    recs = [{"masks": 64 - 4 * i, "committed": 4, "conf_min": conf - 0.2, "conf_mean": conf,
             "eos_mass": float(rng.uniform(0, 5)), "eos_max": 0.5} for i in range(n_steps - 1)]
    return recs + [{"masks": 0, "committed": 0, "conf_min": None, "conf_mean": None, "eos_mass": None, "eos_max": None}]


def _synthetic(rng, n_requests=300):
    """Confident requests are short (2 blocks); unconfident ones are long (8 blocks)."""
    out = []
    for _ in range(n_requests):
        confident = rng.random() < 0.5
        n = 2 if confident else 8
        conf = float(rng.uniform(0.8, 0.9) if confident else rng.uniform(0.4, 0.5))
        out.append(neighbor_trace([_block(rng, 15, conf) for _ in range(n)], prompt_tokens=100))
    return out


def _state(rng, conf, b=1):
    blocks = [_block(rng, 15, conf) for _ in range(b)]
    return RequestState(steps=[15] * b, feats=[block_features(x) for x in blocks], prompt_tokens=100)


def test_block_features_ignore_refresh_forward():
    f = block_features(_block(np.random.default_rng(0), 5, 0.7))
    assert f["steps"] == 5 and np.isclose(f["conf_mean"], 0.7) and f["commit_max"] == 4


def test_neighbors_separate_short_and_long():
    rng = np.random.default_rng(0)
    model = NeighborModel.fit(_synthetic(rng), k=20)
    short, long_ = _state(rng, 0.85), _state(rng, 0.45)
    assert model.p_next_is_last(short) > 0.8 > 0.2 > model.p_next_is_last(long_)
    assert np.isclose(model.expected_remaining_steps(short), 15)
    assert np.isclose(model.expected_remaining_steps(long_), 7 * 15)
    assert np.isclose(model.next_block_steps(short), 15) and np.isclose(model.next_block_steps(long_), 15)
    for st in (short, long_):
        assert np.isclose(model.remaining_blocks_pmf(st).sum(), 1.0)
    pol = GittinsPolicy(model)
    assert pol.rank([long_, short]) == [1, 0]


def test_waiting_request_uses_prior():
    rng = np.random.default_rng(1)
    model = NeighborModel.fit(_synthetic(rng), k=20)
    p = model.remaining_blocks_pmf(RequestState())
    assert np.isclose(p[1] + p[7], 1.0) and 0.3 < p[1] < 0.7


def test_prompt_prior_ranks_waiting_requests():
    """Prefill embeddings of short and long requests form two clusters; the admission prior separates them."""
    from flux_policy.neighbors import FEATURES, PROMPT_FEATURE

    rng = np.random.default_rng(2)
    centers = {2: rng.normal(size=16), 8: rng.normal(size=16)}
    traces = []
    for t in _synthetic(rng):
        n = len(t["s"])
        t["emb"] = centers[n] + 0.1 * rng.normal(size=16)
        traces.append(t)
    model = NeighborModel.fit(traces, k=20, features=FEATURES + (PROMPT_FEATURE,), prompt_k=10)
    short = RequestState(emb=centers[2] + 0.1 * rng.normal(size=16))
    long_ = RequestState(emb=centers[8] + 0.1 * rng.normal(size=16))
    assert np.isclose(model.expected_remaining_steps(short), 2 * 15)
    assert np.isclose(model.expected_remaining_steps(long_), 8 * 15)
    # without an embedding the waiting request falls back to the shared prior
    assert 30 < model.expected_remaining_steps(RequestState()) < 120


def test_block_icc_is_one_without_noise_and_zero_without_request_effects():
    from flux_policy.neighbors import block_icc

    rng = np.random.default_rng(3)
    per_request = [[int(a)] * 5 + [3] for a in rng.integers(5, 60, 200)]          # last block excluded
    assert np.isclose(block_icc(per_request), 1.0)
    noise = [list(rng.integers(5, 60, 5)) + [3] for _ in range(400)]
    assert abs(block_icc(noise)) < 0.05
    assert block_icc([[10, 3]]) == 0.0, "no request with two non-final blocks"


def test_blend_weighs_the_prior_and_the_retrieved_estimate():
    """After b blocks, (1 - w_b) max(prior - spent, 1) + w_b retrieved, w_b = b rho / (1 + (b-1) rho)."""
    from flux_policy.neighbors import FEATURES, PROMPT_FEATURE

    rng = np.random.default_rng(4)
    centers = {2: rng.normal(size=16), 8: rng.normal(size=16)}
    traces = []
    for t in _synthetic(rng):
        t["emb"] = centers[len(t["s"])] + 0.1 * rng.normal(size=16)
        traces.append(t)
    model = NeighborModel.fit(traces, k=20, features=FEATURES + (PROMPT_FEATURE,), prompt_k=10)
    st = _state(rng, 0.45, b=2)
    st.emb = centers[8] + 0.1 * rng.normal(size=16)
    retrieved = model.expected_remaining_steps(st)
    assert model.blend_rho is None, "off unless the policy turns it on"
    model.blend_rho = 0.5
    w = 2 * 0.5 / (1 + 0.5)
    prior = model._prompt_prior(st)
    expected = (1 - w) * max(prior - sum(st.steps), 1.0) + w * retrieved
    assert np.isclose(model.expected_remaining_steps(st), expected)
    waiting = RequestState(emb=st.emb)
    assert np.isclose(model.expected_remaining_steps(waiting), prior), "b = 0 is the prior itself"


def _varied(rng, n_requests=240):
    """Requests with their own block cost and block count, which the vector predicts only in part."""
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


def test_calibrated_blend_weights_are_on_the_grid_and_never_lose_out_of_fold():
    """w_b is chosen per boundary on out-of-fold estimates of the training traces; 0 and 1
    are on the grid, so the chosen blend's tau is never below the prior's or the retrieval's on those estimates."""
    from flux_policy.neighbors import BLEND_GRID, FEATURES, PROMPT_FEATURE

    rng = np.random.default_rng(6)
    model = NeighborModel.fit(_varied(rng), k=20, features=FEATURES + (PROMPT_FEATURE,), prompt_k=10)
    weights, table = model.calibrate_blend(folds=5)
    assert len(weights) == 6 and all(w in BLEND_GRID for w in weights)
    assert weights == model.calibrate_blend(folds=5)[0], "deterministic"
    for row in table:
        assert row["tau_blend"] >= max(row["tau_prior"], row["tau_retrieved"]) - 1e-12
        assert row["w"] == weights[row["blocks"][0] - 1]
    assert sum(r["states"] for r in table) == sum(len(t["s"]) - 1 for t in model.traces), "every boundary state"


def test_calibrated_weights_drive_the_estimate():
    """(1 - w_b) max(prior - spent, 1) + w_b retrieved with w_b from the calibrated list (the last one for every
    later boundary); the weights take precedence over blend_rho; b = 0 is the prior itself."""
    from flux_policy.neighbors import FEATURES, PROMPT_FEATURE

    rng = np.random.default_rng(7)
    model = NeighborModel.fit(_varied(rng), k=20, features=FEATURES + (PROMPT_FEATURE,), prompt_k=10)

    def state(t, b):
        return RequestState(steps=list(t["s"][:b]), feats=list(t["f"][:b]), prompt_tokens=100, emb=t["emb"])

    long_t = next(x for x in model.traces if len(x["s"]) >= 8)
    plain = {b: model.expected_remaining_steps(state(long_t, b)) for b in (2, 7)}
    model.blend_weights = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    model.blend_rho = 0.9
    for b, w in ((2, 0.2), (7, 0.6)):
        st = state(long_t, b)
        prior = model._prompt_prior(st)
        assert np.isclose(model.expected_remaining_steps(st), (1 - w) * max(prior - sum(st.steps), 1.0) + w * plain[b])
    waiting = RequestState(emb=long_t["emb"])
    assert np.isclose(model.expected_remaining_steps(waiting), model._prompt_prior(waiting))


def test_the_policy_turns_the_calibrated_blend_on():
    from flux_policy.neighbors import FEATURES, PROMPT_FEATURE
    from flux_policy.policy import RequestPolicy

    rng = np.random.default_rng(5)
    model = NeighborModel.fit(_varied(rng), k=20, features=FEATURES + (PROMPT_FEATURE,), prompt_k=10)
    pol = RequestPolicy("srpt", model, blend=True)
    assert model.blend_weights == pol.blend_weights["prompt"]["weights"] == model.calibrate_blend()[0]
    assert model.blend_rho is None
    import pytest

    with pytest.raises(ValueError):
        RequestPolicy("fcfs", model, blend=True)


def test_fixed_blend_weights_replace_the_calibration():
    """--policy-blend-weights (the 2026-10-22 review's static rungs): fixed weights instead of calibrated ones; 0 keeps
    the prior less the forwards spent at every boundary (no refresh), 1 is the plain retrieval; one value covers every
    boundary; the weights are logged as fixed; bad values and a missing --policy-blend are refused."""
    import pytest

    from flux_policy.neighbors import FEATURES, PROMPT_FEATURE
    from flux_policy.policy import RequestPolicy

    rng = np.random.default_rng(8)
    model = NeighborModel.fit(_varied(rng), k=20, features=FEATURES + (PROMPT_FEATURE,), prompt_k=10)
    pol = RequestPolicy("srpt", model, blend=True, blend_fixed=[0])
    assert model.blend_weights == [0.0] and pol.blend_weights["prompt"] == {"weights": [0.0], "fixed": True}
    long_t = next(x for x in model.traces if len(x["s"]) >= 8)
    for b in (1, 3, 7):
        st = RequestState(steps=list(long_t["s"][:b]), feats=list(long_t["f"][:b]), prompt_tokens=100, emb=long_t["emb"])
        assert np.isclose(model.expected_remaining_steps(st), max(model._prompt_prior(st) - sum(st.steps), 1.0))
    model2 = NeighborModel.fit(_varied(np.random.default_rng(8)), k=20, features=FEATURES + (PROMPT_FEATURE,), prompt_k=10)
    RequestPolicy("srpt", model2, blend=True, blend_fixed=[1.0])
    st = RequestState(steps=list(long_t["s"][:3]), feats=list(long_t["f"][:3]), prompt_tokens=100, emb=long_t["emb"])
    model2.blend_weights = None
    plain = model2.expected_remaining_steps(st)
    model2.blend_weights = [1.0]
    assert np.isclose(model2.expected_remaining_steps(st), plain)
    for bad in ([], [1.5], [0.1] * 7):
        with pytest.raises(ValueError):
            RequestPolicy("srpt", model, blend=True, blend_fixed=bad)
    with pytest.raises(ValueError):
        RequestPolicy("srpt", model, blend=False, blend_fixed=[0])
