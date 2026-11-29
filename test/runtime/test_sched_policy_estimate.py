"""--policy-estimate: the neighbours' remaining forwards as a distribution, and its
Gittins index (SageSched's rule, arXiv 2603.07917) or its tail-inflated mean (TIE, arXiv 2604.00499) as the priority
instead of its mean."""

import numpy as np
import pytest

from flux_policy.neighbors import (FEATURES, PROMPT_FEATURE, NeighborModel, cvar_score,
                                                    gittins_of_samples)
from flux_policy.policy import RequestPolicy
from flux_policy.survival import RequestState
from test_sched_neighbors import _varied


def test_the_gittins_index_of_a_point_mass_is_its_value():
    assert gittins_of_samples([7.0, 7.0, 7.0]) == pytest.approx(7.0)


def test_a_request_likely_to_end_soon_goes_first_though_its_mean_is_longer():
    # half of its neighbours end after 1 forward, half after 10: mean 5.5, index min(1 / 0.5, 5.5 / 1) = 2
    bimodal = gittins_of_samples([1.0, 10.0])
    assert bimodal == pytest.approx(2.0)
    assert bimodal < gittins_of_samples([4.0]) < np.mean([1.0, 10.0])


def test_weights_count_as_probabilities():
    # 0.9 at 1 forward, 0.1 at 100: E[min(X, 1)] / P(X <= 1) = 1 / 0.9
    assert gittins_of_samples([100.0, 1.0], [0.1, 0.9]) == pytest.approx(1.0 / 0.9)
    assert gittins_of_samples([1.0, 100.0], [2.0, 2.0]) == pytest.approx(gittins_of_samples([1.0, 100.0]))


def test_cvar_inflates_the_mean_by_the_upper_tail():
    x = np.arange(1.0, 11.0)                      # mean 5.5, the upper 10% is the value 10
    assert cvar_score(x, beta=0.3) == pytest.approx(5.5 + 0.3 * 10.0)
    assert cvar_score([3.0, 3.0], beta=0.5) == pytest.approx(3.0 * 1.5)
    # a weight straddling the tail's edge counts in part: 0.95 at 1, 0.05 at 21 -> CVaR_0.9 = (0.05 * 21 + 0.05 * 1) / 0.1
    assert cvar_score([1.0, 21.0], [0.95, 0.05], beta=1.0) == pytest.approx(0.95 + 0.05 * 21 + 11.0)


def _model(seed=7):
    return NeighborModel.fit(_varied(np.random.default_rng(seed)), k=20, features=FEATURES + (PROMPT_FEATURE,),
                             prompt_k=10)


def _state(t, b):
    return RequestState(steps=list(t["s"][:b]), feats=list(t["f"][:b]), prompt_tokens=100, emb=t["emb"])


def test_the_samples_are_the_distribution_whose_mean_is_the_estimate():
    model = _model()
    long_t = next(x for x in model.traces if len(x["s"]) >= 8)
    waiting = RequestState(emb=long_t["emb"])
    vals, w = model.remaining_samples(waiting)
    assert len(vals) == 10 and w.sum() == pytest.approx(1.0)
    assert np.sum(w * vals) == pytest.approx(model.expected_remaining_steps(waiting))       # b = 0: the prompt prior
    for b in (2, 5):                                                                         # retrieval alone
        vals, w = model.remaining_samples(_state(long_t, b))
        assert len(vals) == 20 and np.sum(w * vals) == pytest.approx(model.expected_remaining_steps(_state(long_t, b)))
    model.blend_weights = [0.2, 0.4, 0.4, 0.5, 0.5, 0.6]                                    # the blend: a mixture
    for b in (2, 5):
        st = _state(long_t, b)
        vals, w = model.remaining_samples(st)
        assert len(vals) == 30 and w.sum() == pytest.approx(1.0)
        wb = model.blend_weights[b - 1]
        assert w[:10].sum() == pytest.approx(1 - wb) and w[10:].sum() == pytest.approx(wb)
        # the mean of the mixture is the blend, up to the prior's samples being clipped at 1 one by one
        assert np.sum(w * vals) >= model.expected_remaining_steps(st) - 1e-9


def test_the_policy_ranks_by_the_chosen_estimate_and_keeps_the_mean_by_default():
    model = _model()
    t = next(x for x in model.traces if len(x["s"]) >= 8)
    mean = RequestPolicy("srpt", model)
    git = RequestPolicy("srpt", model, estimate="gittins")
    cv = RequestPolicy("srpt", model, estimate="cvar", estimate_beta=0.5)
    for p in (mean, git, cv):
        p.admit("r", 100, t["emb"])
        p.block_done("r", t["s"][0], t["f"][0])
    st = mean.states["r"]
    vals, w = model.remaining_samples(st)
    assert mean.base["r"] == pytest.approx(model.expected_remaining_steps(st))
    assert git.base["r"] == pytest.approx(gittins_of_samples(vals, w))
    assert cv.base["r"] == pytest.approx(cvar_score(vals, w, beta=0.5))
    assert git.base["r"] <= mean.base["r"] + 1e-9 <= cv.base["r"] + 1e-9                  # index <= mean <= tail mean


def test_the_estimate_needs_srpt_with_a_profile():
    model = _model()
    with pytest.raises(ValueError):
        RequestPolicy("srpt", model, estimate="median")
    with pytest.raises(ValueError):
        RequestPolicy("fcfs", model, estimate="gittins")
    with pytest.raises(ValueError):
        RequestPolicy("srpt", model, estimate="gittins", prior_table={"r": 3.0})


def test_cli_accepts_the_estimate():
    from fluxserve.cli.app import build_parser

    args = build_parser().parse_args(["launch", "--model", "m", "--request-policy", "srpt", "--policy-estimate",
                                      "gittins"])
    assert args.policy_estimate == "gittins" and args.policy_estimate_beta == 0.3
    assert build_parser().parse_args(["launch", "--model", "m"]).policy_estimate == "mean"
