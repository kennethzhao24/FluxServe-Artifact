"""First step first and the factor on unmasked estimates (srpt with a mask profile), on Diffusion-Gemma's profiles:
a request in a plan runs its first denoising step before every other request and is then ranked by its mask vector;
the factor makes an admission estimate pass a mask estimate only when it is that many times smaller. CPU only."""

import os

import numpy as np
import pytest

from flux_policy.policy import FIRST_BLOCK, RequestPolicy, load_profile, parse_row_contention

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILES = os.path.join(HERE, "..", "..", "flux-scheduler", "profiles")
PROMPT = os.path.join(PROFILES, "profile_gemma_c2k_fi8_c854.npz")
MASK = os.path.join(PROFILES, "profile_gemma_c2k_fi8_c854_mask.npz")

pytestmark = pytest.mark.skipif(not (os.path.exists(PROMPT) and os.path.exists(MASK)),
                                reason="Diffusion-Gemma's 854 profiles are not in this checkout")


@pytest.fixture(scope="module")
def models():
    return load_profile(PROMPT), load_profile(MASK)


@pytest.fixture(scope="module")
def vectors():
    prompt = np.load(PROMPT, allow_pickle=False)["emb"].astype(np.float32)
    mask = np.load(MASK, allow_pickle=False)["emb"].astype(np.float32)
    return prompt, mask


def _policy(models, **kw):
    model, model_mask = models
    clock = {"t": 0.0}
    policy = RequestPolicy("srpt", model, model_mask=model_mask, blend=True, boost_step_ms=2.774,
                           prefill_cost=(0.008026, 0.000105), context_cost=0.04959, block_tokens=256,
                           clock=lambda: clock["t"], **kw)
    return policy


def _admit(policy, rid, emb):
    policy.admit(rid, 100, emb=emb, prefill=(100, 0), prior=policy.admission_prior(emb))


def test_a_started_request_runs_its_first_step_first_and_is_then_ranked_by_its_mask_vector(models, vectors):
    prompt, mask = vectors
    plain = _policy(models)
    fsf = _policy(models, first_step_first=True)
    for p in (plain, fsf):
        _admit(p, "a", prompt[0])
        _admit(p, "b", prompt[1])
    first = fsf.updates()
    assert first["a"] == pytest.approx(plain.updates()["a"])      # admission estimate until it is in a plan
    fsf.started("a")
    plain.started("a")
    sent = fsf.updates()
    assert sent["a"] == FIRST_BLOCK                               # its first denoising step before anything else
    assert "b" not in sent or sent["b"] != FIRST_BLOCK            # a request not in a plan keeps its estimate
    fsf.mask_vector("a", mask[0])
    plain.mask_vector("a", mask[0])
    after = fsf.updates()["a"]
    assert after != FIRST_BLOCK and np.isfinite(after)
    assert after == pytest.approx(plain.updates()["a"])           # then the mask vector's rank, as without the option
    fsf.finish("a")
    assert "a" not in fsf.probing


def test_the_row_contention_does_not_reprice_a_request_waiting_for_its_first_step(models, vectors):
    prompt, _ = vectors
    fsf = _policy(models, first_step_first=True, row_contention=parse_row_contention("0.9,5", 32))
    _admit(fsf, "a", prompt[0])
    _admit(fsf, "b", prompt[1])
    fsf.started("a")
    fsf.updates()
    clock_plans = 0
    for rows in (32, 32, 32, 2, 2, 2):                            # w moves: every priority is priced again
        clock_plans += fsf.observe_plan(rows)
    assert fsf.base["a"] == FIRST_BLOCK
    assert fsf.base["b"] != FIRST_BLOCK


def test_the_factor_scales_an_estimate_until_its_mask_vector_arrives(models, vectors):
    prompt, mask = vectors
    plain = _policy(models)
    scaled = _policy(models, unmasked_factor=1.5)
    for p in (plain, scaled):
        _admit(p, "a", prompt[2])
        p.started("a")                                            # the prefill term is gone: the decode estimate only
    assert scaled.updates()["a"] == pytest.approx(1.5 * plain.updates()["a"])
    for p in (plain, scaled):
        p.mask_vector("a", mask[2])
    assert scaled.updates()["a"] == pytest.approx(plain.updates()["a"])


def test_the_options_need_srpt_with_a_mask_profile(models):
    model, _ = models
    with pytest.raises(ValueError):
        RequestPolicy("srpt", model, first_step_first=True)
    with pytest.raises(ValueError):
        RequestPolicy("srpt", model, unmasked_factor=2.0)
    with pytest.raises(ValueError):
        _policy(models, unmasked_factor=0.5)
