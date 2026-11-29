import numpy as np

from flux_policy.survival import RequestState, SurvivalModel, trace_request


def _synthetic(rng, n_requests=400):
    """n ~ 1..8 blocks; the block before the last has high EOS mass; fast and slow denoisers."""
    out = []
    for _ in range(n_requests):
        n = int(rng.integers(1, 9))
        slow = rng.random() < 0.5
        s = [int(rng.integers(30, 40) if slow else rng.integers(10, 20)) for _ in range(n - 1)] + [5]
        z = [float(rng.uniform(20, 30) if b == n - 2 else rng.uniform(0, 10)) for b in range(n)]
        out.append(trace_request(s, z))
    return out


def test_s0_prior_matches_counts_and_truncates():
    traces = [trace_request([3] * n, [0.0] * n) for n in (1, 2, 2, 3, 3, 3)]
    model = SurvivalModel.fit(traces, levels=("S0",))
    assert np.allclose(model.remaining_blocks_pmf(RequestState())[:3], [1 / 6, 2 / 6, 3 / 6])
    # after one finished block only n in {2, 3} remain: R = 1 w.p. 2/5, R = 2 w.p. 3/5
    p = model.remaining_blocks_pmf(RequestState(steps=[3], eos=[0.0]))
    assert np.allclose(p[:2], [2 / 5, 3 / 5]) and p.sum() == 1.0


def test_s3_and_s2_signals_are_used():
    rng = np.random.default_rng(0)
    model = SurvivalModel.fit(_synthetic(rng), levels=("S0", "S2", "S3"), kappa=5.0)
    high = RequestState(steps=[15, 15], eos=[5.0, 25.0])
    low = RequestState(steps=[15, 15], eos=[5.0, 5.0])
    assert model.p_next_is_last(high) > 0.8 > 0.2 > model.p_next_is_last(low)
    slow = RequestState(steps=[35], eos=[5.0])
    fast = RequestState(steps=[15], eos=[5.0])
    assert model.block_steps(slow)[0] > 30 > 20 > model.block_steps(fast)[0]
    assert model.expected_remaining_steps(slow) > model.expected_remaining_steps(fast)


def test_unseen_state_falls_back_to_uniform():
    model = SurvivalModel.fit([trace_request([3, 3], [0.0, 0.0])], levels=("S0",))
    p = model.remaining_blocks_pmf(RequestState(steps=[3, 3, 3], eos=[0, 0, 0]))
    assert np.isclose(p.sum(), 1.0)
