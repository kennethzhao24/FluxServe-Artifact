import numpy as np

from flux_policy.gittins import GittinsPolicy, gittins_index
from flux_policy.survival import RequestState, SurvivalModel, trace_request


def test_deterministic_remaining_reduces_to_srpt():
    for r in (1, 3, 7):
        pmf = np.zeros(10)
        pmf[r - 1] = 1.0
        g, d = gittins_index(pmf, mid=20.0, last=5.0)
        assert d == r and np.isclose(g, 1.0 / ((r - 1) * 20.0 + 5.0))


def test_mixture_prefers_short_branch_horizon():
    pmf = np.zeros(16)
    pmf[0], pmf[15] = 0.5, 0.5                  # finishes next block or runs 16 blocks
    g, d = gittins_index(pmf, mid=30.0, last=5.0)
    assert d == 1 and np.isclose(g, 0.5 / (0.5 * 5.0 + 0.5 * 30.0))
    # a job with the same mean remaining but no chance of finishing soon ranks lower
    det = np.zeros(16)
    det[7] = 1.0
    assert gittins_index(det, 30.0, 5.0)[0] < g


def test_policy_table_matches_direct_and_ranks():
    rng = np.random.default_rng(0)
    traces = []
    for _ in range(300):
        n = int(rng.integers(1, 9))
        traces.append(trace_request([int(rng.integers(10, 40))] * (n - 1) + [5],
                                    [float(rng.uniform(20, 30) if b == n - 2 else rng.uniform(0, 10)) for b in range(n)]))
    model = SurvivalModel.fit(traces)
    pol = GittinsPolicy(model)
    likely_last = RequestState(steps=[20, 20], eos=[5.0, 25.0])
    unlikely = RequestState(steps=[20, 20], eos=[5.0, 5.0])
    mid, last = model.block_steps(likely_last)
    assert np.isclose(pol.index(likely_last), gittins_index(model.remaining_blocks_pmf(likely_last), mid, last)[0])
    assert pol.rank([unlikely, likely_last]) == [1, 0]
