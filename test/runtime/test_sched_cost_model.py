import numpy as np

from flux_policy.cost_model import CellCostModel


def _synthetic_steps(rng, n_requests=200):
    """Steps generated from a known cell-cost model plus small noise."""
    w0, w_s, w_b, w_m, w_r = 6.0, [0.0, 0.3, 0.5, 0.6, 0.7, 0.8], 0.02, 0.001, 0.25
    steps, truth = [], []
    for _ in range(n_requests):
        m = int(rng.integers(20, 1400))
        rows = int(rng.integers(1, 9))
        per_block = rng.integers(2, 20, size=int(rng.integers(1, 12)))
        total = 0.0
        for b, n_steps in enumerate(per_block):
            for s in range(int(n_steps)):
                ms = w0 + w_s[min(s, len(w_s) - 1)] + w_b * b + w_m * m + w_r * (rows - 1)
                steps.append((s, b, m, rows, ms + rng.normal(0, 0.05)))
                total += ms
        truth.append((per_block, m, rows, total))
    return steps, truth, w_s


def test_fit_recovers_step_profile_and_request_cost():
    rng = np.random.default_rng(0)
    steps, truth, w_s = _synthetic_steps(rng)
    model = CellCostModel.fit(steps, max_step_bucket=6)
    assert np.allclose(model.w_s, w_s, atol=0.02)
    assert abs(model.w_b - 0.02) < 0.005 and abs(model.w_r - 0.25) < 0.01
    for per_block, m, rows, total in truth[:20]:
        pred = model.request_ms(per_block, m, rows=rows, include_prefill=False)
        assert abs(pred - total) / total < 0.01


def test_prefill_fit_and_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    steps, _, _ = _synthetic_steps(rng, n_requests=20)
    prefills = [(m, 12.0 + 0.03 * m) for m in range(10, 1000, 37)]
    model = CellCostModel.fit(steps, prefills=prefills, max_step_bucket=6)
    assert np.allclose(model.prefill, (12.0, 0.03), atol=1e-6)
    path = tmp_path / "cost.json"
    model.save(path)
    loaded = CellCostModel.load(path)
    assert loaded.request_ms([4, 3], 100) == model.request_ms([4, 3], 100)


def test_empty_activity_costs_only_prefill():
    model = CellCostModel(prefill=(10.0, 0.5))
    assert model.request_ms([], 4) == 12.0
