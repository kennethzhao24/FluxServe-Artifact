import numpy as np

from flux_policy.backend_cost import BackendCost


def test_plan_cost_counts_shrinking_rows():
    # f(rows) = 10 + rows ms on "a"; a plan with rows needing 1, 2 and 4 steps runs forwards with 3, 2, 1, 1 rows
    bc = BackendCost({"a": [0] + [10 + r for r in range(1, 9)]})
    assert np.isclose(bc.plan_ms([1, 2, 4], "a"), (10 + 3) + (10 + 2) + (10 + 1) + (10 + 1))
    assert bc.plan_ms([], "a") == 0.0


def test_from_forwards_interpolates_and_picks_cheaper_backend(tmp_path):
    fw = {"fa4": [(1, 10.0), (1, 12.0), (8, 30.0), (32, 44.0)],
          "flashinfer": [(1, 12.0), (8, 29.0), (32, 43.0)]}
    bc = BackendCost.from_forwards(fw, max_rows=32)
    assert np.isclose(bc.curves["fa4"][1], 11.0) and np.isclose(bc.curves["fa4"][20], 37.0)
    assert bc.best_backend([3]) == "fa4"                 # one row: FA4 cheaper
    assert bc.best_backend([3] * 32) == "flashinfer"     # full batch: flashinfer cheaper
    bc.save(tmp_path / "c.json")
    assert np.allclose(BackendCost.load(tmp_path / "c.json").curves["fa4"], bc.curves["fa4"])
