"""The request policy with a second neighbour model for the mask vector."""

import numpy as np
import pytest

from flux_policy.policy import RequestPolicy


class _Model:
    """Remaining steps = the first component of the request's vector, minus 10 per finished block."""

    prompts = object()

    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def expected_remaining_steps(self, st):
        self.calls.append((self.name, st.blocks_done, float(st.emb[0]), st.prompt_prior))
        return float(st.emb[0]) - 10.0 * st.blocks_done


def _policy(**kw):
    calls = []
    return RequestPolicy("srpt", _Model("token", calls), model_mask=_Model("mask", calls), **kw), calls


def test_the_request_is_ranked_by_the_mask_model_once_its_vector_is_there():
    policy, calls = _policy()
    policy.admit("r", 12, np.array([300.0, 1.0], np.float32))
    assert policy.updates() == {"r": 300.0}
    policy.states["r"].prompt_prior = 123.0                 # what the token model caches for the request
    policy.mask_vector("r", np.array([80.0, 2.0], np.float16))
    assert policy.base["r"] == 80.0
    assert calls[-1] == ("mask", 0, 80.0, None)             # the cached prior of the other vector is dropped
    assert policy.states["r"].emb.dtype == np.float32
    policy.block_progress("r", 3)                           # forwards spent in the open block count as before
    assert policy.base["r"] == 77.0
    policy.block_done("r", 9, {})
    assert policy.base["r"] == 70.0 and calls[-1][:2] == ("mask", 1)
    assert policy.updates() == {"r": 70.0}
    assert [name for name, *_ in calls] == ["token", "mask", "mask"]    # one retrieval per block boundary


def test_the_vector_is_taken_once_and_only_for_live_requests():
    policy, calls = _policy()
    policy.admit("r", 12, np.array([300.0], np.float32))
    policy.mask_vector("r", np.array([80.0], np.float32))
    policy.mask_vector("r", np.array([5.0], np.float32))      # a second report changes nothing
    assert policy.base["r"] == 80.0
    policy.mask_vector("gone", np.array([5.0], np.float32))   # a request that has left
    assert "gone" not in policy.base
    policy.finish("r", completed=True)
    assert not policy.masked and not policy.admit_emb and not policy.states and not policy.memo


def test_other_requests_keep_the_admission_model():
    policy, calls = _policy()
    policy.admit("a", 12, np.array([300.0], np.float32))
    policy.admit("b", 12, np.array([200.0], np.float32))
    policy.mask_vector("a", np.array([150.0], np.float32))
    policy.block_done("b", 4, {})
    assert policy.base == {"a": 150.0, "b": 190.0}
    assert ("token", 1, 200.0, None) in calls


def test_without_a_mask_model_the_event_is_ignored():
    calls = []
    policy = RequestPolicy("srpt", _Model("token", calls))
    policy.admit("r", 12, np.array([300.0], np.float32))
    policy.mask_vector("r", np.array([80.0], np.float32))
    assert policy.base["r"] == 300.0 and not policy.masked


def test_the_mask_model_needs_srpt_and_vectors():
    calls = []
    with pytest.raises(ValueError):
        RequestPolicy("fcfs", model_mask=_Model("mask", calls))
    bare = _Model("mask", calls)
    bare.prompts = None
    with pytest.raises(ValueError):
        RequestPolicy("srpt", _Model("token", calls), model_mask=bare)


def test_the_growing_prior_keeps_admission_vectors():
    """With --policy-prior grow the retrieval base is one of admission vectors: a finished request joins it
    with the vector it was admitted with, not with its mask vector, and a refit of the base no longer
    moves a request that is ranked by the mask model."""
    added = []

    class _Grow:
        version = 0

        def predict(self, emb):
            return float(emb[0]) + 1.0

        def predict_many(self, embs):
            return np.array([float(e[0]) + 1000.0 for e in embs])

        def add(self, emb, total):
            added.append((float(emb[0]), total))

    policy, calls = _policy()
    policy.grow, policy.grow_version = _Grow(), 0
    policy.admit("a", 12, np.array([300.0], np.float32))
    policy.admit("b", 12, np.array([200.0], np.float32))
    assert policy.base == {"a": 301.0, "b": 201.0}
    policy.mask_vector("a", np.array([80.0], np.float32))
    assert policy.base["a"] == 80.0
    policy.grow.version = 1                                  # the base was refitted
    policy.updates()
    assert policy.base == {"a": 80.0, "b": 1200.0}
    policy.block_done("a", 7, {})
    policy.finish("a", completed=True)
    assert added == [(300.0, 7.0)]


def test_profile_vector_reads_the_kind_and_the_layer(tmp_path):
    import json

    from flux_policy.policy import profile_vector

    path = tmp_path / "p.npz"
    np.savez(path, meta=np.array(json.dumps({"emb": "mask", "emb_layer": 12})))
    assert profile_vector(str(path)) == ("mask", 12)
    np.savez(path, meta=np.array(json.dumps({"emb_layer": 0})))       # profiles written before the option
    assert profile_vector(str(path)) == ("prompt", 0)
