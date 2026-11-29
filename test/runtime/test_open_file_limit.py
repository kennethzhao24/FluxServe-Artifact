"""``fluxserve launch`` raises its soft limit of open files (cli/common.py, ``raise_open_file_limit``): a server holds a
socket per open request, and Docker's default soft limit (1,024) fails a burst of 1,000 requests at accept()."""

import resource

import pytest
from fluxserve.cli import common


@pytest.fixture
def limits(monkeypatch):
    state = {"soft": 1024, "hard": 524288, "set": []}
    monkeypatch.setattr(common.resource, "getrlimit", lambda _: (state["soft"], state["hard"]))

    def setrlimit(_, value):
        state["set"].append(value)
        state["soft"] = value[0]

    monkeypatch.setattr(common.resource, "setrlimit", setrlimit)
    return state


def test_a_low_soft_limit_is_raised_to_the_target(limits):
    common.raise_open_file_limit(65535)
    assert limits["set"] == [(65535, 524288)]


def test_the_target_is_capped_at_the_hard_limit(limits):
    limits["hard"] = 4096
    common.raise_open_file_limit(65535)
    assert limits["set"] == [(4096, 4096)]


def test_a_higher_or_unlimited_soft_limit_is_kept(limits):
    limits["soft"] = 100000
    common.raise_open_file_limit(65535)
    limits["soft"] = resource.RLIM_INFINITY
    common.raise_open_file_limit(65535)
    assert limits["set"] == []


def test_an_unlimited_hard_limit_takes_the_target(limits):
    limits["hard"] = resource.RLIM_INFINITY
    common.raise_open_file_limit(65535)
    assert limits["set"] == [(65535, resource.RLIM_INFINITY)]


def test_a_refused_raise_only_warns(limits, monkeypatch, caplog):
    def refuse(*_):
        raise ValueError("not allowed")

    monkeypatch.setattr(common.resource, "setrlimit", refuse)
    common.raise_open_file_limit(65535)
    assert "could not raise the open-file limit" in caplog.text


def test_launch_raises_the_limit_first(monkeypatch):
    """launch() raises the limit before it starts the workers or the server (they inherit it)."""
    from fluxserve.cli import launch as launch_mod

    calls = []
    monkeypatch.setattr(launch_mod, "reject_external_distributed_launch", lambda: calls.append("reject"))
    monkeypatch.setattr(launch_mod, "raise_open_file_limit", lambda: calls.append("raise"))
    monkeypatch.setattr(launch_mod, "normalize_attention_backend_args", lambda args: calls.append("normalize"))
    monkeypatch.setattr(launch_mod, "should_launch_local_workers", lambda tp: False)
    monkeypatch.setattr(launch_mod, "_serve_worker", lambda args: calls.append("serve"))
    launch_mod.launch(type("Args", (), {"tp_size": 1})())
    assert calls == ["reject", "raise", "normalize", "serve"]
