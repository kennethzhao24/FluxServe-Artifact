"""--prefill-batch: new requests wait in the paged scheduler adapter and go to the native scheduler together, once
enough wait, the oldest has waited long enough, or rows are free. A stub adapter (no native scheduler). CPU only."""

import pytest

from fluxserve.backend.engine import scheduler_adapter as sa
from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter


class _Req:
    def __init__(self, rid):
        self.rid = rid


def _adapter(n=4, wait_ms=200.0, rows=2, residents=()):
    a = object.__new__(PagedSchedulerAdapter)
    a.memory_admission = False
    a.prefill_batch = n
    a.prefill_batch_wait_s = wait_ms / 1000.0
    a._batch = {}
    a._active = set(residents)
    a.max_batch_size = rows
    a.prefill_batch_counts = {"batches": 0, "released": 0}
    a.submitted, a.released = [], []

    def submit_native(reqs):
        a.submitted.append([r.rid for r in reqs])
        a._active.update(r.rid for r in reqs)

    a._submit_native = submit_native
    a._released = lambda reqs: a.released.append([r.rid for r in reqs])
    return a


@pytest.fixture
def clock(monkeypatch):
    t = {"now": 100.0}
    monkeypatch.setattr(sa.time, "monotonic", lambda: t["now"])
    return t


def test_free_rows_release_a_new_request_at_once(clock):
    a = _adapter(residents=["r0"])                          # one resident, two rows
    a.submit([_Req("a")])
    assert a.submitted == []                                # waits for the next plan
    assert a._release_batch() and a.submitted == [["a"]]
    assert a.released == [["a"]]                            # its priority goes out with it


def test_full_rows_hold_new_requests_until_enough_wait(clock):
    a = _adapter(n=3, residents=["r0", "r1"])
    a.submit([_Req("a")])
    a.submit([_Req("b")])
    assert a._release_batch() == [] and a.submitted == []
    a.submit([_Req("c")])
    assert [r.rid for r in a._release_batch()] == ["a", "b", "c"]
    assert a.submitted == [["a", "b", "c"]] and a.prefill_batch_counts == {"batches": 1, "released": 3}


def test_the_oldest_request_waits_at_most_the_wait(clock):
    a = _adapter(n=8, wait_ms=200.0, residents=["r0", "r1"])
    a.submit([_Req("a")])
    clock["now"] += 0.1
    a.submit([_Req("b")])
    assert a._release_batch() == []
    clock["now"] += 0.11                                    # a has waited 210 ms
    assert [r.rid for r in a._release_batch()] == ["a", "b"]


def test_an_aborted_request_leaves_the_batch(clock):
    a = _adapter(n=2, residents=["r0", "r1"])
    a.submit([_Req("a")])
    a.abort("a")
    assert a._batch == {}
    a.submit([_Req("b")])
    assert a._release_batch() == []                         # one waiting of two
