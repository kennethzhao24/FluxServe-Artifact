"""--preempt-recompute: the gate that sends a dropped request back to the native scheduler
(``PagedSchedulerAdapter._release_held``) and the order it comes back in, on a stub native scheduler.

The gate counts the device pool less the residents' pages, as the memory admission does, not the allocator's free
pages: those leave out the pages the prefix tree keeps from finished requests, which an allocation evicts, so a
preempted request would wait until the server is nearly empty. A requeued request keeps its place in arrival order,
which the native scheduler uses to break ties between equal priorities."""

import test_kv_admission_memory as tka
from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter

L = tka.L


class Native(tka.FakeNative):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.seqs = []

    def submit_requests(self, specs):
        super().submit_requests(specs)
        self.seqs.extend((s.request_id, s.arrival_seq) for s in specs)


def _adapter(pool, free, active):
    a = PagedSchedulerAdapter(max_batch_size=4, max_scheduled_tokens=4096, page_size=L, num_device_pages=64,
                              max_model_len=4096, max_resident_requests=16, decode_with_prefill=True,
                              full_prompt_prefill=True, preempt_recompute=True)
    a._scheduler, a._pool_pages = Native(free=free, active=active), pool
    return a


def test_the_gate_counts_the_pool_less_the_residents_not_the_allocators_free_pages():
    # 8 residents hold 40 pages of 70; the tree keeps 24 pages of finished requests, so the allocator has 6 free.
    a = _adapter(pool=70, free=6, active=40)
    a._active.update(f"r{i}" for i in range(8))
    a.requeue(tka._req("d0", 3 * L))                       # 3 pages of tokens, its block and its reserve: 5
    assert [r.rid for r in a._release_held()] == ["d0"]   # 70 - 40 = 30 >= 5 + 8 (the allocator's 6 would hold it)


def test_a_released_request_counts_its_prefill_until_it_is_scheduled():
    a = _adapter(pool=58, free=58, active=40)
    a._active.update(f"r{i}" for i in range(8))
    a.requeue(tka._req("d0", 3 * L))
    assert [r.rid for r in a._release_held()] == ["d0"]   # 18 >= 5 + 8
    a.requeue(tka._req("d1", 3 * L))
    assert a._release_held() == []                        # 18 - 5 (d0's prefill) < 5 + 9
    a._note_prefill(tka._plan(prefill=[("d0", 0, 3 * L)]))  # d0's prefill is scheduled: its pages are the residents'
    a._scheduler.active = 45
    assert a._release_held() == []                        # 58 - 45 = 13 < 5 + 9
    a._scheduler.active = 40
    assert [r.rid for r in a._release_held()] == ["d1"]   # 18 >= 5 + 9


def test_a_requeued_request_keeps_its_arrival_order():
    a = _adapter(pool=100, free=100, active=0)
    a.submit([tka._req("a", L), tka._req("b", L)])
    first = dict(a._scheduler.seqs)
    assert first["a"] < first["b"]
    a._scheduler.tokens["a"] = -1                          # the native scheduler dropped a
    assert a.take_dropped() == ["a"]
    a.requeue(tka._req("a", L))
    a.submit([tka._req("c", L)])
    assert [r.rid for r in a._release_held()] == ["a"]
    assert a._scheduler.seqs[-1] == ("a", first["a"])     # still before b, which arrived after it


def test_requeued_requests_are_released_before_new_ones_in_a_plan():
    a = _adapter(pool=100, free=100, active=0)
    a.memory_admission = True
    a.submit([tka._req("n", L)])                           # held by the memory gate until the plan
    a.requeue(tka._req("p", L))
    a._scheduler.next_execution_plan = lambda: tka._plan()
    a._scheduler.drain_kv_events = lambda: []
    a.next_plan()
    assert [rid for rid, _ in a._scheduler.seqs] == ["p", "n"]


def test_a_batch_that_fails_validation_leaves_nothing_active():
    a = _adapter(pool=100, free=100, active=0)
    a.max_model_len = 2 * L
    try:
        a.submit([tka._req("ok", L), tka._req("long", 3 * L)])
    except ValueError:
        pass
    assert not a._active and a._scheduler.specs == []
    assert a.take_dropped() == []


def test_predictive_admission_sees_an_unaligned_prompt_as_fresh_until_its_first_commit():
    from fluxserve.backend.engine.scheduler_adapter import PolicySchedulerAdapter
    from flux_policy.policy import RequestPolicy

    a = PolicySchedulerAdapter(max_batch_size=4, max_scheduled_tokens=4096, page_size=L, num_device_pages=64,
                               max_model_len=4096, max_resident_requests=16, decode_with_prefill=True,
                               policy=RequestPolicy("fcfs"),
                               admission={"pool": 64, "margin": 0, "eps": 0.5, "block": L, "page": L,
                                          "max_residents": 16})
    a._scheduler, a._pool_pages = Native(free=63, active=0), 63
    flags = []
    footprint = a._footprint
    a._footprint = lambda rid, tokens, req, fresh: (flags.append((rid, tokens, fresh)), footprint(rid, tokens, req, fresh))[1]
    req = tka._req("u", 2 * L + 5)                  # LLaDA prefills its block-aligned floor, 2 * L
    a.submit([req])
    a._admit_predictive()                           # admitted
    a._scheduler.tokens["u"] = 2 * L + 5            # the native size: the whole prompt
    flags.clear()
    a._admit_predictive()
    assert flags == [("u", 2 * L + 5, True)]        # nothing committed yet: fresh
    a._scheduler.tokens["u"] = 3 * L + 5
    flags.clear()
    a._admit_predictive()
    assert flags == [("u", 3 * L + 5, False)]
