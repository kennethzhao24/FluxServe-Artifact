"""--kv-admission memory and the spf request policy.

At R = 1024 the native scheduler admits a request as soon as the pages of its first chunk are free, schedules new
prefills before running decodes, retracts only when no row at all can be scheduled, and loads a retracted request
back after every new one. Under long prompts new prefills then take the pages each retraction frees, and the host
tier fills. With ``--kv-admission memory`` a new request waits in the adapter, in arrival order or the request
policy's, until the device pool, less the residents' pages and the prefill that released requests have not yet
scheduled, covers its prefill, its first block and one page per resident's next block, and while no retracted request
waits in the host tier. ``spf`` ranks a request by its prompt's length alone. The gate counts the pool,
not the allocator's free pages (the tree keeps finished requests' pages), and the prefill counted
from the plans' chunks, not the native token size (the whole prompt from submission on)."""

from types import SimpleNamespace

import pytest

import test_kv_host_tier as tkh
import test_prefix_cache as tpc
from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter, PolicySchedulerAdapter
from flux_policy.policy import RequestPolicy

L = tpc.L


class GatedServer(tkh.HostTierServer):
    """``HostTierServer`` whose adapter may have --kv-admission memory; each plan's release is recorded as
    (requests retracted before it, requests it released), with the gate's state after it (``memory_record``)."""

    def __init__(self, *, memory=True, host_pages=256, batch=4, resident=4, device_pages=24, max_scheduled_tokens=4096,
                 **kw):
        super().__init__(host_pages=host_pages, batch=batch, resident=resident, device_pages=device_pages,
                         max_scheduled_tokens=max_scheduled_tokens, **kw)
        self.adapter = PagedSchedulerAdapter(max_batch_size=batch, max_scheduled_tokens=max_scheduled_tokens,
                                             page_size=L, num_device_pages=device_pages, max_model_len=4096,
                                             max_resident_requests=resident, decode_with_prefill=True,
                                             num_host_pages=host_pages, memory_admission=memory)
        hook = self.adapter.on_first_plan
        self.adapter.on_first_plan = lambda rid, cached: (self.first_cached.__setitem__(rid, cached),
                                                          hook(rid, cached))
        self.releases = []
        self.waiting = []                      # requests in the native scheduler's queue after each release
        release = self.adapter._release_new

        self.records = []

        def watch():
            retracted = int(self.adapter._scheduler.retracted_size())
            out = release()
            self.releases.append((retracted, len(out)))
            self.records.append(dict(self.adapter._memory_last))
            self.waiting.append(int(self.adapter._scheduler.waiting_size()))
            return out

        self.adapter._release_new = watch


def test_memory_admission_keeps_outputs_exact_and_the_pages_a_retracted_request_needs():
    # ten requests of 40 + 120 tokens (10 pages each at the end) at R = 16 on 24 pages: the residents outgrow the pool
    server = GatedServer(resident=16)
    requests = tkh._requests(10)
    server.submit(requests)
    assert server.adapter._scheduler.waiting_size() == 0          # nothing reaches the native scheduler at arrival
    server.run()
    for rid, (_, completion, _) in requests.items():
        assert server.states[rid].output_ids == completion, rid
    assert server.adapter.memory_counts["admitted"] == 10
    assert server.retracts > 0                                     # the residents' growth still retracts ...
    assert any(retracted for retracted, _ in server.releases)
    # ... and a release while a request is retracted leaves its return covered: what the gate counted free after the
    # released requests' pages and the reserve is not negative
    for (retracted, released), rec in zip(server.releases, server.records):
        if retracted and released:
            assert rec["reserved"] > 0 and rec["free"] >= 0, rec


def test_with_more_requests_than_the_pool_holds_native_admission_drops_requests_and_the_gate_finishes_all():
    # The same ten requests at R = 16 without the gate: new prefills take the pages that each retraction frees, and the
    # retracted requests come back last, each keeping its tail page on the device, until every request is retracted
    # and none fits back. The scheduler then drops a request that holds pages without running, instead of planning
    # nothing forever: the run ends, every request that was not dropped has its exact output, and the drops are
    # reported. With the gate the run ends exactly, with no drop.
    requests = tkh._requests(10)
    native = GatedServer(memory=False, resident=16)
    native.submit(requests)
    native.run(allow_drops=True)
    assert native.dropped
    for rid, (_, completion, _) in requests.items():
        if rid not in native.dropped:
            assert native.states[rid].output_ids == completion, rid
    gated = GatedServer(memory=True, resident=16)
    gated.submit(requests)
    gated.run()
    for rid, (_, completion, _) in requests.items():
        assert gated.states[rid].output_ids == completion, rid
    assert not gated.dropped


def _more(n, prompt, completion, seed, prefix):
    # completions above the harness's special ids (MASK 9, EOS 2), as tkh._requests
    return {f"{prefix}{i}": (tpc._tokens(seed + i, prompt), [500 + 37 * i + j for j in range(completion)], 4096)
            for i in range(n)}


def test_pages_the_tree_keeps_from_finished_requests_do_not_hold_new_ones():
    # Two requests of 40 + 120 tokens finish; the native tree keeps their 20 pages (FinishEvent inserts them, the
    # prefix cache off), so the allocator has 3 free pages of 23. An earlier version counted those 3 and released one
    # request at a time (a stress check: one resident for 1,700 plans); the pool less the residents' pages is 23.
    server = GatedServer(resident=16)
    server.submit(tkh._requests(2))
    server.run()
    a = server.adapter
    assert a._scheduler.available_kv_pages() < 8 and a._scheduler.active_kv_pages() == 0
    seen = len(server.releases)
    more = _more(3, 40, 8, 20, "n")
    server.submit(more)
    server.run()
    assert max(released for _, released in server.releases[seen:]) == 3       # 4 pages each: all three at once
    for rid, (_, completion, _) in more.items():
        assert server.states[rid].output_ids == completion, rid


def test_released_requests_count_the_prefill_they_have_not_scheduled():
    # Six prompts of 96 tokens (6 pages, 8 with the first block and its reserve) on 23 pages, in chunks of 32 tokens.
    # The native token size is the whole prompt at once, so an earlier version counted nothing for released requests and
    # released more at each plan while the first chunks ran (a capacity run: 996 of 1,000 at once); from the
    # chunks the gate keeps at most two in the native queue, and the outputs stay exact.
    server = GatedServer(resident=16, max_scheduled_tokens=32)
    requests = _more(6, 96, 16, 30, "p")
    server.submit(requests)
    server.run()
    for rid, (_, completion, _) in requests.items():
        assert server.states[rid].output_ids == completion, rid
    assert max(server.waiting) <= 2
    assert server.adapter.memory_counts["admitted"] == 6


class FakeNative:
    """The native scheduler's calls that the release makes."""

    def __init__(self, free=100, retracted=0, active=0, returning=0):
        self.free, self.retracted, self.active, self.returning = free, retracted, active, returning
        self.tokens, self.specs, self.events, self.reported = {}, [], [], set()

    def retracted_size(self):
        return self.retracted

    def take_dropped(self):
        out = [rid for rid, tokens in self.tokens.items() if tokens < 0 and rid not in self.reported]
        self.reported.update(out)
        return out

    def available_kv_pages(self):
        return self.free

    def active_kv_pages(self):
        return self.active

    def held_kv_pages(self):
        return self.active

    def retracted_return_pages(self):
        return self.returning

    def get_request_token_size(self, rid):
        return self.tokens.get(rid, 0)

    def submit_requests(self, specs):
        self.specs.extend(s.request_id for s in specs)

    def advance(self, event):
        self.events.append(event)


def _adapter(cls=PagedSchedulerAdapter, resident=8, memory=True, **kw):
    a = cls(max_batch_size=4, max_scheduled_tokens=4096, page_size=L, num_device_pages=64, max_model_len=4096,
            max_resident_requests=resident, decode_with_prefill=True, num_host_pages=64, memory_admission=memory,
            **kw)
    a._scheduler, a._pool_pages = FakeNative(), 100
    return a


class _Op:
    """A plan's forward op: prefill rows (rid, prefix, tokens) first, then decode rows."""

    def __init__(self, prefill=(), decode=()):
        self.request_ids = [r for r, _, _ in prefill] + list(decode)
        self.extend_prefix_lens = [p for _, p, _ in prefill]
        self.input_lengths = [n for _, _, n in prefill] + [L] * len(decode)
        self._n = len(prefill)

    def num_extends(self):
        return self._n


def _plan(**kw):
    return SimpleNamespace(forward=[_Op(**kw)])


def _req(rid, n):
    return RequestState(rid=rid, input_ids=list(range(1, n + 1)), max_new_tokens=64)


def test_admission_pages_are_the_aligned_prefill_the_first_block_and_its_reserve():
    a = _adapter()
    assert a.admission_pages(_req("x", 40)) == 32 // L + 2          # LLaDA prefills the block-aligned floor
    assert a.admission_pages(_req("y", 100)) == 96 // L + 2


def test_new_requests_wait_while_the_pool_does_not_cover_a_retracted_requests_return():
    a = _adapter()
    a._active.add("back")                                             # the retracted request is a resident
    a._scheduler.retracted, a._scheduler.returning = 1, 96            # its return needs 96 of the 100 pages
    a.submit([_req("a", 40)])                                         # 4 pages
    assert a._release_new() == [] and a._scheduler.specs == []
    assert a.memory_counts["held_retracted"] == 1 and a.memory_record()["reserved"] == 96   # 4 < 4 + 1
    a._scheduler.returning = 90                                       # 100 - 90 = 10 >= 4 + 1 (its next block)
    assert [r.rid for r in a._release_new()] == ["a"] and a._scheduler.specs == ["a"]


def test_release_in_arrival_order_while_the_pages_cover_the_prefill_the_first_block_and_each_resident():
    a = _adapter()
    a._pool_pages = 14
    a.submit([_req("a", 40), _req("b", 100), _req("c", 40)])         # 4, 8 and 4 pages
    # a: 14 >= 4; b: 10 >= 8 + 1 (a's next block); c: 2 < 4 + 2
    assert [r.rid for r in a._release_new()] == ["a", "b"]
    assert list(a._new) == ["c"] and a.memory_record()["held"] == 1


def test_the_first_request_that_does_not_fit_stops_the_round():
    a = _adapter()
    a._active.add("resident")
    a._pool_pages = 8
    a.submit([_req("big", 200), _req("small", 20)])                   # 14 pages, then 3
    assert a._release_new() == []                                     # no skipping past the head
    assert a.memory_counts["held_plans"] == 1


def test_with_nothing_resident_the_head_goes_even_if_the_pool_is_short():
    a = _adapter()
    a._pool_pages = 1
    a.submit([_req("big", 400), _req("next", 20)])
    assert [r.rid for r in a._release_new()] == ["big"]


def test_pages_that_released_requests_still_need_count_against_the_pool():
    a = _adapter()
    a._pool_pages = 12
    a.submit([_req("a", 100)])                                        # 8 pages
    assert [r.rid for r in a._release_new()] == ["a"]
    a.submit([_req("b", 40)])                                         # 4 pages
    assert a._release_new() == []                                     # not started: 12 - 8 = 4 < 4 + 1
    a._scheduler.tokens["a"] = 100                                    # the native token size: the whole prompt
    a._note_prefill(_plan(prefill=[("a", 0, 64)]))                    # its first chunk: 4 pages, 4 to come
    a._scheduler.active = 4
    assert a._release_new() == []                                     # 12 - 4 - 4 = 4 < 5
    assert a.memory_record()["pending"] == 4
    a._note_prefill(_plan(prefill=[("a", 64, 32)]))                   # its last chunk: nothing pending
    a._scheduler.active = 6
    assert [r.rid for r in a._release_new()] == ["b"]                 # 12 - 6 = 6 >= 4 + 1
    assert "a" not in a._filling and "b" in a._filling


def test_a_decode_row_ends_the_prefill_and_an_ended_request_leaves_the_count():
    a = _adapter()
    a.submit([_req("a", 100), _req("b", 100)])
    assert len(a._release_new()) == 2 and set(a._filling) == {"a", "b"}
    a._note_prefill(_plan(decode=["a"]))                              # a cached prefill: straight to decode
    assert set(a._filling) == {"b"}
    a.advance_forward(finished_ids=["b"])
    a._release_new()
    assert not a._filling and a.memory_record()["pending"] == 0


def test_the_tree_pages_of_finished_requests_count_as_free():
    a = _adapter()
    a._pool_pages, a._scheduler.free, a._scheduler.active = 20, 2, 0     # 18 pages kept by the tree
    a.submit([_req("x", 40), _req("y", 40), _req("z", 40)])           # 4 pages each
    assert [r.rid for r in a._release_new()] == ["x", "y", "z"]


def test_at_most_R_residents():
    a = _adapter(resident=2)
    a.submit([_req(f"r{i}", 20) for i in range(4)])
    assert [r.rid for r in a._release_new()] == ["r0", "r1"]
    assert a._release_new() == []
    a.advance_forward(finished_ids=["r0"])
    assert [r.rid for r in a._release_new()] == ["r2"]


def test_a_held_request_that_is_aborted_never_reaches_the_native_scheduler():
    a = _adapter()
    a.submit([_req("a", 40)])
    a.abort("a")
    assert a._release_new() == [] and a._scheduler.specs == [] and not a._new


def test_the_gate_is_off_by_default():
    a = _adapter(memory=False)
    a.submit([_req("a", 40)])
    assert a._scheduler.specs == ["a"] and a._release_new() == []


def test_the_policy_adapter_releases_in_the_policy_order_and_sends_the_priorities():
    a = _adapter(PolicySchedulerAdapter, policy=RequestPolicy("spf"))
    sent = []
    a.update_priorities = lambda p: sent.append(dict(p))
    a.submit([_req("x", 300), _req("y", 100), _req("z", 200)])
    assert a._scheduler.specs == []
    a.policy.updates()                                                # the plan sends them (to held requests: none)
    assert [r.rid for r in a._release_new()] == ["y", "z", "x"]
    assert sent[-1] == {"y": 100.0, "z": 200.0, "x": 300.0}


def test_a_resubmitted_held_request_is_admitted_to_the_policy_once():
    clock = {"t": 0.0}
    a = _adapter(PolicySchedulerAdapter, policy=RequestPolicy("spf", clock=lambda: clock["t"]))
    a.submit([_req("x", 50)])
    clock["t"] = 5.0
    a.submit([_req("x", 50)])
    assert a.policy.arrival["x"] == 0.0 and list(a._new) == ["x"]


def test_spf_ranks_by_the_prompt_alone_and_sends_once():
    policy = RequestPolicy("spf")
    policy.admit("a", 500)
    policy.admit("b", 20)
    assert policy.updates() == {"a": 500.0, "b": 20.0}
    policy.block_done("a", 10, {})
    policy.block_progress("b", 3)
    assert policy.updates() == {}
    policy.finish("a")
    assert "a" not in policy.base


def test_spf_takes_no_guard_and_no_work_terms():
    for kw in ({"boost": ("work", 1.0)}, {"prefill_cost": (0.01, 0.0)}, {"context_cost": 0.1}):
        with pytest.raises(ValueError):
            RequestPolicy("spf", **kw)


def test_cli_accepts_spf_and_memory_admission():
    from fluxserve.cli.app import build_parser

    args = build_parser().parse_args(["launch", "--model", "m", "--request-policy", "spf", "--kv-admission", "memory",
                                      "--kv-host-pages", "64", "--retract-by-priority"])
    assert (args.request_policy, args.kv_admission, args.kv_host_pages) == ("spf", "memory", 64)
    assert build_parser().parse_args(["launch", "--model", "m"]).kv_admission == "native"
