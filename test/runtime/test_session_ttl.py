"""--policy-session-ttl: Continuum's time-to-live for an agent session's KV during its tool call.

When a round that is not its session's last finishes, its session's prefix-cache pages are pinned on the device for the
time-to-live if the round's tool (this_func_call) took at most that long on average between the session's earlier
rounds. The session's next round ends the pin at its first plan; otherwise the deadline does, unless a round of the
session waits. The serving loop of ``test_prefix_cache.Server`` runs the native scheduler with a small device pool, so
that the pinned pages survive the pressure that evicts unpinned ones."""

import pytest

import test_prefix_cache as tpc
from fluxserve.backend.engine import scheduler_adapter
from fluxserve.backend.engine.scheduler_adapter import PolicySchedulerAdapter

L = tpc.L


def _native_pins():
    from flux_scheduler import Scheduler, SchedulerConfig

    return hasattr(Scheduler(SchedulerConfig()), "pin_prefix")


pytestmark = pytest.mark.skipif(not _native_pins(), reason="a flux_scheduler built without pin_prefix")


class TtlServer(tpc.Server):
    """``tpc.Server`` with Continuum's order (``--policy-session fcfs``) and ``session_ttl``; ``submit`` takes each
    round's session fields."""

    def __init__(self, *, session_ttl, device_pages=24, resident=2, batch=2, memory_admission=False):
        super().__init__(batch=batch, resident=resident, device_pages=device_pages)
        from flux_policy.policy import RequestPolicy

        self.adapter = PolicySchedulerAdapter(max_batch_size=batch, max_scheduled_tokens=4096, page_size=L,
                                              num_device_pages=device_pages, max_model_len=4096,
                                              max_resident_requests=resident, decode_with_prefill=True,
                                              enable_prefix_cache=True, policy=RequestPolicy("fcfs", session="fcfs"),
                                              session_ttl=session_ttl, memory_admission=memory_admission)
        hook = self.adapter.on_first_plan
        self.adapter.on_first_plan = lambda rid, cached: (self.first_cached.__setitem__(rid, cached),
                                                          hook(rid, cached))

    def submit(self, requests, sessions=None):
        sessions = sessions or {}
        for rid, (prompt, completion, max_new) in requests.items():
            self.states[rid] = tpc.RequestState(rid=rid, input_ids=list(prompt), max_new_tokens=max_new)
            self.states[rid].session = sessions.get(rid)
            self.target[rid] = list(prompt) + list(completion) + [tpc.EOS] * 4096
        self.adapter.submit(self.states[rid] for rid in requests)


def _fields(job, tool, last=False):
    return {"job_id": job, "is_last_step": last, "this_func_call": tool, "last_func_call": None}


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(scheduler_adapter.time, "monotonic", lambda: now[0])
    return now


def _history(server, rid):
    return server.states[rid].input_ids + server.states[rid].output_ids


def _rounds(ttl, clock):
    """s/r0 (pinned with a time-to-live), then y (unpinned) and x, whose pages need evictions, then s/r1."""
    server = TtlServer(session_ttl=ttl)
    server.submit({"s/r0": (tpc._tokens(1, 70), [500 + j for j in range(40)], 4096)},
                  {"s/r0": _fields("s", "view")})
    server.run()
    pinned = server.adapter._scheduler.pinned_prefixes()
    server.submit({"y/r0": (tpc._tokens(2, 70), [600 + j for j in range(40)], 4096)})
    server.run()
    server.submit({"x/r0": (tpc._tokens(3, 150), [700 + j for j in range(60)], 4096)})
    server.run()
    history = _history(server, "s/r0")
    server.submit({"s/r1": (history + tpc._tokens(4, 20), [800] * 5, 4096)}, {"s/r1": _fields("s", "view")})
    server.run()
    for rid, out in (("s/r1", [800] * 5), ("x/r0", [700 + j for j in range(60)])):
        assert server.states[rid].output_ids == out, rid
    return server, pinned, history


def test_a_pinned_session_keeps_its_pages_through_eviction_and_its_next_round_reuses_them(clock):
    server, pinned, history = _rounds(2.0, clock)
    assert pinned == 1 and server.adapter.ttl_counts["pins"] >= 1
    assert server.adapter.ttl_counts["reused"] == 1                  # s/r1's first plan ended the pin ...
    assert server.first_cached["s/r1"] >= len(history) // L * L - L  # ... after it hit all of s/r0's pages
    baseline, unpinned, _ = _rounds(0.0, clock)
    assert unpinned == 0
    assert baseline.first_cached["s/r1"] < server.first_cached["s/r1"]   # without the pin x evicted some of them


def test_a_pin_expires_at_its_deadline_without_a_waiting_round(clock):
    server = TtlServer(session_ttl=2.0)
    server.submit({"s/r0": (tpc._tokens(5, 40), [500 + j for j in range(20)], 4096)}, {"s/r0": _fields("s", "view")})
    server.run()
    assert server.adapter._scheduler.pinned_prefixes() == 1
    clock[0] += 1.0
    server.adapter.next_plan()
    assert server.adapter._scheduler.pinned_prefixes() == 1          # still inside its time-to-live
    clock[0] += 1.5
    server.adapter.next_plan()
    assert server.adapter._scheduler.pinned_prefixes() == 0 and server.adapter.ttl_counts["expired"] == 1


def test_no_pin_after_the_last_round_or_without_a_tool(clock):
    server = TtlServer(session_ttl=2.0)
    server.submit({"s/r0": (tpc._tokens(6, 40), [500] * 10, 4096), "t/r0": (tpc._tokens(7, 40), [501] * 10, 4096)},
                  {"s/r0": _fields("s", "view", last=True), "t/r0": _fields("t", None)})
    server.run()
    assert server.adapter._scheduler.pinned_prefixes() == 0 and server.adapter.ttl_counts["pins"] == 0


def test_a_tool_slower_than_the_time_to_live_is_not_pinned(clock):
    server = TtlServer(session_ttl=2.0)
    server.submit({"s/r0": (tpc._tokens(8, 40), [500] * 10, 4096)}, {"s/r0": _fields("s", "bash")})
    server.run()                                                     # bash unseen: pinned (Continuum's 0.0)
    assert server.adapter.ttl_counts["pins"] == 1
    clock[0] += 5.0                                                  # the tool call took 5 s
    history = _history(server, "s/r0")
    server.submit({"s/r1": (history + tpc._tokens(9, 10), [501] * 10, 4096)}, {"s/r1": _fields("s", "bash")})
    server.run()
    assert server.adapter.ttl_counts["reused"] == 1                  # the pin lasted until s/r1 came, being waited for
    assert server.adapter._ttl_tool_s == {"bash": [5.0]}
    assert server.adapter.ttl_counts["long_tool"] == 1 and server.adapter.ttl_counts["pins"] == 1
    assert server.adapter._scheduler.pinned_prefixes() == 0


def _two_pins(clock, **kwargs):
    """s/r0 pins 7 of the 24 pages, then t/r0, a second later, 13: 4 pages stay free."""
    server = TtlServer(session_ttl=10.0, **kwargs)
    server.submit({"s/r0": (tpc._tokens(20, 70), [500 + j for j in range(40)], 4096)}, {"s/r0": _fields("s", "view")})
    server.run()
    clock[0] += 1.0
    server.submit({"t/r0": (tpc._tokens(21, 150), [600 + j for j in range(60)], 4096)}, {"t/r0": _fields("t", "view")})
    server.run()
    assert server.adapter._scheduler.pinned_prefixes() == 2
    return server


@pytest.mark.parametrize("memory_admission", [False, True])
def test_with_nothing_running_the_latest_pin_gives_way_to_a_request_the_pool_cannot_take(clock, memory_admission):
    server = _two_pins(clock, memory_admission=memory_admission)
    server.submit({"x/r0": (tpc._tokens(22, 100), [700 + j for j in range(20)], 4096)})   # 7 pages for its prompt
    server.run()                                                     # without the rule: no plan while x waits
    assert server.states["x/r0"].output_ids == [700 + j for j in range(20)]
    assert server.adapter.ttl_counts["yielded"] == 1
    assert set(server.adapter._ttl_pins) == {"s"}                    # t's deadline was the later one
    assert server.adapter._scheduler.pinned_prefixes() == 1


def test_the_one_running_request_takes_a_pin_before_it_runs_out_of_pages(clock):
    server = _two_pins(clock)
    server.submit({"y/r0": (tpc._tokens(23, 20), [800 + j for j in range(90)], 4096)})    # outgrows the 4 pages
    server.run()
    assert server.states["y/r0"].output_ids == [800 + j for j in range(90)]
    assert server.adapter.ttl_counts["yielded"] == 1 and set(server.adapter._ttl_pins) == {"s"}


class _Running:
    """The native scheduler with ``decoding`` requests reported as running."""

    def __init__(self, native, decoding):
        self._native, self.decoding = native, decoding

    def decoding_size(self):
        return self.decoding

    def prefilling_size(self):
        return 0

    def __getattr__(self, name):
        return getattr(self._native, name)


def test_with_two_requests_running_the_pins_hold_however_short_the_pool(clock):
    server = _two_pins(clock)
    adapter = server.adapter
    adapter._scheduler = _Running(adapter._scheduler, decoding=2)
    adapter._free_pages = lambda: (0, 0)
    adapter.next_plan()
    assert adapter.ttl_counts["yielded"] == 0 and set(adapter._ttl_pins) == {"s", "t"}


def test_the_flag_needs_continuums_order_and_the_prefix_cache():
    from fluxserve.cli.launch import build_parser

    args = build_parser().parse_args(["launch", "--model", "m", "--policy-session-ttl", "2.0"])
    assert args.policy_session_ttl == 2.0
    assert build_parser().parse_args(["launch", "--model", "m"]).policy_session_ttl == 0.0
