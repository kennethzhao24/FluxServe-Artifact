"""The host tier of the KV cache (--kv-host-pages).

The native scheduler writes a request that the device pool cannot keep back to host pages and loads it back later
(without the tier it drops the request), and the engine runs those copies. The serving loop of
``test_prefix_cache.Server`` runs here with a model of the host pages next to its model of the device pages: a
pool too small for its residents makes the scheduler retract, every row's positions before its frontier must still
hold the request's own tokens at every plan, and every request must end with the output it has without pressure."""

from types import SimpleNamespace

import pytest
import torch

import test_prefix_cache as tpc
from fluxserve.backend.engine.async_llm import _flat
from fluxserve.backend.engine.executor import ForwardStepResult
from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter
from fluxserve.backend.execution.runners.llada.plan_decode import release_plan_slot, run_decode_plan, take_slot
from fluxserve.backend.managers.kvcache.paged import PagedKVCache

L = tpc.L


class HostTierServer(tpc.Server):
    """``tpc.Server`` with ``num_host_pages``: write-backs and load-backs run on the page models, before the plan's
    forwards; slots are taken as the FA4 runner takes them (``take_slot``), so a retracted request may lose its."""

    def __init__(self, *, host_pages=256, prefix_cache=False, batch=4, resident=4, device_pages=24,
                 max_scheduled_tokens=4096, max_forwards=3, lookahead=2, keep_device=False):
        super().__init__(batch=batch, resident=resident, device_pages=device_pages,
                         max_scheduled_tokens=max_scheduled_tokens, max_forwards=max_forwards, lookahead=lookahead)
        self.adapter = PagedSchedulerAdapter(max_batch_size=batch, max_scheduled_tokens=max_scheduled_tokens,
                                             page_size=L, num_device_pages=device_pages, max_model_len=4096,
                                             max_resident_requests=resident, decode_with_prefill=True,
                                             enable_prefix_cache=prefix_cache, num_host_pages=host_pages,
                                             keep_device_after_write_back=keep_device)
        hook = self.adapter.on_first_plan
        self.adapter.on_first_plan = lambda rid, cached: (self.first_cached.__setitem__(rid, cached),
                                                          hook(rid, cached))
        self.host: dict[int, list] = {}
        self.used: dict = {}
        self.retracts = self.write_backs = self.load_backs = 0
        self.dropped: list[str] = []

    def submit(self, requests):
        if self.adapter.prefix_mirror is not None:
            return super().submit(requests)
        for rid, (prompt, completion, max_new) in requests.items():
            self.states[rid] = tpc.RequestState(rid=rid, input_ids=list(prompt), max_new_tokens=max_new)
            self.target[rid] = list(prompt) + list(completion) + [tpc.EOS] * 4096
        self.adapter.submit(self.states[rid] for rid in requests)
        return {}

    def cache_ops(self, plan):
        """A plan's write-backs, then its load-backs, on the page models (as AsyncLLM._execute_cache_ops)."""
        done = []
        for op in plan.cache:
            kind = type(op).__name__
            pairs = list(zip(_flat(op.src_pages), _flat(op.dst_pages)))
            if kind == "WriteBackOp":
                for s, d in pairs:
                    self.host[d] = list(self.kv.get(s, [None] * L))
                done.extend(int(i) for i in op.op_ids)
                self.retracts += bool(op.is_retract)
                self.write_backs += len(pairs)
        if done:
            self.adapter.cache_ops_done(done)
        for op in plan.cache:
            if type(op).__name__ == "LoadBackOp":
                for s, d in zip(_flat(op.src_pages), _flat(op.dst_pages)):
                    self.kv[d] = list(self.host.get(s, [None] * L))
                    self.load_backs += 1
            else:
                assert type(op).__name__ == "WriteBackOp", type(op).__name__

    def flush(self, plans=3):
        """Plans with nothing to run: the finished requests' write-backs are copied and done."""
        for _ in range(plans):
            plan = self.adapter.next_plan()
            assert not [op for op in plan.forward if list(op.request_ids)]
            self.cache_ops(plan)

    def run(self, allow_drops=False):
        """Plans until every request ends. A request the scheduler drops fails the run, or with ``allow_drops`` ends
        there (as the engine fails it) and is listed in ``dropped``."""
        tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "")
        plans = 0
        while any(not st.finished for st in self.states.values()):
            plan = self.adapter.next_plan()
            dropped = self.adapter.take_dropped()
            assert allow_drops or not dropped, f"the scheduler dropped {dropped}"
            for rid in dropped:
                self.dropped.append(rid)
                self.states[rid].finished_reason = "dropped"
                self.used.pop(rid, None)
                if rid in self.slots:
                    release_plan_slot(self.runner, self.slots.pop(rid))
            self.cache_ops(plan)
            ops = [op for op in plan.forward if list(op.request_ids)]
            plans += 1
            assert plans < 20000
            if not ops:                                 # a plan of cache operations only
                continue
            for op in ops:
                request_ids = list(op.request_ids)
                num_prefill = int(op.num_extends())
                pages = [list(p) for p in op.occupied_pages]
                keep = set(request_ids)
                slot_indices = [take_slot(self.runner, self.slots, self.used, rid, self.resident, keep)
                                for rid in request_ids]
                for s, rid, p in zip(slot_indices, request_ids, pages):
                    self.by_slot[s], self.pages_by_slot[s] = rid, p
                cursor = 0
                for row in range(num_prefill):
                    rid, start = request_ids[row], int(op.extend_prefix_lens[row])
                    length = int(op.input_lengths[row])
                    self.check(rid, pages[row], start)
                    chunk = list(op.input_ids)[cursor : cursor + length]
                    cursor += length
                    assert chunk == self.states[rid].input_ids[start : start + length]
                    for pos in range(start, start + length):
                        self.write(pages[row], pos, self.states[rid].input_ids[pos])
                for row in range(num_prefill, len(request_ids)):
                    st = self.states[request_ids[row]]
                    self.check(request_ids[row], pages[row], st.aligned_prefill_length(L) + st.current_decode_block * L)
                results = [ForwardStepResult(rid=rid, token_ids=[], text="") for rid in request_ids[:num_prefill]]
                if num_prefill < len(request_ids):
                    results += run_decode_plan(self.runner, op, num_prefill, slot_indices, self.states, tokenizer,
                                               self.forward_step, max_forwards=self.max_forwards,
                                               lookahead=self.lookahead)
                token_results, reserve, finished = {}, {}, []
                for r in results:
                    st = self.states[r.rid]
                    for _ in range(r.decode_blocks or 0):
                        st.mark_decode_block_done()
                    st.output_ids.extend(r.token_ids)
                    if r.token_ids:
                        token_results[r.rid] = r.token_ids
                    if r.finished:
                        st.finished_reason = r.finish_reason
                        finished.append(r.rid)
                        self.used.pop(r.rid, None)
                        release_plan_slot(self.runner, self.slots.pop(r.rid))
                    elif r.reserve_tokens > 0 or r.update_reserve:
                        reserve[r.rid] = r.reserve_tokens
                self.adapter.advance_forward(token_results=token_results, reserve_tokens=reserve,
                                             finished_ids=finished)
        assert not self.adapter.take_dropped()


def _requests(n, prompt=40, completion=120, seed=0):
    return {f"r{i}": (tpc._tokens(seed + i, prompt), [100 * (i + 1) + j for j in range(completion)], 4096)
            for i in range(n)}


def _native_keeps_device():
    from flux_scheduler import SchedulerConfig

    return hasattr(SchedulerConfig(), "keep_device_after_write_back")


needs_keep = pytest.mark.skipif(not _native_keeps_device(),
                                reason="a flux_scheduler built without keep_device_after_write_back")
KEEP = [False, pytest.param(True, marks=needs_keep)]


@pytest.mark.parametrize("keep", KEEP)
@pytest.mark.parametrize("max_forwards", [1, 3])
def test_a_pool_too_small_for_its_residents_retracts_to_host_and_outputs_stay_exact(max_forwards, keep):
    # four requests of 40 + 120 tokens need 10 pages of 16 each, 40 in all, from a pool of 24; a retraction leaves
    # the device whether or not finished requests keep their device copies
    server = HostTierServer(max_forwards=max_forwards, keep_device=keep)
    requests = _requests(4)
    server.submit(requests)
    server.run()
    for rid, (prompt, completion, _) in requests.items():
        assert server.states[rid].output_ids == completion, rid
    assert server.retracts > 0 and server.load_backs > 0 and server.checked > 0


def test_without_the_host_tier_the_same_pool_drops_requests():
    server = HostTierServer(host_pages=0)
    server.submit(_requests(4))
    with pytest.raises(AssertionError):
        server.run()                                    # a dropped request never finishes, or run() reports it


def test_the_prefix_cache_with_a_host_tier_reuses_exactly():
    server = HostTierServer(prefix_cache=True, device_pages=40, resident=3, batch=3)
    first = _requests(3, prompt=70, completion=40, seed=10)
    server.submit(first)
    server.run()
    done = {rid: server.states[rid].input_ids + server.states[rid].output_ids for rid in first}
    second = {f"n{i}": (done[f"r{i}"] + tpc._tokens(50 + i, 20), [700 + i] * 5, 4096) for i in range(3)}
    server.submit(second)
    server.run()
    for rid, (_, completion, _) in second.items():
        assert server.states[rid].output_ids == completion, rid
    assert server.checked > 0


def test_take_slot_gives_free_slots_then_the_idlest_slot_outside_the_plan():
    released = []
    runner = SimpleNamespace(_plan_state=SimpleNamespace(release=released.append))
    slots, used = {}, {}
    assert [take_slot(runner, slots, used, rid, 2) for rid in ("a", "b")] == [0, 1]
    take_slot(runner, slots, used, "a", 2)                          # a used again: b is the idlest
    assert take_slot(runner, slots, used, "c", 2, keep={"a", "c"}) == 1 and released == [1]
    assert slots == {"a": 0, "c": 1} and "b" not in used
    with pytest.raises(RuntimeError):
        take_slot(runner, slots, used, "d", 2, keep={"a", "c", "d"})


def _host_pages(cache, ids):
    """Host pages in the device layout ``(2, layers, n, page_size, heads, dim)``."""
    return torch.stack([cache.host_page(i) for i in ids], dim=2)


def test_paged_kv_cache_copies_pages_to_host_and_back():
    cache = PagedKVCache(num_layers=2, batch_size=2, local_kv_heads=1, max_length=64, head_dim=4, page_size=16,
                         num_pages=8, dtype=torch.float32, device="cpu")
    cache.data.copy_(torch.randn_like(cache.data))
    original = cache.data.clone()
    cache.ensure_host_pages(5)
    assert cache.host_data.shape == (6, 2, 2, 16, 1, 4)              # a host page holds every layer in one block
    cache.copy_pages_to_host([3, 6, 1], [5, 2, 4], chunk=2)
    assert torch.equal(_host_pages(cache, [5, 2, 4]), original[:, :, [3, 6, 1]])
    cache.data[:, :, [2, 7]] = 0
    cache.copy_pages_to_device([5, 2], [2, 7])
    assert torch.equal(cache.data[:, :, [2, 7]], original[:, :, [3, 6]])
    with pytest.raises(ValueError):
        cache.copy_pages_to_host([9], [1])                          # beyond the device pool
    with pytest.raises(ValueError):
        cache.copy_pages_to_device([6], [1])                        # beyond the host pages
    assert cache.host_copy_ms() == (0.0, 0)                         # no device copies on the CPU


def test_runs_of_consecutive_pages():
    from fluxserve.backend.managers.kvcache.paged import _runs

    assert _runs([]) == []
    assert _runs([7]) == [(0, 7, 1)]
    assert _runs([4, 5, 6, 9, 10, 2]) == [(0, 4, 3), (3, 9, 2), (5, 2, 1)]
    assert _runs([3, 2, 1]) == [(0, 3, 1), (1, 2, 1), (2, 1, 1)]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the staged copies on their own stream need a GPU"))])
def test_copies_in_chunks_and_runs_round_trip_exactly(device):
    """Runs of consecutive host pages and scattered ones, chunks smaller than a copy; on a GPU the copies run on
    their own stream and a forward issued after them (here: a read on the current stream) sees their pages."""
    torch.manual_seed(0)
    cache = PagedKVCache(num_layers=3, batch_size=4, local_kv_heads=2, max_length=128, head_dim=8, page_size=16,
                         num_pages=40, dtype=torch.bfloat16, device=device)
    cache.data.copy_(torch.randn(cache.data.shape, device=device).to(torch.bfloat16))
    original = cache.data.clone()
    cache.ensure_host_pages(64, staging_pages=5)
    device_pages = [3, 17, 4, 5, 39, 0, 21, 22, 23, 8, 9, 30]
    host_pages = [10, 11, 12, 40, 41, 2, 63, 1, 20, 21, 22, 23]       # runs of 3, 2, 1, 1, 1 and 4 pages
    cache.copy_pages_to_host(device_pages, host_pages)
    cache.data.zero_()
    back = [12, 13, 14, 15, 1, 2, 33, 34, 35, 36, 37, 38]
    cache.copy_pages_to_device(host_pages, back, chunk=4)
    assert torch.equal(cache.data[:, :, back], original[:, :, device_pages])     # read on the current stream
    if device == "cuda":
        torch.cuda.synchronize()                                    # before the host reads the host pages
        ms, running = cache.host_copy_ms()
        assert ms > 0.0 and running == 0
    assert torch.equal(_host_pages(cache, host_pages).to(device), original[:, :, device_pages])


def test_the_engine_runs_write_backs_then_load_backs_and_reports_the_write_backs():
    from fluxserve.backend.engine.async_llm import AsyncLLM

    calls = []

    class Executor:
        supports_kv_host_tier = True
        offload_execution = False

        def copy_kv_pages(self, src, dst, to_host):
            calls.append(("d2h" if to_host else "h2d", src, dst))

        def kv_host_copy_ms(self):
            calls.append(("ms",))
            return 2.5, 1

    WriteBackOp = type("WriteBackOp", (), {})
    LoadBackOp = type("LoadBackOp", (), {})
    wb = WriteBackOp()
    wb.src_pages, wb.dst_pages, wb.op_ids, wb.is_retract = [[3, 4]], [[10, 11]], [7], [True]   # one flag per op
    lb = LoadBackOp()
    lb.src_pages, lb.dst_pages, lb.op_ids = [[12]], [[5]], [8]
    engine = AsyncLLM.__new__(AsyncLLM)
    engine.executor = Executor()
    engine.scheduler = SimpleNamespace(cache_ops_done=lambda ids: calls.append(("done", ids)))
    import asyncio

    engine._executor_lock = asyncio.Lock()
    assert asyncio.run(engine._execute_cache_ops([lb, wb]))
    assert calls == [("d2h", [3, 4], [10, 11]), ("done", [7]), ("h2d", [12], [5]), ("ms",)]
    counts = engine._kv_host_counts
    assert (counts["wb_pages"], counts["lb_pages"], counts["retracts"]) == (2, 1, 1)
    assert (counts["gpu_ms"], counts["running"]) == (2.5, 1)
    PrefetchOp = type("PrefetchOp", (), {})
    assert not asyncio.run(engine._execute_cache_ops([PrefetchOp()]))
    engine.executor = SimpleNamespace(supports_kv_host_tier=False)
    assert not asyncio.run(engine._execute_cache_ops([wb]))


def test_cli_accepts_the_host_pages():
    from fluxserve.cli.app import build_parser

    assert build_parser().parse_args(["launch", "--model", "m", "--kv-host-pages", "1024"]).kv_host_pages == 1024
    assert build_parser().parse_args(["launch", "--model", "m"]).kv_host_pages == 0


def _first_victim(retract_by_priority):
    """The first request retracted when every resident has a priority (lower runs first) and r3 is the largest."""
    from flux_scheduler import SchedulerConfig

    if retract_by_priority and not hasattr(SchedulerConfig(), "retract_by_priority"):
        pytest.skip("this flux_scheduler build has no retract_by_priority")
    server = HostTierServer(max_forwards=1)
    if retract_by_priority:
        server.adapter = PagedSchedulerAdapter(max_batch_size=4, max_scheduled_tokens=4096, page_size=L,
                                               num_device_pages=24, max_model_len=4096, max_resident_requests=4,
                                               decode_with_prefill=True, num_host_pages=256,
                                               retract_by_priority=True)
    requests = _requests(4, prompt=40, completion=120)
    requests["r3"] = (tpc._tokens(3, 56), requests["r3"][1], 4096)          # one page more than the others
    server.submit(requests)
    priorities = {"r0": 1.0, "r1": 4.0, "r2": 2.0, "r3": 3.0}             # r1 is the worst
    from flux_scheduler import ForwardEvent

    event = server.adapter._execution_event_cls()
    for rid, p in priorities.items():
        upd = ForwardEvent.UpdatePriority()
        upd.request_id, upd.priority = rid, p
        event.add_event(upd)
    server.adapter._scheduler.advance(event)
    pages, victim, sizes = {}, None, {}
    original = server.adapter.next_plan

    def watch():
        # the victim is the request whose device pages the first retraction writes back
        nonlocal victim
        plan = original()
        for op in plan.cache:
            if victim is None and type(op).__name__ == "WriteBackOp" and op.is_retract:
                src = set(_flat(op.src_pages))
                victim = max(pages, key=lambda rid: len(pages[rid] & src))
                assert src <= pages[victim]
                sizes.update({rid: len(st.input_ids) + len(st.output_ids) for rid, st in server.states.items()
                              if rid in pages and not st.finished})
        for op in plan.forward:
            for rid, p in zip(op.request_ids, op.occupied_pages):
                pages[rid] = {int(x) for x in p}
        return plan

    server.adapter.next_plan = watch
    server.run()
    for rid, (_, completion, _) in requests.items():
        assert server.states[rid].output_ids == completion, rid
    return victim, sizes


def test_the_largest_request_is_retracted_by_default():
    victim, sizes = _first_victim(False)
    assert sizes[victim] >= max(sizes.values()) - L       # the most tokens (within the block under way)
    assert victim != "r1"                                 # the priority rule chooses another request here


def test_with_retract_by_priority_the_worst_priority_is_retracted():
    victim, sizes = _first_victim(True)
    assert victim == "r1" and sizes["r1"] < max(sizes.values())


def _history(server, rid):
    return server.states[rid].input_ids + server.states[rid].output_ids


@pytest.mark.parametrize("keep", KEEP)
def test_a_finished_request_stays_on_the_device_for_its_next_round(keep):
    # an agent's next round extends the last one's prompt and output; with keep_device the history is still on the
    # device after its host write-back, so the next round hits it there and loads nothing back
    server = HostTierServer(prefix_cache=True, device_pages=64, resident=2, batch=2, keep_device=keep)
    server.submit(_requests(1, prompt=70, completion=40, seed=20))
    server.run()
    server.flush()                                      # the finished request's write-back is done
    assert server.write_backs > 0
    loads = server.load_backs
    history = _history(server, "r0")
    server.submit({"b": (history + tpc._tokens(77, 20), [800] * 5, 4096)})
    server.run()
    assert server.states["b"].output_ids == [800] * 5
    assert server.first_cached["b"] >= len(history) // L * L - L     # its whole pages but at most the last
    if keep:
        assert server.load_backs == loads               # a device hit: nothing came back from the host
    else:
        assert server.load_backs > loads                # f502990: the device copy was dropped, the host's loaded


@needs_keep
def test_an_evicted_history_is_loaded_back_not_prefilled_again():
    # a device pool too small for two histories: the second evicts the first's device leaves, whose host copies stay,
    # so a request extending the first loads them back instead of prefilling them, and its output stays exact
    server = HostTierServer(prefix_cache=True, device_pages=12, resident=1, batch=1, keep_device=True)
    server.submit(_requests(1, prompt=70, completion=40, seed=30))
    server.run()
    server.flush()
    history = _history(server, "r0")
    server.submit({"c": (tpc._tokens(31, 70), [900 + j for j in range(40)], 4096)})
    server.run()
    server.flush()
    loads = server.load_backs
    server.submit({"b": (history + tpc._tokens(78, 20), [801] * 5, 4096)})
    server.run()
    assert server.states["b"].output_ids == [801] * 5
    assert server.states["c"].output_ids == [900 + j for j in range(40)]
    assert server.load_backs > loads                    # the first history came back from the host ...
    assert server.first_cached["b"] >= len(history) // L * L - L     # ... and was not prefilled again
