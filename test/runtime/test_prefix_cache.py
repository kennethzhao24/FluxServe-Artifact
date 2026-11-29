"""Prefix caching for LLaDA2.x on the native scheduler.

The real ``flux_scheduler`` through ``PagedSchedulerAdapter(enable_prefix_cache=True)`` drives ``run_decode_plan`` on a
stub runner, as in ``test_plan_decode_scheduler.py``, and a model of the KV pool records what every physical page
holds: a prefill row writes its prompt tokens, and every decode forward writes the tokens of the block it reads
(masks included; the block's last forward reads the final tokens, as the runners' blocks end only after a forward on
them). At every plan, each row's positions before its frontier (the start of a prefill chunk, or of the block a
decode row is in) must hold the request's own tokens at those positions, whichever request wrote the page. Waves of
requests that extend, repeat or diverge from earlier ones check what the cache serves, against a reference."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from fluxserve.backend.engine.executor import ForwardStepResult
from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter, PrefixCacheMirror
from fluxserve.backend.execution.runners.llada.plan_decode import run_decode_plan

L, MASK, EOS = 16, 9, 2


class Server:
    """The serving loop of AsyncLLM._execute_forward_op over the native scheduler, with a model of the KV pool."""

    def __init__(self, *, batch=8, resident=8, device_pages=512, max_scheduled_tokens=4096, max_forwards=3,
                 lookahead=2):
        self.adapter = PagedSchedulerAdapter(max_batch_size=batch, max_scheduled_tokens=max_scheduled_tokens,
                                             page_size=L, num_device_pages=device_pages, max_model_len=4096,
                                             max_resident_requests=resident, decode_with_prefill=True,
                                             enable_prefix_cache=True)
        self.resident, self.max_forwards, self.lookahead = resident, max_forwards, lookahead
        self.kv: dict[int, list] = {}           # physical page -> the token each of its slots holds
        self.free = list(range(resident))
        self.slots: dict[str, int] = {}
        self.by_slot: dict[int, str] = {}
        self.pages_by_slot: dict[int, list] = {}
        self.target: dict[str, list] = {}
        self.states: dict[str, RequestState] = {}
        self.prefilled: set[str] = set()        # requests that had a prefill row
        self.first_cached: dict[str, int] = {}  # what the adapter recorded at each request's first plan
        hook = self.adapter.on_first_plan
        self.adapter.on_first_plan = lambda rid, cached: (self.first_cached.__setitem__(rid, cached),
                                                          hook(rid, cached))
        self.checked = 0
        self.runner = SimpleNamespace(
            block_length=L, device="cpu", decoder=SimpleNamespace(mask_id=MASK, eos_id=EOS, eos_ids=(EOS,)),
            past_key_values=SimpleNamespace(page_size=L), block_stats=None,
            model=SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=1))),
            server_args=SimpleNamespace(max_num_seqs=resident),
            _make_decode_loop_state=lambda n: (SimpleNamespace(max_block_iters=L + 1), None),
        )

    def write(self, pages, position, token):
        page = self.kv.setdefault(pages[position // L], [None] * L)
        page[position % L] = token

    def check(self, rid, pages, frontier):
        tokens = self.states[rid].input_ids + self.states[rid].output_ids
        for pos in range(frontier):
            held = self.kv.get(pages[pos // L], [None] * L)[pos % L]
            assert held == tokens[pos], (rid, pos, held, tokens[pos])
        self.checked += frontier

    def forward_step(self, x, seq_ids, decoding_start, total_length, num_layers, prompt_lengths, edit_budget,
                     row_state):
        for s in seq_ids.tolist():
            rid, start = self.by_slot[s], int(decoding_start[s])
            for pos in range(start, start + L):         # the forward writes the KV of the block it reads
                self.write(self.pages_by_slot[s], pos, int(x.data[s, pos]))
            masked = (x.data[s, start : start + L] == MASK).nonzero().flatten().tolist()
            if not masked:
                decoding_start[s] += L
                continue
            for pos in masked[:3]:
                x.data[s, start + pos] = self.target[rid][start + pos]

    def submit(self, requests):
        """requests: rid -> (prompt, completion before EOS, max_new_tokens)."""
        for rid, (prompt, completion, max_new) in requests.items():
            self.states[rid] = RequestState(rid=rid, input_ids=list(prompt), max_new_tokens=max_new)
            self.target[rid] = list(prompt) + list(completion) + [EOS] * 4096
        estimates = {}
        self.adapter.sync_prefix_mirror()
        for rid in requests:
            st = self.states[rid]
            estimates[rid] = self.adapter.prefix_mirror.cached_tokens(st.input_ids, self.adapter.cache_limit(st))
        self.adapter.submit(self.states[rid] for rid in requests)
        return estimates

    def run(self):
        tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "")
        plans = 0
        while any(not st.finished for st in self.states.values()):
            ops = list(self.adapter.next_plan().forward)
            assert ops, "no forward operation while requests are unfinished"
            for op in ops:
                request_ids = list(op.request_ids)
                num_prefill = int(op.num_extends())
                pages = [list(p) for p in op.occupied_pages]
                slot_indices = []
                for rid in request_ids:
                    if rid not in self.slots:
                        self.slots[rid] = self.free.pop(0)
                    slot_indices.append(self.slots[rid])
                for s, rid, p in zip(slot_indices, request_ids, pages):
                    self.by_slot[s], self.pages_by_slot[s] = rid, p
                cursor = 0
                for row in range(num_prefill):          # prefill rows: cached prefix, then this chunk
                    rid, start = request_ids[row], int(op.extend_prefix_lens[row])
                    length = int(op.input_lengths[row])
                    self.check(rid, pages[row], start)
                    chunk = list(op.input_ids)[cursor : cursor + length]
                    cursor += length
                    assert chunk == self.states[rid].input_ids[start : start + length]
                    for pos in range(start, start + length):
                        self.write(pages[row], pos, self.states[rid].input_ids[pos])
                    self.prefilled.add(rid)
                for row in range(num_prefill, len(request_ids)):
                    st = self.states[request_ids[row]]
                    frontier = st.aligned_prefill_length(L) + st.current_decode_block * L
                    self.check(request_ids[row], pages[row], frontier)
                results = [ForwardStepResult(rid=rid, token_ids=[], text="") for rid in request_ids[:num_prefill]]
                if num_prefill < len(request_ids):
                    results += run_decode_plan(self.runner, op, num_prefill, slot_indices, self.states, tokenizer,
                                               self.forward_step, max_forwards=self.max_forwards,
                                               lookahead=self.lookahead)
                token_results, reserve, finished = {}, {}, []
                for r in results:                       # as AsyncLLM._execute_forward_op
                    st = self.states[r.rid]
                    for _ in range(r.decode_blocks or 0):
                        st.mark_decode_block_done()
                    st.output_ids.extend(r.token_ids)
                    if r.token_ids:
                        token_results[r.rid] = r.token_ids
                    if r.finished:
                        st.finished_reason = r.finish_reason
                        finished.append(r.rid)
                        self.free.append(self.slots.pop(r.rid))
                    elif r.reserve_tokens > 0 or r.update_reserve:
                        reserve[r.rid] = r.reserve_tokens
                self.adapter.advance_forward(token_results=token_results, reserve_tokens=reserve,
                                             finished_ids=finished)
            plans += 1
            assert plans < 5000
        assert not self.adapter.take_dropped()


def _tokens(seed, n):
    return [int(v) for v in np.random.default_rng(seed).integers(20, 1000, n)]


def _reference(prompt, finished_lists):
    """The cached prefix by the prefix cache's rule: whole pages of a finished request's tokens but its last,
    matched from the first page, within the prompt's pages but the last token's and its block-aligned floor."""
    limit = min((len(prompt) - 1) // L * L, len(prompt) // L * L)
    best = 0
    for tokens in finished_lists:
        insertable = (len(tokens) - 1) // L * L
        n = 0
        while n + L <= min(limit, insertable) and prompt[n : n + L] == tokens[n : n + L]:
            n += L
        best = max(best, n)
    return best


@pytest.mark.parametrize("max_scheduled_tokens", [4096, 48])
@pytest.mark.parametrize("max_forwards", [1, 3, 10**6])
def test_waves_reuse_exactly_the_complete_blocks_of_finished_requests(max_scheduled_tokens, max_forwards):
    server = Server(max_scheduled_tokens=max_scheduled_tokens, max_forwards=max_forwards)
    wave1 = {
        "a0": (_tokens(0, 70), [100 + i for i in range(40)], 96),      # tail of 6, a block and a half of output
        "a1": (_tokens(1, 37), [200 + i for i in range(9)], 96),       # ends inside its first decode block
        "a2": (_tokens(2, 64), [300 + i for i in range(30)], 96),      # block-aligned prompt
        "a3": (_tokens(3, 150), [400 + i for i in range(70)], 50),     # ends at max_new_tokens
    }
    server.submit(wave1)
    server.run()
    done = {rid: server.states[rid].input_ids + server.states[rid].output_ids for rid in wave1}
    assert server.states["a3"].finished_reason == "length" and len(server.states["a3"].output_ids) == 50
    a0, a1, a2 = done["a0"], done["a1"], done["a2"]
    wave2 = {
        "b0": (a0 + _tokens(10, 25), [500 + i for i in range(20)], 96),    # the next turn of a0's conversation
        "b1": (wave1["a1"][0], [600 + i for i in range(5)], 96),           # a1's prompt again (37: fully cached)
        "b2": (a2[:40] + _tokens(12, 30), [700 + i for i in range(5)], 96),  # diverges inside a2's third block
        "b3": (_tokens(13, 90), [800 + i for i in range(5)], 96),           # unrelated
        "b4": (a0[:-1], [900 + i for i in range(5)], 96),                  # a0's tokens but its last
    }
    estimates = server.submit(wave2)
    server.run()
    for rid, (prompt, completion, max_new) in wave2.items():
        assert server.states[rid].output_ids == completion[:max_new], rid
        expected = _reference(prompt, done.values())
        assert estimates[rid] == expected, (rid, estimates[rid], expected)
        assert server.first_cached[rid] == expected, (rid, server.first_cached[rid], expected)
    assert estimates["b0"] == (len(a0) - 1) // L * L > 0
    assert estimates["b1"] == 32 and "b1" not in server.prefilled                  # straight to block decode
    assert estimates["b2"] == 32 and estimates["b3"] == 0
    assert server.checked > 0


def test_cached_tokens_are_recorded_at_the_first_plan_and_totalled():
    server = Server()
    server.submit({"a": (_tokens(5, 100), [100 + i for i in range(20)], 96)})
    server.run()
    a = server.states["a"].input_ids + server.states["a"].output_ids
    server.submit({"b": (a + _tokens(6, 10), [300], 96)})
    server.run()
    assert server.first_cached == {"a": 0, "b": (len(a) - 1) // L * L}
    totals = server.adapter.prefix_totals
    assert totals["requests"] == 2 and totals["cached_tokens"] == server.first_cached["b"]
    assert totals["prefill_tokens"] == 96 + (len(a) + 10) // L * L
    assert not server.adapter.cached_tokens        # forgotten when the requests finished


def test_a_small_pool_evicts_cached_pages_and_reuse_stays_exact():
    # 72 pages: three unrelated requests of 300 tokens need about 63, so the 13 pages a leaves behind are
    # partly evicted; a's prompt then comes back with a shorter cached prefix, and every page it reuses is checked
    server = Server(batch=3, resident=4, device_pages=72, max_forwards=2)
    base = _tokens(20, 200)
    server.submit({"a": (base, [100 + i for i in range(10)], 96)})
    server.run()
    cached = []
    for wave in range(4):
        server.submit({f"u{wave}{i}": (_tokens(100 + 10 * wave + i, 300), [200 + i], 96) for i in range(3)})
        server.run()
        estimates = server.submit({f"r{wave}": (base + _tokens(300 + wave, 9), [300 + wave], 96)})
        server.run()
        assert server.states[f"r{wave}"].output_ids == [300 + wave]
        assert server.first_cached[f"r{wave}"] == estimates[f"r{wave}"]
        cached.append(estimates[f"r{wave}"])
    assert min(cached) < 208 and max(cached) <= 208     # 208: all of a's complete pages within r's prompt
    assert server.checked > 0


def test_mirror_follows_stored_and_removed_blocks():
    mirror = PrefixCacheMirror(4)
    a, b, c = [1, 2, 3, 4], [5, 6, 7, 8], [9, 9, 9, 9]
    stored = lambda h, parent, tokens: SimpleNamespace(kind="BlockStored", block_hashes=[h],
                                                       parent_block_hash=parent, token_ids=tokens, block_size=4)
    mirror.apply([stored(11, None, a), stored(12, 11, b), stored(13, None, c)])
    assert mirror.cached_tokens(a + b + [1, 1], 8) == 8
    assert mirror.cached_tokens(a + b + [1, 1], 4) == 4            # the limit
    assert mirror.cached_tokens(b + a, 8) == 0                     # a page is keyed by its parent too
    mirror.apply([SimpleNamespace(kind="BlockRemoved", block_hashes=[12])])
    assert mirror.cached_tokens(a + b + [1], 8) == 4 and len(mirror) == 2
    mirror.apply([stored(14, 11, b)])                              # stored again under a new hash
    assert mirror.cached_tokens(a + b + [1], 8) == 8


def test_the_engine_reports_the_cached_tokens_per_request_and_per_plan(monkeypatch):
    """AsyncLLM._execute_forward_op with the cache on: the response metadata carries the request's cached prompt
    tokens, and the plan timing its prefill rows and the cached tokens of the requests in their first plan."""
    import asyncio
    import io

    from fluxserve.backend.engine import async_llm
    from fluxserve.backend.engine.async_llm import AsyncLLM
    from fluxserve.backend.utils.server_args import ServerArgs

    class Executor:
        """Prefill rows produce nothing; a decode row finishes its request with one block of three tokens."""

        def execute_forward_plan(self, op, states_by_id):
            rows = list(op.request_ids)
            n = int(op.num_extends())
            out = [ForwardStepResult(rid=rid, token_ids=[], text="") for rid in rows[:n]]
            return out + [ForwardStepResult(rid=rid, token_ids=[7, 8, 9], text="xyz", finished=True,
                                            finish_reason="stop", decode_block_completed=True) for rid in rows[n:]]

    timing = io.StringIO()
    monkeypatch.setattr(async_llm, "_PLAN_TIMING", timing)
    adapter = PagedSchedulerAdapter(max_batch_size=4, max_scheduled_tokens=4096, page_size=L, num_device_pages=256,
                                    max_model_len=4096, max_resident_requests=4, decode_with_prefill=True,
                                    enable_prefix_cache=True)
    engine = AsyncLLM(ServerArgs(model_name="m", max_num_seqs=4), Executor(), tokenizer=SimpleNamespace(),
                      scheduler=adapter)

    async def serve(rid, prompt):
        st = RequestState(rid=rid, input_ids=list(prompt), max_new_tokens=16)
        engine._states[rid] = st
        adapter.submit([st])
        while not st.finished:
            for op in adapter.next_plan().forward:
                if list(op.request_ids):
                    await engine._execute_forward_op(op)
        outputs = []
        while not st.queue.empty():
            outputs.append(st.queue.get_nowait())
        return st, outputs[-1].meta

    a, meta_a = asyncio.run(serve("a", _tokens(40, 70)))
    b, meta_b = asyncio.run(serve("b", a.input_ids + a.output_ids + _tokens(41, 30)))
    assert meta_a["cached_tokens"] == 0 and meta_b["cached_tokens"] == (70 + 3 - 1) // L * L == 64
    records = [json.loads(line) for line in timing.getvalue().splitlines()]
    assert [r["first_cached"] for r in records if "first_cached" in r] == [[["a", 0]], [["b", 64]]]
    prefills = [r["prefill_rows"] for r in records if "prefill_rows" in r]
    assert prefills == [[[64, 0]], [[32, 64]]]        # a: its floor of 64; b: 96 - 64 after the 64 cached
