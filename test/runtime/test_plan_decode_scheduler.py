"""Plans of a fixed number of forwards against the native scheduler.

``run_decode_plan`` on a stub runner, driven by plans of the real ``flux_scheduler`` through
``PagedSchedulerAdapter``: the pages a plan hands to a row must cover the row's block and the blocks the
previous plan reserved ahead, whatever mix of finished blocks, pauses and preemptions came before. The
driver handles the results the way ``AsyncLLM._execute_forward_op`` does."""

from types import SimpleNamespace

import pytest

from fluxserve.backend.engine.executor import ForwardStepResult
from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter
from fluxserve.backend.execution.runners.llada.plan_decode import run_decode_plan

L, MASK, EOS = 16, 9, 2


def _spec():
    """rid: (prompt length, completion tokens before EOS, max_new_tokens, positions committed per forward)."""
    return {
        "r0": (5, 2, 96, 1),
        "r1": (37, 50, 96, 3),      # two pages prefilled, a tail of 5
        "r2": (32, 40, 96, 5),      # block-aligned prompt
        "r3": (3, 500, 40, 16),     # ends at max_new_tokens
        "r4": (70, 21, 96, 7),
        "r5": (15, 17, 96, 2),
        "r6": (16, 90, 96, 4),
        "r7": (9, 33, 96, 6),
    }


def _serve(max_forwards, lookahead, batch, resident, rotate=False, device_pages=256):
    spec = _spec()
    rids = list(spec)
    adapter = PagedSchedulerAdapter(max_batch_size=batch, max_scheduled_tokens=4096, page_size=L,
                                    num_device_pages=device_pages, max_model_len=1024,
                                    max_resident_requests=resident, decode_with_prefill=True)
    states = {rid: RequestState(rid=rid, input_ids=[3] * spec[rid][0], max_new_tokens=spec[rid][2])
              for rid in rids}
    slots: dict[str, int] = {}
    free = list(range(resident))

    def slot(rid):                      # the runner's KV slot of a resident request
        if rid not in slots:
            slots[rid] = free.pop(0)
        return slots[rid]

    target = {rid: [3] * spec[rid][0] + [100 + i for i in range(spec[rid][1])] + [EOS] * 1024 for rid in rids}
    by_slot = {}
    runner = SimpleNamespace(
        block_length=L, device="cpu", decoder=SimpleNamespace(mask_id=MASK, eos_id=EOS, eos_ids=(EOS,)),
        past_key_values=SimpleNamespace(page_size=L), block_stats=None,
        model=SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=1))),
        server_args=SimpleNamespace(max_num_seqs=resident),
        _make_decode_loop_state=lambda n: (SimpleNamespace(max_block_iters=L + 1), None),
    )

    def forward_step(x, seq_ids, decoding_start, total_length, num_layers, prompt_lengths, edit_budget, row_state):
        for s in seq_ids.tolist():
            rid = by_slot[s]
            start = int(decoding_start[s])
            masked = (x.data[s, start : start + L] == MASK).nonzero().flatten().tolist()
            if not masked:
                decoding_start[s] += L
                continue
            for pos in masked[: spec[rid][3]]:
                x.data[s, start + pos] = target[rid][start + pos]

    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "")
    adapter.submit(states.values())
    info = {"plans": 0, "paused": 0, "multi": 0, "max_rows": 0, "max_pages": {rid: 0 for rid in rids}}
    while any(not st.finished for st in states.values()):
        if rotate:                      # change who runs: residents are preempted at plan boundaries
            live = [rid for rid in rids if not states[rid].finished]
            adapter.update_priorities({rid: float((i + info["plans"]) % len(live)) for i, rid in enumerate(live)})
        ops = list(adapter.next_plan().forward)
        assert ops, "the scheduler returned no forward operation while requests are unfinished"
        for op in ops:
            request_ids = list(op.request_ids)
            num_prefill = int(op.num_extends())
            pages = [list(p) for p in op.occupied_pages]
            results = [ForwardStepResult(rid=rid, token_ids=[], text="") for rid in request_ids[:num_prefill]]
            slot_indices = [slot(rid) for rid in request_ids]
            by_slot.update({s: rid for s, rid in zip(slot_indices, request_ids)})
            decode_rows = request_ids[num_prefill:]
            info["max_rows"] = max(info["max_rows"], len(decode_rows))
            for rid, p in zip(request_ids, pages):
                assert len(set(p)) == len(p)
                info["max_pages"][rid] = max(info["max_pages"][rid], len(p))
            if decode_rows:
                results += run_decode_plan(runner, op, num_prefill, slot_indices, states, tokenizer, forward_step,
                                           max_forwards=max_forwards, lookahead=lookahead)
            token_results, reserve_tokens, finished_ids = {}, {}, []
            for r in results:           # as AsyncLLM._execute_forward_op
                st = states[r.rid]
                if r.decode_blocks is not None:
                    for _ in range(r.decode_blocks):
                        st.mark_decode_block_done()
                st.output_ids.extend(r.token_ids)
                if r.token_ids:
                    token_results[r.rid] = r.token_ids
                info["paused"] += r.block_forwards > 0
                info["multi"] += (r.decode_blocks or 0) > 1
                if r.finished:
                    st.finished_reason = r.finish_reason
                    finished_ids.append(r.rid)
                    free.append(slots.pop(r.rid))
                elif r.reserve_tokens > 0 or r.update_reserve:
                    reserve_tokens[r.rid] = r.reserve_tokens
            adapter.advance_forward(token_results=token_results, reserve_tokens=reserve_tokens,
                                    finished_ids=finished_ids)
        info["plans"] += 1
        assert info["plans"] < 5000
    return states, info


def _check_outputs(states):
    for rid, (prompt_len, n_out, max_new, _) in _spec().items():
        expected = [100 + i for i in range(min(n_out, max_new))]
        assert states[rid].output_ids == expected, rid
        assert states[rid].finished_reason == ("stop" if n_out < max_new else "length"), rid


@pytest.mark.parametrize("max_forwards", [1, 3, 7, 32, 10**6])
@pytest.mark.parametrize("lookahead", [1, 2, 4])
@pytest.mark.parametrize("batch,resident,rotate", [(8, 8, False), (3, 8, False), (3, 8, True), (2, 4, True)])
def test_plans_of_the_native_scheduler(max_forwards, lookahead, batch, resident, rotate):
    states, info = _serve(max_forwards, lookahead, batch, resident, rotate)
    _check_outputs(states)
    assert info["max_rows"] <= batch
    if max_forwards <= 3:
        assert info["paused"] > 0
    for rid, (prompt_len, n_out, max_new, _) in _spec().items():
        # pages never run ahead of what the request can use by more than the look-ahead and the spare block
        blocks = -(-(prompt_len % L + min(n_out + 1, max_new)) // L)
        assert info["max_pages"][rid] <= prompt_len // L + blocks + lookahead + 1, rid


def test_few_device_pages_are_enough():
    # 8 requests of at most 2 + 7 blocks; a leak of one page per paused plan would exhaust this pool
    states, info = _serve(2, 2, 3, 8, rotate=True, device_pages=80)
    _check_outputs(states)
    assert info["paused"] > 20


def test_the_policy_gets_the_mask_vector_before_the_blocks_of_the_same_plan(monkeypatch):
    # The prediction after a block uses the admission-prior feature, which is the mask
    # prior from the moment the vector is there, so the vector of a plan goes first
    from fluxserve.backend.engine import scheduler_adapter
    from fluxserve.backend.engine.scheduler_adapter import PolicySchedulerAdapter

    events, forwarded = [], {}

    class _Policy:
        base = {}

        def mask_vector(self, rid, emb):
            events.append(("mask_vector", rid, emb))

        def block_done(self, rid, steps, feats):
            events.append(("block_done", rid, steps))

        def block_progress(self, rid, forwards):
            events.append(("block_progress", rid, forwards))

        def finish(self, rid, completed=False):
            events.append(("finish", rid))

    monkeypatch.setattr(scheduler_adapter.PagedSchedulerAdapter, "advance_forward",
                        lambda self, **kwargs: forwarded.update(kwargs))
    adapter = object.__new__(PolicySchedulerAdapter)
    adapter.policy, adapter._log = _Policy(), None
    adapter.advance_forward(token_results={"a": [1]}, finished_ids=["b"], reserve_tokens={"a": 8},
                            block_stats={"a": [(3, {})]}, block_progress={"a": 2}, mask_vectors={"a": "v"})
    assert events == [("mask_vector", "a", "v"), ("block_done", "a", 3), ("block_progress", "a", 2), ("finish", "b")]
    assert set(forwarded) == {"token_results", "finished_ids", "reserve_tokens"}    # the native adapter is not asked more

