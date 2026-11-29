"""Nemotron's host tier of the KV cache (--kv-host-pages).

The real native scheduler (PagedSchedulerAdapter, pages of 16) drives Nemotron's plan runner (test_nemotron_fa4's
stand-in model, blocks of 4, every block resolved in one forward) with a device pool too small for its residents, so
that it retracts requests to host pages and loads them back. The harness models what the pages hold: a prefill writes
its prompt's positions, a committed block its positions, a write-back copies device pages to host pages and a
load-back host pages to device pages (as AsyncLLM._execute_cache_ops runs them, write-backs first). Before every plan,
each row's pages must hold its request's positions before its open block; every request must end with its whole
output; nothing may be dropped; the runner's ledger of the space taken must fill exactly the pages the scheduler gave
after every op, and be empty at the end. The negative control runs the ledger as it was before this fix, which counts
the reserve sent before a retraction as taken although a load-back takes a page: with plans of two forwards and two
blocks of lookahead that reserve is never above a page (the engine's geometry: the old ledger asks for more space than
it needs, it never runs short), but below a page the old ledger falls behind the pages held."""

import pytest

import test_nemotron_fa4 as tn
from fluxserve.backend.engine.async_llm import _flat

BLOCK = tn.BLOCK


class _Pages:
    """What each device and host page holds: per position of the page, (request, position) or None."""

    def __init__(self, page):
        self.page, self.device, self.host = page, {}, {}

    def write(self, pages, pos, rid):
        self.device.setdefault(pages[pos // self.page], [None] * self.page)[pos % self.page] = (rid, pos)

    def check(self, rid, pages, upto):
        for pos in range(upto):
            got = self.device.get(pages[pos // self.page], [None] * self.page)[pos % self.page]
            assert got == (rid, pos), f"{rid}: position {pos} holds {got} (page {pages[pos // self.page]})"


def _serve_host(prompts, *, max_new, page=16, forwards=2, lookahead=2, device_pages=24, host_pages=512, resident=8,
                max_scheduled_tokens=4096, memory_admission=False, max_plans=20000):
    PAGE = page
    from fluxserve.backend.engine.request import RequestState
    from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter

    adapter = PagedSchedulerAdapter(max_batch_size=8, max_scheduled_tokens=max_scheduled_tokens, page_size=PAGE,
                                    num_device_pages=device_pages, max_model_len=4096, max_resident_requests=resident,
                                    decode_with_prefill=True, full_prompt_prefill=True, num_host_pages=host_pages,
                                    memory_admission=memory_admission)
    runner = tn.make_plan_runner(tn._all_fast, max_num_seqs=resident)
    runner.past_key_values.page_size = PAGE
    runner.server_args.collect_block_stats = False
    runner.server_args.decode_plan_forwards = forwards
    runner.server_args.decode_plan_lookahead = lookahead
    states = {rid: RequestState(rid=rid, input_ids=list(ids), max_new_tokens=max_new) for rid, ids in prompts.items()}
    adapter.submit(states.values())
    model = _Pages(PAGE)
    counts = {"retracts": 0, "write_backs": 0, "load_backs": 0, "plans": 0}
    while any(not st.finished for st in states.values()):
        plan = adapter.next_plan()
        assert not adapter.take_dropped(), "the scheduler dropped a request"
        done = []
        for op in plan.cache:                           # as AsyncLLM._execute_cache_ops: write-backs first
            if type(op).__name__ == "WriteBackOp":
                for s, d in zip(_flat(op.src_pages), _flat(op.dst_pages)):
                    model.host[d] = list(model.device.get(s, [None] * PAGE))
                    counts["write_backs"] += 1
                counts["retracts"] += bool(op.is_retract)
                done.extend(int(i) for i in op.op_ids)
        if done:
            adapter.cache_ops_done(done)
        for op in plan.cache:
            if type(op).__name__ == "LoadBackOp":
                for s, d in zip(_flat(op.src_pages), _flat(op.dst_pages)):
                    model.device[d] = list(model.host.get(s, [None] * PAGE))
                    counts["load_backs"] += 1
        counts["plans"] += 1
        assert counts["plans"] < max_plans
        for op in plan.forward:
            request_ids = list(op.request_ids)
            if not request_ids:
                continue
            num_prefill = int(op.num_extends())
            pages = [list(p) for p in op.occupied_pages]
            for row in range(num_prefill):
                rid, start = request_ids[row], int(op.extend_prefix_lens[row])
                model.check(rid, pages[row], start)    # the earlier chunks of a chunked prefill
                for pos in range(start, start + int(op.input_lengths[row])):
                    model.write(pages[row], pos, rid)
            opened = {}
            for row in range(num_prefill, len(request_ids)):
                rid, st = request_ids[row], states[request_ids[row]]
                opened[rid] = len(st.input_ids) + st.current_decode_block * BLOCK
                model.check(rid, pages[row], opened[rid])
            token_results, reserve, finished = {}, {}, []
            for r in tn.run_plan(runner, op, states):  # as AsyncLLM._execute_forward_op
                st = states[r.rid]
                blocks = r.decode_blocks or 0
                if blocks:
                    row = request_ids.index(r.rid)
                    for pos in range(opened[r.rid], opened[r.rid] + blocks * BLOCK):
                        model.write(pages[row], pos, r.rid)
                for _ in range(blocks):
                    st.mark_decode_block_done()
                st.output_ids.extend(r.token_ids)
                if r.token_ids:
                    token_results[r.rid] = r.token_ids
                if r.finished:
                    st.finished_reason = r.finish_reason
                    finished.append(r.rid)
                elif r.reserve_tokens > 0 or r.update_reserve:
                    reserve[r.rid] = r.reserve_tokens
            # the ledger is exact: the space it counts as taken fills the pages the scheduler gave, to the last page
            acquired = runner.__dict__.get("_kv_acquired", {})
            for row, rid in enumerate(request_ids):
                if rid in acquired and not states[rid].finished:
                    assert -(-acquired[rid] // PAGE) == len(pages[row]), \
                        f"ledger of {rid}: {acquired[rid]} positions taken, {len(pages[row])} pages of {PAGE}"
            adapter.advance_forward(token_results=token_results, reserve_tokens=reserve, finished_ids=finished)
    assert not adapter.take_dropped()
    return runner, states, counts


def _prompts(n, lengths=(5, 13, 34, 16, 50, 21, 9, 40)):
    # distinct prompts, so that the radix tree never shares one request's pages with another's
    return {f"r{i}": [100 + 10 * i + (j % 7) for j in range(lengths[i % len(lengths)])] for i in range(n)}


# page = block, as the engine runs Nemotron (--block-length 32 --page-size 32), and pages of four blocks
GEOMETRIES = [(4, 64), (16, 24)]          # (page, device pages): eight requests take about 150 and 40 pages


@pytest.mark.parametrize("page,device_pages", GEOMETRIES)
@pytest.mark.parametrize("forwards", [1, 2])
@pytest.mark.parametrize("memory_admission", [False, True])
def test_a_pool_too_small_retracts_to_host_and_every_row_keeps_its_positions(page, device_pages, forwards,
                                                                            memory_admission):
    # eight requests of 5-50 prompt tokens and 12 blocks of 4 each, from a pool that holds about a third of them
    prompts = _prompts(8)
    runner, states, counts = _serve_host(prompts, max_new=12 * BLOCK, page=page, device_pages=device_pages,
                                         forwards=forwards, memory_admission=memory_admission)
    for rid, st in states.items():
        assert len(st.output_ids) == 12 * BLOCK and st.finished_reason == "length", rid
    if not memory_admission:
        assert counts["retracts"] > 0 and counts["load_backs"] > 0, counts
    assert runner._kv_acquired == {} and runner._kv_pending == {}


def test_long_lookahead_takes_more_than_a_page_and_still_fits_after_load_backs():
    # a lookahead of 8 blocks (32 positions) sends reserves above the page (16): a load-back's page must not be
    # counted as that reserve
    prompts = _prompts(8)
    runner, states, counts = _serve_host(prompts, max_new=12 * BLOCK, page=16, forwards=2, lookahead=8,
                                         device_pages=28)
    assert counts["retracts"] > 0 and counts["load_backs"] > 0, counts
    for rid, st in states.items():
        assert len(st.output_ids) == 12 * BLOCK, rid


def test_a_load_back_counts_the_page_it_took_not_the_reserve_sent_before_the_retraction():
    """ScheduleDecodeFromRetractedEvent acquires decode_input_tokens (the page), not the reserve the request's last result
    sent; before this fix the ledger counted that reserve. In the engine's geometry (page = block, plans of two forwards,
    two blocks of lookahead) the reserve pending at a retraction never exceeded a page in these harness runs (2026-11-01:
    17 and 22 load-backs, all at one page), so the old ledger over-reserved and never ran short; past a page it would
    count space the scheduler never gave."""
    runner = tn.make_plan_runner(tn._all_fast)
    runner._ledger_prefill("r", 20, 16)                     # the prompt's 20 positions and the page: 36
    assert runner._plan_reserve("r", 76, 0, 16) == 40       # a reserve past the page, sent ...
    runner._ledger_scheduled("r", loadback=True, page_size=16)   # ... then retracted and loaded back: 16 taken
    assert runner._kv_acquired["r"] == 52 and "r" not in runner._kv_pending
    assert runner._plan_reserve("r", 76, 0, 16) == 24
    runner._ledger_scheduled("r")                           # an ordinary schedule takes the reserve it was sent
    assert runner._kv_acquired["r"] == 76


def test_plan_requests_keep_their_slots_when_retracted_requests_hold_the_rest():
    runner = tn.make_plan_runner(tn._all_fast, max_num_seqs=2)
    slot_a = runner._paged_slot("a", ())                # an earlier plan held "a" ...
    runner._paged_slot("old", ())                       # ... and later "old", retracted since
    keep = {"b", "a"}                                   # this plan: "b" (new) before "a"
    slot_b = runner._paged_slot("b", keep)              # takes "old"'s slot, not "a"'s (used longer ago)
    assert runner._paged_slot("a", keep) == slot_a
    assert slot_b != slot_a and "old" not in runner._paged_request_slots


def test_table_rows_drop_pages_past_every_reachable_position():
    from types import SimpleNamespace

    runner = tn.make_plan_runner(tn._all_fast)
    runner.past_key_values.pages_per_sequence = 4       # positions 0..63
    state = SimpleNamespace(input_ids=[1] * 20, max_new_tokens=20)      # reaches 20 + 5 blocks of 4 = 40 positions
    rows = runner._table_rows(["r"], [[7, 8, 9, 10, 11, 12]], {"r": state})
    assert rows == [[7, 8, 9, 10]]
    deep = SimpleNamespace(input_ids=[1] * 40, max_new_tokens=40)       # reaches 80 positions: past the row
    with pytest.raises(RuntimeError, match="exceed the page table"):
        runner._table_rows(["r"], [[7, 8, 9, 10, 11, 12]], {"r": deep})
