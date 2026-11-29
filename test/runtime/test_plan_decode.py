"""Plans of a fixed number of forwards (``runners/llada/plan_decode.py``) on a stub runner.

The stub decodes deterministically (a row commits ``speed`` masked positions per forward and needs one more
forward to finish a block), so the outputs and the per-block step counts must not depend on the plan
length, on the look-ahead, or on which requests share a plan. The driver stands in for the engine loop
(``AsyncLLM._execute_forward_op``) and for the native scheduler's page accounting: each scheduled decode
acquires the reserve the previous plan asked for, and the prefill acquires ``spare`` blocks on top (1 in the
scheduler, see ``test_sched_reserve_lookahead.py``; 0 is the tightest case)."""

from types import SimpleNamespace

import pytest
import torch

from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.execution.runners.llada.plan_decode import run_decode_plan

L, MASK, EOS = 8, 9, 2


class _Stats:
    """Per-slot step counter with the interface of ``BlockStatsAccumulator``."""

    def __init__(self, num_slots):
        self.steps = [0] * num_slots

    def begin(self, seq_ids):
        for s in seq_ids.tolist():
            self.steps[s] = 0

    def collect(self, seq_ids):
        return [(self.steps[s], {"slot": s}) for s in seq_ids.tolist()]


class _Runner:
    block_length = L
    device = "cpu"
    decoder = SimpleNamespace(mask_id=MASK, eos_id=EOS, eos_ids=(EOS,))
    past_key_values = SimpleNamespace(page_size=L)
    model = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=1)))

    def __init__(self, num_slots, with_stats=True):
        self.server_args = SimpleNamespace(max_num_seqs=num_slots)
        self.block_stats = _Stats(num_slots) if with_stats else None

    def _make_decode_loop_state(self, num_rows):
        return SimpleNamespace(max_block_iters=L + 1), None


def _requests():
    """(prompt length, completion tokens before EOS, max_new_tokens, masked positions committed per forward)."""
    return {
        "a": (5, 2, 64, 1),        # prompt tail in block 0, ends in block 0
        "b": (19, 30, 64, 2),      # 16 prefilled, tail of 3, several blocks
        "c": (16, 21, 64, 3),      # block-aligned prompt
        "d": (3, 100, 20, 8),      # stops at max_new_tokens
        "e": (40, 13, 64, 5),
        "f": (7, 9, 64, 1),        # slow first block
    }


def _target(prompt_len, n_out, total):
    """The request's final token at every position: prompt, completion, then EOS."""
    return [3] * prompt_len + [100 + i for i in range(n_out)] + [EOS] * (total - prompt_len - n_out)


def _serve(max_forwards, lookahead, rows_per_plan=None, ignore_eos=False, with_stats=True, spare=1,
           early_stop=False):
    spec = _requests()
    rids = list(spec)
    slot = {rid: i for i, rid in enumerate(rids)}
    runner = _Runner(len(rids), with_stats)
    states = {rid: RequestState(rid=rid, input_ids=[3] * spec[rid][0], max_new_tokens=spec[rid][2],
                                ignore_eos=ignore_eos) for rid in rids}
    target = {slot[rid]: _target(spec[rid][0], spec[rid][1], 400) for rid in rids}
    speed = {slot[rid]: spec[rid][3] for rid in rids}

    def forward_step(x, seq_ids, decoding_start, total_length, num_layers, prompt_lengths, edit_budget, row_state):
        for s in seq_ids.tolist():
            start = int(decoding_start[s])
            assert start + L <= total_length
            masked = (x.data[s, start : start + L] == MASK).nonzero().flatten().tolist()
            if runner.block_stats is not None:
                runner.block_stats.steps[s] += 1
            if not masked:                      # forward on the final tokens: the block is finished
                decoding_start[s] += L
                if early_stop and EOS in x.data[s, start : start + L].tolist():
                    decoding_start[s] = total_length    # what the runners' early stop does at an EOS
                continue
            for pos in masked[: speed[s]]:
                x.data[s, start + pos] = target[s][start + pos]

    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
    pages = {rid: states[rid].aligned_prefill_length(L) // L + spare for rid in rids}
    reserve = {rid: L for rid in rids}          # set by the prefill event: one block
    out = {rid: {"blocks": [], "reason": None, "paused": 0, "multi": 0} for rid in rids}
    plans = turn = total_forwards = 0
    while any(not st.finished for st in states.values()):
        live = [rid for rid in rids if not states[rid].finished]
        if rows_per_plan:                       # a rotating subset: requests are preempted between plans
            live = (live[turn % len(live):] + live[: turn % len(live)])[:rows_per_plan]
            turn += 1
        for rid in live:                        # the scheduler acquires the reserve at the schedule event
            pages[rid] += reserve[rid] // L
        op = SimpleNamespace(request_ids=live, occupied_pages=[[0] * pages[rid] for rid in live])
        results = run_decode_plan(runner, op, 0, [slot[rid] for rid in live], states, tokenizer, forward_step,
                                  max_forwards=max_forwards, lookahead=lookahead)
        plans += 1
        assert [r.rid for r in results] == live
        assert max(r.forwards for r in results) <= max_forwards
        total_forwards += max(r.forwards for r in results)
        for r in results:
            st = states[r.rid]
            assert r.decode_blocks == len(r.blocks_stats or []) or not with_stats
            for _ in range(r.decode_blocks):
                st.mark_decode_block_done()
            st.output_ids.extend(r.token_ids)
            out[r.rid]["blocks"] += [steps for steps, _ in (r.blocks_stats or [])]
            out[r.rid]["paused"] += r.block_forwards > 0
            out[r.rid]["multi"] += r.decode_blocks > 1
            if r.finished:
                st.finished_reason = out[r.rid]["reason"] = r.finish_reason
                assert st.partial_block_forwards == 0
            else:
                assert r.update_reserve and r.reserve_tokens % L == 0
                reserve[r.rid] = r.reserve_tokens
                start = st.aligned_prefill_length(L) + st.current_decode_block * L
                # after the next acquire the current block is covered, by at most ``lookahead`` blocks
                cover = pages[r.rid] * L + r.reserve_tokens
                assert start + L <= cover <= start + max(lookahead, (pages[r.rid] * L - start) // L) * L
                assert st.partial_block_forwards == r.block_forwards
        assert plans < 2000
    for rid in rids:
        out[rid]["tokens"] = states[rid].output_ids
    return out, plans, total_forwards


def _expected_tokens(rid, ignore_eos=False):
    prompt_len, n_out, max_new, _ = _requests()[rid]
    if not ignore_eos:
        return [100 + i for i in range(min(n_out, max_new))], ("stop" if n_out < max_new else "length")
    tokens = [100 + i for i in range(n_out)] + [EOS] * max_new
    return tokens[:max_new], "length"


REFERENCE = None


def _reference():
    global REFERENCE
    if REFERENCE is None:
        REFERENCE = _serve(10**6, 1, spare=0)   # one block per row and plan: today's engine
    return REFERENCE


def test_block_synchronous_setting_matches_the_expected_outputs():
    out, plans, _ = _reference()
    for rid, o in out.items():
        tokens, reason = _expected_tokens(rid)
        assert (o["tokens"], o["reason"]) == (tokens, reason), rid
        assert o["paused"] == 0 and o["multi"] == 0
    # block "a": 5 prompt positions, 3 masked ones at one per forward, and the finishing forward
    assert out["a"]["blocks"] == [4]
    assert out["f"]["blocks"][0] == 2           # 7 prompt positions, 1 masked one
    # "b": 3 prompt positions and 5 masked ones at two per forward, then full blocks: the count starts
    # from zero in every block
    assert out["b"]["blocks"] == [4, 5, 5, 5, 5]


@pytest.mark.parametrize("max_forwards", [1, 2, 3, 5, 8, 32])
@pytest.mark.parametrize("lookahead", [1, 2, 4])
@pytest.mark.parametrize("rows_per_plan", [None, 2])
@pytest.mark.parametrize("spare", [0, 1])
def test_outputs_and_block_steps_do_not_depend_on_the_plan(max_forwards, lookahead, rows_per_plan, spare):
    ref, _, _ = _reference()
    out, plans, _ = _serve(max_forwards, lookahead, rows_per_plan, spare=spare)
    for rid in ref:
        assert out[rid]["tokens"] == ref[rid]["tokens"], rid
        assert out[rid]["reason"] == ref[rid]["reason"], rid
        assert out[rid]["blocks"] == ref[rid]["blocks"], rid     # steps of a block add up across a pause
    if max_forwards <= 3:
        assert sum(o["paused"] for o in out.values()) > 0
    if lookahead == 1 and spare == 0:
        assert sum(o["multi"] for o in out.values()) == 0


def test_rows_run_through_blocks_inside_a_plan():
    ref, ref_plans, ref_forwards = _reference()
    out, plans, forwards = _serve(32, 4)
    assert sum(o["multi"] for o in out.values()) > 0
    assert plans < ref_plans and forwards < ref_forwards        # fewer, fuller plans for the same work


def test_ignore_eos_and_no_statistics():
    out, _, _ = _serve(3, 2, ignore_eos=True, with_stats=False)
    for rid, o in out.items():
        tokens, reason = _expected_tokens(rid, ignore_eos=True)
        assert (o["tokens"], o["reason"]) == (tokens, reason), rid


@pytest.mark.parametrize("max_forwards", [1, 3, 32])
def test_the_block_start_does_not_depend_on_where_the_forward_left_it(max_forwards):
    # ignore_eos: the request goes on after a block with an EOS, from the block that follows it
    out, _, _ = _serve(max_forwards, 2, ignore_eos=True, early_stop=True)
    for rid, o in out.items():
        tokens, reason = _expected_tokens(rid, ignore_eos=True)
        assert (o["tokens"], o["reason"]) == (tokens, reason), rid


def test_policy_counts_forwards_spent_in_a_paused_block():
    from flux_policy.policy import RequestPolicy

    policy = RequestPolicy("oracle", oracle={"r": [10, 20, 30], "s": [5]})
    policy.admit("r", 12)
    policy.block_done("r", 10, {})              # admission does not rank; the first block does
    assert policy.base["r"] == 50.0
    policy.block_progress("r", 7)
    assert policy.base["r"] == 43.0
    policy.block_done("r", 20, {})
    assert policy.base["r"] == 30.0             # a finished block clears the in-block count
    policy.block_progress("r", 100)
    assert policy.base["r"] == 1.0
    policy.block_progress("r", 0)
    assert policy.base["r"] == 30.0
    policy.finish("r")
    assert "r" not in policy.in_block and "r" not in policy.memo


def test_policy_predicts_once_per_block():
    # block_progress comes after every plan that leaves the request inside a block: with plans of one
    # forward that is every forward, and the retrieval behind the prediction costs about 0.1 ms a request
    from flux_policy.policy import RequestPolicy

    calls = []

    class _Model:
        prompts = None

        def expected_remaining_steps(self, st):
            calls.append(st.blocks_done)
            return 100.0 - 10.0 * st.blocks_done

    policy = RequestPolicy("srpt", _Model())
    policy.admit("r", 12)
    assert policy.base["r"] == 100.0
    for forwards in (1, 2, 3):
        policy.block_progress("r", forwards)
        assert policy.base["r"] == 100.0 - forwards
    assert calls == [0]
    policy.block_done("r", 4, {})
    assert policy.base["r"] == 90.0
    policy.block_progress("r", 5)
    policy.block_progress("r", 0)
    assert policy.base["r"] == 90.0 and calls == [0, 1]


# --- the loop's state lives in the KV slot between plans (PlanState) -----------

def _serve_slots(max_forwards, lookahead, num_slots, rows_per_plan, abort_at=None, release=True, same_rid=False,
                 lose_at=None):
    """As ``_serve`` with fewer KV slots than requests. A request takes a free slot at its first plan and
    gives it back when it ends, as the runners do (``_paged_slot`` / ``_release_paged_slot``), so the row of a
    slot still holds the previous owner's tokens when the next request takes it.

    ``abort_at``: at that plan the first request that is paused mid-block is dropped and a new request
    takes its place in the queue (with the dropped request's id if ``same_rid``); ``release`` says whether
    the runner's release hook is called for the dropped request. ``lose_at``: at that plan the release hook
    is called for a paused request that then goes on, as if its slot's row were lost."""
    from fluxserve.backend.execution.runners.llada.plan_decode import plan_state, release_plan_slot

    spec = dict(_requests())
    order = list(spec)
    runner = _Runner(num_slots)
    states = {rid: RequestState(rid=rid, input_ids=[3] * spec[rid][0], max_new_tokens=spec[rid][2]) for rid in order}
    slot_of, free, by_slot = {}, list(range(num_slots)), {}
    loads = []
    state_of_plan = plan_state(runner)
    load = state_of_plan.load
    state_of_plan.load = lambda rows, stats: (loads.extend(r.rid for r in rows), load(rows, stats))[1]

    def forward_step(x, seq_ids, decoding_start, total_length, num_layers, prompt_lengths, edit_budget, row_state):
        assert edit_budget is None and row_state is None
        for s in seq_ids.tolist():
            prompt_len, n_out, _, speed = spec[by_slot[s].rid]
            assert int(prompt_lengths[s]) == prompt_len
            start = int(decoding_start[s])
            target = _target(prompt_len, n_out, start + L)
            masked = (x.data[s, start : start + L] == MASK).nonzero().flatten().tolist()
            runner.block_stats.steps[s] += 1
            if not masked:
                decoding_start[s] += L
                continue
            for pos in masked[:speed]:
                x.data[s, start + pos] = target[start + pos]

    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "")
    pages = {rid: states[rid].aligned_prefill_length(L) // L + 1 for rid in order}
    reserve = {rid: L for rid in order}
    done, dropped, plans, turn = {}, [], 0, 0
    steps = {}                                          # per request: the steps of each finished block
    while order:
        for rid in order:                               # admission: the oldest waiting requests take the free slots
            if rid not in slot_of and free:
                slot_of[rid] = free.pop(0)
                by_slot[slot_of[rid]] = states[rid]
        active = [rid for rid in order if rid in slot_of]
        if plans == abort_at:
            victim = next(rid for rid in active if states[rid].partial_block_forwards > 0)
            order.remove(victim)
            slot = slot_of.pop(victim)
            if release:
                release_plan_slot(runner, slot)
            free.append(slot)
            dropped.append(victim)
            new = victim if same_rid else victim + "2"   # a new request: it takes the slot that was just freed
            spec[new] = (11, 14, 64, 2)
            states[new] = RequestState(rid=new, input_ids=[3] * 11, max_new_tokens=64)
            pages[new], reserve[new] = 11 // L + 1, L
            order.insert(0, new)
            abort_at = None
            continue
        if plans == lose_at:
            victim = next(rid for rid in active if states[rid].partial_block_forwards > 0)
            release_plan_slot(runner, slot_of[victim])
            lose_at = None
        live = (active[turn % len(active):] + active[: turn % len(active)])[:rows_per_plan]
        turn += 1
        for rid in live:
            pages[rid] += reserve[rid] // L
        op = SimpleNamespace(request_ids=live, occupied_pages=[[0] * pages[rid] for rid in live])
        results = run_decode_plan(runner, op, 0, [slot_of[rid] for rid in live], states, tokenizer, forward_step,
                                  max_forwards=max_forwards, lookahead=lookahead)
        plans += 1
        for r in results:
            st = states[r.rid]
            for _ in range(r.decode_blocks):
                st.mark_decode_block_done()
            st.output_ids.extend(r.token_ids)
            steps.setdefault(id(st), []).extend(n for n, _ in r.blocks_stats)
            reserve[r.rid] = r.reserve_tokens
            if r.finished:
                st.finished_reason = r.finish_reason
                done[r.rid] = (st.output_ids, r.finish_reason, steps[id(st)])
                order.remove(r.rid)
                slot = slot_of.pop(r.rid)
                release_plan_slot(runner, slot)
                free.append(slot)
        assert plans < 4000
    return done, loads, spec, dropped


def _expected(spec, rid):
    _, n_out, max_new, _ = spec[rid]
    return [100 + i for i in range(min(n_out, max_new))], ("stop" if n_out < max_new else "length")


def _reference_steps(rid):
    return _reference()[0][rid]["blocks"]


@pytest.mark.parametrize("max_forwards", [1, 2, 5, 32])
@pytest.mark.parametrize("num_slots,rows_per_plan", [(2, 2), (3, 2), (4, 1)])
def test_a_slot_is_reused_after_its_request_ends(max_forwards, num_slots, rows_per_plan):
    done, loads, spec, _ = _serve_slots(max_forwards, 2, num_slots, rows_per_plan)
    assert set(done) == set(spec)
    for rid in spec:
        assert done[rid][:2] == _expected(spec, rid), rid
        assert done[rid][2] == _reference_steps(rid), rid
    # a row is written once, when its request takes the slot: pauses and preemptions do not load it again
    assert sorted(loads) == sorted(spec)


@pytest.mark.parametrize("max_forwards", [1, 2, 3])
@pytest.mark.parametrize("release", [True, False])
@pytest.mark.parametrize("same_rid", [False, True])
def test_a_slot_is_reused_after_an_abort_in_a_paused_block(max_forwards, release, same_rid):
    done, loads, spec, dropped = _serve_slots(max_forwards, 2, 2, 2, abort_at=3, release=release, same_rid=same_rid)
    assert len(dropped) == 1
    new = dropped[0] if same_rid else dropped[0] + "2"
    for rid in spec:
        if rid not in dropped or same_rid:              # with the same id, the entry is the new request's
            assert done[rid][:2] == _expected(spec, rid), rid
    # the new request's blocks count from zero although the dropped one left a block half done in the slot:
    # 3 prompt positions and 5 masked ones at two per forward, then 8 masked ones
    assert done[new][2] == [4, 5, 5]
    assert len(loads) == len(_requests()) + 1


def test_a_paused_block_that_left_its_slot_is_decoded_again(caplog):
    done, loads, spec, _ = _serve_slots(2, 2, 3, 2, lose_at=4)
    for rid in spec:
        assert done[rid][:2] == _expected(spec, rid), rid
    assert len(loads) == len(spec) + 1                  # the request whose row was lost is loaded twice
    assert "decoding it again" in caplog.text
