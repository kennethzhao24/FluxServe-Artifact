"""--block-boundary-rows: preemption at block boundaries only.

A request that a plan leaves inside a block keeps its row in the following plans until the block ends; the rows that
blocks and requests free go to the residents the policy ranks best. The adapter pins such a row by sending its policy
value less ROW_PIN, and the native scheduler fills a plan's decode rows by priority. Checked on stubs (the values
sent), with the request policy's MLFQ and session orders, and end to end on plans of the real ``flux_scheduler`` with a
policy that re-ranks every request at every plan."""

from types import SimpleNamespace

import pytest

from fluxserve.backend.engine import scheduler_adapter
from fluxserve.backend.engine.executor import ForwardStepResult
from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.engine.scheduler_adapter import ROW_PIN, PagedSchedulerAdapter, PolicySchedulerAdapter
from fluxserve.backend.execution.runners.llada.plan_decode import run_decode_plan

L, MASK, EOS = 16, 9, 2


def _native_has_kept_rows():
    from flux_scheduler import SchedulerConfig

    return hasattr(SchedulerConfig(), "pinned_priority_below")


needs_kept_rows = pytest.mark.skipif(not _native_has_kept_rows(),
                                     reason="a flux_scheduler built without pinned_priority_below")


class _Policy:
    """The request policy's interface as the adapter uses it, with fixed values."""

    def __init__(self, values):
        self.base = dict(values)
        self.sent = dict(values)
        self.arrival = {rid: float(i) for i, rid in enumerate(values)}
        self.pending = {}

    def updates(self):
        out, self.pending = self.pending, {}
        self.sent.update(out)
        return out

    def admit(self, rid, prompt_tokens, emb=None, prefill=None, prior=None):
        self.base.setdefault(rid, 0.0)
        self.arrival.setdefault(rid, float(len(self.arrival)))

    def started(self, rid):
        pass

    def mask_vector(self, rid, emb):
        pass

    def block_done(self, rid, steps, feats):
        pass

    def block_progress(self, rid, forwards):
        pass

    def finish(self, rid, completed=False):
        for d in (self.base, self.sent, self.arrival):
            d.pop(rid, None)


def _stub_adapter(monkeypatch, policy, on=True):
    """A PolicySchedulerAdapter without a native scheduler: the priorities it sends are recorded."""
    sent = []
    adapter = object.__new__(PolicySchedulerAdapter)
    adapter.policy, adapter._log, adapter._deferred = policy, None, []
    adapter.defer_policy, adapter.overlap_policy, adapter.admission = False, False, None
    adapter.block_boundary_rows, adapter._pinned = on, set()
    adapter._active = set(policy.base)
    monkeypatch.setattr(PagedSchedulerAdapter, "advance_forward", lambda self, **kwargs: None)
    monkeypatch.setattr(PagedSchedulerAdapter, "next_plan", lambda self: SimpleNamespace(forward=[]))
    monkeypatch.setattr(PagedSchedulerAdapter, "update_priorities", lambda self, p: sent.append(dict(p)))
    return adapter, sent


def test_a_row_left_inside_a_block_is_pinned_until_its_block_ends(monkeypatch):
    adapter, sent = _stub_adapter(monkeypatch, _Policy({"a": 3.0, "b": 1.0, "c": 2.0}))
    adapter.advance_forward(block_open={"a": 2, "b": 0})
    assert sent == [{"a": 3.0 - ROW_PIN}] and adapter._pinned == {"a"}
    adapter.advance_forward(block_open={"a": 1, "c": 1})           # a still inside its block: nothing new for it
    assert sent[-1] == {"c": 2.0 - ROW_PIN} and adapter._pinned == {"a", "c"}
    adapter.advance_forward(block_open={"a": 0})                     # a's block ended: its policy value is back
    assert sent[-1] == {"a": 3.0} and adapter._pinned == {"c"}
    adapter.advance_forward(finished_ids=["c"])                     # finished: forgotten, nothing to send
    assert len(sent) == 3 and adapter._pinned == set()


def test_policy_updates_of_a_pinned_row_wait_for_its_block_boundary(monkeypatch):
    policy = _Policy({"a": 3.0, "b": 1.0})
    adapter, sent = _stub_adapter(monkeypatch, policy)
    adapter.advance_forward(block_open={"a": 1})
    policy.pending = {"a": 0.5, "b": 4.0}
    adapter.next_plan()
    assert sent[-1] == {"b": 4.0}                                    # a's new value is held back ...
    adapter.advance_forward(block_open={"a": 0})
    assert sent[-1] == {"a": 0.5}                                    # ... and sent at its block's end


def test_off_the_adapter_sends_what_it_sent_before(monkeypatch):
    policy = _Policy({"a": 3.0, "b": 1.0})
    adapter, sent = _stub_adapter(monkeypatch, policy, on=False)
    adapter.advance_forward(block_open={"a": 2})
    assert sent == [] and adapter._pinned == set()
    policy.pending = {"a": 0.5, "b": 4.0}
    adapter.next_plan()
    assert sent == [{"a": 0.5, "b": 4.0}]


def test_an_adapter_built_without_init_has_the_option_off():
    adapter = object.__new__(PolicySchedulerAdapter)
    assert adapter.block_boundary_rows is False and not adapter._pinned


@pytest.mark.parametrize("order", ["mlfq", "plas"])
def test_mlfq_and_plas_values_are_pinned_and_restored(monkeypatch, order):
    from flux_policy.policy import RequestPolicy

    now = [0.0]
    if order == "mlfq":
        policy = RequestPolicy("mlfq", mlfq_quantum=1, clock=lambda: now[0])
        rids = ["a", "b"]
    else:
        policy = RequestPolicy("fcfs", session="plas", clock=lambda: now[0])
        rids = ["s1/r0", "s2/r0"]
    for rid in rids:
        policy.admit(rid, 32)
        policy.started(rid)
    policy.updates()
    adapter, sent = _stub_adapter(monkeypatch, policy)
    adapter._active = set(rids)
    first = rids[0]
    before = policy.sent[first]
    adapter.advance_forward(block_open={first: 3})
    assert sent[-1] == {first: before - ROW_PIN}
    if order == "mlfq":                     # forwards spent inside the block raise its MLFQ level ...
        policy.block_progress(first, 3)
    else:                                   # ... and the other session's finished round lowers its attained service
        now[0] = 5.0
        policy.finish(rids[1], completed=True)
        policy.admit("s2/r1", 32)
        adapter._active.add("s2/r1")
    adapter.next_plan()
    assert all(first not in s for s in sent[1:])                    # ... but the pinned row keeps its pin
    adapter.advance_forward(block_open={first: 0})
    assert sent[-1] == {first: policy.sent[first]}
    if order == "mlfq":
        assert policy.sent[first] > before                           # the level it reached inside the block


def _spec():
    """rid: (prompt length, completion tokens before EOS, max_new_tokens, positions committed per forward)."""
    return {
        "r0": (5, 30, 96, 2),
        "r1": (37, 50, 96, 3),
        "r2": (32, 40, 96, 2),
        "r3": (3, 500, 40, 4),
        "r4": (70, 21, 96, 3),
        "r5": (15, 17, 96, 2),
        "r6": (16, 60, 96, 4),
        "r7": (9, 33, 96, 3),
    }


class _Rotating(_Policy):
    """Every request gets a new rank at every plan, so without kept rows residents are preempted mid-block."""

    def __init__(self, rids):
        super().__init__({rid: 0.0 for rid in rids})
        self.calls = 0

    def updates(self):
        live = sorted(self.base)
        self.calls += 1
        out = {rid: float((i * 5 + self.calls) % len(live)) for i, rid in enumerate(live)}
        self.base.update(out)
        self.sent.update(out)
        return out


def _serve(on, batch=3, resident=8, max_forwards=2):
    """Plans of the real native scheduler through PolicySchedulerAdapter, run by LLaDA's plan loop on a stub
    runner; the results are handled as AsyncLLM._execute_forward_op does, with --block-boundary-rows' block_open."""
    spec = _spec()
    rids = list(spec)
    policy = _Rotating(rids)
    adapter = PolicySchedulerAdapter(max_batch_size=batch, max_scheduled_tokens=4096, page_size=L,
                                     num_device_pages=256, max_model_len=1024, max_resident_requests=resident,
                                     decode_with_prefill=True, policy=policy, block_boundary_rows=on)
    states = {rid: RequestState(rid=rid, input_ids=[3] * spec[rid][0], max_new_tokens=spec[rid][2]) for rid in rids}
    slots: dict[str, int] = {}
    free = list(range(resident))

    def slot(rid):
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
    info = {"plans": 0, "left_inside": 0, "dropped_inside": 0, "max_rows": 0, "order_checks": 0}
    open_rows: set[str] = set()                 # rows the last plan left inside a block
    ready: set[str] = set()                     # residents past their prefill
    while any(not st.finished for st in states.values()):
        ops = list(adapter.next_plan().forward)
        assert ops, "the scheduler returned no forward operation while requests are unfinished"
        plan_decode: set[str] = set()
        block_open: dict[str, int] = {}
        token_results, reserve_tokens, finished_ids = {}, {}, []
        for op in ops:
            request_ids = list(op.request_ids)
            num_prefill = int(op.num_extends())
            results = [ForwardStepResult(rid=rid, token_ids=[], text="") for rid in request_ids[:num_prefill]]
            slot_indices = [slot(rid) for rid in request_ids]
            by_slot.update({s: rid for s, rid in zip(slot_indices, request_ids)})
            decode_rows = request_ids[num_prefill:]
            plan_decode.update(decode_rows)
            info["max_rows"] = max(info["max_rows"], len(decode_rows))
            if decode_rows:
                results += run_decode_plan(runner, op, num_prefill, slot_indices, states, tokenizer, forward_step,
                                           max_forwards=max_forwards, lookahead=2)
            for r in results:
                st = states[r.rid]
                if r.decode_blocks is not None:
                    for _ in range(r.decode_blocks):
                        st.mark_decode_block_done()
                    if not r.finished:
                        block_open[r.rid] = r.block_forwards
                st.output_ids.extend(r.token_ids)
                if r.token_ids:
                    token_results[r.rid] = r.token_ids
                if r.finished:
                    st.finished_reason = r.finish_reason
                    finished_ids.append(r.rid)
                    free.append(slots.pop(r.rid))
                elif r.reserve_tokens > 0 or r.update_reserve:
                    reserve_tokens[r.rid] = r.reserve_tokens
        # a row the previous plan left inside its block and this plan did not run was preempted mid-block
        info["dropped_inside"] += len(open_rows - plan_decode)
        if on and open_rows:                    # the rows the kept ones leave go by the policy's order
            # among requests that were decoding already: a new request without a prefill row comes first anyway
            # (the native scheduler's prefill-first classes, the same for every policy)
            values = adapter.policy.sent
            chosen = (plan_decode - open_rows) & ready
            passed = ready - plan_decode - open_rows - set(finished_ids)
            if chosen and passed and len(plan_decode) == batch:
                assert max(values[r] for r in chosen) <= min(values[r] for r in passed)
                info["order_checks"] += 1
        adapter.advance_forward(token_results=token_results, reserve_tokens=reserve_tokens,
                                finished_ids=finished_ids, block_open=block_open)
        open_rows = {rid for rid, f in block_open.items() if f > 0}
        info["left_inside"] += len(open_rows)
        ready = (ready | plan_decode | set(block_open)) - set(finished_ids)
        info["plans"] += 1
        assert info["plans"] < 5000
    return states, info


def _check_outputs(states):
    for rid, (prompt_len, n_out, max_new, _) in _spec().items():
        expected = [100 + i for i in range(min(n_out, max_new))]
        assert states[rid].output_ids == expected, rid
        assert states[rid].finished_reason == ("stop" if n_out < max_new else "length"), rid


def test_without_the_option_rows_are_preempted_mid_block():
    states, info = _serve(on=False)
    _check_outputs(states)
    assert info["left_inside"] > 0 and info["dropped_inside"] > 0


@needs_kept_rows
def test_with_the_option_no_row_is_preempted_mid_block():
    states, info = _serve(on=True)
    _check_outputs(states)
    assert info["max_rows"] <= 3
    assert info["left_inside"] > 0                                   # plans did end inside blocks ...
    assert info["dropped_inside"] == 0                               # ... and those rows always ran next
    assert info["order_checks"] > 0


def test_the_flag_needs_a_policy_and_plans():
    from fluxserve.cli.launch import build_parser

    parser = build_parser()
    args = parser.parse_args(["launch", "--model", "m", "--block-boundary-rows", "--decode-plan-forwards", "2",
                              "--request-policy", "mlfq", "--scheduler-policy", "paged"])
    assert args.block_boundary_rows is True
    assert parser.parse_args(["launch", "--model", "m"]).block_boundary_rows is False


def test_row_pin_sorts_before_every_policy_value():
    from flux_policy.policy import FIRST_BLOCK

    arrival_like = 2.0e9                                             # an epoch-seconds scale
    assert arrival_like - ROW_PIN < FIRST_BLOCK - 1e10 < 0.0
    assert scheduler_adapter.ROW_PIN == ROW_PIN


def _native(pinned_below=None):
    from flux_scheduler import Scheduler, SchedulerConfig

    cfg = SchedulerConfig()
    cfg.page_size = cfg.decode_input_tokens = L
    cfg.max_batch_size, cfg.max_resident_requests, cfg.max_scheduled_tokens = 2, 8, 4096
    cfg.num_device_pages = 64
    cfg.disable_l2_cache = cfg.disable_prefix_cache = True
    cfg.decode_with_prefill = True
    if pinned_below is not None:
        cfg.pinned_priority_below = pinned_below
    return Scheduler(cfg)


def _short(scheduler, rids):
    """Prompts shorter than a page: no prefill row, the first plan already decodes them."""
    from flux_scheduler import RequestSpec

    for rid in rids:
        spec = RequestSpec()
        spec.request_id, spec.tokens, spec.prefill_length = rid, [3, 4, 5], 0
        scheduler.submit_requests([spec])


def _set(scheduler, priorities):
    from flux_scheduler import ExecutionEvent, ForwardEvent

    event = ExecutionEvent()
    for rid, p in priorities.items():
        ev = ForwardEvent.UpdatePriority()
        ev.request_id, ev.priority = rid, p
        event.add_event(ev)
    scheduler.advance(event)


def _rows(scheduler):
    return sorted(rid for op in scheduler.next_execution_plan().forward for rid in op.request_ids)


@needs_kept_rows
@pytest.mark.parametrize("kept", [False, True])
def test_kept_rows_come_before_new_requests_without_a_prefill_row(kept):
    scheduler = _native(-0.5 * ROW_PIN if kept else None)
    _short(scheduler, ["a", "b"])
    assert _rows(scheduler) == ["a", "b"]
    _set(scheduler, {"a": -ROW_PIN, "b": -ROW_PIN})                 # both left inside a block
    _short(scheduler, ["c", "d"])                                    # new requests that need no prefill row
    # without the threshold the new requests come first (prefill-first classes) and take both rows
    assert _rows(scheduler) == (["a", "b"] if kept else ["c", "d"])


@needs_kept_rows
def test_the_default_threshold_changes_no_plan():
    from flux_scheduler import SchedulerConfig

    assert SchedulerConfig().pinned_priority_below == float("-inf")
    scheduler = _native()
    _short(scheduler, ["a", "b", "c"])
    _set(scheduler, {"c": -ROW_PIN})
    assert _rows(scheduler) == ["a", "c"]                            # priority within the class, as before
