"""The plan loop every model family shares (execution/plan_loop.py), on a fake model: one host
read a forward, the overlap hook after each launch, a finished block's bookkeeping (EOS, the token limit, pages that do not
cover the next block), paused blocks' forwards, the first forward's vectors reported once, and the order of the rows that
go on. The families' own parts are checked by their suites (test_plan_decode*.py, test_nemotron_fa4.py,
test_diffusion_gemma_serving.py)."""

from types import SimpleNamespace

import pytest
import torch

from fluxserve.backend.execution.plan_loop import fail, run_plan

UNIT, PAGE, EOS, MASK = 4, 4, 99, 0


class Counted:
    """A flags tensor whose host read is counted."""

    def __init__(self, values, reads):
        self.values, self.reads = values, reads

    def cpu(self):
        self.reads.append(len(self.values))
        return SimpleNamespace(tolist=lambda: list(self.values))


class FakeModel:
    """Each request needs ``speed[rid]`` forwards a block; block k of a request holds tokens 10*k+1 .. 10*k+4, with an
    EOS at ``eos[rid]`` = (block, position)."""

    unit, page_size, eos_ids, drop_id, collect_stats, check_cover = UNIT, PAGE, frozenset({EOS}), MASK, False, True

    def __init__(self, speed, eos=None, continue_last=False):
        self.speed, self.eos, self.continue_last = speed, eos or {}, continue_last
        self.runner = SimpleNamespace(_ovh_mid=None, plan_wait_hook=None)
        self.reads, self.orders, self.hooks = [], [], []
        self.runner.plan_wait_hook = lambda: self.hooks.append(1)

    def cover(self, pages, slot, page_size):
        return len(pages) * page_size

    def block_start(self, state):
        return len(state.input_ids) + state.current_decode_block * UNIT

    def open(self, rows):
        for r in rows:
            r.model = SimpleNamespace(steps=-r.begin, block=r.state.current_decode_block)

    def forward(self, live, forward):
        self.orders.append([r.rid for r in live])

    def first_rows(self, live, forward):
        return [p for p, r in enumerate(live) if r.state.current_decode_block == 0 and r.begin == 0] if forward == 1 else []

    def vectors(self, live, out, positions):
        return torch.tensor([[float(p), 1.0] for p in positions])

    def step(self, live, out, forward):
        for r in live:
            r.model.steps += 1
        return Counted([int(r.model.steps >= self.speed[r.rid]) for r in live], self.reads)

    def read(self, live, host, forward, started):
        return [r for r, d in zip(live, host) if d]

    def idle(self, live, forward):
        pass

    def blocks(self, done, host):
        out = []
        for r in done:
            k = r.model.block
            block = [10 * k + i + 1 for i in range(UNIT)]
            if self.eos.get(r.rid, (None,))[0] == k:
                block[self.eos[r.rid][1]] = EOS
            out.append(block)
        return out

    def block_stats(self, done):
        return [None] * len(done)

    def completion(self, r, block):
        room = max(0, r.state.max_new_tokens - len(r.state.output_ids) - len(r.tokens))
        return block[:room], None

    def published(self, r, block):
        pass

    def advance(self, go_on, done, forward):
        for r in done:
            r.model.steps, r.model.block = 0, r.model.block + 1

    def end(self, rows, live, forwards):
        pass

    def check(self, live, forwards):
        pass

    def reserve(self, r, lookahead, max_forwards):
        return 0

    def close(self, rows, live):
        self.closed = [r.rid for r in live]

    def extra(self, r):
        return {}


def _state(rid, max_new, block=0, carried=0):
    return SimpleNamespace(rid=rid, input_ids=[7] * 3, output_ids=[], max_new_tokens=max_new, ignore_eos=False,
                           finished=False, current_decode_block=block, partial_block_forwards=carried)


def _plan(model, states, pages, max_forwards):
    rids = list(states)
    op = SimpleNamespace(request_ids=rids, occupied_pages=[list(range(pages[r])) for r in rids])
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
    return {r.rid: r for r in run_plan(model, op, 0, list(range(len(rids))), states, tokenizer,
                                       max_forwards=max_forwards, lookahead=2)}


def test_one_read_and_one_hook_a_forward_and_the_bookkeeping():
    model = FakeModel({"a": 2, "b": 3})
    states = {"a": _state("a", 8), "b": _state("b", 8)}
    out = _plan(model, states, {"a": 8, "b": 8}, max_forwards=5)
    assert len(model.reads) == len(model.hooks) == 4 + 1      # a leaves after forward 4; b runs to forward 5
    a, b = out["a"], out["b"]
    assert a.finished and a.finish_reason == "length" and a.token_ids == [1, 2, 3, 4, 11, 12, 13, 14]
    assert a.decode_blocks == 2 and a.forwards == 4 and a.block_forwards == 0 and a.reserve_tokens == 0
    assert not b.finished and b.decode_blocks == 1 and b.token_ids == [1, 2, 3, 4]
    assert b.block_forwards == 2 and states["b"].partial_block_forwards == 2 and b.forwards == 5
    assert model.closed == ["b"]
    assert a.mask_vector.tolist() == [0.0, 1.0] and b.mask_vector.tolist() == [1.0, 1.0]   # read when the plan ends


def test_an_eos_ends_the_request_and_drops_what_follows():
    model = FakeModel({"a": 1}, eos={"a": (1, 2)})
    out = _plan(model, {"a": _state("a", 40)}, {"a": 16}, max_forwards=8)
    assert out["a"].finished and out["a"].finish_reason == "stop" and out["a"].token_ids == [1, 2, 3, 4, 11, 12]


def test_a_row_without_pages_for_its_next_block_leaves_at_the_boundary():
    model = FakeModel({"a": 1})
    out = _plan(model, {"a": _state("a", 40)}, {"a": 2}, max_forwards=8)      # 8 positions: the prompt and one block
    a = out["a"]
    assert not a.finished and a.decode_blocks == 1 and a.block_forwards == 0 and a.forwards == 1
    assert len(model.reads) == 1


def test_a_paused_block_counts_its_earlier_forwards():
    model = FakeModel({"a": 3})
    out = _plan(model, {"a": _state("a", 40, carried=2)}, {"a": 16}, max_forwards=2)
    a = out["a"]                                                 # 2 earlier + 1: the block ends at the first forward
    assert a.decode_blocks == 1 and a.block_forwards == 1 and a.mask_vector is None


@pytest.mark.parametrize("continue_last", [False, True])
def test_the_rows_that_go_on_keep_their_place_or_follow(continue_last):
    model = FakeModel({"a": 1, "b": 2}, continue_last=continue_last)
    _plan(model, {"a": _state("a", 40), "b": _state("b", 40)}, {"a": 16, "b": 16}, max_forwards=2)
    assert model.orders[1] == (["b", "a"] if continue_last else ["a", "b"])


def test_a_request_whose_pages_miss_its_block_fails_alone():
    model = FakeModel({"a": 1, "b": 1})
    out = _plan(model, {"a": _state("a", 40), "b": _state("b", 40)}, {"a": 1, "b": 16}, max_forwards=2)
    a, b = out["a"], out["b"]
    assert a.finished and a.finish_reason == "error" and "KV pages cover" in a.error and a.token_ids == []
    assert b.error is None and b.decode_blocks == 2 and all(order == ["b"] for order in model.orders)


class StuckModel(FakeModel):
    """FakeModel whose ``stuck`` rows never finish their block and fail at the host read of forward ``at``
    (``where``: in ``read``, in ``idle`` or after the loop in ``check``)."""

    def __init__(self, speed, stuck, at, where):
        super().__init__(speed)
        self.stuck, self.at, self.where = stuck, at, where

    def _fail(self, live, forward):
        for r in live:
            if r.rid in self.stuck and forward >= self.at:
                fail(r, "its block cannot finish")

    def read(self, live, host, forward, started):
        if self.where == "read":
            self._fail(live, forward)
        return [r for r, d in zip(live, host) if d and r.rid not in self.stuck]

    def idle(self, live, forward):
        if self.where == "idle":
            self._fail(live, forward)

    def check(self, live, forwards):
        if self.where == "check":
            self._fail(live, forwards)


@pytest.mark.parametrize("where,b_speed,fails_at", [("read", 1, 2), ("idle", 2, 3), ("check", 1, None)])
def test_a_row_that_fails_leaves_the_plan_and_the_others_go_on(where, b_speed, fails_at):
    # idle runs after a forward that finished no block: with b finishing every other forward, the third
    model = StuckModel({"a": 2, "b": b_speed}, stuck={"a"}, at=2, where=where)
    states = {"a": _state("a", 40), "b": _state("b", 40)}
    out = _plan(model, states, {"a": 16, "b": 40}, max_forwards=4)
    a, b = out["a"], out["b"]
    assert a.finished and a.finish_reason == "error" and a.error == "request a: its block cannot finish"
    assert a.token_ids == [] and a.reserve_tokens == 0 and states["a"].partial_block_forwards == 0
    assert b.error is None and not b.finished and b.decode_blocks == 4 // b_speed and b.forwards == 4
    with_a = [k + 1 for k, order in enumerate(model.orders) if "a" in order]
    assert with_a == list(range(1, (fails_at or 4) + 1))   # in no forward after the one it failed in
    assert "a" not in model.closed                      # and not kept as a paused row


def test_a_plan_with_free_rows_runs_the_idle_length():
    """--decode-plan-forwards-idle: T_idle forwards while the plan's decode rows leave forward rows free, T once
    every row is taken; without it (or below T) every plan runs T."""
    from fluxserve.backend.execution.plan_loop import plan_forwards

    args = SimpleNamespace(decode_plan_forwards=2, decode_plan_forwards_idle=4, max_forward_batch=32, max_num_seqs=256)
    assert [plan_forwards(args, n) for n in (1, 31, 32)] == [4, 4, 2]
    args.max_forward_batch = None                                        # B_f falls back to --max-num-seqs
    assert [plan_forwards(args, n) for n in (31, 255, 256)] == [4, 4, 2]
    for idle in (0, 2, 1):
        assert plan_forwards(SimpleNamespace(decode_plan_forwards=2, decode_plan_forwards_idle=idle,
                                             max_forward_batch=32, max_num_seqs=256), 1) == 2
    assert plan_forwards(SimpleNamespace(decode_plan_forwards=0, decode_plan_forwards_idle=4,
                                         max_forward_batch=32, max_num_seqs=256), 1) == 0
    assert plan_forwards(SimpleNamespace(decode_plan_forwards=2, max_forward_batch=32, max_num_seqs=256), 1) == 2


def test_an_idle_length_plan_runs_its_forwards():
    """run_plan takes the length plan_forwards chose: rows that need 4 forwards finish their block in one plan."""
    from fluxserve.backend.execution.plan_loop import plan_forwards

    args = SimpleNamespace(decode_plan_forwards=2, decode_plan_forwards_idle=4, max_forward_batch=32, max_num_seqs=256)
    model = FakeModel({"a": 4})
    out = _plan(model, {"a": _state("a", 40)}, {"a": 16}, max_forwards=plan_forwards(args, 1))
    assert out["a"].forwards == 4 and out["a"].decode_blocks == 1 and out["a"].block_forwards == 0
    model = FakeModel({"a": 4})
    out = _plan(model, {"a": _state("a", 40)}, {"a": 16}, max_forwards=plan_forwards(args, 32))   # rows full: T
    assert out["a"].forwards == 2 and out["a"].decode_blocks == 0 and out["a"].block_forwards == 2


def test_a_full_plan_under_a_long_queue_runs_the_busy_length():
    """--decode-plan-forwards-busy: T_busy forwards when every row is taken and at least --decode-plan-busy-queue
    requests (default B_f) wait outside the plan; free rows keep T_idle whatever the queue; a queue not known keeps T."""
    from fluxserve.backend.execution.plan_loop import plan_forwards

    args = SimpleNamespace(decode_plan_forwards=2, decode_plan_forwards_idle=4, decode_plan_forwards_busy=1,
                           decode_plan_busy_queue=0, max_forward_batch=32, max_num_seqs=256)
    assert [plan_forwards(args, 31, 100), plan_forwards(args, 32, 31), plan_forwards(args, 32, 32)] == [4, 2, 1]
    assert plan_forwards(args, 32, None) == 2
    args.decode_plan_busy_queue = 5
    assert (plan_forwards(args, 32, 5), plan_forwards(args, 32, 4)) == (1, 2)
    args.decode_plan_forwards_busy = 2                                   # not below T: off
    assert plan_forwards(args, 32, 100) == 2
    args.decode_plan_forwards_busy, args.decode_plan_forwards_idle = 1, 0  # busy without idle
    assert (plan_forwards(args, 31, 100), plan_forwards(args, 32, 100)) == (2, 1)


def test_plans_run_the_queued_length_while_requests_wait_for_a_place():
    """--decode-plan-forwards-queued: T_queued forwards while the engine holds more live requests than --max-num-seqs
    (``waiting`` above 0), before the idle and busy steps; no one waiting, or a count not known, leaves the plan to the
    rows' rules."""
    from fluxserve.backend.execution.plan_loop import plan_forwards

    args = SimpleNamespace(decode_plan_forwards=4, decode_plan_forwards_queued=8, max_forward_batch=32, max_num_seqs=256)
    assert [plan_forwards(args, 32, None, 1), plan_forwards(args, 32, None, 0), plan_forwards(args, 32)] == [8, 4, 4]
    assert plan_forwards(args, 31, None, 3) == 8
    args.decode_plan_forwards_idle = 6
    assert (plan_forwards(args, 31, None, 0), plan_forwards(args, 31, None, 2)) == (6, 8)
    args.decode_plan_forwards_busy, args.decode_plan_busy_queue = 2, 0
    assert (plan_forwards(args, 32, 300, 0), plan_forwards(args, 32, 300, 44)) == (2, 8)
    args.decode_plan_forwards_queued = 4                                  # not above T: off
    assert plan_forwards(args, 32, 300, 44) == 2
    args.decode_plan_forwards = 0                                         # no plans: block by block
    assert plan_forwards(args, 32, 300, 44) == 0


def test_a_plan_that_admits_requests_runs_the_prefill_length():
    """--decode-plan-forwards-prefill: T_prefill forwards for a plan whose operation holds prefill rows, after the
    queued step and before the rows' rules; a plan without prefill rows is left to them."""
    from fluxserve.backend.execution.plan_loop import plan_forwards

    args = SimpleNamespace(decode_plan_forwards=4, decode_plan_forwards_prefill=8, max_forward_batch=32, max_num_seqs=256)
    assert [plan_forwards(args, 32, prefill=3), plan_forwards(args, 32, prefill=0), plan_forwards(args, 32)] == [8, 4, 4]
    args.decode_plan_forwards_idle = 6
    assert (plan_forwards(args, 20, prefill=0), plan_forwards(args, 20, prefill=1)) == (6, 8)
    args.decode_plan_forwards_queued = 12
    assert (plan_forwards(args, 32, None, 2, 1), plan_forwards(args, 32, None, 0, 1)) == (12, 8)
    args.decode_plan_forwards_prefill = 4                                 # not above T: off
    assert plan_forwards(args, 32, None, 0, 5) == 4
    args.decode_plan_forwards = 0
    assert plan_forwards(args, 32, None, 0, 5) == 0


def test_only_a_small_admission_lengthens_the_plan():
    """--decode-plan-prefill-max K: a plan that admits fewer than K requests runs the prefill length; one that admits K
    or more, or none, does not."""
    from fluxserve.backend.execution.plan_loop import plan_forwards

    args = SimpleNamespace(decode_plan_forwards=4, decode_plan_forwards_prefill=8, decode_plan_prefill_max=8,
                           max_forward_batch=32, max_num_seqs=256)
    assert [plan_forwards(args, 32, prefill=n) for n in (0, 1, 7, 8, 16)] == [4, 8, 8, 4, 4]
    args.decode_plan_prefill_max = 0                                      # any admission
    assert plan_forwards(args, 32, prefill=16) == 8



def test_llada_plans_take_the_length_the_load_gives():
    """LLaDA's paged runners (runners/llada/paged.py, ``_plan_length``, both attention backends) choose each plan's
    length as Nemotron's and Diffusion-Gemma's plans do: plan_forwards of the plan's decode rows, the engine's queue and
    waiting counts set on the runner, and the prefill rows at the head of the operation."""
    from fluxserve.backend.execution.plan_loop import plan_forwards
    from fluxserve.backend.execution.runners.llada.paged import LLaDAPagedRunner

    runner = object.__new__(LLaDAPagedRunner)
    runner.server_args = SimpleNamespace(
        decode_plan_forwards=2, decode_plan_forwards_idle=4, decode_plan_forwards_busy=1, decode_plan_busy_queue=16,
        decode_plan_forwards_queued=8, decode_plan_forwards_prefill=6, decode_plan_prefill_max=8,
        max_forward_batch=32, max_num_seqs=256)

    def op(n):
        return SimpleNamespace(request_ids=[f"r{i}" for i in range(n)])

    assert runner._plan_length(op(4), 0) == 4                   # decode rows leave forward rows free: -idle
    assert runner._plan_length(op(32), 0) == 2                  # every row taken, no queue count: T
    runner.plan_queue = 16
    assert runner._plan_length(op(32), 0) == 1                  # and 16 requests outside the plan: -busy
    assert runner._plan_length(op(34), 2) == 6                  # it admits 2 requests (fewer than 8): -prefill
    assert runner._plan_length(op(40), 8) == 1                  # 8 is not a small admission: -busy again
    runner.plan_waiting = 3
    assert runner._plan_length(op(32), 0) == 8                  # requests wait for a resident place: -queued
    for rows, prefill in ((4, 0), (32, 0), (34, 2), (40, 8)):
        assert runner._plan_length(op(rows), prefill) == plan_forwards(
            runner.server_args, rows - prefill, runner.plan_queue, runner.plan_waiting, prefill)
    runner.server_args.decode_plan_forwards = 0
    assert runner._plan_length(op(4), 0) == 0                   # no plans: the block-by-block path
