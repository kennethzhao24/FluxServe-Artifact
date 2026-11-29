# Copyright (c) 2026 FLUX-OSS

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Decode loop of a paged plan that is a fixed number of forwards long.

The block-synchronous loop of the LLaDA runners (``_execute_paged_decode``) runs one block for each row of
a plan and returns when the slowest row is done, so most rows idle for part of every plan.
``run_decode_plan`` (``--decode-plan-forwards T``) runs at most T forwards instead:

- a row whose block finishes goes on with the next block of its request, as long as the request is not
  over and KV pages are reserved for that block (``--decode-plan-lookahead`` blocks are reserved ahead
  through ``ForwardStepResult.reserve_tokens``; the scheduler acquires them at the next plan);
- a row whose request ends, or that has no page for its next block, leaves the batch;
- a row that is mid-block when the plan ends is paused and the next plan that holds the request goes on
  from there. The KV of the block needs no saving, because every decode forward writes the block's KV
  before attention, and the per-slot block statistics keep accumulating across the pause.

With T = 1 every forward is a scheduler round: a freed row goes to another request and an arrival is
admitted at the next forward (step-level refill; SGLang's FDFO mode). What a plan costs
besides its forwards then decides the throughput, so the state of the loop lives on the device, per KV
slot, for as long as the request holds the slot (``PlanState``): the token ids of the request with the
block it is in, the start of that block and the prompt length. This follows SGLang's per-slot block buffer
(``FutureMap.dllm_block_tokens_buf``) and its slots that stay in place between rounds; the buffer is as
wide as the sequence here because the decoders take a whole token row. A
plan writes a row only when a request takes the slot, reads back only finished blocks, and a paused block
never leaves the device.

One forward is the runner's own ``_decode_selected_batch`` (passed in as ``forward_step``), so rows may be
in different blocks and the set of rows may change between forwards, with or without decode CUDA graphs.
The host reads one small tensor per forward (which rows finished their block), as the block-synchronous
loop does, and the finished blocks' tokens and statistics when there are any.

Editing decoders (LLaDA2.1 ``joint_threshold``, LLaDA2.2 ``levenshtein_joint``) keep state per row across the
forwards of a block: the edit budget (``DecodeEditBudget``) and, for 2.2, the block-refinement state
(``LevenshteinRowState``). The block-synchronous loop makes both anew for every plan, because its blocks never
outlive a plan. Here a block can be paused, so ``PlanState`` owns them for every KV slot, for as long as the
plan state lives, and resets a slot's rows when a request takes it. Both are indexed by KV slot, as the
block-synchronous loop indexes them, and both reset themselves when a row's block finishes or its block start
changes; a request's first block can start where the previous owner's last block did, which is why taking a
slot resets them as well. Runners opt in with ``plan_editing_decoders`` (the FA4 runner).

A block converges in a forward that decides its last masked positions; its KV then still holds what that forward
read, so one more forward over the final tokens writes it (the commit; for the editing decoders it is also the
check that nothing changes any more). With ``--decode-fuse-commit`` (the FA4 runner) that forward also runs the
request's next block's first denoising step: a second row of the same KV slot, one block further, whose attention
sees the commit's keys because every row's KV is written before any row attends. The next block's row keeps its
state in a lane, a state row after the slots (``PlanState``), until the forward is read: when the commit finished the
block the lane's state becomes the slot's and the next block is one step in; when an editing decoder changed the block
instead, the step is dropped on the device (its block is written back as the masks it was) and the block goes on as
without the option. A block's commit thus costs no forward of its own on the request's path, except the request's
last block, a request at its token limit or with an EOS in the block, a block whose next one has no KV page yet,
and a forward without a free row for it (``--decode-fuse-rows`` adds rows above ``--max-forward-batch`` for them).
"""

from __future__ import annotations

import logging

import torch

from fluxserve.backend.execution.plan_loop import device_index, fail, fused_forward_rows, run_plan
from fluxserve.backend.execution.runners.llada.forced_plan import has_forced_rows

logger = logging.getLogger(__name__)


class PlanTokenArray:
    """Token ids of every KV slot, with the interface the decoders expect (the plans' and the block-synchronous
    loops'). ``select_seqs`` with an index tensor copies already; a slice is a view and is copied."""

    def __init__(self, data, mask_id, eos_id):
        self.data = data
        self.mask_id = mask_id
        self.eos_id = eos_id

    def select_seqs(self, idx):
        data = self.data[idx]
        if isinstance(idx, slice):                      # a slice is a view; an index tensor already copies
            data = data.clone()
        return PlanTokenArray(data, self.mask_id, self.eos_id)

    def __getitem__(self, idx):
        return self.data[idx]

    def __setitem__(self, idx, values):
        self.data[idx] = values


class PlanState:
    """What the plan loop keeps between plans, one row per KV slot (see the module docstring).

    ``tokens[slot]`` holds, for the request that owns the slot, its prompt and finished blocks followed by
    the block it is in (masks included) and masks after it; ``decoding_start[slot]`` is where that block
    begins. ``owner`` and ``start`` are the host's record of both: a plan trusts a device row only when
    they match the request it is handed, and loads the row from the request otherwise."""

    def __init__(self, runner):
        decoder = runner.decoder
        self.device = runner.device
        self.num_slots = int(runner.server_args.max_num_seqs)
        # --decode-fuse-commit: state rows after the slots ("lanes") for next blocks that take their first step in the
        # forward of their request's commit; a lane lives for one forward, then its state goes to the slot
        self.num_lanes = int(getattr(runner, "fuse_lanes", 0) or 0)
        rows_total = self.num_slots + self.num_lanes
        self.length = int(runner.block_length)
        self.mask_id = int(decoder.mask_id)
        page_size = int(runner.past_key_values.page_size)
        width = int(getattr(runner.past_key_values, "pages_per_sequence", 0)) * page_size
        self.tokens = torch.full((self.num_slots, width), self.mask_id, dtype=torch.long, device=self.device)
        self.decoding_start = torch.zeros(rows_total, dtype=torch.long, device=self.device)
        self.prompt_lengths = torch.zeros(rows_total, dtype=torch.long, device=self.device)
        self.offsets = torch.arange(self.length, dtype=torch.long, device=self.device)
        self.owner: list = [None] * self.num_slots
        self.start = [0] * self.num_slots
        # The masked positions of the block each slot decodes next (the masked head's rows):
        # set when a request takes the slot, and from the device with every forward's done flags.
        self.mask_count = [0] * self.num_slots
        # Whether that block holds an EOS at a generated position (--decode-fuse-commit: a request whose block ends it
        # takes no next-block step), from the same reads.
        self.block_eos = [False] * self.num_slots
        # The edit budget bounds the forwards of a block (the plan checks the bound on the host). For an
        # editing decoder it and the decoder's row state also carry the block across pauses (module docstring).
        edit_budget, row_state = runner._make_decode_loop_state(rows_total)
        self.block_bound = int(getattr(edit_budget, "max_block_iters", self.length + 1))
        if edit_budget is not None:                     # the plan bounds a row's block itself (_check_row_bound)
            edit_budget.bounded = False
        self.editing = editing_decoder(decoder)
        self.edit_budget = edit_budget if self.editing else None
        self.row_state = row_state if self.editing else None
        self._batch_key = None
        self._batch = None
        # Forced block plans (forced_plan.py; the synthetic benchmark): the forwards of each block of the request in a
        # slot (0: no plan), the slot's current block and the forwards spent in it. ``forced_slots``: the host's record of
        # the slots whose request carries a plan.
        self.forced_cap = max(1, width // self.length) + 2
        self.forced_steps = torch.zeros((self.num_slots, self.forced_cap), dtype=torch.int32, device=self.device)
        self.forced_block = torch.zeros(self.num_slots, dtype=torch.long, device=self.device)
        self.forced_iter = torch.zeros(self.num_slots, dtype=torch.long, device=self.device)
        self.forced_slots: set[int] = set()

    def ensure_width(self, width: int) -> None:
        """Only for a KV cache that does not say how long a sequence can get (the tests' stand-in)."""
        have = self.tokens.shape[1]
        if width > have:
            grown = torch.full((self.tokens.shape[0], max(width, 2 * have)), self.mask_id, dtype=torch.long,
                               device=self.device)
            grown[:, :have] = self.tokens
            self.tokens = grown

    def load(self, rows, stats) -> None:
        """Write the rows of requests that take their slot: one host-to-device copy for all of them."""
        values = [r.state.input_ids + r.state.output_ids for r in rows]
        width = max(len(v) for v in values)
        ids = torch.full((len(rows), width), self.mask_id, dtype=torch.long)
        for i, v in enumerate(values):
            ids[i, : len(v)] = torch.tensor(v, dtype=torch.long)
        meta = torch.tensor([[r.slot for r in rows], [r.start for r in rows],
                             [len(r.state.input_ids) for r in rows]], dtype=torch.long, device=self.device)
        slots = meta[0]
        self.tokens[slots] = self.mask_id
        self.tokens[slots, :width] = ids.to(self.device)
        self.decoding_start[slots] = meta[1]
        self.prompt_lengths[slots] = meta[2]
        self._begin_blocks(slots, stats)
        for r, v in zip(rows, values):
            self.owner[r.slot], self.start[r.slot] = r.state, r.start
            self.block_eos[r.slot] = False
            # the block's known tokens may hold the mask token (a prompt that quotes it), then masks follow
            known = v[r.start: r.start + self.length]
            self.mask_count[r.slot] = known.count(self.mask_id) + self.length - len(known)
        plans = [list(getattr(r.state, "block_steps", None) or ()) for r in rows]
        if any(plans) or any(r.slot in self.forced_slots for r in rows):
            table = torch.zeros((len(rows), self.forced_cap), dtype=torch.int32)
            for i, plan in enumerate(plans):
                if plan:
                    plan = plan[: self.forced_cap]
                    table[i, : len(plan)] = torch.tensor(plan, dtype=torch.int32)
            blocks = torch.tensor([int(r.state.current_decode_block) for r in rows], dtype=torch.long)
            self.forced_steps.index_copy_(0, slots, table.to(self.device))
            self.forced_block.index_copy_(0, slots, blocks.to(self.device))
            self.forced_iter.index_fill_(0, slots, 0)
            for r, plan in zip(rows, plans):
                (self.forced_slots.add if plan else self.forced_slots.discard)(r.slot)

    def _begin_blocks(self, state_rows, stats) -> None:
        """The state rows (a device index) of blocks that begin: statistics and an edit budget from zero, and the
        decoder's row state reset."""
        if stats is not None:
            stats.begin(state_rows)
        if self.edit_budget is not None:                # index_fill_: no wait for the device (BlockStatsAccumulator)
            self.edit_budget.post_steps.index_fill_(0, state_rows, 0)
            self.edit_budget.block_iters.index_fill_(0, state_rows, 0)
        if self.row_state is not None:                  # block start -1: the decoder resets the row at its next step
            self.row_state.block_start.index_fill_(0, state_rows, -1)

    def batch(self, rows):
        """Device tensors (slots, block starts) of the rows of a forward; reused while both stay the same,
        which is the usual case from one short plan to the next."""
        key = ([r.slot for r in rows], [r.start for r in rows])
        if key != self._batch_key:
            self._batch_key = key
            self._batch = torch.tensor(key, dtype=torch.long, device=self.device)
        return self._batch[0], self._batch[1]

    def fused_batch(self, rows, trans):
        """A forward whose rows ``trans`` also run their next block's first step: the state rows (the rows' slots, then
        a lane each), the token slots, the block starts, and the (commit row, next-block row) positions in the
        forward, as device tensors from one upload that waits for nothing."""
        n, t = len(rows), len(trans)
        position = {id(r): i for i, r in enumerate(rows)}
        values = ([r.slot for r in rows] + list(range(self.num_slots, self.num_slots + t))
                  + [r.slot for r in rows] + [r.slot for r in trans]
                  + [r.start for r in rows] + [r.start + self.length for r in trans]
                  + [position[id(r)] for r in trans] + list(range(n, n + t)))
        flat = device_index(values, self.device)
        m = n + t
        return flat[:m], flat[m:2 * m], flat[2 * m:3 * m], (flat[3 * m:3 * m + t], flat[3 * m + t:])

    def open_lanes(self, lanes, owners, starts, stats) -> None:
        """The lanes take the state of a block that begins: its start, its request's prompt length, statistics and an
        edit budget from zero, the decoder's row state reset (block start -1). On the device."""
        self.decoding_start.index_copy_(0, lanes, starts)
        self.prompt_lengths.index_copy_(0, lanes, self.prompt_lengths.index_select(0, owners))
        self._begin_blocks(lanes, stats)

    def promote(self, lanes, slots, stats) -> None:
        """The lanes' state goes to their slots: the next block, one step into it, is now the slot's block."""
        self.decoding_start.index_copy_(0, slots, self.decoding_start.index_select(0, lanes))
        if stats is not None:
            stats.copy_rows(lanes, slots)
        if self.edit_budget is not None:
            self.edit_budget.copy_rows(lanes, slots)
        if self.row_state is not None:
            self.row_state.copy_rows(lanes, slots)

    def release(self, slot: int) -> None:
        """The request left the slot (finished, aborted or failed)."""
        self.owner[slot] = None
        if slot in self.forced_slots:                   # the slot's next request must not inherit the plan
            self.forced_slots.discard(slot)
            self.forced_steps[slot] = 0


def fuse_settings(server_args, runner_config) -> tuple[int, int]:
    """--decode-fuse-commit on an FA4 runner: (the most rows a forward holds, lanes). The rows are --max-forward-batch
    plus --decode-fuse-rows, within the largest decode graph; a next-block step needs a lane and its commit's row, so at
    most half of them are lanes, and no more than the forward's live rows. (0, 0) without the option."""
    rows = fused_forward_rows(server_args)
    if not rows:
        return 0, 0
    if getattr(runner_config, "enable_decode_cuda_graph", False):
        rows = min(rows, max(runner_config.cuda_graph_capture_batch_sizes or runner_config.supported_batch_sizes))
    batch = int(getattr(server_args, "max_forward_batch", 0) or server_args.max_num_seqs)
    return rows, min(batch, rows // 2)


def editing_decoder(decoder) -> bool:
    return bool(getattr(decoder, "needs_row_state", False) or getattr(decoder, "needs_editing_inputs", False))


def plan_state(runner) -> PlanState:
    state = getattr(runner, "_plan_state", None)
    if state is None or state.num_slots != int(runner.server_args.max_num_seqs):
        state = runner._plan_state = PlanState(runner)
    return state


def release_plan_slot(runner, slot) -> None:
    state = getattr(runner, "_plan_state", None)
    if state is not None and slot is not None:
        state.release(int(slot))


def take_slot(runner, slots: dict, last_used: dict, request_id: str, num_slots: int, keep=()) -> int:
    """The KV slot of ``request_id`` in ``slots`` (request -> slot), taking a free one if it has none.

    With the host tier of the KV cache the native scheduler retracts requests to
    host memory and admits others in their place, while a retracted request is still unfinished here. When
    every slot is taken, the slot of the request used longest ago that is not in this plan (``keep``) goes to
    the new one: its plan state is released, and if it comes back it takes a slot again and its row is loaded
    from the request (``PlanState.load``), which restarts the block it was in. ``last_used`` counts plans."""
    slot = slots.get(request_id)
    clock = last_used.get("_clock", 0) + 1
    last_used["_clock"] = clock
    if slot is None:
        used = set(slots.values())
        free = [s for s in range(int(num_slots)) if s not in used]
        if free:
            slot = free[0]
        else:
            idle = [rid for rid in slots if rid not in keep]
            if not idle:
                raise RuntimeError(f"paged scheduled more concurrent requests than max_num_seqs={num_slots}")
            victim = min(idle, key=lambda rid: last_used.get(rid, 0))
            slot = slots.pop(victim)
            last_used.pop(victim, None)
            release_plan_slot(runner, slot)
        slots[request_id] = slot
    last_used[request_id] = clock
    return slot


@torch.no_grad()
def run_decode_plan(runner, op, decode_start_row, slot_indices, states_by_id, tokenizer, forward_step, *,
                    max_forwards: int, lookahead: int = 2):
    """Run the decode rows of ``op`` for at most ``max_forwards`` forwards; see the module docstring. The loop is the
    one every model family shares (``plan_loop.run_plan``); LLaDA's part is ``LLaDAPlanModel``.

    ``forward_step(x, seq_ids, decoding_start, total_length, num_layers, prompt_lengths, edit_budget,
    row_state)`` runs one forward for the KV slots ``seq_ids`` and advances ``decoding_start`` of the rows
    whose block is finished. Returns one ``ForwardStepResult`` per decode row."""
    return run_plan(LLaDAPlanModel(runner, forward_step), op, decode_start_row, slot_indices, states_by_id, tokenizer,
                    max_forwards=max_forwards, lookahead=lookahead)


class LLaDAPlanModel:
    """LLaDA's part of a plan (``plan_loop.run_plan``): the rows' token ids and block starts on the device per KV slot
    (``PlanState``); a forward is the runner's ``forward_step`` (``_decode_selected_batch``), which advances a row's
    block start in the forward that commits the block (the forward after the one that decided its last token, over
    the final tokens); with ``--decode-fuse-commit`` that forward also runs the next block's first step (module
    docstring); the masked head's counts come back with the done flags (LLaDA2.0); the editing decoders keep their
    per-slot state across pauses."""

    continue_last = True                                # rows that go on into their next block follow the others
    check_cover = True                                  # a row whose KV pages end before its block does cannot start

    def __init__(self, runner, forward_step):
        decoder = runner.decoder
        if editing_decoder(decoder) and not getattr(runner, "plan_editing_decoders", False):
            raise RuntimeError(f"--decode-plan-forwards with an editing decoder needs the FA4 runner, not "
                               f"{type(runner).__name__}")
        self.runner = runner
        self.forward_step = forward_step
        self.unit = int(runner.block_length)
        self.page_size = int(runner.past_key_values.page_size)
        self.mask_id = int(decoder.mask_id)
        self.drop_id = self.mask_id
        self.eos_ids = frozenset(int(t) for t in decoder.eos_ids)
        self.ps = plan_state(runner)
        self.stats = runner.block_stats
        self.collect_stats = self.stats is not None
        # The masked head (--decode-head-masked) sizes its product by the forward's masked positions. The device counts
        # them for each row's next block after every forward and the host reads the counts with the done flags, so the
        # next forward's head needs no host wait of its own.
        self.counted = bool(getattr(runner, "head_masked", False))
        # --decode-fuse-commit (module docstring): a row whose block has no masked position left commits it in the next
        # forward, which then also runs its next block's first step, in a lane, as long as the forward has a row
        # for it (``fuse_max_rows``). The counts (and an EOS flag) of every row then come back with the done flags.
        # An editing decoder's commit forward is also its check that nothing changes any more: the next block's step
        # there is speculative, and dropped on the device when that forward still edits the block.
        self.fuse = bool(getattr(runner, "fuse_commit", False)) and self.ps.num_lanes > 0
        self.max_rows = int(getattr(runner, "fuse_max_rows", 0) or 0)
        self.count = self.counted or self.fuse
        if self.fuse:
            self.eos_t = torch.tensor(sorted(self.eos_ids), dtype=torch.long, device=self.ps.device)
        self.trans: list = []
        self.fused_now: set = set()

    def cover(self, pages, slot, page_size) -> int:
        return len(pages) * page_size

    def block_start(self, state) -> int:
        return state.aligned_prefill_length(self.unit) + state.current_decode_block * self.unit

    def open(self, rows) -> None:
        ps, runner = self.ps, self.runner
        taking = []
        for r in rows:
            if ps.owner[r.slot] is not r.state or ps.start[r.slot] != r.start:
                if r.begin:                             # the paused block is not on the device: start it again
                    logger.warning("request %s: paused block at %d is not in KV slot %d; decoding it again",
                                   r.state.rid, r.start, r.slot)
                    r.state.partial_block_forwards, r.begin = 0, 0
                    r.block_fused = False                   # the block starts from its masks again
                taking.append(r)
        self.total_length = max(r.cover for r in rows)
        ps.ensure_width(self.total_length)
        if taking:
            ps.load(taking, self.stats)
        self.x = PlanTokenArray(ps.tokens[:, :self.total_length], runner.decoder.mask_id, runner.decoder.eos_id)
        self.num_layers = runner.model.model.config.num_hidden_layers
        # The host ends a request from the tokens of its finished block. The runner's own scan of every row
        # for an EOS after each forward (one more host sync) would only move decoding_start, which is set
        # for every finished block anyway.
        self.early_stop = bool(getattr(runner, "early_stop", False))
        if self.early_stop:
            runner.early_stop = False
        # Rows about to run the first denoising step of their request: the runner leaves one mask vector per
        # row of a forward in ``last_mask_vector`` (request policy); theirs are kept. (A block
        # that is decoded again after its row was lost reports again; the policy keeps the first report.)
        self.firsts = []
        if getattr(runner, "mask_vector_layer", 0):
            self.firsts = [i for i, r in enumerate(rows) if r.state.current_decode_block == 0 and r.begin == 0]

    def transitions(self, live) -> list:
        """The rows of this forward whose block has no masked position left (its commit is this forward) and that also
        run their next block's first step: the request goes on past the block (not at its token limit, no EOS in the
        block), its pages cover the next block, and the forward has a row and a lane for it."""
        ps = self.ps
        room = min(self.max_rows - len(live), ps.num_lanes)
        if room <= 0 or has_forced_rows(ps):            # forced block plans run their own commits
            return []
        trans = []
        for r in live:
            state = r.state
            if ps.mask_count[r.slot] or r.start + 2 * self.unit > r.cover:
                continue
            if state.max_new_tokens - len(state.output_ids) - len(r.tokens) <= self.unit:
                continue                                # this block may be the request's last
            if ps.block_eos[r.slot] and not state.ignore_eos:
                continue
            trans.append(r)
            if len(trans) == room:
                break
        return trans

    def forward(self, live, forward):
        ps = self.ps
        self.trans = trans = self.transitions(live) if self.fuse else []
        self.n = len(live)
        if trans:
            self.pending, slots, self.starts, pairs = ps.fused_batch(live, trans)
            n = self.n
            ps.open_lanes(self.pending[n:], slots[n:], self.starts[n:], self.stats)
            fused = {"slots": slots, "pairs": pairs}
        else:
            self.pending, self.starts = ps.batch(live)
            fused = {}
        if self.counted:
            self.runner._next_masked = sum(ps.mask_count[r.slot] for r in live) + self.unit * len(trans)
        self.forward_step(self.x, self.pending, ps.decoding_start, self.total_length, self.num_layers,
                          ps.prompt_lengths, ps.edit_budget, ps.row_state, **fused)
        return None

    def first_rows(self, live, forward):
        return self.firsts if forward == 1 else []

    def vectors(self, live, out, positions):
        return self.runner.last_mask_vector.index_select(0, device_index(positions, self.ps.device))

    def step(self, live, out, forward):
        ps = self.ps
        rows = self.pending[:self.n]                    # the live rows' slots (a forward's lanes follow them)
        done = (ps.decoding_start[rows] != self.starts[:self.n]).long()
        self.checked = False
        if not self.count:
            return done
        self.runner.__dict__.pop("_next_masked", None)
        tokens = ps.tokens                              # each row's next block, after the commit and the advance
        cols = (ps.decoding_start[rows][:, None] + ps.offsets).clamp(max=tokens.shape[1] - 1)
        block = tokens[rows[:, None], cols]
        counts = (block == self.mask_id).sum(1)
        parts = [done, counts]                          # one read: done flags, next counts, the head's check
        if self.fuse:                                   # and whether the block holds an EOS it generated
            generated = cols >= ps.prompt_lengths[rows][:, None]
            parts.append((torch.isin(block, self.eos_t) & generated).any(1).long())
        check = self.runner.__dict__.get("_head_mismatch")
        if check is not None:
            parts.append(check.view(1))
            self.checked = True
        flags = torch.cat(parts)
        if check is not None:
            check.zero_()                               # after its copy into the flags: a count per forward
        return flags

    def read(self, live, host, forward, started):
        n = len(live)
        if self.count:
            for r, c in zip(live, host[n: 2 * n]):
                self.ps.mask_count[r.slot] = int(c)
            if self.fuse:
                for r, e in zip(live, host[2 * n: 3 * n]):
                    self.ps.block_eos[r.slot] = bool(e)
            if self.checked and host[-1]:               # the step decided nothing (threshold_step_masked)
                logger.warning("the masked head's count of %d rows differed from the device's; the forward "
                               "decided nothing and the counts are the device's again", n)
        done = [r for r, d in zip(live, host[:n]) if d]
        self.fused_now = set()
        if self.trans:                                  # a next-block step stands when its commit finished the block
            finished = {id(r) for r in done}
            for r in self.trans:
                if id(r) in finished:
                    self.fused_now.add(id(r))
                else:
                    r.dropped += 1
        return done

    def idle(self, live, forward):
        if forward % 16 == 0:
            _check_row_bound(live, forward, self.ps.block_bound)

    def blocks(self, done, host):
        ps = self.ps
        index = torch.tensor([[r.slot for r in done], [r.start for r in done]], dtype=torch.long, device=ps.device)
        self.done_slots, self.done_starts = index[0], index[1]
        return ps.tokens[self.done_slots.unsqueeze(1), self.done_starts.unsqueeze(1) + ps.offsets].cpu().tolist()

    def block_stats(self, done):
        return self.stats.collect(self.done_slots) if self.stats is not None else [None] * len(done)

    def completion(self, r, block):
        # The first aligned block may start inside the prompt: those positions are not completion.
        state = r.state
        room = max(0, state.max_new_tokens - len(state.output_ids) - len(r.tokens))
        return block[max(r.start, len(state.input_ids)) - r.start:][:room], None

    def published(self, r, block):
        pass

    def advance(self, go_on, done, forward):
        # the next block of each finished row: all masks, its statistics start from zero
        self.ps.decoding_start[self.done_slots] = self.done_starts + self.unit
        if self.stats is not None:
            self.stats.begin(self.done_slots)
        fused = [r for r in go_on if id(r) in self.fused_now] if self.fused_now else []
        if fused:                                       # or one step in, from its lane (module docstring)
            lane = {id(r): self.ps.num_slots + j for j, r in enumerate(self.trans)}
            index = device_index([lane[id(r)] for r in fused] + [r.slot for r in fused], self.ps.device)
            self.ps.promote(index[:len(fused)], index[len(fused):], self.stats)
            for r in fused:
                r.begin = forward - 1
                r.block_fused = True
                r.fused += 1

    def end(self, rows, live, forwards):
        if self.early_stop:
            self.runner.early_stop = True

    def check(self, live, forwards):
        _check_row_bound(live, forwards, self.ps.block_bound)

    def reserve(self, r, lookahead, max_forwards):
        state = r.state
        left = state.max_new_tokens - len(state.output_ids) - len(r.tokens)
        ahead = min(lookahead, -(-left // self.unit))   # no pages beyond the last block the request can reach
        return max(0, r.start + max(1, ahead) * self.unit - r.cover)

    def close(self, rows, live):
        for r in rows:
            self.ps.start[r.slot] = r.start

    def extra(self, r):
        return {}


def _check_row_bound(live, forwards, bound) -> None:
    """A row whose block has run more forwards than any block can (the edit budget's bound) fails alone: its
    remaining masked positions keep predicting the mask token, or its edits never settle."""
    for r in live:
        if forwards - r.begin > bound:
            fail(r, f"decode block did not finish within {bound} forwards")
