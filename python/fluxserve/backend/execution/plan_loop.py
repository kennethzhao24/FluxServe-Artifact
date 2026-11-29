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

"""One loop for plans of a fixed number of forwards (``--decode-plan-forwards T``), shared by every model family.

The engine's part of a plan is the same for LLaDA, Nemotron and Diffusion-Gemma, so it lives here once:
- the plan's decode rows and their paused blocks (a request's ``partial_block_forwards``);
- at most T forwards, the overlap hook after each launch (the engine thread's arrivals and the policy's deferred
  updates while the GPU runs), and one host read per forward;
- the first denoising forward's mask vectors, kept on the device and read when the plan ends;
- a finished block's bookkeeping (EOS, the token limit, whether the request's pages cover its next block, the reserve
  for the next plan);
- the plan's results.

A model family plugs in through a ``PlanModel`` next to its runner (``runners/llada/plan_decode.py``,
``runners/nemotron/plan.py``, ``runners/diffusion_gemma/plan.py``): where a request's block starts and how a new block
begins, one forward over the live rows (attention metadata, graphs, causal rows), the decision step and its flags as one
device tensor, the commit, the finished blocks' tokens and statistics. vLLM's model runner v2 splits its loop and its
``ModelState`` the same way; SGLang's dLLM algorithms return their done flags as a device tensor.

The model's interface (duck-typed):
    unit, page_size, eos_ids, drop_id, collect_stats, runner, continue_last, check_cover
    block_start(state) -> int                    first position of the request's current block
    cover(pages, slot, page_size) -> int         positions the request's pages cover in this plan
    open(rows)                                   held paused blocks, or new blocks (a lost paused block: row.begin = 0)
    forward(live, forward) -> out                launch one forward over the live rows (it may reorder ``live``)
    first_rows(live, forward) -> [positions]     live rows at their request's first denoising step in this forward
    vectors(live, out, positions) -> tensor      their mask vectors [k, hidden] on the device (or None)
    step(live, out, forward) -> tensor           the forward's flags for the one host read
    read(live, host, forward, started) -> rows   host-side update; the live rows whose block finished in this forward
    idle(live, forward)                          a forward that finished no block
    (read, idle and check may end a row that cannot go on with ``fail(row, message)``: it leaves the plan, its
    request fails alone, and the other rows of the plan go on)
    blocks(done, host) -> [[token]]              the finished blocks' tokens
    block_stats(done) -> [stats or None]
    completion(row, block) -> (tokens, at_limit) the block's completion before EOS handling; at_limit None: by count
    published(row, block)                        after the bookkeeping of a finished block (Gemma's KV ledger)
    advance(go_on, done, forward)                the next block of the rows that go on, on the device (a row whose
                                                 next block took its first step in this forward, next to the
                                                 commit, gets begin = forward - 1, block_fused and fused += 1)
    end(rows, live, forwards)                    after the loop, also on error
    check(live, forwards)                        after the loop (LLaDA: no block outlives its bound)
    reserve(row, lookahead, max_forwards) -> int
    close(rows, live)                            keep the paused rows' state, drop the others'
    extra(row) -> dict                           more ForwardStepResult fields
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from fluxserve.backend.metrics import overhead as _ovh
from fluxserve.backend.metrics.decode_trace import get_decode_tracer


@dataclass(eq=False)
class PlanRow:
    """A decode row of a plan: the host's bookkeeping, the same for every model family."""

    rid: str
    state: object                   # the request
    slot: int                       # its KV slot (sequence id)
    index: int                      # its row in the plan's op
    start: int                      # first position of the block the row is in
    cover: int                      # positions the request's KV pages cover in this plan
    begin: int                      # plan forward at which the current block began (negative: before this plan)
    tokens: list = field(default_factory=list)      # completion tokens of the blocks finished in this plan
    stats: list = field(default_factory=list)       # (steps, features) of those blocks
    kv: list = field(default_factory=list)          # the tokens the commits wrote, pads included (Gemma's ledger)
    blocks: int = 0
    forwards: int = 0               # forwards the row took part in
    finished: bool = False
    reason: str | None = None
    stopped: bool = False           # left at a block boundary: its pages do not cover the next block yet
    vector: object = None           # the request's first-forward mask vector (host), reported once
    model: object = None            # the model family's own state of the row
    error: str | None = None        # why the row failed (``fail``); its request fails, the plan's other rows go on
    # --decode-fuse-commit: blocks whose commit ran in the forward of the next block's first step, the next block's
    # first steps dropped (the commit's forward changed its block), whether the current block began that way
    fused: int = 0
    dropped: int = 0
    block_fused: bool = False


def fail(row: PlanRow, message: str) -> None:
    """End ``row`` with an error that concerns its request alone (a block that cannot finish, pages that do not
    cover its block): the row leaves the plan, the request fails with ``message``, and the other rows go on."""
    row.error = f"request {row.rid}: {message}"
    row.finished, row.reason = True, "error"


def fused_forward_rows(server_args) -> int:
    """--decode-fuse-commit: the most rows a forward may hold, --max-forward-batch plus --decode-fuse-rows for the next
    blocks' first steps that run next to their commits; 0 without the option."""
    if not getattr(server_args, "decode_fuse_commit", False):
        return 0
    batch = int(getattr(server_args, "max_forward_batch", 0) or server_args.max_num_seqs)
    return batch + int(getattr(server_args, "decode_fuse_rows", 0) or 0)


def plan_forwards(server_args, rows: int, queue: int | None = None, waiting: int | None = None,
                  prefill: int = 0) -> int:
    """The forwards a plan of ``rows`` decode rows may run: --decode-plan-forwards T, or, in this order,
    - --decode-plan-forwards-queued while requests wait for a resident place: ``waiting``, the engine's live requests
      beyond --max-num-seqs, is above 0 (None: not known);
    - --decode-plan-forwards-prefill when the plan admits requests: ``prefill``, the prefill rows at the head of
      its operation, is above 0 (and below --decode-plan-prefill-max, when that is set);
    - --decode-plan-forwards-idle while the plan leaves forward rows free (fewer decode rows than --max-forward-batch);
    - --decode-plan-forwards-busy while every row is taken and at least --decode-plan-busy-queue requests (default:
      --max-forward-batch) wait outside the plan, ``queue`` (the engine's count; None: not known, T).

    With decode with prefill, the native scheduler gives the decode rows a row count and a token budget of their own,
    so a plan with free rows holds every request that can decode: none waits for a row, a longer plan delays no one
    and has fewer boundaries (host rounds, smaller prefill batches). Once the rows are full, a row freed inside a plan
    goes to a waiting request at the next boundary; under a long queue a shorter plan refills it sooner and lets the
    policy re-rank more often. Once the resident places are full too, each boundary admits the few requests whose
    places freed, and each admission is an eager prefill whose cost hardly depends on how many prompts it holds; a
    longer plan admits them in fewer, larger prefills. The rows' test reads the plan alone; the queue's and the
    places' are the engine's, on rank 0, which sends them to the other ranks with each plan under tensor parallelism."""
    base = int(getattr(server_args, "decode_plan_forwards", 0) or 0)
    if base <= 0:
        return base
    queued = int(getattr(server_args, "decode_plan_forwards_queued", 0) or 0)
    if queued > base and waiting is not None and int(waiting) > 0:
        return queued
    # A plan that admits requests runs longer: an admission is an eager prefill whose cost hardly depends on how many
    # prompts it holds, so the next one then gathers the arrivals of more forwards. The count is the operation's own,
    # the same on every rank.
    # With --decode-plan-prefill-max K only a small admission (fewer than K prompts) lengthens the plan: a large one
    # is already a batch, and a longer plan would only delay the next decision.
    admitting = int(getattr(server_args, "decode_plan_forwards_prefill", 0) or 0)
    small = int(getattr(server_args, "decode_plan_prefill_max", 0) or 0)
    if admitting > base and int(prefill or 0) > 0 and (small <= 0 or int(prefill) < small):
        return admitting
    idle = int(getattr(server_args, "decode_plan_forwards_idle", 0) or 0)
    busy = int(getattr(server_args, "decode_plan_forwards_busy", 0) or 0)
    full = int(getattr(server_args, "max_forward_batch", 0) or server_args.max_num_seqs)
    if int(rows) < full:
        return idle if idle > base else base
    if 0 < busy < base and queue is not None:
        threshold = int(getattr(server_args, "decode_plan_busy_queue", 0) or 0) or full
        if int(queue) >= threshold:
            return busy
    return base


def device_tensor(values, dtype, device) -> torch.Tensor:
    """``values`` on ``device`` without a host wait. ``torch.tensor(values, device=...)`` copies from pageable
    memory with a stream sync, which waited for the forward the plan had just launched; from
    pinned memory the copy is queued behind it instead."""
    pinned = torch.device(device).type == "cuda"
    return torch.tensor(values, dtype=dtype, pin_memory=pinned).to(device, non_blocking=True)


def device_index(values, device) -> torch.Tensor:
    """A long index on ``device`` without a host wait (``device_tensor``)."""
    return device_tensor(values, torch.long, device)


def block_completion(generated, *, ignore_eos: bool, eos_ids, drop_id: int):
    """A finished block's completion: ``(tokens, "stop" or None)``. With ``ignore_eos`` only the drop token (a mask,
    Diffusion-Gemma's pad) is taken out; otherwise the block ends before its first EOS and the drop token and the EOS
    ids are taken out. Every decode path of every family ends its blocks with it."""
    if ignore_eos:
        return [t for t in generated if t != drop_id], None
    stop = next((i for i, t in enumerate(generated) if t in eos_ids), None)
    if stop is not None:
        generated = generated[:stop]
    return [t for t in generated if t != drop_id and t not in eos_ids], None if stop is None else "stop"


def _completion(model, row, block):
    """The block's completion after EOS handling: (tokens, reason, at the token limit)."""
    state = row.state
    generated, at_limit = model.completion(row, block)
    generated, reason = block_completion(generated, ignore_eos=state.ignore_eos, eos_ids=model.eos_ids,
                                         drop_id=int(model.drop_id))
    if at_limit is None:
        at_limit = len(state.output_ids) + len(row.tokens) + len(generated) >= state.max_new_tokens
    return generated, reason, at_limit


@torch.no_grad()
def run_plan(model, op, decode_start_row, slot_indices, states_by_id, tokenizer, *, max_forwards: int,
             lookahead: int = 2):
    """Run the decode rows of ``op`` for at most ``max_forwards`` forwards (the module docstring). Returns one
    ``ForwardStepResult`` per decode row."""
    from fluxserve.backend.engine.executor import ForwardStepResult

    if get_decode_tracer() is not None:
        raise RuntimeError("the decode trace records one block per row and plan; run it without --decode-plan-forwards")
    unit = int(model.unit)
    page_size = int(model.page_size)
    lookahead = max(1, int(lookahead))
    request_ids = list(op.request_ids)
    pages = getattr(op, "occupied_pages", None)        # Diffusion-Gemma's cover is its cache's, not the op's
    rows: list[PlanRow] = []
    failed: list[PlanRow] = []                          # rows that cannot start: reported, never decoded
    for index in range(decode_start_row, len(request_ids)):
        state = states_by_id.get(request_ids[index])
        if state is None or state.finished:
            continue
        start = int(model.block_start(state))
        cover = int(model.cover(None if pages is None else pages[index], int(slot_indices[index]), page_size))
        carried = int(getattr(state, "partial_block_forwards", 0) or 0)
        row = PlanRow(request_ids[index], state, int(slot_indices[index]), index, start, cover, -carried)
        row.block_fused = bool(carried and getattr(state, "partial_block_fused", 0))
        if model.check_cover and cover < start + unit:
            fail(row, f"KV pages cover {cover} positions, its block ends at {start + unit}")
            failed.append(row)
            continue
        rows.append(row)
    if not rows:
        return [_failed_result(r) for r in failed]
    model.open(rows)
    runner = model.runner
    live = list(rows)
    forwards = 0
    vectors = []                                        # (rows, device vectors), read when the plan ends
    try:
        while live and forwards < max_forwards:
            # FLUX_OVERHEAD_TIMING (metrics/overhead.py): the launch's wall time, the forward's device time (the graph
            # replay and the eager work after it, split by the runner's mark), and the sync's wall time
            ev0 = _ovh.GPU.start()
            runner._ovh_mid = None
            started = time.perf_counter()
            out = model.forward(live, forwards)
            if ev0 is not None:
                _ovh.WORKER.add("w_launch", (time.perf_counter() - started) * 1000.0)
                mid, end = runner._ovh_mid, _ovh.GPU.mark()
                if mid is not None:
                    _ovh.GPU.add_pair("g_graph", ev0, mid)
                    _ovh.GPU.add_pair("g_tail", mid, end)
                else:
                    _ovh.GPU.add_pair("g_fwd", ev0, end)
            forwards += 1
            for r in live:
                r.forwards += 1
            firsts = model.first_rows(live, forwards)
            if firsts:                                  # a copy: the next forward overwrites the runner's buffer
                with _ovh.Clock(_ovh.WORKER, "w_mask"):
                    got = model.vectors(live, out, firsts)
                if got is not None:
                    vectors.append(([live[p] for p in firsts], got))
            flags = model.step(live, out, forwards)
            hook = getattr(runner, "plan_wait_hook", None)
            if hook is not None:                        # the engine's work while this forward runs on the device
                hook()                                  # (deferred updates, arrivals)
            with _ovh.Clock(_ovh.WORKER, "w_sync"):
                host = flags.cpu().tolist() if flags is not None else None   # the host read of this forward
            done = model.read(live, host, forwards, started)
            if not done:
                model.idle(live, forwards)
                live = [r for r in live if r.error is None]
                continue
            if any(r.error is not None for r in live):
                live = [r for r in live if r.error is None]
                done = [r for r in done if r.error is None]
                if not done:
                    continue
            t_blocks = time.perf_counter() if _ovh.ENABLED else 0.0
            blocks = model.blocks(done, host)
            with _ovh.Clock(_ovh.WORKER, "w_collect"):
                block_stats = model.block_stats(done)
            go_on = []
            for r, block, st in zip(done, blocks, block_stats, strict=True):
                generated, reason, at_limit = _completion(model, r, block)
                r.tokens.extend(generated)
                r.blocks += 1
                if st is not None:
                    r.stats.append(st)
                r.start += unit
                r.begin = forwards
                r.block_fused = False                   # the model's advance says when the next one began fused
                model.published(r, block)
                if reason == "stop" or at_limit:
                    r.finished, r.reason = True, reason or "length"
                elif r.start + unit <= r.cover:
                    go_on.append(r)
                else:
                    r.stopped = True                    # no page for its next block yet: the next plan starts it
            model.advance(go_on, done, forwards)
            leaving = {id(r) for r in done} - {id(r) for r in go_on}
            if model.continue_last:                     # LLaDA: the rows that go on continue after the others
                staying = {id(r) for r in go_on}
                live = [r for r in live if id(r) not in leaving and id(r) not in staying] + go_on
            else:                                       # Nemotron, Gemma: in place
                live = [r for r in live if id(r) not in leaving]
            if _ovh.ENABLED:
                _ovh.WORKER.add("w_blocks", (time.perf_counter() - t_blocks) * 1000.0)
    finally:
        model.end(rows, live, forwards)
    model.check(live, forwards)
    live = [r for r in live if r.error is None]
    with _ovh.Clock(_ovh.WORKER, "w_results"):
        for picked, got in vectors:
            host_vectors = got.float().cpu().numpy()
            for k, r in enumerate(picked):
                if r.vector is None:                    # a block decoded again reports again; the first report counts
                    r.vector = host_vectors[k]
        paused = {id(r) for r in live}                  # the plan ended inside these rows' blocks
        results = [_failed_result(r) for r in failed]
        for r in rows:
            state = r.state
            if r.error is not None:
                state.partial_block_forwards = state.partial_block_fused = 0
                results.append(_failed_result(r))
                continue
            in_block = forwards - r.begin if id(r) in paused else 0
            state.partial_block_forwards = in_block
            state.partial_block_fused = int(r.block_fused and in_block > 0)
            reserve = 0 if r.finished else model.reserve(r, lookahead, max_forwards)
            results.append(ForwardStepResult(
                rid=r.rid,
                token_ids=r.tokens,
                finished=r.finished,
                finish_reason=r.reason,
                reserve_tokens=reserve,
                update_reserve=not r.finished,
                decode_block_completed=r.blocks > 0,
                decode_blocks=r.blocks,
                block_stats=r.stats[-1] if r.stats else None,
                blocks_stats=r.stats if model.collect_stats else None,
                forwards=r.forwards,
                block_forwards=in_block,
                mask_vector=r.vector,
                fused_blocks=r.fused,
                fused_dropped=r.dropped,
                block_fused_start=state.partial_block_fused,
                **model.extra(r),
            ))
        model.close(rows, live)
    return results


def _failed_result(row: PlanRow):
    """The result of a row that failed (``fail``): no tokens, the request finished with its error."""
    from fluxserve.backend.engine.executor import ForwardStepResult

    return ForwardStepResult(rid=row.rid, token_ids=[], finished=True, finish_reason="error", error=row.error,
                             forwards=row.forwards)
