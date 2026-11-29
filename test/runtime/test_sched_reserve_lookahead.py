"""KV pages of a decode follow the reserve that the previous plan asked for (fixed-length plans,
``runners/llada/plan_decode.py``): several blocks ahead, or none for a request paused mid-block.
The scheduler acquires one block with the prefill and one more at every decode it schedules, so the first
decode already holds a spare block."""

from test_sched_decode_with_prefill import _scheduler, _submit
from flux_scheduler import ExecutionEvent, ForwardEvent


def _pages(scheduler, rid):
    """Occupied pages of ``rid`` in the next plan (None if the plan does not hold it)."""
    for op in scheduler.next_execution_plan().forward:
        for i, r in enumerate(op.request_ids):
            if r == rid:
                return list(op.occupied_pages[i])
    return None


def _advance(scheduler, rid, tokens=None, reserve=None):
    event = ExecutionEvent()
    if tokens:
        ev = ForwardEvent.ExtendResult()
        ev.request_id = rid
        ev.tokens = list(tokens)
        event.add_event(ev)
    if reserve is not None:
        ev = ForwardEvent.UpdateReserveNumTokens()
        ev.request_id = rid
        ev.reserve_num_tokens_in_next_schedule_event = reserve
        event.add_event(ev)
    scheduler.advance(event)


def test_reserve_sets_the_pages_of_the_next_decode():
    scheduler = _scheduler(2, 8, False)
    _submit(scheduler, ["a"], tokens=128)                   # two pages of prompt
    _pages(scheduler, "a")                                  # prefill
    first = _pages(scheduler, "a")                          # first decode: the prompt, its block, a spare one
    assert len(first) == 4

    _advance(scheduler, "a", tokens=range(64), reserve=128)  # one block done; two more blocks
    ahead = _pages(scheduler, "a")
    assert len(ahead) == 6 and ahead[:4] == first

    _advance(scheduler, "a", reserve=0)                     # paused mid-block: nothing new
    assert _pages(scheduler, "a") == ahead

    _advance(scheduler, "a", tokens=range(128), reserve=64)  # two blocks done in one plan
    after = _pages(scheduler, "a")
    assert len(after) == 7 and after[:6] == ahead

    _advance(scheduler, "a", reserve=0)
    assert _pages(scheduler, "a") == after


def test_short_prompt_without_prefill():
    scheduler = _scheduler(2, 8, False)
    _submit(scheduler, ["a"], tokens=0)                     # prompt shorter than a page: nothing to prefill
    first = _pages(scheduler, "a")
    if first is not None and len(first) == 0:               # an empty prefill plan may come first
        first = _pages(scheduler, "a")
    assert len(first) == 2
    _advance(scheduler, "a", tokens=range(64), reserve=192)
    assert len(_pages(scheduler, "a")) == 5
