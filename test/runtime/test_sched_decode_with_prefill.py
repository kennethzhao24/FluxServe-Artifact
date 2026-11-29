from flux_scheduler import ExecutionEvent, ForwardEvent, RequestSpec, Scheduler, SchedulerConfig


def _scheduler(max_batch_size, max_resident_requests, decode_with_prefill, max_scheduled_tokens=4096):
    cfg = SchedulerConfig()
    cfg.page_size = 64
    cfg.decode_input_tokens = 64
    cfg.max_batch_size = max_batch_size
    cfg.max_resident_requests = max_resident_requests
    cfg.max_scheduled_tokens = max_scheduled_tokens
    cfg.num_device_pages = 256
    cfg.disable_l2_cache = True
    cfg.disable_prefix_cache = True
    cfg.decode_with_prefill = decode_with_prefill
    return Scheduler(cfg)


def _submit(scheduler, rids, tokens=128):
    for rid in rids:
        spec = RequestSpec()
        spec.request_id = rid
        spec.tokens = list(range(tokens))
        spec.prefill_length = tokens
        scheduler.submit_requests([spec])


def _set_priority(scheduler, priorities):
    event = ExecutionEvent()
    for rid, priority in priorities.items():
        ev = ForwardEvent.UpdatePriority()
        ev.request_id = rid
        ev.priority = priority
        event.add_event(ev)
    scheduler.advance(event)


def _plan(scheduler):
    """(prefill rows, decode rows) of the next plan; prefill rows come first in the flat op."""
    rows = [(rid, i < op.num_extends()) for op in scheduler.next_execution_plan().forward
            for i, rid in enumerate(op.request_ids)]
    return [r for r, p in rows if p], [r for r, p in rows if not p]


def test_default_plan_with_a_prefill_holds_no_decode():
    scheduler = _scheduler(2, 8, False)
    _submit(scheduler, ["a", "b"])
    assert _plan(scheduler) == (["a", "b"], [])
    _submit(scheduler, ["c"])
    assert _plan(scheduler) == (["c"], [])
    assert _plan(scheduler) == ([], ["a", "b"])


def test_decodes_ride_along_with_prefills():
    scheduler = _scheduler(2, 8, True)
    _submit(scheduler, ["a", "b", "c"])
    assert _plan(scheduler) == (["a", "b"], [])            # two prefill rows per plan
    _set_priority(scheduler, {"a": 5.0, "b": 1.0})
    assert _plan(scheduler) == (["c"], ["b", "a"])          # prefill of c + the decode batch, best first
    _submit(scheduler, ["d", "e", "f"])
    _set_priority(scheduler, {"c": 0.5})
    prefill, decode = _plan(scheduler)
    assert prefill == ["d", "e"]                            # prefill rows capped at max_batch_size
    assert decode == ["c", "b"]                             # decode rows capped separately, by priority


def test_prefill_tokens_do_not_use_the_decode_budget():
    # 128 tokens per plan = one 128-token prefill; the decode rows (64 tokens each) have a budget of their own.
    scheduler = _scheduler(4, 8, True, max_scheduled_tokens=128)
    _submit(scheduler, ["a", "b"])
    assert _plan(scheduler) == (["a"], [])
    assert _plan(scheduler) == (["b"], ["a"])
    _submit(scheduler, ["c"])
    assert _plan(scheduler) == (["c"], ["a", "b"])
