from flux_scheduler import ExecutionEvent, ForwardEvent, RequestSpec, Scheduler, SchedulerConfig


def _scheduler(max_batch_size, max_resident_requests=0):
    cfg = SchedulerConfig()
    cfg.page_size = 64
    cfg.decode_input_tokens = 64
    cfg.max_batch_size = max_batch_size
    cfg.max_resident_requests = max_resident_requests
    cfg.max_scheduled_tokens = 4096
    cfg.num_device_pages = 64
    cfg.disable_l2_cache = True
    cfg.disable_prefix_cache = True
    return Scheduler(cfg)


def _submit(scheduler, rids):
    for rid in rids:
        spec = RequestSpec()
        spec.request_id = rid
        spec.tokens = list(range(128))
        spec.prefill_length = 128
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
    return [rid for op in scheduler.next_execution_plan().forward for rid in op.request_ids]


def test_priority_orders_admission_before_arrival():
    scheduler = _scheduler(max_batch_size=1)
    _submit(scheduler, ["a", "b", "c"])
    _set_priority(scheduler, {"c": -1.0, "b": 2.0})
    assert _plan(scheduler) == ["c"]


def test_resident_limit_is_separate_from_plan_width():
    # One row per plan, three resident slots: three prefills are admitted, the fourth request waits
    # and the next plan decodes the best resident instead.
    scheduler = _scheduler(max_batch_size=1, max_resident_requests=3)
    _submit(scheduler, ["a", "b", "c", "d"])
    assert [_plan(scheduler) for _ in range(3)] == [["a"], ["b"], ["c"]]
    _set_priority(scheduler, {"b": -1.0})
    assert _plan(scheduler) == ["b"]
    assert scheduler.waiting_size() == 1


def test_default_resident_limit_is_plan_width():
    scheduler = _scheduler(max_batch_size=1)
    _submit(scheduler, ["a", "b"])
    assert _plan(scheduler) == ["a"]
    assert _plan(scheduler) == ["a"]
