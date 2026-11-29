from flux_scheduler import RequestSpec, Scheduler, SchedulerConfig


def _scheduler(max_batch_size):
    cfg = SchedulerConfig()
    cfg.page_size = 64
    cfg.decode_input_tokens = 64
    cfg.max_batch_size = max_batch_size
    cfg.max_scheduled_tokens = 4096
    cfg.num_device_pages = 64
    cfg.disable_l2_cache = True
    cfg.disable_prefix_cache = True
    return Scheduler(cfg)


def _spec(rid, seq=None):
    spec = RequestSpec()
    spec.request_id = rid
    spec.tokens = list(range(128))
    spec.prefill_length = 128
    if seq is not None:
        spec.arrival_seq = seq
    return spec


def _admitted(scheduler):
    return [rid for op in scheduler.next_execution_plan().forward for rid in op.request_ids]


def test_waiting_requests_are_admitted_in_submission_order():
    # Ids sort opposite to arrival; the old Id() tie-break would admit "a" first.
    scheduler = _scheduler(max_batch_size=1)
    for rid in ["z", "m", "a"]:
        scheduler.submit_requests([_spec(rid)])
    assert _admitted(scheduler) == ["z"]


def test_batch_submission_keeps_list_order_and_explicit_seq_wins():
    scheduler = _scheduler(max_batch_size=2)
    scheduler.submit_requests([_spec("y"), _spec("b")])
    scheduler.submit_requests([_spec("early", seq=-1), _spec("pinned", seq=0)])
    # "y" got 0, "b" 1, "early" 2; "pinned" carries 0 and ties with "y", broken by id.
    assert _admitted(scheduler) == ["pinned", "y"]
