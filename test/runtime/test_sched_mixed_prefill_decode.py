"""Native mixed prefill / decode batches (``enable_mixed_prefill_decode``), the control of
``decode_with_prefill``: started requests decode first, new requests get the rows left."""

from test_sched_decode_with_prefill import _plan, _set_priority, _submit
from flux_scheduler import Scheduler, SchedulerConfig


def _scheduler(max_batch_size, max_resident_requests):
    cfg = SchedulerConfig()
    cfg.page_size = 64
    cfg.decode_input_tokens = 64
    cfg.max_batch_size = max_batch_size
    cfg.max_resident_requests = max_resident_requests
    cfg.max_scheduled_tokens = 4096
    cfg.num_device_pages = 256
    cfg.disable_l2_cache = True
    cfg.disable_prefix_cache = True
    cfg.enable_mixed_prefill_decode = True
    return Scheduler(cfg)


def test_started_requests_keep_their_rows():
    scheduler = _scheduler(2, 8)
    _submit(scheduler, ["a", "b"])
    assert _plan(scheduler) == (["a", "b"], [])
    _submit(scheduler, ["c"])
    _set_priority(scheduler, {"c": -1.0})                   # a better priority does not preempt
    assert _plan(scheduler) == ([], ["a", "b"])
    assert _plan(scheduler) == ([], ["a", "b"])


def test_new_request_takes_a_free_row():
    scheduler = _scheduler(3, 8)
    _submit(scheduler, ["a", "b"])
    assert _plan(scheduler) == (["a", "b"], [])
    _submit(scheduler, ["c", "d"])
    assert _plan(scheduler) == (["c"], ["a", "b"])          # two decodes, one row left for a prefill
    _set_priority(scheduler, {"a": 3.0, "b": 2.0, "c": 1.0})
    assert _plan(scheduler) == ([], ["c", "b", "a"])        # d waits: the started requests fill the plan
