"""The runners' side of the KV host tier (--kv-host-pages): the host pages and the copies' staging buffer exist
from the first plan on, so that the first retraction, which comes under load, does not wait for them."""

import asyncio
from types import SimpleNamespace

import torch

from fluxserve.backend.execution.runners.llada.fa4 import FA4DiffusionRunner
from fluxserve.backend.managers.kvcache.paged import PagedKVCache


def _runner(host_pages):
    runner = object.__new__(FA4DiffusionRunner)
    runner.device = "cpu"
    runner.server_args = SimpleNamespace(kv_host_pages=host_pages, scheduler_num_device_pages=8, max_num_seqs=2)
    runner.past_key_values = PagedKVCache(num_layers=2, batch_size=2, local_kv_heads=1, max_length=32, head_dim=8,
                                          page_size=8, num_pages=8, dtype=torch.bfloat16, device="cpu")
    runner.ensure_paged_kv_cache = lambda num_device_pages: None
    runner._paged_request_slots = {}
    runner._execute_paged_decode = lambda *args, **kwargs: []
    return runner


def test_the_first_plan_allocates_the_host_tier_before_any_copy():
    runner = _runner(host_pages=6)
    op = SimpleNamespace(request_ids=["a"], occupied_pages=[[1, 2]], num_extends=lambda: 0)
    asyncio.run(runner.execute_paged_forward_plan(op, {"a": SimpleNamespace(finished=False)}, None))
    cache = runner.past_key_values
    assert cache._host_ready and cache.host_data.shape[0] == 7          # page ids 0 .. 6
    page_bytes = cache.data.element_size() * cache.data[:, :, 0].numel()
    assert cache.host_staging_pages == max(8, min(128, FA4DiffusionRunner.HOST_STAGING_BYTES // page_bytes))


def test_without_the_host_tier_nothing_is_allocated():
    runner = _runner(host_pages=0)
    op = SimpleNamespace(request_ids=["a"], occupied_pages=[[1, 2]], num_extends=lambda: 0)
    asyncio.run(runner.execute_paged_forward_plan(op, {"a": SimpleNamespace(finished=False)}, None))
    assert getattr(runner.past_key_values, "host_data", None) is None
