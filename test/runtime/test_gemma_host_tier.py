"""Diffusion-Gemma's host tier of the KV cache (--kv-host-pages with --gemma-paged-kv).

The cache's pages are one tensor per layer in two geometries (26B-A4B: 25 sliding layers of 8 x 256, 5 full layers of
2 x 512); a host page holds one page of every layer. Checked here on the CPU:
  * a round trip of pages through the host pages, per layer and K / V, in BF16 and E4M3, and the range checks;
  * end to end: AsyncLLM, the real native scheduler and the Gemma runner with test_diffusion_gemma_serving.py's stand-in
    model, on a pool smaller than the residents need, without recompute preemption and with the memory admission: the
    scheduler retracts requests to host pages and loads them back (the stand-in's KV, which it reads by page id, moves
    with each copy), every request decodes as the static reference, and nothing is left behind."""
import asyncio
import threading
from types import SimpleNamespace

import pytest
import torch

import test_diffusion_gemma_serving as gs
from fluxserve.backend.layers.attention.diffusion_gemma_flashinfer import (
    DiffusionGemmaLayerGeometry,
    DiffusionGemmaPagedKVCache,
)


def _cache(dtype, pages=10):
    return DiffusionGemmaPagedKVCache(
        layer_geometries=[DiffusionGemmaLayerGeometry(2, 4), DiffusionGemmaLayerGeometry(1, 8),
                          DiffusionGemmaLayerGeometry(2, 4)],
        max_length=32, page_size=4, dtype=dtype, device="cpu", batch_size=2, num_pages=pages)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("staging", [1, 2, 8])
def test_pages_go_to_host_and_back_layer_by_layer(dtype, staging):
    cache = _cache(dtype)
    g = torch.Generator().manual_seed(0)
    for k, v in cache.layers:
        for t in (k, v):
            t.copy_(torch.randn(t.shape, generator=g).to(dtype))
    before = [(k.clone(), v.clone()) for k, v in cache.layers]
    assert cache.page_bytes == sum(t[0].numel() * t.element_size() for k, v in cache.layers for t in (k, v))
    cache.ensure_host_pages(6, staging_pages=staging)
    cache.copy_pages_to_host([1, 3, 4], [0, 1, 5])          # host pages 0, 1 consecutive: one run
    for k, v in cache.layers:
        k.zero_()
        v.zero_()
    cache.copy_pages_to_device([0, 1, 5], [6, 2, 7])
    for (k, v), (k0, v0) in zip(cache.layers, before, strict=True):
        for t, t0 in ((k, k0), (v, v0)):
            for dst, src in ((6, 1), (2, 3), (7, 4)):
                assert torch.equal(t[dst].view(torch.uint8), t0[src].view(torch.uint8))
            assert not t[1].view(torch.uint8).any()              # untouched pages stay as they were (zero)


def test_copies_check_their_page_ids():
    cache = _cache(torch.bfloat16)
    with pytest.raises(RuntimeError, match="no host pages"):
        cache.copy_pages_to_host([1], [0])
    cache.ensure_host_pages(4)
    with pytest.raises(ValueError, match="device page id"):
        cache.copy_pages_to_host([10], [0])                      # the dummy page (10) is outside the pool
    with pytest.raises(ValueError, match="host page id"):
        cache.copy_pages_to_host([1], [5])
    with pytest.raises(ValueError, match="differ in length"):
        cache.copy_pages_to_device([0, 1], [2])


def test_fixed_slots_have_no_host_tier():
    cache = DiffusionGemmaPagedKVCache(layer_geometries=[DiffusionGemmaLayerGeometry(1, 4)], max_length=16,
                                       page_size=4, dtype=torch.bfloat16, device="cpu", batch_size=2)
    with pytest.raises(RuntimeError, match="page pool"):
        cache.ensure_host_pages(4)


def _run_host(pool, host_pages=128, residents=4, forwards=2, admission=False):
    pytest.importorskip("flux_scheduler")
    from fluxserve.backend.engine.async_llm import AsyncLLM
    from fluxserve.backend.engine.executor import BlockDiffusionExecutor
    from fluxserve.backend.engine.io_struct import GenerateReqInput
    from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter
    from fluxserve.backend.utils.server_args import ServerArgs

    ref, _ = gs._ref()
    spec = gs._spec()
    outcome = {}

    async def scenario():
        runner = gs._runner(residents)
        runner.server_args.decode_plan_forwards = forwards
        runner.server_args.gemma_paged_kv = True
        runner.server_args.scheduler_num_device_pages = pool
        runner.server_args.collect_block_stats = False
        runner.server_args.kv_host_pages = host_pages
        model = runner.model
        host_kv, moved = {}, {"to_host": 0, "to_device": 0}
        copy = runner.copy_kv_pages

        def copy_and_move(src, dst, *, to_host):                # the stand-in's KV moves with the pages
            copy(src, dst, to_host=to_host)
            for s, d in zip(src, dst):
                for off in range(gs.C):
                    if to_host:
                        host_kv.pop((d, off), None)
                        if (s, off) in model.kv:
                            host_kv[(d, off)] = model.kv[(s, off)]
                    else:
                        model.kv.pop((d, off), None)
                        if (s, off) in host_kv:
                            model.kv[(d, off)] = host_kv[(s, off)]
            moved["to_host" if to_host else "to_device"] += len(src)

        runner.copy_kv_pages = copy_and_move
        tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
        adapter = PagedSchedulerAdapter(max_batch_size=residents, max_scheduled_tokens=4096, page_size=gs.C,
                                        num_device_pages=pool, max_model_len=runner.max_length, full_prompt_prefill=True,
                                        max_resident_requests=residents, decode_with_prefill=True,
                                        num_host_pages=host_pages, memory_admission=admission)
        engine = AsyncLLM(ServerArgs(max_model_len=runner.max_length, max_num_seqs=residents,
                                     generation_block_size=gs.C, scheduler_policy="paged", gemma_paged_kv=True),
                          BlockDiffusionExecutor(runner=runner, tokenizer=tokenizer), tokenizer=tokenizer,
                          scheduler=adapter)

        async def request(rid):
            _, _, max_new, seed = spec[rid]
            tokens, reason = [], None
            async for output in engine.generate_request(GenerateReqInput(
                    rid=rid, input_ids=gs._prompt(rid), sampling_params={"max_tokens": max_new, "seed": seed})):
                tokens.extend(output.token_ids)
                reason = output.finish_reason or reason
            return rid, (tokens, reason)

        results = await asyncio.wait_for(asyncio.gather(*[request(rid) for rid in spec]), timeout=300)
        outcome.update(out=dict(results), ref=ref, engine=engine, adapter=adapter, runner=runner, moved=moved,
                       counts=dict(engine.__dict__.get("_kv_host_counts", {})))
        await engine.shutdown()

    def target():
        try:
            asyncio.run(scenario())
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(400)
    assert not worker.is_alive(), "the engine loop did not finish"
    if "error" in outcome:
        raise outcome["error"]
    return outcome


@pytest.mark.parametrize("forwards", [1, 2])
@pytest.mark.parametrize("pool", [9, 14])
def test_a_small_pool_retracts_to_host_and_every_request_still_decodes_as_the_reference(forwards, pool):
    """Seven requests, four residents, pools of 9 and 14 pages (test_gemma_paged_preemption's 14), with the host tier
    instead of recompute preemption and the memory admission, as the mix runs (--kv-admission memory): requests are
    written back and loaded back (1-3 retractions on 2026-11-01), and decode as the reference. With the native
    admission instead, the scheduler kept admitting new requests while others waited on the host, each retracted one
    kept its tail page, and the pool of 14 ended with one free page and nothing that fit (an empty plan forever);
    the memory admission holds new requests while one is retracted."""
    o = _run_host(pool=pool, forwards=forwards, admission=True)
    assert o["out"] == o["ref"]
    engine, adapter, runner = o["engine"], o["adapter"], o["runner"]
    assert engine._states == {} and runner._paged_request_slots == {} and runner._gemma_canvases == {}
    assert runner._kv_acquired == {} and runner._kv_pending == {}
    m = engine.metrics
    assert (m.successful_requests, m.failed_requests) == (len(gs._spec()), 0)
    assert o["counts"].get("retracts", 0) >= 1 and o["moved"]["to_device"] >= 1, (o["counts"], o["moved"])


def test_a_large_pool_copies_nothing_back():
    o = _run_host(pool=4 * 24)
    assert o["out"] == o["ref"]
    assert o["counts"].get("retracts", 0) == 0 and o["moved"]["to_device"] == 0
