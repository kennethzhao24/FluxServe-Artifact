"""--gemma-full-mla: Diffusion-Gemma's full-attention layers whose K comes from V (--gemma-full-k-from-v) as FA4 MLA
on the flash-attn-dllm fork's SM100 2CTA kernel. The K cache holds RoPE(v) on the rotated pairs (0..63, 256..319) as
128 dims and attn512 scores c * (q_R . RoPE(v)_R + q_rest . v_rest); MLA's scale * (q_pe . k_pe + qv . v) gives it with
q_pe = q_R over the K cache, qv = q with R zeroed over V and the scale times c. FA4 is a fake here that computes the
MLA contract in fp32 over TMA pages (4 tokens; the cache's pages 8, two TMA pages each, as 256 and 128 on the GPU).
Checked: denoising, committing, prefill and mixed rows over permuted pages give attn512's attention; forwards MLA
cannot take run attn512; a decode graph's static view counts TMA pages and is refreshed at replay, with no attn512
plan beside it; the probe; the runner's and the launch's checks. The kernel itself is checked on the GPU
(test_diffusion_gemma_fa4_mla_gpu.py)."""

from types import SimpleNamespace

import pytest
import torch
from fa4_sm100_fake import FakeFlashAttnFwd
from fluxserve.backend.layers.attention import diffusion_gemma_flashinfer as dg
from fluxserve.backend.layers.attention import fa4, fa4_sm100

BF16 = torch.bfloat16
H, HKV, D, KD, PAGE, TMA, C, SCALE = 4, 2, 512, 128, 8, 4, 0.75, 0.05
PAIRS = torch.cat((torch.arange(64), torch.arange(256, 320)))
ROWS = ([7, 2, 9, 4], [0, 11, 5, 3], [10, 1, 8, 6])


@pytest.fixture
def mla_on(monkeypatch):
    attn512 = []
    monkeypatch.setitem(dg._FULL, "mla", True)
    monkeypatch.setitem(dg._FULL, "tma_page", TMA)
    monkeypatch.setitem(dg._KFROMV, "on", True)
    monkeypatch.setitem(dg._KFROMV, "num_heads", H)
    monkeypatch.setitem(dg._KFROMV, "num_kv_heads", HKV)
    fake = FakeFlashAttnFwd(TMA)
    monkeypatch.setattr(fa4_sm100, "load_fa4_sm100_fwd", lambda: fake)
    monkeypatch.setattr(fa4, "load_fa4_varlen_func", lambda: pytest.fail("the SM120 FA4 loaded"))

    def fake_attn512(self, packed_q, k_cache, v_cache, metadata, plan):
        attn512.append(packed_q.shape[0])
        return torch.zeros(packed_q.shape, dtype=BF16)

    monkeypatch.setattr(dg.DiffusionGemmaPagedAttention, "_attend_attn512", fake_attn512)
    monkeypatch.setattr(dg.DiffusionGemmaPagedAttention, "_attn512_plan", lambda self, metadata, kv_dtype=None: {})
    return SimpleNamespace(calls=fake.kernel_calls, interface=fake.interface_calls, attn512=attn512)


def _cache(page=PAGE, dtype=BF16, seed=0, layers=1):
    cache = dg.DiffusionGemmaPagedKVCache(
        layer_geometries=[dg.DiffusionGemmaLayerGeometry(HKV, D, key_head_dim=KD)] * layers, max_length=4 * page,
        page_size=page, dtype=dtype, device="cpu", batch_size=3, num_pages=12)
    gen = torch.Generator().manual_seed(seed)
    for layer in range(layers if dtype == BF16 else 0):
        for t in cache.layer_paged_kv(layer):
            t.copy_(torch.randn(t.shape, generator=gen).to(BF16))
    cache.set_page_tables((0, 1, 2), ROWS)
    return cache


def _metadata(cache, phases, q_lens, kv_lens, q_offsets=None):
    n = len(phases)
    if q_offsets is None:
        q_offsets = tuple(kv - q for q, kv in zip(q_lens, kv_lens))
    uniform = len(set(phases)) == 1
    return cache.build_metadata(phase=phases[0] if uniform else "mixed", phases=None if uniform else tuple(phases),
                                seq_ids=tuple(range(n)), q_offsets=tuple(q_offsets), q_lens=tuple(q_lens),
                                kv_lens=tuple(kv_lens), max_q_len=max(q_lens))


def _full(layer=0):
    attention = dg.DiffusionGemmaPagedAttention(layer_id=layer, num_heads=H, num_kv_heads=HKV, head_dim=D, scale=SCALE,
                                                sliding_window=None)
    attention.k_from_v = C
    return attention


def _attn512(packed_q, cache, metadata, layer=0, c=C):
    """attn512's K-from-V attention in fp32: a key is RoPE(v) on the rotated pairs (the K cache) and v elsewhere,
    scored at scale * c, under the full layers' custom mask (denoising rows see every key, the others are causal)."""
    k_cache, v_cache = cache.layer_paged_kv(layer)
    page = cache.page_size
    flat_k, flat_v = k_cache.reshape(-1, HKV, KD), v_cache.reshape(-1, HKV, D)
    mask = metadata.mask(None)
    pages = metadata.kv_indices_signature
    out, at_q, at_m, at_p = [], 0, 0, 0
    for q_len, kv_len in zip(metadata.q_lens, metadata.kv_lens):
        count = -(-kv_len // page)
        row = pages[at_p:at_p + count]
        at_p += count
        slots = torch.tensor([row[j // page] * page + j % page for j in range(kv_len)])
        v = flat_v[slots].float()
        k = v.clone()
        k[..., PAIRS] = flat_k[slots].float()
        m = mask[at_m:at_m + q_len * kv_len].view(q_len, kv_len)
        at_m += q_len * kv_len
        q = packed_q[at_q:at_q + q_len].float()
        at_q += q_len
        res = torch.zeros(q_len, H, D)
        for h in range(H):
            g = h // (H // HKV)
            s = (q[:, h] @ k[:, g].T) * SCALE * c
            res[:, h] = torch.softmax(s.masked_fill(~m, float("-inf")), dim=-1) @ v[:, g]
        out.append(res.to(BF16))
    return torch.cat(out)


def _forward(attention, cache, metadata, seed=1):
    gen = torch.Generator().manual_seed(seed)
    n, q_len = metadata.batch_size, metadata.max_q_len
    q = torch.randn(n, H, q_len, D, generator=gen).to(BF16)
    k = torch.randn(n, HKV, q_len, D, generator=gen).to(BF16)
    v = torch.randn(n, HKV, q_len, D, generator=gen).to(BF16)
    out = attention.forward(q, k, v, cache=cache, metadata=metadata)
    gather = metadata.gather_indices
    packed_q = q.transpose(1, 2).reshape(n * q_len, H, D).index_select(0, gather)
    return packed_q, out.transpose(1, 2).reshape(n * q_len, H, D).index_select(0, gather)


def _tma_table(kv_lens, rows=ROWS):
    table = [[p * (PAGE // TMA) + j for p in row[:-(-kv // PAGE)] for j in range(PAGE // TMA)]
             for row, kv in zip(rows, kv_lens)]
    width = max(len(r) for r in table)
    return [r + [0] * (width - len(r)) for r in table]


@pytest.mark.parametrize("phases,q_lens,kv_lens", [
    (("denoise",), (4,), (30,)),
    (("denoise", "denoise"), (4, 4), (13, 32)),
    (("commit", "commit"), (4, 4), (30, 17)),
    (("prefill",), (19,), (21,)),
    (("denoise", "commit", "denoise"), (4, 3, 2), (30, 11, 7)),      # mixed: two calls
    (("commit", "denoise", "prefill"), (4, 4, 5), (32, 12, 5)),
])
def test_mla_gives_attn512s_attention(mla_on, phases, q_lens, kv_lens):
    cache = _cache()
    metadata = _metadata(cache, phases, q_lens, kv_lens)
    packed_q, packed_out = _forward(_full(), cache, metadata)
    assert torch.allclose(packed_out.float(), _attn512(packed_q, cache, metadata).float(), atol=2e-2, rtol=0)
    assert mla_on.attn512 == []
    mixed = len({p == "denoise" for p in phases}) > 1
    assert len(mla_on.calls) == len(mla_on.interface) == (2 if mixed else 1)
    for call in mla_on.calls:
        assert call["scale"] == pytest.approx(SCALE * C) and call["page_table"] == _tma_table(kv_lens)
        assert call["window_size"] == (None, None)
    for call in mla_on.interface:
        assert call["mla"] and call["max_seqlen_k"] == max(kv_lens) and call["max_seqlen_q"] == max(q_lens)


def test_a_forwards_later_full_layers_replay_with_their_own_scale(mla_on):
    """Layers of one forward share the first layer's compiled call; each brings its cache and its factor c."""
    cache = _cache(layers=2)
    metadata = _metadata(cache, ("denoise", "commit"), (4, 4), (30, 17))
    factors = (C, 0.5)
    for layer, c in enumerate(factors):
        attention = _full(layer)
        attention.k_from_v = c
        packed_q, packed_out = _forward(attention, cache, metadata, seed=30 + layer)
        expected = _attn512(packed_q, cache, metadata, layer=layer, c=c)
        assert torch.allclose(packed_out.float(), expected.float(), atol=2e-2, rtol=0)
    assert len(mla_on.interface) == 2 and len(mla_on.calls) == 4                # the interface once a kind of call
    assert [round(x["scale"], 6) for x in mla_on.calls] == [round(SCALE * c, 6) for c in factors for _ in range(2)]


def test_forwards_mla_cannot_take_run_attn512(mla_on, monkeypatch, caplog):
    monkeypatch.setattr(dg, "_WARNED", set())
    cache = _cache()
    late = _metadata(cache, ("denoise",), (4,), (30,), q_offsets=(20,))          # queries not ending at their keys
    small = _cache(page=6)                                                       # 6 = 1.5 TMA pages
    with caplog.at_level("WARNING", logger=dg.__name__):
        _forward(_full(), cache, late)
        _forward(_full(), small, _metadata(small, ("denoise",), (4,), (20,)))
    assert mla_on.calls == [] and len(mla_on.attn512) == 2
    assert sum("FA4 MLA cannot take" in r.getMessage() for r in caplog.records) == 1


def test_mla_off_and_the_e4m3_cache_run_attn512(mla_on, monkeypatch):
    fp8 = _cache(dtype=torch.float8_e4m3fn)
    packed_q = torch.zeros(4, H, D, dtype=BF16)
    _full().attend(packed_q, cache=fp8, metadata=_metadata(fp8, ("denoise",), (4,), (30,)))
    monkeypatch.setitem(dg._FULL, "mla", False)
    cache = _cache()
    _full().attend(packed_q, cache=cache, metadata=_metadata(cache, ("denoise",), (4,), (30,)))
    assert mla_on.calls == [] and len(mla_on.attn512) == 2


def test_a_decode_graphs_mla_view_is_static_and_refreshed_at_replay(mla_on):
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import (
        FlashInferCudaGraphRunner,
    )

    cache = _cache()
    graph = FlashInferCudaGraphRunner._make_gemma_graph_metadata(
        _metadata(cache, ("denoise", "denoise"), (4, 4), (16, 24)), cache)
    view = graph._extras["fa4_mla"]
    assert view.page_table.shape == (2, cache.pages_per_sequence * (PAGE // TMA)) and view.max_kv_len == 32
    assert not any(isinstance(key, tuple) and key[:1] == ("attn512",) for key in graph._extras)
    cache.set_page_tables((0, 1), ([3, 8, 1, 6], [9, 2, 11, 0]))
    replay = _metadata(cache, ("denoise", "denoise"), (4, 4), (32, 13))
    FlashInferCudaGraphRunner._copy_gemma_metadata(graph, replay)
    assert view.page_table.tolist() == [[6, 7, 16, 17, 2, 3, 12, 13], [18, 19, 4, 5, 0, 0, 0, 0]]
    assert view.kv_lens.tolist() == [32, 13]
    packed_q = torch.randn(8, H, D).to(BF16)
    assert torch.equal(_full().attend(packed_q, cache=cache, metadata=graph),
                       _full().attend(packed_q, cache=cache, metadata=replay))
    # a forward of both kinds of rows gets a mixed view (--gemma-mixed-graphs); a graph of one kind keeps its kind
    mixed = _metadata(cache, ("denoise", "commit"), (4, 4), (16, 24))
    assert dg.gemma_fa4_mla_static_view(mixed, cache).mixed
    with pytest.raises(RuntimeError, match="no longer fits its FA4 MLA view"):
        FlashInferCudaGraphRunner._copy_gemma_metadata(graph, _metadata(cache, ("commit", "commit"), (4, 4), (16, 24)))


def test_the_mla_probe_runs_three_forwards(mla_on):
    dg.probe_diffusion_gemma_fa4_mla(H, HKV, page_size=PAGE, device="cpu")
    assert len(mla_on.calls) == len(mla_on.interface) == 4 and {c["causal"] for c in mla_on.calls} == {False, True}
    assert all(c["scale"] == 1.0 for c in mla_on.calls) and all(c["max_seqlen_k"] == 4 * PAGE for c in mla_on.interface)


def _runner(kv_dtype=BF16, page_size=256, k_from_v=(None, 0.5, None)):
    layers = [SimpleNamespace(self_attn=SimpleNamespace(layer_id=i, num_heads=16, num_kv_heads=2,
                                                        paged_attention=SimpleNamespace(k_from_v=c)))
              for i, c in enumerate(k_from_v)]
    return SimpleNamespace(device="cpu", kv_cache_dtype=kv_dtype, block_length=256,
                           runner_config=SimpleNamespace(page_size=page_size),
                           model=SimpleNamespace(model=SimpleNamespace(layers=layers)))


def test_the_runner_runs_mla_on_sm100_with_the_bf16_cache(monkeypatch):
    from fluxserve.backend.execution.runners.diffusion_gemma import (
        flashinfer as runner_module,
    )

    monkeypatch.setitem(dg._FULL, "mla", False)
    probes = []
    monkeypatch.setattr(runner_module, "probe_diffusion_gemma_fa4_mla",
                        lambda *a, **k: probes.append((a, k, dg._FULL["mla"])))
    monkeypatch.setattr(fa4_sm100, "load_fa4_sm100_fwd", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    configure = runner_module.DiffusionGemmaFlashInferRunner._configure_full_mla
    on = SimpleNamespace(gemma_full_mla=True)
    configure(_runner(), on, )
    assert probes == [((16, 2), {"page_size": 256, "device": "cpu"}, True)] and dg.gemma_full_mla()
    configure(_runner(), SimpleNamespace(gemma_full_mla=False))
    assert not dg.gemma_full_mla()
    for runner, error, match in ((_runner(kv_dtype=torch.float8_e4m3fn), ValueError, "BF16 cache"),
                                 (_runner(page_size=64), ValueError, "multiple of 128"),
                                 (_runner(k_from_v=(None, None)), ValueError, "needs --gemma-full-k-from-v")):
        with pytest.raises(error, match=match):
            configure(runner, on)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    with pytest.raises(RuntimeError, match="SM100 MLA kernel"):
        configure(_runner(), on)


def test_a_mixed_graphs_mla_view_takes_each_replays_causality(mla_on):
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import FlashInferCudaGraphRunner

    def mixed(cache, phases, kv_lens):
        return cache.build_metadata(phase="mixed", phases=tuple(phases), seq_ids=tuple(range(len(phases))),
                                    q_offsets=tuple(kv - 4 for kv in kv_lens), q_lens=(4,) * len(phases),
                                    kv_lens=tuple(kv_lens), max_q_len=4)

    cache = _cache()
    graph = FlashInferCudaGraphRunner._make_gemma_graph_metadata(mixed(cache, ("commit", "denoise"), (16, 24)), cache)
    view = graph._extras["fa4_mla"]
    assert view.mixed and not any(isinstance(k, tuple) and k[:1] == ("attn512",) for k in graph._extras)
    for phases, kv_lens in ((("denoise", "commit"), (32, 13)), (("commit", "commit"), (17, 30)),
                            (("denoise", "denoise"), (20, 8))):
        replay = mixed(cache, phases, kv_lens)
        FlashInferCudaGraphRunner._copy_gemma_metadata(graph, replay)
        packed_q = torch.randn(8, H, D).to(BF16)
        assert torch.equal(_full().attend(packed_q, cache=cache, metadata=graph),
                           _full().attend(packed_q, cache=cache, metadata=replay))
        assert view.row_causal.tolist() == [p == "commit" for p in phases]


def test_an_attn512_graph_plan_takes_each_replays_causality(mla_on, monkeypatch):
    """Without MLA a mixed graph's full layers run attn512, whose static plan holds a causal flag a row: a replay
    refreshes it with the key lengths."""
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import FlashInferCudaGraphRunner

    monkeypatch.setitem(dg._FULL, "mla", False)
    cache = _cache(page=64)
    meta = dict(seq_ids=(0, 1), q_offsets=(60, 120), q_lens=(4, 4), kv_lens=(64, 124), max_q_len=4)
    graph = FlashInferCudaGraphRunner._make_gemma_graph_metadata(
        cache.build_metadata(phase="mixed", phases=("commit", "denoise"), **meta), cache)
    plans = [p for k, p in graph._extras.items() if isinstance(k, tuple) and k[:1] == ("attn512",)]
    assert len(plans) == 1 and plans[0]["causal"].tolist() == [1, 0]
    FlashInferCudaGraphRunner._copy_gemma_metadata(
        graph, cache.build_metadata(phase="mixed", phases=("denoise", "commit"), **meta))
    assert plans[0]["causal"].tolist() == [0, 1] and plans[0]["kv_lens"].tolist() == [64, 124]


def test_the_runner_takes_mixed_graphs_only_with_per_row_causal_kernels(monkeypatch):
    from fluxserve.backend.execution.runners.diffusion_gemma import flashinfer as runner_module

    for state in (dg._SLIDING, dg._KFROMV):
        for key in list(state):
            monkeypatch.setitem(state, key, state[key])
    configure = runner_module.DiffusionGemmaFlashInferRunner._configure_mixed_graphs
    runner = SimpleNamespace()
    graphs, no_graphs = SimpleNamespace(enable_decode_cuda_graph=True), SimpleNamespace(enable_decode_cuda_graph=False)
    configure(runner, SimpleNamespace(gemma_mixed_graphs=False), graphs)
    assert runner.gemma_mixed_graphs is False
    on = SimpleNamespace(gemma_mixed_graphs=True)
    with pytest.raises(ValueError, match="--use-decode-cuda-graph"):
        configure(runner, on, no_graphs)
    monkeypatch.setitem(dg._SLIDING, "backend", "flashinfer")
    with pytest.raises(ValueError, match="SM100's FA4"):
        configure(runner, on, graphs)
    monkeypatch.setitem(dg._SLIDING, "backend", "fa4")
    monkeypatch.setitem(dg._SLIDING, "tma_page", 128)
    monkeypatch.setitem(dg._KFROMV, "on", False)
    with pytest.raises(ValueError, match="--gemma-full-k-from-v"):
        configure(runner, on, graphs)
    monkeypatch.setitem(dg._KFROMV, "on", True)
    configure(runner, on, graphs)
    assert runner.gemma_mixed_graphs is True
