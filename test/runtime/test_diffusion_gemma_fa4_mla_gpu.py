"""On an SM100 GPU (B200), with FLX-OSS's flash-attn-dllm fork as flash_attn.cute: Diffusion-Gemma's full-attention
layers whose K comes from V (--gemma-full-k-from-v) as FA4 MLA (--gemma-full-mla) give attn512's attention (what
--gemma-full-k-from-v runs without it) on the model's geometry (16 heads, 2 KV heads, head_dim 512, the K cache 128
wide) over the engine's 256-token pages read as 128-token TMA pages: denoising, committing, prefill and mixed rows over
permuted pages, the fp32 attention, and a captured CUDA graph whose view is refreshed at replay. Skipped elsewhere."""

import pytest
import torch
from fluxserve.backend.layers.attention import diffusion_gemma_flashinfer as dg


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(not _sm100(), reason="needs an SM100 GPU and the flash-attn-dllm fork")

H, HKV, D, KD, PAGE, C = 16, 2, 512, 128, 256, 0.6
POOL, ROWS, ROW_PAGES = 96, 8, 12
PAIRS = torch.cat((torch.arange(64), torch.arange(256, 320)))


@pytest.fixture
def mla(monkeypatch):
    for state in (dg._FULL, dg._KFROMV):
        for key in list(state):
            monkeypatch.setitem(state, key, state[key])
    dg.configure_gemma_k_from_v(True, num_heads=H, num_kv_heads=HKV)
    dg.configure_gemma_full_mla(True)


def _cache(seed=0):
    cache = dg.DiffusionGemmaPagedKVCache(
        layer_geometries=[dg.DiffusionGemmaLayerGeometry(HKV, D, key_head_dim=KD)], max_length=16 * PAGE,
        page_size=PAGE, dtype=torch.bfloat16, device="cuda", batch_size=ROWS, num_pages=POOL)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for t in cache.layer_paged_kv(0):
        t.copy_(torch.randn(t.shape, generator=gen, device="cuda").to(torch.bfloat16))
    perm = torch.randperm(POOL, generator=torch.Generator().manual_seed(seed)).tolist()
    cache.set_page_tables(tuple(range(ROWS)), [perm[i * ROW_PAGES:(i + 1) * ROW_PAGES] for i in range(ROWS)])
    return cache


def _metadata(cache, phases, q_lens, kv_lens):
    n = len(phases)
    return cache.build_metadata(phase=phases[0] if n == 1 else "mixed", phases=None if n == 1 else tuple(phases),
                                seq_ids=tuple(range(n)), q_offsets=tuple(kv - q for q, kv in zip(q_lens, kv_lens)),
                                q_lens=tuple(q_lens), kv_lens=tuple(kv_lens), max_q_len=max(q_lens))


def _attention():
    attention = dg.DiffusionGemmaPagedAttention(layer_id=0, num_heads=H, num_kv_heads=HKV, head_dim=D,
                                                scale=D ** -0.5, sliding_window=None)
    attention.k_from_v = C
    return attention


def _attn512(attention, packed_q, cache, metadata):
    dg._FULL["mla"] = False
    try:
        return attention.attend(packed_q, cache=cache, metadata=metadata)
    finally:
        dg._FULL["mla"] = True


def _dense(packed_q, cache, metadata):
    """attn512's K-from-V attention in fp32: a key is RoPE(v) on the rotated pairs (the K cache) and v elsewhere."""
    k_cache, v_cache = cache.layer_paged_kv(0)
    mask = metadata.mask(None)
    pages = metadata.kv_indices_signature
    pairs = PAIRS.to("cuda")
    out, at_q, at_m, at_p = [], 0, 0, 0
    for q_len, kv_len in zip(metadata.q_lens, metadata.kv_lens):
        count = -(-kv_len // PAGE)
        row = torch.tensor(pages[at_p:at_p + count], device="cuda")
        at_p += count
        v = v_cache[row].reshape(-1, HKV, D)[:kv_len].float()
        k = v.clone()
        k[..., pairs] = k_cache[row].reshape(-1, HKV, KD)[:kv_len].float()
        m = mask[at_m:at_m + q_len * kv_len].view(q_len, kv_len)
        at_m += q_len * kv_len
        q = packed_q[at_q:at_q + q_len].float()
        at_q += q_len
        k, v = k.repeat_interleave(H // HKV, dim=1), v.repeat_interleave(H // HKV, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) * D ** -0.5 * C
        p = torch.softmax(s.masked_fill(~m[None], float("-inf")), dim=-1)
        out.append(torch.einsum("hqk,khd->qhd", p, v))
    return torch.cat(out)


def _close(a, b, rel=1e-2):
    err = (a.float() - b.float()).norm() / b.float().norm()
    assert err < rel, f"relative L2 error {err:.3e}"
    assert torch.isfinite(a).all()


CASES = [
    (("denoise",), (256,), (256,)),
    (("denoise",), (256,), (1280,)),
    (("denoise",) * 4, (256,) * 4, (512, 700, 1536, 3072)),
    (("commit", "commit"), (256, 256), (768, 2049)),
    (("prefill",), (700,), (700,)),
    (("prefill",), (300,), (1324,)),
    (("denoise", "denoise", "commit", "prefill"), (256, 256, 256, 200), (1024, 1300, 1792, 456)),
]


@pytest.mark.parametrize("phases,q_lens,kv_lens", CASES)
def test_mla_gives_attn512s_attention(mla, phases, q_lens, kv_lens):
    cache = _cache()
    attention = _attention()
    metadata = _metadata(cache, phases, q_lens, kv_lens)
    packed_q = torch.randn(sum(q_lens), H, D, device="cuda").to(torch.bfloat16)
    out = attention.attend(packed_q, cache=cache, metadata=metadata)
    assert dg.gemma_fa4_mla_view(metadata) is not None and out.shape == packed_q.shape
    _close(out, _attn512(attention, packed_q, cache, metadata))


def test_both_kernels_give_the_fp32_attention(mla):
    cache = _cache()
    attention = _attention()
    metadata = _metadata(cache, ("denoise", "commit"), (256, 256), (1300, 900))
    packed_q = torch.randn(512, H, D, device="cuda").to(torch.bfloat16)
    truth = _dense(packed_q, cache, metadata)
    _close(attention.attend(packed_q, cache=cache, metadata=metadata), truth)
    _close(_attn512(attention, packed_q, cache, metadata), truth)


def test_a_captured_graph_replays_a_refreshed_view(mla):
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import (
        FlashInferCudaGraphRunner,
    )

    cache = _cache()
    attention = _attention()
    phases, q_lens = ("denoise",) * 4, (256,) * 4
    graph_metadata = FlashInferCudaGraphRunner._make_gemma_graph_metadata(
        _metadata(cache, phases, q_lens, (512, 768, 1024, 1280)), cache)
    view = graph_metadata._extras["fa4_mla"]
    assert view.page_table.shape == (4, 32) and view.max_kv_len == 16 * PAGE
    static_q = torch.zeros(1024, H, D, device="cuda", dtype=torch.bfloat16)
    attention.attend(static_q, cache=cache, metadata=graph_metadata)        # compiled before the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = attention.attend(static_q, cache=cache, metadata=graph_metadata)
    for seed, kv_lens in ((1, (3072, 300, 1600, 2049)), (2, (256, 1100, 700, 2500))):
        cache.set_page_tables((0, 1, 2, 3), [list(reversed(p)) for p in cache._page_rows[:4]])
        replay = _metadata(cache, phases, q_lens, kv_lens)
        FlashInferCudaGraphRunner._copy_gemma_metadata(graph_metadata, replay)
        q = torch.randn(1024, H, D, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
        static_q.copy_(q.to(torch.bfloat16))
        graph.replay()
        _close(static_out, attention.attend(static_q, cache=cache, metadata=replay), rel=1e-3)
        _close(static_out, _attn512(attention, static_q, cache, replay))


@pytest.mark.parametrize("phases,q_lens,kv_lens", [CASES[2], CASES[6]])
def test_later_full_layers_replay_with_their_own_factor(mla, phases, q_lens, kv_lens):
    """A forward's full layers after the first call the recorded MLA kernel with their own query, cache and factor c:
    the same bits as a call of their own through the interface, and attn512's attention."""
    layers, factors = 3, (C, 0.45, 0.8)
    cache = dg.DiffusionGemmaPagedKVCache(
        layer_geometries=[dg.DiffusionGemmaLayerGeometry(HKV, D, key_head_dim=KD)] * layers, max_length=16 * PAGE,
        page_size=PAGE, dtype=torch.bfloat16, device="cuda", batch_size=ROWS, num_pages=POOL)
    gen = torch.Generator(device="cuda").manual_seed(3)
    for layer in range(layers):
        for t in cache.layer_paged_kv(layer):
            t.copy_(torch.randn(t.shape, generator=gen, device="cuda").to(torch.bfloat16))
    perm = torch.randperm(POOL, generator=torch.Generator().manual_seed(3)).tolist()
    cache.set_page_tables(tuple(range(ROWS)), [perm[i * ROW_PAGES:(i + 1) * ROW_PAGES] for i in range(ROWS)])
    shared = _metadata(cache, phases, q_lens, kv_lens)
    for layer, c in enumerate(factors):
        attention = dg.DiffusionGemmaPagedAttention(layer_id=layer, num_heads=H, num_kv_heads=HKV, head_dim=D,
                                                    scale=D ** -0.5, sliding_window=None)
        attention.k_from_v = c
        packed_q = torch.randn(sum(q_lens), H, D, device="cuda").to(torch.bfloat16)
        out = attention.attend(packed_q, cache=cache, metadata=shared)
        own = attention.attend(packed_q, cache=cache, metadata=_metadata(cache, phases, q_lens, kv_lens))
        assert torch.equal(out, own), f"layer {layer}: the replayed call differs from the interface's"
        _close(out, _attn512(attention, packed_q, cache, shared))
    calls = dg.gemma_fa4_mla_view(shared).calls
    assert calls and all(entry for entry in calls.values()), f"no replay recorded: {calls}"


def test_a_mixed_graph_replays_full_layers_of_any_causality(mla):
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import FlashInferCudaGraphRunner

    def mixed(cache, phases, kv_lens):
        return cache.build_metadata(phase="mixed", phases=tuple(phases), seq_ids=tuple(range(len(phases))),
                                    q_offsets=tuple(kv - 256 for kv in kv_lens), q_lens=(256,) * len(phases),
                                    kv_lens=tuple(kv_lens), max_q_len=256)

    cache = _cache()
    attention = _attention()
    graph_metadata = FlashInferCudaGraphRunner._make_gemma_graph_metadata(
        mixed(cache, ("commit", "denoise", "denoise", "denoise"), (512, 768, 1024, 1280)), cache)
    assert graph_metadata._extras["fa4_mla"].mixed
    static_q = torch.zeros(1024, H, D, device="cuda", dtype=torch.bfloat16)
    attention.attend(static_q, cache=cache, metadata=graph_metadata)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = attention.attend(static_q, cache=cache, metadata=graph_metadata)
    for seed, phases, kv_lens in ((1, ("denoise", "commit", "denoise", "commit"), (3072, 300, 1600, 2049)),
                                  (2, ("denoise",) * 4, (256, 1100, 700, 2500)),
                                  (3, ("commit",) * 4, (1300, 512, 2304, 900))):
        replay = mixed(cache, phases, kv_lens)
        FlashInferCudaGraphRunner._copy_gemma_metadata(graph_metadata, replay)
        q = torch.randn(1024, H, D, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
        static_q.copy_(q.to(torch.bfloat16))
        graph.replay()
        _close(static_out, attention.attend(static_q, cache=cache, metadata=replay), rel=1e-3)
        _close(static_out, _attn512(attention, static_q, cache, replay))


def test_an_attn512_mixed_graph_replays_full_layers_of_any_causality(mla):
    """Without MLA a mixed graph's full layers run attn512 (K from V), its static plan's causal flags refreshed."""
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import FlashInferCudaGraphRunner

    dg.configure_gemma_full_mla(False)
    cache = _cache()
    attention = _attention()
    meta = lambda phases, kv: dict(phase="mixed", phases=tuple(phases), seq_ids=tuple(range(len(phases))),  # noqa: E731
                                   q_offsets=tuple(k - 256 for k in kv), q_lens=(256,) * len(phases),
                                   kv_lens=tuple(kv), max_q_len=256)
    graph_metadata = FlashInferCudaGraphRunner._make_gemma_graph_metadata(
        cache.build_metadata(**meta(("commit", "denoise", "denoise", "denoise"), (512, 768, 1024, 1280))), cache)
    static_q = torch.zeros(1024, H, D, device="cuda", dtype=torch.bfloat16)
    attention.attend(static_q, cache=cache, metadata=graph_metadata)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = attention.attend(static_q, cache=cache, metadata=graph_metadata)
    for seed, phases, kv_lens in ((1, ("denoise", "commit", "denoise", "commit"), (3072, 300, 1600, 2049)),
                                  (3, ("commit",) * 4, (1300, 512, 2304, 900))):
        replay = cache.build_metadata(**meta(phases, kv_lens))
        FlashInferCudaGraphRunner._copy_gemma_metadata(graph_metadata, replay)
        q = torch.randn(1024, H, D, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
        static_q.copy_(q.to(torch.bfloat16))
        graph.replay()
        _close(static_out, attention.attend(static_q, cache=cache, metadata=replay), rel=1e-3)
        _close(static_out, _dense(static_q, cache, replay))
