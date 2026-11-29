"""On an SM100 GPU (B200), with FLX-OSS's flash-attn-dllm fork as flash_attn.cute: Diffusion-Gemma's sliding-window
layers on the fork's head_dim-256 2CTA kernel give FlashInfer's custom-mask attention (what a server without
--gemma-sliding-attention runs) on the model's geometry (16 heads, 8 KV heads, head_dim 256, window 1024) over the
engine's 256-token pages read as 128-token TMA pages: denoising, committing, prefill and mixed rows over permuted
pages, with KV splits, and inside a captured CUDA graph whose view is refreshed at replay. Skipped elsewhere."""

import pytest
import torch
from fluxserve.backend.layers.attention import diffusion_gemma_flashinfer as dg


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(not _sm100(), reason="needs an SM100 GPU and the flash-attn-dllm fork")

H, HKV, D, W, PAGE = 16, 8, 256, 1024, 256
POOL, ROWS, ROW_PAGES = 96, 8, 12                  # 8 rows of 12 pages (3,072 keys) each, permuted over the pool


@pytest.fixture
def sm100(monkeypatch):
    for key in list(dg._SLIDING):
        monkeypatch.setitem(dg._SLIDING, key, dg._SLIDING[key])
    dg.configure_gemma_sliding_attention("fa4", window=W, kv_dtype=torch.bfloat16, tma_page=128)


def _cache(seed=0):
    cache = dg.DiffusionGemmaPagedKVCache(
        layer_geometries=[dg.DiffusionGemmaLayerGeometry(HKV, D)], max_length=16 * PAGE, page_size=PAGE,
        dtype=torch.bfloat16, device="cuda", batch_size=ROWS, num_pages=POOL)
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
    return dg.DiffusionGemmaPagedAttention(layer_id=0, num_heads=H, num_kv_heads=HKV, head_dim=D, scale=D ** -0.5,
                                           sliding_window=W)


def _flashinfer(attention, packed_q, cache, metadata):
    backend = dg._SLIDING["backend"]
    dg._SLIDING["backend"] = "flashinfer"
    try:
        return attention.attend(packed_q, cache=cache, metadata=metadata)
    finally:
        dg._SLIDING["backend"] = backend


def _dense(packed_q, cache, metadata):
    """The custom mask's attention in fp32 (one small case: the truth both kernels are held to)."""
    k_cache, v_cache = cache.layer_paged_kv(0)
    mask = metadata.mask(W)
    pages = metadata.kv_indices_signature
    out, at_q, at_m, at_p = [], 0, 0, 0
    for q_len, kv_len in zip(metadata.q_lens, metadata.kv_lens):
        count = -(-kv_len // PAGE)
        row = torch.tensor(pages[at_p:at_p + count], device="cuda")
        at_p += count
        k = k_cache[row].reshape(-1, HKV, D)[:kv_len].float()
        v = v_cache[row].reshape(-1, HKV, D)[:kv_len].float()
        m = mask[at_m:at_m + q_len * kv_len].view(q_len, kv_len)
        at_m += q_len * kv_len
        q = packed_q[at_q:at_q + q_len].float()
        at_q += q_len
        k, v = k.repeat_interleave(H // HKV, dim=1), v.repeat_interleave(H // HKV, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) * D ** -0.5
        p = torch.softmax(s.masked_fill(~m[None], float("-inf")), dim=-1)
        out.append(torch.einsum("hqk,khd->qhd", p, v))
    return torch.cat(out)


def _close(a, b, rel=1e-2):
    err = (a.float() - b.float()).norm() / b.float().norm()
    assert err < rel, f"relative L2 error {err:.3e}"
    assert torch.isfinite(a).all()


CASES = [
    (("denoise",), (256,), (256,)),
    (("denoise",), (256,), (1280,)),                                        # the window binds
    (("denoise",) * 4, (256,) * 4, (512, 700, 1536, 3072)),
    (("commit", "commit"), (256, 256), (768, 2049)),
    (("prefill",), (700,), (700,)),
    (("prefill",), (300,), (1324,)),                                         # a later prefill chunk
    (("denoise", "denoise", "commit", "prefill"), (256, 256, 256, 200), (1024, 1300, 1792, 456)),   # mixed
]


@pytest.mark.parametrize("phases,q_lens,kv_lens", CASES)
def test_fa4_gives_flashinfers_custom_mask(sm100, phases, q_lens, kv_lens):
    cache = _cache()
    attention = _attention()
    metadata = _metadata(cache, phases, q_lens, kv_lens)
    packed_q = torch.randn(sum(q_lens), H, D, device="cuda").to(torch.bfloat16)
    out = attention.attend(packed_q, cache=cache, metadata=metadata)
    assert dg.gemma_fa4_view(metadata) is not None
    _close(out, _flashinfer(attention, packed_q, cache, metadata))


def test_both_kernels_give_the_fp32_attention(sm100):
    cache = _cache()
    attention = _attention()
    metadata = _metadata(cache, ("denoise", "commit"), (256, 256), (1300, 900))
    packed_q = torch.randn(512, H, D, device="cuda").to(torch.bfloat16)
    truth = _dense(packed_q, cache, metadata)
    _close(attention.attend(packed_q, cache=cache, metadata=metadata), truth)
    _close(_flashinfer(attention, packed_q, cache, metadata), truth)


@pytest.mark.parametrize("splits", [2, 4])
def test_kv_splits_give_the_same_attention(sm100, splits):
    cache = _cache()
    attention = _attention()
    phases, q_lens, kv_lens = ("denoise",) * 4, (256,) * 4, (512, 700, 1536, 3072)
    packed_q = torch.randn(1024, H, D, device="cuda").to(torch.bfloat16)
    whole = attention.attend(packed_q, cache=cache, metadata=_metadata(cache, phases, q_lens, kv_lens))
    dg._SLIDING["force"] = ("fa4", splits)
    try:
        metadata = _metadata(cache, phases, q_lens, kv_lens)
        split = attention.attend(packed_q, cache=cache, metadata=metadata)
        assert dg.gemma_fa4_view(metadata).num_splits == splits
    finally:
        dg._SLIDING["force"] = None
    _close(split, whole, rel=5e-3)


def test_a_captured_graph_replays_a_refreshed_view(sm100):
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import (
        FlashInferCudaGraphRunner,
    )

    cache = _cache()
    attention = _attention()
    phases, q_lens = ("denoise",) * 4, (256,) * 4
    graph_metadata = FlashInferCudaGraphRunner._make_gemma_graph_metadata(
        _metadata(cache, phases, q_lens, (512, 768, 1024, 1280)), cache)
    view = graph_metadata._extras["fa4"]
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
        _close(static_out, _flashinfer(attention, static_q, cache, replay))


def _layers_cache(layers, seed=0):
    cache = dg.DiffusionGemmaPagedKVCache(
        layer_geometries=[dg.DiffusionGemmaLayerGeometry(HKV, D)] * layers, max_length=16 * PAGE, page_size=PAGE,
        dtype=torch.bfloat16, device="cuda", batch_size=ROWS, num_pages=POOL)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for layer in range(layers):
        for t in cache.layer_paged_kv(layer):
            t.copy_(torch.randn(t.shape, generator=gen, device="cuda").to(torch.bfloat16))
    perm = torch.randperm(POOL, generator=torch.Generator().manual_seed(seed)).tolist()
    cache.set_page_tables(tuple(range(ROWS)), [perm[i * ROW_PAGES:(i + 1) * ROW_PAGES] for i in range(ROWS)])
    return cache


@pytest.mark.parametrize("phases,q_lens,kv_lens", [CASES[2], CASES[5], CASES[6]])
def test_later_layers_replay_the_first_layers_compiled_call(sm100, phases, q_lens, kv_lens):
    """A forward's layers after the first call the recorded kernel with their own query and cache: the same bits as
    a call of their own through the interface (a fresh view), and FlashInfer's attention."""
    from fluxserve.backend.layers.attention import fa4_sm100

    layers = 3
    cache = _layers_cache(layers)
    shared = _metadata(cache, phases, q_lens, kv_lens)
    for layer in range(layers):
        attention = dg.DiffusionGemmaPagedAttention(layer_id=layer, num_heads=H, num_kv_heads=HKV, head_dim=D,
                                                    scale=D ** -0.5, sliding_window=W)
        packed_q = torch.randn(sum(q_lens), H, D, device="cuda").to(torch.bfloat16)
        out = attention.attend(packed_q, cache=cache, metadata=shared)
        own = attention.attend(packed_q, cache=cache, metadata=_metadata(cache, phases, q_lens, kv_lens))
        assert torch.equal(out, own), f"layer {layer}: the replayed call differs from the interface's"
        _close(out, _flashinfer(attention, packed_q, cache, shared))
    calls = dg.gemma_fa4_view(shared).calls
    assert calls and all(entry for entry in calls.values()), f"no replay recorded: {calls}"
    assert fa4_sm100.load_fa4_sm100_fwd() is not None


def test_a_captured_graph_of_several_layers_replays_inside_the_capture(sm100):
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import FlashInferCudaGraphRunner

    layers = 3
    cache = _layers_cache(layers)
    attentions = [dg.DiffusionGemmaPagedAttention(layer_id=i, num_heads=H, num_kv_heads=HKV, head_dim=D,
                                                  scale=D ** -0.5, sliding_window=W) for i in range(layers)]
    phases, q_lens = ("denoise",) * 4, (256,) * 4
    graph_metadata = FlashInferCudaGraphRunner._make_gemma_graph_metadata(
        _metadata(cache, phases, q_lens, (512, 768, 1024, 1280)), cache)
    static_q = torch.zeros(1024, H, D, device="cuda", dtype=torch.bfloat16)
    for attention in attentions:                                            # compiled before the capture
        attention.attend(static_q, cache=cache, metadata=_metadata(cache, phases, q_lens, (512, 768, 1024, 1280)))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [a.attend(static_q, cache=cache, metadata=graph_metadata) for a in attentions]
    assert graph_metadata._extras["fa4"].calls, "the capture's later layers did not replay"
    replay = _metadata(cache, phases, q_lens, (3072, 300, 1600, 2049))
    FlashInferCudaGraphRunner._copy_gemma_metadata(graph_metadata, replay)
    static_q.copy_(torch.randn(1024, H, D, device="cuda").to(torch.bfloat16))
    graph.replay()
    for attention, out in zip(attentions, outs):
        _close(out, attention.attend(static_q, cache=cache, metadata=_metadata(cache, phases, q_lens,
                                                                               (3072, 300, 1600, 2049))), rel=1e-3)


def _mixed_metadata(cache, phases, kv_lens):
    return cache.build_metadata(phase="mixed", phases=tuple(phases), seq_ids=tuple(range(len(phases))),
                                q_offsets=tuple(kv - 256 for kv in kv_lens), q_lens=(256,) * len(phases),
                                kv_lens=tuple(kv_lens), max_q_len=256)


def test_a_mixed_graph_replays_rows_of_any_causality(sm100):
    """--gemma-mixed-graphs: a graph captured with one committing row replays forwards whose rows commit or denoise in
    any pattern; each replay gives the eager forward's attention and FlashInfer's custom mask."""
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import FlashInferCudaGraphRunner

    cache = _cache()
    attention = _attention()
    capture = _mixed_metadata(cache, ("commit", "denoise", "denoise", "denoise"), (512, 768, 1024, 1280))
    graph_metadata = FlashInferCudaGraphRunner._make_gemma_graph_metadata(capture, cache)
    assert graph_metadata._extras["fa4"].mixed
    static_q = torch.zeros(1024, H, D, device="cuda", dtype=torch.bfloat16)
    attention.attend(static_q, cache=cache, metadata=graph_metadata)       # compiled before the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = attention.attend(static_q, cache=cache, metadata=graph_metadata)
    for seed, phases, kv_lens in ((1, ("denoise", "commit", "denoise", "commit"), (3072, 300, 1600, 2049)),
                                  (2, ("denoise",) * 4, (256, 1100, 700, 2500)),
                                  (3, ("commit",) * 4, (1300, 512, 2304, 900))):
        replay = _mixed_metadata(cache, phases, kv_lens)
        FlashInferCudaGraphRunner._copy_gemma_metadata(graph_metadata, replay)
        q = torch.randn(1024, H, D, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
        static_q.copy_(q.to(torch.bfloat16))
        graph.replay()
        _close(static_out, attention.attend(static_q, cache=cache, metadata=replay), rel=1e-3)
        _close(static_out, _flashinfer(attention, static_q, cache, replay))
