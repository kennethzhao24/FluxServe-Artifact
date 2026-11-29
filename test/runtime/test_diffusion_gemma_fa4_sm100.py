"""--gemma-sliding-attention fa4 on SM100: Diffusion-Gemma's sliding-window layers on the SM100 head_dim-256 2CTA
kernel of FLX-OSS's flash-attn-dllm fork, with the BF16 cache. The kernel loads pages by TMA, a page per 128-key
tile, so the engine's pages (256 tokens) are read as pages of 128: the cache viewed as [2 * pages, 128, H, D] and
each page p as pages 2p and 2p + 1 of the view's page table. The fork's forward is a fake here (fa4_sm100_fake: its
interface's contract and call convention, the attention in fp32 over TMA pages); the TMA page is 4 tokens and the
cache's page 8, so that the split is the same as on the GPU (two TMA pages a cache page). Checked: the view's page
table and the windows give the custom mask on denoising, committing, prefill and mixed rows over permuted pages (mixed
rows: two calls into one output, no merge); a forward's later layers replay its first layer's compiled call with their
own caches; pages that are not whole TMA pages stay on FlashInfer; a decode graph's static view counts TMA pages; the
probe compiles on the BF16 cache; the configuration, the loader and the runner refuse what the kernel cannot run. The
kernel itself is checked on the GPU (test_diffusion_gemma_fa4_sm100_gpu.py)."""

import math
from types import SimpleNamespace

import pytest
import torch
from fa4_sm100_fake import FakeFlashAttnFwd
from fluxserve.backend.layers.attention import diffusion_gemma_flashinfer as dg
from fluxserve.backend.layers.attention import fa4, fa4_sm100

BF16 = torch.bfloat16
H, HKV, D, PAGE, TMA, WINDOW = 4, 2, 16, 8, 4, 10


def fake_append(k, v, batch_indices, positions, caches, kv_indices, kv_indptr, last_page_len, kv_layout):
    k_cache, v_cache = caches
    page = k_cache.shape[1]
    for t in range(k.shape[0]):
        b, pos = int(batch_indices[t]), int(positions[t])
        slot = int(kv_indices[int(kv_indptr[b]) + pos // page])
        k_cache[slot, pos % page] = k[t]
        v_cache[slot, pos % page] = v[t]


@pytest.fixture
def sm100(monkeypatch):
    monkeypatch.setitem(dg._SLIDING, "backend", "fa4")
    monkeypatch.setitem(dg._SLIDING, "window", WINDOW)
    monkeypatch.setitem(dg._SLIDING, "table", None)
    monkeypatch.setitem(dg._SLIDING, "force", None)
    monkeypatch.setitem(dg._SLIDING, "kv_dtype", BF16)
    monkeypatch.setitem(dg._SLIDING, "tma_page", TMA)
    fake = FakeFlashAttnFwd(TMA)
    monkeypatch.setattr(fa4_sm100, "load_fa4_sm100_fwd", lambda: fake)
    monkeypatch.setattr(fa4, "load_fa4_varlen_func", lambda: pytest.fail("the SM120 FA4 loaded"))
    monkeypatch.setattr(dg, "require_diffusion_gemma_flashinfer", lambda: (None, None, None, fake_append))
    flashinfer_runs = []

    class FakeWrapper:
        def plan(self, *args, **kwargs):
            pass

        def run(self, q, caches, out=None):
            flashinfer_runs.append(q.shape[0])
            result = torch.zeros(q.shape, dtype=BF16)
            if out is not None:
                out.copy_(result)
            return result

    monkeypatch.setattr(dg.DiffusionGemmaPagedAttention, "_state",
                        lambda self, device, kind="custom": SimpleNamespace(wrapper=FakeWrapper(), plan_key=None))
    return SimpleNamespace(calls=fake.kernel_calls, interface=fake.interface_calls, flashinfer_runs=flashinfer_runs)


ROWS = ([7, 2, 9, 4], [0, 11, 5, 3], [10, 1, 8, 6])


def _cache(page=PAGE, seed=0, layers=1):
    """A pool of 12 pages for 3 rows, filled with BF16 noise (the rows' earlier keys and values), each row on pages
    out of order; ``layers`` sliding layers of one geometry."""
    cache = dg.DiffusionGemmaPagedKVCache(
        layer_geometries=[dg.DiffusionGemmaLayerGeometry(HKV, D)] * layers, max_length=4 * page, page_size=page,
        dtype=BF16, device="cpu", batch_size=3, num_pages=12)
    gen = torch.Generator().manual_seed(seed)
    for layer in range(layers):
        for t in cache.layer_paged_kv(layer):
            t.copy_(torch.randn(t.shape, generator=gen).to(BF16))
    cache.set_page_tables((0, 1, 2), ROWS)
    return cache


def _metadata(cache, phases, q_lens, kv_lens):
    n = len(phases)
    uniform = len(set(phases)) == 1
    return cache.build_metadata(phase=phases[0] if uniform else "mixed", phases=None if uniform else tuple(phases),
                                seq_ids=tuple(range(n)), q_offsets=tuple(kv - q for q, kv in zip(q_lens, kv_lens)),
                                q_lens=tuple(q_lens), kv_lens=tuple(kv_lens), max_q_len=max(q_lens))


def _dense(packed_q, cache, metadata, scale, layer=0):
    """The custom mask's attention (``DiffusionGemmaAttentionMetadata.mask``, FlashInfer's eager path) in fp32."""
    k_cache, v_cache = cache.layer_paged_kv(layer)
    page = cache.page_size
    flat_k, flat_v = k_cache.reshape(-1, HKV, D), v_cache.reshape(-1, HKV, D)
    mask = metadata.mask(WINDOW)
    pages = metadata.kv_indices_signature
    out, at_q, at_m, at_p = [], 0, 0, 0
    for q_len, kv_len in zip(metadata.q_lens, metadata.kv_lens):
        count = math.ceil(kv_len / page)
        row_pages = pages[at_p:at_p + count]
        at_p += count
        slots = torch.tensor([row_pages[j // page] * page + j % page for j in range(kv_len)])
        k, v = flat_k[slots].float(), flat_v[slots].float()
        m = mask[at_m:at_m + q_len * kv_len].view(q_len, kv_len)
        at_m += q_len * kv_len
        qq = packed_q[at_q:at_q + q_len].float()
        at_q += q_len
        row = torch.zeros(q_len, H, D)
        for h in range(H):
            s = (qq[:, h] @ k[:, h // (H // HKV)].T) * scale
            row[:, h] = torch.softmax(s.masked_fill(~m, float("-inf")), dim=-1) @ v[:, h // (H // HKV)]
        out.append(row.to(BF16))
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
    packed_out = out.transpose(1, 2).reshape(n * q_len, H, D).index_select(0, gather)
    return packed_q, packed_out


def _sliding(layer=0):
    return dg.DiffusionGemmaPagedAttention(layer_id=layer, num_heads=H, num_kv_heads=HKV, head_dim=D, scale=0.25,
                                           sliding_window=WINDOW)


def _tma_table(kv_lens, width=None):
    """Each row's cache pages as TMA pages (p -> 2p, 2p + 1), padded with page 0."""
    rows = []
    for row, kv in zip(ROWS, kv_lens):
        pages = [p * (PAGE // TMA) + j for p in row[:math.ceil(kv / PAGE)] for j in range(PAGE // TMA)]
        rows.append(pages)
    width = max(len(r) for r in rows) if width is None else width
    return [r + [0] * (width - len(r)) for r in rows]


@pytest.mark.parametrize("phases,q_lens,kv_lens", [
    (("denoise",), (4,), (30,)),                                     # the window binds: keys 0..19 drop out
    (("denoise", "denoise"), (4, 4), (13, 32)),                      # a key length inside a TMA page, one at the end
    (("commit", "commit"), (4, 4), (30, 17)),
    (("prefill",), (19,), (21,)),                                    # a causal chunk longer than the window
    (("denoise", "commit", "denoise"), (4, 3, 2), (30, 11, 7)),      # mixed: two calls
    (("commit", "denoise", "prefill"), (4, 4, 5), (32, 12, 5)),
])
def test_tma_pages_give_the_custom_mask(sm100, phases, q_lens, kv_lens):
    cache = _cache()
    attention = _sliding()
    metadata = _metadata(cache, phases, q_lens, kv_lens)
    packed_q, packed_out = _forward(attention, cache, metadata)
    expected = _dense(packed_q, cache, metadata, attention.scale)
    assert torch.allclose(packed_out.float(), expected.float(), atol=2e-2, rtol=0)
    assert sm100.flashinfer_runs == []
    mixed = len({p == "denoise" for p in phases}) > 1
    assert len(sm100.calls) == len(sm100.interface) == (2 if mixed else 1)
    for call in sm100.calls:
        assert call["window_size"] == ((WINDOW - 1, None) if call["causal"] else (WINDOW - 1, WINDOW - 1))
        assert call["pages"] == 13 * (PAGE // TMA)                  # the pool and its dummy page, as TMA pages
        assert call["page_table"] == _tma_table(kv_lens)
    for call in sm100.interface:
        assert call["max_seqlen_k"] == max(kv_lens) and call["max_seqlen_q"] == max(q_lens)
    if mixed:                                                        # each call over its own rows, one output
        causal = [p != "denoise" for p in phases]
        by_kind = {c["causal"]: c for c in sm100.calls}
        for kind in (False, True):
            assert by_kind[kind]["seqused_q"] == [q if c == kind else 0 for c, q in zip(causal, q_lens)]
            assert by_kind[kind]["seqused_k"] == [k if c == kind else 0 for c, k in zip(causal, kv_lens)]


@pytest.mark.parametrize("phases,q_lens,kv_lens", [
    (("denoise", "denoise"), (4, 4), (13, 32)),
    (("commit", "denoise", "prefill"), (4, 4, 5), (32, 12, 5)),
])
def test_a_forwards_later_layers_replay_its_first_layers_call(sm100, phases, q_lens, kv_lens):
    cache = _cache(layers=3)
    metadata = _metadata(cache, phases, q_lens, kv_lens)
    for layer in range(3):
        packed_q, packed_out = _forward(_sliding(layer), cache, metadata, seed=10 + layer)
        expected = _dense(packed_q, cache, metadata, 0.25, layer=layer)
        assert torch.allclose(packed_out.float(), expected.float(), atol=2e-2, rtol=0)
    calls = 2 if len({p == "denoise" for p in phases}) > 1 else 1
    assert len(sm100.interface) == calls and len(sm100.calls) == 3 * calls    # the interface once a kind of call
    assert len({c["k"] for c in sm100.calls}) == 3                             # each layer's own cache


def test_a_call_the_replay_does_not_understand_takes_the_interface_every_time(sm100, monkeypatch):
    monkeypatch.setattr(fa4_sm100, "_replay_entry", lambda recorded, tensors, scale: None)
    cache = _cache(layers=2)
    metadata = _metadata(cache, ("denoise", "denoise"), (4, 4), (13, 32))
    for layer in range(2):
        packed_q, packed_out = _forward(_sliding(layer), cache, metadata, seed=20 + layer)
        assert torch.allclose(packed_out.float(), _dense(packed_q, cache, metadata, 0.25, layer=layer).float(),
                              atol=2e-2, rtol=0)
    assert len(sm100.interface) == len(sm100.calls) == 2


def test_the_replay_entry_finds_each_tensor_once():
    q, k, v, out = (torch.zeros(2, 3) for _ in range(4))
    table = torch.zeros(2, 2, dtype=torch.int32)
    args = [q, k, v, out, None, 0.5, table, 7, None]
    kernel = object()
    entry = fa4_sm100._replay_entry([(kernel, args)], {"q": q, "k": k, "v": v, "qv": None, "out": out}, 0.5)
    f32 = torch.float32
    assert entry[0] is kernel and entry[2] == {"q": (0, f32), "k": (1, f32), "v": (2, f32), "out": (3, f32),
                                               "scale": (5, None)}
    assert entry[1][:6] == [None] * 6 and entry[1][6] is table
    q8, k8, v8 = (torch.zeros(2, 3).to(torch.float8_e4m3fn) for _ in range(3))      # E4M3, handed over as bytes
    bf = torch.zeros(2, 3, dtype=torch.bfloat16)
    entry = fa4_sm100._replay_entry([(kernel, [q8.view(torch.uint8), k8.view(torch.uint8), v8.view(torch.uint8), bf, 0.5])],
                              {"q": q8, "k": k8, "v": v8, "out": bf}, 0.5)
    assert entry[2] == {"q": (0, torch.uint8), "k": (1, torch.uint8), "v": (2, torch.uint8),
                        "out": (3, torch.bfloat16), "scale": (4, None)}
    assert fa4_sm100._replay_entry([(kernel, args)] * 2, {"q": q}, 0.5) is None              # two kernels
    assert fa4_sm100._replay_entry([(kernel, args + [0.25])], {"q": q}, 0.5) is None         # two floats
    assert fa4_sm100._replay_entry([(kernel, args + [q])], {"q": q}, 0.5) is None            # q twice
    assert fa4_sm100._replay_entry([(kernel, args)], {"q": torch.zeros(2, 3)}, 0.5) is None  # q not there


def test_the_view_counts_tma_pages(sm100):
    cache = _cache()
    metadata = _metadata(cache, ("denoise", "denoise"), (4, 4), (30, 10))
    view = dg.gemma_fa4_view(metadata)
    assert view.page_table.shape == (2, 8) and view.page_table.tolist() == _tma_table((30, 10))
    assert view.kv_lens.tolist() == [30, 10] and view.max_kv_len == 30 and view.row_causal is None


def test_pages_that_are_not_whole_tma_pages_stay_on_flashinfer(sm100, monkeypatch, caplog):
    cache = _cache(page=6)                                           # 6 = 1.5 TMA pages
    metadata = _metadata(cache, ("denoise",), (4,), (20,))
    assert dg.gemma_fa4_view(metadata) is None
    assert dg.gemma_fa4_static_view(metadata, cache) is False
    monkeypatch.setattr(dg, "_WARNED", set())
    with caplog.at_level("WARNING", logger=dg.__name__):
        _forward(_sliding(), cache, metadata)
        _forward(_sliding(), cache, metadata)
    assert sm100.calls == [] and sm100.flashinfer_runs
    assert sum("6-token pages runs FlashInfer" in record.getMessage() for record in caplog.records) == 1


def test_an_e4m3_cache_and_the_full_layers_never_take_the_sm100_kernel(sm100):
    cache = dg.DiffusionGemmaPagedKVCache(
        layer_geometries=[dg.DiffusionGemmaLayerGeometry(HKV, D)], max_length=4 * PAGE, page_size=PAGE,
        dtype=torch.float8_e4m3fn, device="cpu", batch_size=1)
    packed_q = torch.zeros(4, H, D, dtype=BF16)
    metadata = cache.build_metadata(phase="denoise", seq_ids=(0,), q_offsets=(26,), q_lens=(4,), kv_lens=(30,),
                                    max_q_len=4)
    _sliding().attend(packed_q, cache=cache, metadata=metadata)
    full = dg.DiffusionGemmaPagedAttention(layer_id=0, num_heads=H, num_kv_heads=HKV, head_dim=D, scale=0.25,
                                           sliding_window=None)
    bf16 = _cache()
    full.attend(packed_q, cache=bf16, metadata=_metadata(bf16, ("denoise",), (4,), (30,)))
    assert sm100.calls == [] and len(sm100.flashinfer_runs) == 2


def test_a_decode_graphs_view_counts_tma_pages_and_is_refreshed_at_replay(sm100):
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import (
        FlashInferCudaGraphRunner,
    )

    cache = _cache()
    captured = _metadata(cache, ("denoise", "denoise"), (4, 4), (16, 24))
    graph = FlashInferCudaGraphRunner._make_gemma_graph_metadata(captured, cache)
    view = graph._extras["fa4"]
    assert view.page_table.shape == (2, cache.pages_per_sequence * (PAGE // TMA)) and view.max_kv_len == 32
    cache.set_page_tables((0, 1), ([3, 8, 1, 6], [9, 2, 11, 0]))
    replay = _metadata(cache, ("denoise", "denoise"), (4, 4), (32, 13))
    FlashInferCudaGraphRunner._copy_gemma_metadata(graph, replay)
    assert view.page_table.tolist() == [[6, 7, 16, 17, 2, 3, 12, 13], [18, 19, 4, 5, 0, 0, 0, 0]]
    assert view.kv_lens.tolist() == [32, 13]
    attention = _sliding()
    packed_q = torch.randn(8, H, D).to(BF16)
    assert torch.equal(attention.attend(packed_q, cache=cache, metadata=graph),
                       attention.attend(packed_q, cache=cache, metadata=replay))
    assert [c["max_seqlen_k"] for c in sm100.interface] == [32, 32]


def test_the_probe_compiles_on_the_bf16_cache(sm100):
    dg.probe_diffusion_gemma_fa4(H, HKV, D, page_size=PAGE, device="cpu")
    # a non-causal, a causal and a mixed forward (two calls), each over four cache pages of TMA pages
    assert len(sm100.calls) == len(sm100.interface) == 4 and {c["causal"] for c in sm100.calls} == {False, True}
    assert all(len(c["page_table"][0]) == 4 * (PAGE // TMA) for c in sm100.calls)
    assert all(c["max_seqlen_k"] == 4 * PAGE for c in sm100.interface)


def test_configure_takes_the_cache_and_refuses_what_no_kernel_reads(monkeypatch):
    for key in ("backend", "window", "table", "force", "kv_dtype", "tma_page"):
        monkeypatch.setitem(dg._SLIDING, key, dg._SLIDING[key])
    dg.configure_gemma_sliding_attention("fa4", window=WINDOW, kv_dtype=BF16, tma_page=128)
    assert dg._SLIDING["kv_dtype"] == BF16 and dg._SLIDING["tma_page"] == 128
    assert dg._page_split(256, 128) == 2 and dg._page_split(128, 128) == 1 and dg._page_split(64, 128) is None
    dg.configure_gemma_sliding_attention("fa4", window=WINDOW)                  # SM120: E4M3, pages as they are
    assert dg._SLIDING["kv_dtype"] == torch.float8_e4m3fn and dg._SLIDING["tma_page"] is None
    assert dg._page_split(64, None) == 1
    with pytest.raises(ValueError, match="E4M3 or BF16"):
        dg.configure_gemma_sliding_attention("fa4", window=WINDOW, kv_dtype=torch.float16)
    with pytest.raises(ValueError, match="E4M3 or BF16"):
        dg.configure_gemma_sliding_attention("fa4", window=WINDOW, kv_dtype=BF16, tma_page=0)
    with pytest.raises(ValueError, match="fi8 reads the E4M3"):
        dg.configure_gemma_sliding_attention("fi8", window=WINDOW, kv_dtype=BF16, tma_page=128)


def test_the_sm100_loader_needs_the_fork(monkeypatch):
    import sys
    from types import ModuleType

    def fork(q, k, v, qv=None, *, window_left_anchor="query"):
        pass

    def upstream(q, k, v, qv=None):
        pass

    module = ModuleType("flash_attn.cute")
    monkeypatch.setitem(sys.modules, "flash_attn.cute", module)
    for function, ok in ((fork, True), (upstream, False)):
        module.flash_attn_varlen_func = function
        fa4_sm100.load_fa4_sm100_varlen_func.cache_clear()
        if ok:
            assert fa4_sm100.load_fa4_sm100_varlen_func() is fork
        else:
            with pytest.raises(RuntimeError, match="flash-attn-dllm fork"):
                fa4_sm100.load_fa4_sm100_varlen_func()
    fa4_sm100.load_fa4_sm100_varlen_func.cache_clear()


def test_the_sm100_forward_loader_needs_an_output_buffer(monkeypatch):
    import sys
    from types import ModuleType

    def fork(q, k, v, qv=None, *, cu_seqlens_q=None, seqused_q=None, window_size_left=None, window_size_right=None,
             out=None):
        pass

    def older(q, k, v, qv=None, *, cu_seqlens_q=None, seqused_q=None, window_size_left=None, window_size_right=None):
        pass

    module = ModuleType("flash_attn.cute.interface")
    monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", module)
    monkeypatch.setattr(fa4_sm100, "load_fa4_sm100_varlen_func", lambda: None)
    for function, ok in ((fork, True), (older, False)):
        module._flash_attn_fwd = function
        fa4_sm100.load_fa4_sm100_fwd.cache_clear()
        if ok:
            assert fa4_sm100.load_fa4_sm100_fwd() is fork
        else:
            with pytest.raises(RuntimeError, match="has no out"):
                fa4_sm100.load_fa4_sm100_fwd()
    fa4_sm100.load_fa4_sm100_fwd.cache_clear()


def _runner(kv_dtype, page_size=256):
    layers = [SimpleNamespace(self_attn=SimpleNamespace(sliding_window=w)) for w in (1024, None, 1024)]
    return SimpleNamespace(device="cpu", kv_cache_dtype=kv_dtype, block_length=256,
                           runner_config=SimpleNamespace(page_size=page_size),
                           model=SimpleNamespace(model=SimpleNamespace(layers=layers)))


def test_the_runner_runs_sm100_on_the_bf16_cache_in_whole_tma_pages(monkeypatch):
    from fluxserve.backend.execution.runners.diffusion_gemma import (
        flashinfer as runner_module,
    )

    for key in ("backend", "window", "table", "force", "kv_dtype", "tma_page"):
        monkeypatch.setitem(dg._SLIDING, key, dg._SLIDING[key])
    probes = []
    monkeypatch.setattr(runner_module, "probe_diffusion_gemma_fa4",
                        lambda *a, **k: probes.append((a, k, dict(dg._SLIDING))))
    monkeypatch.setattr(fa4_sm100, "load_fa4_sm100_fwd", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    configure = runner_module.DiffusionGemmaFlashInferRunner._configure_sliding_attention
    geometries = [(16, 8, 256), (16, 2, 512), (16, 8, 256)]
    args = SimpleNamespace(gemma_sliding_attention="fa4", fp8_attention_kernel="fa4", gemma_sliding_table="")
    configure(_runner(BF16), args, geometries)
    (call_args, call_kwargs, state), = probes
    assert call_args == (16, 8, 256) and call_kwargs["page_size"] == 256
    assert state["kv_dtype"] == BF16 and state["tma_page"] == 128 and state["window"] == 1024
    with pytest.raises(ValueError, match="BF16 cache"):
        configure(_runner(torch.float8_e4m3fn), args, geometries)
    with pytest.raises(ValueError, match="multiple of 128"):
        configure(_runner(BF16, page_size=64), args, geometries)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    with pytest.raises(RuntimeError, match="SM120 .E4M3. or SM100 .BF16."):
        configure(_runner(BF16), args, geometries)


def _mixed(cache, phases, kv_lens):
    q_lens = (4,) * len(phases)
    return cache.build_metadata(phase="mixed", phases=tuple(phases), seq_ids=tuple(range(len(phases))),
                                q_offsets=tuple(kv - 4 for kv in kv_lens), q_lens=q_lens, kv_lens=tuple(kv_lens),
                                max_q_len=4)


def test_a_mixed_graphs_view_takes_each_replays_causality(sm100):
    """--gemma-mixed-graphs: a graph captured with one row committing replays forwards of any rows: its static view
    takes each replay's causality and both calls' lengths, and gives the eager forward's attention."""
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import (
        FlashInferCudaGraphRunner,
    )

    cache = _cache()
    graph = FlashInferCudaGraphRunner._make_gemma_graph_metadata(
        _mixed(cache, ("commit", "denoise", "denoise"), (16, 24, 30)), cache)
    view = graph._extras["fa4"]
    assert view.mixed and view.row_causal is not None and view.split_lens is not None
    attention = _sliding()
    for phases, kv_lens in ((("denoise", "commit", "denoise"), (32, 13, 21)),
                            (("denoise", "denoise", "denoise"), (16, 24, 30)),
                            (("commit", "commit", "commit"), (8, 31, 17))):
        replay = _mixed(cache, phases, kv_lens)
        FlashInferCudaGraphRunner._copy_gemma_metadata(graph, replay)
        assert view.row_causal.tolist() == [p == "commit" for p in phases]
        assert view.split_lens[1][0].tolist() == [4 if p == "commit" else 0 for p in phases]
        packed_q = torch.randn(12, H, D).to(BF16)
        assert torch.equal(attention.attend(packed_q, cache=cache, metadata=graph),
                           attention.attend(packed_q, cache=cache, metadata=replay))
    # a graph of denoising rows keeps its causality
    plain = FlashInferCudaGraphRunner._make_gemma_graph_metadata(
        _metadata(cache, ("denoise", "denoise", "denoise"), (4, 4, 4), (16, 24, 30)), cache)
    assert not plain._extras["fa4"].mixed
    with pytest.raises(RuntimeError, match="no longer fits"):
        FlashInferCudaGraphRunner._copy_gemma_metadata(plain, _mixed(cache, ("denoise", "commit", "denoise"),
                                                                     (16, 24, 30)))


def test_the_mixed_graph_guard(sm100, monkeypatch):
    cache = _cache()
    mixed = _mixed(cache, ("denoise", "commit"), (16, 24))
    monkeypatch.setitem(dg._KFROMV, "on", True)
    monkeypatch.setitem(dg._FULL, "mla", False)
    assert dg.gemma_mixed_graph_ok(mixed)                       # sliding FA4, full layers on attn512 (K from V)
    monkeypatch.setitem(dg._KFROMV, "on", False)
    assert not dg.gemma_mixed_graph_ok(mixed)                   # full layers on FlashInfer's graph attention
    monkeypatch.setitem(dg._KFROMV, "on", True)
    monkeypatch.setitem(dg._SLIDING, "backend", "flashinfer")
    assert not dg.gemma_mixed_graph_ok(mixed)
    monkeypatch.setitem(dg._SLIDING, "backend", "fa4")
    late = cache.build_metadata(phase="mixed", phases=("denoise", "commit"), seq_ids=(0, 1), q_offsets=(8, 20),
                                q_lens=(4, 4), kv_lens=(16, 24), max_q_len=4)
    assert not dg.gemma_mixed_graph_ok(late)                    # queries that do not end at their keys
