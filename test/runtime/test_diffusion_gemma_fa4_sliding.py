"""--gemma-sliding-attention fa4: Diffusion-Gemma's sliding-window layers on our SM120 FA4 with
the E4M3 cache, and auto: per forward FA4 (with its KV splits) or FlashInfer by a measured table. FA4 is a
fake here that computes its paged varlen contract in fp32 (page table, seqused_q / seqused_k, queries aligned to the end
of their keys, causal, a (left, right) window; the splits only recorded); FlashInfer's append is a fake that writes the
pages. Checked: a forward's FA4 view (page table, lengths, causality) and the windows give the custom mask |q - k| < W on
denoising, committing, prefill and mixed rows over permuted pages; forwards FA4 cannot express and the full-attention
layers stay on FlashInfer; a decode graph's static view is refreshed at replay; the LLaDA / Nemotron calls of
fa4_mixed_causal are unchanged. The E4M3 kernel itself is checked on the GPU."""

import math
from types import SimpleNamespace

import pytest
import torch

from fluxserve.backend.layers.attention import diffusion_gemma_flashinfer as dg
from fluxserve.backend.layers.attention import fa4
from fluxserve.backend.layers.attention.fa4 import fa4_mixed_causal, fa4_window, to_e4m3

FP8 = torch.float8_e4m3fn
H, HKV, D, PAGE, WINDOW = 4, 2, 16, 4, 6


def reference_fa4(calls):
    """FA4's paged varlen call (flash_attn.cute.flash_attn_varlen_func) in fp32: row b's queries are the last
    seqused_q[b] of its key positions; causal keeps keys up to a query's position; window (left, right) keeps keys in
    [position - left, position + right], an unbounded side None."""

    def kernel(q, k_cache, v_cache, *, cu_seqlens_q, cu_seqlens_k=None, seqused_q=None, seqused_k, max_seqlen_q,
               max_seqlen_k, page_table, softmax_scale, causal=False, window_size=(None, None), return_lse=False,
               num_splits=1):
        assert cu_seqlens_k is None and not return_lse and q.dtype == k_cache.dtype == v_cache.dtype == FP8
        calls.append(dict(causal=causal, window_size=window_size, seqused_q=None if seqused_q is None
                          else seqused_q.tolist(), seqused_k=seqused_k.tolist(), page_table=page_table.tolist(),
                          max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k, num_splits=num_splits))
        tokens, heads, dim = q.shape
        kv_heads, page = k_cache.shape[2], k_cache.shape[1]
        flat_k = k_cache.view(torch.uint8).reshape(-1, kv_heads, dim).view(FP8)
        flat_v = v_cache.view(torch.uint8).reshape(-1, kv_heads, dim).view(FP8)
        out = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16)
        left, right = window_size
        for b in range(len(cu_seqlens_q) - 1):
            q0 = int(cu_seqlens_q[b])
            q_len = int(seqused_q[b]) if seqused_q is not None else int(cu_seqlens_q[b + 1]) - q0
            kv_len = int(seqused_k[b])
            if q_len == 0 or kv_len == 0:
                continue
            assert kv_len <= max_seqlen_k and q_len <= max_seqlen_q
            slots = torch.tensor([int(page_table[b, j // page]) * page + j % page for j in range(kv_len)])
            k = flat_k.view(torch.uint8)[slots].view(FP8).float()
            v = flat_v.view(torch.uint8)[slots].view(FP8).float()
            q_pos = torch.arange(q_len) + (kv_len - q_len)
            k_pos = torch.arange(kv_len)
            mask = torch.ones(q_len, kv_len, dtype=torch.bool)
            if causal:
                mask &= k_pos[None] <= q_pos[:, None]
            if left is not None:
                mask &= k_pos[None] >= q_pos[:, None] - left
            if right is not None:
                mask &= k_pos[None] <= q_pos[:, None] + right
            qq = q[q0:q0 + q_len].float()
            for h in range(heads):
                g = h // (heads // kv_heads)
                s = (qq[:, h] @ k[:, g].T) * softmax_scale
                p = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
                out[q0:q0 + q_len, h] = (p @ v[:, g]).to(torch.bfloat16)
        return out

    return kernel


def fake_append(k, v, batch_indices, positions, caches, kv_indices, kv_indptr, last_page_len, kv_layout):
    k_cache, v_cache = caches
    page = k_cache.shape[1]
    for t in range(k.shape[0]):
        b, pos = int(batch_indices[t]), int(positions[t])
        slot = int(kv_indices[int(kv_indptr[b]) + pos // page])
        k_cache.view(torch.uint8)[slot, pos % page] = k[t].view(torch.uint8)
        v_cache.view(torch.uint8)[slot, pos % page] = v[t].view(torch.uint8)


@pytest.fixture
def fa4_on(monkeypatch):
    calls = []
    monkeypatch.setitem(dg._SLIDING, "backend", "fa4")
    monkeypatch.setitem(dg._SLIDING, "window", WINDOW)
    monkeypatch.setattr(fa4, "load_fa4_varlen_func", lambda: reference_fa4(calls))
    monkeypatch.setattr(dg, "require_diffusion_gemma_flashinfer", lambda: (None, None, None, fake_append))
    flashinfer_runs = []

    class FakeWrapper:
        def plan(self, *args, **kwargs):
            pass

        def run(self, q, caches, out=None):
            flashinfer_runs.append(q.shape[0])
            result = torch.zeros(q.shape, dtype=torch.bfloat16)
            if out is not None:
                out.copy_(result)
            return result

    monkeypatch.setattr(dg.DiffusionGemmaPagedAttention, "_state",
                        lambda self, device, kind="custom": SimpleNamespace(wrapper=FakeWrapper(), plan_key=None))
    return SimpleNamespace(calls=calls, flashinfer_runs=flashinfer_runs)


def _cache(seed=0):
    """A pool of 12 pages for 3 rows, filled with E4M3 noise (the rows' earlier keys and values), each row on pages
    out of order."""
    cache = dg.DiffusionGemmaPagedKVCache(
        layer_geometries=[dg.DiffusionGemmaLayerGeometry(HKV, D)], max_length=16, page_size=PAGE, dtype=FP8,
        device="cpu", batch_size=3, num_pages=12)
    gen = torch.Generator().manual_seed(seed)
    for t in cache.layer_paged_kv(0):
        t.view(torch.uint8).copy_(to_e4m3(torch.randn(t.shape, generator=gen)).view(torch.uint8))
    cache.set_page_tables((0, 1, 2), ([7, 2, 9, 4], [0, 11, 5, 3], [10, 1, 8, 6]))
    return cache


def _metadata(cache, phases, q_lens, kv_lens):
    n = len(phases)
    return cache.build_metadata(phase=phases[0] if n == 1 else "mixed", phases=None if n == 1 else tuple(phases),
                                seq_ids=tuple(range(n)), q_offsets=tuple(kv - q for q, kv in zip(q_lens, kv_lens)),
                                q_lens=tuple(q_lens), kv_lens=tuple(kv_lens), max_q_len=max(q_lens))


def _dense(packed_q8, cache, metadata, scale):
    """The custom mask's attention (``DiffusionGemmaAttentionMetadata.mask``, FlashInfer's eager path) in fp32."""
    k_cache, v_cache = cache.layer_paged_kv(0)
    flat_k = k_cache.view(torch.uint8).reshape(-1, HKV, D)
    flat_v = v_cache.view(torch.uint8).reshape(-1, HKV, D)
    mask = metadata.mask(WINDOW)
    pages = metadata.kv_indices_signature
    out, at_q, at_m, at_p = [], 0, 0, 0
    for q_len, kv_len in zip(metadata.q_lens, metadata.kv_lens):
        count = math.ceil(kv_len / PAGE)
        row_pages = pages[at_p:at_p + count]
        at_p += count
        slots = torch.tensor([row_pages[j // PAGE] * PAGE + j % PAGE for j in range(kv_len)])
        k, v = flat_k[slots].view(FP8).float(), flat_v[slots].view(FP8).float()
        m = mask[at_m:at_m + q_len * kv_len].view(q_len, kv_len)
        at_m += q_len * kv_len
        qq = packed_q8[at_q:at_q + q_len].float()
        at_q += q_len
        row = torch.zeros(q_len, H, D)
        for h in range(H):
            s = (qq[:, h] @ k[:, h // (H // HKV)].T) * scale
            row[:, h] = torch.softmax(s.masked_fill(~m, float("-inf")), dim=-1) @ v[:, h // (H // HKV)]
        out.append(row.to(torch.bfloat16))
    return torch.cat(out)


def _forward(attention, cache, metadata, seed=1):
    gen = torch.Generator().manual_seed(seed)
    n, q_len = metadata.batch_size, metadata.max_q_len
    q = torch.randn(n, H, q_len, D, generator=gen).to(torch.bfloat16)
    k = torch.randn(n, HKV, q_len, D, generator=gen).to(torch.bfloat16)
    v = torch.randn(n, HKV, q_len, D, generator=gen).to(torch.bfloat16)
    out = attention.forward(q, k, v, cache=cache, metadata=metadata)
    gather = metadata.gather_indices
    packed_q8 = to_e4m3(q.transpose(1, 2).reshape(n * q_len, H, D).index_select(0, gather))
    packed_out = out.transpose(1, 2).reshape(n * q_len, H, D).index_select(0, gather)
    return packed_q8, packed_out


def _sliding():
    return dg.DiffusionGemmaPagedAttention(layer_id=0, num_heads=H, num_kv_heads=HKV, head_dim=D, scale=0.25,
                                           sliding_window=WINDOW)


@pytest.mark.parametrize("phases,q_lens,kv_lens", [
    (("denoise",), (4,), (14,)),                                     # the window binds: keys 0..3 drop out
    (("commit", "commit"), (4, 4), (14, 9)),
    (("prefill",), (11,), (13,)),                                    # a causal chunk longer than the window
    (("denoise", "commit", "denoise"), (4, 3, 2), (14, 11, 7)),      # mixed: two calls
    (("commit", "denoise", "prefill"), (4, 4, 5), (16, 12, 5)),
])
def test_fa4_gives_the_custom_mask(fa4_on, phases, q_lens, kv_lens):
    cache = _cache()
    attention = _sliding()
    metadata = _metadata(cache, phases, q_lens, kv_lens)
    packed_q8, packed_out = _forward(attention, cache, metadata)
    expected = _dense(packed_q8, cache, metadata, attention.scale)
    assert torch.allclose(packed_out.float(), expected.float(), atol=2e-2, rtol=0)
    assert fa4_on.flashinfer_runs == []
    mixed = len(set(p == "denoise" for p in phases)) > 1
    assert len(fa4_on.calls) == (2 if mixed else 1)
    for call in fa4_on.calls:
        assert call["window_size"] == ((WINDOW - 1, None) if call["causal"] else (WINDOW - 1, WINDOW - 1))
        assert call["max_seqlen_k"] == max(kv_lens) and call["max_seqlen_q"] == max(q_lens)
    # the page table: each row's pages in position order, padded with page 0
    rows = [list(r) for r in ([7, 2, 9, 4], [0, 11, 5, 3], [10, 1, 8, 6])]
    width = max(math.ceil(kv / PAGE) for kv in kv_lens)
    table = [r[:math.ceil(kv / PAGE)] + [0] * (width - math.ceil(kv / PAGE)) for r, kv in zip(rows, kv_lens)]
    assert fa4_on.calls[0]["page_table"] == table


def test_the_view_is_built_once_a_forward(fa4_on):
    cache = _cache()
    metadata = _metadata(cache, ("denoise", "denoise"), (4, 4), (14, 10))
    view = dg.gemma_fa4_view(metadata)
    assert dg.gemma_fa4_view(metadata) is view and view.row_causal is None and not view.causal
    assert view.kv_lens.tolist() == [14, 10] and view.max_kv_len == 14


@pytest.mark.parametrize("q_offsets,q_lens,kv_lens,phases", [
    ((8,), (4,), (14,), ("denoise",)),                               # queries that do not end at their keys
    ((4,), (8,), (12,), ("denoise",)),                               # a non-causal row longer than the window
])
def test_forwards_fa4_cannot_express_stay_on_flashinfer(fa4_on, q_offsets, q_lens, kv_lens, phases, monkeypatch, caplog):
    cache = _cache()
    metadata = cache.build_metadata(phase=phases[0], seq_ids=(0,), q_offsets=q_offsets, q_lens=q_lens,
                                    kv_lens=kv_lens, max_q_len=max(q_lens))
    assert dg.gemma_fa4_view(metadata) is None
    monkeypatch.setattr(dg, "_WARNED", set())
    with caplog.at_level("WARNING", logger=dg.__name__):
        _forward(_sliding(), cache, metadata)
        _forward(_sliding(), cache, metadata)
    assert fa4_on.calls == [] and fa4_on.flashinfer_runs
    # the switch to a bf16 query is said once
    assert sum("bf16 query" in record.getMessage() for record in caplog.records) == 1


def test_full_layers_and_flashinfer_mode_never_take_fa4(fa4_on, monkeypatch):
    cache = _cache()
    metadata = _metadata(cache, ("denoise",), (4,), (14,))
    full = dg.DiffusionGemmaPagedAttention(layer_id=0, num_heads=H, num_kv_heads=HKV, head_dim=D, scale=0.25,
                                           sliding_window=None)
    _forward(full, cache, metadata)
    assert fa4_on.calls == []
    monkeypatch.setitem(dg._SLIDING, "backend", "flashinfer")
    _forward(_sliding(), cache, _metadata(cache, ("denoise",), (4,), (14,)))
    assert fa4_on.calls == []


def test_a_decode_graphs_view_is_static_and_refreshed_at_replay(fa4_on):
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import FlashInferCudaGraphRunner

    cache = _cache()
    captured = _metadata(cache, ("denoise", "denoise"), (4, 4), (8, 12))
    graph = FlashInferCudaGraphRunner._make_gemma_graph_metadata(captured, cache)
    view = graph._extras["fa4"]
    assert view.page_table.shape == (2, cache.pages_per_sequence) and view.max_kv_len == 16
    assert graph._extras is not captured._extras
    cache.set_page_tables((0, 1), ([3, 8, 1, 6], [9, 2, 11, 0]))
    replay = _metadata(cache, ("denoise", "denoise"), (4, 4), (16, 7))
    FlashInferCudaGraphRunner._copy_gemma_metadata(graph, replay)
    assert view.page_table.tolist() == [[3, 8, 1, 6], [9, 2, 0, 0]] and view.kv_lens.tolist() == [16, 7]
    attention = _sliding()
    packed_q = torch.randn(8, H, D).to(torch.bfloat16)
    assert torch.equal(attention.attend(packed_q, cache=cache, metadata=graph),
                       attention.attend(packed_q, cache=cache, metadata=replay))
    # a forward whose rows differ in causality gets no static view: its graph runs FlashInfer's path
    mixed = _metadata(cache, ("denoise", "commit"), (4, 4), (8, 12))
    assert dg.gemma_fa4_static_view(mixed, cache) is False
    with pytest.raises(RuntimeError, match="no longer fits"):
        FlashInferCudaGraphRunner._copy_gemma_metadata(graph, _metadata(cache, ("commit", "commit"), (4, 4), (8, 12)))


def test_the_window_arguments():
    assert fa4_window(None, False) == {} and fa4_window(None, True) == {}
    assert fa4_window(1023, False) == {"window_size": (1023, 1023)}
    assert fa4_window(1023, True) == {"window_size": (1023, None)}


def test_mixed_causal_without_a_window_is_the_call_it_was():
    """LLaDA's and Nemotron's mixed forwards (FA4PagedAttention._mixed_causal) pass exactly the arguments they did."""
    seen = []

    def kernel(q, k, v, **kwargs):
        seen.append(sorted(kwargs))
        return torch.zeros(q.shape, dtype=torch.bfloat16)

    q = torch.zeros(6, 2, 8)
    fa4_mixed_causal(kernel, q, None, None, qo_indptr=torch.tensor([0, 2, 6], dtype=torch.int32),
                     kv_lens=torch.tensor([4, 9], dtype=torch.int32), row_causal=torch.tensor([False, True]),
                     max_q_len=4, max_kv_len=9, page_table=None, softmax_scale=1.0)
    base = sorted(["cu_seqlens_q", "cu_seqlens_k", "seqused_q", "seqused_k", "max_seqlen_q", "max_seqlen_k",
                   "page_table", "softmax_scale", "causal", "return_lse"])
    assert seen == [base, base]
    seen.clear()
    fa4_mixed_causal(kernel, q, None, None, qo_indptr=torch.tensor([0, 2, 6], dtype=torch.int32),
                     kv_lens=torch.tensor([4, 9], dtype=torch.int32), row_causal=torch.tensor([False, True]),
                     max_q_len=4, max_kv_len=9, page_table=None, softmax_scale=1.0, extra={"num_splits": 3})
    assert seen == [sorted(base + ["num_splits"])] * 2


def test_configure_rejects_fa4_without_a_window(monkeypatch):
    monkeypatch.setitem(dg._SLIDING, "backend", "flashinfer")
    with pytest.raises(ValueError, match="sliding window"):
        dg.configure_gemma_sliding_attention("fa4")
    with pytest.raises(ValueError, match="unknown"):
        dg.configure_gemma_sliding_attention("sdpa")


TABLE = {"canvas": 4, "geometry": [H, HKV, D, WINDOW],
         "decode": [[1, "flashinfer", 1], [2, "fa4", 2], [3, "fa4", 1]],
         "prefill": [[1, "fa4", 1], [4, "flashinfer", 1]]}


def test_the_table_is_read_and_looked_up(monkeypatch):
    table = dg.load_gemma_sliding_table(TABLE)
    assert table["decode"] == [(1, "flashinfer", 1), (2, "fa4", 2), (3, "fa4", 1)] and table["canvas"] == 4
    monkeypatch.setitem(dg._SLIDING, "force", None)
    monkeypatch.setitem(dg._SLIDING, "table", table)
    monkeypatch.setitem(dg._SLIDING, "backend", "auto")
    # units = query tokens over the canvas, rounded up; the last entry at or below them, the first below the first
    assert [dg.gemma_sliding_choice(t, False) for t in (1, 4, 5, 8, 9, 400)] == [
        ("flashinfer", 1), ("flashinfer", 1), ("fa4", 2), ("fa4", 2), ("fa4", 1), ("fa4", 1)]
    assert [dg.gemma_sliding_choice(t, True) for t in (4, 12, 13, 16, 900)] == [
        ("fa4", 1), ("fa4", 1), ("flashinfer", 1), ("flashinfer", 1), ("flashinfer", 1)]
    monkeypatch.setitem(dg._SLIDING, "backend", "fa4")      # fa4: always FA4, the table's splits where it has FA4
    assert [dg.gemma_sliding_choice(t, False) for t in (4, 8, 12)] == [("fa4", 1), ("fa4", 2), ("fa4", 1)]
    monkeypatch.setitem(dg._SLIDING, "table", None)
    assert dg.gemma_sliding_choice(8, False) == ("fa4", 1)
    monkeypatch.setitem(dg._SLIDING, "backend", "flashinfer")
    assert dg.gemma_sliding_choice(8, False) == ("flashinfer", 1)
    for bad, match in (({**TABLE, "canvas": 0}, "canvas"), ({**TABLE, "decode": []}, "decode"),
                       ({**TABLE, "decode": [[1, "sdpa", 1]]}, "fa4 | flashinfer"),
                       ({**TABLE, "decode": [[2, "fa4", 1], [1, "fa4", 1]]}, "ascending")):
        with pytest.raises(ValueError, match=match):
            dg.load_gemma_sliding_table(bad)


def test_configure_auto_needs_a_table_and_a_window(monkeypatch):
    monkeypatch.setitem(dg._SLIDING, "backend", "flashinfer")
    with pytest.raises(ValueError, match="kernel table"):
        dg.configure_gemma_sliding_attention("auto", window=WINDOW)
    with pytest.raises(ValueError, match="sliding window"):
        dg.configure_gemma_sliding_attention("auto", table=TABLE)
    dg.configure_gemma_sliding_attention("auto", window=WINDOW, table=TABLE)
    assert dg.gemma_sliding_attention() == "auto" and dg._SLIDING["table"]["canvas"] == 4
    dg.configure_gemma_sliding_attention("flashinfer")
    assert dg._SLIDING["table"] is None


def test_auto_takes_the_tables_kernel_per_forward(fa4_on, monkeypatch):
    monkeypatch.setitem(dg._SLIDING, "backend", "auto")
    monkeypatch.setitem(dg._SLIDING, "table", dg.load_gemma_sliding_table(TABLE))
    monkeypatch.setitem(dg._SLIDING, "force", None)
    cache = _cache()
    one = _metadata(cache, ("denoise",), (4,), (14,))               # 1 unit: FlashInfer
    assert dg.gemma_fa4_view(one) is None
    _forward(_sliding(), cache, one)
    assert fa4_on.calls == [] and fa4_on.flashinfer_runs
    two = _metadata(cache, ("denoise", "denoise"), (4, 4), (14, 10))  # 2 units: FA4 with 2 splits
    packed_q8, packed_out = _forward(_sliding(), cache, two)
    assert [c["num_splits"] for c in fa4_on.calls] == [2]
    assert torch.allclose(packed_out.float(), _dense(packed_q8, cache, two, 0.25).float(), atol=2e-2, rtol=0)
    fa4_on.calls.clear()
    three = _metadata(cache, ("denoise", "commit", "denoise"), (4, 3, 2), (14, 11, 7))  # 3 units, mixed: FA4, 1 split
    packed_q8, packed_out = _forward(_sliding(), cache, three)
    assert [c["num_splits"] for c in fa4_on.calls] == [1, 1]
    assert torch.allclose(packed_out.float(), _dense(packed_q8, cache, three, 0.25).float(), atol=2e-2, rtol=0)
    prefill = _metadata(cache, ("prefill",), (11,), (13,))           # prefill, 3 units: the prefill entries' FA4
    assert dg.gemma_fa4_view(prefill).num_splits == 1


def test_auto_fixes_each_decode_graphs_kernel_at_capture(fa4_on, monkeypatch):
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import FlashInferCudaGraphRunner

    monkeypatch.setitem(dg._SLIDING, "backend", "auto")
    monkeypatch.setitem(dg._SLIDING, "table", dg.load_gemma_sliding_table(TABLE))
    monkeypatch.setitem(dg._SLIDING, "force", None)
    cache = _cache()
    one = FlashInferCudaGraphRunner._make_gemma_graph_metadata(_metadata(cache, ("denoise",), (4,), (8,)), cache)
    assert one._extras["fa4"] is False                              # the 1-row bucket runs FlashInfer's graph path
    two = FlashInferCudaGraphRunner._make_gemma_graph_metadata(
        _metadata(cache, ("denoise", "denoise"), (4, 4), (8, 12)), cache)
    assert two._extras["fa4"].num_splits == 2
    cache.set_page_tables((0, 1), ([3, 8, 1, 6], [9, 2, 11, 0]))
    replay = _metadata(cache, ("denoise", "denoise"), (4, 4), (16, 7))
    FlashInferCudaGraphRunner._copy_gemma_metadata(two, replay)
    assert two._extras["fa4"].num_splits == 2 and two._extras["fa4"].kv_lens.tolist() == [16, 7]


def test_the_probe_compiles_every_split_the_table_uses(fa4_on, monkeypatch):
    monkeypatch.setitem(dg._SLIDING, "backend", "auto")
    monkeypatch.setitem(dg._SLIDING, "table", dg.load_gemma_sliding_table(
        {**TABLE, "decode": [[1, "flashinfer", 1], [2, "fa4", 3], [5, "fa4", 2]]}))
    dg.probe_diffusion_gemma_fa4(H, HKV, D, page_size=PAGE, device="cpu")
    splits = [c["num_splits"] for c in fa4_on.calls]
    # without splits, 2 and 3; per split count a non-causal, a causal and a mixed forward (two calls)
    assert splits == [1] * 4 + [2] * 4 + [3] * 4 and dg._SLIDING["force"] is None
    assert {c["causal"] for c in fa4_on.calls} == {False, True}
    assert all(c["max_seqlen_k"] == 4 * PAGE for c in fa4_on.calls)


def test_the_fused_cast_falls_back_off_the_gpu():
    x = (torch.randn(6, 4, 8) * 300).to(torch.bfloat16)
    x[0, 0, :3] = torch.tensor([1e4, -1e4, 447.5])
    assert torch.equal(fa4.to_e4m3_fused(x).view(torch.uint8), to_e4m3(x).view(torch.uint8))
    strided = x.transpose(0, 1)
    assert torch.equal(fa4.to_e4m3_fused(strided).view(torch.uint8), to_e4m3(strided).view(torch.uint8))


def test_the_fp8_paged_check_reads_the_fp8_trees_flags(monkeypatch):
    """Servers once did not start: the check looked for PR #2348's paged_load_K, which PR #2980's FP8 tree (whose
    pages load through paged_load_KV) does not have. The FP8 tree's own flags decide now."""
    import sys
    from types import ModuleType

    monkeypatch.setattr(fa4, "load_fa4_varlen_func", lambda: None)
    for fp8, paged, expected in ((True, True, True), (True, False, False), (False, True, False)):
        module = ModuleType("flash_attn.cute.flash_fwd_sm120")
        module.FlashAttentionForwardSm120 = type("FlashAttentionForwardSm120", (), {
            "supports_fp8": fp8, "supports_paged_kv": paged})
        monkeypatch.setitem(sys.modules, "flash_attn.cute.flash_fwd_sm120", module)
        assert fa4.fa4_supports_fp8_paged_kv() is expected
