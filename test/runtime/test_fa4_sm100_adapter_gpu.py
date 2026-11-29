"""On an SM100 GPU (B200), with FLX-OSS's flash-attn-dllm fork as flash_attn.cute: FA4PagedAttention on Nemotron's
geometry (32 heads, 8 KV heads, head_dim 128, blocks and pages of 32 tokens, BF16 and E4M3 caches) through the fork's
forward (``fa4_sm100.fa4_sm100_forward``) against the path it replaces on SM100 (``flash_attn_varlen_func``, and for rows of
both causalities ``fa4_mixed_causal``'s two calls and merge) and fp32: a row left out of a call is left as it is, rows of
both causalities go into one output, a forward's later layers replay its first layer's compiled call bit for bit, and a
captured CUDA graph, warmed up on its static metadata as Nemotron's decode graphs are, follows the rows each replay
writes into that metadata. Skipped elsewhere."""

import dataclasses

import pytest
import torch
from fluxserve.backend.layers.attention import fa4_sm100
from fluxserve.backend.layers.attention.base import AttentionForwardConfig
from fluxserve.backend.layers.attention.fa4 import FA4PagedAttention, to_e4m3
from fluxserve.backend.layers.attention.metadata import (
    build_block_diffusion_paged_metadata,
)


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(not _sm100(), reason="needs an SM100 GPU and the flash-attn-dllm fork")

H, HKV, D, PAGE = 32, 8, 128, 32
FP8 = torch.float8_e4m3fn
POOL, WIDTH = 320, 128                                   # pages in the pool; a row's page-table width (4,096 keys)
OFFSETS = [0, 32, 96, 224, 512, 1024, 2016, 4064]       # a row's committed keys before its block of 32
MIXED = [True, False, False, True, False, True, True, False]


def _adapter():
    return FA4PagedAttention(AttentionForwardConfig(layer_id=0, num_heads=H, num_kv_heads=HKV, head_dim=D,
                                                    num_key_value_groups=H // HKV, scale=D ** -0.5))


def _table(offsets, seed=1):
    """Every row its own pages, permuted over the pool; the columns past a row's keys hold page 0."""
    perm = torch.randperm(POOL, generator=torch.Generator().manual_seed(seed)).tolist()
    rows, at = [], 0
    for offset in offsets:
        need = offset // PAGE + 1
        rows.append(perm[at:at + need] + [0] * (WIDTH - need))
        at += need
    return torch.tensor(rows, dtype=torch.int32, device="cuda")


def _metadata(row_causal=None, offsets=OFFSETS, seed=1):
    n = len(offsets)
    meta = build_block_diffusion_paged_metadata(
        phase="decode", q_offsets=torch.tensor(offsets), q_lens=torch.full((n,), PAGE),
        page_table=_table(offsets, seed), max_input_len=PAGE, block_length=PAGE, page_size=PAGE)
    if row_causal is not None:
        meta = dataclasses.replace(meta, row_causal=torch.tensor(row_causal, device="cuda"))
    return meta


def _caches(dtype, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    caches = []
    for _ in range(2):
        t = torch.randn(POOL, PAGE, HKV, D, generator=gen, device="cuda").to(torch.bfloat16)
        caches.append(to_e4m3(t) if dtype == FP8 else t)
    return tuple(caches)


def _q(rows, dtype, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows * PAGE, H, D, generator=gen, device="cuda").to(torch.bfloat16)
    return to_e4m3(q) if dtype == FP8 else q


def _attend(adapter, q, caches, meta, *, sm100: bool):
    """The adapter's attention (after its cache write) on the fork's forward (sm100) or on the path it replaces."""
    saved = fa4_sm100._SM100["force"]
    fa4_sm100._SM100["force"] = None if sm100 else False
    try:
        return adapter.forward_packed(q, caches, meta)
    finally:
        fa4_sm100._SM100["force"] = saved


def _dense(q, caches, meta, row_causal):
    """fp32 over each row's pages: every key up to its block's end, or (causal) up to a query's position."""
    k_cache, v_cache = (c.float() for c in caches)
    rows = len(meta.q_offsets_cpu)
    out = torch.zeros(rows, H, PAGE, D, device="cuda")
    kv_lens, table = meta.kv_lens.tolist(), meta.page_table.long()
    for r in range(rows):
        kv = kv_lens[r]
        pages = table[r, :(kv + PAGE - 1) // PAGE]
        k = k_cache[pages].reshape(-1, HKV, D)[:kv].repeat_interleave(H // HKV, dim=1)
        v = v_cache[pages].reshape(-1, HKV, D)[:kv].repeat_interleave(H // HKV, dim=1)
        s = torch.einsum("qhd,khd->hqk", q[r * PAGE:(r + 1) * PAGE].float(), k) * D ** -0.5
        if row_causal is not None and row_causal[r]:
            q_pos = torch.arange(PAGE, device="cuda") + kv - PAGE
            s = s.masked_fill(torch.arange(kv, device="cuda")[None] > q_pos[:, None], float("-inf"))
        out[r] = torch.einsum("hqk,khd->hqd", torch.softmax(s, dim=-1), v)
    return out


def _close(out, ref, dtype):
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    assert rel < (6e-2 if dtype == FP8 else 1e-2), rel


@pytest.mark.parametrize("dtype", [torch.bfloat16, FP8], ids=["bf16", "e4m3"])
def test_a_row_left_out_of_a_call_is_left_as_it_is(dtype):
    meta = _metadata()
    caches, q = _caches(dtype, 0), _q(len(OFFSETS), dtype, 1)
    take = torch.tensor([r % 2 == 0 for r in range(len(OFFSETS))], device="cuda")
    q_lens = torch.full((len(OFFSETS),), PAGE, dtype=torch.int32, device="cuda")
    zero = torch.zeros_like(q_lens)
    out = torch.full((q.shape[0], H, D), 7.0, dtype=torch.bfloat16, device="cuda")
    fa4_sm100.fa4_sm100_forward(q, *caches, cu_seqlens_q=meta.qo_indptr, seqused_q=torch.where(take, q_lens, zero),
                          seqused_k=torch.where(take, meta.kv_lens, zero), max_seqlen_q=PAGE,
                          max_seqlen_k=meta.max_kv_len, page_table=meta.page_table, softmax_scale=D ** -0.5,
                          causal=False, out=out)
    rows = out.view(len(OFFSETS), PAGE, H, D)
    assert bool((rows[1::2] == 7.0).all())
    assert not bool((rows[0::2] == 7.0).any())
    ref = _dense(q, caches, meta, None)
    _close(rows[0::2].transpose(1, 2), ref[0::2], dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, FP8], ids=["bf16", "e4m3"])
@pytest.mark.parametrize("row_causal", [None, MIXED, [True] * len(OFFSETS)], ids=["denoise", "mixed", "commit"])
def test_the_layers_replay_the_first_call_bit_for_bit(dtype, row_causal):
    meta = _metadata(row_causal)
    adapter = _adapter()
    for layer in range(3):
        caches, q = _caches(dtype, 10 + layer), _q(len(OFFSETS), dtype, 20 + layer)
        new = _attend(adapter, q, caches, meta, sm100=True)
        old = _attend(adapter, q, caches, meta, sm100=False)
        assert torch.equal(new, old), layer
        if layer == 0:
            _close(new, _dense(q, caches, meta, row_causal), dtype)
    calls = meta.__dict__["_fa4_sm100"][False]["calls"]
    assert len(calls) == (1 if row_causal is None else 2) and all(calls.values())   # every call replayable


@pytest.mark.parametrize("dtype", [torch.bfloat16, FP8], ids=["bf16", "e4m3"])
@pytest.mark.parametrize("mixed", [True, False], ids=["mixed", "denoise"])
def test_a_captured_graph_follows_the_rows_of_each_replay(dtype, mixed):
    """As Nemotron's decode graphs: a static metadata over dummy rows (every row a block at key 0, denoising),
    warm-up forwards on a side stream, the capture, then rows written into the metadata in place before each replay."""
    rows, layers = len(OFFSETS), 3
    adapter = _adapter()
    meta = _metadata([False] * rows if mixed else None, offsets=[0] * rows)
    meta = dataclasses.replace(meta, page_table=_table([0] * rows), max_kv_len=WIDTH * PAGE)
    caches = [_caches(dtype, 30 + i) for i in range(layers)]
    qs = [_q(rows, dtype, 40 + i) for i in range(layers)]

    def forward():
        return [_attend(adapter, qs[i], caches[i], meta, sm100=True) for i in range(layers)]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            forward()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outs = forward()
    torch.cuda.synchronize()
    assert set(meta.__dict__["_fa4_sm100"]) == {False, True}      # the warm-up's record and the capture's own

    for step, row_causal in enumerate((MIXED, [not c for c in MIXED])):
        rows_meta = _metadata(row_causal if mixed else None, seed=50 + step)
        meta.kv_lens.copy_(rows_meta.kv_lens)
        meta.page_table.copy_(torch.nn.functional.pad(rows_meta.page_table, (0, WIDTH - rows_meta.page_table.shape[1])))
        if mixed:
            meta.row_causal.copy_(rows_meta.row_causal)
        for i in range(layers):
            qs[i].copy_(_q(rows, dtype, 60 + 10 * step + i))
        graph.replay()
        torch.cuda.synchronize()
        eager = dataclasses.replace(meta)                       # the same rows, without the graph's records
        for i in range(layers):
            ref = _attend(adapter, qs[i], caches[i], eager, sm100=False)
            assert torch.equal(outs[i], ref), (step, i)
            if i == 0:
                _close(outs[i], _dense(qs[i], caches[i], eager, row_causal if mixed else None), dtype)
