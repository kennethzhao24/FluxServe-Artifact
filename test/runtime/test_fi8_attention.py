"""--fp8-attention-kernel fi8 on the CPU: the adapted SM120 FP8 FMHA (flux-kernel's
flux_kernel.attention.sm120_fp8) is a fake here that computes its paged contract in fp32 (NHD pages by a page table, each row's queries at the
end of its keys, causal by call or by row, a left window, chunks of key tiles writing rows p * n + c with log2 LSEs, and
the merge). Checked: fi8_attend's calls (mixed rows in one launch; a split's device ranges and merge give the unsplit
result; no split with a window); LLaDA's / Nemotron's FA4 adapter takes the kernel when it is configured and the cache is
E4M3, with the metadata's page table, lengths, causality and splits; Diffusion-Gemma's sliding layers on fi8 give the
custom mask |q - k| < W on denoising, committing, prefill and mixed rows (one launch), and a decode graph's static view
carries the kernel; the runners' configuration. The kernel itself is checked on the GPU."""

import dataclasses
import math
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from fluxserve.backend.layers.attention import diffusion_gemma_flashinfer as dg
from fluxserve.backend.layers.attention import fi8
from fluxserve.backend.layers.attention.base import AttentionForwardConfig
from fluxserve.backend.layers.attention.fa4 import FA4PagedAttention, to_e4m3
from fluxserve.backend.layers.attention.metadata import build_block_diffusion_paged_metadata

FP8 = torch.float8_e4m3fn
TILE = 4                                # the fake's key tile (the kernel's is 128)


def _fake_module(calls):
    mod = types.ModuleType("flux_kernel.attention.sm120_fp8")

    def paged_prefill(q, k_pool, v_pool, o, block_tables, seqlens_kv, cu_seqlens_q, *, is_causal=False, sm_scale=None,
                      max_seqlen_q=None, kv_tile=128, q_tile=128, lse=None, gqa=None, kv_tile_ranges=None,
                      enable_pdl=False, kv_layout="HND", window_left=None, row_causal=None):
        assert kv_layout == "NHD" and q.dtype == k_pool.dtype == v_pool.dtype == FP8 and o.dtype == torch.bfloat16
        calls.append(dict(is_causal=is_causal, window_left=window_left, max_seqlen_q=max_seqlen_q,
                          row_causal=None if row_causal is None else [bool(x) for x in row_causal.tolist()],
                          ranges=None if kv_tile_ranges is None else kv_tile_ranges.tolist(), lse=lse is not None,
                          page_table=block_tables.tolist(), kv_lens=seqlens_kv.tolist()))
        page, hkv, dim = k_pool.shape[1], k_pool.shape[2], k_pool.shape[3]
        heads = q.shape[1]
        rows = block_tables.shape[0]
        chunks = 1 if kv_tile_ranges is None else kv_tile_ranges.shape[0] // rows
        flat_k = k_pool.view(torch.uint8).reshape(-1, hkv, dim)
        flat_v = v_pool.view(torch.uint8).reshape(-1, hkv, dim)
        for b in range(rows):
            q0, q1, kv = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1]), int(seqlens_kv[b])
            q_len = q1 - q0
            if q_len == 0:
                continue
            causal = bool(row_causal[b]) if row_causal is not None else bool(is_causal)
            slots = torch.tensor([int(block_tables[b, j // page]) * page + j % page for j in range(kv)], dtype=torch.long)
            k, v = flat_k[slots].view(FP8).float(), flat_v[slots].view(FP8).float()
            q_pos = torch.arange(q_len) + kv - q_len
            k_pos = torch.arange(kv)
            mask = torch.ones(q_len, kv, dtype=torch.bool)
            if causal:
                mask &= k_pos[None] <= q_pos[:, None]
            if window_left is not None:
                mask &= k_pos[None] >= q_pos[:, None] - window_left
            for c in range(chunks):
                m = mask.clone()
                work = True
                if kv_tile_ranges is not None:
                    t0, t1 = (int(x) for x in kv_tile_ranges[c * rows + b])
                    m &= (k_pos[None] >= t0 * TILE) & (k_pos[None] < t1 * TILE)
                    work = t1 > t0
                # as the kernel: a chunk without tiles writes O = 0 (and LSE -inf); in a chunk with tiles, a query that
                # sees none of their keys gets row_sum 0 and O = 0 * (1 / 0) = NaN
                blank = float("nan") if work else 0.0
                for h in range(heads):
                    g = h // (heads // hkv)
                    s = (q[q0:q1, h].float() @ k[:, g].T) * sm_scale
                    s = s.masked_fill(~m, float("-inf"))
                    top = s.max(-1).values
                    safe = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
                    p = torch.exp(s - safe[:, None])
                    total = p.sum(-1)
                    rows_out = torch.where(total[:, None] > 0, (p @ v[:, g]) / total.clamp_min(1e-30)[:, None], blank)
                    if kv_tile_ranges is None:
                        o[q0:q1, h] = rows_out.to(o.dtype)
                    else:
                        at = (torch.arange(q0, q1) * chunks + c)
                        o[at, h] = rows_out.to(o.dtype)
                        lse[at, h] = torch.where(total > 0, (safe + torch.log(total.clamp_min(1e-30))) / math.log(2),
                                                 float("-inf"))
        return o

    def device_tile_ranges(kv_lens, num_chunks, kv_tile=TILE, *, qo_indptr=None, causal=False, row_causal=None):
        # the real rule (test_fi8_split_ranges.py checks the Triton kernel): an even split, a causal row's inner bounds
        # capped at the tile of its first query
        kv = kv_lens.to(torch.int32)
        t = (kv + (kv_tile - 1)) // kv_tile
        c = torch.arange(num_chunks + 1, dtype=torch.int32)[:, None]
        edges = (c * t[None, :]) // num_chunks
        flags = (torch.full_like(kv, bool(causal), dtype=torch.bool) if row_causal is None
                 else row_causal.to(torch.bool))
        if bool(flags.any()):
            first = (kv - (qo_indptr[1:] - qo_indptr[:-1]).to(torch.int32)).clamp_min(0) // kv_tile
            inner = (c > 0) & (c < num_chunks) & flags[None, :]
            edges = torch.where(inner, torch.minimum(edges, first[None, :]), edges)
        return torch.stack((edges[:-1], edges[1:]), dim=-1).reshape(num_chunks * t.numel(), 2)

    def merge_chunks(o_part, lse_part, out, num_chunks):
        # as the Triton merge: a chunk without keys weighs 0 and adds nothing, also when its O is NaN
        tokens = out.shape[0]
        o = o_part.view(tokens, num_chunks, *out.shape[1:]).float()
        lse = lse_part.view(tokens, num_chunks, out.shape[1])
        top = lse.max(1, keepdim=True).values
        w = torch.exp2(lse - top)
        w = torch.where(w > 0, w, 0.0)
        total = w.sum(1)
        total = torch.where(total > 0, total, 1.0)
        out.copy_((torch.where(w[..., None] > 0, o * w[..., None], 0.0).sum(1) / total[..., None]).to(out.dtype))
        return out

    def precompile(**kw):
        calls.append(dict(precompile=kw))
        return 3

    mod.paged_prefill, mod.device_tile_ranges, mod.merge_chunks, mod.precompile = (
        paged_prefill, device_tile_ranges, merge_chunks, precompile)
    mod.__file__ = "fake/flux_kernel/attention/sm120_fp8/__init__.py"
    return mod


@pytest.fixture
def fake(monkeypatch):
    calls = []
    import flux_kernel.attention

    fake_module = _fake_module(calls)            # flux_kernel.attention.sm120_fp8 (the vendored kernel) replaced
    monkeypatch.setitem(sys.modules, "flux_kernel.attention.sm120_fp8", fake_module)
    monkeypatch.setattr(flux_kernel.attention, "sm120_fp8", fake_module, raising=False)
    fi8.load_fi8.cache_clear()
    monkeypatch.setitem(fi8._FI8, "on", False)
    monkeypatch.setitem(fi8._FI8, "mode", "fa4")
    monkeypatch.setitem(fi8._FI8, "table", None)
    monkeypatch.setitem(fi8._FI8, "split_min", 0)
    yield calls
    fi8.load_fi8.cache_clear()


def _pool(pages, page, hkv, dim, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return tuple(to_e4m3(torch.randn(pages, page, hkv, dim, generator=gen)) for _ in range(2))


def test_the_fake_is_what_the_engine_checks_for(fake):
    assert fi8.fi8_supported()


def test_mixed_rows_take_one_launch_and_a_split_merges_to_the_unsplit_result(fake):
    k, v = _pool(10, 4, 2, 8)
    q = to_e4m3(torch.randn(12, 4, 8))
    args = dict(qo_indptr=torch.tensor([0, 4, 8, 12], dtype=torch.int32), kv_lens=torch.tensor([13, 9, 16], dtype=torch.int32),
                page_table=torch.tensor([[7, 2, 9, 4], [0, 1, 5, 0], [3, 8, 6, 1]], dtype=torch.int32), max_q_len=4,
                scale=8 ** -0.5, row_causal=torch.tensor([False, True, False]))
    one = fi8.fi8_attend(q, k, v, **args)
    split = fi8.fi8_attend(q, k, v, num_splits=3, **args)
    assert len(fake) == 2 and fake[0]["row_causal"] == [False, True, False] and fake[0]["ranges"] is None
    assert fake[1]["lse"] and fake[1]["ranges"][:3] == [[0, 1], [0, 1], [0, 1]]      # chunk 0 of each row first
    assert one.dtype == torch.bfloat16 and torch.allclose(split.float(), one.float(), atol=2e-2, rtol=0)
    fi8.fi8_attend(q, k, v, num_splits=3, window_left=5, **args)                      # a window: never split
    assert fake[2]["ranges"] is None and fake[2]["window_left"] == 5


@pytest.mark.parametrize("launch", ["per_row", "causal", "non_causal"])
@pytest.mark.parametrize("splits", [2, 3, 4])
def test_a_split_causal_row_starts_every_chunk_at_or_below_its_first_query(fake, launch, splits):
    # rows of 4 queries (the fake's tile is 4 keys): row 0 straddles key 8 (queries at 5..8), row 1 a long row, row 2
    # straddles key 4, row 3 starts on a tile; 2026-11-04: without the guard a straddling causal row's last chunk held
    # only keys its first queries do not see, and the kernel's O there is NaN
    kv_lens, q_lens = [9, 37, 6, 16], [4, 4, 4, 4]
    k, v = _pool(16, 4, 2, 8, seed=1)
    q = to_e4m3(torch.randn(16, 4, 8, generator=torch.Generator().manual_seed(2)))
    table = torch.tensor([[1, 2, 3, 0, 0, 0, 0, 0, 0, 0], [4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
                          [14, 15, 0, 0, 0, 0, 0, 0, 0, 0], [0, 3, 6, 9, 0, 0, 0, 0, 0, 0]], dtype=torch.int32)
    flags = {"per_row": dict(row_causal=torch.tensor([True, False, True, True])), "causal": dict(causal=True),
             "non_causal": dict(causal=False)}[launch]
    args = dict(qo_indptr=torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32),
                kv_lens=torch.tensor(kv_lens, dtype=torch.int32), page_table=table, max_q_len=4, scale=8 ** -0.5, **flags)
    one = fi8.fi8_attend(q, k, v, **args)
    out = fi8.fi8_attend(q, k, v, num_splits=splits, **args)
    ranges = fake[1]["ranges"]
    causal_rows = (flags["row_causal"].tolist() if launch == "per_row" else [launch == "causal"] * 4)
    for r, (kv, ql, causal) in enumerate(zip(kv_lens, q_lens, causal_rows)):
        chunks = [ranges[c * 4 + r] for c in range(splits)]
        t = -(-kv // TILE)
        assert chunks[0][0] == 0 and chunks[-1][1] == t and all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))
        if causal:
            assert all(lo * TILE <= kv - ql for lo, hi in chunks if hi > lo)
        else:
            assert chunks == [[c * t // splits, (c + 1) * t // splits] for c in range(splits)]
    assert torch.isfinite(out.float()).all() and torch.allclose(out.float(), one.float(), atol=2e-2, rtol=0)


def _adapter():
    config = AttentionForwardConfig(layer_id=0, num_heads=4, num_kv_heads=2, head_dim=16, num_key_value_groups=2,
                                    scale=16 ** -0.5)
    adapter = FA4PagedAttention(config, kernel=lambda *a, **k: pytest.fail("FA4 called"))
    adapter.sm120_page_table = True
    return adapter


def test_the_fa4_adapter_takes_fi8_when_configured(fake, monkeypatch):
    adapter = _adapter()
    metadata = build_block_diffusion_paged_metadata(
        phase="prefill", q_offsets=torch.tensor([0, 16]), q_lens=torch.tensor([32, 16]),
        page_table=torch.tensor([[3, 1, 2, 0], [4, 7, 6, 5]]), max_input_len=32, block_length=16, page_size=16)
    metadata = dataclasses.replace(metadata, row_causal=torch.tensor([True, False, True]), num_splits=2)
    monkeypatch.setitem(fi8._FI8, "on", True)
    monkeypatch.setitem(fi8._FI8, "mode", "fi8")
    q = torch.randn(2, 4, 32, 16).to(torch.bfloat16)
    k = torch.randn(2, 2, 32, 16).to(torch.bfloat16)
    caches = tuple(torch.zeros(8, 16, 2, 16, dtype=torch.uint8).view(FP8) for _ in range(2))
    out = adapter.forward(q, k, k, caches, metadata)
    call = fake[0]
    assert call["row_causal"] == [True, False, True] and call["max_seqlen_q"] == 16 and call["lse"]
    assert call["kv_lens"] == metadata.kv_lens.tolist() and call["page_table"] == metadata.page_table.tolist()
    assert len(call["ranges"]) == 2 * 3 and out.shape == q.shape and out.dtype == torch.bfloat16
    monkeypatch.setitem(fi8._FI8, "on", False)                                         # off: FA4, as before
    monkeypatch.setitem(fi8._FI8, "mode", "fa4")
    with pytest.raises(pytest.fail.Exception, match="FA4 called"):
        adapter.forward(q, k, k, caches, metadata)


def test_the_runner_configures_and_compiles_before_the_graphs(fake, monkeypatch):
    from fluxserve.backend.execution.runners.llada.fa4 import FA4DiffusionRunner

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    runner = SimpleNamespace(gpu_id=0, device="cpu")
    config = SimpleNamespace(num_heads=16, num_kv_heads=4, head_dim=128)
    configure = FA4DiffusionRunner._configure_fp8_attention_kernel
    configure(runner, SimpleNamespace(fp8_attention_kernel="fi8"), config, 64)
    assert fi8.fi8_enabled() and fake[-1]["precompile"] == dict(num_qo_heads=16, num_kv_heads=4, head_dim=128,
                                                                page_size=64, device="cpu", window_left=None)
    configure(runner, SimpleNamespace(fp8_attention_kernel="fa4"), config, 64)
    assert not fi8.fi8_enabled()
    with pytest.raises(ValueError, match="fp8_e4m3"):
        configure(runner, SimpleNamespace(fp8_attention_kernel="fi8"), None, 64)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    with pytest.raises(RuntimeError, match="SM120"):
        configure(runner, SimpleNamespace(fp8_attention_kernel="fi8"), config, 64)


# --- Diffusion-Gemma's sliding layers (the FA4 tests' cache, metadata and dense reference) ------------------------------
from test_diffusion_gemma_fa4_sliding import WINDOW, _cache, _dense, _forward, _metadata, _sliding, fake_append  # noqa: E402


@pytest.fixture
def gemma_fi8(fake, monkeypatch):
    monkeypatch.setitem(dg._SLIDING, "backend", "fi8")
    monkeypatch.setitem(dg._SLIDING, "window", WINDOW)
    monkeypatch.setitem(dg._SLIDING, "table", None)
    monkeypatch.setitem(dg._SLIDING, "force", None)
    monkeypatch.setattr(dg, "require_diffusion_gemma_flashinfer", lambda: (None, None, None, fake_append))
    monkeypatch.setattr(dg.DiffusionGemmaPagedAttention, "_state",
                        lambda self, device, kind="custom": pytest.fail("FlashInfer's path taken"))
    return fake


@pytest.mark.parametrize("phases,q_lens,kv_lens", [
    (("denoise",), (4,), (14,)),                                     # the window binds
    (("commit", "commit"), (4, 4), (14, 9)),
    (("prefill",), (11,), (13,)),                                    # a causal chunk longer than the window
    (("denoise", "commit", "denoise"), (4, 3, 2), (14, 11, 7)),      # mixed: one launch
])
def test_gemma_sliding_layers_on_fi8_give_the_custom_mask(gemma_fi8, phases, q_lens, kv_lens):
    cache = _cache()
    attention = _sliding()
    metadata = _metadata(cache, phases, q_lens, kv_lens)
    packed_q8, packed_out = _forward(attention, cache, metadata)
    expected = _dense(packed_q8, cache, metadata, attention.scale)
    assert torch.allclose(packed_out.float(), expected.float(), atol=2e-2, rtol=0)
    assert len(gemma_fi8) == 1 and gemma_fi8[0]["window_left"] == WINDOW - 1 and gemma_fi8[0]["ranges"] is None
    mixed = len(set(p == "denoise" for p in phases)) > 1
    assert (gemma_fi8[0]["row_causal"] is not None) == mixed


def test_gemma_fi8_takes_no_table_and_a_graphs_view_carries_the_kernel(gemma_fi8):
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import FlashInferCudaGraphRunner

    assert dg.gemma_sliding_choice(4096, False) == ("fi8", 1) and dg.gemma_sliding_choice(4096, True) == ("fi8", 1)
    with pytest.raises(ValueError, match="no kernel table"):
        dg.configure_gemma_sliding_attention("fi8", window=WINDOW, table={"canvas": 4, "decode": [[1, "fa4", 1]],
                                                                          "prefill": [[1, "fa4", 1]]})
    cache = _cache()
    graph = FlashInferCudaGraphRunner._make_gemma_graph_metadata(_metadata(cache, ("denoise", "denoise"), (4, 4), (8, 12)),
                                                                 cache)
    assert graph._extras["fa4"].kernel == "fi8"
    replay = _metadata(cache, ("denoise", "denoise"), (4, 4), (16, 7))
    FlashInferCudaGraphRunner._copy_gemma_metadata(graph, replay)
    packed_q = torch.randn(8, 4, 16).to(torch.bfloat16)
    attention = _sliding()
    assert torch.equal(attention.attend(packed_q, cache=cache, metadata=graph),
                       attention.attend(packed_q, cache=cache, metadata=replay))


def test_split_counts_follow_the_kernel_and_the_family(fake, monkeypatch):
    from fluxserve.backend.execution.fa4_cuda_graph_runner import split_kv_splits

    rows = (1, 2, 3, 4, 8, 16, 32, 64)
    assert [split_kv_splits(r) for r in rows] == [16, 16, 16, 16, 8, 4, 2, 1]                 # FA4's measured counts
    monkeypatch.setitem(fi8._FI8, "on", True)
    monkeypatch.setitem(fi8._FI8, "mode", "fi8")
    assert [split_kv_splits(r) for r in rows] == [16, 8, 16, 16, 8, 4, 2, 1]
    assert [split_kv_splits(r, "nemotron") for r in rows] == [16, 8, 4, 4, 2, 1, 1, 1]


# --- --fp8-attention-kernel auto: the faster kernel per forward by a measured table ------------------------------------
TABLE = {"llada": {"heads": [16, 4, 128], "page": 64, "rows": [1, 8, 64], "kv": [64, 1088, 16448], "us": {
    # fa4 is faster at 1 row over one block only; FA4's split at 1 row over long keys
    "fa4": [[6, 28, 340], [8, 40, 520], [20, 110, 1500]],
    "fi8": [[7, 23, 265], [8.2, 25, 270], [20.5, 70, 900]],
    "fa4_split": [[6, 20, 25], [8, 30, 140], [20, 110, 1500]],
    "fi8_split": [[7, 21, 30], [8.2, 22, 120], [20.5, 70, 900]]}}}


@pytest.fixture
def auto(fake, monkeypatch):
    table = fi8.load_fp8_attention_table(TABLE)["llada"]
    fi8.configure_fi8(True, mode="auto", table=table, split_min=4096)
    yield table
    fi8.configure_fi8(False)


def test_auto_picks_the_faster_kernel_by_rows_and_keys(auto):
    k = fi8.fp8_kernel_for
    # 2 rows take the table's 8-row line; beyond its last row count, the last line
    assert [k(1, 64), k(1, 65), k(1, 1088), k(2, 64), k(64, 64), k(200, 16448)] == ["fa4", "fi8", "fi8", "fa4", "fa4", "fi8"]
    assert k(1, 64, 1088) == "fi8" and k(1, 64, 64) == "fa4"                 # a range: the least summed time
    assert fi8.long_kv_kernel(1) == "fa4" and fi8.long_kv_kernel(8) == "fi8"   # each with its own split count
    g = fi8.fp8_graph_kernel
    assert g(1, block=64, split=False, has_split_graph=True) == "fi8"           # keys 64..4095: 6 + 28 against 7 + 23
    assert g(1, block=64, split=True, has_split_graph=True) == "fa4"
    assert g(64, block=64, split=False, has_split_graph=False, mixed=True) == "fi8"


def test_auto_split_counts_follow_the_long_kernel(auto):
    from fluxserve.backend.execution.fa4_cuda_graph_runner import split_kv_splits

    assert split_kv_splits(1) == 16                     # FA4 at 1 row over long keys: its measured count
    assert split_kv_splits(2) == 8 and split_kv_splits(8) == 8     # fi8 from 2 rows: FI8_SPLITS
    fi8.configure_fi8(True, mode="fi8")
    assert split_kv_splits(1) == 16 and split_kv_splits(2) == 8


def test_the_adapter_follows_the_table_and_a_graphs_kernel(auto):
    calls_fa4 = []
    config = AttentionForwardConfig(layer_id=0, num_heads=4, num_kv_heads=2, head_dim=16, num_key_value_groups=2,
                                    scale=16 ** -0.5)
    adapter = FA4PagedAttention(config, kernel=lambda q, *a, **kw: calls_fa4.append(kw) or torch.zeros(q.shape,
                                                                                                        dtype=torch.bfloat16))
    adapter.sm120_page_table = True
    one = build_block_diffusion_paged_metadata(
        phase="decode", q_offsets=torch.tensor([0]), q_lens=torch.tensor([16]),
        page_table=torch.tensor([[3, 1, 2, 0]]), max_input_len=16, block_length=16, page_size=16)
    assert one.max_kv_len == 16 and one.num_tasks == 1
    q = torch.randn(1, 4, 16, 16).to(torch.bfloat16)
    k = torch.randn(1, 2, 16, 16).to(torch.bfloat16)
    caches = tuple(torch.zeros(8, 16, 2, 16, dtype=torch.uint8).view(FP8) for _ in range(2))
    adapter.forward(q, k, k, caches, one)                                  # 1 row, one block: FA4 by the table
    assert len(calls_fa4) == 1 and auto is not None
    adapter.forward(q, k, k, caches, dataclasses.replace(one, fp8_kernel="fi8"))   # a graph's kernel wins
    assert len(calls_fa4) == 1
    adapter.forward(q, k, k, caches, dataclasses.replace(one, row_causal=torch.tensor([True])))   # mixed: fi8
    assert len(calls_fa4) == 1


def test_the_table_is_checked():
    bad = {"llada": dict(TABLE["llada"], rows=[8, 1, 64])}
    with pytest.raises(ValueError, match="ascending"):
        fi8.load_fp8_attention_table(bad)
    bad = {"llada": dict(TABLE["llada"], us={**TABLE["llada"]["us"], "fi8": [[1, 2]]})}
    with pytest.raises(ValueError, match="us\\['fi8'\\]"):
        fi8.load_fp8_attention_table(bad)
    with pytest.raises(ValueError, match="needs a table"):
        fi8.configure_fi8(True, mode="auto")


def test_the_runner_takes_its_familys_table(fake, monkeypatch, tmp_path):
    from fluxserve.backend.execution.runners.llada.fa4 import FA4DiffusionRunner

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    path = tmp_path / "table.json"
    path.write_text(__import__("json").dumps(TABLE))
    runner = SimpleNamespace(gpu_id=0, device="cpu", fp8_family="llada", block_length=64)
    configure = FA4DiffusionRunner._configure_fp8_attention_kernel
    args = SimpleNamespace(fp8_attention_kernel="auto", fp8_attention_table=str(path), fa4_split_kv_min_len=4096)
    configure(runner, args, SimpleNamespace(num_heads=16, num_kv_heads=4, head_dim=128), 64)
    assert fi8.fp8_kernel_mode() == "auto" and fi8._FI8["split_min"] == 4096 and fi8.fp8_kernel_for(1, 64) == "fa4"
    with pytest.raises(ValueError, match="was measured for"):
        configure(runner, args, SimpleNamespace(num_heads=32, num_kv_heads=8, head_dim=128), 32)
    with pytest.raises(ValueError, match="blocks of 64; this model has .* and blocks of 32"):   # rows of 32 queries
        configure(SimpleNamespace(gpu_id=0, device="cpu", fp8_family="llada", block_length=32), args,
                  SimpleNamespace(num_heads=16, num_kv_heads=4, head_dim=128), 64)
    with pytest.raises(ValueError, match="no 'nemotron' entry"):
        configure(SimpleNamespace(gpu_id=0, device="cpu", fp8_family="nemotron"), args,
                  SimpleNamespace(num_heads=16, num_kv_heads=4, head_dim=128), 64)
    fi8.configure_fi8(False)


@pytest.mark.parametrize("capability,name,kernel", [
    ((12, 0), "NVIDIA RTX PRO 6000 Blackwell Server Edition", "auto"),    # the table shipped for this GPU
    ((12, 0), "NVIDIA GeForce RTX 5090", "fa4"),                          # SM120 without a table: FA4 in every call
    ((10, 0), "NVIDIA B200", "fa4"),                                      # fi8 is SM120's
])
def test_auto_without_a_table_follows_the_gpu(fake, monkeypatch, capability, name, kernel):
    from fluxserve.backend.execution.runners.llada.fa4 import FA4DiffusionRunner

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: name)
    args = SimpleNamespace(fp8_attention_kernel="auto", fp8_attention_table="", fa4_split_kv_min_len=0)
    # LLaDA2.x-mini's heads in pages and blocks of 32: the shipped table's llada@32 entry
    FA4DiffusionRunner._configure_fp8_attention_kernel(
        SimpleNamespace(gpu_id=0, device="cpu", fp8_family="llada", block_length=32), args,
        SimpleNamespace(num_heads=16, num_kv_heads=4, head_dim=128), 32)
    assert fi8.fp8_kernel_mode() == kernel and args.fp8_attention_kernel == kernel
    assert args.fp8_attention_table == (fi8.shipped_fp8_attention_table(name) if kernel == "auto" else "")
    fi8.configure_fi8(False)
