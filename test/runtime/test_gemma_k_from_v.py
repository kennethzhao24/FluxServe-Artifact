"""--gemma-full-k-from-v under Triton's interpreter on the CPU: Diffusion-Gemma's full layers keep
K = c·RoPE(v̂) as RoPE(v̂) on the rotated pairs (128 wide) and attend with attn512. Checked: the fused Q/K/V kernel writes
RoPE of the very V it stores; a layer's attention from that cache equals the full-K attention of the same projection on a
mixed forward over several pages; a decode graph's static attn512 plan is refreshed at replay; the runner takes only the
layers whose k_norm weight is one scalar and whose RoPE turns the first 64 pairs; the page pool's unit counts the narrow K."""

import os

os.environ["TRITON_INTERPRET"] = "1"                    # before Triton is imported: the kernels run on the CPU

from types import SimpleNamespace

import pytest
import torch

from flux_kernel.ops.fused_layer import qkv_norm_rope_append
from fluxserve.backend.layers import fused_ops
from fluxserve.backend.layers.attention import diffusion_gemma_flashinfer as dg

HQ, HKV, D, PAGE, C = 4, 2, 512, 32, 0.0625
HALF = D // 2


def _cos_sin(max_pos):
    """[positions, D]: cos then sin of 256 frequencies, only the first 64 turning (a quarter of the head)."""
    inv = torch.zeros(HALF)
    inv[:64] = 10000.0 ** (-torch.arange(64) / 64.0)
    ang = torch.arange(max_pos)[:, None].float() * inv[None, :]
    return torch.cat([torch.cos(ang), torch.sin(ang)], dim=1).float()


def _cache(k_from_v, pages=12, rows=3):
    geometry = dg.DiffusionGemmaLayerGeometry(HKV, D, 128 if k_from_v else None)
    cache = dg.DiffusionGemmaPagedKVCache(layer_geometries=[geometry], max_length=4 * PAGE, page_size=PAGE,
                                          dtype=torch.bfloat16, device="cpu", batch_size=rows, num_pages=pages)
    cache.set_page_tables((0, 1, 2), ([7, 2, 9, 4], [0, 11, 5, 3], [10, 1, 8, 6]))
    return cache


def _write(cache, metadata, qkv, positions, k_from_v):
    k_cache, v_cache = cache.layer_paged_kv(0)
    return qkv_norm_rope_append(
        qkv, q_col=0, k_col=HQ * D, v_col=HQ * D, num_q_heads=HQ, num_kv_heads=HKV, head_dim=D,
        q_weight=torch.ones(D, dtype=torch.bfloat16), k_weight=torch.full((D,), C, dtype=torch.bfloat16), eps=1e-6,
        positions=positions, cos_sin_cache=_cos_sin(64), gather=None, append_batch=metadata.append_batch_indices,
        append_positions=metadata.append_positions, kv_indptr=metadata.kv_indptr, kv_indices=metadata.kv_indices,
        page_size=PAGE, k_cache=k_cache, v_cache=v_cache, k_from_v=k_from_v)


def _fill(cache, kv_lens, k_from_v, seed=0):
    """Every row's keys and values through the fused kernel, as prefills of their whole lengths would write them."""
    gen = torch.Generator().manual_seed(seed)
    for r, n in enumerate(kv_lens):
        meta = cache.build_metadata(phase="prefill", seq_ids=(r,), q_offsets=(0,), q_lens=(n,), kv_lens=(n,), max_q_len=n)
        qkv = torch.randn(n, (HQ + HKV) * D, generator=gen).to(torch.bfloat16)
        _write(cache, meta, qkv, torch.arange(n), k_from_v)


def test_the_fused_write_keeps_rope_of_the_stored_v():
    cache = _cache(True)
    _fill(cache, [37, 20, 50], True)
    k_cache, v_cache = cache.layer_paged_kv(0)
    table = ([7, 2, 9, 4], [0, 11, 5, 3], [10, 1, 8, 6])
    cs = _cos_sin(64)
    for r, n in enumerate([37, 20, 50]):
        for p in range(n):
            page, slot = table[r][p // PAGE], p % PAGE
            v = v_cache[page, slot].float()
            lo, hi = v[:, :HALF], v[:, HALF:]
            cos, sin = cs[p, :HALF], cs[p, HALF:]
            want = torch.cat([(lo * cos - hi * sin)[:, :64], (lo * sin + hi * cos)[:, :64]], dim=-1)
            got = k_cache[page, slot].float()
            assert torch.allclose(got, want, rtol=1e-2, atol=1e-2), (r, p)


def _attention(k_from_v):
    attention = dg.DiffusionGemmaPagedAttention(layer_id=0, num_heads=HQ, num_kv_heads=HKV, head_dim=D, scale=D ** -0.5,
                                                sliding_window=None)
    attention.k_from_v = C if k_from_v else None
    return attention


def _mixed(cache):
    return cache.build_metadata(phase="mixed", phases=("denoise", "commit", "denoise"), seq_ids=(0, 1, 2),
                                q_offsets=(29, 12, 34), q_lens=(8, 8, 16), kv_lens=(37, 20, 50), max_q_len=16)


def test_k_from_v_attends_as_the_full_key():
    full_cache, kv_cache = _cache(False), _cache(True)
    _fill(full_cache, [37, 20, 50], False)
    _fill(kv_cache, [37, 20, 50], True)
    q = torch.randn(32, HQ, D).to(torch.bfloat16)
    try:
        fused_ops.set_fused_ops("attn512")
        full = _attention(False).attend(q, cache=full_cache, metadata=_mixed(full_cache)).float()
    finally:
        fused_ops.set_fused_ops(None)
    got = _attention(True).attend(q, cache=kv_cache, metadata=_mixed(kv_cache)).float()   # attn512 without the flag
    assert torch.isfinite(got).all() and (got - full).abs().max() < 3e-2


def test_a_k_from_v_layer_refuses_what_attn512_cannot_take():
    cache = _cache(True)
    bad = cache.build_metadata(phase="commit", seq_ids=(0,), q_offsets=(10,), q_lens=(8,), kv_lens=(37,), max_q_len=8)
    with pytest.raises(RuntimeError, match="needs attn512"):
        _attention(True).attend(torch.zeros(8, HQ, D, dtype=torch.bfloat16), cache=cache, metadata=bad)


def test_a_decode_graphs_attn512_plan_is_static_and_refreshed(monkeypatch):
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import FlashInferCudaGraphRunner

    monkeypatch.setitem(dg._KFROMV, "on", True)
    monkeypatch.setitem(dg._KFROMV, "num_heads", HQ)
    monkeypatch.setitem(dg._KFROMV, "num_kv_heads", HKV)
    cache = _cache(True)
    _fill(cache, [37, 20, 50], True)
    denoise = lambda lens: cache.build_metadata(phase="denoise", seq_ids=(0, 1, 2), q_offsets=[n - 8 for n in lens],
                                                q_lens=(8, 8, 8), kv_lens=tuple(lens), max_q_len=8)
    graph = FlashInferCudaGraphRunner._make_gemma_graph_metadata(denoise([20, 20, 20]), cache)
    key = next(k for k in graph._extras if isinstance(k, tuple) and k[:1] == ("attn512",))
    plan = graph._extras[key]
    assert plan["kv_lens"].tolist() == [20, 20, 20] and plan["splits"] == 1
    replay = denoise([37, 20, 50])
    FlashInferCudaGraphRunner._copy_gemma_metadata(graph, replay)
    assert plan["kv_lens"].tolist() == [37, 20, 50]
    q = torch.randn(24, HQ, D).to(torch.bfloat16)
    attention = _attention(True)
    assert torch.equal(attention.attend(q, cache=cache, metadata=graph), attention.attend(q, cache=cache, metadata=replay))


def test_the_runner_takes_full_layers_with_a_scalar_k_norm(monkeypatch):
    from fluxserve.backend.execution.runners.diffusion_gemma.flashinfer import DiffusionGemmaFlashInferRunner

    def layer(kind, weight, turning=64):
        inv = torch.zeros(HALF)
        inv[:turning] = 1.0
        ang = torch.arange(8)[:, None].float() * inv[None, :]
        attn = SimpleNamespace(layer_type=kind, head_dim=D if kind == "full_attention" else 256, layer_id=len(layers),
                               num_heads=HQ, num_kv_heads=HKV, k_norm=SimpleNamespace(weight=weight),
                               rotary_emb=SimpleNamespace(cos_sin_cache=torch.cat([torch.cos(ang), torch.sin(ang)], 1)),
                               paged_attention=SimpleNamespace(k_from_v=None))
        layers.append(SimpleNamespace(self_attn=attn))

    layers = []
    layer("sliding_attention", torch.full((256,), 0.12))
    layer("full_attention", torch.full((D,), 0.0625))
    layer("full_attention", torch.linspace(0.05, 0.07, D))          # not one scalar: full K kept
    layer("full_attention", torch.full((D,), 0.06), turning=128)     # RoPE on 128 pairs: full K kept
    runner = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=layers)), kv_cache_dtype=torch.bfloat16)
    monkeypatch.setitem(dg._KFROMV, "on", False)
    DiffusionGemmaFlashInferRunner._configure_full_k_from_v(runner, SimpleNamespace(gemma_full_k_from_v=True))
    assert [lay.self_attn.paged_attention.k_from_v for lay in layers] == [None, 0.0625, None, None]
    assert dg._KFROMV["on"] and dg._KFROMV["num_kv_heads"] == HKV
    with pytest.raises(ValueError, match="no full-attention layer"):
        DiffusionGemmaFlashInferRunner._configure_full_k_from_v(
            SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=layers[2:])), kv_cache_dtype=torch.bfloat16),
            SimpleNamespace(gemma_full_k_from_v=True))


def test_the_page_unit_counts_the_narrow_key():
    from fluxserve.backend.execution.runners.diffusion_gemma.serving import DiffusionGemmaServingMixin

    def attn(heads, dim, c=None):
        return SimpleNamespace(num_kv_heads=heads, head_dim=dim, paged_attention=SimpleNamespace(k_from_v=c))

    layers = [SimpleNamespace(self_attn=attn(8, 256)) for _ in range(25)]
    layers += [SimpleNamespace(self_attn=attn(2, 512, 0.06)) for _ in range(5)]
    runner = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=layers)),
                             kv_cache_dtype=torch.float8_e4m3fn)
    per_token = 25 * 8 * 512 + 5 * 2 * (512 + 128)
    assert DiffusionGemmaServingMixin.kv_bytes_per_page(runner, 256) == per_token * 256
