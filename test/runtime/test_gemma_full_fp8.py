"""--gemma-full-attention-fp8 on the CPU: Diffusion-Gemma's full layers attend with attn512's
E4M3 products in every forward. Checked: a flagged full layer on an E4M3 cache takes attn512 with fp8 and the E4M3-product
tiles, without --fused-ops attn512, and an unflagged one does not; a decode graph's static attn512 plan carries fp8, is
refreshed at replay and is the one the layer takes; the runner marks the full layers only and refuses a BF16 cache or K
from V; attn512 refuses E4M3 products without an E4M3 cache or with K from V. attn512 itself is replaced by a recorder:
Triton's interpreter has no E4M3 product (the kernel is checked on the GPU)."""

import os

os.environ["TRITON_INTERPRET"] = "1"                    # before Triton is imported (attn512's checks run on the CPU)

from types import SimpleNamespace

import pytest
import torch

from flux_kernel.ops import attn512 as a512
from fluxserve.backend.layers import fused_ops
from fluxserve.backend.layers.attention import diffusion_gemma_flashinfer as dg

HQ, HKV, D, PAGE = 4, 2, 512, 64                        # pages of whole E4M3-product key tiles
FP8 = torch.float8_e4m3fn


def _cache(dtype=FP8, pages=12, rows=3):
    geometry = dg.DiffusionGemmaLayerGeometry(HKV, D)
    cache = dg.DiffusionGemmaPagedKVCache(layer_geometries=[geometry], max_length=4 * PAGE, page_size=PAGE,
                                          dtype=dtype, device="cpu", batch_size=rows, num_pages=pages)
    cache.set_page_tables((0, 1, 2), ([7, 2, 9, 4], [0, 11, 5, 3], [10, 1, 8, 6]))
    return cache


def _attention(full_fp8):
    attention = dg.DiffusionGemmaPagedAttention(layer_id=0, num_heads=HQ, num_kv_heads=HKV, head_dim=D, scale=D ** -0.5,
                                                sliding_window=None)
    attention.full_fp8 = full_fp8
    return attention


def _mixed(cache):
    return cache.build_metadata(phase="mixed", phases=("denoise", "commit", "denoise"), seq_ids=(0, 1, 2),
                                q_offsets=(29, 12, 34), q_lens=(8, 8, 16), kv_lens=(37, 20, 50), max_q_len=16)


@pytest.fixture
def calls(monkeypatch):
    """attn512 replaced by a recorder of its arguments (the layer imports it at each call)."""
    seen = []

    def record(q, k_cache, v_cache, **kw):
        seen.append(dict(kw, k_dtype=k_cache.dtype))
        return torch.zeros_like(q)

    monkeypatch.setattr(a512, "attn512", record)
    return seen


def test_a_flagged_full_layer_takes_the_e4m3_products_in_every_forward(calls):
    cache = _cache()
    fused_ops.set_fused_ops(None)                       # no --fused-ops attn512: the flag alone routes the layer
    out = _attention(True).attend(torch.zeros(32, HQ, D, dtype=torch.bfloat16), cache=cache, metadata=_mixed(cache))
    assert out.shape == (32, HQ, D) and len(calls) == 1
    call = calls[0]
    assert call["fp8"] is True and call["k_dtype"] == FP8 and not call["k_from_v"]
    assert (call["block_q"], call["block_n"]) == (a512.CONFIG_FP8_PRODUCTS["BLOCK_Q"], a512.CONFIG_FP8_PRODUCTS["BLOCK_N"])
    assert call["causal"].tolist() == [0, 1, 0] and call["kv_lens"].tolist() == [37, 20, 50]


def test_the_plan_is_the_products_only_for_a_flagged_layer_on_an_e4m3_cache():
    cache, bf16 = _cache(), _cache(torch.bfloat16)
    fused_ops.set_fused_ops(None)
    assert _attention(False)._attn512_plan(_mixed(cache), FP8) is None          # FlashInfer's path, as before
    assert _attention(True)._attn512_plan(_mixed(bf16), torch.bfloat16) is None
    try:
        fused_ops.set_fused_ops("attn512")              # --fused-ops attn512 without the flag: BF16 products
        plain = _attention(False)._attn512_plan(_mixed(cache), FP8)
        flagged = _attention(True)._attn512_plan(_mixed(cache), FP8)
    finally:
        fused_ops.set_fused_ops(None)
    assert plain["fp8"] is False and flagged["fp8"] is True


def test_a_flagged_layer_refuses_what_attn512_cannot_take():
    cache = _cache()
    bad = cache.build_metadata(phase="commit", seq_ids=(0,), q_offsets=(10,), q_lens=(8,), kv_lens=(37,), max_q_len=8)
    with pytest.raises(RuntimeError, match="E4M3 products need attn512"):
        _attention(True).attend(torch.zeros(8, HQ, D, dtype=torch.bfloat16), cache=cache, metadata=bad)


def test_a_decode_graphs_plan_carries_the_products_and_is_refreshed(monkeypatch, calls):
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import FlashInferCudaGraphRunner

    monkeypatch.setitem(dg._KFROMV, "on", False)
    monkeypatch.setitem(dg._FULLFP8, "on", True)
    monkeypatch.setitem(dg._FULLFP8, "num_heads", HQ)
    monkeypatch.setitem(dg._FULLFP8, "num_kv_heads", HKV)
    cache = _cache()
    denoise = lambda lens: cache.build_metadata(phase="denoise", seq_ids=(0, 1, 2), q_offsets=[n - 8 for n in lens],
                                                q_lens=(8, 8, 8), kv_lens=tuple(lens), max_q_len=8)
    graph = FlashInferCudaGraphRunner._make_gemma_graph_metadata(denoise([20, 20, 20]), cache)
    key = next(k for k in graph._extras if isinstance(k, tuple) and k[:1] == ("attn512",))
    plan = graph._extras[key]
    assert plan["fp8"] is True and key == dg._attn512_key(a512.CONFIG_FP8_PRODUCTS, False, True)
    assert plan["kv_lens"].tolist() == [20, 20, 20] and plan["splits"] == 1
    FlashInferCudaGraphRunner._copy_gemma_metadata(graph, denoise([37, 20, 50]))
    assert plan["kv_lens"].tolist() == [37, 20, 50]
    _attention(True).attend(torch.zeros(24, HQ, D, dtype=torch.bfloat16), cache=cache, metadata=graph)
    assert calls[-1]["kv_lens"] is plan["kv_lens"] and calls[-1]["fp8"] is True
    monkeypatch.setitem(dg._FULLFP8, "on", False)       # off: no static plan, FlashInfer's graph path as before
    assert dg.gemma_attn512_static_plan(denoise([20, 20, 20]), cache) is None


def test_the_runner_marks_the_full_layers(monkeypatch):
    from fluxserve.backend.execution.runners.diffusion_gemma.flashinfer import DiffusionGemmaFlashInferRunner

    def layer(kind):
        attn = SimpleNamespace(layer_type=kind, head_dim=D if kind == "full_attention" else 256, layer_id=len(layers),
                               num_heads=HQ, num_kv_heads=HKV, paged_attention=SimpleNamespace(full_fp8=False))
        layers.append(SimpleNamespace(self_attn=attn))

    layers = []
    for kind in ("sliding_attention", "full_attention", "sliding_attention", "full_attention"):
        layer(kind)
    runner = lambda dtype, found=layers: SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=found)),
                                                         kv_cache_dtype=dtype)
    for name in ("on", "num_heads", "num_kv_heads"):
        monkeypatch.setitem(dg._FULLFP8, name, dg._FULLFP8[name])
    configure = DiffusionGemmaFlashInferRunner._configure_full_fp8
    configure(runner(FP8), SimpleNamespace(gemma_full_attention_fp8=True))
    assert [lay.self_attn.paged_attention.full_fp8 for lay in layers] == [False, True, False, True]
    assert dg._FULLFP8 == {"on": True, "num_heads": HQ, "num_kv_heads": HKV}
    with pytest.raises(ValueError, match="fp8_e4m3"):
        configure(runner(torch.bfloat16), SimpleNamespace(gemma_full_attention_fp8=True))
    with pytest.raises(ValueError, match="does not combine"):
        configure(runner(FP8), SimpleNamespace(gemma_full_attention_fp8=True, gemma_full_k_from_v=True))
    with pytest.raises(ValueError, match="no full-attention layer"):
        configure(runner(FP8, [layers[0]]), SimpleNamespace(gemma_full_attention_fp8=True))
    configure(runner(FP8), SimpleNamespace(gemma_full_attention_fp8=False))
    assert dg._FULLFP8["on"] is False


def test_attn512_refuses_e4m3_products_without_an_e4m3_cache_or_with_k_from_v():
    q = torch.zeros(8, HQ, D, dtype=torch.bfloat16)
    i32 = lambda *v: torch.tensor(v, dtype=torch.int32)
    args = dict(qo_indptr=i32(0, 8), kv_indptr=i32(0, 1), kv_indices=i32(0), kv_lens=i32(8), causal=i32(0),
                tile_rows=i32(0), tile_q0=i32(0), sm_scale=1.0)
    bf16 = torch.zeros(1, PAGE, HKV, D, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="E4M3 cache and full K"):
        a512.attn512(q, bf16, bf16, fp8=True, **args)
    k_r = torch.zeros(1, PAGE, HKV, 128, dtype=torch.bfloat16).to(FP8)
    with pytest.raises(ValueError, match="E4M3 cache and full K"):
        a512.attn512(q, k_r, bf16.to(FP8), k_from_v=True, fp8=True, **args)
