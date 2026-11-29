"""--kv-cache-dtype fp8_e4m3: E4M3 with scale 1 saturated at 448, the dtype's
names, the page accounting, the cache allocated through bytes, and the FA4 adapter writing E4M3 bytes at the slots and
handing FA4 an E4M3 query (the kernel is a fake: the E4M3 kernel itself is checked on the GPU).
Since 2026-10-25: the KV host tier keeps E4M3 pages and moves them as bytes (agents), and Diffusion-Gemma's
FlashInfer cache is E4M3 too: allocated and reset as bytes, K and V appended as E4M3, the plans told the cache's dtype, the
page pool's unit halved (FlashInfer's kernels are fakes here; they are checked on the GPU)."""

from types import SimpleNamespace

import pytest
import torch

from fluxserve.backend.execution.forward_batch_info import ForwardBatch
from fluxserve.backend.layers.attention.base import AttentionForwardConfig
from fluxserve.backend.layers.attention.fa4 import FA4PagedAttention, to_e4m3
from fluxserve.backend.layers.attention.metadata import build_block_diffusion_paged_metadata
from fluxserve.backend.managers.kvcache.paged import PagedKVCache, kv_cache_torch_dtype
from fluxserve.backend.utils.runtime_utils import paged_kv_bytes_per_page

FP8 = torch.float8_e4m3fn


def test_e4m3_saturates_and_keeps_small_values():
    x = torch.tensor([0.0, 1.0, -1.5, 300.0, 1000.0, -1e6], dtype=torch.bfloat16)
    y = to_e4m3(x)
    assert y.dtype == FP8
    assert y.float().tolist() == [0.0, 1.0, -1.5, 288.0, 448.0, -448.0]     # 300 rounds to E4M3's 288


def test_dtype_names():
    assert kv_cache_torch_dtype(SimpleNamespace(kv_cache_dtype="auto")) == torch.bfloat16
    assert kv_cache_torch_dtype(SimpleNamespace()) == torch.bfloat16
    assert kv_cache_torch_dtype(SimpleNamespace(kv_cache_dtype="fp8_e4m3")) == FP8
    with pytest.raises(ValueError, match="--kv-cache-dtype"):
        kv_cache_torch_dtype(SimpleNamespace(kv_cache_dtype="int8"))


def test_an_fp8_page_takes_half_the_bytes():
    config = SimpleNamespace(num_hidden_layers=20, num_key_value_heads=4, num_attention_heads=16, hidden_size=2048,
                             head_dim=128)
    bf16 = paged_kv_bytes_per_page(config, 64)
    assert bf16 == 2 * 20 * 4 * 128 * 64 * 2
    assert paged_kv_bytes_per_page(config, 64, dtype=FP8) * 2 == bf16


def test_the_fp8_cache_is_allocated_as_zero_bytes():
    cache = PagedKVCache(num_layers=2, batch_size=2, local_kv_heads=1, max_length=32, head_dim=8, page_size=16,
                         num_pages=4, reserve_dummy_page=2, dtype=FP8, device="cpu")
    assert cache.data.dtype == FP8 and not cache.data.view(torch.uint8).any()
    k, v = cache.layer_paged_kv(1)
    assert k.dtype == v.dtype == FP8 and k.shape == v.shape


def _metadata():
    return build_block_diffusion_paged_metadata(
        phase="prefill", q_offsets=torch.tensor([0, 16]), q_lens=torch.tensor([32, 16]),
        page_table=torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]]), max_input_len=32, block_length=16, page_size=16)


def _adapter(calls):
    def fake_fa4(q, k, v, **kwargs):
        calls.append((q.clone(), k.clone(), v.clone(), kwargs))
        return torch.ones(q.shape, dtype=torch.bfloat16), None       # the E4M3 kernel returns BF16

    config = AttentionForwardConfig(layer_id=0, num_heads=2, num_kv_heads=1, head_dim=8, num_key_value_groups=2,
                                    scale=8 ** -0.5)
    return FA4PagedAttention(config, kernel=fake_fa4)


def test_the_adapter_writes_e4m3_bytes_and_passes_an_e4m3_query():
    calls = []
    adapter = _adapter(calls)
    adapter.sm120_page_table = True
    metadata = _metadata()
    q = (torch.randn(2, 2, 32, 8) * 3).to(torch.bfloat16)
    k = (torch.randn(2, 1, 32, 8) * 3).to(torch.bfloat16)
    v = (k * 2 + 500).to(torch.bfloat16)                               # beyond 448: saturated
    k_cache = torch.zeros(8, 16, 1, 8, dtype=torch.uint8).view(FP8)
    v_cache = torch.zeros(8, 16, 1, 8, dtype=torch.uint8).view(FP8)
    assert adapter.can_run(q, k, v, (k_cache, v_cache), None, ForwardBatch(paged_attention_metadata=metadata))
    out = adapter.forward(q, k, v, (k_cache, v_cache), metadata)
    packed_q, written_k, written_v, kwargs = calls[0]
    expected_q = q.transpose(1, 2).reshape(64, 2, 8).index_select(0, metadata.q_token_indices)
    assert packed_q.dtype == FP8 and torch.equal(packed_q.view(torch.uint8), to_e4m3(expected_q).view(torch.uint8))
    flat_k = k.transpose(1, 2).reshape(64, 1, 8).index_select(0, metadata.q_token_indices)
    flat_v = v.transpose(1, 2).reshape(64, 1, 8).index_select(0, metadata.q_token_indices)
    slots = metadata.slot_mapping
    assert written_k.dtype == FP8
    k_bytes, v_bytes = written_k.view(torch.uint8), written_v.view(torch.uint8)     # float8 has no CPU indexing
    assert torch.equal(k_bytes[slots // 16, slots % 16], to_e4m3(flat_k).view(torch.uint8))
    assert torch.equal(v_bytes[slots // 16, slots % 16], to_e4m3(flat_v).view(torch.uint8))
    assert written_v.float().max() == 448.0
    assert kwargs["page_table"] is not None                             # FA4 reads the FP8 pages itself
    assert out.dtype == torch.bfloat16 and out.shape == q.shape


def test_an_fp8_cache_refuses_the_dense_gather(monkeypatch):
    from fluxserve.backend.layers.attention import fa4

    monkeypatch.setattr(fa4, "_is_sm120", lambda device: True)
    calls = []
    adapter = _adapter(calls)                                           # sm120_page_table stays False
    metadata = _metadata()
    q = torch.zeros(2, 2, 32, 8, dtype=torch.bfloat16)
    k = torch.zeros(2, 1, 32, 8, dtype=torch.bfloat16)
    cache = torch.zeros(8, 16, 1, 8, dtype=torch.uint8).view(FP8)
    with pytest.raises(RuntimeError, match="FP8 KV cache needs FA4 to read the pages"):
        adapter.forward(q, k, k, (cache, cache.clone()), metadata)


def test_the_flag_reaches_the_server_args():
    import fluxserve.cli.launch as launch
    from fluxserve.backend.utils.server_args import ServerArgs

    assert ServerArgs.__dataclass_fields__["kv_cache_dtype"].default == "auto"
    src = open(launch.__file__).read()
    assert '"--kv-cache-dtype"' in src and "kv_cache_dtype=args.kv_cache_dtype" in src


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the staged copies on their own stream need a GPU"))])
def test_the_host_tier_moves_e4m3_pages_as_bytes(device):
    """Agents: the KV host tier with an E4M3 cache. Host pages are E4M3 (half a BF16 host page) and every byte comes
    back, NaN encodings included (0x7F, 0xFF), through runs and chunks."""
    torch.manual_seed(0)
    cache = PagedKVCache(num_layers=3, batch_size=4, local_kv_heads=2, max_length=128, head_dim=8, page_size=16,
                         num_pages=40, dtype=FP8, device=device)
    raw = cache.data.view(torch.uint8)
    raw.copy_(torch.randint(0, 256, raw.shape, dtype=torch.uint8, device=device))
    original = raw.clone()
    cache.ensure_host_pages(64, staging_pages=5)
    assert cache.host_data.dtype == FP8 and cache.host_data.element_size() == 1
    device_pages = [3, 17, 4, 5, 39, 0, 21, 22, 23, 8, 9, 30]
    host_pages = [10, 11, 12, 40, 41, 2, 63, 1, 20, 21, 22, 23]
    cache.copy_pages_to_host(device_pages, host_pages)
    raw.zero_()
    back = [12, 13, 14, 15, 1, 2, 33, 34, 35, 36, 37, 38]
    cache.copy_pages_to_device(host_pages, back, chunk=4)
    assert torch.equal(raw[:, :, back], original[:, :, device_pages])
    if device == "cuda":
        torch.cuda.synchronize()
    host = torch.stack([cache.host_page(i).view(torch.uint8) for i in host_pages], dim=2)
    assert torch.equal(host.to(device), original[:, :, device_pages])


def _gemma_cache(dtype, num_pages=None):
    from fluxserve.backend.layers.attention.diffusion_gemma_flashinfer import (
        DiffusionGemmaLayerGeometry,
        DiffusionGemmaPagedKVCache,
    )

    return DiffusionGemmaPagedKVCache(layer_geometries=[DiffusionGemmaLayerGeometry(2, 8), DiffusionGemmaLayerGeometry(1, 16)],
                                      max_length=16, page_size=4, dtype=dtype, device="cpu", batch_size=2,
                                      num_pages=num_pages)


def test_a_gemma_cache_in_e4m3_is_allocated_and_reset_as_bytes():
    cache = _gemma_cache(FP8, num_pages=6)
    for k, v in cache.layers:
        assert k.dtype == v.dtype == FP8 and not k.view(torch.uint8).any() and not v.view(torch.uint8).any()
    assert cache.layer_paged_kv(1)[0].shape == (7, 4, 1, 16)              # the pool and its dummy page
    cache.layer_paged_kv(0)[0].view(torch.uint8).fill_(0x38)               # 1.0 in E4M3
    cache.reset()
    assert not any(t.view(torch.uint8).any() for kv in cache.layers for t in kv)
    assert _gemma_cache(torch.bfloat16).layer_paged_kv(0)[0].dtype == torch.bfloat16


def test_gemma_attention_appends_e4m3_and_plans_the_cache_dtype(monkeypatch):
    """FlashInfer's append reads its inputs in the cache's dtype, so K and V must reach it as E4M3 (saturated); the
    query stays BF16 and the plan is told the cache's E4M3 dtype."""
    from fluxserve.backend.layers.attention import diffusion_gemma_flashinfer as dg

    seen = {}

    def fake_append(k, v, batch_indices, positions, caches, kv_indices, kv_indptr, last_page_len, kv_layout):
        seen["append"] = (k.clone(), v.clone(), caches[0].dtype)

    class FakeWrapper:
        def plan(self, *args, **kwargs):
            seen["plan"] = kwargs

        def run(self, q, caches):
            seen["run"] = (q.dtype, caches[0].dtype)
            return torch.zeros(q.shape, dtype=torch.bfloat16)

    monkeypatch.setattr(dg, "require_diffusion_gemma_flashinfer", lambda: (None, None, None, fake_append))
    monkeypatch.setattr(dg.DiffusionGemmaPagedAttention, "_state",
                        lambda self, device: SimpleNamespace(wrapper=FakeWrapper(), plan_key=None))
    cache = _gemma_cache(FP8)
    attention = dg.DiffusionGemmaPagedAttention(layer_id=0, num_heads=4, num_kv_heads=2, head_dim=8, scale=0.125,
                                                sliding_window=None)
    metadata = cache.build_metadata(phase="prefill", seq_ids=(0,), q_offsets=(0,), q_lens=(3,), kv_lens=(3,),
                                    max_q_len=3)
    q = torch.randn(1, 4, 3, 8, dtype=torch.bfloat16)
    k = torch.full((1, 2, 3, 8), 1000.0, dtype=torch.bfloat16)               # beyond E4M3's range: saturates
    v = torch.full((1, 2, 3, 8), -0.5, dtype=torch.bfloat16)
    out = attention.forward(q, k, v, cache=cache, metadata=metadata)
    k_in, v_in, cache_dtype = seen["append"]
    assert k_in.dtype == v_in.dtype == cache_dtype == FP8
    assert k_in.float().unique().tolist() == [448.0] and v_in.float().unique().tolist() == [-0.5]
    assert seen["plan"]["q_data_type"] == torch.bfloat16 and seen["plan"]["kv_data_type"] == FP8
    assert seen["run"] == (torch.bfloat16, FP8) and out.shape == q.shape and out.dtype == torch.bfloat16


def test_the_gemma_page_pool_unit_halves_with_e4m3():
    from fluxserve.backend.execution.runners.diffusion_gemma.serving import DiffusionGemmaServingMixin

    layers = [SimpleNamespace(self_attn=SimpleNamespace(num_kv_heads=8, head_dim=256)) for _ in range(25)]
    layers += [SimpleNamespace(self_attn=SimpleNamespace(num_kv_heads=2, head_dim=512)) for _ in range(5)]
    runner = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=layers)))
    bf16 = DiffusionGemmaServingMixin.kv_bytes_per_page(runner, 256)
    assert bf16 == (25 * 2 * 8 * 256 + 5 * 2 * 2 * 512) * 256 * 2          # 26B-A4B's geometry, BF16
    runner.kv_cache_dtype = FP8
    assert DiffusionGemmaServingMixin.kv_bytes_per_page(runner, 256) * 2 == bf16
