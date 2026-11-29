"""FA4PagedAttention (LLaDA's and Nemotron's attention) on SM100: the flash-attn-dllm fork's forward through
``fa4_sm100.fa4_sm100_forward``, the fork a fake here (fa4_sm100_fake: its interface's call convention, the attention in
fp32 over the pages). Checked: rows of both causalities (Nemotron's committing rows next to denoising ones) as two calls
into one output, each over its own rows, with no merge; a forward's later layers replaying its first layer's compiled
call with their own caches; an E4M3 cache (handed to the kernel as bytes, as the interface does); other GPUs keep their
path. The kernel itself is checked on the GPU (test_fa4_sm100_adapter_gpu.py)."""

import dataclasses

import pytest
import torch
from fa4_sm100_fake import FakeFlashAttnFwd
from fluxserve.backend.layers.attention import fa4, fa4_sm100
from fluxserve.backend.layers.attention.base import AttentionForwardConfig
from fluxserve.backend.layers.attention.fa4 import FA4PagedAttention, to_e4m3
from fluxserve.backend.layers.attention.metadata import (
    build_block_diffusion_paged_metadata,
)

H, HKV, D, PAGE, BLOCK = 4, 2, 16, 16, 16
FP8 = torch.float8_e4m3fn


@pytest.fixture
def sm100(monkeypatch):
    fake = FakeFlashAttnFwd(PAGE)
    monkeypatch.setattr(fa4_sm100, "load_fa4_sm100_fwd", lambda: fake)
    monkeypatch.setitem(fa4_sm100._SM100, "force", True)
    return fake


def _adapter(scale=0.25):
    config = AttentionForwardConfig(layer_id=0, num_heads=H, num_kv_heads=HKV, head_dim=D, num_key_value_groups=2,
                                    scale=scale)
    return FA4PagedAttention(config)


def _metadata(offsets, row_causal=None):
    """Rows of one block each at ``offsets``, every row's pages out of order."""
    n = len(offsets)
    pages = torch.tensor([[(3 * r + j) % 13 for j in range(4)] for r in range(n)], dtype=torch.int32)
    meta = build_block_diffusion_paged_metadata(
        phase="decode", q_offsets=torch.tensor(offsets), q_lens=torch.full((n,), BLOCK), page_table=pages,
        max_input_len=BLOCK, block_length=BLOCK, page_size=PAGE)
    if row_causal is not None:
        meta = dataclasses.replace(meta, row_causal=torch.tensor(row_causal))
    return meta


def _caches(dtype=torch.bfloat16, seed=0):
    gen = torch.Generator().manual_seed(seed)
    caches = []
    for _ in range(2):
        t = torch.randn(13, PAGE, HKV, D, generator=gen).to(torch.bfloat16)
        caches.append(to_e4m3(t) if dtype == FP8 else t)
    return tuple(caches)


def _reference(q, caches, meta, row_causal, scale=0.25):
    """Each row's block over its pages: every key up to its block's end, or the keys up to a query's position."""
    k_cache, v_cache = (c.float() for c in caches)
    n, _, length, _ = q.shape
    out = torch.zeros(n, H, length, D)
    for r in range(n):
        kv = int(meta.q_offsets_cpu[r]) + length
        slots = [int(meta.page_table[r, j // PAGE]) * PAGE + j % PAGE for j in range(kv)]
        k = k_cache.reshape(-1, HKV, D)[slots]
        v = v_cache.reshape(-1, HKV, D)[slots]
        q_pos = torch.arange(length) + kv - length
        mask = (torch.arange(kv)[None] <= q_pos[:, None]) if row_causal[r] else torch.ones(length, kv, dtype=torch.bool)
        for h in range(H):
            s = (q[r, h].float() @ k[:, h // (H // HKV)].T) * scale
            out[r, h] = torch.softmax(s.masked_fill(~mask, float("-inf")), -1) @ v[:, h // (H // HKV)]
    return out


def _run(adapter, caches, meta, seed=1):
    gen = torch.Generator().manual_seed(seed)
    n = meta.batch_size
    q, k, v = (torch.randn(n, h, BLOCK, D, generator=gen).to(torch.bfloat16) for h in (H, HKV, HKV))
    out = adapter.forward(q, k, v, caches, meta)
    return q, out


@pytest.mark.parametrize("row_causal", [[False, True, False], [True, True, False], [False, False, False]])
def test_rows_of_both_causalities_go_into_one_output(sm100, row_causal):
    caches = _caches()
    meta = _metadata([16, 48, 0], row_causal)
    q, out = _run(_adapter(), caches, meta)
    ref = _reference(q, caches, meta, row_causal)
    assert torch.allclose(out.float(), ref, atol=2e-2, rtol=0)
    calls = sm100.kernel_calls
    assert [c["causal"] for c in calls] == [False, True]          # one call a causality, every row in one of them
    for c in calls:
        assert c["seqused_q"] == [BLOCK if rc == c["causal"] else 0 for rc in row_causal]


def test_a_forwards_later_layers_replay_its_first_call(sm100):
    meta = _metadata([16, 48, 0], [False, True, False])
    adapter = _adapter()
    for layer in range(3):                                         # each layer its own cache, the forward's metadata
        caches = _caches(seed=layer)
        q, out = _run(adapter, caches, meta, seed=10 + layer)
        assert torch.allclose(out.float(), _reference(q, caches, meta, [False, True, False]), atol=2e-2, rtol=0)
    assert len(sm100.interface_calls) == 2 and len(sm100.kernel_calls) == 6
    plain = _metadata([16, 48, 0])                                 # a forward of one causality: one call a layer
    for layer in range(2):
        _run(adapter, _caches(seed=layer), plain, seed=20 + layer)
    assert len(sm100.interface_calls) == 3 and len(sm100.kernel_calls) == 8


def test_an_e4m3_cache_is_replayed_as_the_interface_hands_it_over(sm100):
    meta = _metadata([16, 48, 0], [True, False, False])
    adapter = _adapter()
    for layer in range(2):
        caches = _caches(FP8, seed=layer)
        q, out = _run(adapter, caches, meta, seed=30 + layer)
        assert out.dtype == torch.bfloat16
        ref = _reference(to_e4m3(q).float(), caches, meta, [True, False, False])
        assert torch.allclose(out.float(), ref, atol=6e-2, rtol=0)
    assert len(sm100.interface_calls) == 2 and len(sm100.kernel_calls) == 4


def test_other_gpus_keep_their_path(monkeypatch, sm100):
    monkeypatch.setitem(fa4_sm100._SM100, "force", False)
    seen = []

    def kernel(q, k, v, **kw):
        seen.append(kw.get("causal"))
        return torch.zeros(q.shape, dtype=torch.bfloat16)

    adapter = FA4PagedAttention(_adapter().config, kernel=kernel)
    _run(adapter, _caches(), _metadata([16, 48, 0], [False, True, False]))
    assert seen == [False, True] and sm100.interface_calls == []    # fa4_mixed_causal's two calls and its merge


def test_a_capture_takes_its_own_record_after_the_warm_up(sm100, monkeypatch):
    """A decode graph's static metadata: warm-up forwards with every row denoising, then the capture with the rows of
    the first replay already written in place. The capture's calls and the lengths they read are its own, made from
    the rows (inside the graph, so that every replay makes them again), not the warm-up's."""
    capturing = {"on": False}
    monkeypatch.setattr(fa4, "_capturing", lambda tensor: capturing["on"])
    meta = _metadata([16, 48, 0], [False, False, False])
    adapter, caches = _adapter(), _caches()
    _run(adapter, caches, meta)
    meta.row_causal.copy_(torch.tensor([True, False, True]))
    capturing["on"] = True
    q, out = _run(adapter, caches, meta, seed=2)
    assert torch.allclose(out.float(), _reference(q, caches, meta, [True, False, True]), atol=2e-2, rtol=0)
    assert len(sm100.interface_calls) == 4 and set(meta.__dict__["_fa4_sm100"]) == {False, True}


def test_without_the_fork_sm100_keeps_its_path(monkeypatch):
    """An upstream flash-attn-4 on a B200: no fork forward to load, so FA4PagedAttention keeps flash_attn_varlen_func."""
    def missing():
        raise RuntimeError("no fork")

    monkeypatch.setattr(fa4_sm100, "load_fa4_sm100_fwd", missing)
    fa4_sm100._sm100_fork.cache_clear()
    try:
        assert fa4_sm100._sm100_fork() is False
    finally:
        fa4_sm100._sm100_fork.cache_clear()
