"""--fused-ops and --moe-fp4-backend cutlass (flux_kernel/ops/fused_layer.py, layers/fused_ops.py, layers/moe/fp4_b12x.py).
On the GPU every fused kernel is checked against the unfused path it
replaces, the real kernels on both sides: the Q/K RMSNorm kernel, the RoPE op, torch's weightless RMSNorm, ``to_e4m3``,
FlashInfer's paged append (Diffusion-Gemma) or the slot ``index_copy_`` (LLaDA2's FA4 path); the sandwich norms against
``rmsnorm`` with torch's adds; the CUTLASS NVFP4 MoE against b12x and against the dequantized float32 MoE. Outputs that
the unfused path rounds the same way must agree bit for bit; the weightless norms, RoPE's multiply-add and GELU's tanh
may differ in a few elements by one bfloat16 step (``_agree`` prints the fraction)."""

import pytest
import torch
import torch.nn.functional as F

from fluxserve.backend.layers import fused_ops

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="the fused kernels run on the GPU")


# ------------------------------------------------------------------------------------------------- flags (CPU)


def test_fused_ops_parse_names_all_and_reject_unknown():
    assert fused_ops.parse_fused_ops(None) == frozenset()
    assert fused_ops.parse_fused_ops("") == frozenset()
    assert fused_ops.parse_fused_ops("qkv, norms") == frozenset({"qkv", "norms"})
    assert fused_ops.parse_fused_ops("all") == frozenset(fused_ops.KNOWN) - frozenset(fused_ops.OPT_IN)
    with pytest.raises(ValueError, match="unknown"):
        fused_ops.parse_fused_ops("qkv,fast")
    try:
        fused_ops.set_fused_ops("gelu")
        assert fused_ops.fused("gelu") and not fused_ops.fused("qkv")
    finally:
        fused_ops.set_fused_ops(None)
    assert not fused_ops.enabled()


def test_moe_fp4_backend_is_checked():
    from fluxserve.backend.layers.moe import fp4_b12x

    try:
        fp4_b12x.set_moe_fp4("w4a4", 4096, backend="cutlass")
        assert fp4_b12x.moe_fp4_backend() == "cutlass"
        with pytest.raises(ValueError, match="w4a4 only"):
            fp4_b12x.set_moe_fp4("w4a16", 4096, backend="cutlass")
        with pytest.raises(ValueError, match="backend"):
            fp4_b12x.set_moe_fp4("w4a4", 4096, backend="marlin")
    finally:
        fp4_b12x.set_moe_fp4(None, 4096)
    assert fp4_b12x.moe_fp4_backend() == "b12x"


# ------------------------------------------------------------------------------------------------- helpers


def _agree(got, ref, max_frac, what, steps=1, per_head=False):
    """Fraction of elements that differ; every difference at most ``steps`` bfloat16 steps of the reference value, or
    with ``per_head`` of the largest magnitude of the element's head vector (the last dimension). RoPE's outputs need
    the latter: ``x*cos - x'*sin`` cancels, so a one-step difference of an input (a norm's last bit, about 1e-5 of the
    elements as fp32 reduction orders differ) leaves an output that is small against its inputs off by more than
    its own steps (as the first GPU runs showed)."""
    g, r = got.float(), ref.float()
    diff = (g - r).abs()
    frac = float((diff > 0).float().mean())
    scale = r.abs().amax(dim=-1, keepdim=True) if per_head else r.abs()
    step = scale.clamp_min(2.0 ** -126) * 2.0 ** -7
    print(f"{what}: {frac:.2e} of the elements differ (max {float(diff.max()):.3g})")
    assert frac <= max_frac, f"{what}: {frac:.2e} of the elements differ"
    assert bool((diff <= steps * step * 1.0001).all()), f"{what}: a difference beyond {steps} bfloat16 step(s)"


def _bytes(t):
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


def _cos_sin(rotary_dim, max_pos, device):
    from fluxserve.backend.layers.rotary_embedding import get_rope

    rope = get_rope(rotary_dim, rotary_dim=rotary_dim, max_position=max_pos, base=10000.0, dtype=torch.float32)
    return rope.cos_sin_cache.to(device)


# ------------------------------------------------------------------------------------------------- Gemma Q/K/V


@gpu
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("layer", ["sliding", "full"])
@pytest.mark.parametrize("ragged", [False, True])
def test_qkv_norm_rope_append_matches_the_unfused_path(fp8, layer, ragged):
    import flashinfer

    from flux_kernel.ops import apply_rope_with_cos_sin_cache_inplace, qk_rmsnorm
    from flux_kernel.ops.fused_layer import qkv_norm_rope_append
    from fluxserve.backend.layers.attention.fa4 import to_e4m3

    torch.manual_seed(0)
    dev = "cuda"
    hq, hkv, d = (16, 8, 256) if layer == "sliding" else (16, 2, 512)
    b, t, ps, eps = 3, 256, 256, 1e-6
    q_size, kv_size = hq * d, hkv * d
    width = q_size + 2 * kv_size
    n = b * t
    qkv = (torch.randn(n, width, device=dev) * 3).to(torch.bfloat16)
    qw = (torch.rand(d, device=dev) + 0.5).to(torch.bfloat16)
    kw = (torch.rand(d, device=dev) + 0.5).to(torch.bfloat16)
    cache_cs = _cos_sin(d, 4096, dev)
    q_lens = [t, 77, t] if ragged else [t] * b
    offsets = [300, 0, 1200]
    positions = torch.stack([torch.arange(o, o + t) for o in offsets]).to(dev).reshape(-1)
    gather = torch.tensor([r * t + i for r in range(b) for i in range(q_lens[r])], device=dev)
    batch = torch.tensor([r for r in range(b) for i in range(q_lens[r])], dtype=torch.int32, device=dev)
    apos = torch.tensor([offsets[r] + i for r in range(b) for i in range(q_lens[r])], dtype=torch.int32, device=dev)
    pages_per = 8
    kv_indices = torch.randperm(b * pages_per, device=dev).to(torch.int32)
    kv_indptr = torch.arange(0, (b + 1) * pages_per, pages_per, dtype=torch.int32, device=dev)
    kv_lens = [offsets[r] + q_lens[r] for r in range(b)]
    last = torch.tensor([(L - 1) % ps + 1 for L in kv_lens], dtype=torch.int32, device=dev)
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    shape = (b * pages_per, ps, hkv, d)
    caches = [torch.zeros(shape, dtype=torch.uint8 if fp8 else torch.bfloat16, device=dev).view(dtype) for _ in range(4)]

    # the unfused path (models/diffusion_gemma.py + DiffusionGemmaPagedAttention.forward)
    q_raw, k_raw = qkv[:, :q_size], qkv[:, q_size:q_size + kv_size]
    v_raw = k_raw if layer == "full" else qkv[:, q_size + kv_size:]
    q, k = qk_rmsnorm(q_raw, k_raw, qw, kw, eps)
    v = F.rms_norm(v_raw.reshape(n, hkv, d).float(), (d,), None, eps).to(torch.bfloat16).reshape(n, kv_size)
    apply_rope_with_cos_sin_cache_inplace(positions, q, k, d, cache_cs, is_neox=True)
    pq = q.view(n, hq, d).index_select(0, gather)
    pk, pv = k.view(n, hkv, d).index_select(0, gather), v.view(n, hkv, d).index_select(0, gather)
    if fp8:
        pk, pv = to_e4m3(pk), to_e4m3(pv)
    flashinfer.append_paged_kv_cache(pk, pv, batch, apos, (caches[0], caches[1]), kv_indices, kv_indptr, last,
                                     kv_layout="NHD")
    # the fused kernel
    got_q = qkv_norm_rope_append(
        qkv, q_col=0, k_col=q_size, v_col=q_size if layer == "full" else q_size + kv_size, num_q_heads=hq,
        num_kv_heads=hkv, head_dim=d, q_weight=qw, k_weight=kw, eps=eps, positions=positions, cos_sin_cache=cache_cs,
        gather=gather if ragged else None, append_batch=batch, append_positions=apos, kv_indptr=kv_indptr,
        kv_indices=kv_indices, page_size=ps, k_cache=caches[2], v_cache=caches[3])
    torch.cuda.synchronize()
    _agree(got_q, pq, 1e-4, "packed Q", steps=2, per_head=True)
    if fp8:
        for got, ref, what in ((caches[2], caches[0], "K pages"), (caches[3], caches[1], "V pages")):
            frac = float((_bytes(got) != _bytes(ref)).float().mean())
            print(f"{what}: {frac:.2e} of the bytes differ")
            assert frac < 1e-3, what
    else:
        _agree(caches[2], caches[0], 1e-4, "K pages", steps=2, per_head=True)
        _agree(caches[3], caches[1], 1e-3, "V pages")


# ------------------------------------------------------------------------------------------------- LLaDA2 Q/K/V (FA4)


@gpu
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
def test_qkv_norm_rope_slots_matches_the_fa4_path(fp8, ragged):
    from flux_kernel.ops import apply_rope_with_cos_sin_cache_inplace, qk_rmsnorm
    from flux_kernel.ops.fused_layer import qkv_norm_rope_slots
    from fluxserve.backend.layers.attention.fa4 import to_e4m3

    torch.manual_seed(1)
    dev = "cuda"
    hq, hkv, d, rot = 16, 4, 128, 64
    b, t, eps = 4, 64, 1e-6
    q_size, kv_size = hq * d, hkv * d
    n = b * t
    qkv = (torch.randn(n, q_size + 2 * kv_size, device=dev) * 3).to(torch.bfloat16)
    qw = (torch.rand(d, device=dev) + 0.5).to(torch.bfloat16)
    kw = (torch.rand(d, device=dev) + 0.5).to(torch.bfloat16)
    cache_cs = _cos_sin(rot, 8192, dev)
    positions = torch.randint(0, 8000, (n,), device=dev)
    q_lens = [t, 33, t, 9] if ragged else [t] * b
    gather = torch.tensor([r * t + i for r in range(b) for i in range(q_lens[r])], device=dev)
    m = int(gather.numel())
    slots = torch.randperm(4 * n, device=dev)[:m].to(torch.int64)
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    caches = [torch.zeros(4 * n, hkv, d, dtype=torch.uint8 if fp8 else torch.bfloat16, device=dev).view(dtype)
              for _ in range(4)]

    q, k = qk_rmsnorm(qkv[:, :q_size], qkv[:, q_size:q_size + kv_size], qw, kw, eps)
    apply_rope_with_cos_sin_cache_inplace(positions, q, k, d, cache_cs, is_neox=True)
    v = qkv[:, q_size + kv_size:].contiguous()
    pq, pk, pv = (x.view(n, -1, d).index_select(0, gather) for x in (q, k, v))
    if fp8:
        pq, pk, pv = to_e4m3(pq), to_e4m3(pk), to_e4m3(pv)
    _bytes(caches[0]).index_copy_(0, slots, _bytes(pk))
    _bytes(caches[1]).index_copy_(0, slots, _bytes(pv))
    got_q = qkv_norm_rope_slots(
        qkv, q_col=0, k_col=q_size, v_col=q_size + kv_size, num_q_heads=hq, num_kv_heads=hkv, head_dim=d,
        rotary_dim=rot, q_weight=qw, k_weight=kw, eps=eps, positions=positions, cos_sin_cache=cache_cs,
        gather=gather if ragged else None, slots=slots, k_cache=caches[2], v_cache=caches[3], q_fp8=fp8)
    torch.cuda.synchronize()
    if fp8:
        for got, ref, what in ((got_q, pq, "packed Q"), (caches[2], caches[0], "K slots"), (caches[3], caches[1], "V")):
            frac = float((_bytes(got) != _bytes(ref)).float().mean())
            print(f"{what}: {frac:.2e} of the bytes differ")
            assert frac < 1e-3, what
    else:
        _agree(got_q, pq, 1e-4, "packed Q", steps=2, per_head=True)
        _agree(caches[2], caches[0], 1e-4, "K slots", steps=2, per_head=True)
        assert torch.equal(caches[3], caches[1])


# ------------------------------------------------------------------------------------------------- sandwich norms


@gpu
@pytest.mark.parametrize("moe", [True, False])
def test_residual_norms_match_rmsnorm_and_torch(moe):
    from flux_kernel.ops import rmsnorm
    from flux_kernel.ops.fused_layer import attn_residual_norms, ffn_residual_norms

    torch.manual_seed(2)
    dev, n, hidden, eps = "cuda", 1024, 2816, 1e-6
    w = [(torch.rand(hidden, device=dev) + 0.5).to(torch.bfloat16) for _ in range(8)]
    attn = (torch.randn(n, hidden, device=dev) * 2).to(torch.bfloat16)
    res = (torch.randn(n, hidden, device=dev) * 8).to(torch.bfloat16)
    root = hidden ** -0.5
    h_ref = rmsnorm(attn, w[0], eps) + res
    c_ref = rmsnorm(h_ref, w[1], eps)
    h, c, e, r = attn_residual_norms(attn, res, w_post_attn=w[0], w_pre_ff=w[1], eps=eps,
                                     w_pre_ff_moe=w[2] if moe else None, router_scale=w[3] if moe else None,
                                     router_root_size=root)
    assert torch.equal(h, h_ref) and torch.equal(c, c_ref)
    if moe:
        assert torch.equal(e, rmsnorm(h_ref, w[2], eps))
        r_ref = F.rms_norm(h_ref.float(), (hidden,), None, eps).to(torch.bfloat16) * root * w[3]
        _agree(r, r_ref, 1e-3, "router input")
    else:
        assert e is None and r is None
    dense = (torch.randn(n, hidden, device=dev) * 2).to(torch.bfloat16)
    moe_out = (torch.randn(n, hidden, device=dev) * 2).to(torch.bfloat16)
    scalar = torch.tensor([0.6875], dtype=torch.bfloat16, device=dev)
    x = rmsnorm(dense, w[4], eps) + rmsnorm(moe_out, w[5], eps) if moe else dense
    out_ref = (rmsnorm(x, w[6], eps) + h_ref) * scalar
    out, nxt = ffn_residual_norms(dense, h_ref, w_post_ff=w[6], eps=eps, moe=moe_out if moe else None,
                                  w_post_ff_dense=w[4] if moe else None, w_post_ff_moe=w[5] if moe else None,
                                  layer_scalar=scalar, w_next=w[7], next_eps=eps)
    assert torch.equal(out, out_ref)
    assert torch.equal(nxt, rmsnorm(out_ref, w[7], eps))


@gpu
def test_gelu_tanh_mul_matches_torch():
    from flux_kernel.ops.fused_layer import gelu_tanh_mul

    torch.manual_seed(3)
    x = (torch.randn(4096, 2 * 2112, device="cuda") * 3).to(torch.bfloat16)
    gate, up = x.chunk(2, dim=-1)
    _agree(gelu_tanh_mul(x), F.gelu(gate, approximate="tanh") * up, 1e-3, "GELU * up")


# ------------------------------------------------------------------------------------------------- NVFP4 MoE


def _sm120():
    return CUDA and torch.cuda.get_device_capability()[0] == 12


@pytest.mark.skipif(not _sm120(), reason="FlashInfer's NVFP4 MoE kernels need SM120")
@pytest.mark.parametrize("act,inter", [("gelu_tanh", 704), ("silu", 512)])
def test_cutlass_fp4_experts_match_b12x_and_the_dequantized_moe(act, inter):
    from fluxserve.backend.layers.moe import fp4_b12x

    torch.manual_seed(4)
    dev = torch.device("cuda")
    e, hidden, top_k = 32, 2816 if act == "gelu_tanh" else 2048, 8
    w13 = (torch.randn(e, 2 * inter, hidden, device=dev) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn(e, hidden, inter, device=dev) * 0.02).to(torch.bfloat16)
    fp4_b12x.set_moe_fp4("w4a4", 4096, backend="cutlass")
    try:
        cut = fp4_b12x.CutlassFp4Experts(w13=w13, w2=w2, intermediate=inter, top_k=top_k, activation=act)
        b12 = fp4_b12x.B12xExperts(w13=w13, w2=w2, intermediate=inter, top_k=top_k, activation=act, mode="w4a4")
        cut.warm()
        for tokens in (64, 1024, 4096):
            x = torch.randn(tokens, hidden, device=dev).to(torch.bfloat16)
            ids = torch.rand(tokens, e, device=dev).argsort(dim=1)[:, :top_k]
            tw = torch.softmax(torch.randn(tokens, top_k, device=dev), dim=-1)
            out_c, out_b = cut.run(x, tw, ids), b12.run(x, tw, ids)
            # the float32 MoE on the BF16 experts (gate first in FluxServe's w13), one expert at a time
            ref = torch.zeros(tokens, hidden, device=dev)
            for ex_id in range(e):
                rows, slot = (ids == ex_id).nonzero(as_tuple=True)
                if rows.numel() == 0:
                    continue
                h = x[rows].float() @ w13[ex_id].float().t()
                gate, up = h[:, :inter], h[:, inter:]
                a = (F.gelu(gate, approximate="tanh") if act == "gelu_tanh" else F.silu(gate)) * up
                ref.index_add_(0, rows, tw[rows, slot].unsqueeze(1) * (a @ w2[ex_id].float().t()))
            err_c = float((out_c.float() - ref).norm() / ref.norm())
            err_b = float((out_b.float() - ref).norm() / ref.norm())
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            times = {}
            for name, ex in (("cutlass", cut), ("b12x", b12)):
                for _ in range(3):
                    ex.run(x, tw, ids)
                start.record()
                for _ in range(10):
                    ex.run(x, tw, ids)
                stop.record()
                torch.cuda.synchronize()
                times[name] = start.elapsed_time(stop) / 10
            print(f"{act} T={tokens}: error vs float32 cutlass {err_c:.4f} b12x {err_b:.4f}; "
                  f"ms cutlass {times['cutlass']:.3f} b12x {times['b12x']:.3f}")
            assert torch.isfinite(out_c).all()
            assert err_c < 1.2 * err_b + 0.01, (err_c, err_b)
    finally:
        fp4_b12x.set_moe_fp4(None, 4096)


# ------------------------------------------------------------------------------------------------- native masks


@gpu
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("layer", ["sliding", "full"])
@pytest.mark.parametrize("phase", ["mixed", "prefill"])
def test_native_masks_match_the_custom_mask(fp8, layer, phase):
    """--fused-ops mask: Diffusion-Gemma's eager attention in FlashInfer's own modes gives the custom mask's output:
    a mixed forward (denoising rows first, committing rows causal after) and a ragged causal prefill."""
    from fluxserve.backend.layers.attention.diffusion_gemma_flashinfer import (
        DiffusionGemmaLayerGeometry,
        DiffusionGemmaPagedAttention,
        DiffusionGemmaPagedKVCache,
    )

    torch.manual_seed(5)
    dev = "cuda"
    hq, hkv, d, window = (16, 8, 256, 1024) if layer == "sliding" else (16, 2, 512, None)
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    rows = 6
    cache = DiffusionGemmaPagedKVCache(layer_geometries=[DiffusionGemmaLayerGeometry(hkv, d)], max_length=2048,
                                       page_size=256, dtype=dtype, device=dev, batch_size=rows)
    k_cache, v_cache = cache.layer_paged_kv(0)
    for t in (k_cache, v_cache):
        t.copy_((torch.randn(t.shape, device=dev) * 0.5).to(dtype))
    if phase == "mixed":
        prefixes = [300, 0, 1100, 640, 77, 1500]
        q_lens = [256] * rows
        meta = cache.build_metadata(phase="mixed", phases=["denoise"] * 4 + ["commit"] * 2, seq_ids=list(range(rows)),
                                    q_offsets=prefixes, q_lens=q_lens, kv_lens=[p + 256 for p in prefixes], max_q_len=256)
    else:
        prefixes = [0, 0, 120, 0, 0, 30]
        q_lens = [77, 256, 40, 200, 13, 150]
        meta = cache.build_metadata(phase="prefill", seq_ids=list(range(rows)), q_offsets=prefixes, q_lens=q_lens,
                                    kv_lens=[p + q for p, q in zip(prefixes, q_lens)], max_q_len=max(q_lens))
    q = (torch.randn(sum(q_lens), hq, d, device=dev)).to(torch.bfloat16)
    attn = DiffusionGemmaPagedAttention(layer_id=0, num_heads=hq, num_kv_heads=hkv, head_dim=d, scale=1.0,
                                        sliding_window=window)
    try:
        fused_ops.set_fused_ops(None)
        ref = attn.attend(q, cache=cache, metadata=meta)
        fused_ops.set_fused_ops("mask")
        assert attn._native_groups(meta) is not None
        got = attn.attend(q, cache=cache, metadata=meta)
    finally:
        fused_ops.set_fused_ops(None)
    torch.cuda.synchronize()
    ends = torch.tensor(q_lens).cumsum(0).tolist()
    differ = ((got.float() - ref.float()).abs() > 0).flatten(1).float().mean(1)
    print(f"attention {layer} {phase}: per row, the fraction of elements that differ",
          [round(float(differ[e - q:e].mean()), 4) for q, e in zip(q_lens, ends)], "kv lengths", meta.kv_lens)
    # The sliding layers of a mixed forward differed in 8% of the elements, each by a step or two of its head's
    # largest value, in the first try (the full layers in 6e-6): the rows whose keys reach past the
    # window are planned and tiled from the window's edge in FlashInfer's own mode and from their first key under the
    # custom mask, and the online softmax rounds in another order. A key on the wrong side of the window's edge would
    # move a query's output by its weight, beyond two steps wherever that key leads (the tests' logits: std 8).
    _agree(got, ref, 0.25, f"attention {layer} {phase}", steps=2, per_head=True)


def test_native_groups_fall_back_when_rows_interleave():
    """A mixed forward whose committing rows are not all after the denoising ones keeps the custom mask."""
    from fluxserve.backend.layers.attention.diffusion_gemma_flashinfer import (
        DiffusionGemmaLayerGeometry,
        DiffusionGemmaPagedAttention,
        DiffusionGemmaPagedKVCache,
    )

    cache = DiffusionGemmaPagedKVCache(layer_geometries=[DiffusionGemmaLayerGeometry(8, 256)], max_length=1024,
                                       page_size=256, dtype=torch.bfloat16, device="cpu", batch_size=3)
    attn = DiffusionGemmaPagedAttention(layer_id=0, num_heads=16, num_kv_heads=8, head_dim=256, scale=1.0,
                                        sliding_window=1024)
    good = cache.build_metadata(phase="mixed", phases=["denoise", "denoise", "commit"], seq_ids=[0, 1, 2],
                                q_offsets=[0, 256, 512], q_lens=[256] * 3, kv_lens=[256, 512, 768], max_q_len=256)
    bad = cache.build_metadata(phase="mixed", phases=["denoise", "commit", "denoise"], seq_ids=[0, 1, 2],
                               q_offsets=[0, 256, 512], q_lens=[256] * 3, kv_lens=[256, 512, 768], max_q_len=256)
    try:
        fused_ops.set_fused_ops("mask")
        assert attn._native_groups(good) == [(0, 2, False), (2, 3, True)]
        assert attn._native_groups(bad) is None
        assert good.q_token_offset(2) == 512 and good.kv_indptr_host(2) == 3
    finally:
        fused_ops.set_fused_ops(None)
    assert attn._native_groups(good) is None


@gpu
def test_router_topk_matches_torch():
    """--fused-ops router: Diffusion-Gemma's routing in one kernel against DiffusionGemmaMoE.forward's torch ops."""
    from flux_kernel.ops.fused_layer import router_topk

    torch.manual_seed(6)
    logits = (torch.randn(8192, 128, device="cuda") * 3).float()
    scale = (torch.rand(128, device="cuda") + 0.5).to(torch.bfloat16)
    w, ids = router_topk(logits, scale, 8)
    probs = logits.softmax(dim=-1)
    rw, rid = probs.topk(8, dim=-1)
    rw = rw / rw.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    rw = rw * scale[rid]
    same = (ids.long() == rid).all(dim=-1).float().mean().item()
    print(f"router: {same:.6f} of the tokens pick the same experts in the same order")
    assert same > 0.999
    rows = (ids.long() == rid).all(dim=-1)
    assert float((w[rows] - rw.float()[rows]).abs().max()) < 1e-6


@gpu
def test_sampler_at_eight_warps_keeps_its_outputs():
    """--fused-ops sampler: the fused sampler pass at 8 warps against 4 (the default) on the engine's vocabulary: the
    same argmax, sample and noise; the statistics within 1e-5; the probabilities within two steps of each value."""
    from fluxserve.backend.execution.decoders.diffusion_gemma_fused import gemma_sample_pass

    torch.manual_seed(7)
    logits = (torch.randn(3, 256, 262144, device="cuda") * 4).to(torch.bfloat16)
    logits[:, :, :8] += 30
    temp = torch.rand(3, device="cuda") * 0.4 + 0.4
    seeds = torch.randint(0, 2**62, (3,), device="cuda")
    ctr = torch.randint(0, 2**20, (3,), device="cuda").to(torch.int32)
    ref = gemma_sample_pass(logits, temp, seeds, ctr, softcap=30.0)
    got = gemma_sample_pass(logits, temp, seeds, ctr, softcap=30.0, num_warps=8)
    for i in range(3):
        assert torch.equal(got[i], ref[i])
    for i in range(3, 6):
        rel = float(((got[i] - ref[i]).abs() / ref[i].abs().clamp_min(1e-30)).max())
        assert rel < 1e-5, (i, rel)
    _agree(got[6], ref[6], 1.0, "sampler probabilities at 8 warps", steps=2)


# ------------------------------------------------------------------------------------- one read of the head's output


def _sampler_inputs(rows=3, length=256, vocab=262144, seed=8):
    torch.manual_seed(seed)
    logits = (torch.randn(rows, length, vocab, device="cuda") * 4).to(torch.bfloat16)
    logits[:, :, :8] += 30
    temp = torch.rand(rows, device="cuda") * 0.4 + 0.4
    seeds = torch.randint(0, 2**62, (rows,), device="cuda")
    ctr = torch.randint(0, 2**20, (rows,), device="cuda").to(torch.int32)
    return logits, temp, seeds, ctr


@gpu
@pytest.mark.parametrize("warps", [4, 8])
def test_onepass_sampler_matches_the_two_reads(warps):
    """--fused-ops onepass: the same argmax, sample, noise, largest logit and normaliser as gemma_sample_pass; the
    entropy within 1e-5; self-conditioning from exp(x - cap/T) times the scale within two steps of the two-read
    product."""
    from fluxserve.backend.execution.decoders.diffusion_gemma_fused import gemma_sample_pass, gemma_sample_pass1

    logits, temp, seeds, ctr = _sampler_inputs()
    ref = gemma_sample_pass(logits, temp, seeds, ctr, softcap=30.0, num_warps=warps)
    one = gemma_sample_pass1(logits, temp, seeds, ctr, softcap=30.0, num_warps=warps)
    for i in range(5):
        assert torch.equal(one[i], ref[i]), i
    rel = float(((one[5] - ref[5]).abs() / ref[5].abs().clamp_min(1e-6)).max())
    print(f"onepass entropy: max relative difference {rel:.2e}")
    assert rel < 1e-5
    weight = (torch.randn(262144, 512, device="cuda") * 0.03).to(torch.bfloat16)
    sc_ref = (ref[6] @ weight).float()
    sc_one = (one[6] @ weight).float() * one[7][..., None]
    _agree(sc_one, sc_ref, 1.0, "onepass self-conditioning", steps=2, per_head=True)


@gpu
def test_onepass_sampler_falls_back_when_every_logit_is_low():
    """A position whose largest probability would fall below exp(-60) against cap / T gets the probabilities
    themselves (scale 1), as the two reads write them."""
    from fluxserve.backend.execution.decoders.diffusion_gemma_fused import gemma_sample_pass, gemma_sample_pass1

    torch.manual_seed(9)
    logits = (torch.full((1, 4, 262144), -29.0, device="cuda") + torch.randn(1, 4, 262144, device="cuda") * 0.01
              ).to(torch.bfloat16)
    temp = torch.tensor([0.4], device="cuda")
    seeds = torch.tensor([42], device="cuda")
    ctr = torch.tensor([3], dtype=torch.int32, device="cuda")
    ref = gemma_sample_pass(logits, temp, seeds, ctr, softcap=30.0)
    one = gemma_sample_pass1(logits, temp, seeds, ctr, softcap=30.0)
    assert torch.equal(one[7], torch.ones_like(one[7]))
    assert torch.equal(one[6], ref[6])


@gpu
@pytest.mark.parametrize("k", [64, 256])
def test_topk_sampler_and_self_conditioning(k):
    """--gemma-sc-topk: the step's argmax, sample, noise and statistics as the one-read pass; the k most likely tokens
    (ties to the smaller index; a token missed only where two more likely ones share its lane) with their
    probabilities; self-conditioning from them against torch on the same tokens."""
    from fluxserve.backend.execution.decoders.diffusion_gemma_fused import gemma_sample_pass1, gemma_topk_sc

    logits, temp, seeds, ctr = _sampler_inputs(rows=2, length=64)
    one = gemma_sample_pass1(logits, temp, seeds, ctr, softcap=30.0, write_probs=False)
    tk = gemma_sample_pass1(logits, temp, seeds, ctr, softcap=30.0, write_probs=False, topk=k)
    for i in range(6):
        assert torch.equal(tk[i], one[i]), i
    x = torch.tanh(logits.float() / 30.0) * 30.0 / temp[:, None, None]
    top_v, top_i = x.topk(k, dim=-1)
    got = tk[8].long()
    overlap = (got.unsqueeze(-1) == top_i.unsqueeze(-2)).any(-1).float().mean().item()
    print(f"top-{k}: {overlap:.5f} of the tokens are torch's top-{k}")
    # a token of rank r is missed when two of the r - 1 above it share its lane (1,024 lanes): about k^3 / 6 / 2^20
    # tokens a position, 0.04 at k = 64 and 2.7 at 256
    assert overlap > (0.995 if k <= 64 else 0.98)
    p_ref = torch.exp(x.gather(-1, got) - tk[3][..., None]) / tk[4][..., None]
    assert float(((tk[9] - p_ref).abs() / p_ref.clamp_min(1e-30)).max()) < 1e-4
    weight = (torch.randn(262144, 2816, device="cuda") * 0.03).to(torch.bfloat16)
    sc = gemma_topk_sc(tk[8], tk[9], weight).float()
    sc_ref = (tk[9][..., None] * weight[got].float()).sum(-2)
    _agree(sc.to(torch.bfloat16), sc_ref.to(torch.bfloat16), 0.05, f"top-{k} self-conditioning", steps=1,
           per_head=True)


def test_sc_topk_setting_is_checked():
    """--gemma-sc-topk: 0 or a power of two up to 2048; --gemma-sc-tail none or mean."""
    try:
        assert fused_ops.set_sc_topk(64, "mean") == 64 and fused_ops.sc_tail() == "mean"
        for bad in (3, 4096, -1):
            with pytest.raises(ValueError):
                fused_ops.set_sc_topk(bad)
        with pytest.raises(ValueError):
            fused_ops.set_sc_topk(64, "median")
    finally:
        fused_ops.set_sc_topk(0)
    assert fused_ops.sc_topk() == 0 and fused_ops.sc_tail() == "none"
    assert "onepass" in fused_ops.parse_fused_ops("all")


@gpu
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("phase", ["mixed", "prefill"])
def test_attn512_matches_flashinfer(fp8, phase):
    """--fused-ops attn512: a full-attention layer (16 query heads, 2 KV heads, head_dim 512) in the Triton kernel
    against FlashInfer's custom-mask path: a mixed forward (denoising rows non-causal, committing rows causal, in any
    order) and a ragged causal prefill, BF16 and E4M3 caches. The kernels tile and round differently; every element
    within two steps of its head's largest value."""
    from fluxserve.backend.layers.attention.diffusion_gemma_flashinfer import (
        DiffusionGemmaLayerGeometry,
        DiffusionGemmaPagedAttention,
        DiffusionGemmaPagedKVCache,
    )

    torch.manual_seed(11)
    dev = "cuda"
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    rows = 6
    cache = DiffusionGemmaPagedKVCache(layer_geometries=[DiffusionGemmaLayerGeometry(2, 512)], max_length=2048,
                                       page_size=256, dtype=dtype, device=dev, batch_size=rows)
    k_cache, v_cache = cache.layer_paged_kv(0)
    for t in (k_cache, v_cache):
        t.copy_((torch.randn(t.shape, device=dev) * 0.5).to(dtype))
    if phase == "mixed":
        prefixes = [300, 0, 1100, 640, 77, 1500]
        q_lens = [256] * rows
        phases = ["denoise", "commit", "denoise", "commit", "denoise", "denoise"]
        meta = cache.build_metadata(phase="mixed", phases=phases, seq_ids=list(range(rows)), q_offsets=prefixes,
                                    q_lens=q_lens, kv_lens=[p + 256 for p in prefixes], max_q_len=256)
    else:
        prefixes = [0, 0, 120, 0, 0, 30]
        q_lens = [77, 256, 40, 200, 13, 150]
        meta = cache.build_metadata(phase="prefill", seq_ids=list(range(rows)), q_offsets=prefixes, q_lens=q_lens,
                                    kv_lens=[p + q for p, q in zip(prefixes, q_lens)], max_q_len=max(q_lens))
    q = (torch.randn(sum(q_lens), 16, 512, device=dev) * 0.5).to(torch.bfloat16)
    attn = DiffusionGemmaPagedAttention(layer_id=0, num_heads=16, num_kv_heads=2, head_dim=512, scale=512 ** -0.5,
                                        sliding_window=None)
    try:
        fused_ops.set_fused_ops(None)
        ref = attn.attend(q, cache=cache, metadata=meta)
        fused_ops.set_fused_ops("attn512")
        assert attn._attn512_plan(meta, dtype) is not None
        got = attn.attend(q, cache=cache, metadata=meta)
    finally:
        fused_ops.set_fused_ops(None)
    torch.cuda.synchronize()
    _agree(got, ref, 0.6, f"attn512 {phase} {'e4m3' if fp8 else 'bf16'}", steps=2, per_head=True)


def test_attn512_is_in_all():
    """attn512 is in "all" (no capacity cost, the full layers -32%)."""
    assert "attn512" in fused_ops.parse_fused_ops("all")
    assert "attn512" in fused_ops.parse_fused_ops("all,attn512")


def test_attn512_leaves_pages_its_tiles_do_not_divide():
    """The start-up probe's small pages (a server once stopped at "BLOCK_N must divide the page size"):
    attn512 leaves them to FlashInfer."""
    from fluxserve.backend.layers.attention.diffusion_gemma_flashinfer import (
        DiffusionGemmaLayerGeometry,
        DiffusionGemmaPagedAttention,
        DiffusionGemmaPagedKVCache,
    )

    attn = DiffusionGemmaPagedAttention(layer_id=0, num_heads=16, num_kv_heads=2, head_dim=512, scale=1.0,
                                        sliding_window=None)
    small = DiffusionGemmaPagedKVCache(layer_geometries=[DiffusionGemmaLayerGeometry(2, 512)], max_length=64,
                                       page_size=16, dtype=torch.bfloat16, device="cpu", batch_size=1)
    big = DiffusionGemmaPagedKVCache(layer_geometries=[DiffusionGemmaLayerGeometry(2, 512)], max_length=512,
                                     page_size=256, dtype=torch.bfloat16, device="cpu", batch_size=1)
    try:
        fused_ops.set_fused_ops("attn512")
        meta = small.build_metadata(phase="denoise", seq_ids=[0], q_offsets=[0], q_lens=[16], kv_lens=[16],
                                    max_q_len=16)
        assert attn._attn512_plan(meta) is None
        meta = big.build_metadata(phase="denoise", seq_ids=[0], q_offsets=[0], q_lens=[256], kv_lens=[256],
                                  max_q_len=256)
        assert attn._attn512_plan(meta) is not None
    finally:
        fused_ops.set_fused_ops(None)


def test_attn512_tiles_follow_the_cache_dtype():
    """E4M3 caches take 8 x 64 tiles; BF16 caches 4 x 32 (8 x 64 needs 136 KiB of shared memory there, above the
    99 KiB limit)."""
    from flux_kernel.ops.attn512 import config

    assert (config(torch.float8_e4m3fn)["BLOCK_Q"], config(torch.float8_e4m3fn)["BLOCK_N"]) == (8, 64)
    assert (config(torch.bfloat16)["BLOCK_Q"], config(torch.bfloat16)["BLOCK_N"]) == (4, 32)


def test_served_gemma_takes_top_64_self_conditioning():
    """The CLI serves Diffusion-Gemma with --gemma-sc-topk 64; 0 asks for the whole vocabulary."""
    from fluxserve.cli.launch import build_parser

    args = build_parser().parse_args(["launch", "--model", "x"])
    assert args.gemma_sc_topk == 64
    args = build_parser().parse_args(["launch", "--model", "x", "--gemma-sc-topk", "0"])
    assert args.gemma_sc_topk == 0


@gpu
@pytest.mark.parametrize("fp8", [False, True])
def test_qkv_rope_slots_without_norms_matches_the_fa4_path(fp8):
    """Nemotron's --fused-ops qkv: flux_kernel qkv_norm_rope_slots without the Q/K norms,
    the whole head rotated (32 query heads, 8 KV heads, head_dim 128), against RoPE, the packing, the E4M3 casts and
    the slot writes of FA4PagedAttention.forward."""
    from flux_kernel.ops import apply_rope_with_cos_sin_cache_inplace
    from flux_kernel.ops.fused_layer import qkv_norm_rope_slots
    from fluxserve.backend.layers.attention.fa4 import to_e4m3

    torch.manual_seed(12)
    dev = "cuda"
    hq, hkv, d, rot = 32, 8, 128, 128
    b, t = 4, 32
    q_size, kv_size = hq * d, hkv * d
    n = b * t
    qkv = (torch.randn(n, q_size + 2 * kv_size, device=dev) * 3).to(torch.bfloat16)
    cache_cs = _cos_sin(rot, 8192, dev)
    positions = torch.randint(0, 8000, (n,), device=dev)
    slots = torch.randperm(4 * n, device=dev)[:n].to(torch.int64)
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    caches = [torch.zeros(4 * n, hkv, d, dtype=torch.uint8 if fp8 else torch.bfloat16, device=dev).view(dtype)
              for _ in range(4)]
    q = qkv[:, :q_size].contiguous()
    k = qkv[:, q_size:q_size + kv_size].contiguous()
    apply_rope_with_cos_sin_cache_inplace(positions, q, k, d, cache_cs, is_neox=True)
    v = qkv[:, q_size + kv_size:].contiguous()
    pq, pk, pv = (x.view(n, -1, d) for x in (q, k, v))
    if fp8:
        pq, pk, pv = to_e4m3(pq), to_e4m3(pk), to_e4m3(pv)
    _bytes(caches[0]).index_copy_(0, slots, _bytes(pk))
    _bytes(caches[1]).index_copy_(0, slots, _bytes(pv))
    got_q = qkv_norm_rope_slots(
        qkv, q_col=0, k_col=q_size, v_col=q_size + kv_size, num_q_heads=hq, num_kv_heads=hkv, head_dim=d,
        rotary_dim=rot, q_weight=None, k_weight=None, eps=1e-6, positions=positions, cos_sin_cache=cache_cs,
        gather=None, slots=slots, k_cache=caches[2], v_cache=caches[3], q_fp8=fp8)
    torch.cuda.synchronize()
    if fp8:
        for got, ref, what in ((got_q, pq, "packed Q"), (caches[2], caches[0], "K slots"), (caches[3], caches[1], "V")):
            frac = float((_bytes(got) != _bytes(ref)).float().mean())
            print(f"Nemotron {what}: {frac:.2e} of the bytes differ")
            assert frac < 1e-3, what
    else:
        _agree(got_q, pq, 1e-4, "Nemotron packed Q", steps=2, per_head=True)
        _agree(caches[2], caches[0], 1e-4, "Nemotron K slots", steps=2, per_head=True)
        assert torch.equal(caches[3], caches[1])
