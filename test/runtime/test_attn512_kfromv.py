"""attn512's K-from-V layout and split-KV under Triton's interpreter on the CPU: Diffusion-Gemma's
full-attention layers have K = c·RoPE(V) (no v_proj, k_norm's weight one scalar c, RoPE on the pairs 0..63 / 256..319), so
the K cache keeps RoPE(V) on those 128 dims and the score's other 384 come from V. Checked against the full-K kernel on a
cache built from the same V: non-causal and causal rows over several pages, a GQA group, split key ranges (with splits
that get no keys), and both together. The kernels' speed is GPU work (the Gemma engine's GPU job)."""

import math
import os

os.environ["TRITON_INTERPRET"] = "1"                    # before Triton is imported: the kernels run on the CPU

import pytest
import torch

from flux_kernel.ops import attn512 as a512

H, HKV, D, PAGE = 4, 2, 512, 32
C = 0.0625                                               # k_norm's factor


def _rope(v, positions):
    """Proportional RoPE on the rotated pairs (i, i + 256), i < 64, with per-position angles; other dims unchanged."""
    out = v.clone()
    i = torch.arange(64, dtype=torch.float32)
    theta = positions[:, None].float() * (10000.0 ** (-i / 64.0))[None, :]          # [tokens, 64]
    cos, sin = torch.cos(theta)[:, None, :], torch.sin(theta)[:, None, :]
    lo, hi = v[..., :64], v[..., 256:320]
    out[..., :64] = lo * cos - hi * sin
    out[..., 256:320] = lo * sin + hi * cos
    return out


def _case(kv_lens, q_lens, causal, seed=0):
    torch.manual_seed(seed)
    rows = len(kv_lens)
    pages_per_row = [math.ceil(n / PAGE) for n in kv_lens]
    pool = sum(pages_per_row) + 2
    perm = torch.randperm(pool - 1).tolist()
    page_ids, at = [], 0
    for n in pages_per_row:
        page_ids.append(perm[at:at + n])
        at += n
    v = torch.zeros(pool, PAGE, HKV, D)
    k_full = torch.zeros(pool, PAGE, HKV, D)
    k_r = torch.zeros(pool, PAGE, HKV, 128)
    for r, n in enumerate(kv_lens):
        vals = torch.randn(n, HKV, D)
        vals = vals / vals.pow(2).mean(-1, keepdim=True).sqrt()                      # v_norm: unit RMS
        rot = _rope(vals, torch.arange(n))
        for j in range(n):
            p, s = page_ids[r][j // PAGE], j % PAGE
            v[p, s] = vals[j]
            k_full[p, s] = C * rot[j]
            k_r[p, s] = torch.cat([rot[j, :, :64], rot[j, :, 256:320]], dim=-1)
    q = torch.randn(sum(q_lens), H, D)
    bf = torch.bfloat16
    meta = dict(
        qo_indptr=torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32),
        kv_indptr=torch.tensor([0] + list(torch.tensor(pages_per_row).cumsum(0)), dtype=torch.int32),
        kv_indices=torch.tensor([p for row in page_ids for p in row], dtype=torch.int32),
        kv_lens=torch.tensor(kv_lens, dtype=torch.int32),
        causal=torch.tensor([int(c) for c in causal], dtype=torch.int32))
    rows_t, q0_t = a512.tiles(q_lens, 4, "cpu")
    meta.update(tile_rows=rows_t, tile_q0=q0_t)
    return q.to(bf), k_full.to(bf), k_r.to(bf), v.to(bf), meta


def _run(q, k, v, meta, **kw):
    return a512.attn512(q, k, v, sm_scale=D ** -0.5, block_q=4, block_n=16, **meta, **kw).float()


CASES = [
    ([70, 33, 128], [8, 5, 16], [False, True, False]),
    ([200, 96], [16, 12], [True, True]),
]


@pytest.mark.parametrize("kv_lens,q_lens,causal", CASES)
def test_k_from_v_scores_as_the_full_key(kv_lens, q_lens, causal):
    q, k_full, k_r, v, meta = _case(kv_lens, q_lens, causal)
    full = _run(q, k_full, v, meta)
    got = a512.attn512(q, k_r, v, sm_scale=C * D ** -0.5, block_q=4, block_n=16, k_from_v=True, **meta).float()
    # the full K went through bf16 at c times smaller values; the products' sums agree to bf16 rounding
    assert torch.isfinite(got).all() and (got - full).abs().max() < 2e-2


@pytest.mark.parametrize("splits", [2, 3, 8])
@pytest.mark.parametrize("kv_lens,q_lens,causal", CASES)
def test_split_key_ranges_combine_to_the_unsplit_output(kv_lens, q_lens, causal, splits):
    q, k_full, _, v, meta = _case(kv_lens, q_lens, causal, seed=1)
    one = _run(q, k_full, v, meta)
    many = _run(q, k_full, v, meta, splits=splits)
    assert (many - one).abs().max() < 1e-2


def test_k_from_v_and_splits_together_with_a_workspace():
    kv_lens, q_lens, causal = [150, 40], [8, 4], [False, True]
    q, k_full, k_r, v, meta = _case(kv_lens, q_lens, causal, seed=2)
    full = _run(q, k_full, v, meta)
    work = a512.partials(sum(q_lens) + 4, H, 4, "cpu")    # a bigger workspace, as a graph bucket's
    got = a512.attn512(q, k_r, v, sm_scale=C * D ** -0.5, block_q=4, block_n=16, k_from_v=True, splits=4,
                       workspace=work, **meta).float()
    assert (got - full).abs().max() < 2e-2


def test_the_splits_fill_the_gpu_twice_and_stop():
    assert a512.splits_for(64, sms=188) == 6 and a512.splits_for(400, sms=188) == 1
    assert a512.splits_for(1, sms=188) == 8 and a512.splits_for(0, sms=188) == 1


def test_shapes_are_checked():
    q, k_full, k_r, v, meta = _case([40], [4], [False])
    with pytest.raises(ValueError, match="128 with k_from_v"):
        a512.attn512(q, k_full, v, sm_scale=1.0, k_from_v=True, **meta)
    with pytest.raises(ValueError, match="head_dim 512"):
        a512.attn512(q, k_r, v, sm_scale=1.0, **meta)
    with pytest.raises(ValueError, match="smaller than the forward"):
        a512.attn512(q, k_full, v, sm_scale=1.0, block_q=4, block_n=16, splits=4,
                     workspace=a512.partials(1, H, 4, "cpu"), **meta)
