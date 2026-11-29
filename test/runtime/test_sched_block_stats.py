import pytest
import torch

from fluxserve.backend.metrics.block_stats import BlockStatsAccumulator, step_stats
from flux_policy.neighbors import block_features

MASK, EOS, V, L = 7, (3, 5), 50, 8


def _records(blocks, logits_per_step):
    """Per-row step records as the decode trace writes them (calibration path)."""
    rows = blocks[0].shape[0]
    recs = [[] for _ in range(rows)]
    for before, after, logits in zip(blocks[:-1], blocks[1:], logits_per_step):
        n_mask, stats = step_stats(before, logits, MASK, EOS)
        n_after = (after == MASK).sum(dim=1)
        for i in range(rows):
            m = int(n_mask[i])
            s = stats[i].tolist()
            recs[i].append({"masks": m, "committed": m - int(n_after[i]),
                            **({"conf_mean": s[0], "conf_min": s[1], "eos_max": s[2], "eos_mass": s[3],
                                "ent_mean": s[4], "ent_max": s[5]} if m else
                               dict.fromkeys(("conf_mean", "conf_min", "eos_max", "eos_mass", "ent_mean", "ent_max")))})
    return recs


def test_accumulator_matches_block_features():
    g = torch.Generator().manual_seed(0)
    rows, steps = 3, 5
    block = torch.randint(0, V, (rows, L), generator=g)
    block[:, :6] = MASK
    blocks = [block.clone()]
    for _ in range(steps):                      # commit one masked position per step per row
        nxt = blocks[-1].clone()
        for i in range(rows):
            idx = (nxt[i] == MASK).nonzero()
            if len(idx):
                nxt[i, idx[0, 0]] = 1
        blocks.append(nxt)
    logits = [torch.randn(rows, L, V, generator=g) * 3 for _ in range(steps)]

    acc = BlockStatsAccumulator(num_slots=10, device="cpu")
    seq_ids = torch.tensor([4, 1, 9])
    acc.begin(seq_ids)
    for before, after, lg in zip(blocks[:-1], blocks[1:], logits):
        acc.on_logits(seq_ids, before, lg, MASK, EOS)
        acc.on_step_end(after, MASK)
    got = acc.collect(seq_ids)

    for (n, feats), recs in zip(got, _records(blocks, logits)):
        want = block_features(recs)
        assert n == want["steps"] == steps
        for k, v in feats.items():
            assert v == pytest.approx(want[k], rel=1e-5, abs=1e-6), k


def test_rows_drop_out_and_refresh_step_counts():
    # Row 1 leaves after the first step; a refresh step (no masks) counts as a step but not in averages.
    acc = BlockStatsAccumulator(num_slots=2, device="cpu")
    both, one = torch.tensor([0, 1]), torch.tensor([0])
    b0 = torch.full((2, L), MASK)
    acc.begin(both)
    acc.on_logits(both, b0, torch.zeros(2, L, V), MASK, EOS)
    acc.on_step_end(torch.ones(2, L, dtype=torch.long), MASK)
    acc.on_logits(one, torch.ones(1, L, dtype=torch.long), torch.zeros(1, L, V), MASK, EOS)
    acc.on_step_end(torch.ones(1, L, dtype=torch.long), MASK)
    (n0, f0), (n1, f1) = acc.collect(both)
    assert (n0, n1) == (2, 1)
    assert f0["commit_max"] == f1["commit_max"] == L
    assert f0["conf_mean"] == pytest.approx(1.0 / V)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused statistics kernel needs CUDA")
def test_fused_step_stats_matches_torch_reference():
    from fluxserve.backend.metrics.block_stats import step_stats_torch

    g = torch.Generator(device="cuda").manual_seed(0)
    rows, length, vocab, mask_id, eos = 6, 64, 157184, 156895, (156892, 156893)
    logits = (torch.randn(rows, length, vocab, device="cuda", generator=g) * 4).to(torch.bfloat16)
    logits[:, ::5, 123] += 30.0                    # peaked positions (confident)
    logits[:, 1::7, eos[0]] += 12.0                # EOS-heavy positions
    block = torch.full((rows, length), mask_id, device="cuda")
    block[:, ::3] = 7                              # committed positions are skipped
    block[5] = 7                                   # a row with nothing masked (KV refresh)
    n_ref, ref = step_stats_torch(block, logits, mask_id, eos)
    n_got, got = step_stats(block, logits, mask_id, eos)
    assert torch.equal(n_ref, n_got)
    torch.testing.assert_close(got, ref, rtol=2e-4, atol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_block_stats_do_not_synchronize():
    # A host-device sync per denoising step stalls the decode loop; only collect() may sync.
    rows, length, vocab, mask_id, eos = 4, 64, 4096, 4000, (3999,)
    seq_ids = torch.tensor([0, 2, 5, 7], device="cuda")
    logits = torch.randn(rows, length, vocab, device="cuda", dtype=torch.bfloat16)
    before = torch.full((rows, length), mask_id, device="cuda")
    after = before.clone()
    after[:, :10] = 1
    acc = BlockStatsAccumulator(num_slots=8, device="cuda")
    step_stats(before, logits, mask_id, eos)           # warm up: kernel compile and the cached EOS index
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        acc.begin(seq_ids)
        acc.on_logits(seq_ids, before, logits, mask_id, eos)
        acc.on_step_end(after, mask_id)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    (steps, feats), *_ = acc.collect(seq_ids)
    assert steps == 1 and feats["commit_max"] == 10
