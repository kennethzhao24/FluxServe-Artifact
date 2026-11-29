"""The decode step with the vocabulary head for the masked positions only (``threshold_step_masked``,
``--decode-head-masked``).

The step must be ``threshold_step`` on the logits the head gives for the same hidden states. On the CPU the
head is a stand-in whose rows do not depend on which other rows are in the product (the identity, or a product
of small integers, which is exact in any order); whether the GPU's product has that property is a separate
question, measured on the GPU. The CUDA tests check the kernel on compact
rows against the kernel on the full block for the same logits."""

import pytest
import torch

from fluxserve.backend.execution.decoders.llada import fused_step
from fluxserve.backend.execution.decoders.llada.fused_step import threshold_step, threshold_step_masked
from fluxserve.backend.metrics import block_stats
from fluxserve.backend.metrics.block_stats import BlockStatsAccumulator, MaskedLogits, stats_from_pass
from test_fused_step import EOS, MASK, TAU, _near_case, _random_case, _reference


class _Head:
    """Identity head that records the rows it is given."""

    def __init__(self, weight=None):
        self.weight, self.rows, self.seen = weight, [], []

    def __call__(self, hidden):
        self.rows.append(hidden.shape[0])
        self.seen.append(hidden.clone())
        return hidden if self.weight is None else hidden @ self.weight.T


def _same_pass(a, b):
    """Two results of a vocabulary pass agree at every position (the logits object itself aside)."""
    assert torch.equal(a[0], b[0])
    for x, y in zip(a[2:], b[2:]):
        assert torch.equal(x, y)


def test_the_masked_step_is_the_step_on_the_same_logits():
    gen = torch.Generator().manual_seed(0)
    for trial in range(300):
        block, logits = _random_case(gen)
        head = _Head()
        new, vocab, overflow, n = threshold_step_masked(block, logits, head, MASK, TAU)
        ref_new, ref_vocab, ref_overflow = threshold_step(block, logits, MASK, TAU)
        assert torch.equal(new, ref_new) and torch.equal(new, _reference(block, logits)), trial
        assert bool(overflow) == bool(ref_overflow)
        _same_pass(vocab, ref_vocab)
        for x, y in zip(stats_from_pass(*vocab, (EOS, 5)), stats_from_pass(*ref_vocab, (EOS, 5))):
            assert torch.equal(x, y)
        masked = block == MASK
        assert n == int(masked.sum()) and head.rows == ([n] if n else [])
        if n:                                               # exactly the masked positions, in the block's order
            assert torch.equal(head.seen[0], logits.reshape(-1, logits.shape[-1])[masked.reshape(-1)])


@pytest.mark.parametrize("min_rows", [2, 16, 64, 1000])
def test_the_head_is_never_given_fewer_rows_than_asked(min_rows):
    # a product of very few rows can take another code path; other positions fill up and their logits are dropped
    gen = torch.Generator().manual_seed(5)
    for n_masked in (1, 2, 3, 15, 16, 17, 40):
        block, logits = _random_case(gen)
        block[block == MASK] = 9
        where = torch.randperm(block.numel(), generator=gen)[:n_masked]
        block.view(-1)[where] = MASK
        head = _Head()
        new, vocab, _, n = threshold_step_masked(block, logits, head, MASK, TAU, min_rows=min_rows)
        ref_new, ref_vocab, _ = threshold_step(block, logits, MASK, TAU)
        assert torch.equal(new, ref_new) and n == n_masked
        _same_pass(vocab, ref_vocab)
        assert head.rows == [max(n_masked, min(min_rows, block.numel()))]
        assert torch.equal(head.seen[0][:n], logits.reshape(-1, logits.shape[-1])[(block == MASK).reshape(-1)])


def test_a_head_that_projects():
    # hidden states of another width than the vocabulary; integers, so that the product is exact in any order
    gen = torch.Generator().manual_seed(4)
    weight = torch.randint(-2, 3, (64, 16), generator=gen).float()
    for _ in range(100):
        block, _ = _random_case(gen)
        hidden = torch.randint(-3, 4, (*block.shape, 16), generator=gen).float()
        new, vocab, _, n = threshold_step_masked(block, hidden, _Head(weight), MASK, TAU)
        ref_new, ref_vocab, _ = threshold_step(block, hidden @ weight.T, MASK, TAU)
        assert torch.equal(new, ref_new) and n == int((block == MASK).sum())
        _same_pass(vocab, ref_vocab)


@pytest.mark.parametrize("error", [3e-7, -3e-7, 1e-6])
def test_the_exact_values_come_from_the_rows_of_the_right_positions(monkeypatch, error):
    # positions near a decision are computed again from their logits: with the logits of the masked positions
    # only, the row of a position is found through its place among the masked ones
    real = block_stats.vocab_pass_masked

    def perturbed(masked, data, index):
        masked, flat, big, s, t, arg = real(masked, data, index)
        sign = torch.where(torch.arange(s.numel()) % 2 == 0, 1.0, -1.0)
        return masked, flat, big, s * (1.0 + error * sign), t, arg

    monkeypatch.setattr(fused_step, "vocab_pass_masked", perturbed)
    gen = torch.Generator().manual_seed(1)
    for trial in range(200):
        if trial % 2:
            block, logits, needed = _near_case(gen)
            new, _, overflow, _ = threshold_step_masked(block, logits, _Head(), MASK, TAU, exact_rows=needed)
        else:
            block, logits = _random_case(gen)
            new, _, overflow, _ = threshold_step_masked(block, logits, _Head(), MASK, TAU)
        assert torch.equal(new, _reference(block, logits)), trial
        assert not bool(overflow)


def test_a_forward_without_masks_does_not_call_the_head():
    gen = torch.Generator().manual_seed(2)
    block, logits = _random_case(gen)
    block[block == MASK] = 7
    head = _Head()
    new, vocab, overflow, n = threshold_step_masked(block, logits, head, MASK, TAU)
    ref_new, ref_vocab, _ = threshold_step(block, logits, MASK, TAU)
    assert n == 0 and head.rows == [] and not bool(overflow)
    assert torch.equal(new, block) and torch.equal(new, ref_new)
    _same_pass(vocab, ref_vocab)
    acc_a, acc_b = BlockStatsAccumulator(8, "cpu"), BlockStatsAccumulator(8, "cpu")
    seq = torch.arange(block.shape[0])
    for acc, v in ((acc_a, vocab), (acc_b, ref_vocab)):     # the refresh forward counts as a step of the block
        acc.begin(seq)
        acc.on_pass(seq, v, (EOS,))
        acc.on_step_end(new, MASK)
    assert acc_a.collect(seq) == acc_b.collect(seq)
    assert [steps for steps, _ in acc_a.collect(seq)] == [1] * block.shape[0]


def test_rows_of_a_larger_bucket_are_not_read():
    # a decode graph is captured for a bucket of rows; the hidden states of its padded rows follow the real ones
    gen = torch.Generator().manual_seed(3)
    block, logits = _random_case(gen)
    padded = torch.cat([logits, torch.full((3, *logits.shape[1:]), 50.0)])
    head = _Head()
    new, _, _, n = threshold_step_masked(block, padded, head, MASK, TAU)
    assert torch.equal(new, threshold_step(block, logits, MASK, TAU)[0])
    assert head.rows == [n] and float(head.seen[0].max()) < 50.0
    flat = padded.reshape(-1, padded.shape[-1])              # hidden states that arrive flattened
    assert torch.equal(threshold_step_masked(block, flat, _Head(), MASK, TAU)[0], new)


def test_masked_logits_stand_in_for_the_block():
    data = torch.arange(12.0).view(3, 4)
    index = torch.tensor([1, 4, 5])
    m = MaskedLogits(data, index, 7)
    assert torch.equal(m.index_select(0, torch.tensor([5, 1, 4])), data[[2, 0, 1]])
    cols = m.index_select(1, torch.tensor([3, 0]))
    assert cols.shape == (7, 2) and torch.equal(cols[index], data[:, [3, 0]])
    assert float(cols[[0, 2, 3, 6]].abs().sum()) == 0.0
    empty = MaskedLogits(torch.zeros(0, 1), torch.zeros(0, dtype=torch.long), 7)
    assert float(empty.index_select(1, torch.tensor([150000])).abs().sum()) == 0.0


# ------------------------------------------------------------------------------------------- CUDA: the kernel

cuda = pytest.mark.skipif(not torch.cuda.is_available() or block_stats.triton is None, reason="needs CUDA and Triton")
V = 157184


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kernel_on_the_masked_rows_gives_the_block_result(dtype):
    from test_fused_step import _gpu_logits

    for seed in range(4):
        rows, length = 4, 64
        logits = _gpu_logits(rows, length, dtype, seed=20 + seed)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        block = torch.randint(5, 1000, (rows, length), device="cuda", generator=gen)
        block[torch.rand(rows, length, device="cuda", generator=gen) < (0.05, 0.5, 0.9, 1.0)[seed]] = 156895
        calls = []

        def head(hidden):
            calls.append(hidden.shape[0])
            return hidden

        new, vocab, overflow, n = threshold_step_masked(block, logits, head, 156895, TAU)
        ref_new, ref_vocab, ref_overflow = threshold_step(block, logits, 156895, TAU)
        assert torch.equal(new, ref_new) and bool(overflow) == bool(ref_overflow), seed
        _same_pass(vocab, ref_vocab)                        # the kernel reads a row the same way wherever it lies
        for x, y in zip(stats_from_pass(*vocab, (156892,)), stats_from_pass(*ref_vocab, (156892,))):
            assert torch.equal(x, y)
        assert calls == [n] and n == int((block == 156895).sum())


@cuda
def test_the_masked_step_waits_for_the_device_once():
    # the number of masked positions is the shape of the head's product: one read per step, and no other
    from test_fused_step import _gpu_logits

    rows, length = 4, 64
    logits = _gpu_logits(rows, length, torch.bfloat16, seed=3)
    block = torch.full((rows, length), 156895, device="cuda")
    block[:, 40:] = 5
    acc = BlockStatsAccumulator(8, "cuda")
    seq = torch.arange(rows, device="cuda")
    after, vocab, _, _ = threshold_step_masked(block, logits, lambda h: h, 156895, TAU)    # warm up
    acc.on_pass(seq, vocab, (156892,))
    masked = block == 156895
    index = masked.reshape(-1).nonzero().squeeze(1)
    data = logits.reshape(-1, V).index_select(0, index)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:                                                    # everything after the read of the masked positions
        acc.begin(seq)
        after, vocab, overflow = fused_step._decide(block, block_stats.vocab_pass_masked(masked, data, index),
                                                    156895, TAU, fused_step.EXACT_ROWS, fused_step.EPS)
        acc.on_pass(seq, vocab, (156892,))
        acc.on_step_end(after, 156895)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert int((after != block).sum()) >= rows


# --- a count known one forward ahead ----------------------------------------------------------

def test_masked_positions_are_nonzeros_without_a_host_read():
    gen = torch.Generator().manual_seed(11)
    for shape in ((1, 1), (1, 32), (3, 32), (8, 64), (37, 64)):
        for p in (0.0, 0.1, 0.47, 0.9, 1.0):
            masked = torch.rand(shape, generator=gen) < p
            ref = masked.reshape(-1).nonzero().squeeze(1)
            assert torch.equal(fused_step.masked_positions(masked, int(ref.numel())), ref), (shape, p)


@pytest.mark.parametrize("min_rows", [2, 16])
def test_a_known_count_gives_the_same_step_bit_for_bit(min_rows):
    gen = torch.Generator().manual_seed(12)
    for trial in range(200):
        block, logits = _random_case(gen)
        n = int((block == MASK).sum())
        seen, known = _Head(), _Head()
        ref = threshold_step_masked(block, logits, seen, MASK, TAU, min_rows=min_rows)
        check = torch.zeros((), dtype=torch.long)
        out = threshold_step_masked(block, logits, known, MASK, TAU, min_rows=min_rows, n=n, mismatch=check)
        assert torch.equal(out[0], ref[0]) and bool(out[2]) == bool(ref[2]) and out[3] == ref[3] == n, trial
        _same_pass(out[1], ref[1])
        assert known.rows == seen.rows and all(torch.equal(a, b) for a, b in zip(known.seen, seen.seen))
        assert int(check) == 0


def test_a_wrong_count_is_flagged():
    gen = torch.Generator().manual_seed(13)
    block, logits = _random_case(gen)
    n = int((block == MASK).sum())
    check = torch.zeros((), dtype=torch.long)
    for wrong in (n + 1, max(n - 1, 0) if n else 1):
        threshold_step_masked(block, logits, _Head(), MASK, TAU, n=wrong, mismatch=check)
    assert int(check) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_known_count_needs_no_host_wait():
    gen = torch.Generator().manual_seed(14)
    block, logits = _random_case(gen)
    block, logits = block.cuda(), logits.cuda()
    n = int((block == MASK).sum())
    check = torch.zeros((), dtype=torch.long, device="cuda")
    head = lambda h: h                                      # noqa: E731
    threshold_step_masked(block, logits, head, MASK, TAU, n=n, mismatch=check)     # warm the kernels
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        threshold_step_masked(block, logits, head, MASK, TAU, n=n, mismatch=check)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    with pytest.raises(RuntimeError):                       # the path without the count waits for the host
        torch.cuda.set_sync_debug_mode("error")
        try:
            threshold_step_masked(block, logits, head, MASK, TAU)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    assert int(check) == 0
