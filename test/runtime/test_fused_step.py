"""The threshold decoder's step from one read of the logits (``decoders/llada/fused_step.py``).

``threshold_step`` must make the commits of ``ThresholdParallelDecoder.batch_decode`` exactly, although its
confidences come from another summation: positions near a decision are computed again by the reference
expression. The CPU tests use the torch form of the pass, perturb its confidences by more than the kernel's
error, and put confidences on the decision values on purpose. The CUDA tests (they run with the GPU jobs)
check the Triton kernel itself at the model's vocabulary size."""

import pytest
import torch

from fluxserve.backend.execution.decoders.llada import fused_step
from fluxserve.backend.execution.decoders.llada.fused_step import EPS, threshold_step
from fluxserve.backend.execution.decoders.llada.threshold import ThresholdParallelDecoder
from fluxserve.backend.metrics import block_stats
from fluxserve.backend.metrics.block_stats import BlockStatsAccumulator, stats_from_pass, step_stats_torch, vocab_pass

MASK, EOS, TAU = 60, 2, 0.95


class _Tokens:
    def __init__(self, data):
        self.data = data


def _reference(block, logits, threshold=TAU):
    dec = ThresholdParallelDecoder(temperature=0, threshold=threshold, mask_id=MASK, eos_id=EOS)
    x = _Tokens(block.clone())
    dec.batch_decode(logits.float(), torch.zeros(block.shape[0], dtype=torch.long, device=block.device), x,
                     block.shape[1])
    return x.data


def _logit_for(conf, vocab):
    """The top logit that gives a top-1 probability of ``conf`` when the other vocab - 1 logits are 0."""
    return torch.log(torch.as_tensor(conf, dtype=torch.float64) / (1 - conf) * (vocab - 1)).float()


def _random_case(gen, rows=6, length=8, vocab=64, device="cpu"):
    logits = torch.randn(rows, length, vocab, generator=gen) * torch.rand(rows, length, 1, generator=gen) * 7
    block = torch.randint(3, 50, (rows, length), generator=gen)
    block[torch.rand(rows, length, generator=gen) < 0.6] = MASK
    return block.to(device), logits.to(device)


def _near_case(gen, rows=6, length=8, vocab=64):
    """A block whose confidences sit on the decision values, and how many positions the step has to compute
    again for it. Row 0: one position far above the threshold, so the level is the threshold, and five within
    a few 1e-7 of it. Row 1: nothing reaches the threshold, so the level is the best confidence minus 1e-5,
    and four positions lie within a few 1e-7 of that. The other rows are far from any decision."""
    block = torch.full((rows, length), MASK)
    block[:, 0] = 7                                    # one committed position per row
    conf = 0.2 + 0.6 * torch.rand(rows, length, generator=gen, dtype=torch.float64)
    conf[2:] += torch.arange(length) * 1e-3           # distinct, and nowhere near a level
    conf[0, 1] = 0.99
    conf[0, 2:7] = TAU + (torch.rand(5, generator=gen, dtype=torch.float64) - 0.5) * 6e-7
    conf[0, 7] = 0.5
    best = 0.3 + 0.5 * float(torch.rand((), generator=gen))
    conf[1, 1] = best
    conf[1, 2:6] = best - 1e-5 + (torch.rand(4, generator=gen, dtype=torch.float64) - 0.5) * 6e-7
    conf[1, 6:] = 0.1
    logits = torch.zeros(rows, length, vocab)
    for r in range(rows):
        for j in range(length):
            logits[r, j, 10 + (r + j) % 40] = _logit_for(float(conf[r, j]), vocab)
    return block, logits, (5 + 1) + (4 + 1)            # the near positions and each row's candidates for the best


def test_matches_the_decoder_on_random_blocks():
    gen = torch.Generator().manual_seed(0)
    for _ in range(300):
        block, logits = _random_case(gen)
        new, _, overflow = threshold_step(block, logits, MASK, TAU)
        assert torch.equal(new, _reference(block, logits)) and not bool(overflow)


def test_special_rows():
    vocab = 64
    logits = torch.zeros(5, 8, vocab)
    block = torch.full((5, 8), MASK)
    block[0] = 5                                       # no mask at all: nothing changes
    logits[1, :, 11] = 12.0                            # every position far above the threshold: all commit
    logits[2, :, 11] = _logit_for(0.5, vocab)          # identical confidences below it: all within 1e-5 of the best
    logits[3, :, MASK] = 9.0                           # the mask token is predicted: the position stays masked
    logits[3, 2, 11] = 9.5
    logits[3, 2, MASK] = 0.0
    logits[4, 3, 20] = 3.0                             # two equal maxima in one position: the first index wins
    logits[4, 3, 30] = 3.0
    new, _, overflow = threshold_step(block, logits, MASK, TAU)
    assert torch.equal(new, _reference(block, logits)) and not bool(overflow)
    assert new[0].tolist() == [5] * 8 and new[1].tolist() == [11] * 8 and new[2].tolist() == [11] * 8
    assert new[3].tolist() == [MASK, MASK, 11] + [MASK] * 5
    assert new[4, 3] in (MASK, 20)                     # never 30


@pytest.mark.parametrize("error", [0.0, 3e-7, -3e-7, 1e-6])
def test_decisions_survive_an_error_in_the_confidences(monkeypatch, error):
    # The kernel's confidences differ from torch.softmax's by about 1e-7 relative. Give the pass a larger
    # error, alternating in sign over the positions, on blocks built to sit on the decision values.
    real = block_stats.vocab_pass

    def perturbed(block, logits, mask_id):
        masked, flat, big, s, t, arg = real(block, logits, mask_id)
        sign = torch.where(torch.arange(s.numel()) % 2 == 0, 1.0, -1.0)
        return masked, flat, big, s * (1.0 + error * sign), t, arg

    monkeypatch.setattr(fused_step, "vocab_pass", perturbed)
    gen = torch.Generator().manual_seed(1)
    for trial in range(200):
        if trial % 2:
            block, logits, needed = _near_case(gen)
            new, _, overflow = threshold_step(block, logits, MASK, TAU, exact_rows=needed)   # no row to spare
        else:
            block, logits = _random_case(gen)
            new, _, overflow = threshold_step(block, logits, MASK, TAU)
        assert torch.equal(new, _reference(block, logits)), trial
        assert not bool(overflow)
    assert 1e-6 < EPS / 2                              # the largest error tried here is inside the guarantee


def test_near_positions_need_the_exact_values():
    # the same blocks without recomputation: the perturbed confidences alone decide differently somewhere,
    # i.e. the cases above do exercise the exact path
    gen = torch.Generator().manual_seed(1)
    differs = 0
    for _ in range(100):
        block, logits, _ = _near_case(gen)
        masked, flat, big, s, t, arg = vocab_pass(block, logits, MASK)
        sign = torch.where(torch.arange(s.numel()) % 2 == 0, 1.0, -1.0)
        conf = (1.0 / (s * (1.0 + 3e-7 * sign)).clamp_min(1e-30)).view(block.shape)
        x0 = arg.view(block.shape)
        live = masked & (x0 != MASK)
        confidence = torch.where(live, conf, torch.full_like(conf, float("-inf")))
        level = (confidence.max(dim=1).values - 1e-5).clamp(-1000, TAU)
        naive = torch.where((confidence >= level[:, None]) & masked, x0, block)
        differs += int(not torch.equal(naive, _reference(block, logits)))
    assert differs > 20


def test_overflow_is_reported_and_the_step_stays_a_decode():
    gen = torch.Generator().manual_seed(2)
    block, logits, needed = _near_case(gen, rows=8)
    new, _, overflow = threshold_step(block, logits, MASK, TAU, exact_rows=needed - 1)
    assert bool(overflow)
    assert not bool(threshold_step(block, logits, MASK, TAU, exact_rows=needed)[2])
    changed = new != block
    assert bool((block[changed] == MASK).all())        # only masked positions were written
    assert bool((new[changed] == logits.argmax(-1)[changed]).all())


def test_statistics_from_the_pass_match_the_reference_statistics():
    gen = torch.Generator().manual_seed(3)
    block, logits = _random_case(gen, rows=5, length=16, vocab=128)
    n_ref, ref = step_stats_torch(block, logits, MASK, (EOS, 5))
    n, stats = stats_from_pass(*vocab_pass(block, logits, MASK), (EOS, 5))
    assert torch.equal(n, n_ref)
    assert torch.allclose(stats, ref, rtol=1e-4, atol=1e-5)
    acc_a, acc_b = BlockStatsAccumulator(8, "cpu"), BlockStatsAccumulator(8, "cpu")
    seq = torch.tensor([0, 2, 3, 5, 7])
    for acc in (acc_a, acc_b):
        acc.begin(seq)
    after, vocab, _ = threshold_step(block, logits, MASK, TAU)
    acc_a.on_pass(seq, vocab, (EOS, 5))
    acc_b.on_logits(seq, block, logits, MASK, (EOS, 5))
    for acc in (acc_a, acc_b):
        acc.on_step_end(after, MASK)
    for (steps_a, fa), (steps_b, fb) in zip(acc_a.collect(seq), acc_b.collect(seq)):
        assert steps_a == steps_b == 1 and fa == pytest.approx(fb, rel=1e-4, abs=1e-5)


# ------------------------------------------------------------------------------------------- CUDA: the kernel

cuda = pytest.mark.skipif(not torch.cuda.is_available() or block_stats.triton is None, reason="needs CUDA and Triton")
V = 157184


def _gpu_logits(rows, length, dtype, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(rows, length, V, device="cuda", generator=gen) * 3
    top = torch.randint(0, V, (rows, length, 1), device="cuda", generator=gen)
    boost = torch.rand(rows, length, 1, device="cuda", generator=gen) * 22        # confidences from ~0 to ~1
    logits.scatter_add_(2, top, boost)
    return logits.to(dtype)


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kernel_token_and_confidence(dtype):
    rows, length = 4, 64
    logits = _gpu_logits(rows, length, dtype)
    block = torch.full((rows, length), 156895, device="cuda")
    block[:, 50:] = 5
    masked, flat, big, s, t, arg = vocab_pass(block, logits, 156895)
    lf = logits.float()
    ref_arg = lf.argmax(-1).reshape(-1)
    ref_conf = torch.softmax(lf, -1).reshape(-1, V).gather(1, ref_arg[:, None]).squeeze(1)
    m = masked.reshape(-1)
    assert torch.equal(arg[m], ref_arg[m])              # bf16 logits have ties: the first index, as argmax
    err = ((1.0 / s[m]) - ref_conf[m]).abs().max().item()
    assert err < EPS / 4, err                           # the guarantee of fused_step needs the error far below EPS / 2
    assert bool((s[~m] == 0).all()) and bool((arg[~m] == 0).all())
    # the same m, s and t as the statistics kernel: the request policy sees the features it saw before
    old = torch.zeros(rows * length, 3, dtype=torch.float32, device="cuda")
    block_stats._softmax_moments_kernel[(rows * length,)](
        flat, flat.stride(0), m.to(torch.int32), old, V, BLOCK_V=2048, num_warps=8)
    assert torch.equal(old, torch.stack((big, s, t), dim=1))


@cuda
def test_softmax_of_gathered_rows_is_the_softmax_of_the_block():
    # the exact path recomputes single positions; it must give the bits of the reference expression
    logits = _gpu_logits(2, 64, torch.float32, seed=1)
    full = torch.softmax(logits, -1).reshape(-1, V)
    pick = torch.tensor([0, 3, 17, 64, 100, 127], device="cuda")
    assert torch.equal(torch.softmax(logits.reshape(-1, V).index_select(0, pick), -1), full.index_select(0, pick))


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kernel_step_matches_the_decoder(dtype):
    for seed in range(6):
        rows, length = 4, 64
        logits = _gpu_logits(rows, length, dtype, seed=10 + seed)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        block = torch.randint(5, 1000, (rows, length), device="cuda", generator=gen)
        block[torch.rand(rows, length, device="cuda", generator=gen) < 0.5] = 156895
        if seed == 0:                                   # confidences on the threshold and on the best minus 1e-5
            logits = torch.zeros(rows, length, V, device="cuda")
            conf = torch.full((rows, length), TAU, dtype=torch.float64, device="cuda")
            conf += (torch.rand(rows, length, device="cuda", dtype=torch.float64, generator=gen) - 0.5) * 6e-7
            conf[1::2] = 0.6 - 1e-5 + (torch.rand(rows // 2, length, device="cuda", dtype=torch.float64, generator=gen) - 0.5) * 6e-7
            conf[1::2, 0] = 0.6
            logits[:, :, 4242] = torch.log(conf / (1 - conf) * (V - 1)).float()
            logits = logits.to(dtype)
        dec = ThresholdParallelDecoder(temperature=0, threshold=TAU, mask_id=156895, eos_id=156892)
        x = _Tokens(block.clone())
        dec.batch_decode(logits, torch.zeros(rows, dtype=torch.long, device="cuda"), x, length)
        new, _, overflow = threshold_step(block, logits, 156895, TAU, exact_rows=256 if seed == 0 else 16)
        assert torch.equal(new, x.data), seed
        assert not bool(overflow)


@cuda
def test_the_step_does_not_synchronize():
    rows, length = 4, 64
    logits = _gpu_logits(rows, length, torch.bfloat16, seed=3)
    block = torch.full((rows, length), 156895, device="cuda")
    acc = BlockStatsAccumulator(8, "cuda")
    seq = torch.arange(rows, device="cuda")
    after, vocab, _ = threshold_step(block, logits, 156895, TAU)        # warm up: compile, cached indices
    acc.on_pass(seq, vocab, (156892,))
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        acc.begin(seq)
        after, vocab, overflow = threshold_step(block, logits, 156895, TAU)
        acc.on_pass(seq, vocab, (156892,))
        acc.on_step_end(after, 156895)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert int((after != block).sum()) >= rows
