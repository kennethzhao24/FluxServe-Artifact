"""Diffusion-Gemma's sampler step from two reads of the head's output (``decoders/diffusion_gemma_fused.py``).

The kernel runs on the GPU, or on the CPU in Triton's interpreter (``TRITON_INTERPRET=1`` set before the first
import of Triton; the CPU check job does). It is checked position by position against a float64 reference that
draws the same Philox numbers (``philox_reference``), statistically (the samples follow the softmax, the renoise
tokens are uniform), for independence of the batch, and inside the decoder against the float32 reference step:
the deterministic parts (argmax, entropy, acceptance, self-conditioning, statistics) agree; the sampled tokens
are other random numbers by design."""

import os

import numpy as np
import pytest
import torch

from fluxserve.backend.execution.decoders import diffusion_gemma_fused as fused
from fluxserve.backend.execution.decoders.diffusion_gemma import (
    DiffusionGemmaDecoder,
    DiffusionGemmaSamplingConfig,
    select_rows,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
runs = pytest.mark.skipif(
    fused.triton is None or (DEVICE == "cpu" and os.environ.get("TRITON_INTERPRET") != "1"),
    reason="needs Triton on a GPU, or TRITON_INTERPRET=1",
)
# 0.999 quantiles of the chi-square distribution with 1 .. 15 degrees of freedom
CHI2_999 = [10.83, 13.82, 16.27, 18.47, 20.52, 22.46, 24.32, 26.12, 27.88, 29.59, 31.26, 32.91, 34.53, 36.12, 37.70]


def _case(rows=3, length=5, vocab=1000, seed=0):
    gen = torch.Generator().manual_seed(seed)
    logits = (torch.randn(rows, length, vocab, generator=gen) * 4).to(torch.bfloat16)
    temperature = 0.4 + 0.4 * torch.rand(rows, generator=gen)
    seeds = torch.randint(0, 2**62, (rows,), generator=gen, dtype=torch.int64)
    counters = torch.randint(0, 6, (rows,), generator=gen, dtype=torch.int32) * 256 + \
        torch.randint(0, 48, (rows,), generator=gen, dtype=torch.int32)
    return logits, temperature, seeds, counters


def _reference(logits, temperature, seeds, counters, softcap):
    """float64: the scaled logits, their argmax and softmax moments, the Gumbel-max sample and the renoise token."""
    rows, length, vocab = logits.shape
    l = logits.double()
    if softcap is not None:
        l = torch.tanh(l / softcap) * softcap
    x = l / temperature.double()[:, None, None]
    big = x.max(-1).values
    e = torch.exp(x - big[..., None])
    norm = e.sum(-1)
    p = e / norm[..., None]
    entropy = -(p * torch.log(p.clamp_min(1e-300))).sum(-1)
    sample = torch.empty(rows, length, dtype=torch.long)
    noise = torch.empty(rows, length, dtype=torch.long)
    for r in range(rows):
        for q in range(length):
            g = fused.gumbel_reference(int(seeds[r]), q, int(counters[r]), vocab)
            sample[r, q] = int(np.argmax(x[r, q].numpy() + g))
            noise[r, q] = fused.noise_reference(int(seeds[r]), q, int(counters[r]), vocab)
    return x.argmax(-1), sample, noise, big, norm, entropy, p


@runs
@pytest.mark.parametrize("softcap", [None, 30.0])
def test_the_pass_matches_the_float64_reference(softcap):
    logits, temperature, seeds, counters = _case()
    got = fused.gemma_sample_pass(logits.to(DEVICE), temperature.to(DEVICE), seeds.to(DEVICE),
                                  counters.to(DEVICE), softcap=softcap, block=256)   # 1000 = 3 full tiles + 232
    argmax, sample, noise, big, norm, entropy, probs = (t.cpu() for t in got)
    ref = _reference(logits, temperature, seeds, counters, softcap)
    assert torch.equal(argmax, ref[0])
    assert torch.equal(sample, ref[1])
    assert torch.equal(noise, ref[2])
    assert torch.allclose(big.double(), ref[3], rtol=1e-6, atol=1e-5)
    assert torch.allclose(norm.double(), ref[4], rtol=1e-5)
    assert torch.allclose(entropy.double(), ref[5], atol=1e-5)
    assert probs.dtype == torch.bfloat16
    assert torch.allclose(probs.double(), ref[6], rtol=1e-2, atol=1e-6)


@runs
def test_a_strided_vocabulary_slice_reads_the_same():
    logits, temperature, seeds, counters = _case(vocab=1000)
    padded = torch.zeros(*logits.shape[:2], 1024, dtype=logits.dtype)
    padded[..., :1000] = logits                      # the head's padded vocabulary, sliced as _get_logits does
    a = fused.gemma_sample_pass(padded[..., :1000].to(DEVICE), temperature.to(DEVICE), seeds.to(DEVICE),
                                counters.to(DEVICE), softcap=30.0, block=256)
    b = fused.gemma_sample_pass(logits.to(DEVICE), temperature.to(DEVICE), seeds.to(DEVICE),
                                counters.to(DEVICE), softcap=30.0, block=256)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


@runs
def test_a_rows_draws_do_not_depend_on_its_batch():
    logits, temperature, seeds, counters = _case(rows=4)
    together = fused.gemma_sample_pass(logits.to(DEVICE), temperature.to(DEVICE), seeds.to(DEVICE),
                                       counters.to(DEVICE), block=256)
    alone = fused.gemma_sample_pass(logits[2:3].to(DEVICE), temperature[2:3].to(DEVICE), seeds[2:3].to(DEVICE),
                                    counters[2:3].to(DEVICE), block=256)
    for x, y in zip(together, alone):
        assert torch.equal(x[2:3], y)


@runs
def test_samples_follow_the_softmax_and_renoise_tokens_are_uniform():
    vocab, length, steps = 16, 64, 40
    gen = torch.Generator().manual_seed(3)
    row = torch.randn(vocab, generator=gen) * 1.5
    logits = row.expand(1, length, vocab).contiguous()
    temperature = torch.tensor([0.7])
    seeds = torch.tensor([987654321987], dtype=torch.int64)
    samples, noises = [], []
    for step in range(steps):                        # 64 positions x 40 steps = 2560 draws of one distribution
        out = fused.gemma_sample_pass(logits.to(DEVICE), temperature.to(DEVICE), seeds.to(DEVICE),
                                      torch.tensor([step], dtype=torch.int32).to(DEVICE), block=16,
                                      write_probs=False)
        samples.append(out[1].cpu().flatten())
        noises.append(out[2].cpu().flatten())
    samples, noises = torch.cat(samples), torch.cat(noises)
    n = samples.numel()
    expected = torch.softmax(row.double() / 0.7, -1) * n
    observed = torch.bincount(samples, minlength=vocab).double()
    keep = expected >= 5                             # pool the rare tokens into one cell
    cells_obs = torch.cat((observed[keep], observed[~keep].sum().view(1)))
    cells_exp = torch.cat((expected[keep], expected[~keep].sum().view(1)))
    if cells_exp[-1] < 5:
        cells_obs, cells_exp = cells_obs[:-1], cells_exp[:-1]
    chi2 = float(((cells_obs - cells_exp) ** 2 / cells_exp).sum())
    assert chi2 < CHI2_999[len(cells_exp) - 2], (chi2, len(cells_exp))
    uniform = torch.bincount(noises, minlength=vocab).double()
    chi2_u = float(((uniform - n / vocab) ** 2 / (n / vocab)).sum())
    assert chi2_u < CHI2_999[vocab - 2], chi2_u


def _decoder(vocab=1000, canvas=8):
    return DiffusionGemmaDecoder(DiffusionGemmaSamplingConfig(
        canvas_length=canvas, max_denoising_steps=48, t_min=0.4, t_max=0.8, entropy_bound=0.1,
        confidence_threshold=0.005, stability_threshold=1, vocab_size=vocab, eos_ids=(1, 2), pad_id=0))


@runs
def test_the_fused_step_keeps_the_references_deterministic_parts():
    vocab, canvas, rows, hidden = 1000, 8, 3, 16
    dec = _decoder(vocab, canvas)
    gen = torch.Generator().manual_seed(5)
    # peaked logits: some positions certain (entropy near 0), so that the acceptance accepts and rejects
    logits = torch.randn(rows, canvas, vocab, generator=gen) * 2
    logits[:, :4, 7] += 25
    logits = logits.to(torch.bfloat16).to(DEVICE)
    weight = (torch.randn(vocab, hidden, generator=gen) * 0.1).to(torch.bfloat16).to(DEVICE)
    seeds = torch.tensor([11, 12, 13], dtype=torch.int64, device=DEVICE)
    gens = [torch.Generator(device=DEVICE).manual_seed(s) for s in (11, 12, 13)]
    ref_state = dec.new_batch_state(rows, torch.device(DEVICE), generators=gens)
    fus_state = select_rows(ref_state, [0, 1, 2])
    ref_done = dec.step_batch(logits, ref_state, weight, 0, vocab, 1.0, generators=gens, row_chunk=2,
                              stats=True, softcap=30.0)
    fus_done = dec.step_batch(logits, fus_state, weight, 0, vocab, 1.0, row_chunk=2, stats=True, softcap=30.0,
                              seeds=seeds, counters=fus_state.steps.to(torch.int32))
    assert torch.equal(ref_state.argmax_canvas, fus_state.argmax_canvas)
    assert torch.equal(ref_state.steps, fus_state.steps)
    assert torch.equal(ref_done, fus_done)
    assert torch.allclose(ref_state.soft_embeds.float(), fus_state.soft_embeds.float(), rtol=2e-2, atol=2e-3)
    assert torch.allclose(ref_state.last_stats[:, :6], fus_state.last_stats[:, :6], rtol=1e-4, atol=1e-5)
    assert torch.equal(ref_state.last_stats[:, 6], fus_state.last_stats[:, 6])   # the same positions accepted
    accepted = fus_state.last_stats[:, 6]
    assert bool(((accepted > 0) & (accepted < canvas)).any())                   # the case does exercise it
    # accepted positions carry the sample, the others a renoise token; both from the request's Philox stream
    out = fused.gemma_sample_pass(logits, dec.config.t_max * torch.ones(rows, device=DEVICE), seeds,
                                  torch.zeros(rows, dtype=torch.int32, device=DEVICE), softcap=30.0)
    sample, noise = out[1], out[2]
    assert bool(((fus_state.canvas == sample) | (fus_state.canvas == noise)).all())


def test_the_softcap_argument_equals_the_models_softcap():
    """Without the fused pass, step_batch(softcap=c) on the head's raw output is the model's softcapped step."""
    vocab, canvas, rows, hidden = 64, 8, 2, 4
    dec = _decoder(vocab, canvas)
    gen = torch.Generator().manual_seed(9)
    raw = (torch.randn(rows, canvas, vocab, generator=gen) * 20).to(torch.bfloat16)
    capped = torch.tanh(raw.float() / 30.0) * 30.0
    weight = torch.randn(vocab, hidden, generator=gen).to(torch.bfloat16)
    states = []
    for logits, cap in ((capped, None), (raw, 30.0)):
        gens = [torch.Generator().manual_seed(s) for s in (1, 2)]
        state = dec.new_batch_state(rows, torch.device("cpu"), generators=gens)
        dec.step_batch(logits, state, weight, 0, vocab, 1.0, generators=gens, row_chunk=1, softcap=cap)
        states.append(state)
    assert torch.equal(states[0].canvas, states[1].canvas)
    assert torch.equal(states[0].argmax_canvas, states[1].argmax_canvas)
    assert torch.equal(states[0].soft_embeds, states[1].soft_embeds)


def test_the_numpy_philox_is_tritons_generator():
    """Known outputs of tl.philox (checked in Triton's interpreter on 2026-10-19) for seed 123456789012, counters
    (c, 5, 7, 0): the reference the kernel tests compare with."""
    r = np.stack(fused.philox_reference(123456789012, np.arange(2, dtype=np.uint64), 5, 7, 0), axis=1).reshape(-1)
    assert r[:6].tolist() == [2136821009, 1554454660, 2551797509, 3702966537, 720091650, 2894639248]


def test_the_uniform_stays_inside_zero_one_in_float32():
    """The largest 32-bit draw gives a uniform below 1 (a uniform of 1.0 has noise +inf: the token would win whatever
    its logit); the smallest gives one above 0. With 24 bits instead of 23, 2^24 - 1 + 1/2 rounds to 2^24 in float32."""
    bits = np.array([0, 1 << 9, 0xFFFFFDFF, 0xFFFFFE00, 0xFFFFFFFF], dtype=np.uint64)
    u = fused.uniform_from_bits(bits)
    assert u.dtype == np.float32 and (u > 0).all() and (u < 1).all()
    assert np.isfinite(-np.log(-np.log(u.astype(np.float64)))).all()
    old = (np.float32(0xFFFFFF) + np.float32(0.5)) * np.float32(1.0 / 16777216.0)
    assert old == np.float32(1.0)                         # the 24-bit uniform of the largest draw


def test_the_renoise_draws_are_not_the_samples_draws():
    """At step 1 of canvas 0 the counters (token quad q, position p, 1, 0) of a sample and (position q, step p, 1, 0) of
    a renoise were one counter: the renoise token of position q at step p followed from the sample's draw of tokens
    4q..4q+3 at position p. With the stream in the counter's last word the two are unrelated."""
    vocab, seed = 1 << 18, 987654321
    same = shared = 0
    for p in range(1, 41):
        for q in range(0, 40, 4):
            sample_draw = int(fused.philox_reference(seed, q, p, 1, 0)[0])
            shared += ((sample_draw >> 8) * vocab) >> 24 == fused.noise_reference(seed, q, p, vocab)
            same += fused.philox_reference(seed, q, p, 0, 1)[0] == fused.philox_reference(seed, q, p, 1, 0)[0]
    assert shared == 0 and same == 0
