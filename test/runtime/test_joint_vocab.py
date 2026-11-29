"""--decode-fused-vocab: the editing decoders' steps from one read of the logits (joint_vocab.py).

The fused steps must take every decision the reference steps take (joint_threshold_graph_step for LLaDA2.1,
levenshtein_graph_step for LLaDA2.2), and give the block statistics that step_stats gives on the reference's logits.
The pass's confidences differ from torch.softmax in the last bits on the GPU; the tests make that difference large on
purpose (a perturbed pass and a wide EPS) so that the exact-confidence rounds are what keeps the decisions."""
import itertools
import os
import random
import subprocess
import sys
import textwrap

import pytest
import torch

from fluxserve.backend.execution.decoders.llada import joint_vocab
from fluxserve.backend.execution.decoders.llada.joint_threshold import (JointThresholdDecoder,
                                                                         joint_threshold_graph_step)
from fluxserve.backend.execution.decoders.llada.joint_vocab import (joint_threshold_graph_step_fused,
                                                                    joint_vocab_torch, levenshtein_graph_step_fused)
from fluxserve.backend.execution.decoders.llada.levenshtein import LevenshteinJointDecoder, levenshtein_graph_step
from fluxserve.backend.metrics.block_stats import step_stats_torch

VOCAB, MASK, EOS, DEL, SPL = 40, 12, 13, 14, 15


def _logits(gen, rows, length, vocab=VOCAB, ties=True):
    x = torch.randn(rows, length, vocab, generator=gen) * 3
    if ties:                                        # equal maxima and equal runners-up, to test the tie order
        x[0, 0, 5] = x[0, 0, 9] = x[0, 0].max() + 1
        x[0, 1, 2] = x[0, 1, 30] = x[0, 1].max() + 1
        x[0, 1, 7] = x[0, 1, 31] = x[0, 1, 2] - 0.5
    return x


def _perturbed(scale):
    """A pass whose normalizer is off by up to ``scale`` (relative): a stand-in for the kernel's other summation
    order, made large so that a decision near a boundary would flip without the exact rounds."""
    def run(flat, active, mask_id):
        big, s, t, top = joint_vocab_torch(flat, active, mask_id)
        gen = torch.Generator().manual_seed(7)
        noise = (torch.rand(s.shape, generator=gen) * 2 - 1) * scale
        return big, s * (1 + noise), t, top
    return run


# ------------------------------------------------------------------------------------------------ the pass


def test_the_pass_gives_what_the_reference_reads():
    gen = torch.Generator().manual_seed(0)
    flat = _logits(gen, 2, 8).reshape(16, VOCAB)
    active = torch.ones(16, dtype=torch.bool)
    active[3] = False
    big, s, t, top = joint_vocab_torch(flat, active, MASK)
    ref = flat.clone()
    ref[:, MASK] = float("-inf")
    x0 = ref.argmax(dim=-1)
    p = torch.softmax(ref, dim=-1).gather(1, x0[:, None]).squeeze(1)
    second = ref.clone().scatter(1, x0[:, None], float("-inf")).argmax(dim=-1)
    no_edit = ref.clone()
    no_edit[:, [DEL, SPL]] = float("-inf")
    keep = active
    assert torch.equal(top[keep, 0], x0[keep])
    assert torch.equal(top[keep, 1], second[keep])
    assert torch.allclose((1 / s)[keep], p[keep], rtol=1e-6)
    assert top[0, 0] == 5 and top[0, 1] == 9            # ties: the first index first
    assert top[1, :3].tolist() == [2, 30, 7]
    assert torch.isinf(big[3]) and s[3] == 0 and top[3].tolist() == [0, 0, 0]
    # alt_x0 from the top three equals the argmax without DELETE and SPLIT
    forced = ref.clone()
    forced[:, DEL] = forced[:, :].max(dim=-1).values + 2
    forced[:, SPL] = forced[:, DEL] - 1
    _, _, _, ftop = joint_vocab_torch(forced, torch.ones(16, dtype=torch.bool), MASK)
    alt = torch.where((ftop[:, 0] != DEL) & (ftop[:, 0] != SPL), ftop[:, 0],
                      torch.where((ftop[:, 1] != DEL) & (ftop[:, 1] != SPL), ftop[:, 1], ftop[:, 2]))
    want = forced.clone()
    want[:, [DEL, SPL]] = float("-inf")
    assert torch.equal(alt, want.argmax(dim=-1))


_INTERPRETER = textwrap.dedent("""
    import os, torch
    os.environ["TRITON_INTERPRET"] = "1"
    from fluxserve.backend.execution.decoders.llada import joint_vocab as jv
    torch.manual_seed(0)
    n, V = 7, 300
    flat = torch.randn(n, V) * 3
    flat[0, 17] = flat[0, 200] = flat[0].max() + 1          # a tie across lanes
    flat[1, 5] = flat[1, 69] = flat[1].max() + 1            # a tie within one lane (64 lanes)
    flat[2, 12] = flat[2].max() + 5                          # the mask column holds the maximum: skipped
    active = torch.tensor([1, 1, 1, 0, 1, 1, 1], dtype=torch.int32)
    out = torch.zeros(n, 3)
    top = torch.zeros(n, 3, dtype=torch.int32)
    jv._joint_vocab_kernel[(n,)](flat, flat.stride(0), active, out, top, V, 12, BLOCK_V=64)
    big, s, t, ref_top = jv.joint_vocab_torch(flat, active.bool(), 12)
    keep = active.bool()
    assert torch.equal(top.long()[keep], ref_top[keep]), (top, ref_top)
    assert torch.allclose(out[keep, 0], big[keep]) and torch.allclose(out[keep, 1], s[keep], rtol=1e-5)
    assert torch.allclose(out[keep, 2], t[keep], rtol=1e-4, atol=1e-4)
    assert out[3, 1] == 0 and torch.isinf(out[3, 0])
    print("INTERPRETER OK")
""")


def test_the_kernel_matches_the_torch_pass_in_the_interpreter():
    triton = pytest.importorskip("triton")
    del triton
    env = dict(os.environ, TRITON_INTERPRET="1")
    done = subprocess.run([sys.executable, "-c", _INTERPRETER], capture_output=True, text=True, env=env, timeout=600)
    if "INTERPRETER OK" not in done.stdout and ("interpret" in done.stderr.lower() and "not" in done.stderr.lower()):
        pytest.skip(f"this Triton has no interpreter for the kernel: {done.stderr[-300:]}")
    if "INTERPRETER OK" not in done.stdout and "only 0-dimensional arrays can be converted" in done.stderr:
        # NumPy >= 2.5 refuses int() of a one-element array, which the interpreter of Triton 3.6 calls for a loop bound
        # computed from the program id (the container's Triton and NumPy); the CUDA tests below check the compiled kernel there
        pytest.skip("this Triton interpreter cannot take a runtime loop bound under this NumPy")
    assert "INTERPRETER OK" in done.stdout, done.stderr[-2000:]


# ------------------------------------------------------------------------------------------- LLaDA2.1


def _joint_case(seed, rows=4, length=8):
    gen = torch.Generator().manual_seed(seed)
    logits = _logits(gen, rows, length)
    block = torch.randint(0, VOCAB, (rows, length), generator=gen)
    block[block == MASK] = 0
    block = torch.where(torch.rand(rows, length, generator=gen) < 0.5, torch.full_like(block, MASK), block)
    block[2] = MASK                                  # a row of masks only
    block[3] = torch.where(block[3] == MASK, 1, block[3])    # a row without masks
    prompt = torch.zeros(rows, length, dtype=torch.bool)
    prompt[1, :3] = True
    block[1, :3] = torch.tensor([3, 4, 6])
    allow = torch.tensor([True, True, False, True])
    return logits, block, prompt, allow


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("perturb", [0.0, 0.01])
def test_joint_threshold_fused_takes_the_reference_decisions(seed, perturb, monkeypatch):
    logits, block, prompt, allow = _joint_case(seed)
    # thresholds inside the confidences' range, so that many positions are near them
    conf = torch.softmax(logits.masked_fill(torch.arange(VOCAB) == MASK, float("-inf")), dim=-1).max(dim=-1).values
    threshold, editing = float(conf.median()), float(conf.quantile(0.3))
    want = joint_threshold_graph_step(logits.clone(), block, MASK, threshold, editing, prompt, allow)
    if perturb:
        monkeypatch.setattr(joint_vocab, "joint_vocab_pass", _perturbed(perturb))
    eos = torch.tensor([EOS])
    got = joint_threshold_graph_step_fused(logits.clone(), block, MASK, threshold, editing, prompt, allow, eos,
                                           exact_rows=10_000, eps=0.05 if perturb else joint_vocab.EPS)
    for g, w in zip(got[:4], want, strict=True):
        assert torch.equal(g, w)
    assert not got[4]["_overflow"].any()
    # the block statistics are step_stats' on the reference's logits (the mask column at -inf)
    mutated = logits.clone()
    mutated[..., MASK] = float("-inf")
    n_ref, stats_ref = step_stats_torch(block, mutated, MASK, [EOS])
    assert torch.equal(got[4]["_block_stats_n"], n_ref)
    if not perturb:
        assert torch.allclose(got[4]["_block_stats"], stats_ref, rtol=1e-4, atol=1e-5)   # float32 order


def test_joint_threshold_fused_counts_the_positions_it_could_not_check(monkeypatch):
    logits, block, prompt, allow = _joint_case(0)
    monkeypatch.setattr(joint_vocab, "joint_vocab_pass", _perturbed(0.01))
    got = joint_threshold_graph_step_fused(logits, block, MASK, 0.5, 0.3, prompt, allow, torch.tensor([EOS]),
                                           exact_rows=0, eps=1.0)
    assert got[4]["_overflow"].all()


def test_the_joint_decoder_takes_the_fused_step_when_asked():
    logits, block, prompt, allow = _joint_case(1)
    decoder = JointThresholdDecoder(threshold=0.7, editing_threshold=0.5, mask_id=MASK, eos_id=EOS)
    ref = decoder.graph_step(logits.clone(), block, prompt, allow)
    assert len(ref) == 4
    decoder.fused_vocab = True
    got = decoder.graph_step(logits.clone(), block, prompt, allow)
    assert len(got) == 5 and "_block_stats" in got[4]
    for g, w in zip(got[:4], ref, strict=True):
        assert torch.equal(g, w)


# ------------------------------------------------------------------------------------------- LLaDA2.2


def _decoder(**kw):
    args = dict(threshold=0.5, editing_threshold=0.3, temperature=0, mask_id=MASK, eos_id=EOS, delete_token_id=DEL,
                split_token_id=SPL, steps=4, max_post_steps=3, max_steps_per_block=6)
    args.update(kw)
    return LevenshteinJointDecoder(**args)


def _step_args(decoder):
    return dict(mask_id=decoder.mask_id, delete_token_id=decoder.delete_token_id,
                split_token_id=decoder.split_token_id, threshold=decoder.threshold,
                editing_threshold=decoder.editing_threshold, steps=decoder.steps,
                max_post_steps=decoder.max_post_steps, max_steps_per_block=decoder.max_steps_per_block)


_STATE = ("is_original_mask", "step_id", "post_steps", "finalized", "block_result", "history_append", "seen_count",
          "initial_mask_count")


def _run_both(decoder, logits, block, prompt, inputs, perturb, monkeypatch, eps, exact_rows=10_000):
    want = levenshtein_graph_step(logits.clone(), block, prompt, **_step_args(decoder),
                                  **{k: v.clone() for k, v in inputs.items()})
    with monkeypatch.context() as m:
        if perturb:
            m.setattr(joint_vocab, "joint_vocab_pass", _perturbed(perturb))
        got = levenshtein_graph_step_fused(logits.clone(), block, prompt, **_step_args(decoder),
                                           eos_index=torch.tensor([EOS]), exact_rows=exact_rows, eps=eps,
                                           **{k: v.clone() for k, v in inputs.items()})
    return got, want


def _check(got, want):
    assert torch.equal(got[0], want[0])
    for g, w in zip(got[2], want[2], strict=True):
        assert torch.equal(g, w)
    for field in _STATE:
        assert torch.equal(got[1][field], want[1][field]), field
    assert not got[1]["_overflow"].any()


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("perturb", [0.0, 0.01])
@pytest.mark.parametrize("post", [3, 0])
def test_levenshtein_fused_takes_the_reference_decisions_over_a_block(seed, perturb, post, monkeypatch):
    """Several iterations of a block, the row state carried as the runner carries it."""
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    decoder = _decoder(max_post_steps=post)
    rows, length = 3, 8
    state = decoder.make_row_state(rows, length, "cpu")
    seq_ids, starts = torch.arange(rows), torch.zeros(rows, dtype=torch.long)
    prompt = torch.zeros(rows, length, dtype=torch.bool)
    prompt[1, :2] = True
    block = torch.full((rows, length), MASK)
    block[1, :2] = torch.tensor([3, 4])
    for it in range(8):
        logits = _logits(gen, rows, length, ties=it == 0)
        if rng.random() < 0.5:                       # the edit tokens at the top of some positions
            pos = rng.randrange(length)
            logits[rng.randrange(rows), pos, DEL] = 9.0
            logits[rng.randrange(rows), pos, SPL] = 8.5
        inputs = decoder.graph_inputs(state, seq_ids, starts, block, length)
        got, want = _run_both(decoder, logits, block, prompt, inputs, perturb, monkeypatch,
                              eps=0.05 if perturb else joint_vocab.EPS)
        _check(got, want)
        decoder.commit_row_state(state, seq_ids, want[1])
        block = want[0]


@pytest.mark.parametrize("perturb", [0.0, 0.01])
def test_levenshtein_fused_escape_matches(perturb, monkeypatch):
    """The anti-loop escape: the block after the writes repeats a state already seen."""
    decoder = _decoder()
    rows, length = 2, 6
    state = decoder.make_row_state(rows, length, "cpu")
    ids, starts = torch.arange(rows), torch.zeros(rows, dtype=torch.long)
    masks = torch.full((rows, length), MASK)
    decoder.graph_inputs(state, ids, starts, masks, length)
    block = torch.ones((rows, length), dtype=torch.long)
    logits = torch.full((rows, length, VOCAB), -4.0)
    logits[..., 0] = 6.0                             # every position wants token 0: the block becomes all zeros ...
    logits[..., 2] = 5.0
    logits[0, :, 0] += torch.tensor([0.0, 1e-3, 2e-3, 0.0, 3e-3, 1e-3])   # near-equal confidences in row 0
    state.seen_blocks[:, 0] = 0                      # ... which was seen: the escape must resample
    state.seen_count[:] = 1
    inputs = {name: getattr(state, name)[ids] for name in ("is_original_mask", "initial_mask_count", "step_id",
                                                           "post_steps", "finalized", "seen_blocks", "seen_count")}
    got, want = _run_both(decoder, logits, block, torch.zeros_like(block, dtype=torch.bool), inputs, perturb,
                          monkeypatch, eps=0.05 if perturb else joint_vocab.EPS)
    _check(got, want)
    assert not torch.equal(want[0][0], torch.zeros(length, dtype=torch.long))     # the escape did resample


def test_levenshtein_decoder_takes_the_fused_step_when_asked():
    decoder = _decoder()
    rows, length = 2, 6
    state = decoder.make_row_state(rows, length, "cpu")
    ids, starts = torch.arange(rows), torch.zeros(rows, dtype=torch.long)
    block = torch.full((rows, length), MASK)
    gen = torch.Generator().manual_seed(3)
    logits = _logits(gen, rows, length)
    prompt = torch.zeros(rows, length, dtype=torch.bool)
    allow = torch.ones(rows, dtype=torch.bool)
    inputs = decoder.graph_inputs(state, ids, starts, block, length)
    ref = decoder.graph_step(logits.clone(), block, prompt, allow, **inputs)
    decoder.fused_vocab = True
    got = decoder.graph_step(logits.clone(), block, prompt, allow, **inputs)
    for g, w in zip(got[:4], ref[:4], strict=True):
        assert torch.equal(g, w)
    assert set(ref[4]) < set(got[4]) and {"_overflow", "_block_stats_n", "_block_stats"} <= set(got[4])
    for name, value in ref[4].items():
        assert torch.equal(got[4][name], value), name


def test_padding_rows_are_not_read():
    """A finalized row (padding rows are finalized) gives no statistics and its positions are not read."""
    decoder = _decoder()
    rows, length = 2, 4
    state = decoder.make_row_state(rows, length, "cpu")
    ids, starts = torch.arange(rows), torch.zeros(rows, dtype=torch.long)
    block = torch.full((rows, length), MASK)
    inputs = decoder.graph_inputs(state, ids, starts, block, length)
    inputs["finalized"] = torch.tensor([False, True])
    seen = []

    def spy(flat, active, mask_id):
        seen.append(active.clone())
        return joint_vocab_torch(flat, active, mask_id)

    gen = torch.Generator().manual_seed(4)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(joint_vocab, "joint_vocab_pass", spy)
        got = levenshtein_graph_step_fused(_logits(gen, rows, length, ties=False), block,
                                           torch.zeros_like(block, dtype=torch.bool), **_step_args(decoder),
                                           eos_index=torch.tensor([EOS]), **inputs)
    assert seen[0].view(rows, length)[1].sum() == 0
    assert got[1]["_block_stats_n"].tolist() == [length, 0]
    assert torch.isfinite(got[1]["_block_stats"]).all()


def test_a_prompt_position_holding_the_mask_token_is_not_counted():
    """A prompt that quotes the mask token: the position is not decoded and its logits are not read, so the step's
    statistics leave it out (counted, it gave s = 0, lse = -inf and features of inf or NaN)."""
    decoder = _decoder()
    rows, length = 2, 4
    state = decoder.make_row_state(rows, length, "cpu")
    ids, starts = torch.arange(rows), torch.zeros(rows, dtype=torch.long)
    block = torch.full((rows, length), MASK)
    prompt = torch.zeros_like(block, dtype=torch.bool)
    prompt[0, :2] = True                                # row 0: a prompt of two tokens, the first the mask token
    block[0, 1] = 3
    inputs = decoder.graph_inputs(state, ids, starts, block, length)
    gen = torch.Generator().manual_seed(5)
    got = levenshtein_graph_step_fused(_logits(gen, rows, length, ties=False), block, prompt, **_step_args(decoder),
                                       eos_index=torch.tensor([EOS]), **inputs)
    assert got[1]["_block_stats_n"].tolist() == [length - 2, length]
    assert torch.isfinite(got[1]["_block_stats"]).all()


# --------------------------------------------------------------------------------------- runner and launcher


def test_the_runner_splits_the_extras_off_the_step():
    from fluxserve.backend.execution.runners.llada.fa4 import _take_vocab_extras

    rows = 3
    extras = {"_overflow": torch.zeros(rows, dtype=torch.bool), "_block_stats_n": torch.ones(rows, dtype=torch.long),
              "_block_stats": torch.zeros(rows, 6)}
    base = tuple(torch.zeros(rows) for _ in range(4))
    step, stats = _take_vocab_extras(base + (dict(extras),))
    assert len(step) == 4 and stats[0] is extras["_block_stats_n"]
    step, stats = _take_vocab_extras(base + (dict(extras, step_id=torch.zeros(rows)),))
    assert len(step) == 5 and set(step[4]) == {"step_id"}
    assert _take_vocab_extras(base)[1] is None and _take_vocab_extras(None) == (None, None)


def test_block_stats_take_the_steps_statistics():
    from fluxserve.backend.metrics.block_stats import BlockStatsAccumulator

    acc = BlockStatsAccumulator(4, "cpu")
    ids = torch.tensor([1, 2])
    acc.begin(ids)
    acc.on_stats(ids, torch.tensor([3, 0]), torch.tensor([[0.9, 0.8, 0.1, 0.2, 1.0, 1.5], [0.0] * 6]))
    acc.on_step_end(torch.full((2, 4), 0), mask_id=12)
    (steps, feats), (steps2, _) = acc.collect(ids)
    assert steps == 1 and steps2 == 1 and feats["conf_mean"] == pytest.approx(0.9)


def test_the_launcher_takes_the_flag():
    from fluxserve.cli import launch

    args = launch.build_parser().parse_args(["launch", "--model", "m", "--decode-fused-vocab"])
    assert args.decode_fused_vocab is True
    assert launch.build_parser().parse_args(["launch", "--model", "m"]).decode_fused_vocab is False


# --------------------------------------------------------------------------------------------- on the GPU

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernel needs CUDA")
REAL_V, REAL_MASK = 157_184, 156_895


@needs_cuda
def test_the_cuda_kernel_matches_the_torch_pass_at_the_real_vocabulary():
    gen = torch.Generator(device="cuda").manual_seed(0)
    flat = (torch.randn(96, REAL_V, device="cuda", generator=gen) * 3).to(torch.bfloat16)
    flat[0, 17] = flat[0, 70_000] = flat[0].max() + 1          # ties across lanes, and within a lane
    flat[1, 5] = flat[1, 5 + 2048] = flat[1].max() + 1
    flat[2, REAL_MASK] = flat[2].max() + 4                     # the mask column holds the maximum
    active = torch.ones(96, dtype=torch.bool, device="cuda")
    active[3::7] = False
    big, s, t, top = joint_vocab.joint_vocab_pass(flat, active, REAL_MASK)
    rbig, rs, rt, rtop = joint_vocab_torch(flat, active, REAL_MASK)
    assert torch.equal(top[active], rtop[active])
    assert torch.equal(big[active], rbig[active])
    assert torch.allclose(s[active], rs[active], rtol=2e-6)
    assert torch.allclose(t[active], rt[active], rtol=1e-4, atol=1e-3)
    assert (s[~active] == 0).all() and (top[~active] == 0).all()


@needs_cuda
@pytest.mark.parametrize("seed", range(3))
def test_the_cuda_steps_take_the_reference_decisions(seed):
    """At the real vocabulary, the Triton pass against torch.softmax on the GPU: the exact rounds keep every decision."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows, length = 6, 64
    logits = (torch.randn(rows, length, REAL_V, device="cuda", generator=gen) * 4).to(torch.bfloat16)
    block = torch.randint(0, 1000, (rows, length), device="cuda", generator=gen)
    block = torch.where(torch.rand(rows, length, device="cuda", generator=gen) < 0.6, REAL_MASK, block)
    prompt = torch.zeros(rows, length, dtype=torch.bool, device="cuda")
    prompt[0, :10] = True
    allow = torch.ones(rows, dtype=torch.bool, device="cuda")
    ref = logits.float()
    ref[..., REAL_MASK] = float("-inf")
    conf = torch.softmax(ref, dim=-1).max(dim=-1).values
    threshold, editing = float(conf.median()), float(conf.quantile(0.3))
    want = joint_threshold_graph_step(logits.float(), block, REAL_MASK, threshold, editing, prompt, allow)
    got = joint_threshold_graph_step_fused(logits, block, REAL_MASK, threshold, editing, prompt, allow,
                                           torch.tensor([156_892], device="cuda"))
    for g, w in zip(got[:4], want, strict=True):
        assert torch.equal(g, w)
    decoder = _decoder(mask_id=REAL_MASK, eos_id=156_892, delete_token_id=156_930, split_token_id=156_931,
                       threshold=threshold, editing_threshold=editing)
    state = decoder.make_row_state(rows, length, "cuda")
    ids, starts = torch.arange(rows, device="cuda"), torch.zeros(rows, dtype=torch.long, device="cuda")
    inputs = decoder.graph_inputs(state, ids, starts, block, length)
    lwant = levenshtein_graph_step(logits.float(), block, prompt, **_step_args(decoder),
                                   **{k: v.clone() for k, v in inputs.items()})
    lgot = levenshtein_graph_step_fused(logits, block, prompt, **_step_args(decoder),
                                        eos_index=torch.tensor([156_892], device="cuda"),
                                        **{k: v.clone() for k, v in inputs.items()})
    _check(lgot, lwant)
