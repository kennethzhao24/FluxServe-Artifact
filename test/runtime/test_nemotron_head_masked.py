"""Nemotron's vocabulary head where the plan's step reads it (``--decode-head-masked``).

The decode graphs end at the final hidden states and the plan's step applies the head in one product: the masked
positions of the greedy rows (their count from the last host read, found on the device by ``masked_positions``), every
position of a row with its own generator (it draws over its whole block, as before), and the last position of a
committing row (its next seed). Checked on the CPU: ``select_masked`` and ``step_stats_masked`` give what ``select`` and
``step_stats`` give on the full logits; plans with the masked head decode, launch and report statistics exactly as
plans with the full head (test_nemotron_fa4's stand-in model, its logits taken as the hidden states of an identity
head), greedy and sampled requests together; a host count that does not match the device refuses the step."""

from types import SimpleNamespace

import pytest
import torch

import test_nemotron_fa4 as nf
from fluxserve.backend.execution.decoders.llada.fused_step import masked_positions
from fluxserve.backend.execution.decoders.nemotron import NemotronThresholdDecoder
from fluxserve.backend.metrics.block_stats import step_stats, step_stats_masked

V = 40


def _case(seed, rows=5, length=8, mask=7):
    g = torch.Generator().manual_seed(seed)
    logits = (3 * torch.randn(rows, length, V, generator=g)).to(torch.bfloat16)
    block = torch.randint(0, V, (rows, length), generator=g)
    block[torch.rand(rows, length, generator=g) < 0.6] = mask
    block[:, 1] = mask                                  # every row keeps a masked position
    return logits, block


@pytest.mark.parametrize("allow", [True, False])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_masked_selection_is_the_full_one(seed, allow):
    decoder = NemotronThresholdDecoder(threshold=0.3, mask_id=7, eos_ids=(3,), allow_mask_prediction=allow)
    logits, block = _case(seed)
    predicted, transfer = decoder.select(logits, block)
    masked = block == 7
    n = int(masked.sum())
    positions = masked_positions(masked, n)
    got_predicted, got_transfer = decoder.select_masked(logits.reshape(-1, V).index_select(0, positions), positions,
                                                        block)
    assert torch.equal(got_transfer, transfer)
    assert torch.equal(torch.where(transfer, got_predicted, block), torch.where(transfer, predicted, block))


@pytest.mark.parametrize("seed", [0, 3])
def test_the_masked_statistics_are_the_full_ones(seed):
    logits, block = _case(seed)
    n_mask, stats = step_stats(block, logits, 7, (3, 5))
    masked = block == 7
    positions = masked_positions(masked, int(masked.sum()))
    got_n, got = step_stats_masked(block, logits.reshape(-1, V).index_select(0, positions), positions, 7, (3, 5))
    assert torch.equal(got_n, n_mask)
    assert torch.allclose(got, stats, rtol=0, atol=1e-6)


def _serve(script, prompts, plans, *, forwards, collect=False, head_masked=False, sampling=None, sizes=None):
    """test_nemotron_fa4._serve with the masked head as an option: the stand-in's logits are the hidden states and the
    head is the identity, so the masked path reads the same values at the positions it applies the head to."""
    runner = nf.make_plan_runner(script, max_num_seqs=8)
    runner.server_args.collect_block_stats = collect
    runner.server_args.decode_plan_forwards = forwards
    runner.server_args.decode_plan_lookahead = 2
    if head_masked:
        runner.head_masked = True

        def head(hidden):                               # the identity head, its rows recorded
            if sizes is not None:
                sizes.append(int(hidden.shape[0]))
            return hidden

        runner.model._get_logits = head
        inner = runner._paged_forward

        def paged_forward(*, return_hidden=False, **kwargs):
            return inner(**kwargs)

        runner._paged_forward = paged_forward
    states = {rid: nf.FakeState(rid, ids, max_new_tokens=8 * nf.BLOCK) for rid, ids in prompts.items()}
    for rid, params in (sampling or {}).items():
        states[rid].sampling_params = params
    rids = list(prompts)
    nf.run_plan(runner, nf.FakePlanOp(rids, [len(prompts[r]) for r in rids], [0] * len(rids),
                                      [t for r in rids for t in prompts[r]],
                                      [[8 * i, 8 * i + 1, 8 * i + 2] for i in range(len(rids))], len(rids)), states)
    out = []
    for _ in range(plans):
        live = [r for r in rids if not states[r].finished]
        if not live:
            break
        pages = [[8 * rids.index(r) + k for k in range(8)] for r in live]
        results = nf.run_plan(runner, nf.FakePlanOp(live, [], [], [], pages, 0), states)
        for result in results:
            state = states[result.rid]
            state.output_ids.extend(result.token_ids)
            blocks = result.decode_blocks if result.decode_blocks is not None else int(result.decode_block_completed)
            state.current_decode_block += blocks
            if result.finished:
                state.finished_reason = result.finish_reason
        out.append([(r.rid, r.token_ids, r.decode_blocks, r.block_forwards, r.block_stats, r.finished) for r in results])
    launches = [(x["causal"], x["tokens"], x["row_causal"]) for x in runner.launches]
    return {rid: (s.output_ids, s.finished_reason) for rid, s in states.items()}, out, launches


@pytest.mark.parametrize("script, forwards, collect", [(nf._one_position_per_step, 2, True),
                                                       (nf._one_position_per_step, 1, True),
                                                       (nf._two_speeds, 4, False), (nf._two_speeds, 2, True)])
def test_plans_with_the_masked_head_decode_as_with_the_full_head(script, forwards, collect):
    prompts = {"r0": [5] * 34, "r1": [5] * 34}
    full = _serve(script, prompts, plans=8, forwards=forwards, collect=collect)
    sizes = []
    masked = _serve(script, prompts, plans=8, forwards=forwards, collect=collect, head_masked=True, sizes=sizes)
    assert masked == full
    # the head ran on fewer rows than the forward's positions (at most 2 rows x BLOCK of them)
    assert sizes and min(sizes) < 2 * nf.BLOCK and max(sizes) <= 2 * nf.BLOCK


def test_sampled_and_greedy_rows_together():
    """A row at temperature 0.7 draws over its whole block from its own generator, the greedy row takes its masked
    positions only: both decode as with the full head."""
    prompts = {"r0": [5] * 34, "r1": [5] * 34}
    sampling = {"r1": {"temperature": 0.7, "seed": 5}}
    full = _serve(nf._two_speeds, prompts, plans=8, forwards=2, sampling=sampling)
    masked = _serve(nf._two_speeds, prompts, plans=8, forwards=2, head_masked=True, sampling=sampling)
    assert masked == full


def test_a_wrong_host_count_decides_nothing(caplog):
    # A greedy row whose host count is not its block's would leave masked positions without logits: the forward
    # decides nothing for it, and the host takes the device's count for the next forward.
    from fluxserve.backend.execution.runners.nemotron.plan import NemotronPlanModel

    runner = nf.make_plan_runner(nf._one_position_per_step, max_num_seqs=8)
    runner.head_masked = True
    runner.model._get_logits = lambda hidden: hidden
    model = NemotronPlanModel(runner, collect=False)
    block = torch.tensor([1, 7, 7, 7])
    row = SimpleNamespace(block=block.clone(), sampling=None, masked_count=2, stats=SimpleNamespace(denoise_calls=0),
                          denoise_steps=0, stop_on_eos=True, records=None)  # the device has 3
    model.denoising, model.committing = [0], []
    host = model._step_masked([SimpleNamespace(model=row)], nf.logits_for([(2, 0.4)] * 4))
    assert torch.equal(row.block, block)
    with caplog.at_level("WARNING"):
        done = model.read([SimpleNamespace(model=row)], host.tolist(), 0, 0.0)
    assert done == [] and row.masked_count == 3 and "decided nothing" in caplog.text
