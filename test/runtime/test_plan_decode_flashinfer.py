"""The flashinfer runner's decode step in plans of a fixed number of forwards, without and with the fused
decode step, on the CPU. The harness is ``test_plan_decode_fa4.py``'s with the other runner
class: the model is a stand-in, the decode step, the plan loop and the block statistics are the runner's own.
The reference is the FA4 runner's block-synchronous loop, so the two runners are also checked against each
other."""

import pytest

from fluxserve.backend.execution.decoders.llada.threshold import ThresholdParallelDecoder
from fluxserve.backend.execution.runners.llada.flashinfer import FlashInferDiffusionRunner
from test_plan_decode_fa4 import L, _reference, _serve


def _same(out, runner, ref, ref_runner, rel, abs_):
    for rid in ref:
        assert out[rid]["tokens"] == ref[rid]["tokens"], rid
        assert out[rid]["reason"] == ref[rid]["reason"], rid
        assert [steps for steps, _ in out[rid]["blocks"]] == [steps for steps, _ in ref[rid]["blocks"]], rid
        for (_, feats), (_, ref_feats) in zip(out[rid]["blocks"], ref[rid]["blocks"]):
            assert feats == pytest.approx(ref_feats, rel=rel, abs=abs_), rid
        assert runner.model.seen[rid] == ref_runner.model.seen[rid], rid


@pytest.mark.parametrize("plan_forwards", [0, 1, 3, 16])
@pytest.mark.parametrize("rows_per_plan,num_slots", [(None, None), (2, 3)])
def test_the_flashinfer_runner_matches_the_fa4_runner(plan_forwards, rows_per_plan, num_slots):
    ref, ref_runner = _reference()
    out, runner = _serve(plan_forwards, 2, rows_per_plan, num_slots, cls=FlashInferDiffusionRunner)
    _same(out, runner, ref, ref_runner, 1e-5, 1e-6)
    assert runner.fused_overflow is None


@pytest.mark.parametrize("plan_forwards", [0, 1, 3, 16])
@pytest.mark.parametrize("rows_per_plan,num_slots", [(None, None), (2, 3)])
def test_the_fused_decode_step_changes_nothing_on_the_flashinfer_runner(plan_forwards, rows_per_plan, num_slots):
    ref, ref_runner = _reference()
    out, runner = _serve(plan_forwards, 2, rows_per_plan, num_slots, fused=True, cls=FlashInferDiffusionRunner)
    _same(out, runner, ref, ref_runner, 1e-4, 1e-5)
    from fluxserve.backend.engine.executor import BlockDiffusionExecutor

    assert BlockDiffusionExecutor(runner, None).runner_stats()["fused_exact_overflow"] == 0


@pytest.mark.parametrize("plan_forwards", [0, 1, 3, 16])
@pytest.mark.parametrize("rows_per_plan,num_slots", [(None, None), (2, 3)])
def test_the_head_for_the_masked_positions_changes_nothing_on_the_flashinfer_runner(plan_forwards, rows_per_plan,
                                                                                     num_slots):
    # --decode-head-masked: on this runner the head already runs after the decode graph
    from test_plan_decode_fa4 import _head_rows_are_the_masked_positions, _masked_positions

    ref, ref_runner = _reference()
    out, runner = _serve(plan_forwards, 2, rows_per_plan, num_slots, fused=True, head_masked=True,
                         cls=FlashInferDiffusionRunner)
    _same(out, runner, ref, ref_runner, 1e-4, 1e-5)
    masked = _masked_positions(runner)
    assert runner.head_positions == [masked, sum(len(seen) for seen in runner.model.seen.values()) * L]
    assert 0 < masked < runner.head_positions[1]
    _head_rows_are_the_masked_positions(runner, masked)


def test_without_the_option_the_head_runs_on_every_position():
    # the same graph stand-in without the option: the control of the test above
    from test_plan_decode_fa4 import _Graphs, _runner

    runner = _runner(4, 0, 2, fused=True, cls=FlashInferDiffusionRunner)
    runner.flashinfer_graph_runner = _Graphs(runner)
    runner.runner_config.enable_decode_cuda_graph = True
    assert runner.head_masked is False and runner.head_positions is None


def test_the_fused_step_is_used(monkeypatch):
    """Without this the test above would also pass if the flag did nothing on this runner."""
    from fluxserve.backend.execution.runners.llada import paged     # the runners' shared threshold step

    calls = []
    real = paged.threshold_step
    monkeypatch.setattr(paged, "threshold_step", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(ThresholdParallelDecoder, "batch_decode",
                        lambda *a, **k: pytest.fail("the reference decode step ran"))
    _, runner = _serve(3, 2, 2, 3, fused=True, cls=FlashInferDiffusionRunner)
    assert len(calls) == runner.model.forwards > 0
