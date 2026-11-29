"""Forced block plans (runners/llada/forced_plan.py; the synthetic benchmark), on the CPU.

The commit rule alone: a block planned for n forwards converges in exactly n, whatever its masks at the start. Then the
FA4 and FlashInfer runners' own decode step in plans of forwards (the stand-in model of test_plan_decode_fa4.py): a
request with a plan finishes every block in its planned forwards, with as many completion tokens as its blocks hold,
and requests without a plan that share its plans decode as they do alone."""

from types import SimpleNamespace

import pytest
import torch

from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.execution.decoders.llada.threshold import ThresholdParallelDecoder
from fluxserve.backend.execution.runners.llada.fa4 import FA4DiffusionRunner
from fluxserve.backend.execution.runners.llada.flashinfer import FlashInferDiffusionRunner
from fluxserve.backend.execution.runners.llada.forced_plan import (
    FILLER_TOKEN, forced_advance, forced_commit, planned_new_tokens, validate_block_steps)
from fluxserve.backend.metrics.block_stats import BlockStatsAccumulator

L, MASK, EOS, VOCAB = 8, 60, 2, 64


def _plan_state(rows, plans, start_blocks=None):
    cap = max(len(p) for p in plans) + 2
    ps = SimpleNamespace(forced_cap=cap,
                         forced_steps=torch.zeros((rows, cap), dtype=torch.int32),
                         forced_block=torch.tensor(start_blocks or [0] * rows, dtype=torch.long),
                         forced_iter=torch.zeros(rows, dtype=torch.long),
                         forced_slots=set())
    for slot, plan in enumerate(plans):
        if plan:
            ps.forced_steps[slot, : len(plan)] = torch.tensor(plan, dtype=torch.int32)
            ps.forced_slots.add(slot)
    return ps


@pytest.mark.parametrize("masked", [1, 3, 8])
@pytest.mark.parametrize("target", [2, 3, 5, 8, 9])
def test_a_block_converges_in_its_planned_forwards(target, masked):
    ps = _plan_state(1, [[target]])
    block = torch.full((1, L), 7)
    block[0, L - masked:] = MASK
    seq = torch.tensor([0])
    forwards = 0
    while True:
        forwards += 1
        decoder_after = block.clone()                      # a decoder that commits nothing: the plan alone decides
        after = forced_commit(ps, seq, block, decoder_after, MASK)
        had_mask = (block == MASK).any(dim=1)
        changed = (after != block).any(dim=1)
        finished = (~had_mask) & (~changed)
        forced_advance(ps, seq, finished)
        block = after
        if bool(finished[0]):
            break
        assert forwards <= L + 1
    assert forwards == target
    assert int(ps.forced_block[0]) == 1 and int(ps.forced_iter[0]) == 0
    assert set(block[0].tolist()) <= {7, FILLER_TOKEN}


def test_rows_without_a_plan_keep_the_decoders_commits():
    ps = _plan_state(3, [[4], [], [2]])
    block = torch.full((3, L), MASK)
    decoder_after = torch.full((3, L), 9)
    after = forced_commit(ps, torch.tensor([0, 1, 2]), block, decoder_after, MASK)
    assert after[1].tolist() == [9] * L
    assert (after[0] == FILLER_TOKEN).sum() == L // 3 and (after[0] == MASK).sum() == L - L // 3
    assert after[2].tolist() == [FILLER_TOKEN] * L


def test_block_steps_are_validated_and_set_the_completion_length():
    assert validate_block_steps([2, 65, 30], 64) == [2, 65, 30]
    for bad in ([], [1], [66], [3, "4"], "5", [True]):
        with pytest.raises(ValueError):
            validate_block_steps(bad, 64)
    assert planned_new_tokens(100, 3, 64) == (64 - 36) + 2 * 64
    assert planned_new_tokens(128, 1, 64) == 64


# -- the runners' decode step in plans of forwards (test_plan_decode_fa4.py's stand-in) ----------------------------------

def _target(prompt_len, n_out, total):
    return [3] * prompt_len + [10 + i % 40 for i in range(n_out)] + [EOS] * (total - prompt_len - n_out)


class _Model:
    """One decode forward: the first ``speed`` masked positions of a row are confident (their target token)."""

    def __init__(self):
        from types import SimpleNamespace as NS

        self.model = NS(config=NS(num_hidden_layers=1), tap=None, tap_layer=0)
        self.by_slot = {}

    def _get_logits(self, hidden, keep_dtype=False):
        return hidden

    def __call__(self, tokens, use_cache=True, position_ids=None, past_key_values=None, forward_batch=None):
        logits = torch.zeros(tokens.shape[0], L, VOCAB)
        for i, slot in enumerate(forward_batch.tolist()):
            target, speed = self.by_slot[slot]
            start = int(position_ids[i, 0])
            masked = (tokens[i] == MASK).nonzero().flatten().tolist()
            for j in range(L):
                logits[i, j, target[start + j]] = 20.0 if j in masked[:speed] else 1.0
        return SimpleNamespace(logits=logits)


def _runner(cls, num_slots, plan_forwards, fused):
    runner = object.__new__(cls)
    runner.device, runner.block_length = "cpu", L
    runner.early_stop, runner.num_forwards = True, 0
    runner.decoder = ThresholdParallelDecoder(temperature=0, threshold=0.9, mask_id=MASK, eos_id=EOS)
    runner.past_key_values = SimpleNamespace(layer_paged_kv=lambda _: None, page_size=L, pages_per_sequence=40)
    runner.runner_config = SimpleNamespace(max_post_steps=16)
    runner.server_args = SimpleNamespace(max_num_seqs=num_slots, decode_plan_forwards=plan_forwards,
                                         decode_plan_lookahead=2)
    runner.block_stats = BlockStatsAccumulator(num_slots, "cpu")
    runner.fa4_graph_runner = None
    runner._paged_request_slots = {}
    runner._make_decode_forward_batch = lambda seq_ids, decoding_start: seq_ids
    runner.model = _Model()
    if cls is not FA4DiffusionRunner:
        runner.flashinfer_graph_runner = None
        runner.runner_config = SimpleNamespace(max_post_steps=16, enable_decode_cuda_graph=False,
                                               attention_backend="flashinfer", kv_cache_layout="paged",
                                               flashinfer_cache_mode="paged", decode_cuda_graph_mode="padded")
        runner._update_finished_kv_cache = lambda *args, **kwargs: None
    if fused:
        runner.fused_decode = True
        runner.fused_overflow = torch.zeros((), dtype=torch.long)
    return runner


# rid: (prompt length, completion tokens before EOS, max_new_tokens, positions committed a forward, block plan or None)
SPEC = {
    "a": (5, 2, 64, 1, None),
    "b": (19, 30, 64, 2, [9, 2, 5, 3]),
    "c": (16, 21, 64, 3, None),
    "d": (3, 100, 20, 8, [2, 9, 4]),
    "e": (40, 13, 64, 5, [3]),
    "f": (7, 9, 64, 1, None),
}


def _serve(cls, plan_forwards, fused, with_plans=True, rows_per_plan=None):
    order = list(SPEC)
    runner = _runner(cls, len(order), plan_forwards, fused)
    states = {}
    for rid in order:
        prompt, _, max_new, _, plan = SPEC[rid]
        plan = plan if with_plans else None
        states[rid] = RequestState(rid=rid, input_ids=[3] * prompt, max_new_tokens=(
            planned_new_tokens(prompt, len(plan), L) if plan else max_new), ignore_eos=bool(plan), block_steps=plan)
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
    pages = {rid: states[rid].aligned_prefill_length(L) // L + 1 for rid in order}
    reserve = {rid: L for rid in order}
    out = {rid: {"steps": [], "reason": None} for rid in order}
    free, turn, plans = list(range(len(order))), 0, 0
    while order:
        for rid in order:
            if rid not in runner._paged_request_slots and free:
                slot = free.pop(0)
                runner._paged_request_slots[rid] = slot
                runner.model.by_slot[slot] = (_target(SPEC[rid][0], SPEC[rid][1], 400), SPEC[rid][3])
        live = [rid for rid in order if rid in runner._paged_request_slots]
        if rows_per_plan:
            live = (live[turn % len(live):] + live[: turn % len(live)])[:rows_per_plan]
            turn += 1
        for rid in live:
            pages[rid] += reserve[rid] // L
        op = SimpleNamespace(request_ids=live, occupied_pages=[[0] * pages[rid] for rid in live])
        results = runner._execute_paged_decode(op, 0, [runner._paged_request_slots[rid] for rid in live], states, tokenizer)
        plans += 1
        for r in results:
            st = states[r.rid]
            blocks = r.blocks_stats if r.decode_blocks is not None else [r.block_stats]
            for b in blocks:
                st.mark_decode_block_done()
                out[r.rid]["steps"].append(b[0])
            st.output_ids.extend(r.token_ids)
            reserve[r.rid] = r.reserve_tokens
            if r.finished:
                st.finished_reason = out[r.rid]["reason"] = r.finish_reason
                out[r.rid]["tokens"] = list(st.output_ids)
                order.remove(r.rid)
                free.append(runner._paged_request_slots[r.rid])
                runner._release_paged_slot(r.rid)
        assert plans < 4000
    return out


@pytest.mark.parametrize("cls", [FA4DiffusionRunner, FlashInferDiffusionRunner])
@pytest.mark.parametrize("plan_forwards", [1, 2, 5])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("rows_per_plan", [None, 2])
def test_planned_requests_follow_their_plans_and_the_others_do_not_change(cls, plan_forwards, fused, rows_per_plan):
    out = _serve(cls, plan_forwards, fused, rows_per_plan=rows_per_plan)
    alone = _serve(cls, plan_forwards, fused, with_plans=False, rows_per_plan=rows_per_plan)
    for rid, (prompt, _, _, _, plan) in SPEC.items():
        if plan:
            assert out[rid]["steps"] == plan, rid
            assert len(out[rid]["tokens"]) == planned_new_tokens(prompt, len(plan), L), rid
            assert set(out[rid]["tokens"]) == {FILLER_TOKEN}, rid
            assert out[rid]["reason"] == "length", rid
        else:
            assert out[rid]["steps"] == alone[rid]["steps"], rid
            assert out[rid]["tokens"] == alone[rid]["tokens"], rid
            assert out[rid]["reason"] == alone[rid]["reason"], rid
