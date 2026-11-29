"""Plans of a fixed number of forwards with the editing decoders (LLaDA2.1 ``joint_threshold``, LLaDA2.2
``levenshtein_joint``) on the FA4 runner, on the CPU (plan_decode.py, "Editing decoders").

As in ``test_plan_decode_fa4.py``, the forward is the runner's own ``_decode_selected_batch`` and only the model
is a stand-in, and the block-synchronous loop of the same runner is the reference. The stand-in's logits depend
only on a row's own block, so a request decodes the same whoever shares its forwards. They make the decoders edit:
some masks first become a wrong token that a later step corrects (T2T), or a junk token that a later step deletes,
or a token that is split in front of (LLaDA2.2). Tokens, finish reasons, the block statistics and every input the
model saw for a request must not depend on the plan length or on who shares a plan, with the decoder's step eager
or inside a (stand-in) decode graph."""

from types import SimpleNamespace

import pytest
import torch

from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.execution.decoders.llada.joint_threshold import JointThresholdDecoder
from fluxserve.backend.execution.decoders.llada.levenshtein import LevenshteinJointDecoder
from fluxserve.backend.execution.runners.llada import plan_decode
from fluxserve.backend.execution.runners.llada.fa4 import FA4DiffusionRunner
from fluxserve.backend.metrics.block_stats import BlockStatsAccumulator

L, MASK, EOS, DELETE, SPLIT, VOCAB = 8, 60, 2, 61, 62, 64
WRONG, JUNK, KNOT, PAD = 40, 50, 55, 56       # wrong tokens 40..49 are corrected, JUNK deleted, KNOT split


def _spec():
    """rid: (prompt length, completion tokens before EOS, max_new_tokens, confident masks per forward)."""
    return {
        "a": (5, 2, 64, 1),
        "b": (19, 30, 64, 2),
        "c": (16, 21, 64, 3),
        "d": (3, 100, 20, 8),
        "e": (40, 13, 64, 5),
        "f": (7, 9, 64, 1),
        "g": (9, 26, 64, 4),
    }


def _target(prompt_len, n_out, total):
    return [3] * prompt_len + [10 + i % 30 for i in range(n_out)] + [EOS] * (total - prompt_len - n_out)


def _proposal(tokens, j, target_token, pos, levenshtein):
    """The token the stand-in favours at block position ``j`` (absolute position ``pos``)."""
    tok = int(tokens[j])
    h = (7 * pos + 3) % 11
    if tok == MASK:
        if levenshtein and j + 1 < L and int(tokens[j + 1]) == KNOT:
            return PAD                                  # the mask a SPLIT put in front of a knot
        if target_token == EOS or target_token == 3:
            return target_token
        if h == 1:
            return WRONG + target_token % 10            # corrected later (T2T)
        if levenshtein and h == 4:
            return JUNK                                 # deleted later
        if levenshtein and h == 7:
            return KNOT                                 # split later
        return target_token
    if WRONG <= tok < WRONG + 10:
        return target_token
    if levenshtein and tok == JUNK:
        return DELETE
    if levenshtein and tok == KNOT:
        left = int(tokens[j - 1]) if j > 0 else MASK
        return tok if left in (MASK, PAD) else SPLIT
    return tok                                          # keep


class _Model:
    """One decode forward; ``forward_batch`` is the KV slots of the rows. The favoured token of the first
    ``speed`` masked positions gets a confidence above the decoders' thresholds, the others a low one; a
    position that holds a token gets its favoured token with a high confidence (so T2T applies where it
    differs). The mask column is -inf, as the decoders set it, so that the eager step and the graph's step read
    the same distribution."""

    def __init__(self, levenshtein):
        self.model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=1), tap=None, tap_layer=0)
        self.levenshtein = levenshtein
        self.by_slot = {}
        self.seen = {}

    def _get_logits(self, hidden, keep_dtype=False):
        return hidden

    def __call__(self, tokens, use_cache=True, position_ids=None, past_key_values=None, forward_batch=None):
        logits = torch.zeros(tokens.shape[0], L, VOCAB)
        logits[..., MASK] = -float("inf")
        for i, slot in enumerate(forward_batch.tolist()):
            rid, target, speed = self.by_slot[slot]
            start = int(position_ids[i, 0])
            assert position_ids[i].tolist() == list(range(start, start + L))
            masked = (tokens[i] == MASK).nonzero().flatten().tolist()
            for j in range(L):
                tok = _proposal(tokens[i], j, target[start + j], start + j, self.levenshtein)
                logits[i, j, tok] = 1.0 if int(tokens[i, j]) == MASK and j not in masked[:speed] else 20.0
            self.seen.setdefault(rid, []).append((start, tuple(tokens[i].tolist())))
        return SimpleNamespace(logits=logits)


class _Graphs:
    """Stands in for the FA4 decode graphs of an editing decoder: a replay runs the model and the decoder's
    step on its logits (``graph_step``, as ``fa4_cuda_graph_runner.py`` captures it) and returns both."""

    decode_capture_batch_sizes = (1, 2, 4, 8, 16, 32)

    def replay(self, runner, input_ids, position_ids, seq_ids, prompt_positions=None, allow_edit=None,
               extra_inputs=None):
        assert prompt_positions is not None and allow_edit is not None
        logits = runner.model(input_ids, position_ids=position_ids, forward_batch=seq_ids).logits
        step = runner.decoder.graph_step(logits, input_ids, prompt_positions, allow_edit, **(extra_inputs or {}))
        return SimpleNamespace(logits=logits, step=step, hidden=None, mask_vector=None)


def _decoder(kind):
    if kind == "joint":
        return JointThresholdDecoder(0.7, 0.5, mask_id=MASK, eos_id=EOS)
    return LevenshteinJointDecoder(0.5, 0.0, mask_id=MASK, eos_id=EOS, eos_ids=(EOS,), delete_token_id=DELETE,
                                   split_token_id=SPLIT, steps=4, max_post_steps=3, max_steps_per_block=12)


def _runner(kind, num_slots, plan_forwards, graphs, configure=None):
    runner = object.__new__(FA4DiffusionRunner)
    runner.device, runner.block_length = "cpu", L
    runner.early_stop, runner.num_forwards = True, 0
    runner.decoder = _decoder(kind)
    runner.past_key_values = SimpleNamespace(layer_paged_kv=lambda _: None, page_size=L, pages_per_sequence=40)
    runner.runner_config = SimpleNamespace(max_post_steps=3)
    runner.server_args = SimpleNamespace(max_num_seqs=num_slots, decode_plan_forwards=plan_forwards,
                                         decode_plan_lookahead=2)
    runner.block_stats = BlockStatsAccumulator(num_slots, "cpu")
    runner.fa4_graph_runner = _Graphs() if graphs else None
    runner._paged_request_slots = {}
    runner._make_decode_forward_batch = lambda seq_ids, decoding_start: seq_ids
    runner.model = _Model(kind == "levenshtein")
    if configure is not None:                           # a test's own settings (test_plan_fuse_commit.py)
        configure(runner)
    return runner


def _serve(kind, plan_forwards, rows_per_plan=None, num_slots=None, graphs=False, spec=None, configure=None):
    """The engine loop and the scheduler's page accounting, as in ``test_plan_decode_fa4.py``."""
    spec = spec or _spec()
    order = list(spec)
    num_slots = num_slots or len(order)
    runner = _runner(kind, num_slots, plan_forwards, graphs, configure)
    states = {rid: RequestState(rid=rid, input_ids=[3] * spec[rid][0], max_new_tokens=spec[rid][2]) for rid in order}
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
    pages = {rid: states[rid].aligned_prefill_length(L) // L + 1 for rid in order}
    reserve = {rid: L for rid in order}
    out = {rid: {"blocks": [], "reason": None} for rid in order}
    free, turn, plans = list(range(num_slots)), 0, 0
    while order:
        for rid in order:
            if rid not in runner._paged_request_slots and free:
                slot = free.pop(0)
                runner._paged_request_slots[rid] = slot
                runner.model.by_slot[slot] = (rid, _target(spec[rid][0], spec[rid][1], 400), spec[rid][3])
        active = [rid for rid in order if rid in runner._paged_request_slots]
        live = active
        if rows_per_plan:
            live = (active[turn % len(active):] + active[: turn % len(active)])[:rows_per_plan]
            turn += 1
        for rid in live:
            pages[rid] += reserve[rid] // L
        op = SimpleNamespace(request_ids=live, occupied_pages=[[0] * pages[rid] for rid in live])
        results = runner._execute_paged_decode(op, 0, [runner._paged_request_slots[rid] for rid in live], states,
                                               tokenizer)
        plans += 1
        for r in results:
            st = states[r.rid]
            blocks = r.blocks_stats if r.decode_blocks is not None else [r.block_stats]
            for _ in blocks:
                st.mark_decode_block_done()
            out[r.rid]["blocks"] += blocks
            for key, value in (("fused", r.fused_blocks), ("dropped", r.fused_dropped)):
                out[r.rid][key] = out[r.rid].get(key, 0) + value
            st.output_ids.extend(r.token_ids)
            reserve[r.rid] = r.reserve_tokens
            if r.finished:
                st.finished_reason = out[r.rid]["reason"] = r.finish_reason
                out[r.rid]["tokens"] = st.output_ids
                order.remove(r.rid)
                free.append(runner._paged_request_slots[r.rid])
                runner._release_paged_slot(r.rid)
        assert plans < 4000
    return out, runner


_REFERENCE = {}


def _reference(kind):
    if kind not in _REFERENCE:
        _REFERENCE[kind] = _serve(kind, 0)
    return _REFERENCE[kind]


def _edits(runner):
    """(T2T edits, forwards whose block gained masks) over the inputs the stand-in saw, request by request."""
    t2t = gained = 0
    for seen in runner.model.seen.values():
        for (start, before), (next_start, after) in zip(seen, seen[1:]):
            if start != next_start:
                continue
            t2t += sum(b != a and MASK not in (b, a) for b, a in zip(before, after))
            gained += after.count(MASK) > before.count(MASK)
    return t2t, gained


def _assert_same(out, runner, ref, ref_runner):
    for rid in ref:
        assert out[rid]["tokens"] == ref[rid]["tokens"], rid
        assert out[rid]["reason"] == ref[rid]["reason"], rid
        assert len(out[rid]["blocks"]) == len(ref[rid]["blocks"]), rid
        for (steps, feats), (ref_steps, ref_feats) in zip(out[rid]["blocks"], ref[rid]["blocks"]):
            assert steps == ref_steps, rid          # the steps of a block add up across pauses
            assert feats == pytest.approx(ref_feats, rel=1e-5, abs=1e-6), rid
        # every forward of the request had the input it has in the reference: nothing is lost in a pause
        assert runner.model.seen[rid] == ref_runner.model.seen[rid], rid


@pytest.mark.parametrize("kind", ["joint", "levenshtein"])
def test_the_stand_in_makes_the_decoders_edit(kind):
    out, runner = _reference(kind)
    t2t, gained = _edits(runner)
    assert t2t > 0                                  # a wrong token was corrected
    if kind == "levenshtein":
        assert gained > 0                           # DELETE or SPLIT put masks into a block
    for rid, (_, n_out, max_new, _) in _spec().items():
        assert out[rid]["reason"] == ("stop" if n_out < max_new else "length"), rid
        assert all(t not in (MASK, DELETE, SPLIT) and not WRONG <= t < WRONG + 10 for t in out[rid]["tokens"]), rid
    if kind == "joint":                             # no DELETE / SPLIT: the completions are the targets
        for rid, (_, n_out, max_new, _) in _spec().items():
            assert out[rid]["tokens"] == [10 + i % 30 for i in range(min(n_out, max_new))], rid


@pytest.mark.parametrize("kind", ["joint", "levenshtein"])
@pytest.mark.parametrize("plan_forwards", [1, 2, 3, 5, 16])
@pytest.mark.parametrize("rows_per_plan,num_slots", [(None, None), (2, None), (2, 3), (1, 2)])
def test_plans_match_the_block_synchronous_loop(kind, plan_forwards, rows_per_plan, num_slots):
    ref, ref_runner = _reference(kind)
    out, runner = _serve(kind, plan_forwards, rows_per_plan, num_slots)
    _assert_same(out, runner, ref, ref_runner)


@pytest.mark.parametrize("kind", ["joint", "levenshtein"])
@pytest.mark.parametrize("plan_forwards", [0, 1, 3, 16])
@pytest.mark.parametrize("rows_per_plan,num_slots", [(None, None), (2, 3)])
def test_the_step_inside_the_decode_graph_changes_nothing(kind, plan_forwards, rows_per_plan, num_slots):
    # the decoder's step in the graph (graph_step), and the block statistics from the graph's logits
    ref, ref_runner = _reference(kind)
    out, runner = _serve(kind, plan_forwards, rows_per_plan, num_slots, graphs=True)
    _assert_same(out, runner, ref, ref_runner)


@pytest.mark.parametrize("kind", ["joint", "levenshtein"])
def test_a_slot_taken_by_a_new_request_starts_with_fresh_editing_state(kind):
    # 7 requests on 2 slots, one row per forward: every slot is taken over several times, also by requests
    # whose first block starts where the previous owner's last block did
    ref, ref_runner = _reference(kind)
    out, runner = _serve(kind, 1, rows_per_plan=1, num_slots=2, graphs=True)
    _assert_same(out, runner, ref, ref_runner)
    ps = runner._plan_state
    assert ps.edit_budget is not None
    assert (ps.row_state is not None) == (kind == "levenshtein")
    assert ps.owner == [None, None]


@pytest.mark.parametrize("kind", ["joint", "levenshtein"])
@pytest.mark.parametrize("graphs", [False, True])
def test_a_first_block_where_the_previous_owner_of_the_slot_ended(kind, graphs):
    # one KV slot: "p" ends in its block at 0 (an EOS in it), and "q"'s first block starts at 0 as well. The
    # decoder resets its row state only when the block start changes, so the slot's state must be reset when
    # "q" takes it; a stale LLaDA2.2 row is still finalized and would never decode "q"'s masks.
    spec = {"p": (3, 2, 64, 2), "q": (5, 9, 64, 1)}
    ref, ref_runner = _serve(kind, 0, num_slots=1, graphs=graphs, spec=spec)
    assert [len(ref[rid]["blocks"]) for rid in spec] == [1, 2] and ref["p"]["reason"] == "stop"
    for plan_forwards in (1, 3, 16):
        out, runner = _serve(kind, plan_forwards, num_slots=1, graphs=graphs, spec=spec)
        _assert_same(out, runner, ref, ref_runner)


def test_the_trace_reads_the_graphs_logits(monkeypatch):
    # calibration traces (block-synchronous) with the decoder's step inside the decode graph
    from fluxserve.backend.execution.runners.llada import fa4

    seen, ends = [], []
    tracer = SimpleNamespace(event=lambda: 0, on_logits=lambda seq, block, logits, *a: seen.append(logits.shape),
                             on_step_end=lambda block_after, mask_id: ends.append(block_after.shape))
    monkeypatch.setattr(fa4, "get_decode_tracer", lambda: tracer)
    out, _ = _serve("levenshtein", 0, graphs=True)
    ref, _ = _reference("levenshtein")
    assert {rid: o["tokens"] for rid, o in out.items()} == {rid: o["tokens"] for rid, o in ref.items()}
    assert seen and all(shape[1:] == (L, VOCAB) for shape in seen)
    assert len(ends) == len(seen) and all(shape[1:] == (L,) for shape in ends)


def test_other_runners_refuse_plans_with_an_editing_decoder():
    runner = SimpleNamespace(decoder=_decoder("levenshtein"), plan_editing_decoders=False)
    with pytest.raises(RuntimeError, match="editing decoder needs the FA4 runner"):
        plan_decode.run_decode_plan(runner, SimpleNamespace(request_ids=[], occupied_pages=[]), 0, [], {}, None,
                                    None, max_forwards=1)
