"""Plans of a fixed number of forwards on the FA4 runner's own decode step, on the CPU.

``test_plan_decode.py`` drives ``run_decode_plan`` with a stub forward. Here the forward is the runner's
``_decode_selected_batch`` with the threshold decoder and the block statistics, and only the model is a
stand-in: its logits make the request in each KV slot commit a given number of masked positions per forward.
The block-synchronous loop of the same runner (``decode_plan_forwards = 0``) is the reference: tokens, finish
reasons, the statistics of every block and the inputs the model saw for a request must not depend on the
plan length or on who shares a plan."""

import warnings
from types import SimpleNamespace

import pytest
import torch

from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.execution.decoders.llada.fused_step import threshold_step_supported
from fluxserve.backend.execution.decoders.llada.threshold import ThresholdParallelDecoder
from fluxserve.backend.execution.plan_loop import device_index
from fluxserve.backend.execution.runners.llada import plan_decode
from fluxserve.backend.execution.runners.llada.fa4 import FA4DiffusionRunner
from fluxserve.backend.metrics.block_stats import BlockStatsAccumulator
from fluxserve.backend.execution.runners.llada.utils import mask_vectors

L, MASK, EOS, VOCAB = 8, 60, 2, 64


def _spec():
    """rid: (prompt length, completion tokens before EOS, max_new_tokens, positions committed per forward)."""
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
    return [3] * prompt_len + [10 + i % 40 for i in range(n_out)] + [EOS] * (total - prompt_len - n_out)


class _Model:
    """One decode forward. ``forward_batch`` is the KV slots of the rows (``_make_decode_forward_batch``
    below); the first ``speed`` masked positions of a row get a confidence above the decoder's threshold."""

    def __init__(self):
        # tap: what LLaDA2Model leaves for the mask vector. Here [slot + 1, block start,
        # position in the block, forwards the model has run] at every position, so that a mean over the mask
        # positions of a row says which request, block and step it was taken from.
        self.model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=1), tap=None, tap_layer=0)
        self.by_slot = {}
        self.seen = {}
        self.forwards = 0
        self.head_rows = []         # --decode-head-masked: the rows of each call of the vocabulary head

    def _get_logits(self, hidden, keep_dtype=False):
        # The stand-in's hidden states are its logits and its head is the identity.
        self.head_rows.append(hidden.shape[0])
        return hidden

    def __call__(self, tokens, use_cache=True, position_ids=None, past_key_values=None, forward_batch=None):
        logits = torch.zeros(tokens.shape[0], L, VOCAB)
        for i, slot in enumerate(forward_batch.tolist()):
            rid, target, speed = self.by_slot[slot]
            start = int(position_ids[i, 0])
            assert position_ids[i].tolist() == list(range(start, start + L))
            masked = (tokens[i] == MASK).nonzero().flatten().tolist()
            for j in range(L):
                logits[i, j, target[start + j]] = 20.0 if j in masked[:speed] else 1.0
            self.seen.setdefault(rid, []).append((start, tuple(tokens[i].tolist())))
        if self.model.tap_layer:
            tap = torch.zeros(tokens.shape[0], L, 4)
            tap[:, :, 0] = (forward_batch.float() + 1)[:, None]
            tap[:, :, 1] = position_ids[:, :1].float()
            tap[:, :, 2] = torch.arange(L).float()
            tap[:, :, 3] = self.forwards
            self.model.tap = tap.view(-1, 4)            # flattened, as the model's layers return it
        self.forwards += 1
        return SimpleNamespace(logits=logits)


class _Graphs:
    """Stands in for the decode graphs of a runner started with --decode-head-masked: a replay runs the
    stand-in model up to its hidden states, in a bucket that has ``PAD`` rows more than the plan (their hidden
    states would win every decision if they were read)."""

    PAD = 3
    decode_capture_batch_sizes = (1, 2, 4, 8, 16, 32)
    decode_fallback_count = 0

    def __init__(self, runner):
        self.runner = runner

    def _hidden(self, input_ids, position_ids, slots):
        logits = self.runner.model(input_ids, position_ids=position_ids, forward_batch=slots).logits
        return torch.cat([logits, torch.full((self.PAD, L, VOCAB), 30.0)])

    def replay(self, runner, input_ids, position_ids, seq_ids, prompt_positions=None, allow_edit=None):   # FA4
        hidden = self._hidden(input_ids, position_ids, seq_ids)
        vector = mask_vectors(runner.model.model.tap, input_ids, MASK) if runner.mask_vector_layer else None
        return SimpleNamespace(logits=None, hidden=hidden, step=None, mask_vector=vector)

    def decompose_batch_size(self, n, sizes):                                                           # flashinfer
        return [n]

    def can_run_decode(self, **kwargs):
        return True

    def replay_decode(self, runner, input_ids, position_ids, forward_batch, **kwargs):
        return SimpleNamespace(hidden_states=self._hidden(input_ids, position_ids, forward_batch), x_updated=None)


def _runner(num_slots, plan_forwards, lookahead, early_stop=True, device="cpu", fused=False, cls=FA4DiffusionRunner,
            mask_layer=0, head_masked=False, configure=None):
    runner = object.__new__(cls)
    runner.device, runner.block_length = device, L
    runner.early_stop, runner.num_forwards = early_stop, 0
    runner.decoder = ThresholdParallelDecoder(temperature=0, threshold=0.9, mask_id=MASK, eos_id=EOS)
    runner.past_key_values = SimpleNamespace(layer_paged_kv=lambda _: None, page_size=L, pages_per_sequence=40)
    runner.runner_config = SimpleNamespace(max_post_steps=16)
    runner.server_args = SimpleNamespace(max_num_seqs=num_slots, decode_plan_forwards=plan_forwards,
                                         decode_plan_lookahead=lookahead)
    runner.block_stats = BlockStatsAccumulator(num_slots, device)
    runner.fa4_graph_runner = None
    runner._paged_request_slots = {}
    runner._make_decode_forward_batch = lambda seq_ids, decoding_start: seq_ids
    runner.model = _Model()
    if mask_layer:                                      # --policy-mask-profile
        runner.mask_vector_layer = runner.model.model.tap_layer = mask_layer
    if cls is not FA4DiffusionRunner:                   # the flashinfer runner (test_plan_decode_flashinfer.py)
        runner.flashinfer_graph_runner = None
        runner.runner_config = SimpleNamespace(max_post_steps=16, enable_decode_cuda_graph=False,
                                               attention_backend="flashinfer", kv_cache_layout="paged",
                                               flashinfer_cache_mode="paged", decode_cuda_graph_mode="padded")
        runner._update_finished_kv_cache = lambda *args, **kwargs: None     # the stand-in model returns no KV
    if fused:                                           # --decode-fused-step
        assert threshold_step_supported(runner.decoder)
        runner.fused_decode = True
        runner.fused_overflow = torch.zeros((), dtype=torch.long)
    if head_masked:                                     # --decode-head-masked
        runner.head_masked, runner.head_positions = True, [0, 0]
        if cls is FA4DiffusionRunner:
            runner.fa4_graph_runner = _Graphs(runner)
        else:
            runner.flashinfer_graph_runner = _Graphs(runner)
            runner.runner_config.enable_decode_cuda_graph = True
    if configure is not None:                           # a test's own settings (test_plan_fuse_commit.py)
        configure(runner)
    return runner


def _serve(plan_forwards, lookahead=2, rows_per_plan=None, num_slots=None, early_stop=True, fused=False,
           cls=FA4DiffusionRunner, mask_layer=0, head_masked=False, prompts=None, configure=None):
    """The engine loop and the scheduler's page accounting, as in ``test_plan_decode.py``; KV slots are
    taken at a request's first plan and given back at its end, as ``execute_paged_forward_plan`` does.
    ``prompts``: rid -> prompt tokens in place of the spec's (of the spec's length)."""
    spec = _spec()
    order = list(spec)
    num_slots = num_slots or len(order)
    runner = _runner(num_slots, plan_forwards, lookahead, early_stop, fused=fused, cls=cls, mask_layer=mask_layer,
                     head_masked=head_masked, configure=configure)
    prompts = prompts or {}
    states = {rid: RequestState(rid=rid, input_ids=list(prompts.get(rid, [3] * spec[rid][0])),
                                max_new_tokens=spec[rid][2]) for rid in order}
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
        assert runner.early_stop is early_stop          # the plan loop puts the runner's setting back
        plans += 1
        for r in results:
            st = states[r.rid]
            if r.mask_vector is not None:               # (plan, vector, the request's KV slot at that plan)
                out[r.rid].setdefault("mask_vectors", []).append(
                    (plans, r.mask_vector, runner._paged_request_slots[r.rid]))
            blocks = r.blocks_stats if r.decode_blocks is not None else [r.block_stats]
            for _ in blocks:
                st.mark_decode_block_done()
            out[r.rid]["blocks"] += blocks
            for key, value in (("fused", r.fused_blocks), ("dropped", r.fused_dropped)):
                out[r.rid][key] = out[r.rid].get(key, 0) + value
            out[r.rid].setdefault("fused_start", []).append((r.block_forwards, r.block_fused_start))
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


REFERENCE = None


def _reference():
    global REFERENCE
    if REFERENCE is None:
        REFERENCE = _serve(0)
    return REFERENCE


def test_the_block_synchronous_loop_gives_the_expected_outputs():
    out, runner = _reference()
    for rid, (prompt_len, n_out, max_new, _) in _spec().items():
        assert out[rid]["tokens"] == [10 + i % 40 for i in range(min(n_out, max_new))], rid
        assert out[rid]["reason"] == ("stop" if n_out < max_new else "length"), rid
    assert [steps for steps, _ in out["b"]["blocks"]] == [4, 5, 5, 5, 5]


@pytest.mark.parametrize("plan_forwards", [1, 2, 3, 5, 16])
@pytest.mark.parametrize("lookahead", [1, 2])
@pytest.mark.parametrize("rows_per_plan,num_slots", [(None, None), (2, None), (2, 3), (1, 2)])
def test_plans_match_the_block_synchronous_loop(plan_forwards, lookahead, rows_per_plan, num_slots):
    ref, ref_runner = _reference()
    out, runner = _serve(plan_forwards, lookahead, rows_per_plan, num_slots)
    for rid in ref:
        assert out[rid]["tokens"] == ref[rid]["tokens"], rid
        assert out[rid]["reason"] == ref[rid]["reason"], rid
        assert len(out[rid]["blocks"]) == len(ref[rid]["blocks"]), rid
        for (steps, feats), (ref_steps, ref_feats) in zip(out[rid]["blocks"], ref[rid]["blocks"]):
            assert steps == ref_steps, rid          # the steps of a block add up across pauses
            assert feats == pytest.approx(ref_feats, rel=1e-5, abs=1e-6), rid
        # every forward of the request had the input it has in the reference: nothing is lost in a pause
        assert runner.model.seen[rid] == ref_runner.model.seen[rid], rid


@pytest.mark.parametrize("plan_forwards", [0, 1, 3, 16])
@pytest.mark.parametrize("rows_per_plan,num_slots", [(None, None), (2, 3)])
def test_the_fused_decode_step_changes_nothing(plan_forwards, rows_per_plan, num_slots):
    # one read of the logits instead of argmax, softmax and gather (decoders/llada/fused_step.py): the same
    # tokens, the same forwards, the same statistics, in the block-synchronous loop and in plans
    ref, ref_runner = _reference()
    out, runner = _serve(plan_forwards, 2, rows_per_plan, num_slots, fused=True)
    for rid in ref:
        assert out[rid]["tokens"] == ref[rid]["tokens"], rid
        assert out[rid]["reason"] == ref[rid]["reason"], rid
        assert [steps for steps, _ in out[rid]["blocks"]] == [steps for steps, _ in ref[rid]["blocks"]], rid
        for (_, feats), (_, ref_feats) in zip(out[rid]["blocks"], ref[rid]["blocks"]):
            assert feats == pytest.approx(ref_feats, rel=1e-4, abs=1e-5), rid
        assert runner.model.seen[rid] == ref_runner.model.seen[rid], rid
    # the server's metrics carry the counter; 0 = every commit was decided as the reference decides it
    from fluxserve.backend.engine.executor import BlockDiffusionExecutor

    assert BlockDiffusionExecutor(runner, None).runner_stats()["fused_exact_overflow"] == 0
    assert "fused_exact_overflow" not in BlockDiffusionExecutor(ref_runner, None).runner_stats()


def _masked_positions(runner):
    """Masked positions over all the forwards the stand-in model ran, from the inputs it recorded."""
    return sum(tokens.count(MASK) for seen in runner.model.seen.values() for _, tokens in seen)


def _head_rows_are_the_masked_positions(runner, masked):
    rows = runner.model.head_rows
    assert 0 not in rows and 1 not in rows              # no call without a masked position, none with one row
    assert masked <= sum(rows) <= masked + rows.count(2)    # a forward with one masked position gets a second row


@pytest.mark.parametrize("plan_forwards", [0, 1, 3, 16])
@pytest.mark.parametrize("rows_per_plan,num_slots", [(None, None), (2, 3)])
@pytest.mark.parametrize("mask_layer", [0, 12])
def test_the_head_for_the_masked_positions_changes_nothing(plan_forwards, rows_per_plan, num_slots, mask_layer):
    # --decode-head-masked: the decode graph ends at the hidden states and the head runs on the rows the step
    # reads. Tokens, forwards and statistics are those of the loop that computes every position's logits.
    ref, ref_runner = _reference()
    out, runner = _serve(plan_forwards, 2, rows_per_plan, num_slots, fused=True, head_masked=True,
                         mask_layer=mask_layer)
    for rid in ref:
        assert out[rid]["tokens"] == ref[rid]["tokens"], rid
        assert out[rid]["reason"] == ref[rid]["reason"], rid
        assert [steps for steps, _ in out[rid]["blocks"]] == [steps for steps, _ in ref[rid]["blocks"]], rid
        for (_, feats), (_, ref_feats) in zip(out[rid]["blocks"], ref[rid]["blocks"]):
            assert feats == pytest.approx(ref_feats, rel=1e-4, abs=1e-5), rid
        assert runner.model.seen[rid] == ref_runner.model.seen[rid], rid
        assert len(out[rid].get("mask_vectors", [])) == (1 if mask_layer else 0), rid
    # the head saw the masked positions of every forward and nothing else
    masked, positions = _masked_positions(runner), sum(len(seen) for seen in runner.model.seen.values()) * L
    assert runner.head_positions == [masked, positions] and 0 < masked < positions
    _head_rows_are_the_masked_positions(runner, masked)
    from fluxserve.backend.engine.executor import BlockDiffusionExecutor

    stats = BlockDiffusionExecutor(runner, None).runner_stats()
    assert (stats["head_masked_positions"], stats["head_forward_positions"]) == (masked, positions)
    assert stats["fused_exact_overflow"] == 0
    assert "head_masked_positions" not in BlockDiffusionExecutor(ref_runner, None).runner_stats()


@pytest.mark.parametrize("runner_name", ["fa4", "flashinfer"])
@pytest.mark.parametrize("plan_forwards,rows_per_plan,num_slots", [(1, None, None), (3, 2, 3), (16, None, None), (2, 1, 2)])
def test_the_plan_loop_gives_the_masked_head_its_count(monkeypatch, runner_name, plan_forwards, rows_per_plan,
                                                        num_slots):
    # In a plan every masked-head step gets its count from the previous
    # forward's host read (or, for a row that takes its slot, from the request), always the block's own count,
    # so the head waits for nothing and decodes as before.
    from fluxserve.backend.execution.runners.llada import flashinfer, paged

    cls = FA4DiffusionRunner if runner_name == "fa4" else flashinfer.FlashInferDiffusionRunner
    calls, real = [], paged.threshold_step_masked       # both runners take the step from their shared base

    def spy(block, hidden, head, mask_id, threshold, **kw):
        calls.append((kw.get("n"), int((block == mask_id).sum())))
        return real(block, hidden, head, mask_id, threshold, **kw)

    monkeypatch.setattr(paged, "threshold_step_masked", spy)
    ref, _ = _reference()
    out, runner = _serve(plan_forwards, 2, rows_per_plan, num_slots, fused=True, head_masked=True, cls=cls)
    assert {rid: o["tokens"] for rid, o in out.items()} == {rid: o["tokens"] for rid, o in ref.items()}
    assert calls and all(known is not None and known == actual for known, actual in calls), calls[:20]
    assert int(runner._head_mismatch) == 0 and "_next_masked" not in runner.__dict__


@pytest.mark.parametrize("error", [1, -1])
def test_a_wrong_count_decides_nothing_and_decoding_goes_on(monkeypatch, caplog, error):
    # A known count that is not the block's would leave masked positions without logits (one too few) or read one
    # too many: that forward decides nothing, the next host read brings the device's counts, and the request
    # decodes the reference's tokens one forward later.
    def load(self, rows, stats, _load=plan_decode.PlanState.load):
        _load(self, rows, stats)
        for r in rows:
            self.mask_count[r.slot] = max(0, self.mask_count[r.slot] + error)

    monkeypatch.setattr(plan_decode.PlanState, "load", load)
    ref, _ = _reference()
    with caplog.at_level("WARNING"):
        out, runner = _serve(2, 2, None, None, fused=True, head_masked=True)
    assert {rid: o["tokens"] for rid, o in out.items()} == {rid: o["tokens"] for rid, o in ref.items()}
    assert {rid: o["reason"] for rid, o in out.items()} == {rid: o["reason"] for rid, o in ref.items()}
    assert "decided nothing" in caplog.text and int(runner._head_mismatch) == 0


def test_a_prompt_that_holds_the_mask_token_counts_it():
    # A prompt's tail is the first block's start: a mask token the prompt quotes there is a masked position of that
    # block, and the count a request's first plan gives the masked head includes it.
    prompts = {"b": [3] * 17 + [MASK] + [3]}            # 19 tokens: the first block holds positions 16..23
    full, _ = _serve(2, fused=True, prompts=prompts)
    masked, runner = _serve(2, fused=True, head_masked=True, prompts=prompts)
    assert {rid: o["tokens"] for rid, o in masked.items()} == {rid: o["tokens"] for rid, o in full.items()}
    assert int(runner._head_mismatch) == 0
    ps = plan_decode.plan_state(_runner(2, 2, 2))
    row = SimpleNamespace(slot=1, start=16, state=RequestState(rid="b", input_ids=prompts["b"], max_new_tokens=8))
    ps.load([row], None)
    assert ps.mask_count[1] == 1 + (L - 3)


def test_a_trace_gets_every_positions_logits(monkeypatch):
    # the calibration trace reads the logits of whole blocks: with a tracer the head runs on every position
    from fluxserve.backend.execution.runners.llada import fa4

    seen = []
    tracer = SimpleNamespace(event=lambda: 0, on_logits=lambda seq, block, logits, *a: seen.append(logits.shape),
                             on_step_end=lambda *a: None)
    monkeypatch.setattr(fa4, "get_decode_tracer", lambda: tracer)
    out, runner = _serve(0, fused=True, head_masked=True)
    ref, _ = _reference()
    assert {rid: o["tokens"] for rid, o in out.items()} == {rid: o["tokens"] for rid, o in ref.items()}
    assert seen and all(shape[1:] == (L, VOCAB) for shape in seen)
    assert runner.head_positions == [0, 0]


def test_the_runner_setting_for_early_stop_does_not_change_a_plan():
    on, _ = _serve(3, 2, 2, 3, early_stop=True)
    off, _ = _serve(3, 2, 2, 3, early_stop=False)
    assert {rid: o["tokens"] for rid, o in on.items()} == {rid: o["tokens"] for rid, o in off.items()}


def test_a_request_is_written_to_its_slot_once(monkeypatch):
    loaded = []
    load = plan_decode.PlanState.load
    monkeypatch.setattr(plan_decode.PlanState, "load",
                        lambda self, rows, stats: (loaded.extend(r.rid for r in rows), load(self, rows, stats))[1])
    out, runner = _serve(1, 2, 2, 3)                # 7 requests on 3 slots, 2 rows per forward
    assert sorted(loaded) == sorted(_spec())
    assert runner._plan_state.owner == [None] * 3   # ended requests leave nothing behind


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_plan_of_paused_rows_synchronizes_once_per_forward():
    # Host-device syncs are what a short plan pays for. A forward in which no block
    # finishes reads one tensor (which rows finished); plans whose rows did not change add no copy.
    num_slots, device = 8, "cuda"
    runner = SimpleNamespace(
        block_length=L, device=device, decoder=SimpleNamespace(mask_id=MASK, eos_id=EOS, eos_ids=(EOS,)),
        past_key_values=SimpleNamespace(page_size=L, pages_per_sequence=40), block_stats=None,
        model=SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=1))),
        server_args=SimpleNamespace(max_num_seqs=num_slots),
        _make_decode_loop_state=lambda n: (SimpleNamespace(max_block_iters=10**6), None),
    )
    states = {f"r{i}": RequestState(rid=f"r{i}", input_ids=[3] * (8 + i), max_new_tokens=64) for i in range(4)}
    rids = list(states)
    op = SimpleNamespace(request_ids=rids, occupied_pages=[[0] * 4 for _ in rids])
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "")

    def forward_step(x, seq_ids, decoding_start, total_length, num_layers, prompt_lengths, edit_budget, row_state):
        x[seq_ids] = x.select_seqs(seq_ids).data      # device work only; no block finishes

    def plan(forwards):
        return plan_decode.run_decode_plan(runner, op, 0, list(range(4)), states, tokenizer, forward_step,
                                           max_forwards=forwards, lookahead=2)

    plan(1)                                         # the requests take their slots
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        for forwards in (1, 1, 4):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                results = plan(forwards)
            syncs = [w for w in caught if "synchron" in str(w.message).lower()]
            assert len(syncs) == forwards, [str(w.message) for w in caught]
            assert all(r.block_forwards > 0 and not r.token_ids for r in results)
    finally:
        torch.cuda.set_sync_debug_mode("default")


# --- the mask vector of a request: its first denoising step, reported once -------

@pytest.mark.parametrize("plan_forwards", [1, 3, 16])
@pytest.mark.parametrize("rows_per_plan,num_slots", [(None, None), (2, None), (2, 3), (1, 2)])
@pytest.mark.parametrize("fused", [False, True])
def test_every_request_reports_the_mask_vector_of_its_first_step_once(plan_forwards, rows_per_plan, num_slots, fused):
    ref, ref_runner = _reference()
    out, runner = _serve(plan_forwards, 2, rows_per_plan, num_slots, fused=fused, mask_layer=12)
    for rid, (prompt_len, _, _, _) in _spec().items():
        assert out[rid]["tokens"] == ref[rid]["tokens"], rid        # the tap changes nothing else
        assert runner.model.seen[rid] == ref_runner.model.seen[rid], rid
        assert len(out[rid]["mask_vectors"]) == 1, rid
        _, vector, own_slot = out[rid]["mask_vectors"][0]
        assert vector.dtype == "float32" and vector.shape == (4,)
        slot, start, position, _ = vector.tolist()
        assert slot == own_slot + 1, rid                # the row of the forward was the request's own
        # block 0 starts at the page-aligned prefix of the prompt; its mask positions are the ones after the prompt
        tail = prompt_len % L
        assert start == prompt_len - tail, rid
        assert position == pytest.approx((tail + L - 1) / 2), rid


def test_the_mask_vector_comes_with_the_plan_of_the_first_forward():
    # plans of one forward and one row: the vector of a request is in the results of its first plan, and the
    # step it was taken at is the forward of that plan, also when other requests ran in between
    out, runner = _serve(1, 2, rows_per_plan=1, num_slots=len(_spec()), mask_layer=12)
    firsts = sorted((o["mask_vectors"][0][0], int(o["mask_vectors"][0][1][3])) for o in out.values())
    assert [plan - 1 for plan, _ in firsts] == [forward for _, forward in firsts]
    assert len({plan for plan, _ in firsts}) == len(_spec())


def test_no_mask_vector_without_the_option():
    out, runner = _serve(3, 2, 2, 3)
    assert all("mask_vectors" not in o for o in out.values())
    assert runner.last_mask_vector is None and runner.model.model.tap is None


def test_mask_vectors_is_the_mean_over_the_mask_positions():
    from fluxserve.backend.execution.runners.llada.utils import mask_vectors

    torch.manual_seed(0)
    tap = torch.randn(3 * L, 5, dtype=torch.float64).to(torch.bfloat16)
    ids = torch.full((3, L), MASK)
    ids[0, :3] = 7                                      # a prompt tail of three tokens
    ids[1] = 9                                          # a row without masks (a refresh forward)
    got = mask_vectors(tap, ids, MASK)
    rows = tap.view(3, L, 5).float()
    assert got.dtype == torch.float32 and got.shape == (3, 5)
    assert torch.allclose(got[0], rows[0, 3:].mean(0), atol=1e-6)
    assert torch.equal(got[1], torch.zeros(5))
    assert torch.allclose(got[2], rows[2].mean(0), atol=1e-6)
    assert torch.equal(mask_vectors(tap.view(3, L, 5), ids, MASK), got)



# --- the first forward's mask vectors without a host wait ------------------------

@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
def test_the_device_index_has_the_values(device):
    got = device_index([4, 0, 7], device)
    assert got.dtype == torch.long and got.device.type == device and got.tolist() == [4, 0, 7]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_first_forwards_mask_vectors_add_no_host_wait():
    # Rows at their request's first step leave their mask vectors. The copy is queued behind
    # the forward: the plan waits once per forward and once for the results' read of the vectors. The index built
    # with torch.tensor(..., device="cuda") waited for the forward as well.
    num_slots, device, D = 8, "cuda", 4
    runner = SimpleNamespace(
        block_length=L, device=device, decoder=SimpleNamespace(mask_id=MASK, eos_id=EOS, eos_ids=(EOS,)),
        past_key_values=SimpleNamespace(page_size=L, pages_per_sequence=40), block_stats=None,
        model=SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=1))),
        server_args=SimpleNamespace(max_num_seqs=num_slots), mask_vector_layer=12, last_mask_vector=None,
        _make_decode_loop_state=lambda n: (SimpleNamespace(max_block_iters=10**6), None),
    )
    states = {f"r{i}": RequestState(rid=f"r{i}", input_ids=[3] * (8 + i), max_new_tokens=64) for i in range(4)}
    rids = list(states)
    op = SimpleNamespace(request_ids=rids, occupied_pages=[[0] * 4 for _ in rids])
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "")

    def forward_step(x, seq_ids, decoding_start, total_length, num_layers, prompt_lengths, edit_budget, row_state):
        x[seq_ids] = x.select_seqs(seq_ids).data      # device work only; no block finishes
        torch.cuda._sleep(1_000_000)                  # still running when the host goes on
        runner.last_mask_vector = (seq_ids.float() + 1)[:, None].expand(-1, D).contiguous()

    def plan(forwards):
        for state in states.values():               # every row at its request's first step again
            state.partial_block_forwards = 0
        return plan_decode.run_decode_plan(runner, op, 0, list(range(4)), states, tokenizer, forward_step,
                                           max_forwards=forwards, lookahead=2)

    plan(1)                                         # the requests take their slots
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        for forwards in (1, 3):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                results = plan(forwards)
            syncs = [w for w in caught if "synchron" in str(w.message).lower()]
            assert len(syncs) == forwards + 1, [str(w.message) for w in caught]
            assert [r.mask_vector.tolist() for r in results] == [[float(slot + 1)] * D for slot in range(4)]
        with pytest.raises(RuntimeError):           # the index as it was built: a wait of its own
            torch.cuda.set_sync_debug_mode("error")
            torch.tensor([0, 1], dtype=torch.long, device=device)
    finally:
        torch.cuda.set_sync_debug_mode("default")
