"""--decode-fuse-commit: a block's commit runs in the forward of the next block's first step (runners/llada/plan_decode.py).

The harnesses of ``test_plan_decode_fa4.py`` (the threshold decoder) and ``test_plan_decode_editing.py`` (the editing
decoders) run the FA4 runner's own decode step on the CPU; only the model is a stand-in. Here the stand-in also keeps a
paged KV of its own: a forward writes every row's tokens into it before any row's logits, as a layer writes every row's
keys before any row attends, and a row whose visible prefix still holds a mask there (a block whose commit it did not
see) commits a wrong token at each masked position. A run with the option must then give the tokens, finish reasons,
block statistics and per-request model inputs of the same run without it, one forward less on a request's path for
every block whose commit ran with the next block's first step."""

from types import SimpleNamespace

import pytest
import torch

import test_diffusion_gemma_serving as gemma
import test_plan_decode_editing as editing
import test_plan_decode_fa4 as threshold
from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.execution.runners.llada import plan_decode
from fluxserve.backend.layers.attention.metadata import build_block_diffusion_paged_metadata
from fluxserve.backend.metrics.block_stats import BlockStatsAccumulator

L, MASK = threshold.L, threshold.MASK
WRONG = 59


class _KV:
    """A stand-in's paged KV (one dict a slot, reset when another request takes the slot) and the calls per request."""

    def __init__(self):
        self.kv, self.owner, self.calls, self.stale = {}, {}, {}, 0

    def write(self, rids, slots, tokens, position_ids):
        for i, (rid, slot) in enumerate(zip(rids, slots)):
            if self.owner.get(slot) != rid:
                self.owner[slot], self.kv[slot] = rid, {}
            for j in range(tokens.shape[1]):
                self.kv[slot][int(position_ids[i, j])] = int(tokens[i, j])
        for rid in set(rids):
            self.calls[rid] = self.calls.get(rid, 0) + 1

    def corrupt_stale(self, logits, slots, tokens, position_ids):
        for i, slot in enumerate(slots):
            start = int(position_ids[i, 0])
            if any(self.kv[slot].get(p) == MASK for p in range(start)):
                self.stale += 1
                masked = (tokens[i] == MASK).nonzero().flatten()
                logits[i, masked] = 0.0
                logits[i, masked, WRONG] = 20.0


class _ThresholdKVModel(threshold._Model):
    def __init__(self, tap_layer=0):
        super().__init__()
        self.model.tap_layer = tap_layer
        self.paged = _KV()

    def __call__(self, tokens, use_cache=True, position_ids=None, past_key_values=None, forward_batch=None):
        slots = forward_batch.tolist()
        self.paged.write([self.by_slot[s][0] for s in slots], slots, tokens, position_ids)
        out = super().__call__(tokens, use_cache, position_ids, past_key_values, forward_batch)
        self.paged.corrupt_stale(out.logits, slots, tokens, position_ids)
        return out


class _EditingKVModel(editing._Model):
    def __init__(self, levenshtein):
        super().__init__(levenshtein)
        self.paged = _KV()

    def __call__(self, tokens, use_cache=True, position_ids=None, past_key_values=None, forward_batch=None):
        slots = forward_batch.tolist()
        self.paged.write([self.by_slot[s][0] for s in slots], slots, tokens, position_ids)
        out = super().__call__(tokens, use_cache, position_ids, past_key_values, forward_batch)
        self.paged.corrupt_stale(out.logits, slots, tokens, position_ids)
        return out


def _configure(fuse, max_rows=None, levenshtein=None):
    """The runner settings of --decode-fuse-commit (FA4DiffusionRunner.__init__) on a harness's runner, and the
    KV-keeping stand-in; ``fuse`` False keeps only the stand-in (the reference)."""

    def configure(runner):
        n = int(runner.server_args.max_num_seqs)
        if levenshtein is None:
            runner.model = _ThresholdKVModel(runner.model.model.tap_layer)
        else:
            runner.model = _EditingKVModel(levenshtein)
        if not fuse:
            return
        # the runner's settings from its server arguments, as FA4DiffusionRunner.__init__ takes them
        args = SimpleNamespace(max_num_seqs=n, max_forward_batch=n, decode_fuse_commit=True,
                               decode_fuse_rows=n if max_rows is None else max_rows - n)
        runner.fuse_max_rows, runner.fuse_lanes = plan_decode.fuse_settings(
            args, SimpleNamespace(enable_decode_cuda_graph=False))
        runner.fuse_commit = runner.fuse_lanes > 0
        runner.block_stats = BlockStatsAccumulator(n + runner.fuse_lanes, runner.device)
        runner._make_decode_forward_batch = lambda seq_ids, decoding_start, slots=None: (
            seq_ids if slots is None else slots)

    return configure


def _same_inputs(seen, ref, dropped, rid):
    """``seen`` is ``ref`` with ``dropped`` inputs more, each a whole block of masks (a dropped next-block step)."""
    assert len(seen) == len(ref) + dropped, rid
    extra, k = 0, 0
    for entry in seen:
        if k < len(ref) and entry == ref[k]:
            k += 1
            continue
        assert set(entry[1]) == {MASK}, (rid, entry)
        extra += 1
    assert k == len(ref) and extra == dropped, rid


def _same_requests(out, runner, ref, ref_runner, rel=1e-5, abs_=1e-6):
    for rid in ref:
        assert out[rid]["tokens"] == ref[rid]["tokens"], rid
        assert out[rid]["reason"] == ref[rid]["reason"], rid
        assert [s for s, _ in out[rid]["blocks"]] == [s for s, _ in ref[rid]["blocks"]], rid
        for (_, feats), (_, ref_feats) in zip(out[rid]["blocks"], ref[rid]["blocks"]):
            assert feats == pytest.approx(ref_feats, rel=rel, abs=abs_), rid
        # the same inputs in the same order: a commit and the next block's first step, now in one forward; a dropped
        # next-block step is one input more, the next block's masks, which its real first step then sees again
        _same_inputs(runner.model.seen[rid], ref_runner.model.seen[rid], out[rid].get("dropped", 0), rid)
        assert runner.model.paged.calls[rid] == ref_runner.model.paged.calls[rid] - out[rid].get("fused", 0), rid
    assert runner.model.paged.stale == ref_runner.model.paged.stale == 0


VARIANTS = {"plain": {}, "fused": {"fused": True}, "head_masked": {"fused": True, "head_masked": True}}


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("plan_forwards", [1, 2, 3, 16])
@pytest.mark.parametrize("lookahead", [2, 3])
@pytest.mark.parametrize("rows_per_plan,num_slots", [(None, None), (2, 3), (1, 2)])
def test_llada20_commits_with_the_next_blocks_first_step(variant, plan_forwards, lookahead, rows_per_plan, num_slots):
    kw = VARIANTS[variant]
    ref, ref_runner = threshold._serve(plan_forwards, lookahead, rows_per_plan, num_slots, configure=_configure(False),
                                       **kw)
    out, runner = threshold._serve(plan_forwards, lookahead, rows_per_plan, num_slots, configure=_configure(True),
                                   **kw)
    _same_requests(out, runner, ref, ref_runner, rel=1e-4, abs_=1e-5)
    fused = {rid: o.get("fused", 0) for rid, o in out.items()}
    assert sum(fused.values()) > 0 and not any(o.get("dropped", 0) for o in out.values())
    # a request's last block, and a block that ends the request with an EOS, run their commit alone
    for rid, o in out.items():
        assert fused[rid] <= len(o["blocks"]) - 1, rid
    if kw.get("head_masked"):                           # the head saw every masked position, the next blocks' too
        masked = threshold._masked_positions(runner)
        assert runner.head_positions[0] == masked
        threshold._head_rows_are_the_masked_positions(runner, masked)
        assert int(runner._head_mismatch) == 0


@pytest.mark.parametrize("kind", ["joint", "levenshtein"])
@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("plan_forwards", [1, 2, 5])
@pytest.mark.parametrize("rows_per_plan,num_slots", [(None, None), (2, 3)])
def test_the_editing_decoders_drop_a_next_block_step_when_the_commit_edits(kind, graphs, plan_forwards, rows_per_plan,
                                                                          num_slots):
    # LLaDA2.1 / 2.2: the commit's forward is also the check that the block no longer changes. A next-block step run
    # next to a forward that still edits the block is dropped: the block's tokens, edits and statistics, and the next
    # block's first input (all masks), are those of the run without the option
    lev = kind == "levenshtein"
    ref, ref_runner = editing._serve(kind, plan_forwards, rows_per_plan, num_slots, graphs=graphs,
                                     configure=_configure(False, levenshtein=lev))
    out, runner = editing._serve(kind, plan_forwards, rows_per_plan, num_slots, graphs=graphs,
                                 configure=_configure(True, levenshtein=lev))
    _same_requests(out, runner, ref, ref_runner, rel=1e-4, abs_=1e-5)
    assert sum(o["fused"] for o in out.values()) > 0
    assert sum(o["dropped"] for o in out.values()) > 0      # the stand-in edits blocks whose masks are all decided


def test_with_plans_of_one_forward_every_block_but_the_last_commits_with_the_next():
    # Pages for two blocks ahead are held at every plan (lookahead 3), and every forward has room: the only blocks
    # that commit alone are a request's last one
    out, runner = threshold._serve(1, 3, configure=_configure(True))
    for rid, o in out.items():
        assert o["fused"] == len(o["blocks"]) - 1, rid


def test_a_forward_without_a_free_row_runs_no_next_block_step():
    # The rows a forward holds above its live rows (--decode-fuse-rows, within the largest graph) bound the next-block
    # steps; a row whose block still has masked positions, or whose pages end with its block, takes none
    runner = threshold._runner(3, 1, 3, configure=_configure(True, max_rows=4))
    model = plan_decode.LLaDAPlanModel(runner, forward_step=None)
    rows = [SimpleNamespace(slot=i, start=8, cover=64, tokens=[],
                            state=RequestState(rid=str(i), input_ids=[3] * 5, max_new_tokens=64)) for i in range(3)]
    for r in rows:
        model.ps.mask_count[r.slot] = 0
    assert model.transitions(rows) == rows[:1]          # 4 rows: one free
    assert model.transitions(rows[:2]) == rows[:2]
    model.max_rows = 3
    assert model.transitions(rows) == []
    model.max_rows = 4
    model.ps.mask_count[0] = 2
    rows[1].cover = 16
    assert model.transitions(rows[:2]) == []
    rows[1].cover = 24
    assert model.transitions(rows[:2]) == rows[1:2]


def test_a_request_that_ends_in_its_block_takes_no_next_block_step():
    # "d" stops at its token limit and the others at an EOS: none of them ran a step past its last block
    out, runner = threshold._serve(1, 3, configure=_configure(True))
    last = {rid: max(start for start, _ in seen) for rid, seen in runner.model.seen.items()}
    ref, ref_runner = threshold._serve(1, 3, configure=_configure(False))
    assert last == {rid: max(start for start, _ in seen) for rid, seen in ref_runner.model.seen.items()}


def test_two_rows_of_one_slot_see_the_commit_and_the_next_block():
    # The metadata of a commit row and its next block's row in one slot: the first attends up to its block's end and
    # not into the next, the second up to its own end, over the commit's fresh keys; their KV slots are disjoint.
    # A dense attention over the paged cache that writes every row before any row attends gives the second row what
    # it gets one forward later, after the commit was written alone.
    block, page = 16, 16
    page_table = torch.tensor([[3, 4, 5, 6], [3, 4, 5, 6]], dtype=torch.int32)
    meta = build_block_diffusion_paged_metadata(phase="decode", q_offsets=torch.tensor([16, 32]),
                                                q_lens=torch.tensor([block, block]), page_table=page_table,
                                                max_input_len=block, block_length=block, page_size=page)
    assert meta.kv_lens.tolist() == [32, 48]
    slots = meta.slot_mapping.view(2, block)
    assert slots[0].tolist() == list(range(4 * page, 5 * page)) and slots[1].tolist() == list(range(5 * page, 6 * page))

    torch.manual_seed(0)
    d = 8
    cache_k = torch.randn(8 * page, d)
    cache_v = torch.randn(8 * page, d)
    q = torch.randn(2, block, d)
    k_new, v_new = torch.randn(2, block, d), torch.randn(2, block, d)

    def attend(rows, cache_k, cache_v):
        cache_k, cache_v = cache_k.clone(), cache_v.clone()
        for i in rows:                                  # every row's keys first
            cache_k[slots[i]] = k_new[i]
            cache_v[slots[i]] = v_new[i]
        out = {}
        for i in rows:
            kv = meta.kv_lens[i].item()
            pos = torch.arange(kv)
            idx = page_table[i, pos // page].long() * page + pos % page
            weights = torch.softmax(q[i] @ cache_k[idx].T, dim=-1)
            out[i] = weights @ cache_v[idx]
        return out, cache_k, cache_v

    together, _, _ = attend([0, 1], cache_k, cache_v)
    alone0, k1, v1 = attend([0], cache_k, cache_v)
    alone1, _, _ = attend([1], k1, v1)
    assert torch.allclose(together[0], alone0[0]) and torch.allclose(together[1], alone1[1])


def _launch(*extra):
    from fluxserve.cli.launch import build_parser

    return build_parser().parse_args(["launch", "--model", "m", "--scheduler-policy", "paged", "--attention-backend",
                                      "fa4", "--kv-cache-layout", "paged", "--max-num-seqs", "64",
                                      "--max-forward-batch", "16", *extra])


def _fuse_errors(args, family):
    """The --decode-fuse-commit rules of ``fluxserve launch`` that ``args`` violate."""
    from fluxserve.cli.launch_checks import RULES

    return [rule[2] for rule in RULES if isinstance(rule, tuple) and "--decode-fuse" in rule[2] and rule[1](args, family)]


def test_the_launch_flags_and_where_they_are_refused():
    from fluxserve.cli.family import Family

    off = _launch()
    assert off.decode_fuse_commit is False and off.decode_fuse_rows == 0 and not _fuse_errors(off, Family())
    on = _launch("--decode-plan-forwards", "2", "--decode-fuse-commit", "--decode-fuse-rows", "8")
    assert not _fuse_errors(on, Family()) and not _fuse_errors(on, Family(gemma=True))
    assert any("Nemotron" in e for e in _fuse_errors(on, Family(nemotron=True)))
    assert _fuse_errors(on, Family(idlm=True))
    assert any("--decode-plan-forwards" in e for e in _fuse_errors(_launch("--decode-fuse-commit"), Family()))
    assert _fuse_errors(_launch("--decode-plan-forwards", "2", "--decode-fuse-rows", "8"), Family())
    flashinfer = _launch("--decode-plan-forwards", "2", "--decode-fuse-commit")
    flashinfer.attention_backend = "flashinfer"
    assert _fuse_errors(flashinfer, Family()) and not _fuse_errors(flashinfer, Family(gemma=True))
    on.gemma_window_kv = True
    assert any("--gemma-window-kv" in e for e in _fuse_errors(on, Family(gemma=True)))


def test_graphs_and_rows_follow_the_fused_rows():
    from fluxserve.cli.family import Family
    from fluxserve.cli.launch_checks import _check_graph_sizes, fused_graph_rows
    from fluxserve.backend.execution.plan_loop import fused_forward_rows

    on = _launch("--decode-plan-forwards", "2", "--decode-fuse-commit", "--decode-fuse-rows", "8")
    assert fused_graph_rows(on, Family()) == 8 and fused_graph_rows(on, Family(gemma=True)) == 0
    assert fused_graph_rows(_launch("--decode-plan-forwards", "2"), Family()) == 0
    on.max_model_len, on.block_length = 4096, 64        # as normalize_family leaves them
    on.cuda_graph_capture_bs = [1, 2, 24]
    _check_graph_sizes(on, Family())                    # 16 + 8 rows
    on.cuda_graph_capture_bs = [1, 2, 26]
    with pytest.raises(ValueError, match="decode-fuse-rows"):
        _check_graph_sizes(on, Family())
    server = SimpleNamespace(max_num_seqs=64, max_forward_batch=16, decode_fuse_commit=True, decode_fuse_rows=8)
    assert fused_forward_rows(server) == 24
    assert fused_forward_rows(SimpleNamespace(max_num_seqs=64, max_forward_batch=16)) == 0
    graphs = SimpleNamespace(enable_decode_cuda_graph=True, cuda_graph_capture_batch_sizes=(1, 2, 4, 20),
                             supported_batch_sizes=())
    assert plan_decode.fuse_settings(server, graphs) == (20, 10)        # within the largest graph
    assert plan_decode.fuse_settings(server, SimpleNamespace(enable_decode_cuda_graph=False)) == (24, 12)
    server.max_forward_batch = 4
    server.decode_fuse_rows = 60
    assert plan_decode.fuse_settings(server, SimpleNamespace(enable_decode_cuda_graph=False)) == (64, 4)


def test_a_block_that_began_with_its_commit_is_at_a_boundary_for_block_boundary_rows():
    # --block-boundary-rows pins a request the plan left inside a block. A block whose first forward also committed the
    # block before it has cost the request's path nothing yet: the request is at a block boundary until that block
    # takes a forward of its own, as it was without the option
    import asyncio

    from fluxserve.backend.engine.async_llm import AsyncLLM
    from fluxserve.backend.engine.executor import ForwardStepResult
    from fluxserve.backend.utils.server_args import ServerArgs

    def result(rid, forwards, fused):
        return ForwardStepResult(rid=rid, token_ids=[5], decode_blocks=1, blocks_stats=[(3, {})], update_reserve=True,
                                 forwards=forwards, block_forwards=forwards, block_fused_start=fused, fused_blocks=fused)

    class Executor:
        def execute_forward_plan(self, op, states_by_id):
            return [result("a", 1, 1), result("b", 2, 1), result("c", 1, 0), result("d", 0, 0)]

    class Scheduler:
        block_boundary_rows = True

        def advance_forward(self, **kw):
            self.kw = kw

    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "")
    engine = AsyncLLM(ServerArgs(model_name="m", max_num_seqs=4), Executor(), tokenizer=tokenizer, scheduler=Scheduler())
    for rid in "abcd":
        engine._states[rid] = RequestState(rid=rid, input_ids=[3] * 4, max_new_tokens=64)
    op = SimpleNamespace(request_ids=list("abcd"), num_extends=lambda: 0, input_lengths=[], extend_prefix_lens=[])
    asyncio.run(engine._execute_forward_op(op))
    assert engine.scheduler.kw["block_open"] == {"a": 0, "b": 1, "c": 1, "d": 0}


@pytest.mark.parametrize("plan_forwards", [1, 2])
def test_a_plan_that_ends_after_the_fused_step_reports_it(plan_forwards):
    # A request the plan leaves one step into a block that began with its commit: block_forwards 1 and
    # block_fused_start 1; carried into the next plan, the block keeps that start until it ends
    out, runner = threshold._serve(plan_forwards, 3, configure=_configure(True))
    pairs = [p for o in out.values() for p in o["fused_start"]]          # (block_forwards, block_fused_start)
    assert (1, 1) in pairs and all(fused in (0, 1) and (forwards > 0 or not fused) for forwards, fused in pairs)
    if plan_forwards == 1:                              # a block that began fused keeps that start in later plans
        assert (2, 1) in pairs


def _gemma_fuse(rows):
    def configure(runner):
        runner.server_args.decode_fuse_commit = True
        runner.server_args.max_forward_batch = runner.server_args.max_num_seqs
        runner.server_args.decode_fuse_rows = rows
    return configure


def _decode_forwards(entries):
    return sum(1 for phase, _, _ in entries if phase != "prefill")


@pytest.mark.parametrize("num_slots,forwards", [(8, 1), (8, 2), (3, 4), (2, 3), (1, 2), (6, 8)])
@pytest.mark.parametrize("graphs", [False, True])
def test_gemma_commits_with_the_next_canvas_first_step(num_slots, forwards, graphs):
    # Diffusion-Gemma: a committing canvas's next canvas, drawn just before the commit's forward, takes its first step
    # in it. Every request decodes the static path's tokens (so its draws come in the same order), and its plans'
    # forwards are the static path's less one for every canvas whose commit ran with the next canvas
    ref, seen = gemma._ref()
    counts = {}
    out, runner, _ = gemma._serve_plans(num_slots, forwards, graphs, configure=_gemma_fuse(num_slots), counts=counts)
    assert out == ref
    for rid, c in counts.items():
        assert c["forwards"] == _decode_forwards(seen[rid]) - c["fused"], rid
        assert c["dropped"] == 0, rid                   # no next canvas for a request that ends with its canvas
    assert sum(c["fused"] for c in counts.values()) > 0
    assert runner._paged_request_slots == {} and runner._gemma_canvases == {}


def test_gemma_every_request_sees_the_static_paths_forwards_in_order():
    # one slot a request: each request's forwards (phase, position, tokens) are those of its static generation, a
    # commit and the next canvas's first step now in one forward, in that order
    _, seen = gemma._ref()
    counts = {}
    out, runner, _ = gemma._serve_plans(8, 3, configure=_gemma_fuse(8), counts=counts)
    per_request = {}
    for seq, phase, offset, tokens in runner.model.seen:
        per_request.setdefault(seq, []).append((phase, offset, tokens))
    for entries in per_request.values():
        rid = next(r for r in gemma._spec() if entries[0][2] == tuple(gemma._prompt(r)))
        assert entries == seen[rid], rid
    assert sum(c["fused"] for c in counts.values()) > 0
    assert max(runner.model.calls) > 8                  # a forward held more rows than its live ones


def test_gemma_takes_a_next_canvas_step_only_where_it_fits():
    # a committing canvas, room in the forward, the next canvas's pages, tokens left after this canvas, no EOS in it
    from fluxserve.backend.execution.runners.diffusion_gemma.plan import GemmaPlanModel

    model = object.__new__(GemmaPlanModel)
    model.max_rows, model.unit = 3, 4

    def row(phase="commit", prefix=8, cover=16, block=0, max_new=40, eos=False):
        return SimpleNamespace(model=SimpleNamespace(phase=phase, prefix=prefix, eos=eos), cover=cover, blocks=0,
                               state=SimpleNamespace(current_decode_block=block, max_new_tokens=max_new,
                                                     ignore_eos=False))

    a, b = row(), row()
    assert model.transitions([a, b]) == [a]                         # 3 rows: one free
    assert model.transitions([a]) == [a]
    assert model.transitions([row(phase="denoise")]) == []
    assert model.transitions([row(cover=12)]) == []                 # no page for the next canvas
    assert model.transitions([row(block=9, max_new=40)]) == []      # the request's last canvas
    assert model.transitions([row(eos=True)]) == []
    model.max_rows = 2
    assert model.transitions([a, b]) == []


def _engine(results, scheduler=None):
    from fluxserve.backend.engine.async_llm import AsyncLLM
    from fluxserve.backend.utils.server_args import ServerArgs

    class Executor:
        def execute_forward_plan(self, op, states_by_id):
            return results

    class Scheduler:
        def advance_forward(self, **kw):
            self.kw = kw

    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "")
    engine = AsyncLLM(ServerArgs(model_name="m", max_num_seqs=4), Executor(), tokenizer=tokenizer,
                      scheduler=scheduler or Scheduler())
    for r in results:
        engine._states[r.rid] = RequestState(rid=r.rid, input_ids=[3] * 4, max_new_tokens=64)
    return engine


@pytest.mark.parametrize("fused", [False, True])
def test_the_plan_timing_counts_fused_and_dropped_steps(monkeypatch, fused):
    import asyncio
    import io
    import json

    from fluxserve.backend.engine import async_llm
    from fluxserve.backend.engine.executor import ForwardStepResult

    timing = io.StringIO()
    monkeypatch.setattr(async_llm, "_PLAN_TIMING", timing)
    results = [ForwardStepResult(rid=rid, token_ids=[5], decode_blocks=1, update_reserve=True, forwards=2,
                                 fused_blocks=int(fused) * n, fused_dropped=int(fused) * (n - 1))
               for rid, n in (("a", 1), ("b", 2))]
    engine = _engine(results)
    op = SimpleNamespace(request_ids=["a", "b"], num_extends=lambda: 0, input_lengths=[], extend_prefix_lens=[])
    asyncio.run(engine._execute_forward_op(op))
    async_llm._PLAN_TIMING.flush()
    record = json.loads(timing.getvalue().splitlines()[-1])
    if fused:
        assert (record["fused"], record["fused_dropped"]) == (3, 1)
    else:
        assert "fused" not in record and "fused_dropped" not in record


def test_the_nemotron_runners_refuse_the_option():
    # their plans start a block from a token sampled in the commit's forward; the launch check says so too
    # (test_the_launch_flags_and_where_they_are_refused)
    from fluxserve.backend.execution.runners.idlm.fa4 import IDLMPagedRunner
    from fluxserve.backend.execution.runners.llada.fa4 import FA4DiffusionRunner
    from fluxserve.backend.execution.runners.nemotron.fa4 import NemotronFA4DiffusionRunner
    from fluxserve.backend.execution.runners.nemotron.self_spec import NemotronSelfSpecPagedRunner

    assert FA4DiffusionRunner.no_fused_commit is None
    for cls in (NemotronFA4DiffusionRunner, NemotronSelfSpecPagedRunner, IDLMPagedRunner):
        assert "sampled from the commit" in cls.no_fused_commit


def test_a_reloaded_block_loses_its_fused_start():
    # A paused block that is no longer in its KV slot starts again from its masks: it no longer began with a commit
    runner = threshold._runner(2, 1, 3, configure=_configure(True))
    model = plan_decode.LLaDAPlanModel(runner, forward_step=None)
    state = RequestState(rid="r", input_ids=[3] * 5, max_new_tokens=64)
    state.partial_block_forwards, state.partial_block_fused = 3, 1
    row = SimpleNamespace(rid="r", slot=0, start=8, cover=32, begin=-3, block_fused=True, state=state, tokens=[])
    model.open([row])                                   # the slot holds nothing: the block is loaded again
    assert (row.begin, row.block_fused, state.partial_block_forwards) == (0, False, 0)
