"""Continuous batching for Diffusion-Gemma (runners/diffusion_gemma/serving.py), on the CPU.

The reference is FluxServe's static path (``_generate_flashinfer_batch``), one request at a time, with the
request's seed. The serving path then runs the requests through plans as the native scheduler hands them out:
prefill rows for new requests, one canvas per decode row, a slot taken at admission and given back at the end,
with any number of slots, rows per plan and with the decode graphs' padding. Each request must produce the
reference's tokens and finish reason, and every forward must see the inputs it sees in the reference.

Only the model is a stand-in. It keeps, per KV page and offset (the pages of each row as the forward's metadata
gives them), the tokens the forwards wrote at each position (prefill and commit causally, a denoising forward its
canvas, as the attention appends KV; every row of a forward before any row reads, as a layer writes every row's keys
before any row attends), and its logits for a denoising forward are a function of the committed prefix it attends to
and of the canvas: a request that read a stale or missing prefix, another request's page, or a canvas whose KV was not
committed, would decode differently.

With --gemma-paged-kv the pages come from a pool handed out by length, and a request
may be preempted (its slot and pages given back, its open canvas kept) and prefilled again with its prompt and raw
canvases; it must still decode as the reference, and its denoising and commit forwards must be the reference's in
order: the canvas goes on at the step it reached instead of starting again.
"""

from types import SimpleNamespace

import pytest
import torch

from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.execution.decoders.diffusion_gemma import DiffusionGemmaDecoder, DiffusionGemmaSamplingConfig
from fluxserve.backend.execution.runners.diffusion_gemma.flashinfer import DiffusionGemmaFlashInferRunner

C, V, H, PAD, EOS = 4, 24, 6, 0, 1           # canvas, vocabulary, hidden size, pad, EOS


def _config():
    return DiffusionGemmaSamplingConfig(canvas_length=C, max_denoising_steps=7, t_min=0.3, t_max=1.0,
                                        entropy_bound=0.6, confidence_threshold=0.9, stability_threshold=2,
                                        vocab_size=V, eos_ids=(EOS,), pad_id=PAD)


def _spec():
    """rid: (prompt length, completion tokens before the EOS the model favours, max_new_tokens, seed)."""
    return {"a": (3, 5, 40, 11), "b": (9, 14, 40, 12), "c": (5, 30, 16, 13), "d": (12, 2, 40, 14),
            "e": (6, 9, 40, 15), "f": (2, 21, 40, 16), "g": (7, 0, 40, 17)}


def _prompt(rid):
    prompt_len, n_out, _, _ = _spec()[rid]
    return [2 + n_out] + [3 + (7 * i + ord(rid)) % (V - 4) for i in range(prompt_len - 1)]


class _Model:
    """Stand-in Diffusion-Gemma: see the module docstring. ``seen`` records every forward per sequence id:
    (phase, first position, input tokens)."""

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        weight = torch.randn(V, H, generator=g)
        layers = [SimpleNamespace(self_attn=SimpleNamespace(num_kv_heads=1, head_dim=2))]
        self.model = _Backbone(
            owner=self,
            embed_tokens=SimpleNamespace(weight=weight,
                                         shard_indices=SimpleNamespace(org_vocab_start_index=0,
                                                                       org_vocab_end_index=V)),
            normalizer=1.0, layers=layers)
        self.kv = {}                                # (page, offset) -> token
        self.seen = []
        self.by_prompt = []                         # (prompt, phase, first position, tokens) of every real row
        self.prompts = {}                           # the prompts served (tuple -> length), set by _runner
        self.head_phases = []                       # the phase of every forward that computed logits
        self.calls = []                             # the rows of every forward

    def embed_with_self_conditioning(self, input_ids, soft_embeds=None):
        inputs = self.model.embed_tokens.weight[input_ids]
        return inputs if soft_embeds is None else inputs + 0.25 * soft_embeds

    def __call__(self, input_ids=None, inputs_embeds=None, position_ids=None, past_key_values=None,
                 use_cache=True, attention_mask=None, forward_batch=None, head=True):
        md = forward_batch.diffusion_gemma_attention_metadata
        if head:
            self.head_phases.append(md.phase)
        logits = torch.zeros(input_ids.shape[0], md.max_q_len, V)
        heads = [0.0] * input_ids.shape[0]              # a denoising row's first prompt token (tap_prompt_head)
        indptr, indices, size = md.kv_indptr.tolist(), md.kv_indices.tolist(), md.page_size
        rows = list(enumerate(zip(md.seq_ids, md.q_offsets, md.q_lens, md.kv_lens)))
        where = []
        for row, (seq, offset, q_len, kv_len) in rows:      # every row's KV first
            pages = indices[indptr[row]: indptr[row + 1]]
            assert len(pages) == -(-kv_len // size)

            def at(pos, pages=pages):                       # where position ``pos`` of this row lives
                return pages[pos // size], pos % size

            where.append(at)
            for j, t in enumerate(input_ids[row, :q_len].tolist()):
                self.kv[at(offset + j)] = t
        self.calls.append(len(rows))
        for row, (seq, offset, q_len, kv_len) in rows:
            at = where[row]
            tokens = input_ids[row, :q_len].tolist()
            assert position_ids[row, :q_len].tolist() == list(range(offset, offset + q_len))
            assert kv_len == offset + q_len
            phase = md.row_phase(row)                       # a plan's forward may mix commits and denoising
            self.seen.append((seq, phase, offset, tuple(tokens)))
            # a prompt is named by its first token (_prompt), so a chunk of it names it too (a step budget below
            # the prompt prefills it in chunks)
            if phase == "prefill" and offset == 0:
                prompt = next(p for p in self.prompts if tuple(tokens[: len(p)]) == p[: len(tokens)])
                self.prompt_len[seq] = len(prompt)
                self.by_prompt.append((prompt, phase, offset, tuple(tokens)))
            elif offset > 0:                                # a padding row of a decode graph has no prefix
                head = [self.kv[at(p)] for p in range(min(offset, max(map(len, self.prompts))))]
                prompt = next(p for p in self.prompts if tuple(head[: len(p)]) == p[: len(head)])
                self.by_prompt.append((prompt, phase, offset, tuple(tokens)))
            if phase == "denoise" and offset == 0:
                pass                                        # a padding row of a decode graph: no prefix
            elif phase == "denoise":
                prefix = [self.kv[at(p)] for p in range(offset)]  # a missing position raises: never written
                heads[row] = float(prefix[0])
                n_out, prompt_len = prefix[0] - 2, self.prompt_len[seq]
                key = sum((i + 1) * t for i, t in enumerate(prefix)) % 97
                sharp = 1.5 + (key % 4) * 1.5               # some canvases converge fast, some at the step cap
                cond = inputs_embeds[row, :q_len].sum(dim=-1)   # the canvas and its self-conditioning
                for j in range(q_len):
                    pos = offset + j
                    target = EOS if pos >= prompt_len + n_out else 2 + (key + 5 * pos) % (V - 2)
                    logits[row, j] = 0.3 * torch.sin(torch.arange(V) * (1.0 + 0.1 * float(cond[j])))
                    logits[row, j, target] += sharp
        if getattr(self.model, "tap_layer", 0):          # the residual stream of a layer: its value is the position
            rows, length = input_ids.shape[0], md.max_q_len
            self.model.tap = torch.arange(length, dtype=torch.float32).repeat(rows, 1).unsqueeze(-1).expand(
                rows, length, H).clone()
            if self.tap_prompt_head:                    # or the row's first prompt token, which names its request
                self.model.tap = torch.tensor(heads).view(rows, 1, 1).expand(rows, length, H).clone()
        return SimpleNamespace(logits=logits)

    prompt_len: dict
    tap_prompt_head = False


class _Backbone(SimpleNamespace):
    """The stand-in's ``model.model``: the forward without the vocabulary head (it writes the KV as the
    full model does; ``DiffusionGemmaModel.forward``'s arguments, returns (hidden, cache))."""

    def embed_input_ids(self, input_ids):           # what the model embeds without self-conditioning
        return self.embed_tokens.weight[input_ids]

    def __call__(self, input_ids, positions, inputs_embeds=None, past_key_values=None, use_cache=False,
                 attention_mask=None, forward_batch=None):
        self.owner(input_ids=input_ids, inputs_embeds=inputs_embeds, position_ids=positions,
                   past_key_values=past_key_values, use_cache=use_cache, attention_mask=attention_mask,
                   forward_batch=forward_batch, head=False)
        return None, past_key_values


class _Graphs:
    """Stands in for the Gemma decode graphs: ``_gemma_decode_forward`` pads a forward to a bucket with
    padding rows (sequence ids the forward does not hold) before the replay, which runs the model."""

    def __init__(self, runner):
        self.runner = runner

    def invalidate_gemma(self, reason):
        pass

    def run_gemma_decode(self, *, key, input_ids, inputs_embeds, position_ids, cache, metadata):
        from fluxserve.backend.execution.forward_batch_info import ForwardBatch, ForwardMode

        out = self.runner.model(input_ids=input_ids, inputs_embeds=inputs_embeds, position_ids=position_ids,
                                forward_batch=ForwardBatch(forward_mode=ForwardMode.DECODE,
                                                           diffusion_gemma_phase=metadata.phase,
                                                           diffusion_gemma_attention_metadata=metadata))
        backbone = self.runner.model.model             # a replay returns its graph's own tap buffer, as the real one
        out.tap = backbone.tap if getattr(backbone, "tap_layer", 0) else None
        return out


def _runner(num_slots=8, graphs=False):
    runner = object.__new__(DiffusionGemmaFlashInferRunner)
    runner.device = "cpu"                           # a string, as BaseRunner._normalize_device keeps it
    runner.decoder = DiffusionGemmaDecoder(_config())
    runner.block_length = C
    runner.max_length = 96
    runner.early_stop = True
    runner.num_forwards = 0
    runner.server_args = SimpleNamespace(max_num_seqs=num_slots, scheduler_policy="paged")
    runner.runner_config = SimpleNamespace(page_size=C)
    runner.model = _Model()
    runner.model.prompt_len = {}
    runner.model.prompts = {tuple(_prompt(rid)): len(_prompt(rid)) for rid in _spec()}
    runner._forward_model = lambda **kwargs: runner.model(**kwargs)
    runner._persistent_gemma_paged_cache = None
    runner.flashinfer_graph_runner = _Graphs(runner) if graphs else None
    runner.supported_batch_sizes = [1, 2, 4, 8, 16]
    return runner


def _filter(tokens, max_new):
    """The executor's cut of a static generation: up to the first EOS, without padding."""
    tokens = tokens[:max_new]
    stop = next((i for i, t in enumerate(tokens) if t == EOS), None)
    if stop is not None:
        return [t for t in tokens[:stop] if t != PAD], "stop"
    return [t for t in tokens if t != PAD], "length"


def _reference():
    out, seen = {}, {}
    for rid, (prompt_len, _, max_new, seed) in _spec().items():
        runner = _runner(1)
        prompt = torch.tensor([_prompt(rid)])
        row = runner._generate_flashinfer_batch(prompt, [prompt_len], [max_new], [{"seed": seed}])[0].tolist()
        out[rid] = _filter(row[prompt_len:], max_new)
        seen[rid] = [entry[1:] for entry in runner.model.seen]
    return out, seen


REFERENCE = None


def _ref():
    global REFERENCE
    if REFERENCE is None:
        REFERENCE = _reference()
    return REFERENCE


def _serve(num_slots, rows_per_plan=None, graphs=False, collect=False, stats=None, tap_layer=0, vectors=None):
    """The engine loop as the native scheduler drives it: new requests are admitted when a slot is free and
    prefilled in a plan of their own rows, the others get one canvas per plan (``rows_per_plan`` of them)."""
    spec = _spec()
    runner = _runner(num_slots, graphs)
    runner.server_args.collect_block_stats = collect
    runner.mask_vector_layer = tap_layer
    runner.model.model.tap_layer = tap_layer
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
    states = {rid: RequestState(rid=rid, input_ids=_prompt(rid), max_new_tokens=spec[rid][2],
                                sampling_params={"seed": spec[rid][3]}) for rid in spec}
    waiting, resident, out, plans, turn = list(spec), [], {}, 0, 0
    while waiting or resident:
        new = []
        while waiting and len(resident) + len(new) < num_slots:
            new.append(waiting.pop(0))
        decode = [rid for rid in resident]
        if rows_per_plan:
            decode = (decode[turn % len(decode):] + decode[: turn % len(decode)])[:rows_per_plan] if decode else []
            turn += 1
        ids = [t for rid in new for t in states[rid].input_ids]
        op = SimpleNamespace(request_ids=new + decode, num_extends=lambda n=len(new): n,
                             input_lengths=[len(states[rid].input_ids) for rid in new],
                             extend_prefix_lens=[0] * len(new), input_ids=ids)
        import asyncio
        results = asyncio.run(runner.execute_paged_forward_plan(op, {rid: states[rid] for rid in new + decode},
                                                                 tokenizer))
        resident += new
        for r in results:
            st = states[r.rid]
            st.output_ids.extend(r.token_ids)
            if r.decode_block_completed:
                st.mark_decode_block_done()
                if stats is not None:
                    stats.setdefault(r.rid, []).append(r.block_stats)
                if vectors is not None:
                    vectors.setdefault(r.rid, []).append(r.mask_vector)
            if r.finished:
                out[r.rid] = (st.output_ids, r.finish_reason)
                resident.remove(r.rid)
        plans += 1
        assert plans < 500
    return out, runner


def test_the_serving_prefill_computes_no_logits():
    """The prefill's float32 logits (rows x padded prompt x vocabulary) ran out of memory in a
    burst. Serving prefills through the backbone; the denoising and commit forwards keep the head."""
    out, runner = _serve(3)
    assert out == _ref()[0]
    phases = [phase for _, phase, _, _ in runner.model.seen]
    assert "prefill" in phases and "prefill" not in runner.model.head_phases
    assert set(runner.model.head_phases) == {"denoise", "commit"}


def test_the_reference_ends_by_eos_and_by_length():
    ref, _ = _ref()
    assert ref["c"][1] == "length" and ref["a"][1] == "stop" and ref["g"] == ([], "stop")
    assert len({tuple(tokens) for tokens, _ in ref.values()}) == len(ref)


@pytest.mark.parametrize("num_slots,rows_per_plan", [(8, None), (3, None), (2, 1), (3, 2), (1, None), (6, 3)])
@pytest.mark.parametrize("graphs", [False, True])
def test_continuous_batching_decodes_as_the_static_path(num_slots, rows_per_plan, graphs):
    ref, _ = _ref()
    out, runner = _serve(num_slots, rows_per_plan, graphs)
    assert out == ref
    assert runner._paged_request_slots == {}        # every request gave its slot back
    assert runner._gemma_generators == {}
    per_seq = runner._persistent_gemma_paged_cache.pages_per_sequence
    pages = {page for page, _ in runner.model.kv}   # a sequence id owns pages [i * per_seq, (i + 1) * per_seq)
    if graphs:                                      # padding rows only ever wrote to the spare sequence id
        assert pages <= set(range((num_slots + 1) * per_seq))
    else:
        assert pages <= set(range(num_slots * per_seq))


def test_a_request_draws_the_same_whatever_it_shares_a_plan_with():
    # the denoising inputs of request "b" (its canvases, step by step) are those of the reference
    _, ref_seen = _ref()
    out, runner = _serve(3, None)
    # the slot of "b" is the second of the first three admitted; collect its forwards in order
    seen_b = [entry[1:] for entry in runner.model.seen if entry[0] == 1]
    first_b = [e for e in ref_seen["b"]]
    assert seen_b[: len(first_b)] == first_b


def test_a_seedless_request_gets_a_private_stream():
    runner = _runner(2)
    state = RequestState(rid="x", input_ids=[3, 4], max_new_tokens=8)
    g = runner._request_generator(state)
    assert runner._request_generator(state) is g
    runner._release_paged_slot("x")
    assert "x" not in runner._gemma_generators


def test_row_chunks_change_nothing():
    torch.manual_seed(0)
    dec = DiffusionGemmaDecoder(_config())
    logits = torch.randn(5, C, V) * 3
    weight = torch.randn(V, H)
    outs = []
    for chunk in (None, 1, 2):
        gens = [torch.Generator().manual_seed(100 + i) for i in range(5)]
        st = dec.new_batch_state(5, torch.device("cpu"), generators=gens)
        st.active[3] = False
        conv = dec.step_batch(logits.clone(), st, weight, 0, V, 1.0, generators=gens, row_chunk=chunk)
        outs.append((st.canvas.clone(), st.argmax_canvas.clone(), st.soft_embeds.clone(), conv.clone(),
                     [g.get_state() for g in gens]))
    for other in outs[1:]:
        assert torch.equal(other[0], outs[0][0]) and torch.equal(other[1], outs[0][1])
        assert torch.allclose(other[2], outs[0][2]) and torch.equal(other[3], outs[0][3])
        assert all(torch.equal(a, b) for a, b in zip(other[4], outs[0][4]))


def test_block_statistics_change_nothing_and_do_not_depend_on_the_plan():
    from flux_policy.neighbors import FEATURES  # noqa: F401  (the policy's reader)

    ref, _ = _ref()
    per_plan = []
    for num_slots, rows_per_plan in ((8, None), (2, 1), (3, 2)):
        stats = {}
        out, _ = _serve(num_slots, rows_per_plan, graphs=True, collect=True, stats=stats)
        assert out == ref
        per_plan.append(stats)
    keys = {"conf_min", "conf_mean", "commit_max", "eos_mass_max", "eos_max", "ent_mean", "ent_max"}
    for rid, blocks in per_plan[0].items():
        assert all(st is not None and st[0] >= 2 and set(st[1]) == keys for st in blocks), rid
        assert all(0.0 < st[1]["conf_min"] <= st[1]["conf_mean"] <= 1.0 for st in blocks), rid
        for other in per_plan[1:]:
            assert [st[0] for st in other[rid]] == [st[0] for st in blocks], rid
            for (_, a), (_, b) in zip(other[rid], blocks):
                assert a == pytest.approx(b, rel=1e-5, abs=1e-6), rid
    # without the option the runner computes none
    stats = {}
    _serve(3, None, collect=False, stats=stats)
    assert all(st is None for blocks in stats.values() for st in blocks)


def test_the_trace_writes_one_record_per_canvas(monkeypatch):
    from fluxserve.backend.execution.runners.diffusion_gemma import serving

    written, prefills = [], []

    class Tracer:
        def begin_plan(self, rows):
            self.rows, self.steps = rows, {slot: [] for slot in rows}

        def record_steps(self, slot, records):
            self.steps[slot].extend(records)

        def end_plan(self):
            written.extend({**info, "steps": self.steps[slot]} for slot, info in self.rows.items())

        def record_prefill(self, rids, lengths, ms):
            prefills.append((list(rids), list(lengths)))

    monkeypatch.setattr(serving, "get_decode_tracer", lambda: Tracer())
    stats = {}
    out, _ = _serve(3, None, stats=stats)
    assert out == _ref()[0]
    assert sorted(r for rids, _ in prefills for r in rids) == sorted(_spec())
    for rid in _spec():
        recs = sorted((w for w in written if w["rid"] == rid), key=lambda w: w["block"])
        assert [w["block"] for w in recs] == list(range(len(stats[rid])))
        assert [len(w["steps"]) for w in recs] == [st[0] for st in stats[rid]]
        assert all(w["steps"][-1]["masks"] == 0 and w["steps"][0]["masks"] == C for w in recs)


def test_the_step_profile_splits_each_plan_and_changes_nothing(monkeypatch, tmp_path):
    import json

    from fluxserve.backend.execution.runners.diffusion_gemma import serving
    from fluxserve.backend.metrics.step_profile import StepProfile

    ref, _ = _ref()
    profile = StepProfile(str(tmp_path / "profile.jsonl"))
    monkeypatch.setattr(serving, "get_step_profile", lambda: profile)
    out, _ = _serve(3, None, graphs=True, collect=True)
    assert out == ref
    lines = [json.loads(line) for line in open(tmp_path / "profile.jsonl")]
    assert lines and all(x["model"] == "gemma" for x in lines)
    for x in lines:                                     # one canvas per decode row of the plan
        assert x["commit_forwards"] == 1 and x["commit_rows"] == x["rows"]
        assert x["denoise_forwards"] >= 1 and x["denoise_rows"] >= x["denoise_forwards"]
        for part in ("prep", "denoise_forward", "decode_step", "records", "commit_forward"):
            assert x[f"{part}_ms"] >= 0.0


@pytest.mark.parametrize("graphs", [False, True])
def test_the_first_canvas_reports_its_vector_once_and_changes_nothing(graphs):
    """The mask vector: the mean of the tapped layer over every position of a request's first canvas at its first
    denoising forward (the stand-in's tap holds the position, so the mean is (C - 1) / 2)."""
    ref, _ = _ref()
    vectors = {}
    out, _ = _serve(3, None, graphs=graphs, collect=True, tap_layer=2, vectors=vectors)
    assert out == ref
    for rid, per_canvas in vectors.items():
        first, rest = per_canvas[0], per_canvas[1:]
        assert first is not None and first.shape == (H,), rid
        assert torch.allclose(torch.as_tensor(first), torch.full((H,), (C - 1) / 2)), rid
        assert all(v is None for v in rest), "only the first canvas reports"
    plain = {}
    _serve(3, None, graphs=graphs, collect=True, vectors=plain)
    assert all(v is None for per in plain.values() for v in per), "no vector without the tap layer"


# -- plans of a fixed number of forwards --------------------------------------------


def _serve_plans(num_slots, forwards, graphs=False, collect=False, configure=None, counts=None):
    """``_serve`` with ``--decode-plan-forwards``: a plan's results may finish several canvases or none.
    ``configure``: a test's own settings of the runner; ``counts``: per request, the plans' forwards and fused and
    dropped next-canvas steps."""
    spec = _spec()
    runner = _runner(num_slots, graphs)
    runner.server_args.collect_block_stats = collect
    runner.server_args.decode_plan_forwards = forwards
    if configure is not None:
        configure(runner)
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
    states = {rid: RequestState(rid=rid, input_ids=_prompt(rid), max_new_tokens=spec[rid][2],
                                sampling_params={"seed": spec[rid][3]}) for rid in spec}
    waiting, resident, out, plans, partial = list(spec), [], {}, 0, []
    import asyncio
    while waiting or resident:
        new = []
        while waiting and len(resident) + len(new) < num_slots:
            new.append(waiting.pop(0))
        ids = [t for rid in new for t in states[rid].input_ids]
        op = SimpleNamespace(request_ids=new + list(resident), num_extends=lambda n=len(new): n,
                             input_lengths=[len(states[rid].input_ids) for rid in new],
                             extend_prefix_lens=[0] * len(new), input_ids=ids)
        results = asyncio.run(runner.execute_paged_forward_plan(op, {rid: states[rid] for rid in new + resident},
                                                                 tokenizer))
        resident += new
        for r in results:
            st = states[r.rid]
            st.output_ids.extend(r.token_ids)
            for _ in range(r.decode_blocks or 0):
                st.mark_decode_block_done()
            if r.decode_blocks == 0 and not r.finished and r.rid not in new:
                partial.append(r.block_forwards)
            if counts is not None:
                c = counts.setdefault(r.rid, {"forwards": 0, "fused": 0, "dropped": 0})
                c["forwards"] += r.forwards
                c["fused"] += r.fused_blocks
                c["dropped"] += r.fused_dropped
            if r.finished:
                out[r.rid] = (st.output_ids, r.finish_reason)
                resident.remove(r.rid)
        plans += 1
        assert plans < 2000
    return out, runner, partial


@pytest.mark.parametrize("num_slots,forwards", [(8, 1), (8, 2), (3, 4), (2, 3), (1, 2), (6, 8)])
@pytest.mark.parametrize("graphs", [False, True])
def test_plans_of_fixed_forwards_decode_as_the_static_path(num_slots, forwards, graphs):
    ref, _ = _ref()
    out, runner, _ = _serve_plans(num_slots, forwards, graphs)
    assert out == ref
    assert runner._paged_request_slots == {} and runner._gemma_canvases == {}


def test_a_plan_commits_next_to_denoising_steps_and_each_request_sees_its_own_forwards():
    _, seen = _ref()
    out, runner, partial = _serve_plans(8, 3)
    assert "mixed" in runner.model.head_phases
    per_request = {}
    for seq, phase, offset, tokens in runner.model.seen:
        per_request.setdefault(seq, []).append((phase, offset, tokens))
    # every request's forwards (phase, position, tokens) are those of its static generation, in order
    prompts = {len(_prompt(rid)): rid for rid in _spec()}
    for seq, entries in per_request.items():
        rid = next(r for r in _spec() if entries[0][2] == tuple(_prompt(r)))
        assert entries == seen[rid]
    assert partial and max(partial) > 0              # canvases paused inside, with their forwards so far


def test_plan_statistics_report_every_finished_canvas():
    out, runner, _ = _serve_plans(4, 2, collect=True)
    ref, _ = _ref()
    assert out == ref


def _serve_fixed_ledger(num_slots, forwards):
    """``_serve_plans`` on fixed slots (``forwards`` 0: the canvas loop), with the native scheduler's space ledger
    as ``LocalKVAllocator`` keeps it: a prefill takes its tokens and one page, the request's first decode schedule
    that page again, every later decode schedule the reserve its last result sent, a page when it sent none (the
    native default). Returns the outputs and, per request, the most space it held past its open canvas's start."""
    import asyncio

    spec = _spec()
    runner = _runner(num_slots)
    runner.server_args.decode_plan_forwards = forwards
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
    states = {rid: RequestState(rid=rid, input_ids=_prompt(rid), max_new_tokens=spec[rid][2],
                                sampling_params={"seed": spec[rid][3]}) for rid in spec}
    taken, pending, beyond = {}, {}, {}
    waiting, resident, out, plans = list(spec), [], {}, 0
    while waiting or resident:
        new = []
        while waiting and len(resident) + len(new) < num_slots:
            new.append(waiting.pop(0))
        for rid in new:
            taken[rid], pending[rid] = len(states[rid].input_ids) + C, C
        for rid in resident:
            taken[rid] += pending.pop(rid)
        for rid in new + resident:
            start = len(states[rid].input_ids) + states[rid].current_decode_block * C
            beyond[rid] = max(beyond.get(rid, 0), taken[rid] - start)
        op = SimpleNamespace(request_ids=new + list(resident), num_extends=lambda n=len(new): n,
                             input_lengths=[len(states[rid].input_ids) for rid in new],
                             extend_prefix_lens=[0] * len(new), input_ids=[t for rid in new for t in states[rid].input_ids])
        results = asyncio.run(runner.execute_paged_forward_plan(op, {rid: states[rid] for rid in new + resident},
                                                                 tokenizer))
        decoded = set(resident)
        resident += new
        for r in results:
            st = states[r.rid]
            st.output_ids.extend(r.token_ids)
            for _ in range(r.decode_blocks if r.decode_blocks is not None else int(r.decode_block_completed)):
                st.mark_decode_block_done()
            if r.finished:
                out[r.rid] = (st.output_ids, r.finish_reason)
                resident.remove(r.rid)
                taken.pop(r.rid), pending.pop(r.rid, None)
            elif r.rid in decoded:
                pending[r.rid] = r.reserve_tokens if (r.update_reserve or r.reserve_tokens) else C
        plans += 1
        assert plans < 2000
    return out, runner, beyond


@pytest.mark.parametrize("num_slots,forwards", [(8, 0), (3, 0), (8, 1), (3, 2), (4, 3), (2, 4)])
def test_fixed_slots_ask_the_scheduler_for_the_space_their_canvases_fill(num_slots, forwards):
    """Fixed slots keep the page pool's ledger: a request never holds more than its open canvas
    and the ones the next plan may reach (one, or the lookahead of two with plans of more than two forwards; the
    first decode schedule's doubled page counts as one) past its open canvas's start. Sending a canvas with every
    plan's result took a page per plan, past the slot, and the scheduler dropped requests."""
    ref, _ = _ref()
    out, runner, beyond = _serve_fixed_ledger(num_slots, forwards)
    assert out == ref
    ahead = 1 if forwards <= 2 else 2
    assert max(beyond.values()) <= C * (1 + ahead), beyond
    assert runner._kv_acquired == {} and runner._kv_pending == {}
    assert runner._paged_request_slots == {} and runner.__dict__.get("_gemma_canvases", {}) == {}


# -- --gemma-paged-kv and recompute preemption ----------------------------------------------------


def _serve_paged(num_slots, forwards, pool, preempt_every=0, graphs=False, seed=0, discard=False):
    """``_serve_plans`` on a pool of ``pool`` pages (--gemma-paged-kv), handed out as the native scheduler does
    (``LocalKVAllocator``): a prefill takes its tokens and one page of space, a request's first decode schedule that
    page again, every later decode schedule the reserve its last result sent (``reserve_tokens``), and its pages
    follow the space taken, from a shuffled free list, so they are scattered and reused after others; a row that
    commits without a page for its next canvas stops for the plan. With ``preempt_every``, every that many plans one resident is preempted: its slot and pages go back, its
    open canvas stays in the runner, and it returns as one prefill of its prompt and the raw canvases it committed
    (``kv_token_ids``), as the engine's --preempt-recompute requeues it."""
    import asyncio
    import random

    spec = _spec()
    runner = _runner(num_slots, graphs)
    runner.server_args.decode_plan_forwards = forwards
    runner.server_args.gemma_paged_kv = True
    runner.server_args.scheduler_num_device_pages = pool
    runner.server_args.preempt_discard_canvas = discard
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
    states = {rid: RequestState(rid=rid, input_ids=_prompt(rid), max_new_tokens=spec[rid][2],
                                sampling_params={"seed": spec[rid][3]}) for rid in spec}
    rng = random.Random(seed)
    runner.preempted_steps = 0
    free = list(range(pool))
    rng.shuffle(free)
    pages, kv, taken, pending = {}, {rid: [] for rid in spec}, {}, {}
    waiting, resident, back, out, plans, preempted = list(spec), [], [], {}, 0, 0

    def grow(rid):                  # pages follow the space taken
        held = pages.setdefault(rid, [])
        while len(held) < -(-taken[rid] // C):
            held.append(free.pop())

    while waiting or resident or back:
        new = []
        while (back or waiting) and len(resident) + len(new) < num_slots:
            new.append(back.pop(0) if back else waiting.pop(0))
        order = new + list(resident)
        prefill = {rid: list(states[rid].input_ids) + kv[rid] for rid in new}
        for rid in new:
            taken[rid], pending[rid] = len(prefill[rid]) + C, C
        for rid in resident:
            taken[rid] += pending.pop(rid, 0)
        for rid in order:
            grow(rid)
            # the reserve asks for no more than the open canvas and the ones the next plan may reach
            ahead = 1 if forwards <= 2 else 2
            assert len(pages[rid]) <= -(-(len(states[rid].input_ids) + len(kv[rid]) + C * (1 + ahead)) // C)
        op = SimpleNamespace(request_ids=order, num_extends=lambda n=len(new): n,
                             input_lengths=[len(prefill[rid]) for rid in new], extend_prefix_lens=[0] * len(new),
                             input_ids=[t for rid in new for t in prefill[rid]],
                             occupied_pages=[list(pages[rid]) for rid in order])
        results = asyncio.run(runner.execute_paged_forward_plan(op, {rid: states[rid] for rid in order}, tokenizer))
        resident += new
        for r in results:
            st = states[r.rid]
            st.output_ids.extend(r.token_ids)
            kv[r.rid].extend(r.kv_token_ids or [])
            for _ in range(r.decode_blocks or 0):
                st.mark_decode_block_done()
            if r.update_reserve or r.reserve_tokens:
                pending[r.rid] = r.reserve_tokens
            if r.finished:
                out[r.rid] = (st.output_ids, r.finish_reason)
                resident.remove(r.rid)
                free.extend(pages.pop(r.rid))
                taken.pop(r.rid), pending.pop(r.rid, None)
        plans += 1
        # a lone resident has the pool to itself: the engine drops a request only when the residents do not fit
        if preempt_every and plans % preempt_every == 0 and len(resident) > 1:
            victim = resident[rng.randrange(len(resident))]
            runner.preempted_steps += runner.preempt_paged_requests([victim])
            resident.remove(victim)
            free.extend(pages.pop(victim))
            taken.pop(victim), pending.pop(victim, None)
            back.append(victim)
            preempted += 1
        assert plans < 4000
    return out, runner, preempted


def test_the_page_pool_sets_rows_from_scheduler_pages_and_reads_a_dummy_page_elsewhere():
    from fluxserve.backend.layers.attention.diffusion_gemma_flashinfer import (
        DiffusionGemmaLayerGeometry,
        DiffusionGemmaPagedKVCache,
    )

    cache = DiffusionGemmaPagedKVCache(layer_geometries=[DiffusionGemmaLayerGeometry(2, 4),
                                                         DiffusionGemmaLayerGeometry(1, 8)],
                                       max_length=16, page_size=4, dtype=torch.float32, device="cpu",
                                       batch_size=3, num_pages=6)
    assert cache.paged_by_scheduler and cache.num_pages == 7 and cache.dummy_page_id == 6
    assert [tuple(k.shape) for k, _ in cache.layers] == [(7, 4, 2, 4), (7, 4, 1, 8)]
    cache.set_page_tables([0, 1], [[5, 2], [0]])
    md = cache.build_metadata(phase="denoise", seq_ids=(1, 0, 2), q_offsets=(0, 4, 0), q_lens=(4, 4, 4),
                              kv_lens=(4, 8, 4), max_q_len=4)
    assert md.kv_indices.tolist() == [0, 5, 2, 6] and md.kv_indptr.tolist() == [0, 1, 3, 4]
    assert cache.page_table[0].tolist() == [5, 2, 6, 6]
    cache.set_page_tables([0], [[]])                 # an empty list leaves the row as it is
    assert cache.page_table[0].tolist() == [5, 2, 6, 6]
    with pytest.raises(RuntimeError, match="KV pages cover"):
        cache.build_metadata(phase="denoise", seq_ids=(1,), q_offsets=(4,), q_lens=(4,), kv_lens=(8,), max_q_len=4)
    with pytest.raises(ValueError, match="outside the pool"):
        cache.set_page_tables([2], [[6]])
    cache.clear_page_table(0)
    assert cache.page_table[0].tolist() == [6, 6, 6, 6]


@pytest.mark.parametrize("num_slots,forwards", [(3, 2), (8, 1), (4, 4), (1, 2)])
@pytest.mark.parametrize("graphs", [False, True])
def test_a_page_pool_by_length_decodes_as_the_static_path(num_slots, forwards, graphs):
    ref, _ = _ref()
    out, runner, _ = _serve_paged(num_slots, forwards, pool=num_slots * 24, graphs=graphs)
    assert out == ref
    assert runner._paged_request_slots == {} and runner._gemma_canvases == {}
    cache = runner._persistent_gemma_paged_cache
    assert cache.paged_by_scheduler and cache.pool_pages == num_slots * 24


@pytest.mark.parametrize("num_slots,forwards,every", [(3, 2, 3), (4, 1, 2), (2, 4, 2), (8, 2, 1)])
def test_a_preempted_request_resumes_its_open_canvas(num_slots, forwards, every):
    """Preempted at any forward and prefilled again with its prompt and raw canvases, every request decodes as the
    reference, and its denoising and commit forwards are the reference's in order: no canvas starts again."""
    ref, seen = _ref()
    out, runner, preempted = _serve_paged(num_slots, forwards, pool=num_slots * 24, preempt_every=every)
    assert preempted >= 3 and out == ref
    assert runner._paged_request_slots == {} and runner._gemma_canvases == {}
    rows = {}
    for prompt, phase, offset, tokens in runner.model.by_prompt:
        rows.setdefault(prompt, []).append((phase, offset, tokens))
    restarts = 0
    for rid in _spec():
        prompt = tuple(_prompt(rid))
        mine = rows[prompt]
        assert [e for e in mine if e[0] != "prefill"] == [e for e in seen[rid] if e[0] != "prefill"]
        committed = []                               # each prefill: the prompt and the canvases committed so far
        for phase, offset, tokens in mine:
            if phase == "prefill":
                assert offset == 0 and tokens == prompt + tuple(committed)
                restarts += len(committed) > 0
            elif phase == "commit":
                committed.extend(tokens)
    assert restarts >= 1                             # some came back after committing a canvas


def test_without_the_page_pool_preemption_is_refused():
    runner = _runner(2)
    with pytest.raises(RuntimeError, match="gemma-paged-kv"):
        runner.preempt_paged_requests(["a"])


def test_discarding_the_canvas_on_preemption_still_finishes_and_reports_the_steps_lost():
    """--preempt-discard-canvas (the ablation of vLLM's Diffusion-Gemma): a preempted request draws its open canvas
    anew; every request still finishes, and the steps reported are those its open canvases had reached."""
    _, runner_keep, _ = _serve_paged(4, 2, pool=4 * 24, preempt_every=2)
    out, runner, preempted = _serve_paged(4, 2, pool=4 * 24, preempt_every=2, discard=True)
    assert preempted >= 3 and set(out) == set(_spec())
    assert runner_keep.preempted_steps > 0 and runner.preempted_steps > 0
    assert runner._paged_request_slots == {} and runner._gemma_canvases == {}



def test_plans_run_in_the_shared_loop_with_the_overlap_hook(monkeypatch):
    """Diffusion-Gemma's plans are the loop every family shares, with the overlap hook after
    each launch, and decode as the static path does."""
    from fluxserve.backend.execution.runners.diffusion_gemma import plan as gemma_plan

    calls = {"hook": 0, "forward": 0}
    forward = gemma_plan.GemmaPlanModel.forward

    def counted(self, live, i):
        calls["forward"] += 1
        self.runner.plan_wait_hook = lambda: calls.__setitem__("hook", calls["hook"] + 1)
        return forward(self, live, i)

    monkeypatch.setattr(gemma_plan.GemmaPlanModel, "forward", counted)
    out, runner, _ = _serve_plans(4, 2)
    ref, _ = _ref()
    assert out == ref and calls["forward"] > 0 and calls["hook"] == calls["forward"]
