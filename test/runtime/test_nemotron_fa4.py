"""Paged FA4 plumbing and the Nemotron paged block loop.

The kernel itself needs a Hopper/Blackwell GPU, so what runs here is
everything around it: that per-call causality reaches the kernel arguments,
that the architecture gate is a hook rather than a hardcoded model name, that
the KV cache is shaped from the config's head_dim, and that rows in one batch
advance between denoising and committing independently.
"""

from types import SimpleNamespace

import pytest
import torch
from fluxserve.backend.execution.decoders.nemotron import (
    load_thinking_budget,
)
from fluxserve.backend.execution.forward_batch_info import ForwardBatch
from fluxserve.backend.execution.runners.llada.fa4 import FA4DiffusionRunner
from fluxserve.backend.execution.runners.nemotron.block_diffusion import (
    NemotronBlockBudgetExceeded,
)
from fluxserve.backend.execution.runners.nemotron.fa4 import NemotronFA4DiffusionRunner
from fluxserve.backend.execution.runners.nemotron.utils import COMMIT, DENOISE, DONE
from fluxserve.backend.layers.attention.base import AttentionForwardConfig
from fluxserve.backend.layers.attention.fa4 import FA4PagedAttention
from fluxserve.backend.layers.attention.metadata import (
    build_block_diffusion_paged_metadata,
)

MASK_ID = 7
EOS_ID = 3
VOCAB = 16
BLOCK = 4


# --------------------------------------------------------------------------
# Per-call causality
# --------------------------------------------------------------------------


def paged_metadata(*, causal=False, phase="decode"):
    return build_block_diffusion_paged_metadata(
        phase=phase,
        q_offsets=torch.tensor([32]),
        q_lens=torch.tensor([16]),
        page_table=torch.tensor([[0, 1, 2, 3]]),
        max_input_len=16,
        block_length=16,
        page_size=16,
        causal=causal,
    )


def test_metadata_causality_defaults_to_the_existing_behaviour():
    without = build_block_diffusion_paged_metadata(
        phase="decode",
        q_offsets=torch.tensor([32]),
        q_lens=torch.tensor([16]),
        page_table=torch.tensor([[0, 1, 2, 3]]),
        max_input_len=16,
        block_length=16,
        page_size=16,
    )
    assert without.causal is False
    assert paged_metadata(causal=True).causal is True
    # Causality must not disturb the rest of the plan.
    explicit = paged_metadata(causal=True)
    assert explicit.kv_lens.tolist() == without.kv_lens.tolist()
    assert explicit.slot_mapping.tolist() == without.slot_mapping.tolist()
    assert explicit.qo_indptr.tolist() == without.qo_indptr.tolist()


@pytest.mark.parametrize("causal", [False, True])
def test_causality_reaches_the_kernel_arguments(causal):
    captured = {}

    def fake_kernel(q, k_cache, v_cache, **kwargs):
        captured.update(kwargs)
        return q

    config = AttentionForwardConfig(
        layer_id=0, num_heads=2, num_kv_heads=1, head_dim=8,
        num_key_value_groups=2, scale=1.0,
    )
    adapter = FA4PagedAttention(config, kernel=fake_kernel)
    metadata = paged_metadata(causal=causal)
    q = torch.zeros(1, 2, 16, 8, dtype=torch.bfloat16)
    k = torch.zeros(1, 1, 16, 8, dtype=torch.bfloat16)
    cache = (
        torch.zeros(4, 16, 1, 8, dtype=torch.bfloat16),
        torch.zeros(4, 16, 1, 8, dtype=torch.bfloat16),
    )
    batch = ForwardBatch(paged_attention_metadata=metadata)
    assert adapter.can_run(q, k, k, cache, None, batch)
    adapter.forward(q, k, k, cache, metadata)
    assert captured["causal"] is causal


# --------------------------------------------------------------------------
# Architecture gate
# --------------------------------------------------------------------------


def test_architecture_gate_is_a_hook_not_a_hardcoded_name():
    llada = SimpleNamespace(architectures=["LLaDA2MoeModelLM"], model_type="llada2_moe")
    nemotron = SimpleNamespace(
        architectures=["NemotronLabsDiffusionModel"],
        model_type="nemotron_labs_diffusion",
    )
    FA4DiffusionRunner._validate_architecture(llada)
    NemotronFA4DiffusionRunner._validate_architecture(nemotron)

    with pytest.raises(ValueError, match="LLaDA 2.x only"):
        FA4DiffusionRunner._validate_architecture(nemotron)
    with pytest.raises(ValueError, match="Nemotron-Labs-Diffusion only"):
        NemotronFA4DiffusionRunner._validate_architecture(llada)


# --------------------------------------------------------------------------
# Cache geometry
# --------------------------------------------------------------------------


def allocator_config(**overrides):
    values = dict(
        num_hidden_layers=2,
        num_key_value_heads=8,
        num_attention_heads=32,
        hidden_size=5120,
        head_dim=128,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_kv_cache_follows_the_config_head_dim_with_the_division_as_fallback(
    monkeypatch,
):
    from fluxserve.backend.execution.runners.llada import block_diffusion
    from fluxserve.backend.execution.runners.llada.block_diffusion import (
        BlockDiffusionRunner,
    )

    # The allocator asks for the attention TP size, which only exists inside a
    # served process; this test is about the head-dim lookup, not sharding.
    monkeypatch.setattr(block_diffusion, "get_attention_tp_size", lambda: 1)
    runner = object.__new__(BlockDiffusionRunner)
    runner.model = SimpleNamespace(model=SimpleNamespace(config=allocator_config()))
    runner.runner_config = SimpleNamespace(kv_cache_layout="dense", page_size=None)
    runner.max_length = 64
    runner.device = "cpu"
    cache = runner.allocate_kv_cache(1)
    # Nemotron: 128, not hidden_size // num_attention_heads == 160.
    assert cache.shape[-1] == 128

    runner.model = SimpleNamespace(
        model=SimpleNamespace(config=allocator_config(head_dim=None))
    )
    assert runner.allocate_kv_cache(1).shape[-1] == 160


# --------------------------------------------------------------------------
# Paged block loop
# --------------------------------------------------------------------------


def stub_config():
    return SimpleNamespace(
        num_hidden_layers=2, num_key_value_heads=2, head_dim=8,
        hidden_size=32, num_attention_heads=4, vocab_size=VOCAB,
    )


def logits_for(rows, batch=1, vocab=VOCAB):
    out = torch.zeros(batch, len(rows), vocab)
    for position, (token_id, probability) in enumerate(rows):
        others = (1.0 - probability) / (vocab - 1)
        out[:, position] = torch.log(torch.full((vocab,), others))
        out[:, position, token_id] = torch.log(torch.tensor(probability))
    return out


_paged_runner_cls = NemotronFA4DiffusionRunner


@pytest.fixture(autouse=True, params=["fa4", "flashinfer"])
def paged_backend(request, monkeypatch):
    from fluxserve.backend.execution.runners.nemotron.flashinfer import (
        NemotronFlashInferDiffusionRunner,
    )
    monkeypatch.setattr(
        __import__(__name__), "_paged_runner_cls",
        NemotronFA4DiffusionRunner if request.param == "fa4"
        else NemotronFlashInferDiffusionRunner,
    )


def make_paged_runner(script, *, steps=0, early_stop=True):
    runner = object.__new__(_paged_runner_cls)
    runner.model = SimpleNamespace(model=SimpleNamespace(config=stub_config()))
    runner.device = "cpu"
    runner.runner_config = SimpleNamespace(
        threshold=0.9, mask_id=MASK_ID, eos_id=EOS_ID, eos_ids=(EOS_ID,),
        block_length=BLOCK, steps=steps, gen_length=BLOCK,
    )
    runner.init_decoder()
    runner.block_length = BLOCK
    runner.max_denoise_steps = steps if steps > 0 else BLOCK
    runner.max_length = 256
    runner.num_forwards = 0
    runner.early_stop = early_stop
    runner.last_stats = []
    runner.thinking_budget = load_thinking_budget(runner.runner_config)
    runner.launches = []
    runner.allocate_kv_cache = lambda batch_size: None

    def paged_forward(*, seq_ids, tokens, q_offsets, causal, is_prefill,
                      max_input_len, q_lens=None, positions=None, logits_at=None, row_causal=None):
        runner.launches.append({
            "rows": seq_ids.tolist(),
            "causal": causal,
            "prefill": is_prefill,
            "tokens": tokens.tolist(),
            "offsets": q_offsets.tolist(),
            "q_lens": None if q_lens is None else q_lens.tolist(),
            "logits_at": None if logits_at is None else logits_at.tolist(),
            "row_causal": None if row_causal is None else [bool(x) for x in row_causal],
        })
        out = script(len(runner.launches) - 1, seq_ids, tokens, max_input_len)
        if logits_at is not None:       # the runner's head at one position per row: [rows, 1, vocab]
            out = out[torch.arange(out.shape[0]), logits_at].unsqueeze(1)
        return out

    runner._paged_forward = paged_forward
    return runner


def test_prefill_is_causal_and_seeds_position_zero():
    def script(index, seq_ids, tokens, length):
        if index == 0:
            return logits_for([(9, 0.99), (9, 0.99), (1, 0.99)],
                              batch=len(seq_ids))
        return logits_for([(2, 0.99), (4, 0.99), (5, 0.99), (6, 0.99)],
                          batch=len(seq_ids))

    runner = make_paged_runner(script)
    runner.generate(torch.tensor([[9, 9, 9]]), prompt_lengths=[3],
                    generation_lengths=[BLOCK])

    prefill = runner.launches[0]
    assert prefill["prefill"] is True and prefill["causal"] is True
    denoise = runner.launches[1]
    assert denoise["causal"] is False
    assert denoise["tokens"][0][0] == 1, "seed from the prefill's last logit"
    assert denoise["tokens"][0][1:] == [MASK_ID] * (BLOCK - 1)
    assert denoise["offsets"] == [3], "block starts at the committed prefix"


def test_commit_launch_is_causal_and_follows_the_denoise_launches():
    def script(index, seq_ids, tokens, length):
        if index == 0:
            return logits_for([(9, 0.99), (1, 0.99)], batch=len(seq_ids))
        return logits_for([(2, 0.99), (4, 0.99), (5, 0.99), (6, 0.99)],
                          batch=len(seq_ids))

    runner = make_paged_runner(script)
    runner.generate(torch.tensor([[9, 9]]), prompt_lengths=[2],
                    generation_lengths=[BLOCK])

    assert [(item["causal"], item["prefill"]) for item in runner.launches] == [
        (True, True),    # prefill
        (False, False),  # denoise
        (True, False),   # commit
    ]
    stats = runner.last_stats[0]
    assert (stats["denoise_calls"], stats["commit_calls"]) == (1, 1)


def test_rows_advance_independently_between_denoise_and_commit():
    """A row that resolves first must not pay for its neighbour's steps."""

    def script(index, seq_ids, tokens, length):
        if index == 0:
            return logits_for([(9, 0.99), (1, 0.99)], batch=len(seq_ids))
        out = torch.empty(len(seq_ids), BLOCK, VOCAB)
        for position, row in enumerate(seq_ids.tolist()):
            if row == 0:
                # Row 0 resolves the whole block in one confident step.
                out[position] = logits_for(
                    [(2, 0.99), (4, 0.99), (5, 0.99), (6, 0.99)]
                )[0]
            else:
                # Row 1 is below the threshold, so one position per step.
                out[position] = logits_for(
                    [(2, 0.4), (4, 0.3), (5, 0.2), (6, 0.1)]
                )[0]
        return out

    runner = make_paged_runner(script)
    prompts = torch.tensor([[9, 9], [9, 9]])
    runner.generate(prompts, prompt_lengths=[2, 2], generation_lengths=[BLOCK, BLOCK])

    phases = [
        ("commit" if item["causal"] else "denoise", tuple(item["rows"]))
        for item in runner.launches[1:]
    ]
    assert phases == [
        ("denoise", (0, 1)),  # both rows start together
        ("denoise", (1,)),    # row 0 is already done denoising
        ("commit", (0,)),
        ("denoise", (1,)),
        ("commit", (1,)),
    ]
    assert runner.last_stats[0]["denoise_calls"] == 1
    assert runner.last_stats[1]["denoise_calls"] == 3
    assert [stats["commit_calls"] for stats in runner.last_stats] == [1, 1]


def test_distinct_prompt_lengths_get_one_prefill_launch_each():
    def script(index, seq_ids, tokens, length):
        if index < 2:
            return logits_for([(9, 0.99)] * (length - 1) + [(1, 0.99)],
                              batch=len(seq_ids))
        return logits_for([(2, 0.99), (4, 0.99), (5, 0.99), (6, 0.99)],
                          batch=len(seq_ids))

    runner = make_paged_runner(script)
    prompts = torch.tensor([[9, 9, 9], [9, 9, MASK_ID]])
    runner.generate(prompts, prompt_lengths=[3, 2], generation_lengths=[BLOCK, BLOCK])

    prefills = [item for item in runner.launches if item["prefill"]]
    assert [item["rows"] for item in prefills] == [[1], [0]], "grouped by length"
    assert all(item["causal"] for item in prefills)
    # Blocks then start at each row's own prefix.
    first_denoise = next(item for item in runner.launches if not item["prefill"])
    assert sorted(first_denoise["offsets"]) == [2, 3]


def test_eos_seed_commits_without_a_denoise_launch():
    def script(index, seq_ids, tokens, length):
        if index == 0:
            return logits_for([(9, 0.99), (EOS_ID, 0.99)], batch=len(seq_ids))
        return logits_for([(2, 0.99)] * BLOCK, batch=len(seq_ids))

    runner = make_paged_runner(script)
    runner.generate(torch.tensor([[9, 9]]), prompt_lengths=[2],
                    generation_lengths=[2 * BLOCK])

    assert [item["causal"] for item in runner.launches] == [True, True]
    stats = runner.last_stats[0]
    assert stats["denoise_calls"] == 0
    assert stats["commit_calls"] == 1
    assert stats["denoise_per_block"] == [0]


def test_eager_launch_when_no_graph_is_captured():
    runner = make_paged_runner(lambda *a: logits_for([(1, 0.99)] * BLOCK))
    runner.nemotron_graph_runner = None
    assert runner._graph_replay(
        seq_ids=torch.tensor([0]),
        tokens=torch.zeros(1, BLOCK, dtype=torch.long),
        positions=torch.zeros(1, BLOCK, dtype=torch.long),
        causal=False,
    ) is None


def test_row_states_are_named_constants():
    assert (DENOISE, COMMIT, DONE) == ("denoise", "commit", "done")


def test_paged_block_budget_is_enforced_per_row():
    def script(index, seq_ids, tokens, length):
        if index == 0:
            return logits_for([(9, 0.99), (1, 0.99)], batch=len(seq_ids))
        # Always predicts the mask token, so the block never resolves.
        return logits_for([(MASK_ID, 0.99)] * BLOCK, batch=len(seq_ids))

    runner = make_paged_runner(script, steps=2)
    with pytest.raises(NemotronBlockBudgetExceeded, match="request row 0"):
        runner.generate(torch.tensor([[9, 9]]), prompt_lengths=[2],
                        generation_lengths=[BLOCK])


# --------------------------------------------------------------------------
# Nemotron paged metadata: one task per request, arbitrary offsets
# --------------------------------------------------------------------------


def test_llada_builder_rejects_the_offsets_nemotron_actually_uses():
    """Why a local builder exists, stated as a test rather than a comment."""
    # A 34-token prompt is not a whole number of 32-token blocks, and the
    # first generated block therefore starts at 34.
    with pytest.raises(ValueError, match="block-aligned query lengths"):
        build_block_diffusion_paged_metadata(
            phase="prefill",
            q_offsets=torch.tensor([0]),
            q_lens=torch.tensor([34]),
            page_table=torch.tensor([[0, 1, 2]]),
            max_input_len=34,
            block_length=32,
            page_size=32,
        )
    with pytest.raises(ValueError, match="block-aligned query offsets"):
        build_block_diffusion_paged_metadata(
            phase="decode",
            q_offsets=torch.tensor([34]),
            q_lens=torch.tensor([32]),
            page_table=torch.tensor([[0, 1, 2]]),
            max_input_len=32,
            block_length=32,
            page_size=32,
        )


def test_unaligned_causal_prefill_maps_one_task_across_pages():
    from fluxserve.backend.execution.runners.nemotron.utils import build_nemotron_paged_metadata

    metadata = build_nemotron_paged_metadata(
        phase="prefill",
        q_offsets=torch.tensor([0]),
        q_lens=torch.tensor([34]),
        page_table=torch.tensor([[5, 6, 7]]),
        max_input_len=34,
        block_length=32,
        page_size=32,
        causal=True,
    )
    assert metadata.causal is True
    assert metadata.q_lens_cpu == (34,)
    assert metadata.kv_lens.tolist() == [34]
    assert metadata.qo_indptr.tolist() == [0, 34], "one task, not two blocks"
    assert metadata.max_q_len == 34
    # Positions 0..33 land in physical pages 5 then 6.
    expected = [5 * 32 + offset for offset in range(32)] + [6 * 32, 6 * 32 + 1]
    assert metadata.slot_mapping.tolist() == expected


def test_block_at_an_unaligned_offset_spans_two_pages():
    from fluxserve.backend.execution.runners.nemotron.utils import build_nemotron_paged_metadata

    metadata = build_nemotron_paged_metadata(
        phase="decode",
        q_offsets=torch.tensor([34]),
        q_lens=torch.tensor([32]),
        page_table=torch.tensor([[5, 6, 7]]),
        max_input_len=32,
        block_length=32,
        page_size=32,
        causal=False,
    )
    assert metadata.causal is False
    assert metadata.kv_lens.tolist() == [66], "prefix plus the whole block"
    expected = [6 * 32 + offset for offset in range(2, 32)] + [7 * 32, 7 * 32 + 1]
    assert metadata.slot_mapping.tolist() == expected
    assert metadata.q_token_indices.tolist() == list(range(32))


def test_mixed_length_prefill_packs_each_request_once():
    from fluxserve.backend.execution.runners.nemotron.utils import build_nemotron_paged_metadata

    metadata = build_nemotron_paged_metadata(
        phase="prefill",
        q_offsets=torch.tensor([0, 0]),
        q_lens=torch.tensor([34, 30]),
        page_table=torch.tensor([[0, 1, 2], [3, 4, 5]]),
        max_input_len=34,
        block_length=32,
        page_size=32,
        causal=True,
    )
    assert metadata.qo_indptr.tolist() == [0, 34, 64]
    assert metadata.kv_lens.tolist() == [34, 30]
    # The shorter request is padded in the model input, so the packed gather is
    # not the identity and must skip that padding.
    assert metadata.is_identity_mapping is False
    assert metadata.q_token_indices.tolist() == list(range(34)) + list(
        range(34, 64)
    )


def test_metadata_rejects_a_page_table_that_cannot_cover_the_request():
    from fluxserve.backend.execution.runners.nemotron.utils import build_nemotron_paged_metadata

    with pytest.raises(ValueError, match="needs 3 pages"):
        build_nemotron_paged_metadata(
            phase="decode",
            q_offsets=torch.tensor([34]),
            q_lens=torch.tensor([32]),
            page_table=torch.tensor([[5, 6]]),
            max_input_len=32,
            block_length=32,
            page_size=32,
            causal=False,
        )


# --------------------------------------------------------------------------
# Continuously scheduled paged serving
# --------------------------------------------------------------------------


class FakePlanOp:
    def __init__(self, request_ids, input_lengths, extend_prefix_lens, input_ids,
                 occupied_pages, num_extends):
        self.request_ids = request_ids
        self.input_lengths = input_lengths
        self.extend_prefix_lens = extend_prefix_lens
        self.input_ids = input_ids
        self.occupied_pages = occupied_pages
        self._num_extends = num_extends

    def num_extends(self):
        return self._num_extends


class FakeState:
    def __init__(self, rid, input_ids, max_new_tokens=BLOCK, ignore_eos=False):
        self.rid = rid
        self.input_ids = list(input_ids)
        self.output_ids = []
        self.max_new_tokens = max_new_tokens
        self.ignore_eos = ignore_eos
        self.finished_reason = None
        self.plan_prefill_done = False
        self.current_decode_block = 0

    @property
    def finished(self):
        return self.finished_reason is not None


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(value) for value in ids)


class FakePagedCache:
    page_size = 16

    def __init__(self):
        self.page_tables = None

    def set_page_tables(self, slots, pages):
        self.page_tables = (list(slots), [list(item) for item in pages])


def make_plan_runner(script, *, max_num_seqs=4):
    runner = make_paged_runner(script)
    runner.server_args = SimpleNamespace(
        scheduler_num_device_pages=64, max_num_seqs=max_num_seqs
    )
    runner._paged_request_slots = {}
    runner._request_seeds = {}
    runner.past_key_values = FakePagedCache()
    runner.ensure_paged_kv_cache = lambda *, num_device_pages: None
    return runner


def run_plan(runner, op, states):
    import asyncio

    return asyncio.run(
        runner.execute_paged_forward_plan(op, states, FakeTokenizer())
    )


def test_plan_prefill_is_causal_and_stores_the_seed():
    def script(index, seq_ids, tokens, length):
        return logits_for([(9, 0.99)] * (length - 1) + [(1, 0.99)],
                          batch=len(seq_ids))

    runner = make_plan_runner(script)
    states = {"r0": FakeState("r0", [5] * 34)}
    op = FakePlanOp(["r0"], [34], [0], [5] * 34, [[0, 1, 2]], 1)
    results = run_plan(runner, op, states)

    assert [item.rid for item in results] == ["r0"]
    assert results[0].token_ids == []
    assert states["r0"].plan_prefill_done is True
    assert runner._request_seeds["r0"] == 1
    assert runner.launches[0]["causal"] is True
    assert runner.launches[0]["prefill"] is True


def test_an_intermediate_prefill_chunk_yields_no_seed():
    def script(index, seq_ids, tokens, length):
        return logits_for([(9, 0.99)] * (length - 1) + [(1, 0.99)],
                          batch=len(seq_ids))

    runner = make_plan_runner(script)
    states = {"r0": FakeState("r0", [5] * 70)}
    # Only the first 32 tokens of a 70-token prompt.
    op = FakePlanOp(["r0"], [32], [0], [5] * 32, [[0, 1, 2]], 1)
    run_plan(runner, op, states)
    assert "r0" not in runner._request_seeds

    op2 = FakePlanOp(["r0"], [38], [32], [5] * 38, [[0, 1, 2]], 1)
    run_plan(runner, op2, states)
    assert runner._request_seeds["r0"] == 1


def test_a_plan_prefill_over_the_token_budget_is_split_by_length():
    def script(index, seq_ids, tokens, length):
        out = torch.zeros(len(seq_ids), length, VOCAB)
        for row in range(len(seq_ids)):
            out[row, :, int(tokens[row, 0])] = 5.0      # a row's seed is its first prompt token
        return out

    prompts = {"r0": [4] * 34, "r1": [5] * 20, "r2": [6] * 30}
    op = FakePlanOp(list(prompts), [34, 20, 30], [0, 0, 0], prompts["r0"] + prompts["r1"] + prompts["r2"],
                    [[0, 1, 2], [3, 4], [5, 6]], 3)

    runner = make_plan_runner(script)
    runner.runner_config.nemotron_prefill_token_budget = 64
    run_plan(runner, op, {rid: FakeState(rid, ids) for rid, ids in prompts.items()})
    prefills = [x for x in runner.launches if x["prefill"]]
    assert [x["q_lens"] for x in prefills] == [[20, 30], [34]]     # by length; 3 x 34 = 102 > 64
    assert all(len(x["tokens"]) * len(x["tokens"][0]) <= 64 for x in prefills)
    assert all(x["logits_at"] == [n - 1 for n in x["q_lens"]] for x in prefills)
    assert {rid: runner._request_seeds[rid] for rid in prompts} == {"r0": 4, "r1": 5, "r2": 6}

    within = make_plan_runner(script)                  # the default budget: one launch, the scheduler's order
    run_plan(within, op, {rid: FakeState(rid, ids) for rid, ids in prompts.items()})
    prefills = [x for x in within.launches if x["prefill"]]
    assert [x["q_lens"] for x in prefills] == [[34, 20, 30]]
    assert within._request_seeds == runner._request_seeds


def test_one_plan_call_advances_each_request_by_exactly_one_block():
    def script(index, seq_ids, tokens, length):
        return logits_for([(2, 0.99), (4, 0.99), (5, 0.99), (6, 0.99)],
                          batch=len(seq_ids))

    runner = make_plan_runner(script)
    states = {"r0": FakeState("r0", [5] * 34, max_new_tokens=3 * BLOCK)}
    states["r0"].plan_prefill_done = True
    runner._paged_request_slots["r0"] = 0
    runner._request_seeds["r0"] = 1
    op = FakePlanOp(["r0"], [], [], [], [[0, 1, 2, 3]], 0)
    results = run_plan(runner, op, states)

    assert len(results) == 1
    result = results[0]
    assert result.decode_block_completed is True
    assert result.reserve_tokens == BLOCK
    assert result.finished is False
    assert result.token_ids == [1, 2, 4, 5][:BLOCK] or len(result.token_ids) == BLOCK
    # One denoise launch and one commit launch, nothing more.
    assert [item["causal"] for item in runner.launches] == [False, True]


def test_decode_without_a_seed_fails_instead_of_guessing():
    runner = make_plan_runner(lambda *a: logits_for([(1, 0.99)] * BLOCK))
    states = {"r0": FakeState("r0", [5] * 34)}
    runner._paged_request_slots["r0"] = 0
    op = FakePlanOp(["r0"], [], [], [], [[0, 1]], 0)
    with pytest.raises(RuntimeError, match="without a seed"):
        run_plan(runner, op, states)


def test_finished_requests_release_their_slot_and_seed():
    def script(index, seq_ids, tokens, length):
        return logits_for([(EOS_ID, 0.99)] * BLOCK, batch=len(seq_ids))

    runner = make_plan_runner(script)
    states = {"r0": FakeState("r0", [5] * 34, max_new_tokens=3 * BLOCK)}
    runner._paged_request_slots["r0"] = 0
    runner._request_seeds["r0"] = 1
    op = FakePlanOp(["r0"], [], [], [], [[0, 1, 2, 3]], 0)
    results = run_plan(runner, op, states)

    assert results[0].finished is True
    assert results[0].finish_reason == "stop"
    assert "r0" not in runner._paged_request_slots
    assert "r0" not in runner._request_seeds, "page reuse must not inherit a seed"


def test_a_failing_plan_releases_every_slot_it_claimed():
    def script(index, seq_ids, tokens, length):
        raise RuntimeError("kernel exploded")

    runner = make_plan_runner(script)
    states = {"r0": FakeState("r0", [5] * 34)}
    op = FakePlanOp(["r0"], [34], [0], [5] * 34, [[0, 1, 2]], 1)
    with pytest.raises(RuntimeError, match="kernel exploded"):
        run_plan(runner, op, states)
    assert runner._paged_request_slots == {}


def test_scheduler_prefills_the_whole_prompt_only_when_asked():
    from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter

    state = SimpleNamespace(
        rid="r0", input_ids=[1] * 70,
        aligned_prefill_length=lambda page: (70 // page) * page,
    )
    captured = []

    class Spec:
        pass

    adapter = object.__new__(PagedSchedulerAdapter)
    adapter.page_size = 32
    adapter.max_model_len = 4096
    adapter._active = set()
    adapter._prefill_length = {}
    adapter._request_spec_cls = Spec
    adapter._scheduler = SimpleNamespace(
        submit_requests=lambda specs: captured.extend(
            spec.prefill_length for spec in specs
        )
    )

    adapter.full_prompt_prefill = False
    adapter.submit([state])
    assert captured == [64], "LLaDA keeps the block-aligned floor"

    adapter._active.clear()
    adapter.full_prompt_prefill = True
    adapter.submit([state])
    assert captured == [64, 70]


# --------------------------------------------------------------------------
# Decode graph bookkeeping (capture itself needs a GPU)
# --------------------------------------------------------------------------


def graph_runner(buckets=(1, 2, 4)):
    from fluxserve.backend.execution.fa4_cuda_graph_runner import (
        NemotronCudaGraphRunner,
    )

    return NemotronCudaGraphRunner(buckets)


def test_buckets_round_up_and_reject_oversize_batches():
    runner = graph_runner()
    assert runner.bucket_for(1) == 1
    assert runner.bucket_for(2) == 2
    assert runner.bucket_for(3) == 4
    assert runner.bucket_for(4) == 4
    with pytest.raises(ValueError, match="no Nemotron decode graph bucket"):
        runner.bucket_for(5)
    with pytest.raises(ValueError):
        graph_runner(buckets=(0,))


def test_can_replay_requires_a_captured_variant_for_that_causality():
    runner = graph_runner()
    fake = SimpleNamespace(past_key_values=object(), block_length=BLOCK)
    # Nothing captured yet.
    assert not runner.can_replay(fake, batch_size=1, length=BLOCK, causal=False)

    runner.cache = fake.past_key_values
    runner.entries[(1, False)] = object()
    assert runner.can_replay(fake, batch_size=1, length=BLOCK, causal=False)
    # The commit variant is a separate capture: the kernel specialises on the
    # flag, so a denoise graph cannot serve a commit.
    assert not runner.can_replay(fake, batch_size=1, length=BLOCK, causal=True)
    # Wrong token shape, oversize batch, or a different KV allocation.
    assert not runner.can_replay(fake, batch_size=1, length=BLOCK + 1, causal=False)
    assert not runner.can_replay(fake, batch_size=99, length=BLOCK, causal=False)
    assert not runner.can_replay(
        SimpleNamespace(past_key_values=object(), block_length=BLOCK),
        batch_size=1, length=BLOCK, causal=False,
    )


def test_a_forward_without_its_graph_is_counted_and_named_once(caplog):
    # an eager forward in place of a replay (before the capture, after the KV cache was allocated again, above the
    # largest bucket) shows in the stats' decode_fallback_count, and the first one in the log with its reason
    runner = make_plan_runner(_all_fast)
    graph = graph_runner()
    runner.nemotron_graph_runner = graph
    tokens = torch.zeros(1, BLOCK, dtype=torch.long)
    with caplog.at_level("WARNING"):
        for _ in range(3):
            assert runner._graph_replay(seq_ids=torch.tensor([0]), tokens=tokens, positions=tokens,
                                        causal=False) is None
    assert graph.stats()["decode_fallback_count"] == 3
    assert caplog.text.count("runs eagerly (no graph captured)") == 1


def test_stats_separate_the_two_variants():
    runner = graph_runner()
    runner.entries[(1, False)] = object()
    runner.entries[(1, True)] = object()
    runner.entries[(2, False)] = object()
    stats = runner.stats()
    assert stats["denoise_capture_count"] == 2
    assert stats["commit_capture_count"] == 1
    assert stats["decode_capture_count"] == 3


# --------------------------------------------------------------------------
# Statistics for the request policy and the decode trace
# --------------------------------------------------------------------------


def _one_position_per_step(index, seq_ids, tokens, length):
    """Prefill (a prompt longer than a block) seeds token 1; a denoising forward is below the threshold
    everywhere, so a block of BLOCK = 4 (the seed and three masks) takes three denoising forwards."""
    if length != BLOCK:
        return logits_for([(9, 0.99)] * (length - 1) + [(1, 0.99)], batch=len(seq_ids))
    return logits_for([(2, 0.4), (4, 0.3), (5, 0.2), (6, 0.1)], batch=len(seq_ids))


def _serve_blocks(collect, blocks=2, tracer=None, monkeypatch=None):
    from fluxserve.backend.execution.runners.nemotron import fa4 as nemotron_fa4

    if tracer is not None:
        monkeypatch.setattr(nemotron_fa4, "get_decode_tracer", lambda: tracer)
    runner = make_plan_runner(_one_position_per_step)
    runner.server_args.collect_block_stats = collect
    states = {"r0": FakeState("r0", [5] * 34, max_new_tokens=8 * BLOCK)}
    run_plan(runner, FakePlanOp(["r0"], [34], [0], [5] * 34, [[0, 1, 2]], 1), states)
    out = []
    for _ in range(blocks):
        (result,) = run_plan(runner, FakePlanOp(["r0"], [], [], [], [[0, 1, 2, 3]], 0), states)
        out.append(result)
        states["r0"].output_ids.extend(result.token_ids)
        states["r0"].current_decode_block += 1      # what the engine's mark_decode_block_done does
    return runner, out


def test_the_prefill_runs_the_head_at_the_last_prompt_position_only():
    runner, _ = _serve_blocks(False, blocks=0)
    assert runner.launches[0]["prefill"] and runner.launches[0]["logits_at"] == [33]
    assert runner._request_seeds["r0"] == 1


def test_block_statistics_reach_the_policy_and_change_nothing():
    _, plain = _serve_blocks(False)
    _, kept = _serve_blocks(True)
    assert [r.token_ids for r in kept] == [r.token_ids for r in plain]
    assert all(r.block_stats is None for r in plain)
    keys = {"conf_min", "conf_mean", "commit_max", "eos_mass_max", "eos_max", "ent_mean", "ent_max"}
    for result in kept:
        steps, features = result.block_stats
        assert steps == 4 and result.forwards == 4          # three denoising forwards and the commit
        assert set(features) == keys
        assert 0.0 < features["conf_min"] <= features["conf_mean"] <= 1.0
        assert features["commit_max"] == 1.0
    assert [r.forwards for r in plain] == [4, 4], "the timing log counts forwards either way"


def test_the_trace_writes_one_block_record_per_plan(monkeypatch):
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

    _, results = _serve_blocks(False, blocks=3, tracer=Tracer(), monkeypatch=monkeypatch)
    assert prefills == [(["r0"], [34])]
    assert [w["block"] for w in written] == [0, 1, 2]
    assert [w["block_start"] for w in written] == [34, 34 + BLOCK, 34 + 2 * BLOCK]
    assert [len(w["steps"]) for w in written] == [r.block_stats[0] for r in results]
    for w in written:
        assert [x["masks"] for x in w["steps"]] == [3, 2, 1, 0]       # the commit forward has none
        assert [x["committed"] for x in w["steps"]] == [1, 1, 1, 0]
        assert all(x["rows"] == 1 and x["ms"] >= 0.0 for x in w["steps"])


# --------------------------------------------------------------------------
# The request policy's mask vector
# --------------------------------------------------------------------------


def _serve_with_tap(layer, blocks=2, tracer=None, monkeypatch=None):
    """``_serve_blocks`` with a model tap: every launch leaves a residual stream whose value at a position is
    the position itself, so the mean over a block's masked positions is known (block 0: the seed at 0 and
    masks at 1 .. BLOCK - 1)."""
    from fluxserve.backend.execution.runners.nemotron import fa4 as nemotron_fa4

    if tracer is not None:
        monkeypatch.setattr(nemotron_fa4, "get_decode_tracer", lambda: tracer)
    runner = make_plan_runner(_one_position_per_step)
    runner.server_args.collect_block_stats = False
    runner.mask_vector_layer = layer
    inner = runner._paged_forward

    def with_tap(**kwargs):
        out = inner(**kwargs)
        rows, length = kwargs["tokens"].shape
        runner.model.model.tap = torch.arange(length, dtype=torch.float32).repeat(rows, 1).unsqueeze(-1).expand(
            rows, length, 3).clone()
        return out

    runner._paged_forward = with_tap
    states = {"r0": FakeState("r0", [5] * 34, max_new_tokens=8 * BLOCK)}
    run_plan(runner, FakePlanOp(["r0"], [34], [0], [5] * 34, [[0, 1, 2]], 1), states)
    out = []
    for _ in range(blocks):
        (result,) = run_plan(runner, FakePlanOp(["r0"], [], [], [], [[0, 1, 2, 3]], 0), states)
        out.append(result)
        states["r0"].output_ids.extend(result.token_ids)
        states["r0"].current_decode_block += 1
    return runner, out


def test_the_first_block_reports_its_mask_vector_once_and_changes_nothing():
    _, plain = _serve_with_tap(0)
    _, tapped = _serve_with_tap(2)
    assert [r.token_ids for r in tapped] == [r.token_ids for r in plain]
    assert all(r.mask_vector is None for r in plain), "no vector without the tap layer"
    first, second = tapped
    expected = sum(range(1, BLOCK)) / (BLOCK - 1)                 # the masked positions of block 0's first step
    assert first.mask_vector is not None and first.mask_vector.shape == (3,)
    assert torch.allclose(torch.as_tensor(first.mask_vector), torch.full((3,), expected))
    assert second.mask_vector is None, "only the first denoising forward of the first block reports"


def test_the_block_loop_asks_the_layer_trace_for_first_step_rows_of_eager_forwards(monkeypatch):
    calls = []

    class Tracer:
        layers_enabled = True

        def ensure_layer_hooks(self, model):
            calls.append("hooks")

        def begin_plan(self, rows):
            pass

        def record_steps(self, slot, records):
            pass

        def end_plan(self):
            pass

        def record_prefill(self, rids, lengths, ms):
            pass

        def block0_layer_means(self, seq_ids, block, mask_id, rows):
            calls.append(("means", list(rows), block[:, 1:].eq(mask_id).all().item()))

    _serve_with_tap(0, blocks=2, tracer=Tracer(), monkeypatch=monkeypatch)
    means = [c for c in calls if c != "hooks"]
    assert "hooks" in calls
    assert means == [("means", [0], True)], "one call, at block 0's first denoising forward, before its step"


def test_layer_hooks_keep_the_stream_of_a_layer_that_returns_its_cache(tmp_path):
    import base64
    import json

    import numpy as np
    from fluxserve.backend.metrics.decode_trace import DecodeTracer

    class Layer(torch.nn.Module):
        def __init__(self, add):
            super().__init__()
            self.add = add

        def forward(self, x):
            return x + self.add, ["present key values"]

    class Inner(torch.nn.Module):
        layer_output_is_stream = True

        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(16, 2)
            self.layers = torch.nn.ModuleList([Layer(1.0), Layer(10.0)])

        def forward(self, ids):
            h = self.embed_tokens(ids)
            for layer in self.layers:
                h, _ = layer(h)
            return h

    inner = Inner()
    tracer = DecodeTracer(str(tmp_path / "trace.jsonl"))
    tracer.layers_enabled = True
    tracer.ensure_layer_hooks(SimpleNamespace(model=inner))
    mask = 15
    ids = torch.tensor([[3, mask, mask, 4], [5, mask, mask, mask]])
    with torch.no_grad():
        inner(ids)
    tracer.begin_plan({7: {"rid": "a", "block": 0}, 8: {"rid": "b", "block": 0}})
    tracer.block0_layer_means(torch.tensor([7, 8]), ids, mask, rows=[1])
    tracer._file.flush()
    lines = [json.loads(line) for line in open(tmp_path / "trace.jsonl")]
    assert [x["rids"] for x in lines] == [["b"]], "only the named row"
    rec = lines[0]
    means = torch.from_numpy(np.frombuffer(base64.b64decode(rec["mask"]), np.float16).astype(np.float32)).view(3, 2)
    emb = inner.embed_tokens.weight[mask].detach()
    assert rec["layers"] == 3 and rec["n_mask"] == 3
    for layer, add in enumerate((0.0, 1.0, 11.0)):              # the stream, not the stream plus the cache
        assert torch.allclose(means[layer], emb + add, atol=1e-2)


def test_the_step_profile_splits_each_plan_and_changes_nothing(monkeypatch, tmp_path):
    import json

    from fluxserve.backend.execution.runners.nemotron import fa4 as nemotron_fa4
    from fluxserve.backend.metrics.step_profile import StepProfile

    _, plain = _serve_blocks(False)
    profile = StepProfile(str(tmp_path / "profile.jsonl"))
    monkeypatch.setattr(nemotron_fa4, "get_step_profile", lambda: profile)
    _, profiled = _serve_blocks(True)
    assert [r.token_ids for r in profiled] == [r.token_ids for r in plain]
    lines = [json.loads(line) for line in open(tmp_path / "profile.jsonl")]
    assert len(lines) == 2, "one line per decode plan"
    for line in lines:
        assert line["model"] == "nemotron" and line["rows"] == 1
        assert line["denoise_forwards"] == 3 and line["denoise_rows"] == 3       # three denoising forwards
        assert line["commit_forwards"] == 1 and line["commit_rows"] == 1
        for part in ("denoise_forward", "stats", "decode_step", "records", "commit_forward", "commit_step"):
            assert line[f"{part}_ms"] >= 0.0
        assert line["plan_ms"] >= sum(line[f"{p}_ms"] for p in ("denoise_forward", "stats", "decode_step"))


# -- plans of a fixed number of forwards --------------------------------------------


def _two_speeds(index, seq_ids, tokens, length):
    """KV slot 1 resolves its block in one denoising forward, slot 0 one position per forward; a prefill seeds 1."""
    if length != BLOCK:
        return logits_for([(9, 0.99)] * (length - 1) + [(1, 0.99)], batch=len(seq_ids))
    slow = logits_for([(2, 0.4), (4, 0.3), (5, 0.2), (6, 0.1)])
    fast = logits_for([(2, 0.99), (4, 0.99), (5, 0.99), (6, 0.99)])
    return torch.cat([fast if int(slot) == 1 else slow for slot in seq_ids.tolist()])


def _serve(script, prompts, plans, *, forwards=0, collect=False):
    """Prefill the requests, then run ``plans`` decode plans (``forwards`` > 0: plans of that many forwards),
    updating the states as the engine does. Returns the runner, the states and the results per plan."""
    runner = make_plan_runner(script, max_num_seqs=8)
    runner.server_args.collect_block_stats = collect
    runner.server_args.decode_plan_forwards = forwards
    runner.server_args.decode_plan_lookahead = 2
    states = {rid: FakeState(rid, ids, max_new_tokens=8 * BLOCK) for rid, ids in prompts.items()}
    rids = list(prompts)
    run_plan(runner, FakePlanOp(rids, [len(prompts[r]) for r in rids], [0] * len(rids),
                                [t for r in rids for t in prompts[r]], [[8 * i, 8 * i + 1, 8 * i + 2] for i in range(len(rids))],
                                len(rids)), states)
    out = []
    for _ in range(plans):
        live = [r for r in rids if not states[r].finished]
        if not live:
            break
        pages = [[8 * rids.index(r) + k for k in range(8)] for r in live]   # 128 positions: every block fits
        results = run_plan(runner, FakePlanOp(live, [], [], [], pages, 0), states)
        for result in results:
            state = states[result.rid]
            state.output_ids.extend(result.token_ids)
            blocks = result.decode_blocks if result.decode_blocks is not None else int(result.decode_block_completed)
            state.current_decode_block += blocks
            if result.finished:
                state.finished_reason = result.finish_reason
        out.append(results)
    return runner, states, out


def test_a_request_alone_decodes_in_plans_as_in_the_block_loop():
    prompts = {"r0": [5] * 34}
    loop, loop_states, _ = _serve(_one_position_per_step, prompts, plans=5)
    plans, plan_states, results = _serve(_one_position_per_step, prompts, plans=10, forwards=2)
    assert plan_states["r0"].output_ids[: len(loop_states["r0"].output_ids)] == loop_states["r0"].output_ids
    # the same launches in the same order: three denoising forwards and the commit per block, never mixed
    decode = lambda runner: [(x["causal"], x["tokens"]) for x in runner.launches if not x["prefill"]]
    assert decode(plans)[: len(decode(loop))] == decode(loop)
    assert all(x["row_causal"] is None for x in plans.launches)
    first = results[0][0]
    assert first.decode_blocks == 0 and first.block_forwards == 2 and first.update_reserve and first.forwards == 2
    second = results[1][0]
    assert second.decode_blocks == 1 and second.token_ids == loop_states["r0"].output_ids[: len(second.token_ids)]


def test_rows_in_different_phases_share_one_launch():
    prompts = {"r0": [5] * 34, "r1": [5] * 34}
    _, loop_states, _ = _serve(_two_speeds, prompts, plans=3)
    runner, plan_states, _ = _serve(_two_speeds, prompts, plans=6, forwards=4)
    mixed = [x for x in runner.launches if x["row_causal"] is not None]
    assert mixed, "a commit next to a denoising step"
    assert all(x["causal"] is False and len(set(x["row_causal"])) == 2 for x in mixed)
    for rid in prompts:                                 # each request's output is its own, whatever the batch
        n = min(len(loop_states[rid].output_ids), len(plan_states[rid].output_ids))
        assert n >= 2 * BLOCK - 2
        assert plan_states[rid].output_ids[:n] == loop_states[rid].output_ids[:n]


def test_a_paused_block_goes_on_in_the_next_plan():
    prompts = {"r0": [5] * 34}
    runner, _, results = _serve(_one_position_per_step, prompts, plans=4, forwards=1, collect=True)
    assert [r[0].decode_blocks for r in results] == [0, 0, 0, 1]
    assert [r[0].block_forwards for r in results] == [1, 2, 3, 0]
    steps, features = results[3][0].block_stats
    assert steps == 4 and features["commit_max"] == 1.0      # three denoising forwards and the commit
    assert "r0" not in runner._plan_rows or runner._plan_rows["r0"].denoise_steps == 0


def test_mixed_causality_takes_each_tasks_own_call():
    from fluxserve.backend.layers.attention.fa4 import FA4PagedAttention

    calls = []

    def kernel(q, k, v, *, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, max_seqlen_q, max_seqlen_k,
               page_table, softmax_scale, causal, return_lse):
        calls.append((causal, seqused_q.tolist(), seqused_k.tolist()))
        return torch.full_like(q, 1.0 if causal else 0.0)

    meta = SimpleNamespace(row_causal=torch.tensor([False, True, False]),
                           qo_indptr=torch.tensor([0, 4, 8, 12], dtype=torch.int32),
                           kv_lens=torch.tensor([10, 20, 30], dtype=torch.int32), max_q_len=4, max_kv_len=30)
    me = SimpleNamespace(config=SimpleNamespace(scale=1.0))
    q = torch.zeros(12, 2, 8)
    out = FA4PagedAttention._mixed_causal(me, kernel, q, None, None, meta, None)
    assert calls == [(False, [4, 0, 4], [10, 0, 30]), (True, [0, 4, 0], [0, 20, 0])]
    assert out[:, 0, 0].tolist() == [0.0] * 4 + [1.0] * 4 + [0.0] * 4


def test_the_metadata_carries_one_causal_flag_per_row():
    from fluxserve.backend.execution.runners.nemotron.utils import build_nemotron_paged_metadata

    meta = build_nemotron_paged_metadata(
        phase="decode", q_offsets=torch.tensor([34, 40]), q_lens=torch.tensor([BLOCK, BLOCK]),
        page_table=torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]]), max_input_len=BLOCK, block_length=BLOCK,
        page_size=16, causal=False, row_causal=[True, False])
    assert meta.row_causal.tolist() == [True, False]
    plain = build_nemotron_paged_metadata(
        phase="decode", q_offsets=torch.tensor([34]), q_lens=torch.tensor([BLOCK]),
        page_table=torch.tensor([[0, 1, 2, 3]]), max_input_len=BLOCK, block_length=BLOCK, page_size=16,
        causal=True)
    assert plain.row_causal is None and plain.causal is True


def test_mixed_graphs_need_fa4():
    from fluxserve.backend.execution.fa4_cuda_graph_runner import (
        NEMOTRON_COMMIT, NEMOTRON_DENOISE, NEMOTRON_MIXED, NemotronCudaGraphRunner)

    graphs = NemotronCudaGraphRunner((1, 2), backend="fa4", variants=(NEMOTRON_DENOISE, NEMOTRON_COMMIT, NEMOTRON_MIXED))
    assert graphs.variants == (False, True, "mixed")
    with pytest.raises(ValueError):
        NemotronCudaGraphRunner((1, 2), backend="flashinfer", variants=(NEMOTRON_MIXED,))


def test_sm120_mixed_causality_matches_one_call_per_flag_bitwise():
    """The FA4 path of a plan's mixed forward (``_mixed_causal``): each task's output equals, bit for bit, the
    output of a forward whose tasks all share its causality. Runs with the GPU jobs."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires an SM120 GPU")
    from fluxserve.backend.execution.runners.nemotron.utils import build_nemotron_paged_metadata

    torch.manual_seed(11)
    device, page_size, length = "cuda", 16, 16
    q_offsets, q_lens = torch.tensor([34, 50, 18]), torch.tensor([length] * 3)
    page_table = torch.arange(15, device=device).reshape(3, 5)
    config = AttentionForwardConfig(layer_id=0, num_heads=4, num_kv_heads=2, head_dim=64,
                                    num_key_value_groups=2, scale=64**-0.5)
    q = torch.randn(3, 4, length, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(3, 2, length, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    cache = tuple(torch.randn(15, page_size, 2, 64, device=device, dtype=torch.bfloat16) for _ in range(2))

    def run(causal, row_causal=None):
        meta = build_nemotron_paged_metadata(
            phase="decode", q_offsets=q_offsets, q_lens=q_lens, page_table=page_table, max_input_len=length,
            block_length=length, page_size=page_size, causal=causal, row_causal=row_causal)
        return FA4PagedAttention(config).forward(q, k, v, tuple(c.clone() for c in cache), meta)

    mixed, bidirectional, causal = run(False, [False, True, False]), run(False), run(True)
    torch.cuda.synchronize()
    assert torch.equal(mixed[[0, 2]], bidirectional[[0, 2]])
    assert torch.equal(mixed[1], causal[1])
    assert not torch.equal(bidirectional[1], causal[1])        # the flag does change that task


# -- the plans' KV reservation against the native scheduler's ledger ------------------------

class _SpaceTaken:
    """The native scheduler's KV space per request (flux-scheduler: LocalKVAllocator::Acquire; the first prefill chunk
    takes its tokens and decode_input_tokens = the page, the first decode schedule the page once more, every later
    decode schedule the reserve the request's last result sent; pages follow the space taken)."""

    def __init__(self, page):
        self.page, self.taken, self.reserve = page, {}, {}

    def prefill(self, rid, tokens):
        self.taken[rid] = tokens + self.page
        self.reserve[rid] = self.page

    def schedule(self, rid):
        self.taken[rid] += self.reserve[rid]
        return -(-self.taken[rid] // self.page)

    def result(self, result):
        if result.reserve_tokens > 0 or result.update_reserve:
            self.reserve[result.rid] = result.reserve_tokens


def _all_fast(index, seq_ids, tokens, length):
    """A prefill seeds token 1; every denoising forward resolves its whole block."""
    if length != BLOCK:
        return logits_for([(9, 0.99)] * (length - 1) + [(1, 0.99)], batch=len(seq_ids))
    return logits_for([(2, 0.99), (4, 0.99), (5, 0.99), (6, 0.99)], batch=len(seq_ids))


def _serve_ledgered(script, prompts, *, forwards, max_new, max_plans=200):
    """Prefill, then plans until every request is done, the pages of each row given as the native scheduler would
    give them from the reserves the results sent."""
    runner = make_plan_runner(script, max_num_seqs=8)
    runner.server_args.collect_block_stats = False
    runner.server_args.decode_plan_forwards = forwards
    runner.server_args.decode_plan_lookahead = 2
    page = runner.past_key_values.page_size
    space = _SpaceTaken(page)
    states = {rid: FakeState(rid, ids, max_new_tokens=max_new, ignore_eos=True) for rid, ids in prompts.items()}
    rids = list(prompts)
    base = {rid: 12 * i for i, rid in enumerate(rids)}       # 12 pages each within the pool of 64
    for rid in rids:
        space.prefill(rid, len(prompts[rid]))
    pages = [list(range(base[r], base[r] + -(-space.taken[r] // page))) for r in rids]
    run_plan(runner, FakePlanOp(rids, [len(prompts[r]) for r in rids], [0] * len(rids),
                                [t for r in rids for t in prompts[r]], pages, len(rids)), states)
    held = []
    for _ in range(max_plans):
        live = [r for r in rids if not states[r].finished]
        if not live:
            break
        pages = [list(range(base[r], base[r] + space.schedule(r))) for r in live]
        held.append({r: len(p) * page for r, p in zip(live, pages)})
        for result in run_plan(runner, FakePlanOp(live, [], [], [], pages, 0), states):
            if result.error is not None:                # a request that failed alone (the engine fails it)
                raise RuntimeError(result.error)
            space.result(result)
            state = states[result.rid]
            state.output_ids.extend(result.token_ids)
            blocks = result.decode_blocks if result.decode_blocks is not None else int(result.decode_block_completed)
            state.current_decode_block += blocks
            if result.finished:
                state.finished_reason = result.finish_reason
    return runner, states, space, held


def test_plans_reserve_from_the_space_taken_when_the_prompt_is_off_the_page():
    # prompts off and on the page (16); 12 blocks of 4 each; plans of 1 and 2 forwards, two blocks of lookahead
    prompts = {"a": [5] * 5, "b": [5] * 13, "c": [5] * 34, "d": [5] * 16, "e": [5] * 32}
    for forwards in (1, 2):
        runner, states, space, held = _serve_ledgered(_all_fast, prompts, forwards=forwards, max_new=12 * BLOCK)
        for rid, state in states.items():
            assert state.finished and len(state.output_ids) == 12 * BLOCK, (forwards, rid)
            # the space taken never runs more than the lookahead past the request's last block
            assert space.taken[rid] <= len(prompts[rid]) + 12 * BLOCK + 2 * space.page, (forwards, rid)
        assert runner._kv_acquired == {} and runner._kv_pending == {}     # forgotten with the slots


def test_reserving_from_the_pages_held_runs_short_of_a_page():
    """The negative control: the formula before the ledger (the reserve less the pages held) fails as it did on the GPU."""
    _Runner = _paged_runner_cls

    def old(self, rid, need, cover, page_size):
        reserve = max(0, int(need) - int(cover))
        self._kv_ledger()[1][rid] = reserve
        return reserve

    original = _Runner._plan_reserve
    _Runner._plan_reserve = old
    try:
        with pytest.raises(RuntimeError, match="KV pages cover"):
            _serve_ledgered(_all_fast, {"a": [5] * 5}, forwards=2, max_new=12 * BLOCK)
    finally:
        _Runner._plan_reserve = original


def _serve_native(prompts, *, max_new, forwards, max_scheduled_tokens):
    """The real native scheduler (PagedSchedulerAdapter, page 16) drives the plan runner as AsyncLLM does."""
    from fluxserve.backend.engine.request import RequestState
    from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter

    adapter = PagedSchedulerAdapter(max_batch_size=8, max_scheduled_tokens=max_scheduled_tokens, page_size=16,
                                    num_device_pages=64, max_model_len=4096, max_resident_requests=8,
                                    decode_with_prefill=True, full_prompt_prefill=True)   # as cli/launch.py
    runner = make_plan_runner(_all_fast, max_num_seqs=8)
    runner.server_args.collect_block_stats = False
    runner.server_args.decode_plan_forwards = forwards
    runner.server_args.decode_plan_lookahead = 2
    states = {rid: RequestState(rid=rid, input_ids=list(ids), max_new_tokens=max_new) for rid, ids in prompts.items()}
    adapter.submit(states.values())
    plans = 0
    while any(not st.finished for st in states.values()):
        ops = list(adapter.next_plan().forward)
        assert ops, "no forward operation while requests are unfinished"
        for op in ops:
            token_results, reserve, finished = {}, {}, []
            for r in run_plan(runner, op, states):          # as AsyncLLM._execute_forward_op
                if r.error is not None:                     # a request that failed alone (the engine fails it)
                    raise RuntimeError(r.error)
                st = states[r.rid]
                for _ in range(r.decode_blocks or 0):
                    st.mark_decode_block_done()
                st.output_ids.extend(r.token_ids)
                if r.token_ids:
                    token_results[r.rid] = r.token_ids
                if r.finished:
                    st.finished_reason = r.finish_reason
                    finished.append(r.rid)
                elif r.reserve_tokens > 0 or r.update_reserve:
                    reserve[r.rid] = r.reserve_tokens
            adapter.advance_forward(token_results=token_results, reserve_tokens=reserve, finished_ids=finished)
        plans += 1
        assert plans < 2000
    assert not adapter.take_dropped()
    return runner, states


@pytest.mark.parametrize("max_scheduled_tokens", [4096, 24])     # 24: prompts prefilled in chunks
@pytest.mark.parametrize("forwards", [1, 2])
def test_plans_finish_on_the_native_scheduler_with_prompts_off_the_page(forwards, max_scheduled_tokens):
    prompts = {"a": [5] * 5, "b": [5] * 13, "c": [5] * 34, "d": [5] * 16, "e": [5] * 50}
    runner, states = _serve_native(prompts, max_new=12 * BLOCK, forwards=forwards,
                                   max_scheduled_tokens=max_scheduled_tokens)
    for rid, st in states.items():
        assert len(st.output_ids) == 12 * BLOCK and st.finished_reason == "length", rid
    assert runner._kv_acquired == {} and runner._kv_pending == {}


def test_the_native_scheduler_runs_short_with_the_old_reserve():
    _Runner = _paged_runner_cls

    def old(self, rid, need, cover, page_size):
        reserve = max(0, int(need) - int(cover))
        self._kv_ledger()[1][rid] = reserve
        return reserve

    original = _Runner._plan_reserve
    _Runner._plan_reserve = old
    try:
        with pytest.raises(RuntimeError, match="KV pages cover"):
            _serve_native({"a": [5] * 5}, max_new=12 * BLOCK, forwards=2, max_scheduled_tokens=4096)
    finally:
        _Runner._plan_reserve = original


def test_plans_run_in_the_shared_loop_with_the_hook_and_without_per_row_steps(monkeypatch):
    """Nemotron's plans are the loop every family shares: the overlap hook after each launch,
    and the step batched over the rows (no per-row ``decoder.step``, whose masked assignment waited on the host), with
    each request's output its own."""
    from fluxserve.backend.execution.decoders.nemotron import NemotronThresholdDecoder
    from fluxserve.backend.execution.runners.nemotron import plan as nemo_plan

    prompts = {"r0": [5] * 34, "r1": [5] * 34}
    _, loop_states, _ = _serve(_two_speeds, prompts, plans=3)
    calls = {"hook": 0, "forward": 0, "has_masks": 0}
    forward, has_masks = nemo_plan.NemotronPlanModel.forward, NemotronThresholdDecoder.has_masks

    def counted_forward(self, live, i):
        calls["forward"] += 1
        self.runner.plan_wait_hook = lambda: calls.__setitem__("hook", calls["hook"] + 1)
        return forward(self, live, i)

    def counted_has_masks(self, block):
        calls["has_masks"] += 1
        return has_masks(self, block)

    def no_row_step(*args, **kwargs):
        raise AssertionError("a plan steps its rows together")

    monkeypatch.setattr(nemo_plan.NemotronPlanModel, "forward", counted_forward)
    monkeypatch.setattr(NemotronThresholdDecoder, "has_masks", counted_has_masks)
    monkeypatch.setattr(NemotronThresholdDecoder, "step", no_row_step)
    _, plan_states, _ = _serve(_two_speeds, prompts, plans=6, forwards=4)
    assert calls["forward"] > 0 and calls["hook"] == calls["forward"]
    assert calls["has_masks"] <= calls["forward"]               # one batched test a forward, not one per row
    for rid in prompts:
        n = min(len(loop_states[rid].output_ids), len(plan_states[rid].output_ids))
        assert n >= 2 * BLOCK - 2 and plan_states[rid].output_ids[:n] == loop_states[rid].output_ids[:n]
