"""Nemotron's FA4 SplitKV (--fa4-split-kv-min-len).

Before this change the flag reached Nemotron's runner and changed nothing: its graph runner captured no split graphs and its
mixed-causality path passed no split count. Now buckets of up to 32 rows get a split graph per variant (denoise, commit,
mixed), replayed when the rows' longest KV reaches the threshold; an eager launch passes split_kv_splits(rows); the
mixed path passes the count to both of its calls. The kernels themselves are checked on the GPU (survey Section 7, V4)."""
from types import SimpleNamespace

import pytest
import torch

import test_nemotron_fa4 as tn
from fluxserve.backend.execution.fa4_cuda_graph_runner import (
    NEMOTRON_COMMIT,
    NEMOTRON_DENOISE,
    NEMOTRON_MIXED,
    NemotronCudaGraphRunner,
    split_kv_splits,
)
from fluxserve.backend.execution.runners.nemotron.utils import COMMIT, DENOISE, RowState, build_nemotron_paged_metadata
from fluxserve.backend.layers.attention.fa4 import FA4PagedAttention

BLOCK = tn.BLOCK


def test_the_metadata_carries_the_split_count():
    args = dict(phase="decode", q_offsets=torch.tensor([34]), q_lens=torch.tensor([BLOCK]),
                page_table=torch.tensor([[0, 1, 2, 3]]), max_input_len=BLOCK, block_length=BLOCK, page_size=16,
                causal=False)
    assert build_nemotron_paged_metadata(**args).num_splits == 1
    assert build_nemotron_paged_metadata(**args, num_splits=8).num_splits == 8


def test_split_graphs_need_fa4():
    graphs = NemotronCudaGraphRunner((1, 2, 64), backend="fa4", split_kv_min_len=4096)
    assert graphs.split_kv_min_len == 4096 and graphs.split_entries == {}
    with pytest.raises(ValueError, match="FA4"):
        NemotronCudaGraphRunner((1, 2), backend="flashinfer", split_kv_min_len=4096)
    assert NemotronCudaGraphRunner((1, 2), backend="flashinfer").split_kv_min_len == 0


def _graphs_with_fake_entries():
    """A graph runner whose entries are stand-ins that record which graph replays (no GPU)."""
    graphs = NemotronCudaGraphRunner((1, 2), backend="fa4", split_kv_min_len=4096)
    graphs.cache = SimpleNamespace(page_size=16, page_table=torch.zeros(4, 8, dtype=torch.int32), device="cpu")
    runs = []

    def entry(name, size):
        meta = SimpleNamespace(row_causal=None, page_table=torch.zeros(size, 8, dtype=torch.int32),
                               kv_lens=torch.zeros(size, dtype=torch.int32),
                               slot_mapping=torch.zeros(size * BLOCK, dtype=torch.long))
        return SimpleNamespace(graph=SimpleNamespace(replay=lambda: runs.append(name)),
                               input_ids=torch.zeros(size, BLOCK, dtype=torch.long),
                               position_ids=torch.zeros(size, BLOCK, dtype=torch.long), metadata=meta,
                               dummy_pages=torch.arange(size), logits=torch.zeros(size, BLOCK, 3), seed=None,
                               state=None, mask_vector=None)

    for size in (1, 2):
        graphs.entries[(size, NEMOTRON_DENOISE)] = entry(f"plain{size}", size)
    graphs.split_entries[(1, NEMOTRON_DENOISE)] = entry("split1", 1)
    runner = SimpleNamespace(past_key_values=graphs.cache, block_length=BLOCK,
                             decoder=SimpleNamespace(mask_id=tn.MASK_ID))
    return graphs, runner, runs


def test_replay_takes_the_split_graph_only_for_long_kv_and_where_one_was_captured():
    graphs, runner, runs = _graphs_with_fake_entries()
    ids = torch.zeros(1, BLOCK, dtype=torch.long)
    pos = torch.arange(BLOCK).unsqueeze(0) + 40
    seq = torch.tensor([0])
    graphs.replay(runner, input_ids=ids, position_ids=pos, seq_ids=seq, causal=NEMOTRON_DENOISE, long_kv=False)
    graphs.replay(runner, input_ids=ids, position_ids=pos, seq_ids=seq, causal=NEMOTRON_DENOISE, long_kv=True)
    two = torch.zeros(2, BLOCK, dtype=torch.long)       # the bucket of 2 has no split graph here: the plain one
    graphs.replay(runner, input_ids=two, position_ids=pos.repeat(2, 1), seq_ids=torch.tensor([0, 1]),
                  causal=NEMOTRON_DENOISE, long_kv=True)
    assert runs == ["plain1", "split1", "plain2"]
    assert graphs.split_replay_count == 1 and graphs.replay_count == 3
    assert graphs.stats()["decode_split_replay_count"] == 1


def _rows(prefixes):
    rows = []
    for i, prefix in enumerate(prefixes):
        rows.append(RowState(index=i, seq_id=i, prompt_length=prefix, generation_length=4 * BLOCK,
                             padded_generation=BLOCK, prefix_length=prefix, block_budget=1,
                             block=torch.full((BLOCK,), tn.MASK_ID, dtype=torch.long), seed=1, sampling=None,
                             stop_on_eos=False, records=None, first_block=False))
        rows[-1].state = DENOISE
    return rows


@pytest.mark.parametrize("prefixes,long_kv", [([10, 59], False), ([10, 60], True), ([100], True)])
def test_the_launch_asks_for_the_split_graph_at_the_threshold(prefixes, long_kv):
    runner = tn.make_plan_runner(tn._all_fast)
    runner.paged_attention_backend = "fa4"
    runner.server_args.fa4_split_kv_min_len = 64        # a block ends at prefix + 4
    seen = []
    runner.nemotron_graph_runner = SimpleNamespace(
        miss=lambda *a, **k: None, fallback_count=0,
        replay=lambda _r, **kw: (seen.append(kw["long_kv"]),
                                 SimpleNamespace(logits=torch.zeros(len(prefixes), BLOCK, 3), seed=None))[1])
    runner._launch(_rows(prefixes), causal=False)
    assert seen == [long_kv]


@pytest.mark.parametrize("backend,minimum,expected", [("fa4", 64, split_kv_splits(2)), ("fa4", 0, None),
                                                      ("flashinfer", 64, None)])
def test_an_eager_launch_passes_the_rows_split_count(backend, minimum, expected):
    runner = tn.make_plan_runner(tn._all_fast)
    runner.paged_attention_backend = backend
    runner.server_args.fa4_split_kv_min_len = minimum
    runner.nemotron_graph_runner = None
    seen = []

    def paged_forward(**kwargs):
        seen.append(kwargs.get("num_splits"))
        return torch.zeros(len(kwargs["seq_ids"]), BLOCK, 3)

    runner._paged_forward = paged_forward
    runner._launch(_rows([100, 200]), causal=False)
    assert seen == [expected]


def test_the_mixed_path_passes_the_split_count_to_both_calls():
    calls = []

    def kernel(q, k, v, **kwargs):
        calls.append(kwargs.get("num_splits"))
        return torch.zeros_like(q)

    me = SimpleNamespace(config=SimpleNamespace(scale=1.0))
    q = torch.zeros(8, 2, 8)
    for splits, expected in ((4, [4, 4]), (1, [None, None])):
        calls.clear()
        meta = SimpleNamespace(row_causal=torch.tensor([False, True]), qo_indptr=torch.tensor([0, 4, 8], dtype=torch.int32),
                               kv_lens=torch.tensor([10, 20], dtype=torch.int32), max_q_len=4, max_kv_len=20,
                               num_splits=splits)
        FA4PagedAttention._mixed_causal(me, kernel, q, None, None, meta, None)
        assert calls == expected


def test_commit_and_mixed_variants_get_split_graphs_too():
    graphs = NemotronCudaGraphRunner((1, 64), backend="fa4", split_kv_min_len=4096,
                                     variants=(NEMOTRON_DENOISE, NEMOTRON_COMMIT, NEMOTRON_MIXED))
    assert graphs.variants == (False, True, "mixed")
    assert split_kv_splits(1) > 1 and split_kv_splits(64) == 1      # the capture's choice per bucket
    assert COMMIT != DENOISE
