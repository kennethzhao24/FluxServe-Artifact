"""FA4 SplitKV in the LLaDA decode graphs (--fa4-split-kv-min-len).

Buckets of up to 32 rows get a second decode graph whose attention splits each row's KV (split_kv_splits: the best
fixed counts measured on the GPU); a plan whose longest KV cover reaches the threshold replays it. Below the threshold, and with the flag
off, every call is the call it was: no num_splits reaches FA4."""
from types import SimpleNamespace

import pytest
import torch

from fluxserve.backend.execution.decoders.llada.threshold import ThresholdParallelDecoder
from fluxserve.backend.execution.runners.llada.fa4 import FA4DiffusionRunner      # first: the runners import the graph runner
from fluxserve.backend.execution.fa4_cuda_graph_runner import FA4CudaGraphRunner, split_kv_splits
from fluxserve.backend.layers.attention.fa4 import _split_kwargs
from fluxserve.backend.managers.kvcache.dense import TokenArray


@pytest.mark.parametrize("rows,splits", [(1, 16), (2, 16), (4, 16), (6, 8), (8, 8), (10, 4), (16, 4), (18, 2),
                                         (32, 2), (34, 1), (64, 1), (128, 1)])
def test_split_counts_follow_kt4(rows, splits):
    assert split_kv_splits(rows) == splits


def test_only_an_explicit_count_above_one_reaches_fa4():
    assert _split_kwargs(SimpleNamespace(num_splits=1)) == {}
    assert _split_kwargs(SimpleNamespace()) == {}
    assert _split_kwargs(SimpleNamespace(num_splits=8)) == {"num_splits": 8}


def test_the_metadata_defaults_to_one_split():
    from fluxserve.backend.layers.attention.metadata import PagedAttentionMetadata

    assert PagedAttentionMetadata.__dataclass_fields__["num_splits"].default == 1


def _entry(size, runs, name):
    def replay():
        runs.append(name)
    return SimpleNamespace(
        input_ids=torch.zeros(size, 2, dtype=torch.long), position_ids=torch.zeros(size, 2, dtype=torch.long),
        prompt_positions=torch.zeros(size, 2, dtype=torch.bool), allow_edit=torch.zeros(size, dtype=torch.bool),
        dummy_pages=torch.arange(10, 10 + size), extra_inputs={}, logits=torch.zeros(size, 2, 12), step=None,
        metadata=SimpleNamespace(page_table=torch.zeros(size, 2, dtype=torch.long),
                                 kv_lens=torch.zeros(size, dtype=torch.long),
                                 slot_mapping=torch.zeros(size * 2, dtype=torch.long)),
        graph=SimpleNamespace(replay=replay))


def test_replay_takes_the_split_graph_only_for_long_kv():
    cache = SimpleNamespace(device="cpu", page_table=torch.zeros(4, 2, dtype=torch.long))
    runner = SimpleNamespace(block_length=2, decoder=SimpleNamespace(mask_id=9), past_key_values=cache)
    graph = object.__new__(FA4CudaGraphRunner)
    graph.cache, graph.batch_sizes = cache, (2,)
    graph.replay_count = graph.padded_rows = graph.split_replay_count = 0
    runs = []
    graph.entries = {2: _entry(2, runs, "plain")}
    graph.split_entries = {2: _entry(2, runs, "split")}
    ids, pos, seq = torch.full((2, 2), 9), torch.arange(2).repeat(2, 1), torch.arange(2)
    graph.replay(runner, ids, pos, seq)
    graph.replay(runner, ids, pos, seq, long_kv=True)
    graph.replay(runner, ids, pos, seq, long_kv=False)
    assert runs == ["plain", "split", "plain"]
    assert graph.split_replay_count == 1 and graph.replay_count == 3
    graph.split_entries = {}                         # a bucket above 32 rows has no split graph: the plain one
    graph.replay(runner, ids, pos, seq, long_kv=True)
    assert runs[-1] == "plain" and graph.split_replay_count == 1


@pytest.mark.parametrize("total_length,long_kv", [(4095, False), (4096, True), (9000, True)])
def test_the_runner_asks_for_the_split_graph_at_the_threshold(total_length, long_kv, monkeypatch):
    monkeypatch.setattr("fluxserve.backend.execution.decoders.llada.threshold.broadcast_if_needed", lambda _: None)
    runner = object.__new__(FA4DiffusionRunner)
    runner.device, runner.block_length = "cpu", 2
    runner.early_stop, runner.num_forwards = False, 0
    runner.decoder = ThresholdParallelDecoder(temperature=0, threshold=.9, mask_id=9, eos_id=8)
    seen = []

    def replay(_runner, block, positions, seq_ids, prompt_positions, allow_edit, **kwargs):
        seen.append(kwargs.get("long_kv", False))
        logits = torch.zeros(block.shape[0], block.shape[1], 10)
        logits[..., 3] = 20
        return SimpleNamespace(logits=logits, step=None, hidden=None, mask_vector=None)

    runner.fa4_graph_runner = SimpleNamespace(split_kv_min_len=4096, replay=replay)
    x = TokenArray(torch.tensor([[1, 9], [2, 9]]), 0, 9, 8, "cpu")
    runner._decode_selected_batch(x, torch.arange(2), torch.zeros(2, dtype=torch.long), total_length, None, 1)
    assert seen == [long_kv]


def test_with_the_flag_off_no_replay_asks_for_splits(monkeypatch):
    monkeypatch.setattr("fluxserve.backend.execution.decoders.llada.threshold.broadcast_if_needed", lambda _: None)
    runner = object.__new__(FA4DiffusionRunner)
    runner.device, runner.block_length = "cpu", 2
    runner.early_stop, runner.num_forwards = False, 0
    runner.decoder = ThresholdParallelDecoder(temperature=0, threshold=.9, mask_id=9, eos_id=8)
    seen = []

    def replay(_runner, block, *args, **kwargs):
        seen.append(dict(kwargs))
        logits = torch.zeros(block.shape[0], block.shape[1], 10)
        logits[..., 3] = 20
        return SimpleNamespace(logits=logits, step=None, hidden=None, mask_vector=None)

    runner.fa4_graph_runner = SimpleNamespace(split_kv_min_len=0, replay=replay)
    x = TokenArray(torch.tensor([[1, 9], [2, 9]]), 0, 9, 8, "cpu")
    runner._decode_selected_batch(x, torch.arange(2), torch.zeros(2, dtype=torch.long), 32768, None, 1)
    assert seen == [{}]


def test_the_launcher_takes_the_threshold():
    from fluxserve.cli import launch

    args = launch.build_parser().parse_args(["launch", "--model", "m", "--fa4-split-kv-min-len", "4096"])
    assert args.fa4_split_kv_min_len == 4096
    assert launch.build_parser().parse_args(["launch", "--model", "m"]).fa4_split_kv_min_len == 0
