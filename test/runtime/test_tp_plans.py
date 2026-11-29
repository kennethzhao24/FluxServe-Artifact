"""Plans of T forwards, the KV host tier and the admission vectors under tensor parallelism:
the other ranks keep one RequestState per request across plans, so that a block paused on rank 0
is continued and not restarted on them; the payload carries the forwards a paused block has had; the host tier's
copies are broadcast to every rank; the admission vectors read the whole embedding table, gathered from the
vocabulary shards. torch.distributed is replaced by in-memory channels, as in test_distributed_executor.py."""

import asyncio
from types import SimpleNamespace

import pytest
import torch

from fluxserve.backend.distributed.launch import DistributedContext
from fluxserve.backend.engine import distributed_executor as module
from fluxserve.backend.engine.distributed_executor import (DistributedGenerationExecutor, _state_from_payload,
                                                           _state_to_payload, _WorkerStates)
from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.engine.scheduler_adapter import full_input_embedding_table


class _Recorder:
    supports_kv_host_tier = True

    def __init__(self):
        self.calls = []
        self.seen = []

    async def execute_forward_plan(self, op, states_by_id):
        self.seen.append(dict(states_by_id))
        self.calls.append(("plan", sorted(states_by_id),
                           {rid: st.partial_block_forwards for rid, st in states_by_id.items()}))
        return []

    async def release_requests(self, request_ids):
        self.calls.append(("release", list(request_ids)))

    async def copy_kv_pages(self, src_pages, dst_pages, to_host):
        self.calls.append(("copy", list(src_pages), list(dst_pages), bool(to_host)))

    async def shutdown(self):
        self.calls.append(("shutdown",))


def _state(rid="a", **overrides):
    state = RequestState(rid=rid, input_ids=[11, 12, 13], max_new_tokens=128, ignore_eos=False, prompt_text="p",
                         sampling_params={})
    for key, value in overrides.items():
        setattr(state, key, value)
    return state


def _op(rids=("a",)):
    return SimpleNamespace(request_ids=list(rids), input_ids=[], input_lengths=[0] * len(rids),
                           extend_prefix_lens=[0] * len(rids), occupied_pages=[[0, 1]] * len(rids),
                           num_extends=lambda: 0)


@pytest.fixture
def channel(monkeypatch):
    sent = []

    def broadcast_object_list(payload, src):
        assert src == 0
        if payload[0] is None:
            payload[0] = sent.pop(0)
        else:
            sent.append(payload[0])

    monkeypatch.setattr(module.dist, "broadcast_object_list", broadcast_object_list)
    monkeypatch.setattr(module.dist, "is_initialized", lambda: True)
    return sent


def _pair():
    leader_base, worker_base = _Recorder(), _Recorder()
    leader = DistributedGenerationExecutor(leader_base, DistributedContext(rank=0, world_size=2))
    worker = DistributedGenerationExecutor(worker_base, DistributedContext(rank=1, local_rank=1, world_size=2))
    return leader, leader_base, worker, worker_base


def test_the_payload_carries_the_forwards_of_a_paused_block():
    state = _state(partial_block_forwards=5, current_decode_block=2, output_ids=[7] * 64)
    copy = _state_from_payload(_state_to_payload(state))
    assert copy.partial_block_forwards == 5 and copy.current_decode_block == 2 and copy.output_ids == [7] * 64
    assert _state_from_payload({k: v for k, v in _state_to_payload(state).items()
                                if k != "partial_block_forwards"}).partial_block_forwards == 0   # old payloads


def test_worker_states_keep_one_object_per_request():
    states = _WorkerStates()
    first = states.update(_state_to_payload(_state()))
    second = states.update(_state_to_payload(_state(output_ids=[5] * 64, current_decode_block=1,
                                                    partial_block_forwards=2, plan_prefill_done=True)))
    assert second is first
    assert first.output_ids == [5] * 64 and first.current_decode_block == 1 and first.partial_block_forwards == 2
    assert first.plan_prefill_done
    other = states.update(_state_to_payload(_state(input_ids=[1, 2])))   # not the same request: a new object
    assert other is not first
    states.drop(["a"])
    assert states.update(_state_to_payload(_state())) is not other


def test_the_worker_continues_a_paused_block(channel):
    leader, leader_base, worker, worker_base = _pair()
    a = _state()

    async def scenario():
        await leader.execute_forward_plan(_op(), {"a": a})
        a.partial_block_forwards = 3                  # rank 0's plan left the block paused after 3 forwards
        await leader.execute_forward_plan(_op(), {"a": a})
        await leader.release_requests(["a"])
        await leader.execute_forward_plan(_op(), {"a": _state()})   # the id again, after its release
        await leader.shutdown_workers()
        await worker.run_worker_loop()

    asyncio.run(scenario())
    assert channel == []
    first, second, third = worker_base.seen
    assert second["a"] is first["a"], "the paused block's owner is the same object on the worker"
    assert third["a"] is not first["a"], "a released request is forgotten"
    assert [c[2]["a"] for c in worker_base.calls if c[0] == "plan"] == [0, 3, 0]
    assert [c[0] for c in worker_base.calls] == ["plan", "plan", "release", "plan", "shutdown"]


def test_host_tier_copies_reach_every_rank(channel):
    leader, leader_base, worker, worker_base = _pair()
    assert leader.supports_kv_host_tier and worker.supports_kv_host_tier

    async def scenario():
        await leader.copy_kv_pages([3, 4], [10, 11], True)
        await leader.copy_kv_pages([10], [5], False)
        await leader.shutdown_workers()
        await worker.run_worker_loop()

    asyncio.run(scenario())
    expected = [("copy", [3, 4], [10, 11], True), ("copy", [10], [5], False)]
    assert leader_base.calls[:2] == expected and worker_base.calls[:2] == expected
    with pytest.raises(RuntimeError, match="only be called on rank 0"):
        asyncio.run(worker.copy_kv_pages([1], [2], True))


def test_one_rank_copies_without_broadcasting(channel):
    base = _Recorder()
    single = DistributedGenerationExecutor(base, DistributedContext())
    asyncio.run(single.copy_kv_pages([1], [2], True))
    assert channel == [] and base.calls == [("copy", [1], [2], True)]


def _model(weight, tp, vocab, org=None):
    layer = SimpleNamespace(weight=weight, tp_size=tp, num_embeddings=vocab, org_vocab_size=org or vocab)
    return SimpleNamespace(model=SimpleNamespace(word_embeddings=layer))


@pytest.mark.parametrize("chunk_rows", [1, 3, 4, 8])
def test_the_embedding_table_is_gathered_from_the_vocabulary_shards(chunk_rows):
    hidden, per_rank, vocab = 3, 4, 7                 # padded table of 8 rows over 2 ranks; row 7 is padding
    padded = torch.arange(8 * hidden, dtype=torch.float32).reshape(8, hidden)
    shards = [padded[:per_rank].clone(), padded[per_rank:].clone()]
    at = {"row": 0}

    def all_gather(t):                                # rank 0's view: its chunk, and rank 1's rows at the same offset
        i = at["row"]
        at["row"] += t.shape[0]
        return [t.clone(), shards[1][i : i + t.shape[0]].clone()]

    table = full_input_embedding_table(_model(shards[0], 2, vocab), all_gather=all_gather, chunk_rows=chunk_rows)
    assert table.device.type == "cpu" and table.dtype == torch.float16
    assert torch.equal(table, padded[:vocab].to(torch.float16))


def test_one_rank_returns_its_table():
    weight = torch.randn(6, 4)
    table = full_input_embedding_table(_model(weight, 1, 6))
    assert table.dtype == torch.float16 and torch.equal(table, weight.to(torch.float16))


def test_added_vocabulary_is_refused_under_tp():
    with pytest.raises(RuntimeError, match="added vocabulary"):
        full_input_embedding_table(_model(torch.zeros(4, 2), 2, 9, org=8), all_gather=lambda t: [t, t])
