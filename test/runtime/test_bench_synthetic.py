"""The synthetic benchmark's pieces on the CPU: a request's block plan through the input processor, random weights in a
checkpoint's shapes, the per-request statistics file, and the client's trace and merge (fluxserve bench_synthetic)."""

import json
from types import SimpleNamespace

import pytest
import torch

from fluxserve.backend.engine.io_struct import GenerateReqInput
from fluxserve.backend.engine.processor import InputProcessor
from fluxserve.backend.engine.request import RequestState
from fluxserve.backend.execution.runners.llada.forced_plan import planned_new_tokens
from fluxserve.backend.metrics.request_stats import RequestStatsRecorder
from fluxserve.backend.model_loader import random_weights as rw
from fluxserve.cli import bench_synthetic as bs


def _processor(block_plans=True, max_model_len=4096):
    args = SimpleNamespace(max_model_len=max_model_len, generation_block_size=64, block_plans=block_plans)
    return InputProcessor(args, tokenizer=None)


def _state(processor, prompt, steps, **params):
    obj = GenerateReqInput(input_ids=[5] * prompt, sampling_params={"max_tokens": 7, "block_steps": steps, **params}, rid="r")
    return processor.make_states(obj)[0]


def test_a_block_plan_sets_the_completion_and_ignores_eos():
    state = _state(_processor(), 100, [3, 65, 2])
    assert state.block_steps == [3, 65, 2]
    assert state.max_new_tokens == planned_new_tokens(100, 3, 64) == 28 + 128
    assert state.ignore_eos is True
    plain = _processor().make_states(GenerateReqInput(input_ids=[5] * 10, sampling_params={"max_tokens": 7}, rid="p"))[0]
    assert plain.block_steps is None and plain.max_new_tokens == 7 and plain.ignore_eos is False


@pytest.mark.parametrize("steps", [[1], [66], [], "3"])
def test_bad_block_plans_are_refused(steps):
    with pytest.raises(ValueError):
        _state(_processor(), 100, steps)


def test_block_plans_need_a_server_that_runs_them_and_room_for_their_blocks():
    with pytest.raises(ValueError, match="decode-plan-forwards"):
        _state(_processor(block_plans=False), 100, [3])
    with pytest.raises(ValueError, match="max_model_len"):
        _state(_processor(max_model_len=512), 100, [3] * 10)


def _checkpoint(tmp_path):
    from safetensors.torch import save_file

    tensors = {
        "model.word_embeddings.weight": torch.zeros(32, 8, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.zeros(8, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate.expert_bias": torch.zeros(4, dtype=torch.float32),
        "model.layers.0.mlp.experts.0.up_proj.weight": torch.zeros(6, 8, dtype=torch.bfloat16),
        "model.layers.0.mlp.experts.1.up_proj.weight": torch.zeros(6, 8, dtype=torch.bfloat16),
    }
    save_file(tensors, str(tmp_path / "model-00001-of-00001.safetensors"))
    json.dump({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}},
              open(tmp_path / "model.safetensors.index.json", "w"))
    return tensors


def test_random_weights_take_the_checkpoints_shapes_and_are_the_same_on_every_draw(tmp_path):
    tensors = _checkpoint(tmp_path)
    manifest = rw.tensor_manifest(tmp_path)
    assert {k: (v[0], v[1]) for k, v in manifest.items()} == {
        k: ({torch.bfloat16: "BF16", torch.float32: "F32"}[t.dtype], list(t.shape)) for k, t in tensors.items()}
    first = dict(next(iter(rw.iter_random_shards(tmp_path)))[1])
    again = dict(next(iter(rw.iter_random_shards(tmp_path)))[1])
    for name, t in tensors.items():
        assert first[name].shape == t.shape and first[name].dtype == t.dtype
        assert torch.equal(first[name], again[name])
    assert torch.all(first["model.layers.0.input_layernorm.weight"] == 1)
    assert torch.all(first["model.layers.0.mlp.gate.expert_bias"] == 0)
    w = first["model.word_embeddings.weight"].float()
    assert 0 < w.abs().max() <= 1e-3
    assert not torch.equal(w[:6], first["model.layers.0.mlp.experts.0.up_proj.weight"].float())
    only = dict(next(iter(rw.iter_random_shards(tmp_path, keep=lambda n: "experts.1." not in n)))[1])
    assert "model.layers.0.mlp.experts.1.up_proj.weight" not in only and len(only) == len(tensors) - 1


def test_a_manifest_stands_in_for_the_weights(tmp_path):
    _checkpoint(tmp_path)
    manifest = {"tensors": {k: [v[0], v[1], v[2]] for k, v in rw.tensor_manifest(tmp_path).items()}}
    (tmp_path / "model-00001-of-00001.safetensors").unlink()
    path = tmp_path / "weights_manifest.json"
    json.dump(manifest, open(path, "w"))
    with pytest.raises(FileNotFoundError):
        rw.tensor_manifest(tmp_path)
    shards = list(rw.iter_random_shards(tmp_path, manifest=str(path)))
    assert sum(len(t) for _, t in shards) == 5


def test_the_statistics_file_has_a_line_per_finished_request(tmp_path):
    rec = RequestStatsRecorder(str(tmp_path / "stats.jsonl"))
    state = RequestState(rid="x", input_ids=[1] * 70, max_new_tokens=122, block_steps=[3, 4])
    state.created_time = 100.0
    state.execution_start_time = 100.5
    rec.on_blocks("x", [3], 101.0)
    rec.on_blocks("x", [4], 102.0)
    state.output_ids = [7] * 122
    state.finished_reason = "length"
    rec.on_finish(state, 102.0)
    rec.close()
    row = json.loads(open(tmp_path / "stats.jsonl").read())
    assert row == {"rid": "x", "prompt_tokens": 70, "completion_tokens": 122, "blocks": 2, "block_steps": [3, 4],
                   "planned_block_steps": [3, 4], "plan_followed": True, "block_end_s": [1.0, 2.0], "first_plan_s": 0.5,
                   "end_s": 2.0, "finish_reason": "length"}


def _args(**kw):
    base = dict(seed=0, source="mix", num_requests=20, arrival="poisson", rate=2.0, arrival_file=None, max_blocks=None,
                max_model_len=32768, block_length=64, rid_prefix="syn-")
    base.update(kw)
    return SimpleNamespace(**base)


def test_the_client_draws_whole_requests_and_merges_the_servers_statistics(tmp_path):
    source = {"a": {"prompt_tokens": 100, "block_steps": [3, 4, 5], "dataset": "x"},
              "b": {"prompt_tokens": 30000, "block_steps": [2] * 60},
              "c": {"prompt_tokens": 64, "block_steps": [65]}}
    path = tmp_path / "src.json"
    json.dump(source, open(path, "w"))
    trace = bs.make_trace(_args(source=str(path), num_requests=5, rate=1.0))
    assert len(trace) == 5 and all(r["source_id"] in ("a", "c") for r in trace)      # b does not fit 32768
    assert all(r["block_steps"] == source[r["source_id"]]["block_steps"] for r in trace)
    assert [r["arrival_s"] for r in trace] == sorted(r["arrival_s"] for r in trace)
    assert bs.make_trace(_args(source=str(path), num_requests=5, rate=1.0)) == trace
    burst = bs.make_trace(_args(source=str(path), num_requests=2, arrival="burst"))
    assert [r["arrival_s"] for r in burst] == [0.0, 0.0]
    assert bs.planned_new_tokens(100, 3, 64) == planned_new_tokens(100, 3, 64)
    rows = [dict(r, ok=True, latency_s=1.0 + i) for i, r in enumerate(trace[:2])]
    stats = tmp_path / "server.jsonl"
    with open(stats, "w") as f:
        for r in rows:
            f.write(json.dumps({"rid": r["rid"], "prompt_tokens": r["prompt_tokens"], "completion_tokens": 9, "blocks": 1,
                                "block_steps": r["block_steps"], "plan_followed": True, "block_end_s": [0.5],
                                "first_plan_s": 0.1, "end_s": 0.9, "finish_reason": "length"}) + "\n")
    assert bs.merge_server_stats(rows, str(stats), wait_s=0) == 2
    assert rows[0]["planned_block_steps"] == rows[0]["block_steps"] and rows[0]["plan_followed"] is True
    summary = bs.summarize(rows)
    assert summary["ok"] == 2 and summary["plan_followed"] == "2 / 2"


def test_a_trace_file_is_read_in_arrival_order(tmp_path):
    path = tmp_path / "t.jsonl"
    with open(path, "w") as f:
        f.write(json.dumps({"rid": "q", "arrival_s": 2.0, "prompt_tokens": 10, "block_steps": [3]}) + "\n")
        f.write(json.dumps({"arrival_s": 1.0, "prompt_tokens": 10, "block_steps": [3, 3]}) + "\n")
    rows = bs.read_trace(str(path))
    assert [r["rid"] for r in rows] == ["syn-000001", "q"]


def test_the_client_sends_each_request_with_its_plan_at_its_arrival():
    import asyncio

    from aiohttp import web

    seen = []

    async def health(_):
        return web.json_response({"ok": True})

    async def completions(request):
        body = await request.json()
        seen.append((request.headers.get("x-request-id"), body))
        if body["block_steps"] == [99]:
            return web.json_response({"error": "bad plan"}, status=400)
        return web.json_response({"choices": [{"text": "", "finish_reason": "length"}]})

    trace = [{"rid": "r0", "arrival_s": 0.0, "prompt_tokens": 70, "block_steps": [3, 4]},
             {"rid": "r1", "arrival_s": 0.3, "prompt_tokens": 5, "block_steps": [65]},
             {"rid": "r2", "arrival_s": 0.1, "prompt_tokens": 9, "block_steps": [99]}]

    async def main():
        app = web.Application()
        app.router.add_get("/health", health)
        app.router.add_post("/v1/completions", completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        args = SimpleNamespace(base_url=f"http://127.0.0.1:{port}", host=None, port=None, token_range="1000,1100",
                               timeout=30, max_concurrency=None, ready_timeout=10, seed=0, block_length=64)
        try:
            return await bs.run_trace(args, sorted(trace, key=lambda r: r["arrival_s"]))
        finally:
            await runner.cleanup()

    rows = asyncio.run(main())
    bodies = dict(seen)
    assert [r for r, _ in seen] == ["r0", "r2", "r1"]                         # in arrival order
    assert bodies["r0"]["block_steps"] == [3, 4] and bodies["r0"]["ignore_eos"] is True
    assert bodies["r0"]["max_tokens"] == planned_new_tokens(70, 2, 64) and len(bodies["r0"]["input_ids"]) == 70
    assert all(1000 <= t < 1100 for t in bodies["r0"]["input_ids"])
    assert bodies["r0"]["input_ids"] == bs.prompt_ids("r0", 70, 1000, 1100, 0)
    by_rid = {r["rid"]: r for r in rows}
    assert by_rid["r0"]["ok"] and by_rid["r1"]["ok"] and by_rid["r1"]["send_s"] >= 0.29
    assert by_rid["r2"]["ok"] is False and "bad plan" in by_rid["r2"]["error"]


def test_the_repository_sources_follow_the_block_length():
    """A plan counts forwards per block, so the traced plans are read at the server's block length: short at 32 (the
    default) and at 64, mix at 64 only."""
    import argparse

    parser = argparse.ArgumentParser()
    bs.add_bench_synthetic_subparser(parser.add_subparsers())
    defaults = parser.parse_args(["bench_synthetic"])
    assert (defaults.block_length, defaults.source) == (32, "short")
    short32 = bs.load_source("short", 32)
    assert len(short32) == 614 and all(v["block_steps"] and v["prompt_tokens"] > 0 for v in short32.values())
    assert bs.source_path("short", 64).name == "llada20_mini_short.json" and len(bs.load_source("short", 64)) == 5845
    assert bs.source_path("mix", 64).name == "llada20_mini_mix.json"
    with pytest.raises(SystemExit, match="no traced plans for --source mix at --block-length 32"):
        bs.load_source("mix", 32)
    trace = bs.make_trace(_args(source="short", block_length=32, num_requests=8))
    assert len(trace) == 8 and all(r["block_steps"] == short32[r["source_id"]]["block_steps"] for r in trace)
