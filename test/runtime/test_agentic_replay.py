"""The real agent workload: OpenHands sessions split into rounds in SGLang's
agentic-trace format (``tools/sched/swe_agentic_trace.py``) and their multi-turn replay by the online client
(``tools/sched/online_client.py --agentic``), against a stub server that streams like FluxServe's /v1/completions."""

import asyncio
import importlib.util
import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "sched"
GEN = "<role>assistant</role>"


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Tokenizer:
    """One token per character; a chat template that renders message by message, tools in the system turn."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=False):
        assert not tokenize
        head = f"<tools>{len(tools)}</tools>" if tools else ""
        text = head + "".join(f"<role>{m['role']}</role>{m.get('content') or ''}|" for m in messages)
        return text + (GEN if add_generation_prompt else "")

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def _session(n_rounds, tool_out="out"):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "issue"}]
    for k in range(n_rounds):
        msgs.append({"role": "assistant", "content": f"act{k}",
                     "tool_calls": [{"id": f"c{k}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "content": f"{tool_out}{k}", "name": "bash", "tool_call_id": f"c{k}"})
    return msgs


def test_a_session_splits_into_rounds_at_its_assistant_messages():
    swe = _tool("swe_agentic_trace")
    msgs = [swe.clean(m) for m in _session(3)]
    rounds = swe.split_rounds(msgs)
    assert len(rounds) == 3                                        # the tool message after the last reply has none
    assert [m["role"] for m in rounds[0]] == ["system", "user"]
    assert [m["role"] for m in rounds[1]] == ["tool"] and rounds[1][0]["content"] == "out0"
    assert "tool_calls" in msgs[2] and "tool_calls" not in msgs[0] and msgs[3]["tool_call_id"] == "c0"
    assert set(msgs[3]) == {"role", "content", "name", "tool_call_id"}
    sides = [swe.repo_side(f"org/repo{i}", 0.2) for i in range(2000)]
    assert sides == [swe.repo_side(f"org/repo{i}", 0.2) for i in range(2000)]
    assert 0.15 < sides.count("calib") / len(sides) < 0.25


def test_round_prompt_tokens_count_the_history_up_to_each_reply():
    swe = _tool("swe_agentic_trace")
    tok = _Tokenizer()
    msgs = [swe.clean(m) for m in _session(3)]
    tools = [{"type": "function", "function": {"name": "bash"}}]
    got = swe.round_prompt_tokens(tok, msgs, tools, 3)
    want = [len(tok.apply_chat_template(msgs[:i], tools=tools, add_generation_prompt=True))
            for i, m in enumerate(msgs) if m["role"] == "assistant"]
    assert got == want and got[0] < got[1] < got[2]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_replay_feeds_each_reply_into_the_next_round_and_stops_at_the_limit(tmp_path, monkeypatch, capsys):
    pytest.importorskip("aiohttp")
    from aiohttp import web

    client = _tool("online_client")
    tok = _Tokenizer()
    seen = []

    async def completions(request):
        body = await request.json()
        text = "".join(chr(t) for t in body["input_ids"])
        seen.append((request.headers["x-request-id"], text))
        reply = "FAIL" if "boom" in text else f"reply-{request.headers['x-request-id']}"
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        ev = {"choices": [{"text": reply, "finish_reason": None if "boom" in text else "stop"}]}
        await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
        await resp.write(f"data: {json.dumps({'object': 'fluxserve.metrics', 'completion_tokens': 3})}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp

    def conv(msgs):
        swe = _tool("swe_agentic_trace")
        rounds = swe.split_rounds([swe.clean(m) for m in msgs])
        return [{"messages": r, "prompt_tokens": 0} for r in rounds]

    long_tail = _session(3, tool_out="x" * 400)                      # its third round passes max_model_len
    failing = _session(3, tool_out="boom")                           # its second round's reply never finishes
    trace = {"metadata": {"max_model_len": 1000, "max_tokens": 50}, "tools": [{"type": "function"}],
             "conversations": [conv(_session(3)), conv(long_tail), conv(failing)],
             "sessions": [{"trajectory_id": "a"}, {"trajectory_id": "b"}, {"trajectory_id": "c"}]}
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(trace))
    out = tmp_path / "run.jsonl"
    monkeypatch.setitem(sys.modules, "transformers",
                        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tok)))
    port = _free_port()
    args = SimpleNamespace(agentic=str(path), port=port, rate=float("inf"), arrivals=None, limit=0, seed=0,
                           in_order=True, warmup=0.0, out=str(out), tokenizer="stub", max_model_len=0)

    async def main():
        app = web.Application()
        app.router.add_post("/v1/completions", completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", port)
        await site.start()
        try:
            await client.run_sessions(args)
        finally:
            await runner.cleanup()

    asyncio.run(main())
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    by = {}
    for r in rows:
        by.setdefault(r["session"], []).append(r)
    assert [r["round"] for r in by["a"]] == [0, 1, 2] and all(r["ok"] for r in by["a"])
    texts = {rid: t for rid, t in seen}
    assert "reply-a/r0" in texts["a/r1"] and "reply-a/r1" in texts["a/r2"]       # the served reply is the history
    assert "act0" not in texts["a/r1"]                                          # not the trace's own reply
    assert texts["a/r1"].startswith(texts["a/r0"]) and texts["a/r0"].endswith(GEN)
    assert texts["a/r0"].startswith("<tools>1</tools><role>system</role>sys|")
    assert [r["round"] for r in by["b"]] == [0, 1]                              # cut before its third round
    assert len(texts["b/r1"]) + 50 <= 1000 and "b/r2" not in texts
    assert [r["round"] for r in by["c"]] == [0, 1] and not by["c"][1]["ok"]      # a failed round ends the session
    assert all(r["prompt_tokens"] == len(texts[r["task_id"]]) for r in rows)
    assert all(np.isfinite(r["latency_s"]) for r in rows)
    summary = json.loads(capsys.readouterr().out.split("ONLINE SUMMARY ", 1)[1])
    assert summary["sessions"] == 3 and summary["sessions_cut"] == 1 and summary["sessions_failed"] == 1
    assert summary["n"] == 7 and summary["ok"] == 6


def test_a_schedule_can_name_its_sessions(tmp_path, monkeypatch, capsys):
    """Arrivals as rows (start, session index): the replay runs exactly those sessions at those times, so the loads
    of a sweep can use disjoint sets of sessions on one server."""
    pytest.importorskip("aiohttp")
    from aiohttp import web

    client = _tool("online_client")
    seen = []

    async def completions(request):
        seen.append(request.headers["x-request-id"])
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        ev = {"choices": [{"text": "ok", "finish_reason": "stop"}]}
        await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp

    swe = _tool("swe_agentic_trace")
    conv = [{"messages": r, "prompt_tokens": 0} for r in swe.split_rounds([swe.clean(m) for m in _session(2)])]
    trace = {"metadata": {"max_model_len": 1000, "max_tokens": 50}, "tools": [{"type": "function"}],
             "conversations": [conv] * 4, "sessions": [{"trajectory_id": k} for k in "abcd"]}
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(trace))
    arrivals = tmp_path / "arr.npy"
    np.save(arrivals, np.array([[0.0, 3], [0.05, 1]]))
    monkeypatch.setitem(sys.modules, "transformers",
                        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: _Tokenizer())))
    port = _free_port()
    args = SimpleNamespace(agentic=str(path), port=port, rate=None, arrivals=str(arrivals), limit=0, seed=0,
                           in_order=False, warmup=0.0, out=str(tmp_path / "run.jsonl"), tokenizer="stub",
                           max_model_len=0)

    async def main():
        app = web.Application()
        app.router.add_post("/v1/completions", completions)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        try:
            await client.run_sessions(args)
        finally:
            await runner.cleanup()

    asyncio.run(main())
    assert sorted(seen) == ["b/r0", "b/r1", "d/r0", "d/r1"]
    assert json.loads(capsys.readouterr().out.split("ONLINE SUMMARY ", 1)[1])["sessions"] == 2
    np.save(arrivals, np.array([[0.0, 3], [0.05, 3]]))
    with pytest.raises(SystemExit):
        asyncio.run(client.run_sessions(args))                     # a session named twice


def test_open_loop_rounds_take_the_traces_own_history():
    swe = _tool("swe_agentic_trace")
    openloop = _tool("agentic_openloop")
    tok = _Tokenizer()
    msgs = [swe.clean(m) for m in _session(5)]
    rounds = swe.split_rounds(msgs)
    replies = [m for m in msgs if m["role"] == "assistant"]
    trace = {"metadata": {"max_tokens": 64}, "tools": [{"type": "function"}],
             "conversations": [[{"messages": r, "prompt_tokens": 0, "trace_reply": replies[k]}
                                for k, r in enumerate(rounds)]],
             "sessions": [{"trajectory_id": "t", "repo": "o/r"}]}
    assert openloop.chosen_rounds(5, 3) == [0, 2, 4] and openloop.chosen_rounds(5, 0) == [0, 1, 2, 3, 4]
    rows = openloop.build_rows(trace, tok, 3)
    assert [r["metadata"]["task_id"] for r in rows] == ["t/r0", "t/r2", "t/r4"]
    text = "".join(chr(t) for t in rows[1]["input_ids"])
    assert text == tok.apply_chat_template(msgs[: msgs.index(replies[2])], tools=trace["tools"],
                                           add_generation_prompt=True)
    assert "act0" in text and "act1" in text and "act2" not in text                 # the trace's replies
    assert rows[1]["max_tokens"] == 64 and rows[2]["metadata"]["prompt_tokens"] == len(rows[2]["input_ids"])


def test_tool_schemas_lose_the_nulls_that_parquet_adds():
    swe = _tool("swe_agentic_trace")
    tools = [{"type": "function", "function": {"name": "think", "description": "d",
                                                "parameters": {"type": "object", "required": ["thought"],
                                                               "properties": {"thought": {"type": "string", "enum": None},
                                                                              "command": None}}}}]
    clean = swe.strip_none(tools)
    assert clean[0]["function"]["parameters"]["properties"] == {"thought": {"type": "string"}}
    assert clean[0]["function"]["parameters"]["required"] == ["thought"]


def test_tool_times_delay_the_next_round_and_the_session_fields_reach_the_server(tmp_path, monkeypatch, capsys):
    """--tool-times waits the trajectory's tool call after each round; --session-fields sends Continuum's job_id,
    is_last_step, this_func_call (the tool after the round: --tool-names, else the next round's tool message) and
    last_func_call with every round."""
    pytest.importorskip("aiohttp")
    from aiohttp import web

    client = _tool("online_client")
    bodies = {}

    async def completions(request):
        bodies[request.headers["x-request-id"]] = await request.json()
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(f"data: {json.dumps({'choices': [{'text': 'ok', 'finish_reason': 'stop'}]})}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp

    swe = _tool("swe_agentic_trace")
    conv = [{"messages": r, "prompt_tokens": 0} for r in swe.split_rounds([swe.clean(m) for m in _session(3)])]
    trace = {"metadata": {"max_model_len": 100000, "max_tokens": 50}, "tools": [{"type": "function"}],
             "conversations": [conv, conv], "sessions": [{"trajectory_id": "a"}, {"trajectory_id": "b"}]}
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(trace))
    times = tmp_path / "tooltime.json"
    times.write_text(json.dumps({"a": [0.3, 0.0, 0.0], "b": [0.0, 0.0, 0.0]}))
    names = tmp_path / "tooltime_tools.json"
    names.write_text(json.dumps({"a": ["view", "execute_bash", "none"]}))
    monkeypatch.setitem(sys.modules, "transformers",
                        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: _Tokenizer())))
    port = _free_port()
    out = tmp_path / "run.jsonl"
    args = SimpleNamespace(agentic=str(path), port=port, rate=float("inf"), arrivals=None, limit=0, seed=0,
                           in_order=True, warmup=0.0, out=str(out), tokenizer="stub", max_model_len=0,
                           tool_times=str(times), tool_names=str(names), session_fields=True)

    async def main():
        app = web.Application()
        app.router.add_post("/v1/completions", completions)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        try:
            await client.run_sessions(args)
        finally:
            await runner.cleanup()

    asyncio.run(main())
    rows = {r["task_id"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert rows["a/r0"]["tool_s"] == 0.3 and rows["a/r2"]["tool_s"] == 0.0           # the last round waits for nothing
    a_gap = rows["a/r1"]["arrival_s"] - (rows["a/r0"]["send_s"] + rows["a/r0"]["latency_s"])
    b_gap = rows["b/r1"]["arrival_s"] - (rows["b/r0"]["send_s"] + rows["b/r0"]["latency_s"])
    assert a_gap >= 0.29 and b_gap < 0.2                                              # the tool call's time
    fields = {k: {f: bodies[k][f] for f in ("job_id", "is_last_step", "this_func_call", "last_func_call")}
              for k in bodies}
    assert fields["a/r0"] == {"job_id": "a", "is_last_step": False, "this_func_call": "view", "last_func_call": None}
    assert fields["a/r1"]["this_func_call"] == "execute_bash" and fields["a/r1"]["last_func_call"] == "view"
    assert fields["a/r2"]["is_last_step"] is True and fields["a/r2"]["this_func_call"] is None
    # without --tool-names the tool after a round is the next round's tool message (the trace's "bash")
    assert fields["b/r0"]["this_func_call"] == "bash" and fields["b/r2"]["this_func_call"] is None


def test_without_the_new_options_a_round_sends_no_session_fields(tmp_path):
    client = _tool("online_client")
    url, payload = client.request_payload({"input_ids": [1, 2], "max_tokens": 5, "metadata": {"task_id": "x"}}, 1)
    assert url.endswith("/v1/completions") and set(payload) == {"model", "max_tokens", "temperature", "input_ids"}
