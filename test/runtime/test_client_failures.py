"""online_client.py never drops the requests that did not complete.

A request that fails keeps its line (``ok`` false, its error, its time until it failed), an HTTP error status is an
error rather than an empty stream, the report counts such requests and ranks them after every completed one in the
``*_all`` percentiles, a report without a completed request does not crash, ties of arrival (``--rate inf``) keep the
order the requests were sent, and a client stopped by SIGTERM writes a censored line for every request it had sent
and not finished before its report."""

import asyncio
import importlib.util
import json
import os
import pathlib
import signal
import socket
from types import SimpleNamespace

import pytest

TOOLS = pathlib.Path(__file__).resolve().parents[2] / "tools" / "sched"


def _client():
    spec = importlib.util.spec_from_file_location("online_client", TOOLS / "online_client.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _line(i, latency, ok=True, arrival=None, **extra):
    return {"task_id": f"t{i}", "dataset": "gsm8k", "arrival_s": float(i if arrival is None else arrival),
            "send_s": float(i if arrival is None else arrival), "latency_s": float(latency), "ttfb_s": None,
            "out_tokens": 64, "ok": ok, "seq": i, **extra}


def test_failed_requests_are_counted_and_ranked_last():
    client = _client()
    rows = [_line(i, 1.0 + i) for i in range(8)] + [_line(8, 99.0, ok=False), _line(9, 99.0, ok=False, censored=True)]
    s = client.summarize(rows, warmup=0.0)
    assert (s["n"], s["ok"], s["measured"], s["failed"], s["censored"]) == (10, 8, 8, 2, 1)
    assert s["e2e_p90"] == pytest.approx(7.3)             # the completed requests alone, as before
    assert s["e2e_p50_all"] == pytest.approx(5.5)          # ten requests, two of them ranked last
    assert s["e2e_p90_all"] is None and s["e2e_p99_all"] is None   # these fall among the failed ones


def test_a_report_without_a_completed_request_does_not_crash():
    client = _client()
    s = client.summarize([_line(0, 3.0, ok=False), _line(1, 4.0, ok=False)], warmup=0.0)
    assert s["ok"] == 0 and s["failed"] == 2 and s["e2e_p90"] is None and s["e2e_mean"] is None


def test_ties_of_arrival_keep_the_order_the_requests_were_sent():
    client = _client()
    # every arrival at 0, finished in the reverse order: the warm-up must drop the first ones sent
    rows = [_line(i, 10.0 - i, arrival=0.0) for i in range(10)][::-1]
    s = client.summarize(rows, warmup=0.1)
    assert s["measured"] == 9
    assert s["e2e_mean"] == pytest.approx(5.0)              # latencies 1..9: the one sent first (10) is the warm-up


def _serve(handler, port):
    from aiohttp import web

    async def start():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        return runner

    return start


def test_an_http_error_status_is_an_error():
    pytest.importorskip("aiohttp")
    import aiohttp
    from aiohttp import web

    client = _client()
    port = _free_port()

    async def handler(request):
        return web.json_response({"error": "request id 't1' is already in flight"}, status=409)

    async def main():
        runner = await _serve(handler, port)()
        try:
            async with aiohttp.ClientSession() as session:
                row = {"messages": [{"role": "user", "content": "hi"}], "metadata": {"task_id": "t1", "dataset": "x"}}
                return await client.send(session, port, row, 0.0, __import__("time").perf_counter())
        finally:
            await runner.cleanup()

    out = asyncio.run(main())
    assert not out["ok"] and out["error"].startswith("RuntimeError: HTTP 409") and "in flight" in out["error"]


def test_a_stopped_client_writes_its_open_requests_as_censored(tmp_path, capsys):
    pytest.importorskip("aiohttp")
    from aiohttp import web

    client = _client()
    port = _free_port()
    data = tmp_path / "data.jsonl"
    with open(data, "w") as f:
        for i in range(3):
            f.write(json.dumps({"messages": [{"role": "user", "content": f"q{i}"}],
                                "metadata": {"task_id": f"t{i}", "dataset": "x"}}) + "\n")

    async def handler(request):
        body = await request.json()
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        if body["messages"][0]["content"] == "q0":       # one request completes, the others never do
            ev = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
            return resp
        await release.wait()                              # until the client has stopped
        return resp

    out = tmp_path / "run.jsonl"
    args = SimpleNamespace(data=str(data), port=port, rate=float("inf"), limit=0, arrivals=None, seed=0, in_order=True,
                           warmup=0.0, out=str(out))

    release = None

    async def main():
        nonlocal release
        release = asyncio.Event()
        runner = await _serve(handler, port)()
        try:
            loop = asyncio.get_running_loop()
            loop.call_later(1.0, os.kill, os.getpid(), signal.SIGTERM)
            await client.run(args)
        finally:
            release.set()
            await runner.cleanup()

    asyncio.run(asyncio.wait_for(main(), timeout=30))
    lines = [json.loads(x) for x in open(out)]
    by_id = {r["task_id"]: r for r in lines}
    assert sorted(by_id) == ["t0", "t1", "t2"]
    assert by_id["t0"]["ok"] and not by_id["t0"].get("censored")
    assert all(by_id[t]["censored"] and not by_id[t]["ok"] and by_id[t]["latency_s"] >= 0.5 for t in ("t1", "t2"))
    summary = json.loads(capsys.readouterr().out.split("ONLINE SUMMARY ", 1)[1])
    assert summary["stopped"] and summary["censored"] == 2 and summary["ok"] == 1


def test_both_clients_build_their_requests_through_one_module():
    client, calib = _client(), _load("calib_client")
    row = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 9, "session": {"job_id": "s"},
           "metadata": {"task_id": "t", "dataset": "d"}}
    assert client.request_payload(row, 1)[1] == calib.request_payload(row, 1)[1]
    assert client.request_seed("t") == calib.request_seed("t")
    assert client.stream_event(b"data: [DONE]") is None and client.stream_event(b'data: {"a": 1}') == {"a": 1}
    assert client.choice_text({"delta": {"content": "z"}}) == "z"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
