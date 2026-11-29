"""online_client.py --usage (for the SGLang comparison): a server without FluxServe's
metrics event gives the token counts in OpenAI's usage chunk, which the client asks for and reads; without the flag
the request and the parsing are as before. A server that streams OpenAI's format (the text only in ``delta``, as SGLang)
gives the text and the first-chunk time too (an earlier client recorded neither for SGLang)."""

import asyncio
import importlib.util
import json
import pathlib
import socket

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


def _run(client, metrics_event: bool, delta_only: bool = False):
    pytest.importorskip("aiohttp")
    import aiohttp
    from aiohttp import web

    bodies = []

    async def chat(request):
        bodies.append(await request.json())
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for piece, finish in (("Hello", None), (" world", "stop")):
            choice = {"delta": {"content": piece}, "finish_reason": finish}
            if not delta_only:
                choice["message"] = {"content": piece}
            ev = {"object": "chat.completion.chunk", "choices": [choice]}
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
        if metrics_event:
            ev = {"object": "fluxserve.metrics", "completion_tokens": 5, "queue_latency_s": 0.25}
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
        if bodies[-1].get("stream_options", {}).get("include_usage"):
            ev = {"object": "chat.completion.chunk", "choices": [],
                  "usage": {"prompt_tokens": 10, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 4}}}
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp

    port = _free_port()
    row = {"messages": [{"role": "user", "content": "hi"}], "metadata": {"task_id": "t1", "dataset": "gsm8k"}}

    async def main():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", chat)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        try:
            async with aiohttp.ClientSession() as session:
                return await client.send(session, port, row, 0.0, __import__("time").perf_counter())
        finally:
            await runner.cleanup()

    return asyncio.run(main()), bodies


def test_usage_chunk_gives_the_token_counts(monkeypatch):
    client = _client()
    monkeypatch.setattr(client, "USAGE", True)
    out, bodies = _run(client, metrics_event=False)
    assert bodies[0]["stream_options"] == {"include_usage": True}
    assert out["ok"] and out["text"] == "Hello world" and out["out_tokens"] == 7 and out["cached_tokens"] == 4
    assert out["queue_s"] is None and out["ttfb_s"] is not None


def test_without_the_flag_nothing_changes(monkeypatch):
    client = _client()
    out, bodies = _run(client, metrics_event=True)
    assert "stream_options" not in bodies[0]
    assert out["ok"] and out["out_tokens"] == 5 and out["queue_s"] == 0.25 and "cached_tokens" not in out


def test_fluxserve_metrics_win_over_usage(monkeypatch):
    client = _client()
    monkeypatch.setattr(client, "USAGE", True)
    out, _ = _run(client, metrics_event=True)
    assert out["out_tokens"] == 5 and out["queue_s"] == 0.25


def test_openai_stream_gives_the_text_and_first_chunk(monkeypatch):
    client = _client()
    monkeypatch.setattr(client, "USAGE", True)
    out, _ = _run(client, metrics_event=False, delta_only=True)
    assert out["ok"] and out["text"] == "Hello world" and out["out_tokens"] == 7 and out["ttfb_s"] is not None
