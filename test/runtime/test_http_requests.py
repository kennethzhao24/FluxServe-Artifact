"""The HTTP layer's non-streaming requests.

- A list of prompts gets one choice per prompt (its own text, finish reason and index), and one request id for the
  list (an x-request-id header) becomes one id per prompt, instead of one character of it each.
- A non-streaming request is aborted in the engine when its client disconnects (the server does not cancel such a
  handler, so the request kept its slot and its GPU work until it finished).
- /health answers ok while the engine lives."""

import asyncio
from types import SimpleNamespace

import pytest

from fluxserve.backend.engine.io_struct import GenerateReqInput, GenerateReqOutput


def _app(generate):
    pytest.importorskip("fastapi")
    from fluxserve.backend.entrypoints.http_server import create_app

    engine = SimpleNamespace(server_args=SimpleNamespace(model_name="m", apply_template=False), tokenizer=None,
                             generate_request=generate, dead=None)
    return create_app(engine)


def test_a_list_of_prompts_gets_one_choice_per_prompt():
    from fastapi.testclient import TestClient

    seen = []

    async def generate(req):
        req.normalize()
        seen.append(list(req.rid))
        for index, rid in enumerate(req.rid):
            yield GenerateReqOutput(rid=rid, text=f"answer {index}", finish_reason="stop" if index else "length")

    response = TestClient(_app(generate)).post("/v1/completions", json={"prompt": ["p0", "p1"]},
                                                headers={"x-request-id": "job"})
    assert response.status_code == 200
    assert seen == [["job-0", "job-1"]]
    choices = response.json()["choices"]
    assert [(c["index"], c["text"], c["finish_reason"]) for c in choices] == [(0, "answer 0", "length"),
                                                                              (1, "answer 1", "stop")]


def test_request_ids_for_a_list_of_prompts():
    req = GenerateReqInput(text=["a", "b", "c"], rid="x")
    req.normalize()
    assert req.rid == ["x-0", "x-1", "x-2"]
    with pytest.raises(ValueError, match="2 request ids for 3 prompts"):
        GenerateReqInput(text=["a", "b", "c"], rid=["x", "y"]).normalize()


def test_a_non_streaming_request_is_aborted_when_its_client_leaves():
    cancelled = []

    async def generate(req):
        try:
            await asyncio.sleep(3600)
            yield GenerateReqOutput(rid="r", text="late", finish_reason="stop")
        except asyncio.CancelledError:                    # AsyncLLM.generate_request aborts here
            cancelled.append(True)
            raise

    app = _app(generate)
    endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", "") == "/v1/completions")
    polls = []

    async def is_disconnected():
        polls.append(True)
        return True

    async def body():
        return {"prompt": "hello"}

    request = SimpleNamespace(json=body, headers={}, is_disconnected=is_disconnected)
    response = asyncio.run(asyncio.wait_for(endpoint(request), timeout=10))
    assert response.status_code == 499 and cancelled == [True] and polls


def test_health_is_ok_while_the_engine_lives():
    from fastapi.testclient import TestClient

    async def generate(req):
        yield GenerateReqOutput(rid="r", finish_reason="stop")

    assert TestClient(_app(generate)).get("/health").json() == {"status": "ok"}
