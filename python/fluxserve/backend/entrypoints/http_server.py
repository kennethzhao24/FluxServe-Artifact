# Copyright (c) 2026 FLUX-OSS

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
    Frontend HTTP server.
"""

import asyncio
import contextlib
import hashlib
import json
import pickle
import time
from collections.abc import AsyncIterator
from collections import OrderedDict
from dataclasses import dataclass, field

from fluxserve import __version__
from fluxserve.backend.engine import AsyncLLM, GenerateReqInput
from fluxserve.backend.entrypoints.api_utils import log_startup_banner
from fluxserve.backend.entrypoints.prompt_utils import render_chat
from fluxserve.backend.entrypoints.reasoning_parser import make_reasoning_parser


@dataclass
class _ReplayEntry:
    payload_hash: str
    events: list[str] = field(default_factory=list)
    subscribers: list[asyncio.Queue] = field(default_factory=list)
    finished: bool = False
    completed_at: float = 0.0


class RequestReplayRegistry:
    def __init__(self, *, ttl_s: float = 60, max_entries: int = 1024, max_bytes: int = 64 << 20):
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.entries: OrderedDict[str, _ReplayEntry] = OrderedDict()

    def acquire(self, key: str, payload_hash: str) -> tuple[_ReplayEntry, bool]:
        self._evict()
        entry = self.entries.get(key)
        if entry is not None:
            if entry.payload_hash != payload_hash:
                raise ValueError("idempotency key was already used with a different payload")
            self.entries.move_to_end(key)
            return entry, False
        entry = _ReplayEntry(payload_hash=payload_hash)
        self.entries[key] = entry
        return entry, True

    def publish(self, entry: _ReplayEntry, event: str) -> None:
        entry.events.append(event)
        for subscriber in list(entry.subscribers):
            subscriber.put_nowait(event)

    def finish(self, entry: _ReplayEntry) -> None:
        entry.finished = True
        entry.completed_at = time.monotonic()
        for subscriber in list(entry.subscribers):
            subscriber.put_nowait(None)
        self._evict()

    def _evict(self) -> None:
        now = time.monotonic()
        for key, entry in list(self.entries.items()):
            if entry.finished and now - entry.completed_at > self.ttl_s:
                self.entries.pop(key, None)
        total_bytes = sum(
            len(event.encode("utf-8"))
            for entry in self.entries.values()
            for event in entry.events
        )
        while self.entries and (
            len(self.entries) > self.max_entries or total_bytes > self.max_bytes
        ):
            key, entry = next(iter(self.entries.items()))
            if not entry.finished:
                break
            self.entries.pop(key)
            total_bytes -= sum(len(event.encode("utf-8")) for event in entry.events)


def _completion_payload(model: str, rid: str, text: str, finish_reason: str | None, *, choices=None):
    """A completion; ``choices`` ((text, finish reason) per prompt) for a request with a list of prompts."""
    return {
        "id": rid,
        "object": "text_completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": index,
                "text": choice_text,
                "finish_reason": choice_finish,
            }
            for index, (choice_text, choice_finish) in enumerate(choices or [(text, finish_reason)])
        ],
    }


def _chat_payload(model: str, rid: str, text: str, finish_reason: str | None, *, reasoning: str | None = None,
                  parsed: bool = False):
    """A chat completion. ``parsed``: a reasoning parser split the output, so the message carries the thinking as
    ``reasoning`` and each of the two parts is null when it is empty (as vLLM's chat completions do)."""
    message = {"role": "assistant", "content": text}
    if parsed:
        message = {"role": "assistant", "content": text or None, "reasoning": reasoning or None}
    return {
        "id": rid,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
    }


def _migrated_fields(payload: dict, meta: dict) -> dict:
    """A non-streaming answer of a request handed to another server (finish reason "migrated") carries the
    detokenizer offsets its text ends at, for the front that continues it there."""
    if meta.get("migrated"):
        payload["fluxserve_migrated"] = {"detok": meta.get("detok")}
    return payload


def _server_timing_payload(
    received_at: float,
    engine_meta: dict | None = None,
) -> dict[str, str | float | int | None]:
    payload = {
        "object": "fluxserve.metrics",
        "server_e2e_latency_s": time.perf_counter() - received_at,
    }
    if engine_meta:
        payload.update(engine_meta)
    return payload


SESSION_FIELDS = ("job_id", "is_last_step", "this_func_call", "last_func_call")


def _session_fields(body: dict) -> dict | None:
    """An agent round's session fields (vllm-continuum's request protocol), or None without a job_id."""
    if body.get("job_id") is None:
        return None
    return {key: body.get(key) for key in SESSION_FIELDS}


def _messages_to_prompt(messages, tokenizer, *, apply_template: bool = False,
                        template_kwargs: dict | None = None) -> str:
    return render_chat(messages, tokenizer, apply_template=apply_template, template_kwargs=template_kwargs)


def create_app(engine: AsyncLLM):
    try:
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse, Response, StreamingResponse
    except ImportError as exc:
        raise RuntimeError("HTTP serving requires fastapi and uvicorn.") from exc

    app = FastAPI()
    replay_registry = RequestReplayRegistry()
    default_max_tokens = int(getattr(engine.server_args, "default_max_tokens", 128))    # --max-new-tokens
    # --reasoning-parser: chat answers come back as thinking and content; None leaves the output one text
    reasoning_parser = make_reasoning_parser(getattr(engine.server_args, "reasoning_parser", None),
                                            getattr(engine, "tokenizer", None))

    @app.on_event("startup")
    async def _startup():
        await engine.startup_executor()
        await engine.start()

    @app.on_event("shutdown")
    async def _shutdown():
        await engine.shutdown()

    @app.get("/health")
    async def health():
        dead = getattr(engine, "dead", None)
        if dead is not None:                            # the plan loop is gone: every request would fail
            return JSONResponse({"status": "dead", "error": dead}, status_code=503)
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics():
        snapshot = getattr(engine, "metrics_snapshot", None)
        return await snapshot() if snapshot is not None else engine.get_metrics_snapshot()

    async def stream_completion(
        req: GenerateReqInput,
        model: str,
        chat: bool,
        received_at: float,
        outputs=None,
    ) -> AsyncIterator[str]:
        """``outputs``: the request's outputs when they do not come from ``generate_request`` (a request taken from
        another server, ``/internal/migrate_in``)."""
        engine_meta = None
        index: dict[str, int] = {}                      # a list of prompts: each prompt's choice index
        # a chat request is one prompt, so one parser state splits its chunks
        parse = reasoning_parser.stream() if chat and reasoning_parser is not None else None
        async for output in (engine.generate_request(req) if outputs is None else outputs):
            if output.meta:
                engine_meta = output.meta
            if output.error:
                yield "data: " + json.dumps({"error": output.error}) + "\n\n"
                break
            if parse is not None:
                reasoning, content = parse.feed(output.token_ids, final=output.finished)
                payload = _chat_payload(model, output.rid, content, output.finish_reason, reasoning=reasoning,
                                        parsed=True)
            elif chat:
                payload = _chat_payload(model, output.rid, output.text, output.finish_reason)
            else:
                payload = _completion_payload(model, output.rid, output.text, output.finish_reason)
                payload["choices"][0]["index"] = index.setdefault(output.rid, len(index))
            yield "data: " + json.dumps(payload) + "\n\n"
        yield "data: " + json.dumps(
            _server_timing_payload(received_at, engine_meta)
        ) + "\n\n"
        yield "data: [DONE]\n\n"

    async def replayable_stream(key, payload_hash, stream_factory):
        try:
            entry, owner = replay_registry.acquire(key, payload_hash)
        except ValueError as exc:
            yield "data: " + json.dumps({"error": str(exc)}) + "\n\n"
            return

        if owner:
            async def produce():
                try:
                    async for event in stream_factory():
                        replay_registry.publish(entry, event)
                except Exception as exc:  # noqa: BLE001
                    replay_registry.publish(
                        entry, "data: " + json.dumps({"error": str(exc)}) + "\n\n"
                    )
                finally:
                    replay_registry.finish(entry)

            asyncio.create_task(produce())

        for event in entry.events:
            yield event
        if entry.finished:
            return
        queue = asyncio.Queue()
        entry.subscribers.append(queue)
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event
        finally:
            if queue in entry.subscribers:
                entry.subscribers.remove(queue)

    def stream_response(request, body, req, model, chat, received_at):
        key = request.headers.get("x-idempotency-key")
        if not key:
            return StreamingResponse(
                stream_completion(req, model, chat=chat, received_at=received_at),
                media_type="text/event-stream",
            )
        payload_hash = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        existing = replay_registry.entries.get(key)
        if existing is not None and existing.payload_hash != payload_hash:
            return JSONResponse(
                {"error": "idempotency key was already used with a different payload"},
                status_code=409,
            )
        return StreamingResponse(
            replayable_stream(
                key,
                payload_hash,
                lambda: stream_completion(req, model, chat=chat, received_at=received_at),
            ),
            media_type="text/event-stream",
        )

    async def collect(req: GenerateReqInput, token_ids: list | None = None, outputs=None, meta: dict | None = None):
        """A non-streaming request's rid and its (text, finish reason) per prompt, in the prompts' order, or the error
        response. Each output's text is what its tokens add to its request's whole output (the engine detokenizes
        incrementally), so their join is the decode of all the output's tokens. ``token_ids``, when given, receives
        the output's tokens (a request of one prompt)."""
        choices: dict[str, list] = {}
        async for output in (engine.generate_request(req) if outputs is None else outputs):
            if output.error:
                return JSONResponse({"error": output.error}, status_code=500)
            if meta is not None and output.meta:           # the last output's (a migrated request's offsets)
                meta.clear()
                meta.update(output.meta)
            choice = choices.setdefault(output.rid, ["", None])
            choice[0] += output.text
            choice[1] = output.finish_reason or choice[1]
            if token_ids is not None:
                token_ids.extend(output.token_ids)
        if not choices:
            return JSONResponse({"error": "the request produced no output"}, status_code=500)
        return next(iter(choices)), [tuple(choice) for choice in choices.values()]

    async def complete(request, req: GenerateReqInput, token_ids: list | None = None, outputs=None,
                       meta: dict | None = None):
        """``collect``, aborted when the client disconnects (a non-streaming handler is not cancelled by the server:
        its request would hold its slot and its GPU work until it finished)."""
        task = asyncio.ensure_future(collect(req, token_ids, outputs, meta))
        while True:
            done, _ = await asyncio.wait({task}, timeout=1.0)
            if done:
                return task.result()
            if await request.is_disconnected():
                task.cancel()                           # generate_request aborts the request in the engine
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                return JSONResponse({"error": "client disconnected"}, status_code=499)

    def sampling_error(params):
        defaults = getattr(engine.server_args, "sampling_defaults", None)
        if defaults is not None:
            from fluxserve.backend.execution.decoders.common import sampling_validator

            try:
                sampling_validator(engine.server_args)({**defaults, **params})
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
        return None

    @app.post("/v1/completions")
    async def completions(request: Request):
        received_at = time.perf_counter()
        body = await request.json()
        prompt = body.get("prompt")
        input_ids = body.get("input_ids")
        stream = bool(body.get("stream", False))
        model = body.get("model", engine.server_args.model_name)
        params = {
            "max_tokens": body.get("max_tokens", body.get("max_new_tokens", default_max_tokens)),
            "ignore_eos": bool(body.get("ignore_eos", False)),
        }
        if body.get("block_steps") is not None:         # a forced block plan (fluxserve bench_synthetic)
            params["block_steps"] = body["block_steps"]
        params.update({key: body[key] for key in (
            "temperature", "seed", "top_p", "top_k", "frequency_penalty", "presence_penalty"
        ) if key in body})
        error = sampling_error(params)
        if error is not None:
            return error
        rid = request.headers.get("x-request-id")
        req = GenerateReqInput(
            text=prompt, input_ids=input_ids, sampling_params=params, stream=stream, rid=rid,
            session=_session_fields(body),
        )
        if stream:
            return stream_response(request, body, req, model, False, received_at)
        meta: dict = {}
        result = await complete(request, req, meta=meta)
        if isinstance(result, JSONResponse):
            return result
        rid, choices = result
        return _migrated_fields(_completion_payload(model, rid, "", None, choices=choices), meta)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        received_at = time.perf_counter()
        body = await request.json()
        messages = body.get("messages")
        if not isinstance(messages, list):
            return JSONResponse({"error": "messages must be a list"}, status_code=400)
        # e.g. {"enable_thinking": true}; only the chat template reads these.
        template_kwargs = body.get("chat_template_kwargs") or {}
        if not isinstance(template_kwargs, dict):
            return JSONResponse(
                {"error": "chat_template_kwargs must be an object"}, status_code=400
            )
        if "conversation" in template_kwargs or template_kwargs.get("tokenize", False):
            return JSONResponse(
                {"error": "chat_template_kwargs may not set conversation or tokenize"},
                status_code=400,
            )
        prompt = _messages_to_prompt(
            messages,
            engine.tokenizer,
            apply_template=bool(engine.server_args.apply_template),
            template_kwargs=template_kwargs,
        )
        stream = bool(body.get("stream", False))
        model = body.get("model", engine.server_args.model_name)
        params = {
            "max_tokens": body.get("max_tokens", body.get("max_new_tokens", default_max_tokens)),
            "ignore_eos": bool(body.get("ignore_eos", False)),
        }
        params.update({key: body[key] for key in (
            "temperature", "seed", "top_p", "top_k", "frequency_penalty", "presence_penalty"
        ) if key in body})
        error = sampling_error(params)
        if error is not None:
            return error
        rid = request.headers.get("x-request-id")
        req = GenerateReqInput(text=prompt, sampling_params=params, stream=stream, rid=rid)
        if stream:
            return stream_response(request, body, req, model, True, received_at)
        token_ids = [] if reasoning_parser is not None else None
        meta: dict = {}
        result = await complete(request, req, token_ids, meta=meta)
        if isinstance(result, JSONResponse):
            return result
        rid, ((text, finish_reason),) = result
        if reasoning_parser is not None:
            reasoning, content = reasoning_parser.split(token_ids)
            return _chat_payload(model, rid, content, finish_reason, reasoning=reasoning, parsed=True)
        return _migrated_fields(_chat_payload(model, rid, text, finish_reason), meta)

    # -- cross-GPU preemption: a data-parallel front moves requests between servers (AsyncLLM.migrate_out / _in). The
    # state goes as a pickle of the engine's own objects: these routes are for a trusted front on the same host only.

    @app.get("/internal/sched_state")
    async def sched_state():
        """The scheduling snapshot a data-parallel front places requests by (``AsyncLLM.sched_view``)."""
        return engine.sched_view()

    @app.post("/internal/migrate_out")
    async def migrate_out(request: Request):
        """Takes the request ``rid`` out of this server between two plans and returns its token state (a pickle); its
        own response ends with finish reason "migrated". 404 when it is not here any more (it finished)."""
        body = await request.json()
        try:
            state = await engine.migrate_out(str(body["rid"]), body.get("at"))
        except (RuntimeError, KeyError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        if state is None:
            return JSONResponse({"error": "no such request in flight"}, status_code=404)
        return Response(content=pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL),
                        media_type="application/octet-stream")

    @app.post("/internal/migrate_in")
    async def migrate_in(request: Request):
        """Takes a request's token state (the body, ``/internal/migrate_out``'s answer on another server) and answers as
        the request's own route would from there on: query ``chat`` (1: /v1/chat/completions, 0: /v1/completions),
        ``stream`` (1: an event stream), ``model``, and ``detok`` ("prefix,read": the first server's detokenizer
        offsets, from its "migrated" output)."""
        received_at = time.perf_counter()
        payload = pickle.loads(await request.body())
        q = request.query_params
        chat, stream = q.get("chat", "1") == "1", q.get("stream", "0") == "1"
        model = q.get("model") or engine.server_args.model_name
        detok = [int(x) for x in q["detok"].split(",")] if q.get("detok") else None
        req = GenerateReqInput(rid=str(payload["rid"]), stream=stream)
        try:
            outputs = engine.migrate_in(payload, detok)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        if stream:
            return StreamingResponse(stream_completion(req, model, chat=chat, received_at=received_at,
                                                       outputs=outputs), media_type="text/event-stream")
        meta: dict = {}
        result = await complete(request, req, outputs=outputs, meta=meta)
        if isinstance(result, JSONResponse):
            return result
        rid, choices = result
        if chat:
            ((text, finish_reason),) = choices
            return _migrated_fields(_chat_payload(model, rid, text, finish_reason), meta)
        return _migrated_fields(_completion_payload(model, rid, "", None, choices=choices), meta)

    return app


def run(engine: AsyncLLM, host: str, port: int, *, runner_config=None, policy_config=None):
    import uvicorn

    log_startup_banner(
        version=__version__,
        model=engine.server_args.model_name,
        host=host,
        port=port,
        server_config=engine.server_args,
        runner_config=runner_config,
        policy_config=policy_config,
    )
    uvicorn.run(create_app(engine), host=host, port=port, timeout_keep_alive=30)
