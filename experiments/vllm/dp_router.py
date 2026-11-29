"""A data-parallel front for FluxServe servers of one GPU each, with cross-GPU preemption.

Each request goes to the server with the fewest requests in flight (ties in turn), as experiments/vllm/dp_proxy.py and
the least-load policies of SGLang's router and vLLM's DP load balancer place them. Unlike dp_proxy.py, this front passes
the request's headers through (``x-request-id``, which the request policies' tables key on) and streams the answer as
it comes.

With ``--migrate`` it also moves requests between the servers while they run (cross-GPU preemption). A request
preempted for recompute keeps nothing on its GPU that its return cannot rebuild, so it may return on another one: the
front asks its server for its token state (``POST /internal/migrate_out``: the server takes it out between two plans and
ends its answer with finish reason "migrated"), hands that state to another server (``POST /internal/migrate_in``),
which prefills its prompt and committed tokens again and goes on with its open canvas at the step it reached, and splices
the second server's answer onto the first's for the client. No KV moves.

The moves fill free rows. Every ``--poll-ms`` the front reads each server's scheduling snapshot
(``GET /internal/sched_state``: its forward rows B_f and its live requests with their priorities, lower first). A server
whose requests outnumber its rows leaves the ones it ranks below its B_f best waiting for a row; another server with
fewer requests than rows has rows that run empty. The best-ranked waiting request of the most loaded server goes to the
server with the most free rows, one request per free row, as long as both conditions held at the previous snapshot too
(a row about to free on the first server is not worth a move). A moved request stays where it went for
``--cooldown-ms``.

With ``--move-preempt`` the moves also preempt across GPUs, as a server's own policy preempts inside a block: after the
free rows are filled, a waiting request goes to the server whose worst row-holder (its B_f-th best request) it
outranks by more than ``--preempt-margin`` (priority p < (1 - margin) x that row-holder's, lower first; the margin
covers the prefill that rebuilds the moved request's context there and the servers' different load terms). There the
server's policy gives it a row at its next plan and pauses the row-holder, which keeps its KV and stays on that GPU.
Waiting requests go best first, each to the other server with the worst row-holder if it outranks that one; the
row-holder must have been at least that bad in the previous snapshot too. Requests without a priority (a policy that has none) are
not moved so. The servers' policies thus approximate one ranking over all the deployment's rows.

``--test-migrate-ms T`` (a check of the mechanism, not a policy): every request moves once, T ms after it was placed, to
the next server in turn (to itself with one server).

    python dp_router.py --port 8000 --backends 127.0.0.1:8001,127.0.0.1:8002 [--migrate]

GET /health answers 200 when every server does; GET /dp_stats gives the requests each server served, the moves and
whether they are on. POST /internal/moves {"migrate": 0|1, "move_preempt": 0|1, "dry": 0|1} turns the moves on or off
between two schedules, so that runs with and without them alternate on the same servers (experiments/gemma/dp_arm.sbatch,
a schedule's @m0 / @m1 / @m2 suffix). "dry" (@m2) reads the snapshots and plans the moves as with them on, but makes
none: it counts them ("dry" in the moves' counts), which separates the snapshots' cost from the moves'.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import itertools
import json
import logging
import math
import time
import uuid

import aiohttp
from aiohttp import web

logger = logging.getLogger("dp_router")

PASS_HEADERS = ("content-type", "authorization", "accept", "x-request-id", "x-idempotency-key")


class Flight:
    """One client request: where it runs, and the hand-over of its answer when it moves."""

    def __init__(self, rid: str, backend: int, path: str, body: dict):
        self.rid, self.backend, self.path, self.body = rid, backend, path, body
        self.stream = bool(body.get("stream", False))
        self.chat = path.rstrip("/").endswith("chat/completions")
        self.model = body.get("model") or ""
        self.placed = time.monotonic()
        self.moving = False
        self.moved_at = float("-inf")
        self.moves = 0
        self.detok: asyncio.Future | None = None        # the first server's offsets, from its "migrated" answer
        self.next: asyncio.Future | None = None         # (server, response) that goes on with the request
        self.done = False


class Router:
    def __init__(self, backends: list[str], args):
        self.backends = backends
        self.args = args
        self.inflight = [0] * len(backends)
        self.served = [0] * len(backends)
        self.turn = itertools.count()
        self.flights: dict[str, Flight] = {}
        self.views: list[dict | None] = [None] * len(backends)
        self.prev_excess: list[set] = [set() for _ in backends]
        self.prev_free = [0] * len(backends)
        self.prev_theta: list[float | None] = [None] * len(backends)
        self.moves = {"started": 0, "done": 0, "gone": 0, "failed": 0, "fill": 0, "preempt": 0, "dry": 0}
        self.session: aiohttp.ClientSession | None = None
        self._tasks: set[asyncio.Task] = set()

    # -- placement ---------------------------------------------------------------------------------------

    def pick(self) -> int:
        low = min(self.inflight)
        tied = [i for i, n in enumerate(self.inflight) if n == low]
        return tied[next(self.turn) % len(tied)]

    async def start(self, _app):
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=30)
        self.session = aiohttp.ClientSession(timeout=timeout,
                                             connector=aiohttp.TCPConnector(limit=0, limit_per_host=0))
        self._spawn(self.poll_loop())                    # idle while the moves are off (POST /internal/moves)

    async def stop(self, _app):
        for task in list(self._tasks):
            task.cancel()
        if self.session is not None:
            await self.session.close()

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def health(self, _request: web.Request) -> web.Response:
        try:
            for backend in self.backends:
                async with self.session.get(f"http://{backend}/health",
                                            timeout=aiohttp.ClientTimeout(total=5)) as resp:
                    if resp.status != 200:
                        return web.Response(status=503, text=f"{backend}: {resp.status}")
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            return web.Response(status=503, text=str(exc))
        return web.Response(text="ok")

    async def stats(self, _request: web.Request) -> web.Response:
        return web.json_response({"backends": self.backends, "served": self.served, "inflight": self.inflight,
                                  "moves": self.moves, "migrate": bool(self.args.migrate),
                                  "move_preempt": bool(self.args.move_preempt),
                                  "dry": bool(getattr(self.args, "dry", False))})

    async def set_moves(self, request: web.Request) -> web.Response:
        """POST /internal/moves {"migrate": 0|1, "move_preempt": 0|1}: the moves on or off from the next poll on. The
        planner forgets its snapshots, so a move again needs two snapshots that agree; moves under way finish."""
        try:
            body = await request.json()
        except ValueError:
            return web.Response(status=400, text="a JSON body is needed")
        if "migrate" in body:
            self.args.migrate = bool(body["migrate"])
        if "move_preempt" in body:
            self.args.move_preempt = bool(body["move_preempt"])
        self.args.dry = bool(body.get("dry", False))
        n = len(self.backends)
        self.views = [None] * n
        self.prev_excess = [set() for _ in range(n)]
        self.prev_free = [0] * n
        self.prev_theta = [None] * n
        logger.info("moves %s (preempting %s)", "on" if self.args.migrate else "off",
                    "on" if self.args.move_preempt else "off")
        return web.json_response({"migrate": bool(self.args.migrate), "move_preempt": bool(self.args.move_preempt),
                                  "dry": bool(self.args.dry)})

    # -- the client's request ----------------------------------------------------------------------------

    async def forward(self, request: web.Request) -> web.StreamResponse:
        raw = await request.read()
        if request.method != "POST" or not request.path.startswith("/v1/"):
            return await self.passthrough(request, raw)
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            return await self.passthrough(request, raw)
        headers = {k: v for k, v in request.headers.items() if k.lower() in PASS_HEADERS}
        rid = headers.get("x-request-id") or headers.get("X-Request-Id")
        if not rid:
            rid = f"dp-{uuid.uuid4().hex[:16]}"
            headers["x-request-id"] = rid
        index = self.pick()
        flight = Flight(rid, index, request.path_qs, body)
        if rid in self.flights:                         # an id in flight twice: the second is not moved
            flight.rid = None
        else:
            self.flights[rid] = flight
        self.inflight[index] += 1
        try:
            resp = await self.session.post(f"http://{self.backends[index]}{request.path_qs}", data=raw,
                                           headers=headers)
            if flight.stream:
                return await self.relay_stream(request, flight, resp)
            return await self.relay_json(flight, resp)
        finally:
            flight.done = True
            self.inflight[flight.backend] -= 1
            self.served[flight.backend] += 1
            if flight.rid is not None:
                self.flights.pop(flight.rid, None)

    async def passthrough(self, request: web.Request, raw: bytes) -> web.Response:
        index = self.pick()
        headers = {k: v for k, v in request.headers.items() if k.lower() in PASS_HEADERS}
        async with self.session.request(request.method, f"http://{self.backends[index]}{request.path_qs}",
                                        data=raw, headers=headers) as resp:
            payload = await resp.read()
            return web.Response(status=resp.status, body=payload,
                                content_type=resp.content_type or "application/json")

    async def _continuation(self, flight: Flight):
        """The server and response that go on with a request whose answer just ended with "migrated"."""
        try:
            return await asyncio.wait_for(flight.next, timeout=self.args.handover_s)
        except asyncio.TimeoutError:
            return None

    async def relay_stream(self, request: web.Request, flight: Flight, resp) -> web.StreamResponse:
        out = web.StreamResponse(status=resp.status, headers={"Content-Type": "text/event-stream"})
        await out.prepare(request)
        while True:
            migrated = False
            try:
                async for event in _events(resp):
                    data = _data(event)
                    if data is not None and data != "[DONE]":
                        try:
                            obj = json.loads(data)
                        except ValueError:
                            obj = None
                        if isinstance(obj, dict):
                            if _finish(obj) == "migrated":
                                migrated = True
                                continue
                            if migrated and obj.get("object") == "fluxserve.metrics":
                                if flight.detok is not None and not flight.detok.done():
                                    flight.detok.set_result(obj.get("detok"))
                                continue
                    if migrated:                        # the first server's [DONE]
                        continue
                    await out.write(event)
            finally:
                resp.release()
            if not migrated:
                break
            if flight.detok is not None and not flight.detok.done():
                flight.detok.set_result(None)
            nxt = await self._continuation(flight)
            resp = None
            if nxt is not None:
                flight.backend, post = nxt
                with contextlib.suppress(Exception):
                    resp = await post
            if resp is None:
                await out.write(b'data: {"error": "the request was moved and its new server did not answer"}\n\n')
                break
        await out.write_eof()
        return out

    async def relay_json(self, flight: Flight, resp) -> web.Response:
        text_so_far, first = [], None
        while True:
            try:
                status = resp.status
                payload = await resp.json(content_type=None)
            finally:
                resp.release()
            if status != 200 or not isinstance(payload, dict) or _finish(payload) != "migrated":
                break
            text_so_far.append(_text(payload))
            first = first or payload
            if flight.detok is not None and not flight.detok.done():
                flight.detok.set_result((payload.get("fluxserve_migrated") or {}).get("detok"))
            nxt = await self._continuation(flight)
            resp = None
            if nxt is not None:
                flight.backend, post = nxt
                with contextlib.suppress(Exception):
                    resp = await post
            if resp is None:
                return web.json_response({"error": "the request was moved and its new server did not answer"},
                                         status=502)
        if text_so_far and status == 200 and isinstance(payload, dict):
            _set_text(payload, "".join(text_so_far) + _text(payload))
        return web.json_response(payload, status=status)

    # -- moves ---------------------------------------------------------------------------------------------

    async def migrate(self, flight: Flight, dst: int, at=None) -> None:
        """Moves ``flight`` from its server to ``dst``: its token state out of the first, into the second; the
        client's answer goes on from the second (``relay_stream`` / ``relay_json``)."""
        src = flight.backend
        flight.moving = True
        flight.detok = asyncio.get_running_loop().create_future()
        flight.next = asyncio.get_running_loop().create_future()
        self.moves["started"] += 1
        try:
            async with self.session.post(f"http://{self.backends[src]}/internal/migrate_out",
                                         json={"rid": flight.rid, **({"at": at} if at else {})}) as r:
                if r.status != 200:                     # finished meanwhile (404), or the server cannot (409)
                    self.moves["gone" if r.status == 404 else "failed"] += 1
                    if r.status != 404:
                        logger.warning("migrate_out %s from %s: %s %s", flight.rid, self.backends[src], r.status,
                                       (await r.text())[:200])
                    return
                state = await r.read()
            detok = await asyncio.wait_for(flight.detok, timeout=self.args.handover_s)
            params = {"chat": "1" if flight.chat else "0", "stream": "1" if flight.stream else "0",
                      "model": flight.model}
            if detok:
                params["detok"] = f"{int(detok[0])},{int(detok[1])}"
            # the second server's answer: an event stream answers at once, a JSON answer when the request ends
            resp = asyncio.ensure_future(self.session.post(
                f"http://{self.backends[dst]}/internal/migrate_in", params=params, data=state,
                headers={"content-type": "application/octet-stream"}))
            self.inflight[src] -= 1
            self.inflight[dst] += 1
            flight.moves += 1
            flight.moved_at = time.monotonic()
            self.moves["done"] += 1
            logger.info("moved %s from %s to %s", flight.rid, self.backends[src], self.backends[dst])
            if not flight.next.done():
                flight.next.set_result((dst, resp))
        except Exception as exc:  # noqa: BLE001
            self.moves["failed"] += 1
            logger.exception("moving %s from %s to %s failed", flight.rid, self.backends[src], self.backends[dst])
            if flight.next is not None and not flight.next.done():
                flight.next.set_result(None)
            del exc
        finally:
            flight.moving = False

    async def read_views(self) -> None:
        async def one(i):
            try:
                async with self.session.get(f"http://{self.backends[i]}/internal/sched_state",
                                            timeout=aiohttp.ClientTimeout(total=2)) as r:
                    self.views[i] = await r.json() if r.status == 200 else None
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
                self.views[i] = None
        await asyncio.gather(*(one(i) for i in range(len(self.backends))))

    async def poll_loop(self) -> None:
        while True:
            await asyncio.sleep(self.args.poll_ms / 1000.0)
            try:
                if self.args.test_migrate_ms is not None:
                    self.test_moves()
                    continue
                if not self.args.migrate:               # off: no snapshots read, as a front without --migrate
                    continue
                await self.read_views()
                self.plan_moves()
            except Exception:  # noqa: BLE001
                logger.exception("the move planner failed; it goes on at the next poll")

    def _move(self, flight: Flight, dst: int) -> None:
        """A planned move: made, or with "dry" only counted (the request stays; a dry move keeps its cooldown, so the
        planner does not plan it again at once, as a made move would not)."""
        if getattr(self.args, "dry", False):
            self.moves["dry"] += 1
            flight.moved_at = time.monotonic()
            return
        self._spawn(self.migrate(flight, dst))

    def test_moves(self) -> None:
        """--test-migrate-ms: every request once, to the next server in turn (--test-migrate-self: out of its server and
        back into the same one, a recompute preemption through the migration path)."""
        now = time.monotonic()
        for flight in list(self.flights.values()):
            if flight.done or flight.moving or flight.moves or (now - flight.placed) * 1000.0 < self.args.test_migrate_ms:
                continue
            step = 0 if self.args.test_migrate_self else 1
            self._spawn(self.migrate(flight, (flight.backend + step) % len(self.backends), self.args.test_migrate_at))

    def plan_moves(self) -> None:
        """Fill free rows with the best-ranked requests that wait for a row on the most loaded servers; with
        --move-preempt, then move waiting requests to servers whose worst row-holder they outrank (module docstring)."""
        n = len(self.backends)
        now = time.monotonic()
        cool = self.args.cooldown_ms / 1000.0
        excess: list[list[tuple[float, Flight]]] = [[] for _ in range(n)]
        free = [0] * n
        holders: list[list[float] | None] = [None] * n     # the row-holders' priorities, best first
        theta: list[float | None] = [None] * n             # the worst row-holder's, as bad in two snapshots
        for i, view in enumerate(self.views):
            if view is None:
                self.prev_excess[i], self.prev_free[i], self.prev_theta[i] = set(), 0, None
                continue
            bf = int(view.get("bf") or 0)
            live = [r for r in view.get("requests", ()) if r.get("rid") in self.flights]
            live.sort(key=lambda r: (_prio(r), -r.get("age", 0.0)))
            waiting = live[bf:]
            now_excess = {r["rid"] for r in waiting}
            for r in waiting:
                f = self.flights.get(r["rid"])
                if (f is not None and not f.done and not f.moving and f.backend == i and now - f.moved_at >= cool
                        and r["rid"] in self.prev_excess[i]):
                    excess[i].append((_prio(r), f))
            self.prev_excess[i] = now_excess
            free_now = max(0, bf - self.inflight[i])
            free[i] = min(free_now, self.prev_free[i])
            self.prev_free[i] = free_now
            theta_now = _prio(live[bf - 1]) if 0 < bf <= len(live) else None
            if theta_now is not None and self.prev_theta[i] is not None and math.isfinite(theta_now):
                holders[i] = sorted(_prio(r) for r in live[:bf])
                theta[i] = min(theta_now, self.prev_theta[i])
            self.prev_theta[i] = theta_now
        budget = self.args.max_moves - sum(1 for f in self.flights.values() if f.moving)
        while budget > 0:
            dst = max(range(n), key=lambda j: free[j])
            if free[dst] <= 0:
                break
            srcs = [i for i in range(n) if i != dst and excess[i]]
            if not srcs:
                break
            src = max(srcs, key=lambda i: self.inflight[i])
            _, flight = excess[src].pop(0)
            free[dst] -= 1
            budget -= 1
            self.moves["fill"] += 1
            self._move(flight, dst)
        if not self.args.move_preempt:
            return
        keep = 1.0 - self.args.preempt_margin
        cands = sorted(((p, i, f) for i in range(n) for p, f in excess[i] if math.isfinite(p)), key=lambda c: c[0])
        for p, i, flight in cands:
            if budget <= 0:
                break
            dsts = [j for j in range(n) if j != i and theta[j] is not None and free[j] <= 0]
            if not dsts:
                break
            dst = max(dsts, key=lambda j: theta[j])
            if not p < keep * theta[dst]:
                continue                                # a request of another server may go elsewhere
            budget -= 1
            self.moves["preempt"] += 1
            self._move(flight, dst)
            row = holders[dst]
            row[-1] = p                                 # it takes the worst row-holder's row
            row.sort()
            theta[dst] = min(theta[dst], row[-1])


def _prio(r: dict) -> float:
    """A snapshot request's priority (lower runs first); none known ranks last."""
    p = r.get("prio")
    return float("inf") if p is None else float(p)


async def _events(resp):
    """A response's server-sent events, each with its terminating blank line."""
    buf = b""
    async for chunk in resp.content.iter_any():
        buf += chunk
        while True:
            cut = buf.find(b"\n\n")
            if cut < 0:
                break
            yield buf[:cut + 2]
            buf = buf[cut + 2:]
    if buf.strip():
        yield buf


def _data(event: bytes) -> str | None:
    for line in event.decode("utf-8", "replace").splitlines():
        if line.startswith("data:"):
            return line[5:].strip()
    return None


def _finish(obj: dict):
    choices = obj.get("choices") or ()
    return choices[0].get("finish_reason") if choices and isinstance(choices[0], dict) else None


def _text(payload: dict) -> str:
    choice = (payload.get("choices") or [{}])[0]
    if "message" in choice:
        return (choice.get("message") or {}).get("content") or ""
    return choice.get("text") or ""


def _set_text(payload: dict, text: str) -> None:
    choice = (payload.get("choices") or [{}])[0]
    if "message" in choice:
        choice["message"]["content"] = text
    else:
        choice["text"] = text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--backends", required=True, help="host:port,host:port,...")
    parser.add_argument("--migrate", action="store_true", help="move waiting requests to servers with free rows")
    parser.add_argument("--poll-ms", type=float, default=50.0, help="the move planner's period")
    parser.add_argument("--cooldown-ms", type=float, default=2000.0, help="a moved request stays this long")
    parser.add_argument("--max-moves", type=int, default=8, help="moves in flight at most")
    parser.add_argument("--move-preempt", action="store_true",
                        help="with --migrate: also move a waiting request to a server whose worst row-holder it "
                             "outranks (cross-GPU preemption)")
    parser.add_argument("--preempt-margin", type=float, default=0.2,
                        help="--move-preempt: move when the priority is below (1 - margin) x the row-holder's")
    parser.add_argument("--handover-s", type=float, default=60.0, help="the longest a hand-over may take")
    parser.add_argument("--test-migrate-ms", type=float, default=None,
                        help="a check: move every request once, this many ms after it was placed")
    parser.add_argument("--test-migrate-self", action="store_true",
                        help="with --test-migrate-ms: back into the server it left")
    parser.add_argument("--test-migrate-at", type=lambda s: [int(v) for v in s.split(",")], default=None,
                        help="with --test-migrate-ms: CANVAS,FORWARDS, the server moves the request out at the plan "
                             "boundary where it has reached that many forwards into that canvas (a repeatable point)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    router = Router([b.strip() for b in args.backends.split(",") if b.strip()], args)
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app.on_startup.append(router.start)
    app.on_cleanup.append(router.stop)
    app.router.add_get("/health", router.health)
    app.router.add_get("/dp_stats", router.stats)
    app.router.add_post("/internal/moves", router.set_moves)
    app.router.add_route("*", "/{tail:.*}", router.forward)
    logger.info("routing to %s%s", router.backends, " with moves" if args.migrate else "")
    web.run_app(app, host=args.host, port=args.port, access_log=None, backlog=4096)


if __name__ == "__main__":
    main()
