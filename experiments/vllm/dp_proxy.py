"""A data-parallel front for several OpenAI-compatible servers: each request goes to the backend with the fewest
requests in flight (ties in turn), as the least-load policy of SGLang's router
(sgl-project/sglang, sgl-router `policies/power_of_two.rs` / `round_robin.rs`) and vLLM's DP load balancer pick
between engines. Requests are not streamed here, so a body is read whole and passed on.

    python dp_proxy.py --port 8000 --backends 127.0.0.1:8001,127.0.0.1:8002

GET /health answers 200 when every backend does. GET /dp_stats gives the requests each backend served.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import logging

import aiohttp
from aiohttp import web

logger = logging.getLogger("dp_proxy")


class Router:
    def __init__(self, backends: list[str]):
        self.backends = backends
        self.inflight = [0] * len(backends)
        self.served = [0] * len(backends)
        self.turn = itertools.count()
        self.session: aiohttp.ClientSession | None = None

    def pick(self) -> int:
        low = min(self.inflight)
        tied = [i for i, n in enumerate(self.inflight) if n == low]
        return tied[next(self.turn) % len(tied)]

    async def start(self, _app):
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=30)
        self.session = aiohttp.ClientSession(timeout=timeout,
                                             connector=aiohttp.TCPConnector(limit=0, limit_per_host=0))

    async def stop(self, _app):
        if self.session is not None:
            await self.session.close()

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
        return web.json_response({"backends": self.backends, "served": self.served, "inflight": self.inflight})

    async def forward(self, request: web.Request) -> web.Response:
        body = await request.read()
        index = self.pick()
        self.inflight[index] += 1
        try:
            headers = {k: v for k, v in request.headers.items()
                       if k.lower() in ("content-type", "authorization", "accept")}
            async with self.session.request(request.method, f"http://{self.backends[index]}{request.path_qs}",
                                            data=body, headers=headers) as resp:
                payload = await resp.read()
                return web.Response(status=resp.status, body=payload,
                                    content_type=resp.content_type or "application/json")
        finally:
            self.inflight[index] -= 1
            self.served[index] += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--backends", required=True, help="host:port,host:port,...")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    router = Router([b.strip() for b in args.backends.split(",") if b.strip()])
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(router.start)
    app.on_cleanup.append(router.stop)
    app.router.add_get("/health", router.health)
    app.router.add_get("/dp_stats", router.stats)
    app.router.add_route("*", "/{tail:.*}", router.forward)
    logger.info("routing to %s", router.backends)
    web.run_app(app, host=args.host, port=args.port, access_log=None, backlog=4096)


if __name__ == "__main__":
    main()
