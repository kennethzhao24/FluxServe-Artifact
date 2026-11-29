"""The data-parallel front's move planner (experiments/vllm/dp_router.py) on made-up scheduling snapshots: free rows
filled, cross-GPU preemption by priority, its margin, and the two snapshots a move needs. CPU only."""
import argparse
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROUTER = os.path.join(HERE, "..", "..", "experiments", "vllm", "dp_router.py")

pytest.importorskip("aiohttp")


def load_router_module():
    spec = importlib.util.spec_from_file_location("dp_router_under_test", ROUTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_router(preempt: bool, margin: float = 0.2, max_moves: int = 8):
    mod = load_router_module()
    args = argparse.Namespace(migrate=True, test_migrate_ms=None, poll_ms=50.0, cooldown_ms=2000.0,
                              max_moves=max_moves, handover_s=60.0, move_preempt=preempt, preempt_margin=margin)
    router = mod.Router(["a:1", "b:2"], args)
    moves = []

    def migrate(flight, dst, at=None):          # the part of Router.migrate that runs before its first await
        flight.moving = True
        return flight.rid, dst

    router.migrate = migrate
    router._spawn = moves.append
    return mod, router, moves


def serve(mod, router, server: int, prios: list, prefix: str):
    """Requests in flight on one server, with these priorities; returns the snapshot's request list."""
    reqs = []
    for k, p in enumerate(prios):
        rid = f"{prefix}{k}"
        router.flights[rid] = mod.Flight(rid, server, "/v1/chat/completions", {})
        reqs.append({"rid": rid, "prio": p, "age": 1.0})
    router.inflight[server] = len(prios)
    return reqs


def snapshot(router, views):
    router.views = [{"bf": 32, "requests": reqs} for reqs in views]
    router.plan_moves()


def test_free_rows_take_the_best_waiting_requests_after_two_snapshots():
    mod, router, moves = make_router(preempt=False)
    busy = serve(mod, router, 0, [float(p) for p in range(40)], "a")      # 8 wait for a row
    idle = serve(mod, router, 1, [float(p) for p in range(20)], "b")      # 12 free rows
    snapshot(router, [busy, idle])
    assert moves == []                                                    # one snapshot is not enough
    snapshot(router, [busy, idle])
    assert moves == [(f"a{k}", 1) for k in range(32, 40)]                 # the 8 waiting, best first
    assert router.moves["fill"] == 8 and router.moves["preempt"] == 0


def test_a_waiting_request_preempts_a_worse_row_holder_on_another_server():
    mod, router, moves = make_router(preempt=True)
    a = serve(mod, router, 0, [1.0] * 32 + [5.0, 50.0], "a")              # two wait, at 5 and 50
    b = serve(mod, router, 1, [1.0] * 31 + [100.0, 200.0], "b")           # worst row-holder 100, one waits at 200
    snapshot(router, [a, b])
    snapshot(router, [a, b])
    # a32 (5) takes b's row held at 100; b's worst row-holder is then 5, which a33 (50) does not outrank
    assert moves == [("a32", 1)]
    assert router.moves["preempt"] == 1 and router.moves["fill"] == 0


def test_without_move_preempt_full_servers_do_not_trade():
    mod, router, moves = make_router(preempt=False)
    a = serve(mod, router, 0, [1.0] * 32 + [5.0], "a")
    b = serve(mod, router, 1, [1.0] * 31 + [100.0, 200.0], "b")
    snapshot(router, [a, b])
    snapshot(router, [a, b])
    assert moves == []


def test_the_margin_keeps_close_priorities_where_they_are():
    mod, router, moves = make_router(preempt=True, margin=0.2)
    a = serve(mod, router, 0, [1.0] * 32 + [85.0], "a")
    b = serve(mod, router, 1, [1.0] * 31 + [100.0, 200.0], "b")
    snapshot(router, [a, b])
    snapshot(router, [a, b])
    assert moves == []                                                    # 85 is not below 0.8 x 100
    a = serve(mod, router, 0, [1.0] * 32 + [79.0], "a")
    snapshot(router, [a, b])
    snapshot(router, [a, b])
    assert moves == [("a32", 1)]


def test_each_move_lowers_the_destinations_worst_row():
    mod, router, moves = make_router(preempt=True, margin=0.0)
    a = serve(mod, router, 0, [1.0] * 32 + [10.0, 20.0, 30.0], "a")
    b = serve(mod, router, 1, [1.0] * 30 + [25.0, 100.0, 300.0], "b")     # row-holders' worst two: 25, 100
    snapshot(router, [a, b])
    snapshot(router, [a, b])
    # a32 (10) replaces 100 -> worst row 25; a33 (20) replaces 25 -> worst 20; a34 (30) does not beat 20
    assert moves == [("a32", 1), ("a33", 1)]


def test_a_later_request_may_go_where_an_earlier_one_could_not():
    mod, router, moves = make_router(preempt=True, margin=0.0)
    a = serve(mod, router, 0, [1.0] * 31 + [100.0, 10.0], "a")            # a's worst row-holder 100; a32 (10) waits
    b = serve(mod, router, 1, [1.0] * 32 + [30.0], "b")                   # b's rows all at 1; b32 (30) waits
    snapshot(router, [a, b])
    snapshot(router, [a, b])
    # a31 = 10 holds a row (sorted), a's waiting request is the 100; b32 (30) outranks a's worst row-holder (10)? no:
    # a's rows are 31 x 1 and 10 -> worst 10; b's rows are 32 x 1 -> worst 1. a's waiting 100 cannot go to b; b32
    # (30) cannot go to a. Nothing moves.
    assert moves == []
    a = serve(mod, router, 0, [1.0] * 31 + [100.0, 200.0], "a")           # a's worst row-holder 100, a32 (200) waits
    snapshot(router, [a, b])
    snapshot(router, [a, b])
    # a32 (200) cannot go to b (worst 1); b32 (30), later in the order, goes to a (worst 100)
    assert moves == [("b32", 0)]


def test_requests_without_a_priority_are_not_preempting():
    mod, router, moves = make_router(preempt=True)
    a = serve(mod, router, 0, [1.0] * 32 + [None], "a")
    b = serve(mod, router, 1, [1.0] * 31 + [100.0, 200.0], "b")
    snapshot(router, [a, b])
    snapshot(router, [a, b])
    assert moves == []


def test_the_moves_switch_off_and_on_between_runs():
    """POST /internal/moves: off, the planner reads no snapshots and moves nothing; on again, a move needs two
    snapshots that agree, as at the start."""
    import asyncio
    import json

    mod, router, moves = make_router(preempt=True)
    busy = serve(mod, router, 0, [float(p) for p in range(40)], "a")
    idle = serve(mod, router, 1, [float(p) for p in range(20)], "b")
    snapshot(router, [busy, idle])

    class Req:
        def __init__(self, body):
            self.body = body

        async def json(self):
            return self.body

    async def switch(body):
        resp = await router.set_moves(Req(body))
        return json.loads(resp.body)

    assert asyncio.run(switch({"migrate": 0})) == {"migrate": False, "move_preempt": True, "dry": False}
    assert router.prev_excess == [set(), set()] and router.views == [None, None]
    reads = []

    async def read_views():
        reads.append(1)

    router.read_views = read_views
    router.args.poll_ms = 1.0

    async def two_polls():
        task = asyncio.ensure_future(router.poll_loop())
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(two_polls())
    assert reads == [] and moves == []                                    # off: no snapshot read, nothing moved
    assert asyncio.run(switch({"migrate": 1}))["migrate"] is True
    snapshot(router, [busy, idle])
    assert moves == []                                                    # one snapshot after the switch
    snapshot(router, [busy, idle])
    assert len(moves) == 8                                                # 8 waiting requests fill free rows


def test_dry_moves_are_planned_and_counted_but_not_made():
    """With "dry" the planner reads the snapshots and plans as with the moves on, but no request leaves its server."""
    mod, router, moves = make_router(preempt=True)
    router.args.dry = True
    busy = serve(mod, router, 0, [float(p) for p in range(40)], "a")
    idle = serve(mod, router, 1, [float(p) for p in range(20)], "b")
    snapshot(router, [busy, idle])
    snapshot(router, [busy, idle])
    assert moves == [] and router.moves["dry"] == 8 and router.moves["fill"] == 8
    assert all(router.flights[f"a{k}"].backend == 0 for k in range(40))      # every request where it was
