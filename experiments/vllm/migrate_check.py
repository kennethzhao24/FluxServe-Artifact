"""Cross-GPU preemption, checked: the same prompts with the same seeds through a data-parallel front with and without
moves must give the same texts.

    python migrate_check.py run --port P --data experiments/data/chat/chat_eval.jsonl --n 24 --concurrency 1 \
        --stream 1 --out a.jsonl
    python migrate_check.py compare a.jsonl b.jsonl

``run`` sends the pool's first ``--n`` prompts (``--offset`` skips some), ``--concurrency`` at a time, each with its own
seed (tools/sched/client_common.request_seed of its task id, the online client's ``--request-seeds``) and its task id
as ``x-request-id``, and writes one line per request: its text, finish reason, latency and output tokens. ``compare``
matches two runs by task id and reports the requests whose texts are equal, and for the others where they first differ.
One request at a time (``--concurrency 1``) the forwards hold the same rows in both runs, so any difference comes from
the move; at higher concurrency the batch differs between runs, and with it the numerics (the fast mode's results depend
on the batch)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

import aiohttp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "sched"))
from client_common import choice_text, request_payload, request_seed, stream_event  # noqa: E402


async def one(session, port, row, args):
    url, payload = request_payload(row, port, max_tokens=args.max_tokens, model=args.model)
    task_id = row["metadata"]["task_id"]
    payload["seed"] = request_seed(task_id)
    payload["stream"] = bool(args.stream)
    t0 = time.perf_counter()
    text, finish, meta, err = [], None, {}, None
    try:
        async with session.post(url, json=payload, headers={"x-request-id": task_id}) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:300]}")
            if args.stream:
                buf = b""
                async for chunk in r.content.iter_any():
                    buf += chunk
                    while b"\n\n" in buf:
                        raw, buf = buf.split(b"\n\n", 1)
                        ev = stream_event(raw)
                        if ev is None:
                            continue
                        if ev.get("error"):
                            raise RuntimeError(str(ev["error"]))
                        if ev.get("object") == "fluxserve.metrics":
                            meta = ev
                            continue
                        for choice in ev.get("choices") or ():
                            text.append(choice_text(choice))
                            finish = choice.get("finish_reason") or finish
            else:
                body = await r.json(content_type=None)
                if body.get("error"):
                    raise RuntimeError(str(body["error"]))
                choice = body["choices"][0]
                text.append(choice_text(choice))
                finish = choice.get("finish_reason")
    except Exception as exc:  # noqa: BLE001
        err = str(exc)
    return {"task_id": task_id, "text": "".join(text), "finish_reason": finish, "error": err,
            "latency_s": round(time.perf_counter() - t0, 4), "out_tokens": meta.get("completion_tokens")}


async def run(args):
    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    rows = rows[args.offset: args.offset + args.n]
    sem = asyncio.Semaphore(args.concurrency)
    out = []
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        async def guarded(row):
            async with sem:
                rec = await one(session, args.port, row, args)
                out.append(rec)
                print(json.dumps({k: rec[k] for k in ("task_id", "finish_reason", "error", "latency_s",
                                                       "out_tokens")}), flush=True)
        await asyncio.gather(*(guarded(row) for row in rows))
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in sorted(out, key=lambda r: r["task_id"]):
            f.write(json.dumps(rec) + "\n")
    bad = sum(1 for r in out if r["error"] or r["finish_reason"] not in ("stop", "length"))
    print(f"RUN {len(out)} requests, {bad} with an error or another finish reason", flush=True)


def compare(a_path, b_path):
    a = {r["task_id"]: r for r in map(json.loads, open(a_path, encoding="utf-8")) if r}
    b = {r["task_id"]: r for r in map(json.loads, open(b_path, encoding="utf-8")) if r}
    common = sorted(set(a) & set(b))
    same, diff = 0, []
    for k in common:
        if a[k]["text"] == b[k]["text"] and not a[k]["error"] and not b[k]["error"]:
            same += 1
            continue
        ta, tb = a[k]["text"], b[k]["text"]
        at = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        diff.append((k, at, len(ta), len(tb), a[k]["error"], b[k]["error"]))
    print(f"COMPARE {same} of {len(common)} texts equal ({len(set(a) ^ set(b))} in one run only)")
    for k, at, la, lb, ea, eb in diff[:20]:
        print(f"  {k}: first difference at character {at} (lengths {la} / {lb}){' errors ' + str((ea, eb)) if ea or eb else ''}")
    return same, len(common)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--port", type=int, required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--n", type=int, default=24)
    r.add_argument("--offset", type=int, default=0)
    r.add_argument("--concurrency", type=int, default=1)
    r.add_argument("--stream", type=int, default=1)
    r.add_argument("--max-tokens", type=int, default=2048)
    r.add_argument("--model", default="google/diffusiongemma-26B-A4B-it")
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    if args.cmd == "run":
        asyncio.run(run(args))
    else:
        compare(args.a, args.b)


if __name__ == "__main__":
    main()
