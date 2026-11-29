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

"""Synthetic-trace benchmark for LLaDA2.0 (``fluxserve bench_synthetic``): block-level statistics of every request on a
server whose model may have random weights.

A dLLM's work per request is its prompt and its blocks, each decoded in some number of forwards. With random weights a
model decides nothing meaningful, so each request carries its block plan (``block_steps``: the forwards of each block,
the converged forward included) and the server executes it exactly (``runners/llada/forced_plan.py``); the model's
weights only give each forward its real cost. The server writes every finished request's executed statistics
(``fluxserve launch --request-stats-file``); this client sends the trace at its arrival times and merges both.

Trace (JSONL, one request a line): ``{"rid", "arrival_s", "prompt_tokens", "block_steps": [...]}`` (other keys are
kept).
Without ``--trace`` one is drawn: whole requests (prompt length and block plan together) from a source of real ones,
``data/synthetic/llada20_mini_short_b32.json`` (LLaDA2.0-mini on FluxServe in blocks of 32, its model card's block:
threshold 0.95, 614 traced calibration requests) and, for ``--block-length 64``, ``llada20_mini_{short,mix}.json``
(its traced evaluation runs in blocks of 64; all through ``flux-scheduler/tools/build_oracle.py``) or a file of the same form ``{id: {"prompt_tokens",
"block_steps"}}``; arrivals Poisson at ``--rate``, all at once (``--arrival burst``), or from a file of times. Prompts
are random token ids (``--token-range``); the completion length follows from the plan.

    # a model directory without weights (config, tokenizer, safetensors index, weight manifest), once
    fluxserve bench_synthetic --prepare-model inclusionAI/LLaDA2.0-flash --model-dir ./LLaDA2.0-flash-noweights
    # the server: random weights, plans of forwards, block statistics to a file
    fluxserve launch --model ./LLaDA2.0-flash-noweights --random-weights \\
        --random-weights-manifest ./LLaDA2.0-flash-noweights/weights_manifest.json \\
        --decode-plan-forwards 2 --scheduler-policy paged --request-stats-file server_stats.jsonl ...
    # the trace and its results
    fluxserve bench_synthetic --source mix --num-requests 500 --arrival poisson --rate 1.0 --seed 0 \\
        --port 8000 --server-stats server_stats.jsonl --out results.jsonl

Each line of ``--out``: the trace's request, the client's times (``send_s``, ``latency_s`` from the arrival, ``ok``,
``error``) and the server's statistics (``prompt_tokens``, ``completion_tokens``, ``blocks``, ``block_steps``
executed, ``plan_followed``, ``block_end_s`` and ``end_s`` after the request reached the server, ``first_plan_s``)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "synthetic"


def planned_new_tokens(prompt_tokens: int, blocks: int, block_length: int) -> int:
    """As the server computes it (runners/llada/forced_plan.py)."""
    L = int(block_length)
    return (L - int(prompt_tokens) % L) + (int(blocks) - 1) * L


def source_path(source: str, block_length: int) -> Path:
    """The repository's traced plans for ``short`` or ``mix`` at this block length (a plan counts forwards per block,
    so it belongs to the block length it was traced at), else ``source`` as a file."""
    if source not in ("short", "mix"):
        return Path(source)
    suffix = "" if int(block_length) == 64 else f"_b{int(block_length)}"
    return DATA_DIR / f"llada20_mini_{source}{suffix}.json"


def load_source(source: str, block_length: int = 32) -> dict:
    path = source_path(source, block_length)
    if not path.exists():
        have = sorted(p.name for p in DATA_DIR.glob("llada20_mini_*.json"))
        raise SystemExit(f"{path} does not exist: no traced plans for --source {source} at --block-length "
                         f"{block_length} (the repository's data/synthetic has {have}; pass --source <file> "
                         "otherwise)")
    data = json.load(open(path))
    return {str(k): v for k, v in data.items() if v.get("block_steps")}


def arrival_times(args, n: int, rng: random.Random) -> list[float]:
    if args.arrival == "burst":
        return [0.0] * n
    if args.arrival == "poisson":
        if not args.rate or args.rate <= 0:
            raise SystemExit("--arrival poisson needs --rate > 0")
        t, out = 0.0, []
        for _ in range(n):
            t += rng.expovariate(args.rate)
            out.append(t)
        return out
    if not args.arrival_file:
        raise SystemExit("--arrival file needs --arrival-file")
    if args.arrival_file.endswith(".npy"):
        import numpy as np

        times = [float(x) for x in np.load(args.arrival_file)]
    else:
        times = [float(x) for x in json.load(open(args.arrival_file))]
    if len(times) < n:
        raise SystemExit(f"{args.arrival_file} holds {len(times)} arrival times, fewer than {n}")
    first = min(times[:n])
    return sorted(t - first for t in times[:n])


def make_trace(args) -> list[dict]:
    rng = random.Random(args.seed)
    source = load_source(args.source, args.block_length)
    ids = sorted(source)
    fits = []
    for i in ids:
        v = source[i]
        steps = [int(s) for s in v["block_steps"]][: args.max_blocks or None]
        need = int(v["prompt_tokens"]) + planned_new_tokens(int(v["prompt_tokens"]), len(steps), args.block_length)
        if args.max_model_len and need > args.max_model_len:
            continue
        fits.append((i, steps))
    if not fits:
        raise SystemExit("no request of the source fits --max-model-len")
    dropped = len(ids) - len(fits)
    n = args.num_requests or len(fits)
    picks = rng.sample(fits, n) if n <= len(fits) else [rng.choice(fits) for _ in range(n)]
    times = arrival_times(args, n, rng)
    trace = []
    for k, ((i, steps), t) in enumerate(zip(picks, times)):
        v = source[i]
        row = {"rid": f"{args.rid_prefix}{k:06d}", "arrival_s": round(float(t), 6),
               "prompt_tokens": int(v["prompt_tokens"]), "block_steps": steps, "source_id": i}
        for key in ("dataset", "class"):
            if key in v:
                row[key] = v[key]
        trace.append(row)
    if dropped:
        print(f"bench_synthetic: {dropped} of {len(ids)} source requests are longer than --max-model-len and were "
              "left out")
    return trace


def read_trace(path: str) -> list[dict]:
    rows = [json.loads(x) for x in open(path) if x.strip()]
    for k, r in enumerate(rows):
        r.setdefault("rid", f"syn-{k:06d}")
        if "block_steps" not in r or "prompt_tokens" not in r or "arrival_s" not in r:
            raise SystemExit(f"{path} line {k + 1}: a request needs arrival_s, prompt_tokens and block_steps")
    return sorted(rows, key=lambda r: float(r["arrival_s"]))


def prompt_ids(rid: str, n: int, low: int, high: int, seed: int) -> list[int]:
    rng = random.Random(f"{seed}:{rid}")
    return [rng.randrange(low, high) for _ in range(int(n))]


async def wait_ready(session, base: str, timeout: float) -> None:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            async with session.get(f"{base}/health") as resp:
                if resp.status == 200:
                    return
        except Exception:  # noqa: BLE001
            pass
        await asyncio.sleep(2.0)
    raise SystemExit(f"the server at {base} was not ready within {timeout:.0f} s")


async def run_trace(args, trace: list[dict]) -> list[dict]:
    import aiohttp

    base = args.base_url or f"http://{args.host}:{args.port}"
    low, high = (int(x) for x in args.token_range.split(","))
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    limit = asyncio.Semaphore(args.max_concurrency) if args.max_concurrency else None
    results: list[dict] = []
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        await wait_ready(session, base, args.ready_timeout)
        start = time.monotonic()

        async def one(r):
            delay = float(r["arrival_s"]) - (time.monotonic() - start)
            if delay > 0:
                await asyncio.sleep(delay)
            body = {"input_ids": prompt_ids(r["rid"], r["prompt_tokens"], low, high, args.seed),
                    "block_steps": [int(s) for s in r["block_steps"]], "ignore_eos": True, "temperature": 0,
                    "max_tokens": planned_new_tokens(r["prompt_tokens"], len(r["block_steps"]), args.block_length)}
            out = dict(r)
            if limit is not None:
                await limit.acquire()
            sent = time.monotonic() - start
            out["send_s"] = round(sent, 6)
            try:
                headers = {"x-request-id": r["rid"]}
                async with session.post(f"{base}/v1/completions", json=body, headers=headers) as resp:
                    payload = await resp.json(content_type=None)
                    out["status"] = resp.status
                    if resp.status != 200 or "error" in payload:
                        out["ok"], out["error"] = False, str(payload.get("error", payload))[:500]
                    else:
                        out["ok"] = True
                        out["finish_reason"] = (payload.get("choices") or [{}])[0].get("finish_reason")
            except Exception as exc:  # noqa: BLE001
                out["ok"], out["error"] = False, repr(exc)[:500]
            finally:
                if limit is not None:
                    limit.release()
            out["latency_s"] = round(time.monotonic() - start - float(r["arrival_s"]), 6)
            results.append(out)

        await asyncio.gather(*(one(r) for r in trace))
    return sorted(results, key=lambda r: float(r["arrival_s"]))


def merge_server_stats(rows: list[dict], path: str, wait_s: float = 30.0) -> int:
    """Add the server's statistics (``--request-stats-file``) to each request; returns how many matched."""
    by_rid = {}
    deadline = time.monotonic() + wait_s
    want = {r["rid"] for r in rows if r.get("ok")}
    while True:
        if os.path.exists(path):
            by_rid = {}
            for x in open(path):
                if x.strip():
                    s = json.loads(x)
                    by_rid[s["rid"]] = s
        if want <= set(by_rid) or time.monotonic() > deadline:
            break
        time.sleep(1.0)
    matched = 0
    for r in rows:
        s = by_rid.get(r["rid"])
        if s is None:
            continue
        matched += 1
        r["planned_block_steps"] = r.pop("block_steps")
        for key in ("prompt_tokens", "completion_tokens", "blocks", "block_steps", "plan_followed", "block_end_s",
                    "first_plan_s", "end_s", "finish_reason"):
            if key in s:
                r[key if key != "prompt_tokens" else "server_prompt_tokens"] = s[key]
    return matched


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("ok")]
    lat = sorted(r["latency_s"] for r in ok)
    pct = lambda q: lat[min(len(lat) - 1, int(math.ceil(q * len(lat))) - 1)] if lat else float("nan")
    followed = [r for r in ok if r.get("plan_followed") is not None]
    steps = [s for r in ok for s in (r.get("block_steps") if "plan_followed" in r else []) or []]
    return {"requests": len(rows), "ok": len(ok),
            "plan_followed": f"{sum(1 for r in followed if r['plan_followed'])} / {len(followed)}",
            "mean_latency_s": round(sum(lat) / len(lat), 3) if lat else None,
            "p90_latency_s": pct(0.9) if lat else None,
            "blocks": len(steps), "mean_forwards_per_block": round(sum(steps) / len(steps), 3) if steps else None}


def prepare_model(repo: str, model_dir: str) -> None:
    """A model directory without weights: config, tokenizer, code and safetensors index, and ``weights_manifest.json``
    ({"tensors": {name: [dtype, shape, file]}}) from the hub's safetensors metadata (headers only)."""
    from huggingface_hub import HfApi, get_safetensors_metadata, hf_hub_download

    out = Path(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = HfApi().list_repo_files(repo)
    for name in files:
        if not name.endswith((".safetensors", ".bin", ".pt", ".gguf")):
            hf_hub_download(repo, name, local_dir=str(out))
    meta = get_safetensors_metadata(repo)
    tensors = {name: [info.dtype, list(info.shape), shard] for shard, fm in meta.files_metadata.items()
               for name, info in fm.tensors.items()}
    json.dump({"repo": repo, "tensors": tensors}, open(out / "weights_manifest.json", "w"))
    params = sum(math.prod(v[1]) for v in tensors.values())
    print(f"{out}: {len(tensors)} tensors, {params / 1e9:.1f} B parameters, no weights; serve it with "
          f"--model {out} --random-weights --random-weights-manifest {out / 'weights_manifest.json'}")


def bench_synthetic(args) -> None:
    if args.prepare_model:
        if not args.model_dir:
            raise SystemExit("--prepare-model needs --model-dir")
        prepare_model(args.prepare_model, args.model_dir)
        return
    trace = read_trace(args.trace) if args.trace else make_trace(args)
    if args.write_trace:
        with open(args.write_trace, "w") as f:
            for r in trace:
                f.write(json.dumps(r) + "\n")
    if args.write_oracle:                               # the plan as the oracle policy's table (--policy-oracle)
        json.dump({r["rid"]: [int(s) for s in r["block_steps"]] for r in trace}, open(args.write_oracle, "w"))
    blocks = sum(len(r["block_steps"]) for r in trace)
    print(f"bench_synthetic: {len(trace)} requests, {blocks} blocks, {sum(sum(r['block_steps']) for r in trace)} block "
          f"forwards, prompts {sum(int(r['prompt_tokens']) for r in trace)} tokens, last arrival "
          f"{max(float(r['arrival_s']) for r in trace):.1f} s")
    if args.dry_run:
        return
    from fluxserve.cli.bench import _set_ulimit

    _set_ulimit()                                       # a burst opens a connection per request
    rows = asyncio.run(run_trace(args, trace))
    if args.server_stats:
        matched = merge_server_stats(rows, args.server_stats)
        print(f"bench_synthetic: server statistics for {matched} of {len(rows)} requests ({args.server_stats})")
    if args.out:
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(json.dumps(summarize(rows)))
    failed = [r for r in rows if not r.get("ok")]
    if failed:
        print(f"bench_synthetic: {len(failed)} requests failed, the first: {failed[0].get('error')}", file=sys.stderr)


def add_bench_synthetic_subparser(subparsers) -> None:
    p = subparsers.add_parser("bench_synthetic", help="Synthetic-trace benchmark with forced block plans (LLaDA2.0).")
    p.add_argument("--prepare-model", default=None, metavar="REPO",
                   help="Write a model directory without weights for --random-weights (needs --model-dir) and exit.")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--trace", default=None, help="A trace file (JSONL); otherwise one is drawn from --source.")
    p.add_argument("--source", default="short",
                   help="short, mix (the repository's traced plans at --block-length: short at 32 and 64, mix at "
                   "64) or a JSON file {id: {prompt_tokens, block_steps}}.")
    p.add_argument("--num-requests", type=int, default=None)
    p.add_argument("--arrival", choices=("poisson", "burst", "file"), default="poisson")
    p.add_argument("--rate", type=float, default=None, help="Requests per second (--arrival poisson).")
    p.add_argument("--arrival-file", default=None, help="Arrival times in seconds (.npy or a JSON list).")
    p.add_argument("--max-blocks", type=int, default=None, help="Keep at most this many blocks of a request's plan.")
    p.add_argument("--max-model-len", type=int, default=32768,
                   help="Leave out source requests whose prompt and planned completion exceed this.")
    p.add_argument("--block-length", type=int, default=32,
                   help="The server's block length (LLaDA2.x's default, 32); the plans must be traced at it.")
    p.add_argument("--token-range", default="1000,150000", help="Random prompt token ids are drawn from [lo, hi).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rid-prefix", default="syn-")
    p.add_argument("--write-trace", default=None, help="Write the trace that is sent (JSONL).")
    p.add_argument("--write-oracle", default=None,
                   help="Write the trace's plans as {rid: block_steps} for fluxserve launch --request-policy oracle "
                   "--policy-oracle (the scheduler then knows each request's true work).")
    p.add_argument("--dry-run", action="store_true", help="Build (and write) the trace only.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--base-url", default=None)
    p.add_argument("--ready-timeout", type=float, default=1800.0)
    p.add_argument("--timeout", type=float, default=6 * 3600.0, help="Seconds a request may take.")
    p.add_argument("--max-concurrency", type=int, default=None)
    p.add_argument("--server-stats", default=None, help="The server's --request-stats-file, merged into --out.")
    p.add_argument("--out", default=None, help="Per-request results (JSONL).")
