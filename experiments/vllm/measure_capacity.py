"""One capacity run of a FluxServe config, for the request scheduler's time inputs (fit_scheduler_inputs.py):

    python experiments/vllm/measure_capacity.py --config flux_fcfs_nemotron --model <repo> --bf 32 --block 32 \
        --out <run dir> [--thinking] [--ladder "64 128 ..."] [--data <pool.jsonl> --burst-seed 1]

It starts configs/<config>.sh (the engine the scheduler will run on, without a request policy: FCFS, with the
scheduler's R and B_f in the environment) with FLUX_PLAN_TIMING, and sends four phases:
  warm-up   64 GSM8K prompts at once, discarded (kernels compile at their first sizes);
  burst     --burst GSM8K prompts (default 1,000) all at t = 0 through tools/sched/online_client.py: C and δ;
  ladder    prompts of graded lengths, one at a time, a few output tokens each: the prefill cost;
  context   for each of a few prompt lengths, B_f prompts of that length at once, decoding together: the context
            cost.
Then it stops the server and fits. The run directory gets cap.jsonl, plan_timing.jsonl, phases.json (each phase's
range of plan timing records), ladder.jsonl, server.log and inputs.json.

The prompts are the repository's data/gsm8k.jsonl (--data: another workload's pool for the burst, whose C and δ are
then that workload's; experiments/data/ holds the chat, reasoning and mixed pools); a ladder prompt is GSM8K questions
joined up to its length (about 4.2 characters a token: the fit reads the token counts the server reports). The burst
takes the first --burst prompts of the pool's permutation of --burst-seed, the warm-up 64 of the next seed's."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fit_scheduler_inputs import fit

THINK = {"chat_template_kwargs": {"enable_thinking": True}}


def gsm8k() -> list:
    with open(os.path.join(REPO, "data", "gsm8k.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_burst(path: str, thinking: bool, max_tokens: int) -> None:
    """GSM8K in online_client.py's format; a row's ``session`` fields go into the request body as they are."""
    with open(path, "w", encoding="utf-8") as f:
        for i, row in enumerate(gsm8k()):
            out = {"messages": row["messages"], "max_tokens": max_tokens,
                   "metadata": {"task_id": f"gsm8k/{i}", "dataset": "gsm8k"}}
            if thinking:
                out["session"] = THINK
            f.write(json.dumps(out) + "\n")


def ladder_texts(lengths: list, repeats: int) -> list:
    """(target tokens, text) per ladder prompt: GSM8K questions joined, a different stretch of them per prompt."""
    questions = [row["messages"][-1]["content"] for row in gsm8k()]
    texts, at = [], 0
    for _ in range(repeats):
        for tokens in lengths:
            chars, parts, size = int(tokens * 4.2), [], 0
            while size < chars:
                parts.append(questions[at % len(questions)])
                size += len(parts[-1]) + 2
                at += 1
            texts.append((tokens, "\n\n".join(parts)[:chars]))
    return texts


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def post(port: int, body: dict) -> dict:
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as r:
        return json.load(r)


def records(path: str) -> int:
    """The plan timing records written so far (the server flushes them when it goes idle)."""
    time.sleep(4)
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def client(args, data: str, limit: int, seed: int, out: str) -> None:
    subprocess.run([sys.executable, os.path.join(REPO, "tools", "sched", "online_client.py"), "--data", data,
                    "--port", str(args.port), "--rate", "inf", "--limit", str(limit), "--seed", str(seed),
                    "--max-tokens", str(args.max_tokens), "--model", args.model, "--out", out]
                   + (["--request-seeds"] if args.request_seeds else []), check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="configs/<config>.sh")
    ap.add_argument("--model", required=True, help="the checkpoint the config serves")
    ap.add_argument("--bf", type=int, required=True, help="the forward's rows, B_f (as the config runs)")
    ap.add_argument("--block", type=int, required=True, help="the block's (canvas's) tokens")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8001")))
    ap.add_argument("--burst", type=int, default=1000)
    ap.add_argument("--data", help="the burst's prompts instead of GSM8K: a workload's pool in online_client.py's "
                    "format ({messages, max_tokens, metadata: {task_id, dataset}} a line). C belongs to the workload")
    ap.add_argument("--burst-seed", type=int, default=0,
                    help="the seed of the burst's permutation of the prompts (online_client.py --seed)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--request-seeds", action="store_true",
                    help="each request carries its own seed (online_client.py --request-seeds; Diffusion-Gemma's main runs)")
    ap.add_argument("--thinking", action="store_true", help="the burst's requests think (Diffusion-Gemma's sweeps)")
    ap.add_argument("--ladder", default="1000 1500 2000 3000 4000 5000 6000 7000 7600",
                    help="the ladder's prompt lengths in tokens (about; within the config's --max-model-len; the fit "
                    "takes 1,000 tokens and more)")
    ap.add_argument("--ladder-repeats", type=int, default=3)
    ap.add_argument("--ladder-tokens", type=int, default=0, help="a ladder request's output tokens (default 2 blocks)")
    ap.add_argument("--context", default="1000 2500 4000 5500 7000",
                    help="the context phase's prompt lengths in tokens (about); B_f prompts of each at once")
    ap.add_argument("--context-tokens", type=int, default=0,
                    help="a context request's output tokens (default 8 blocks: enough full decode plans)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    timing = os.path.join(args.out, "plan_timing.jsonl")
    burst = args.data or os.path.join(args.out, "burst_prompts.jsonl")
    if not args.data:
        write_burst(burst, args.thinking, args.max_tokens)
    env = dict(os.environ, PORT=str(args.port), FLUX_PLAN_TIMING=timing)
    with open(os.path.join(args.out, "server.log"), "w", encoding="utf-8") as log:
        server = subprocess.Popen(["bash", os.path.join(HERE, "configs", args.config + ".sh")], env=env, stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
    try:
        start = time.time()
        while not healthy(args.port):
            if server.poll() is not None:
                sys.exit(f"the server died: see {args.out}/server.log")
            if time.time() - start > 1800:
                sys.exit("the server did not come up in 30 minutes")
            time.sleep(5)
        phases = {}
        client(args, burst, 64, args.burst_seed + 1, os.path.join(args.out, "warmup.jsonl"))
        first = records(timing)
        client(args, burst, args.burst, args.burst_seed, os.path.join(args.out, "cap.jsonl"))
        last = records(timing)
        phases["burst"] = [first, last]
        ladder_tokens = args.ladder_tokens or 2 * args.block
        with open(os.path.join(args.out, "ladder.jsonl"), "w", encoding="utf-8") as f:
            for target, text in ladder_texts([int(x) for x in args.ladder.split()], args.ladder_repeats):
                t0 = time.perf_counter()
                reply = post(args.port, {"model": args.model, "max_tokens": ladder_tokens, "temperature": 0,
                                         "messages": [{"role": "user", "content": text}]})
                f.write(json.dumps({"target_tokens": target, "latency_s": round(time.perf_counter() - t0, 4),
                                    "usage": reply.get("usage")}) + "\n")
                time.sleep(0.3)                     # the server idle between two prompts
        last, mark = records(timing), last
        phases["ladder"] = [mark, last]
        phases["context"], phases["context_out_tokens"] = {}, args.context_tokens or 8 * args.block
        lengths = [int(x) for x in args.context.split()]
        texts = ladder_texts(lengths, args.bf)        # bf different texts a length
        for length in lengths:
            bodies = [{"model": args.model, "max_tokens": phases["context_out_tokens"], "temperature": 0,
                       "messages": [{"role": "user", "content": text}]} for target, text in texts if target == length]
            with ThreadPoolExecutor(len(bodies)) as pool:
                list(pool.map(lambda body: post(args.port, body), bodies))
            mark, last = last, records(timing)
            phases["context"][str(length)] = [mark, last]
        with open(os.path.join(args.out, "phases.json"), "w", encoding="utf-8") as f:
            json.dump(phases, f)
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
    result = fit(args.out, args.bf, args.block)
    with open(os.path.join(args.out, "inputs.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "points"}, indent=1))


if __name__ == "__main__":
    main()
