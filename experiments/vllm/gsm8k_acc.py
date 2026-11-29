"""GSM8K accuracy of a running server (FluxServe or vLLM, OpenAI chat API): the test set's 1,319 prompts of
data/gsm8k.jsonl against m0/gsm8k_test_answers.json, graded as m4/report_sched.py grades the campaign's runs (the last
\\boxed{}, else the last number, against the number after "####"; a text with "</think>" is graded after its last one).

    python experiments/vllm/gsm8k_acc.py --url http://127.0.0.1:8001 --out <dir>/gsm8k_acc.json \
        [--concurrency 32] [--limit N] [--extra '{"chat_template_kwargs": {"enable_thinking": false}}']

Writes the summary (accuracy, counts, wall time, output tokens) to --out and one record per prompt to <out>.jsonl.
Requests carry the prompt's messages and max_tokens, no temperature (vLLM refuses Diffusion-Gemma requests that set
one other than 1.0; FluxServe's Diffusion-Gemma sampler runs its own schedule)."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "m4"))
import report_sched as rs  # noqa: E402  (extract, norm)


def strip_thinking(text: str) -> str:
    text = text or ""
    return text.rsplit("</think>", 1)[1] if "</think>" in text else text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default="google/diffusiongemma-26B-A4B-it")
    ap.add_argument("--prompts", default=os.path.join(ROOT, "data", "gsm8k.jsonl"))
    ap.add_argument("--answers", default=os.path.join(ROOT, "experiments", "m0", "gsm8k_test_answers.json"))
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--extra", default="{}", help="JSON merged into every request body")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prompts = [json.loads(line) for line in open(args.prompts)]
    gold = json.load(open(args.answers))
    if len(prompts) != len(gold):
        raise SystemExit(f"{len(prompts)} prompts against {len(gold)} answers")
    if args.limit:
        prompts, gold = prompts[: args.limit], gold[: args.limit]
    extra = json.loads(args.extra)
    url = args.url.rstrip("/") + "/v1/chat/completions"
    session = requests.Session()

    def ask(i):
        p = prompts[i]
        body = {"model": args.model, "messages": p["messages"], "max_tokens": int(p.get("max_tokens", 2048)), **extra}
        t0 = time.time()
        try:
            r = session.post(url, json=body, timeout=args.timeout)
            r.raise_for_status()
            j = r.json()
            text = j["choices"][0]["message"].get("content") or ""
            tokens = int((j.get("usage") or {}).get("completion_tokens") or 0)
            error = None
        except Exception as exc:  # noqa: BLE001 - a failed request is counted, not fatal
            text, tokens, error = "", 0, f"{type(exc).__name__}: {exc}"
        pred = rs.extract(strip_thinking(text))
        ref = rs.norm(gold[i].split("####")[-1].strip())
        return {"i": i, "task_id": p.get("metadata", {}).get("task_id", f"gsm8k/{i}"), "correct": pred is not None
                and pred == ref, "pred": pred, "ref": ref, "tokens": tokens, "latency_s": round(time.time() - t0, 3),
                "error": error, "text": text}

    start = time.time()
    with cf.ThreadPoolExecutor(max(1, args.concurrency)) as ex:
        records = sorted(ex.map(ask, range(len(prompts))), key=lambda r: r["i"])
    wall = time.time() - start
    correct = sum(r["correct"] for r in records)
    failed = sum(r["error"] is not None for r in records)
    summary = {"url": url, "n": len(records), "correct": correct, "accuracy": round(correct / max(1, len(records)), 4),
               "failed": failed, "wall_s": round(wall, 1), "mean_output_tokens": round(
                   sum(r["tokens"] for r in records) / max(1, len(records)), 1), "concurrency": args.concurrency,
               "extra": extra}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.splitext(args.out)[0] + ".jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summary))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
