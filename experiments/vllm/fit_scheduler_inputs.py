"""The request scheduler's time inputs from one capacity run (measure_capacity.py): C, δ, the prefill cost a,b and the
context cost B.

    python experiments/vllm/fit_scheduler_inputs.py <run dir> --bf <B_f> --block <L> [--min-tokens 1000]

The run directory holds cap.jsonl (the burst's requests, online_client.py's lines), plan_timing.jsonl (the server's
FLUX_PLAN_TIMING records) and phases.json (the record ranges of the burst and of the prefill ladder).

C      capacity, requests per second: a burst of prompts all sent at t = 0 under FCFS; the completion rate of its
       first 90%, 0.9 n / t_90 (the last requests' serial decode sets the makespan, not the server's rate).
δ      ms per row-forward: over the burst's plans whose decode rows fill the forward (B_f rows) and that carry no
       prefill, the plans' time divided by their row-forwards. A plan's time is the time from its start to the next
       plan's start (the whole cycle: planning, the forwards, the results); `delta_exec_ms` takes the executor's
       time alone and `delta_all_full_ms` the full plans with a prefill too.
a, b   prefill cost: T(prompt) = a·N + b·N²/2000 ms for a prompt of N tokens on an empty cache, the policy's
       a·n + b·n·(p + n/2)/1000 summed over a prompt's chunks. Non-negative least squares over prompts of graded
       lengths sent one at a time. A prompt's time is taken from the plan timing: from the start of its first prefill
       plan to the end of its first decode plan (the prefill is launched asynchronously, so its device time ends
       inside the plan that waits for it), less that decode plan's own time (the median of the request's next decode
       plans, per forward). The ladder's first prompt is left out, and so are prompts under --min-tokens (1,000): an
       eager prefill has about 10 ms of host time whatever its length, which the form has no term for and which
       would bend the fit of the short prompts (the full range gave b = 0 on Nemotron-8B, 1,000 tokens and more the
       shipped values within 6%).
       The form's two terms are nearly collinear over a model's window, so a and b are a pair: two runs of one
       server gave the same T(N) within 2% with b ten times apart. Use them together, and do not read b alone.
B      context cost, ms per row-forward per 1,000 context tokens, measured as it is defined: B_f requests with
       prompts of one length decode together, for a few lengths. Over each length's decode plans after its last
       prefill that hold at least half of B_f rows, a plan's time is fitted by least squares as
       forwards·f + row-forwards·(r + B·k/1000), with k the rows' context (the prompt plus half the output): f a
       forward's cost whatever its rows, r a row-forward's, B the context cost (`context_fit`). Long prompts are
       prefilled over many plans, in which the first rows finish, so few of their plans are full: the fit takes the
       rows as they are. Where at least three lengths have five full plans without a prefill, `context_points` holds
       their ms a row-forward ([context tokens, ms, plans]) and `context_cost_full_plans` its slope, a check.
       `context_cost_from_b` is L·b, a block's L queries over 1,000 keys, the earlier derivation: it inherits b's
       indeterminacy.
The fit also reports, as a diagnostic that no flag takes, how one row's decode forward grows with its context in
the ladder (`one_row_forward_ms`: [ms at no context, ms per 1,000 context tokens]): a forward of one row, not of a
full batch.
All of them are times: they belong to the GPU and the engine setting of the run."""
import argparse
import json
import os
import statistics
import sys
from itertools import pairwise

import numpy as np
from scipy.optimize import nnls


def read_jsonl(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def capacity(rows: list, share: float = 0.9) -> dict:
    """0.9 n / t_90 over a burst at t = 0; every request must have completed."""
    failed = [r for r in rows if not r.get("ok")]
    if failed:
        raise SystemExit(f"the burst has {len(failed)} failed request(s): {failed[0].get('error')}")
    ends = sorted(r["send_s"] + r["latency_s"] for r in rows)
    k = int(round(share * len(ends)))
    tokens = [r["out_tokens"] or 0 for r in rows]
    return {"capacity_rps": round(k / ends[k - 1], 3), "requests": len(ends), "t90_s": round(ends[k - 1], 1),
            "makespan_s": round(ends[-1], 1), "mean_out_tokens": round(sum(tokens) / len(tokens), 1)}


def delta(records: list, bf: int) -> dict:
    """ms per row-forward over the full decode plans; ``records``: the burst's, in order."""
    def rate(chosen: list, key: str) -> float | None:
        work = sum(r["work"] for r, _ in chosen)
        return round(sum(r["exec_ms"] if key == "exec" else cycle for r, cycle in chosen) / work, 3) if work else None

    cycles = [(r, (nxt["t"] - r["t"]) * 1000.0) for r, nxt in pairwise(records)]
    decoding = [(r, c) for r, c in cycles if r["work"] > 0]
    full = [(r, c) for r, c in decoding if r["rows"] - r["prefill"] == bf]
    pure = [(r, c) for r, c in full if r["prefill"] == 0]
    work = sum(r["work"] for r, _ in decoding)
    return {"delta_ms": rate(pure, "cycle"), "delta_exec_ms": rate(pure, "exec"),
            "delta_all_full_ms": rate(full, "cycle"), "full_plans": len(full), "full_plans_without_prefill": len(pure),
            "decode_plans": len(decoding),
            "share_of_row_forwards_in_full_plans": round(sum(r["work"] for r, _ in full) / work, 3) if work else None}


def context_cost(records: list, phases: dict, bf: int, out_tokens: int) -> dict:
    """B from the context phases ({prompt length: [first record, last record)}): the joint fit of the decode plans'
    time on their forwards, their row-forwards and their row-forwards times the context, and as a check the slope of
    the full plans' ms a row-forward over the context."""
    design, times, points, used = [], [], [], {}
    for name, (first, last) in phases.items():
        part = records[first:last]
        context = (sum(n for r in part for n, _ in r.get("prefill_rows", [])) / bf + out_tokens / 2) / 1000.0
        after = max((i for i, r in enumerate(part) if r["prefill"] > 0), default=-1) + 1
        plans = [(r, (nxt["t"] - r["t"]) * 1000.0) for r, nxt in pairwise(part[after:])
                 if r["work"] > 0 and r["rows"] >= bf / 2]
        design += [[r["steps"], r["work"], r["work"] * context] for r, _ in plans]
        times += [cycle for _, cycle in plans]
        used[name] = len(plans)
        d = delta(part, bf)
        if d["delta_ms"] is not None and d["full_plans_without_prefill"] >= 5:
            points.append([round(context * 1000), d["delta_ms"], d["full_plans_without_prefill"]])
    points.sort()
    result = {"context_cost": None, "context_points": points}
    if len(times) >= 20 and sum(1 for n in used.values() if n >= 5) >= 3:
        x, y = np.array(design, dtype=float), np.array(times, dtype=float)
        (forward, row, slope), *_ = np.linalg.lstsq(x, y, rcond=None)
        fit = x @ np.array([forward, row, slope])
        result.update(context_cost=round(max(float(slope), 0.0), 5), context_fit={
            "forward_ms": round(float(forward), 3), "row_forward_ms": round(float(row), 4), "plans": used,
            "r2": round(1.0 - float(((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4),
            "median_error": round(float(np.median(np.abs(fit - y) / y)), 4)})
    if len(points) >= 3:
        k = np.array([p[0] for p in points], dtype=float) / 1000.0
        (_, slope), *_ = np.linalg.lstsq(np.stack([np.ones(len(k)), k], axis=1),
                                         np.array([p[1] for p in points], dtype=float), rcond=None)
        result["context_cost_full_plans"] = round(float(slope), 5)
    return result


def ladder_prompts(records: list) -> list:
    """(N tokens, T ms, ms of one decode forward) per prompt of the ladder, sent one at a time: a prefill record
    whose first row starts at 0 opens a prompt, later prefill records are its further chunks, then its decode
    records."""
    prompts, current = [], None
    for r in records:
        rows = r.get("prefill_rows")
        if rows:
            if rows[0][1] == 0:
                current = {"t0": r["t"], "tokens": 0, "decode": []}
                prompts.append(current)
            if current is not None:
                current["tokens"] += sum(n for n, _ in rows)
        elif current is not None and r["work"] > 0:
            current["decode"].append(r)
    out = []
    for p in prompts:
        first, later = p["decode"][:1], [d for d in p["decode"][1:6] if d["steps"] > 0]
        if not first or len(later) < 2 or not first[0]["steps"]:
            continue
        forward = statistics.median(d["exec_ms"] / d["steps"] for d in later)
        total = (first[0]["t"] - p["t0"]) * 1000.0 + first[0]["exec_ms"]
        out.append((p["tokens"], total - forward * first[0]["steps"], forward))
    return out


def row_context(points: list) -> list:
    """[ms of one row's decode forward at no context, ms more per 1,000 context tokens], a line through the ladder."""
    n = np.array([p[0] for p in points[1:]], dtype=float)
    y = np.array([p[2] for p in points[1:]], dtype=float)
    (base, slope), *_ = np.linalg.lstsq(np.stack([np.ones(len(n)), n / 1000.0], axis=1), y, rcond=None)
    return [round(float(base), 3), round(float(slope), 4)]


def prefill_cost(points: list, min_tokens: int = 1000) -> dict:
    """Non-negative least squares of T = a·N + b·N²/2000 over (N, T ms), without the first prompt and the prompts
    under ``min_tokens``."""
    points = [p for p in points[1:] if p[0] >= min_tokens]
    if len(points) < 6:
        raise SystemExit(f"the ladder gave {len(points)} usable prompts of {min_tokens} tokens or more")
    n = np.array([p[0] for p in points], dtype=float)
    t = np.array([p[1] for p in points], dtype=float)
    (a, b), _ = nnls(np.stack([n, n * n / 2000.0], axis=1), t)
    fit = a * n + b * n * n / 2000.0
    r2 = 1.0 - float(((t - fit) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return {"prefill_cost": f"{a:.6f},{b:.6f}", "a": round(float(a), 6), "b": round(float(b), 6), "prompts": len(points),
            "min_tokens": min_tokens, "tokens_min": int(n.min()), "tokens_max": int(n.max()), "r2": round(r2, 4),
            "median_error": round(float(np.median(np.abs(fit - t) / t)), 4),
            "points": [[int(x), round(float(y), 2)] for x, y in zip(n, t, strict=True)]}


def fit(run: str, bf: int, block: int, min_tokens: int = 1000) -> dict:
    records = read_jsonl(os.path.join(run, "plan_timing.jsonl"))
    with open(os.path.join(run, "phases.json"), encoding="utf-8") as f:
        phases = json.load(f)
    burst = records[phases["burst"][0]:phases["burst"][1]]
    ladder = records[phases["ladder"][0]:phases["ladder"][1]]
    result = {"bf": bf, "block": block, **capacity(read_jsonl(os.path.join(run, "cap.jsonl"))), **delta(burst, bf)}
    prompts = ladder_prompts(ladder)
    cost = prefill_cost(prompts, min_tokens)
    result.update(cost)
    result["context_cost_from_b"] = round(block * cost["b"], 5)
    result.update(context_cost(records, phases.get("context", {}), bf, phases.get("context_out_tokens", 0)))
    result["one_row_forward_ms"] = row_context(prompts)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--bf", type=int, required=True, help="the forward's rows, B_f")
    ap.add_argument("--block", type=int, required=True, help="the block's (canvas's) tokens, L")
    ap.add_argument("--min-tokens", type=int, default=1000, help="the shortest ladder prompt the prefill fit takes")
    args = ap.parse_args()
    result = fit(args.run, args.bf, args.block, args.min_tokens)
    with open(os.path.join(args.run, "inputs.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    shown = {k: v for k, v in result.items() if k != "points"}
    print(json.dumps(shown, indent=1))
    print(f"\n--policy-boost-step-ms {result['delta_ms']} --policy-prefill-cost {result['prefill_cost']} "
          f"--policy-context-cost {result['context_cost']}    (C = {result['capacity_rps']} req/s on the burst's "
          "prompts)", file=sys.stderr)


if __name__ == "__main__":
    main()
