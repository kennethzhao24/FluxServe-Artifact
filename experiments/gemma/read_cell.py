"""The reader of Diffusion-Gemma's main runs: one RTX PRO 6000 (experiments/gemma/arm.sbatch's outputs) or a data-parallel
deployment of B200s (experiments/gemma/dp_arm.sbatch's):

    python experiments/gemma/read_cell.py <workload> <arm output dir> [...] [--slo-ref 0.280475 | --light <light.jsonl>]

per schedule and arm: the requests, how many completed, failed and were censored; the mean, P50, P90 and P99 latency
of the measured requests (the first 10% of the arrivals left out, as the main experiments' readers); the SLO
attainment at s = 5 and 10 (a request meets it when its latency per output block of 256 is within s x the light load's
median latency per block, --slo-ref; one that did not complete is a miss); then FCFS / arm and arm / FS of the mean
and the P90. A directory is [dp<g>_]<workload>_<arm>_<job> (<workload>_dwsbs_<job> reads as dws; fsnm is FS without the
cross-GPU moves); the last directory given for an arm wins. --light takes the SLO's reference from a light run instead
(dp_arm.sbatch's light.jsonl: the median latency per block of its measured requests). For a data-parallel run the
front's moves per schedule (dp_stats.jsonl) follow the table. Read finished runs
only."""
import argparse
import glob
import json
import math
import os
import re

import numpy as np

ORDER = ("sglang", "fcfs", "dws", "mlfq", "lo", "fsnm", "fs", "oracle", "cap")
SCHEDS = ("bgpt_w2_L0.5cW", "bgpt_w1_L1.5cW", "pois_L0.9cW", "pois_L1.0cW", "pois_L1.1cW", "pois_L1.25cW",
          "pois_L1.5cW", "pois_L1.75cW", "pois_L2.0cW", "pois_L0.2cW")


def rows_of(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    rows = [r for r in rows if "task_id" in r and "arrival_s" in r]
    return sorted(rows, key=lambda r: r["arrival_s"])


def stats(rows, ref, full=None, s_full=5.0, block=256):
    n = len(rows)
    meas = rows[int(math.ceil(0.1 * n)):]
    ok = [r for r in meas if r.get("ok")]
    lat = np.array([r["latency_s"] for r in ok], float)
    per_block = np.array([r["latency_s"] / max(1, math.ceil((r.get("out_tokens") or 0) / block)) if r.get("ok")
                          else np.inf for r in meas], float)
    return {"n": n, "ok": sum(1 for r in rows if r.get("ok")), "censored": sum(1 for r in rows if r.get("censored")),
            "failed": sum(1 for r in rows if not r.get("ok") and not r.get("censored")),
            "mean": lat.mean() if len(lat) else float("nan"),
            "p50": np.percentile(lat, 50) if len(lat) else float("nan"),
            "p90": np.percentile(lat, 90) if len(lat) else float("nan"),
            "p99": np.percentile(lat, 99) if len(lat) else float("nan"),
            "slo5": float((per_block <= 5 * ref).mean()) if len(per_block) else float("nan"),
            "slo10": float((per_block <= 10 * ref).mean()) if len(per_block) else float("nan"),
            "slofb": float((per_block <= s_full * full).mean()) if full and len(per_block) else float("nan"),
            "out": float(np.mean([r["out_tokens"] for r in ok if r.get("out_tokens")])) if ok else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workload")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--slo-ref", type=float, default=0.280475, help="s a block (experiments/m8/main/slo_ref_main.json g_main)")
    ap.add_argument("--light", help="a light run's records: the SLO's reference is their median latency per block")
    ap.add_argument("--full-block", type=float, help="the time of a block at a full batch (s): the last column is "
                    "the share of requests whose latency per block is within --full-block-s times it (the paper's SLO)")
    ap.add_argument("--full-block-s", type=float, default=5.0)
    ap.add_argument("--block-tokens", type=int, default=256,
                    help="output tokens a block: 256 (Diffusion-Gemma's canvas) or 32 (Nemotron's blocks)")
    args = ap.parse_args()
    if args.light:
        rows = rows_of(args.light)
        meas = [r for r in rows[int(math.ceil(0.1 * len(rows))):] if r.get("ok")]
        args.slo_ref = float(np.median([r["latency_s"] / max(1, math.ceil((r.get("out_tokens") or 0) / args.block_tokens))
                                        for r in meas]))
        print(f"SLO reference {args.slo_ref:.4f} s a block: the median of {len(meas)} requests of {args.light}")
    arms = {}
    for d in args.dirs:
        m = re.match(rf"(?:dp\d+_)?{args.workload}_(\w+?)_(\d+|local)$", os.path.basename(d.rstrip("/")))
        if m:   # dwsbs: the block-synchronous DWS's runs of 2026-11-20, submitted under that name (now ARM=dws)
            arms[{"dwsbs": "dws"}.get(m.group(1), m.group(1))] = d
    table = {}
    for arm, d in arms.items():
        for f in glob.glob(os.path.join(d, "*.jsonl")):
            s = os.path.basename(f)[:-6]
            if s in SCHEDS:
                table[(arm, s)] = stats(rows_of(f), args.slo_ref, args.full_block, args.full_block_s, args.block_tokens)
    for s in SCHEDS:
        present = [a for a in ORDER if (a, s) in table]
        if not present:
            continue
        print(f"\n== {args.workload} {s}")
        print(f"{'arm':8s} {'n':>5s} {'ok':>5s} {'cens':>5s} {'fail':>5s} {'mean':>7s} {'p50':>7s} {'p90':>7s} "
              f"{'p99':>7s} {'slo5':>6s} {'slo10':>6s} {'out':>6s} {'FC/arm':>7s} {'arm/FS':>7s} {'p90 FC/arm':>10s}"
              + (f" {'slo_fb':>7s}" if args.full_block else ""))
        fc, fs = table.get(("fcfs", s)), table.get(("fs", s))
        for a in present:
            t = table[(a, s)]
            r1 = fc["mean"] / t["mean"] if fc else float("nan")
            r2 = t["mean"] / fs["mean"] if fs else float("nan")
            r3 = fc["p90"] / t["p90"] if fc else float("nan")
            print(f"{a:8s} {t['n']:5d} {t['ok']:5d} {t['censored']:5d} {t['failed']:5d} {t['mean']:7.2f} {t['p50']:7.2f} "
                  f"{t['p90']:7.2f} {t['p99']:7.2f} {t['slo5']:6.3f} {t['slo10']:6.3f} {t['out']:6.0f} {r1:7.2f} "
                  f"{r2:7.2f} {r3:10.2f}" + (f" {t['slofb']:7.3f}" if args.full_block else ""))
    for arm in ("fs", "oracle", "fsnm"):
        path = os.path.join(arms.get(arm, ""), "dp_stats.jsonl")
        if arm in arms and os.path.exists(path):
            print(f"\n== {arm}: the front's moves in each schedule (its counts since the schedule before; a front that"
                  f" started again counts from zero)")
            prev = None
            for line in open(path, encoding="utf-8"):
                rec = json.loads(line)
                st = rec.get("stats") or {}
                served, moves = sum(st.get("served") or [0]), dict(st.get("moves") or {})
                if prev and served >= prev[0]:
                    d_served = served - prev[0]
                    d_moves = {k: v - prev[1].get(k, 0) for k, v in moves.items()}
                else:
                    d_served, d_moves = served, moves
                prev = (served, moves)
                print(f"   {rec.get('scen', '?'):16s} requests {d_served:5d}  moves {d_moves}"
                      f"  per server {st.get('served')}")


if __name__ == "__main__":
    main()
