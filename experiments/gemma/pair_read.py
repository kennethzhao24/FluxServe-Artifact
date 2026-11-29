"""The reader of paired runs: a deployment serving the same schedule several times on the same servers, with the front's
moves off (m0), on (m1) or planned but not made (m2, the snapshots' cost alone) in turn (experiments/gemma/dp_arm.sbatch,
scenarios <schedule>@m<0|1|2><tag>).

    python experiments/gemma/pair_read.py <output dir> [...] [--full-block 1.188] [--block-tokens 256]

Per schedule, each run in the order it ran: moves off or on, requests, failed, mean and P90 latency and the SLO
attainment (read_cell.py's: the first 10% of the arrivals left out; a request meets the SLO when its latency per output
block is within --full-block-s x --full-block, and one that did not complete misses it), the front's moves in that run
(dp_stats.jsonl) and the requests each server took. Then the runs with moves against those without: each group's
average, the ratio of the means and of the P90s and the difference of the SLO attainments, and the run-to-run spread
within each group; and the runs two by two in their order (an on run and an off run next to each other) as a check that
the order did not decide it. A run whose tag ends with "w" is a warm-up: listed, not counted. Read finished runs only."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import read_cell  # noqa: E402


def run_log(out_dir):
    """The runs in the order they ran, with the front's counts in each (dp_stats.jsonl holds the counts since the front
    started; a front started again begins at zero)."""
    runs, prev = [], None
    path = os.path.join(out_dir, "dp_stats.jsonl")
    if not os.path.exists(path):
        return runs
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        st = rec.get("stats") or {}
        cur = {"done": int((st.get("moves") or {}).get("done", 0)), "preempt": int((st.get("moves") or {}).get("preempt", 0)),
               "fill": int((st.get("moves") or {}).get("fill", 0)), "served": list(st.get("served") or [])}
        if prev is None or cur["done"] < prev["done"] or sum(cur["served"]) < sum(prev["served"]):
            delta = cur                                  # the first run, or a front started again
        else:
            delta = {k: (cur[k] - prev[k] if k != "served" else [a - b for a, b in zip(cur[k], prev[k])])
                     for k in cur}
        prev = cur
        runs.append({"scen": rec["scen"], "moves_on": st.get("migrate"), **delta})
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="dp_arm.sbatch output dirs with <schedule>@m<0|1><tag> runs")
    ap.add_argument("--full-block", type=float, default=1.188, help="a block's time at a full batch (s); B200 Gemma: 1.188")
    ap.add_argument("--full-block-s", type=float, default=5.0)
    ap.add_argument("--block-tokens", type=int, default=256)
    ap.add_argument("--json", help="write every number here")
    args = ap.parse_args()
    dump = {}
    for out_dir in args.dirs:
        name = os.path.basename(os.path.normpath(out_dir))
        print(f"\n=== {name}")
        by_sched: dict[str, list[dict]] = {}
        for run in run_log(out_dir):
            scen = run["scen"]
            if "@" not in scen:
                continue
            base, suffix = scen.split("@", 1)
            path = os.path.join(out_dir, f"{scen}.jsonl")
            if not os.path.exists(path):
                continue
            st = read_cell.stats(read_cell.rows_of(path), 1.0, args.full_block, args.full_block_s, args.block_tokens)
            by_sched.setdefault(base, []).append({**run, "on": suffix[:2] == "m1", "group": suffix[:2],
                                                  "tag": suffix[2:], "warm": suffix.endswith("w"), **st})
        for base, runs in by_sched.items():
            print(f"  {base}")
            for r in runs:
                bal = r["served"]
                spread = (max(bal) - min(bal)) / max(1, np.mean(bal)) if bal else float("nan")
                label = {"m0": "off", "m1": "on ", "m2": "dry"}.get(r["group"], r["group"])
                print(f"    {label} {r['tag'] or '-':4s} {'(warm-up) ' if r['warm'] else ''}"
                      f"{r['n']} requests, {r['failed'] + r['censored']} not completed; mean {r['mean']:.2f} s, "
                      f"P90 {r['p90']:.2f}, SLO {r['slofb']:.3f}; moves {r['done']} ({r['preempt']} preempting); "
                      f"servers {bal} (spread {spread:.1%})")
            meas = [r for r in runs if not r["warm"]]
            dry = [r for r in meas if r["group"] == "m2"]
            meas = [r for r in meas if r["group"] != "m2"]
            on = [r for r in meas if r["on"]]
            off = [r for r in meas if not r["on"]]
            if not on or not off:
                continue

            def avg(rs, k):
                return float(np.mean([r[k] for r in rs]))

            def rel_sd(rs, k):
                v = np.array([r[k] for r in rs], float)
                return float(v.std(ddof=1) / v.mean()) if len(v) > 1 else float("nan")

            res = {"on": {k: avg(on, k) for k in ("mean", "p90", "slofb", "done")},
                   "off": {k: avg(off, k) for k in ("mean", "p90", "slofb", "done")},
                   "runs": [len(on), len(off)]}
            res["mean_ratio"] = res["on"]["mean"] / res["off"]["mean"]
            res["p90_ratio"] = res["on"]["p90"] / res["off"]["p90"]
            res["slo_points"] = 100.0 * (res["on"]["slofb"] - res["off"]["slofb"])
            pairs = []
            for a, b in zip(meas[0::2], meas[1::2]):
                if a["on"] != b["on"]:
                    o, f = (a, b) if a["on"] else (b, a)
                    pairs.append(o["mean"] / f["mean"])
            res["pair_ratios"] = pairs
            print(f"    moves on ({len(on)} runs) against off ({len(off)}): mean {res['on']['mean']:.2f} / "
                  f"{res['off']['mean']:.2f} s = {res['mean_ratio']:.3f}; P90 {res['on']['p90']:.2f} / "
                  f"{res['off']['p90']:.2f} = {res['p90_ratio']:.3f}; SLO {res['on']['slofb']:.3f} / "
                  f"{res['off']['slofb']:.3f} ({res['slo_points']:+.1f} points); {res['on']['done']:.0f} moves a run")
            print(f"    run-to-run spread of the mean (relative SD): on {rel_sd(on, 'mean'):.1%}, off "
                  f"{rel_sd(off, 'mean'):.1%}; on / off two by two in their order: "
                  + ", ".join(f"{p:.3f}" for p in pairs))
            if dry:
                res["dry"] = {k: avg(dry, k) for k in ("mean", "p90", "slofb")}
                res["dry_ratio"] = res["dry"]["mean"] / res["off"]["mean"]
                print(f"    planned, not made ({len(dry)} runs): mean {res['dry']['mean']:.2f} s = {res['dry_ratio']:.3f} of off; "
                      f"P90 {res['dry']['p90']:.2f}; SLO {res['dry']['slofb']:.3f}; relative SD {rel_sd(dry, 'mean'):.1%}")
            dump[f"{name}/{base}"] = {"runs": [{k: v for k, v in r.items()} for r in runs], "summary": res}
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(dump, fh, default=float)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
