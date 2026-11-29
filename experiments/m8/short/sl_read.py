"""Read the short workload's runs on a frozen engine (Phase 1, experiment.md Section 2.0) by the rules written in the
submit scripts' headers before the jobs: SL1 (m8/short/submit_sl1.sh, LLaDA2.0-mini) and, with --gemma, SG1/SG2
(m8/short/submit_sg1.sh, submit_sg2.sh, Diffusion-Gemma). Ratios are FCFS / policy (> 1: better than FCFS); the first 10%
of each schedule's arrivals are warm-up (online_client.summarize's rule, recomputed here from the request logs).
  (c1) FCFS's t = 0 capacity (m8/short/capacity90.py) within 3% of CI1's C, FS's within 2% of FCFS's;
  (c2) completion, server errors, the requests that reach the cap (finish "length") per run, GSM8K per run (a run more
       than 0.03 below FCFS's on the same schedule and order is named);
  (r1) the rung rule (experiment.md Section 2.1: each rung over the row above, mean ratio above 1 in >= 4 of 6
       schedules and geometric mean above 1);
  (r2) every rung against FCFS (geometric mean over S1, S2, S3, S6; worst P99 ratio), the Oracle's share per
       schedule, the guard's P99 against + blend;
  (h1) the headline cells FCFS / FS per order on S1, S2, S3, S6 (mean, P90, per-token latency P90, TTFB P90, P99)
       with the paired bootstrap 95% interval (10,000 resamples, requests paired by arrival; experiment.md 1.5); the
       median over the orders with [min, max];
  (k1) the ratios also over the requests that end before the cap in both runs of a pair.
    python m8/short/sl_read.py <run dir> [<run dir> ...] [--c <CI's C>] [--boot 10000]
(written 2026-10-26, by 09:55, after SL1 = job 3640815 had ended; its rules are those of submit_sl1.sh's header)"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

FS = os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, f"{FS}/m4")
sys.path.insert(0, f"{FS}/m8/short")
from capacity90 import capacity  # noqa: E402
from report_sched import gsm8k  # noqa: E402

ORDER = ["bgpt_w2_L0.5", "bgpt_w1_L0.9", "azcode_w1_L0.5", "pois_L0.9", "pois_L0.95", "pois_L1"]
SHORT = {"bgpt_w2_L0.5": "S1 W2", "bgpt_w1_L0.9": "S2 W1", "azcode_w1_L0.5": "S3 Az", "pois_L0.9": "S4 P0.9",
         "pois_L0.95": "S5 P0.95", "pois_L1": "S6 P1.0"}
QUEUED = ["bgpt_w2_L0.5", "bgpt_w1_L0.9", "azcode_w1_L0.5", "pois_L1"]
RUNGS = ["FCFS", "A", "+ mask", "+ blend", "FS", "Oracle"]
SUFFIX = {"FC": "FCFS", "A": "A", "M": "+ mask", "B": "+ blend", "FS": "FS", "OR": "Oracle"}       # SL1's TAGSUF
POLICY = {"native": "FCFS", "srpt": "A", "srpt_mask": "+ mask", "srpt_mask_blend": "+ blend",          # Gemma's tags
          "srpt_mask_blend_bst1": "FS", "oracle": "Oracle"}
ERR = r"Traceback|RuntimeError|out of memory|CUDA error|illegal memory|KV cache exhausted|exceeds sequence capacity"
METRICS = ["mean", "P90", "per-token P90", "TTFB P90", "P99"]


def classify(tag):
    """(rung, R, order) of a run tag, or None."""
    m = re.search(r"_sl(FC|A|M|B|FS|OR)$", tag)
    if m:
        rung = SUFFIX[m.group(1)]
    else:
        m = re.search(r"_paged_([a-z_0-9]+?)_dwp", tag)
        if not m or m.group(1) not in POLICY:
            return None
        rung = POLICY[m.group(1)]
    r = re.search(r"_r(\d+)_", tag)
    o = re.search(r"_s([12])(?=_|$)", tag)
    return rung, int(r.group(1)) if r else None, int(o.group(1)) if o else 0


def load(dirs):
    """{(rung, R, order, schedule key): (tag, rows sorted by arrival)} and {tag: (dir, cap jsonl)}."""
    runs, caps = {}, {}
    for d in dirs:
        for path in glob.glob(os.path.join(d, "*.jsonl")):
            name = os.path.basename(path)[:-len(".jsonl")]
            if name.endswith("_cap"):
                c = classify(name[:-len("_cap")])
                if c:
                    caps[name[:-len("_cap")]] = (c, path)
                continue
            m = re.match(r"(.*)_((?:bgpt|azcode|pois)_[^_]+(?:_L[\d.]+)?)c(?:\d+|W)$", name)
            if not m or m.group(2) not in ORDER:
                continue
            c = classify(m.group(1))
            if not c:
                continue
            rows = sorted((json.loads(x) for x in open(path) if x.strip()), key=lambda r: r["arrival_s"])
            runs[c + (m.group(2),)] = (m.group(1), rows, path)
    return runs, caps


def measured(rows):
    """The rows after the warm-up (first 10% of the arrivals), as online_client.summarize."""
    return rows[int(0.1 * len(rows)):]


def values(rows):
    lat = np.array([r["latency_s"] for r in rows], float)
    ttfb = np.array([r["ttfb_s"] if r.get("ttfb_s") is not None else r["latency_s"] for r in rows], float)
    tok = np.array([r["latency_s"] / max(r.get("out_tokens") or 1, 1) * 1000.0 for r in rows], float)
    return lat, tok, ttfb


def stats(lat, tok, ttfb, axis=None):
    p = lambda x, q: np.percentile(x, q, axis=axis)  # noqa: E731
    return np.stack([lat.mean(axis=axis), p(lat, 90), p(tok, 90), p(ttfb, 90), p(lat, 99)])


def paired(a_rows, b_rows, keep_capped=True):
    """Index-aligned measured rows of two runs of one schedule and order (same requests in the same order)."""
    a, b = measured(a_rows), measured(b_rows)
    if [r["task_id"] for r in a] != [r["task_id"] for r in b]:
        ka = {(r["task_id"], round(r["arrival_s"], 3)): r for r in a}
        keys = [(r["task_id"], round(r["arrival_s"], 3)) for r in b if (r["task_id"], round(r["arrival_s"], 3)) in ka]
        bb = {(r["task_id"], round(r["arrival_s"], 3)): r for r in b}
        a, b = [ka[k] for k in keys], [bb[k] for k in keys]
    pairs = [(x, y) for x, y in zip(a, b) if x.get("ok") and y.get("ok")]
    if not keep_capped:
        pairs = [(x, y) for x, y in pairs if x.get("finish_reason") != "length" and y.get("finish_reason") != "length"]
    return [x for x, _ in pairs], [y for _, y in pairs]


def ratios(a_rows, b_rows, keep_capped=True):
    a, b = paired(a_rows, b_rows, keep_capped)
    return stats(*values(a)) / stats(*values(b)), len(a)


def bootstrap(a_rows, b_rows, n_boot, seed=0, chunk=500):
    a, b = paired(a_rows, b_rows)
    va, vb = values(a), values(b)
    n = len(a)
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - start), n))
        ra = stats(*(v[idx] for v in va), axis=1)
        rb = stats(*(v[idx] for v in vb), axis=1)
        out.append(ra / rb)
    r = np.concatenate(out, axis=1)
    return np.percentile(r, 2.5, axis=1), np.percentile(r, 97.5, axis=1)


def geo(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def errors(d, tag):
    p = os.path.join(d, f"{tag}_server.log")
    if not os.path.exists(p):
        return None, ""
    bad = [x for x in open(p, errors="replace").read().splitlines() if re.search(ERR, x)]
    return len(bad), (bad[0].strip()[:120] if bad else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--c", type=float, default=None, help="the CI's C (default: the inputs' capacity.txt)")
    ap.add_argument("--inputs", default=f"{FS}/m8/short/llada20_c2k")
    ap.add_argument("--r", type=int, default=None, help="the R of the ladder (default: the largest R)")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    runs, caps = load(a.dirs)
    if not runs:
        sys.exit("no runs found")
    R = a.r or max(k[1] for k in runs)
    C = a.c if a.c else float(open(os.path.join(a.inputs, "capacity.txt")).read().split()[0])
    print(f"# Short workload: {', '.join(a.dirs)} (R = {R}; CI's C = {C:.3f})\n")

    def rows(rung, k, order=0, r=R):
        v = runs.get((rung, r, order, k))
        return v[1] if v else None

    def summ(rung, k, order=0, r=R):
        x = rows(rung, k, order, r)
        return stats(*values([q for q in measured(x) if q.get("ok")])) if x else None

    # (c1)
    print("## (c1) capacities at t = 0 (capacity90: 0.9 n / t90)\n")
    cap = {}
    for tag, ((rung, r, o), path) in sorted(caps.items()):
        try:
            c, ends, k = capacity(path)
            cap[(rung, r)] = c
            print(f"- {rung} (R = {r}): C = {c:.3f} req/s (n {len(ends)}; t90 {ends[k - 1]:.1f} s, makespan "
                  f"{ends[-1]:.1f} s)")
        except SystemExit as e:
            print(f"- {rung} (R = {r}): {e}")
    fc, fs = cap.get(("FCFS", R)), cap.get(("FS", R))
    if fc:
        print(f"FCFS / CI's C: {fc / C:.3f} (within 3%: {'yes' if abs(fc / C - 1) <= 0.03 else 'NO'})")
    if fc and fs:
        print(f"FS / FCFS: {fs / fc:.3f} (within 2%: {'yes' if abs(fs / fc - 1) <= 0.02 else 'NO'})")

    # (c2)
    print("\n## (c2) completion, server errors, requests at the cap, GSM8K\n")
    print("| rung | R | order | schedule | ok / n | at the cap (all / measured) | GSM8K (n) |")
    print("|---|---|---|---|---|---|---|")
    acc = {}
    for (rung, r, o, k), (tag, rs, path) in sorted(runs.items(), key=lambda kv: (RUNGS.index(kv[0][0]), kv[0][1],
                                                                                kv[0][2], ORDER.index(kv[0][3]))):
        ok = sum(bool(q.get("ok")) for q in rs)
        at = sum(q.get("finish_reason") == "length" for q in rs)
        atm = sum(q.get("finish_reason") == "length" for q in measured(rs))
        right, n = gsm8k(path)
        acc[(rung, r, o, k)] = right / max(n, 1)
        print(f"| {rung} | {r} | {o} | {SHORT[k]} | {ok} / {len(rs)} | {at} ({at / len(rs):.1%}) / {atm} | "
              f"{right / max(n, 1):.3f} ({n}) |")
    low = [f"{rung} R {r} order {o} {SHORT[k]}: {v:.3f} against FCFS's {acc[('FCFS', r, o, k)]:.3f}"
           for (rung, r, o, k), v in acc.items() if rung != "FCFS" and ("FCFS", r, o, k) in acc
           and v < acc[("FCFS", r, o, k)] - 0.03]
    print("\nGSM8K: " + (f"{min(acc.values()):.3f} to {max(acc.values()):.3f} over {len(acc)} runs; "
                         + ("runs more than 0.03 below FCFS's: " + "; ".join(low) if low else
                            "no run more than 0.03 below FCFS's on its schedule")))
    incomplete = [k for k, (_, rs, _) in runs.items() if sum(bool(q.get("ok")) for q in rs) != len(rs)]
    print(f"incomplete runs: {len(incomplete)}")
    servers = {tag: os.path.dirname(path) for tag, _, path in runs.values()}
    servers.update({tag: os.path.dirname(path) for tag, (_, path) in caps.items()})
    bad = 0
    for tag, d in sorted(servers.items()):
        n_err, first = errors(d, tag)
        if n_err:
            bad += 1
            print(f"- server errors {tag}: {n_err}: {first}")
    print(f"server logs with errors: {bad} of {len(servers)}")

    # (r1)
    print(f"\n## (r1) the ladder at R = {R} (order 0): mean (P99) s; FCFS / rung for the mean / the P99\n")
    print("| rung | " + " | ".join(SHORT[k] for k in ORDER) + " |")
    print("|---|" + "---|" * len(ORDER))
    for rung in RUNGS:
        cells = []
        for k in ORDER:
            b, x = summ("FCFS", k), summ(rung, k)
            cells.append(f"{x[0]:.1f} ({x[4]:.0f}) {b[0] / x[0]:.2f}/{b[4] / x[4]:.2f}" if b is not None and x is not None
                         else "")
        print(f"| {rung} | " + " | ".join(cells) + " |")
    print("\n### rung rule (row above / rung, mean, six schedules; helps if >= 4 of 6 above 1 and geometric mean > 1)\n")
    print("| rung | over | schedules above 1 | geometric mean | mean latency change | helps |")
    print("|---|---|---|---|---|---|")
    for prev, cur in zip(RUNGS[:4], RUNGS[1:5]):
        rs = [summ(prev, k)[0] / summ(cur, k)[0] for k in ORDER if summ(prev, k) is not None and summ(cur, k) is not None]
        if len(rs) < len(ORDER):
            print(f"| {cur} | {prev} | incomplete ({len(rs)}) | | | |")
            continue
        up, g = sum(x > 1 for x in rs), geo(rs)
        print(f"| {cur} | {prev} | {up} of 6 ({', '.join(f'{x:.3f}' for x in rs)}) | {g:.3f} | {1 / g - 1:+.2%} | "
              f"{'yes' if up >= 4 and g > 1 else 'no'} |")

    # (r2)
    print("\n## (r2) every rung against FCFS on S1, S2, S3, S6 (order 0)\n")
    print("| rung | geo mean of FCFS / rung (mean) | worst P99 ratio | geo mean, requests before the cap (k1) |")
    print("|---|---|---|---|")
    for rung in RUNGS[1:]:
        rm, rp, rk = [], [], []
        for k in QUEUED:
            b, x = rows("FCFS", k), rows(rung, k)
            if b and x:
                rr, _ = ratios(b, x)
                rm.append(rr[0])
                rp.append(rr[4])
                rk.append(ratios(b, x, keep_capped=False)[0][0])
        if len(rm) == len(QUEUED):
            print(f"| {rung} | {geo(rm):.3f} | {min(rp):.3f} | {geo(rk):.3f} |")
    print("\nShare of the Oracle's gain in the mean, (FCFS - rung) / (FCFS - Oracle):\n")
    print("| rung | " + " | ".join(SHORT[k] for k in ORDER) + " |")
    print("|---|" + "---|" * len(ORDER))
    for rung in RUNGS[1:5]:
        cells = []
        for k in ORDER:
            b, o_, x = summ("FCFS", k), summ("Oracle", k), summ(rung, k)
            ok = b is not None and o_ is not None and x is not None and b[0] > o_[0]
            cells.append(f"{(b[0] - x[0]) / (b[0] - o_[0]):.0%}" if ok else "")
        print(f"| {rung} | " + " | ".join(cells) + " |")
    print("\nThe guard against + blend: P99 gain (blend's P99 / FS's) and the mean's change (FS / blend - 1):\n")
    for k in ORDER:
        b, f = summ("+ blend", k), summ("FS", k)
        if b is not None and f is not None:
            print(f"- {SHORT[k]}: P99 {b[4] / f[4]:.3f}; mean {f[0] / b[0] - 1:+.1%}")

    # (h1)
    print(f"\n## (h1) headline cells: FCFS / FS per request order, paired bootstrap 95% ({a.boot} resamples)\n")
    print("| schedule | order | n pairs | " + " | ".join(METRICS) + " |")
    print("|---|---|---|" + "---|" * len(METRICS))
    per = {}
    for k in QUEUED:
        for o in (0, 1, 2):
            b, x = rows("FCFS", k, o), rows("FS", k, o)
            if not (b and x):
                print(f"| {SHORT[k]} | {o} | missing | " + " | " * (len(METRICS) - 1) + " |")
                continue
            rr, n = ratios(b, x)
            lo, hi = bootstrap(b, x, a.boot, seed=o)
            per[(k, o)] = rr
            print(f"| {SHORT[k]} | {o} | {n} | " + " | ".join(f"{v:.3f} [{l_:.3f}, {h_:.3f}]" for v, l_, h_ in zip(rr, lo, hi))
                  + " |")
    print("\nMedian over the orders [min, max]:\n")
    print("| schedule | " + " | ".join(METRICS) + " |")
    print("|---|" + "---|" * len(METRICS))
    for k in QUEUED:
        xs = [per[(k, o)] for o in (0, 1, 2) if (k, o) in per]
        if len(xs) == 3:
            arr = np.stack(xs)
            print(f"| {SHORT[k]} | " + " | ".join(f"{np.median(arr[:, j]):.3f} [{arr[:, j].min():.3f}, {arr[:, j].max():.3f}]"
                                                  for j in range(len(METRICS))) + " |")
    geos = [geo([per[(k, o)][0] for k in QUEUED]) for o in (0, 1, 2) if all((k, o) in per for k in QUEUED)]
    if geos:
        print(f"\nFS's geometric mean over S1, S2, S3, S6 (mean) per order: {', '.join(f'{g:.3f}' for g in geos)}")

    # (k1)
    print("\n## (k1) FCFS / FS over the requests that end before the cap in both runs (order 0)\n")
    print("| schedule | pairs kept / all | " + " | ".join(METRICS) + " |")
    print("|---|---|" + "---|" * len(METRICS))
    for k in ORDER:
        b, x = rows("FCFS", k), rows("FS", k)
        if b and x:
            rr, n = ratios(b, x, keep_capped=False)
            _, n_all = ratios(b, x)
            print(f"| {SHORT[k]} | {n} / {n_all} | " + " | ".join(f"{v:.3f}" for v in rr) + " |")

    print("\n## FCFS's wait for a slot (queue_s), order 0\n")
    for k in ORDER:
        x = rows("FCFS", k)
        if x:
            q = np.array([r.get("queue_s") or 0.0 for r in measured(x)], float)
            print(f"- {SHORT[k]}: mean {q.mean():.2f} s, P90 {np.percentile(q, 90):.2f} s, share > 1 s {np.mean(q > 1):.2f}")


if __name__ == "__main__":
    main()
