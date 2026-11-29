"""Split the moves' latency cost into the moved requests' and everyone else's: per paired run dir and schedule, each
request's latency in the runs with moves against its mean latency in the runs without (the same requests, the same
arrival times). Moved requests: the router log's "moved <task_id>" lines inside the run's window."""
import glob
import json
import math
import re
import sys
from datetime import datetime

import numpy as np


def run_windows(out_file):
    starts = []
    for line in open(out_file, encoding="utf-8"):
        m = re.match(r"=== (\S+@m\S+) (\d\d:\d\d:\d\d)$", line.strip())
        if m:
            starts.append((m[1], m[2]))
        elif line.startswith("=== done"):
            starts.append(("done", line.split()[-1]))
    return [(s, t0, starts[i + 1][1]) for i, (s, t0) in enumerate(starts[:-1])]


def moved_in(router_logs, t0, t1):
    out = set()
    for path in router_logs:
        for line in open(path, encoding="utf-8"):
            m = re.match(r"\S+ (\d\d:\d\d:\d\d),\d+ dp_router moved (\S+) from", line)
            if m and t0 <= m[1] < t1:
                out.add(m[2])
    return out


def lat(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = sorted((r for r in rows if "task_id" in r and "arrival_s" in r), key=lambda r: r["arrival_s"])
    keep = rows[int(math.ceil(0.1 * len(rows))):]                   # read_cell's measured requests
    return {r["task_id"]: r["latency_s"] for r in keep if r.get("ok")}


def main():
    out_dir, out_file = sys.argv[1], sys.argv[2]
    routers = sorted(glob.glob(f"{out_dir}/router_*.log"))
    wins = run_windows(out_file)
    by = {}
    for s, t0, t1 in wins:
        base, suf = s.split("@")
        if suf.endswith("w"):
            continue
        by.setdefault(base, {"on": [], "off": []})["on" if suf.startswith("m1") else "off"].append((s, t0, t1))
    for base, g in by.items():
        off = [lat(f"{out_dir}/{s}.jsonl") for s, _, _ in g["off"]]
        ids = set.intersection(*(set(d) for d in off))
        ref = {i: float(np.mean([d[i] for d in off])) for i in ids}
        moved_d, rest_d, n_moved, n_rest = [], [], 0, 0
        for s, t0, t1 in g["on"]:
            on = lat(f"{out_dir}/{s}.jsonl")
            mv = moved_in(routers, t0, t1)
            for i, v in on.items():
                if i not in ref:
                    continue
                (moved_d if i in mv else rest_d).append(v - ref[i])
        n = len(moved_d) + len(rest_d)
        tot = (sum(moved_d) + sum(rest_d)) / n
        print(f"{base:16s} off mean {np.mean(list(ref.values())):.2f} s; with moves +{tot:.3f} s a request: moved "
              f"{len(moved_d) / n:.1%} of requests, +{np.mean(moved_d):.2f} s each ({sum(moved_d) / n:+.3f} s of the mean);"
              f" the others +{np.mean(rest_d):.3f} s each ({sum(rest_d) / n:+.3f} s of the mean)")


if __name__ == "__main__":
    main()
