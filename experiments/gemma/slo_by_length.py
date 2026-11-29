"""SLO misses by output length, per arm of one schedule: the share of the measured requests in each range of output
blocks, the share of those that miss the SLO and their mean latency.

    python experiments/gemma/slo_by_length.py <schedule> <arm output dir> [...] --full-block 0.859 --block-tokens 32

A request misses the SLO when its latency per output block is above --full-block-s (5) x --full-block (the time of a
block at a full batch, s), or when it did not complete: read_cell.py's slo_fb. A directory is
[dp<g>_]<workload>_<arm>_<job>, as read_cell.py reads them. The statistics cover the requests after the first 10% of
the arrivals, as read_cell.py's do. The last column is the arm's whole miss rate, 1 - slo_fb."""
import argparse
import json
import math
import os
import re

import numpy as np

RANGES = ((1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 64), (65, 10 ** 9))


def measured(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    rows = sorted((r for r in rows if "task_id" in r and "arrival_s" in r), key=lambda r: r["arrival_s"])
    return rows[int(math.ceil(0.1 * len(rows))):]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("schedule", help="e.g. pois_L1.5cW")
    ap.add_argument("dirs", nargs="+", help="arm output directories of one cell")
    ap.add_argument("--full-block", type=float, required=True, help="the time of a block at a full batch (s)")
    ap.add_argument("--full-block-s", type=float, default=5.0, help="the SLO's multiple of it")
    ap.add_argument("--block-tokens", type=int, default=256, help="a block's tokens (Nemotron: 32)")
    args = ap.parse_args()
    limit = args.full_block_s * args.full_block
    print(f"{args.schedule}: per range of output blocks of {args.block_tokens} tokens, the share of the requests | "
          f"the share of them missing {limit:.2f} s a block | their mean latency (s)")
    names = [f"{a}-{b}" if b < 10 ** 9 else f"{a}+" for a, b in RANGES]
    print(f"{'arm':8s}" + "".join(f"{n:>20s}" for n in names) + f"{'missed':>9s}")
    for d in args.dirs:
        m = re.match(r"(?:dp\d+_)?[a-z]+_([a-z]+)_\d+$", os.path.basename(os.path.normpath(d)))
        arm = m[1] if m else os.path.basename(d)
        path = os.path.join(d, f"{args.schedule}.jsonl")
        if not os.path.exists(path):
            print(f"{arm:8s} no {args.schedule}.jsonl")
            continue
        meas = measured(path)

        def blocks(r):
            return max(1, math.ceil((r.get("out_tokens") or 0) / args.block_tokens))

        def miss(r):
            return not r.get("ok") or r["latency_s"] / blocks(r) > limit

        cells = []
        for a, b in RANGES:
            sel = [r for r in meas if r.get("ok") and a <= blocks(r) <= b]
            if not sel:
                cells.append("-")
                continue
            lat = float(np.mean([r["latency_s"] for r in sel]))
            cells.append(f"{len(sel) / len(meas):.2f}|{np.mean([miss(r) for r in sel]):.2f}|{lat:6.1f}")
        print(f"{arm:8s}" + "".join(f"{c:>20s}" for c in cells) + f"{np.mean([miss(r) for r in meas]):9.3f}")


if __name__ == "__main__":
    main()
