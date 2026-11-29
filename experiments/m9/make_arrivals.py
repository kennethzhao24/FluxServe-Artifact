#!/usr/bin/env python3
"""Build the seven main Poisson schedules from a B200 capacity reference.

Usage: python experiments/m9/make_arrivals.py chat --capacity-summary <*_cap.summary>
   or: python experiments/m9/make_arrivals.py reasoning --capacity <requests/sec>
The output defaults to experiments/m9/inputs/<workload>/arr_sweep/.
"""
import argparse
import json
from pathlib import Path

import numpy as np


LOADS = ("0.9", "1.0", "1.1", "1.25", "1.5", "1.75", "2.0")
COUNT = 1200
SEED = 302


def capacity_from_summary(path: Path) -> float:
    content = path.read_text()
    try:
        summary = json.loads(content.split("ONLINE SUMMARY ", 1)[1])
        return float(summary["throughput_rps"])
    except (IndexError, KeyError, ValueError) as exc:
        raise ValueError(f"invalid capacity summary: {exc}") from exc


def write_schedules(out: Path, capacity: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    unit_arrivals = np.cumsum(np.random.default_rng(SEED).exponential(1.0, COUNT))
    for load in LOADS:
        np.save(out / f"pois_L{load}cW.npy", unit_arrivals / (float(load) * capacity))
    (out.parent / "capacity.txt").write_text(f"{capacity:.12g}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=("chat", "reasoning"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--capacity", type=float)
    source.add_argument("--capacity-summary", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    try:
        capacity = (capacity_from_summary(args.capacity_summary)
                    if args.capacity_summary else args.capacity)
    except ValueError as exc:
        parser.error(str(exc))
    if not np.isfinite(capacity) or capacity <= 0:
        parser.error("capacity must be positive and finite")

    out = args.out or Path(__file__).resolve().parent / "inputs" / args.workload / "arr_sweep"
    write_schedules(out, capacity)
    print(f"{args.workload}: C={capacity:.6f} req/s; {COUNT} requests, seed {SEED}; wrote {out}")


if __name__ == "__main__":
    main()
