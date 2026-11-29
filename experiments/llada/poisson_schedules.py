"""Poisson arrival schedules of one cell (a model on a workload) from its capacity C, as the main experiments built
them: one draw of N unit-mean gaps (seed 302), summed and divided by load x C, so every load sends the same requests
in the same order and only the gaps scale. online_client.py --arrivals sends a schedule's first len(arrivals) prompts
of its seeded order of the pool.

    python experiments/llada/poisson_schedules.py --capacity 22.988 --out <dir> [--n 4000] [--loads 0.9 1.0 1.5]
    python experiments/llada/poisson_schedules.py --inputs <capacity run>/inputs.json --out <dir>

Writes <dir>/pois_L<load>cW.npy (seconds from 0) and <dir>/capacity.txt. --inputs reads C (capacity_rps) from a
capacity run of experiments/vllm/measure_capacity.py. The main experiments' loads are 0.9, 1.0, 1.1, 1.25, 1.5, 1.75
and 2.0 x C, with N = 4,000 on the LLaDA models (the whole pool).
"""
import argparse
import json
import os

import numpy as np

LOADS = ("0.9", "1.0", "1.1", "1.25", "1.5", "1.75", "2.0")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    given = ap.add_mutually_exclusive_group(required=True)
    given.add_argument("--capacity", type=float, help="C in requests per second (capacity_rps)")
    given.add_argument("--inputs", help="a capacity run's inputs.json, whose capacity_rps is C")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4000, help="requests a schedule (at most the pool's size)")
    ap.add_argument("--loads", nargs="+", default=list(LOADS), help="multiples of C")
    ap.add_argument("--seed", type=int, default=302)
    args = ap.parse_args()
    if args.inputs:
        with open(args.inputs, encoding="utf-8") as f:
            args.capacity = json.load(f).get("capacity_rps")
        if args.capacity is None:
            ap.error(f"{args.inputs} has no capacity_rps")
        args.capacity = float(args.capacity)
    if not args.capacity > 0:
        ap.error("the capacity must be positive")
    os.makedirs(args.out, exist_ok=True)
    unit = np.cumsum(np.random.default_rng(args.seed).exponential(1.0, args.n))
    for load in args.loads:
        np.save(os.path.join(args.out, f"pois_L{load}cW.npy"), unit / (float(load) * args.capacity))
    with open(os.path.join(args.out, "capacity.txt"), "w", encoding="utf-8") as f:
        f.write(f"{args.capacity:.12g}\n")
    print(f"C = {args.capacity} req/s: {len(args.loads)} schedules of {args.n} requests in {args.out}")


if __name__ == "__main__":
    main()
