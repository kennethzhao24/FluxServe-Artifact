"""The Length-Oracle's table on Diffusion-Gemma (configs/flux_gemma.sh ARM=lo), as the LLaDA models' (experiments/m8/lo/):

    python experiments/gemma/build_lo_table.py --fcfs experiments/gemma/outputs/<w>_fcfs_<job> [...] \
        [--out experiments/m8/lo/gemma_w3/prior_table_length.json]

eval: each request's true output length, its output tokens under FCFS on this engine (the FCFS arm's schedules of the
workload the table serves, one table a workload: prior_table_length_<workload>.json, passed as PRIORTABLE; a request
served more than once takes its median). A request of the pools that FCFS did not finish
(censored or failed) takes its block count in the Oracle's table times 256 (the same engine's FCFS outputs on the main
experiments' run, experiments/m5/oracle/oracle_gemma_w3.json), and so does every other request of the chat and
reasoning pools, so that the table covers every prompt any schedule sends. calib: each of the 854 calibration requests'
blocks times 256 (profile_gemma_c2k_fi8_c854.npz, the profile the arm reads; user, 2026-11-20: "Length-Oracle也用854条"),
as the LLaDA tables' calib part. The policy ranks by these values only
(srpt, --policy-blend-weights 0): the shorter output first."""
import argparse
import glob
import json
import os
import statistics

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CANVAS = 256


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fcfs", nargs="+", required=True, help="FCFS arm output directories (arm.sbatch)")
    ap.add_argument("--out", default=os.path.join(REPO, "experiments", "m8", "lo", "gemma_w3", "prior_table_length.json"))
    ap.add_argument("--oracle", default=os.path.join(REPO, "experiments", "m5", "oracle", "oracle_gemma_w3.json"),
                    help="the Oracle's table whose block counts fill the prompts FCFS did not serve")
    ap.add_argument("--profile", default=os.path.join(REPO, "flux-scheduler", "profiles", "profile_gemma_c2k_fi8_c854.npz"),
                    help="the profile whose blocks give the calibration part")
    ap.add_argument("--block-tokens", type=int, default=CANVAS, help="a block's tokens (Nemotron: 32)")
    ap.add_argument("--name", default="gemma_w3", help="the table's model name (meta)")
    args = ap.parse_args()
    seen: dict[str, list[int]] = {}
    files = []
    for d in args.fcfs:
        for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            if os.path.basename(f).startswith("warmup"):
                continue
            files.append(os.path.relpath(f, REPO))
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                if r.get("ok") and r.get("out_tokens"):
                    seen.setdefault(r["task_id"], []).append(int(r["out_tokens"]))
    oracle = json.load(open(args.oracle))
    ev = {rid: float(statistics.median(v)) for rid, v in seen.items()}
    filled = 0
    for rid, steps in oracle.items():
        if rid not in ev:
            ev[rid] = float(max(1, len(steps)) * args.block_tokens)
            filled += 1
    z = np.load(args.profile)
    calib = {r["rid"]: float(len(r["s"]) * args.block_tokens) for r in json.loads(str(z["traces"]))}
    assert all(v > 0 for v in ev.values()) and all(v > 0 for v in calib.values())
    meta = {"predictor": "the true output length under FCFS (experiments/gemma/build_lo_table.py)",
            "model": args.name, "oracle": os.path.relpath(args.oracle, REPO),
            "profile": os.path.relpath(args.profile, REPO), "from": [os.path.relpath(d, REPO) for d in args.fcfs], "files": len(files),
            "served": len(seen), "from_oracle_blocks": filled}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"eval": ev, "calib": calib, "meta": meta}, f)
    print(f"wrote {args.out}: {len(ev)} eval ({len(seen)} from FCFS, {filled} from the Oracle's blocks), "
          f"{len(calib)} calib")


if __name__ == "__main__":
    main()
