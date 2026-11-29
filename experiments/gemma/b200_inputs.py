"""The data-parallel B200 cells' inputs from their capacity runs (experiments/gemma/dp_arm.sbatch's own inputs):

    python experiments/gemma/b200_inputs.py --cap1 chat=<dir> reasoning=<dir> mixed=<dir> \
        --capdp 2=<dir> 4=<dir> [--out experiments/gemma/inputs_b200]

--cap1: each workload's capacity run on one B200 (experiments/vllm/capacity.sbatch CAP=gemmab200, its pool as
CAP_DATA): δ (the workload's own), the prefill cost a,b (the pair of the run whose ladder fits best) and the context cost
(the median of the runs), all of one server, which is what each server of a deployment is. --capdp: a deployment's
run of dp_arm.sbatch with ARM=cap and SCENS=burst_mixed,light,burst_chat,burst_reasoning, for its C per workload
(capacity_<w>.json) and its light run (light.jsonl: the SLO's reference, the median latency per block of the measured
requests, as read_cell.py --light).

Writes <out>/dp<g>/<w>/ (schedules.py --capacity <the deployment's C> --requests min(1,200 g, 4,000)) and
<out>/inputs.json with every value and where it came from. --dp1: the one-server deployment's schedules from --cap1's C
(each workload's capacity run is one server's burst of 1,000), no run of its own. --model nemotron: Nemotron-14B's
cells (configs/flux_nemotron_b200.sh, capacity.sbatch CAP=nemob200), whose blocks are 32 tokens (the SLO reference's
blocks; Diffusion-Gemma's canvases are 256)."""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
POOL = 4000


def pairs(items: list) -> dict:
    out = {}
    for item in items:
        key, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"expected key=dir, got {item}")
        out[key] = path
    return out


def slo_ref(path: str, block_tokens: int = 256) -> tuple:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    rows = sorted((r for r in rows if "arrival_s" in r), key=lambda r: r["arrival_s"])
    meas = [r for r in rows[int(math.ceil(0.1 * len(rows))):] if r.get("ok")]
    per_block = [r["latency_s"] / max(1, math.ceil((r.get("out_tokens") or 0) / block_tokens)) for r in meas]
    return statistics.median(per_block), len(meas), len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap1", nargs="+", required=True, help="<workload>=<capacity run dir> on one B200")
    ap.add_argument("--capdp", nargs="*", default=[], help="<servers>=<dp_arm.sbatch ARM=cap output dir>")
    ap.add_argument("--dp1", action="store_true", help="one server's schedules from --cap1's C")
    ap.add_argument("--model", choices=("gemma", "nemotron"), default="gemma")
    ap.add_argument("--out", default=os.path.join(HERE, "inputs_b200"))
    args = ap.parse_args()
    cap1, capdp = pairs(args.cap1), pairs(args.capdp)
    one = {w: json.load(open(os.path.join(d, "inputs.json"))) for w, d in cap1.items()}
    best = max(one, key=lambda w: one[w].get("r2") or 0)
    block_tokens = {"gemma": 256, "nemotron": 32}[args.model]
    label = {"gemma": "Diffusion-Gemma on data-parallel B200s (configs/flux_gemma_b200.sh, a server a GPU): each "
                      "server's delta, prefill and context costs from one B200 (capacity.sbatch CAP=gemmab200)",
             "nemotron": "Nemotron-Labs-Diffusion-14B on data-parallel B200s (configs/flux_nemotron_b200.sh, a server a "
                         "GPU): each server's delta, prefill and context costs from one B200 (capacity.sbatch "
                         "CAP=nemob200)"}[args.model]
    result = {
        "about": label + ", each deployment's C and SLO reference from its own runs (dp_arm.sbatch ARM=cap)"
                 + ("; the one-server deployment's C is the one-B200 capacity run's" if args.dp1 else ""),
        "model": args.model, "block_tokens": block_tokens,
        "prefill_cost": one[best]["prefill_cost"], "prefill_cost_from": f"{best} (r2 {one[best].get('r2')})",
        "context_cost": round(statistics.median(one[w]["context_cost"] for w in one), 5),
        "workloads": {}, "deployments": {}, "sources": {"cap1": cap1, "capdp": capdp},
    }
    for w, j in one.items():
        result["workloads"][w] = {"delta_ms": j["delta_ms"], "C_one_gpu": j["capacity_rps"],
                                 "mean_out_tokens_one_gpu": j.get("mean_out_tokens"),
                                 "prefill_cost": j["prefill_cost"], "prefill_r2": j.get("r2"),
                                 "context_cost": j["context_cost"]}
    if args.dp1:
        dep = {"requests": min(1200, POOL), "C": {}, "C_from": "cap1 (one B200's burst of 1,000)"}
        for w, j in one.items():
            dep["C"][w] = j["capacity_rps"]
            subprocess.run([sys.executable, os.path.join(HERE, "schedules.py"), "--capacity", str(j["capacity_rps"]),
                            "--requests", str(dep["requests"]), "--out", os.path.join(args.out, "dp1", w)],
                           check=True, stdout=subprocess.DEVNULL)
        result["deployments"]["dp1"] = dep
    for g, d in sorted(capdp.items()):
        n = min(1200 * int(g), POOL)
        dep = {"requests": n, "C": {}}
        for w in one:
            path = os.path.join(d, f"capacity_{w}.json")
            if not os.path.exists(path):
                print(f"dp{g}: no {path}", file=sys.stderr)
                continue
            c = json.load(open(path))
            dep["C"][w] = c["capacity_rps"]
            dep.setdefault("burst", {})[w] = c
            out = os.path.join(args.out, f"dp{g}", w)
            subprocess.run([sys.executable, os.path.join(HERE, "schedules.py"), "--capacity", str(c["capacity_rps"]),
                            "--requests", str(n), "--out", out], check=True, stdout=subprocess.DEVNULL)
        light = os.path.join(d, "light.jsonl")
        if os.path.exists(light):
            ref, measured, total = slo_ref(light, block_tokens)
            dep["slo_ref_s_per_block"] = round(ref, 6)
            dep["slo_ref_from"] = f"{os.path.relpath(light, REPO)}: median of {measured} measured of {total}"
        result["deployments"][f"dp{g}"] = dep
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "inputs.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "sources"}, indent=1))


if __name__ == "__main__":
    main()
