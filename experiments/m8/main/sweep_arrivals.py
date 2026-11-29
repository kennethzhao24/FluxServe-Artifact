"""The load sweep's schedules (user, 2026-11-09: "主实验可以跑负载扫描了", loads 0.5 ... 2.0), per cell: <cell>/arr_sweep/.

pois_L<load>cW.npy for load = 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0: Poisson arrivals at load x C, C the cell's
capacity.txt. Every load of a cell is ONE draw of N unit-mean gaps (seed 302) divided by load x C, so the gaps only scale
with the load. The load client serves the first len(arrivals) prompts of its seeded order of the pool (seed 0), so with
one N every load serves the same requests in the same order. (flux-scheduler/tools/rebase_scenarios.py gives the same
requests in the same order too, but draws the gaps anew per load, seed 300 + the load's index.) Seed 302 is the draw of
the earlier Poisson 1.5 C schedules, which are these files' first requests at load 1.5.

N: 4,000 on the LLaDA models (the whole pool). 1,200 on Diffusion-Gemma and 600 on Nemotron-8B, whose pools also hold
4,000 prompts a workload but whose C is 4.7-8.8 and 1.4-2.5 req/s: a sweep's nine loads take about 10.4 N / C per
policy, and five policies of a cell share one GPU of one job. After the 10% warm-up the P90 rests on 108 and 54
requests and the P99 on 11 and 5, so those models' P99 is indicative only.
bgpt_w2_L0.5cW.npy is the cell's W2 schedule (the trace-driven one, flux-scheduler/tools/rebase_scenarios.py's), linked
from <cell>/arr where a cell has that directory and left as it is otherwise.

    python m8/main/sweep_arrivals.py [--dry]
"""
import glob
import os
import sys
import time

import numpy as np

FS = os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LOADS = ("0.5", "0.75", "0.9", "1.0", "1.1", "1.25", "1.5", "1.75", "2.0")
N = {"llada20_b32": 4000, "llada21_b32s": 4000, "llada22_b32": 4000, "gemma_w3": 1200, "nemotron8": 600}
for d in sorted(glob.glob(f"{FS}/m8/w4/in/*_*")):
    cell = os.path.basename(d)
    if cell.startswith("costs_"):
        continue
    n = N[cell.split("_", 1)[1]]
    c = float(open(f"{d}/capacity.txt").read().split()[0])
    gaps = np.random.default_rng(302).exponential(1.0, n)
    if os.path.exists(f"{d}/arr_heavy/pois_L1x1.5cW.npy"):       # the two-point schedule, where a cell still has it
        old = np.load(f"{d}/arr_heavy/pois_L1x1.5cW.npy")
        k = min(n, len(old))
        assert np.allclose(np.cumsum(gaps)[:k] / (1.5 * c), old[:k], rtol=1e-9, atol=1e-6), f"{cell}: not the earlier draw"
    w2f = next((f for f in (f"{d}/arr/bgpt_w2_L0.5cW.npy", f"{d}/arr_sweep/bgpt_w2_L0.5cW.npy") if os.path.exists(f)), None)
    w2 = np.load(w2f) if w2f else None
    print(f"{cell:24s} C {c:6.3f}, N {n}: arrivals last {np.cumsum(gaps)[-1] / (0.5 * c) / 60:5.1f} min at 0.5 C ... "
          f"{np.cumsum(gaps)[-1] / (2.0 * c) / 60:5.1f} min at 2.0 C; "
          + (f"W2 {len(w2)} arrivals over {w2[-1] / 60:.1f} min" if w2 is not None else "no W2 schedule"))
    if "--dry" in sys.argv:
        continue
    os.makedirs(f"{d}/arr_sweep", exist_ok=True)
    for load in LOADS:
        np.save(f"{d}/arr_sweep/pois_L{load}cW.npy", np.cumsum(gaps) / (float(load) * c))
    if not os.path.lexists(f"{d}/arr_sweep/bgpt_w2_L0.5cW.npy") and os.path.exists(f"{d}/arr/bgpt_w2_L0.5cW.npy"):
        os.symlink(f"{d}/arr/bgpt_w2_L0.5cW.npy", f"{d}/arr_sweep/bgpt_w2_L0.5cW.npy")
    open(f"{d}/SOURCE.txt", "a").write(f"arr_sweep/: Poisson at {', '.join(LOADS)} x C, {n} requests, one draw of gaps (seed 302) "
                                       f"scaled; W2 linked; written {time.strftime('%Y-%m-%d %H:%M')} by m8/main/sweep_arrivals.py\n")
