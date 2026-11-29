"""BurstGPT W1 at a mean of 1.5 C, the second real trace of the main runs (user, 2026-11-09: "主实验就是：Poisson 扫描作主图，然后
burstgpt的W1和W2作为真实trace画柱状图"), per cell: <cell>/arr_sweep/bgpt_w1_L1.5cW.npy.

W1 is flux-scheduler/tools/rebase_scenarios.py's bgpt_w1 (BurstGPT's window 1, the steadier one; start 245.7 h):
thin_windows(trace, 2700 s, 1.9, 0.9 R, 3, use)[1] * (R / C), R = min(C, 2.87), as for the cell's earlier W1 at 0.9 C,
with its time then scaled by 0.9 / 1.5 so that the mean is 1.5 C. The trace cannot be thinned to 1.5 R directly: its
windows hold about 3.1 arrivals a second and 1.5 x 2.87 is 4.3. use = 25 minutes of the 45-minute window: 0.9 R x
1,500 s is 3,874 arrivals at R = 2.87, the most a pool of 4,000 prompts allows at whole minutes, and W2's count (0.5 R
x 2,700 s), so the two traces serve the same prompts of the client's seeded order and the Oracle's tables of OT1
cover both. A trace minute lasts 60 x (R / C) x 0.6 s in the schedule.

    python m8/main/w1_arrivals.py [--dry]
"""
import contextlib
import glob
import io
import os
import sys
import time

import numpy as np

FS = os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "flux-scheduler", "tools"))
from sim_online import thin_windows  # noqa: E402

bgpt = np.load(f"{FS}/traces/BurstGPT_1_t.npy")
for d in sorted(glob.glob(f"{FS}/m8/w4/in/*_*")):
    cell = os.path.basename(d)
    if cell.startswith("costs_"):
        continue
    c = float(open(f"{d}/capacity.txt").read().split()[0])
    r = min(c, 2.87)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        a = thin_windows(bgpt, 2700.0, 1.9, 0.9 * r, 3, use=1500.0)[1] * (r / c) * (0.9 / 1.5)
    w2 = np.load(f"{d}/arr_sweep/bgpt_w2_L0.5cW.npy")
    per_min = np.histogram(a, bins=np.arange(0, a[-1] + 60, 60))[0] / 60
    # the busiest minute in the trace's own time (a 60 s window of the 15 minutes before the compression to C)
    own = np.histogram(a * (c / r) / 0.6, bins=np.arange(0, 1500 + 60, 60))[0] / 60
    pool = f"{d}/arr_oracle/oracle_pool.npy"
    covered = len(np.load(pool)) if os.path.exists(pool) else None
    print(f"{cell:24s} C {c:6.3f}: {len(a)} arrivals over {a[-1] / 60:5.1f} min, mean {len(a) / a[-1] / c:.2f} C, busiest 60 s "
          f"{per_min.max() / c:.2f} C (busiest trace minute {own.max() / (0.9 * r):.2f} x the mean); W2 {len(w2)}; "
          + ("no OT1 burst" if covered is None else f"OT1's burst {covered}: {'covered' if len(a) <= covered else 'NOT covered'}"))
    assert len(a) <= 4000
    if "--dry" in sys.argv:
        continue
    np.save(f"{d}/arr_sweep/bgpt_w1_L1.5cW.npy", a)
    open(f"{d}/SOURCE.txt", "a").write(f"arr_sweep/bgpt_w1_L1.5cW.npy: BurstGPT window 1, its first 25 min thinned to 0.9 x min(C, 2.87), "
                                       f"compressed to C and scaled by 0.9 / 1.5 (mean 1.5 C): {len(a)} arrivals over {a[-1] / 60:.1f} min; written "
                                       f"{time.strftime('%Y-%m-%d %H:%M')} by m8/main/w1_arrivals.py\n")
print(log.getvalue().strip().splitlines()[1])
