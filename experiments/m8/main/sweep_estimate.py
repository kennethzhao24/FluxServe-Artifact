"""Time estimates of the load sweep's jobs (m8/main/submit_main.sh), from the cells' C and schedules.

Per server: a start (4 min for a model's first on its GPU, 1 min after: C1's and C2's logs), then per schedule the
arrivals' span plus the queue's drain: a Poisson load of N requests lasts about N / (min(load, 1) C), W2 (mean 0.5 C)
its trace's length, W1 (mean 1.5 C) its arrivals / C; 0.3 min a schedule for the client's start and the tail. A capacity reference is 1,000 requests at t = 0
(1,000 / C); a light run 300 requests at 0.2 C. The baselines at R = B_f may drain an overload slower than C: not
modelled, the limits leave a quarter above the estimate.

    python m8/main/sweep_estimate.py
"""
import os

import numpy as np

FS = os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
NAME = {"20": "llada20_b32", "21": "llada21_b32s", "22": "llada22_b32", "g": "gemma_w3", "n": "nemotron8"}
LOADS = (0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0)    # without 0.5 C and 0.75 C from 2026-11-10 (user: "去掉0.5的", "0.75也一起去掉吧")
ARMS = 5
ARMS_OF = {"p1d": 1, "p1b": 4}     # a job with fewer arms a cell (p1d: the DWS arm alone, after its capacity reference)
# job: (GPU 0's pieces, GPU 1's pieces); a piece is workload/model/mode (all: W2, W1 and the loads; sw: the loads;
# tr: the two traces) or LT/model
JOBS = {"p1": ("chat/20/all", "reasoning/20/all LT/20"),
        "l2": ("chat/22/all", "chat/21/all LT/21"),
        "l3": ("reasoning/21/all reasoning/22/all LT/22", "chat/g/tr"),
        "g1": ("chat/g/sw", "reasoning/g/all LT/g"),
        "n1": ("chat/n/sw", "chat/n/tr"),
        "n2": ("reasoning/n/tr", "reasoning/n/sw LT/n"),
        "p1d": ("chat/20/all", "reasoning/20/all"),
        # p1b: LLaDA2.0's FS and its three baselines in SGLang's execution; the baselines also run 0.5 C and
        # 0.75 C and may drain an overload slower than this estimate assumes (submit_main.sh has the limit)
        "p1b": ("chat/20/all", "reasoning/20/all")}


def cell(w, m):
    d = f"{FS}/m8/w4/in/{w}_{NAME[m]}"
    return d, float(open(f"{d}/capacity.txt").read().split()[0])


def piece(p, seen, arms=ARMS):
    """Minutes of one piece; ``seen``: the models already started on this GPU."""
    a = p.split("/")
    first = 0.0 if a[1] in seen else 3.0            # a model's first start takes 4 min, not 1
    seen.add(a[1])
    if a[0] == "LT":
        d, c = cell("mixed", a[1])
        return first + 1.0 + np.load(f"{d}/arr_light/pois_L0.2cW.npy")[-1] / 60 + 0.5
    d, c = cell(a[0], a[1])
    n = len(np.load(f"{d}/arr_sweep/pois_L1.0cW.npy"))
    sweep = sum(n / (min(x, 1.0) * c) / 60 + 0.3 for x in LOADS) if a[2] in ("all", "sw") else 0.0
    w2 = np.load(f"{d}/arr_sweep/bgpt_w2_L0.5cW.npy")[-1] / 60 + 1.0 if a[2] in ("all", "tr") else 0.0
    w1 = len(np.load(f"{d}/arr_sweep/bgpt_w1_L1.5cW.npy")) / c / 60 + 0.5 if a[2] in ("all", "tr") else 0.0
    return first + (1.0 + 1000 / c / 60 + 0.5) + arms * (1.0 + sweep + w2 + w1)


total = 0.0
for job, lanes in JOBS.items():
    hours = []
    for lane in lanes:
        seen = set()
        hours.append(sum(piece(p, seen, ARMS_OF.get(job, ARMS)) for p in lane.split()) / 60)
    total += max(hours) if job not in ("p1", "p1b") else 0.0   # p1 ran on 2026-11-10 (3702487); p1b is extra
    print(f"{job}: GPU 0 {hours[0]:.2f} h ({lanes[0]}), GPU 1 {hours[1]:.2f} h ({lanes[1]}); job {max(hours):.2f} h, "
          f"x 1.25 = {max(hours) * 1.25:.2f} h, about {2 * max(hours):.1f} SUs")
print(f"total without p1 {total:.1f} node-hours, about {2 * total:.0f} SUs")
