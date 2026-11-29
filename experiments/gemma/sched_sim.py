"""A plan-level simulator of the B200 engine, to compare request orders offline before any GPU run. Its numbers are
simulator estimates: they rank orders; only the GPU measures them.

    python experiments/gemma/sched_sim.py --replay <fs_estimate_check.py --out json> --profile <the profile it read> \
        [--loads 0.9 1.5] [--seeds 3] [--n 1200] [--policies fcfs lo fs oracle ...] [--engine engine.json]

Population: the calibration requests of fs_estimate_check.py's replay, each with its true forwards per block and FS's
out-of-fold estimates at every stage (admission, mask, every block boundary with the blend's parts). A run draws --n
of them with replacement and Poisson arrivals at L x C; C is the simulated capacity of the cap configuration (FS's
engine in arrival order, a burst of 1,000 at t = 0, C = 0.9 n / t_90 as fit_scheduler_inputs.py). The SLO is the
experiments': latency per block within 5 x T_full, T_full = the population's forwards a block x a forward of B_f rows.

Engine (--engine json, default: Nemotron-14B on one B200, FS's config):
  forward(n rows) = fwd_a + fwd_b n ms; a plan also costs plan_ms between plans, and prefill_a0 + a sum(p) +
  b sum(p^2) / 2000 ms for the prompts it prefills (p tokens each).
  FS-family arms (fs, oracle, and the variants): R residents, B_f rows, plans of T forwards; arrivals held until 16
  wait, the oldest has waited 1 s or fewer than B_f are resident (--prefill-batch 16, 1000 ms), then prefilled together
  in the next plan, whose decode rows are the B_f residents of lowest key; a prefilled request decodes from the next
  plan on (Nemotron's runner: decode rows start after the prefill rows).
  fcfs, lo: R = B_f, one forward a plan, prefill first (a plan with new requests only prefills); the queue in arrival
  order (fcfs) or by the true total forwards (lo, the Length-Oracle).
Keys (lower first; FS's context price 1 + B ctx / (1000 delta) on every remaining-work key):
  fs          FS's estimate: admission prior until the first forward, then the mask prior, then at block b the blend
              (1 - w_b) max(prior - spent, 1) + w_b retrieved; minus the forwards spent in the open block (floor 1)
  fsb         FS with SRPT-Bounce (Scully, Grosof and Mitzenmacher, ITCS 2022) in the blend's prior part:
              min(|prior - age|, prior), age = the forwards spent, so a request past its prior falls back instead of
              keeping the floor
  fsg         FS with --policy-estimate gittins (SageSched): the Gittins index of the same neighbours' distribution
  oracle      the true remaining forwards
  edf, edft   earliest deadline: arrival + 5 T_full x the estimated (FS's) or true blocks
  lsf, lsft   least slack: that deadline - now - the remaining forwards (estimated or true) x a full forward's time
  ffs, ffst   feasible first: FS's (or the Oracle's) key, but a request whose slack is negative (estimated or true) goes
              after every request that can still make its deadline
"""
import argparse
import json
import math
import sys

import numpy as np

ENGINE = {   # Nemotron-14B, one B200, FS's config (flux_nemotron_b200.sh); replace from the perf jobs (perf_read.py)
    "bf": 64, "r": 1024, "t": 2, "fwd_a": 5.6, "fwd_b": 0.63, "plan_ms": 1.0,
    "prefill_a0": 20.0, "prefill_a": 0.020503, "prefill_b": 0.000636,
    "ctx_cost": 0.03114, "step_ms": 0.766, "block_tokens": 32, "pbatch": 16, "pbatch_s": 1.0,
}
SLO_S = 5.0
BIG = 1e12


class Population:
    def __init__(self, replay_path, profile_path):
        rep = json.load(open(replay_path))
        z = np.load(profile_path)
        steps = {t["rid"]: t["s"] for t in json.loads(str(z["traces"]))}
        reqs = rep["requests"]
        self.n = len(reqs)
        self.rid = [r["rid"] for r in reqs]
        self.prompt = np.array([r["prompt"] for r in reqs], float)
        self.nb = np.array([r["blocks"] for r in reqs], int)
        self.adm = np.array([r["adm"] for r in reqs], float)
        self.mask = np.array([r["mask"] for r in reqs], float)
        bmax = int(self.nb.max()) + 1
        self.steps = np.zeros((self.n, bmax), int)
        for i, r in enumerate(reqs):
            s = steps[r["rid"]]
            self.steps[i, :len(s)] = s
        self.cum = np.concatenate([np.zeros((self.n, 1), int), np.cumsum(self.steps, axis=1)], axis=1)
        self.total = self.cum[np.arange(self.n), self.nb].astype(float)
        self.est = np.zeros((self.n, bmax))      # FS's estimate at boundary b (b >= 1)
        self.ret = np.zeros((self.n, bmax))      # its retrieved part
        self.w = np.zeros(bmax)
        self.gittins = "adm_g" in reqs[0]         # --policy-estimate gittins values (fsg)
        if self.gittins:
            self.adm_g = np.array([r["adm_g"] for r in reqs], float)
            self.mask_g = np.array([r["mask_g"] for r in reqs], float)
            self.est_g = np.zeros((self.n, bmax))
        for s in rep["states"]:
            i, b = s["i"], s["b"]
            self.est[i, b] = s["est"]
            self.ret[i, b] = s["ret"]
            self.w[b] = s["w"]
            if self.gittins:
                self.est_g[i, b] = s["est_g"]
        self.fbar = float(self.steps.sum() / self.nb.sum())


def capacity_of(times, n):
    """C = 0.9 n / t_90 (fit_scheduler_inputs.py)."""
    t = np.sort(times)
    return 0.9 * n / t[int(math.ceil(0.9 * n)) - 1]


def simulate(pop, eng, policy, pid, arrive, t_full):
    """One run: request j is population request pid[j], arriving at arrive[j]. Returns finish times."""
    n = len(pid)
    bf = eng["bf"]
    fs_family = policy not in ("fcfs", "lo")
    R = eng["r"] if fs_family else bf
    T = eng["t"] if fs_family else 1
    fwd = lambda rows: eng["fwd_a"] + eng["fwd_b"] * rows
    full_fwd = fwd(bf)
    b = np.zeros(n, int)            # blocks done
    inb = np.zeros(n, int)          # forwards into the open block
    first = np.zeros(n, bool)       # the first forward ran (mask estimate known)
    status = np.zeros(n, int)       # 0 future, 1 held (prefill batch), 2 to prefill, 3 decoding, 4 done
    finish = np.full(n, np.nan)
    prompt = pop.prompt[pid]
    nb = pop.nb[pid]
    steps = pop.steps[pid]
    total = pop.total[pid]
    cum = pop.cum[pid]
    price_of = lambda idx, bb: 1.0 + eng["ctx_cost"] * (prompt[idx] + eng["block_tokens"] * bb) / (1000.0 * eng["step_ms"])
    lo_key = total                   # the Length-Oracle: true total forwards
    now, nxt = 0.0, 0
    held_since = []
    order = np.argsort(arrive, kind="stable")

    def prefill_ms(idx):
        p = prompt[idx]
        return eng["prefill_a0"] + eng["prefill_a"] * p.sum() + eng["prefill_b"] * (p * p).sum() / 2000.0

    def fs_value(idx, bounce=False, gittins=False):
        pi = pid[idx]
        bb = b[idx]
        if gittins:                                               # --policy-estimate gittins
            v = np.where(~first[idx], pop.adm_g[pi], pop.mask_g[pi])
            at = bb >= 1
            v = np.where(at, pop.est_g[pi, bb], v)
            v = np.where(inb[idx] > 0, np.maximum(v - inb[idx], 1.0), v)
            return v * price_of(idx, bb)
        v = np.where(~first[idx], pop.adm[pi], pop.mask[pi])
        at = bb >= 1
        if at.any():
            ii, kk = pi[at], bb[at]
            if bounce:
                age = cum[idx[at], kk] + inb[idx[at]]
                prior = pop.mask[ii]
                w = pop.w[kk]
                pr = np.minimum(np.abs(prior - age), prior)
                v_at = (1.0 - w) * np.maximum(pr, 1.0) + w * np.maximum(pop.ret[ii, kk] - inb[idx[at]], 1.0)
                v = v.copy()
                v[at] = v_at
                return v * price_of(idx, bb)
            v = v.copy()
            v[at] = pop.est[ii, kk]
        v = np.where(inb[idx] > 0, np.maximum(v - inb[idx], 1.0), v)
        return v * price_of(idx, bb)

    def true_rem(idx):
        return (total[idx] - cum[idx, b[idx]] - inb[idx]).astype(float)

    def keys(idx):
        if policy == "cap":                                       # the cap configuration: arrival order
            return arrive[idx]
        if policy == "fs":
            return fs_value(idx)
        if policy == "fsb":
            return fs_value(idx, bounce=True)
        if policy == "fsg":
            return fs_value(idx, gittins=True)
        if policy == "oracle":
            return true_rem(idx) * price_of(idx, b[idx])
        est_rem = fs_value(idx) / price_of(idx, b[idx])                  # FS's remaining forwards, unpriced
        if policy in ("edf", "lsf", "ffs"):
            rem = est_rem
            blocks = b[idx] + rem / pop.fbar
        else:
            rem = true_rem(idx)
            blocks = nb[idx].astype(float)
        deadline = arrive[idx] + SLO_S * t_full * blocks
        slack = deadline - now - rem * full_fwd / 1000.0
        if policy in ("edf", "edft"):
            return deadline
        if policy in ("lsf", "lsft"):
            return slack
        base = fs_value(idx) if policy == "ffs" else true_rem(idx) * price_of(idx, b[idx])
        return np.where(slack >= 0, base, BIG + base)

    while True:
        while nxt < n and arrive[order[nxt]] <= now:          # arrivals
            j = order[nxt]
            status[j] = 1
            held_since.append(arrive[j])
            nxt += 1
        resident = np.flatnonzero((status == 2) | (status == 3))
        held = np.flatnonzero(status == 1)
        if fs_family:
            if len(held) and (len(held) >= eng["pbatch"] or now - arrive[held].min() >= eng["pbatch_s"]
                              or len(resident) < bf):
                room = max(R - len(resident), 0)
                take = held[np.argsort(arrive[held], kind="stable")][:room]
                status[take] = 2
        else:
            room = R - len(resident)
            if len(held) and room > 0:
                key = arrive[held] if policy == "fcfs" else lo_key[held]
                take = held[np.argsort(key, kind="stable")][:room]
                status[take] = 2
        new = np.flatnonzero(status == 2)
        dec = np.flatnonzero(status == 3)
        if len(new) == 0 and len(dec) == 0:
            if nxt >= n and not len(np.flatnonzero(status == 1)):
                break
            if len(np.flatnonzero(status == 1)):              # held arrivals: wait for the release rule
                now = min(arrive[order[nxt]] if nxt < n else np.inf,
                          arrive[np.flatnonzero(status == 1)].min() + eng["pbatch_s"])
            else:
                now = arrive[order[nxt]]
            continue
        t = now + eng["plan_ms"] / 1000.0
        if not fs_family and len(new):                        # prefill first: a plan that only prefills
            t += prefill_ms(new) / 1000.0
            status[new] = 3
            now = t
            continue
        if len(new):
            t += prefill_ms(new) / 1000.0
        rows = dec
        if len(dec) > bf:
            k = keys(dec)
            rows = dec[np.argpartition(k, bf - 1)[:bf]]
        live = rows.copy()
        for _ in range(T):
            if not len(live):
                break
            t += fwd(len(live)) / 1000.0
            inb[live] += 1
            first[live] = True
            doneb = inb[live] >= steps[live, b[live]]
            if doneb.any():
                fin = live[doneb]
                b[fin] += 1
                inb[fin] = 0
                over = fin[b[fin] >= nb[fin]]
                if len(over):
                    status[over] = 4
                    finish[over] = t
                    live = live[status[live] != 4]
        status[new] = 3
        now = t
    return finish


def stats(pop, pid, arrive, finish, t_full, warm=0.1):
    order = np.argsort(arrive, kind="stable")
    keep = order[int(math.ceil(warm * len(order))):]
    lat = finish[keep] - arrive[keep]
    nb = pop.nb[pid[keep]]
    per_block = lat / nb
    slo = per_block <= SLO_S * t_full
    out = {"mean": float(np.nanmean(lat)), "p90": float(np.nanpercentile(lat, 90)), "slo": float(np.mean(slo))}
    for lo_, hi in ((1, 7), (8, 31), (32, 64)):
        sel = (nb >= lo_) & (nb <= hi)
        out[f"miss_{lo_}_{hi}"] = float(1 - slo[sel].mean()) if sel.any() else float("nan")
        out[f"lat_{lo_}_{hi}"] = float(np.mean(lat[sel])) if sel.any() else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--engine", help="a json of engine parameters replacing the defaults (the docstring)")
    ap.add_argument("--loads", nargs="+", type=float, default=[0.9, 1.0, 1.25, 1.5, 2.0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--policies", nargs="+", default=["fcfs", "lo", "fs", "fsb", "oracle", "edf", "lsf", "ffs",
                                                      "edft", "lsft", "ffst"])
    ap.add_argument("--json")
    args = ap.parse_args()
    eng = dict(ENGINE)
    if args.engine:
        eng.update(json.load(open(args.engine)))
    pop = Population(args.replay, args.profile)
    t_full = pop.fbar * (eng["fwd_a"] + eng["fwd_b"] * eng["bf"]) / 1000.0
    rng = np.random.default_rng(0)
    burst = rng.integers(0, pop.n, 1000)               # the cap configuration's burst, in arrival order
    C = capacity_of(simulate(pop, eng, "cap", burst, np.arange(1000) * 1e-9, t_full), 1000)
    print(f"population {pop.n} requests, {pop.fbar:.2f} forwards a block, {pop.nb.mean():.1f} blocks a request; "
          f"T_full {t_full:.3f} s; simulated C {C:.3f} requests/s; engine {eng}")
    res = {}
    for L in args.loads:
        print(f"\nload {L} C: mean latency (s) | P90 | SLO | miss 1-7 / 8-31 / 32-64 blocks | mean latency 1-7 / 8-31 / "
              f"32-64 (seeds {args.seeds})")
        for pol in args.policies:
            runs = []
            for seed in range(args.seeds):
                r = np.random.default_rng(1000 + seed)
                pid = r.integers(0, pop.n, args.n)
                arrive = np.cumsum(r.exponential(1.0 / (L * C), args.n))
                f = simulate(pop, eng, pol, pid, arrive, t_full)
                runs.append(stats(pop, pid, arrive, f, t_full))
            m = {k: float(np.mean([x[k] for x in runs])) for k in runs[0]}
            res[f"{L}/{pol}"] = m
            print(f"  {pol:7s} {m['mean']:7.2f} | {m['p90']:7.2f} | {m['slo']:.3f} | {m['miss_1_7']:.3f} "
                  f"{m['miss_8_31']:.3f} {m['miss_32_64']:.3f} | {m['lat_1_7']:6.1f} {m['lat_8_31']:6.1f} "
                  f"{m['lat_32_64']:6.1f}", flush=True)
    if args.json:
        json.dump({"engine": eng, "C": C, "t_full": t_full, "results": res}, open(args.json, "w"))


if __name__ == "__main__":
    main()
