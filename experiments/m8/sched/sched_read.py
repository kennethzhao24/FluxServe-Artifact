"""sched_read.py (2026-10-31): the reader of the scheduling runs agreed with the user (dev_guide 10.251):
the complete method FS = one priority formula (prefill + w x decode with row contention; no guard), FCFS paired on the
same GPU, three request orders, the Oracle with the same formula and the true work, the estimator's ladder (admission,
first forward, block boundaries) under the formula, and the SLO on the per-block latency against the light load.

Ratios are FCFS / policy (above 1: better than FCFS). The first 10% of each schedule's arrivals are warm-up. Requests are
paired by task and arrival across policies. Intervals are paired bootstrap 95% (10,000 resamples).

    python m8/sched/sched_read.py p0 <run dir>
    python m8/sched/sched_read.py main <run dir> [<run dir> ...] --model 20|20h|21|22|g|n

Tags: a run's TAGSUF names its model, policy and order: _p20FC / _p20DC / _p20FS (P0's LLaDA2.0 pilot: FCFS, the decode
term alone, the formula), _pgFC / _pgFS (Gemma's pilot), _p21cap / _p22cap (capacity on src_q73), _p21eval / _pneval
(Oracle traces), _p<m>LT (light load); _m<m><arm>o<k> for the main tables, arm in FC, FS, OR, A (prompt estimate),
M (+ mask vector); FS is the ladder's top rung (+ the blend).
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

FS = os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, f"{FS}/m4")
sys.path.insert(0, f"{FS}/m8/short")
from capacity90 import capacity  # noqa: E402
from report_sched import gsm8k  # noqa: E402
from sl_read import METRICS, bootstrap, errors, geo, measured, paired, stats, values  # noqa: E402

BLOCK = {"20": 64, "20h": 64, "21": 64, "22": 64, "g": 256, "n": 32, "nf": 32}
BF = {"20": 128, "20h": 128, "21": 128, "22": 128, "g": 32, "n": 64, "nf": 64}
C0 = {"20": 10.630, "20h": 10.630, "21": 15.401, "22": 22.160, "g": 5.899, "n": 1.056,   # the inputs before P0 (its rule (d))
      "nf": 1.163}   # 2026-11-06: Nemotron's inputs on f502990 (m8/short/nemotron_c4k_f502: RS3's capacity references), RS3b
C = dict(C0, **{"21": 14.568})   # LLaDA2.1 rebased on src_q73 by P0 (d) (14.568 = 0.946 x 15.401; user 2026-10-31: "按1来吧")
NAME = {"20": "LLaDA2.0-mini", "20h": "LLaDA2.0-mini (1.1-1.3 C)", "21": "LLaDA2.1-mini", "22": "LLaDA2.2-mini",
        "g": "Diffusion-Gemma", "n": "Nemotron-Labs-Diffusion-14B", "nf": "Nemotron-Labs-Diffusion-14B (f502990 inputs, C 1.163)"}
SLO_S = (2, 5, 10)
REF = f"{FS}/m8/sched/slo_ref.json"     # the light load's per-block latency per model (written by p0)
SCHED = r"(?:bgpt|azcode|pois)_\S+?c(?:W|\d+)"


def runs_of(dirs, suffix):
    """{schedule: (dir, tag, rows sorted by arrival)} of the runs whose tag ends with ``suffix``, and the cap path."""
    out, cap = {}, None
    for d in dirs:
        for path in glob.glob(os.path.join(d, f"*{suffix}_*.jsonl")) + glob.glob(os.path.join(d, f"*{suffix}.jsonl")):
            name = os.path.basename(path)[:-len(".jsonl")]
            if name.endswith(f"{suffix}_cap"):
                cap = path
                continue
            m = re.match(rf"(.*{re.escape(suffix)})_({SCHED})$", name)
            if not m:
                continue
            rows = sorted((json.loads(x) for x in open(path) if x.strip()), key=lambda r: r["arrival_s"])
            out[m.group(2)] = (d, m.group(1), rows)
    return out, cap


def run_c(dirs, fs_stem):
    """The C the run's schedules were built from (2026-11-06): capacity.txt of the data dir of the FS entries whose tag
    starts with fs_stem (their BOOSTMS_FILE's dir), read from each run dir's LANES; None when no LANES names one. The
    readers' constants (C, MIXC) went stale twice (Diffusion-Gemma's 5.899 for gemma_c2k_fi8's 6.059; MI2's mix C for
    MX1's), so (v2) compares a capacity reference with the job's own C."""
    found = set()
    for d in dirs:
        path = os.path.join(d, "LANES")
        if not os.path.exists(path):
            continue
        for line in open(path):
            if "=" not in line:
                continue
            for e in line.split("=", 1)[1].split(";"):
                kv = dict(x.split("=", 1) for x in e.split() if "=" in x)
                if kv.get("TAGSUF", "").startswith(fs_stem) and "BOOSTMS_FILE" in kv:
                    f = os.path.join(os.path.dirname(kv["BOOSTMS_FILE"]), "capacity.txt")
                    if os.path.exists(f):
                        found.add((float(open(f).read().split()[0]), os.path.dirname(f)))
    if len(found) > 1:
        print(f"  (the runs' FS entries name {len(found)} data dirs: {sorted(found)})")
    return sorted(found)[0] if found else None


def cc_caps(dirs, stem, orders, parts=("", "a", "b")):
    """{order: [cap paths]} of the capacity references (the reruns since 2026-11-05: FCFS on FS's engine, 1,000 at t = 0,
    no schedule; tags <stem><order><part>, e.g. _m20CCo0, _x22CCo0a)."""
    out = {}
    for k in orders:
        for part in parts:
            _, cap = runs_of(dirs, f"{stem}{k}{part}")
            if cap:
                out.setdefault(k, []).append(cap)
    return out


def gpu_of(path):
    """The GPU whose lane log started the run of ``path`` (lanes5.sbatch: lane_gpu<g>.log), or '?'."""
    d, name = os.path.split(path)
    tag = re.sub(r"_(cap|" + SCHED + r")\.jsonl$", "", name)
    for g in (0, 1):
        log = os.path.join(d, f"lane_gpu{g}.log")
        if os.path.exists(log) and f"=== {tag} ready" in open(log, errors="replace").read():
            return g
    return "?"


def blocks(r, block):
    return max(1, math.ceil((r.get("out_tokens") or 0) / block))


def per_block(rows, block):
    return np.array([r["latency_s"] / blocks(r, block) for r in rows if r.get("ok")], float)


def slo(rows, block, ref):
    """Shares of the measured requests whose latency per output block is within s x the light load's median."""
    v = per_block(measured(rows), block)
    return [float((v <= s * ref).mean()) if len(v) else float("nan") for s in SLO_S]


def health(d, tag, rows):
    """(requests, ok, at the cap, server error lines)."""
    n_err, first = errors(d, tag)
    return len(rows), sum(1 for r in rows if r.get("ok")), sum(1 for r in rows if r.get("finish_reason") == "length"), \
        (n_err or 0), first


def w_of(d, tag, bf, theta=0.9, tau=5.0, floor=0.01):
    """The formula's w along a run's plan timing (observe_plan's rule), averaged over the time of plans with full rows."""
    p = os.path.join(d, f"{tag}_timing.jsonl")
    if not os.path.exists(p):
        return float("nan")
    T = sorted((json.loads(x) for x in open(p) if x.strip()), key=lambda r: r["t"])
    w, t0, num, den = 0.0, None, 0.0, 0.0
    for r in T:
        full = 1.0 if r["rows"] >= theta * bf else 0.0
        dt = 0.0 if t0 is None else max(r["t"] - t0, 0.0)
        t0 = r["t"]
        w += -math.expm1(-dt / tau) * (full - w)
        if full:
            dur = r.get("exec_ms", 0.0) / 1000.0
            num += max(w, floor) * dur
            den += dur
    return num / den if den else float("nan")


def flags(d, tag):
    """The policy settings the inside script put into the run's tag (it appends each only when its variable is set):
    the policy, _mask (the mask profile), _blend, _pf (prefill cost), _cc (context cost), _rc (row contention: the
    formula's w), _rp (retract by priority), _bst (the guard)."""
    pol = re.search(r"_(srpt|oracle|spf|native|fcfs)_", tag)
    marks = [k for k in ["mask", "blend", "pf", "cc", "rc", "rp", "bst"] if re.search(rf"_{k}(?:_|\d|$)", tag)]
    # LLaDA2.0's tag template in inside_ov5.sh leaves out _mask and _blend although it passes both flags (P0, 2026-10-31):
    # read them from the policy log's events instead (a "mask_vector" per request, one "blend" record at start).
    log = os.path.join(d, f"{tag}_policy.jsonl")
    if os.path.exists(log):
        kinds = set()
        with open(log) as f:
            for i, line in enumerate(f):
                if i > 20000:
                    break
                k = re.search(r'"kind": "([a-z_]+)"', line)
                if k:
                    kinds.add(k.group(1))
        for k, ev in (("mask", "mask_vector"), ("blend", "blend")):
            if ev in kinds and k not in marks:
                marks.insert(0 if k == "mask" else 1, k)
    elif os.path.exists(os.path.join(d, "LANES")):
        # runs without the policy log (NOPOLICYLOG=1, after DG1): the lane entry of this tag's TAGSUF names the variables
        suf = re.search(r"(_[A-Za-z0-9]+)$", tag)
        for entry in re.split(r"[;\n]", open(os.path.join(d, "LANES")).read()) if suf else []:
            if re.search(rf"TAGSUF={re.escape(suf.group(1))}(\s|$)", entry):
                for k, var in (("mask", "MASK_PROFILE="), ("blend", "BLEND=1")):
                    if var in entry and k not in marks:
                        marks.insert(0 if k == "mask" else 1, k)
                break
    return (pol.group(1) if pol else "?") + ("+" + "+".join(marks) if marks else "")


def fmt(x, digits=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def compare(base, other, boot, seed):
    """FCFS / policy per metric with the paired bootstrap interval; (ratios, lo, hi, n pairs)."""
    a, b = paired(base, other)
    r = stats(*values(a)) / stats(*values(b))
    lo, hi = bootstrap(base, other, boot, seed=seed)
    return r, lo, hi, len(a)


def load_ref():
    return json.load(open(REF)) if os.path.exists(REF) else {}


# ------------------------------------------------------------------------------------------------------------- P0
def read_p0(run, boot):
    p = print
    p(f"# P0 read: {run}\n")
    ref = {}
    # light loads -> the SLO reference
    p("## (f) the light load (Poisson 0.2 C, FCFS, order 0): the model's unloaded latency per output block\n")
    for m in ["20", "21", "22", "g", "n"]:
        rs, _ = runs_of([run], f"_p{m}LT")
        if not rs:
            p(f"- {NAME[m]}: missing")
            continue
        (d, tag, rows), = rs.values()
        n, ok, cap, err, first = health(d, tag, rows)
        v = per_block(measured(rows), BLOCK[m])
        ref[m] = float(np.median(v))
        lat = np.array([r["latency_s"] for r in measured(rows) if r.get("ok")])
        p(f"- {NAME[m]}: {ok}/{n} ok, {err} server error lines; per-block latency median {ref[m]:.3f} s "
          f"(P10 {np.percentile(v, 10):.3f}, P90 {np.percentile(v, 90):.3f}); latency mean {lat.mean():.2f} s")
    ref["20h"] = ref.get("20")
    if all(ref.get(m) for m in ["20", "21", "22", "g", "n"]):
        json.dump(ref, open(REF, "w"), indent=1)
        p(f"\n  written {REF}")
    # capacity on src_q73
    p("\n## (d) LLaDA2.1 / 2.2 on src_q73: capacity90 of 1,000 at t = 0 against their C (rule: within 3%)\n")
    for m in ["21", "22"]:
        caps = glob.glob(os.path.join(run, f"*_p{m}cap_cap.jsonl"))
        if not caps:
            p(f"- {NAME[m]}: missing")
            continue
        c, _, _ = capacity(caps[0])
        verdict = "holds: keep the inputs" if abs(c / C0[m] - 1) <= 0.03 else "MOVED: rebase before J1"
        p(f"- {NAME[m]}: {c:.3f} req/s = {c / C0[m]:.3f} x C {C0[m]} -> {verdict}")
    # Oracle tables
    p("\n## (e) Oracle tables (rule: 5,845 requests each)\n")
    for name in ["llada21_c2k", "nemotron_c4k_q86"]:
        f = f"{FS}/m5/oracle/oracle_{name}.json"
        p(f"- {f}: " + (f"{len(json.load(open(f)))} requests" if os.path.exists(f) else "missing"))
    # pilots
    for m, arms in (("20", ["FC", "DC", "FS"]), ("g", ["FC", "FS"])):
        p(f"\n## (a-c) pilot, {NAME[m]}: FCFS, " + ("the decode term alone (DC), " if "DC" in arms else "")
          + "the complete formula (FS)\n")
        R = {a: runs_of([run], f"_p{m}{a}")[0] for a in arms}
        for a in arms:
            for s, (d, tag, rows) in sorted(R[a].items()):
                n, ok, cap, err, first = health(d, tag, rows)
                p(f"- {a} {s}: {ok}/{n} ok, {cap} at the cap, {err} server error lines {first}")
            if R[a]:
                d, tag, _ = next(iter(R[a].values()))
                if a != "FC":
                    p(f"  {a} flags: {flags(d, tag)}; w over full-row time {fmt(w_of(d, tag, BF[m]), 2)}")
        for s in sorted(R["FC"]):
            line = [f"  {s}:"]
            for a in arms[1:]:
                if s not in R[a]:
                    continue
                r, lo, hi, k = compare(R["FC"][s][2], R[a][s][2], boot, seed=1)
                line.append(f"FCFS/{a} mean {r[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] P90 {r[1]:.3f}")
            if "DC" in arms and s in R["DC"] and s in R["FS"]:
                r, lo, hi, k = compare(R["DC"][s][2], R["FS"][s][2], boot, seed=2)
                rule = "within 5%" if 0.95 <= r[0] <= 1.05 else ("formula BETTER" if r[0] > 1.05 else "formula WORSE: stop")
                line.append(f"| DC/FS mean {r[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] -> {rule}")
            p(" ".join(line))


# ----------------------------------------------------------------------------------------------------------- main
# The SLO reference per model (user, 2026-11-07, after RS3b measured every model's light load on f502990: "slo参考选大的那个
# 就行"): the larger of the earlier engines' reference and f502990's. LLaDA2.0 / 2.1 / 2.2 keep P0's 20 / 21 / 22 (f502990's
# 0.4075 / 0.2028 / 0.1747 s are smaller) and Nemotron P0's n (f502990's nf 0.4490 s); Diffusion-Gemma takes g_f502990
# (0.2805 s; GS1's gf on 9b5b5eb, 0.2774 s, was used from 2026-11-06 until this choice). Keys of m8/sched/slo_ref.json; a
# model not named here uses its own key. read_main, read_mix and m8/judge/result_table.py take it from here.
SLO_MODEL = {"g": "g_f502990", "nf": "n"}


def read_main(dirs, m, boot):
    p = print
    own = run_c(dirs, f"_m{m}FSo")
    key = SLO_MODEL.get(m, m)
    ref = load_ref().get(key)
    p(f"# {NAME[m]}: FCFS, FS (the complete formula), Oracle; orders 0-2; baselines DWS / SPF / MLFQ where run; "
      f"runs {' '.join(dirs)}\n")
    if not ref:
        p(f"(no SLO reference {key} in {REF}: SLO columns are n/a)\n")
    else:
        p(f"(SLO reference {key}: the light load's median latency per block, {ref:.4f} s)\n")
    R = {}
    for arm in ["FC", "FS", "OR", "A", "M", "FB", "DW", "SP", "ML"]:   # FB/DW/SP/ML: the baseline jobs (jb_common.sh)
        for k in range(3):
            # one GPU's run, or a schedule set split over the two GPUs (tags ending a / b: each needs its own logs)
            rs, caps = {}, []
            for part in ("", "a", "b"):
                r_, cap = runs_of(dirs, f"_m{m}{arm}o{k}{part}")
                rs.update(r_)
                caps += [cap] if cap else []
            if rs:
                R[(arm, k)] = (rs, caps)
    scheds = sorted({s for (rs, _) in R.values() for s in rs})
    # validity
    p("## (v1) every request completes, no server error; requests at the cap; GSM8K against FCFS (0.03)\n")
    for (arm, k), (rs, cap) in sorted(R.items()):
        bad = []
        for s, (d, tag, rows) in sorted(rs.items()):
            n, ok, capn, err, first = health(d, tag, rows)
            if ok < n or err:
                bad.append(f"{s}: {ok}/{n} ok, {err} errors {first}")
        p(f"- {arm} order {k}: {len(rs)} schedules" + ("; " + "; ".join(bad) if bad else ", all complete, no error"))
    gs = {}
    for (arm, k), (rs, _) in R.items():
        for s, (d, tag, rows) in rs.items():
            right, n = gsm8k(os.path.join(d, f"{tag}_{s}.jsonl"))
            if n:
                gs[(arm, k, s)] = right / n
    low = [f"{a} o{k} {s}: {v:.3f} vs {gs[('FC', k, s)]:.3f}" for (a, k, s), v in gs.items()
           if a != "FC" and ("FC", k, s) in gs and v < gs[("FC", k, s)] - 0.03]
    low_fs = [f"{a} o{k} {s}: {v:.3f} vs {gs[('FS', k, s)]:.3f}" for (a, k, s), v in gs.items()
              if a != "FS" and ("FS", k, s) in gs and v < gs[("FS", k, s)] - 0.03]
    if gs:
        p(f"  GSM8K {min(gs.values()):.3f}-{max(gs.values()):.3f} per run; more than 0.03 below FCFS: "
          + ("; ".join(low) if low else "none") + "; more than 0.03 below FS (same order and schedule): "
          + ("; ".join(low_fs) if low_fs else "none"))
    p("\n## (v2) FCFS's t = 0 capacity on each GPU against C (3%; the reruns since 2026-11-05: the capacity references)\n")
    own = run_c(dirs, f"_m{m}FSo")
    cm = own[0] if own else C[m]
    p(f"- the schedules' C: {cm} req/s" + (f" ({own[1].split('/fluxsched/')[-1]}/capacity.txt)" if own else " (the reader's constant)"))
    refs = sorted(cc_caps(dirs, f"_m{m}CCo", range(3)).items())
    if not refs:
        p("- no capacity reference in these runs")
    for k, caps in refs:
        for cap in caps:
            c, _, _ = capacity(cap)
            p(f"- capacity reference {os.path.basename(cap)[:-len('_cap.jsonl')][-9:]} (FCFS on FS's engine, GPU "
              f"{gpu_of(cap)}): {c:.3f} req/s = {c / cm:.3f} x C" + ("" if abs(c / cm - 1) <= 0.03 else "  (loads moved)"))
    for (arm, k), (rs, caps) in sorted(R.items()):
        for cap in caps:
            c, _, _ = capacity(cap)
            p(f"- {arm} order {k} ({os.path.basename(cap)[-24:]}): {c:.3f} req/s = {c / cm:.3f} x C"
              + ("" if abs(c / cm - 1) <= 0.03 else "  (loads moved)"))
    # main ratios
    p("\n## (m1) FCFS / policy per schedule and order (paired bootstrap 95%); SLO attainment at s = 2 / 5 / 10\n")
    gains = {}
    for s in scheds:
        p(f"### {s}")
        for k in range(3):
            if ("FC", k) not in R or s not in R[("FC", k)][0]:
                continue
            fc = R[("FC", k)][0][s][2]
            sl_fc = slo(fc, BLOCK[m], ref) if ref else [float("nan")] * 3
            p(f"- order {k}: FCFS SLO {' / '.join(fmt(x * 100, 1) for x in sl_fc)}%")
            for arm in ["FS", "OR", "DW", "SP", "ML"]:
                if (arm, k) not in R or s not in R[(arm, k)][0]:
                    continue
                ot = R[(arm, k)][0][s][2]
                r, lo, hi, npair = compare(fc, ot, boot, seed=k + 1)
                sl = slo(ot, BLOCK[m], ref) if ref else [float("nan")] * 3
                cells = ", ".join(f"{METRICS[i]} {r[i]:.3f} [{lo[i]:.3f}, {hi[i]:.3f}]" for i in range(len(METRICS)))
                p(f"  - {arm}: {cells}; SLO {' / '.join(fmt(x * 100, 1) for x in sl)}% ({npair} pairs)")
                if arm == "FS":
                    gains.setdefault(s, []).append((r[0], lo[0], hi[0], r[1]))
    p("\n## (g1) the gain rule: FCFS / FS of the mean on the same side of 1 in all three orders, every interval "
      "excluding 1\n")
    for s, gs_ in sorted(gains.items()):
        if len(gs_) < 3:
            p(f"- {s}: {len(gs_)} order(s) only")
            continue
        up = all(lo > 1 for _, lo, _, _ in gs_)
        down = all(hi < 1 for _, _, hi, _ in gs_)
        means = ", ".join(f"{x:.3f}" for x, _, _, _ in gs_)
        p(f"- {s}: mean {means} (geo {geo([x for x, _, _, _ in gs_]):.3f}); P90 "
          + ", ".join(f"{p90:.3f}" for _, _, _, p90 in gs_) + " -> " + ("GAIN" if up else "LOSS" if down else "no clear difference"))
    # baselines (jb_common.sh): the baseline job's own FCFS against the main job's, then FS against each baseline
    if any((a, k) in R for a in ["DW", "SP", "ML"] for k in range(3)):
        p("\n## (b0) the baseline job's FCFS (FB) against the main job's FCFS of the same order: FC / FB of the mean "
          "(the variation between the two jobs)\n")
        for k in range(3):
            if ("FB", k) in R and ("FC", k) in R:
                rr = [compare(R[("FC", k)][0][s][2], R[("FB", k)][0][s][2], 200, 0)[0][0]
                      for s in scheds if s in R[("FB", k)][0] and s in R[("FC", k)][0]]
                p(f"- order {k}: {', '.join(f'{x:.3f}' for x in rr)} (geo {geo(rr):.3f})")
        p("\n## (b2) FS against the baselines: baseline / FS of the mean per schedule and order (paired bootstrap 95%; "
          "above 1 = FS faster); DWS over three orders by the gain rule\n")
        for arm, label in (("DW", "DWS re-implemented"), ("SP", "SPF"), ("ML", "MLFQ")):
            if not any((arm, k) in R for k in range(3)):
                continue
            p(f"### {label}")
            pergeo = {}
            for s in scheds:
                cells, rs_ = [], []
                for k in range(3):
                    if (arm, k) in R and ("FS", k) in R and s in R[(arm, k)][0] and s in R[("FS", k)][0]:
                        r, lo, hi, _ = compare(R[(arm, k)][0][s][2], R[("FS", k)][0][s][2], boot, seed=10 + k)
                        cells.append(f"o{k} {r[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] (P90 {r[1]:.3f})")
                        rs_.append((r[0], lo[0], hi[0]))
                        pergeo.setdefault(k, []).append(r[0])
                if not cells:
                    continue
                verdict = ""
                if len(rs_) == 3:
                    verdict = (" -> FS BETTER" if all(lo > 1 for _, lo, _ in rs_) else
                               " -> BASELINE BETTER" if all(hi < 1 for _, _, hi in rs_) else " -> no clear difference")
                p(f"- {s}: " + "; ".join(cells) + verdict)
            p("  geo per order: " + ", ".join(f"o{k} {geo(v):.3f}" for k, v in sorted(pergeo.items())))
    # Oracle share
    p("\n## (m2) FS's share of the Oracle's gain on the mean (where the Oracle gains at least 5%), order 0\n")
    for s in scheds:
        if all((a, 0) in R and s in R[(a, 0)][0] for a in ["FC", "FS", "OR"]):
            fc, fs_, orc = (R[(a, 0)][0][s][2] for a in ["FC", "FS", "OR"])
            rf = compare(fc, fs_, 200, 0)[0][0]
            ro = compare(fc, orc, 200, 0)[0][0]
            if ro >= 1.05:
                p(f"- {s}: FS {rf:.3f}, Oracle {ro:.3f}, share {(rf - 1) / (ro - 1):.0%}")
    # ladder
    if any((a, 0) in R for a in ["A", "M"]):
        p("\n## (l1) the ladder, order 0, under the formula: FCFS / rung of the mean; a rung helps if it lowers the mean "
          "against the row above in at least 4 of the 6 schedules and in their geometric mean\n")
        rows_ = {}
        for arm in ["A", "M", "FS", "OR"]:
            if (arm, 0) not in R:
                continue
            rows_[arm] = {}
            for s in scheds:
                if s in R[(arm, 0)][0] and ("FC", 0) in R and s in R[("FC", 0)][0]:
                    rows_[arm][s] = compare(R[("FC", 0)][0][s][2], R[(arm, 0)][0][s][2], 200, 0)[0]
            vals = list(rows_[arm].values())
            p(f"- {arm}: geo mean {geo([v[0] for v in vals]):.3f}, worst P99 ratio {min(v[4] for v in vals):.3f} "
              f"over {len(vals)} schedules")
        prev = None
        for arm in ["A", "M", "FS"]:
            if arm in rows_ and prev in rows_:
                common = [s for s in rows_[arm] if s in rows_[prev]]
                better = sum(rows_[arm][s][0] > rows_[prev][s][0] for s in common)
                g = geo([rows_[arm][s][0] for s in common]) / geo([rows_[prev][s][0] for s in common])
                p(f"  {prev} -> {arm}: lower mean in {better}/{len(common)}, geo {g:.3f} -> "
                  + ("helps" if better >= 4 and g > 1 else "does not pass"))
            prev = arm if arm in rows_ else prev
    # w
    p("\n## (w) the formula's w over full-row time (FS runs)\n")
    for k in range(3):
        if ("FS", k) in R:
            for d, tag in sorted({(d, tag) for d, tag, _ in R[("FS", k)][0].values()}):
                p(f"- order {k} {tag[-12:]}: {fmt(w_of(d, tag, BF[m]), 2)}; flags {flags(d, tag)}")


# ------------------------------------------------------------------------------------------------------------ mix
MIXC = {"20": 4.172, "21": 4.668, "22": 6.040}     # MI2's mix capacities (src_q64)


def read_mix(dirs, boot, tx="x"):
    """J5: the three LLaDA models, FCFS / SPF / FS (the formula) / DWS / MLFQ, one order, the schedules split over the GPUs
    (a = W2, b = Poisson 1.5 + 2.0 C)."""
    sys.path.insert(0, f"{FS}/m8/mix")
    from mix_read import CLASSES, of_class  # noqa: E402
    from mix_score import load_meta  # noqa: E402
    meta = load_meta([f"{FS}/data/mix/mix_eval.jsonl"])
    ref = load_ref()
    p = print
    p(f"# the mixed workload: FCFS, SPF, FS (the complete formula), DWS, MLFQ; one order; runs {' '.join(dirs)}\n")
    for m in ["20", "21", "22"]:
        R = {}
        for arm in ["FC", "SP", "FS", "DW", "ML"]:
            rs, caps = {}, []
            for part in ("a", "b"):
                r_, cap = runs_of(dirs, f"_{tx}{m}{arm}o0{part}")
                rs.update(r_)
                caps += [cap] if cap else []
            if rs:
                R[arm] = (rs, caps)
        if not R:
            continue
        p(f"## {NAME[m]}\n")
        own = run_c(dirs, f"_{tx}{m}FSo")
        mc = own[0] if own else MIXC[m]
        p(f"- the schedules' C: {mc} req/s" + (f" ({own[1].split('/fluxsched/')[-1]}/capacity.txt)" if own else " (the reader's constant)"))
        for cap in cc_caps(dirs, f"_{tx}{m}CCo", [0], ("a", "b")).get(0, []):
            c, _, _ = capacity(cap)
            p(f"- (v2) capacity reference {os.path.basename(cap)[:-len('_cap.jsonl')][-9:]} (FCFS on FS's engine, GPU "
              f"{gpu_of(cap)}): mix capacity {c:.3f} req/s = {c / mc:.3f} x C {mc}"
              + ("" if abs(c / mc - 1) <= 0.03 else "  (loads moved)"))
        for arm, (rs, caps) in R.items():
            bad = [f"{s}: {ok}/{n} ok, {err} errors {first}" for s, (d, tag, rows) in sorted(rs.items())
                   for n, ok, _, err, first in [health(d, tag, rows)] if ok < n or err]
            p(f"- (v1) {arm}: {len(rs)} schedules" + ("; " + "; ".join(bad) if bad else ", all complete, no error"))
            for cap in caps:
                c, _, _ = capacity(cap)
                p(f"  (v2) mix capacity {c:.3f} req/s = {c / mc:.3f} x C {mc}"
                  + ("" if abs(c / mc - 1) <= 0.03 else "  (loads moved)"))
        for s in sorted({s for rs, _ in R.values() for s in rs}):   # every schedule an arm ran: a part rerun may lack FCFS
            p(f"\n### {s}")
            for a_name, b_name in (("FC", "FS"), ("FC", "SP"), ("FC", "DW"), ("FC", "ML"), ("SP", "FS"), ("DW", "FS"), ("ML", "FS")):
                if a_name in R and b_name in R and s in R[a_name][0] and s in R[b_name][0]:
                    r, lo, hi, k = compare(R[a_name][0][s][2], R[b_name][0][s][2], boot, seed=3)
                    p(f"- (x1) {a_name} / {b_name}: mean {r[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}], P90 {r[1]:.3f} "
                      f"[{lo[1]:.3f}, {hi[1]:.3f}] ({k} pairs)")
            for arm in ["FC", "SP", "FS", "DW", "ML"]:
                if arm not in R or s not in R[arm][0]:
                    continue
                rows = measured(R[arm][0][s][2])
                per = []
                for c in CLASSES:
                    v = [r["latency_s"] for r in of_class(rows, meta, c) if r.get("ok")]
                    per.append(f"{c} {np.mean(v):.1f} s (n {len(v)})" if v else f"{c} n/a")
                rk = SLO_MODEL.get(m, m)
                sl = slo(R[arm][0][s][2], BLOCK[m], ref.get(rk)) if ref.get(rk) else [float("nan")] * 3
                p(f"  - {arm}: mean latency per class: {', '.join(per)}; (x2) SLO {' / '.join(fmt(x * 100, 1) for x in sl)}%")
        if "FS" in R:
            for d, tag in sorted({(d, tag) for d, tag, _ in R["FS"][0].values()}):
                p(f"- (w) {tag[-10:]}: {fmt(w_of(d, tag, BF[m]), 2)}; flags {flags(d, tag)}")
        p("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["p0", "main", "mix"])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--model", default=None)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--tagx", default="x")   # mix tags _<tagx><m>...: RM1b's reruns of RM1's servers are _y (2026-11-06)
    a = ap.parse_args()
    if a.what == "p0":
        read_p0(a.dirs[0], a.boot)
    elif a.what == "mix":
        read_mix(a.dirs, a.boot, a.tagx)
    else:
        read_main(a.dirs, a.model, a.boot)


if __name__ == "__main__":
    main()
