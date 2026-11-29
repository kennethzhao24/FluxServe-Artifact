"""The reader of the chat, reasoning and mixed workloads of the 2026-11-08 design (repo/develop_doc/experiment.md §2-§4;
the tags and run layout are in m8/w4/README.md). Two modes:

  report  one model's runs of one workload, as m8/sched/sched_read.py main: (v1) every request completes with no server
          error; (v2) each capacity reference against the C the schedules were built from; per schedule and policy the
          mean and P90 latency, the throughput and the SLO attainment at s = 2, 5 and 10; FCFS / policy and policy / FS of
          the mean and the P90 with paired bootstrap 95% intervals (10,000 resamples; a ratio shows a gain or a loss only
          if its interval excludes 1); on mixed, the same per class (chat, reasoning); accuracy per dataset and policy,
          with an exact McNemar test of FS against FCFS
  table   the results table, as m8/judge/result_table.py (the layout of DWISE's Table 2): policies as rows in blocks
          (mean latency, throughput, SLO attainment at the paper's s, accuracy), models x schedules as columns

Conventions, as the earlier readers': the first 10% of each schedule's arrivals are warm-up; requests are paired by task
and arrival across policies; throughput = completed requests / (last completion - first arrival); the SLO counts a
request whose latency per output block is within s x the model's light-load median per block (m8/sched/slo_ref.json);
the paper's s is 5 on the LLaDA models and 10 on Diffusion-Gemma and Nemotron. Accuracy: GSM8K and GSM8K train from the
run files (m8/reason/grade_reason.py's extraction), HumanEval and MBPP from m8/reason/grades/, BigCodeBench from
m8/acc/bcb/; a grade file older than its run is ignored.

    python m8/w4/read_w3.py report <chat|reasoning|mixed> <run dir> [<run dir> ...] --model 20|21|22|g|n8
           [--orders 0,1,2] [--boot N] [--ref <slo_ref key>] [--c <C>] [--tagx <prefix>]
    python m8/w4/read_w3.py table <chat|reasoning|mixed> <model>=<run dir>[+<run dir>...] ... [--ref m=key ...]
--tagx reads another tag prefix (e.g. m: the earlier short workload's _m<model><arm>o<k> runs, chat and reasoning
requests mixed, for a test of the mechanics); --c gives C when no LANES file names the schedules' data dir."""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

FS = os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, f"{FS}/m8/sched")
sys.path.insert(0, f"{FS}/m8/reason")
import grade_reason as gr  # noqa: E402
import sched_read as sr  # noqa: E402
from sl_read import bootstrap, measured, paired, stats, values  # noqa: E402

PREFIX = {"chat": "ch", "reasoning": "re", "mixed": "mx"}
NAME = {"20": "LLaDA2.0-mini", "21": "LLaDA2.1-mini", "22": "LLaDA2.2-mini", "g": "Diffusion-Gemma",
        "n8": "Nemotron-Labs-Diffusion-8B"}
BLOCK = {"20": 64, "21": 64, "22": 64, "g": 256, "n8": 32}
S_PAPER = {"20": 5, "21": 5, "22": 5, "g": 10, "n8": 10}
# The SLO reference per model: the larger of the earlier engine's and f502990's (user, 2026-11-07: "slo参考选大的那个就行").
# LLaDA2.2 rendered with its own template and Nemotron-8B get references of their own from their light runs; until those
# exist, LLaDA2.2 reads the earlier one and Nemotron-8B has none (--ref overrides).
REF_KEY = {"20": "20", "21": "21", "22": "22", "g": "g_f502990", "n8": "n8"}
# arm tag -> label, in the tables' order; FB / FN / F1 are the proposed ablations (FS with block-boundary preemption only,
# FS at R = B_f, FS with a one-shot estimate)
ARMS = [("FC", "FCFS"), ("DW", "DWS"), ("ML", "MLFQ"), ("SG", "SGLang"), ("FS", "FS"), ("OR", "Oracle"),
        ("FB", "FS, block-boundary preemption"), ("FN", "FS at R = B_f"), ("F1", "FS, one-shot estimate"),
        ("SP", "SPF")]
LABEL = dict(ARMS)
CLASS = {"alpaca": "chat", "lmsys": "chat", "sharegpt": "chat", "gsm8k": "reasoning", "gsm8k_train": "reasoning",
         "bigcodebench": "reasoning", "humaneval": "reasoning", "mbpp": "reasoning"}
GRADES = {"humaneval": f"{FS}/m8/reason/grades", "mbpp": f"{FS}/m8/reason/grades", "bigcodebench": f"{FS}/m8/acc/bcb"}
SCHED_NAME = {"bgpt_w2_L0.5cW": "W2", "pois_L1x1.5cW": "Poisson 1.5 C"}
REFS = {}


def fmt(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def collect(dirs, prefix, m, orders):
    """{(arm, order): {schedule: (dir, tag, rows)}} of the runs found, the split parts ('', a, b) merged."""
    out = {}
    for arm, _ in ARMS:
        for k in orders:
            rs = {}
            for part in ("", "a", "b"):
                r_, _ = sr.runs_of(dirs, f"_{prefix}{m}{arm}o{k}{part}")
                rs.update(r_)
            if rs:
                out[(arm, k)] = rs
    return out


def of_class(rows, cls):
    return rows if cls is None else [r for r in rows if CLASS.get(r.get("dataset")) == cls]


def throughput(rows):
    ok = [r for r in rows if r.get("ok")]
    if not ok:
        return float("nan")
    return len(ok) / (max(r["arrival_s"] + r["latency_s"] for r in ok) - min(r["arrival_s"] for r in rows))


def slo(rows, m, ref):
    """Shares of the measured, completed requests within s x ref per output block, s = 2, 5, 10, as the earlier
    readers count them ((v1) holds when every request completes)."""
    if not ref:
        return [float("nan")] * len(sr.SLO_S)
    v = sr.per_block(measured(rows), BLOCK[m])
    return [float((v <= s * ref).mean()) if len(v) else float("nan") for s in sr.SLO_S]


def summary(rows):
    lat = np.array([r["latency_s"] for r in measured(rows) if r.get("ok")], float)
    return (float(lat.mean()), float(np.percentile(lat, 90))) if len(lat) else (float("nan"), float("nan"))


def ratio(a_rows, b_rows, boot, seed):
    """a / b of the mean and of the P90 over the paired requests, with their bootstrap intervals."""
    a, b = paired(a_rows, b_rows)
    if len(a) < 2:
        return None
    r = stats(*values(a)) / stats(*values(b))
    lo, hi = bootstrap(a_rows, b_rows, boot, seed=seed)
    return (r[0], lo[0], hi[0]), (r[1], lo[1], hi[1]), len(a)


def show_ratio(x):
    if x is None:
        return "n/a", "n/a"
    (m, ml, mh), (p, pl, ph), _ = x
    mark = lambda v, lo, hi: "" if lo <= 1 <= hi else ("+" if lo > 1 else "-")  # noqa: E731
    return (f"{m:.3f} [{ml:.3f}, {mh:.3f}]{mark(m, ml, mh)}", f"{p:.3f} [{pl:.3f}, {ph:.3f}]{mark(p, pl, ph)}")


def refs():
    if not REFS:
        REFS.update({r["task_id"]: r for r in (json.loads(x) for x in open(gr.REFS))})
    return REFS


def accuracy(d, tag, sched, rows):
    """{dataset: (right, graded)} of one run, and per request {task_id@arrival: bool} for the McNemar tests."""
    out, per = {}, {}
    run_file = os.path.join(d, f"{tag}_{sched}.jsonl")
    t_run = os.path.getmtime(run_file) if os.path.exists(run_file) else 0
    grades = {}
    for ds, gdir in GRADES.items():
        g = os.path.join(gdir, f"{tag}_{sched}.json")
        if os.path.exists(g) and os.path.getmtime(g) >= t_run:
            grades[ds] = json.load(open(g))
    R = refs()
    for r in rows:
        if not r.get("ok"):
            continue
        ds, key = r.get("dataset"), f"{r['task_id']}@{r['arrival_s']:.4f}"
        if ds in ("gsm8k", "gsm8k_train") and r["task_id"] in R:
            v = bool(gr.grade(R[r["task_id"]], r.get("text")))
        elif ds in grades and key in grades[ds]:
            v = bool(grades[ds][key])
        else:
            continue
        c = out.setdefault(ds, [0, 0])
        c[0] += v
        c[1] += 1
        per[(ds, key)] = v
    return out, per


def mcnemar(a, b):
    """Exact two-sided McNemar p of two paired grade dicts {key: bool} (keys in both)."""
    keys = set(a) & set(b)
    n01 = sum(1 for k in keys if not a[k] and b[k])
    n10 = sum(1 for k in keys if a[k] and not b[k])
    n = n01 + n10
    if n == 0:
        return 1.0, n01, n10
    tail = sum(math.comb(n, i) for i in range(0, min(n01, n10) + 1)) / 2 ** n
    return min(1.0, 2 * tail), n01, n10


def report(args):
    p = print
    m, wl = args.model, args.workload
    prefix = args.tagx or PREFIX[wl]
    dirs = args.dirs
    orders = [int(x) for x in args.orders.split(",")]
    key = args.ref or REF_KEY[m]
    ref = sr.load_ref().get(key)
    R = collect(dirs, prefix, m, orders)
    p(f"# {NAME[m]}, {wl} (tags _{prefix}{m}<arm>o<k>): runs {' '.join(dirs)}\n")
    p(f"SLO reference `{key}`: " + (f"{ref:.4f} s per block" if ref else "none in m8/sched/slo_ref.json, SLO is n/a")
      + f"; the paper's s = {S_PAPER[m]}.\n")
    if not R:
        p("No run of this workload and model in these dirs.")
        return
    scheds = sorted({s for rs in R.values() for s in rs})

    p("## (v1) every request completes, no server error\n")
    for (arm, k), rs in sorted(R.items()):
        bad, capped = [], 0
        for s, (d, tag, rows) in sorted(rs.items()):
            n, ok, capn, err, first = sr.health(d, tag, rows)
            capped += capn
            if ok < n or err:
                bad.append(f"{SCHED_NAME.get(s, s)}: {ok}/{n} ok, {err} error lines {first}")
        p(f"- {LABEL[arm]} order {k}: {len(rs)} schedules" + ("; " + "; ".join(bad) if bad else ", all complete, no error")
          + f"; {capped} requests at the cap")

    p("\n## (v2) the capacity references against the schedules' C (3%)\n")
    own = sr.run_c(dirs, f"_{prefix}{m}FSo")
    cm = args.c or (own[0] if own else None)
    p(f"- the schedules' C: " + (f"{cm} req/s" + (f" ({own[1].split('/fluxsched/')[-1]}/capacity.txt)" if own and not
                                                  args.c else " (--c)") if cm else "unknown (no LANES names a data dir; pass --c)"))
    caps = sr.cc_caps(dirs, f"_{prefix}{m}CCo", orders)
    if not caps:
        p("- no capacity reference in these runs")
    for k, paths in sorted(caps.items()):
        for cap in paths:
            c, _, _ = sr.capacity(cap)
            rel = f" = {c / cm:.3f} x C" + ("" if abs(c / cm - 1) <= 0.03 else "  (loads moved)") if cm else ""
            p(f"- {os.path.basename(cap)[:-len('_cap.jsonl')][-12:]} (GPU {sr.gpu_of(cap)}): {c:.3f} req/s{rel}")

    classes = [None, "chat", "reasoning"] if wl == "mixed" else [None]
    for s in scheds:
        for k in orders:
            arms = [(arm, R[(arm, k)][s]) for arm, _ in ARMS if (arm, k) in R and s in R[(arm, k)]]
            if not arms:
                continue
            base = dict(arms).get("FC")
            fs = dict(arms).get("FS")
            for cls in classes:
                title = f"{SCHED_NAME.get(s, s)}, order {k}" + (f", {cls} requests" if cls else "")
                p(f"\n## {title}\n")
                p("| policy | requests | mean (s) | P90 (s) | throughput (req/s) | SLO 2 / 5 / 10 (%) | FCFS / policy, mean "
                  "| FCFS / policy, P90 | policy / FS, mean | policy / FS, P90 |")
                p("|---|---|---|---|---|---|---|---|---|---|")
                for i, (arm, (d, tag, rows)) in enumerate(arms):
                    rws = of_class(rows, cls)
                    mean, p90 = summary(rws)
                    sl = "/".join(fmt(100 * x, 1) for x in slo(rws, m, ref))
                    vf = show_ratio(ratio(of_class(base[2], cls), rws, args.boot, i)) if base and arm != "FC" else ("—", "—")
                    vs = show_ratio(ratio(rws, of_class(fs[2], cls), args.boot, 100 + i)) if fs and arm != "FS" else ("—", "—")
                    p(f"| {LABEL[arm]} | {len(measured(rws))} | {fmt(mean, 2)} | {fmt(p90, 2)} | {fmt(throughput(rws))} | "
                      f"{sl} | {vf[0]} | {vf[1]} | {vs[0]} | {vs[1]} |")

    if wl in ("reasoning", "mixed"):
        p("\n## Accuracy per dataset (right / graded); FS against FCFS: exact McNemar p, Bonferroni over the rows "
          "printed\n")
        rows_out, tests = [], []
        for s in scheds:
            for k in orders:
                acc = {}
                for arm, _ in ARMS:
                    if (arm, k) in R and s in R[(arm, k)]:
                        d, tag, rows = R[(arm, k)][s]
                        acc[arm] = accuracy(d, tag, s, rows)
                datasets = sorted({ds for a, _ in acc.values() for ds in a})
                for ds in datasets:
                    cells = [f"{a[ds][0]}/{a[ds][1]} = {a[ds][0] / a[ds][1]:.3f}" if ds in a else "—"
                             for a, _ in (acc.get(arm, ({}, {})) for arm, _ in ARMS if any((arm, j) in R for j in orders))]
                    test = ""
                    if "FC" in acc and "FS" in acc:
                        pa = {kk: v for (dd, kk), v in acc["FC"][1].items() if dd == ds}
                        pb = {kk: v for (dd, kk), v in acc["FS"][1].items() if dd == ds}
                        pv, n01, n10 = mcnemar(pa, pb)
                        tests.append(pv)
                        test = f"p {pv:.3g} (FS alone right {n01}, FCFS alone {n10})"
                    rows_out.append(f"| {SCHED_NAME.get(s, s)} o{k} | {ds} | " + " | ".join(cells) + f" | {test} |")
        present = [LABEL[arm] for arm, _ in ARMS if any((arm, j) in R for j in orders)]
        p("| schedule | dataset | " + " | ".join(present) + " | FS vs FCFS |")
        p("|---|---|" + "---|" * len(present) + "---|")
        for line in rows_out:
            p(line)
        if tests:
            p(f"\n{len(tests)} tests; below 0.05 after Bonferroni: {sum(1 for x in tests if x * len(tests) < 0.05)}. "
              "Datasets without a grade file (code not graded yet) are not listed.")


def table(args):
    p = print
    wl = args.workload
    prefix = args.tagx or PREFIX[wl]
    runs = {}
    for spec in args.dirs:
        m, ds = spec.split("=", 1)
        runs[m] = ds.split("+")
    refkey = dict(x.split("=", 1) for x in (args.refs or []))
    cols, data = [], {}
    for m, dirs in runs.items():
        R = collect(dirs, prefix, m, [0])
        ref = sr.load_ref().get(refkey.get(m, REF_KEY[m]))
        for s in sorted({s for rs in R.values() for s in rs}):
            cols.append((m, s))
            for arm, _ in ARMS:
                if (arm, 0) in R and s in R[(arm, 0)]:
                    d, tag, rows = R[(arm, 0)][s]
                    acc, _ = accuracy(d, tag, s, rows) if wl != "chat" else ({}, {})
                    data[(arm, m, s)] = {"mean": summary(rows)[0], "tput": throughput(rows),
                                         "slo": slo(rows, m, ref)[sr.SLO_S.index(S_PAPER[m])], "acc": acc}
    arms = [arm for arm, _ in ARMS if any((arm, m, s) in data for m, s in cols)]
    head = "| policy | " + " | ".join(f"{NAME[m]} {SCHED_NAME.get(s, s)}" for m, s in cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    p(f"# The {wl} workload, order 0 (tags _{prefix}<model><arm>o0)\n")
    for label, key, d, scale, best in (("Mean latency (s)", "mean", 2, 1, min), ("Throughput (req/s)", "tput", 3, 1, max),
                                       ("SLO attainment (%)", "slo", 1, 100, max)):
        p(f"## {label}\n\n{head}\n{sep}")
        winners = {}
        for m, s in cols:
            vals = {a: data[(a, m, s)][key] for a in arms if (a, m, s) in data and a != "OR"}
            vals = {a: v for a, v in vals.items() if not math.isnan(v)}
            winners[(m, s)] = best(vals, key=vals.get) if vals else None
        for a in arms:
            cells = []
            for m, s in cols:
                v = data.get((a, m, s), {}).get(key)
                txt = fmt(v * scale if v is not None else None, d)
                cells.append(f"**{txt}**" if winners[(m, s)] == a else txt)
            p(f"| {LABEL[a]} | " + " | ".join(cells) + " |")
        p("")
    if wl != "chat":
        dsets = sorted({ds for v in data.values() for ds in v["acc"]})
        p(f"## Accuracy, FCFS / FS\n\n| dataset | " + " | ".join(f"{NAME[m]} {SCHED_NAME.get(s, s)}" for m, s in cols)
          + " |\n" + sep)
        for ds in dsets:
            cells = []
            for m, s in cols:
                a, b = data.get(("FC", m, s), {}).get("acc", {}), data.get(("FS", m, s), {}).get("acc", {})
                cells.append(f"{a[ds][0] / a[ds][1]:.3f} / {b[ds][0] / b[ds][1]:.3f}" if ds in a and ds in b else "n/a")
            p(f"| {ds} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("report", "table"))
    ap.add_argument("workload", choices=("chat", "reasoning", "mixed"))
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--model", choices=sorted(NAME))
    ap.add_argument("--orders", default="0")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--ref")
    ap.add_argument("--refs", nargs="*", help="table: <model>=<slo_ref key> overrides")
    ap.add_argument("--c", type=float)
    ap.add_argument("--tagx")
    args = ap.parse_args()
    if args.mode == "report":
        if not args.model:
            ap.error("report needs --model")
        report(args)
    else:
        table(args)


if __name__ == "__main__":
    main()
