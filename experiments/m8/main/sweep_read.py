"""The load sweep's reader (m8/main/submit_main.sh, m8/main/submit_sgsweep.sh): per cell a table and a figure's data.

The SLO (user, 2026-11-09: "可以，SLO这样设计可以，然后Poisson 扫描作主图，另外除了Poisson扫负载，再加个W2"):
  a request meets it when its latency per output block is within s x the model's light-load median latency per block
  (length-normalised). The reference is the model's light run, a separate run at 0.2 C (tag _mx<m>LTo0: Poisson 0.2 C,
  300 requests of the mixed workload's prompts, FCFS on FS's engine; m8/main/slo_ref_main.json, main_read.py slo). It is
  not one of the sweep's loads. Before the pilot the main scale was s = 5 with s = 10 beside it and s = 3 to 7 as the
  sensitivity; from 2026-11-10 the main scale is s = 10, with s = 5 and DiLaServe's definition beside it and
  s = 5 to 15 as the sensitivity (the paragraph after the modes). A request that did not complete is a miss.
  For comparison, DiLaServe's own definition in one more row set: the end-to-end latency within k = 5 x the mean
  end-to-end latency of a request served alone, one threshold per model and workload, taken from the same light run's
  requests of that workload (its chat or its reasoning prompts; all of them for mixed), kept in
  m8/main/slo_light_e2e.json once a light run has been read.

  cell <chat|reasoning|mixed> <20|21|22|g|n8> <run dir> [...]    one cell (a workload and a model). Prints
      (v2)  each capacity reference (tags ..CCo0 and ..CCo0w) against the C the schedules were built from (3%);
      (v1)  the runs that are not read: a request failed or was censored, or the server log has an error line.
            SGLang's runs (arm SG) are read if every request completed or was censored (a timeout stops its
            overload points and its server is restarted); its server's error lines are printed, not a refusal;
      (m1)  per arm and load (Poisson, nine loads) the mean, P50, P90 and P99 latency in seconds (the first 10% of
            the arrivals left out) and the throughput; the attainment at the main scale (the main figure:
            attainment against load per arm), at the side scale, and under DiLaServe's definition; FCFS / arm, arm / FS and FS / Oracle of the
            mean and the P90 with paired-bootstrap 95% intervals (+ / - when the interval excludes 1);
      (m2)  per arm the largest load that keeps the SLO, attainment >= 90% (main) and >= 99% (second) at the main
            scale, linear between the sweep's points, "below ..." or "above 2.0 C" where the curve never crosses;
            the same at 90% for the sensitivity's scales;
      (tr)  the two real traces (user: "burstgpt的W1和W2作为真实trace画柱状图"), W2 (BurstGPT, mean 0.5 C) and W1 (BurstGPT,
            mean 1.5 C), once per arm, each a table: mean, P50, P90, P99 and the attainments.
      Writes the data to m8/main/sweep_data/<workload>_<m>.json (--out); its "main_figure" is the attainment at the
      main scale against the load per arm, its "bar_chart" the arms on the two traces (mean, P50, P90, P99, the
      attainments), its "sensitivity" the attainment at the overload point against s.
  pilot <p1 run dir>     the pilot's rules (p1)-(p4) of submit_main.sh on LLaDA2.0 chat and reasoning.

After the pilot (P1 = 3702487), 2026-11-10:
  (h)  the headline number is the SLO attainment at a fixed overload point, Poisson 1.5 C, per arm, with the same on
       the trace W1, whose mean is 1.5 C (user: "那就选这个：固定过载点的达标率"). In P1 the largest load that keeps 90%
       attainment, (m2), was the same for every arm at s = 5: the 90% line is crossed below capacity, where the
       order of the queue does not matter. (m2) stays in the output.
  The scales (user, 2026-11-10: "正文用 s=10，同时把 s=5 和 DiLaServe 定义的数放在旁边，再附一张达标率随 s 变化的敏感性图"):
       the main scale is s = 10 (S_MAIN), s = 5 (S_SIDE) and DiLaServe's definition are printed beside it, and (sens)
       is the attainment at the overload point for s = 5, 6, 7, 8, 10, 12, 15 (S_SENS), the sensitivity figure's
       data ("sensitivity" in the json). s = 10 was chosen after P1's numbers were seen, on LLaDA2.0 alone: at s = 5
       fewer than half of the chat requests meet the SLO at 0.9 C under every policy (a full batch's forwards are
       slower than the light run's), so s = 5 measures the engine's load, not the queue's order. From s = 5 to
       s = 15 FS's attainment at 1.5 C is at or above every baseline's in P1; at s = 25 MLFQ's is above it on
       reasoning (0.94 against 0.92).
  The sweep has seven loads from then on, 0.9 to 2.0 C (user: "去掉0.5的", then "0.75也一起去掉吧"). LOADS below keeps
  0.5 and 0.75 so that P1's runs at those loads are still read; a load without a run prints n/a.
  An arm found in more than one of the run directories given is read from the last of them only, and a note says so:
  LLaDA2.0's DWS arm was run again with the paper's predictor (m8/dws2/dws_surface.py) after P1, and its P1 runs,
  made with the earlier predictor's table, must not be mixed in. A cell's loads and its traces may still come from two
  directories (their tags differ by the final "w").

    env PYTHONPATH=pyenv/plot pyenv/sglang_0522/bin/python m8/main/sweep_read.py cell chat 20 m7/p1/run_<job>
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys

import numpy as np

FS = os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, f"{FS}/m8/w4")
import read_w3 as rw  # noqa: E402

sr = rw.sr
REF_MAIN = f"{FS}/m8/main/slo_ref_main.json"
LIGHT_E2E = f"{FS}/m8/main/slo_light_e2e.json"
BLOCK = {"20": 32, "21": 32, "22": 32, "g": 256, "n8": 32}
KEY = {"20": "20_b32", "21": "21_b32s", "22": "22_b32", "g": "g_main", "n8": "n8"}
CELL = {"20": "llada20_b32", "21": "llada21_b32s", "22": "llada22_b32", "g": "gemma_w3", "n8": "nemotron8"}
LOADS = ("0.5", "0.75", "0.9", "1.0", "1.1", "1.25", "1.5", "1.75", "2.0")
W2, W1 = "bgpt_w2_L0.5cW", "bgpt_w1_L1.5cW"
TRACES = (("W2", W2, "W2 (BurstGPT, mean 0.5 C)"), ("W1", W1, "W1 (BurstGPT, mean 1.5 C)"))
ARMS = [("FC", "FCFS"), ("DW", "DWS"), ("ML", "MLFQ"), ("SG", "SGLang"), ("FS", "FS"), ("OR", "Oracle")]
LABEL = dict(ARMS)
S_MAIN, S_SIDE, S_SENS = 10, 5, (5, 6, 7, 8, 10, 12, 15)
S_ALL = (3, 4) + S_SENS
KEEP_MAIN, KEEP_SECOND = 0.90, 0.99
HEADLINE_LOAD, HEADLINE_TRACE = "1.5", "W1"     # (h): the fixed overload point and the trace with the same mean
K_DILA = 5
EST = {"0": 5.53, "1": 3.81}    # (p4): the pilot's estimate per GPU, hours (m8/main/sweep_estimate.py)


def sched(load):
    return f"pois_L{load}cW"


def pct_all(lat, n_open, q):
    """The q-th percentile with the open (failed, censored) requests counted as longer than any; nan if it lies there."""
    n = len(lat) + n_open
    if n == 0:
        return float("nan")
    k = int(np.ceil(q / 100.0 * n)) - 1
    return float(np.sort(lat)[k]) if k < len(lat) else float("nan")


def light_e2e(dirs, m):
    """{workload: mean end-to-end latency, s} of the model's light run (DiLaServe's "served alone"), read from the run
    dirs when the light run is there (and then kept in LIGHT_E2E), else from LIGHT_E2E; {} when neither has it."""
    kept = json.load(open(LIGHT_E2E)) if os.path.exists(LIGHT_E2E) else {}
    rs, _ = sr.runs_of(dirs, f"_mx{m}LTo0")
    if rs:
        (d, tag, rows), = rs.values()
        n, ok, _, err, _ = sr.health(d, tag, rows)
        if ok == n and not err:
            ms = rw.measured(rows)
            out = {}
            for w, cls in (("chat", "chat"), ("reasoning", "reasoning"), ("mixed", None)):
                lat = [r["latency_s"] for r in rw.of_class(ms, cls)]
                if lat:
                    out[w] = float(np.mean(lat))
                    out[w + "_n"] = len(lat)
            kept[m] = out
            json.dump(kept, open(LIGHT_E2E, "w"), indent=1)
    return kept.get(m, {})


def one(run, m, ref, alone):
    """The numbers of one run (dir, tag, rows) or None. ``ref``: the light run's median s per block; ``alone``: its
    mean end-to-end latency on this workload."""
    if run is None:
        return None
    d, tag, rows = run
    n, ok, _, err, _ = sr.health(d, tag, rows)
    cens = sum(1 for r in rows if r.get("censored"))
    ms = rw.measured(rows)
    done = [r for r in ms if r.get("ok")]
    lat = np.array([r["latency_s"] for r in done], float)
    n_open = len(ms) - len(lat)
    pb = sr.per_block(done, BLOCK[m])
    share = lambda hit: float(hit.sum() / len(ms)) if len(ms) else float("nan")  # noqa: E731
    return {"n": n, "ok": ok, "censored": cens, "errors": err or 0, "valid": ok == n and not err and n > 0,
            "mean": float(lat.mean()) if len(lat) and not n_open else float("nan"),
            "p50": pct_all(lat, n_open, 50), "p90": pct_all(lat, n_open, 90), "p99": pct_all(lat, n_open, 99),
            "thr": rw.throughput(rows), "measured": len(ms),
            "attain": {str(s): share(pb <= s * ref) if ref else float("nan") for s in S_ALL},
            "attain_dila": share(lat <= K_DILA * alone) if alone else float("nan")}


def collect(dirs, pre, m):
    """{arm: {schedule: (dir, tag, rows)}} of a cell (the W2-only servers' tags end in "w"), its capacity files and
    SGLang's capacity file."""
    runs, caps, sg_cap, notes = {}, [], None, []
    for arm, _ in ARMS + [("CC", "")]:
        for part in ("", "w"):
            suffix = f"_{pre}{m}{arm}o0{part}"
            if arm == "CC":                       # each directory's own reference: the arms of two jobs ran on two GPUs
                caps += [cap for d in dirs for cap in [sr.runs_of([d], suffix)[1]] if cap]
                continue
            have = [d for d in dirs if sr.runs_of([d], suffix)[0] or sr.runs_of([d], suffix)[1]]
            if not have:
                continue
            r, cap = sr.runs_of(have[-1:], suffix)
            if len(have) > 1:
                notes.append(f"{dict(ARMS)[arm]}{' (traces)' if part else ''}: read from {os.path.basename(have[-1])} only, "
                             f"not from {', '.join(os.path.basename(d) for d in have[:-1])}")
            if r:
                runs.setdefault(arm, {}).update(r)
            if arm == "SG" and cap:
                sg_cap = cap
    return runs, caps, sg_cap, notes


def capacity(path):
    out = subprocess.run([sys.executable, f"{FS}/m8/short/capacity90.py", path, "--skip-window-refusals"],
                         capture_output=True, text=True)
    try:
        return float(out.stdout.split()[0])
    except (IndexError, ValueError):
        return float("nan")


def keeps(loads, att, keep):
    """(m2): the largest load with attainment >= keep, linear between the points read (ascending loads)."""
    pts = [(float(x), a) for x, a in zip(loads, att) if a is not None and not np.isnan(a)]
    if not pts:
        return {"load": None, "note": "no run read"}
    if pts[0][1] < keep:
        return {"load": None, "note": f"below {pts[0][0]:g} C"}
    for (x0, a0), (x1, a1) in zip(pts, pts[1:]):
        if a1 < keep:
            return {"load": x0 + (a0 - keep) / (a0 - a1) * (x1 - x0), "note": ""}
    return {"load": None, "note": f"above {pts[-1][0]:g} C"}


def fmt(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def read_cell(workload, m, dirs, ref=None, boot=2000):
    """The cell's data: what the table prints and the figure reads."""
    pre = rw.PREFIX[workload]
    runs, caps, sg_cap, read_notes = collect(dirs, pre, m)
    if ref is None and os.path.exists(REF_MAIN):
        ref = json.load(open(REF_MAIN)).get(KEY[m])
    alone = light_e2e(dirs, m).get(workload)
    c = float(open(f"{FS}/m8/w4/in/{workload}_{CELL[m]}/capacity.txt").read().split()[0])
    data = {"workload": workload, "model": m, "name": rw.NAME[m], "C": c, "slo_ref_s_per_block": ref, "block": BLOCK[m],
            "s_main": S_MAIN, "s_all": list(S_ALL), "dila_alone_mean_s": alone, "dila_k": K_DILA,
            "loads": [float(x) for x in LOADS], "capacity_refs": [], "arms": {}, "traces": {t: {} for t, _, _ in TRACES},
            "bar_chart": {"traces": [t for t, _, _ in TRACES], "arms": {}}, "ratios": {},
            "keeps_slo": {}, "main_figure": {"x": "load / C", "y": f"SLO attainment at s = {S_MAIN}", "loads": [float(x) for x in LOADS],
                                              "arms": {}}, "not_read": [], "notes": list(read_notes), "headline": {},
            "sensitivity": {"x": "SLO scale s", "y": f"SLO attainment at {HEADLINE_LOAD} C", "s": list(S_SENS), "arms": {}}}
    for cap in caps:
        got = capacity(cap)
        data["capacity_refs"].append({"file": os.path.basename(cap), "C": got, "ratio": got / c,
                                      "within_3pct": bool(abs(got / c - 1) <= 0.03)})
    if sg_cap:
        rows = [json.loads(x) for x in open(sg_cap) if x.strip()]
        got = capacity(sg_cap) if all(r.get("ok") for r in rows) else float("nan")
        data["sglang_capacity"] = got
        data["notes"].append(f"SGLang's capacity reference: {sum(1 for r in rows if r.get('ok'))} of {len(rows)} completed, "
                             f"{fmt(got, 3)} req/s = {fmt(got / c, 2)} of our C")
    for arm, label in ARMS:
        if arm not in runs:
            continue
        per = [one(runs[arm].get(sched(x)), m, ref, alone) for x in LOADS]
        use = []
        for x, r in zip(LOADS, per):
            good = r is not None and (r["valid"] or (arm == "SG" and r["n"] > 0 and r["ok"] + r["censored"] == r["n"]))
            if r is not None and not good:
                data["not_read"].append(f"{label} at {x} C: {r['ok']} of {r['n']} completed, {r['censored']} censored, "
                                        f"{r['errors']} error lines")
            if good and arm == "SG" and r["censored"]:
                data["notes"].append(f"SGLang at {x} C: stopped with {r['censored']} of {r['n']} requests open (censored); "
                                     f"{r['errors']} error lines in its server log")
            use.append(r if good else None)
        get = lambda k: [None if r is None else r[k] for r in use]  # noqa: E731
        att = {str(s): [None if r is None else r["attain"][str(s)] for r in use] for s in S_ALL}
        data["arms"][arm] = {"label": label, "mean": get("mean"), "p50": get("p50"), "p90": get("p90"), "p99": get("p99"),
                             "throughput": get("thr"), "requests": get("measured"), "censored": get("censored"),
                             "attain": att, "attain_dila": get("attain_dila")}
        data["main_figure"]["arms"][label] = att[str(S_MAIN)]
        data["sensitivity"]["arms"][label] = [att[str(s)][LOADS.index(HEADLINE_LOAD)] for s in S_SENS]
        at = LOADS.index(HEADLINE_LOAD)
        data["headline"][arm] = {"load": float(HEADLINE_LOAD), "main": att[str(S_MAIN)][at], "side": att[str(S_SIDE)][at],
                                 "dila": get("attain_dila")[at], "by_s": {str(s): att[str(s)][at] for s in S_SENS}}
        data["keeps_slo"][arm] = {"main_90": keeps(LOADS, att[str(S_MAIN)], KEEP_MAIN),
                                  "second_99": keeps(LOADS, att[str(S_MAIN)], KEEP_SECOND),
                                  "by_s_90": {str(s): keeps(LOADS, att[str(s)], KEEP_MAIN) for s in S_ALL},
                                  "dila_90": keeps(LOADS, get("attain_dila"), KEEP_MAIN)}
        for t, name, _ in TRACES:
            w = one(runs[arm].get(name), m, ref, alone)
            if w is None:
                continue
            if w["valid"] or (arm == "SG" and w["ok"] + w["censored"] == w["n"]):
                data["traces"][t][arm] = {k: w[k] for k in ("mean", "p50", "p90", "p99", "thr", "attain", "attain_dila", "measured", "censored")}
            else:
                data["not_read"].append(f"{label} on {t}: {w['ok']} of {w['n']} completed, {w['censored']} censored, "
                                        f"{w['errors']} error lines")
        bar = {k: [data["traces"][t].get(arm, {}).get(k) for t, _, _ in TRACES] for k in ("mean", "p50", "p90", "p99")}
        for sc in (S_MAIN, S_SIDE):
            bar[f"attain_s{sc}"] = [data["traces"][t].get(arm, {}).get("attain", {}).get(str(sc)) for t, _, _ in TRACES]
        bar["attain_dila"] = [data["traces"][t].get(arm, {}).get("attain_dila") for t, _, _ in TRACES]
        data["bar_chart"]["arms"][label] = bar
    # the ratios, per schedule: FCFS / arm, arm / FS, FS / Oracle (paired requests, bootstrap intervals)
    pairs = [("FC", a) for a in ("DW", "ML", "SG", "FS", "OR")] + [(a, "FS") for a in ("DW", "ML", "SG")] + [("FS", "OR")]
    okay = lambda r: r is not None and all(q.get("ok") for q in r[2])  # noqa: E731
    for a, b in pairs:
        if a not in runs or b not in runs:
            continue
        row = {}
        for name in [W2, W1] + [sched(x) for x in LOADS]:
            ra, rb = runs[a].get(name), runs[b].get(name)
            if okay(ra) and okay(rb):
                x = rw.ratio(ra[2], rb[2], boot, seed=0)
                row[name] = None if x is None else {"mean": list(x[0]), "p90": list(x[1])}
        data["ratios"][f"{a}/{b}"] = row
    return data


def kept(v):
    return f"{v['load']:.2f} C" if v["load"] is not None else v["note"]


def show(data):
    m, ref, alone = data["model"], data["slo_ref_s_per_block"], data["dila_alone_mean_s"]
    print(f"## {data['name']}, {data['workload']}: C {data['C']:.3f} req/s")
    print("- SLO reference (the light run at 0.2 C, not a sweep point): "
          + (f"{ref:.4f} s per block of {BLOCK[m]}" if ref else "none yet (main_read.py slo)")
          + "; DiLaServe's: " + (f"{K_DILA} x {alone:.3f} s end to end" if alone else "none yet (the light run has not been read)"))
    for r in data["capacity_refs"]:
        if np.isnan(r["C"]):
            print(f"- (v2) {r['file'][-40:]}: the capacity could not be read (m8/short/capacity90.py)")
            continue
        print(f"- (v2) {r['file'][-40:]}: capacity {fmt(r['C'], 3)} req/s = {fmt(r['ratio'], 3)} of C"
              + ("" if r["within_3pct"] else ": MOVED, loads as nominal -> measured: "
                 + ", ".join(f"{x:g} -> {x / r['ratio']:.2f}" for x in data["loads"])))
    if not data["capacity_refs"]:
        print("- (v2) no capacity reference found")
    for line in data["not_read"]:
        print(f"- (v1) NOT read: {line}")
    for line in data["notes"]:
        print(f"- {line}")
    arms = list(data["arms"])
    head = "| | " + " | ".join(f"{x:g} C" for x in data["loads"]) + " |"
    sep = "|---|" + "---|" * len(data["loads"])
    row = lambda a, vals, d: f"| {LABEL[a]} | " + " | ".join(fmt(v, d) for v in vals) + " |"  # noqa: E731
    print(f"\n(h) SLO attainment at the fixed overload point (the headline number: s = {S_MAIN})\n\n"
          f"| | Poisson {HEADLINE_LOAD} C, s = {S_MAIN} | s = {S_SIDE} | DiLaServe's | {HEADLINE_TRACE} (mean {HEADLINE_LOAD} C), "
          f"s = {S_MAIN} | s = {S_SIDE} | DiLaServe's |\n|---|---|---|---|---|---|---|")
    for a in arms:
        h, w = data["headline"].get(a, {}), data["traces"].get(HEADLINE_TRACE, {}).get(a, {})
        wa = w.get("attain", {})
        print(f"| {LABEL[a]} | {fmt(h.get('main'), 3)} | {fmt(h.get('side'), 3)} | {fmt(h.get('dila'), 3)} | "
              f"{fmt(wa.get(str(S_MAIN)), 3)} | {fmt(wa.get(str(S_SIDE)), 3)} | {fmt(w.get('attain_dila'), 3)} |")
    print(f"\n(sens) SLO attainment at Poisson {HEADLINE_LOAD} C against the SLO scale (the sensitivity figure)\n\n| | "
          + " | ".join(f"s = {x}" for x in S_SENS) + " |\n|---|" + "---|" * len(S_SENS))
    for a in arms:
        print(f"| {LABEL[a]} | " + " | ".join(fmt(data["headline"].get(a, {}).get("by_s", {}).get(str(x)), 3) for x in S_SENS) + " |")
    print(f"\nSLO attainment at s = {S_MAIN} against the load (the main figure)\n\n{head}\n{sep}")
    for a in arms:
        print(row(a, data["arms"][a]["attain"][str(S_MAIN)], 3))
    print(f"\n(m2) the largest load that keeps the SLO at s = {S_MAIN}\n\n| | attainment >= 90% (main) | >= 99% (second) | "
          + " | ".join(f"90% at s = {s}" for s in S_SENS if s != S_MAIN) + " | 90%, DiLaServe's |\n|---|---|---|"
          + "---|" * len(S_SENS))
    for a in arms:
        k = data["keeps_slo"][a]
        print(f"| {LABEL[a]} | {kept(k['main_90'])} | {kept(k['second_99'])} | "
              + " | ".join(kept(k["by_s_90"][str(s)]) for s in S_SENS if s != S_MAIN)
              + f" | {kept(k['dila_90'])} |")
    for title, pick in ((f"SLO attainment at s = {S_SIDE} (beside the main s = {S_MAIN})", lambda v: v["attain"][str(S_SIDE)]),
                        (f"attainment under DiLaServe's definition (end to end within {K_DILA} x the light run's mean)",
                         lambda v: v["attain_dila"])):
        print(f"\n{title}\n\n{head}\n{sep}")
        for a in arms:
            print(row(a, pick(data["arms"][a]), 3))
    for key, title in (("mean", "mean latency, s"), ("p50", "P50, s"), ("p90", "P90, s"), ("p99", "P99, s"),
                       ("throughput", "throughput, req/s")):
        print(f"\n{title}\n\n{head}\n{sep}")
        for a in arms:
            print(row(a, data["arms"][a][key], 2))
    for t, _, title in TRACES:
        print(f"\n(tr) {title}, once per arm\n\n| | mean, s | P50 | P90 | P99 | attainment s = {S_MAIN} | s = {S_SIDE} | "
              "DiLaServe's | requests |\n|---|---|---|---|---|---|---|---|---|")
        for a in arms:
            w = data["traces"][t].get(a)
            if w:
                print(f"| {LABEL[a]} | {fmt(w['mean'])} | {fmt(w['p50'])} | {fmt(w['p90'])} | {fmt(w['p99'])} | "
                      f"{fmt(w['attain'][str(S_MAIN)], 3)} | {fmt(w['attain'][str(S_SIDE)], 3)} | {fmt(w['attain_dila'], 3)} | {w['measured']} |")
    mark = lambda v: "" if v[1] <= 1 <= v[2] else ("+" if v[1] > 1 else "-")  # noqa: E731
    for stat in ("mean", "p90"):
        print(f"\nratios of the {stat} (95% interval; + / - when it excludes 1)\n\n{head[:-1]}| W2 | W1 |\n{sep}---|---|")
        for pair, r in data["ratios"].items():
            a, b = pair.split("/")
            names = [sched(x) for x in LOADS] + [W2, W1]
            cells = [("n/a" if not r.get(n) else f"{r[n][stat][0]:.2f} [{r[n][stat][1]:.2f}, {r[n][stat][2]:.2f}]"
                      f"{mark(r[n][stat])}") for n in names]
            print(f"| {LABEL[a]} / {LABEL[b]} | " + " | ".join(cells) + " |")


def lane_hours(run_dir, gpu):
    """Hours from the first to the last time stamp at a line's end in lane_gpu<g>.log."""
    path = os.path.join(run_dir, f"lane_gpu{gpu}.log")
    if not os.path.exists(path):
        return None
    stamps = re.findall(r"(\d\d:\d\d:\d\d)\s*$", open(path, errors="replace").read(), re.M)
    if len(stamps) < 2:
        return None
    t = [datetime.datetime.strptime(x, "%H:%M:%S") for x in (stamps[0], stamps[-1])]
    return ((t[1] - t[0]).total_seconds() % 86400) / 3600


def pilot(run_dir):
    bad = []
    own = ("FC", "DW", "ML", "FS", "OR")
    for workload, gpu in (("chat", "0"), ("reasoning", "1")):
        data = read_cell(workload, "20", [run_dir], boot=200)
        show(data)
        name = f"LLaDA2.0 {workload}"
        have = sum(1 for a in own if a in data["arms"] for v in data["arms"][a]["p50"] if v is not None) \
            + sum(1 for t, _, _ in TRACES for a in own if a in data["traces"][t])
        p1 = have == 55 and not data["not_read"] and len(data["capacity_refs"]) == 1
        print(f"\n(p1) {name}: {have} of 55 runs read, {len(data['not_read'])} not read, {len(data['capacity_refs'])} capacity "
              f"reference: {'holds' if p1 else 'FAILS'}")
        p2 = all(r["within_3pct"] for r in data["capacity_refs"]) and bool(data["capacity_refs"])
        print(f"(p2) {name}: the capacity reference within 3% of C: {'holds' if p2 else 'does not hold (reported, no stop)'}")
        falls = []
        for a in own:
            mean = [x for x in data["arms"].get(a, {}).get("mean", []) if x is not None and not np.isnan(x)]
            falls += [f"{LABEL[a]} {x0:.2f} -> {x1:.2f}" for x0, x1 in zip(mean, mean[1:]) if x1 < 0.95 * x0]
        fc = data["arms"].get("FC", {}).get("mean", [None])
        both = fc[0] is not None and fc[-1] is not None
        p3 = not falls and both and fc[-1] >= 3 * fc[0]
        print(f"(p3) {name}: mean latency falling by more than 5% between loads: {', '.join(falls) or 'none'}; FCFS at 2.0 C / "
              f"0.5 C = {fmt(fc[-1] / fc[0] if both else None)} (at least 3): {'holds' if p3 else 'FAILS'}")
        h = lane_hours(run_dir, gpu)
        p4 = h is not None and abs(h / EST[gpu] - 1) <= 0.25
        print(f"(p4) GPU {gpu}: {fmt(h)} h against the estimate {EST[gpu]} h"
              + (f" (ratio {h / EST[gpu]:.2f})" if h else "") + f": {'holds' if p4 else 'scale the other jobs by this ratio'}\n")
        bad += [x for x, good in ((f"(p1) {name}", p1), (f"(p3) {name}", p3)) if not good]
    print("PILOT: " + ("(p1) and (p3) hold: the other jobs may be submitted" if not bad else "STOP: " + ", ".join(bad)))
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("cell")
    c.add_argument("workload", choices=list(rw.PREFIX))
    c.add_argument("model", choices=list(BLOCK))
    c.add_argument("dirs", nargs="+")
    c.add_argument("--ref", type=float)
    c.add_argument("--boot", type=int, default=2000)
    c.add_argument("--out")
    p = sub.add_parser("pilot")
    p.add_argument("dir")
    args = ap.parse_args()
    if args.mode == "pilot":
        pilot(args.dir)
        return
    data = read_cell(args.workload, args.model, args.dirs, args.ref, args.boot)
    show(data)
    out = args.out or f"{FS}/m8/main/sweep_data/{args.workload}_{args.model}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(data, open(out, "w"), indent=1)
    print(f"\nfigure data: {out}")


if __name__ == "__main__":
    main()
