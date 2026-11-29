"""FastServe's metric on our runs: per-request latency / output units (its per-token latency; ours per block of 32),
its mean and P95 per load, and the largest load whose mean / P95 stays within the SLO = 10 x the light-load value."""
import sys, json, glob, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sweep_read as sw
sr, rw = sw.sr, sw.rw
REF = json.load(open(sw.REF_MAIN))[sw.KEY["20"]]
LOADS = ("0.5", "0.75", "0.9", "1.0", "1.1", "1.25", "1.5", "1.75", "2.0")
def under(loads, vals, limit):
    pts = [(float(x), v) for x, v in zip(loads, vals) if v is not None]
    if not pts or pts[0][1] > limit: return "below %g" % pts[0][0] if pts else "-"
    for (x0, v0), (x1, v1) in zip(pts, pts[1:]):
        if v1 > limit: return "%.2f" % (x0 + (limit - v0) / (v1 - v0) * (x1 - x0))
    return "above %g" % pts[-1][0]
# P1's DWS arm is p1d's (the paper's predictor's table, on another node; the earlier arm's files were deleted 2026-11-11)
for title, run, arms in (("pilot (baselines with our runtime; DWS from p1d)", [f"{sw.FS}/m7/p1/run_3702487", f"{sw.FS}/m7/p1d/run_3704836"], ("FC", "DW", "ML", "FS", "OR")),
                         ("p1b (baselines in SGLang's execution; finished schedules only)", [f"{sw.FS}/m7/p1b/run_3706017"], ("FC", "DW", "ML", "FS"))):
    for w, pre in (("chat", "ch"), ("reasoning", "re")):
        print(f"## {title}, {w}; SLO = 10 x {REF:.4f} = {10*REF:.3f} s per block")
        print("| arm | " + " | ".join(f"{x} C" for x in LOADS) + " | max load, mean within SLO | P95 within SLO | 95% of requests within 10x | within 20x |")
        for arm in arms:
            runs = sr.runs_of(run, f"_{pre}20{arm}o0")[0]
            mean, p95, a10, a20 = [], [], [], []
            for x in LOADS:
                r = runs.get(f"pois_L{x}cW")
                done = None
                if r is not None:
                    d, tag, rows = r
                    if os.path.getsize(glob.glob(f"{d}/{tag}_pois_L{x}cW.summary")[0]) == 0: r = None
                if r is None:
                    mean.append(None); p95.append(None); a10.append(None); a20.append(None); continue
                ms = rw.measured(rows); done = [q for q in ms if q.get("ok")]
                pb = sr.per_block(done, 32)
                mean.append(float(pb.mean())); p95.append(float(np.percentile(pb, 95)))
                a10.append(-float((pb <= 10 * REF).sum() / len(ms))); a20.append(-float((pb <= 20 * REF).sum() / len(ms)))
            if all(v is None for v in mean): continue
            cells = " | ".join("-" if m is None else f"{m:.2f} / {p:.1f}" for m, p in zip(mean, p95))
            print(f"| {sw.LABEL[arm]} | {cells} | {under(LOADS, mean, 10*REF)} | {under(LOADS, p95, 10*REF)} | {under(LOADS, a10, -0.95)} | {under(LOADS, a20, -0.95)} |")
        print()
