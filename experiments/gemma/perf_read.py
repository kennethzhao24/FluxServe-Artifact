"""Where the time goes: the reader of experiments/gemma/diag_seq.sbatch TIMING=1 jobs (FLUX_PLAN_TIMING with
FLUX_OVERHEAD_TIMING, one server, several runs one after another on one B200).

    python experiments/gemma/perf_read.py <outputs>/diag_seq_<job> --full-block 0.859 --block-tokens 32

For every run <name> (diag_seq_<job>/timing_<name>.jsonl, its output dir <outputs>/dp1_<w>_<arm>_<job>x<name>) and
every scenario (cut by the run's scen_marks.jsonl, the node's monotonic clock):
  - the clients' view: requests, mean / P50 / P90 latency and the SLO attainment (latency per output block within
    --full-block-s x --full-block; read_cell.py's slo_fb, the first 10% of arrivals left out) for a schedule;
  - the server's view, per forward and per plan (ms): the window's wall time split into the GPU's decode forwards
    (CUDA events: graph replay and the eager work after it), the rest of the plans' execution (prefill, launches, the
    host's reads and block bookkeeping while the GPU waits), and the time between plans: next_plan (the scheduler:
    the native plan, the priorities sent, admission, the contention price), the results and the policy after the plan
    (mask vectors, finished blocks, the native scheduler's update), and the engine loop's own time; "rest of execution"
    includes the results loop (each row's output to its client). Arrivals and the
    policy's deferred updates run on the engine thread while a forward is on the GPU, so they are listed apart
    (overlapped, not on the critical path);
  - for seq_<n> (one request at a time): the same per request, from its first plan (the one with its prefill) to its
    last, and the client's latency less that span (HTTP, tokenization, detokenization, the front).
A plan's interval is [t - plan_ms, t + exec_ms + post_ms]; GPU time of a prefill is not timed on Nemotron and
Diffusion-Gemma (it is in "rest of execution")."""
import argparse
import glob
import json
import math
import os
import re

import numpy as np

SCHED_PARTS = ("p_admit", "p_native", "p_updates", "p_observe")
# the policy's updates after a plan (mask vectors, finished blocks, in-block progress, finishes) are deferred and drained
# while the next plan's forwards run (a_deferred holds them); the native scheduler's own update (a_native) is not
AFTER_PARTS = ("a_native",)
DEFERRED_PARTS = ("a_mask", "a_block", "a_progress", "a_finish", "a_log")
OVERLAP_PARTS = ("a_deferred", "s_engine", "s_vec", "s_admit", "s_log")
WORKER_PARTS = ("w_launch", "w_sync", "w_mask", "w_collect", "w_blocks", "w_results")


def jl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def windows(run_dir):
    """[(scenario, start, end)] from scen_marks.jsonl."""
    out, open_ = [], {}
    for r in jl(os.path.join(run_dir, "scen_marks.jsonl")):
        if "start" in r:
            open_[r["scen"]] = r["start"]
        elif "end" in r and r["scen"] in open_:
            out.append((r["scen"], open_.pop(r["scen"]), r["end"]))
    return out


def gpu(rec):
    p = rec.get("parts", {})
    return p.get("g_graph", 0.0) + p.get("g_tail", 0.0) + p.get("g_fwd", 0.0)


def part(recs, name):
    return sum(r.get("parts", {}).get(name, 0.0) for r in recs)


def client_stats(path, full, s_full, block):
    rows = sorted((r for r in jl(path) if "task_id" in r), key=lambda r: r.get("arrival_s", 0.0))
    meas = rows[int(math.ceil(0.1 * len(rows))):] if rows and "arrival_s" in rows[0] else rows
    ok = [r for r in meas if r.get("ok")]
    lat = np.array([r["latency_s"] for r in ok], float)
    out = {"n": len(rows), "failed": sum(1 for r in rows if not r.get("ok"))}
    if len(lat):
        out.update(mean=lat.mean(), p50=np.percentile(lat, 50), p90=np.percentile(lat, 90))
    if full and ok and "out_tokens" in ok[0]:
        pb = np.array([r["latency_s"] / max(1, math.ceil((r.get("out_tokens") or 0) / block)) if r.get("ok")
                       else np.inf for r in meas])
        out["slo"] = float((pb <= s_full * full).mean())
    return out


def server_view(recs, wall_s, plan_t=None):
    f = sum(r.get("steps", 0) for r in recs) or 1
    n = len(recs) or 1
    longer = [r for r in recs if plan_t and r.get("steps", 0) > plan_t]   # --decode-plan-forwards-idle's long plans
    plan = sum(r["plan_ms"] for r in recs)
    exe = sum(r["exec_ms"] for r in recs)
    post = sum(r["post_ms"] for r in recs)
    g = sum(gpu(r) for r in recs)
    wall = wall_s * 1000.0
    loop = wall - plan - exe - post
    return {"plans": len(recs), "forwards": f, "rows": np.mean([r["rows"] for r in recs]) if recs else 0.0,
            "prefill_plans": sum(1 for r in recs if r.get("prefill")), "wall": wall,
            "longer_plans": len(longer), "longer_forwards": sum(r.get("steps", 0) for r in longer),
            # forwards a plan -> plans (a plan whose rows all ended early counts fewer)
            "lengths": {k: sum(1 for r in recs if r.get("steps", 0) == k)
                        for k in sorted({r.get("steps", 0) for r in recs if r.get("steps", 0)})},
            "f_wall": wall / f, "f_gpu": g / f, "f_exec_rest": (exe - g) / f, "f_between": (plan + post + loop) / f,
            "p_plan": plan / n, "p_post": post / n, "p_loop": loop / n,
            "p_sched": {k: part(recs, k) / n for k in SCHED_PARTS},
            "p_after": {k: part(recs, k) / n for k in AFTER_PARTS},
            "p_deferred": {k: part(recs, k) / n for k in DEFERRED_PARTS},
            "f_worker": {k: part(recs, k) / f for k in WORKER_PARTS},
            "p_overlap": {k: part(recs, k) / n for k in OVERLAP_PARTS},
            "p_results": part(recs, "e_results") / n, "p_release": part(recs, "e_release") / n,
            "gpu_busy": g / wall if wall > 0 else float("nan"),
            "sched_critical": (plan + part(recs, "e_adv")) / wall if wall > 0 else float("nan"),
            "sched_all": (plan + part(recs, "e_adv") + sum(part(recs, k) for k in OVERLAP_PARTS)) / wall
            if wall > 0 else float("nan")}


def per_request(recs, client_rows):
    """seq_<n>: split the plans at each prefill plan; one request each, in order."""
    groups, cur = [], []
    for r in recs:
        if r.get("prefill") and cur:
            groups.append(cur)
            cur = []
        cur.append(r)
    if cur:
        groups.append(cur)
    lat = [r["latency_s"] for r in client_rows if r.get("ok")]
    out = []
    for k, g in enumerate(groups):
        span = (g[-1]["t"] + (g[-1]["exec_ms"] + g[-1]["post_ms"]) / 1000.0) - (g[0]["t"] - g[0]["plan_ms"] / 1000.0)
        d = {"plans": len(g), "forwards": sum(r.get("steps", 0) for r in g), "blocks": sum(r.get("blocks", 0) for r in g),
             "span": span * 1000.0, "plan": sum(r["plan_ms"] for r in g), "exec": sum(r["exec_ms"] for r in g),
             "post": sum(r["post_ms"] for r in g), "gpu": sum(gpu(r) for r in g),
             "prefill_exec": g[0]["exec_ms"] if g[0].get("prefill") else 0.0,
             "after": sum(part(g, k) for k in AFTER_PARTS), "sched": sum(part(g, k) for k in SCHED_PARTS),
             "deferred": part(g, "a_deferred"),
             "overlap": sum(part(g, k) for k in OVERLAP_PARTS)}
        d["loop"] = d["span"] - d["plan"] - d["exec"] - d["post"]
        if k < len(lat):
            d["front"] = lat[k] * 1000.0 - d["span"]
            d["latency"] = lat[k] * 1000.0
        out.append(d)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("diag_dir", help="<outputs>/diag_seq_<job>")
    ap.add_argument("--outputs", help="where the runs' dirs are (default: the diag dir's parent)")
    ap.add_argument("--full-block", type=float, help="the time of a block at a full batch (s), for the SLO")
    ap.add_argument("--full-block-s", type=float, default=5.0)
    ap.add_argument("--block-tokens", type=int, default=256)
    ap.add_argument("--json", help="write every number here")
    args = ap.parse_args()
    outputs = args.outputs or os.path.dirname(os.path.normpath(args.diag_dir))
    job = re.search(r"diag_seq_(\w+)$", os.path.normpath(args.diag_dir))[1]
    dump = {}
    for tf in sorted(glob.glob(os.path.join(args.diag_dir, "timing_*.jsonl")), key=os.path.getmtime):
        name = os.path.basename(tf)[len("timing_"):-len(".jsonl")]
        dirs = glob.glob(os.path.join(outputs, f"dp1_*_{job}x{name}"))
        if not dirs:
            print(f"run {name}: no output dir")
            continue
        run_dir, recs = dirs[0], jl(tf)
        recs.sort(key=lambda r: r["t"])
        cmd = open(os.path.join(run_dir, "command.txt")).read() if os.path.exists(os.path.join(run_dir, "command.txt")) else ""
        tset = re.search(r"--decode-plan-forwards (\d+)", cmd)
        iset = re.search(r"--decode-plan-forwards-idle (\d+)", cmd)
        bset = re.search(r"--decode-plan-forwards-busy (\d+)", cmd)
        qset = re.search(r"--decode-plan-forwards-queued (\d+)", cmd)
        pset = re.search(r"--decode-plan-forwards-prefill (\d+)", cmd)
        rset = re.search(r"--max-num-seqs (\d+)", cmd)
        plan_t = int(tset[1]) if tset else None
        idle = f" ({iset[1]} with free rows)" if iset else ""
        idle += f" ({bset[1]} with full rows and a long queue)" if bset else ""
        idle += f" ({qset[1]} while requests wait for a resident place)" if qset else ""
        mset = re.search(r"--decode-plan-prefill-max (\d+)", cmd)
        idle += f" ({pset[1]} in plans that admit requests{', fewer than ' + mset[1] if mset else ''})" if pset else ""
        print(f"\n=== run {name}: T {tset[1] if tset else '?'}{idle}, R {rset[1] if rset else '?'} "
              f"({os.path.basename(run_dir)}, {len(recs)} plan records)")
        for scen, t0, t1 in windows(run_dir):
            w = [r for r in recs if t0 <= r["t"] <= t1]
            sv = server_view(w, t1 - t0, plan_t)
            cpath = os.path.join(run_dir, f"{scen}.jsonl")
            cs = client_stats(cpath, args.full_block, args.full_block_s, args.block_tokens) if os.path.exists(cpath) else {}
            dump[f"{name}/{scen}"] = {"client": cs, "server": sv}
            line = f"  {scen}: {cs.get('n', 0)} requests ({cs.get('failed', 0)} failed)"
            if "mean" in cs:
                line += f", latency mean {cs['mean']:.2f} s, P50 {cs['p50']:.2f}, P90 {cs['p90']:.2f}"
            if "slo" in cs:
                line += f", SLO {cs['slo']:.3f}"
            print(line)
            longer = (f"; {sv['longer_plans']} plans longer than T ({sv['longer_forwards'] / max(sv['forwards'], 1):.0%}"
                      f" of the forwards)") if (iset or qset) else ""
            if iset or bset or qset:
                longer += "; forwards a plan: " + ", ".join(f"{k}: {n}" for k, n in sv["lengths"].items())
            print(f"    {sv['plans']} plans ({sv['prefill_plans']} with a prefill), {sv['forwards']} forwards, "
                  f"{sv['rows']:.1f} rows a plan; GPU busy {sv['gpu_busy']:.1%} of the {sv['wall'] / 1000:.0f} s{longer}")
            wk = sv["f_worker"]
            print(f"    per forward: wall {sv['f_wall']:.2f} ms = the model's forward on the GPU {sv['f_gpu']:.2f} + the rest "
                  f"of the plan {sv['f_exec_rest']:.2f} (the step's sampling and commit, prefills, launches, the host's "
                  f"reads and bookkeeping) + between plans {sv['f_between']:.2f}; the worker per forward: launch "
                  f"{wk['w_launch']:.2f}, waiting for the step {wk['w_sync']:.2f}, mask vectors {wk['w_mask']:.2f}, "
                  f"finished blocks {wk['w_blocks']:.2f}, results {wk['w_results']:.2f}")
            sc = sv["p_sched"]
            af = sv["p_after"]
            dfr = sv["p_deferred"]
            ov = sv["p_overlap"]
            print(f"    per plan, between plans (the GPU idle): next_plan {sv['p_plan']:.2f} ms (native {sc['p_native']:.2f}, "
                  f"priorities {sc['p_updates']:.2f}, admission {sc['p_admit']:.2f}, contention {sc['p_observe']:.2f}); "
                  f"after the plan {sv['p_post']:.2f} (the native scheduler's update {af['a_native']:.2f}, release "
                  f"{sv['p_release']:.2f}); engine loop {sv['p_loop']:.2f}")
            print(f"    per plan, overlapped with the GPU: the policy's deferred updates {ov['a_deferred']:.2f} ms (mask "
                  f"vectors {dfr['a_mask']:.2f}, finished blocks and progress {dfr['a_block'] + dfr['a_progress']:.2f}, "
                  f"finishes {dfr['a_finish']:.2f}), arrivals {ov['s_engine'] + ov['s_vec'] + ov['s_admit'] + ov['s_log']:.2f}; "
                  f"the scheduler on the critical path {sv['sched_critical']:.1%} of the wall, in all {sv['sched_all']:.1%}")
            if scen.startswith("seq_") and os.path.exists(cpath):
                rq = per_request(w, jl(cpath))
                if rq:
                    m = {k: float(np.mean([d[k] for d in rq if k in d])) for k in rq[0]}
                    dump[f"{name}/{scen}"]["per_request"] = m
                    lat = m.get("latency", float("nan"))
                    print(f"    one request at a time ({len(rq)}): latency {lat:.0f} ms, {m['forwards']:.0f} forwards, "
                          f"{m['blocks']:.1f} blocks, {m['plans']:.0f} plans; of the latency: GPU decode {m['gpu']:.0f} ms "
                          f"({m['gpu'] / lat:.1%}), the prefill plan {m['prefill_exec']:.0f} ({m['prefill_exec'] / lat:.1%}), "
                          f"rest of execution {m['exec'] - m['gpu'] - m['prefill_exec']:.0f} "
                          f"({(m['exec'] - m['gpu'] - m['prefill_exec']) / lat:.1%}), next_plan {m['plan']:.0f} "
                          f"({m['plan'] / lat:.1%}), after the plan {m['post']:.0f} ({m['post'] / lat:.1%}), the policy's "
                          f"deferred updates {m['deferred']:.0f} (overlapped), engine loop {m['loop']:.0f} ({m['loop'] / lat:.1%}), outside the plans "
                          f"(HTTP, tokens, front) {m.get('front', float('nan')):.0f} ({m.get('front', float('nan')) / lat:.1%})")
                    print(f"      per forward: {m['span'] / max(m['forwards'], 1):.2f} ms, of which GPU "
                          f"{m['gpu'] / max(m['forwards'], 1):.2f}; the scheduler on the critical path (next_plan + the "
                          f"native update) {(m['plan'] + m['after']) / max(m['forwards'], 1):.2f} ms a forward, "
                          f"{(m['plan'] + m['after']) / lat:.1%} of the latency")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(dump, fh, default=float)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
