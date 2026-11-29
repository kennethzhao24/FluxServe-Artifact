"""actual_cfg.py (2026-11-06): what each rerun's servers actually ran, against CONFIG.md 2.1's baseline rule
(user, 2026-11-05: FCFS and DWS block-synchronous with R = B_f; SPF and MLFQ block-synchronous with FS's R; the Oracle
= FS's mechanisms, an upper bound; Nemotron's baselines without the masked head, which needs plans).
For every lane entry of a run dir's LANES: the policy from the lane (POLICY, PRIORTABLE; CAP_N without SCENS = the
capacity reference "CC"), the engine from the server's own start-up Config (decode_plan_forwards, max_num_seqs = R,
max_forward_batch = B_f, decode_head_masked, fp8_attention_kernel, the checkout in its paths). Entries whose server has
not started are checked from the lane alone (marked "lane"). A DRY output (PRETEST=..., LANE0=..., LANE1=...) is
checked from its lanes only.
  python3 m8/rerun/actual_cfg.py [--frozen] [--exec plans2|blocksync] [--tree <sha>] <run dir> ... [--dry <name>=<dry output file>] ...
--frozen (2026-11-06; user, choosing "往后都改，加一次对照"): for the jobs named after it, DWS must also run without the
refresh from the finished blocks at block boundaries: BLEND=1 BLENDW=0 in its lane entry (inside_vl16.sh) and, once its
server ran, the tag _bw0 in its file names (the lane script adds it with the flag).
--exec plans2 (the default since 2026-11-08; user: "baseline的fcfs是T=2 但不带抢占（R = B），其他算法（dws）等，则没有progressive
scheduling，只有一次", "那也只能块抢占，因为我们的main contribution就是intra-block的抢占"): every entry runs FS's plans; FCFS, DWS,
SPF and Continuum (SESSION=fcfs) at R = B_f; MLFQ and Autellix's PLAS (SESSION=plas) at FS's R with rows kept to block
ends (--block-boundary-rows); Nemotron's entries all with the masked head; DWS frozen as --frozen asks; the host tier
(KVHOST, KVHOSTKEEP) the same on every entry of a model; every entry on one commit (--tree <sha>, else the entries' own).
--exec blocksync checks the earlier campaign's rule (the module's first paragraph) on f502990.
--base fdfo (2026-11-10, with --exec plans2; user: "基线不要T=2，都是T=1吧", "dws也可以用T=1、prefill 优先来做"): the baselines
(FCFS, DWS, SPF, MLFQ, Continuum, PLAS) run SGLang's execution model, one forward a plan and no decode with prefill;
FS, the Oracle and the references keep plans of 2 with decode with prefill. Checked from the lanes (PLANFW, DWP).
--base plans2 (the default) is the rule above: every entry runs FS's plans."""
import glob
import json
import os
import re
import sys
from collections import OrderedDict

ARM_ORDER = ["CC", "SLO", "FS", "OR", "FCFS", "DWS", "SPF", "MLFQ", "CT", "PL"]


def lanes_of(path):
    lanes = OrderedDict()
    text = open(path).read()
    for line in text.splitlines():
        for name in ("LANE0", "LANE1"):
            if line.startswith(name + "="):
                lanes[name] = line.split("=", 1)[1].strip()
    return lanes


def entries(lanes):
    for lane, s in lanes.items():
        for e in s.split(";"):
            e = e.strip()
            if not e or e.startswith("@"):
                continue
            yield lane, dict(t.split("=", 1) for t in e.split() if "=" in t)


def arm_of(d):
    pol = d.get("POLICY", "fcfs")
    if "CAP_N" in d and "SCENS" not in d:
        return "CC"
    if d.get("TAGSUF", "").endswith("slt"):   # the light load's SLO reference: FCFS on FS's engine (RS3b's _nfslt)
        return "SLO"
    if pol == "srpt":
        return "DWS" if "PRIORTABLE" in d else "FS"
    if pol == "fcfs" and d.get("SESSION") in ("fcfs", "plas"):   # Continuum's program order, Autellix's PLAS
        return {"fcfs": "CT", "plas": "PL"}[d["SESSION"]]
    return {"oracle": "OR", "fcfs": "FCFS", "spf": "SPF", "mlfq": "MLFQ"}.get(pol, pol.upper())


def server_config(path):
    s = open(path, errors="replace").read()
    i = s.find("Config   {")
    if i < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(s[s.index("{", i):])
    except ValueError:
        return None
    return obj, s


def model_key(m):
    return {"llada20": "LLaDA2.0", "llada21": "LLaDA2.1", "llada22": "LLaDA2.2", "gemma": "Gemma",
            "nemotron": "Nemotron"}.get(m, m)


def check_job(name, run, lanes, frozen=False, exec_mode="plans2", tree=None, base="plans2"):
    rows = []
    for lane, d in entries(lanes):
        arm, model = arm_of(d), d.get("MODEL", "?")
        tag = d.get("TAGSUF", "?")
        r = dict(lane=lane, model=model, arm=arm, tag=tag, src="lane",
                 plan=int(d.get("PLANFW", 0)), R=int(d.get("MAXSEQ", -1)), Bf=int(d.get("FWD", -1)),
                 hm="HEADMASK" in d, fi8=d.get("FI8", "-"), tree=os.path.basename(os.path.dirname(d.get("SRC_ALT", "?/?"))),
                 flags=" ".join(k for k in ("PRIORTABLE", "AGING", "MLFQQ", "RETRACTPRIO", "BLEND", "ROWCONT", "ORACLE",
                                            "KVHOST", "KVADM", "PREEMPT") if k in d),
                 sched=d.get("SCENS", "capacity"), status="not started", blend=d.get("BLEND"), blendw=d.get("BLENDW"),
                 stem=None, bb="BBROWS" in d, host=(d.get("KVHOST"), "KVHOSTKEEP" in d), dwp="DWP" in d)
        if run:
            logs = glob.glob(f"{run}/*{tag}_server.log")
            if len(logs) == 1:
                got = server_config(logs[0])
                if got:
                    cfg, text = got
                    sv = cfg["server"]
                    full = os.path.basename(logs[0])[:-len("_server.log")]
                    r["stem"] = full
                    lane_log = open(f"{run}/lane_gpu{lane[-1]}.log", errors="replace").read()
                    trees = sorted(set(re.findall(r"/code/([0-9a-f]{7})/", text)))
                    if not trees:   # Diffusion-Gemma's Config names no path: the entry the lane echoed before the launch
                        echoed = [l for l in lane_log.splitlines()
                                  if l.startswith("=== lane ") and re.search(rf"TAGSUF={re.escape(tag)}( |$)", l)]
                        trees = sorted({m + " (lane echo)" for l in echoed
                                        for m in re.findall(r"SRC_ALT=\S*/code/([0-9a-f]{7})/", l)})
                    r.update(src="server", plan=int(sv["decode_plan_forwards"]), R=int(sv["max_num_seqs"]),
                             Bf=int(sv["max_forward_batch"]), hm=bool(sv["decode_head_masked"]),
                             fi8=sv.get("fp8_attention_kernel"),
                             tree=trees[0].split()[0] if len(trees) == 1 else "OTHER: " + (",".join(trees) or "?"))
                    if "block_boundary_rows" in sv:           # servers of the commit that has the flag report it
                        r["bb"] = bool(sv["block_boundary_rows"])
                    if "kv_host_keep_device" in sv:
                        r["host"] = (str(sv.get("kv_host_pages") or "") or None, bool(sv["kv_host_keep_device"]))
                    r["status"] = "done" if f"=== {full} done" in lane_log else "running"
            elif len(logs) > 1:
                r["status"] = f"AMBIGUOUS ({len(logs)} logs)"
        rows.append(r)
    # the rule, per model: FS's R and plan from FS's own entries
    bad = []
    if exec_mode == "plans2":
        bad = plans2_rule(rows, frozen, tree, base)
    for model in sorted({r["model"] for r in rows}) if exec_mode == "blocksync" else ():
        fs = [r for r in rows if r["model"] == model and r["arm"] == "FS"]
        fsR = {r["R"] for r in fs}
        fsP = {r["plan"] for r in fs}
        for r in rows:
            if r["model"] != model:
                continue
            why = []
            if r["arm"] in ("FCFS", "DWS"):
                if r["plan"] != 0: why.append(f"plan {r['plan']} != 0")
                if r["R"] != r["Bf"]: why.append(f"R {r['R']} != B_f {r['Bf']}")
            elif r["arm"] in ("SPF", "MLFQ"):
                if r["plan"] != 0: why.append(f"plan {r['plan']} != 0")
                if fsR and r["R"] not in fsR: why.append(f"R {r['R']} not FS's {sorted(fsR)}")
            elif r["arm"] in ("FS", "OR", "CC", "SLO"):
                if r["plan"] == 0: why.append("no plans")
                if fsP and r["plan"] not in fsP: why.append(f"plan {r['plan']} not FS's {sorted(fsP)}")
                if fsR and r["R"] not in fsR: why.append(f"R {r['R']} not FS's {sorted(fsR)}")
            if model == "nemotron":
                if r["arm"] in ("FCFS", "DWS", "SPF", "MLFQ") and r["hm"]: why.append("masked head on a baseline")
                if r["arm"] in ("FS", "OR", "CC", "SLO") and not r["hm"]: why.append("FS-side entry without the masked head")
            if r["arm"] == "DWS" and "PRIORTABLE" not in r["flags"]: why.append("DWS without its table")
            if frozen and r["arm"] == "DWS":
                if (r["blend"], r["blendw"]) != ("1", "0"): why.append("DWS refreshes at block boundaries (needs BLEND=1 BLENDW=0)")
                if r["stem"] is not None and "_bw0_" not in r["stem"] + "_": why.append("DWS server without _bw0 in its tag")
            if r["blendw"] is not None and r["arm"] != "DWS": why.append("BLENDW outside DWS")
            if r["tree"] != (tree or "f502990"): why.append(f"tree {r['tree']}")
            if why:
                bad.append(f"  {r['lane']} {r['tag']} ({model} {r['arm']}): " + "; ".join(why))
    # summary: one line per (model, arm, configuration)
    print(f"== {name}" + (f"  ({run})" if run else "  (lanes of the DRY output)") + ("  [--frozen]" if frozen else "")
          + f"  [--exec {exec_mode}]")
    groups = OrderedDict()
    for r in sorted(rows, key=lambda r: (r["model"], ARM_ORDER.index(r["arm"]) if r["arm"] in ARM_ORDER else 99)):
        k = (r["model"], r["arm"], r["plan"], r["R"], r["Bf"], r["hm"], r["fi8"], r["tree"],
             r["flags"] + (f" BLENDW={r['blendw']}" if r["blendw"] is not None else "") + (" BBROWS" if r["bb"] else "")
             + (" KVHOSTKEEP" if r["host"][1] else ""))
        g = groups.setdefault(k, dict(n=0, server=0, done=0))
        g["n"] += 1
        g["server"] += r["src"] == "server"
        g["done"] += r["status"] == "done"
    print(f"  {'model':9} {'arm':5} {'plan':>4} {'R':>5} {'B_f':>4} {'mhead':5} {'fi8':5} {'tree':8} {'entries':>17}  lane flags")
    for (model, arm, plan, R, Bf, hm, fi8, tree, flags), g in groups.items():
        cnt = f"{g['n']} ({g['server']} srv, {g['done']} done)"
        print(f"  {model_key(model):9} {arm:5} {plan:>4} {R:>5} {Bf:>4} {str(hm):5} {str(fi8):5} {tree:8} {cnt:>17}  {flags}")
    print("  rule: " + ("OK, every entry" if not bad else f"{len(bad)} entries break it"))
    for b in bad:
        print(b)
    print()
    return not bad


BASELINES = ("FCFS", "DWS", "SPF", "CT", "MLFQ", "PL")


def plans2_rule(rows, frozen, tree, base="plans2"):
    """--exec plans2's rule (the module docstring); one line per entry that breaks it. ``base``: fdfo = the baselines
    one forward a plan and prefill-first."""
    bad = []
    trees = {r["tree"] for r in rows if r["tree"] != "?"}
    for model in sorted({r["model"] for r in rows}):
        mine = [r for r in rows if r["model"] == model]
        fs = [r for r in mine if r["arm"] == "FS"]
        fsR, fsP = {r["R"] for r in fs}, {r["plan"] for r in fs} or {2}
        hosts = {r["host"] for r in mine}
        for r in mine:
            why = []
            if base == "fdfo" and r["arm"] in BASELINES:
                if r["plan"] != 1: why.append(f"plan {r['plan']}, not one forward (--base fdfo)")
                if r["dwp"]: why.append("decode with prefill on a baseline (--base fdfo)")
            elif r["plan"] not in fsP or r["plan"] == 0:
                why.append(f"plan {r['plan']} not FS's {sorted(fsP)}")
            if r["arm"] in ("FCFS", "DWS", "SPF", "CT"):
                if r["R"] != r["Bf"]: why.append(f"R {r['R']} != B_f {r['Bf']}")
                if r["bb"]: why.append("block-boundary rows on an R = B_f baseline")
            elif r["arm"] in ("MLFQ", "PL"):
                if fsR and r["R"] not in fsR: why.append(f"R {r['R']} not FS's {sorted(fsR)}")
                if r["R"] <= r["Bf"]: why.append(f"R {r['R']} <= B_f {r['Bf']}")
                if not r["bb"]: why.append("rows may change mid-block (no --block-boundary-rows)")
            elif r["arm"] in ("FS", "OR", "CC", "SLO"):
                if fsR and r["R"] not in fsR: why.append(f"R {r['R']} not FS's {sorted(fsR)}")
            if model == "nemotron" and not r["hm"]: why.append("Nemotron entry without the masked head")
            if r["arm"] == "DWS" and "PRIORTABLE" not in r["flags"]: why.append("DWS without its table")
            if r["arm"] == "DWS" and (r["blend"], r["blendw"]) != ("1", "0"):
                why.append("DWS refreshes at block boundaries (needs BLEND=1 BLENDW=0)")
            if frozen and r["arm"] == "DWS" and r["stem"] is not None and "_bw0_" not in r["stem"] + "_":
                why.append("DWS server without _bw0 in its tag")
            if r["blendw"] is not None and r["arm"] != "DWS": why.append("BLENDW outside DWS")
            if len(hosts) > 1: why.append(f"host tier {r['host']} differs within {model} ({sorted(hosts, key=str)})")
            if tree is not None and r["tree"] not in (tree, "?"): why.append(f"tree {r['tree']} not {tree}")
            elif tree is None and len(trees) > 1: why.append(f"entries on several trees {sorted(trees)}")
            if why:
                bad.append(f"  {r['lane']} {r['tag']} ({model} {r['arm']}): " + "; ".join(why))
    return bad


def main():
    args = sys.argv[1:]
    ok = True
    frozen = False
    exec_mode, tree, base = "plans2", None, "plans2"
    i = 0
    while i < len(args):
        if args[i] == "--frozen":
            frozen = True
            i += 1
        elif args[i] == "--base":
            base = args[i + 1]
            if base not in ("plans2", "fdfo"):
                sys.exit(f"--base {base}: plans2 or fdfo")
            i += 2
        elif args[i] == "--exec":
            exec_mode = args[i + 1]
            if exec_mode not in ("plans2", "blocksync"):
                sys.exit(f"--exec {exec_mode}: plans2 or blocksync")
            i += 2
        elif args[i] == "--tree":
            tree = args[i + 1]
            i += 2
        elif args[i] == "--dry":
            name, path = args[i + 1].split("=", 1)
            ok &= check_job(name, None, lanes_of(path), frozen, exec_mode, tree, base)
            i += 2
        else:
            run = args[i].rstrip("/")
            ok &= check_job(run.split("/")[-2].upper() + " " + run.split("_")[-1], run, lanes_of(f"{run}/LANES"), frozen,
                            exec_mode, tree, base)
            i += 1
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
