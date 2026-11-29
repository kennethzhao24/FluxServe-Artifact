"""FCFS against a policy on the six schedules of one model (M4, dev_guide 10.43).

    python report_sched.py <run dir> [<run dir> ...] [--base native] [--policy srpt]

Reads every ``<tag>_<schedule>.summary`` (online_client.py's ONLINE SUMMARY; the first 10% of the arrivals are
left out) of the run directories, pairs the tags that differ only in the policy field (``_native_`` against
``_srpt_`` etc.), and prints per schedule FCFS's and the policy's mean / P90 / P99 / TTFB P90 and the ratios
FCFS / policy, with GSM8K accuracy over each scenario file (m3/qtest/gsm8k_acc.py's extraction)."""
import glob
import json
import os
import re
import sys

GOLD = os.path.join(os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "m0", "gsm8k_test_answers.json")
NUM_RE = re.compile(r"-?\$?\d[\d,]*\.?\d*")


def norm(x):
    try:
        return float(x.replace(",", "").replace("$", "").rstrip("."))
    except ValueError:
        return None


def extract(text):                     # m3/qtest/gsm8k_acc.py's (that module runs its report at import)
    if not text:
        return None
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        m = NUM_RE.search(boxed[-1])
        if m:
            return norm(m.group(0))
    nums = NUM_RE.findall(text)
    return norm(nums[-1]) if nums else None

ORDER = ["bgpt_w2_L0.5", "bgpt_w1_L0.9", "azcode_w1_L0.5", "pois_L0.9", "pois_L0.95", "pois_L1"]


def summaries(dirs):
    out = {}
    for d in dirs:
        for path in glob.glob(os.path.join(d, "*.summary")):
            name = os.path.basename(path)[: -len(".summary")]
            m = re.match(r"(.*)_((?:bgpt|azcode|pois)_[^_]+(?:_L[\d.]+)?c\d+)$", name)
            if not m:
                continue
            text = open(path).read()
            if "ONLINE SUMMARY " not in text:
                continue
            s = json.loads(text.split("ONLINE SUMMARY ", 1)[1])
            out[(m.group(1), m.group(2))] = (s, path[: -len(".summary")] + ".jsonl")
    return out


def gsm8k(path):
    gold = {f"gsm8k/{i}": norm(g.rsplit("####", 1)[1].strip()) for i, g in enumerate(json.load(open(GOLD)))}
    right = n = 0
    for line in open(path):
        r = json.loads(line)
        tid = r.get("task_id", "")
        if not r.get("ok") or gold.get(tid) is None:
            continue
        n += 1
        a = extract(r.get("text"))
        right += a is not None and abs(a - gold[tid]) < 1e-6
    return right, n


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    base = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "native"
    policy = sys.argv[sys.argv.index("--policy") + 1] if "--policy" in sys.argv else "srpt"
    dirs = [a for a in args if os.path.isdir(a)]
    s = summaries(dirs)
    tags = sorted({t for t, _ in s})
    pairs = [(t, t.replace(f"_{base}_", f"_{policy}_", 1)) for t in tags if f"_{base}_" in t]
    for fcfs, pol in pairs:
        if pol not in tags:
            continue
        print(f"\n## {fcfs}  vs  {pol}\n")
        print("| schedule | n | FCFS mean / P90 / P99 (s) | policy mean / P90 / P99 (s) | FCFS / policy: mean, P90, P99 "
              "| TTFB P90 FCFS / policy (s) | GSM8K FCFS / policy |")
        print("|---|---|---|---|---|---|---|")
        scheds = sorted({sc for t, sc in s if t == fcfs},
                        key=lambda sc: next((i for i, o in enumerate(ORDER) if sc.startswith(o + "c")), 99))
        for sc in scheds:
            if (pol, sc) not in s:
                continue
            a, pa = s[(fcfs, sc)]
            b, pb = s[(pol, sc)]
            ga, gb = gsm8k(pa), gsm8k(pb)
            print(f"| {sc} | {a['measured']} | {a['e2e_mean']:.1f} / {a['e2e_p90']:.1f} / {a['e2e_p99']:.1f} "
                  f"| {b['e2e_mean']:.1f} / {b['e2e_p90']:.1f} / {b['e2e_p99']:.1f} "
                  f"| **{a['e2e_mean'] / b['e2e_mean']:.2f}**, {a['e2e_p90'] / b['e2e_p90']:.2f}, "
                  f"{a['e2e_p99'] / b['e2e_p99']:.2f} | {a['ttfb_p90']:.1f} / {b['ttfb_p90']:.1f} "
                  f"| {ga[0] / max(ga[1], 1):.3f} / {gb[0] / max(gb[1], 1):.3f} (n = {ga[1]}) |")


if __name__ == "__main__":
    main()
