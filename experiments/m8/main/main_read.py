"""The main runs' reader at this campaign's settings: m8/w4/read_w3.py with the LLaDA models in blocks of 32 and the
SLO references of this commit.

read_w3.py holds the block per model for the SLO (latency per output block) as the earlier campaign ran it (64 for the
LLaDA models), and reads m8/sched/slo_ref.json, whose LLaDA references are seconds per block of 64. This wrapper changes
neither file: it sets the blocks to 32 for LLaDA2.0 / 2.1 / 2.2 and points the reader at m8/main/slo_ref_main.json, the
earlier references plus this campaign's, which the first mode below writes.

  slo <run dir> ...     the SLO references from the light runs (tags _mx<m>LTo0: Poisson 0.2 C under FCFS on FS's
                        engine, the mixed workload's prompts, order 0): the median latency per output block after
                        the warm-up. Keys 20_b32, 21_b32s, 22_b32, n8 and g_main. Diffusion-Gemma keeps the larger of
                        this light run's and the earlier g_f502990 (the rule for a model with an earlier reference:
                        "slo参考选大的那个就行"); the LLaDA models and Nemotron-8B have no earlier reference at their block
                        or checkpoint. A light run with a failed request or a server error line is refused.
  report | table ...    read_w3.py's modes, same arguments.

    env PYTHONPATH=pyenv/plot pyenv/sglang_0522/bin/python m8/main/main_read.py slo m7/m1/run_<job> [m7/m2/run_<job> ...]
    env PYTHONPATH=pyenv/plot pyenv/sglang_0522/bin/python m8/main/main_read.py report chat m7/m1/run_<job> --model 20
"""
import json
import os
import sys

import numpy as np

FS = os.environ.get("FLUX_EXP_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, f"{FS}/m8/w4")
import read_w3 as rw  # noqa: E402

sr = rw.sr
REF_MAIN = f"{FS}/m8/main/slo_ref_main.json"
BLOCK = {"20": 32, "21": 32, "22": 32, "g": 256, "n8": 32}
KEY = {"20": "20_b32", "21": "21_b32s", "22": "22_b32", "g": "g_main", "n8": "n8"}
EARLIER = {"g": "g_f502990"}


def light(dirs):
    """{model: (median s per block, n, ok, server error lines)} of the mixed workload's light runs found."""
    out = {}
    for m in BLOCK:
        rs, _ = sr.runs_of(dirs, f"_mx{m}LTo0")
        if not rs:
            continue
        (d, tag, rows), = rs.values()
        n, ok, _, err, _ = sr.health(d, tag, rows)
        v = sr.per_block(rw.measured(rows), BLOCK[m])
        out[m] = (float(np.median(v)) if len(v) else float("nan"), n, ok, err)
    return out


def slo(dirs):
    old = json.load(open(sr.REF))
    ref = dict(json.load(open(REF_MAIN))) if os.path.exists(REF_MAIN) else dict(old)
    found = light(dirs)
    if not found:
        sys.exit("no light run (_mx<m>LTo0) in " + ", ".join(dirs))
    bad = False
    for m, (med, n, ok, err) in found.items():
        line = f"- {rw.NAME[m]}: {ok} / {n} ok, {err} server error lines; median {med:.4f} s per block of {BLOCK[m]}"
        if ok != n or err or not np.isfinite(med):
            print(line + ": NOT taken")
            bad = True
            continue
        value = med
        if m in EARLIER:
            value = max(med, old[EARLIER[m]])
            line += f"; earlier {EARLIER[m]} {old[EARLIER[m]]:.4f}: the larger, {value:.4f}"
        ref[KEY[m]] = value
        print(line + f" -> {KEY[m]}")
    json.dump(ref, open(REF_MAIN, "w"), indent=1)
    print(f"written {REF_MAIN} ({', '.join(k for k in KEY.values() if k in ref)})")
    sys.exit(1 if bad else 0)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "slo":
        slo(sys.argv[2:])
        return
    rw.BLOCK.update(BLOCK)
    rw.REF_KEY.update(KEY)
    if os.path.exists(REF_MAIN):
        sr.REF = REF_MAIN
    else:
        print(f"note: {REF_MAIN} does not exist yet (run the slo mode on the light runs): the SLO columns are n/a for "
              "the models without a reference", file=sys.stderr)
    rw.main()


if __name__ == "__main__":
    main()
