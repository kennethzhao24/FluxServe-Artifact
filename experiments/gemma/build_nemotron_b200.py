"""Nemotron-Labs-Diffusion-14B's request-scheduler tables on a B200, from experiments/gemma/trace_b200.sbatch
MODEL=nemotron's runs (the user's choice of 2026-11-21: the 14B on 1 and 2 B200s):

    python experiments/gemma/build_nemotron_b200.py --calib <trace_b200_nemotron_calib_<job>> \
        --eval chat=<trace_b200_nemotron_eval_chat_<job>> reasoning=<trace_b200_nemotron_eval_reasoning_<job>> \
        [--layer L] [--model <the checkpoint's snapshot directory>]

1. FS's profiles of the 854 calibration prompts, all traced on the B200 (as Diffusion-Gemma's profile_gemma_b200_c854):
   the admission vectors are the prompt's mean input embedding, rendered with the checkpoint's chat template as the
   server renders Nemotron's chat requests (token_embeddings.py). The mask vectors are the mean of one layer over block
   0's masked positions at its first step (merge_layer_trace.py). The layer is --layer, or else the layer with the best
   10-fold cross-validated Kendall tau of layer_sweep.py at no PCA, as the profiles' policy uses them. Then
   build_profile.py writes flux-scheduler/profiles/profile_nemotron14_b200_c854[_mask].npz.
2. The 614 among them (the calibration requests of every model's 614 profile), as profile_nemotron14_b200[_mask].npz:
   DWS's --policy-profile and its predictor's training set.
3. The Oracle's table, {task_id: [steps of each block]}, from the chat and reasoning evaluation runs: build_oracle.py
   on each, then joined. The mixed pool's prompts are the other two pools'. Output:
   experiments/m5/oracle/oracle_nemotron14_b200.json.
Nothing is trained. The traces count forwards and blocks, so they carry over to plans and to the masked head (the
traces run block by block without it)."""
import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TOOLS = os.path.join(REPO, "flux-scheduler", "tools")
PROFILES = os.path.join(REPO, "flux-scheduler", "profiles")
ORACLES = os.path.join(REPO, "experiments", "m5", "oracle")
NAME = "nemotron14_b200"
TAG = "nemotron14_c854"
SNAPSHOT = "/blue/juwang.ucf/yo493393.ucf/huggingface/hub/models--nvidia--Nemotron-Labs-Diffusion-14B/snapshots/" \
           "f8c3e2c078e193599b8882d965b1001c456ba738"
EMB_NAME = "encoder.embed_tokens.weight"          # the 14B's input embedding (one safetensors file)
REF_614 = os.path.join(PROFILES, "profile_nemotron8.npz")   # its traces name the 614 calibration requests


def run(*cmd: str) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True)


def load(path: str):
    z = np.load(path, allow_pickle=False)
    return z["emb"], json.loads(str(z["traces"])), json.loads(str(z["meta"]))


def best_layer(sweep_md: str) -> int:
    """The layer with the highest tau at no PCA in layer_sweep.py's table (the mask array)."""
    best = None
    for line in open(sweep_md, encoding="utf-8"):
        m = re.match(r"\| mask \| (\d+) \| (-?[\d.]+) \|", line)
        if m and (best is None or float(m[2]) > best[1]):
            best = (int(m[1]), float(m[2]))
    if best is None:
        sys.exit(f"no mask rows in {sweep_md}")
    print(f"mask layer {best[0]} (10-fold CV tau {best[1]:.3f} at no PCA)")
    return best[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True, help="trace_b200.sbatch MODEL=nemotron MODE=calib's output dir")
    ap.add_argument("--eval", nargs="+", required=True, help="<workload>=<MODE=eval output dir>, chat and reasoning")
    ap.add_argument("--layer", type=int, help="the mask vectors' layer (default: layer_sweep.py's best)")
    ap.add_argument("--model", default=SNAPSHOT)
    ap.add_argument("--profiles", default=PROFILES)
    ap.add_argument("--oracles", default=ORACLES)
    args = ap.parse_args()
    r = args.calib
    tokemb, layers = os.path.join(r, "tokemb.npz"), os.path.join(r, "layers.npz")
    if not os.path.exists(tokemb):
        run(os.path.join(TOOLS, "token_embeddings.py"), "--data", os.path.join(r, "calib854.jsonl"), "--model",
            args.model, "--chat-template", "--emb-name", EMB_NAME, "--out", tokemb)
    if not os.path.exists(layers):
        run(os.path.join(TOOLS, "merge_layer_trace.py"), "--run", r, "--tag", TAG, "--out", layers)
    layer = args.layer
    if layer is None:
        sweep = os.path.join(r, "layer_sweep.md")
        if not os.path.exists(sweep):
            run(os.path.join(TOOLS, "layer_sweep.py"), "--run", r, "--tag", TAG, "--emb-file", layers,
                "--arrays", "mask", "--pcs", "none", "--out", sweep)
        layer = best_layer(sweep)
    new_p, new_m = os.path.join(r, "profile_c854_all.npz"), os.path.join(r, "profile_c854_all_mask.npz")
    run(os.path.join(TOOLS, "build_profile.py"), "--run", r, "--tag", TAG, "--emb-file", tokemb, "--emb", "mean",
        "--out", new_p)
    run(os.path.join(TOOLS, "build_profile.py"), "--run", r, "--tag", TAG, "--emb-file", layers, "--emb", "mask",
        "--emb-layer", str(layer), "--out", new_m)
    calib = {json.loads(line)["metadata"]["task_id"] for line in open(os.path.join(r, "calib854.jsonl"))}
    six14 = {t["rid"] for t in load(REF_614)[1]}
    if not six14 <= calib:
        sys.exit(f"{len(six14 - calib)} of the 614 are not among the 854")
    for suffix, new in (("", new_p), ("_mask", new_m)):
        ne, nt, nm = load(new)
        missing = calib - {t["rid"] for t in nt}
        if missing:
            sys.exit(f"{len(missing)} of the 854 have no trace, e.g. {sorted(missing)[:5]}")
        for name, keep in ((f"{NAME}_c854", calib), (NAME, six14)):
            idx = [i for i, t in enumerate(nt) if t["rid"] in keep]
            traces = [nt[i] for i in idx]
            meta = dict(nm, requests=len(traces), source=f"{os.path.relpath(r, REPO)} ({len(traces)} of {TAG})")
            out = os.path.join(args.profiles, f"profile_{name}{suffix}.npz")
            np.savez_compressed(out, emb=ne[idx].astype(np.float32), traces=np.array(json.dumps(traces)),
                                meta=np.array(json.dumps(meta)))
            fw = np.array([sum(t["s"]) for t in traces])
            print(f"wrote {out}: {len(traces)} requests, emb {ne[idx].shape}, forwards a request {fw.mean():.1f}, "
                  f"blocks {np.mean([len(t['s']) for t in traces]):.2f}")
    table = {}
    for item in args.eval:
        w, _, d = item.partition("=")
        tmp = os.path.join(d, f"oracle_{w}.json")
        run(os.path.join(TOOLS, "build_oracle.py"), "--run", d, "--tag", f"nemotron14_b200_{w}", "--out", tmp)
        part = json.load(open(tmp))
        clash = [k for k in part if k in table and table[k] != part[k]]
        if clash:
            print(f"{w}: {len(clash)} prompts in two pools with different steps; the first pool's kept", file=sys.stderr)
        for k, v in part.items():
            table.setdefault(k, v)
        print(f"{w}: {len(part)} requests, {np.mean([len(v) for v in part.values()]):.2f} blocks and "
              f"{np.mean([sum(v) for v in part.values()]):.1f} forwards a request")
    out = os.path.join(args.oracles, f"oracle_{NAME}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(table, f)
    print(f"wrote {out}: {len(table)} requests")


if __name__ == "__main__":
    main()
