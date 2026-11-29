"""FS's profiles of the 854 calibration prompts on Diffusion-Gemma, from experiments/gemma/calib_trace.sbatch's run:

    python experiments/gemma/build_c854.py --run experiments/gemma/outputs/calib854_<job> \
        --model <the checkpoint's snapshot directory> [--out flux-scheduler/profiles]

As the LLaDA models' were built (flux-scheduler/profiles/README.md): the 614's files stay as they are and the other
240 (ShareGPT, MBPP, GSM8K train, HumanEval) are traced once with the 614's settings and joined to them. Nothing is
trained. Steps:
  1. the admission vectors: flux-scheduler/tools/token_embeddings.py (the mean input embedding of the prompt rendered
     with the checkpoint's chat template), and the mask vectors: merge_layer_trace.py (layer 18, the 614's);
  2. build_profile.py on the run, both kinds, for all 854 traced;
  3. the check: on the 614 traced again, the new vectors against the stored ones (cosine) and the new blocks and
     forwards against the stored ones (the engine and the outputs changed since, so close, not equal);
  4. the join: the stored 614 records and vectors, then the 240's, into profile_gemma_c2k_fi8_c854[_mask].npz with
     meta.merged naming both sources.
--fresh NAME (another engine's run, e.g. experiments/gemma/trace_b200.sbatch MODE=calib on a B200): no join; all 854
of the run go into profile_NAME[_mask].npz, after the same check against the RTX PRO 6000's 854
(profile_gemma_c2k_fi8_c854[_mask].npz). The admission vectors do not depend on the engine (the prompt's mean input
embedding), so a tokemb.npz copied from the RTX PRO 6000's run is the same file."""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TOOLS = os.path.join(REPO, "flux-scheduler", "tools")
PROFILES = os.path.join(REPO, "flux-scheduler", "profiles")
NAME = "gemma_c2k_fi8"
TAG = "gemma_c854"
MASK_LAYER = 18


def run(*cmd: str) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True)


def load(path: str):
    z = np.load(path, allow_pickle=False)
    return z["emb"], json.loads(str(z["traces"])), json.loads(str(z["meta"]))


def compare(kind: str, old, new, what: str = "of the 614 traced again") -> None:
    (oe, ot, _), (ne, nt, _) = old, new
    at = {r["rid"]: i for i, r in enumerate(nt)}
    common = [i for i, r in enumerate(ot) if r["rid"] in at]
    j = [at[ot[i]["rid"]] for i in common]
    a, b = oe[common], ne[j]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)
    blocks_o = np.array([len(ot[i]["s"]) for i in common])
    blocks_n = np.array([len(nt[k]["s"]) for k in j])
    fw_o = np.array([sum(ot[i]["s"]) for i in common])
    fw_n = np.array([sum(nt[k]["s"]) for k in j])
    rank = lambda x: np.argsort(np.argsort(x))
    rho = np.corrcoef(rank(fw_o), rank(fw_n))[0, 1]
    print(f"{kind}: {len(common)} {what}; vector cosine min {cos.min():.4f} median "
          f"{np.median(cos):.4f}; same block count {np.mean(blocks_o == blocks_n):.2f}; forwards a request "
          f"{fw_o.mean():.1f} stored vs {fw_n.mean():.1f} now, Spearman {rho:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=PROFILES)
    ap.add_argument("--fresh", help="write all of the run's traces as profile_FRESH[_mask].npz, without the join")
    args = ap.parse_args()
    r = args.run
    tokemb, layers = os.path.join(r, "tokemb.npz"), os.path.join(r, "layers.npz")
    new_p, new_m = os.path.join(r, "profile_c854_all.npz"), os.path.join(r, "profile_c854_all_mask.npz")
    if not os.path.exists(tokemb):
        run(os.path.join(TOOLS, "token_embeddings.py"), "--data", os.path.join(r, "calib854.jsonl"),
            "--model", args.model, "--chat-template", "--emb-name", "model.decoder.embed_tokens.weight", "--out", tokemb)
    if not os.path.exists(layers):
        run(os.path.join(TOOLS, "merge_layer_trace.py"), "--run", r, "--tag", TAG, "--out", layers)
    run(os.path.join(TOOLS, "build_profile.py"), "--run", r, "--tag", TAG, "--emb-file", tokemb, "--emb", "mean",
        "--out", new_p)
    run(os.path.join(TOOLS, "build_profile.py"), "--run", r, "--tag", TAG, "--emb-file", layers, "--emb", "mask",
        "--emb-layer", str(MASK_LAYER), "--out", new_m)
    if args.fresh:
        for suffix, new in (("", new_p), ("_mask", new_m)):
            ref = os.path.join(PROFILES, f"profile_{NAME}_c854{suffix}.npz")
            cur = load(new)
            compare("prompt" if not suffix else "mask", load(ref), cur, "of the RTX PRO 6000's 854 traced on this engine")
            ne, nt, nm = cur
            calib = {json.loads(line)["metadata"]["task_id"] for line in open(os.path.join(r, "calib854.jsonl"))}
            missing = calib - {t["rid"] for t in nt}
            if missing:
                sys.exit(f"{len(missing)} of the 854 have no trace, e.g. {sorted(missing)[:5]}")
            out = os.path.join(args.out, f"profile_{args.fresh}{suffix}.npz")
            meta = dict(nm, requests=len(nt), source=f"{os.path.relpath(r, REPO)} (all 854, {TAG})")
            np.savez_compressed(out, emb=ne.astype(np.float32), traces=np.array(json.dumps(nt)),
                                meta=np.array(json.dumps(meta)))
            print(f"wrote {out}: {len(nt)} requests, emb {ne.shape}")
        return
    for suffix, new in (("", new_p), ("_mask", new_m)):
        old_path = os.path.join(PROFILES, f"profile_{NAME}{suffix}.npz")
        old, cur = load(old_path), load(new)
        compare("prompt" if not suffix else "mask", old, cur)
        oe, ot, om = old
        ne, nt, nm = cur
        have = {t["rid"] for t in ot}
        add = [i for i, t in enumerate(nt) if t["rid"] not in have]
        calib = {json.loads(line)["metadata"]["task_id"] for line in open(os.path.join(r, "calib854.jsonl"))}
        missing = calib - have - {nt[i]["rid"] for i in add}
        if missing:
            sys.exit(f"{len(missing)} of the 854 have no trace, e.g. {sorted(missing)[:5]}: not joined")
        emb = np.concatenate([oe, ne[add]]).astype(np.float32)
        traces = ot + [nt[i] for i in add]
        meta = {"emb": om["emb"], "emb_layer": om["emb_layer"], "requests": len(traces),
                "merged": [dict(om, file=os.path.relpath(old_path, REPO)),
                           dict(nm, requests=len(add), file=f"{TAG} run's {len(add)} not among the 614")]}
        out = os.path.join(args.out, f"profile_{NAME}_c854{suffix}.npz")
        np.savez_compressed(out, emb=emb, traces=np.array(json.dumps(traces)), meta=np.array(json.dumps(meta)))
        print(f"wrote {out}: {len(traces)} requests ({len(ot)} + {len(add)}), emb {emb.shape}")


if __name__ == "__main__":
    main()
