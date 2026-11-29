"""FS's estimates against the truth, offline on the CPU: FS's three stages replayed out of fold on its own profiles.

    python experiments/gemma/fs_estimate_check.py --profile flux-scheduler/profiles/profile_nemotron14_b200_c854.npz \
        --mask-profile flux-scheduler/profiles/profile_nemotron14_b200_c854_mask.npz --block-tokens 32 \
        --context-cost 0.03114 --step-ms 0.766 [--folds 10] [--out <json>]

Each calibration request is estimated by neighbour models fitted on the other folds, exactly as the server builds them
(flux_policy.policy.load_profile: k 20, the entropy features and the prompt prior, two principal directions removed;
the mask model's blend weights calibrated by NeighborModel.calibrate_blend on its own training folds):
  admission   the prompt vector's neighbours' mean total forwards (before the request's first forward);
  mask        the mask vector's neighbours' mean total forwards (after its first forward, in place of the first);
  block b     at each block boundary b >= 1, (1 - w_b) max(mask estimate - forwards spent, 1) + w_b x the mean remaining
              forwards of the 20 calibration states nearest at boundary b (RequestPolicy._remaining, srpt, mean).
The priority multiplies the remaining forwards by the context price 1 + B (prompt + 32 b) / (1000 delta) (the
server's --policy-context-cost B, --policy-boost-step-ms delta); at full rows the row contention w is 1 and a started
request has no prefill term, so this is the order FS runs requests in.
Prints, per range of true output blocks: each stage's estimate over the truth; the estimate over the true remaining
forwards at 25, 50 and 75% of the request; how often the prior is used up (spent > mask estimate); and the order
errors against fresh requests: a started request ranked before a fresh one (mask estimate) that has less work left
than it, which SRPT on the true remaining work would not do."""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "flux-scheduler", "python"))
from flux_policy.neighbors import ENTROPY_FEATURES, PROMPT_FEATURE, NeighborModel, gittins_of_samples  # noqa: E402
from flux_policy.survival import RequestState  # noqa: E402

RANGES = ((1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 64), (65, 10 ** 9))


def load(path):
    z = np.load(path)
    recs, emb = json.loads(str(z["traces"])), z["emb"]        # one read: each z["emb"] decompresses the whole array
    return [{"rid": r["rid"], "s": r["s"], "f": r["f"], "prompt": r["prompt"], "emb": emb[i]}
            for i, r in enumerate(recs)]


def fit(traces):
    return NeighborModel.fit(traces, k=20, features=ENTROPY_FEATURES + (PROMPT_FEATURE,), prompt_k=20, prompt_pcs=2)


def rng_name(n):
    for a, b in RANGES:
        if a <= n <= b:
            return f"{a}-{b}" if b < 10 ** 9 else f"{a}+"
    return "?"


def kendall(x, y, pairs=400_000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = np.random.default_rng(seed)
    i, j = r.integers(0, len(x), pairs), r.integers(0, len(x), pairs)
    keep = (x[i] != x[j]) & (y[i] != y[j])
    s = np.sign(x[i] - x[j])[keep] * np.sign(y[i] - y[j])[keep]
    return float(s.mean()) if len(s) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--mask-profile", required=True)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--block-tokens", type=int, default=32)
    ap.add_argument("--context-cost", type=float, default=0.0, help="--policy-context-cost B (0: no context price)")
    ap.add_argument("--step-ms", type=float, default=1.0, help="--policy-boost-step-ms delta")
    ap.add_argument("--out", help="write every state (request, b, estimate, truth, ...) here (json)")
    args = ap.parse_args()
    P, M = load(args.profile), load(args.mask_profile)
    if [t["rid"] for t in P] != [t["rid"] for t in M]:
        sys.exit("the two profiles do not list the same requests in the same order")
    n = len(P)
    price = lambda prompt, b: 1.0 + args.context_cost * (prompt + args.block_tokens * b) / (1000.0 * args.step_ms)
    full_m = fit(M)
    full_m.blend_weights, table = full_m.calibrate_blend()
    print(f"{n} requests. The mask model's blend weights w_1..w_6 (all requests, as the server fits them): "
          f"{full_m.blend_weights}")
    for row in table:
        print(f"  boundaries {row['blocks']}: {row['states']} states, tau of the prior less spent {row['tau_prior']:.3f}, "
              f"of the retrieval {row['tau_retrieved']:.3f}, of the blend {row['tau_blend']:.3f} (w {row['w']})")
    reqs, states = [], []
    for fold, test in enumerate(np.array_split(np.random.default_rng(0).permutation(n), args.folds)):
        held = {int(i) for i in test}
        mp = fit([t for i, t in enumerate(P) if i not in held])
        mm = fit([t for i, t in enumerate(M) if i not in held])
        mm.blend_weights, _ = mm.calibrate_blend()
        for i in map(int, test):
            s, f, prompt = M[i]["s"], M[i]["f"], int(M[i]["prompt"] or 1)
            total, nb = float(sum(s)), len(s)
            adm = float(mp.prompts.predict_total(P[i]["emb"]))
            msk = float(mm.prompts.predict_total(M[i]["emb"]))
            # --policy-estimate gittins: the Gittins index of the same neighbours' distribution at each stage
            adm_g = gittins_of_samples(mp.prompts.totals[mp.prompts.neighbors(P[i]["emb"])])
            mask_g = gittins_of_samples(mm.prompts.totals[mm.prompts.neighbors(M[i]["emb"])])
            reqs.append({"rid": M[i]["rid"], "blocks": nb, "total": total, "prompt": prompt, "adm": adm, "mask": msk,
                         "adm_g": adm_g, "mask_g": mask_g})
            for b in range(1, nb):
                st = RequestState(steps=list(s[:b]), feats=list(f[:b]), prompt_tokens=prompt, emb=M[i]["emb"])
                est = float(mm.expected_remaining_steps(st))
                tab, idx = mm._neighbors(st)                   # the blend's retrieved part
                ret = float(tab["rem_steps"][idx].mean()) if tab is not None else est
                est_g = gittins_of_samples(*mm.remaining_samples(st))
                spent = float(sum(s[:b]))
                states.append({"i": len(reqs) - 1, "b": b, "est": est, "ret": ret, "est_g": est_g, "rem": float(sum(s[b:])), "spent": spent,
                               "used_up": spent >= msk, "w": float(mm._blend_weight(b)), "price": price(prompt, b)})
        print(f"fold {fold + 1}/{args.folds} done", flush=True)
    R = {k: np.array([r[k] for r in reqs]) for k in ("blocks", "total", "prompt", "adm", "mask")}
    print(f"\nKendall tau with the true total forwards over all {n} requests: admission {kendall(R['adm'], R['total']):.3f}, "
          f"mask {kendall(R['mask'], R['total']):.3f}")
    print("\nPer range of true output blocks: share | mean true forwards | median estimate / truth (admission, mask) | "
          "median estimate / true remaining at 25, 50, 75% of the request | share of those states with the prior used up")
    cls = np.array([rng_name(b) for b in R["blocks"]])
    S = {k: np.array([s[k] for s in states]) for k in ("i", "b", "est", "rem", "spent", "used_up", "price")}
    sb = R["blocks"][S["i"]]
    frac = S["b"] / sb
    for a, b in RANGES:
        name = rng_name(a)
        sel = cls == name
        if not sel.any():
            continue
        line = (f"  {name:6s} {sel.mean():5.3f} | {R['total'][sel].mean():6.0f} | "
                f"{np.median(R['adm'][sel] / R['total'][sel]):5.2f} {np.median(R['mask'][sel] / R['total'][sel]):5.2f} |")
        ss = np.array([cls[i] == name for i in S["i"]])
        for p in (0.25, 0.5, 0.75):
            near = ss & (np.abs(frac - p) <= 0.125)
            line += (f" {np.median(S['est'][near] / S['rem'][near]):5.2f}" if near.any() else "     -")
        line += f" | {S['used_up'][ss].mean():5.2f}" if ss.any() else " |     -"
        print(line)
    # Order errors against fresh requests: a started request (state) against a fresh request j (its mask estimate,
    # before any block): FS runs the state first when est x price < mask_j x price_j; SRPT on the truth runs it first
    # when rem x price < total_j x price_j.
    fresh_p = R["mask"] * np.array([price(p, 0) for p in R["prompt"]])
    fresh_t = R["total"] * np.array([price(p, 0) for p in R["prompt"]])
    rng = np.random.default_rng(1)
    print("\nStarted requests against fresh ones (random pairs; a started request at a block boundary, a fresh one after "
          "its first forward): of the pairs where the fresh one has less work left, the share FS runs the started one "
          "first, by the started request's range of true blocks and the fresh one's")
    fresh_cls = cls
    header = "".join(f"{rng_name(a):>9s}" for a, b in RANGES[:6])
    print(f"  started \\ fresh {header}")
    for a, b in RANGES[:6]:
        name = rng_name(a)
        st_idx = np.where(np.array([cls[i] == name for i in S["i"]]))[0]
        if len(st_idx) == 0:
            continue
        line = f"  {name:15s} "
        for a2, b2 in RANGES[:6]:
            fr_idx = np.where(fresh_cls == rng_name(a2))[0]
            if len(fr_idx) == 0:
                line += f"{'-':>9s}"
                continue
            si, fj = rng.choice(st_idx, 40_000), rng.choice(fr_idx, 40_000)
            fs_first = S["est"][si] * S["price"][si] < fresh_p[fj]
            truth_fresh_first = S["rem"][si] * S["price"][si] > fresh_t[fj]
            line += f"{fs_first[truth_fresh_first].mean():9.2f}" if truth_fresh_first.any() else f"{'-':>9s}"
        print(line)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"requests": reqs, "states": states, "blend_weights": full_m.blend_weights, "table": table}, fh)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
