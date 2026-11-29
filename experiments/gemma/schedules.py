"""A Diffusion-Gemma cell's schedules from its capacity C, as the main experiments' (experiments/m8/main/sweep_arrivals.py
and w1_arrivals.py):

    python experiments/gemma/schedules.py --capacity <C> --out <dir> [--check experiments/m8/w4/in/chat_gemma_w3]

writes <dir>/pois_L<load>cW.npy for the loads 0.9, 1.0, 1.1, 1.25, 1.5, 1.75 and 2.0 x C (1,200 requests: one draw of
unit-mean gaps, seed 302, divided by load x C, so every load serves the same requests in the same order) and the two
BurstGPT traces, bgpt_w2_L0.5cW.npy (a mean of 0.5 C, 3,874 arrivals) and bgpt_w1_L1.5cW.npy (1.5 C, 3,875).

The traces: BurstGPT itself is not in this repository, but on Diffusion-Gemma a cell's trace is the chat cell's scaled
by C_chat / C (both cells' C are above BurstGPT's 2.87 req/s, so the windows are thinned the same and only compressed
to C: the reasoning cell's files equal the chat cell's times 4.747 / 8.804 to 1e-13). So the chat cell's files of the
main experiments (C 4.747) are rescaled to C. With C = 4.747 every file equals the main experiments' chat files, and
with 8.804 their reasoning files (--check compares)."""
import argparse
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "m8", "w4", "in", "chat_gemma_w3", "arr_sweep")
BASE_C = 4.747
LOADS = ("0.9", "1.0", "1.1", "1.25", "1.5", "1.75", "2.0")
N = 1200


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capacity", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--light", action="store_true", help="also pois_L0.2cW.npy, 300 requests at 0.2 C (the SLO's light run, on the mixed pool)")
    ap.add_argument("--check", help="a main-experiment cell directory whose arr_sweep files these must equal")
    ap.add_argument("--requests", type=int, default=N,
                    help="the Poisson schedules' requests (default 1,200; a data-parallel deployment of g servers takes "
                    "1,200 g, at most the pool's 4,000, so that each server sees about as many as one GPU does)")
    args = ap.parse_args()
    c = args.capacity
    os.makedirs(args.out, exist_ok=True)
    gaps = np.cumsum(np.random.default_rng(302).exponential(1.0, args.requests))
    files = {f"pois_L{load}cW": gaps / (float(load) * c) for load in LOADS}
    for name in ("bgpt_w2_L0.5cW", "bgpt_w1_L1.5cW"):
        files[name] = np.load(os.path.join(BASE, name + ".npy")) * (BASE_C / c)
    if args.light:
        # the light run's own draw, seed 300 (the main experiments' mixed_gemma_w3/arr_light at C 5.79)
        files["pois_L0.2cW"] = np.cumsum(np.random.default_rng(300).exponential(1.0, 300)) / (0.2 * c)
    for name, arr in files.items():
        np.save(os.path.join(args.out, name + ".npy"), arr)
        print(f"{name:16s} {len(arr):5d} arrivals over {arr[-1] / 60:6.1f} min")
    with open(os.path.join(args.out, "capacity.txt"), "w", encoding="utf-8") as f:
        f.write(f"{c}\n")
    if args.check:
        for name, arr in files.items():
            ref = os.path.join(args.check, "arr_light" if name == "pois_L0.2cW" else "arr_sweep", name + ".npy")
            if os.path.exists(ref):
                same = np.allclose(np.load(ref), arr, rtol=1e-9, atol=1e-6)
                print(f"check {name}: {'equal' if same else 'DIFFERENT'}")


if __name__ == "__main__":
    main()
