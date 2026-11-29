"""The capacity C of a frozen engine from its FCFS run at t = 0 without an output cap (dev_guide 10.137): the completion
rate of the first 90% of the requests, 0.9 n / t_90. Without the cap a few requests run to the window (PI1: 10 of
LLaDA2.0-mini's 1000 to 32,704 tokens, one of Diffusion-Gemma's to 32,512); they start at t = 0 and their serial decode
(182-233 s, 478 s) sets the makespan, so n / makespan (4.295, 2.093 req/s) measured one request's latency, not the
server's rate. Under the old cap of 1,024 the two definitions differ by 6% (LLaDA2.0-mini 11.43 against 10.74).

    python capacity90.py <run>_cap.jsonl [--share 0.9]       prints C; --verbose adds the completion times
(written 2026-10-25 20:45)
--skip-window-refusals (2026-11-03; user, on Diffusion-Gemma's mix: the prompts longer than the window after the model's own
tokenizer are refused under every policy and left out): requests the server refused as longer than its window (error
"request input length ... max_model_len") leave the count; any other failure still stops."""
import argparse
import json


def window_refusal(r):
    return not r.get("ok") and str(r.get("error", "")).startswith("request input length") and "max_model_len" in str(r.get("error", ""))


def capacity(path, share=0.9, skip_window_refusals=False):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if skip_window_refusals:
        rows = [r for r in rows if not window_refusal(r)]
    ends = sorted(r["send_s"] + r["latency_s"] for r in rows if r.get("ok"))
    if len(ends) < len(rows):
        raise SystemExit(f"{path}: {len(rows) - len(ends)} request(s) failed")
    k = int(round(share * len(ends)))
    return k / ends[k - 1], ends, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cap_jsonl")
    ap.add_argument("--share", type=float, default=0.9)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--skip-window-refusals", action="store_true")
    a = ap.parse_args()
    c, ends, k = capacity(a.cap_jsonl, a.share, a.skip_window_refusals)
    if a.verbose:
        n = len(ends)
        print(f"n {n}; t50 {ends[n // 2 - 1]:.1f} s, t90 {ends[k - 1]:.1f} s, t99 {ends[int(0.99 * n) - 1]:.1f} s, "
              f"makespan {ends[-1]:.1f} s; n / makespan {n / ends[-1]:.3f}; {k} / t90 = {c:.3f} req/s")
    print(f"{c:.3f}")


if __name__ == "__main__":
    main()
