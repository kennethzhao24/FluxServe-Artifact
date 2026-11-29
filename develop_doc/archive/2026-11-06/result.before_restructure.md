# Results on the current engines

Rewritten 2026-11-01 (user: "result.md归档所有旧树实验，保留新的可用的"). This file keeps only results that the paper can use:
- runs on each model's current engine and tree (`CONFIG.md` §0);
- scheduling runs with the complete formula (FS without the guard);
- engine comparisons whose engine has not changed since.

Everything older (earlier trees and engines, the decode term alone, the guard runs, the simulator) is archived:
- `archive/2026-11-01/final/result.md`: the full file as of 11-01, with its "Legacy" parts;
- `archive/result_historical.md`: earlier parts.

**Conventions.**
- Ratios are FCFS / policy; above 1 is better than FCFS on the same engine.
- The first 10% of each schedule's arrivals are excluded.
- Intervals are paired bootstrap 95%.
- Schedules: W2 = BurstGPT window 2 at 0.5 C; Poisson k C = seed 302 at k C.
- Every block names its job and reader. The protocol is `experiment.md` §6.

## Summary

**The policy log (DG1, 2026-11-01).** Before 11-01, FS, the Oracle and the baselines wrote the policy log (`FLUX_POLICY_LOG`); FCFS writes none. DG1 found that the log slows FS 3–14% near saturation. JH2, J3b and J4b (Nemotron) ran settings 1–2 again without it and replace those runs. The light-load numbers (J2) still carry the log.

**The paper's mixed numbers on the LLaDA models are J5's** (user, 2026-11-03: "llada论文里用j5的数值，因为那样才是标准的0.5c、1.5c和2.0c"): J5 ran each model within 3% of its C; J5b, the rerun on `9b5b5eb`, is recorded below each J5 and not used.

FCFS / FS of the mean over orders 0–2 (P90 of FS; FS's share of the Oracle's gain in order 0); DWS / FS over both settings and all three orders:

| model | engine (tree), C | setting 1: short W2 | setting 2: short Poisson 1.5 C | DWS / FS | mixed | light load |
|---|---|---|---|---|---|---|
| LLaDA2.0-mini | `f502990` (settings 1–2), `src_q73` (mixed), C 10.630 | RS1: **2.33–2.39**, P90 1.21–1.23 (77%); JH2 (earlier baselines): 1.87–1.95 | RS1: **2.24–2.53**, P90 1.07–1.16 (85%); JH2: 1.91–2.00 | RS1: 1.48–1.68 (JH2: 1.13–1.27) | J5 (the paper's): **1.85–2.09**, P90 0.90–1.07; J5b (`9b5b5eb`): 1.74–2.05 | JL1: equal within run-to-run variation up to 1 C; FCFS / FS 1.26–1.95 at 1.1–1.5 C; goodput (s = 5) 0.97x |
| LLaDA2.1-mini | `f502990` (settings 1–2), `src_q73` (mixed), C 14.568 | RS1: **3.40–3.65**, P90 1.59–1.75 (81%); JH2: 2.07–2.09 | RS1: **3.18–3.35**, P90 1.49–1.57 (79%); JH2: 1.85–1.90 | RS1: 1.90–2.15 (JH2: 1.10–1.17) | J5 (the paper's): **1.69–2.21**, P90 0.87–0.98; J5b: 1.64–2.04 | DG1 (LLaDA2.1 section) |
| LLaDA2.2-mini | `f502990` (settings 1–2), `src_q73` (mixed), C 22.160 | RS1: **2.90–3.05**, P90 1.43–1.55 (77%); JH2: 1.97–2.02 | RS1: **2.95–3.09**, P90 1.40–1.45 (87%); JH2: 1.95–2.03 | RS1: 1.79–1.95 (JH2: 1.13–1.24) | J5 (the paper's): **2.37–2.85**, P90 1.07–1.26; J5b: 1.95–2.49 (loads moved, 1.033 C) | — |
| Diffusion-Gemma | `f502990` (settings 1–2), `9b5b5eb` (mixed), C 6.059 | RS2: **3.72–4.10**, P90 1.70–1.85 (75%); J3c (earlier baselines): 1.69–1.77 | RS2: **3.64–3.94**, P90 1.67–1.76 (78%); J3c: 1.80–2.04 | RS2: 2.07–2.30 (J3c: 1.01–1.05) | J6gb (`9b5b5eb`, MG1b's C 2.451, one order): **1.72–2.18**, P90 0.77–0.96 | — |
| Nemotron-14B | `src_q88`, C 1.056; mix `f502990`, C 0.484 | J4b: **1.68–1.73**, P90 0.91–0.92 (75%) | J4b: **1.44–1.55**, P90 0.83–0.85 (75%) | 1.08–1.23 | J6c (`f502990`, MN1d's C 0.484, one order): **1.18–1.33**, P90 0.88–0.95; J6nb / J6nd (`9b5b5eb`): not valid (ND1) | — |

**Status, 2026-11-06 01:47.** The reruns with baselines without the two main ideas (`CONFIG.md` 2.1, `experiment.md` §7; user, 2026-11-05: "五个模型全部重跑") are under way: RS1 (the LLaDA models' settings 1–2) and RS2 (Diffusion-Gemma's) are done and read (below); RS3 (Nemotron, settings 1–2) = 3686861 runs since 2026-11-06 01:38; RM1 = 3687265 is queued, and RM2, RM3, RL1 and RL2 follow through `m8/rerun/chain_rr.sh`. BigCodeBench: RS1 graded (3687092), RS2 graded (3687264). Until a model's rerun is read, its rows hold the earlier runs, whose baselines had plans of two forwards (FCFS, SPF and MLFQ also at FS's R). The Results table below has RS1's and RS2's short columns (`m8/judge/result_table.py --rerun`, 2026-11-06 02:14); Nemotron's short columns and the mixed table are the earlier runs. The shareable summary is the FlowServe Results doc (tabs Results and Table 2), with ratios rounded from full precision (J6c's Poisson 2.0 C P90 0.88486, NB32's 1.5 C mean 1.50467).

**RS1, the LLaDA models' settings 1–2 against baselines without the two main ideas** (job 3686034, `f502990` with `FI8=auto`, 2026-11-05 17:14–22:05; the three LLaDA sections): FCFS and DWS block-synchronous at R = B_f = 128, SPF and MLFQ block-synchronous at R = 1,024, FS and the Oracle as before. Every request completed; the capacity references are 0.993–1.026 × C. FCFS / FS 2.24–3.65 over the three models, schedules and orders (JH2: 1.85–2.09), FS's P90 1.07–1.75× better than FCFS's, DWS / FS 1.48–2.15. FS's own means are 0.955–1.029× JH2's; the baselines' are 1.08–1.85× slower, most on LLaDA2.1. Accuracy (BigCodeBench graded by job 3687092): FS's pooled GSM8K is 0.001–0.007 below FCFS's and its BigCodeBench 0.011 below to 0.007 above; 5 of the 60 McNemar tests against FCFS are below p = 0.05, none below 0.05 / 60.

**RS2, Diffusion-Gemma's settings 1–2 against baselines without the two main ideas** (job 3686037, `f502990` with `FI8=auto GFULL8=1`, 2026-11-05 22:06 to 11-06 01:38; Gemma section): FCFS and DWS block-synchronous at R = B_f = 32, SPF and MLFQ block-synchronous at R = 128, FS and the Oracle as before. Every request completed; the capacity references are 0.983 and 1.009 × C. FCFS / FS 3.64–4.10 over both schedules and three orders (J3c: 1.69–2.04), FS's P90 1.67–1.85× better than FCFS's, DWS / FS 2.07–2.30 (J3c: 1.01–1.05). FS's own means are 0.982–1.018× J3c's; FCFS's are 1.93–2.36× and DWS's 2.03–2.24× slower. The longest output quintile's mean under FS is 0.67–0.79× FCFS's over the orders (J3c, order 0: 1.31–1.49×). Accuracy: FS's pooled GSM8K / BigCodeBench 0.958 / 0.431 against FCFS's 0.953 / 0.427; 1 of 20 McNemar tests below p = 0.05 (DWS's BigCodeBench at Poisson 1.5 C), none below 0.05 / 20.

**RS3, Nemotron's settings 1–2 against baselines without the two main ideas, at moved loads** (job 3686861, `f502990`, 2026-11-06 01:38–09:37; Nemotron section): FCFS and DWS block-synchronous at R = B_f = 64 without the masked head, SPF and MLFQ block-synchronous at R = 1,024, FS and the Oracle as before. Every request completed. **The loads moved:** the capacity references are 1.120 and 1.084 × the schedules' C 1.056 (measured on `src_q86`), so W2 ran at about 0.45 C and Poisson "1.5 C" at 1.38 C. At these loads FCFS / FS is 3.20–3.27 on W2 and 2.37–2.80 at Poisson (J4b: 1.68–1.73, 1.44–1.55), DWS / FS 1.81–2.27, FS's means 0.75–0.83× J4b's and FCFS's 1.31–1.50× slower. RS3b reruns it at f502990's C 1.163 (user, 2026-11-06: "现在就重标定并重跑", then "直接用这个重新跑": C from these two references, no calibration job); RS3 stays as the lower-load run.

**J6c, Nemotron's mix** (job 3683241, `f502990`, 2026-11-05; Nemotron section): FCFS / FS 1.29 / 1.18 / 1.33 on W2 / Poisson 1.5 / 2.0 C, SLO attainment 28.8 → 36.3%, 11.0 → 17.8% and 5.9 → 13.7%; SPF ties FS on the two Poisson schedules. FS gains less than on the other models: Nemotron is dense and B_f = 64 exceeds the residents, so every resident runs in every plan. NB32 (3684693, B_f = 32): 1.50 / 1.68 on the Poisson schedules; the paper keeps 64 (user, 2026-11-05: "算了就64吧").

**MP1, memory pressure** (job 3683375, `f502990`, 2026-11-05; LLaDA2.0-mini section): the mix's W2 on 7,000 of 28,653 KV pages. Every arm completes all 3,874 requests; memory admission holds arrivals instead of retracting, so the host tier stays unused. FCFS / FS 1.72 (default pool, J5b: 1.74); the quarter pool costs FS 1.11x its mean.

**JX1** (job 3679727, `9b5b5eb`, 2026-11-04; the paper's co-design ablations, guard frontier and LLaDA2.0-mini ladder): plans of two forwards raise A's gain over FCFS from 1.48 / 1.61 (block-synchronous) to 1.67 / 1.81; FS at R = 1,024 is 1.30–1.37× faster than at R = B_f = 128 on LLaDA2.0-mini and LLaDA2.2-mini; γ-Boost with C = 0.5–2 lowers FS's P99 1.08–1.38× at a mean 4–28% slower, DWS's aging 1.04–1.08× at most 4% slower; Diffusion-Gemma at 1.1–1.3 C: FCFS / FS 1.75–1.91. Details in the three model sections.

**JA1** (job 3679952, `9b5b5eb`, 2026-11-04; agents on LLaDA2.2-mini, LLaDA2.2 section): Continuum's program order cuts call-FCFS's mean session time 4.62 / 6.19× in bursts of 64 / 128 sessions; FS without a session rule cuts it 2.98 / 1.53× and is 1.55 / 4.05× slower than Continuum (1.20× at Poisson 1.5 C_A), so (b3) fails. FS without the host tier is 1.22 / 1.12× faster than Continuum: with the host tier, FS's prefix-cache share falls to 0.870 / 0.551 (Continuum 0.95).

**Reading settings 1–2** (JH2, J3b; `m8/sched/explain_jh2_j3b.txt`, from `m8/sched/explain_jh2_j3b_a.py` and `_b.py`):
- Every policy finishes each schedule in the same makespan (within 5%), so the differences come from the order alone.
- FS moves the waiting from short requests onto the longest ones. LLaDA2.0, W2, order 0, mean latency by output-length quintile: FCFS 49 / 54 / 58 / 59 / 81 s, FS 6 / 12 / 20 / 32 / 92 s. Of FS's slowest 10%, 84–94% come from the two longest quintiles. The longest quintile waits −4% to +14% longer on the LLaDA models and 34–45% longer on Diffusion-Gemma, hence Gemma's worse P90 at Poisson 1.5 C. The P99 of every size-based policy, the Oracle's included, is 0.46–0.74 of FCFS's.
- DWS is non-preemptive with R = B_f, so a new short request waits for a free slot. LLaDA requests average 5.3–6.2 output blocks (45–50% have five or more, up to 32), and DWS's shortest quintile waits 1.5–3.5x as long as FS's (LLaDA2.0, W2: 16 against 6 s). Diffusion-Gemma's requests average 2.0 blocks of 256 tokens (75% at most two), so slots free quickly: DWS's shortest quintile waits no longer than FS's, and the two tie.
- SPF's mean is 1.09–1.30x FCFS's at the same makespan. Output length barely depends on prompt length (Kendall tau +0.20 to +0.24 on LLaDA, +0.05 on Gemma; the mean output is 250–440 tokens in every prompt quintile), and SPF preempts regardless of progress. LLaDA2.0, Poisson 1.5 C: the 60% with the shortest prompts wait 12–17 s (FCFS 42–46 s), the rest 82–108 s (FCFS 39–44 s).
- MLFQ's TTFB P90 is 6.5–46x better than FCFS's on LLaDA and 1.05–1.27x on Gemma, whose first block of 256 tokens is most of a request. Its mean gains 1.18–1.60x on LLaDA and nothing on Gemma.
- The policy log did not bias W2: FS's absolute means are within 4% of J1's and J2's (LLaDA2.1, order 0: 19.1 s with the log, 19.5 s without). LLaDA2.0's ratio fell from 1.99 to 1.87 because its FCFS ran 6% faster (63.9 against 60.3 s).
- GSM8K under the fast numerics: between any two runs almost every text differs (0–5 of about 415 identical). LLaDA2.2 at Poisson 1.5 C: over the three orders, FS turned 62 right answers wrong and 27 wrong answers right. The flipped answers all end with stop at about FCFS's length, and their requests did not wait unusually long under FS. On W2 the same model gains (20 right to wrong, 27 wrong to right). Cause unknown.

<!-- acc_table begin -->
## Latency and accuracy per policy (settings 1–2, order 0)

Reader `m8/sched/acc_table.py`, written into this section by `m8/sched/acc_section.py`.
- Latency: mean and P90 in seconds over the measured requests (the first 10% of arrivals dropped).
- Accuracy: over every completed request of the run, by task type. The short benchmark mixes four types (`data/eval_all.jsonl`: Alpaca 1,800, LMSYS-Chat 1,800, GSM8K 1,219, BigCodeBench 1,026; LLaDA2.2's Poisson run of 2,000 requests in order 0 holds 610 / 607 / 415 / 368):
  - GSM8K: the exact final answer;
  - BigCodeBench: pass@1 of the dataset's hidden unit tests (v0.1.4, whose instruct prompts are ours) with the official harness's checks and limits (`m8/acc/bcb_grade.py`, job 3668914; — until graded). Five tasks whose reference solutions fail in this environment (BigCodeBench/205, 227, 363, 590, 1005) are left out of every score;
  - Alpaca and LMSYS-Chat, about 61% of the requests, are open-ended and have no reference answer, so they are not scored.
- Every policy ran order 0. FCFS, FS, the Oracle and DWS also ran orders 1–2; their ratios are in the model sections.
- Reading (2026-11-01; four models graded for BigCodeBench, Nemotron's follows its grading job): the policies change latency, not accuracy, with one open exception. Paired request by request against FCFS (every order both ran), 96 tests give 4 at p < 0.05, about what chance gives (4.8). One survives the Bonferroni bound: on LLaDA2.2 under Poisson 1.5 C, FS answers fewer GSM8K questions than FCFS (FCFS only 62, FS only 27 of 1,245; lower in each order), and SPF and A also lose in order 0 (15 : 3 and 19 : 4). The same model under W2 leans the other way (63 : 86, p 0.07). FS's wrong answers there are fluent and complete (each ends at a stop token): different reasoning, not corrupt text. The cause is open.
- Reading (2026-11-04, the paper's runs JH2, J3c, J4b): 116 tests (20 + 20 + 28 + 28 + 20) give 4 at p < 0.05 (LLaDA2.2's FS, SPF and A on GSM8K at Poisson 1.5 C; Diffusion-Gemma's DWS on BigCodeBench at Poisson 1.5 C, FCFS only 17, DWS only 38, p 0.0065); only LLaDA2.2's FS survives 0.05 / 116. FS's pooled pass@1 is within 0.006 of FCFS's on every model (LLaDA2.0 -0.006, LLaDA2.1 +0.001, LLaDA2.2 +0.003, Nemotron +0.002, Gemma +0.004) and its GSM8K within 0.003.
- The client decodes greedily (temperature 0), yet only 5–11% of the texts equal FCFS's for the same request. Run-to-run variation under one policy was not measured.

**LLaDA2.0-mini** (JH2).

| policy | W2: mean (s) | P90 (s) | GSM8K | BigCodeBench | Poisson 1.5 C: mean (s) | P90 (s) | GSM8K | BigCodeBench |
|---|---|---|---|---|---|---|---|---|
| FCFS | 60.3 | 124.6 | 0.911 | 0.370 | 43.2 | 68.4 | 0.923 | 0.376 |
| FS | 32.3 | 120.9 | 0.909 | 0.371 | 21.7 | 72.7 | 0.935 | 0.354 |
| Oracle | 27.7 | 101.4 | 0.918 | 0.366 | 19.4 | 59.2 | 0.923 | 0.381 |
| DWS | 40.6 | 128.5 | 0.917 | 0.351 | 26.9 | 90.4 | 0.930 | 0.351 |
| SPF | 68.8 | 189.0 | 0.909 | 0.359 | 47.3 | 125.2 | 0.928 | 0.390 |
| MLFQ | 51.3 | 162.5 | 0.914 | 0.369 | 28.6 | 91.1 | 0.930 | 0.392 |

- Questions per run (order 0): W2: GSM8K 822, BigCodeBench 700; Poisson 1.5 C: GSM8K 415, BigCodeBench 367
- GSM8K / BigCodeBench over all runs of each policy (both schedules, every order run; questions): FCFS 0.914 (3667) / 0.350 (3174); FS 0.917 (3667) / 0.344 (3174); Oracle 0.917 (3667) / 0.347 (3174); DWS 0.917 (3667) / 0.344 (3174); SPF 0.915 (1237) / 0.369 (1067); MLFQ 0.919 (1237) / 0.377 (1067)
- Each policy against FCFS on the same requests (every order both ran, exact McNemar): 20 tests, 0 at p < 0.05, 0 below 0.05 / 20 (Bonferroni); texts equal to FCFS's: 9–11% of the requests

**LLaDA2.1-mini** (JH2).

| policy | W2: mean (s) | P90 (s) | GSM8K | BigCodeBench | Poisson 1.5 C: mean (s) | P90 (s) | GSM8K | BigCodeBench |
|---|---|---|---|---|---|---|---|---|
| FCFS | 40.5 | 85.6 | 0.918 | 0.333 | 26.7 | 45.9 | 0.928 | 0.327 |
| FS | 19.5 | 76.5 | 0.921 | 0.340 | 14.4 | 49.0 | 0.942 | 0.338 |
| Oracle | 16.0 | 50.9 | 0.927 | 0.337 | 11.8 | 30.0 | 0.925 | 0.330 |
| DWS | 22.2 | 76.8 | 0.921 | 0.336 | 16.5 | 56.9 | 0.916 | 0.360 |
| SPF | 47.9 | 128.1 | 0.936 | 0.339 | 34.7 | 89.5 | 0.920 | 0.332 |
| MLFQ | 28.4 | 94.7 | 0.920 | 0.349 | 16.7 | 61.6 | 0.935 | 0.354 |

- Questions per run (order 0): W2: GSM8K 822, BigCodeBench 700; Poisson 1.5 C: GSM8K 415, BigCodeBench 367
- GSM8K / BigCodeBench over all runs of each policy (both schedules, every order run; questions): FCFS 0.919 (3667) / 0.319 (3174); FS 0.918 (3667) / 0.320 (3174); Oracle 0.913 (3667) / 0.324 (3174); DWS 0.917 (3667) / 0.313 (3174); SPF 0.930 (1237) / 0.336 (1067); MLFQ 0.925 (1237) / 0.351 (1067)
- Each policy against FCFS on the same requests (every order both ran, exact McNemar): 20 tests, 0 at p < 0.05, 0 below 0.05 / 20 (Bonferroni); texts equal to FCFS's: 6–7% of the requests

**LLaDA2.2-mini** (JH2).

| policy | W2: mean (s) | P90 (s) | GSM8K | BigCodeBench | Poisson 1.5 C: mean (s) | P90 (s) | GSM8K | BigCodeBench |
|---|---|---|---|---|---|---|---|---|
| FCFS | 28.9 | 59.7 | 0.912 | 0.323 | 18.9 | 29.3 | 0.949 | 0.351 |
| FS | 14.3 | 52.3 | 0.921 | 0.336 | 9.7 | 30.4 | 0.911 | 0.373 |
| Oracle | 12.2 | 45.1 | 0.917 | 0.340 | 8.6 | 21.8 | 0.947 | 0.362 |
| DWS | 17.3 | 57.1 | 0.918 | 0.337 | 11.1 | 38.1 | 0.945 | 0.376 |
| SPF | 33.9 | 91.7 | 0.920 | 0.329 | 23.4 | 60.6 | 0.920 | 0.346 |
| MLFQ | 21.8 | 70.6 | 0.918 | 0.337 | 13.0 | 35.0 | 0.940 | 0.335 |
| A (prompt estimate) | 15.3 | 57.9 | 0.912 | 0.340 | 10.0 | 30.9 | 0.913 | 0.387 |
| M (+ mask vector) | 14.8 | 56.6 | 0.923 | 0.337 | 10.2 | 35.9 | 0.940 | 0.365 |

- Questions per run (order 0): W2: GSM8K 822, BigCodeBench 700; Poisson 1.5 C: GSM8K 415, BigCodeBench 367
- GSM8K / BigCodeBench over all runs of each policy (both schedules, every order run; questions): FCFS 0.917 (3667) / 0.319 (3174); FS 0.914 (3667) / 0.322 (3174); Oracle 0.918 (3667) / 0.321 (3174); DWS 0.916 (3667) / 0.321 (3174); SPF 0.920 (1237) / 0.335 (1067); MLFQ 0.926 (1237) / 0.336 (1067); A (prompt estimate) 0.913 (1237) / 0.356 (1067); M (+ mask vector) 0.929 (1237) / 0.347 (1067)
- Each policy against FCFS on the same requests (every order both ran, exact McNemar): 28 tests, 3 at p < 0.05 (FS GSM8K Poisson 1.5 C: FCFS only 62, FS only 27, p 0.0003; SPF GSM8K Poisson 1.5 C: FCFS only 15, SPF only 3, p 0.0075; A (prompt estimate) GSM8K Poisson 1.5 C: FCFS only 19, A (prompt estimate) only 4, p 0.0026), 1 below 0.05 / 28 (Bonferroni); texts equal to FCFS's: 7–9% of the requests

**Diffusion-Gemma** (J3c, job 3677307, `9b5b5eb`; the paper's since 2026-11-04; BigCodeBench graded by job 3681923).

| policy | W2: mean (s) | P90 (s) | GSM8K | BigCodeBench | Poisson 1.5 C: mean (s) | P90 (s) | GSM8K | BigCodeBench |
|---|---|---|---|---|---|---|---|---|
| FCFS | 83.2 | 185.7 | 0.960 | 0.443 | 40.0 | 57.9 | 0.938 | 0.416 |
| FS | 47.0 | 187.5 | 0.948 | 0.441 | 19.6 | 72.4 | 0.947 | 0.452 |
| Oracle | 36.3 | 157.6 | 0.956 | 0.434 | 16.4 | 62.0 | 0.947 | 0.434 |
| DWS | 49.2 | 182.9 | 0.949 | 0.441 | 20.3 | 76.5 | 0.933 | 0.464 |
| SPF | 102.6 | 283.0 | 0.964 | 0.444 | 43.4 | 106.5 | 0.943 | 0.440 |
| MLFQ | 87.4 | 192.0 | 0.956 | 0.457 | 38.4 | 53.4 | 0.938 | 0.446 |
| A (prompt estimate) | 50.4 | 199.8 | 0.957 | 0.447 | 20.5 | 79.4 | 0.928 | 0.446 |
| M (+ mask vector) | 47.3 | 187.9 | 0.954 | 0.440 | 20.1 | 71.4 | 0.933 | 0.422 |

- Questions per run (order 0): W2: GSM8K 822, BigCodeBench 700; Poisson 1.5 C: GSM8K 209, BigCodeBench 166
- GSM8K / BigCodeBench over all runs of each policy (both schedules, every order run; questions): FCFS 0.952 (3019) / 0.425 (2614); FS 0.949 (3019) / 0.429 (2614); Oracle 0.954 (3019) / 0.434 (2614); DWS 0.950 (3019) / 0.438 (2614); SPF 0.959 (1031) / 0.443 (866); MLFQ 0.952 (1031) / 0.455 (866); A (prompt estimate) 0.952 (1031) / 0.447 (866); M (+ mask vector) 0.950 (1031) / 0.436 (866)
- Each policy against FCFS on the same requests (every order both ran, exact McNemar): 28 tests, 1 at p < 0.05 (DWS BigCodeBench Poisson 1.5 C: FCFS only 17, DWS only 38, p 0.0065), 0 below 0.05 / 28 (Bonferroni); texts equal to FCFS's: 5–7% of the requests

**Diffusion-Gemma, J3b** (job 3667402, `src_q88`; superseded in the paper by J3c on 2026-11-04).

| policy | W2: mean (s) | P90 (s) | GSM8K | BigCodeBench | Poisson 1.5 C: mean (s) | P90 (s) | GSM8K | BigCodeBench |
|---|---|---|---|---|---|---|---|---|
| FCFS | 88.0 | 194.4 | 0.950 | 0.441 | 41.1 | 61.2 | 0.957 | 0.434 |
| FS | 49.1 | 196.6 | 0.956 | 0.451 | 20.5 | 73.9 | 0.947 | 0.476 |
| Oracle | 39.5 | 174.2 | 0.950 | 0.447 | 16.7 | 63.8 | 0.943 | 0.452 |
| DWS | 53.2 | 199.2 | 0.960 | 0.436 | 21.0 | 78.6 | 0.943 | 0.428 |
| SPF | 106.8 | 294.1 | 0.951 | 0.459 | 46.9 | 112.7 | 0.957 | 0.422 |
| MLFQ | 91.0 | 198.6 | 0.948 | 0.444 | 40.5 | 66.7 | 0.947 | 0.470 |
| A (prompt estimate) | 51.4 | 205.7 | 0.957 | 0.441 | 21.5 | 80.1 | 0.943 | 0.416 |
| M (+ mask vector) | 49.7 | 195.6 | 0.955 | 0.433 | 20.7 | 75.2 | 0.933 | 0.434 |

- Questions per run (order 0): W2: GSM8K 822, BigCodeBench 700; Poisson 1.5 C: GSM8K 209, BigCodeBench 166
- GSM8K / BigCodeBench over all runs of each policy (both schedules, every order run; questions): FCFS 0.951 (3019) / 0.426 (2614); FS 0.952 (3019) / 0.443 (2614); Oracle 0.951 (3019) / 0.425 (2614); DWS 0.954 (3019) / 0.430 (2614); SPF 0.952 (1031) / 0.452 (866); MLFQ 0.948 (1031) / 0.449 (866); A (prompt estimate) 0.954 (1031) / 0.436 (866); M (+ mask vector) 0.951 (1031) / 0.433 (866)
- Each policy against FCFS on the same requests (every order both ran, exact McNemar): 28 tests, 1 at p < 0.05 (FS BigCodeBench Poisson 1.5 C: FCFS only 17, FS only 38, p 0.0065), 0 below 0.05 / 28 (Bonferroni); texts equal to FCFS's: 5–7% of the requests

**Nemotron-14B** (J4b).

| policy | W2: mean (s) | P90 (s) | GSM8K | BigCodeBench | Poisson 1.5 C: mean (s) | P90 (s) | GSM8K | BigCodeBench |
|---|---|---|---|---|---|---|---|---|
| FCFS | 214.7 | 431.7 | 0.914 | 0.337 | 130.3 | 232.5 | 0.919 | 0.422 |
| FS | 124.0 | 473.9 | 0.917 | 0.333 | 90.7 | 273.6 | 0.919 | 0.400 |
| Oracle | 108.5 | 404.4 | 0.914 | 0.341 | 82.3 | 246.2 | 0.934 | 0.367 |
| DWS | 143.8 | 432.6 | 0.910 | 0.350 | 98.4 | 264.0 | 0.919 | 0.367 |
| SPF | 235.4 | 623.0 | 0.910 | 0.350 | 146.4 | 332.6 | 0.912 | 0.367 |
| MLFQ | 187.7 | 575.1 | 0.904 | 0.329 | 116.2 | 343.1 | 0.919 | 0.400 |

- Questions per run (order 0): W2: GSM8K 301, BigCodeBench 246; Poisson 1.5 C: GSM8K 136, BigCodeBench 90
- GSM8K / BigCodeBench over all runs of each policy (both schedules, every order run; questions): FCFS 0.919 (1264) / 0.339 (1043); FS 0.919 (1264) / 0.341 (1043); Oracle 0.921 (1264) / 0.336 (1043); DWS 0.922 (1264) / 0.329 (1043); SPF 0.911 (437) / 0.354 (336); MLFQ 0.908 (437) / 0.348 (336)
- Each policy against FCFS on the same requests (every order both ran, exact McNemar): 20 tests, 0 at p < 0.05, 0 below 0.05 / 20 (Bonferroni); texts equal to FCFS's: 40–63% of the requests

<!-- acc_table end -->

## Results table (2026-11-04)

Order 0 of every run; W2 = BurstGPT W2 at 0.5 C, P1.5 / P2.0 = Poisson at 1.5 / 2.0 C (user, 2026-11-04: "这些都写进result里，就列这样一个表就行了", the layout of DWISE's Table 2). Mean latency over the measured requests (the first 10% of arrivals dropped); throughput = completed requests / (last completion - first arrival), which follows a fixed schedule's rate; SLO attainment at s = 5 (LLaDA) or 10 (Diffusion-Gemma, Nemotron) x the light load's latency per block; accuracy FCFS / FS over the requests each run completed; Opus 5.5 score = Claude Opus 5.5 judging FCFS's and FS's answers to the same request side by side (W2 only), scored per pair: a win 3 points, a tie 1, a loss 0, out of 3 points a pair (100 = every pair won; equal quality gives equal scores); p: the sign test over the pairs one side won. Script `m8/judge/result_table.py`.

Short columns (since 2026-11-06, `m8/judge/result_table.py --rerun`): LLaDA2.0-mini RS1, LLaDA2.1-mini RS1, LLaDA2.2-mini RS1, Nemotron-14B J4b, Diffusion-Gemma RS2; the earlier runs' baselines (JH2, J3c, J4b) had plans of two forward passes. The judge rows compare the earlier runs' FCFS and FS (JH2, J3c, J4b; J5, J6gb, J6c).

**Short workload (settings 1-2)**

| | LLaDA2.0-mini W2 | LLaDA2.0-mini P1.5 | LLaDA2.1-mini W2 | LLaDA2.1-mini P1.5 | LLaDA2.2-mini W2 | LLaDA2.2-mini P1.5 | Nemotron-14B W2 | Nemotron-14B P1.5 | Diffusion-Gemma W2 | Diffusion-Gemma P1.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| *Mean latency (s) ↓* | | | | | | | | | | |
| FCFS | 75.3 | 55.1 | 69.6 | 48.5 | 43.8 | 29.4 | 214.7 | 130.3 | 196.5 | 77.2 |
| SPF | 79.5 | 51.2 | 75.3 | 49.6 | 47.9 | 30.9 | 235.4 | 146.4 | 155.3 | 65.6 |
| MLFQ | 63.4 | 35.2 | 47.2 | 29.2 | 34.5 | 20.7 | 187.7 | 116.2 | 140.0 | 58.5 |
| DWS | 53.0 | 36.2 | 41.0 | 27.5 | 27.9 | 18.5 | 143.8 | 98.4 | 110.4 | 42.6 |
| FlowServe (FS) | **31.5** | **21.8** | **19.0** | **14.5** | **14.3** | **10.0** | **124.0** | **90.7** | **47.9** | **19.7** |
| Oracle (reference) | 26.9 | 19.7 | 16.2 | 12.2 | 12.0 | 9.1 | 108.5 | 82.3 | 38.2 | 16.3 |
| *Throughput (req/s) ↑* | | | | | | | | | | |
| FCFS | 5.28 | 8.67 | 7.26 | 10.80 | **11.06** | 17.23 | **0.54** | 0.98 | **3.03** | 4.24 |
| SPF | **5.30** | 8.89 | 7.27 | 10.94 | 11.05 | 17.71 | 0.53 | **0.99** | **3.03** | 4.99 |
| MLFQ | 5.27 | 9.08 | **7.28** | 11.37 | 11.05 | 17.81 | 0.53 | 0.98 | **3.03** | 4.93 |
| DWS | 5.27 | 8.62 | 7.23 | 10.84 | 11.04 | 16.72 | **0.54** | 0.95 | **3.03** | 4.24 |
| FlowServe (FS) | 5.27 | **9.58** | 7.27 | **12.86** | **11.06** | **19.42** | **0.54** | 0.94 | **3.03** | **5.86** |
| Oracle (reference) | 5.30 | 9.48 | 7.27 | 12.72 | 11.05 | 19.85 | 0.53 | 0.95 | 3.03 | 5.85 |
| *SLO attainment (%) ↑* | | | | | | | | | | |
| FCFS | 9.1 | 0.1 | 3.8 | 0.0 | 4.4 | 0.0 | 31.6 | 24.8 | 2.8 | 0.0 |
| SPF | 11.3 | 1.2 | 4.1 | 0.0 | 4.8 | 0.0 | 45.9 | 45.2 | 5.4 | 0.0 |
| MLFQ | 8.9 | 2.8 | 4.4 | 0.0 | 4.3 | 0.0 | 55.4 | 55.0 | 5.0 | 0.0 |
| DWS | 14.7 | 10.5 | 3.7 | 0.0 | 4.0 | 0.2 | 54.8 | 58.1 | 9.3 | 4.4 |
| FlowServe (FS) | **59.8** | **56.6** | **57.4** | **52.6** | **54.5** | **51.6** | **71.3** | **70.0** | **54.5** | **52.1** |
| Oracle (reference) | 61.2 | 56.3 | 58.8 | 53.1 | 56.6 | 51.9 | 73.5 | 72.6 | 61.3 | 57.4 |
| *Task accuracy, FCFS / FS (%) ↑* | | | | | | | | | | |
| GSM8K | 91.5 / 90.9 | 91.8 / 93.7 | 92.2 / 91.7 | 93.3 / 92.3 | 92.6 / 91.7 | 93.0 / 93.3 | 91.4 / 91.7 | 91.9 / 91.9 | 95.1 / 95.6 | 94.7 / 96.2 |
| BigCodeBench pass@1 | 38.1 / 36.0 | 36.0 / 39.2 | 33.7 / 33.4 | 35.4 / 35.7 | 31.6 / 32.4 | 34.9 / 36.5 | 33.7 / 33.3 | 42.2 / 40.0 | 44.6 / 44.6 | 45.8 / 45.8 |
| Opus 5.5 score, alpaca + lmsys | 44.0 / 48.0 (598 pairs, p 0.28; 2 refused by the judge) | – | 44.9 / 47.9 (600 pairs, p 0.43) | – | 44.5 / 47.5 (599 pairs, p 0.43; 1 refused by the judge) | – | 40.5 / 38.0 (599 pairs, p 0.34; 1 refused by the judge) | – | 43.2 / 48.7 (599 pairs, p 0.13; 1 refused by the judge) | – |

**Mixed workload (settings 3-5)**

| | LLaDA2.0-mini W2 | LLaDA2.0-mini P1.5 | LLaDA2.0-mini P2.0 | LLaDA2.1-mini W2 | LLaDA2.1-mini P1.5 | LLaDA2.1-mini P2.0 | LLaDA2.2-mini W2 | LLaDA2.2-mini P1.5 | LLaDA2.2-mini P2.0 | Nemotron-14B W2 | Nemotron-14B P1.5 | Nemotron-14B P2.0 | Diffusion-Gemma W2 | Diffusion-Gemma P1.5 | Diffusion-Gemma P2.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *Mean latency (s) ↓* | | | | | | | | | | | | | | | |
| FCFS | 173.8 | 236.3 | 330.1 | 147.7 | 242.5 | 332.5 | 118.6 | 230.2 | 320.8 | 156.6 | 158.4 | 226.3 | 235.6 | 244.7 | 346.7 |
| SPF | 118.7 | 127.2 | 220.4 | 96.8 | 118.6 | 202.8 | 57.0 | **76.3** | 130.8 | 131.1 | **128.0** | **169.0** | **124.8** | 124.1 | **165.5** |
| MLFQ | 158.5 | 213.7 | 302.5 | 153.9 | 253.4 | 348.2 | 111.4 | 227.7 | 319.0 | 171.6 | 161.3 | 221.2 | 237.2 | 247.4 | 340.6 |
| DWS | 134.7 | 133.7 | 219.7 | 122.0 | 150.7 | 217.3 | 103.4 | 183.0 | 259.4 | 150.9 | 136.3 | 196.8 | 209.8 | 195.7 | 283.0 |
| FlowServe (FS) | **94.2** | **113.2** | **161.0** | **87.2** | **115.5** | **150.2** | **50.1** | 80.7 | **118.8** | **121.0** | 134.1 | 170.3 | 136.7 | **112.4** | 167.8 |
| *Throughput (req/s) ↑* | | | | | | | | | | | | | | | |
| FCFS | **2.08** | 3.70 | 3.72 | **2.32** | 3.73 | 3.74 | 3.01 | 5.32 | 5.28 | **0.25** | 0.49 | 0.47 | **1.22** | 2.25 | 2.23 |
| SPF | **2.08** | **3.83** | 3.73 | **2.32** | **3.81** | **3.80** | **3.02** | **5.83** | **5.77** | **0.25** | **0.51** | 0.47 | **1.22** | **2.29** | **2.37** |
| MLFQ | 2.07 | 3.67 | **3.77** | **2.32** | 3.69 | 3.62 | 3.01 | 5.33 | 5.31 | **0.25** | 0.50 | **0.50** | **1.22** | 2.24 | 2.24 |
| DWS | 2.07 | 3.70 | 3.59 | **2.32** | 3.49 | 3.42 | **3.02** | 5.39 | 5.54 | **0.25** | 0.45 | 0.49 | **1.22** | **2.29** | 2.24 |
| FlowServe (FS) | **2.08** | 3.67 | 3.76 | **2.32** | 3.63 | 3.68 | **3.02** | 5.70 | 5.72 | **0.25** | 0.50 | **0.50** | **1.22** | 2.28 | 2.28 |
| *SLO attainment (%) ↑* | | | | | | | | | | | | | | | |
| FCFS | 11.2 | 0.0 | 0.0 | 9.2 | 0.0 | 0.0 | 8.7 | 0.0 | 0.1 | 28.8 | 11.0 | 5.9 | 9.9 | 0.0 | 0.0 |
| SPF | 20.9 | **21.8** | **21.3** | **21.4** | **16.5** | **19.3** | **20.9** | **9.5** | **8.9** | **42.9** | **29.1** | **28.4** | **28.2** | 4.1 | **13.8** |
| MLFQ | 13.5 | 0.1 | 0.0 | 8.9 | 0.0 | 0.0 | 10.5 | 0.1 | 0.0 | 26.7 | 14.6 | 6.8 | 9.8 | 0.0 | 0.0 |
| DWS | **21.3** | 12.5 | 12.4 | 14.6 | 7.4 | 9.3 | 16.1 | 7.4 | 7.8 | 30.0 | 15.5 | 8.3 | 19.8 | **15.3** | 13.7 |
| FlowServe (FS) | 20.9 | 11.4 | 10.2 | 14.4 | 7.0 | 8.0 | 19.4 | 8.5 | 5.8 | 36.3 | 17.8 | 13.7 | 17.4 | 5.1 | 3.2 |
| *Task accuracy, FCFS / FS (%) ↑* | | | | | | | | | | | | | | | |
| GSM8K | 92.6 / 92.6 | 91.1 / 91.6 | 93.0 / 92.5 | 92.9 / 93.1 | 92.7 / 92.7 | 92.5 / 92.9 | 91.0 / 92.6 | 92.6 / 92.4 | 92.0 / 91.8 | 93.7 / 93.7 | 92.2 / 86.3 | 90.2 / 88.2 | 97.0 / 95.2 | 98.0 / 96.0 | 94.9 / 96.8 |
| BigCodeBench pass@1 | 37.7 / 38.0 | 38.3 / 39.1 | 37.4 / 35.8 | 33.5 / 36.4 | 31.5 / 33.2 | 34.3 / 32.5 | 32.6 / 36.4 | 32.9 / 34.6 | 32.5 / 33.1 | 39.6 / 47.2 | 41.9 / 51.2 | 53.5 / 41.9 | 45.8 / 49.5 | 47.1 / 47.5 | 46.6 / 46.1 |
| LongBench score | 32.3 / 32.3 | 32.8 / 32.1 | 32.1 / 32.4 | 30.2 / 30.6 | 30.0 / 30.0 | 30.0 / 29.9 | 33.6 / 33.2 | 32.5 / 32.5 | 32.6 / 32.4 | 15.2 / 14.8 | 14.7 / 13.6 | 13.9 / 14.0 | 23.6 / 23.5 | 24.7 / 24.4 | 24.3 / 24.1 |
| Long-output length score | 20.8 / 20.3 | 19.1 / 22.6 | 19.8 / 19.4 | 18.1 / 18.7 | 18.1 / 18.6 | 18.3 / 18.9 | 17.7 / 16.2 | 17.2 / 17.5 | 17.3 / 16.5 | 28.3 / 31.6 | 30.9 / 29.0 | 30.4 / 34.0 | 5.8 / 5.7 | 6.1 / 5.7 | 6.0 / 5.9 |
| Opus 5.5 score, alpaca + lmsys | 45.1 / 45.7 (599 pairs, p 0.89; 1 refused by the judge) | – | – | 46.2 / 46.4 (599 pairs, p 1.00; 1 refused by the judge) | – | – | 46.4 / 45.3 (600 pairs, p 0.78) | – | – | 49.5 / 40.3 (206 pairs, p 0.13; 1 refused by the judge) | – | – | 46.0 / 45.5 (600 pairs, p 0.92) | – | – |
| Opus 5.5 score, long-output writing | 45.3 / 50.1 (317 pairs, p 0.40) | – | – | 49.5 / 45.0 (316 pairs, p 0.42; 1 refused by the judge) | – | – | 47.4 / 47.7 (317 pairs, p 1.00) | – | – | 47.5 / 47.5 (54 pairs, p 1.00) | – | – | 51.5 / 47.9 (273 pairs, p 0.58) | – | – |

- Nemotron's mixed columns: J6c (3683241, `f502990`, after MN1d), read 2026-11-05; mix/e00183 (over Nemotron's window) is refused under every policy and left out. Judging (`m8/judge/run_judge.sh`): LLaDA2.0 / 2.1 / 2.2 and Diffusion-Gemma 2026-11-04 18:55-22:25, Nemotron's short workload 22:37-22:47, Nemotron's mix 2026-11-05 10:04-10:11; a few lmsys prompts are refused by Claude Code's safety filter and left out. BigCodeBench on the mix: jobs 3683008 (W2), 3683029 (Poisson), 3684403 (Nemotron).
- **FS's speedup does not lower quality** (the purpose of the accuracy rows; user, 2026-11-04: "准确率或者说评分不重要，只是证明加速之后质量不降"). Mixed workload, FS against FCFS on the same requests: 60 tests (5 models x 3 schedules x GSM8K and BigCodeBench, exact McNemar; LongBench and the length score, sign test; `m8/judge/mix_pair_score_{4models,nemotron}*.txt`) give no FS drop at p < 0.05 (the closest: Nemotron's BigCodeBench at P2.0, 0 / 5 discordant, p 0.06), and one FS gain (LLaDA2.0's length score at P1.5, p 0.001). Short workload: 1 of FS's 20 tests drops (LLaDA2.2's GSM8K at P1.5 over three orders, FCFS alone right 62, FS alone 27; section above), which neither W2 nor the mix shows. The Opus 5.5 scores (15 groups) show no p < 0.05 either.
- SLO references as the paper takes them. Diffusion-Gemma's `g` (0.305 s) and Nemotron's `n` (0.452 s) are the old engines' light loads; with GS1's `gf` (0.277 s, the current Gemma engine) FS's attainment falls from 54.5 / 52.1% to 49.7 / 45.2% (short W2 / P1.5, RS2; J3c: 55.4 / 51.6% to 50.9 / 46.2%) and from 17.4% to 14.7% (mixed W2) at 10x (`m8/judge/slo_table_ref_gf.txt`).

**SLO scale (2026-11-05; user: "先把不需要GPU的做了"; DistServe's second view).** `m8/slo/slo_scale.py` -> `m8/slo/slo_scale.json` and `slo_scale.txt`: the results table's runs (order 0, measured requests), attainment(s) = share with latency per output block <= s x the light load's (`m8/sched/slo_ref.json`, Gemma `g`, Nemotron `n`); s90 = the smallest s with 90% attainment. Figure `m8/paper/fig_slo_scale.py` (paper Figure sloscale, Poisson 1.5 C, sources.md S98).

| setting | LLaDA2.0 | LLaDA2.1 | LLaDA2.2 | Diffusion-Gemma | Nemotron-14B |
|---|---|---|---|---|---|
| short W2: FCFS s90 / FS s90 | 4.97 | 5.31 | 4.47 | 1.85 | 5.95 |
| short P1.5: FCFS s90 / FS s90 | 6.95 | 5.83 | 5.40 | 2.17 | 4.17 |
| short P1.5: FS s90 / Oracle s90 | 1.32 | 1.22 | 1.26 | 1.51 | 1.43 |
| short P1.5: DWS s90 / FS s90 | 1.89 | 1.58 | 1.44 | 1.06 | 1.21 |
| mixed P1.5: attainment at s = 30, FS / SPF / DWS / FCFS (%) | 78.7 / 76.0 / 68.1 / 12.5 | 73.0 / 76.3 / 58.3 / 2.4 | 79.3 / 79.5 / 43.2 / 2.8 | 64.1 / 58.7 / 38.1 / 0.0 | 89.6 / 88.1 / 86.0 / 56.5 |
| mixed P1.5: s90 (FS, DWS, SPF) | 139, 108, 933 | 340, 235, >1000 | >1000, 713, >1000 | >1000, 715, >1000 | 31, 40, 51 |

- On the mix, SPF has the highest attainment at s = 5 and 10 on the LLaDA models and Nemotron (it admits short prompts first), DWS on Diffusion-Gemma; FS has the best mean (Results table) but not the best attainment at tight scales.

## LLaDA2.0-mini

**RS1, settings 1–2 against baselines without the two main ideas** (job 3686034, code `f502990` with `FI8=auto`, GPU 0, 2026-11-05 17:14–21:13 CST; `m8/rerun/submit_rs1.sh`, rules written before the job; reader `m8/sched/sched_read.py main` -> `m8/rerun/rs1_read_m20.txt`, absolute latencies `m8/rerun/abs_means.py` -> `m8/rerun/rs1_abs_m20.txt`; user, 2026-11-05: "load-aware progressive scheduling和preemptive micro-batching是我们的main idea ... baseline和任何参与对比的算法都不能有这两个"). FS and the Oracle as in JH2; FCFS and DWS block-synchronous at R = B_f = 128; SPF and MLFQ block-synchronous at R = 1,024 (preemption at block boundaries, the preempted KV stays on the GPU); `CONFIG.md` 2.1. **These replace JH2 as LLaDA2.0-mini's settings 1–2 and their baselines** (the rule: (v1) holds).
- (v1) Every request completed, with no server error. GSM8K 0.899–0.937 per run; none more than 0.03 below FCFS's or FS's.
- (v2) The capacity reference (FCFS on FS's engine, 1,000 requests at t = 0): 10.555 = 0.993 × C.
- FCFS / policy of the mean in orders 0 / 1 / 2:

  | schedule | FS | P90 of FS | Oracle | DWS | SPF (o0) | MLFQ (o0) |
  |---|---|---|---|---|---|---|
  | W2 (setting 1) | **2.393 / 2.335 / 2.383** | 1.230 / 1.216 / 1.212 | 2.801 / 2.759 / 2.665 | 1.420 / 1.437 / 1.461 | 0.948 | 1.188 |
  | Poisson 1.5 C (setting 2) | **2.533 / 2.473 / 2.239** | 1.159 / 1.098 / 1.071 | 2.799 / 3.007 / 2.625 | 1.523 / 1.549 / 1.512 | 1.078 | 1.566 |

- The gain rule holds on both schedules: every interval of the mean excludes 1. FS's P90 is 1.212–1.230× better than FCFS's on W2 (every interval above 1) and 1.071–1.159× at Poisson 1.5 C (orders 1 and 2: intervals include 1).
- FS takes 77% (W2) and 85% (Poisson 1.5 C) of the Oracle's gain in order 0.
- Baseline / FS of the mean: DWS 1.625–1.685 on W2 and 1.481–1.663 on Poisson 1.5 C, every interval above 1; SPF 2.524 and 2.351; MLFQ 2.014 and 1.617.
- SLO attainment within 5x the light load's per-block latency, order 0, W2 / Poisson 1.5 C: FCFS 9.1% / 0.1%, FS 59.8% / 56.6%, Oracle 61.2% / 56.3%, DWS 14.7% / 10.5%, SPF 11.3% / 1.2%, MLFQ 8.9% / 2.8%.
- Against JH2's absolute means (same schedule and order): FS 0.955–1.014× and the Oracle 0.958–1.022×; FCFS 1.166–1.307×, DWS 1.272–1.346×, SPF 1.156 / 1.082×, MLFQ 1.235 / 1.233× (W2 / Poisson 1.5 C). FCFS's mean is 75.34–81.36 s on W2 and 53.02–57.54 s at Poisson 1.5 C (JH2: 60.32–69.76 and 43.25–45.16 s); FS's 31.49–34.14 and 21.77–23.67 s. The ratios rise because the baselines lost the two ideas; FS runs as before.
- w over full-row time 0.97–0.98.
- Who pays (`m8/rerun/who_pays.py` -> `m8/rerun/rs1_who_m20.txt`; output-length quintiles of FCFS's requests): order 0, W2, mean latency per quintile FCFS 64.2 / 66.9 / 75.8 / 77.2 / 92.4 s, FS 5.2 / 11.9 / 19.8 / 30.8 / 89.5 s (Poisson 1.5 C: 45.3 / 47.0 / 54.0 / 56.0 / 73.2 and 3.4 / 8.3 / 11.6 / 19.7 / 65.6 s). Over the orders and schedules, the longest quintile's mean under FS is 0.884–1.008× FCFS's (JH2: 1.137× in W2's order 0), FS's P90 0.813–0.934× and its P99 1.298–1.453× FCFS's; 85–88% of FS's slowest 10% come from the two longest quintiles (order 0).
- Accuracy (`m8/sched/acc_table.py` -> `m8/rerun/rs1_acc_m20.txt`; BigCodeBench graded by job 3687092 on spr, 2026-11-06 00:11–01:23): pooled over every run of a policy (SPF and MLFQ: order 0 only), GSM8K / BigCodeBench FCFS 0.917 / 0.355, FS 0.916 / 0.344, the Oracle 0.919 / 0.353, DWS 0.916 / 0.351, SPF 0.921 / 0.350, MLFQ 0.920 / 0.365. Against FCFS on the same requests (exact McNemar, every order both ran), 4 of 20 tests are below p = 0.05 and none below 0.05 / 20: BigCodeBench on W2 for FS (FCFS only 158, FS only 120, p 0.026), SPF (p 0.0066) and MLFQ (p 0.027), where FCFS's three runs scored 0.381 / 0.350 / 0.348; and DWS's GSM8K at Poisson 1.5 C (DWS higher, p 0.037). 9–10% of the texts equal FCFS's.

**MP1, the mix's W2 on a quarter of the KV pool** (job 3683375, code `f502990` in `code/f502990_mp1`, 2026-11-05 00:33–02:04 CST, v572-233; `m8/mem/submit_mp1.sh`, rules written before the job; reader `m8/mem/mp1_read.py` -> `m8/mem/mp1_read_3683375.txt`; user, 2026-11-04: "准入、回退、host 层这些设计也可以针对显存不足的场景吧"). J5b's entries with a pool of 7,000 pages (default 28,653; J5 FS W2's active KV P99 21,825). **DECISION PASS**: every arm completed 3,874 / 3,874, with no abort and no server error.

  | arm | mean (s) | P90 (s) | SLO at s = 2 / 5 / 10 (%) | retractions | host-tier pages out / back | plans with requests held | active KV P99 / max (pages) |
  |---|---|---|---|---|---|---|---|
  | A: FS complete, 7,000 pages | 94.0 | 336.2 | 8.9 / 29.1 / 57.1 | 0 | 0 / 0 | 4,549 | 6,913 / 6,999 |
  | B: A without the host tier | 92.3 | 331.4 | 9.2 / 29.6 / 58.1 | 0 | – | 4,483 | 6,907 / 6,991 |
  | C: A with the native admission | 95.6 | 342.6 | 8.2 / 29.1 / 58.3 | 4 | 621 / 621 | – | 6,999 / 6,999 |
  | D: FCFS complete, 7,000 pages | 161.5 | 313.6 | 6.5 / 10.6 / 17.2 | 0 | 0 / 0 | 6,262 | 6,890 / 6,974 |
  | E: FS complete, the default pool | 84.9 | 288.6 | 8.8 / 24.3 / 52.3 | 0 | 0 / 0 | 1,478 | 22,425 / 28,493 |

- Paired ratios (3,487 requests; 95% intervals): A / E mean 1.107 (1.072, 1.144), P90 1.165, P99 1.096; B / A 0.983 (0.974, 0.991), P99 0.996; C / A 1.017 (1.000, 1.034), P99 1.059 (1.057, 1.062); D / A 1.719 (1.627, 1.821), P90 0.933 (0.860, 1.018), P99 0.655 (0.627, 0.682). D's capacity90 at t = 0 on 7,000 pages: 4.752 req/s = 0.960 x J5b's 4.951 on the default pool.
- At a quarter of the pool, memory admission keeps the pool from overflowing: A holds new requests in 4,549 plans (E 1,478) and never retracts, so its host tier stays unused and B, without the tier, runs the same (0.983x).
- With the native admission (C), the pool fills (P99 = max = 6,999 pages) and the engine retracts 4 times through the host tier (621 pages out and back): the mean within 2% of A's, the P99 5.9% higher; short requests faster (25.0 s against 37.1), long contexts slower (154.9 against 135.6).
- The quarter pool costs FS 10.7% of its mean (A / E); FCFS / FS stays 1.72x (J5b on the default pool: 1.74x).
- Not run: the native admission without the host tier, where by the code (`forward.cpp:272`) a full pool aborts the request the engine cannot retract.

**JX1, the co-design ablations and the guard on the rerun engine** (job 3679727, code `9b5b5eb` with `FI8=auto`, 2026-11-03 21:57 to 11-04 00:50 CST, without the policy log, order 0; reader `m8/sched/abl_read.py`, output `m8/sched/jx1_read_3679727.txt`; hidden tokens by `m8/mixgn/hidden_tokens.py`; the short workload's inputs, as JH2's). Settings 1–2 (W2 0.5 C, Poisson 1.5 C). GPU 0: FCFS, A, + mask vector and FS with plans of two forwards (q2); block-synchronous FCFS and A (bs: a plan runs every row's block to its end); FS + γ-Boost with C = 0.5, 1, 2; FS with DWS's aging (×0.9 per 30 s). GPU 1: FS at R = 1,024 and the ladder at R = B_f = 128, here and on LLaDA2.2-mini, then Diffusion-Gemma past saturation (both in their sections). **These are the paper's co-design ablations, guard frontier and LLaDA2.0-mini ladder** (the rule in `submit_jx1.sh`: (v1)–(v3) hold).
- (v1) Every request completed in every run, with no server error; GSM8K within 0.03 of each group's reference. (v2) FCFS's t = 0 capacity 10.393 = 0.978 × C. (v3) At most 1 request per run with hidden tokens (0.03%).
- (1a) Granularity. FCFS (q2) / arm of the mean (of the P99):

  | schedule | A (q2) | FCFS (bs) | A (bs) | g(q2) = FCFS / A | g(bs) |
  |---|---|---|---|---|---|
  | W2 | 1.667 (0.654) | 0.876 (0.911) | 1.295 (0.560) | **1.667** | 1.478 |
  | Poisson 1.5 C | 1.812 (0.588) | 0.880 (0.894) | 1.414 (0.533) | **1.812** | 1.607 |

  (a1) holds: g(q2) ≥ g(bs) + 0.03 in both schedules. Block-synchronous plans raise FCFS's mean 1.141 / 1.137× (the engine's own share) and A's 1.287 / 1.282×.
- (1d) The ladder at R = 1,024 (q2), FCFS / arm of the mean, W2 / Poisson 1.5 C (P99): A 1.667 / 1.812 (0.654 / 0.588); + mask vector 1.886 / 2.002 (0.677 / 0.607); FS 1.868 / 2.035 (0.666 / 0.622). Geometric means 1.738, 1.943, 1.950; worst P99 0.588, 0.607, 0.622. FS / A 1.12×.
- (2) The guard. FS without the guard / arm (paired intervals in the reader) and the longest wait for a first block:

  | arm | W2 mean | W2 P99 | W2 longest wait | Poisson 1.5 C mean | P99 | longest wait |
  |---|---|---|---|---|---|---|
  | FS (reference) | 32.48 s | 242.2 s | 241.0 s | 21.38 s | 154.8 s | 156.9 s |
  | γ-Boost, C = 0.5 | 0.964 | 1.193 | 181.6 s | 0.861 | 1.082 | 125.3 s |
  | γ-Boost, C = 1 | 0.873 | 1.283 | 155.1 s | 0.872 | 1.304 | 91.1 s |
  | γ-Boost, C = 2 | 0.783 | 1.350 | 142.6 s | 0.715 | 1.380 | 71.7 s |
  | DWS's aging | 0.997 | 1.081 | 212.3 s | 0.958 | 1.041 | 148.3 s |

  - FCFS / arm of the mean: C = 0.5 1.800 / 1.753, C = 1 1.630 / 1.774, C = 2 1.462 / 1.456, aging 1.863 / 1.949 (FS 1.868 / 2.035). With C = 2, the P99 is 1.11 / 1.17× FCFS's, against FS's 1.50 / 1.61×. FCFS's longest wait 132.9 / 58.3 s.
  - SLO at s = 5: FS 58.8 / 56.4%, C = 0.5 53.9 / 52.8%, C = 1 45.9 / 46.6%, C = 2 35.0 / 24.7%, aging 57.7 / 55.7%; FCFS 19.7 / 4.1%.
- (1b) Residency (GPU 1). FS at R = 1,024 / arm at R = 128 of the mean, W2 / Poisson 1.5 C (P99): FCFS 0.535 / 0.553 (1.463 / 1.654), A 0.792 / 0.817 (1.030 / 1.008), + mask vector 0.763 / 0.787 (1.008 / 1.008), FS 0.769 / 0.735 (1.005 / 0.984).
  - (a2) holds: FS(R 128) / FS(R 1,024) of the mean 1.301 / 1.360.
  - At R = 128, FS is 2.9 / 10.0% slower than A; at R = 1,024 it is 1.12× faster ((1d)).

**FK1, the adapted SM120 FP8 FMHA end to end** (dev job 3673846, code `ac3aca9`, 2026-11-02 14:17–15:09; `m8/fi8/fk1/fk1_read_run_1417.txt`; dev_note 50 M4; **not adopted**: the user decides after the main experiments). A = the engine as it runs (FA4's E4M3 attention), B = `--fp8-attention-kernel fi8`; capacity90 on one GPU in the order A, B, B, A.
- Short workload (1,000 at t = 0): A 10.675 and 10.653, B 10.775 and 10.860 req/s, **B / A 1.014**. GSM8K 0.9081 against 0.9139.
- Mixed workload (500 of `mix_eval.jsonl`, the mix's memory path): A 3.996 and 4.030, B 4.526 and 4.559, **B / A 1.132**.

**JL1** (job 3672267, `src_q73`, 2026-11-02 07:05–12:03 CST, without the policy log; reader `m8/load/jl1_read_3672267.txt`, curves `m8/load/jl1_curves.json`). Latency against load, one run (order 0), FCFS / FS / DWS, Poisson at 0.4–1.5 C on the short workload (GPU 0) and on ShareGPT (GPU 1, the transfer test; nothing recalibrated on ShareGPT). Its rule: if every request completes (v1), the short sweep gives the paper's latency-load curves and goodput and replaces the light-load section's J2 data; ShareGPT is the transfer result.
- Every request completed, with no server error (v1). The t = 0 capacity: 10.781 = 1.014 × C 10.630 (v2). ShareGPT's C_sg: 4.256 req/s (0.40 × C).
- FCFS / FS of the mean on the short workload, with paired 95% intervals:
  - up to 1 C the policies coincide within run-to-run variation: 0.931–1.012. The intervals are paired over the requests of one run and do not hold the variation between runs. Without a queue the order cannot matter, and three checks agree:
    - DWS shows the same gap: FCFS / DWS 0.96–0.97;
    - the three runs' GPU 0 ran at the same SM clock (2,384–2,387 MHz) and power (444–447 W) in their 0.4–0.9 C windows, and their per-forward times at each row count are within 2%;
    - FS's host time per plan is 0.03 ms longer, against forwards of 12–27 ms;
    - only 10% of the texts are the same in two runs. FS's runs wrote 1–2% more tokens at 0.4 and 0.9 C;
  - above it: 1.255 at 1.1 C, 1.530 at 1.2 C, 1.800 at 1.3 C, 1.954 at 1.5 C. JH2's order 0 on the same 1.5 C schedule gave 1.996.
- DWS / FS of the mean: 0.98–1.06 up to 1 C; 1.05–1.23 above it.
- Goodput at the SLO (the largest load with at least 90% of the measured requests within s × the light-load reference):
  - s = 5 (the main one): FCFS 0.87 C (9.20 req/s), FS 0.84 C (8.90), DWS 0.84 C (8.97); FS / FCFS 0.97;
  - s = 10: FCFS 1.02 C, FS 1.28 C, DWS 1.13 C; FS / FCFS 1.26, FS / DWS 1.13;
  - s = 2: every policy is below 0.4 C.
- ShareGPT (transfer):
  - FCFS / FS: 0.96–0.99 up to 1 C, then 0.997 at 1.1 C, 1.141 at 1.2 C, 1.242 at 1.3 C and 1.298 at 1.5 C;
  - goodput at s = 5: 1.01 C for all three; at s = 10: FS 1.25 C against FCFS 1.11 C (1.13x) and DWS 1.15 C;
  - DWS's predictor ranks ShareGPT worse than the short workload: Kendall tau 0.221 against 0.382.

**J5b, J5 on the rerun's engine** (job 3675461, code `9b5b5eb` with `FI8=auto`, 2026-11-02 20:28 to 11-03 05:19 CST, without the policy log; reader `m8/sched/j5b_read.py` = J5's reader with (v2) against MX1's C, output `m8/sched/j5b_read_3675461.txt`; inputs `m8/mix/llada20_mix_fi8`). **Not in the paper** (user, 2026-11-03: "llada论文里用j5的数值，因为那样才是标准的0.5c、1.5c和2.0c"): the paper keeps J5's numbers (next block). Settings, policies and lanes as J5.
- Every request completed, with no server error (v1). The mix capacity at t = 0: 4.951 = 1.017 × MX1's C 4.866 (v2), within 3%.
- FCFS / policy of the mean (of the P90 in parentheses; intervals in the reader):

  | schedule | FS | SPF | DWS | MLFQ |
  |---|---|---|---|---|
  | W2 (setting 3) | **1.738** (1.033) | 1.347 (0.873) | 1.322 (0.914) | 1.126 (1.169) |
  | Poisson 1.5 C (setting 4) | **2.048** (0.884) | 1.569 (0.697) | 1.753 (0.862) | 1.137 (1.227) |
  | Poisson 2.0 C (setting 5) | **2.053** (0.982) | 1.399 (0.815) | 1.573 (0.916) | 1.098 (1.150) |

- Policy / FS of the mean: SPF 1.29–1.47, DWS 1.17–1.31, MLFQ 1.54–1.87.
- FCFS / FS of the P90: W2 1.033 [0.972, 1.119]; Poisson 1.5 C 0.884 [0.833, 0.928]; Poisson 2.0 C 0.982 [0.952, 1.032].
- Mean latency by class, FS against FCFS (W2 / Poisson 1.5 C / 2.0 C): short 46.3 / 54.3 / 71.3 against 141.2 / 240.3 / 332.7 s; long-context 89.4 / 127.3 / 190.9 against 138.8 / 236.5 / 330.1; long-output 281.1 / 461.8 / 563.4 against 234.8 / 348.6 / 442.5.
- SLO attainment at s = 5: FS 24.5 / 15.0 / 13.1% against FCFS 13.0 / 0.0 / 0.0%. w 0.97 / 0.97 (W2 / Poisson).
- Output tokens per policy against FCFS's on the same requests: −2.6% to +3.1%.

**J5** (job 3668581, `src_q73`, 2026-11-01 17:54 to 11-02 02:47 CST, without the policy log; reader `m8/sched/j5_read_3668581.txt`). Settings 3–5, the mixed workload (`data/mix/mix_eval.jsonl`, each row's own output cap; FA4 SplitKV from 4,096 positions, the host KV tier of 16,384 pages, KV-memory admission), one order: FCFS, SPF, FS, DWS (R = B_f = 128, the mix table) and MLFQ, each schedule's five policies on one GPU. Its rule: if every request completes (v1), these are the paper's mixed-workload results.
- Every request completed, with no server error (v1). The mix capacity at t = 0: 4.205 = 1.008 × C 4.172 (v2).
- Output tokens per policy against FCFS's on the same requests (checked 2026-11-03): −2.7% to +3.9%; FS −1.5 / +2.3 / −1.4% (W2 / Poisson 1.5 C / 2.0 C).
- FCFS / policy of the mean (of the P90 in parentheses; intervals in the reader):

  | schedule | FS | SPF | DWS | MLFQ |
  |---|---|---|---|---|
  | W2 (setting 3) | **1.846** (1.073) | 1.465 (0.942) | 1.290 (0.912) | 1.097 (1.143) |
  | Poisson 1.5 C (setting 4) | **2.087** (0.898) | 1.858 (0.757) | 1.768 (0.861) | 1.106 (1.156) |
  | Poisson 2.0 C (setting 5) | **2.051** (0.932) | 1.498 (0.815) | 1.503 (0.881) | 1.091 (1.111) |

- Policy / FS of the mean: SPF 1.12–1.37, DWS 1.18–1.43, MLFQ 1.68–1.89; every interval is above 1.
- P90: FS's is above FCFS's on both Poisson schedules (FCFS / FS 0.898 [0.829, 0.968] and 0.932 [0.900, 0.989]); on W2 the interval includes 1. MLFQ has the lowest P90 on all three (FCFS / MLFQ 1.11–1.16).
- Mean latency by class, FS against FCFS (W2 / Poisson 1.5 C / 2.0 C):
  - short: 46.7 / 44.6 / 63.4 s against 166.1 / 230.9 / 324.6;
  - long-context: 100.0 / 123.2 / 187.5 against 162.7 / 222.1 / 316.1;
  - long-output: 329.9 / 450.6 / 573.7 against 275.6 / 345.0 / 438.1. The long outputs wait longer under FS.
- SLO attainment at s = 2 / 5 / 10, FS against FCFS: W2 7.8 / 20.9 / 47.1% against 6.9 / 11.2 / 17.7%; Poisson 1.5 C 0.3 / 11.4 / 41.1% against 0.0 / 0.0 / 0.5%; Poisson 2.0 C 0.3 / 10.2 / 38.0% against 0.0 / 0.0 / 0.4%.
- The formula's w: 0.98.

**JH2** (superseded by RS1 on 2026-11-05: its baselines ran with plans of two forwards, FCFS, SPF and MLFQ also at R = 1,024; job 3667366, `src_q73`, 2026-11-01 01:41–06:25 CST, without the policy log; reader `m8/sched/jh2_read_m20.txt`). Settings 1–2: FCFS, FS and the Oracle in three orders, DWS in three orders, SPF and MLFQ in order 0, each on the GPU of the FCFS it is compared with.
- Every request completed, with no server error. GSM8K 0.908–0.935 per run; none more than 0.03 below FCFS.
- FCFS's t = 0 capacity 10.585 = 0.996 x C.
- FCFS / policy of the mean in orders 0 / 1 / 2:

  | schedule | FS | P90 of FS | Oracle | DWS | SPF (o0) | MLFQ (o0) |
  |---|---|---|---|---|---|---|
  | W2 (setting 1) | **1.869 / 1.869 / 1.950** | 1.030 / 1.015 / 1.044 | 2.175 / 2.219 / 2.334 | 1.485 / 1.593 / 1.612 | 0.877 | 1.175 |
  | Poisson 1.5 C (setting 2) | **1.996 / 1.918 / 1.908** | 0.941 / 0.886 / 0.908 | 2.234 / 2.204 / 2.272 | 1.608 / 1.507 / 1.684 | 0.915 | 1.515 |

- The gain rule holds on both schedules: every interval of the mean excludes 1. At Poisson 1.5 C, FS's P90 is 0.89–0.94 of FCFS's, and every one of these intervals includes 1.
- FS takes 74% (W2) and 81% (Poisson 1.5 C) of the Oracle's gain in order 0.
- Baseline / FS of the mean: DWS 1.17–1.26 on W2 and 1.13–1.27 on Poisson 1.5 C, every interval above 1; SPF 2.13 and 2.18; MLFQ 1.59 and 1.32.
- SLO attainment within 5x the light load's per-block latency, order 0, W2 / Poisson 1.5 C: FCFS 20.5% / 3.3%, FS 58.4% / 55.3%, Oracle 60.6% / 56.7%, DWS 44.6% / 48.4%.
- w over full-row time 0.97–0.98.

**J2** (job 3666399, `src_q73`; superseded on W2 by JH2: its FS wrote the policy log).
- It ran from 2026-10-31 23:35 and was cancelled by the user at 11-01 01:46 CDT, after request order 0.
- Numbers come from its client logs.
- FCFS / FS of the mean (P90 ratio; FCFS / Oracle where the Oracle ran). A dash marks a number the reading did not produce:

| schedule | FCFS / FS, mean [95%] | P90 | FCFS / Oracle | FCFS's requests beyond the batch of 128 (mean) |
|---|---|---|---|---|
| W2 (setting 1) | 1.988 [1.884, 2.106] | 1.087 | 2.272 | — |
| Poisson 0.9 C | 0.977 [0.953, 1.004] | 0.973 | not run | 0 |
| Poisson 1.0 C | 1.037 [1.008, 1.067] | 0.979 | not run | 12 |
| Poisson 1.1 C | 1.485 [1.415, 1.557] | 1.103 | 1.509 | 81 |
| Poisson 1.2 C | 1.663 [1.564, 1.775] | — | 1.881 | — |
| Poisson 1.3 C | 1.701 [1.599, 1.827] | — | — | — |

- The light-load section uses 0.9, 1.0 and 1.1 C (`experiment.md` §3.1).
- Not run: the Oracle's Poisson 0.9–1.0 C, and orders 1–2. JH adds W2's orders 1–2 and Poisson 1.5 C.

**P0 pilot** (job 3665880, `src_q73`, order 0; `m8/sched/p0_read_3665880.txt`).
- DC is the three estimation stages with the decode term alone; FS is the complete formula.
- W2: FCFS / FS 1.977 (P90 1.085), DC / FS 1.070 [1.056, 1.085].
- Poisson 1.0 C: FCFS / FS 1.042 (P90 0.961), DC / FS 1.087 [1.055, 1.119].
- w averaged 0.96 over the full-row time.
- Light-load reference: 0.414 s per output block (Poisson 0.2 C), stored in `m8/sched/slo_ref.json`.

**Engine** (`CONFIG.md` §1.1).
- C 10.630 req/s (CI1, job 3640495); δ 0.370 ms.
- GSM8K 0.916 (BF16 0.914).

## LLaDA2.1-mini

**RS1, settings 1–2 against baselines without the two main ideas** (job 3686034, code `f502990` with `FI8=auto`, 2026-11-05 17:14–22:05 CST: orders 0–1, SPF and MLFQ on GPU 1, order 2 on GPU 0; as LLaDA2.0's RS1 block; reader -> `m8/rerun/rs1_read_m21.txt`, absolute latencies -> `m8/rerun/rs1_abs_m21.txt`). **These replace JH2 as LLaDA2.1-mini's settings 1–2 and their baselines** (the rule: (v1) holds).
- (v1) Every request completed, with no server error. GSM8K 0.899–0.947 per run; none more than 0.03 below FCFS's or FS's.
- (v2) The capacity references (FCFS on FS's engine, 1,000 requests at t = 0): 14.781 = 1.015 × C on GPU 1, 14.950 = 1.026 × C on GPU 0.
- FCFS / policy of the mean in orders 0 / 1 / 2:

  | schedule | FS | P90 of FS | Oracle | DWS | SPF (o0) | MLFQ (o0) |
  |---|---|---|---|---|---|---|
  | W2 (setting 1) | **3.653 / 3.401 / 3.457** | 1.750 / 1.590 / 1.619 | 4.287 / 4.231 / 4.039 | 1.695 / 1.765 / 1.766 | 0.925 | 1.475 |
  | Poisson 1.5 C (setting 2) | **3.346 / 3.353 / 3.176** | 1.493 / 1.503 / 1.567 | 3.961 / 3.840 / 3.896 | 1.765 / 1.746 / 1.648 | 0.976 | 1.661 |

- The gain rule holds on both schedules: every interval of the mean excludes 1. FS's P90 is 1.493–1.750× better than FCFS's, every interval above 1.
- FS takes 81% (W2) and 79% (Poisson 1.5 C) of the Oracle's gain in order 0.
- Baseline / FS of the mean: DWS 1.927–2.155 on W2 and 1.896–1.928 on Poisson 1.5 C, every interval above 1; SPF 3.951 and 3.427; MLFQ 2.477 and 2.014.
- SLO attainment within 5x, order 0, W2 / Poisson 1.5 C: FCFS 3.8% / 0.0%, FS 57.4% / 52.6%, Oracle 58.8% / 53.1%, DWS 3.7% / 0.0%, SPF 4.1% / 0.0%, MLFQ 4.4% / 0.0%.
- Against JH2's absolute means (same schedule and order): FS 0.969–1.017× and the Oracle 0.941–1.046×; FCFS 1.614–1.814×, DWS 1.649–1.849×, SPF 1.570 / 1.431×, MLFQ 1.662 / 1.744× (W2 / Poisson 1.5 C). FCFS's mean is 69.45–73.26 s on W2 and 48.35–50.28 s at Poisson 1.5 C (JH2: 40.46–45.39 and 26.71–29.37 s); FS's 19.05–21.19 and 14.48–15.22 s. The baselines lose the most of the three LLaDA models; BS1's block-synchronous capacities here: 0.68–0.75 × C.
- w over full-row time 0.96–0.97.
- Who pays (`m8/rerun/rs1_who_m21.txt`): order 0, W2, FCFS 59.8 / 64.2 / 67.7 / 71.9 / 84.0 s per quintile, FS 1.7 / 5.8 / 9.3 / 18.1 / 60.0 s. Over the orders and schedules, the longest quintile's mean under FS is 0.714–0.787× FCFS's, FS's P90 0.571–0.670× and its P99 1.120–1.237× FCFS's; 92–93% of FS's slowest 10% come from the two longest quintiles.
- Accuracy (`m8/rerun/rs1_acc_m21.txt`; BigCodeBench by job 3687092): pooled GSM8K / BigCodeBench FCFS 0.918 / 0.322, FS 0.911 / 0.327, the Oracle 0.919 / 0.327, DWS 0.915 / 0.324, SPF 0.924 / 0.351, MLFQ 0.926 / 0.350 (SPF and MLFQ: order 0 only). None of the 20 McNemar tests against FCFS is below p = 0.05. 6–8% of the texts equal FCFS's.

**J5b, J5 on the rerun's engine** (job 3675461, code `9b5b5eb` with `FI8=auto`, 2026-11-02 20:28 to 11-03 05:19 CST, without the policy log; reader `m8/sched/j5b_read.py` = J5's reader with (v2) against MX1's C, output `m8/sched/j5b_read_3675461.txt`; inputs `m8/mix/llada21_mix_fi8`). **Not in the paper** (user, 2026-11-03: "llada论文里用j5的数值，因为那样才是标准的0.5c、1.5c和2.0c"): the paper keeps J5's numbers (next block). Settings, policies and lanes as J5.
- Every request completed, with no server error (v1). The mix capacity at t = 0: 5.470 = 0.992 × MX1's C 5.513 (v2), within 3%.
- FCFS / policy of the mean (of the P90 in parentheses; intervals in the reader):

  | schedule | FS | SPF | DWS | MLFQ |
  |---|---|---|---|---|
  | W2 (setting 3) | **1.642** (0.859) | 1.390 (0.863) | 1.233 (0.902) | 0.978 (0.984) |
  | Poisson 1.5 C (setting 4) | **2.041** (0.868) | 1.817 (0.763) | 1.651 (0.823) | 0.988 (0.996) |
  | Poisson 2.0 C (setting 5) | **2.041** (0.978) | 1.550 (0.830) | 1.632 (0.938) | 0.994 (0.995) |

- Policy / FS of the mean: SPF 1.12–1.32, DWS 1.24–1.33, MLFQ 1.68–2.07.
- FCFS / FS of the P90: W2 0.859 [0.824, 0.899]; Poisson 1.5 C 0.868 [0.840, 0.905]; Poisson 2.0 C 0.978 [0.962, 0.999].
- Mean latency by class, FS against FCFS (W2 / Poisson 1.5 C / 2.0 C): short 30.7 / 38.8 / 53.8 against 122.0 / 251.6 / 346.1 s; long-context 105.1 / 179.0 / 249.2 against 124.9 / 257.7 / 355.0; long-output 223.6 / 368.8 / 463.2 against 217.3 / 377.6 / 465.4.
- SLO attainment at s = 5: FS 18.6 / 10.4 / 10.4% against FCFS 9.8 / 0.0 / 0.0%. w 0.77 / 0.83 (W2 / Poisson).
- Output tokens per policy against FCFS's on the same requests: −4.4% to +2.0%.

**J5** (job 3668581, `src_q73`, 2026-11-01 17:54 to 11-02 02:47 CST, without the policy log; reader `m8/sched/j5_read_3668581.txt`). Settings 3–5, the mixed workload (`data/mix/mix_eval.jsonl`, each row's own output cap; FA4 SplitKV from 4,096 positions, the host KV tier of 16,384 pages, KV-memory admission), one order: FCFS, SPF, FS, DWS (R = B_f = 128, the mix table) and MLFQ, each schedule's five policies on one GPU. Its rule: if every request completes (v1), these are the paper's mixed-workload results.
- Every request completed, with no server error (v1). The mix capacity at t = 0: 4.700 = 1.007 × C 4.668 (v2).
- Output tokens per policy against FCFS's on the same requests (checked 2026-11-03): −0.3% to +3.8%; FS +3.3 / +1.3 / +1.8%.
- FCFS / policy of the mean (of the P90 in parentheses; intervals in the reader):

  | schedule | FS | SPF | DWS | MLFQ |
  |---|---|---|---|---|
  | W2 (setting 3) | **1.694** (0.880) | 1.526 (0.930) | 1.211 (0.883) | 0.960 (0.959) |
  | Poisson 1.5 C (setting 4) | **2.100** (0.872) | 2.045 (0.794) | 1.609 (0.791) | 0.957 (0.954) |
  | Poisson 2.0 C (setting 5) | **2.214** (0.976) | 1.639 (0.802) | 1.531 (0.874) | 0.955 (0.956) |

- Policy / FS of the mean: SPF 1.110 and 1.351 on W2 and Poisson 2.0 C; at Poisson 1.5 C 1.027 [0.979, 1.077], not different. DWS 1.31–1.45, MLFQ 1.77–2.32. MLFQ is 4% slower than FCFS on all three.
- P90: FS's is above FCFS's on all three (FCFS / FS 0.872–0.976, every interval below 1).
- Mean latency by class, FS against FCFS (W2 / Poisson 1.5 C / 2.0 C):
  - short: 32.3 / 34.4 / 45.2 s against 137.6 / 232.8 / 322.9;
  - long-context: 114.3 / 159.7 / 212.9 against 140.0 / 232.1 / 322.2;
  - long-output: 251.6 / 338.4 / 408.5 against 245.1 / 355.9 / 444.7.
- SLO attainment at s = 2 / 5 / 10, FS against FCFS: W2 4.4 / 14.4 / 38.9% against 5.3 / 9.2 / 13.4%; Poisson 1.5 C 0.1 / 7.0 / 33.0% against 0 / 0 / 0%; Poisson 2.0 C 0.1 / 8.0 / 32.8% against 0 / 0 / 0%.
- The formula's w: 0.81 (W2), 0.86 (Poisson).

**JH2** (superseded by RS1 on 2026-11-05: its baselines ran with plans of two forwards, FCFS, SPF and MLFQ also at R = 1,024; job 3667366, `src_q73`, without the policy log; reader `m8/sched/jh2_read_m21.txt`). As LLaDA2.0's block; it replaces J1's W2.
- Every request completed, with no server error. GSM8K 0.894–0.942 per run; none more than 0.03 below FCFS.
- FCFS's t = 0 capacity 15.466 (order 0) and 15.115 (order 2) = 1.062 and 1.038 x C, beyond the 3% check: the loads were 4–6% lighter than their nominal multiples.
- FCFS / policy of the mean in orders 0 / 1 / 2:

  | schedule | FS | P90 of FS | Oracle | DWS | SPF (o0) | MLFQ (o0) |
  |---|---|---|---|---|---|---|
  | W2 (setting 1) | **2.076 / 2.068 / 2.093** | 1.119 / 1.082 / 1.062 | 2.532 / 2.446 / 2.492 | 1.822 / 1.775 / 1.805 | 0.844 | 1.426 |
  | Poisson 1.5 C (setting 2) | **1.860 / 1.898 / 1.847** | 0.938 / 0.858 / 0.998 | 2.256 / 2.346 / 2.145 | 1.616 / 1.732 / 1.674 | 0.770 | 1.597 |

- The gain rule holds on both schedules. At Poisson 1.5 C, FS's P90 is 0.86–1.00 of FCFS's, and every one of these intervals includes 1.
- FS takes 70% (W2) and 69% (Poisson 1.5 C) of the Oracle's gain in order 0.
- Baseline / FS of the mean: DWS 1.14–1.17 on W2 and 1.10–1.15 on Poisson 1.5 C, every interval above 1; SPF 2.46 and 2.42; MLFQ 1.46 and 1.17.
- SLO attainment within 5x, order 0, W2 / Poisson 1.5 C: FCFS 20.1% / 6.4%, FS 56.9% / 52.4%, Oracle 58.6% / 53.3%, DWS 50.2% / 47.6%.
- w over full-row time 0.97.

**DG1** (job 3667170, `src_q73`, 2026-11-01, 36 min; reader `m8/sched/dg1_read_3667170.txt`; rules (g0)–(g5) in `m8/sched/submit_dg1.sh`). Poisson 0.9 and 1.0 C, order 0, on two GPUs. GPU 0 ran with plan timers; GPU 1 repeated FCFS and FS-without-the-log.
- **(g3) the log:** FS / FS-without-the-log of the mean:

  | | Poisson 0.9 C | Poisson 1.0 C |
  |---|---|---|
  | GPU 0 | 1.034 [1.006, 1.064] | 1.144 [1.110, 1.182] |
  | GPU 1 | 1.077 [1.039, 1.115] | 1.077 [1.046, 1.110] |

- FCFS / arm of the mean:

  | arm | GPU 0, 0.9 C | GPU 0, 1.0 C | GPU 1, 0.9 C | GPU 1, 1.0 C |
  |---|---|---|---|---|
  | FS | 0.893 | 0.841 | 0.862 | 0.974 |
  | FS without the log | 0.924 | 0.962 | 0.929 / 0.947 (repeat) | 1.049 / 0.983 (repeat) |
  | A | 0.924 | 0.920 | — | — |
  | Oracle | 0.985 | 0.962 | — | — |

- **(g1) the run-to-run spread** on GPU 1: FCFS / FCFS-again 0.992 and 1.011; FS-nolog / FS-nolog-again 1.020 and 0.937 [0.911, 0.963].
- **(g4):** A trails as much as FS without the log, so the mask vector and blend are not the cause.
- **(g5):** the gap between plans is 0.49 ms (FCFS), 0.57 (FS), 0.51 (FS without the log), so host time is not on the critical path. FS runs more rows per plan (64.4 against 58.9): it holds more requests near saturation.
- Every request completed. The capacity check printed n / makespan (12.0 and 12.8 req/s), not capacity90, so it does not test C.
- **Decision** (written before the job): every later run goes without the policy log.

**J1** (job 3666314, `src_q73`, 2026-10-31 18:20–23:34; reader `m8/sched/j1_read_3666314_m21.txt`). FS, the Oracle and A wrote the policy log (see DG1); its W2 is superseded by JH2.
- Capacity: C 14.568 (P0's rebase); FCFS's t = 0 capacity 14.937 = 1.025 x C.
- FCFS / FS of the mean in orders 0 / 1 / 2:
  - **W2: 2.145 / 2.065 / 2.194** (P90 1.17 / 1.09 / 1.11). FS takes 74% of the Oracle's gain (order 0; Oracle 2.544).
  - W1: 1.253 / 1.322 / 1.234 (not a main setting).
- Light loads (debugging, DG1):
  - Azure code 0.999 / 0.961 / 0.948;
  - Poisson 0.9 C 0.883 / 0.961 / 0.883;
  - Poisson 0.95 C 0.962 / 0.913 / 1.022;
  - Poisson 1.0 C 0.875 / 0.956 / 0.954.

  At Poisson 0.9 C no request ever waited beyond the batch, so the order could not act. FS still held 4–16% more requests while the Oracle tied FCFS. The cause is being traced by DG1.
- Every request completed. GSM8K 0.887–0.954; two light-load runs fell more than 0.03 below FCFS's.

## LLaDA2.2-mini

**RS1, settings 1–2 against baselines without the two main ideas** (job 3686034, code `f502990` with `FI8=auto`, GPU 1, 2026-11-05 17:14–21:28 CST; as LLaDA2.0's RS1 block; reader -> `m8/rerun/rs1_read_m22.txt`, absolute latencies -> `m8/rerun/rs1_abs_m22.txt`). **These replace JH2 as LLaDA2.2-mini's settings 1–2 and their baselines** (the rule: (v1) holds).
- (v1) Every request completed, with no server error. GSM8K 0.896–0.933 per run; none more than 0.03 below FCFS's or FS's.
- (v2) The capacity reference (FCFS on FS's engine, 1,000 requests at t = 0): 22.088 = 0.997 × C (JH2's FCFS: 1.051 × C).
- FCFS / policy of the mean in orders 0 / 1 / 2:

  | schedule | FS | P90 of FS | Oracle | DWS | SPF (o0) | MLFQ (o0) |
  |---|---|---|---|---|---|---|
  | W2 (setting 1) | **3.054 / 3.021 / 2.904** | 1.549 / 1.430 / 1.450 | 3.658 / 3.415 / 3.364 | 1.570 / 1.605 / 1.620 | 0.914 | 1.268 |
  | Poisson 1.5 C (setting 2) | **2.953 / 3.095 / 2.963** | 1.405 / 1.451 / 1.395 | 3.244 / 3.701 / 3.350 | 1.589 / 1.630 / 1.656 | 0.953 | 1.422 |

- The gain rule holds on both schedules: every interval of the mean excludes 1. FS's P90 is 1.395–1.549× better than FCFS's, every interval above 1.
- FS takes 77% (W2) and 87% (Poisson 1.5 C) of the Oracle's gain in order 0.
- Baseline / FS of the mean: DWS 1.793–1.945 on W2 and 1.789–1.899 on Poisson 1.5 C, every interval above 1; SPF 3.343 and 3.100; MLFQ 2.409 and 2.076.
- SLO attainment within 5x, order 0, W2 / Poisson 1.5 C: FCFS 4.4% / 0.0%, FS 54.5% / 51.6%, Oracle 56.6% / 51.9%, DWS 4.0% / 0.2%, SPF 4.8% / 0.0%, MLFQ 4.3% / 0.0%.
- Against JH2's absolute means (same schedule and order): FS 0.957–1.029× and the Oracle 0.981–1.060×; FCFS 1.460–1.558×, DWS 1.468–1.673×, SPF 1.412 / 1.318×, MLFQ 1.588 / 1.585× (W2 / Poisson 1.5 C). FCFS's mean is 43.81–46.81 s on W2 and 29.41–34.29 s at Poisson 1.5 C (JH2: 28.89–31.90 and 18.87–22.48 s); FS's 14.34–16.04 and 9.96–11.08 s. The baselines lose more than on LLaDA2.0 (FCFS 1.166–1.307×); BS1's block-synchronous capacities are also lower here (0.67–0.70 × C against 0.70–0.78; `m8/bs/bs1_read_3685943.txt`).
- w over full-row time 0.95.
- Who pays (`m8/rerun/rs1_who_m22.txt`): order 0, W2, FCFS 37.7 / 39.0 / 44.2 / 45.0 / 53.2 s per quintile, FS 1.9 / 7.7 / 8.6 / 13.7 / 39.5 s. Over the orders and schedules, the longest quintile's mean under FS is 0.732–0.785× FCFS's, FS's P90 0.646–0.717× and its P99 1.124–1.292× FCFS's; 87–88% of FS's slowest 10% come from the two longest quintiles.
- Accuracy (`m8/rerun/rs1_acc_m22.txt`; BigCodeBench by job 3687092): pooled GSM8K / BigCodeBench FCFS 0.918 / 0.315, FS 0.914 / 0.322, the Oracle 0.918 / 0.313, DWS 0.915 / 0.318, SPF 0.919 / 0.349, MLFQ 0.922 / 0.348 (SPF and MLFQ: order 0 only). 1 of the 20 McNemar tests against FCFS is below p = 0.05, none below 0.05 / 20: FS's GSM8K on W2 (FCFS only 79, FS only 55, p 0.047). 7–8% of the texts equal FCFS's.

**JA1, agent sessions on the rerun engine** (job 3679952, code `9b5b5eb` with `FI8=auto`, v572-211, 2026-11-04 00:51–02:39 CST, without the policy log but for the two smoke runs; `m8/agent/ja1/submit_ja1.sh`; reader `m8/agent/ja1/ja1_read.py`, output `m8/agent/ja1/ja1_read_3679952.txt`; hidden tokens `ja1_hidden_3679952.txt`; diagnostics written after the job, `ja1_diag.py` -> `ja1_diag_3679952.txt`). OpenHands sessions on SWE-rebench replayed with the prefix cache, the host tier of 16,384 pages (20 GiB in E4M3) and memory admission at R = 1,024; the KV pool holds 35,822 pages of 64 positions (2.29 M positions). FS's inputs: AI1's agent profiles, MX1's δ, prefill and context costs (`m8/mix/llada22_mix_fi8`). Schedules: 64 and 128 sessions at t = 0 (`swe5_B64`, `swe5_B128`, one server for both) and 40 sessions with Poisson starts at 1.5 C_A (`swe5_L1.5`). JCT = a session's last round's end less its first round's arrival.
- (b1) holds: every round of every run completed (3,678 / 7,779 / 2,457 per schedule), no server error, no round aborted. (b6) holds: no run has a hidden-token round (0–33 rounds per run end at their limit, all with their text).
- (b5) C_A = 23.412 rounds / s (AI1's frozen engine: 15.738), 60.5 rounds per session, median session end 72.1 s.
- Session completion time (s), mean / P90; call-FCFS / order of the mean; the prefix cache's share of the prompt tokens:

  | order | B64 | B128 | L1.5 | call-FCFS / order (B64, B128, L1.5) | cache served (B64, B128, L1.5) |
  |---|---|---|---|---|---|
  | call-FCFS | 760.0 / 875.5 | 1752.5 / 2210.4 | 54.7 / 76.5 | 1 | 0.419, 0.264, 0.979 |
  | Continuum (program order) | 164.3 / 211.2 | 283.3 / 421.3 | 53.4 / 74.1 | 4.62, 6.19, 1.02 | 0.949, 0.952, 0.979 |
  | Autellix (PLAS) | 473.8 / 559.0 | 1543.9 / 1859.9 | — | 1.60, 1.14, — | 0.687, 0.396, — |
  | FS (no session rule) | 254.9 / 323.4 | 1148.3 / 1526.7 | 63.8 / 85.9 | 2.98, 1.53, 0.86 | 0.870, 0.551, 0.979 |
  | FS without the host tier | 134.4 / 161.6 | 252.4 / 327.7 | — | 5.66, 6.94, — | 0.977, 0.959, — |

- (b2) holds: Continuum / call-FCFS 0.216 / 0.162 of the mean and 0.241 / 0.191 of the P90 (B64 / B128).
- (b3) does **not** hold: FS / Continuum of the mean 1.551 (B64), 4.054 (B128), 1.196 (L1.5); of the P90 1.531, 3.624, 1.159. FS / PLAS of the mean 0.538 / 0.744.
- (b4) the host tier: FS without it also completes every round (no retraction, no abort); its mean JCT is 0.527 / 0.220 × FS's, at 21.91 / 22.89 rounds / s against 11.27 / 5.08 and a cache share of 0.977 / 0.959 against 0.870 / 0.551. It is 1.22 / 1.12× faster than Continuum, which keeps the host tier.
- (b5) per server over the bursts: retractions call-FCFS 8,298, Continuum 2,587, PLAS 7,556, FS 6,032, FS without the host tier 0; residents mean (max) 64.2 (128), 53.9 (128), 65.7 (128), 60.8 (127), 23.4 (127); plans held by memory admission 12,827, 3, 10,714, 7,339, 5. L1.5: 988–1,186 retractions, 7.9–10.8 residents on average, no plan held.
- Diagnostics (after the job): in the bursts, FS's rounds carry 3,897 / 13,221 uncached prompt tokens on average, against Continuum's 1,545 / 1,422, FS without the host tier's 692 / 1,191, call-FCFS's 17,462 / 21,709 and PLAS's 9,415 / 17,753. FS's plans hold 6.2 rows on average and 99% carry a prefill (Continuum 26.4 rows, 87%; without the host tier 15.8, 77%; call-FCFS 3.7; PLAS 4.5). At L1.5 every order's rounds carry 607 uncached tokens, but FS's take 0.95 s to serve against 0.75–0.76 s, with 7.9 rows per plan against 10.1–10.8.
- Decision (written before the job): (b1) holds, so these results replace AG5's in the paper; (b3) fails, so the paper cannot state that the formula orders agent rounds as the session order does. The paper's agent text waits for the user (2026-11-04).

**JX1, residency on the rerun engine** (job 3679727, GPU 1; as LLaDA2.0-mini's JX1 block, inputs `m8/short/llada22_c2kfv`, order 0). **The paper's residency ablation** ((v1)–(v3) hold; at most 1 request per run with hidden tokens).
- FS at R = 1,024 / arm at R = 128 of the mean, W2 / Poisson 1.5 C (P99): FCFS 0.495 / 0.457 (1.354 / 1.426), A 0.773 / 0.762 (0.974 / 1.006), + mask vector 0.780 / 0.737 (0.992 / 1.008), FS 0.760 / 0.730 (0.986 / 0.969). FS at R = 1,024: 14.56 / 9.57 s.
- (a2) holds: FS(R 128) / FS(R 1,024) of the mean 1.317 / 1.370. At R = 128, FS is 1.7 / 4.2% slower than A; at R = 1,024, JH2's ladder (order 0) has FS 1.05× faster than A in the geometric mean.

**J5b, J5 on the rerun's engine** (job 3675461, code `9b5b5eb` with `FI8=auto`, 2026-11-02 20:28 to 11-03 05:19 CST, without the policy log; reader `m8/sched/j5b_read.py` = J5's reader with (v2) against MX1's C, output `m8/sched/j5b_read_3675461.txt`; inputs `m8/mix/llada22_mix_fi8`). **Not in the paper** (user, 2026-11-03: "llada论文里用j5的数值，因为那样才是标准的0.5c、1.5c和2.0c"): the paper keeps J5's numbers (next block). Settings, policies and lanes as J5.
- Every request completed, with no server error (v1). The mix capacity at t = 0: 7.333 = 1.033 × MX1's C 7.101 (v2): more than 3% above C, so the loads moved: W2 at 0.48 C, Poisson at 1.45 C and 1.94 C.
- FCFS / policy of the mean (of the P90 in parentheses; intervals in the reader):

  | schedule | FS | SPF | DWS | MLFQ |
  |---|---|---|---|---|
  | W2 (setting 3) | **1.947** (1.076) | 1.849 (1.110) | 1.141 (0.854) | 0.992 (0.994) |
  | Poisson 1.5 C (setting 4) | **2.486** (0.947) | 2.632 (0.996) | 1.266 (0.744) | 1.021 (1.013) |
  | Poisson 2.0 C (setting 5) | **2.457** (1.036) | 2.000 (0.963) | 1.219 (0.885) | 0.995 (0.995) |

- Policy / FS of the mean: SPF 0.94–1.23, DWS 1.71–2.02, MLFQ 1.96–2.47.
- FCFS / FS of the P90: W2 1.076 [1.012, 1.139]; Poisson 1.5 C 0.947 [0.899, 1.000]; Poisson 2.0 C 1.036 [1.013, 1.070].
- Mean latency by class, FS against FCFS (W2 / Poisson 1.5 C / 2.0 C): short 12.4 / 11.1 / 15.0 against 97.2 / 198.6 / 273.4 s; long-context 88.6 / 157.2 / 216.0 against 97.1 / 200.9 / 277.9; long-output 70.6 / 60.1 / 99.9 against 125.8 / 238.0 / 315.7.
- SLO attainment at s = 5: FS 20.8 / 9.6 / 8.1% against FCFS 10.2 / 0.2 / 0.1%. w 0.72 / 0.64 (W2 / Poisson).
- Output tokens per policy against FCFS's on the same requests: −15.6% (FS, Poisson 2.0 C) to +3.4%.

**J5** (job 3668581, `src_q73`, 2026-11-01 17:54 to 11-02 02:47 CST, without the policy log; reader `m8/sched/j5_read_3668581.txt`). Settings 3–5, the mixed workload (`data/mix/mix_eval.jsonl`, each row's own output cap; FA4 SplitKV from 4,096 positions, the host KV tier of 16,384 pages, KV-memory admission), one order: FCFS, SPF, FS, DWS (R = B_f = 128, the mix table) and MLFQ, each schedule's five policies on one GPU. Its rule: if every request completes (v1), these are the paper's mixed-workload results.
- Every request completed, with no server error (v1). The mix capacity at t = 0: 6.205 = 1.027 × C 6.04 (v2).
- Output tokens per policy against FCFS's on the same requests (checked 2026-11-03): −6.9% to +7.5%; FS −6.9 / +7.5 / +0.4% (runs to the cap of 16,384: FCFS 22 / 30 / 33, FS 18 / 45 / 34).
- FCFS / policy of the mean (of the P90 in parentheses; intervals in the reader):

  | schedule | FS | SPF | DWS | MLFQ |
  |---|---|---|---|---|
  | W2 (setting 3) | **2.365** (1.264) | 2.079 (1.214) | 1.147 (0.880) | 1.065 (1.053) |
  | Poisson 1.5 C (setting 4) | **2.853** (1.082) | 3.017 (1.121) | 1.258 (0.759) | 1.011 (1.012) |
  | Poisson 2.0 C (setting 5) | **2.700** (1.069) | 2.452 (1.046) | 1.237 (0.906) | 1.006 (1.007) |

- Policy / FS of the mean: SPF 1.137 (W2), 0.946 [0.935, 0.957] (Poisson 1.5 C: SPF 5% better), 1.101 (Poisson 2.0 C); DWS 2.06–2.27; MLFQ 2.22–2.82.
- P90: FS's is below FCFS's on all three (FCFS / FS 1.069–1.264).
- Mean latency by class, FS against FCFS (W2 / Poisson 1.5 C / 2.0 C):
  - short: 10.9 / 11.4 / 14.0 s against 115.5 / 225.3 / 314.5;
  - long-context: 89.3 / 154.4 / 229.5 against 115.7 / 227.8 / 319.7;
  - long-output: 62.9 / 61.8 / 96.0 against 150.7 / 270.7 / 362.1.
- SLO attainment at s = 2 / 5 / 10, FS against FCFS: W2 7.0 / 19.4 / 47.8% against 5.6 / 8.7 / 13.3%; Poisson 1.5 C 0.2 / 8.5 / 39.4% against 0.0 / 0.0 / 0.5%; Poisson 2.0 C 0.1 / 5.8 / 36.2% against 0.0 / 0.1 / 0.4%.
- The formula's w: 0.71 (W2), 0.64 (Poisson).

**JH2** (superseded by RS1 on 2026-11-05: its baselines ran with plans of two forwards, FCFS, SPF and MLFQ also at R = 1,024; job 3667366, `src_q73`, without the policy log; reader `m8/sched/jh2_read_m22.txt`). As LLaDA2.0's block, plus the ladder's A and M in order 0; it replaces J1's W2.
- Every request completed, with no server error.
- GSM8K 0.889–0.949 per run. Two runs fall more than 0.03 below FCFS, both at Poisson 1.5 C in order 0: FS 0.911 and A 0.913, against FCFS's 0.949 (415 questions). At Poisson 1.5 C, FS is below FCFS in all three orders (by 0.038, 0.017 and 0.028); on W2 it is 0.009–0.010 above. The other two models show no such pattern: FS minus FCFS is −0.029 to +0.014 over their twelve runs. The evaluation runs the fast numerics mode, so texts change with the batch. Not yet traced.
- FCFS's t = 0 capacity 23.292 = 1.051 x C, beyond the 3% check: the loads were about 5% lighter than their nominal multiples.
- FCFS / policy of the mean in orders 0 / 1 / 2:

  | schedule | FS | P90 of FS | Oracle | DWS | SPF (o0) | MLFQ (o0) |
  |---|---|---|---|---|---|---|
  | W2 (setting 1) | **2.016 / 1.968 / 2.024** | 1.142 / 1.043 / 1.090 | 2.365 / 2.382 / 2.395 | 1.669 / 1.739 / 1.628 | 0.851 | 1.328 |
  | Poisson 1.5 C (setting 2) | **1.949 / 2.026 / 1.976** | 0.966 / 0.913 / 0.919 | 2.206 / 2.392 / 2.238 | 1.706 / 1.687 / 1.750 | 0.806 | 1.447 |

- The gain rule holds on both schedules. At Poisson 1.5 C, FS's P90 is 0.91–0.97 of FCFS's, and every one of these intervals includes 1.
- FS takes 74% (W2) and 79% (Poisson 1.5 C) of the Oracle's gain in order 0.
- Baseline / FS of the mean: DWS 1.13–1.24 on W2 and 1.13–1.20 on Poisson 1.5 C, every interval above 1; SPF 2.37 and 2.42; MLFQ 1.52 and 1.35.
- SLO attainment within 5x, order 0, W2 / Poisson 1.5 C: FCFS 17.9% / 4.1%, FS 54.3% / 49.7%, Oracle 55.7% / 53.7%, DWS 44.2% / 47.6%.
- The ladder, order 0, geometric mean of FCFS / rung over the two schedules: A 1.891, M 1.901, FS 1.982, Oracle 2.284. The mask vector lowers the mean on one of the two schedules (geo 1.005); the blend lowers it on both (geo 1.043). The reader's pass rule (4 of 6 schedules) was written for six schedules and cannot pass with two.
- w over full-row time 0.95.

**J1** (job 3666314; reader `m8/sched/j1_read_3666314_m22.txt`; with the policy log, so its W2 is superseded by JH2).
- Capacity: C 22.160; FCFS's t = 0 capacity 23.147 = 1.045 x C, so the loads moved about 4% lighter.
- FCFS / FS of the mean in orders 0 / 1 / 2:
  - **W2: 1.988 / 2.072 / 2.063** (P90 1.13 / 1.08 / 1.12). FS takes 81% of the Oracle's gain (order 0; Oracle 2.224).
  - W1: 1.219 / 1.406 / 1.372.
- Light loads: Azure code 0.927–0.963; Poisson 0.9 C 0.804–0.893; Poisson 0.95 C 0.797–1.081; Poisson 1.0 C 0.953–1.131. In order 0, A, M and the Oracle also trail FCFS at Poisson 0.9–0.95 C.
- The ladder, order 0 (geometric mean over the six schedules): A 1.082, M 1.069, FS 1.073, Oracle 1.157.
- Every request completed. GSM8K 0.884–0.942.

## Diffusion-Gemma 26B-A4B

**RS2, settings 1–2 against baselines without the two main ideas** (job 3686037, code `f502990` with `FI8=auto GFULL8=1` and GS1's inputs (C 6.059), 2026-11-05 22:06 to 11-06 01:38 CST (3:32 of 5:07): GPU 0 the capacity reference, order 0, SPF and MLFQ; GPU 1 the capacity reference and orders 1–2; `m8/rerun/submit_rs2.sh`, rules written before the job; reader `m8/sched/sched_read.py main --model g` -> `m8/rerun/rs2_read_g.txt`, absolute latencies against J3c `m8/rerun/rs2_abs_g.txt`, full-precision ratios `m8/rerun/rs2_full_g.txt`; user, 2026-11-05: "五个模型全部重跑"). FS and the Oracle as in J3c (R = 128, plans of two forwards); FCFS and DWS block-synchronous at R = B_f = 32; SPF and MLFQ block-synchronous at R = 128; `CONFIG.md` 2.1. **These replace J3c as Diffusion-Gemma's settings 1–2 and their baselines** (the rule: (v1) holds).
- (v1) Every request completed, with no server error; pretest 80 passed. GSM8K 0.929–0.975 per run; none more than 0.03 below FCFS's or FS's.
- (v2) The capacity references (FCFS on FS's engine, 1,000 requests at t = 0): 5.956 (GPU 0) and 6.111 (GPU 1) = 0.983 and 1.009 × GS1's C 6.059, within 3%. The reader prints them against FV6's 5.899 (1.010 and 1.036) and flags the second as "loads moved".
- FCFS / policy of the mean in orders 0 / 1 / 2:

  | schedule | FS | P90 of FS | Oracle | DWS | SPF (o0) | MLFQ (o0) |
  |---|---|---|---|---|---|---|
  | W2 (setting 1) | **4.103 / 3.961 / 3.718** | 1.854 / 1.761 / 1.703 | 5.140 / 4.973 / 4.842 | 1.781 / 1.737 / 1.712 | 1.265 | 1.404 |
  | Poisson 1.5 C (setting 2) | **3.926 / 3.939 / 3.643** | 1.668 / 1.763 / 1.676 | 4.731 / 4.763 / 4.514 | 1.811 / 1.905 / 1.755 | 1.176 | 1.320 |

- The gain rule holds on both schedules (geometric means 3.924 and 3.833): every interval of the mean excludes 1. FS's P90 is 1.703–1.854× better than FCFS's on W2 and 1.668–1.763× at Poisson 1.5 C, every interval above 1.
- FS takes 75% (W2) and 78% (Poisson 1.5 C) of the Oracle's gain in order 0.
- Baseline / FS of the mean: DWS 2.172–2.304 on W2 and 2.068–2.168 at Poisson 1.5 C, every interval above 1; SPF 3.243 and 3.338; MLFQ 2.922 and 2.974.
- SLO attainment within 10× the light load's per-block latency (reference `g`, as the paper), order 0, W2 / Poisson 1.5 C: FCFS 2.8% / 0%, FS 54.5% / 52.1%, Oracle 61.3% / 57.4%, DWS 9.3% / 4.4%, SPF 5.4% / 0%, MLFQ 5.0% / 0%. With the current engine's reference `gf`: FS 49.7% / 45.2%, FCFS 2.8% / 0%.
- Against J3c's absolute means (same schedule and order): FS 0.982–1.018× and the Oracle 0.993–1.053×; FCFS 1.929–2.363×, DWS 2.031–2.242×, SPF 1.514 / 1.513×, MLFQ 1.602 / 1.521× (W2 / Poisson 1.5 C). FCFS's mean is 195.69–205.23 s on W2 and 72.43–77.19 s at Poisson 1.5 C (J3c: 83.16–93.15 and 35.13–40.03 s); FS's 47.90–55.19 and 18.44–19.88 s. The ratios rise because the baselines lost the two ideas; FS runs as before.
- w over full-row time 0.98.
- Who pays (`m8/rerun/who_pays.py` -> `m8/rerun/rs2_who_g.txt`; output-length quintiles of FCFS's requests): order 0, W2, mean latency per quintile FCFS 196.8 / 184.3 / 202.7 / 202.2 / 196.6 s, FS 26.1 / 19.0 / 19.0 / 43.2 / 131.9 s, DWS 46.1 / 43.2 / 67.6 / 126.9 / 267.4 s (Poisson 1.5 C: FCFS 76.4 / 78.8 / 75.5 / 77.1 / 78.2, FS 4.6 / 5.2 / 10.2 / 16.6 / 61.6 s). Over the orders and schedules, the longest quintile's mean under FS is 0.671–0.788× FCFS's (J3c, order 0: 1.486× on W2, 1.314× at Poisson 1.5 C), FS's P90 0.539–0.600× and its P99 0.902–1.117× FCFS's; 82% (W2) and 90% (Poisson 1.5 C) of FS's slowest 10% come from the two longest quintiles (order 0).
- Accuracy (`m8/sched/acc_table.py` -> `m8/rerun/rs2_acc_g.txt`; BigCodeBench graded by job 3687264 on spr, 2026-11-06 01:40–02:04): pooled over every run of a policy (SPF and MLFQ: order 0 only), GSM8K / BigCodeBench FCFS 0.953 / 0.427, FS 0.958 / 0.431, the Oracle 0.954 / 0.425, DWS 0.954 / 0.424, SPF 0.950 / 0.448, MLFQ 0.950 / 0.445. 1 of the 20 McNemar tests against FCFS is below p = 0.05, none below 0.05 / 20: DWS's BigCodeBench at Poisson 1.5 C (FCFS only 41, DWS only 19, p 0.0062; J3c's same test went the other way, FCFS only 17, DWS only 38). 5–8% of the texts equal FCFS's. RS2's FS and Oracle runs carry J3c's tags (same engine and flags), so 3687264 rewrote their grade files in `m8/acc/bcb`; J3c's twelve are in `m8/acc/bcb/j3c_before_rs2_1106/`.

**J6gb, settings 3–5 (the mixed workload) on the rerun engine** (job 3679461, code `9b5b5eb` with `READY`'s variables, `FI8=auto GFULL8=1 GWIN=1 KVBUDGET=1088 CAPBS=1..32`, and MG1b's inputs, 2026-11-03 17:58–21:57 CST, without the policy log, one order; reader `m8/mixgn/j6b_read.py g`, output `m8/mixgn/j6gb_read_3679461.txt`). FCFS, SPF, FS (the complete formula), DWS (R = B_f = 32, the table of spr job 3678847) and MLFQ; GPU 0 ran W2, GPU 1 Poisson 1.5 C and 2.0 C. **These are the paper's Diffusion-Gemma mixed results** (the rule in `submit_j6b.sh`: (v1) holds).
- (v1) Every request completed with no server error, except the prompts longer than the window after Gemma's tokenizer: 13 of W2's 3,309 and 11 of each Poisson schedule's 2,500, the same requests under every policy, refused and left out (the user's "按拒绝处理").
- Hidden output tokens (`m8/mixgn/hidden_tokens.py`): at most 1 request per run; 1% of the output tokens are not in the text (DWS at Poisson 2.0 C: 2%). Output tokens per policy are within 2.4% of FCFS's on the same requests, so there is no shift like Nemotron's.
- FCFS / policy of the mean (P90 in parentheses):

  | schedule | FS | SPF | DWS | MLFQ | SLO met (s = 5): FCFS → FS |
  |---|---|---|---|---|---|
  | W2 (setting 3) | **1.723** [1.619, 1.844] (0.955 [0.887, 1.022]) | 1.888 (1.079) | 1.123 (0.882) | 0.993 (0.997) | 8.6 → 8.7% |
  | Poisson 1.5 C (setting 4) | **2.177** [2.001, 2.372] (0.766 [0.711, 0.857]) | 1.971 (0.723) | 1.251 (0.742) | 0.989 (0.986) | 0.0 → 0.0% |
  | Poisson 2.0 C (setting 5) | **2.067** [1.932, 2.216] (0.931 [0.885, 0.978]) | 2.094 (0.966) | 1.225 (0.893) | 1.018 (1.020) | 0.0 → 0.0% |

- Policy / FS of the mean: SPF 0.913 [0.883, 0.944] in W2 (SPF faster), 1.104 [1.059, 1.152] at 1.5 C and 0.987 [0.949, 1.027] at 2.0 C (no clear difference); DWS 1.535–1.741; MLFQ 1.735–2.200.
- Mean latency per class, FCFS → FS (W2 / 1.5 C / 2.0 C): short 242 → 32 s, 245 → 13.5 s, 348 → 29 s (7.6–18x); long contexts 229 → 243 s (6% longer), 243 → 226 s, 345 → 311 s; long outputs 231 → 158 s, 251 → 86 s, 350 → 218 s (1.47–2.9x). SPF serves the short requests in 9.7–11.1 s and the long contexts in 262–362 s.
- At s = 5 no policy meets more than 1% under Poisson arrivals (DWS 0.8% and 0.9%). w 0.90 (W2), 0.88 (Poisson).

**J3c, settings 1–2 on the rerun engine** (superseded by RS2 on 2026-11-06: its baselines ran with plans of two forwards, FCFS, SPF and MLFQ also at R = 128; job 3677307, code `9b5b5eb` with `FI8=auto GFULL8=1` and GS1's inputs, 2026-11-03 11:10–14:39 CST, without the policy log; reader `m8/sched/sched_read.py main --model g`, output `m8/sched/j3c_read_3677307.txt`). J3b's design: FCFS, FS, the Oracle and DWS in three orders; SPF, MLFQ and the ladder's A and M in order 0.
- Every request completed, with no server error; GSM8K 0.928–0.965 per run, none more than 0.03 below FCFS (v1). FCFS's capacity at t = 0: 6.044 and 6.064 req/s = 0.998 and 1.001 × GS1's C 6.059 (the reader prints them against FV6's 5.899) (v2).
- FCFS / policy of the mean, orders 0 / 1 / 2 (P90 of FS in parentheses):

  | schedule | FS | Oracle | DWS |
  |---|---|---|---|
  | W2 (setting 1) | **1.768 / 1.712 / 1.691** (0.990 / 0.931 / 0.928) | 2.289 / 2.193 / 2.247 | 1.689 / 1.682 / 1.670 |
  | Poisson 1.5 C (setting 2) | **2.044 / 1.935 / 1.796** (0.799 / 0.863 / 0.793) | 2.436 / 2.414 / 2.225 | 1.970 / 1.911 / 1.752 |

- The gain rule holds on both schedules (geometric means 1.723 and 1.922). FS's share of the Oracle's gain (order 0): 60% (W2), 73% (Poisson 1.5 C).
- DWS / FS 1.012–1.046, every interval but W2's order 0 including 1: no clear difference, as in J3b. SPF / FS 2.18 and 2.22, MLFQ / FS 1.86 and 1.96 (order 0); FCFS / SPF 0.81 and 0.92, FCFS / MLFQ 0.95 and 1.04.
- Ladder (order 0, geometric means over the two schedules): A 1.793, M 1.871, FS 1.901, Oracle 2.362; neither step passes the 4-of-6 rule with two schedules.
- w 0.97–0.98. Output tokens per policy against FCFS's on the same requests: within ±1% for FS, the Oracle and DWS (no shift like Nemotron's mix).
- **The paper's Diffusion-Gemma short numbers since 2026-11-04** (user: "换成 J3c"; sources.md S96), in place of J3b's. Worst P99 ratios of the ladder (sched_read.compare, order 0): A 0.481, M 0.494, FS 0.501, Oracle 0.515. Longest output quintile, order 0, FCFS -> FS: W2 87.9 -> 130.6 s (+48.6%), Poisson 1.5 C 46.0 -> 60.4 s (+31.4%); J3b's: +45.1% / +34.7%. Kendall tau(prompt, output) +0.041 (FCFS, order 0, Poisson 1.5 C; J3b +0.048); 2.00 canvases per request. (`m8/sched/explain_jh2_j3b_a.py` sections 1–2 with Gemma's run = J3c.) BigCodeBench of J3c's runs: graded by job 3681923 (skx-dev, 13:46–14:06; 3681539 on spr cancelled while pending); the accuracy section above has J3c's table (pooled FS 0.429 against FCFS 0.425; McNemar 1 of 28 at p < 0.05, DWS's BigCodeBench at 1.5 C).

**MG1b, the mix inputs on the new engine** (job 3675514, code `9b5b5eb` with `READY`'s variables, 2026-11-03 05:20–05:44 CST; reader `m8/mixgn/mn1_read.py`, output `m8/mixgn/mg1b_read_3675514.txt`). **Gate: (g4) holds once the window refusals are left out (the user's decision below); (g1) fails.** The user released (g1) (2026-11-03, "放心吧"); DWS's mix table came from spr job 3678847; J6gb ran on both (above).
- Profiles `profile_gemma_mix{,_mask}.npz` from 1,198 of the 1,200 calibration requests; mask layer 28.
- Window refusals: 5 of the 1,000 capacity requests and 2 of the 1,200 calibration requests have 30,809–31,000 prompt tokens by the dataset's count but 32,427–33,193 after Gemma's tokenizer and chat template, so the engine refused them (longer than the window of 32,768, or no room for a block of 256). The rebase step stopped on them. User, 2026-11-03 ("按拒绝处理"): they stay refused under every policy and are left out, as Nemotron's one refusal per schedule in J6nb. The rebase ran again on the login node (`m8/mixgn/mixgn_step2.sh` with `SKIPREFUSED=1`, `m8/short/capacity90.py --skip-window-refusals`; log `m8/mixgn/mg1b_rebase_login_1103.log`; the refused list `m8/mix/gemma_mix/refused_window.txt`).
- Inputs (`m8/mix/gemma_mix`, `_heavy`): **C 2.451 req/s** (896 / t90 365.6 s over the 995 served); δ 11.205 ms; W2 3,309 requests over 45 min, Poisson 1.5 C and 2.0 C 2,500 each; prefill and context costs from GS1 (`gemma_c2k_fi8`: 0.017943, 0.000463; 0.11857). The step had taken the old engine's `gemma_c2k_q84` (0.020416, 0.000808; 0.20680); fixed in `mixgn_step2.sh` before the rebase ran again.
- (g1) fails: the stress check (160 at t = 0 on 160 pages) completed 160 / 160 with no server error but without a retraction (at most 28 residents, 334 held plans), so the host tier was not exercised.
- (g2) the mix engine's capacity on the short workload: 6.071 req/s = 1.029 × FV6's C 5.899. (g3) texts one at a time with the memory path off and on: 3 / 30 short and 14 / 40 long texts equal.

**GS1, the short workload's inputs on the rerun engine** (job 3675152, code `9b5b5eb`, 2026-11-02 19:54–20:28; `m8/short/gemma_c2k_fi8{,_heavy}`, `m5/profiles/profile_gemma_c2k_fi8{,_mask}.npz`, `m5/oracle/oracle_gemma_c2k_fi8.json`; J3c runs on them). J3b's served engine with the new kernels (`FI8=auto GFULL8=1`).
- C 6.059 req/s (1.027 × FV6's 5.899); δ 5.687 ms (IN1: 5.896).
- Heavy schedules: W2 3,874 requests, Poisson 1.5 C and 2.0 C 1,000 each.
- Whole-prompt prefill cost 0.017943 ms a token + 0.000463 ms a token per thousand tokens of context (38 prompts of 8–31K tokens, R² 0.968); context cost 0.11857.
- Mask vector: best layer 27, τ 0.732 (the old engine's 0.735). Oracle table: 5,845 requests, 11,838 blocks.
- Light load (Poisson 0.2 C, 600 requests, FCFS): 600 / 600, no server error; SLO reference 0.2773 s per output block (`slo_ref.json` "gf"; the old engine's 0.3047).
- DWS's table: CPU job 3675518 (icx), submitted by `gs1_dws_watch.sh` at 20:29.

**JX1, past saturation on the rerun engine** (job 3679727, GPU 1, 2026-11-04 00:11–00:31 CST; J3c's engine `9b5b5eb` with `FI8=auto GFULL8=1` on GS1's inputs `m8/short/gemma_c2k_fi8`, C 6.059; Poisson 1.1, 1.2 and 1.3 C = seed 302's draw at C with its times divided by k, `m8/short/gemma_c2k_fi8_hl`, 1,000 requests each; reader as LLaDA2.0-mini's JX1 block). FCFS and FS, order 0. Not in the paper (the rule: result.md only). (v1) and (v3) hold: no request with hidden tokens.
- FCFS / FS (paired 95% intervals), the longest wait for a first block and the SLO at s = 10:

  | schedule | mean | P90 | P99 | longest wait, FCFS / FS | SLO s = 10, FCFS / FS |
  |---|---|---|---|---|---|
  | Poisson 1.1 C | **1.745** [1.552, 1.974] | 1.245 [1.110, 1.447] | 0.283 | 26.1 / 140.3 s | 1.6 / 54.1% |
  | Poisson 1.2 C | **1.860** [1.647, 2.112] | 1.263 [0.981, 1.630] | 0.344 | 36.4 / 137.8 s | 0.9 / 53.3% |
  | Poisson 1.3 C | **1.908** [1.700, 2.153] | 0.837 [0.669, 1.164] | 0.404 | 45.0 / 140.1 s | 0.1 / 51.1% |

- Mean latency: FCFS 18.1 / 23.9 / 29.8 s, FS 10.4 / 12.8 / 15.6 s. FS's P99 is 2.5–3.5× FCFS's (119–125 against 34–51 s).

**GW2b, the mix engine on the new kernels** (job 3674921, code `9b5b5eb`, 2026-11-02 17:12–17:36; `m8/gemma_engine/gw2b_read_3674921.txt`; **adopted**: `READY` = `9b5b5eb FI8=auto GFULL8=1 GWIN=1 KVBUDGET=1088 CAPBS=1..32`, which MG1b and J6gb run). Both arms on the new kernels (`FI8=auto GFULL8=1`). C = one pool of 1,088 pages and the served graph buckets; W = window pages, the host tier, the KV budget of 1,088 pages and decode graphs at every row count.
- Capacity90 on one GPU, 1,000 at t = 0, in the order C, W, W, C: C 5.984 and 6.121, W 6.032 and 6.013 req/s, **W / C 0.995** (rule: at least 0.98).
- GSM8K 1,219: 0.9516 in both arms.
- One request at a time, C against W: 3 of 30 short and 15 of 40 long texts equal (reported, not a rule). W's differing long texts are coherent answers to the same code (median similarity 0.92).
- W ran the 40 long prompts (to 31K tokens) and the stress check: 64 / 64 on 160 scheduler pages with 4 retractions, 173 pages written to the host and 35 loaded back.
- W captured 32 decode graphs, with no fallback. No server error in any run.

**FK1** (dev job 3673846, code `ac3aca9`, 2026-11-02; `m8/fi8/fk1/fk1_read_run_1417.txt`; dev_note 50 M3–M4; **not adopted**). A = the served engine (sliding layers on FlashInfer, full layers on attn512's BF16 products), B = the sliding layers on the adapted SM120 FP8 FMHA and the full layers on attn512's E4M3 products (`FI8=1 GFULL8=1`).
- Short workload (500 at t = 0): A 5.617 and 5.651, B 5.861 and 5.992 req/s, **B / A 1.052**. GSM8K 0.9508 against 0.9541.

**J3b** (job 3667402, `src_q88`, 2026-11-01 06:25–09:56 CST, without the policy log; reader `m8/sched/j3b_read.txt`). Settings 1–2: FCFS, FS, the Oracle and DWS in three orders; SPF, MLFQ and the ladder's A and M in order 0.
- Every request completed, with no server error. GSM8K 0.924–0.962 per run; none more than 0.03 below FCFS.
- FCFS's t = 0 capacity 5.821 and 5.812 = 0.987 and 0.985 x C.
- FCFS / policy of the mean in orders 0 / 1 / 2:

  | schedule | FS | P90 of FS | Oracle | DWS | SPF (o0) | MLFQ (o0) |
  |---|---|---|---|---|---|---|
  | W2 (setting 1) | **1.794 / 1.784 / 1.680** | 0.989 / 0.984 / 0.938 | 2.232 / 2.201 / 2.183 | 1.654 / 1.744 / 1.617 | 0.824 | 0.967 |
  | Poisson 1.5 C (setting 2) | **1.998 / 1.917 / 1.774** | 0.827 / 0.847 / 0.787 | 2.451 / 2.441 / 2.230 | 1.954 / 1.806 / 1.757 | 0.876 | 1.014 |

- The gain rule holds on both schedules. At Poisson 1.5 C, FCFS / FS of the P90 is 0.79–0.85 (FS's P90 is 1.18–1.27x FCFS's), and every one of these intervals excludes 1 (DWS: 0.74–0.78).
- FS takes 64% (W2) and 69% (Poisson 1.5 C) of the Oracle's gain in order 0.
- Baseline / FS of the mean:
  - DWS 1.084 [1.039, 1.133], 1.023 and 1.039 on W2, and 1.023, 1.061 and 1.010 on Poisson 1.5 C. Only W2's order 0 excludes 1, so the gain rule finds no clear difference between FS and DWS on this model.
  - SPF 2.18 and 2.28; MLFQ 1.86 and 1.97.
- SLO attainment within 10x the light load's per-block latency (within 5x every policy stays below 20%), order 0, W2 / Poisson 1.5 C: FCFS 17.2% / 0.0%, FS 54.2% / 50.7%, Oracle 60.2% / 57.2%, DWS 49.9% / 53.4%.
- The ladder, order 0, geometric mean over the two schedules: A 1.809, M 1.875, FS 1.893, Oracle 2.339. The mask vector and the blend each lower the mean on both schedules (geo 1.037 and 1.010).
- w over full-row time 0.98.

**P0 pilot** (job 3665880, `src_q88`, order 0; with the policy log, so its W2 is superseded by J3b). FS is the complete formula with retraction by priority.
- W2: FCFS / FS 1.776 [1.672, 1.894], P90 0.996.
- Poisson 1.0 C: FCFS / FS 1.379 [1.262, 1.506], P90 1.110.
- Every request completed. Light-load reference: 0.305 s per output block.

**Engine** (`CONFIG.md` §1.4).
- C 5.899 req/s: the mean of FV6's two bursts (job 3664781), 5.932 and 5.865. GL1 (job 3665722) measured 5.880 on `src_q87`.
- At vLLM's numerics (`SCTOPK=0`) C is 5.100.
- GSM8K 1,219: 0.9541 (top-64 self-conditioning), 0.9500 (whole vocabulary).
- Long prompts complete since `src_q87`: GL1 ran 40 of 40, both one at a time and eight at a time.

## Nemotron-Labs-Diffusion-14B

**RS3, settings 1–2 against baselines without the two main ideas, at moved loads** (job 3686861, code `f502990` with `FI8=auto` and `nemotron_c4k_q86`'s inputs (C 1.056, measured on `src_q86`), 2026-11-06 01:38–09:37 CST (7:59 of 10:07; GPU 1 done 07:49): GPU 0 the capacity reference, W2 orders 0–1, SPF and MLFQ on W2; GPU 1 the capacity reference, W2 order 2, Poisson orders 0–2, SPF and MLFQ on Poisson; `m8/rerun/submit_rs3.sh`, rules written before the job; reads `m8/rerun/rs3_read_n.txt`, `rs3_abs_n.txt` (against J4b), `rs3_full_n.txt`, `rs3_who_n.txt`, `rs3_hidden_n.txt`; read 2026-11-06 after the previous session ended).
- (v1) PASS: every request completed, with no server error. Hidden-token runaways 0–3 a run of 600–1,426, in every policy (FA4's level, NF1: 0 / 3 / 3). GSM8K 0.897–0.948 per run; none more than 0.03 below FCFS's; two more than 0.03 below FS's (DWS order 0 at Poisson 0.897 against 0.934, MLFQ order 0 on W2 0.897 against 0.930; single GSM8K-200 runs scatter about ±0.03).
- (v2) **The loads moved:** the capacity references (FCFS on FS's engine, 1,000 at t = 0) are 1.182 (GPU 0) and 1.145 (GPU 1) req/s = 1.120 and 1.084 × the schedules' C 1.056. W2 therefore ran at 0.45 C (GPU 0) and 0.46 C (GPU 1), Poisson "1.5 C" at 1.38 C. By the rule the results stand with the loads named; the user chose to rerun at this engine's C (RS3b, below).
- FCFS / policy of the mean in orders 0 / 1 / 2 (at the moved loads):

  | schedule | FS | P90 of FS | Oracle | DWS | SPF (o0) | MLFQ (o0) |
  |---|---|---|---|---|---|---|
  | W2 (0.45 C) | **3.244 / 3.274 / 3.199** | 1.563 / 1.526 / 1.579 | 3.572 / 3.597 / 3.543 | 1.496 / 1.445 / 1.466 | 0.952 | 1.191 |
  | Poisson (1.38 C) | **2.699 / 2.801 / 2.365** | 1.681 / 1.670 / 1.275 | 2.813 / 2.949 / 2.702 | 1.301 / 1.477 / 1.304 | 0.922 | 1.211 |

- The gain rule holds on both schedules (geometric means 3.239 and 2.615), every interval of the mean excluding 1. FS takes 87% (W2) and 94% (Poisson) of the Oracle's gain in order 0. The formula's w is 0.98–0.99.
- Baseline / FS of the mean: DWS 2.169 / 2.265 / 2.183 on W2 and 2.075 / 1.896 / 1.814 at Poisson, every interval above 1; SPF 3.408 and 2.928; MLFQ 2.724 and 2.228.
- Against J4b (`src_q88`, the old baselines, J4b's own loads): FS's means are 0.749–0.830× J4b's (a faster engine and lighter loads), FCFS's 1.308–1.503× and DWS's 1.337–1.504× longer.
- Who pays (order 0): FS beats FCFS in every output-length quintile; the longest quintile's mean under FS is 0.594–0.721× FCFS's over the orders, FS's P90 0.595–0.784× and P99 0.791–0.920× FCFS's.
- SLO attainment (s = 2 / 5 / 10, order 0), against the light-load reference `n` measured on `src_q86` (RS3b measures `nf` on `f502990`): W2 FCFS 4.6 / 8.3 / 17.1% → FS 19.5 / 37.5 / 79.0%; Poisson 0.0 / 0.0 / 15.7% → 2.2 / 24.8 / 84.6%.
- BigCodeBench: not graded yet (RS3's tags carry `fi8a`, so its grade files do not collide with J4b's).
- **Decision:** RS3b (`m8/rerun/submit_rs3b.sh`, written 2026-11-06 before the job) reruns these entries at C 1.163 (`m8/short/nemotron_c4k_f502`: the mean of these two references; δ 2.329 from the same runs; schedules rebuilt; the costs, profiles, Oracle and DWS's tables unchanged) with the light-load SLO reference added; if its (v1) holds, RS3b replaces RS3 and J4b, and RS3 stays here as the same comparison at 0.45 C / 1.38 C.

**NB32, the mix at B_f = 32 rows** (job 3684693, code `f502990`, 2026-11-05 11:35–12:33 CST, v572-233; `m8/mixgn/submit_nb32.sh`, rules written before the job; reader `m8/mixgn/nb32_read.py` -> `m8/mixgn/nb32_read_3684693.txt`; user: "可以，那就把B_f降到32吧"). J6c's entries with only FWD=32 and CAPBS=1..32; MN1d's inputs; FCFS and FS on Poisson 1.5 C (GPU 0) and 2.0 C (GPU 1, after FCFS's capacity). **DECISION: the explanation holds** (J6c, "Why FS gains less here").
- (b1) PASS: every request completed but the window refusal (mix/e00183), no server error.
- (h) **FAIL on one request**: mix/e05736 (short, 31 prompt tokens) under FS at 1.5 C stopped at the 2,048 cap with 831 visible tokens (prompt + visible 862 <= 1,056). Its visible text does not end near key 128, where 51 of ND1 / NS1's 68 split-NaN runaways ended; the same request reaches the cap with visible text in 3 of its 7 other runs here and in J6c (2,034-2,041 visible), so the model's own loop is likely, but not shown.
- FCFS / FS (95% intervals), against J6c at B_f = 64:

  | schedule | B_f | mean | P90 | P99 | FCFS mean (s) | FS mean (s) |
  |---|---|---|---|---|---|---|
  | Poisson 1.5 C | 64 | 1.181 (1.109, 1.263) | 0.890 | 0.893 | 158.4 | 134.1 |
  | Poisson 1.5 C | 32 | **1.505** (1.344, 1.692) | 0.814 | 0.584 | 176.4 | 117.3 |
  | Poisson 2.0 C | 64 | 1.329 (1.227, 1.441) | 0.885 | 0.803 | 226.3 | 170.3 |
  | Poisson 2.0 C | 32 | **1.678** (1.508, 1.877) | 0.821 | 0.828 | 263.6 | 157.0 |

- The mechanism: rows at B_f 70-73% of the time (64: 37-53%); FS's short requests decode in 58.8 / 54.8 s after their first block (64: 93.4 / 93.0), and wait 27.0 / 36.4 s for it (64: 12.8 / 23.9).
- Costs: FCFS's capacity90 at t = 0 0.460 req/s = 0.949 x MN1d's 0.484 at 64; FCFS's mean rises 11-16% and FS's falls 8-13% against J6c (another job and node); FS's P99 is 1.71x FCFS's at 1.5 C (64: 1.12x).
- B_f = 32 for the paper's Nemotron mix needs new inputs at 32 (C, delta, costs, schedules) and J6c again: the user's call.

**J6c, settings 3–5 on the mix: the paper's** (job 3683241, code `f502990`, 2026-11-04 20:36 – 11-05 00:33 CST, v572-234; `m8/mixgn/submit_j6c.sh`, rules written before the job; readers `m8/mixgn/j6b_read.py n` -> `m8/mixgn/j6c_read_3683241.txt` and `m8/mixgn/j6c_hidden.py` -> `m8/mixgn/j6c_hidden_3683241.txt`; MN1d's inputs, C 0.484 req/s). FCFS, SPF, FS, DWS, MLFQ, one order; replaces J6nb and J6nd (not valid, below).
- (v1) Every request completed with no server error, except mix/e00183 (32,689 prompt tokens by Nemotron's tokenizer, over the window), refused under every policy and schedule as in J6nb (2026-11-03: "按拒绝处理").
- (h) PASS: 6–19 hidden runaways per run, none within the split NaN's reach; all have long visible text (MN1d's FA4 burst: 10 of 400).
- Policy / FS of the mean (of the P90 in parentheses); 95% intervals in the reader:

  | schedule | FCFS / FS | SPF / FS | DWS / FS | MLFQ / FS |
  |---|---|---|---|---|
  | W2 (setting 3) | **1.294** (0.946) | 1.084 (1.049) | 1.247 (1.103) | 1.418 (1.044) |
  | Poisson 1.5 C (setting 4) | **1.181** (0.890) | 0.954 (0.919) | 1.016 (1.035) | 1.202 (0.976) |
  | Poisson 2.0 C (setting 5) | **1.329** (0.885) | 0.992 (0.982) | 1.155 (1.035) | 1.299 (0.918) |

  FS's mean is below FCFS's on all three (intervals 1.207–1.396, 1.106–1.266, 1.229–1.445) and below SPF's on W2 (1.005–1.170); SPF ties FS on Poisson (0.874–1.041, 0.910–1.082). FS's P90 is above FCFS's on Poisson (0.817–0.985, 0.825–0.947).
- Mean latency per class on W2 (s; short / long context / long output; n 294 / 243 / 50): FCFS 138.5 / 151.1 / 289.9, SPF 59.2 / 191.8 / 259.0, FS 81.1 / 132.3 / 301.0, DWS 135.6 / 123.3 / 375.4, MLFQ 148.9 / 170.1 / 312.3.
- SLO attainment at s = 10 (reference `n` = 0.452 s, the old engine's light load), W2 / P1.5 / P2.0 (%): FCFS 28.8 / 11.0 / 5.9, SPF 42.9 / 29.1 / 28.4, FS 36.3 / 17.8 / 13.7, DWS 30.0 / 15.5 / 8.3, MLFQ 26.7 / 14.6 / 6.8.
- **Why FS gains less here than on the other models** (2026-11-05, user: "nemotron是不是有什么地方有问题"; `m8/mixgn/plan_rows.py`, `class_phases.py`, `decode_window.py`). No fault found: (v1), (h) and FS's row contention (w 0.96 on full-row plans) as designed. A short request's latency on W2 splits into the wait for its first block and the decode after it: Nemotron FCFS 74.7 + 63.8 s, SPF 5.8 + 53.4, FS 12.4 + 68.6; LLaDA2.0 (J5) FCFS 144.8 + 21.3, FS 24.4 + 22.3. FS removes the wait on both models, but on Nemotron the decode half stays under every policy. Nemotron is dense: a plan of two passes takes 37.7 + 4.95 ms per row (no prefill; a 4,096-token prefill chunk adds about 300 ms), against about 14 ms at 1-7 rows and 101 ms at 65-128 rows on LLaDA2.0. With B_f = 64 above the requests in the system (about 30 residents on W2; rows at B_f 18-23% of the time, against 42-47% on LLaDA2.0's mix and 44-63% on Nemotron's short workload, J4b), every resident runs in every plan: the GPU is shared equally, and no policy chooses who decodes (a short request's 16 blocks x about 9 plans x about 420 ms). By the fit, 32 rows keep 90% of 64 rows' throughput (48: 97%, 16: 76%).
  On the Poisson schedules rows reach B_f more often (FCFS 37%, FS 53% of the time at 1.5 and 2.0 C; `nb32_read.py`), but the residents (51-63) barely exceed 64, so FS still has almost no choice of who decodes: it admits short requests early (first block 12.8 against 68.1 s at 1.5 C) into larger plans (their decode 93.4 against 79.3 s). NB32 (3684693) runs B_f = 32.

**MN1d, Nemotron-14B's mix inputs on `f502990`** (job 3682946, 2026-11-04 19:58–20:33; `m8/mixgn/submit_mn1d.sh`, reader `m8/mixgn/mn1d_read.py` -> `mn1d_read_3682946.txt`): GATE PASS. The stress check (160 at t = 0 on 1,280 pages) completes 160 / 160 (MN1c on 9b5b5eb: 101 in 3,600 s, its 44 runaways), with 19 retractions to the host tier and loads back. FCFS capacity at t = 0: fi8 0.453 req/s over the burst, FA4 0.404; **C = 0.484 req/s** (capacity90; MN1c 0.463), delta 3.547 ms per row-forward (3.849). Hidden runaways: none within the split NaN's reach; fi8's capacity run 11 (short 1, long context 5, long output 5) against FA4's 10 (0 / 7 / 3), all with long visible text (the model's own loops). Profiles and DWS's table kept from MN1c's calibration (no split launch there). J6c (3683241) runs the mix on these.

**NF1, fi8's causal split fix on Nemotron 3B / 8B / 14B** (job 3682802, code `f502990`, 2026-11-04 17:41–17:54 CST, v572-222; rules in `m8/mixgn/submit_nf1.sh`, written before the job; reader `m8/mixgn/nf1_read.py` -> `m8/mixgn/nf1_read_3682802.txt`; user: "可以，修复了再验证吧"). **Cause** (found by reading the source, 2026-11-04): fi8's device split ranges (`device_tile_ranges`) cut every row's key tiles evenly, without FlashInfer's causal guard. A commit row whose 32-query block straddles key 128 then got, in any split launch (any row of the launch at SPLITKV = 4,096 keys; `FI8_SPLITS` splits up to 8 rows), a last chunk with no key its first queries see; the kernel wrote O = 0 * (1 / 0) = NaN and the merge kept it (0 * NaN). 51 of the 68 fi8 hidden runaways of ND1 / NS1 end exactly at that block (`m8/mixgn/fi8_straddle_check.py` -> `_1104.txt`; FA4: 0 of 7). **Fix** (`f502990`): a causal row's chunk starts are capped at the tile of its first query, and the merge ignores chunks without keys (the kernel file unchanged; LLaDA's ranges and every unsplit launch unchanged). NS1's and ND1's fi8 entries were rerun with only the tree changed:

| model | arm | to the cap | hidden | at the straddling block | output tokens | text tokens | makespan | GSM8K (200) |
|---|---|---|---|---|---|---|---|---|
| 3B | fi8, fixed | 2 | **0** | 0 | 118k | 118k | 103 s | 0.865 |
| 3B | fi8, before (NS1) | 28 | 26 | 19 | 489k | 64k | 760 s | 0.870 |
| 3B | FA4 (NS1) | 5 | 0 | 0 | 170k | 167k | 124 s | 0.920 |
| 8B | fi8, fixed | 12 | **0** | 0 | 253k | 253k | 217 s | 0.920 |
| 8B | fi8, before (NS1) | 20 | 15 | 12 | 378k | 137k | 857 s | 0.915 |
| 8B | FA4 (NS1) | 9 | 3 | 0 | 210k | 190k | 238 s | 0.930 |
| 14B | fi8, fixed | 8 | **2** | 0 | 195k | 182k | 338 s | — |
| 14B | fi8, before (ND1) | 20 | 16 | 12 | 364k | 117k | 1,274 s | — |
| 14B | FA4 (ND1) | 9 | 3 | 0 | 211k | 196k | 328 s | — |

- PRETEST (`m8/fi8/fi8_causal_split_check.py`, the kernel through `fi8_attend` at Nemotron's shapes): the fixed path finite in every case, worst row 2.7e-2 from FP32 at 1–16 splits (the unsplit kernel's error); a CUDA graph replay equal to eager; the old ranges, on the GPU, give NaN partial outputs on exactly the predicted queries (31, 10 and 1 of the rows with 129, 150 and 159 keys). `test_fi8_attention.py` 24 passed in the image.
- (v1) holds for all three. Readings: **the fix removes fi8's runaways on every size** (none at the straddling block; hidden 0 / 0 / 2 against FA4's 0 / 3 / 3). The 14B's 2 are late loops (9,952 and 10,104 visible tokens; prompt 1,425 is hidden under FA4 too). The runaways that stopped after about 33 tokens (10 of the 68, not explained by the straddle alone) are gone too.
- GSM8K (the 200 at concurrency 32; no long row, so no split launch: the fix does not touch them; fixed and unfixed fi8 are right on different questions for 1 / 200 (3B) and 7 / 200 (8B)): 3B 0.865 against FA4's 0.920, **not** within 0.03, and paired on the same questions fi8 alone right 2, FA4 alone right 13 (exact McNemar p = 0.007; NS1's fi8: 2 / 12, p = 0.013): 8B 0.920 against 0.930, within (3 / 5, p = 0.73). **No fi8 accuracy gap on the 3B** (NG1 = 3682857, 2026-11-04 18:05–18:11, `m8/mixgn/ng1_read_3682857.txt`): on 66 causal prefills (alone, packed, after a prefix; random and outlier-heavy inputs) fi8 and FA4 differ by at most 3.2e-5 with the same error against FP32; with one request at a time the 3B scores 0.885 (fi8) and 0.890 (FA4), 5 / 6; at concurrency 32 again 0.870 against 0.905 (6 / 13, p = 0.17). A kernel or a concurrency changes the reasoning paths (13–23 of 200 texts equal between any two such runs), while a repeated run repeats them (fi8's three runs at 32 share 159–161, FA4's two 144), so fi8's 0.865–0.870 is one sample counted three times, and FA4's 0.920 (NS1) was a high draw. User, 2026-11-04: "3B模型就是88%左右，那个92%反而是偏高的" (PR FLX-OSS/FluxServe#14 measured 88.8% on the full GSM8K with FA4); NG2 (five orders) cancelled before it started.
- Commit `f502990` is the tree for any further Nemotron run with fi8; the Nemotron mix stays set aside (user). Not in the paper.

**NS1, Nemotron-Labs-Diffusion-3B and -8B on ND1's 45 requests** (job 3682032, code `9b5b5eb`, 2026-11-04 14:11–14:37 CST, v572-234; rules in `m8/mixgn/submit_ns1.sh`, written before the job; reader `m8/mixgn/ns1_read.py` -> `m8/mixgn/ns1_read_3682032.txt`; user: "看看nemotron3B/8B有没有类似的混合负载问题"). J6nb's FCFS engine (FP8 KV, E4M3 attention, 16,000 pages, the host tier, memory admission) with only the checkpoint changed (`inside_vl15.sh`, `NEMOHF`), B_f = 8, the 45 at t = 0, after 200 GSM8K questions; the 14B rows are ND1's b8f and b8f4 read by the same code. "Hidden" as in ND1.

| model | kernel | to the cap | hidden | output tokens | text tokens | makespan | GSM8K (200) |
|---|---|---|---|---|---|---|---|
| 3B | fi8 (`FI8=auto`) | 28 | **26** | 489k | 64k | 760 s | 0.870 |
| 3B | FA4 | 5 | 0 | 170k | 167k | 124 s | 0.920 |
| 8B | fi8 (`FI8=auto`) | 20 | **15** | 378k | 137k | 857 s | 0.915 |
| 8B | FA4 | 9 | 3 | 210k | 190k | 238 s | 0.930 |
| 14B (ND1) | fi8 (`FI8=auto`) | 20 | **16** | 364k | 117k | 1,274 s | — |
| 14B (ND1) | FA4 | 9 | 3 | 211k | 196k | 328 s | — |

- (v1) holds for both models: both servers ready (3B in 30–45 s, 8B in 30–70 s), 45 / 45 and 200 / 200 completed, no error line in the server logs; the 8B server logs name Nemotron-Labs-Diffusion-8B, and its FA4 texts differ from the 14B's on 43 of 45.
- Readings: **3B and 8B show the 14B's problem, tied to fi8** (b8f hidden >= 5 and at least 3 more than b8f4: 26 against 0, 15 against 3). GSM8K, fi8 against FA4: 3B 0.870 against 0.920, **not** within 0.03; 8B 0.915 against 0.930, within.
- Largely the same requests: 12 of the 45 are hidden under fi8 on all three sizes; 14 of the 14B's 16 are hidden on the 3B, 13 on the 8B; 28 are hidden on at least one. Among the 10 controls (equal lengths under every policy in J6nb): 5, 3 and 4 hidden (3B, 8B, 14B).
- So the hidden runaways come with fi8 on the whole Nemotron-Labs-Diffusion family (same heads, so `FI8=auto` picks fi8 nearly everywhere on each), largest on the 3B; FA4 leaves 0–3 of 45. Not in the paper.

**ND1, why Nemotron's outputs grow on the mix** (job 3678630, code `9b5b5eb`, 2026-11-03 15:53–16:37 CST; rules in `m8/mixgn/submit_nd1.sh`, written before the job; reader `m8/mixgn/nd1_read.py` -> `m8/mixgn/nd1_read_3678630.txt`; follow-ups `m8/mixgn/nd1_runaway.py` -> `nd1_runaway.txt` and `m8/mixgn/hidden_tokens.py`). **The extra output is not text.** Most outputs that end at their token limit are a short text followed by thousands of tokens that decode to nothing: special tokens outside the stop set (the engine stops only on `<|im_end|>` = 11, as the checkpoint's generation_config says). "Hidden" below = ending at the limit with the text, re-encoded by Nemotron's tokenizer, under 90% of `out_tokens`.
- (r1) s1 and s2, the 14 requests one at a time: 14 / 14 identical texts.
- (r2) s1's length matches J6nb's FCFS on 4 of the 14, its FS on 1, neither on 9: a request's output depends on what shares its forwards, under FCFS too.
- (r3) the 45 at t = 0 (35 diverging, 10 controls):

  | arm | kernel | B_f | policy | at the cap | hidden | output tokens | text tokens | makespan |
  |---|---|---|---|---|---|---|---|---|
  | b8f | `FI8=auto` | 8 | FCFS | 20 | 16 | 364k | 117k | 1,274 s |
  | b8s | `FI8=auto` | 8 | FS | 15 | 11 | 294k | 151k | 845 s |
  | b64f | `FI8=auto` | 64 | FCFS | 7 | 0 | 181k | 180k | 222 s |
  | b8f4 | FA4 | 8 | FCFS | 9 | 3 | 211k | 196k | 328 s |
  | b8s4 | FA4 | 8 | FS | 3 | 1 | 125k | 118k | 285 s |

  Any two arms give the same text for 5–7 of the 45.
- The readings as written: neither holds. FS reaches the cap less often than FCFS in the same burst (−5 on fi8, −6 on FA4), so pausing rows is not what lengthens the outputs; (r4) does not apply.
- Hidden tokens in the mix runs (out_tokens minus the re-encoded text; J6nb, DWS from J6nd):

  | schedule | FCFS | FS | SPF | MLFQ | DWS |
  |---|---|---|---|---|---|
  | W2 | 128k of 626k (20%) | 667k of 922k (72%) | 752k of 981k (77%) | 730k of 982k (74%) | 546k of 871k (63%) |
  | Poisson 1.5 C | 71k of 401k (18%) | 395k of 621k (64%) | 430k of 643k (67%) | 367k of 629k (58%) | 48k of 379k (13%) |
  | Poisson 2.0 C | 659k of 824k (80%) | 894k of 993k (90%) | 894k of 1,014k (88%) | 839k of 959k (87%) | 720k of 819k (88%) |

  Visible text on W2: FCFS 499k tokens, FS 255k, SPF 229k, MLFQ 253k, DWS 325k. All of FS's, SPF's and MLFQ's outputs at the 16,384 cap on W2 (33, 33, 34) are hidden, with 97–1,438 tokens of text; FCFS's 14: 5 hidden, 9 long texts.
- MN1c's runs (the inputs, `FI8=auto`): the capacity burst 8 of 400 hidden (7% of its tokens), the 1,280-page stress 44 of 101 (80%).
- The other models: LLaDA2.0's mix in J5 (FA4) and J5b (`FI8=auto`) 0–1 hidden per run, at most 0.3% of the tokens; Gemma J3c 0; Nemotron J4b (FA4) 0–3, at most 1%.
- So the hidden runs come with fi8 on Nemotron: on the same 45 requests at B_f = 8, 16 and 11 against FA4's 3 and 1. They grow with few rows per forward and with memory pressure (MN1c's stress). Nemotron's table (32 / 8 heads) picks fi8 at almost every row count and length, so `FI8=auto` is fi8 nearly everywhere there. Which part of fi8 does it (the split count at few rows, the mixed-causality launch, or pages loaded back from the host tier) is not identified.
- J6nb's and J6nd's numbers, and MN1c's inputs (C, the calibration traces, DWS's table), measure these outputs: **not valid** for the paper. Reported to the user 2026-11-03; rerun after the fix (`f502990`, NF1) as MN1d (inputs) and J6c (settings 3–5), 2026-11-04/05, above.

**J6nd, DWS on the mix** (job 3677855, code `9b5b5eb`, 2026-11-03 14:39–15:47 CST; the fixed `submit_j6b.sh` entries; reader `m8/mixgn/j6b_read.py` over J6nb's and J6nd's runs -> `m8/mixgn/j6nd_read_3677855.txt`). One refusal per schedule, as J6nb. FCFS / DWS of the mean (of the P90): W2 0.679 (0.747), Poisson 1.5 C 1.084 (0.906), 2.0 C 1.035 (0.879); DWS / FS 0.940, 0.658, 0.679. **Not valid** (ND1): 13–88% of DWS's output tokens are hidden.

**J6nb, settings 3–5 on the mix** (job 3676591, code `9b5b5eb` with `CAPBS=1..64 HEADMASK=1 FI8=auto` and 16,000 pages, 2026-11-03 05:44–11:10 CST, without the policy log; reader `m8/mixgn/j6b_read.py` = J5's reader on Nemotron, output `m8/mixgn/j6nb_read_3676591_noDWS.txt`; inputs MN1c's `m8/mix/nemotron_mix`, C 0.463). FCFS, SPF, FS and MLFQ. **DWS did not start** in either lane: `submit_j6b.sh` named its profile `profile_j6nb.npz` (fixed); DWS runs again as J6nd (3677855, `m8/mixgn/submit_j6nd.sh`).
- (v1) One request per schedule (mix/e00183: 31,000 prompt tokens by the dataset's count, 32,689 by Nemotron's tokenizer) was refused under every policy as longer than the window; every other request completed, with no server error.
- FCFS / policy of the mean (of the P90 in parentheses; intervals in the reader):

  | schedule | FS | SPF | MLFQ |
  |---|---|---|---|
  | W2 (setting 3) | **0.638** (0.609) | 0.413 (0.305) | 0.436 (0.554) |
  | Poisson 1.5 C (setting 4) | **0.713** (0.698) | 0.614 (0.552) | 0.750 (0.854) |
  | Poisson 2.0 C (setting 5) | **0.702** (0.642) | 0.525 (0.500) | 0.529 (0.734) |

- **FCFS reports far fewer output tokens.** Total output tokens on the same requests, W2: FCFS 626k, FS 922k, SPF 981k, MLFQ 982k; runs to the cap of 16,384: 14, 33, 33, 34. Poisson 1.5 C: 401k, 621k, 643k, 629k; at the cap 8, 22, 22, 22. **Correction (ND1, 2026-11-03): the extra output is not text.** Under FS the 12 longwriter requests that stop at 1,100–1,900 tokens under FCFS write 97–1,438 tokens of text and then tokens that decode to nothing, up to the cap (2 the other way); see ND1 above.
- The prefill work is the same (4.79 M prompt tokens on W2, 7.25 M on the Poisson schedules) and retractions are rare (at most 9), but FS's decode work is 2.2× FCFS's on W2 and 1.46× on the Poisson schedules. Makespans, FCFS against FS: W2 2,920 against 3,644 s; Poisson 1.5 C 1,230 against 2,029 s; 2.0 C 2,588 against 3,104 s.
- Mean latency by class, FS against FCFS on W2: short 117.3 against 152.1 s, long-context 202.0 against 157.2, long-output 1,442.6 against 333.9.
- Elsewhere the output totals move a few percent either way: J4b's Nemotron short workload within ±5%, the LLaDA mix within ±7.5% (J5) and ±4.4% (J5b) except LLaDA2.2's FS at Poisson 2.0 C in J5b (−15.6%). The cause is unknown. User, 2026-11-03 ("先诊断"): J6nd's DWS (non-preemptive) first, then the diverging requests replayed one at a time.
- w 0.96 / 0.97 (W2 / Poisson).

**MN1c, the mix engine's memory path and inputs** (job 3675005, code `9b5b5eb`, 2026-11-02 18:00–19:54; `m8/mixgn/mn1c_read_3675005.txt`; **gate fails on (n1)**; the user released it at 20:01, so J6nb runs on these inputs). NE = the mix engine: KV pool of 16,000 pages, host tier, memory admission, SplitKV from 4,096 positions, `FI8=auto`, decode graphs at every row count (1–64), masked head.
- (n5) inputs, pass: mix C 0.463 req/s, δ 3.849 ms, prefill cost 0.066697, 0.001526, context cost 0.04884; schedules W2 625 requests, Poisson 1.5 C and 2.0 C 472 each; both profiles; calibration 1,200 / 1,200.
- (n4) the FP8 SplitKV kernels at page 32, pass: one row at 32K positions 8.66× unsplit (non-causal), 7.86× (causal).
- (n2) NE's capacity90 on the short workload: 1.126 req/s = 1.066 × C 1.056 (reported).
- (n3) texts one at a time, memory path off against on: short 30 / 30 equal, long 21 / 40 (SplitKV reorders the sums; reported). The engine without NUMPAGES (the profiled pool) ran the 40 long prompts one at a time with no error: the OOM of 16:48 (dev job) needs concurrent long prompts.
- The mix capacity run (400 at t = 0 on 16,000 pages): 400 / 400, 2 retractions (1,740 pages to the host, 1,739 back), at most 145 residents, no server error.
- (n1) fails: the stress check (160 at t = 0 on 1,280 pages) completed 101 in its 3,600 s (42 long outputs, 23 long contexts, 36 short), with no server error, 201 retractions, 15,972 pages written to the host and 56,540 loaded back. Blocks kept completing (about 4 a second), but 2–3 rows ran in most plans; none completed after 2,613 s, and at the end 12 requests were retracted and 45 held from admission. The 1,280-page stress had never run on Nemotron (MN1 and MN1b did not run).

**FK1** (dev job 3673846, code `ac3aca9`, 2026-11-02; `m8/fi8/fk1/fk1_read_run_1417.txt`; dev_note 50 M4; **not adopted**). A = the engine (FA4's E4M3 attention, NEMO_VERDICT's graphs and masked head), B = `--fp8-attention-kernel fi8`.
- Short workload (300 at t = 0): A 1.041 and 1.020, B 1.034 and 1.041 req/s, **B / A 1.007**. GSM8K's first 200: 0.905 against 0.920.

**J4b** (job 3667910, `src_q88`, 2026-11-01 09:56–17:54 CST, without the policy log; reader output `m7/j4b/j4b_read_3667910.txt`). Settings 1–2 on the thinned schedules (W2 1,426 requests, Poisson 1.5 C 600): FCFS, FS, the Oracle and DWS in three orders; SPF and MLFQ in order 0.
- Every request completed, with no server error. GSM8K 0.904–0.948 per run; none more than 0.03 below FCFS.
- FCFS's t = 0 capacity 1.041 and 1.032 = 0.985 and 0.977 x C.
- FCFS / policy of the mean in orders 0 / 1 / 2:

  | schedule | FS | P90 of FS | Oracle | DWS | SPF (o0) | MLFQ (o0) |
  |---|---|---|---|---|---|---|
  | W2 (setting 1) | **1.731 / 1.734 / 1.682** | 0.911 / 0.921 / 0.919 | 1.978 / 2.040 / 1.830 | 1.493 / 1.538 / 1.373 | 0.912 | 1.144 |
  | Poisson 1.5 C (setting 2) | **1.436 / 1.545 / 1.500** | 0.850 / 0.848 / 0.827 | 1.583 / 1.638 / 1.654 | 1.324 / 1.399 / 1.332 | 0.890 | 1.122 |

- The gain rule holds on both schedules (geometric means 1.715 and 1.493). On W2 every interval of FCFS / FS of the P90 includes 1; at Poisson 1.5 C all three exclude it (FS's P90 is 1.18–1.21x FCFS's).
- FS takes 75% of the Oracle's gain on both schedules in order 0.
- Baseline / FS of the mean:
  - DWS 1.159 [1.086, 1.240], 1.128 and 1.225 on W2, and 1.084 [1.014, 1.160], 1.104 and 1.126 on Poisson 1.5 C: FS is faster than DWS by the gain rule on both schedules.
  - SPF 1.90 and 1.61; MLFQ 1.51 and 1.28. MLFQ cuts FCFS's TTFB P90 by 66x on W2 and 28x at Poisson 1.5 C but the mean only 1.14x and 1.12x.
- SLO attainment within 10x the light load's per-block latency, order 0, W2 / Poisson 1.5 C: FCFS 31.6% / 24.8%, FS 71.3% / 70.0%, Oracle 73.5% / 72.6%, DWS 54.8% / 58.1%.
- w over full-row time 0.99: the rows are full whenever requests wait.
- The Poisson gain (1.44–1.55x) is below the other models' (1.77–2.03x), and so is the Oracle's (1.58–1.65x): the schedule leaves less to reorder, likely because it holds 600 requests against 1,000–2,000 on the other models. FS's share of the Oracle's gain is the same 75% as on W2.

**Engine** (`CONFIG.md` §1.5): graphs every 8 rows, plans of 2 forwards, and fused qkv + norms.
- C 1.056 req/s (IN1, job 3664930), 1.475x the frozen engine; δ 2.566 ms.
- GB4 (job 3664859): 1.421x the frozen engine in bursts of 300; GSM8K 1,219: 0.9221.
- P0 built the Oracle table (5,845 requests) and the light-load reference (0.452 s per output block).

## F. Replay simulator (2026-11-05; user: "现在模拟器里比比吧")

`m8/sim/flowsim.py`: code/f502990's serving loop on the CPU (plans of two passes, decode-with-prefill budgets, the native scheduler's order, memory admission, retraction to the host tier), the forward replaced by a plan-time cost model fitted on the runs' plan timing (`m8/sim/fit_plan_cost.py`: Nemotron a 36.8 ms, b 4.38 ms per row, R2 0.964; LLaDA2.0-mini a 13.6, b 0.86, R2 0.958), the real FCFS runs' arrivals and output blocks, and the Oracle tables' passes per block (Nemotron's lc / lo from its mix calibration traces). FS's estimates: noisy at the measured taus (0.34 / 0.62 / 0.75), or the true work.
- **Validation** (`m8/sim/validate.py` -> `validate_1.txt`): Nemotron J6c within -7.2% to +4.8% of the real means (FCFS, SPF, FS), FCFS / FS 1.264 / 1.215 / 1.358 against 1.294 / 1.181 / 1.329; NB32 FCFS +5.5 to +9.2%; LLaDA2.0 J5 means 10-13% low, FCFS / FS 1.835 / 2.024 / 2.051 against 1.846 / 2.087 / 2.051. Per-request rank correlation 0.76-1.00. The simulator favours FS over SPF by about 5-10% (Nemotron) and 15-25% (LLaDA).
- **The proposed rule NR** (`m8/sim/compare.py` -> `compare_1.txt`; NR / FS of the mean, noisy estimates): alone (no floor) 0.18-0.37x, a throughput collapse (plans of a few rows); with a floor of 4a on a plan's marginal time Nemotron 0.99 / 1.07 / 1.01 (W2 / P1.5 / P2.0; FS at B_f 32: 1.00 / 1.10 / 1.05), LLaDA2.0 0.89 / 0.89 / 0.91. With the true work, NR (floor 4a) / FS: Nemotron 1.16 / 1.25 / 1.17, LLaDA2.0 0.96 / 1.00 / 0.93. Not adopted.

## E. Engine comparisons

**SGLang 0.5.22 on LLaDA2.0-mini** (same prompts, decoding with block 64 and threshold 0.95, arrival times and cap).
- **SC1** (job 3654850, 2026-10-28): FlowServe (W4A4 + FP8 KV) FCFS 10.444 req/s against SGLang's 4.436 at 256 running requests (**2.35x**).
  - In W2, SGLang's mean is 16.7x FlowServe FCFS's.
- **SC2** (job 3655599, same node): with equal numerics (BF16 weights and KV), FlowServe serves **1.471x** SGLang's capacity (6.604 against 4.491 req/s).
  - So the full system's 2.37x splits into 1.47x from the engine and 1.61x from W4A4 + FP8 KV.
  - FlowServe's forward at 128 rows takes 73 ms against SGLang's 108 ms.
- **VL1** (job 3663452): SGLang with an FP8 KV cache 4.402 req/s, 0.951x its BF16. FlowServe / SGLang FP8 KV = 2.392.
- FlowServe's capacity in these jobs was within 2% of C (SC1 10.444, VL1 10.530, against CI1's 10.630).

**vLLM 0.32.0 on Diffusion-Gemma.**
- vLLM with NVFP4 + FP8 KV at max-num-seqs 32 (its best limit):
  - VL2 (job 3663951, 2026-10-30): budgets 4,096 / 8,192 / 16,384 give 4.391 / 4.348 / 4.475 req/s;
  - VL3 (job 3664325, 2026-10-30): budgets 4,096 / 16,384 give 4.244 / 4.388.
- Against the served engine's C (FV6):
  - FlowServe at vLLM's numerics (whole-vocabulary self-conditioning, 5.100) is **1.14–1.20x** vLLM's 4.24–4.48;
  - with top-64 self-conditioning (5.899), **1.32–1.39x** (the paper's numbers until 2026-11-04, `sources.md` S55);
  - since 2026-11-04 the paper divides GS1's C 6.059 (`9b5b5eb`) by vLLM's 4.24–4.48: **1.35–1.43x** (user: "不用重测，就用最新的6.06就行了"; `sources.md` S97). vLLM did not run again.
  - vLLM ran on other nodes than FV6. The user declined a one-node rerun (S55).
- VL1's vLLM runs were void: vLLM refused requests that carried a temperature and a seed (memory "vLLM diffusion request params").
