# Results

The current results only (restructured 2026-11-06; user: "整理一下repo里的代码和所有doc，保证doc里的内容和代码库都是新的，也不要再有错误记忆了，让doc和代码更结构化"). Every block names its job, code, inputs and reader output; its numbers are the reader's.

**Which runs count.**
- Engine: code `f502990` (`CLAUDE.md` §0) unless a block names another commit or tree; those are archived in `$FS/archive/engines_2026-11-06/` and never run again.
- Baselines: the rule of 2026-11-05 (`CONFIG.md` §2.1; user: "load-aware progressive scheduling和preemptive micro-batching是我们的main idea ... 我们的baseline和任何参与对比的算法都不能有这两个"). FCFS and DWS run block-synchronous with R = B_f; SPF and MLFQ block-synchronous with FS's R; Nemotron's baselines without the masked head. The Oracle is FS's upper bound, not a baseline.
- DWS runs without the refresh at block boundaries from RM2 on (2026-11-06; user: "往后都改，加一次对照"). The check (ab) in RS3b, RM1's DWS entry on LLaDA2.0-mini's mix at Poisson 1.5 C run again without the refresh, moved the mean −1.7% and the P90 −0.5% (rule: each within 5%; `m8/rerun/rs3b_ab_dws.txt`), so the DWS runs before it (RS1, RS2, RS3, RM1) stand.
- A run whose baselines had plans of two forwards and R > B_f (every run before 2026-11-05) stays here only until its rerun lands, marked **earlier baselines** with the rerun that replaces it.

**Superseded results** are not repeated here: `archive/2026-11-07/result.before_rs3b_rm2_rm3.md` (this file before RS3b, RM2 and RM3 were read, with J6gb and J6c), `archive/2026-11-06/result.before_restructure.md` (this file before the restructure, with JH2, J3b, J3c, J4b, J5b, J1, J2, P0, DG1, JA1, J6nb, J6nd, MN1c, ND1, NS1, NF1, NG1, GW2b, the inputs jobs GS1, MG1b and MN1d, and the replay simulator), `archive/2026-11-01/final/result.md` and `archive/result_historical.md`.

**Conventions.**
- Ratios are FCFS / policy (above 1: faster than FCFS); "baseline / FS" is named where used.
- The first 10% of each schedule's arrivals are excluded; intervals are paired bootstrap 95%.
- W2 = BurstGPT window 2 at 0.5 C; Poisson k C = seed 302 at k C; C = the model's capacity on the run's engine (`CLAUDE.md` §0).
- SLO attainment: the share of requests whose latency per output block is within s × the light load's (`m8/sched/slo_ref.json`); s = 5 for the LLaDA models and 10 for Diffusion-Gemma and Nemotron on every setting, as the paper. The reference per model is the larger of the earlier engine's and `f502990`'s (user, 2026-11-07: "slo参考选大的那个就行"; RS3b measured every model's on `f502990`): `20`, `21`, `22` and `n` (P0's) for the LLaDA models and Nemotron, `g_f502990` (RS3b's) for Diffusion-Gemma; Summary, SLO references.
- The protocol and the reading rules are in `experiment.md`; the jobs and their status in its rerun section.

## Summary

### Short workload (settings 1–2)

FCFS / FS of the mean over orders 0–2, FS's P90 (FCFS / FS of the P90), FS's share of the Oracle's gain (order 0), DWS / FS over both schedules and every order, and the capacity references against the schedules' C ((v2), 3%). Full-precision ratios: `m8/rerun/rs1_full_m20.txt` ... `rs3b_full_nf.txt`.

| model | current run | W2: FCFS / FS | P90 | Poisson 1.5 C: FCFS / FS | P90 | Oracle share, W2 / P1.5 | DWS / FS | (v2) | status |
|---|---|---|---|---|---|---|---|---|---|
| LLaDA2.0-mini | RS1 3686034 | **2.33–2.39** | 1.21–1.23 | **2.24–2.53** | 1.07–1.16 | 77% / 85% | 1.48–1.68 | 0.993 × C | current |
| LLaDA2.1-mini | RS1 3686034 | **3.40–3.65** | 1.59–1.75 | **3.18–3.35** | 1.49–1.57 | 81% / 79% | 1.90–2.15 | 1.015, 1.026 × C | current |
| LLaDA2.2-mini | RS1 3686034 | **2.90–3.05** | 1.43–1.55 | **2.95–3.09** | 1.40–1.45 | 77% / 87% | 1.79–1.95 | 0.997 × C | current |
| Diffusion-Gemma | RS2 3686037 | **3.72–4.10** | 1.70–1.85 | **3.64–3.94** | 1.67–1.76 | 75% / 78% | 2.07–2.30 | 0.983, 1.009 × C | current |
| Nemotron-14B | RS3b 3690801 | **2.95–3.33** | 1.46–1.54 | **2.58–2.96** | 1.38–1.70 | 81% / 90% | 1.86–2.31 | none in the job: the loads stand as C 1.163 (RS3's two references on `f502990`) | current; RS3 (the loads moved to 0.45 C / 1.38 C) stays in its section |

- The ratios rose against the earlier runs because the baselines lost the two ideas: FS's means are 0.955–1.029× JH2's (RS1) and 0.982–1.018× J3c's (RS2), the baselines' 1.08–1.85× (RS1) and 1.51–2.36× (RS2) longer (`m8/rerun/rs1_abs_m20.txt`, `_m21.txt`, `_m22.txt`, `rs2_abs_g.txt`). On Nemotron RS3b ran rebuilt schedules at C 1.163, so its requests do not pair with J4b's; its FCFS / FS is within −8% to +9% of RS3's at the moved loads (3.20–3.27 on W2, 2.37–2.80 at Poisson).
- FS / FCFS of the P99 over every order and schedule (`m8/rerun/rs*_who_*.txt`): 1.12–1.45 on the LLaDA models, 0.90–1.12 on Diffusion-Gemma, 0.84–0.92 on Nemotron (RS3b). The longest output quintile's mean under FS is 0.884–1.008× FCFS's on LLaDA2.0-mini and 0.595–0.788× on the other models.

### Mixed workload (settings 3–5)

FCFS / FS of the mean (of the P90), one order. Diffusion-Gemma and Nemotron are their reruns; the LLaDA models keep J5's earlier baselines until RM1 + RM1b are read.

| model | run (code, the schedules' C) | W2 | Poisson 1.5 C | Poisson 2.0 C | status |
|---|---|---|---|---|---|
| LLaDA2.0-mini | J5 3668581 (`src_q73`, MI2's C 4.172) | **1.846** (1.073) | **2.087** (0.898) | **2.051** (0.932) | earlier baselines; RM1 + RM1b (`f502990`, MX1's C 4.866) replace it |
| LLaDA2.1-mini | J5 3668581 (C 4.668) | **1.694** (0.880) | **2.100** (0.872) | **2.214** (0.976) | earlier baselines; RM1 + RM1b (C 5.513) |
| LLaDA2.2-mini | J5 3668581 (C 6.04) | **2.365** (1.264) | **2.853** (1.082) | **2.700** (1.069) | earlier baselines; RM1 + RM1b (C 7.101) |
| Diffusion-Gemma | RM2 3690392 (`f502990`, MG1b's C 2.451) | **3.199** (1.556) | **3.866** (1.385) | **3.070** (1.394) | current (J6gb: 1.723, 2.177, 2.067) |
| Nemotron-14B | RM3 3690417 (`f502990`, MN1d's C 0.484) | **4.013** (1.945) | **3.824** (2.169) | **3.595** (2.071) | current (J6c: 1.294, 1.181, 1.329) |

- FS's means are 0.98–1.01× J6gb's and 0.97–1.05× J6c's on the same inputs and order; FCFS's are 1.50–1.82× J6gb's and 2.63–3.26× J6c's. The ratios rose because the baselines lost the two ideas (on Nemotron also the masked head).

The paper's LLaDA mix is J5's (user, 2026-11-03: "llada论文里用j5的数值，因为那样才是标准的0.5c、1.5c和2.0c").

### Load sweeps and secondary results

| result | run (code) | finding | status |
|---|---|---|---|
| LLaDA2.0-mini, latency against load (Poisson 0.4–1.5 C) | JL1 3672267 (`src_q73`) | FCFS / FS 0.931–1.012 up to 1 C, 1.255 / 1.530 / 1.800 / 1.954 at 1.1 / 1.2 / 1.3 / 1.5 C; goodput FS / FCFS 0.97 at s = 5, 1.26 at s = 10 | earlier baselines; RL1 reruns it |
| LLaDA2.0-mini on ShareGPT (transfer) | JL1 3672267 (GPU 1) | FCFS / FS 0.96–0.99 up to 1 C, 1.298 at 1.5 C; goodput FS / FCFS 1.13 at s = 10 | earlier baselines; RL1 |
| Diffusion-Gemma, latency against load | — | — | RL2 (JG1 was cancelled for the 2026-11-05 rule) |
| Co-design ablations, the guard, the ladder | JX1 3679727 (`9b5b5eb`) | plans of two forwards raise A's gain over FCFS from 1.478 / 1.607 (block-synchronous) to 1.667 / 1.812; FS at R = 1,024 is 1.301–1.370× faster than at R = 128; γ-Boost C = 0.5–2: FS / arm of the P99 1.082–1.380 at FS / arm of the mean 0.715–0.964 | the paper's (FS-internal comparisons) |
| Memory pressure: LLaDA2.0-mini's mix W2 on 7,000 of 28,653 pages | MP1 3683375 (`f502990`) | every arm completes; memory admission holds arrivals, no retraction; FS on the quarter pool 1.107× its mean on the full pool; FCFS / FS 1.719 | current |
| Nemotron's mix at B_f = 32 | NB32 3684693 (`f502990`) | FCFS / FS 1.505 / 1.678 at Poisson 1.5 / 2.0 C (B_f = 64: 1.181 / 1.329) | earlier baselines (RM3 at B_f = 64 without them: 3.824 / 3.595); analysis, the paper keeps B_f = 64 |

### Accuracy, FS against FCFS (settings 1–2)

Pooled over every run of a policy (`m8/sched/acc_table.py`); exact McNemar tests of each policy against FCFS on the same requests, every order both ran.

| model | run | GSM8K, FCFS / FS | BigCodeBench pass@1, FCFS / FS | tests at p < 0.05 (all policies) | below 0.05 / n |
|---|---|---|---|---|---|
| LLaDA2.0-mini | RS1 | 0.917 / 0.916 | 0.355 / 0.344 | 4 of 20 | 0 |
| LLaDA2.1-mini | RS1 | 0.918 / 0.911 | 0.322 / 0.327 | 0 of 20 | 0 |
| LLaDA2.2-mini | RS1 | 0.918 / 0.914 | 0.315 / 0.322 | 1 of 20 | 0 |
| Diffusion-Gemma | RS2 | 0.953 / 0.958 | 0.427 / 0.431 | 1 of 20 | 0 |
| Nemotron-14B | RS3b | 0.919 / 0.934 | not graded | 2 of 10 (GSM8K only), both above FCFS | 0 |

Of FS's own 18 tests, 3 are below p = 0.05: two FS lower (LLaDA2.0-mini's BigCodeBench on W2, p 0.026; LLaDA2.2-mini's GSM8K on W2, p 0.047) and one FS higher (Nemotron's GSM8K on W2, p 0.018); none below 0.05 / 18. Single GSM8K runs scatter about ±0.03 (only 5–18% of a policy's texts equal FCFS's for the same request).

### SLO references

The light load's median latency per output block (Poisson 0.2 C, FCFS on FS's engine). RS3b measured all five on `f502990` at the end of its GPU 1 (every request completed, no server error; `m8/rerun/rs3b_sloref.txt`, `m8/sched/slo_ref.json`). Each model's SLO takes the larger of the two (user, 2026-11-07: "slo参考选大的那个就行"; bold).

| model | the earlier engine's (s) | `f502990`'s, RS3b (s) |
|---|---|---|
| LLaDA2.0-mini | **0.4140** (`20`, P0) | 0.4075 (`20_f502990`, 600 requests) |
| LLaDA2.1-mini | **0.2167** (`21`, P0) | 0.2028 (`21_f502990`, 600) |
| LLaDA2.2-mini | **0.1835** (`22`, P0) | 0.1747 (`22_f502990`, 600) |
| Diffusion-Gemma | 0.2774 (`gf`, GS1 on `9b5b5eb`) | **0.2805** (`g_f502990`, 600) |
| Nemotron-14B | **0.4519** (`n`, P0 on `src_q88`) | 0.4490 (`nf`, 300) |

## Latency and accuracy per policy (settings 1–2, order 0)

`m8/sched/acc_table.py` on each rerun: `m8/rerun/rs1_acc_m20.txt`, `rs1_acc_m21.txt`, `rs1_acc_m22.txt`, `rs2_acc_g.txt`, `rs3b_acc_nf.txt` (RS3's: `rs3_acc_n.txt`).
- Latency: mean and P90 in seconds over the measured requests (the first 10% of arrivals dropped).
- Accuracy: over every completed request of the run, by task type. The short benchmark mixes four types (`data/eval_all.jsonl`: Alpaca 1,800, LMSYS-Chat 1,800, GSM8K 1,219, BigCodeBench 1,026):
  - GSM8K: the exact final answer;
  - BigCodeBench: pass@1 of the dataset's hidden unit tests (v0.1.4, whose instruct prompts are ours) with the official harness's checks and limits (`m8/acc/bcb_grade.py`); graded for RS1 by job 3687092 and for RS2 by job 3687264, not yet for RS3 (—). Five tasks whose reference solutions fail in this environment (BigCodeBench/205, 227, 363, 590, 1005) are left out of every score;
  - Alpaca and LMSYS-Chat, about 61% of the requests, are open-ended and have no reference answer, so they are scored only by the Opus 5.5 judge (Results table).
- Every policy ran order 0; FCFS, FS, the Oracle and DWS also ran orders 1–2, which the pooled lines and the McNemar tests include.

**LLaDA2.0-mini** (RS1).

| policy | W2: mean (s) | P90 (s) | GSM8K | BigCodeBench | Poisson 1.5 C: mean (s) | P90 (s) | GSM8K | BigCodeBench |
|---|---|---|---|---|---|---|---|---|
| FCFS | 75.3 | 146.4 | 0.915 | 0.381 | 55.1 | 84.2 | 0.918 | 0.360 |
| FS | 31.5 | 119.0 | 0.909 | 0.360 | 21.8 | 72.7 | 0.937 | 0.392 |
| Oracle | 26.9 | 99.4 | 0.920 | 0.380 | 19.7 | 57.5 | 0.916 | 0.398 |
| DWS | 53.0 | 160.5 | 0.918 | 0.360 | 36.2 | 116.7 | 0.935 | 0.371 |
| SPF | 79.5 | 217.6 | 0.914 | 0.341 | 51.2 | 134.9 | 0.935 | 0.365 |
| MLFQ | 63.4 | 172.6 | 0.916 | 0.349 | 35.2 | 114.6 | 0.928 | 0.395 |

- Questions per run (order 0): W2: GSM8K 822, BigCodeBench 700; Poisson 1.5 C: GSM8K 415, BigCodeBench 367
- GSM8K / BigCodeBench over all runs of each policy (both schedules, every order run; questions): FCFS 0.917 (3667) / 0.355 (3174); FS 0.916 (3667) / 0.344 (3174); Oracle 0.919 (3667) / 0.353 (3174); DWS 0.916 (3667) / 0.351 (3174); SPF 0.921 (1237) / 0.350 (1067); MLFQ 0.920 (1237) / 0.365 (1067)
- Each policy against FCFS on the same requests (every order both ran, exact McNemar): 20 tests, 4 at p < 0.05 (FS BigCodeBench W2: FCFS only 158, FS only 120, p 0.0263; SPF BigCodeBench W2: FCFS only 64, SPF only 36, p 0.0066; MLFQ BigCodeBench W2: FCFS only 61, MLFQ only 38, p 0.0265; DWS GSM8K Poisson 1.5 C: FCFS only 28, DWS only 47, p 0.0370), 0 below 0.05 / 20 (Bonferroni); texts equal to FCFS's: 9–10% of the requests

**LLaDA2.1-mini** (RS1).

| policy | W2: mean (s) | P90 (s) | GSM8K | BigCodeBench | Poisson 1.5 C: mean (s) | P90 (s) | GSM8K | BigCodeBench |
|---|---|---|---|---|---|---|---|---|
| FCFS | 69.6 | 128.8 | 0.922 | 0.337 | 48.5 | 76.0 | 0.933 | 0.354 |
| FS | 19.0 | 73.6 | 0.917 | 0.334 | 14.5 | 50.9 | 0.923 | 0.357 |
| Oracle | 16.2 | 52.9 | 0.921 | 0.339 | 12.2 | 29.9 | 0.930 | 0.373 |
| DWS | 41.0 | 126.6 | 0.923 | 0.350 | 27.5 | 89.4 | 0.928 | 0.324 |
| SPF | 75.3 | 194.9 | 0.912 | 0.353 | 49.6 | 115.7 | 0.947 | 0.346 |
| MLFQ | 47.2 | 141.5 | 0.921 | 0.354 | 29.2 | 91.5 | 0.935 | 0.341 |

- Questions per run (order 0): W2: GSM8K 822, BigCodeBench 700; Poisson 1.5 C: GSM8K 415, BigCodeBench 367
- GSM8K / BigCodeBench over all runs of each policy (both schedules, every order run; questions): FCFS 0.918 (3667) / 0.322 (3174); FS 0.911 (3667) / 0.327 (3174); Oracle 0.919 (3667) / 0.327 (3174); DWS 0.915 (3667) / 0.324 (3174); SPF 0.924 (1237) / 0.351 (1067); MLFQ 0.926 (1237) / 0.350 (1067)
- Each policy against FCFS on the same requests (every order both ran, exact McNemar): 20 tests, 0 at p < 0.05, 0 below 0.05 / 20 (Bonferroni); texts equal to FCFS's: 6–8% of the requests

**LLaDA2.2-mini** (RS1).

| policy | W2: mean (s) | P90 (s) | GSM8K | BigCodeBench | Poisson 1.5 C: mean (s) | P90 (s) | GSM8K | BigCodeBench |
|---|---|---|---|---|---|---|---|---|
| FCFS | 43.8 | 82.3 | 0.926 | 0.316 | 29.4 | 46.4 | 0.930 | 0.349 |
| FS | 14.3 | 53.1 | 0.917 | 0.324 | 10.0 | 33.0 | 0.933 | 0.365 |
| Oracle | 12.0 | 43.9 | 0.917 | 0.327 | 9.1 | 25.8 | 0.911 | 0.360 |
| DWS | 27.9 | 83.4 | 0.925 | 0.323 | 18.5 | 59.5 | 0.925 | 0.368 |
| SPF | 47.9 | 126.1 | 0.915 | 0.336 | 30.9 | 73.1 | 0.928 | 0.373 |
| MLFQ | 34.5 | 86.1 | 0.918 | 0.341 | 20.7 | 59.6 | 0.930 | 0.360 |

- Questions per run (order 0): W2: GSM8K 822, BigCodeBench 700; Poisson 1.5 C: GSM8K 415, BigCodeBench 367
- GSM8K / BigCodeBench over all runs of each policy (both schedules, every order run; questions): FCFS 0.918 (3667) / 0.315 (3174); FS 0.914 (3667) / 0.322 (3174); Oracle 0.918 (3667) / 0.313 (3174); DWS 0.915 (3667) / 0.318 (3174); SPF 0.919 (1237) / 0.349 (1067); MLFQ 0.922 (1237) / 0.348 (1067)
- Each policy against FCFS on the same requests (every order both ran, exact McNemar): 20 tests, 1 at p < 0.05 (FS GSM8K W2: FCFS only 79, FS only 55, p 0.0465), 0 below 0.05 / 20 (Bonferroni); texts equal to FCFS's: 7–8% of the requests

**Diffusion-Gemma** (RS2).

| policy | W2: mean (s) | P90 (s) | GSM8K | BigCodeBench | Poisson 1.5 C: mean (s) | P90 (s) | GSM8K | BigCodeBench |
|---|---|---|---|---|---|---|---|---|
| FCFS | 196.5 | 355.8 | 0.951 | 0.446 | 77.2 | 118.7 | 0.947 | 0.458 |
| FS | 47.9 | 192.0 | 0.956 | 0.446 | 19.7 | 71.2 | 0.962 | 0.458 |
| Oracle | 38.2 | 164.9 | 0.960 | 0.449 | 16.3 | 62.4 | 0.947 | 0.398 |
| DWS | 110.4 | 338.7 | 0.951 | 0.443 | 42.6 | 131.0 | 0.971 | 0.398 |
| SPF | 155.3 | 403.5 | 0.949 | 0.446 | 65.6 | 137.0 | 0.952 | 0.458 |
| MLFQ | 140.0 | 268.5 | 0.951 | 0.443 | 58.5 | 85.7 | 0.943 | 0.452 |

- Questions per run (order 0): W2: GSM8K 822, BigCodeBench 700; Poisson 1.5 C: GSM8K 209, BigCodeBench 166
- GSM8K / BigCodeBench over all runs of each policy (both schedules, every order run; questions): FCFS 0.953 (3019) / 0.427 (2614); FS 0.958 (3019) / 0.431 (2614); Oracle 0.954 (3019) / 0.425 (2614); DWS 0.954 (3019) / 0.424 (2614); SPF 0.950 (1031) / 0.448 (866); MLFQ 0.950 (1031) / 0.445 (866)
- Each policy against FCFS on the same requests (every order both ran, exact McNemar): 20 tests, 1 at p < 0.05 (DWS BigCodeBench Poisson 1.5 C: FCFS only 41, DWS only 19, p 0.0062), 0 below 0.05 / 20 (Bonferroni); texts equal to FCFS's: 5–8% of the requests

**Nemotron-14B** (RS3b; BigCodeBench not graded).

| policy | W2: mean (s) | P90 (s) | GSM8K | BigCodeBench | Poisson 1.5 C: mean (s) | P90 (s) | GSM8K | BigCodeBench |
|---|---|---|---|---|---|---|---|---|
| FCFS | 392.1 | 705.9 | 0.926 | — | 210.2 | 362.2 | 0.919 | — |
| FS | 126.6 | 469.8 | 0.938 | — | 79.9 | 242.0 | 0.926 | — |
| Oracle | 109.1 | 409.7 | 0.938 | — | 74.8 | 220.8 | 0.934 | — |
| DWS | 266.8 | 653.0 | 0.911 | — | 149.4 | 404.6 | 0.912 | — |
| SPF | 429.3 | 1050.3 | 0.926 | — | 219.1 | 456.8 | 0.926 | — |
| MLFQ | 345.7 | 922.9 | 0.932 | — | 169.9 | 424.2 | 0.919 | — |

- Questions per run (order 0): W2: GSM8K 336; Poisson 1.5 C: GSM8K 136
- GSM8K over all runs of each policy (both schedules, every order run; questions): FCFS 0.919 (1364); FS 0.934 (1364); Oracle 0.934 (1364); DWS 0.918 (1364); SPF 0.926 (472); MLFQ 0.928 (472)
- Each policy against FCFS on the same requests (every order both ran, exact McNemar): 10 tests, 2 at p < 0.05 (FS GSM8K W2: FCFS only 17, FS only 35, p 0.0175; Oracle GSM8K W2: FCFS only 18, Oracle only 36, p 0.0198), 0 below 0.05 / 10 (Bonferroni); texts equal to FCFS's: 10–21% of the requests

## Results table (the paper's Table 2 source)

`m8/judge/result_table.py --rerun` -> `m8/rerun/result_table_rerun.md` (2026-11-07), copied here. Order 0 of every run; W2 = BurstGPT W2 at 0.5 C, P1.5 / P2.0 = Poisson at 1.5 / 2.0 C (user, 2026-11-04: "这些都写进result里，就列这样一个表就行了", the layout of DWISE's Table 2). Mean latency over the measured requests (the first 10% of arrivals dropped); throughput = completed requests / (last completion - first arrival), which follows a fixed schedule's rate; SLO attainment at s = 5 (LLaDA) or 10 (Diffusion-Gemma, Nemotron) x the light load's latency per block (each model's reference the larger of the earlier engine's and `f502990`'s since 2026-11-07: Diffusion-Gemma's `g_f502990`); accuracy FCFS / FS over the requests each run completed; Opus 5.5 score = Claude Opus 5.5 judging FCFS's and FS's answers to the same request side by side (W2 only), scored per pair: a win 3 points, a tie 1, a loss 0, out of 3 points a pair (100 = every pair won; equal quality gives equal scores); p: the sign test over the pairs one side won.

Columns: the short workload from RS1 (LLaDA), RS2 (Diffusion-Gemma) and RS3b (Nemotron); the mixed workload from RM2 (Diffusion-Gemma) and RM3 (Nemotron), and the LLaDA models' from J5 (earlier baselines) until RM1 + RM1b. BigCodeBench is not graded for RS3b, RM2 and RM3 (–). The Opus 5.5 rows compare the earlier runs' FCFS and FS (JH2, J3c, J4b; J5, J6gb, J6c).

**Short workload (settings 1-2)**

| | LLaDA2.0-mini W2 | LLaDA2.0-mini P1.5 | LLaDA2.1-mini W2 | LLaDA2.1-mini P1.5 | LLaDA2.2-mini W2 | LLaDA2.2-mini P1.5 | Nemotron-14B W2 | Nemotron-14B P1.5 | Diffusion-Gemma W2 | Diffusion-Gemma P1.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| *Mean latency (s) ↓* | | | | | | | | | | |
| FCFS | 75.3 | 55.1 | 69.6 | 48.5 | 43.8 | 29.4 | 392.1 | 210.2 | 196.5 | 77.2 |
| SPF | 79.5 | 51.2 | 75.3 | 49.6 | 47.9 | 30.9 | 429.3 | 219.1 | 155.3 | 65.6 |
| MLFQ | 63.4 | 35.2 | 47.2 | 29.2 | 34.5 | 20.7 | 345.7 | 169.9 | 140.0 | 58.5 |
| DWS | 53.0 | 36.2 | 41.0 | 27.5 | 27.9 | 18.5 | 266.8 | 149.4 | 110.4 | 42.6 |
| FlowServe (FS) | **31.5** | **21.8** | **19.0** | **14.5** | **14.3** | **10.0** | **126.6** | **79.9** | **47.9** | **19.7** |
| Oracle (reference) | 26.9 | 19.7 | 16.2 | 12.2 | 12.0 | 9.1 | 109.1 | 74.8 | 38.2 | 16.3 |
| *Throughput (req/s) ↑* | | | | | | | | | | |
| FCFS | 5.28 | 8.67 | 7.26 | 10.80 | **11.06** | 17.23 | **0.59** | 0.82 | **3.03** | 4.24 |
| SPF | **5.30** | 8.89 | 7.27 | 10.94 | 11.05 | 17.71 | **0.59** | 0.85 | **3.03** | 4.99 |
| MLFQ | 5.27 | 9.08 | **7.28** | 11.37 | 11.05 | 17.81 | **0.59** | 0.85 | **3.03** | 4.93 |
| DWS | 5.27 | 8.62 | 7.23 | 10.84 | 11.04 | 16.72 | **0.59** | 0.83 | **3.03** | 4.24 |
| FlowServe (FS) | 5.27 | **9.58** | 7.27 | **12.86** | **11.06** | **19.42** | **0.59** | **1.03** | **3.03** | **5.86** |
| Oracle (reference) | 5.30 | 9.48 | 7.27 | 12.72 | 11.05 | 19.85 | 0.59 | 1.04 | 3.03 | 5.85 |
| *SLO attainment (%) ↑* | | | | | | | | | | |
| FCFS | 9.1 | 0.1 | 3.8 | 0.0 | 4.4 | 0.0 | 13.5 | 15.2 | 2.8 | 0.0 |
| SPF | 11.3 | 1.2 | 4.1 | 0.0 | 4.8 | 0.0 | 29.7 | 27.2 | 5.4 | 0.0 |
| MLFQ | 8.9 | 2.8 | 4.4 | 0.0 | 4.3 | 0.0 | 18.0 | 22.6 | 5.0 | 0.0 |
| DWS | 14.7 | 10.5 | 3.7 | 0.0 | 4.0 | 0.2 | 30.6 | 41.5 | 6.4 | 1.7 |
| FlowServe (FS) | **59.8** | **56.6** | **57.4** | **52.6** | **54.5** | **51.6** | **73.7** | **80.4** | **50.3** | **46.0** |
| Oracle (reference) | 61.2 | 56.3 | 58.8 | 53.1 | 56.6 | 51.9 | 78.9 | 81.5 | 56.5 | 51.2 |
| *Task accuracy, FCFS / FS (%) ↑* | | | | | | | | | | |
| GSM8K | 91.5 / 90.9 | 91.8 / 93.7 | 92.2 / 91.7 | 93.3 / 92.3 | 92.6 / 91.7 | 93.0 / 93.3 | 92.6 / 93.8 | 91.9 / 92.6 | 95.1 / 95.6 | 94.7 / 96.2 |
| BigCodeBench pass@1 | 38.1 / 36.0 | 36.0 / 39.2 | 33.7 / 33.4 | 35.4 / 35.7 | 31.6 / 32.4 | 34.9 / 36.5 | – | – | 44.6 / 44.6 | 45.8 / 45.8 |
| Opus 5.5 score, alpaca + lmsys | 44.0 / 48.0 (598 pairs, p 0.28; 2 refused by the judge) | – | 44.9 / 47.9 (600 pairs, p 0.43) | – | 44.5 / 47.5 (599 pairs, p 0.43; 1 refused by the judge) | – | 40.5 / 38.0 (599 pairs, p 0.34; 1 refused by the judge) | – | 43.2 / 48.7 (599 pairs, p 0.13; 1 refused by the judge) | – |

**Mixed workload (settings 3-5)**

| | LLaDA2.0-mini W2 | LLaDA2.0-mini P1.5 | LLaDA2.0-mini P2.0 | LLaDA2.1-mini W2 | LLaDA2.1-mini P1.5 | LLaDA2.1-mini P2.0 | LLaDA2.2-mini W2 | LLaDA2.2-mini P1.5 | LLaDA2.2-mini P2.0 | Nemotron-14B W2 | Nemotron-14B P1.5 | Nemotron-14B P2.0 | Diffusion-Gemma W2 | Diffusion-Gemma P1.5 | Diffusion-Gemma P2.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *Mean latency (s) ↓* | | | | | | | | | | | | | | | |
| FCFS | 173.8 | 236.3 | 330.1 | 147.7 | 242.5 | 332.5 | 118.6 | 230.2 | 320.8 | 509.8 | 505.7 | 595.8 | 428.9 | 431.9 | 521.1 |
| SPF | 118.7 | 127.2 | 220.4 | 96.8 | 118.6 | 202.8 | 57.0 | **76.3** | 130.8 | 255.8 | 234.0 | 288.7 | 194.7 | 189.0 | 227.7 |
| MLFQ | 158.5 | 213.7 | 302.5 | 153.9 | 253.4 | 348.2 | 111.4 | 227.7 | 319.0 | 522.7 | 513.0 | 600.5 | 436.8 | 443.1 | 534.6 |
| DWS | 134.7 | 133.7 | 219.7 | 122.0 | 150.7 | 217.3 | 103.4 | 183.0 | 259.4 | 396.5 | 390.0 | 409.2 | 306.4 | 270.9 | 347.7 |
| FlowServe (FS) | **94.2** | **113.2** | **161.0** | **87.2** | **115.5** | **150.2** | **50.1** | 80.7 | **118.8** | **127.0** | **132.2** | **165.7** | **134.1** | **111.7** | **169.8** |
| *Throughput (req/s) ↑* | | | | | | | | | | | | | | | |
| FCFS | **2.08** | 3.70 | 3.72 | **2.32** | 3.73 | 3.74 | 3.01 | 5.32 | 5.28 | 0.24 | 0.29 | 0.28 | **1.22** | 1.72 | 1.73 |
| SPF | **2.08** | **3.83** | 3.73 | **2.32** | **3.81** | **3.80** | **3.02** | **5.83** | **5.77** | **0.25** | 0.36 | 0.36 | **1.22** | 1.92 | 2.01 |
| MLFQ | 2.07 | 3.67 | **3.77** | **2.32** | 3.69 | 3.62 | 3.01 | 5.33 | 5.31 | 0.23 | 0.28 | 0.28 | **1.22** | 1.70 | 1.70 |
| DWS | 2.07 | 3.70 | 3.59 | **2.32** | 3.49 | 3.42 | **3.02** | 5.39 | 5.54 | 0.24 | 0.31 | 0.33 | **1.22** | 1.92 | 1.94 |
| FlowServe (FS) | **2.08** | 3.67 | 3.76 | **2.32** | 3.63 | 3.68 | **3.02** | 5.70 | 5.72 | **0.25** | **0.50** | **0.52** | **1.22** | **2.29** | **2.23** |
| *SLO attainment (%) ↑* | | | | | | | | | | | | | | | |
| FCFS | 11.2 | 0.0 | 0.0 | 9.2 | 0.0 | 0.0 | 8.7 | 0.0 | 0.1 | 8.5 | 4.3 | 3.4 | 2.5 | 0.0 | 0.0 |
| SPF | 20.9 | **21.8** | **21.3** | **21.4** | **16.5** | **19.3** | **20.9** | **9.5** | **8.9** | **45.8** | **48.0** | **40.1** | **21.0** | **16.7** | 0.1 |
| MLFQ | 13.5 | 0.1 | 0.0 | 8.9 | 0.0 | 0.0 | 10.5 | 0.1 | 0.0 | 7.8 | 4.1 | 3.4 | 2.4 | 0.0 | 0.0 |
| DWS | **21.3** | 12.5 | 12.4 | 14.6 | 7.4 | 9.3 | 16.1 | 7.4 | 7.8 | 9.7 | 7.9 | 3.8 | 13.3 | 16.0 | **14.5** |
| FlowServe (FS) | 20.9 | 11.4 | 10.2 | 14.4 | 7.0 | 8.0 | 19.4 | 8.5 | 5.8 | 35.4 | 20.0 | 15.1 | 15.4 | 3.1 | 1.9 |
| *Task accuracy, FCFS / FS (%) ↑* | | | | | | | | | | | | | | | |
| GSM8K | 92.6 / 92.6 | 91.1 / 91.6 | 93.0 / 92.5 | 92.9 / 93.1 | 92.7 / 92.7 | 92.5 / 92.9 | 91.0 / 92.6 | 92.6 / 92.4 | 92.0 / 91.8 | 88.9 / 93.7 | 90.2 / 88.2 | 90.2 / 90.2 | 96.1 / 96.7 | 96.8 / 96.0 | 95.7 / 96.4 |
| BigCodeBench pass@1 | 37.7 / 38.0 | 38.3 / 39.1 | 37.4 / 35.8 | 33.5 / 36.4 | 31.5 / 33.2 | 34.3 / 32.5 | 32.6 / 36.4 | 32.9 / 34.6 | 32.5 / 33.1 | – | – | – | – | – | – |
| LongBench score | 32.3 / 32.3 | 32.8 / 32.1 | 32.1 / 32.4 | 30.2 / 30.6 | 30.0 / 30.0 | 30.0 / 29.9 | 33.6 / 33.2 | 32.5 / 32.5 | 32.6 / 32.4 | 15.5 / 15.3 | 13.8 / 14.4 | 13.8 / 13.2 | 23.9 / 23.8 | 24.5 / 23.8 | 24.2 / 24.0 |
| Long-output length score | 20.8 / 20.3 | 19.1 / 22.6 | 19.8 / 19.4 | 18.1 / 18.7 | 18.1 / 18.6 | 18.3 / 18.9 | 17.7 / 16.2 | 17.2 / 17.5 | 17.3 / 16.5 | 34.4 / 35.2 | 31.2 / 33.0 | 33.9 / 33.2 | 5.9 / 5.7 | 6.0 / 6.0 | 6.1 / 6.1 |
| Opus 5.5 score, alpaca + lmsys | 45.1 / 45.7 (599 pairs, p 0.89; 1 refused by the judge) | – | – | 46.2 / 46.4 (599 pairs, p 1.00; 1 refused by the judge) | – | – | 46.4 / 45.3 (600 pairs, p 0.78) | – | – | 49.5 / 40.3 (206 pairs, p 0.13; 1 refused by the judge) | – | – | 46.0 / 45.5 (600 pairs, p 0.92) | – | – |
| Opus 5.5 score, long-output writing | 45.3 / 50.1 (317 pairs, p 0.40) | – | – | 49.5 / 45.0 (316 pairs, p 0.42; 1 refused by the judge) | – | – | 47.4 / 47.7 (317 pairs, p 1.00) | – | – | 47.5 / 47.5 (54 pairs, p 1.00) | – | – | 51.5 / 47.9 (273 pairs, p 0.58) | – | – |

- Diffusion-Gemma's and Nemotron's mixed columns: RM2 (3690392) and RM3 (3690417), read 2026-11-07; the prompts over the window (Gemma's 13 of W2 and 11 of each Poisson schedule, Nemotron's mix/e00183) are refused under every policy and left out. Judging (`m8/judge/run_judge.sh`): LLaDA2.0 / 2.1 / 2.2 and Diffusion-Gemma 2026-11-04 18:55-22:25, Nemotron's short workload 22:37-22:47, Nemotron's mix 2026-11-05 10:04-10:11; a few lmsys prompts are refused by Claude Code's safety filter and left out. BigCodeBench on J5's mix: jobs 3683008 (W2) and 3683029 (Poisson).
- **FS's speedup does not lower quality** (the purpose of the accuracy rows; user, 2026-11-04: "准确率或者说评分不重要，只是证明加速之后质量不降"). Mixed workload, FS against FCFS on the same requests: the LLaDA models' 36 tests on J5 (3 models x 3 schedules x GSM8K, BigCodeBench, LongBench and the length score; exact McNemar or sign test; `m8/judge/mix_pair_score_4models*.txt`) give no FS drop at p < 0.05 and one FS gain (LLaDA2.0's length score at P1.5, p 0.001); RM2's and RM3's 18 (GSM8K, LongBench, the length score; `m8/rerun/rm23_pair_score_<schedule>.txt`) give one FS drop, Nemotron's LongBench at P2.0 (FS lower on 33 requests, higher on 18; sign test p 0.049; mean −0.61, 95% interval −2.28 to +0.86), none below 0.05 / 18. Short workload (the reruns): 3 of FS's 18 tests below p = 0.05 (two lower, one higher), none below 0.05 / 18 (Accuracy above). The Opus 5.5 scores (15 groups, earlier runs) show no p < 0.05.
- SLO references: each model's attainment is against the larger of its earlier engine's light-load reference and `f502990`'s (user, 2026-11-07: "slo参考选大的那个就行"; Summary, SLO references): P0's `20`, `21`, `22` and `n`, and Diffusion-Gemma's `g_f502990` (0.2805 s). Against `gf` (0.2774 s; 2026-11-06 to 11-07) RS2's FS met 49.7 / 45.2% (short W2 / P1.5) instead of 50.3 / 46.0%, against the older `g` (0.305 s) 54.5 / 52.1% (`m8/rerun/rs2_read_g_gf.txt`, `rs2_read_g.txt`).

## LLaDA2.0-mini

Inputs (`CLAUDE.md` §0): short workload `m8/short/llada20_c2k` (C 10.630); mix `m8/mix/llada20_mix_fi8` (MX1's C 4.866) for RM1, `m8/mix/llada20_mix` (MI2's C 4.172) for J5.

### Short workload: RS1 (current)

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

### Mixed workload: J5 (earlier baselines; RM1 + RM1b replace it)

Earlier baselines: FCFS, SPF and MLFQ with plans of two forwards at R = 1,024; DWS with plans at R = B_f = 128. Tree `src_q73` (archived). RM1 (3687265) and RM1b rerun settings 3–5 on `f502990` with MX1's inputs; J5b (the same on `9b5b5eb`) is in the archive copy.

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

### Latency against load: JL1 (earlier baselines; RL1 replaces it)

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

### Co-design ablations, the guard and the ladder: JX1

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

### Memory pressure: MP1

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

## LLaDA2.1-mini

Inputs: short workload `m8/short/llada21_c2kfv_q73` (C 14.568); mix `m8/mix/llada21_mix_fi8` (C 5.513) for RM1, `m8/mix/llada21_mix` (C 4.668) for J5.

### Short workload: RS1 (current)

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

### Mixed workload: J5 (earlier baselines; RM1 + RM1b replace it)

As LLaDA2.0-mini's J5 block.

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

## LLaDA2.2-mini

Inputs: short workload `m8/short/llada22_c2kfv` (C 22.160); mix `m8/mix/llada22_mix_fi8` (C 7.101; J5b measured 1.033 × C there) for RM1, `m8/mix/llada22_mix` (C 6.04) for J5.

### Short workload: RS1 (current)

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

### Mixed workload: J5 (earlier baselines; RM1 + RM1b replace it)

As LLaDA2.0-mini's J5 block.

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

### Residency: JX1

**JX1, residency on the rerun engine** (job 3679727, GPU 1; as LLaDA2.0-mini's JX1 block, inputs `m8/short/llada22_c2kfv`, order 0). **The paper's residency ablation** ((v1)–(v3) hold; at most 1 request per run with hidden tokens).
- FS at R = 1,024 / arm at R = 128 of the mean, W2 / Poisson 1.5 C (P99): FCFS 0.495 / 0.457 (1.354 / 1.426), A 0.773 / 0.762 (0.974 / 1.006), + mask vector 0.780 / 0.737 (0.992 / 1.008), FS 0.760 / 0.730 (0.986 / 0.969). FS at R = 1,024: 14.56 / 9.57 s.
- (a2) holds: FS(R 128) / FS(R 1,024) of the mean 1.317 / 1.370. At R = 128, FS is 1.7 / 4.2% slower than A; at R = 1,024, JH2's ladder (order 0) has FS 1.05× faster than A in the geometric mean.

## Diffusion-Gemma 26B-A4B

Inputs: short workload `m8/short/gemma_c2k_fi8` (GS1 on `9b5b5eb`, C 6.059); SLO reference `g_f502990` 0.2805 s (RS3b's light load on `f502990`, the larger of it and GS1's `gf` 0.2774 s; user, 2026-11-07); mix `m8/mix/gemma_mix` (MG1b on `9b5b5eb`, C 2.451; no capacity reference on `f502990` yet).

### Short workload: RS2 (current)

**RS2, settings 1–2 against baselines without the two main ideas** (job 3686037, code `f502990` with `FI8=auto GFULL8=1` and GS1's inputs (C 6.059), 2026-11-05 22:06 to 11-06 01:38 CST (3:32 of 5:07): GPU 0 the capacity reference, order 0, SPF and MLFQ; GPU 1 the capacity reference and orders 1–2; `m8/rerun/submit_rs2.sh`, rules written before the job; reader `m8/sched/sched_read.py main --model g` -> `m8/rerun/rs2_read_g.txt`, absolute latencies against J3c `m8/rerun/rs2_abs_g.txt`, full-precision ratios `m8/rerun/rs2_full_g.txt`; user, 2026-11-05: "五个模型全部重跑"). FS and the Oracle as in J3c (R = 128, plans of two forwards); FCFS and DWS block-synchronous at R = B_f = 32; SPF and MLFQ block-synchronous at R = 128; `CONFIG.md` 2.1. **These replace J3c as Diffusion-Gemma's settings 1–2 and their baselines** (the rule: (v1) holds).
- (v1) Every request completed, with no server error; pretest 80 passed. GSM8K 0.929–0.975 per run; none more than 0.03 below FCFS's or FS's.
- (v2) The capacity references (FCFS on FS's engine, 1,000 requests at t = 0): 5.956 (GPU 0) and 6.111 (GPU 1) = 0.983 and 1.009 × GS1's C 6.059, within 3%. `m8/sched/sched_read.py` compares them with the run's own C since 2026-11-06 (`run_c`) and prints these values; `m8/rerun/rs2_read_g.txt` was written before that change and shows 1.010 and 1.036 against FV6's 5.899, with a wrong "loads moved".
- FCFS / policy of the mean in orders 0 / 1 / 2:

  | schedule | FS | P90 of FS | Oracle | DWS | SPF (o0) | MLFQ (o0) |
  |---|---|---|---|---|---|---|
  | W2 (setting 1) | **4.103 / 3.961 / 3.718** | 1.854 / 1.761 / 1.703 | 5.140 / 4.973 / 4.842 | 1.781 / 1.737 / 1.712 | 1.265 | 1.404 |
  | Poisson 1.5 C (setting 2) | **3.926 / 3.939 / 3.643** | 1.668 / 1.763 / 1.676 | 4.731 / 4.763 / 4.514 | 1.811 / 1.905 / 1.755 | 1.176 | 1.320 |

- The gain rule holds on both schedules (geometric means 3.924 and 3.833): every interval of the mean excludes 1. FS's P90 is 1.703–1.854× better than FCFS's on W2 and 1.668–1.763× at Poisson 1.5 C, every interval above 1.
- FS takes 75% (W2) and 78% (Poisson 1.5 C) of the Oracle's gain in order 0.
- Baseline / FS of the mean: DWS 2.172–2.304 on W2 and 2.068–2.168 at Poisson 1.5 C, every interval above 1; SPF 3.243 and 3.338; MLFQ 2.922 and 2.974.
- SLO attainment within 10× the light load's per-block latency (reference `g_f502990`; user, 2026-11-07), order 0, W2 / Poisson 1.5 C: FCFS 2.8% / 0%, FS 50.3% / 46.0%, Oracle 56.5% / 51.2%, DWS 6.4% / 1.7%, SPF 5.4% / 0%, MLFQ 5.0% / 0% (`m8/rerun/rs2_read_g_g_f502990.txt`; against `gf` (2026-11-06 to 11-07) FS 49.7% / 45.2%, against the older `g` 54.5% / 52.1%; FCFS unchanged).
- Against J3c's absolute means (same schedule and order): FS 0.982–1.018× and the Oracle 0.993–1.053×; FCFS 1.929–2.363×, DWS 2.031–2.242×, SPF 1.514 / 1.513×, MLFQ 1.602 / 1.521× (W2 / Poisson 1.5 C). FCFS's mean is 195.69–205.23 s on W2 and 72.43–77.19 s at Poisson 1.5 C (J3c: 83.16–93.15 and 35.13–40.03 s); FS's 47.90–55.19 and 18.44–19.88 s. The ratios rise because the baselines lost the two ideas; FS runs as before.
- w over full-row time 0.98.
- Who pays (`m8/rerun/who_pays.py` -> `m8/rerun/rs2_who_g.txt`; output-length quintiles of FCFS's requests): order 0, W2, mean latency per quintile FCFS 196.8 / 184.3 / 202.7 / 202.2 / 196.6 s, FS 26.1 / 19.0 / 19.0 / 43.2 / 131.9 s, DWS 46.1 / 43.2 / 67.6 / 126.9 / 267.4 s (Poisson 1.5 C: FCFS 76.4 / 78.8 / 75.5 / 77.1 / 78.2, FS 4.6 / 5.2 / 10.2 / 16.6 / 61.6 s). Over the orders and schedules, the longest quintile's mean under FS is 0.671–0.788× FCFS's (J3c, order 0: 1.486× on W2, 1.314× at Poisson 1.5 C), FS's P90 0.539–0.600× and its P99 0.902–1.117× FCFS's; 82% (W2) and 90% (Poisson 1.5 C) of FS's slowest 10% come from the two longest quintiles (order 0).
- Accuracy (`m8/sched/acc_table.py` -> `m8/rerun/rs2_acc_g.txt`; BigCodeBench graded by job 3687264 on spr, 2026-11-06 01:40–02:04): pooled over every run of a policy (SPF and MLFQ: order 0 only), GSM8K / BigCodeBench FCFS 0.953 / 0.427, FS 0.958 / 0.431, the Oracle 0.954 / 0.425, DWS 0.954 / 0.424, SPF 0.950 / 0.448, MLFQ 0.950 / 0.445. 1 of the 20 McNemar tests against FCFS is below p = 0.05, none below 0.05 / 20: DWS's BigCodeBench at Poisson 1.5 C (FCFS only 41, DWS only 19, p 0.0062; J3c's same test went the other way, FCFS only 17, DWS only 38). 5–8% of the texts equal FCFS's. RS2's FS and Oracle runs carry J3c's tags (same engine and flags), so 3687264 rewrote their grade files in `m8/acc/bcb`; J3c's twelve are in `m8/acc/bcb/j3c_before_rs2_1106/`.

### Mixed workload: RM2 (current)

**RM2, settings 3–5 against baselines without the two main ideas** (job 3690392, code `f502990` with J6gb's variables (`FI8=auto GFULL8=1 GWIN=1 KVBUDGET=1088 CAPBS=1..32`) and MG1b's inputs (C 2.451), 2026-11-06 21:13 to 11-07 01:09 CST (3:55 of 10:00), one order: GPU 0 W2, GPU 1 Poisson 1.5 and 2.0 C, no capacity reference (as J6gb); `m8/rerun/submit_rm2b.sh` (the lanes and rules of `submit_rm2.sh`, written before the job, with DWS without the refresh at block boundaries); reader `m8/mixgn/j6b_read.py g` -> `m8/rerun/rm2_read_g.txt` and, with the SLO reference `g_f502990`, `rm2_read_g_g_f502990.txt`; hidden tokens `m8/rerun/rm2_hidden_g.txt`; accuracy `m8/rerun/rm23_pair_score_<schedule>.txt`). FS as in J6gb (R = 128); FCFS and DWS block-synchronous at R = B_f = 32; SPF and MLFQ block-synchronous at R = 128. **These replace J6gb as Diffusion-Gemma's mixed results** (the rule: (v1) holds; J6gb is in `archive/2026-11-07/result.before_rs3b_rm2_rm3.md`).
- (v1) Every request completed with no server error, except the prompts longer than the window: 13 of W2's 3,309 and 11 of each Poisson schedule's 2,500, the same requests under every policy as in J6gb.
- Hidden output tokens (`m8/mixgn/hidden_tokens.py`): at most 1 request per run; 1–2% of the output tokens are not in the text (J6gb's level).
- Policy / FS of the mean (of the P90 in parentheses); every interval of the mean above 1:

  | schedule | FCFS / FS | SPF / FS | DWS / FS | MLFQ / FS |
  |---|---|---|---|---|
  | W2 (setting 3) | **3.199** [3.004, 3.425] (1.556) | 1.452 (1.381) | 2.285 (1.489) | 3.258 (1.580) |
  | Poisson 1.5 C (setting 4) | **3.866** [3.549, 4.216] (1.385) | 1.691 (1.399) | 2.424 (1.346) | 3.965 (1.413) |
  | Poisson 2.0 C (setting 5) | **3.070** [2.869, 3.293] (1.394) | 1.341 (1.194) | 2.048 (1.289) | 3.149 (1.432) |

- Against J6gb (same inputs and order): FS's mean is 0.98–1.01× J6gb's (W2 134.1 s against 136.7 s), FCFS's 1.50–1.82× (W2 428.9 s against 235.6 s). J6gb's FCFS / FS was 1.723, 2.177 and 2.067.
- Mean latency per class, FCFS → FS (W2 / 1.5 C / 2.0 C): short 435 → 31 s, 434 → 13 s, 524 → 30 s; long contexts 427 → 239 s, 434 → 226 s, 523 → 313 s; long outputs 408 → 153 s, 411 → 82 s, 495 → 226 s. SPF serves the short requests in 7–15 s and the long outputs in 14–47 s, the long contexts in 412–500 s; DWS's long outputs wait 756–858 s.
- SLO attainment at s = 10 (reference `g_f502990`), W2 / 1.5 C / 2.0 C (%): FCFS 2.5 / 0.0 / 0.0, SPF 21.0 / 16.7 / 0.1, FS 15.4 / 3.1 / 1.9, DWS 13.3 / 16.0 / 14.5, MLFQ 2.4 / 0.0 / 0.0. SPF and DWS meet more than FS: SPF's short and long-output requests finish first, DWS's long contexts.
- Accuracy, FCFS against FS on the same requests (`m8/judge/mix_pair_score.py --rerun`; W2 / 1.5 C / 2.0 C): GSM8K 0.961 / 0.967, 0.968 / 0.960, 0.957 / 0.964; LongBench FS − FCFS −0.05, −0.69 (95% interval −1.39 to +0.01), −0.18; the length score −0.13, −0.03, −0.01; no test at p < 0.05. BigCodeBench not graded.
- w over full-row time 0.89 (W2), 0.88 (Poisson).

## Nemotron-Labs-Diffusion-14B

Inputs: short workload `m8/short/nemotron_c4k_f502` (C 1.163, δ 2.329, from RS3's two capacity references; RS3b), RS3 ran `m8/short/nemotron_c4k_q86` (C 1.056, measured on `src_q86`); mix `m8/mix/nemotron_mix` (MN1d on `f502990`, C 0.484). The SLO reference is `n` (0.4519 s, P0's: job 3665880, tree `src_q88`, whose Nemotron code is `src_q86`'s), the larger of it and RS3b's `nf` (0.4490 s on `f502990`; user, 2026-11-07).

### Short workload: RS3b (current)

**RS3b, settings 1–2 against baselines without the two main ideas, at `f502990`'s C** (job 3690801, code `f502990` with `FI8=auto` and `m8/short/nemotron_c4k_f502`'s inputs (C 1.163 and δ 2.329 from RS3's capacity references; the schedules rebuilt at C, the costs, profiles and the Oracle's and DWS's tables RS3's), 2026-11-07 05:29–13:13 CST (7:44 of 11:07): GPU 0 W2 orders 0–1, SPF and MLFQ on W2; GPU 1 W2 order 2, Poisson orders 0–2, SPF and MLFQ on Poisson, then the five light loads (SLO references) and the check (ab); `m8/rerun/submit_rs3b.sh`, rules written before the job; reads `m8/rerun/rs3b_read_nf.txt` (SLO `nf`) and `rs3b_read_nf_n.txt` (SLO `n`), `rs3b_full_nf.txt`, `rs3b_who_nf.txt`, `rs3b_hidden_nf.txt`, `rs3b_acc_nf.txt`). As RS3: FS and the Oracle (R = 1,024, the masked head), FCFS and DWS (block loop, R = B_f = 64, no masked head; DWS without the refresh at block boundaries) in three orders, SPF and MLFQ (block loop, R = 1,024) in order 0. **These replace RS3 and J4b as Nemotron's settings 1–2** (the rule: (v1) holds).
- (v1) PASS: every request completed, with no server error. Hidden-token runaways 0–3 a run (RS3's level). GSM8K 0.904–0.948 per run; none more than 0.03 below FCFS's; two more than 0.03 below FS's: FCFS order 1 on W2 (0.904 against 0.941) and DWS order 2 at Poisson (0.905 against 0.948).
- (v2) No capacity reference in the job (as written): the loads stand as C 1.163, the mean of RS3's two references on this engine. W2 has 1,570 arrivals over 45.0 min (RS3: 1,426).
- FCFS / policy of the mean in orders 0 / 1 / 2:

  | schedule | FS | P90 of FS | Oracle | DWS | SPF (o0) | MLFQ (o0) |
  |---|---|---|---|---|---|---|
  | W2 (setting 1) | **3.096 / 3.329 / 2.948** | 1.502 / 1.536 / 1.456 | 3.595 / 3.784 / 3.315 | 1.470 / 1.442 / 1.346 | 0.913 | 1.134 |
  | Poisson 1.5 C (setting 2) | **2.632 / 2.959 / 2.575** | 1.497 / 1.698 / 1.379 | 2.811 / 3.107 / 2.823 | 1.407 / 1.472 / 1.384 | 0.959 | 1.237 |

- The gain rule holds on both schedules (geometric means 3.120 and 2.717), every interval of the mean excluding 1. FS takes 81% (W2) and 90% (Poisson) of the Oracle's gain in order 0. The formula's w is 0.98–0.99.
- Baseline / FS of the mean: DWS 2.106 / 2.309 / 2.191 on W2 and 1.871 / 2.010 / 1.861 at Poisson, every interval above 1; SPF 3.390 and 2.744; MLFQ 2.729 and 2.128.
- Who pays: FS beats FCFS in every output-length quintile (order 0, W2: FCFS 357 / 353 / 346 / 380 / 523 s, FS 16 / 39 / 81 / 127 / 369 s); over the orders the longest quintile's mean under FS is 0.595–0.705× FCFS's, FS's P90 0.589–0.725× and its P99 0.840–0.920× FCFS's.
- SLO attainment (s = 2 / 5 / 10, order 0) against `n` (0.4519 s): W2 FCFS 2.5 / 4.9 / 13.5% → FS 12.5 / 30.7 / 73.7%; Poisson 0.0 / 0.0 / 15.2% → 1.7 / 23.1 / 80.4%. At s = 10 the Oracle 78.9% / 81.5%, DWS 30.6% / 41.5%, SPF 29.7% / 27.2%, MLFQ 18.0% / 22.6%. Against `nf` (0.4490 s) FS's are 73.5% and 80.2%.
- Accuracy (`acc_table.py`, section above): pooled GSM8K FCFS 0.919, FS 0.934, the Oracle 0.934, DWS 0.918, SPF 0.926, MLFQ 0.928 (SPF and MLFQ: order 0 only). 2 of the 10 McNemar tests against FCFS are below p = 0.05, both above FCFS: FS's GSM8K on W2 (FCFS only 17, FS only 35, p 0.0175) and the Oracle's (p 0.0198); none below 0.05 / 10. 10–21% of the texts equal FCFS's. BigCodeBench: not graded.
- Against RS3 at the moved loads (below): RS3b's FCFS / FS is within −8% to +9% of RS3's in each order and schedule.

### Short workload: RS3 (the same comparison at the moved loads)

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
- SLO attainment (s = 2 / 5 / 10, order 0), against the light-load reference `n` (P0's, on `src_q88`; the larger of it and RS3b's `nf`): W2 FCFS 4.6 / 8.3 / 17.1% → FS 19.5 / 37.5 / 79.0%; Poisson 0.0 / 0.0 / 15.7% → 2.2 / 24.8 / 84.6%.
- Accuracy (`acc_table.py`, section above): pooled GSM8K FCFS 0.918, FS 0.927, the Oracle 0.929, DWS 0.926, SPF 0.927, MLFQ 0.902 (SPF and MLFQ: order 0 only). 1 of the 10 McNemar tests against FCFS is below p = 0.05, none below 0.05 / 10: DWS's GSM8K on W2 (FCFS only 15, DWS only 33, p 0.0133). 10–18% of the texts equal FCFS's.
- BigCodeBench: not graded yet (RS3's tags carry `fi8a`, so its grade files do not collide with J4b's).
- **Decision:** RS3b (`m8/rerun/submit_rs3b.sh`, written 2026-11-06 before the job) reruns these entries at C 1.163 (`m8/short/nemotron_c4k_f502`: the mean of these two references; δ 2.329 from the same runs; schedules rebuilt; the costs, profiles, Oracle and DWS's tables unchanged) with the light-load SLO reference added; if its (v1) holds, RS3b replaces RS3 and J4b, and RS3 stays here as the same comparison at 0.45 C / 1.38 C. RS3b's (v1) held (read 2026-11-07, above).

### Mixed workload: RM3 (current)

**RM3, settings 3–5 against baselines without the two main ideas** (job 3690417, code `f502990`, MN1d's inputs (C 0.484 req/s), 2026-11-07 01:09–05:29 CST (4:20 of 10:11), one order: GPU 0 W2, GPU 1 Poisson 1.5 and 2.0 C, no capacity reference (as J6c); `m8/rerun/submit_rm3.sh`, rules written before the job; readers `m8/mixgn/j6b_read.py n` -> `m8/rerun/rm3_read_n.txt` and `m8/mixgn/j6c_hidden.py` -> `m8/rerun/rm3_hidden_n.txt`; accuracy `m8/rerun/rm23_pair_score_<schedule>.txt`). FS as in J6c (R = 1,024, B_f = 64, the masked head); FCFS and DWS block-synchronous at R = B_f = 64, SPF and MLFQ at R = 1,024, all without the masked head, DWS without the refresh at block boundaries. **These replace J6c as Nemotron's mixed results** (the rule: (v1) holds). J6c and its analysis of FS's small gain under the earlier baselines are in `archive/2026-11-07/result.before_rs3b_rm2_rm3.md`.
- (v1) Every request completed with no server error, except mix/e00183 (over the window), refused under every policy and schedule as in J6c.
- (h) PASS: 5–14 hidden runaways per run, none within the split NaN's reach (J6c: 6–19).
- Policy / FS of the mean (of the P90 in parentheses); every interval of the mean above 1:

  | schedule | FCFS / FS | SPF / FS | DWS / FS | MLFQ / FS |
  |---|---|---|---|---|
  | W2 (setting 3) | **4.013** [3.607, 4.490] (1.945) | 2.013 (2.064) | 3.121 (2.044) | 4.115 (1.953) |
  | Poisson 1.5 C (setting 4) | **3.824** [3.416, 4.323] (2.169) | 1.770 (2.080) | 2.950 (2.254) | 3.880 (2.196) |
  | Poisson 2.0 C (setting 5) | **3.595** [3.224, 4.028] (2.071) | 1.742 (1.932) | 2.469 (1.928) | 3.623 (2.087) |

- Against J6c (same inputs, engine and order): FS's mean is 0.97–1.05× J6c's (W2 127.1 s against 121.0 s), FCFS's 2.63–3.26× (W2 509.8 s against 156.6 s): the baselines lost the two ideas and the masked head. J6c's FCFS / FS was 1.294, 1.181 and 1.329.
- Mean latency per class on W2 (s; short / long context / long output; n 294 / 243 / 50): FCFS 468.7 / 511.9 / 741.0, SPF 55.6 / 498.8 / 252.0, FS 80.1 / 145.1 / 315.6, DWS 402.7 / 288.1 / 887.3, MLFQ 478.7 / 519.8 / 795.8.
- SLO attainment at s = 10 (reference `n`), W2 / 1.5 C / 2.0 C (%): FCFS 8.5 / 4.3 / 3.4, SPF 45.8 / 48.0 / 40.1, FS 35.4 / 20.0 / 15.1, DWS 9.7 / 7.9 / 3.8, MLFQ 7.8 / 4.1 / 3.4. SPF meets more than FS: its short and long-output requests finish first.
- Accuracy, FCFS against FS on the same requests (W2 / 1.5 C / 2.0 C): GSM8K 0.889 / 0.937, 0.902 / 0.882, 0.902 / 0.902; LongBench FS − FCFS −0.25, +0.62, −0.61; the length score +0.77, +1.80, −0.78. One test below p = 0.05: LongBench at Poisson 2.0 C, FS lower on 33 requests and higher on 18 (sign test p 0.049; mean −0.61, 95% interval −2.28 to +0.86); none of RM2's and RM3's 18 tests below 0.05 / 18. BigCodeBench not graded.
- w over full-row time 0.97 (W2), 0.99 (Poisson).

### The mix at B_f = 32: NB32 (earlier baselines)

**NB32, the mix at B_f = 32 rows** (job 3684693, code `f502990`, 2026-11-05 11:35–12:33 CST, v572-233; `m8/mixgn/submit_nb32.sh`, rules written before the job; reader `m8/mixgn/nb32_read.py` -> `m8/mixgn/nb32_read_3684693.txt`; user: "可以，那就把B_f降到32吧"). J6c's entries with only FWD=32 and CAPBS=1..32; MN1d's inputs; FCFS and FS on Poisson 1.5 C (GPU 0) and 2.0 C (GPU 1, after FCFS's capacity). **DECISION: the explanation holds** (J6c's "Why FS gains less here", archived with J6c in `archive/2026-11-07/result.before_rs3b_rm2_rm3.md`). Its FCFS has the earlier baselines' plans; RM3's baselines without the two ideas give FCFS / FS 3.824 / 3.595 at B_f = 64.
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
- The paper keeps B_f = 64 (user, 2026-11-05: "算了就64吧") and reports these two ratios as the analysis.

### fi8 on Nemotron: which earlier runs are valid

- Before `f502990`, fi8 produced hidden-token runaways on Nemotron: outputs that end at their token limit with a short text followed by tokens that decode to nothing. Its device split ranges lacked FlashInfer's causal guard, so a commit block straddling key 128 got NaN in split launches (ND1 3678630, NS1 3682032; `m8/mixgn/fi8_straddle_check.py`).
- `f502990` fixes it (NF1 3682802, `m8/mixgn/nf1_read_3682802.txt`): hidden 0 / 0 / 2 on 3B / 8B / 14B against FA4's 0 / 3 / 3, none at the straddling block.
- So J6nb, J6nd and MN1c (fi8 on `9b5b5eb`) are not valid; J6c, MN1d, NB32, RS3, RS3b and RM3 (on `f502990`) are. Runs check it with `m8/mixgn/hidden_tokens.py` (RS3 and RS3b: 0–3 a run, `m8/rerun/rs3_hidden_n.txt`, `rs3b_hidden_nf.txt`) or `j6c_hidden.py` (RM3: none within the NaN's reach).

## SLO scale (Figure sloscale; earlier runs)

Computed on the Results table's runs of 2026-11-05 (JH2, J3c, J4b; J5, J6gb, J6c: the earlier baselines) with the references `g` and `n`; to be recomputed on the reruns. User, 2026-11-05: "先把不需要GPU的做了" (DistServe's second view).

`m8/slo/slo_scale.py` -> `m8/slo/slo_scale.json` and `slo_scale.txt`: the results table's runs (order 0, measured requests), attainment(s) = share with latency per output block <= s x the light load's (`m8/sched/slo_ref.json`, Gemma `g`, Nemotron `n`); s90 = the smallest s with 90% attainment. Figure `m8/paper/fig_slo_scale.py` (paper Figure sloscale, Poisson 1.5 C, sources.md S98).

| setting | LLaDA2.0 | LLaDA2.1 | LLaDA2.2 | Diffusion-Gemma | Nemotron-14B |
|---|---|---|---|---|---|
| short W2: FCFS s90 / FS s90 | 4.97 | 5.31 | 4.47 | 1.85 | 5.95 |
| short P1.5: FCFS s90 / FS s90 | 6.95 | 5.83 | 5.40 | 2.17 | 4.17 |
| short P1.5: FS s90 / Oracle s90 | 1.32 | 1.22 | 1.26 | 1.51 | 1.43 |
| short P1.5: DWS s90 / FS s90 | 1.89 | 1.58 | 1.44 | 1.06 | 1.21 |
| mixed P1.5: attainment at s = 30, FS / SPF / DWS / FCFS (%) | 78.7 / 76.0 / 68.1 / 12.5 | 73.0 / 76.3 / 58.3 / 2.4 | 79.3 / 79.5 / 43.2 / 2.8 | 64.1 / 58.7 / 38.1 / 0.0 | 89.6 / 88.1 / 86.0 / 56.5 |
| mixed P1.5: s90 (FS, DWS, SPF) | 139, 108, 933 | 340, 235, >1000 | >1000, 713, >1000 | >1000, 715, >1000 | 31, 40, 51 |

- On the mix, SPF has the highest attainment at s = 5 and 10 on the LLaDA models and Nemotron (it admits short prompts first), DWS on Diffusion-Gemma; FS has the best mean (Results table) but not the best attainment at tight scales.

## Engine comparisons

These ran on earlier engines; the paper uses them as below.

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

**fi8 end to end** (FK1, dev job 3673846, code `ac3aca9`, 2026-11-02; `m8/fi8/fk1/fk1_read_run_1417.txt`). Capacity90 of B = `--fp8-attention-kernel fi8` over A = the engine with FA4's E4M3 attention: LLaDA2.0-mini 1.014 on the short workload (GSM8K 0.9081 against 0.9139) and 1.132 on the mix; Diffusion-Gemma 1.052 (GSM8K 0.9508 against 0.9541); Nemotron-14B 1.007 (GSM8K's first 200: 0.905 against 0.920). The engines run `FI8=auto` since 1444aad (fi8 or FA4 per forward by a measured table); every rerun runs it on `f502990`.
