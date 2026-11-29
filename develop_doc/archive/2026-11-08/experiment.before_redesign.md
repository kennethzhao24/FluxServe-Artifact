# Experiments (FlowServe, OSDI '27)

This file holds what we measure, the protocol, the current campaign and the decisions still in force. The engine, its lane variables and each model's inputs are in `CLAUDE.md` §0 and `CONFIG.md`. The results are in `result.md`.

Restructured on 2026-11-06 (user: "整理一下repo里的代码和所有doc，保证doc里的内容和代码库都是新的，也不要再有错误记忆了，让doc和代码更结构化"). The full text before that is `archive/2026-11-06/experiment.before_restructure.md`. It holds the job-by-job log up to 2026-11-06 and the superseded decisions.

Scripts and notes written before 2026-11-06 cite sections of earlier versions:
- §4, §5 and §8 (the memory path) of `archive/2026-11-06/experiment.before_restructure.md`;
- §0.x, §1.x and §2.0 of `archive/2026-11-01/experiment.md`.

## 1. Main experiments: five heavy settings on all five models

| # | workload | arrivals | what it shows |
|---|---|---|---|
| 1 | short | BurstGPT W2 (a real trace thinned to a mean of 0.5 C; its busiest minute is above 2 C) | real bursty traffic |
| 2 | short | Poisson 1.5 C | sustained overload |
| 3 | mixed | BurstGPT W2 | real bursty traffic with long contexts and long outputs |
| 4 | mixed | Poisson 1.5 C | sustained overload |
| 5 | mixed | Poisson 2.0 C | the long-context backlog exceeds what the KV cache holds, so the admission order (the formula's prefill term) decides |

- The models are LLaDA2.0-mini, LLaDA2.1-mini, LLaDA2.2-mini, Diffusion-Gemma 26B-A4B and Nemotron-Labs-Diffusion-14B.
- Loads are multiples of each model's capacity C on the job's own engine (§5). For scale, LLaDA2.0-mini's C is about 2.4× SGLang 0.5.22's capacity, and Diffusion-Gemma's is 1.35–1.43× vLLM 0.32.0's (`result.md` §E).
- Under overload a schedule's mean depends on its request count, so the paper states each count (§2).

## 2. Requests and schedules

**Short workload.**
- 5,845 evaluation prompts (`data/eval_all.jsonl`) and 614 calibration prompts (`data/calib_all.jsonl`), disjoint.
- Outputs are capped at 2,048 tokens, or 4,096 for Nemotron.

| benchmark | evaluation | calibration | prompt tokens (mean) |
|---|---|---|---|
| Alpaca | 1,800 | 200 | 28 |
| LMSYS-Chat-1M | 1,800 | 200 | 75 |
| GSM8K | 1,219 | 100 | 89 |
| BigCodeBench | 1,026 | 114 | 188 |

**ShareGPT** (RL1's GPU 1 only, the transfer test).
- 6,000 first turns (`data/sharegpt/sg_eval.jsonl`; `m8/load/make_sharegpt.py`), filtered as vLLM's serving benchmark filters ShareGPT.
- Outputs are the model's own, capped at 2,048.

**Mixed workload.**
- 6,000 evaluation requests (`data/mix/mix_eval.jsonl`) and 1,200 calibration requests (`data/mix/mix_calib.jsonl`; `data/mix/STATS.md`).
- The class shares follow two real traces. In the Mooncake conversation trace, 45% of the inputs exceed 8,192 tokens. In ServeGen's DeepSeek-R1 trace, 15.9% of the outputs exceed 2,048 tokens.
- Nemotron keeps each request's own cap (`ROWCAP=1`).

| class | share | requests | prompt tokens (mean / max) | output cap |
|---|---|---|---|---|
| short (LMSYS, Alpaca, GSM8K, BigCodeBench) | 46.4% | 2,781 | 84 / 1,371 | 2,048 |
| long-context (16 LongBench tasks) | 45.4% | 2,724 (from 1,740 prompts) | 18,339 / 31,000 | 2,048 |
| long-output (LongWriter-6k, LongBench-Write) | 8.3% | 495 | 449 / 7,068 | 16,384 |

**Reasoning workload** (prepared 2026-11-08, not run; user: "我想把trace改成：chat, reasoning, chat&reasoning mixed，最后再加个agent", then "主要是现在的dllm最大模型也就100B，所以不要给太复杂的任务 ... 现在的话先准备reasoning和Chat + reasoning吧"). Builder `m8/reason/build_reason.py`; files `data/reason/<variant>/reason_{eval,calib}.jsonl` and `data/reason/STATS.md`; references `data/reason/refs.jsonl`; grader `m8/reason/grade_reason.py`. The defaults below are not yet confirmed by the user.
- 4,000 evaluation and 409 calibration prompts, disjoint, each prompt at most once per file (a W2 schedule takes up to 3,874).
- Sources, 10% of each for calibration: GSM8K test 1,219 / 100 (the short workload's split), MATH-500 450 / 50, HumanEval 148 / 16, MBPP 876 / 97 (one prompt over 3,072 tokens dropped), and 1,307 / 146 GSM8K train problems that fill the pool. These are the benchmarks dLLM serving papers score; nothing harder (`dev_note.md` §52 C).
- Output cap 8,192 per row (ServeGen's DeepSeek-R1: 2.6% of its outputs exceed 8k). The lanes leave `MAXTOK` unset, as on the mix, and `MAXLEN` must hold the prompt plus 8,192 (Nemotron's short lanes set none).
- Prompt tokens (LLaDA2.0's count, `plain`): mean 104, p50 90, p90 153, max 878.
- The thinking switch differs per model (`dev_note.md` §52 D), so each switch has its own copy of the files: `llada_think` for LLaDA2.0 / 2.1 (a system message "detailed thinking on"; whether these models think is for a pilot to show), `plain` for LLaDA2.2 (no thinking mode), `gemma_think` and `nemotron_think` (`input_ids` rendered with `enable_thinking=True`, which the existing clients send to `/v1/completions`).
- The graders pass every reference: GSM8K 1,319 / 1,319, GSM8K train 1,453 / 1,453, MATH-500 500 / 500, HumanEval 164 / 164, MBPP 973 / 973. Model-written code is graded on a CPU compute node (`--allow-exec`).

**Chat + reasoning workload** (prepared 2026-11-08, not run): `data/crmix/<variant>/crmix_{eval,calib}.jsonl`, `data/crmix/STATS.md`, the same builder.
- Each evaluation row is a reasoning request with probability 0.5 (seed 0), else a chat request: 4,000 rows, 1,969 reasoning and 2,031 chat. PASCAL ([arXiv 2602.11530](https://arxiv.org/abs/2602.11530)) builds its chat-and-reasoning scenario the same way, replacing half of the chat requests. Calibration: 400 rows of each class.
- Chat rows: the short workload's Alpaca and LMSYS splits, without thinking, cap 2,048 (4,096 in `nemotron_think`, Nemotron's short-workload cap). Reasoning rows: from the reasoning pool, with the variant's switch.

**Window refusals.** A prompt longer than the model's window after its own tokenizer is refused under every policy and left out of C and of every comparison. Examples: Diffusion-Gemma's mix (13 of W2's 3,309 requests and 11 of each Poisson schedule's 2,500 in J6gb), and Nemotron's mix/e00183.

**Schedules.**
- **Generator:** `flux-scheduler/tools/rebase_scenarios.py --capacity C` of the commit that runs.
  - Below 2.87 req/s it also takes `--bgpt-ref-capacity C`. W2 then keeps its 45 minutes and is thinned, instead of stretching.
  - Poisson k C is seed 302's draw at 1.0 C with its times divided by k (`m8/short/hl_sched.py` → `<data dir>_hl/arr`).
  - `<data dir>_heavy/arr` links W2 and the Poisson schedules the jobs use.
  - The data dirs and their C are listed in `CLAUDE.md` §0.
- **C belongs to an engine.** Schedules are built from a C measured on the job's commit (`CLAUDE.md` §0, rule 1).
  - RS3 ran Nemotron on `f502990` with schedules from `src_q86`'s C, so its loads were 0.45 C and 1.38 C.
  - `m8/short/nemotron_c4k_f502/SOURCE.txt` shows how C, δ and the schedules are derived on the CPU from a finished job's capacity references.

Requests per schedule (the files the current jobs read):

| model | short W2 | short Poisson 1.5 C | mixed W2 | mixed Poisson 1.5 / 2.0 C |
|---|---|---|---|---|
| LLaDA2.0-mini | 3,874 | 2,000 | 3,874 | 4,963 |
| LLaDA2.1-mini | 3,874 | 2,000 | 3,874 | 5,623 |
| LLaDA2.2-mini | 3,874 | 2,000 | 3,874 | 5,700 |
| Diffusion-Gemma | 3,874 | 1,000 | 3,309 | 2,500 |
| Nemotron-14B | 1,570 (`nemotron_c4k_f502`; RS3 ran 1,426) | 600 | 653 | 494 |

**Load sweeps.** Nine Poisson loads, 0.4 to 1.5 C, with 2,000 arrivals each.

| sweep | schedules | C |
|---|---|---|
| LLaDA2.0-mini, short workload | `m8/load/llada20_sweep/arr` | 10.630 |
| LLaDA2.0-mini, ShareGPT | `m8/load/sharegpt_llada20/arr` | 4.256, measured by JL1 on `src_q73`; RL1's `_lsCC` checks it |
| Diffusion-Gemma, short workload | `m8/load/gemma_sweep/arr` | 6.059 |

ShareGPT's light-load SLO reference is `pois_ref0.2cW`, 400 requests in JL1's run.

## 3. Secondary experiments

### 3.1 Latency against load (RL1, RL2)

User, 2026-11-01: "只跑一次的情况下从轻载扫到过饱和，画延迟随负载变化的曲线，从曲线读出容量或 goodput"; "可以加一个 ShareGPT 迁移实验".

- **Runs:**
  - RL1 runs LLaDA2.0-mini's short workload (GPU 0) and ShareGPT (GPU 1), FCFS, FS and DWS, order 0, the nine loads in one server per policy.
  - RL2 runs Diffusion-Gemma: GPU 0 takes 0.4, 0.8, 1.0, 1.2 and 1.5 C, and GPU 1 takes 0.6, 0.9, 1.1 and 1.3 C, with each load's three policies on one GPU.
- **Read off:**
  - the mean, the P90 and the SLO attainment against the load;
  - the capacity at the SLO, which is the largest load where at least 90% of the measured requests meet it (s = 5 for LLaDA);
  - goodput, which is that load × C.
- **The light load:** the sweep's points at or below 1.0 C are the light-load evidence, the claim being that FS does not slow requests down noticeably there. No other light-load runs are planned.
- **ShareGPT is not recalibrated.** FS keeps the profiles from the 614 short-workload calibration traces, and DWS's predictor is trained on the same 614 (`m8/dws/llada20_sg`).
- **Decisions, written before the jobs:**
  - if (v1) holds, RL1 replaces JL1's curves and goodput in the paper;
  - RL2 adds Diffusion-Gemma to Figure loadsweep and to the goodput sentence.

### 3.2 The P99 and the guard

- The complete method FS runs without the guard. This is the only section that shows the P99 and the longest wait.
- **The guard:** γ-Boost, γ = C_boost / (W + 1 s), with C_boost = 0.5, 1 and 2. The alternative is DWS's aging (× 0.9 per 30 s) on FS's estimates.
- **Data:** JX1 (3679727, `9b5b5eb`), LLaDA2.0-mini at settings 1–2, reported as a frontier without a pass rule. Its FCFS ran with plans, the baseline before 2026-11-05 (§7).

### 3.3 Ablations and the estimator ladder

- **JX1** (3679727, `9b5b5eb`) covers three ablations:
  - the engine–scheduler 2×2: FCFS and A, each with block-synchronous rounds and with plans of two forwards, plus FS with plans, on LLaDA2.0-mini;
  - R = 1,024 against R = B_f = 128, on LLaDA2.0 and LLaDA2.2;
  - Diffusion-Gemma past saturation, at 1.1–1.3 C.
- **The ladder:** A, then + mask vector, then FS, in order 0. LLaDA2.2's rungs come from JH2 and Diffusion-Gemma's from J3c. The reruns carry no ladder entries.
- These runs are not part of the rerun campaign (§7).

### 3.4 Engine comparisons (done)

- SGLang 0.5.22 on LLaDA2.0-mini, and vLLM 0.32.0 on Diffusion-Gemma (`result.md` §E).
- Nemotron has no stock dLLM server.

## 4. Policies, orders, metrics

**Policies.** Flags are in `CONFIG.md` §2.1. Each model's R and B_f are in `CLAUDE.md` §0.

| policy | role | engine and order |
|---|---|---|
| FS | the complete method: one priority formula on every workload, no guard | plans of 2 forwards, R > B_f, intra-block preemption |
| Oracle | FS's mechanisms with the true remaining work; an upper bound of FS's estimates, **not a baseline** (user: "保留为 FS 的上界，不算基线") | as FS |
| FCFS | the reference of every ratio | block-synchronous (`--decode-plan-forwards 0`), R = B_f |
| DWS | re-implemented, as published: MiniLM prior table per model, aging 0.1/30, non-preemptive | block-synchronous, R = B_f |
| SPF | shortest prompt first | block-synchronous, FS's R: preempts only at block boundaries, a preempted request keeping its KV on the device (user: "块边界抢占，KV 留在显存") |
| MLFQ | FastServe's skip-join MLFQ | as SPF |

- The baselines have neither main idea (user, 2026-11-05: "load-aware progressive scheduling和preemptive micro-batching是我们的main idea，如果是这样的话，我们的baseline和任何参与对比的算法都不能有这两个").
- Nemotron's baselines run without the masked head, which needs plans. Every other engine option is shared by all policies.
- **Retraction when the KV pool is full:** FS, the Oracle and SPF retract by their own priority (`RETRACTPRIO=1`) where the engine evicts: Diffusion-Gemma, and every model on the mix. FCFS, DWS and MLFQ use the engine's default, which retracts the request with the most tokens.

**Orders.**
- Short workload: FS, the Oracle, FCFS and DWS in request orders 0, 1 and 2; SPF and MLFQ in order 0.
- Mixed workload: FCFS, SPF, FS, DWS and MLFQ in order 0.
- Sweeps: FCFS, FS and DWS in order 0.

**Metrics.**
- **Main:** mean and P90 latency as FCFS / policy (and baseline / FS), plus the SLO attainment. Secondary: TTFB and per-token latency. The P99 appears only in §3.2.
- **SLO:** a request meets it when its latency per output block is within s × the model's light-load median per block. The paper uses s = 5 for the LLaDA models and s = 10 for Diffusion-Gemma and Nemotron (`m8/judge/result_table.py`); readers print s = 2, 5 and 10.
- **SLO references** (`m8/sched/slo_ref.json`): Poisson 0.2 C under FCFS, order 0.

  | key | model | measured by | engine |
  |---|---|---|---|
  | 20, 21, 22 | LLaDA2.0 / 2.1 / 2.2 | P0 (3665880) | `src_q73` |
  | g | Diffusion-Gemma (the paper's) | P0 | `src_q88` |
  | n | Nemotron (the paper's, J4b, RS3) | P0 | `src_q88` |
  | gf | Diffusion-Gemma | GS1 (3675152) | `9b5b5eb` |
  | nf | Nemotron | RS3b's `_nfslt` (`m8/short/nf_sloref.py`) | `f502990` |
  | 20_f502990, 21_f502990, 22_f502990, g_f502990 | LLaDA2.0, 2.1, 2.2, Diffusion-Gemma | RS3b's `_20fslt`, `_21fslt`, `_22fslt`, `_gfslt` (`m8/short/light_sloref.py`) | `f502990` |

  Each model's SLO takes the larger of its earlier engine's reference and `f502990`'s (user, 2026-11-07, after RS3b: "slo参考选大的那个就行"): `20` 0.4140 s (`20_f502990` 0.4075), `21` 0.2167 (0.2028), `22` 0.1835 (0.1747), `n` 0.4519 (`nf` 0.4490) and `g_f502990` 0.2805 (`gf` 0.2774). `m8/sched/sched_read.py`'s `SLO_MODEL` holds the choice; `read_main`, `read_mix` and `m8/judge/result_table.py` take it from there, and `m8/judge/slo_table.py` and `m8/load/jg1_read.py` default to `g_f502990`. From 2026-11-06 to 11-07 Diffusion-Gemma took `gf` (user: "gf，当前引擎测的").
- **Accuracy:**
  - **GSM8K** exact match on every run's GSM8K requests. A run more than 0.03 below FCFS's or FS's on the same order and schedule is named. A single GSM8K-sized run scatters by about ±0.03.
  - **BigCodeBench** pass@1 (`m8/acc/bcb_grade.sbatch` on CPU nodes). 1,135 of the 1,140 reference solutions pass; the other five tasks are left out.
  - **Tests:** an exact McNemar test per policy against FCFS, with Bonferroni (`m8/sched/acc_table.py`).
  - **LLM judge:** Claude Opus 5.5 on FCFS–FS pairs (`m8/judge/run_judge.sh`; user: "只比 FCFS 和 FS", "用opus5.5吧"), covering Alpaca and LMSYS (300 pairs each, short and mixed W2) and the mixed W2 writing pairs.
  - **On the mix:** LongBench's scores and LongBench-Write's length score (`m8/mix/mix_score.py`).

## 5. Protocol

**Capacity and loads.**
- C is the capacity90 of FCFS on FS's engine (plans of 2), with 1,000 evaluation prompts at t = 0 (seed 1): 0.9 n / t_90 (`m8/short/capacity90.py`).
- Every job carries a capacity reference on each GPU (tags `…CC…`, `CAP_N=1000`), or cites one from a finished job on the same engine (RS3b cites RS3's).
- (v2): each reference must lie within 3% of the C its schedules were built from. Otherwise the loads are named as moved. `m8/sched/sched_read.py` reads that C from the run's own `LANES` (`run_c`), not from a constant.

**Pairing.**
- Every policy of a cell sees the same arrival times and the same prompts in the same order (`SEEDS=k`).
- The policies of one schedule-and-order cell run on one GPU of one job.
- The baselines run inside each model's main job.

**Statistics.**
- The first 10% of each schedule's arrivals are excluded from every metric.
- FCFS / policy of the mean and the P90 come from a paired bootstrap with 95% intervals (10,000 resamples).
- **Claim rule:** a schedule shows a gain (or a loss) only if all three orders fall on the same side of 1 and every interval excludes 1.

**Validity (v1).**
- Every request completes, except window refusals, with no server error.
- GSM8K follows the rule in §4.
- Hidden-token runaways are counted (`m8/mixgn/hidden_tokens.py`). Zero to three per run is FA4's level on Nemotron.

**Gates.**
- An exact engine change: identical texts one request at a time, and the t = 0 capacity.
- An inexact change: GSM8K within 0.02 of the reference.
- A new flag or path: a short GPU start before any job relies on it (BS1 did this for the block-synchronous baselines).
- Every job has a PRETEST.

**Configuration check.** Run `m8/rerun/actual_cfg.py --dry <name>=<DRY output>` before submitting, and `actual_cfg.py <run dir>` once the servers start. The second reads each server's own start-up Config: plan forwards, R, B_f, masked head, fp8 kernel and checkout.

**Evidence.**
- The reading rules and the decision go into the submit script's header before the job, and its reader is written before the job runs. Neither changes afterwards.
- Every number names its finished job. The simulator is never evidence.
- Every run sets `NOPOLICYLOG=1` (DG1: the policy log slows FS by 3–14%).

**Readers.**

| workload | reader |
|---|---|
| short | `m8/sched/sched_read.py main <run dirs> --model 20\|21\|22\|g\|n\|nf`; also `m8/rerun/abs_means.py`, `full_ratios.py`, `who_pays.py`, `m8/sched/acc_table.py`, `m8/mixgn/hidden_tokens.py` |
| LLaDA mix | `sched_read.py mix <run dir> [--tagx y]` (`y` = RM1b's reruns of RM1's servers) |
| Diffusion-Gemma / Nemotron mix | `m8/mixgn/j6b_read.py g\|n <run dir>`; `m8/mixgn/j6c_hidden.py` for Nemotron |
| load sweeps | `m8/load/jl1_read.py` (RL1, `--out m8/load/rl1_curves.json`), `m8/load/jg1_read.py` (RL2, `--out m8/load/rl2_curves.json`); `--short-run` for the 1.5 C cross-check |
| SLO reference | `m8/short/nf_sloref.py <RS3b run dir>`, run before `sched_read.py main --model nf` |

**Time limits.**
- Short workload: as long as the earlier job. RS1 took 4:51 against JH2's 4:44, RS2 3:32 against J3c's 3:29, and RS3 8:00 against J4b's 7:58.
- Mixed workload: about twice the earlier job. With block-synchronous baselines its servers run 1.3–2.7× the earlier ones' (RM1 against J5b, `m8/rerun/rm1b_lanes.py`).
- A submitted job's limit cannot be raised.

**BigCodeBench grade files** (`m8/acc/bcb/<tag>_<schedule>.json`) are keyed by tag. When a rerun's tags equal an earlier run's, back up the earlier files before grading:
- RS2's FS and Oracle took J3c's tags, and J3c's files are kept in `m8/acc/bcb/j3c_before_rs2_1106/`;
- check RM2 against J6gb and RM3 against J6c the same way;
- RS3 (`fi8a` in its tags), RS3b (`_mnf`) and RM1b (`_y`) do not collide.

**Submission.**
- Submit from login2, with `SBATCH_ACCOUNT=TG-CIS250367` (2 SUs per rtx-small node hour).
- qvrtx allows one running and two submitted jobs per user.
- `m8/rerun/chain_rr3.sh <names>` submits, at each free place, the first name whose `DRY=1` passes. Stop it by its PID.

## 6. The current campaign: reruns with baselines that have neither main idea

Every job runs on `code/f502990`, with `m8/fused/inside_vl14.sh` until RM1 and `inside_vl16.sh` (+ `BLENDW`) from RM2 = 3690392 on. Each submit script's header holds its rules. States are from `sacct` and `squeue` on 2026-11-07 at 18:19.

| job | what | id, submit script | limit | state | reads | outcome | replaces |
|---|---|---|---|---|---|---|---|
| BS1 | start check: every model's four baseline configurations, one t = 0 burst each | 3685943, `m8/bs/submit_bs1.sh` | 1:47 | COMPLETED 11-05 16:40–17:09 | `m8/bs/bs1_read_3685943.txt` | PASS: all 20 configurations started, every burst completed. Baselines' capacity90 / C is 0.66–0.78 on LLaDA and Gemma; on Nemotron 0.56–0.72 against the old C 1.056, i.e. 0.51–0.65 against 1.163 | — |
| RS1 | LLaDA ×3, settings 1–2 | 3686034, `m8/rerun/submit_rs1.sh` | 7:23 | COMPLETED 11-05 17:14–22:05 | `m8/rerun/rs1_read_m20.txt`, `_m21.txt`, `_m22.txt`; `rs1_acc_m20.txt` (`_m21`, `_m22`) | PASS; references 0.993–1.026 × C; FCFS / FS 2.24–3.65 | JH2 |
| RS2 | Diffusion-Gemma, settings 1–2 | 3686037, `submit_rs2.sh` | 5:07 | COMPLETED 11-05 22:06 – 11-06 01:38 | `rs2_read_g.txt`, `rs2_acc_g.txt` | PASS; references 0.983 / 1.009 × C; FCFS / FS 3.64–4.10 | J3c |
| RS3 | Nemotron, settings 1–2, on `nemotron_c4k_q86`'s schedules | 3686861, `submit_rs3.sh` | 10:07 | COMPLETED 11-06 01:38–09:37 | `rs3_read_n.txt`, `rs3_abs_n.txt`, `rs3_who_n.txt`, `rs3_hidden_n.txt` | (v1) PASS, (v2) loads moved (references 1.120 / 1.084 × 1.056): W2 0.45 C, Poisson 1.38 C; FCFS / FS 2.37–3.27; kept as the lower-load run | — |
| RS3b | Nemotron, settings 1–2, at `f502990`'s C 1.163, plus the light-load SLO references of all five models on `f502990` (`_nfslt`, `_20fslt`, `_21fslt`, `_22fslt`, `_gfslt`) | 3690801, `submit_rs3b.sh` | 11:07 | COMPLETED 11-07 05:29 – 13:13 (7:44); read 11-07 (`rs3b_read_nf.txt`, `rs3b_hidden_nf.txt`, `rs3b_sloref.txt`, `rs3b_ab_dws.txt`): (v1) holds, so RS3b replaces RS3 and J4b; the five references written; (ab) holds | `m8/short/nf_sloref.py` and `light_sloref.py` (the four others), then `sched_read.py main --model nf` | — | RS3 as the paper's, and J4b |
| RM1 | LLaDA ×3, settings 3–5 | 3687265, `submit_rm1.sh` | 11:13 | TIMEOUT 11-06 09:37–20:51 (at its limit, as planned); the rest ran as RM1b; read with RM1b on 11-07 (`m8/rerun/rm1_read.txt`): (v1) holds, so RM1 + RM1b replace J5 and J5b | `sched_read.py mix` | references 0.983 (LLaDA2.0) and 0.995 (LLaDA2.1) × MX1's C; FCFS / FS 8.41–12.47 | J5 (the paper's LLaDA mix) and J5b |
| RM1b | RM1's unfinished groups, each with FS again; tags `_y` | 3691008, `submit_rm1b.sh` + `rm1b_lanes.py` | 10:13 | COMPLETED 11-07 13:13–17:28 (4:15); read 11-07 (`m8/rerun/rm1b_read.txt`; `actual_cfg.py --frozen`: every entry as the rule): (v1) holds. `sched_read.py mix` now prints every schedule an arm ran, so the parts without FCFS show their ratios | `sched_read.py mix --tagx y` | reference 0.978 × C (LLaDA2.2); FS again within 3.5% of RM1's | with RM1 |
| RM2 | Diffusion-Gemma, settings 3–5 | 3690392, `submit_rm2b.sh` (RM2's lanes from `m8/rerun/dry_rm2_resub.txt` with DWS without block refresh) | 10:00 | COMPLETED 11-06 21:13 – 11-07 01:09 (3:55); read 11-07 (`m8/rerun/rm2_read_g.txt`): (v1) holds (J6gb's counts: 13 / 11 prompts over the context refused under every policy, 0 errors), so RM2 replaces J6gb | `j6b_read.py g` | — | J6gb |
| RM3 | Nemotron, settings 3–5 | 3690417, `submit_rm3.sh` | 10:11 | COMPLETED 11-07 01:09 – 05:29 (4:20); read 11-07 (`rm3_read_n.txt`, `rm3_hidden_n.txt`): (v1) holds (J6c's counts, 0 errors), (h) PASS, so RM3 replaces J6c | `j6b_read.py n`, `j6c_hidden.py` | — | J6c |
| RL1 | LLaDA2.0 sweep, short + ShareGPT; FCFS, FS, DWS, SPF, MLFQ (SPF and MLFQ added 11-06), the loads split over the GPUs | 3691882, `submit_rl1.sh` | 8:29 | RUNNING since 11-07 17:28 (submitted by the chain 13:14; about 6.8 h estimated) | `jl1_read.py --out m8/load/rl1_curves.json` | — | JL1 |
| RL2 | Diffusion-Gemma sweep; FCFS, FS, DWS, SPF, MLFQ (SPF and MLFQ added 11-06) | 3692649, `submit_rl2.sh` | 5:27 | PENDING (submitted by the chain 11-07 17:29, its last name; starts when RL1 ends; about 4.3 h estimated) | `jg1_read.py --out m8/load/rl2_curves.json` | — | JG1 (3685835, cancelled 11-05 after 19.6 min) |
| DP1 | the prefill test (§7 item 11): LLaDA2.0-mini's FCFS in two executions, block-synchronous without DWP (RM1's and RS1's FCFS entries without `DWP=1`, tags `_d20FC..`) and plans of two with DWP at R = B_f = 128 (the same entries with `PLANFW=2 LOOKAHEAD=2`, FS's engine at R = 128; tags `_d20FCq2..`), both of one schedule on one GPU: the mix's W2 and Poisson 1.5 C, the short workload's W2 and Poisson 1.5 C | not submitted yet, `m8/rerun/submit_dp1.sh` (DRY `m8/rerun/dry_dp1_1927.txt`; the plans of two added 19:27, before the submission) | 3:04 | in the chain since 11-07 18:19: submitted when RL1 ends, runs after RL2; about 1.6–2 h estimated | `m8/rerun/dp1_read.py <run dir>` | — | none: decides whether the mix's baselines rerun without DWP, and informs the baselines' execution ((d3)) |
| BCB RS1 | BigCodeBench of RS1's 84 runs | 3687092 (spr); 3686859 (icx) cancelled while pending | 1:34 | COMPLETED 11-06 00:11–01:23 | `rs1_acc_m20.txt` (`_m21`, `_m22`) | graded | — |
| BCB RS2 | BigCodeBench of RS2's 28 runs | 3687264 (spr) | 1:36 | COMPLETED 11-06 01:40–02:04 | `rs2_acc_g.txt` | graded | — |

- **Chain:** `m8/rerun/chain_rr3.sh rm3 rs3b rm1b rl1 rl2` (login2, log `m8/rerun/chain_rr.log`), done 11-07 17:30 after submitting RL2. `chain_rr3.sh dp1` (login2, PID 204171) from 11-07 18:19 submits DP1 at the next free place. `chain_rr.sh` died with login2's reboot on 11-06, and `chain_rr2.sh` was stopped by hand.
- **Not graded yet:** RS3's BigCodeBench, and every later rerun's.
- **Budget:** TG-CIS250367 had 106 SUs on 2026-11-06 (`/usr/local/etc/taccinfo`, read before RM1 was charged).

## 7. Open items

1. **BigCodeBench is not graded for RS3b, RM1, RM1b, RM2 and RM3** (CPU jobs of `m8/acc/bcb_grade.sbatch`, as BCB RS1 / RS2). RM2's and RM3's FS entries carry J6gb's and J6c's tags, so their grade files in `m8/acc/bcb` are J6gb's and J6c's; since 2026-11-07 the readers ignore a grade file older than its run. The user decides whether to grade them.
2. **One load is unchecked on `f502990`:** Diffusion-Gemma's mix C (2.451, MG1b on `9b5b5eb`); RM2 carries no capacity reference. (LLaDA2.2's mix: RM1b's reference is 0.978 × C, so its loads stand; J5b had measured 1.033 × on `9b5b5eb`.)
3. **Sections outside the reruns ran with the old FCFS** (plans of 2): the guard (§3.2), the ablations and the ladder (§3.3). The user decides whether they need the new baselines. The 2×2 compares block-synchronous FCFS against plans by design.
   - **FS with plans of T = 2 but without intra-block preemption** (user's question, 2026-11-07): the nearest run is JX1's R = B_f = 128, which also removes residency beyond the rows, so an admission waits for a request to finish. The engine has no option for R > B_f that keeps a row until its block ends. Options: JX1's R pair again on `f502990` (FS at R = 128 and 1,024, LLaDA2.0 and LLaDA2.2, settings 1–2, order 0), or that engine option first. Decided after RM1b, RL1 and RL2 end (user: "等之前的全跑完再说吧").
4. **The paper's text and figures for the reruns:** `m8/rerun/paper_todo.md` (abstract, introduction, §6.1's baselines, §6.2's numbers, figures). Edit once a coherent set is read: short RS1–RS3b, mix RM1–RM3, sweeps RL1–RL2.
5. **LLM-judge rows** come from the earlier runs (JH2, J3c, J4b, J5, J6gb, J6c), unless the user asks for a re-judge.
6. **The memory path is built** and runs on every model's mix:
   - LLaDA: `KVHOST=16384 KVADM=memory SPLITKV=4096`;
   - Diffusion-Gemma: `KVHOST=1100 KVADM=memory GWIN=1 KVBUDGET=1088 GPAGED=1`;
   - Nemotron: `KVHOST=12000 KVADM=memory NUMPAGES=16000 SPLITKV=4096 ROWCAP=1`.

   Not built: Diffusion-Gemma's SplitKV (it has no FA4) and its memory admission with recompute preemption (not needed with the host tier).
7. **Closed:** JH2's accuracy effect, where LLaDA2.2 answered fewer GSM8K questions under FS at Poisson 1.5 C, does not recur in RS1. There FS scores 0.933 against FCFS's 0.930 in order 0, with 1 of 20 McNemar tests below 0.05 and none after Bonferroni (`m8/rerun/rs1_acc_m22.txt`).
8. **Proposals after the main experiments**, not scheduled (user, 2026-11-01: "先把主实验跑完再说吧"):
   - an end-to-end row against stock SGLang and vLLM at the main settings;
   - the formula's terms on the mix (the decode term alone against FS).
9. **The `$FS` script tidy, after every rerun has ended** (user, 2026-11-06: the development-era GPU checks such as `m8/fi8/fi8_check.py`, `m3/qtest/head_invariance.py`, `m7/kernels/*_check.py`, "就是那些，可以一起整理", with the m3–m8 tidy): archive, not delete, every m0–m8 script outside the keep set into `$FS/archive/scripts_2026-11-06/` with an index. The keep set is what the running and chained jobs read at submission and at run time (for example `m7/lanes5.sbatch` copies `m3/inside_online_v10.sh`), the readers of the reruns and of the paper's data with their imports, and every data and `run_*` dir. Inventory: `$FS/archive/scripts_inventory_2026-11-06.md`. After the move: the remaining submit scripts' DRY, each reader on one run, a grep for dangling paths.
10. **Figure loadsweep in vLLM's form** (user, 2026-11-06): `m8/paper/fig_load_sweep_vllm.py` draws normalized latency (the mean of latency / output tokens) against the request rate; after RL1, point it at RL1's run (new data); after RL2, add Diffusion-Gemma's panel (three panels, a full-width row) and make the paper's float `figure*`.
11. **The mix's block-synchronous baselines are prefill-bound** (RM1 + RM1b, read 2026-11-07; `result.md`, Summary, Mixed workload; `m8/rerun/rm1_done_rate.txt`, `rm1_plans.txt`, `mix_plans.txt`). A block-synchronous plan runs one prefill forward of at most SCHEDTOK tokens and then the whole block. On the LLaDA models, FCFS therefore prefills 11.8k–21.7k prompt tokens per GPU second against FS's 26.2k–55.8k, and completes 0.25–0.36 C, below W2's 0.5 C too. FCFS / FS is 8.41–12.47 and grows with the schedule's length.
    - Diffusion-Gemma's and Nemotron's mixed baselines (RM2, RM3; FCFS / FS 3.07–4.01) run at the same budget. On Gemma, 92–100% of the plans carry a prefill, of 7,884–8,188 tokens on average (budget 8,192). On Nemotron, 64–98% carry one, of 3,989–4,091 (budget 4,096). Gemma's FS is at the budget too at Poisson (99% of its plans). Unlike the LLaDA models', these baselines still keep up with W2's 0.5 C (0.47–0.51 C; `m8/paper/fig_mix_prefill.py`), so the limit costs them latency there, not throughput.
    - The short workload is not: FCFS's prefill plans carry 673 tokens on average on Diffusion-Gemma (RS2) and 239 on Nemotron (RS3b), and no plan reaches the budget.
    - With `DWP=0` the engine already schedules prefill first at each block boundary: a round that schedules a prefill takes no decode rows (`newForwardOperation`), so the queued prompts prefill before the next block starts.
    - DP1 tests it on LLaDA2.0-mini (user, 2026-11-07: "跑个测试吧"): FCFS without DWP on two mix and two short schedules, against RM1's and RS1's FCFS with DWP. Its rules are in `m8/rerun/submit_dp1.sh` and `m8/rerun/dp1_read.py`.
    - **The baselines' execution is open** (user, 2026-11-07: "感觉应该是plan of T + dwp算baseline，对吧"). Plans of a few forwards and mixed prefill/decode rounds are prior art: SGLang's FDFO (one forward per round, merged 2026-07, its default; #27551), several forwards per round (#33190) and mixed rounds (#33196, both open on 2026-11-07); `dev_note.md` §1.3. Plans of two with DWP at R = B_f preempt nothing, so neither main idea comes with them. SPF and MLFQ at R = B_f lose their block-boundary preemption; keeping it under plans needs an engine option that changes rows only at block boundaries (also what a clean no-preemption ablation needs). DP1's (d3) gives FCFS with plans of two at R = B_f on `f502990`. The switch would rerun every baseline entry of both workloads (about 40 SUs, a rough estimate); the user decides after DP1.
    - The user decides whether the paper uses these as they are, or the baselines get more prefill per plan, which changes the 2026-11-05 rule and needs a rerun.

12. **The reasoning and chat + reasoning workloads wait for the user's word** (prepared 2026-11-08, §2; about 100 more SUs are expected, user: "我过几天会有100cu"). Their schedules need each model's C on `f502990`. The first GPU job per model, one model per GPU, planned but not written:
    - a pilot of 100 reasoning prompts at light load with the model's switch (LLaDA2.0 / 2.1 also without it): the output lengths, the share at the cap and whether the model thinks, which set the cap and the request counts;
    - the calibration files of both workloads (409 and 800 rows) for FS's profiles; DWS's table is trained from the same outputs on the CPU;
    - one capacity burst per workload for C; the schedules (W2, Poisson 1.5 C) and the light-load SLO reference follow on the CPU.
    - Estimates from earlier jobs of this kind (AI1 37 min, MN1d 36 min, BS1 29 min, one node each): about 1 h (2 SUs) per LLaDA model, less for LLaDA2.2 (no thinking), 1.5 h (3 SUs) for Diffusion-Gemma and 2–2.5 h (4–5 SUs) for Nemotron with outputs up to 8,192: 11–13 SUs for all five. The main runs then cost more than the short workload's, since a W2 run keeps its 45 minutes whenever C is below 2.87 req/s.

## 8. Decisions still in force (newest first; the full log is in the archive copies)

- **2026-11-08:**
  - The workloads are to read as dLLM application scenarios (user: "我想把trace改成：chat, reasoning, chat&reasoning mixed，最后再加个agent"): the short workload stands for chat; reasoning and chat + reasoning are new; an agent workload may come last.
  - Reasoning takes only tasks that models of up to about 100B can do (user: "主要是现在的dllm最大模型也就100B，所以不要给太复杂的任务"): GSM8K, MATH-500, HumanEval and MBPP.
  - The two new workloads are prepared on the CPU first (user: "现在的话先准备reasoning和Chat + reasoning吧"; §2); no GPU run until the user says so.
  - The long-context mix's place in the paper is open (user: "你觉得mixed那种长上下文的有意义吗？有没有别的dllm serving的测这个"; survey in `dev_note.md` §52 A–B).
- **2026-11-07:**
  - RM1 + RM1b are read by their rules written before the jobs: (v1) holds in both, (v2) 0.983, 0.995 and 0.978 × C, so they replace J5 (until now the paper's LLaDA mix) and J5b (`result.md`; J5 in `archive/2026-11-07/result.before_rm1.md`). Each ratio comes from the job that ran both of its arms: RM1b's for LLaDA2.2's W2 and for the Poisson DWS / FS and MLFQ / FS it ran again, RM1's for the rest. The tables take FS from RM1 wherever RM1 finished it (`m8/judge/result_table.py` `FROM_RM1B`).
  - Each model's SLO reference is the larger of the earlier engine's and `f502990`'s ("slo参考选大的那个就行"; §4): `20`, `21`, `22`, `n` and `g_f502990`. At 10×, RS2's FS meets 50.3 / 46.0% (W2 / Poisson 1.5 C; with `gf` 49.7 / 45.2%), RS3b's 73.7 / 80.4% (with `nf` 73.5 / 80.2%).
  - RS3b, RM2 and RM3 are read by their rules written before the jobs: (v1) holds for each, so RS3b replaces RS3 and J4b, RM2 J6gb and RM3 J6c (`result.md`; J6gb and J6c in `archive/2026-11-07/result.before_rs3b_rm2_rm3.md`). (ab) holds (mean −1.7%, P90 −0.5% against RM1's DWS with the refresh), so the DWS runs before 2026-11-06 stand.
  - `m8/judge/result_table.py` and `mix_pair_score.py` ignore a BigCodeBench grade file older than its run: RM2's and RM3's FS entries carry J6gb's and J6c's tags, whose earlier grades showed in the first RM2 / RM3 table as theirs.
- **2026-11-06:**
  - **DWS without the refresh at block boundaries** (20:40; user, choosing "往后都改，加一次对照"): srpt with DWS's table replaced the table's estimate from the first finished block on by the remaining work retrieved from the block statistics (`flux_policy/neighbors.py` `expected_remaining_steps`; `policy.py` `block_done`), part of FS's progressive estimate. From RM2 = 3690392 on every DWS entry has `BLEND=1 BLENDW=0` (`--policy-blend --policy-blend-weights 0`: the table's total less the forwards spent; `rr_dws_freeze`, `rr_check_lanes ... frozen`, `actual_cfg.py --frozen`, lane script `inside_vl16.sh`). RS1, RS2, RS3 and RM1 ran without it; with R = B_f every resident runs every forward and newcomers are ranked by the table and aging, so the refresh had nothing to decide unless residents wait for pages. RS3b checks this at the end of GPU 1 (`_abDWo0b` = RM1's `_x20DWo0b` on `pois_L1x1.5cW` without the refresh; rule in `submit_rs3b.sh`, reader `m8/rerun/ab_dws.py`: mean and P90 each within 5% of RM1's, else ask the user before using those DWS results).
  - The docs and the code are tidied so that they hold only what is current ("整理一下repo里的代码和所有doc，保证doc里的内容和代码库都是新的，也不要再有错误记忆了，让doc和代码更结构化").
  - The old engines are archived (`$FS/archive/engines_2026-11-06/`), and `CLAUDE.md` §0 lists the one engine and its inputs ("你是不是该把就引擎archive掉，然后在CLAUDE.md里写清楚新引擎在哪，配置如何，避免又浪费cu").
  - Nemotron's short workload reruns at `f502990`'s C, taken from RS3's own capacity references, with no calibration job ("现在就重标定并重跑", then "既然现在已经知道了容量结果是 1.182 和 1.145 req/s，那直接用这个重新跑不就行了吗？为什么要重测？你能省掉CU吗").
  - The mixed-workload jobs get longer limits with their content unchanged, and RM1's remainder runs as RM1b ("加长时限，内容不变").
  - (Replaced 2026-11-07 by the larger reference per model.) Diffusion-Gemma's SLO takes the current engine's light-load reference `gf`, not `g` ("gf，当前引擎测的"); at 10×, RS2's FS falls from 54.5 / 52.1% to 49.7 / 45.2% (W2 / Poisson 1.5 C), FCFS's stays 2.8 / 0%.
  - The LLaDA models' and Diffusion-Gemma's light-load references are measured again on `f502990` in RS3b's idle GPU tail ("补测，塞进空闲尾巴").
  - The cleaned docs and the code-comment tidy are committed in two commits on `unified`, and `attention` is fast-forwarded to it ("分两次 commit 并快进").
- **2026-11-05:**
  - The baselines have neither main idea (quoted in §4): FCFS and DWS block-synchronous at R = B_f; SPF and MLFQ block-synchronous at FS's R; the Oracle is FS's upper bound.
  - Every main result is rerun on `f502990` ("五个模型全部重跑"), and JG1 is cancelled.
  - Nemotron's mix keeps B_f = 64 ("算了就64吧"). NB32's B_f = 32 is an analysis only.
- **2026-11-04:**
  - Agents and exact mode are out of scope ("agent和exact mode都不用管了").
  - What remains is every model's accuracy (an LLM judge where a task needs one) and the SLOs ("跑完nemotron呢可以去测一下所有model的：准确率，短负载和混合负载如果需要llm判断的则用llm判断，以及slo，别的就没事了").
  - Accuracy compares FCFS and FS only ("只比 FCFS 和 FS"), and the judge is Claude Opus 5.5 ("用opus5.5吧").
- **2026-11-03:**
  - The paper's numbers come from runs at the standard loads ("因为那样才是标准的0.5c、1.5c和2.0c").
  - Prompts longer than a model's window are refused under every policy ("按拒绝处理").
- **2026-11-02:** the mixed workload keeps the δ its capacity run measured, and the paper's cost model uses the same δ ("都不改，然后都成本模型和δ保持一致吧").
- **2026-11-01:**
  - The five settings are the main experiments; the light load and the P99 / guard are the secondary ones ("五个负载作为主实验，次实验包括：低负载情况，p99和guard两个").
  - The mix runs on all five models ("混合为什么不跑完整的五个模型呢").
  - Runs are kept minimal ("跑太多没有意义").
  - Accuracy is counted over every question ("应该是统计全部题的准确率吧").
  - Every run goes without the policy log, and the main experiments come first ("反正修好bug后，先把主实验跑完").
- **2026-10-31:**
  - FS is one priority formula on every workload.
  - The complete FS runs without the guard; the main metrics are the mean, the P90 and the SLO ("fs完整版就是不带guard的，带guard是单独补充一章节应付p99，然后主要是mean latency、p90以及相关slo").
  - The baselines are DWS, SPF and MLFQ ("对照组是 DWS + SPF + MLFQ").
  - Every model runs its newest engine with the newest scheduler ("非常非常重要").
- **2026-10-25:**
  - Engines are frozen with FP8 KV and NVFP4 W4A4 experts wherever GSM8K holds within 0.02 of BF16.
  - Output caps are 2,048 tokens, 4,096 for Nemotron's short requests, and 16,384 for long outputs.
