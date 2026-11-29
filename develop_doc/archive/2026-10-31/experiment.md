# FlowServe experiment sheet (OSDI '27)

Written 2026-10-19 on the user's request: "写一个experiment.md, 写好experiment sheet, 分为pro6000和B200，然后下面再细分各个模型的各个ablation实验，以及最后对比sglang，dws的实验，按照osdi惯常的实验数量和规范来设计，一定要严谨".

This sheet is the plan of record for the paper's evaluation. It fixes what is run, on which engine, with which data, how often, and what a result must show before the paper claims it. The evaluation requirements of OSDI / EuroSys / dLLM serving papers that it follows are surveyed in `dev_note.md` Section 10. Results go to `dev_guide.md` Section 10 and `result.md` as each job is read; this sheet only changes when the plan changes (date every change at the end of the file).

---

## 0. Scope and fixed decisions

### 0.1 The method under test

**FlowServe's scheduler (the complete method)** = three estimation steps and a guard, ordering requests by SRPT on the estimate for both decisions (admission into the resident set, rows of each forward):
1. **Stage 1, arrival:** the prompt vector's kNN estimate of the total work (`--policy-profile`).
2. **Stage 2, first forward:** the mask vector's kNN estimate (`--policy-mask-profile`).
3. **Stage 3, block boundaries:** the calibrated blend ê_b = (1 − w_b) max(p̂ − S_b, 1) + w_b R_b, w_b chosen per boundary on the calibration set (`--policy-blend`, `dev_guide.md` Section 10.57).
4. **Guard:** γ-Boost with γ = C / (W + 1 s), C = 1 (`--policy-boost 1 --policy-boost-step-ms δ`, δ measured per engine).

The engine support (plans of T forwards, preemption without recomputation, decode with prefill, one-pass decode-step kernels) is part of the system and is evaluated separately (Sections 2.7 and 4).

### 0.2 Models

| Platform | Evaluated | Not evaluated (and why) |
|---|---|---|
| RTX PRO 6000 (single GPU) | LLaDA2.0-mini (**main model**), LLaDA2.1-mini, LLaDA2.2-mini, Diffusion-Gemma 26B-A4B, Nemotron-Labs-Diffusion-14B | I-DLM-8B / 32B (user, 2026-10-19: "I-DLM不评估"); LLaDA2.x-flash (needs four GPUs per instance) |
| DGX B200 (8 GPUs) | LLaDA2.0-mini, Diffusion-Gemma, Nemotron-14B, LLaDA2.0-flash (TP 4); Nemotron 3B / 8B if the team keeps them | cross-instance scheduling (deferred by the user; `instance.md`) |

### 0.3 The final engines (being frozen 2026-10-25; user: "准确率守住就换", "整体引擎基本就定型只剩debug了")

Every engine of 2026-10-19 (the table after this one) plus **FP8 KV** (`--kv-cache-dtype fp8_e4m3`) and **NVFP4 W4A4 experts** (`--moe-fp4 w4a4`) wherever they run and keep accuracy (GSM8K at least BF16's − 0.02), and the forward batch B_f chosen by the sweep BS1/BS2 (the smallest within 5% of the best capacity; `dev_guide.md` Sections 10.130–10.135). Tree `src_q59` (= `src_q57` + two pages of margin at the window, LLaDA2.1/2.2's shared graph logits, and one capture stream for every decode-graph bucket; `dev_guide.md` Sections 10.138 and 10.140). **Output caps per service** (user, 2026-10-25 21:26, option A of `dev_guide.md` Section 10.142): short requests and long contexts 2,048 (Kimi's production cap, Mooncake), long outputs 16,384 (the p99 of DeepSeek-R1's outputs in ServeGen and of LongWriter's references), Nemotron's short requests 4,096 (thinking); the window stays 32,768 positions (agents 65,536). The capacities below are BS1/BS2's with the old cap of 1,024; C is measured per model in its inputs job (CI1, CI2; Section 1.1).

| Model | Numerics (GSM8K against BF16) | R | B_f | Capacity at t = 0 (req/s) | State |
|---|---|---|---|---|---|
| LLaDA2.0-mini | W4A4 + FP8 KV (0.916 / 0.914) | 1024 | 128 | cap 2,048: **C = 10.630** (CI1; old cap 10.741 by n / makespan; BF16 at 32: 3.458) | chosen |
| LLaDA2.1-mini | W4A4 + FP8 KV (0.916 / 0.915) + **`--decode-fused-vocab`** (KT6b, 2026-10-26: texts identical, GSM8K 0.918 → 0.908) | 1024 | 128 | cap 2,048: CI2's C = 11.068 is superseded; KT6b's t = 0 run gave 11.493 → **15.220** with the fused step (1.324×); C is measured again before the runs | chosen (BS5x on `src_q59`); fused step adopted (tree `src_q62`, `dev_guide.md` Section 10.148) |
| LLaDA2.2-mini | W4A4 + FP8 KV (0.906 / 0.913) + **`--decode-fused-vocab`** (KT6b: texts identical, GSM8K 0.916 → 0.910) | 1024 | 128 | cap 2,048: CI2's C = 15.222 is superseded; KT6b's t = 0 run gave 15.898 → **22.153** with the fused step (1.393×); C is measured again before the runs | chosen (BS5x); fused step adopted (tree `src_q62`, Section 10.148) |
| Diffusion-Gemma | W4A4 + FP8 KV (0.957 / 0.949), page pool 1,088 | 128 | 16 | cap 2,048: **C = 3.588** (CI1; old cap 3.768; BF16 at R 64, B_f 8: 2.894) | chosen |
| Nemotron-14B | FP8 KV (0.924 / 0.907, NK1; dense: no W4A4) | 1024 | 64 | 0.626 (0.529 at 32; BF16 KV) | chosen |
| Agent engine (LLaDA2.2, 65,536 positions, prefix cache, host tier) | W4A4 + FP8 KV (0.902; one request below the rule, adopted by the user 2026-10-25) | 16 | 16 | 2.345 rounds/s (FP8 KV alone 1.916) | chosen |

KT4 (`dev_guide.md` Section 10.137): the device plan loop works and gains nothing (0.998×), so it is not adopted; SplitKV is exact and pays only for long contexts at low concurrency (17.5× per layer at one row of 32k positions, 1.0–1.4× at 16–32 rows); the user wants it in the engine (2026-10-25), merged into the FP8 overlay with a gate that engages splits only for long KV and few rows, so that the short workload's runs are unchanged. These engines void the runs on the 2026-10-19 engines as final results (they stay as the record, and as the BF16 reference).

**The engines of the results so far (frozen 2026-10-19; user: "如果MoE调优表和LLaDA的masked head效果好肯定就要加上").**

| Model | Decode path | Kernels and switches | MoE table | Capacity C (req/s) |
|---|---|---|---|---|
| LLaDA2.0-mini | FA4 paged, plans of T = 2 (lookahead 2), threshold 0.95, block 64, R 1024 (the main configuration since 2026-10-21; R 64 in the ladder J1), B_f 32, decode with prefill | fused one-pass decode step (`--decode-fused-step`, +11–12%, job 3594567), masked head (`--decode-head-masked`, +3%, job 3595039) | SGLang's PRO 6000 table (`--moe-tuned-configs`, +17%, exact, job 3607495) | **3.432** (job 3614145; δ 1.20 ms); 2.870 before the MoE table and the head, 3.33 with the table alone |
| LLaDA2.2-mini | FA4 paged, plans of T = 2, `levenshtein_joint`, R 1024 (R 64 in the ladder J6), B_f 32 | decode step inside the decode graph (no dedicated kernel; user: "llada2.2和2.1的kernel就不管了") | same table (E = 256, N = 512) | **6.728** (job 3614145; δ 1.52 ms); 5.959 without the table |
| LLaDA2.1-mini | as LLaDA2.2, `joint_threshold` (0.7 / 0.5, 16 post steps) | as LLaDA2.2 | same table | **4.801** (job 3614145; δ 1.42 ms); 4.201 without the table |
| Diffusion-Gemma | FlashInfer paged, continuous batching on the paged scheduler, canvas 256, R 16, B_f 8, per-request seeds; **sub-block plans** (T from {2, 4, 8} by the gate; commits merged by per-row masks; dev_guide 10.60) | one-pass sampler (`--gemma-fused-sampler`; the step profile met its rule: 21.7% ≥ 20%, job 3614145; built and CPU-tested, `dev_guide.md` Section 10.58), kept if its gate passes (J3a) | tuned for E = 128, N = 704, K = 2816, top 8 on GPU 1 of job 3614242 (user: "给gemma加一个调优表"), kept if its gate passes | measured in J3a; 1.680 before them |
| Nemotron-14B | FA4 paged, threshold 0.9, block 32, R 1024 (J8), B_f 32, thinking on, output cap 4096, prefill token budget 8192; **sub-block plans** (T from {1, 2} by the gate; commits merged by per-row causality) and FA4's sm_120 paged KV if the gate keeps it (`src_q27`, dev_guide 10.60) | **none**: the step profile put the decode step, statistics and commit step at 4.2% of the plans' time (rule 10%; job 3614145) | dense model: none | to be measured with the budget at the start of its ladder job; 0.442 without it (job 3612456) |

**The resident limit (user, 2026-10-21 about 20:30): R = 1024 for ordinary inference** (the LLaDA models and Nemotron; their KV pools hold the heaviest burst, `dev_guide.md` Section 10.73): after admission a request is re-ordered with its first forward's mask vector and its block statistics, i.e. with more information than its prompt gives. Where the prefill fills the memory and R can only be 16 or 64 (tool-augmented agents, Diffusion-Gemma), the arrival probe is the solution. The loads stay those of the capacities above, measured at R = 64 (at R = 1024 FCFS's capacity is within 2%, J2c); the ladders at R = 64 (J1, J6, J7) are the small-R reference of the account.

Any later engine change that alters capacity re-bases the loads and voids the runs made before it on that model (they become legacy results, kept for the record, not mixed with final-engine results).

### 0.4 Data

- **Prompt pool:** GSM8K, BigCodeBench, Alpaca, LMSYS-Chat-1M, split once with seed 0 into **614 calibration** and **5845 evaluation** prompts (`/scratch/.../fluxsched/data/`).
- **Every parameter is chosen on the calibration set only:** kNN tables (k = 20, two principal directions removed), the mask-vector layer (10-fold τ sweep), the blend weights w_b (10-fold out-of-fold τ, Section 10.57), the guard's δ (from the capacity run), C = 1 (fixed in advance).
- **Every reported result uses evaluation prompts:** online runs draw their prompts from the evaluation split; offline estimator results are held out on the 5845 evaluation requests.
- **Workload figure:** HumanEval (164 problems), separate from both splits.
- **The four workloads of 2026-10-25** (user; `dev_note.md` Section 34, `dev_guide.md` Sections 10.131–10.134), each split 20% calibration / 80% evaluation with seed 0:
  1. *Short requests*: the pool above (prompts of 83 tokens on average; outputs 335 under the old cap of 1,024).
  2. *Long contexts* (W-LC): LongBench v1's 16 English tasks, 3,750 prompts with LongBench's templates, 10.5k tokens on average, cut in the middle at 31,000 (`data/heavy/lc_*.jsonl`).
  3. *Long outputs* (W-LO): LongWriter-6k's 2,376 English prompts and LongBench-Write's 60 (`data/heavy/lo_*.jsonl`).
  4. *Agents*: the SWE-rebench OpenHands replay, 300 evaluation and 100 calibration sessions (`m6/agentic/`).
- **The mixed workload** (option a): one endpoint serving two real services. Each arrival takes its input length from Mooncake's conversation trace (Kimi) and its output class from ServeGen's DeepSeek-R1 trace; long input > 8k tokens (the LongBench request with the closest prompt length), else long output > 2k (a W-LO request), else a short request: about 45% / 9% / 46%. Arrival times: the four patterns of Section 1.2, rebased to the mix's capacity. The agents are not mixed in.
- **Output caps** (2026-10-25 21:26, replacing the no-cap decision of 17:03 after PI1, where 1% of LLaDA2.0-mini's requests ran to the window and carried 45% of the tokens; `dev_guide.md` Section 10.142): short requests and long contexts 2,048, long outputs 16,384, Nemotron's short requests 4,096.

### 0.5 Evidence rules (CLAUDE.md rule 3, made concrete)

1. Every number comes from a finished job named next to it; nothing from a running job.
2. A run directory pins its tree (`COMMIT`), its inside script and its lane definition; results from different trees are compared only after a capacity and text check shows the engine unchanged.
3. **One run per cell unless the cell is a headline cell (Section 1.5).**
4. **A claim needs:** all three seeds' ratios on the same side of 1, and a pooled paired-bootstrap 95% interval of the ratio that excludes 1. Otherwise the paper reports the numbers without the claim.
5. **Pre-registered reading rules** are written before a job is read (as for the guard, `dev_guide.md` Section 6.8) and not changed after.
6. The simulator is used to plan and to explain, never as evidence for a headline number; where it appears, it is labelled and its error against the engine is stated.

---

## 1. Common protocol (both platforms)

### 1.1 Capacity

- **Definition:** throughput with 1000 evaluation prompts sent at t = 0 (300 for Nemotron, 200 for Gemma if 1000 takes over 20 minutes), seed 1, on the final engine, policy FCFS.
- **Since 2026-10-25 (`dev_guide.md` Sections 10.138, 10.142):** C = the completion rate of the first 90% of those requests, 0.9 n / t_90 (`m8/short/capacity90.py`). It was introduced when PI1 ran without a cap: the requests that ran to the window (1% on LLaDA2.0-mini) started at t = 0, and their own serial decode set the makespan (n / makespan 4.295 against 10.276 req/s). It is kept with the caps of 2,048 / 16,384: it ignores the tail and is closer to the throughput with full batches (under the cap of 1,024 the two definitions differ by 6%).
- **Repetition:** once per GPU of a two-GPU node; C is the mean of the two runs; the runs must agree within 2%, otherwise repeat.
- The capacity is measured again whenever the engine changes (Section 0.3).
- In practice the schedules of a model are built from the first measurement (the engine check), and the job that runs them measures FCFS's capacity once more on each of its two GPUs. Those two must agree with the first within 2%; otherwise the loads are re-based and the runs repeated. LLaDA2.0-mini: first measurement 3.432 req/s (job 3614145) → schedules `m5/arrivals/llada20/*c343.npy`; the two checks are in job 3614242.

### 1.2 Arrival schedules (loads relative to each engine's capacity; `tools/sched/rebase_scenarios.py --capacity C`)

| ID | Arrivals | Mean load | Purpose |
|---|---|---|---|
| S1 | BurstGPT window 2 (real timestamps, thinned to C) | 0.5 C, 60-s peak above 2 C | heavy bursts: the queue that scheduling is for |
| S2 | BurstGPT window 1 | 0.9 C | sustained load with milder bursts |
| S3 | Azure LLM inference trace, code | 0.5 C, 60-s peak about 3 C | a second real trace from another provider |
| S4–S6 | Poisson | 0.9, 0.95, 1.0 C | steady load near capacity (DistServe / Sarathi-Serve style) |
| S7 (sweep) | Poisson | 0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2 C | latency against load, SLO attainment, goodput |

- **Prompts:** a seeded random sample of the evaluation split, in arrival order. The seed is the run's *request-order seed*.
- **Paired design:** every policy of a cell sees the same arrival times and the same prompts in the same order.
- **Known limitation, to be stated in the paper:** a load relative to a t = 0 capacity forms no queue on an engine whose batches are short of rows at moderate concurrency. Under Poisson 0.9 / 0.95 C, Nemotron's block-synchronous plans never started with 32 rows (job 3613371, `m5/plan_fill.py`). S7 extends to 1.2 C for this reason, and every Poisson cell reports the share of busy time in full plans.

### 1.3 Metrics

| Kind | Metric | Notes |
|---|---|---|
| Primary | end-to-end latency: mean, P50, P90 | as DWS; the first 10% of arrivals of a schedule are warm-up and left out |
| Primary | time to the first block (TTFB): P50, P90 | the dLLM counterpart of TTFT |
| Primary | per-token latency (latency / output tokens): mean, P90 | the team's "block-level token latency" can be derived from the same logs |
| Secondary | P99 latency; the maximum wait | tail; the guard's target |
| SLO | attainment at SLO = k × L_solo(r), k ∈ {3, 5, 7} | L_solo(r) = the request's forwards in the evaluation trace × the single-row forward time of the one-at-a-time runs (TeDiServe's 5× rule, swept as DistServe sweeps its SLO scale) |
| Goodput | the largest S7 rate with ≥ 90% attainment at k = 5 | DistServe's definition |
| Engine | capacity (Section 1.1); ms per forward and per row-forward; rows per forward | from `FLUX_PLAN_TIMING` |
| Quality | GSM8K exact match on every run's GSM8K requests; texts identical one at a time for exact changes | `m4/report_sched.py`'s extraction |
| Estimator | Kendall τ (held out) by stage and finished blocks; MAE and median relative error of the remaining work | `m5/stage_tau.py`, `m5/blend_opt.py` |
| Cost | policy time per plan; kNN query time; priority updates per second; calibration time; profile size | from timing and policy logs |

### 1.4 Policies and their flags (all with `--scheduler-decode-with-prefill`)

| Row | Name in the paper | Flags |
|---|---|---|
| FCFS | FCFS | none (native order) |
| A | prompt + retrieval | `--request-policy srpt --policy-profile P` |
| +M | + mask vector | A + `--policy-mask-profile M` |
| +B | + calibrated blend | +M + `--policy-blend` |
| **FS** | **FlowServe (complete)** | +B + `--policy-boost 1 --policy-boost-step-ms δ` |
| OR | Oracle (upper bound) | `--request-policy oracle --policy-oracle T` (the evaluation trace's forwards per block), same engine and preemption |
| DA | DWS-style aging | A or FS's estimator with `--policy-aging 0.1/30` instead of the guard |
| SJF | non-preemptive SJF at admission | srpt with R = B_f (nothing preempted among residents) |
| MLFQ | no prediction | `--request-policy mlfq` |

### 1.5 Repetitions and statistics

- **Headline cells:** FCFS and FS on S1, S2, S3, S6 for every model, plus the best baseline in Sections 4–5. Each is run with **request-order seeds 0, 1, 2**.
- **All other cells:** seed 0 only, labelled "single run".
- **Per run:** the ratio FCFS / policy for the mean, P90 and P99, with a paired bootstrap 95% interval over requests (10,000 resamples, requests paired by arrival).
- **Per cell:** the median over the seeds with [min, max]; the claim rule of Section 0.5.
- **Variance budget:** under load the texts depend on the batch (bf16 non-invariance, `dev_guide.md` Section 10.45). Runs of one policy differed by up to 3.8% in total work (job 3613371). The three seeds measure this noise directly; no claim is made on a difference smaller than the seed range.

### 1.6 Gates before a long run

1. **Exact engine change:** 60 texts one at a time identical to the reference engine's, and the t = 0 capacity.
2. **Inexact engine change** (Gemma's sampler): GSM8K accuracy on the 1219 GSM8K requests of the evaluation trace within the binomial noise of the reference (0.947, job 3610582; a difference of two proportions has SE ≈ 0.009, so the gate is |Δ| < 0.02), and the distribution of forwards per canvas.
3. **New flag or path:** a short GPU run that reaches it with a burst (48–200 requests) before a job relies on it.
4. **Profiles:** the calibration traces and the profile are built on the final engine when the decoder's outputs differ from the old engine's (Gemma's sampler); otherwise they are reused (exact kernels change no text).

### 1.7 Where things go

- Run directories under `/scratch/11683/mwang26/fluxsched/m5/<name>/run_<job>`; reports with `m5/report_ladder.py`, `m4/report_guard.py`, `m5/plan_fill.py`, `m4/by_work_log2.py`.
- Every job: `dev_guide.md` Section 10 entry, `result.md` (per model), `status.md`.

---

## 2. RTX PRO 6000

Experiment IDs are `P.<model>.<n>`: L20 = LLaDA2.0-mini, L21 = LLaDA2.1-mini, L22 = LLaDA2.2-mini, GEM = Diffusion-Gemma, NEM = Nemotron-14B. GPU-hours (GPU-h) are estimates: a set of six schedules takes about 2.5 h on one GPU (S1 45 min, S2 35, S3 38, S4–S6 12 each), a set of S1, S2, S3, S6 about 2.2 h.

### 2.0 The plan of 2026-10-25 (current; supersedes Sections 2.1–2.7 and 6 where they differ)

Everything below runs on the frozen engines of Section 0.3, with the output caps of Section 0.4 (since 2026-10-25 21:26); each job's reading rules are written in its script before it runs. Job hours are two-GPU job time (one running job at a time on `rtx-small`).

**Phase 0 — freeze the engines (done 2026-10-25 18:42, read 20:40; `dev_guide.md` Sections 10.137–10.138).**

| Job | Content | Hours | Decides |
|---|---|---|---|
| KT4 = 3639538 (17:10–18:04) | SplitKV check; the device plan loop; the agent engine with FP8 KV + W4A4 at R 16 (GSM8K + capacity) and 32 | 0.9 | device loop out (no gain); SplitKV exact, pays for long contexts at low concurrency (wiring: the user's call); W4A4 on the agent engine misses (w2) by one request (the user's call) |
| NK1 = 3639646 (18:04–18:33) | Nemotron at B_f 32: BF16 against FP8 KV (GSM8K 1219, 30 texts one at a time, capacity) | 0.5 | FP8 KV enters Nemotron's engine (GSM8K 0.924 against 0.907) |
| BS3 = 3639875 (18:33–18:42) | LLaDA2.1/2.2 at B_f 64 and 128 with a smaller KV budget (0.45, 0.35, 0.25) | 0.15 | no budget helps: the graphs kept one fp32 logits tensor per bucket; fixed in `src_q58`, measured again by BS4 (in PI1B) |

**Phase 1 — the short workload on every model again.** Per model: (1) the inputs, two models per job: the calibration trace and its profiles (prompt vector, mask vector and its layer, blend weights), the evaluation trace and the Oracle table, FCFS's capacity → C, δ and the schedules S1–S6, all without the cap; (2) the runs: FCFS and FS × S1, S2, S3, S6 × request orders 0, 1, 2 (headline cells), and the ladder A, + mask vector, + blend, Oracle × S1–S6 in order 0.

| Model | Inputs | Runs | Hours |
|---|---|---|---|
| LLaDA2.0-mini | 1 | headline + ladder | 7 |
| LLaDA2.2-mini | 1 | headline + ladder | 6 |
| LLaDA2.1-mini | 1 | headline only (no ladder: user, 2026-10-25) | 4 |
| Diffusion-Gemma | 1 | GS1/GS2's set at R = 128, B_f = 16: ladder, orders 1 and 2, the R = 16 and 64 references | 14 |
| Nemotron-14B | 2 | headline only (no ladder: user, 2026-10-25; C ≈ 0.6 req/s makes every schedule long) | 8 |

About 40 h.

*State (2026-10-26 01:44; `dev_guide.md` Section 10.144):* inputs done for LLaDA2.0-mini and Gemma (CI1) and LLaDA2.2/2.1 (CI2), all requests complete, GSM8K within 0.003 of the capped references; C = 10.630, 15.222, 11.068 and 3.588 req/s. Runs: SL1 (LLaDA2.0-mini) read 2026-10-26 09:57 (`dev_guide.md` Section 10.147): valid; FS / FCFS of the mean 1.10 / 1.14 / 1.18 over S1, S2, S3, S6 (W2 1.61×, W1 1.07×, Azure 1.01×, Poisson 1.0 0.91×), the Oracle 1.30×, no rung passes the rung rule; at B_f 128 only W2's burst leaves a queue to reorder. SL2 (LLaDA2.0-mini at higher loads; user, 2026-10-26: "加一组实验看看吧"; `dev_guide.md` Section 10.150): SL1's schedules k times as fast (Poisson 1.0 at k = 1.1, 1.2, 1.3; W2, W1, Azure code at 1.2), the whole ladder, FCFS and FS in three orders; job 3642981, read 2026-10-27 00:22 (`dev_guide.md` Section 10.155): rule (l1) holds (FCFS / FS of the mean at Poisson 1.1 / 1.2 / 1.3 C: 1.224 / 1.403 / 1.403, medians over three orders, every interval above 1; W1 × 1.2 1.495, W2 × 1.2 1.618), so LLaDA2.0-mini's evaluation shows the load sweep (FCFS, FS and the Oracle against the load) beside the headline cells; A, + mask and + blend pass the rung rule there (1.53, 1.61, 1.64× over the six), the guard does not (+18% of the mean), the Oracle 1.83×; (c1) missed (FCFS 0.963× CI1's C, server spread). LLaDA2.0-mini's Phase 1 is done. SG1 (Gemma, order 0 at R = 128) read 2026-10-26 12:07 (Section 10.149): valid; FS 1.33×, + blend 1.84×, the Oracle 2.14× over S1, S2, S3, S6; A and the canvas vector pass the rung rule, the blend and the guard do not. SG2 (Gemma, orders 1 and 2 at R = 128, R = 16 and 64) read 2026-10-26 19:22 (Section 10.152): valid; FS / FCFS 1.327 / 1.385 / 1.370 over the three orders, every interval above 1; R = 128 pays against 16 ((g2)) and the canvas vector pays only at large R ((g1): A → + blend 1.130 at R = 128, 0.960 at R = 16); FS at R = 128 ties R = 64. Gemma's Phase 1 is done. LLaDA2.1/2.2: `--decode-fused-vocab` adopted (KT6b, Section 10.148), so their capacity steps (C, δ, schedules) run again before their runs: CI3 (capacity steps on fresh servers, CI2's profiles and Oracle table kept), then SL22 (LLaDA2.2-mini, headline cells + ladder) and SL21 (LLaDA2.1-mini, headline cells), chained after SL2 by `m7/chain48.sh` (2026-10-26 17:34; `dev_guide.md` Section 10.151). CI3 and SL22 read 2026-10-27 00:22 (Section 10.156): C = 22.160 (LLaDA2.2) and 15.401 (LLaDA2.1) req/s; SL22 valid, FS / FCFS 1.188 / 1.244 / 1.287 over the orders (W2 1.851, W1 1.192, Azure 0.981, Poisson 1.0 1.108), the Oracle 1.370, no rung passes the rung rule; LLaDA2.2-mini's Phase 1 is done. SL21 (LLaDA2.1-mini, job 3645474) read 2026-10-27 15:14 (Section 10.159): valid; FS / FCFS 1.319 / 1.286 / 1.326 over the orders (W2 1.975, W1 1.352, Azure 0.972: 2–5% slower by the claim rule, Poisson 1.0 1.187); FS's P99 5–22% above FCFS's. Nemotron (user, 2026-10-26: after the LLaDA models and the agents): NI1 and SN1 (jobs 3646791, 3646846; chained by `m7/chain51.sh`) read 2026-10-27 15:14 (Section 10.159): C = 0.716; FS / FCFS 1.126 / 1.152 / 1.176 (W2 1.416, W1 1.047, Azure 1.133, Poisson 1.0 1.025); two FS runs named on GSM8K (order 2, 116 problems each). **Phase 1 is done on all five models.** KT5: SplitKV enters the long-context and mixed workloads' engine.

**Phase 2 — the mixed workload on every model, and its attribution on LLaDA2.0-mini.**
- *Build first (CPU):* the mix generator (Section 0.4: Mooncake input length × DeepSeek-R1 output class → W-LC, W-LO or a short request), its calibration split (the three calibration pools), schedules S1, S2, S3, S6 rebased to the mix's capacity; the **shortest-prompt-first** baseline (SPF: the prompt's length as the size estimate; a new policy, CPU-tested).
- *Per model:* inputs (calibration trace on the mixed calibration split, profiles, capacity, schedules) and runs: FCFS, SPF, FS and the Oracle × S1, S2, S3, S6; FCFS and FS also in request orders 1 and 2.
- *LLaDA2.0-mini also:* W-LC alone and W-LO alone (FCFS, SPF, FS × S1, S2, S3, S6), to show which class the gain comes from.
- *Accuracy per class:* GSM8K (short requests), LongBench's scorers (W-LC), LongBench-Write's length score (W-LO); the share of requests that reach the window; the guard's tails per class.
- About 45 h for the five models and 10 h for the attribution.

*State (2026-10-27 15:14; `dev_guide.md` Section 10.158):* MI1 (job 3646348) built LLaDA2.0-mini's inputs (mix C = 4.190 req/s, 0.394× the short workload's; δ 0.837 ms; a = 0.004662, b = 0.000375; mask layer 16; Oracle table 6,000) with accuracy on the memory path kept, but its gate (x5) failed: the stress check never retracted, so SM20 / SR20 did not run. Its records showed two faults of `--kv-admission memory` (the allocator's free pages leave out the tree's pages of finished requests; the native token size counts no pending prefill), fixed in `src_q64`. User, 2026-10-27: "LLaDA2.2/2.1 的混合负载输入任务现在就可以写了，到时候直接跑": MI2 (job 3649537, `m8/mix/submit_mi2.sh`) measures LLaDA2.0's capacity steps again with the fix, builds LLaDA2.2's (with its Oracle table) and LLaDA2.1's inputs (headline only, no Oracle), and runs a stress check that must retract on each (80 long outputs on 640 pages); `m7/chain52.sh` then runs SM20, SR20, SM22, SR22 and SM21 (`m8/mix/submit_mx.sh`) for each model whose gate holds. Before: *State (2026-10-27 01:07; `dev_guide.md` Section 10.157):* the memory question of Section 10.154 is decided: option (A), the host tier with retraction at R = 1024 (user, by 00:14: "A吧"). Built for LLaDA2.0-mini: tree `src_q63` with `--kv-admission memory` (without it the host tier deadlocks at R = 1024: new prefills take the pages that retractions free) and `--request-policy spf`; the requests (`data/mix`: 6,000 evaluation = 46% short, 45% long-context, 8% long-output; 1,200 calibration); FS's work priced by the prefill and the context (a, b fitted on the frozen engine without the constant). MI1 (inputs and the memory path's GPU check), SM20 (FCFS, FS, SPF, Oracle × S1, S2, S3, S6, order 0) and SR20 (FCFS, FS, orders 1 and 2) chained by `m7/chain51.sh` after AG5 and before Nemotron's NI1/SN1. Not built yet: LLaDA2.2/2.1's mix inputs (MI2), Gemma's and Nemotron's mix, LLaDA2.0-mini's long contexts and long outputs alone.

**Phase 3 — more agent sessions** (LLaDA2.2's agent engine as KT4 leaves it): the replay at 64, 128, 256 and all 300 sessions at t = 0, and open session arrivals at higher rates; call-FCFS, Continuum's program order, ours (the session estimate with the guard). About 5 h.

*State (2026-10-26 20:00; `dev_guide.md` Section 10.153):* AI1 (the inputs on the frozen agent engine: AG3a's calibration again and the session profile, the capacity at 32 sessions, the schedules) and AG5 (64 + 128, 256 and 300 sessions at t = 0, 40 sessions at loads 1.0 / 1.25 / 1.5; call-FCFS, prog-FCFS, ours + guard, oracle + guard; call-FCFS not at 256 and 300, where it thrashes for about 2 h a run) prepared, rules (i1)–(i4) and (b1)–(b5); chained after SL21 by `m7/chain49.sh`, before Nemotron (user, 2026-10-26). *Read 2026-10-27 15:14* (jobs 3645816, 3646285; Section 10.159): C_A = 15.738 rounds/s (1.55× the BF16 engine's); (b1), (b2) hold: Continuum's session order cuts call-FCFS's mean session time to 0.111× (64 at t = 0), 0.092× (128), 0.889× (load 1.5); (b3) does not hold (ours + guard 0.986, 1.068, 0.978× prog-FCFS's mean at 256, 300 sessions and load 1.5), as expected; the oracle + guard 0.86–0.98×; online τ 0.54–0.56. Phase 3 as planned is done.

**Phase 4 — comparisons (the user's call):** SGLang at 256 running requests (J9c, BF16 on both sides); DWS on the new engine (J13/J14 ran on the BF16 engine); the B200 (Section 3, with the team).

**Order and total** (user, 2026-10-25: "先把短请求负载和混合请求负载跑完吧。当然了，先等KT4,NK1和BS3"). Phase 0 (KT4, NK1, BS3), then Phase 1 (PI1 = the inputs of LLaDA2.0-mini and Gemma, chained after BS3; then their runs; then the other three models) while Phase 2 is built on the CPU, then Phase 2, then Phase 3. About 105 h of jobs, four to five days of queue if nothing waits (abstract 2026-12-01, paper 2026-12-08). Cut order if time runs short: the mix's request orders 1 and 2 on the secondary models, LLaDA2.2's ladder.

### 2.1 The standard set (every model)

| ID | Experiment | Content | Runs | GPU-h |
|---|---|---|---|---|
| P.x.0 | Final engine | capacity × 2 GPUs; 60 texts one at a time; 300 at concurrency 32 (GSM8K) | 4 | 0.5 |
| P.x.1 | Calibration artifacts | profile of the prompt vector; eager layer calibration (614 prompts, `FLUX_TRACE_LAYERS`), layer sweep, mask profile and its layer; blend weights (logged at server start); ICC; the evaluation trace (5845, for the Oracle table and the estimator results); held-out mask vectors from a first-block run over the evaluation split (`MASKLOG`) | 3–4 | 1–4 |
| P.x.2 | Estimator quality (offline, held out) | τ by stage and finished blocks (Figure 5 per model), MAE, the blend weights and the three correlations of Equation 6 | CPU | 0 |
| P.x.3 | **Ablation ladder** | FCFS, A, +M, +B, **FS**, OR × S1–S6 | 36 | 15 |
| P.x.4 | **Repetitions** | FCFS, FS × S1, S2, S3, S6 × seeds 1, 2 | 16 | 9 |

Reading of P.x.3 (pre-registered): each row is compared with the row above it and with FCFS on the same schedule. A component counts as helping on a model if its mean ratio over the row above is above 1 in at least four of the six schedules and its geometric mean over the six is above 1. The share of the Oracle's gain, (FCFS − policy) / (FCFS − Oracle), is reported per schedule.

### 2.1b The "+ arrival probe" rung (every model; added 2026-10-19 22:36, user: "既然把到达时探测设置为了main method...")

The complete method gains the arrival probe (`CLAUDE.md`, Method; `dev_guide.md` Section 6.10): the ladder becomes FCFS → A → + mask vector → + blend → + guard (FS) → + arrival probe, with the Oracle as the bound. *Since 2026-10-20 (the account of the method, `CLAUDE.md`): the probe is the route for models whose memory caps R (Diffusion-Gemma, R = 16), not a rung of every model; for the LLaDA models a large R is tested instead (J2c, J10). PR1 fails the rule below; PR2 is running; steps 2 and 3 of the order of work wait for a passing reading.* *Since 2026-10-24 (user): probes are a measured alternative in the paper, like the predictive admission, and no deployment uses them: R = 1024 beats PR2's gated probe on the LLaDA models, GPK's probe with keep stays within the run-to-run spread on Diffusion-Gemma (`dev_guide.md` Section 10.106), and agents carry their session's estimate.*
- **Order of work (user, 22:30).**
  1. PR1 checks the Python version on LLaDA2.0-mini (job 3618878, after J7; reading rules r1–r4 in `m5/submit_probe1.sh`).
  2. If it helps: the probe is rewritten in C++ in the native scheduler and built into a separate install (`SITE_ALT`, loaded only by the probe's jobs; the shared build in `pyenv/site` stays for the queued jobs).
  3. Then the rung for LLaDA2.2 and LLaDA2.1, and for Diffusion-Gemma and Nemotron with their ladders (J3b′, J8): `m5/submit_proberung.sh <model>` (SRCQ = the C++ tree, SITEQ = its build).
- **Runs of the rung** (per model; the FS baseline comes from the model's ladder job): FS + probe (gate always) on S1–S6 with its capacity and 30 texts one at a time; FS + probe with request orders 1 and 2 on S1, S2, S3, S6; the control, FS with the adapter's admission and no probe, on S1 with 30 texts one at a time. Probe slots 8 (LLaDA2.x, Nemotron), 4 (Diffusion-Gemma, whose KV is reserved per resident slot).
- **Reading rule, fixed before any of these jobs.** The rung helps if:
  - in W2, FS+probe / FS of the mean is at most 0.95 in each of the request orders 0, 1 and 2, and of the P99 at most 1.05;
  - the other schedules (order 0) stay within ±3% of FS;
  - the control is within ±3% of FS in W2, and the texts one at a time with the probe equal the control's.
- This rule replaces the six-schedule rung rule of Section 2.1 for this rung. The simulator puts the probe's whole gain in the heavy burst: the other schedules leave no room for any estimate before admission (`dev_guide.md` Section 10.68).
- **PR1 read (2026-10-20 11:30; `dev_guide.md` Section 10.70): step 1 fails.** W2's mean 0.896 / 0.895 / 0.883 of FS's (met), its P99 1.061 / 1.058 / 1.053 (missed), W1 +5.4% mean and +21% P99 (missed), the control −4.0% in W1 (missed, inside the run-to-run spread). Steps 2 and 3 are not started; the next step is the user's (PR2 proposed: a queue gate at 2R and the guard at C = 1 and 2 in W2).
- **PR2 (the user, 2026-10-20 11:42).** The probe behind a queue gate at 2R and the guard at C = 1 and 2, on LLaDA2.0-mini (`m5/submit_probe2.sh`; rules q1–q4 in its header). PASS (q1–q3) makes the rung the probe with the gate at 2R and C = 1, and steps 2 and 3 follow with that gate; FRONTIER (q1, q2, q4) leaves the method's C with the probe to the user; FAIL moves the probe to the analysis.

### 2.2 LLaDA2.0-mini (main model)

Status: the final engine is measured by job 3614145; P.L20.0, P.L20.3 and P.L20.4 (the ladder and the repetitions) by job 3614242 (`result.md` Section I.1, `dev_guide.md` Section 10.62). Legacy results on the engine before the MoE table and the masked head (jobs 3594643, 3595039, 3596096) are kept as such.

Standard set (Section 2.1), then:

| ID | Experiment | Content | Runs | GPU-h |
|---|---|---|---|---|
| P.L20.5 | **Leave-one-out ablation** | FS without one component: −stage 2 (A + blend + guard), −blend (+M + guard), −guard (+B), −preemption (FS's estimator with R = B_f), −sub-block plans (FS on the block-synchronous engine); × S1, S2, S3, S6 | 20 | 11 |
| P.L20.6 | **Load sweep** | FCFS, A, FS × S7 (seven loads) | 21 | 4 |
| P.L20.7 | **Guard sensitivity** | FS with C ∈ {0.5, 2, 4} and with DWS's fixed aging (DA) instead of the guard (C = 1 and no guard are in the ladder); × S1, S2, S3, S6. Output: the mean–P99 frontier | 16 | 9 |
| P.L20.8 | Resident limit | FS with R ∈ {256, 1024} (R = 64 in the ladder); × S1, S2, S3 | 6 | 4 |
| P.L20.9 | Plan length | T ∈ {1, 4, 8} (T = 2 in the ladder): capacity and FS on S1, S2 | 9 | 4 |
| P.L20.10 | Calibration sensitivity | offline: calibration subsets of 100, 200, 400 and 614 prompts (five draws each), and cross-dataset calibration (two datasets calibrate, the other two are tested), τ by block; online: FS with the 200-prompt profile on S1, S2 | CPU + 2 | 1 |
| P.L20.11 | Cost of the policy | from the ladder's logs: policy time per plan, kNN query time, updates per second; capacity with FS against FCFS (t = 0, both GPUs) | 2 | 0.3 |
| P.L20.12 | Offline batch | 1000 requests at t = 0: time to finish 50%, 90%, 100%, FCFS against FS | 2 | 0.3 |
| P.L20.13 | Engine breakdown | capacity of: block-synchronous; + decode with prefill; + plans T = 2; + fused step; + masked head; + MoE table. Existing jobs where the engine is the same; one capacity run per step on the final tree otherwise; texts identical at every step | 6 | 1.5 |

LLaDA2.0-mini total: about 4 + 9 + 15 + 11 + 4 + 9 + 4 + 4 + 1 + 0.6 + 1.5 ≈ **63 GPU-h**.

### 2.3 Diffusion-Gemma

Order (user: kernel before the formal runs; "给gemma加一个调优表"):

| ID | Experiment | Content | Runs | GPU-h |
|---|---|---|---|---|
| P.GEM.A | MoE table | `tools/moe/tune_moe.py` generalised (`TUNE_MOE_SHAPE=128,704,2816,8`, `TUNE_MOE_ACT=gelu_tanh`, M grid 16–4096 with the canvas sizes 256 × rows first; SGLang's TMA-sorted down GEMM is not a candidate for gelu_tanh); tuned on GPU 1 of job 3614242 (at most 75 min). **Adopted if** the MoE output is bit-identical to the default tiles at every M of the grid and Gemma's t = 0 capacity rises by more than 2% (the run-to-run spread of the capacity, Section 1.1); otherwise Gemma runs on the default tiles | 2 | 1 |
| P.GEM.B | Sampler kernel | the one-pass sampler (if adopted): CPU tests in the image (Triton interpreter against the float64 reference; chi-square of the samples), compile check; on the GPU: the gate of Section 1.6 item 2 (GSM8K on the 1219 GSM8K evaluation requests), forwards per canvas, capacity | 2 | 2 |
| P.GEM.0–4 | Standard set | on the final engine (kernel + table); calibration and evaluation traces rebuilt (the sampler changes the texts); canvas vector (the first canvas at its first forward). **Since 2026-10-23 (user, after GP1c): on the KV page pool at R = 64 (main), R = 16 on the same pool as the reference; jobs J3c and J3d** | 59 | 28 |
| P.GEM.6 | Load sweep | FCFS, A, FS × S7 (Gemma's R = 16 leaves an admission queue: the contrast to LLaDA) | 21 | 4 |

Gemma total: about **35 GPU-h**.

### 2.4 Nemotron-Labs-Diffusion-14B

| ID | Experiment | Content | Runs | GPU-h |
|---|---|---|---|---|
| P.NEM.B | Engine | (1) the prefill token budget (`--nemotron-prefill-token-budget`, default 8192 padded tokens; tree `src_q26`): a prefill plan's rows in length-sorted launches, which removes the OOM of job 3613371 (dev_guide 10.56); texts one at a time identical (60), capacity at t = 0 unchanged within 2%. (2) The 257 evaluation requests that failed there traced again, the Oracle table rebuilt over all 5845. (3) The decode-step kernel only if job 3614145's step profile passes the rule of `dev_note.md` Section 11.4 | 2 | 2 |
| P.NEM.0–4 | Standard set | on the final engine at R = 1024 (user, 2026-10-21); the Oracle table, the mask profile and the held-out vectors of job 3614145 are reused (the kernel is exact) | 54 | 25 |

Note for the paper: Nemotron's plans are block-synchronous, so preemption acts at block boundaries only; report the share of busy time with full plans per schedule.

Nemotron total: about **26 GPU-h**. Legacy (no kernel, ablation only): FCFS, A, A + guard (job 3613371).

### 2.5 LLaDA2.2-mini

Standard set on the final engine (MoE table). FCFS and A of job 3610425 and the guard of job 3611702 are legacy (no table). Calibration artifacts from job 3614145 (layer calibration block-synchronous and eager, since the decode trace refuses plans). About **25 GPU-h**.

### 2.6 LLaDA2.1-mini

Standard set on the final engine (MoE table); its evaluation trace, profile and Oracle table exist (job 3612008); layer calibration in job 3614145. About **25 GPU-h**.

### 2.6a LLaDA2.2-mini on an agent workload (P.AG; option B, user 2026-10-19: "暂时先做B"; `dev_note.md` Section 14, `dev_guide.md` Section 10.61)

- **Workload.** The first 2000 requests of Mooncake's toolagent trace (FAST'25 release), 1966 kept: arrival times, input lengths and prefix sharing from the trace; token-id prompts of real text with an evaluation request's task as the last turn (`tools/sched/agent_trace.py`, `m5/agent/agent_w0.jsonl`). Outputs are the model's own (EOS, cap 1024).
- **Engine.** LLaDA2.2's final engine (Section 0.3) + FA4 reading the KV pages on sm_120 (overlay) + `--max-model-len 65536` + GPU memory 0.75; `--enable-prefix-cache` unless stated.
- **Schedules.** The trace's own pace, scaled to 0.8, 0.9 and 1.0 of C_A (FCFS with the cache, the first 1000 requests at t = 0); in trace order (a later request extends an earlier prompt), so no request-order seeds.
- **Policies.** FCFS; FS (the complete method, δ from the agent capacity run less the fitted prefill); FS + `--policy-prefill-cost` (fitted on AG1's runs one at a time); Oracle + the prefill; FCFS without the cache.
- **Metrics.** Section 1.3, plus the share of prompt tokens the cache served (`cached_frac`), TTFB in particular.
- **Checks.** AG1's reading rules (`m5/submit_agent1.sh`): the overlay's GPU tests, texts identical one at a time with the overlay and with the overlay + 65536 + the cache; agent texts with and without the cache (reported); the prefill fit R² ≥ 0.9. Kendall's tau of the three estimator stages on the agent requests (AG1's decode trace and policy log, offline).
- **Jobs.** AG1 (`m5/submit_agent1.sh`, about 3 GPU-h) and AG2 (`m5/submit_agent2.sh`, about 6 GPU-h; its first step applies AG1's rules, `m5/agent_decide.py`).

**The real agent workload (P.AG3; user, 2026-10-22: "肯定是要用真实的benchmark，用vllm测agent的那个benchmark（或者sglang）"; `dev_note.md` Section 14.8, `dev_guide.md` Section 10.82).** It replaces the synthetic window above (AG1, AG2: legacy) as the agent benchmark.
- **Workload.** SGLang's `agentic-trace` replay (PR #29215) of OpenHands sessions from nebius/SWE-rebench-openhands-trajectories: rounds back to back inside a session, the served reply fed back, the trace's tool results and user messages; sessions start as a Poisson process at 0.8, 0.9, 1.0 of the replay's capacity (λ = L · C / R̄). Natural output lengths (cap 1024), sessions cut at 65,536 tokens, the model's chat template with the trace's tools.
- **The kNN's data.** 100 calibration sessions of repositories that the 300 evaluation sessions never use (SHA-1 split 0.2 / 0.8); the calibration run takes 15 rounds per session with the trace's own history (1,500 requests). Diffusion-Gemma keeps the 614 ordinary prompts (user).
- **Policies.** FCFS; FS with the agent profiles; FS + the prefill term; the arrival probe (the memory-capped case of the account); FS with the 614-prompt profiles as the control for the kNN's data.
- **Engine options for the memory-capped case** (dev_guide 10.83): the KV cache's host tier (`--kv-host-pages`), retraction by priority (`--retract-by-priority`), the context-priced remaining work (`--policy-context-cost`, B fitted from AG3a's plan timing); R = 8 without the tier, 16 with it (user).
- **Jobs.** AG3a (`m6/submit_agent3a.sh`, the gate: calibration run and profiles, capacity, FCFS and FS with the 614 profiles at 0.9; rules (a)–(d) in its header); AG3b (the comparison) after it.

### 2.7 Cross-model summaries on the PRO 6000 (no extra runs)

- **Main result:** FS against FCFS, mean / P90 / P99 ratios with seed ranges, five models × S1–S6.
- **Ladder per model:** the share of each component; Oracle gap.
- **Estimator per model:** τ by finished blocks (held out), blend weights, residual ICC.
- **Accuracy table:** GSM8K for every policy and model; texts identical for exact changes.

PRO 6000 total for Sections 2.2–2.6: about **175 GPU-h**, i.e. about 90 h of two-GPU jobs; with Sections 4–5 on this GPU about **210 GPU-h**.

---

## 3. DGX B200

Prerequisites (owner: the team for access; this branch for the port):

| ID | Item | Content |
|---|---|---|
| B.0a | Access | which allocation, how many node-hours, when (open with the team; `paper_plan.md` Section 3) |
| B.0b | Build | the image for sm_100 (FA4 targets Blackwell natively; flux-kernel built for sm_100; the Triton kernels compile for sm_100, so far checked for sm_90 and sm_120 only) |
| B.0c | Tests | the runtime suite on the node; 60 texts one at a time twice on the same GPU (determinism); texts against the PRO 6000 are not expected to match bit for bit: GSM8K accuracy within the gate of Section 1.6 |
| B.0d | MoE tables | the tree's B200 table for E = 256, N = 512 (commit `54a6783`; check that it loads on the node); Gemma's table tuned on the B200 (as P.GEM.A) |
| B.0e | TP for the flash model | FluxServe itself serves LLaDA2.0-flash at TP = EP = 4 (`docs/serving/llada2.X/llada2.0.md`); what is single-rank is ours (checked 2026-10-22, 21:5x; user: "可以改代码支持TP4（我记得原本引擎已经支持TP，EP那些了，你可以先看看）"): (1) plans of T forwards (`--decode-plan-forwards`): the other ranks rebuild every request from the broadcast payload at each plan, so a block paused on rank 0 is restarted on them (`PlanState` checks the request object, and `partial_block_forwards` is not sent); (2) the admission vectors read `word_embeddings.weight`, which is one rank's vocabulary shard under TP: the full table has to be gathered across the ranks once at startup; (3) the KV host tier's copies run on rank 0 only (each rank holds its heads of every page): the copies have to be broadcast as plans are; (4) recompute preemption stays single-rank (Diffusion-Gemma only). Being built in tree `src_q42` (Python; prior art in `dev_note.md` Section 24); verified on the GPU by B.0f, run at TP 4 when a B200 node is available (user: "做TP4等到有卡了再做") |
| B.0f | TP 2 gate on the PRO 6000 | before any B200: one rtx-small node (two PRO 6000), LLaDA2.0-mini or LLaDA2.2-mini at TP = EP = 2 against TP 1 on the final engine: texts identical one request at a time with plans of 2 forwards; FS runs with TP 2 and its admission vectors and mask vectors equal TP 1's (policy logs); the agent replay's interleaved rounds identical with the host tier at TP 2. About 1 h; **after every experiment now planned** (user, 2026-10-22 about 22:10: "TP2等目前所有实验跑完了再做"): after J11, GP1c, J12, AG4, Diffusion-Gemma's standard set, J9 and D.1–D.3 |

Experiments (IDs `B.<model>.<n>`, same definitions as Section 2.1):

| ID | Model | Content | Runs |
|---|---|---|---|
| B.x.0–1 | all four | final engine, capacity; the PRO 6000 calibration profiles reused (the estimator does not depend on the GPU), checked by the held-out τ of a B200 evaluation trace (cross-hardware transfer, as DWS reports) | 4–6 each |
| B.x.3 | LLaDA2.0-mini, LLaDA2.0-flash | full ladder × S1–S6 | 36 each |
| B.x.3' | Gemma, Nemotron-14B | FCFS, A, FS, OR × S1–S6 | 24 each |
| B.x.4 | all four | repetitions: FCFS, FS × S1, S2, S3, S6 × seeds 1, 2 | 16 each |
| B.x.6 | LLaDA2.0-mini, LLaDA2.0-flash | load sweep, FCFS, A, FS × S7 | 21 each |
| B.S | LLaDA2.0-mini, LLaDA2.0-flash | the SGLang comparison of Section 4 | Section 4 |

Single instance per model: one GPU, or four for the flash model (TP 4 / EP 4). The other GPUs of the node run other cells in parallel; cross-instance routing is out of scope.

**Agents on four GPUs (B.AG; written 2026-10-22, by 21:59; user: "agent在四卡上可能也有别的实现，现在可以先写进实验计划里").** Not run before AG4 is read (the session order) and B.0e/B.0f pass. One node, the same four GPUs, the agent replay with tool time added (a recorded or modelled duration per tool, as Continuum measures it) and without; metric: the sessions' completion time (mean, P90, P99) and sessions per hour at the same four GPUs. Candidates:

| ID | Layout | What it tests | Needs |
|---|---|---|---|
| B.AG.1 | one instance, TP = EP = 4 | four times the KV pool of one GPU in one instance: the memory cap on R lifts (R = 16 on one PRO 6000 at 30-60K tokens of context), so agents move from the account's small-R regime towards the large-R one where steps 2 and 3 pay; the host tier per rank | B.0e (2), (3) |
| B.AG.2 | four instances, TP 1, sessions pinned to an instance | data parallel with session affinity: a session's rounds go to the instance that holds its prefix cache (new sessions by least load), as SMetric routes follow-up turns; the router is the minimum for agents to keep their cache, not the deferred cross-instance design (`instance.md`) | a sticky router in the client or a thin proxy |
| B.AG.3 | two instances at TP = EP = 2 | the middle point of B.AG.1 and B.AG.2 | B.0e |
| B.AG.4 | prefill and decode on separate GPUs | agent rounds are prefill-heavy (about 650 new tokens over 29.5K of context, one block of output): disaggregation as Sangam measures it for dLLMs (arXiv 2607.04206) | KV transfer between instances; the largest item, only if B.AG.1-3 leave the prefill as the bottleneck |

The session order of AG4 (whichever wins there) runs in every layout; the cross-instance part stays a discussion paragraph in the paper (user, 2026-10-22: "跨实例在论文里写一段讨论就够了 ... 这个确实").

---

## 4. Comparison with SGLang

The team's draft compares with SGLang 0.5.12.post1 (FCFS, LOF) and an Oracle. Harnesses: `test/benchmark/{fluxserve,sglang,vllm}` (the team's).

**Prepared (2026-10-22, by 22:35; dev_guide 10.97, dev_note 25):** SGLang **0.5.22** (the newest on PyPI; the team's harness pinned 0.5.12.post1, revisitable) in `pyenv/sglang_0522`; J9 = `m7/submit_sglang_j9.sh` (S.1 and S.2 on LLaDA2.0-mini: SGLang gate, resident-limit sweep, FCFS and LOF; FlowServe FCFS and FS at R = 1024 on the same node; rules (j1)–(j4)); not submitted, its place in the order of record unchanged. **Running since 2026-10-24 10:45 (job 3635446); its SGLang schedule runs fell back to 64 running requests instead of the sweep's 128 (a lane variable passed unexpanded) and SGLang's texts were not recorded (the client read no `delta.content`), so J9b (`m7/submit_sglang_j9b.sh`: the sweep to 1024, then FCFS and LOF at the chosen limit, tree `src_q47`, `m7/sglang/inside_sglang2.sh`, rules (b0), (c), (j1b), (j2)–(j4); reader `m7/sglang/j9_read.py`) supplies S.1 and S.2's SGLang side (`dev_guide.md` Section 10.107); job 3636081, before J13 (user, 2026-10-24).**

| ID | Comparison | Configurations | Where | Runs |
|---|---|---|---|---|
| S.1 | Engine | SGLang FCFS against FlowServe FCFS: capacity (Section 1.1) and S1–S6; the engine's share of the end-to-end gain | PRO 6000: LLaDA2.0-mini, Diffusion-Gemma (if SGLang serves it on sm_120); B200: LLaDA2.0-mini, LLaDA2.0-flash, Gemma | 7 per model |
| S.2 | System | SGLang FCFS, SGLang LOF, FlowServe FS × S1–S6; seeds 0–2 on S1, S2, S3, S6 for SGLang's better policy and FS | same | 18 + 16 per model |
| S.3 | Engine independence (optional, time permitting) | FS's policy ported into SGLang's dLLM scheduler | B200, LLaDA2.0-mini | 12 |
| S.4 | **Dropped 2026-10-22, 22:50** (user: "不改，那就不管了"): SGLang runs LLaDA2.2-mini only at the checkpoint's block size 32 (its block routing, `expert_capacity` 48, requires it; `sglang/srt/dllm/config.py`), FlowServe at the fixed block 64, and LLaDA2.0-mini (block 64 in both) has a 32K context, too short for the replay's 64K sessions; neither the model nor the block length is changed. Was: agents: SGLang's radix cache against FlowServe's prefix cache, host tier and session order (added by 22:44; user: "可以加入计划") | LLaDA2.2-mini on the agent replay (AG4's schedules: 48 sessions at t = 0, L = 1.0, L = 1.25; session completion time mean / P90 / P99, rounds per second, the cache's share of prompt tokens). SGLang 0.5.22: `--dllm-algorithm JointThresholdInDel` (its LLaDA2.2 decoder with DELETE and SPLIT edits) with block 64, threshold 0.5, edit threshold 0, 16 post-edit steps (FlowServe's `levenshtein_joint` settings, `docs/serving/llada2.X/llada2.2.md`), radix cache on (page = block), `--enable-cache-report`, context 65,536, memory 0.65 as AG3b; `--schedule-policy` fcfs and lpm (its cache-aware order); running requests swept (16, 32, 64) at t = 0, best kept. FlowServe: AG4's best agent configuration (prefix cache, host tier, retraction by priority, the session order AG4 selects) and FCFS with the same cache and tier | PRO 6000 | 2 + 3 sweep + 2 × 3 schedules for SGLang; 2 × 3 for FlowServe |

**S.4 (dropped, kept for the record) — its premises** (checked 2026-10-22 in the installed 0.5.22, `sglang/srt/arg_groups/dllm_hook.py`): with a dLLM and the radix cache on, SGLang turns off its hierarchical cache (HiCache), LMCache and FlexKV, so it keeps no KV off the GPU, while FlowServe's host tier gave 2.9× the replay's rounds per second over the cache alone (AG3h, job 3628231). Its `JointThresholdInDel` keeps the post-edit budget cumulative, "intentionally" unlike the released reference decoder, so the gate compares quality: GSM8K accuracy of 60 single-turn requests one at a time within 0.05 of FlowServe's, as J9's (j1). Before it runs: (1) J9's gate has shown SGLang working on the PRO 6000; (2) AG4 is read (FlowServe's agent configuration); (3) the client sends an agent round's token ids as OpenAI's `prompt` list for SGLang (FlowServe takes `input_ids`; a client flag, CPU-tested) and reads `usage.prompt_tokens_details.cached_tokens`; (4) `m7/sglang/inside_sglang.sh` gains MODEL=llada22 with the agent replay. Order: right after J9.

**Fairness controls (all must hold and be listed in the paper):**
- same GPU and node, same weights and dtype (bf16), same tokenizer and chat template;
- same decoding: block length 64, the same threshold rule (LLaDA2.0-mini: 0.95), the same output cap (1024; 4096 with thinking for Nemotron);
- CUDA graphs on in both; each system's best published serving flags (SGLang's dLLM cookbook) and the same KV memory fraction where both expose it;
- same prompts and arrival times through the same client (our `online_client.py`; evalscope only if both systems are driven by it);
- warm-up runs discarded; SGLang version and commit pinned; accuracy (GSM8K) reported for both;
- the configuration of every baseline is tuned as for FlowServe (resident limit and chunked prefill swept once at t = 0, best kept).

---

## 5. Comparison with DWS (arXiv 2610.00499)

DWS evaluates LLaDA2.0-mini (TP 1) and LLaDA2.0-flash (TP 4) on an RTX PRO 6000 with SGLang 0.5.10, LMSYS-Chat-1M and ShareGPT, variable request rates, end-to-end latency, TTFT and P90 (`dev_note.md` Section 10.1). Its method: a cost surface over (block, step), a trained MiniLM predictor, and non-preemptive SJF with aging (× 0.9 per 30 s). The comparison separates the two things FlowServe changes:

| ID | Question | Design | Models | Runs |
|---|---|---|---|---|
| D.0 | Is DWS's code available? | if public: run it as published (SGLang 0.5.10, their predictor checkpoint or retrained on our traces) on the PRO 6000, LLaDA2.0-mini, S1–S6 | L20 | 6–12 |
| D.1 | **Discipline, same estimator** | DWS's discipline (non-preemptive SJF at admission + aging × 0.9 / 30 s) against FS's (preemptive SRPT + guard), both on FS's estimator and on A's; × S1–S6 | L20, GEM, NEM | 12 per model |
| D.2 | **Estimator, same discipline** | a DWS-style trained predictor: MiniLM sentence embedding of the prompt → regressor of the total forwards, trained on the 614 calibration traces, and in a second variant on 614 + 2000 extra traces taken from the evaluation pool (the remaining 3845 then form the test set for both methods; this favours the trained baseline). Offline: τ and MAE at admission and by block. Online: the trained predictor in place of stages 1–2 inside FS (so only the estimator changes), × S1–S6 | L20, GEM | offline + 6 per model |
| D.3 | **Full system** | DWS as a whole (D.0 if public, otherwise D.1's discipline with D.2's predictor, labelled "DWS, re-implemented") against FS; seeds 0–2 on S1, S2, S3, S6 | L20 | 6 + 8 |
| D.4 | Transfer (as DWS reports) | offline: calibration on one dataset mix or one model, test on another (τ) | L20, L22, GEM | CPU |

Reading of D.1 / D.2 (pre-registered): the discipline result is FS's mean ratio over DWS's discipline with the same estimator; the estimator result is FS against the trained predictor inside the same scheduler. Each is claimed per Section 0.5. If the trained predictor wins in D.2, the paper reports it and argues the train-free method on cost and portability (no training, a new model ready after one calibration run), not on accuracy.

---

## 6. Budget, order and dependencies

*Since 2026-10-25 the plan of Section 2.0 sets the order and the budget; the table below is the record of the jobs up to then.*

| Job (PRO 6000) | Content | GPU-h | Depends on |
|---|---|---|---|
| 3613371 (running) | Nemotron legacy: FCFS, A, A + guard; the evaluation tail | — | — |
| 3614145 (done 02:17) | step profiles; Nemotron Oracle table, layer calibration, mask profile, check; final-engine capacities (L20, L21, L22); L21 / L22 layer calibration and mask profiles; held-out mask vectors (L21, L22; Nemotron's repeated on its idle GPU with the prefill budget, and the 257 lost evaluation requests traced) | 2 | — |
| J1 = **3614242** (submitted 2026-10-19 01:37, 14 h; **done** 13:45, read in `dev_guide.md` Section 10.62) | L20: P.L20.0–4 (ladder, repetitions); GPU 1 starts with P.GEM.A (Gemma's MoE table) | 26 | 3614145 (capacity → schedules), tree `src_q25` |
| J2a = **3621599** (`m5/submit_l20j2a.sh`, prepared 2026-10-19 16:55; ran 2026-10-20 17:24 to 2026-10-21 03:24, **done**; read 11:47, dev_guide 10.77) | L20: P.L20.7 (FS with C = 0.5, 2, 4; FS's estimator with DWS's aging) and P.L20.5 (− stage 2; − blend; − preemption, R = B_f = 32; − plans, run as − stage 2 on the block-synchronous engine because that path does not hand the mask vector to the policy; FCFS on that engine), S1, S2, S3, S6, order 0; J1's tree, schedules and δ | 18 | J1 |
| J2b = **3622842** (`m5/submit_l20j2b.sh`, prepared 2026-10-19 17:00; ran 2026-10-21 03:24–11:51, **done**; read 11:53, dev_guide 10.78) | L20: P.L20.6 (S7 = Poisson 0.5–1.2 C, `pois_sw_L*c343`, one exponential draw scaled by the load; FCFS, A, FS, Oracle), P.L20.8 (FS with R = 256, 1024 on S1–S3), P.L20.9 (T = 1, 4, 8: capacity and FS on S1, S2), P.L20.13 (capacities from block-synchronous to the final engine) | 14 | J1 |
| done without a GPU (2026-10-19) | L20: P.L20.10 offline (CPU job 3617821: 400 calibration prompts within 0.02 of 614; across datasets the mask vector transfers unless a kind of task is missing); P.L20.11 (J1's timing logs: 0.66% host time per plan against FCFS's 0.25%); P.L20.12 (J1's capacity runs: half of the batch 1.61–1.67× sooner, all at the same time); SLO attainment of J1 (k = 5: 1.46–1.97× in the bursts) | 0 | J1 |
| in J2b, GPU 1 (added 17:27) | L20: P.L20.10 online: FS with the 200- and 400-prompt profiles (`m5/subset_profile.py`, draw 0) on S1, S2 | 2 | — |
| J6 = **3614470** (2026-10-19 13:44–19:31, **done**, read in `dev_guide.md` Section 10.66) | L22: standard set (`m5/submit_l2xladder.sh llada22 6.728 1.52`) | 11 | 3614145 |
| J7 = **3618276** (submitted by `m5/chain4.sh` at 19:31 when J6 had ended and AG1 had started; ran 2026-10-19 20:08 to 2026-10-20 04:10; **done and read**, `dev_guide.md` Section 10.69, `result.md` I.2) | L21: standard set (`m5/submit_l2xladder.sh llada21 4.801 1.42`) | 15 | 3614145 |
| gate2 = **3619912** (`m5/submit_gate2.sh`; job 3618376 cancelled at 22:27 while pending, so that PR1 runs first; resubmitted by `m5/chain7.sh` at 04:11; ran 2026-10-20 10:24–12:06; **done and read**, `dev_guide.md` Section 10.71: Gemma C = 2.933 req/s, Nemotron C = 0.526 req/s; Gemma's profiles not built) | NEM: GPU tests, block loop against plans T = 1, 2, FA4 paged KV; GEM: P.GEM.B gate (sampler, table, plans T = 2, 4, 8), P.GEM.1 (layer calibration, profiles, evaluation trace, first-canvas vectors) | 7 h | `src_q27` (dev_guide 10.60) |
| J3b′ (`m5/submit_gemmaladder.sh`, prepared 2026-10-20 12:28 from gate2's decisions; GPU 0 first builds Gemma's profiles; tree `src_q32`; **never submitted, superseded by J3c and J3d on 2026-10-23**: its fixed slots would have dropped requests, `dev_guide.md` Section 10.99) | GEM: P.GEM.0, 3–4 (capacities, ladder, repetitions) on the engine the gate keeps, tree `src_q27` | 23 | gate2 |
| J3c (`m7/submit_gemmastd.sh`, prepared 2026-10-23 12:38, `dev_guide.md` Section 10.100; tree `src_q44`; submitted by `m7/chain22.sh` after J12; about 8.2 h, limit 11 h) | GEM: P.GEM.1 (layer calibration, canvas-vector and prompt profiles, the evaluation split's first canvases for P.GEM.2), P.GEM.0 and P.GEM.3 on the KV page pool (272 pages) at **R = 64** (user, 2026-10-23): FCFS and FS with their capacities, A, + canvas vector, + blend, the Oracle on S1–S6; FCFS at R = 16 on S1, S2, S3, S6; rules (c1)–(c3), (r1), (r2) | 17 | GP1c (engine, pool), gate2 (schedules, δ, Oracle table) |
| J3d (`m7/submit_gemmastd2.sh`, prepared 2026-10-23 12:38; submitted by `m7/chain22.sh` after AG4 once J3c has built the profiles; about 7.3 h, limit 10 h) | GEM: P.GEM.4 (FCFS and FS at R = 64 in request orders 1 and 2) and the resident-limit reference: FS, A, + canvas vector, + blend at R = 16 on S1, S2, S3, S6; rules (g1)–(g3), (c2) | 15 | J3c |
| GPK (`m7/submit_gemmaprobe.sh`, prepared 2026-10-23 by 13:20, `dev_guide.md` Section 10.101, `dev_note.md` Section 26; tree `src_q44`; submitted by `m7/chain23.sh` after J3c, runs after J3d; about 3 h, limit 5 h) | GEM: the arrival probe at R = 64 on the page pool (Gemma's bursts still wait for a slot: GP1c's W2 wait is 85% of the latency): FS + probe with `--policy-probe-keep` (the shadow's canvas goes to the request) and FS + the plain probe (4 slots, gate `queue:128`), each with its capacity, on S1, S2, S3, S6; FS without the probe on the same schedules (split over the two GPUs); rules (k0)–(k2) | 6 | J3c (profiles) |
| J8 = **3628257** (ran 2026-10-22 06:05–18:39, **done and read** 18:47, `dev_guide.md` Section 10.88: FS 1.16× FCFS's mean (orders 1, 2: 1.25, 1.13), worst P99 0.86, Oracle 1.30; A fails the rung rule, the mask vector and the blend pass) (`m5/submit_modelladder.sh nemotron`, prepared 2026-10-20 12:28 from gate2's decisions; at R = 1024 since 2026-10-21 20:35 (user); first submitted as 3627450, cancelled 2026-10-22 01:10 while pending so that AG3a runs first; `m6/chain15.sh` submits it when AG3a has ended and AG3h has started; about 13 h, limit 14 h) | NEM on the engine gate2 keeps (FA4 paged KV; plans rejected), at R = 1024: capacities, standard set (Oracle `oracle_nemotron_full.json`), tree `src_q27` | 24 | gate2 |
| J12 (`m7/submit_l20static.sh`, prepared 2026-10-22 19:53, `dev_guide.md` Section 10.90; tree `src_q39`; `m7/chain19.sh` submits it once J11 runs) | L20: the review's ablations: P-static and M-static (blend weights fixed at 0: no refresh at block boundaries) at R = 64 and 1024 on S1, S2, S3, S6; the ladder at R = 256 in W2 (FCFS, A, + mask, + blend, Oracle, P-static, M-static); FCFS's capacity as the engine check; rules (c), (s1), (s2) | 13 | J1, J2c (references) |
| J9 | S.1–S.2 (PRO 6000) (`m7/submit_sglang_j9.sh`; D.0–D.3 moved to J13 and J14 on 2026-10-23) | ≤ 14 (limit 7 h on two GPUs) | SGLang environment on Stampede3 |
| J9b (`m7/submit_sglang_j9b.sh`, prepared 2026-10-24, `dev_guide.md` Section 10.107; tree `src_q47`; limit 04:00:00, about 2.6 h; job 3636081, submitted 2026-10-24 13:18:50 by `m7/chain27.sh first`: before J13, the user's choice) | SGLang's capacity at 128, 256, 512, 1024 running requests, J9's rule for the choice, SGLang FCFS and LOF at the chosen limit on S1, S2, S3, S6; FlowServe FCFS's capacity as the node check; rules (b0), (c), (j1b), (j2)–(j4) | 5 | J9 (its FlowServe runs) |
| J13 = **3636347** (`m7/submit_dws13.sh`, prepared 2026-10-23 22:28–23:15, `dev_guide.md` Section 10.105; tree `src_q46` (= `src_q39` + `--policy-prior-table`); ran 2026-10-24 17:48–22:36; **done and read** by 22:53, `dev_guide.md` Section 10.115: (d1) missed (1.095 against 1.10, FS's P99 1.13–1.56× better), (d2) holds (1.017)) | L20: D.1 (DWS's discipline: R = B_f = 32, admission by FS's estimate, aging × 0.9 / 30 s; Oracle-SJF at R = 32; S1–S6) and D.2 online (FS at R = 1024 with the fine-tuned MiniLM in place of stages 1–2 on S1, S2, S3, S6; FS at R = 64 with its admission prior on S1–S6); FCFS's capacity; rules (c), (t), (d1), (d2), (d2b); D.0: no public code (checked 2026-10-23) | 10 | J9 (order); the fine-tuned table (CPU job 3634737, written 23:12) |
| J14 = **3637397** (`m7/submit_dws14.sh`, prepared with J13; submitted by `m7/chain33.sh` at 2026-10-24 23:21:31, after KT2 (the user: "排在J14前面吧"); ran 2026-10-24 23:47 – 2026-10-25 03:53; **done and read** by 11:05, `dev_guide.md` Section 10.123: (c), (t) hold; (d3) does not hold, DWS re-implemented / FS geo 1.027 / 1.007 / 1.018 in orders 0 / 1 / 2, FS's P99 1.13–2.09× better except Poisson 1.0 in orders 1–2; (d1A) does not hold, 1.009) | L20: D.3 (DWS, re-implemented: D.1's discipline with D.2's fine-tuned predictor, request orders 0, 1, 2 on S1, S2, S3, S6, against FS at R = 1024 from J2c and J11) and D.1 on A's estimator (A + guard at R = 1024); FCFS's capacity; rules (c), (t), (d3), (d1A) | 8 | J13 |
| AG1 = **3616565** (`m5/submit_agent1.sh`; the user placed it after J6 and before J7, 2026-10-19 09:40; submitted by `m5/chain4.sh` at 13:45; ran 19:31–20:08; **gate failed**, `dev_guide.md` Section 10.67: out of memory at 65536 under load, prefill fit lagged by one plan; AG1b with `gpu_memory_utilization` 0.65 and the corrected fit proposed, about 40 min, the user decides) | P.AG: overlay GPU tests and texts, cache texts, prefill fit, agent capacities with and without the cache, decode trace, policy log | 3 | `src_q29` (dev_guide 10.61) |
| AG1b = **3620793** (`m5/submit_agent1b.sh`, 3 h; submitted by `m5/chain7.sh` at 2026-10-20 10:24; ran 12:06–12:51; **done and read: rules c–f hold**, `dev_guide.md` Section 10.72) | P.AG: AG1's failed parts with `gpu_memory_utilization` 0.65 (agent capacities with and without the cache, the evaluation capacity at 65536, the complete method's policy log), the corrected prefill fit, and the agent window's layer trace (eager, no cache); read with `m5/agent_decide_b.py` | 3 | AG1 (`dev_guide.md` Section 10.67) |
| PR1 = **3618878** (`m5/submit_probe1.sh`, submitted 2026-10-19 22:27; the user put it first; ran 2026-10-20 04:10–10:24; **done and read: fails its rule**, `dev_guide.md` Section 10.70, `result.md` I.1) | the arrival probe on the engine (`dev_guide.md` Section 6.10, step 2): FS, FS with adapter admission and no probes, FS + probe always (W2 also in request orders 1 and 2), FS + probe with the cost gate; J1's schedules; reading rules r1–r4 in the script | 12 | tree `src_q31` |
| PR2 = **3621342** (`m5/submit_probe2.sh`, 4.5 h on two GPUs; the user, 2026-10-20 11:42: "可以，加一个PR2吧"; ran 12:51–17:19; **done and read: PASS** by q1–q3, q4 missed, `dev_guide.md` Section 10.74, `result.md` I.1) | the arrival probe behind a queue gate at 2R = 128 waiting requests, and the guard at C = 1 and 2: FS1, FS2, PQ1, PQ2 in W2 with request orders 0, 1, 2, and FS1, PQ1 in W1; reading rules q1–q4 and the verdict in the script (`dev_guide.md` Section 10.70) | 9 | tree `src_q31` |
| AG2 = **3625377** (`m5/submit_agent2b.sh`, about 3 h: `m5/submit_agent2.sh` on AG1b's outputs in `m5/agent/arr_3620793`, with `gpu_memory_utilization` 0.65; the user, 2026-10-20 about 22:08: run it; submitted by `m5/chain10.sh` at 2026-10-21 11:52; ran 19:50–21:39; **done and read**, `dev_guide.md` Section 10.81: FS loses to FCFS, step 1 blind on agent prompts; the Oracle's runs did not start) | P.AG: FCFS, FS, FS + prefill, Oracle + prefill, FCFS without the cache at 0.8 / 0.9 / 1.0 of C_A = 3.37 req/s | 6 | AG1b (its rules hold) |
| J2c = **3624350** (`m5/submit_l20bigr.sh`, about 8 h; prepared 2026-10-20 15:45; submitted by `m5/chain10.sh` at 2026-10-21 03:25; ran 11:51–19:50; **done and read: m1 holds, m2 missed by 0.004**, `dev_guide.md` Section 10.79, `result.md` I.1) | the account of 2026-10-20: L20's ladder at R = 1024 (FCFS and FS with their capacities, A, + mask vector, + blend, the Oracle) and FS at R = 256, on S1, S2, S3, S6; rules m1, m2 in the script | 16 | J1 (the R = 64 cells) |
| J10 = **3627172** (`m5/submit_l2xbigr.sh`, about 7.5 h; prepared 2026-10-20 15:45; submitted by `m5/chain10.sh` at 2026-10-21 19:51; ran 21:39–04:52; **done and read**: m2 met on both, m1 holds on L22, misses on L21 (4.55%), `dev_guide.md` Section 10.84) | the same ladder at R = 1024 for L22 (GPU 0) and L21 (GPU 1) on S1, S2, S3, S6 | 15 | J6, J7 |
| J11 = **3630919** (**done** 2026-10-23 05:02, read 11:58 in `dev_guide.md` Section 10.98: the R = 1024 result repeats in request orders 1 and 2 on all three models, J2c's m2 met in orders 1 and 2; `m5/submit_l2rep1024.sh`, about 8.8 h, limit 12 h; prepared 2026-10-21 21:12, user: "然后在 R=1024 下给三个 LLaDA 模型补跑"; submitted by chain15 as 3628267, cancelled pending 2026-10-22 11:20 so that AG3b runs first; `m6/chain16.sh` was to resubmit it after AG3b; since 15:45 `m6/chain17.sh` submits it after GP1, or after AG3b if GP1 is not ready) | the repetitions at the main configuration: FCFS and FS in request orders 1 (GPU 0) and 2 (GPU 1) at R = 1024 for L20, L21, L22 on S1, S2, S3, S6, with J2c's and J10's trees, schedules, profiles and δ | 24 | J2c, J10 |
| AG3a = **3628106** (ran 2026-10-22 04:52–05:53, **done and read**: (a), (c), (d) hold, (b) misses for step 1, loads mis-set, `dev_guide.md` Section 10.84; `m6/submit_agent3a.sh` at R = 8, B_f = 8, limit 6 h; first submitted as 3628003 at R = 64, cancelled pending 02:36: without the KV host tier a full pool drops requests; before J8: user, "那就J8前面吧", "R最好还是8、16那种数据") | P.AG3 gate: the kNN's calibration run on 1,500 open-loop agent rounds and the agent profiles; the replay's capacity; FCFS and FS (614-prompt profiles) at 0.9 | 6 | the traces (skx-dev jobs 3627968, 3627987) |
| AG3h = **3628231** (`m6/submit_agent3h.sh`; ran 2026-10-22 05:54–06:05, **done and read: (h1)–(h3) hold**, 5.331 rounds/s with the tier, `dev_guide.md` Section 10.84; before J8, user: "J8之前就行") | the GPU gate of the agent changes (dev_guide 10.83): R = 16 with 16,384 host pages; texts one at a time without and with the tier; the replay's capacity with the tier (FCFS), and FS with retraction by priority | 5 | AG3a (profiles, optional) |
| AG3b = **3628880** (ran 2026-10-22 18:39–19:55, **done and read** 20:09, `dev_guide.md` Section 10.91: gate passed, copies 5× faster, FCFS 9.41 rounds/s; FS 22–29% slower than FCFS, (b2)–(b4) fail) (`m6/submit_agent3b.sh`, about 2 h, limit 4.5 h; submitted 2026-10-22 11:20 behind J8; user: "a先优化拷贝然后跑的时候用agent的benchmark去做"; tree `src_q36`, `dev_guide.md` Section 10.85) | the host tier's new copies on the agent benchmark (GPU test, copy bandwidth old / new, 12 interleaved rounds' texts without / with the tier, capacity old / new for FCFS and FS + retraction by priority), then the schedulers at session-rate loads 0.5, 0.75, 1.0 of the new capacity (40 sessions each, disjoint): FCFS; FS + retraction by priority; + the arrival probe; + the context cost; rules (g1)–(g4), (b1)–(b4) | 4 | AG3a (profiles), AG3h |
| GP1c = **3631048** (version b on tree `src_q40`; **done** 2026-10-23 08:04, read 11:58 in `dev_guide.md` Section 10.99: (p1), (p3), (p7) hold; (p2) fails on the fixed slots' page ledger; (p4), (p5) fail, our admission 12–32% worse than the native one; (p6) not testable, no preemption at R = 64; the standard set's engine and R are the user's). GP1, version b since 16:22 (`m6/submit_gemmapage1b.sh`, tree `src_q38`, `DRY=1` checked, about 4 h, limit 5 h; adds the plan timing's `kv_free` / `kv_active` and the canvas-discard ablation, user: "把那两样补进GP1"; before J11 (user, 15:44): `m6/chain18.sh` submits it when AG3b has started and the `src_q38` CPU tests have passed (`m6/gp1_ready`); version a, `m6/submit_gemmapage1.sh`, was never submitted; tree `src_q37`, native `pyenv/site_q35`; `dev_note.md` Sections 19–20, `dev_guide.md` Section 10.87; user: "分页和重算抢占要一起做吧，另外也不要照抄vllm，最好有自己的insight") | Diffusion-Gemma's KV as a page pool by length at the memory R = 16 reserves (272 pages): texts one at a time and capacity, fixed slots against the pool at R = 16; capacity at R = 64 with native admission and recompute preemption, and with the predictive admission; FCFS fixed R = 16 and FS-A (srpt on the prompt profile `m4/profiles/profile_gemma.npz` with the guard) on W2 and Poisson 1.0 with fixed slots R = 16, the pool at R = 64 with native admission (vLLM's design), the pool at R = 64 with the predictive admission (ours), fixed slots R = 26 at `max_model_len` 2,560; and (10) the ablation (native admission, the canvas discarded) in W2; rules (p1)–(p7) in the header, reader `m6/gemmapage1b_read.py` | 8 | gate2 (engine, schedules, δ) |

About 210 GPU-h on the PRO 6000, i.e. about 105 h of two-GPU jobs back to back (one running job at a time on `rtx-small`): about five days of queue if nothing waits. B200: about 300 GPU-h with the flash model, to be scheduled with the team. Deadlines: abstract 2026-12-01, paper 2026-12-08 (`paper_plan.md`).

**Order of the remaining GPU work (user, 2026-10-22 about 19:40: "反正先把我们的main method所有的内容跑完，然后再去跑跟sglang和dws的对比"):** (1) chain18's queue: AG3b (running), GP1b (after the `src_q38` CPU tests, job 3630879), J11; (2) Diffusion-Gemma's standard set (P.GEM.0–4, and P.GEM.6 if time) on the engine that GP1b's rules select, with the probe rung of the memory-capped case; (3) the agent workload's follow-up, designed after AG3b's reading; (4) J12, the review's ablations on LLaDA2.0-mini: prompt-only and mask-only rungs without block refresh (blend weights fixed at 0) at R = 64 and 1024, and the ladder at R = 256 in W2; then (5) J9 (S.1–S.2) and the DWS runs (D.1–D.3). The order inside (2)–(4) is proposed, the user may change it. The DWS runs are J13 and J14 (prepared 2026-10-23, `dev_guide.md` Section 10.105), LLaDA2.0-mini only; D.1 for Diffusion-Gemma and Nemotron is not prepared.

Cut order if time runs short (the team decides): S.3, P.L20.9, P.L20.8, D.4, the B200 Nemotron-14B cells, B.x.6 for the flash model.

---

## 7. Paper figures and tables

| Paper item | Source |
|---|---|
| Fig. 3 workload (done) | HumanEval traces; `m5/plot_workload2.py` |
| Fig. 5 estimator stages (done for L20) | P.L20.2; the other models in an appendix figure from P.x.2 |
| Table 1 prompt representation (done) | `m5/emb_table.py` |
| Main result: latency normalised to FCFS, five models × S1–S6 (PRO 6000) and four models (B200) | P.x.3, P.x.4, B.x.3, B.x.4 |
| SLO attainment against rate and goodput | P.L20.6, P.GEM.6, B.x.6 |
| Ablation ladder per model; leave-one-out table | P.x.3, P.L20.5 |
| Guard frontier (mean against P99), with DWS's aging | P.L20.7 |
| Sensitivity: R, T, calibration size, cross-dataset | P.L20.8–10 |
| Cost of the policy | P.L20.11 |
| Engine breakdown | P.L20.13 |
| SGLang comparison | S.1, S.2 |
| DWS comparison (discipline, estimator, system) | D.1–D.3 |
| Accuracy table | every run's GSM8K; Section 1.6 gates |

---

## 8. Threats to validity, and what answers each

| Threat | Answer in this plan |
|---|---|
| Parameters tuned on the test data | every parameter from the calibration split (Section 0.4); the blend weights by out-of-fold search |
| Single runs and batch-dependent texts | three request-order seeds on headline cells; paired bootstrap; claim rule |
| Loads that form no queue | S7 up to 1.2 C; busy-time share of full plans reported |
| A weak baseline engine | S.1 against SGLang; each baseline's configuration tuned |
| A strawman DWS | D.0 (their code) or a faithful re-implementation, labelled; the trained predictor gets more training data than our calibration |
| Engine and policy gains confounded | P.L20.13 (engine only), the ladder (policy only), S.1 (engine against engine) |
| Accuracy loss hidden by speed | GSM8K on every run; texts identical for exact changes; the sampler gate |
| One GPU type | PRO 6000 and B200; cross-hardware transfer of the calibration |
| Simulator as evidence | not used for headline numbers (Section 0.5) |
| Reading results after seeing them | reading rules written before the jobs (Sections 2.1, 5) |

---

## Changes

- 2026-10-29 11:32: OV2 read (dev_guide §10.192): the fixes remove the overhead (FS-rc +0.57 ms per plan against SPF, before +13.35); on OV1's slice FS-rc now ties SPF (SPF / FS-rc of the mean 1.026 [0.962, 1.100], P90 1.093; before 0.757). `src_q69` with `--policy-vector-thread --policy-defer-updates` is the FS engine; reruns are the user's call.
- 2026-10-29 14:23: the vector thread and the buffered policy log become the default without flags (`src_q70`, dev_guide §10.193; user: "可以，那就保留前两项"); on the short workload FS's host overhead is under 1 ms per plan, so the fixes barely move it. OV3 = 3658738 (pending; user: "不要跑完整的测试，就跑一个负载去看看就行了"): LLaDA2.0-mini's W1 at k = 1.2, FS without the guard, the deferred updates on against off on both GPUs; the deferral stays only if it is faster beyond the GPUs' noise.
- 2026-10-29 14:56: OV3 read (dev_guide §10.194): on W1 at k = 1.2 the deferral ties (1.010 [0.997, 1.022]); by its rule it is removed (the user decides). Below capacity FS's loss to FCFS follows its host time between plans (SL1, SL22 logs); a Poisson 0.9 C check of the deferral is proposed.
- 2026-10-29 15:03: OV4 = 3659000 (dev_guide §10.195; user: "可以"): LLaDA2.0-mini at Poisson 0.9 C, FCFS / two / three on both GPUs, each run after a 60-s warm-up; decides the deferral below capacity.
- 2026-10-29 15:28: OV4 read (dev_guide §10.196): the deferral cuts 0.55 ms per plan and the pooled mean 4% at Poisson 0.9 C, inside the runs' 13% noise; by its rule removed (the user decides); FS without the guard stays 7% behind FCFS there.
- 2026-10-29 16:16: `src_q71` (dev_guide §10.197, dev_note §37): the engine thread (stage A of the overlap scheduling), the input pool, the deferral as the default (user: keep all three fixes), the arrival probe removed (user). OV5 = 3659217 checks stage A against `src_q70` at Poisson 0.9 C on LLaDA2.0-mini (FCFS and FS without the guard).
- 2026-10-29 17:09: OV5 read (dev_guide §10.198): stage A holds (between plans −0.57 ms FCFS, −0.62 ms FS per plan; mean +2–5% below capacity); `src_q71` is the engine; stage B next with LLaDA2.0's in-graph vocabulary step.
- 2026-10-29 17:36: `src_q72` (dev_guide §10.199, dev_note §37.4): LLaDA2.0's masked head without its host wait (the count read one forward ahead; the same product, so the same texts); OV6 = 3659530 checks exactness (BF16 engine, 30 texts) and the idle inside a plan (W4A4, Poisson 0.9 C).
- 2026-10-29 18:13: OV6 read (dev_guide §10.200): the known count is exact (30/30 texts) but buys nothing measurable (the head's wait was microseconds); the idle inside a plan is the finished blocks' handling and the plan's results; next step of stage B is the user's call.
- 2026-10-29 19:35: `src_q73` (dev_guide §10.201, dev_note §37.5): the first forward's mask-vector index from pinned memory with `non_blocking` (the old `torch.tensor(..., device=cuda)` waited for the whole first forward on FS's mask plans, and the deferred updates then ran with the GPU idle); OV7 = 3659844 checks it (FS q72 against q73, W4A4, Poisson 0.9 C, both GPUs).
- 2026-10-29 19:57: OV7 read (dev_guide §10.202): (v0)–(v2) hold; `w_mask` 30 → 0.04 ms per mask plan, the mask plans idle 0.78 ms less (all plans −0.22 ms); `src_q73` is the engine (user: "引擎定在q73"); stage B stops here.
- 2026-10-29 19:57: SL3 = 3659885 submitted (dev_guide §10.203): LLaDA2.0-mini's short workload on `src_q73`, order 0, FCFS / FS without the guard / Oracle, SL1's six schedules on GPU 0 and SL2's six on GPU 1 (each comparison on one GPU).
- 2026-10-29 22:36: SL3 read (dev_guide §10.204; job 20:00–22:29): (c1), (c2), (l1) hold; FCFS / FS (no guard) of the mean 1.32–2.16× where requests queue (W1, W2, both ×1.2, Poisson 1.1–1.3; FS keeps 69–94% of the Oracle's gain), 1.00–1.03 at Azure code and Poisson 1.0, 0.950 / 0.843 at Poisson 0.9 / 0.95 ((p1) names 0.95; the Oracle 0.996 / 0.801). Below capacity nothing waits beyond the batch and the means follow each run's work (`m8/short/sl3_queue.py`). These cells replace SL1's and SL2's order-0 cells; orders 1 and 2 and the paper's update are the user's call.
- 2026-10-29 22:47: the final engine committed: `src_q63`–`src_q73` as `5306b03` on `attention` (dev_guide §10.205; not pushed); no runs for now (user). The user proposed reporting only loads where requests queue, as DWS; recommendation in §10.205.
- 2026-10-29 23:12: pushed `private/attention` (e9dd5a9); results doc "FlowServe Results" (https://claude.ai/artifact/N8YdjKQDnM9LM5mkSv2khv); the paper revised to report the loads where requests queue (dev_guide §10.206, sources.md S47; Table tab:eval:l20 and Figure fig:loadsweep from SL3, Figure fig:eval:models with the four other models).
- 2026-10-30 00:55: Figure fig:eval:models redrawn without the Oracle's markers (user: "flowserve mean和p90的图不用加上oracle"; dev_guide §10.207, sources.md S48); compiled clean at 31 pages; the results doc renamed "FlowServe Results".
- 2026-10-30 01:28: the paper tidied (user; dev_guide §10.208, sources.md S49): current data only, 21 pages; runs still needed for the text, marked "[To be run]": exact mode's capacity cost, LLaDA2.0-mini orders 1 and 2, the other four models without the guard, the guard's C against DWS's aging, the mixed workload (FS vs SPF vs FCFS), the host tier on/off on the agent engine, LLaDA at R = 64 vs 1,024, the engine mechanisms one at a time. None submitted.
- 2026-10-30 01:40: figures and tables restored (user: up to 25 pages; dev_guide §10.209, sources.md S50): 25 pages; Figure fig:contention redrawn from SL3, SL22 and SG1 without the guard against the requests beyond the forward batch (`m8/paper/plot_contention.py`). No runs.
- 2026-10-30 15:20: Table tab:compare extended with the engine's features (user; dev_guide §10.211, sources.md S51): overlapped scheduling, fused decision step, W4A4 experts with FP8 KV; transposed to features × systems; 25 pages. A possible baseline noted, not planned: SGLang with FP8 KV and NVFP4 experts for the full-system comparison (the user's call).
- 2026-10-30 16:07: Table 1 gains the native C++ scheduler row (user; dev_guide §10.212, sources.md S52). NVFP4 KV cache proposed (dev_note Section 38): step A = one GPU job of about an hour (GSM8K and forward passes per block on five models, capacity) after a day of code; not planned until the user decides.
- 2026-10-30 16:46: Table 1 gains the estimate's two rows and load-aware priority; Algorithm 1 placed beside §4.3 (user; dev_guide §10.213, sources.md S53). The vLLM comparison VL1 is prepared (m8/eval/submit_vl1.sh) and waits for the vLLM install.
- 2026-10-30 16:50: VL1 = 3663452 submitted (user: compare SGLang + FP8 KV, vLLM, vLLM + W4A4 + FP8 KV on throughput and capacity; dev_guide §10.214): vLLM on Diffusion-Gemma (the only dLLM it serves), SGLang FP8 KV on LLaDA2.0-mini; about 2 h per GPU; VL2 (latency against load) after it.
- 2026-10-30 18:22: VL1 read (dev_guide §10.216): vLLM refused every request (HTTP 400: a diffusion request must keep temperature 1.0 and carry no seed; our clients send 0 and a seed), so its six configurations are void; SGLang's FP8 KV cache adds no capacity on LLaDA2.0-mini (0.951× SGLang BF16; FF / SGLang FP8 KV 2.392) and ties SGLang BF16 under load; FluxServe Gemma 3.545 req/s (W4A4 + FP8 KV) and 3.308 (BF16); the node normal.
- 2026-10-30 18:33: VL2 = 3663951 submitted (dev_guide §10.216): vLLM again through a client wrapper that drops temperature and seed (checked against vLLM's own validation on login2), max-num-seqs 32 / 128 / 256 / 1,024 and budgets 4,096 / 16,384; FluxServe Gemma at B_f 32 with R 128 and 256 (user) beside B_f 16; limit 02:50:00.
- 2026-10-30 19:26: PF1 = 3664088 submitted (user: profile which kernels to optimize, then discuss; dev_guide §10.217): torch.profiler windows of FluxServe's Gemma engine (W4A4 + FP8 KV at B_f 32 and 16, BF16 at 32) and of vLLM at 32 canvases a step in both numerics; pending behind VL2.
- 2026-10-30 19:36: VL2 read (dev_guide §10.218): on Diffusion-Gemma vLLM's W4A4 + FP8 KV path serves 4.35–4.48 req/s against FluxServe's 3.56–3.70 (FluxServe / vLLM 0.81–0.91); BF16 ties (FluxServe B_f 32 3.486, vLLM's best 3.366); same denoising steps per canvas in both engines, so the W4A4 gap is per-step speed; B_f 32 +3.4% (W4A4) / +6.4% (BF16).
- 2026-10-30 19:40: PF2 = 3664120 submitted (dev_guide §10.218): vLLM's profiler windows at max-num-seqs 32 (about 31 canvases a step; PF1's at 128 hold about 8).
- 2026-10-30 20:16: PF1 and PF2 read (dev_guide §10.219): at about 30 canvases a step FluxServe's W4A4 Gemma step costs 9.05 ms a canvas row against vLLM's 8.05; the gap is small ops (+1.26 ms: attention packing/scatter 0.57, norms 0.42, residual/copies 0.37, RoPE 0.14) and the NVFP4 MoE kernel (+0.66: b12x vs FlashInfer CUTLASS grouped GEMM), partly offset by our sampler, dense GEMMs and attention (−0.89); BF16 FluxServe 10.35 vs vLLM 11.00.
- 2026-10-30 20:56: FV1 = 3664275 submitted (user: do all four optimizations, the fusions for LLaDA too; dev_guide §10.220, dev_note Section 39): tree src_q74 with --fused-ops (qkv, norms, gelu, rows; Triton kernels in flux_kernel/ops/fused_layer.py) and --moe-fp4-backend cutlass, off by default; login suite as src_q73; FV1 tests them on the GPU and measures each against its base on the same GPU (Gemma W4A4 and BF16, LLaDA2.0 FF).
- 2026-10-30 21:07: VL3 = 3664294 submitted (user: VL2's throughput/capacity measurement again with the new kernels and GSM8K, no schedules, no guard; dev_guide §10.221): tree src_q75 (src_q74 with the Gemma Q/K/V kernel's E4M3 cache fixed after FV1's GPU test); new vs old engine and vLLM at max-num-seqs 32 on one node; GSM8K 1,219.
- 2026-10-30 21:17: FV1 read (dev_guide §10.222): Gemma W4A4 B_f 32 with the CUTLASS MoE 1.051x base (GSM8K equal); LLaDA2.0 FF with fused qkv 1.051x, with the CUTLASS MoE 0.918x (keep b12x); Gemma's fused arms failed (E4M3 compile error, fixed in src_q75; BF16 OOM from per-layer next_normed, fixed in src_q76).
- 2026-10-30 21:24: VL3 again = 3664325 (src_q76; the first try 3664294 stopped at its PRETEST: the RoPE test's bound, not the kernels).
- 2026-10-30 21:48: VL3 read (dev_guide §10.223): Diffusion-Gemma W4A4 + FP8 KV with the new kernels 4.493 (B_f 16) / 4.762 (B_f 32) req/s against old 3.615 / 3.770 (+24% / +26%) and vLLM r32 4.244 (budget 4,096) / 4.388 (16,384): FluxServe 1.06-1.12x vLLM; GSM8K 1,219 new 0.9573 vs old 0.9565.
- 2026-10-30 22:09: PF3 = 3664498 read (dev_guide §10.225, dev_note 39.6): src_q76's Gemma engine 7.031 ms a canvas step (vLLM 8.047); GEMMs 56%, MoE 19%, attention 11% (custom-mask kernels 0.61 ms), sampler 7%.
- 2026-10-30 22:15: FV2 = 3664530 submitted (tree src_q77: --fused-ops mask, router, rows extended); 22:17 stopped at its PRETEST (the native-mask test's fraction bound; no lane ran).
- 2026-10-30 22:25: FV3 = 3664547 submitted (dev_guide §10.226; tree src_q78): src_q76 / src_q78 ABAB on GPU 0 with GSM8K, the profiler window and two ablations on GPU 1; PRETEST passed (140); sampler bench: 8 warps -10.4% on the kernel, outputs identical.
- 2026-10-30 22:50: FV3 read (dev_guide §10.227): src_q78 `all` / src_q76 1.052 and 1.013 (mean 1.032, "mixed" by the rule); GSM8K 1,219 0.9565; kernel time a canvas step 6.892 vs 7.031 (-2.0%).
- 2026-10-30 23:06: FV4 = 3664640 submitted (user: build the new proposals; dev_guide §10.228; tree src_q80): onepass (exact) ABAB against src_q79, top-k self-conditioning 64 / 256 / 64 + mean tail with GSM8K each and a probe, attn512 bench and arm, a profile of top 64.
- 2026-10-30 23:14: FV4's benches read (dev_guide §10.229): onepass -29% on the sampler, top 64 -79% on the vocabulary path after the head; attn512 0.783x FlashInfer at tiles 8 / 64 / 8 warps (src_q80's default 1.463x) -> tree src_q81; FV5 = 3664654 submitted (attn512 ABAB, GSM8K, profile).
- 2026-10-30 23:39: FV5 (3664654) cancelled before it started; FV5N = 3664697 submitted (dev_guide §10.230): FV5's attn512 validation + NP1, Nemotron-14B's profile (user: "给nemotron跑一遍profile吧"): graphs and eager windows, the vocabulary bench.
- 2026-10-30 23:52: FV4 read (dev_guide §10.231): top-64 self-conditioning 1.146x capacity (top 256 1.126x, top 64 + mean tail 1.140x), GSM8K 0.9549 / 0.9508 / 0.9516 vs src_q80 all 0.9508, window 5.776 vs 6.892 ms (-16.2%); onepass 1.001 (no difference); the probe (NameError) and attn512 (start-up probe pages) arms failed -> src_q82; FV5N 3664697 cancelled 1 min in, FV5N = 3664708 submitted.
- 2026-10-30 23:59: FV5N 3664708 stopped at its PRETEST (attn512's 8 x 64 tiles exceed shared memory with a BF16 cache) -> tree src_q83 (tiles by the cache's dtype); FV5N = 3664713 submitted (dev_guide §10.232).
- 2026-10-31 00:20: NP1 (in FV5N 3664713) wrote no profiler window (Nemotron plans hold ~23 forwards; SKIP 150 never reached); its vocabulary bench: select() 2.40 ms a forward vs one-read 0.10-0.63 ms, LM head 10.9 ms (253 TFLOPS); NP2 = 3664737 submitted with SKIP 20 / PLANS 3 (dev_guide §10.233).
- 2026-10-31 00:28: FV5N read (dev_guide §10.234): attn512 0.986 / 1.009 (does not cost), GSM8K 0.9508, full layers -32%, window 6.555 ms (onepass sampler -50%); top-64 probe: SC error p50 0.0017 / p99 0.095 (median probe), up to 0.30; NP2 running.
- 2026-10-31 00:51: user adopted all three proposals and top-64 as the serving default -> tree src_q84 (attn512 in all; --gemma-sc-topk CLI default 64) (dev_guide §10.235); FV6 = 3664781 submitted (served engine and its whole-vocabulary twin, GSM8K each). NP2 read (§10.236): Nemotron 3.060 ms a row-step, dense GEMMs 88% at ~70% of peak (324-369 TFLOPS), vocabulary path ~1%.
- 2026-10-31 01:13: FV6 read (dev_guide §10.237): Diffusion-Gemma's served C 5.899 (top 64, GSM8K 0.9541), whole vocabulary 5.100 (GSM8K 0.9500); GB1 (3664790) timed two benches sharing GPU 0 (lanes4 gives "@" entries no CUDA_VISIBLE_DEVICES) -> m7/lanes5.sbatch; tree src_q85 (Nemotron --fused-ops qkv and norms); GB2 = 3664807 submitted.
- 2026-10-31 01:21: GB2 read (dev_guide §10.238): cuBLAS gate_up 410 TFLOPS on Nemotron's weights (600 W cap, -7.5% clock); the engine's GEMMs lose to padding to power-of-two graphs (1.55x the real work) and plan tails (~40 of 64 rows a forward); GB3 = 3664822 submitted (graphs every 8 rows, + fused qkv/norms).
- 2026-10-31 01:30: user chose graphs every 8 rows + plans of 2 forwards for Nemotron -> tree src_q86 (fused path open to per-row causality); GB4 = 3664859 submitted (A frozen / D graphs every 8 + plans of 2 / E D + fused qkv,norms with GSM8K 1,219) (dev_guide §10.239).
- 2026-10-29 11:06: OV1 read (dev_guide §10.191): FS-rc's overhead against SPF is 10.9 ms per plan (5.9%), mostly the admission vector computed on the main thread (8.45 ms with the policy's updates), then the policy log (2.0 ms); the engine features cost 0.45 ms. Tree `src_q69` moves the vector to a worker thread and the updates into the next plan's wait; OV2 (3657844) checks it on OV1's slice.
- 2026-10-29 10:27: OV1 (3657713, dev_guide §10.190) submitted on the user's word ("先做这个吧：先剖析并去掉开销"): where FS's per-plan overhead (§10.189: 4–10 ms, 4–8% of a plan, in every FS run) goes — LLaDA2.2's mix, Poisson 1.0's first 420 s, six runs (FS-rc with and without the policy log and at a 500-µs GIL switch; SPF with and without FS's engine features), tree `src_q68` with per-plan timers; rules (o0)–(o4); the fixes follow its read.
- 2026-10-29 09:50: CPU simulation of LLaDA2.2's mix (dev_guide §10.189, `m8/mix/sim_mix.py`): FS-rc's loss to SPF is mostly the estimator's overhead in the engine; its order alone ties SPF; no change the simulator trusts beats SPF on every schedule (long outputs yielding their rows cut the P90 at the same mean, paid in P99).
- 2026-10-29 01:52: CN1 read (dev_guide §10.186): FS-rc without the guard reaches 0.712 / 0.949 of SPF's mean on LLaDA2.2's / LLaDA2.0's mix (with the guard 0.614 / 0.903); the guard explains part of LLaDA2.2's gap. With P90 as the tail metric the guard costs mean and P90 on every ladder (§10.187).
- 2026-10-28 23:59: SC2 read (dev_guide §10.183): at equal numerics (BF16, FA4 reading the pages) FlowServe's engine serves 1.471× SGLang 0.5.22's capacity on the same node and cuts the mean 1.33–2.66× at 2–5 req/s and 2.84× in W2; the full system's 2.37× = 1.47× engine × 1.61× W4A4 + FP8 KV. The S.1 comparison is complete for LLaDA2.0-mini.
- 2026-10-28 23:47: CN1 (3656398, dev_guide §10.182) submitted on the user's word: CW1's FS-rc without the guard on LLaDA2.2's and LLaDA2.0's mix, against CW1's SPF and FS-rc with the guard; after SC2.
- 2026-10-28 22:36: CW1 read (dev_guide §10.180): the decode work priced by the rows' contention (FS-rc) improves FS by 9–19% (LLaDA2.2's mix) and 1–5% (LLaDA2.0's) but stays below SPF (geometric means of SPF / FS-rc 0.614 and 0.903); by the plan written before the job, the mixed workload is the method's boundary unless the user decides otherwise. SC2 (3655599) runs since 22:28.
- 2026-10-28 19:36: SC2 (3655599, dev_guide §10.178) submitted on the user's word: SC1's FB again with FA4 reading the BF16 pages (FA4PAGED=1), FCFS and FS on SC1's schedules, with FF's and SG256's capacity on the same node; it starts after CW1.
- 2026-10-28 19:17: SC1 read (dev_guide §10.177): FlowServe's frozen engine (FF) serves 2.35× SGLang 0.5.22's capacity on LLaDA2.0-mini (10.444 against 4.436 req/s) and cuts W2's mean 16.7× (P99 8.1×). The equal-numerics engine (FB, BF16) ran without `--fa4-sm120-paged-kv` at `max_model_len` 32,768, so FA4 copied each row's full window every layer and forward; its runs are void. Rerunning it with FA4PAGED=1 (SC2) is the user's call. CW1 (3654857) runs since 19:06.
- 2026-10-28 16:07: the user chose to price the decode work by the rows' contention (dev_guide §10.176, tree `src_q67`); CW1 (3654857) tests it against SPF on LLaDA2.2's and LLaDA2.0's mix; the mix's further runs wait for CW1. SC1 resubmitted (3654850).
- 2026-10-28 15:34: SC1 submitted (3654712) on the user's word; the mix's remaining runs (SR22, SM21, DR1) stay unsubmitted. SM22's CPU diagnosis (dev_guide §10.175): on LLaDA2.2's mix admission, not decode rows, is contended, which is why SPF beats FS and the Oracle there.
- 2026-10-28 10:58: GV1 read (dev_guide §10.174): with the guard as the controlled variable, FS does not beat SPF on LLaDA2.0-mini's mix (geometric mean of SPF / FS 0.949 without, 0.960 with the guard). The user paused the remaining runs at 10:40 to discuss the plan.
- 2026-10-28 10:26: Phase 2's GM1 and SM22 read (dev_guide §10.172–10.173): the Gittins index does not pay on LLaDA2.0-mini's mix (the mean stays); SPF beats FS on both LLaDA2.0-mini's and LLaDA2.2-mini's mix, so GV1 (the guard as the controlled variable) runs; on LLaDA2.2-mini SPF (2.02×) beats the Oracle (1.84×).
- 2026-10-28 01:30: Phase 2's SR20 read (dev_guide §10.171): LLaDA2.0-mini's mix has its three request orders for FCFS and FS (claims in W2, W1, Poisson 1.0; none in Azure code; FS's P99 worse on all four).
- 2026-10-27 23:04: Phase 2 gains GV1 (dev_guide §10.164; user: compare FS and SPF both without and both with the guard if the adopted FS does not beat SPF): FS and SPF on LLaDA2.0-mini's mix each without and with the guard (SPF with the guard in tree `src_q66`), submitted by `m7/chain57.sh` after SM22 only if GM1's second gate finds that FS does not beat SPF.
- 2026-10-27 22:21: Phase 2 gains GM1 (dev_guide §10.163; user: "可以测一下Gittins"): FS with the Gittins index of the neighbours' samples against FS with the mean, SPF and FCFS on LLaDA2.0-mini's mix (order 0); its rule (g1) picks the estimate of SM22, SR22, SM21 and DR1's FS runs, and adds SR20g (LLaDA2.0's orders 1 and 2 with the Gittins index) if it holds (`m8/mix/submit_mx2.sh`, `m7/chain56.sh`).
- 2026-10-27 22:03: Phase 2's SM20 read (LLaDA2.0-mini's mix, order 0; dev_guide §10.162): FS 1.178× FCFS's mean (geometric over the four schedules; Azure code 0.95×), P90 and P99 below FCFS's, rule (b1) "FS beats SPF" fails (SPF 1.312×), the Oracle 1.595×; the estimator is the cause (the long outputs' estimate plateaus in their second half; the short requests' arrival τ 0.25). The remaining runs (SM22, SR22, SM21, SC1, AB1, GT1, DR1) are charged to TG-CIS250367 (TG-CIS260415 is spent; `m7/chain55.sh`).
- 2026-10-27 18:06: MI2 read (the mix's inputs for the three LLaDA models; §10.161); added GT1 (the neighbours' distribution as FS's priority: Gittins index, tail-inflated mean) and DR1 (calibration drift: the short workload's profiles on the mix), chained after SC1 and AB1 (`m7/chain54.sh`); the overhead numbers for the paper's table.
- 2026-10-27 16:14: the evaluation's gaps for the system-design paper (dev_guide §10.160): SC1 (Section 4's S.1/S.2 on the frozen engine: SGLang 0.5.22 BF16 at 256 running against FlowServe at equal numerics and the frozen engine; Poisson 2–12 req/s and J1's W2) and AB1 (R = 128 against 1,024; plans, fused step, decode with prefill off; native admission on the stress check), chained after the mix's runs (`m7/chain53.sh`).
- 2026-10-27 15:14: Phase 1 done on all five models (SL21, SN1 read); Phase 3's AG5 read; Phase 2: MI1 read, its gate failed and the admission was fixed (`src_q64`); MI2 (LLaDA2.0's capacity steps again, LLaDA2.2's and 2.1's inputs) and the runs SM20, SR20, SM22, SR22, SM21 chained (`m7/chain52.sh`; `dev_guide.md` Sections 10.158, 10.159).
- 2026-10-27 01:07: Phase 2 built for LLaDA2.0-mini (`dev_guide.md` Section 10.157): the memory path at R = 1024 needs an admission rule (`--kv-admission memory`), SPF is `--request-policy spf`, the mix's requests are in `data/mix`; MI1 → SM20 → SR20 run after the agents and before Nemotron (`m7/chain51.sh`, replacing `m7/chain50.sh`).
- 2026-10-27 00:25: SL2, CI3 and SL22 read (`dev_guide.md` Sections 10.155–10.156): LLaDA2.0-mini's (l1) holds, so its evaluation shows the load sweep beside the headline cells; LLaDA2.2-mini's short workload is valid (FS 1.19–1.29×, all of it in W2 and W1). LLaDA2.0-mini's and LLaDA2.2-mini's Phase 1 is done. Phase 2's memory: option (A) (user: "A吧"); its build starts.
- 2026-10-26 20:00: the agents and then Nemotron after LLaDA2.1-mini's runs (user: "准备吧，反正先把新引擎下的llada2.0、llada2.1、llada2.2和agent跑完"; `dev_guide.md` Section 10.153): AI1 and AG5 (Phase 3) by `m7/chain49.sh`, NI1 and SN1 (Nemotron's Phase 1) by `m7/chain50.sh`. Phase 2's build and its memory question for the user: `dev_guide.md` Section 10.154.
- 2026-10-26 19:22: SG2 read (`dev_guide.md` Section 10.152; `m8/short/sl_read.py` over SG1's and SG2's runs, `m8/short/sg2_read.py` for (g1), (g2), (g4)): Gemma's Phase 1 is done. FS / FCFS of the mean 1.327 / 1.385 / 1.370 over the three request orders; (g1) and (g2) hold (the canvas vector pays at R = 128, not at R = 16; FS at R = 128 beats R = 16 by 10–30%); FS at R = 128 ties R = 64 ((g4), no rule; R = 128 stays). The guard's mean cost on Gemma (+29–39% on the queued schedules) stays a point for the paper's discussion.
- 2026-10-26 17:35: LLaDA2.2/2.1's Phase 1 prepared and chained after SL2 (`dev_guide.md` Section 10.151): CI3 (`m8/short/submit_ci3.sh`, their capacity steps with the fused step → `m8/short/llada2{2,1}_c2kfv`), its gate (f3) (`m8/short/ci3_gate.py`), SL22 (`m8/short/submit_sl22.sh`, SL1's design) and SL21 (`m8/short/submit_sl21.sh`, SL1's FCFS and FS rows); rules in the scripts' headers; `m7/chain48.sh` on login2.
- 2026-10-26 12:07: KT6b read (`dev_guide.md` Section 10.148): `--decode-fused-vocab` enters LLaDA2.1's and LLaDA2.2's frozen engines (Section 0.3; C 1.32× and 1.39×); their capacity steps run again before their runs; the W4A4 experts stay on b12x (no variant faster at the engines' counts). SG1 read (Section 10.149). Phase 1 gains SL2, LLaDA2.0-mini at loads where requests queue (user: "加一组实验看看吧"; Section 10.150; about 7 GPU-h).
- 2026-10-26 09:57: SL1 read (`dev_guide.md` Section 10.147): LLaDA2.0-mini's short workload on the frozen engine is valid, and its gain is concentrated in the W2 burst (geometric mean 1.10–1.18 against RW2's 1.27–1.41 at B_f 32; the Oracle 1.30×). The schedules stay as pre-registered; whether to add higher loads or to lean on the mixed workload is the user's call. KT6 stopped in its PRETEST on a CPU-only test; KT6b (tree `src_q62`) runs before SG2 (Section 10.146).
- 2026-10-26 02:23: PI1B, CI1, CI2, KT5 read (dev_guide §10.144): the short workload's inputs are built (C in Section 0.3); SplitKV enters the long-context and mixed workloads' engine. Kernel work on `attention` (user: "可以优化w4a4 kernel和拷贝路由的fused kernel"; dev_guide §10.145): `--decode-fused-vocab` for LLaDA2.1/2.2 (tree `src_q61`) and the W4A4 bench, checked by KT6 before Gemma's runs; a capacity change on LLaDA2.1/2.2 re-measures their C before their runs.
- 2026-10-25 21:41: SplitKV wired into the LLaDA decode graphs (tree `src_q60`, `--fa4-split-kv-min-len 4096`; dev_guide §10.143); KT5 checks it after CI2 (`m7/chain45.sh`); the short workload's jobs stay on `src_q59` (identical with the flag off).
- 2026-10-25 21:26: output caps per service (user: option A): 2,048 for short requests and long contexts, 16,384 for long outputs, 4,096 for Nemotron's short requests; C stays the first 90%'s rate; W4A4 adopted for the agent engine; SplitKV to be wired in with a long-KV gate. Inputs rebuilt with the cap (CI1: LLaDA2.0-mini + Gemma; CI2: LLaDA2.2/2.1), then SL1, SG1, SG2 (`m7/chain44.sh`; dev_guide §10.142).
- 2026-10-25 21:10: BS4 failed again; the cause was a new CUDA stream per graph bucket (dev_guide §10.140); tree `src_q59` captures all buckets on one stream; BS5x (on PI1B's idle GPU) gives LLaDA2.1/2.2 B_f = 128 (11.048 / 15.535 req/s with the old cap, 1.37× B_f 32). PI2 (their inputs) chained before SL1 by `m7/chain43.sh`; the runs use `src_q59` (§10.141).
- 2026-10-25 20:53: Phase 0 read (dev_guide §10.137): the device loop out, SplitKV exact (wiring for long contexts: the user's call), W4A4 on the agent engine one request short of its rule (the user's call), FP8 KV into Nemotron's engine; BS3 found no KV budget that lets LLaDA2.1/2.2 run above 32 rows. PI1 read (§10.138): without a cap 1% of LLaDA2.0-mini's requests run to the window; two fixes in tree `src_q58` (two pages of margin at the window; one shared fp32 logits buffer in LLaDA2.1/2.2's decode graphs); Section 1.1's C without a cap = the completion rate of the first 90% (LLaDA2.0-mini 10.276, Gemma 3.603 req/s), schedules rebased. PI1B = 3640261 (LLaDA2.0-mini's traces again + BS4) running; SL1, SG1, SG2 chained by `m7/chain42.sh` (§10.139).
- 2026-10-25 17:31: no ladder for Nemotron and LLaDA2.1 (user); the short and the mixed workloads first, after KT4, NK1 and BS3 (Section 2.0). BS3 (LLaDA2.1/2.2 B_f with a smaller KV budget) and PI1 (the short workload's inputs of LLaDA2.0-mini and Gemma without a cap) prepared and chained (dev_guide §10.136).
- 2026-10-25 17:15: the plan rewritten on the user's request ("重新更新一下status.md和experiment.md"): Section 0.3 gains the engines being frozen (FP8 KV + W4A4, B_f from BS1/BS2: LLaDA2.0-mini 128, Gemma 16, Nemotron 64, LLaDA2.1/2.2 32 until BS3), Section 0.4 the four workloads, the mixed workload and the no-cap rule (user: "ok，那就不设上限", the short workload included), Section 2.0 the plan in four phases (about 115 h of jobs). BS1 and BS2 read (dev_guide §10.135).
- 2026-10-25 17:03: mix (a) chosen (Mooncake input lengths × DeepSeek-R1 output class; 8k / 2k thresholds); the output cap surveyed (dev_guide §10.134): proposed none (EOS or a 32,768 window, as the API without max_tokens). BS1 done, BS2 running, KT4 and NK1 queued.
- 2026-10-25 16:58: the mixed workload decided in principle (user: production traces set the mix, one output cap, agents apart, LC/LO alone on the main model; dev_guide §10.133); no public trace has both long inputs and long outputs, so the trace choice is put to the user. Order of record unchanged.
- 2026-10-25 16:41: the heavy workloads' requests built (W-LC LongBench 3,750; W-LO LongWriter-6k + LongBench-Write 2,436; dev_guide §10.132). Nemotron's FP8 KV needs no code (LLaDA's FA4 runner's path); NK1 checks it after KT4. The engine is frozen after BS1/BS2, KT4 and NK1 (user). Order of record: BS1, BS2, KT4, NK1; then the scheduler's runs on the workloads (mixed or not: under discussion).
- 2026-10-25 16:27: BS1's W4A4 arms at 8,192 tokens a forward (LLaDA B_f = 128, Gemma B_f = 32) failed on the b12x workspace (4,096); tree `src_q57` sizes it (dev_guide §10.131); BS2 = 3639479 reruns them (plus LLaDA2.0 B_f = 256 and Gemma B_f = 64 probes); KT4 moved behind BS2. The evaluation's four workloads (user): short, long contexts (alone), long outputs, more agent sessions; baselines per workload beyond FCFS. Order of record: BS1, BS2, KT4; then the reruns at the chosen B_f and the new workloads' data.
- 2026-10-25 16:12: GS0 read (dev_guide §10.129): Gemma's FP8 KV + W4A4 keep accuracy (GSM8K 0.957) and the estimator (held-out τ unchanged); C = 3.333 req/s at R = 128, B_f = 8. The user's rule (§10.130): every engine takes FP8 KV and W4A4 where accuracy holds; B_f and R go up; long-context, long-output and more-session agent workloads are added after a survey; the capacity sweep first. chain36 stopped before GS1; BS1 = 3639424 (forward-batch sweep on all five engines) running, KT4 = 3639429 behind it. Order of record: BS1, KT4; then the reruns at the chosen B_f (the user's call on their order), the heavy workloads, J9c and B.0f if the user agrees.
- 2026-10-25 15:23: RW2 read (dev_guide §10.128; user: "跑完了，吗"). The W4A4 headline is valid: (w0)–(w3) hold; C = 5.949 req/s (1.73× BF16's); FCFS / FS geo 1.406 / 1.358 / 1.270 in orders 0 / 1 / 2 (BF16 1.366 / 1.349 / 1.348), worst P99 0.66–0.72. By option 2 it is LLaDA2.0-mini's headline; the ablations keep BF16. Gemma's W4A4 1.23× BF16's capacity ((g1)). The agents at FP8 KV gain nothing from R = 32 (1.008×; bound by prefill): R = 16 is enough for AG4 at FP8 KV (AG4's rerun is the user's call). GS0 = 3638569 started at 15:19:42. Order of record: GS0, KT4, GS1, GS2; then the user's calls (the paper's headline and DWS text, AG4, the device loop, SplitKV), J9c and B.0f if the user agrees.
- 2026-10-25 12:34: LLaDA with FP8 KV + W4A4 (user: "加进去吧"; dev_guide §10.127): no FP8 KV for LLaDA2.0-mini's ordinary inference (no gain at R = 1024); the agent engine's W4A4 check (LLaDA2.2-mini, FP8 KV + W4A4 at R = 16 and 32) added to KT4 (limit 02:30:00). Order of record unchanged: RW2, GS0, KT4, GS1, GS2.
- 2026-10-25 12:20: Diffusion-Gemma at R = 128 (user: "那gemma就用R=128吧"): the new engine is the page pool of 544 pages + FP8 KV + NVFP4 W4A4 (dev_guide §10.126). GS0 = 3638569 (profiles, C, δ, schedules, Oracle table; pending behind RW2), then GS1 and GS2 (J3c's and J3d's runs at R = 128, R = 16 as the reference, + R = 64 for FCFS and FS) by `m7/chain36.sh`. The device loop (tree `src_q56`: copy-free rounds) and SplitKV (overlay `sm120_splitkv3`: no scheduler metadata on SM120) fixed (user: "4、和5都尝试修一下吧"); KT4 checks both, between GS0 and GS1. Order of record: RW2, GS0, KT4, GS1, GS2.
- 2026-10-25 11:09: J14, KT3, KV8 and RW1 read (dev_guide §10.121–§10.124). J14: (d3) and (d1A) do not hold (FS's mean 0.7–2.7% better than DWS re-implemented, its P99 1.13–2.09× better). KT3: W4A4 keeps accuracy on LLaDA2.0-mini (1.69× capacity) and on Gemma (0.81×, from kernels compiled while serving); SplitKV overlay wrong for paged batches; WHILE runs with kernel-only rounds. KV8: FP8 KV keeps accuracy on both, 1.315× agent capacity at R = 16, no capacity change on Gemma (R = 128 fits); a3 cut by the limit. RW1: (w1) fails (15 FCFS drops in W2; the W4A4 engine kept the BF16 experts, 2,649 KV pages). Tree `src_q55` fixes the conversion and warms b12x's kernels (§10.125). RW2 = 3638415 (`m7/kernels/submit_rw2.sh`, 05:30:00) submitted at 11:06:08 as the continuation of option 2: the headline on the corrected W4A4 engine, Gemma's W4A4 capacity check, the agents' FP8 arm at R = 32. Order of record: RW2; then the user's calls (Gemma's rerun, AG4 at the new R, the paper's DWS text, the device loop, SplitKV), J9c and B.0f if the user agrees.
- 2026-10-25 02:04: option 2 for the W4A4 engine (user: "方案2就行"; dev_guide §10.120): if KT3's W4A4 arm holds, RW1 reruns LLaDA2.0-mini's headline table (FCFS vs FS, R = 1024, three orders) on the W4A4 engine with its own profiles, C, δ and schedules; the ablations keep the BF16 engine. `m7/chain35.sh` submits RW1 only on that verdict. Order of record: J14, KT3, KV8, RW1 (conditional); Gemma's and the agents' reruns after KV8 are the user's call.
- 2026-10-25 01:10: FP8 KV for the agent engine and Diffusion-Gemma built (tree `src_q54`, dev_guide §10.119; user: FP8 KV into the engine where it works, R may grow, W4A4 if KT3's accuracy holds). KV8 (`m7/kernels/submit_kv8.sh`, 01:40:00) is chained after KT3 by `m7/chain34.sh`. Order of record: J14 (running), KT3, KV8; the reruns on the new engines follow KV8 and KT3 and are the user's call (Gemma's standard set, AG4 at R = 32, the main model's tables if W4A4 holds).
- 2026-10-25 00:45: CT1, KT1 and KT2 read (dev_guide §10.116–§10.118). CT1: an agent tool call is final at the reply's last step, so acting while denoising is dropped. KT1: kernel profiles per engine, Nemotron's plans of 2 with the KV ledger 1.29×, NVFP4 W4A16 short of its speed rule on LLaDA, W4A4 0.42× per call; the SplitKV overlay did not compile. QF1 (3637373) stopped in its PRETEST on a wrong test. KT2: FP8 KV passes its accuracy rule with the same capacity at R = 1024; the device plan loop crashes in the driver. KT3 = 3637594 (QF1 again on tree `src_q53`, the fixed SplitKV overlay, a plan-graph diagnostic) pending behind J14 (3637397, running). Order of record: J14, KT3, then J9c and B.0f if the user agrees. None of these engine checks changes the engine under test until the user decides.
- 2026-10-24 17:56: J9 and J9b read (dev_guide §10.111): SGLang at its chosen 512 runs out of GPU memory in W2, so S.1 and S.2 are not measured; proposed J9c (SGLang at 256) and FlowServe capacity at B_f = 64 / 128. CT1 = 3636751 placed before J14 by `m7/chain29.sh` (J13 had started at 17:48:15). Order of record: J13 (running), CT1, J14, then J9c if the user agrees, B.0f.
- 2026-10-24 17:37: CT1 prepared (`m7/submit_committrace.sh`, about 30 min on two GPUs; dev_guide §10.110): the per-position commit trace of the 1,500 agent calibration rounds; its place (before J13 or after J14) is the user's. The paper's agent order is now the sessions' starts (the estimate an alternative).
- 2026-10-24 16:18: probes demoted (user: "probe的部分就像预测式 admission 那样降级"): in the paper they are a measured alternative, like the predictive admission, and no deployment's configuration uses them (Section 2.1b). Queue: J9 COMPLETED 15:24:59, J9b (3636081) running since 15:25:02, J13 = 3636347 pending (chain27, 15:26:55), J14 after it (chain26).
- 2026-10-24 13:32: J9b before J13 (user: "按你的推荐来"): `m7/chain27.sh first` cancelled the pending J13 (3635754) and submitted J9b = 3636081; J13 is resubmitted once J9b starts, J14 after it (chain26). Order of record: J9 (running), J9b, J13, J14, B.0f.
- 2026-10-24 12:32: J3c, J3d and GPK done and read (`dev_guide.md` Section 10.106). J9 (3635446) running since 10:45: its SGLang schedule runs ran at 64 running requests, not the chosen 128, and recorded no SGLang text; J9b prepared (Section 10.107), placed before J13 or after J14 by the user. Order of record: J9 (running), J13 (pending), J14, J9b (placement open), B.0f.
- 2026-10-23 13:20: GPK added (user: "那就按照你的建议来"): Diffusion-Gemma's arrival probe that keeps its forwards (`--policy-probe-keep`, tree `src_q44`), after J3d and before J9; the KV host tier for Gemma was withdrawn before any code (the native scheduler admits only into free device pages). `m7/chain23.sh` replaces chain22. Order of record: J12 (running), AG4, J3c, J3d, GPK, J9, D.1–D.3, B.0f.
- 2026-10-23 12:38: Diffusion-Gemma's standard set decided (user: "按照你的建议来，并且修掉bug"): the page pool, R = 64 main, R = 16 reference; J3c and J3d prepared (tree `src_q44`, with the fixed slots' ledger fixed; `dev_guide.md` Section 10.100) and chained with J9 by `m7/chain22.sh`. Order of record: J12 (running), AG4, J3c, J3d, J9, D.1–D.3, B.0f.
- 2026-10-23 12:01: J11 (3630919) and GP1c (3631048) done and read (`dev_guide.md` Sections 10.98–10.99). J12 = 3631927 running since 08:04, AG4 = 3632149 pending. Diffusion-Gemma's standard set (next after AG4) waits for the user's choice of engine and R; proposed: the page pool with native admission and recompute preemption, R = 64 main, R = 16 FCFS and FS as the reference, J3b′'s profiles first. Order of record unchanged: J12 (running), AG4, Diffusion-Gemma's standard set, J9, D.1–D.3, B.0f.
- 2026-10-22 22:50: S.4 dropped (user: "不改，那就不管了"): SGLang serves LLaDA2.2-mini at block 32 only (block routing), LLaDA2.0-mini has a 32K context; no change of model or block length. Order of record: J11 (running), GP1c, J12, AG4, Diffusion-Gemma's standard set, J9, D.1–D.3, B.0f. The facts stay usable for the paper's discussion: SGLang turns off HiCache, LMCache and FlexKV for dLLMs.
- 2026-10-22 22:44: S.4 added (user: "可以加入计划"): agents on LLaDA2.2-mini, SGLang's radix cache (no KV off the GPU for dLLMs) against FlowServe's prefix cache, host tier and session order; after J9. Order of record: J11 (running), GP1c, J12, AG4, Diffusion-Gemma's standard set, J9, S.4, D.1–D.3, B.0f.
- 2026-10-22 22:35: J9 prepared (user: "可以" to building the SGLang environment now): SGLang 0.5.22 venv, `m7/sglang/inside_sglang.sh`, `m7/submit_sglang_j9.sh`, the client's `--usage`; not submitted.
- 2026-10-22 22:10: B.0f (the TP 2 gate) placed after every experiment now planned (user: "TP2等目前所有实验跑完了再做"). Order of record: J11 (running), GP1c, J12, AG4 (chained), Diffusion-Gemma's standard set, J9, D.1–D.3, then B.0f; TP 4 and B.AG when a B200 is available.
- 2026-10-22 21:59: platform (user: "主力还是B卡，之后可能会有B200来做flash的TP4"): the main platform is Blackwell (the PRO 6000 now, a B200 later for LLaDA2.0-flash at TP = EP = 4); B.0e made concrete (four single-rank pieces of ours), B.0f (TP 2 gate on two PRO 6000) and B.AG (agents on four GPUs: TP 4, data parallel with session affinity, TP 2 × 2, disaggregation) added to Section 3; cross-instance routing a discussion paragraph only.
- 2026-10-22 21:33: agents by session (user: "我同意走扩展路线"; dev_guide 10.94–10.95): AG4 (`m7/submit_agent4.sh`, tree `src_q41`; call-FCFS, Continuum's job-level FCFS, Autellix's PLAS, ours ± guard, the oracle, FS per call with native and priority retraction; 48 sessions at t = 0, L = 1.0, L = 1.25; session completion time; rules (a1)–(a6)) chained after J12 by `m7/chain21.sh`. Order now: J11 (running), GP1c, J12, AG4; then the Gemma standard set (after GP1c is read), then SGLang (J9) and DWS (D.1–D.3).
- 2026-10-22 20:46: the `src_q38` failures fixed in tree `src_q40` (dev_guide 10.92); GP1c = 3631048 (`m6/submit_gemmapage1c.sh`) pending behind J11; J12 (3630931) cancelled pending and re-chained after GP1c (`m7/chain20.sh`); why FS loses on agents analysed (dev_guide 10.93), AG4 proposed.
- 2026-10-22 20:09: AG3b (3628880) done and read (dev_guide 10.91): FS slower than FCFS on the agent replay; the `src_q38` CPU tests (3630879) failed, GP1b blocked; J11 = 3630919 running (submitted by chain18 at 19:56), J12 = 3630931 pending.
- 2026-10-22 19:53: J12 prepared (the review's static rungs and the ladder at R = 256 on LLaDA2.0-mini; tree `src_q39`) and chained after J11 (`m7/chain19.sh`); user, about 19:40: our method's runs first, then SGLang and DWS.
- 2026-10-22 18:47: J8 (3628257) done and read (dev_guide 10.88): Nemotron at R = 1024, FS 1.16× FCFS's mean, worst P99 0.86, Oracle 1.30. AG3b (3628880) running since 18:39.
- 2026-10-22 16:26: GP1 becomes version b (`src_q38`: free and held pages per plan, the canvas-discard ablation; rules (p6), (p7)); `m6/chain18.sh` replaces chain17.
- 2026-10-22 15:46: GP1 (Gemma's page pool, `src_q37`) before J11 (user); `m6/chain17.sh` replaces chain16: J8 → AG3b → GP1 (when its CPU tests pass) → J11.
- 2026-10-22 11:21: AG3b (job 3628880) submitted behind J8 (the host tier's new copies, tree `src_q36`, then the schedulers' sweep on the agent benchmark); J11 cancelled pending (3628267) and chained after AG3b (`m6/chain16.sh`).
- 2026-10-22 10:42: J10, AG3a and AG3h done and read (dev_guide 10.84). J8 = 3628257 running since 06:05; J11 = 3628267 pending; chain15 done.
- 2026-10-22 03:25: AG3h before J8 (user); `m6/chain15.sh` submits AG3h, J8 and J11 in that order.
- 2026-10-22 03:16: AG3a at R = 8 (3628106; 3628003 at R = 64 cancelled pending). The three agent changes (context cost, KV host tier, retraction by priority) built in `src_q35` and tested on the CPU; AG3h, their GPU gate, prepared.
- 2026-10-22 01:11: AG3a = 3628003 submitted before J8 (user); J8's first submission 3627450 cancelled while pending; `m6/chain13.sh` submits J8, then J11.
- 2026-10-22 01:08: the real agent workload (P.AG3, Section 2.6a): SGLang's agentic-trace replay of OpenHands sessions, the kNN calibrated on held-out repositories; traces built; AG3a prepared. AG1 and AG2 become legacy.
- 2026-10-21 21:45: AG2 (3625377) done and read (dev_guide 10.81): FS loses to FCFS on the agent workload, its step-1 estimate blind there (τ 0.02); the Oracle's runs did not start. J10 running since 21:39; J8 = 3627450 submitted by chain12 at 21:40.
- 2026-10-21 21:13: J11 (the repetitions at R = 1024 of the three LLaDA models) prepared; `m5/chain12.sh` replaces chain11 and submits J8, then J11. The agent workload's kNN data and benchmark are open (AG2 uses the 614 ordinary calibration prompts' profiles).
- 2026-10-21 20:37: the user made R = 1024 the main configuration of ordinary inference (about 20:30; Section 0.3): after admission a request is re-ordered with its first forward and its blocks; where the memory caps R at 16 or 64, the probe. J8 (Nemotron) moved to R = 1024; `m5/chain11.sh` (started 20:36) submits it when AG2 has ended and J10 has started.
- 2026-10-21 20:01: J2c (3624350) done and read (dev_guide 10.79): m1 holds; m2 missed by 0.004 (within the variation between runs), so by the rule R = 64 stays LLaDA2.0-mini's main configuration, which the user decides; FS at R = 256, read post hoc, misses on Poisson 1.0's mean, where R does not bind. AG2 = 3625377 running since 19:50; J10 = 3627172 submitted by chain10 at 19:51, pending; chain10 done.
- 2026-10-21 11:54: J2a (3621599) and J2b (3622842) done and read (dev_guide 10.77, 10.78); J2c = 3624350 running since 11:51; AG2 = 3625377 submitted by chain10 at 11:52, pending; J10 follows when J2c ends and AG2 starts.
- 2026-10-20 22:10: AG2 prepared on AG1b's outputs (`m5/submit_agent2b.sh`; the user, about 22:08: "那就先跑，等J2C出来再说") and chained after J2c: `m5/chain9.sh` stopped, `m5/chain10.sh` runs J2a → J2b → J2c → AG2 → J10.
- 2026-10-20 21:39: J2a running since 17:24:30 (four of its nine runs done at 21:27; first look in status.md Section 0.1); J2b = 3622842, submitted by `m5/chain9.sh` at 17:24:56, pending.
- 2026-10-20 17:21: PR2 (job 3621342) done and read: PASS by rules q1–q3 (Section 2.1b's rung with the queue gate at 2R), q4 missed (no better mean–P99 frontier); nothing started from it, the user discusses after the final engine's data.
- 2026-10-20 16:35: `m5/chain8.sh` stopped; `m5/chain9.sh` runs PR2 → J2a → J2b → J2c → J10 (the user's order, with the ladders at R = 1024 appended; user, about 16:33: wait for the final engine's data before discussing).
- 2026-10-20 15:59: stale statements cleaned (user: "稍微清理一下过时的判断和内容"): Section 2.1b and the queue table brought up to date.
- 2026-10-20 15:45: the account of the method (user, about 15:40; `CLAUDE.md`, Method): the resident limit R decides which estimate pays. J2c and J10 (the ladders at R = 1024) prepared, not submitted; the user waits for PR2 before ordering the queue.
- 2026-10-20 15:30: AG1b (job 3620793, 12:06–12:51) read: rules c–f hold (`dev_guide.md` Section 10.72); AG2's inputs in `m5/agent/arr_3620793`.
- 2026-10-20 12:52: AG1b ended; `m5/chain8.sh` submitted J2a = 3621599 (pending behind PR2 = 3621342, running since 12:51).
- 2026-10-20 12:28: gate2 (job 3619912) done and read (`dev_guide.md` Section 10.71); the inputs of J8 and J3b′ written; J8 (`m5/submit_modelladder.sh nemotron`) and J3b′ (`m5/submit_gemmaladder.sh`, which builds Gemma's profiles first) prepared, their place in the queue the user's. AG1b = 3620793 running, PR2 = 3621342 pending.
- 2026-10-20 11:47: PR2 prepared (the user, 11:42) and chained after AG1b by `m5/chain8.sh` (chain7 stopped); order gate2 → AG1b → PR2 → J2a → J2b.
- 2026-10-20 11:30: J7 (job 3618276) and PR1 (job 3618878) done and read. L21's standard set: the complete method 1.36× FCFS's mean, the mask vector fails the rung rule (0.995), the blend passes (1.015). PR1: the "+ arrival probe" rung fails its rule (Section 2.1b; W2's P99 +5 to +6%, W1 +5% mean); the other models' probe rungs are not submitted; next step with the user (`dev_guide.md` Section 10.70). gate2 = job 3619912 running, AG1b = job 3620793 pending.
- 2026-10-19 22:36: Section 2.1b, the "+ arrival probe" rung of every model and its reading rule (user, 22:30); PR1 = job 3618878 first after J7; gate2 cancelled while pending and resubmitted after PR1 by `m5/chain7.sh`.
- 2026-10-19 20:25: AG1 (job 3616565) done and read, gate failed (`dev_guide.md` Section 10.67); J7 = job 3618276 running since 20:08; gate2 = job 3618376 pending (submitted by `m5/chain4.sh` at 20:09).
- 2026-10-19 19:38: J6 (job 3614470) done and read: L22's standard set (`result.md` Section I.3, `dev_guide.md` Section 10.66). By the rung rule the mask vector and the blend do not help on LLaDA2.2-mini (0.993, 1.005); the complete method 1.30× FCFS's mean, as on LLaDA2.0-mini. J7 = job 3618276 pending behind AG1, which runs since 19:31.
- 2026-10-19 13:50: J1 (job 3614242) done and read: P.L20.0, P.L20.3, P.L20.4 and P.GEM.A's bit check (`result.md` Sections I.1 and I.4, `dev_guide.md` Section 10.62); J6 running, AG1 = job 3616565 pending.
- 2026-10-19 09:45: AG1 placed by the user after J6 and before J7 ("方案1"): `m5/chain3.sh` stopped, `m5/chain4.sh` submits AG1, then J7, then gate2; AG2 after the user has read AG1.
- 2026-10-19 05:05: P.AG (Section 2.6a), LLaDA2.2 on Mooncake's tool-agent trace with the prefix cache and the uncached prefill in SRPT (option B; built in `src_q28`/`src_q29`, `dev_guide.md` Section 10.61); AG1 and AG2 prepared, not submitted.
- 2026-10-19 03:40: Nemotron's and Gemma's sub-block plans built (`src_q27`); their gate (gate2) runs after LLaDA2.1 (`m5/chain3.sh`).
- 2026-10-19 02:50: order changed by the user (LLaDA2.2 and 2.1 first; Gemma's and Nemotron's experiments after their sub-block plans): J6 3614470 pending, J7 by `m5/chain2.sh`, J3a cancelled.
- 2026-10-19 02:30: Section 0.3 filled from job 3614145 (capacities, the kernel decision: Gemma's sampler kept for its gate, no kernel for Nemotron); Section 6 queue (J1 3614242 running, J3a 3614358, the chain).
- 2026-10-19 01:40: Section 1.1 (capacity checks in the job), P.GEM.A (tuner and adoption rule), P.NEM.B (prefill token budget, re-trace), J1 submitted as job 3614242.
- 2026-10-19: written (user request above). Decisions in force: I-DLM not evaluated; the final engines of Section 0.3; Gemma's MoE table to be tuned; no kernels for LLaDA2.1 / 2.2; Figure 5 held out for every model.
