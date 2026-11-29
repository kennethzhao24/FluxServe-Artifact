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
| DGX B200 (8 GPUs) | LLaDA2.0-mini, Diffusion-Gemma, Nemotron-14B, LLaDA2.0-flash (TP 4); Nemotron 3B / 8B if the team keeps them | cross-instance scheduling (deferred by the user; `archive/instance.md`) |

### 0.3 The engines (current: `CONFIG.md` Section 1)

The engines and their exact settings are in `CONFIG.md` (the only place that states them). Summary on 2026-10-31:

| Model | Engine | R | B_f | C (req/s) | GSM8K (BF16) | Schedule inputs |
|---|---|---|---|---|---|---|
| LLaDA2.0-mini | `src_q73`: W4A4 + FP8 KV, fused step, masked head, plans of 2 | 1024 | 128 | 10.630 | 0.916 (0.914) | `m8/short/llada20_c2k` (current) |
| LLaDA2.1-mini | `src_q62`: W4A4 + FP8 KV, `--decode-fused-vocab`, plans of 2 | 1024 | 128 | 15.401 | 0.916 (0.915) | `m8/short/llada21_c2kfv` (current) |
| LLaDA2.2-mini | as LLaDA2.1 | 1024 | 128 | 22.160 | 0.906 (0.913) | `m8/short/llada22_c2kfv` (current) |
| Diffusion-Gemma | `src_q84`: W4A4 (CUTLASS MoE) + FP8 KV, `--fused-ops all`, top-64 self-conditioning, plans of 2 | 128 | 32 | 5.899 (5.100 whole vocabulary) | 0.9541 (0.949) | `m8/short/gemma_c2k` is the old engine's (C 3.588): rebuild before runs |
| Nemotron-14B | `src_q62`: FP8 KV, block loop (graphs every 8 rows + plans of 2 being validated: GB3, GB4) | 1024 | 64 | 0.716 | 0.924 (0.907) | `m8/short/nemotron_c4k` (current until the engine changes) |
| Agent engine (LLaDA2.2) | `src_q62`: W4A4 + FP8 KV, prefix cache, host tier | 16 | 16 | 2.345 rounds/s | 0.902 | AG5's |

Any engine change that alters capacity rebases the loads and voids that model's earlier schedule runs (they become legacy results, not mixed with the current engine's). The engines of 2026-10-19 and the freeze of 2026-10-25 (the tables this section held) are in `archive/experiment_superseded.md`.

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

**Decided 2026-10-31 (user): the main metrics are mean latency, P90 and the related SLO attainment; the complete method FS is without the guard; the guard (with P99) is a separate supplementary section.** Where the text below differs, this holds.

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

**The current lane variables and flags of each policy are in `CONFIG.md` Section 2.1;** the text below is the protocol's description.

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

### 2.1–2.7 (superseded by Section 2.0)

The standard set, the arrival-probe rung, the per-model plans of 2026-10-18 to 2026-10-24 and the cross-model summaries were superseded by the plan of 2026-10-25 (Section 2.0); they are in `archive/experiment_superseded.md` with their numbers.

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
| B.AG.2 | four instances, TP 1, sessions pinned to an instance | data parallel with session affinity: a session's rounds go to the instance that holds its prefix cache (new sessions by least load), as SMetric routes follow-up turns; the router is the minimum for agents to keep their cache, not the deferred cross-instance design (`archive/instance.md`) | a sticky router in the client or a thin proxy |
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

## 6. Budget, order and dependencies (superseded)

The budget and order of 2026-10-19 to 2026-10-24 are in `archive/experiment_superseded.md`; the current order is Section 2.0 and `status.md` Section 0.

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

Entries from 2026-10-30 on; earlier entries are in `archive/experiment_superseded.md`.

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
- 2026-10-31 01:47: GB3 read (dev_guide §10.240): Nemotron graphs every 8 rows 1.095x / 1.127x, fused qkv,norms no gain; GB4 running.
- 2026-10-31 01:55: documents tidied (dev_guide §10.241): `CONFIG.md` is the source of truth for engines, scheduler settings and run rules; superseded sections moved to `archive/` with their numbers.
- 2026-10-31 02:03: the user fixed the reporting: FS (complete) = no guard; the guard in a separate P99 section; main metrics mean latency, P90, SLO attainment; the remaining experiments are discussed once the three models' engines are final.
- 2026-10-31 02:12: GB4 read (dev_guide §10.244): Nemotron graphs every 8 + plans of 2 1.354x the frozen engine (bursts of 300), with fused qkv,norms 1.421x; GSM8K 1,219 0.9221 (frozen 0.924); Nemotron's schedule inputs now stale.
- 2026-10-31 02:37: the user's reply to GB4 (dev_guide §10.245): Nemotron's engine takes `--fused-ops qkv,norms` (arm E); **FS is one priority formula on every workload** (prefill + w × decode; it becomes the decode order on short requests, CPU check `m8/rc/degen_check.py`, and adapts on the mix); the two new engines' inputs measured again: Gemma's C 5.899, δ 5.896 and schedules on the login node (`m8/short/gemma_c2k_q84`), IN1 = 3664930 for the rest (profiles, Oracle, Nemotron's C / δ / schedules, the formula's costs). `CONFIG.md` updated in the same step.
- 2026-10-31 03:42: IN1 = 3664930 read (dev_guide §10.246): Nemotron E's C 1.056 req/s (1.475x the frozen engine), δ 2.566, schedules `c106`; Gemma's profiles (layer 18) and Oracle (5,845); the formula's prefill / context costs now from whole prompts on every model (`m8/rc/fit_prefill_prompt.py`; plan timing does not give chunks their own device time); the formula equals the decode order on short requests up to 0.14–0.49% of pairs at w = 1 on all four models; **Gemma's served engine fails on prompts above about 16k tokens** (not fixed; short workload unaffected).
- 2026-10-31 12:44 (user, by 12:15: "先把gemma的bug修了"): Gemma's long-prompt fault found and fixed (dev_guide §10.247). The runner's KV ledger counted only a chunked prefill's last chunk, so every prompt in three or more chunks (above 16,384 Gemma tokens) asked for a page row past 128 (all 16 IN1 failures match). Tree **`src_q87`** = `src_q86` + the ledger counting each chunk's end + one page of window margin with the page pool; CPU tests pass (the old runner fails the 5 new ones). **GL1 = 3665722** validates on the GPU (long prompts one and eight at a time, FV6's burst). Next, after GL1 (user, by 12:40): a new tree holding every model's latest engine and the scheduler's latest state.
- 2026-10-31 12:52: GL1 = 3665722 read (dev_guide §10.248): on `src_q87` every long prompt completes (40 of 40 one at a time, pages 67–124 for IN1's 16 failures; 40 of 40 eight at a time with the 2,048 cap) and FV6's burst gives capacity90 5.880 (FV6 5.932 / 5.865); **Gemma's served tree is `src_q87`** (CONFIG.md 1.4). Runtime suite on `src_q87`: 1,550 passed, 0 failed. Next: `src_q88`, one tree with every model's latest engine and the scheduler's latest state (user, by 12:40).
- 2026-10-31 12:57 (user, by 12:40: "等拍完后，建一颗新树保存所有模型和引擎、scheduler最新的状态"): **tree `src_q88`** (dev_guide §10.249; `src_q88/STATE.md`) = `src_q87`'s code + `state/`: every engine's lane variables and inside script, the scheduler's settings per model (FS, the agents' session order, the baselines), the scripts, the native scheduler build, Gemma's MoE tables, the scheduler's inputs (313 files, checksums), and `EXTERNAL.txt` (image, checkpoints, datasets). New Gemma and Nemotron runs use it; whether the LLaDA engines move to it waits for the user.
- 2026-10-31 13:09 (user, by 13:01: "那就不迁移llada了，但是一定要弄清楚哪个模型在哪个树上…push到github…就是把attention并入dp- scheduler，千万不能公开我们的仓库"): the LLaDA engines and the agents stay on `src_q73` / `src_q62`; **CONFIG.md Section 0 = which model runs on which tree**, verified from every result's run directory (dev_guide §10.250). `src_q74`–`src_q87` committed one per tree on `attention` (`c9b21ed` ... `ea99789`) with the docs, pushed to the private repo only, and `attention` merged into `dp-scheduler` (fast-forward).
- 2026-10-31 14:44 (user, by 14:43: "选A，FS全部换成完整公式 …", "1：对的，都用完整公式，只换decode来源。2:按你的建议。 3:混合负载都只跑一个顺序吧", "先把我说的跑完"): **the schedule runs are planned and P0 = 3665880 submitted** (dev_guide §10.251). FS = the complete formula everywhere (no guard), FCFS paired on one GPU, three request orders, the Oracle with the same formula (LLaDA2.1's and Nemotron's tables built in P0), the ladder under the formula (admission / first forward / block), the SLO on the latency per output block against the light load (Poisson 0.2 C), LLaDA2.1/2.2's schedules on `src_q73` (option A), the mix with one order; the supplementary runs wait.
- 2026-10-31 18:24: P0 = 3665880 read (dev_guide §10.252): all rules met except LLaDA2.1's capacity on `src_q73` (0.946× C), rebased on the user's choice ("按1来吧"; `m8/short/llada21_c2kfv_q73`, C 14.568); J1 = 3666314 running since 18:20; `slo_ref.json` written. Baselines beyond FCFS (DWS re-implemented, SPF, MLFQ) proposed, waiting for the user.
- 2026-10-31 19:01: **baselines added** (user: "对照组是 DWS + SPF + MLFQ …"; dev_guide §10.253): DWS re-implemented (MiniLM retrained per model, R = B_f, aging 0.1/30) in three orders, SPF and MLFQ in order 0, in JB12 / JB20 / JBg / JBn (each lane with a same-GPU FCFS reference); chain60 submits JB12 → J2 → JB20 → J3 → JBg → J4 → JBn → J5.
- 2026-10-31 20:53 (user: "那就把1，2，4，5也安排上" … "可以，行"; "所有模型都得跑在目前这个最新的引擎上，并且用最新的scheduler … 甚至agent也能按照目前的scheduler排session顺序"; "agent 用 R = 1,024 + 按显存准入"): **the supplementary runs are prepared and queued after J5 (chain62)** (dev_guide §10.254).
  - **JA1:** the agents on the current LLaDA2.2 engine (`src_q73`) with memory admission at R = 1,024, the host tier, SplitKV and the prefix cache. Ours = the formula with agent profiles, no session rule. The baselines are call-FCFS, Continuum and PLAS, plus FS without the host tier, on B64 + B128 and L1.5. A smoke gate comes first. AG5's results are superseded.
  - **JX1:** the engine ablations on LLaDA2.0 / 2.2: plans of two against block-synchronous plans (FCFS and A: the mask vector needs plans), and R = 1,024 against R = B_f = 128. Also the guard's frontier (C = 0.5 / 1 / 2, and aging) and Diffusion-Gemma at Poisson 1.1–1.3 C.
- 2026-11-01 00:34: JX1 split, unsubmitted, into JX1a (`m8/sched/submit_jx1a.sh`, 03:20:00: arm (1a) = the co-design 2x2 FCFS / A x block-synchronous / plans of two forwards on GPU 0 with FS (plans of two) as the fifth cell; arm (1b) on GPU 1) and JX1b (`submit_jx1b.sh`, 03:35:00: arms (2), (1c), (4)), so that the co-design ablation of the paper's figure review can run before the rest; lanes, flags and reading rules unchanged; chain64 still queues JX1 until the user decides (status.md §0.3 item 10). Paper figures 1, 7 and 11 redone the same night (sources.md S69–S71).
- 2026-11-01 00:49: J1 = 3666314 read (dev_guide §10.255): LLaDA2.1 and LLaDA2.2 on `src_q73` with the complete formula; W2 and W1 gain in all orders, Poisson 0.9 (both) and Poisson 1.0 (LLaDA2.1) lose 4–12% (LLaDA2.2 Poisson 0.9 up to 20%) while the Oracle is flat; LLaDA2.2's loads moved (1.045 x C); the ladder's rungs do not pass. The paper still shows SL21/SL22 and LLaDA2.1's C 15.40; replacing them is status.md §0.3 item 11.
- 2026-11-01 01:20: **heavy load only** (user: "把后续的实验全都调整成重负载的，不需要再做任何轻负载实验 ... 单独做一个轻负载的证明 ... 就像guard那样，成为单独章节"; dev_guide §10.256): every later job runs BurstGPT W2 0.5 C, W1 0.9 C and Poisson 1.1 / 1.2 / 1.3 C (`<input>_heavy/arr`); Azure code and Poisson 0.9–1.0 C only in the light-load section's job. J3, J4, J5, JB12, JB20, JBg, JBn, JX1a, JX1b switched (backups `*.pre_heavy`); JH added (LLaDA2.1/2.2 at Poisson 1.1–1.3 C); DG1 = 3667170 diagnoses J1's light-load loss first; chain65 runs the queue.
- 2026-11-01 01:31: the design (user: "按'短请求 W2 + P1.2，混合 W2 + W1 + P1.2'来改"; dev_guide §10.257): short workload W2 0.5 C + Poisson 1.2 C, mixed workload W2 + W1 0.9 C + Poisson 1.2 C; JH cut to Poisson 1.2 C; J3, J4 (split by order), J5, JB12, JB20, JBg, JBn, JX1a, JX1b switched (backups `*.pre_design`). DWS goes to RPS 7 (about 2.3x FCFS's service rate on LLaDA2.0-mini) and DWISE to λ = 16 (about 4x SGLang's), both against SGLang's capacity.
- 2026-11-01 01:51: `develop_doc/setting.md` written (the agreed settings; dev_guide §10.258): short workload W2 + Poisson 1.5 C and mixed workload W2 + Poisson 1.5 + 2.0 C on all five models; the light-load section from J2's order 0 on LLaDA2.0 (0.9, 1.0, 1.1 C; J2 cancelled); JH rewritten; J3, J4, J5, JB12, JB20, JBg, JBn, JX1a, JX1b switched; chain66.
