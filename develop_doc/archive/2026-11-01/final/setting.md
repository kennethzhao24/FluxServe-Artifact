# Experiment settings (agreed with the user, 2026-11-01)

This file states the evaluation's settings as agreed with the user on 2026-11-01. It overrides the schedule sets in older job
scripts and documents. The engines and flags per model stay in `CONFIG.md`; the job history stays in `dev_guide.md` §10.

User, 2026-11-01:
- "把后续的实验全都调整成重负载的，不需要再做任何轻负载实验，然后我们可以单独做一个轻负载的证明在轻负载下我们不会拖慢（或者几乎持平），就像guard那样，成为单独章节即可"
- "反正我觉得一共跑五个 ... 要有真实，要有重负载"; on the mixed workload: "混合为什么不跑完整的五个模型呢"
- "那就不要再跑低负载的情况了，可以取消目前的实验，我把我商量好的你写进setting.md，首先是只需要用llada2.0去跑一次轻负载（0.9-1.3)，证明轻负载至少不会明显减慢速度点同时还有机会加速（已经跑完了就不用管了，debug的时候可以重新跑之前慢了点）。然后把混合负载的llada和nemotron那些都给补上吧，host KV 层、按显存准入和 SplitKV都给他们俩加上，系统应该服务所有模型。"
- "等一下，J2停了，不需要跑这么详细啊我服了，我觉得轻负载就0.9,1.0,1.1三个就行了，跑太多没有意义" (J2 = 3666399 cancelled at 01:46 after its first request order)

## 1. Principles

1. **Heavy load in every main experiment.** No light-load run is planned beyond LLaDA2.0's.
2. **The light-load claim has its own section**, built like the guard's P99 section: on light loads FlowServe does not slow requests down noticeably, and it can still speed them up. Its data are LLaDA2.0-mini at Poisson 0.9, 1.0 and 1.1 C, FCFS against FS in request order 0, from J2 (job 3666399, cancelled after order 0; GPU 0 ran 0.9 and 1.0 C, GPU 1 ran 1.1 C). FCFS / FS of the mean (paired bootstrap 95%, the first 10% of arrivals excluded as everywhere): 0.977 [0.953, 1.004] at 0.9 C, 1.037 [1.008, 1.067] at 1.0 C, 1.485 [1.415, 1.557] at 1.1 C; P90 0.973, 0.979, 1.103. No further light-load run is planned. Debugging reruns of the earlier slow light-load cases are allowed: DG1 (job 3667170) reruns LLaDA2.1 at Poisson 0.9 and 1.0 C, where J1 lost 4–12%.
3. **The system serves every model.** The mixed workload runs on all five models. Diffusion-Gemma and Nemotron-Labs-Diffusion-14B get the memory path that the LLaDA engines have: the host KV tier, the memory admission and FA4 SplitKV (§6).

## 2. The five settings

| # | workload | models | arrivals | why |
|---|---|---|---|---|
| 1 | short | all five | BurstGPT W2 (real trace; mean 0.5 C, busiest minute above 2 C) | real bursty traffic |
| 2 | short | all five | Poisson 1.5 C | sustained heavy overload |
| 3 | mixed | all five | BurstGPT W2 | real bursty traffic |
| 4 | mixed | all five | Poisson 1.5 C | sustained heavy overload |
| 5 | mixed | all five | Poisson 2.0 C | heavier still: the long-context backlog exceeds what the KV cache can hold, so the admission order (the formula's prefill term) decides |

- **Real trace.** BurstGPT (KDD '25) records the arrival times of real requests to ChatGPT and GPT-4. Window 2 (W2) is thinned so that its mean is 0.5 C. Its busiest minute still exceeds 2 C.
- **Loads** are multiples of each model's own capacity C: FCFS on FlowServe's engine, capacity90 of a 1,000-request burst at t = 0. LLaDA2.0-mini's C is 2.37x SGLang 0.5.22's capacity, so 1.5 C is about 3.6x and 2.0 C about 4.7x SGLang's capacity. The paper states this multiple for each model; Diffusion-Gemma's is against vLLM.
- **Other schedulers' loads, for comparison.**
  - DWS (arXiv 2610.00499): LLaDA2.0-mini on SGLang, Poisson RPS 1–7. FCFS serves about 3.05 req/s there, so RPS 7 is about 2.3x; it also submits 3,000 requests at once.
  - DWISE (arXiv 2610.39852): 4,096 requests at once, and burst+Poisson at λ = 16 req/s (about 4.2x SGLang's service rate).
  - Both measure the multiple against SGLang's FCFS, not against their own engines.
- **Arrival files.**
  - Poisson 1.5 and 2.0 C are seed 302's draws at k C (`m8/short/hl_sched.py` with k = 1.5, 2.0; the same draw as Poisson 1.0 C with its times divided by k).
  - W2 is `bgpt_w2_L0.5cW`.
  - Each model's set is in `<data dir>_heavy/arr`.
  - Request counts per schedule:
    - Poisson: 2,000 for the LLaDA models, 1,000 for Diffusion-Gemma, 600 for Nemotron, and 4,255–5,700 on the mixed workload.
    - W2: 3,874, except Nemotron's, which is thinned to 1,426.
- **Under overload**, a schedule's mean latency depends on its request count. The paper therefore states each count, and it reports the mean, the P90 and the SLO attainment.

## 3. The requests

**Short workload.** 5,845 evaluation prompts and 614 calibration prompts, disjoint (`data/eval_all.jsonl`, `data/calib_all.jsonl`):

| benchmark | evaluation | calibration | prompt tokens (mean) |
|---|---|---|---|
| Alpaca | 1,800 | 200 | 28 |
| LMSYS-Chat-1M | 1,800 | 200 | 75 |
| GSM8K | 1,219 | 100 | 89 |
| BigCodeBench | 1,026 | 114 | 188 |

Outputs are capped at 2,048 tokens (4,096 for Nemotron).

**Mixed workload.** 6,000 evaluation requests and 1,200 calibration requests (`data/mix/mix_eval.jsonl`, `mix_calib.jsonl`; `data/mix/STATS.md`). The class shares follow two real traces: in the Mooncake conversation trace, 45% of the inputs exceed 8,192 tokens; in ServeGen's DeepSeek-R1 trace, 15.9% of the outputs (request-weighted) exceed 2,048 tokens.

| class | share | requests | sources | prompt tokens (mean / max) | output cap |
|---|---|---|---|---|---|
| short | 46.4% | 2,781 | LMSYS 883, Alpaca 862, GSM8K 552, BigCodeBench 484 | 84 / 1,371 | 2,048 |
| long-context | 45.4% | 2,724 (from 1,740 prompts) | LongBench: NarrativeQA 614, RepoBench-P 409, PassageCount 244, PassageRetrieval-en 198, QMSum 195, MuSiQue 180, TriviaQA 170, HotpotQA 162, GovReport 127, SAMSum 118, TREC 94, 2WikiMQA 79, MultiFieldQA-en 71, LCC 33, Qasper 22, Multi-News 8 | 18,339 / 31,000 | 2,048 |
| long-output | 8.3% | 495 | LongWriter-6k 482, LongBench-Write 13 | 449 / 7,068 | 16,384 |

## 4. Policies, orders, metrics

- **Short workload:**
  - FCFS, FlowServe (FS: the complete formula, no guard) and the Oracle, in three request orders;
  - the ladder (A, + mask vector) in order 0 on LLaDA2.2 and Diffusion-Gemma;
  - baselines: DWS re-implemented (three orders), SPF and MLFQ (order 0).
- **Mixed workload:** FCFS, SPF and FS, one request order.
- **Agents (JA1):** OpenHands sessions on SWE-rebench, replayed on LLaDA2.2-mini: bursts of 64 and 128 sessions, and 1.5x load.
- **Metrics:** mean, P90 and SLO attainment at s = 2 / 5 / 10. The P99 appears only in the guard's section.
- **Ablations:**
  - JX1a: the engine–scheduler co-design 2x2 (FCFS and A, each with block-synchronous rounds and with plans of two forward passes) plus FS, and the resident limit, on LLaDA2.0-mini;
  - JX1b: the guard's frontier, the resident limit on LLaDA2.2, and Diffusion-Gemma past saturation (1.1–1.3 C);
  - both on settings 1 and 2.

## 5. Data in hand and runs needed

| model | short W2 | short Poisson 1.5 C | mixed (W2, 1.5 C, 2.0 C) | light load |
|---|---|---|---|---|
| LLaDA2.0-mini | J2 order 0 (FCFS, FS, Oracle); orders 1–2 needed | needed | needed (J5) | J2 order 0: 0.9, 1.0, 1.1 C (the section's data) |
| LLaDA2.1-mini | J1 (3666314) | needed | needed (J5) | DG1: debugging only |
| LLaDA2.2-mini | J1 | needed | needed (J5) | not run |
| Diffusion-Gemma | needed (J3) | needed (J3) | needed: memory path, then mix inputs | not run |
| Nemotron-14B | needed (J4) | needed (J4) | needed: memory path, then mix inputs | not run |

J1's other schedules (W1, Azure code, Poisson 0.9–1.0 C) are no longer part of the main results.

## 6. The memory path for Diffusion-Gemma and Nemotron

The LLaDA engines serve the mixed workload with three parts (`CONFIG.md` 1.1–1.3; J5's flags):
- the host KV tier (`--kv-host-pages`, `KVHOST=16384`), with retraction by priority (`--retract-by-priority`);
- the memory admission (`--kv-admission memory`);
- FA4 SplitKV from 4,096 positions (`SPLITKV=4096`).

Status for the other two engines on 2026-11-01:
- **Diffusion-Gemma:**
  - It retracts by recompute preemption and keeps the open canvas. `launch.py` refuses `--kv-admission memory` together with `--preempt-recompute`.
  - Its KV token takes 220 KB, 5.5x LLaDA2.2-mini's.
  - Long prompts work since `src_q87` (GL1).
- **Nemotron:**
  - The host tier and the memory admission are not verified on its runner.
  - It is about ten times slower than the LLaDA models (short-workload C 1.056 req/s).
- **Order of work:**
  1. Survey the existing code paths (prior art first, CLAUDE.md rule 1).
  2. Build the three parts for both runners in a new tree.
  3. Test them on the CPU, then validate them on the GPU: texts unchanged one request at a time, no capacity loss.
  4. Measure each model's mix inputs: capacity on the mix, δ, and profiles from `mix_calib`'s 1,200 requests (the whole-prompt costs come from IN1).
  5. Run settings 3–5.

## 7. Jobs (2026-11-01 01:51)

- **DG1 = 3667170**, running since about 01:47: the debugging rerun of LLaDA2.1 at Poisson 0.9 and 1.0 C (FS with and without the policy log, timers on GPU 0). Script `m8/sched/submit_dg1.sh`; reader `m8/sched/dg1_read.py`.
- **JH = 3667283**, pending: the three LLaDA models' remaining short-workload runs (`m8/sched/submit_jh.sh`, limit 03:02:00).
  - GPU 0, LLaDA2.0: W2 orders 1–2 and Poisson 1.5 C orders 0–2.
  - GPU 1: LLaDA2.1 and LLaDA2.2 at Poisson 1.5 C orders 0–2, and LLaDA2.2's ladder.
- **chain66** (`m8/sched/chain66.sh`, log `chain66.log`) runs the rest, at each slot the first ready job:
  - J3: Diffusion-Gemma, W2 + Poisson 1.5 C, three orders and its ladder.
  - J4: Nemotron, W2 + Poisson 1.5 C. Split by order: GPU 0 runs W2 orders 0–1; GPU 1 runs W2 order 2 and Poisson 1.5 C.
  - J5: the LLaDA models' mix. GPU 0 runs W2; GPU 1 runs Poisson 1.5 + 2.0 C.
  - The baselines on W2 + Poisson 1.5 C: JB12, JB20, JBg, JBn.
  - JA1: agents.
  - JX1a and JX1b, on W2 + Poisson 1.5 C.
- **Diffusion-Gemma's and Nemotron's mix** follow §6: a code survey has started (`m8/mixgn/survey.md`). Then come a new tree, CPU tests, a GPU validation, and their mix inputs.
- **Arrivals.** Poisson 1.5 and 2.0 C for the five short-workload data dirs and the three mix dirs are in `<dir>_hl/arr`, linked into `<dir>_heavy/arr` (`pois_L1x1.5cW`, `pois_L1x2cW`).

## 8. Protocol (from the experiment sheet, still valid; the full earlier sheet is `archive/2026-11-01/experiment.md`)

- **Capacity C:** FCFS on FlowServe's engine; 1,000 evaluation prompts at t = 0 (seed 1); C = the completion rate of the first 90%, 0.9 n / t_90 (`m8/short/capacity90.py`). Each job measures FCFS's capacity again on each GPU it uses (the first FCFS run with `CAP_N=1000`); within 3% of C, or the loads are named as moved.
- **Paired design:** every policy of a cell sees the same arrival times and the same prompts in the same order; request orders are seeded (0, 1, 2).
- **Warm-up:** the first 10% of the arrivals of every schedule are excluded from every metric.
- **Ratios:** FCFS / policy of the mean and the P90, with paired bootstrap 95% intervals over requests (10,000 resamples).
- **Claim rule:** a schedule shows a gain (or a loss) only if all three orders fall on the same side of 1 and every interval excludes 1; otherwise the numbers are reported without the claim.
- **SLO attainment:** the share of requests within s x their solo latency, s = 2, 5, 10 (`m8/sched/slo_ref.json`, from P0's light-load runs).
- **Quality:** GSM8K exact match on every run's GSM8K requests, within 0.03 of FCFS's on the same schedule (exceptions are named); LongBench and LongBench-Write's length score on the mix.
- **Reading rules** are written into each job's header before the job is read, with a reader written before the job runs, and are not changed afterwards. Every number names its finished job; nothing comes from a running job; the simulator is never evidence.
- **Gates before a long run:**
  - an exact engine change: texts identical one request at a time, and the t = 0 capacity;
  - an inexact change: GSM8K within 0.02 of the reference;
  - a new flag or path: a short GPU run that reaches it before a job relies on it.
