# result.md: historical sections (archive)

Moved here on 2026-10-31 (the user: "你整理一下所有的doc吧，清理掉过时的内容"): Section I.0 as of 2026-10-22, Section I.6 and Sections 0–3i (engines before the freeze of 2026-10-25). The current results are in `result.md`; the current engines in `CONFIG.md`.

## I.0 Where each model stands (2026-10-22)

| model | engine under test (final, `experiment.md` 0.3) | final-engine results | legacy results (job) |
|---|---|---|---|
| LLaDA2.0-mini (main) | FA4 paged, plans of 2 forwards, fused step, masked head, SGLang's MoE table | engine checked, C = 3.432 req/s (job 3614145); **ladder and repetitions (job 3614242): the complete method 1.30× FCFS's mean (geometric mean of the four schedules with a queue; 1.24, 1.25 with two other request orders), worst P99 ratio 0.69; Oracle 1.62**; arrival probe (PR1, job 3618878): W2's mean −10 to −12% in three request orders, P99 +5 to +6%, W1 worse; fails its rule; behind a queue gate at 2R (PR2, job 3621342): W2's mean −12 to −13%, P99 +3 to +5%, W1 untouched; passes its rule, not a better mean–P99 frontier; **guard C = 0.5–4, DWS's aging, leave-one-out (J2a, job 3621599): C = 1 on the frontier everywhere, aging no better; at R = 64 the mask vector and blend change nothing in W2 (83% of the gain is the order of admission) and 1–16% elsewhere; load sweep, R = 256 / 1024, T, engine breakdown, calibration size (J2b, job 3622842): R = 1024 −18.6% of W2's mean at the same P99 (1.83× FCFS), no gain and P99 +3–9% in W1 and Azure code; ladder at R = 1024 (J2c, job 3624350): the steps after the prompt gain 10.4% of the mean against 4.0% at R = 64 (17.9% in W2; rule m1 holds), FCFS and the Oracle unchanged; rule m2 missed by 0.004 (W1's P99 ratio 0.640 against 0.644); R = 1024 is the main configuration of ordinary inference (user, 2026-10-21); repetitions at R = 1024 (J11, job 3630919): FS 1.37 / 1.35 / 1.35× FCFS's mean in request orders 0 / 1 / 2, worst P99 0.66–0.69, m2 met in orders 1 and 2; static rungs (J12, job 3631927): the prompt vector with SRPT alone 1.325× at R = 64 and 1.328× at R = 1024 (78% and 63% of + blend's gain), the mask vector without refresh 1.414× → 1.502× (W2 1.69× → 2.10×), + blend 1.419× → 1.519×: what R = 1024 adds is the mask vector's, the block statistics add 1.1%; rule (s1) missed by 0.003, (s2) holds; NVFP4 W4A4 (KT3, job 3637594): GSM8K −0.003, capacity 1.69×; the headline on the W4A4 engine (RW2, job 3638415, tree `src_q55`): FS 1.41 / 1.36 / 1.27× FCFS's mean in orders 0 / 1 / 2 at C = 5.949 req/s (1.73× BF16's), worst P99 0.66–0.72, all rules hold (RW1, job 3637893, not valid: the BF16 experts were never freed); DWS as a whole (J14, job 3637397): FS's mean 0.7–2.7% better, (d3) fails, FS's P99 1.13–2.09× better; the short workload on the frozen engine (SL1, job 3640815; W4A4 + FP8 KV, B_f 128, C = 10.630): FS 1.10 / 1.14 / 1.18× FCFS's mean, all of it W2's (1.61×), Oracle 1.30×; at loads where requests queue: SL2 (job 3642981, pending)** | FCFS, A (3594643); A + mask vector, SJF at admission (3595039); guard C = 1, 2, B, Oracle, R = 1024 (3596096) |
| LLaDA2.1-mini | plans of 2 forwards, MoE table | engine checked, C = 4.801 req/s; mask layer 12; Figure 5 held out (job 3614145); **ladder and repetitions (job 3618276): the complete method 1.36× FCFS's mean (1.35, 1.34 with two other request orders), worst P99 ratio 0.64; Oracle 1.75; by the rung rule the mask vector does not help, the blend does (1.015); at R = 1024 (J10, job 3627172) FS 2.17× FCFS in W2 (1.82× at R = 64), rule m2 met, m1 missed by 0.45 points (4.55% against 5%); repetitions at R = 1024 (J11): 1.50 / 1.45 / 1.44× in orders 0 / 1 / 2, worst P99 0.65–0.68; the fused vocabulary step (KT6b, job 3642279) adopted: C 1.324× on the frozen engine, texts identical** | calibration, engine check, capacity 4.201 req/s without the table (3612008); no scheduling run (3613182 cancelled) |
| LLaDA2.2-mini | plans of 2 forwards, MoE table | engine checked, C = 6.728 req/s; mask layer 12; Figure 5 held out (job 3614145); **ladder and repetitions (job 3614470): the complete method 1.30× FCFS's mean (1.32, 1.27 with two other request orders), worst P99 ratio 0.67; Oracle 1.65; by the rung rule the mask vector and the blend do not help on this model; agent workload (AG2, job 3625377): the complete method loses to FCFS (FCFS / FS of the mean 0.81, 0.71, 0.60 at 0.8, 0.9, 1.0 C_A; with the prefill term 0.98, 0.97, 0.86), its step-1 estimate carries no information on agent prompts (τ 0.02 with the 614 ordinary prompts' profiles; step 2 τ 0.58); the Oracle's runs did not start; at R = 1024 (J10) FS 2.08× FCFS in W2 (1.65× at R = 64), rules m1 and m2 hold; the real agent workload (AG3a, AG3h): step 1 τ 0.09 with the agent's own data, step 2 0.62; the KV host tier lifts the agent replay from 1.83 to 5.33 rounds/s, and the asynchronous copies (AG3b, job 3628880) to 9.41 rounds/s (FCFS); on the agent replay the complete method is 22–29% slower than FCFS in the mean (with the probe 25–36%), so the rules (b2)–(b4) do not hold (`dev_guide.md` Section 10.91); repetitions at R = 1024 (J11): 1.39 / 1.43 / 1.43× in orders 0 / 1 / 2, worst P99 0.65–0.69; agent sessions (AG4, job 3632149): in a closed burst of 48 sessions any order that finishes sessions cuts the mean session time 5.6× against call-FCFS (the cache serves 97.8% of the prompt tokens against 64%), under open arrivals the orders are within −9% to +7%; our session estimate ties Continuum's prog-FCFS (+2.2%, +4.5%; rule (a3) does not hold); the per-call FS order costs 1.47–1.57× by itself; FP8 KV cache (KV8, job 3637834): GSM8K −0.007, twice the pages, 1.315× the agent capacity at R = 16; R = 32 adds nothing (RW2: 1.932 against 1.916 rounds/s; the replay is bound by prefill); the fused vocabulary step (KT6b, job 3642279) adopted: C 1.393× on the frozen engine (84.2 → 56.7 ms a forward), texts identical** | FCFS, A (3610425); guard C = 1, 2 (3611702) |
| Diffusion-Gemma 26B-A4B | continuous batching, R = 16, B_f = 8; one-pass sampler, tuned MoE table, plans of 2 forwards (gate2, job 3619912) | engine kept by gate2: C = 2.933 req/s; evaluation trace 5845 / 5845; profiles to be built in J3b′ (the gate's layer run failed); **KV as a page pool (GP1c, job 3631048): exact, same capacity, no preemption at R = 64 in 272 pages (but in W2's burst requests still wait for a slot at R = 64: 85% of the latency); our predictive admission 12–32% worse than the native one; the fixed slots' page ledger drops requests under FS-A (29 of 3,874 in W2; fixed in tree `src_q44`); standard set on the pool at R = 64 (J3c, J3d, jobs 3633575, 3634005): the complete method 1.34× FCFS's mean (1.32, 1.31 with two other request orders), worst P99 ratio 0.70; + blend 1.89×, Oracle 2.23×; by the rung rule A, the canvas vector and the blend each help (geometric means 1.462, 1.084, 1.047), the guard costs 35% of the mean for a 1.5–4.4× lower P99; held-out τ 0.431 at arrival, 0.718 at the first forward; the account holds (A → + blend 13.5% at R = 64 against 3.7% at R = 16); R = 64 against 16 for FS misses in W2 (0.959 against ≤ 0.90); the probe with keep (GPK, job 3635010): W2 −6.4% against FS, short of its rule (≤ 0.90) and within the run-to-run spread (up to 9%), keeping beats the plain probe (W2 0.837); FP8 KV cache (KV8, job 3637834): GSM8K +0.005, the same capacity, R = 128 fits in 544 FP8 pages without a preemption; NVFP4 W4A4 (KT3): GSM8K −0.005; capacity 0.81× from kernels compiled while serving, 1.23× with `src_q55`'s warm-up (RW2); the new engine (FP8 KV + W4A4, R = 128; GS0, job 3638569): GSM8K 0.957, C = 3.333 req/s at B_f = 8, held-out τ unchanged (0.431 / 0.712); its runs wait for the forward-batch sweep (BS1); the short workload on the frozen engine (R = 128, B_f 16), part 1 (SG1, job 3641545): FS 1.33× FCFS's mean in order 0, + blend 1.84×, Oracle 2.14×, the guard's mean cost 28.6%** | FCFS, A (3610582); guard C = 1, 2 (3611702) |
| Nemotron-Labs-Diffusion-14B | block-synchronous plans with FA4's paged KV, R = 1024, B_f = 32, prefill token budget; no decode-step kernel (step profile: 4.2% of the plans' time, rule 10%) | evaluation split complete (5845), mask layer 18, Figure 5 held out (job 3614145); gate2: C = 0.526 req/s with paged KV, plans of T forwards rejected (KV-page bug; fixed in `src_q50`: plans of 2 complete every request, 1.29× the block loop in KT1's bursts, job 3637338); **standard set at R = 1024 (J8, job 3628257): FS 1.16× FCFS's mean (1.25, 1.13 with two other request orders), worst P99 ratio 0.86; Oracle 1.30; by the rung rule A does not help, the mask vector and the blend do** | FCFS, A, A + guard C = 1 (3613371) |
| I-DLM-8B / 32B | not evaluated (user, 2026-10-19) | — | I-DLM-32B capacity 0.139 req/s at R = 8 (3612456) |

*Under test (2026-10-21): J2c (job 3624350) is done: on LLaDA2.0-mini's final engine a large resident limit lets the mask vector and the blend pay (Section I.1), and R = 1024 is the main configuration of ordinary inference (user, 2026-10-21: after admission a request is re-ordered with its first forward and its blocks, i.e. with more information; where the memory caps R at 16 or 64, the probe). J10 (job 3627172, pending behind AG2) runs the same ladder at R = 1024 for LLaDA2.2 and 2.1, and J8 (chained after it) Nemotron's standard set at R = 1024 (`CLAUDE.md`, Method). The arrival probe's second check, PR2 (job 3621342), passes its rule with a queue gate at 2R; it does not move the guard's mean–P99 frontier at FS's own P99, and at its own P99 (5% higher) it has 0.914 of FS's mean on J2a's frontier (Section I.1). The agent workload on LLaDA2.2: AG2 (job 3625377) is done: the complete method loses to FCFS there, its admission estimate being blind on agent prompts (Section I.3); the agent's own calibration data (user, 2026-10-21) and the Oracle's bound are open.*


## I.6 Across models: the resident limit, work and quality, who pays, transfer, forward passes as cost (2026-10-22; external review, `dev_guide.md` Sections 10.88–10.89)

**The resident limit decides which estimate pays** (the paper's Table `tab:resident`). FCFS at R = 64 / policy of the mean; W2 alone (the one schedule whose requests wait for a slot at R = 64), and the geometric mean of W1, Azure code and Poisson 1.0; Nemotron at R = 1024 only (against FCFS at R = 1024):

| | L2.0 R=64 | L2.0 1024 | L2.1 64 | L2.1 1024 | L2.2 64 | L2.2 1024 | Nemotron 1024 |
|---|---|---|---|---|---|---|---|
| W2: FCFS | 1.00 | 0.97 | 1.00 | 0.98 | 1.00 | 0.99 | 1.00 |
| W2: A | 1.65 | 1.79 | 2.04 | 2.23 | 1.87 | 2.07 | 1.44 |
| W2: + mask vector | 1.68 | **2.11** | 2.06 | **2.57** | 1.90 | **2.44** | 1.52 |
| W2: + blend | 1.70 | 2.12 | 2.10 | 2.55 | 1.94 | 2.43 | 1.62 |
| W2: FS | 1.49 | **1.83** | 1.82 | **2.17** | 1.65 | **2.08** | 1.50 |
| W2: Oracle | 2.47 | 2.49 | 3.11 | – | 2.88 | – | 1.79 |
| others: FCFS | 1.00 | 1.00 | 1.00 | 0.97 | 1.00 | 1.04 | 1.00 |
| others: A | 1.28 | 1.26 | 1.35 | 1.34 | 1.27 | 1.29 | 1.03 |
| others: + mask vector | 1.33 | 1.32 | 1.35 | 1.35 | 1.27 | 1.32 | 1.16 |
| others: + blend | 1.34 | 1.36 | 1.34 | 1.36 | 1.29 | 1.31 | 1.14 |
| others: FS | 1.24 | 1.22 | 1.24 | 1.28 | 1.20 | 1.26 | 1.07 |
| others: Oracle | 1.41 | 1.41 | 1.44 | – | 1.37 | – | 1.17 |
| A / + blend, all four | 1.04 | **1.10** | 1.01 | **1.05** | 1.02 | **1.05** | 1.11 |

Jobs: J1 3614242, J2c 3624350, J7 3618276, J6 3614470, J10 3627172, J8 3628257. At R = 1024 the mask vector lowers A's mean by 8.0%, 3.8%, 5.6%, 10.3% (L2.0, L2.1, L2.2, Nemotron; four queued schedules), the blend by +2.2%, +0.8%, −0.2%, +0.3%.

**The static rungs on LLaDA2.0-mini (J12, job 3631927; Section I.1, `dev_guide.md` Section 10.102).** Rungs whose estimate is fixed at admission do not change with R: in W2 the prompt vector with SRPT and no refresh is 1.60 at R = 64, 256 and 1024, the Oracle 2.47–2.49; the mask vector without refresh is 1.69 → 2.02 → 2.10. Over the four schedules, of the logarithmic gain from FCFS to + blend the prompt vector gives 80% / 69%, the mask vector 19% / 29%, the block statistics 1% / 3% (R = 64 / 1024).

**Work and quality** (204 policy runs paired with FCFS; `m7/work_quality.py`): on the LLaDA models a policy's run has 0.985–1.010 of FCFS's output tokens and 0.985–1.012 of its row-forward passes while 19–74% of the texts are identical; GSM8K does not differ for any policy (FS: 711 FCFS-only against 666 FS-only correct, McNemar p = 0.24, −0.11 points, 95% CI −0.28 to +0.06).

**Who pays** (`m7/tail_groups.py`): under FS the smaller four fifths of the requests (by their forward passes) are faster than under FCFS in every case, the largest fifth 2–37% slower, the largest 5% take 1.02–1.56× FCFS's latency (no guard up to 1.89×, Oracle up to 2.5×); the largest wait beyond the service time is 1.05–1.72× FCFS's (no guard 1.79–8.58×). Guard frontier: C = 1 on it in every schedule, DWS's aging near it in W2 and Azure code and dominated in W1 and Poisson 1.0, no C reaches FCFS's P99 in W1 (J2a, `m7/frontier/guard_frontier.pdf`).

**Transfer** (`m7/lodo_tau.py`, LLaDA2.0-mini): every request estimated without its own dataset: τ arrival 0.34 → 0.14, first forward 0.62 → 0.53, blend after 1/3/6 blocks 0.54/0.57/0.58 → 0.41/0.43/0.41; the mask vector transfers except to code (BigCodeBench 0.32 → 0.12). Near duplicates: 153 evaluation prompts (nearly all LMSYS) repeat a calibration prompt or reach word-5-gram Jaccard ≥ 0.5; without them the prompt vector's τ falls 0.338 → 0.317, the later stages move by at most 0.011.

**A DWS-style trained predictor, offline** (`m7/dws_train.py`, `m7/dws_compare.py`; MiniLM embedding of the prompt + ridge / MLP / end-to-end fine-tuning on log F): at admission τ 0.350 / 0.371 / 0.418 trained on the 614 calibration traces (FlowServe's prompt vector 0.338, mask vector 0.618), 0.414 / 0.462 / (fine-tuning not run: login node memory) on 2,614 (FlowServe with the same 2,614: 0.384, 0.661); after 1 / 3 / 6 blocks the best trained estimate less the forwards spent 0.33 / 0.22 / 0.15 (S1) and 0.37 / 0.25 / 0.15 (S2) against the blend's 0.54 / 0.57 / 0.58 and 0.59 / 0.60 / 0.61.

**Forward passes as cost** (`m7/nfw_cost.py`): Kendall τ between a request's forward passes and its GPU time (Σ ms/rows): 0.79 (LLaDA2.0-mini), 0.84 (LLaDA2.2), 0.96 (Nemotron), 0.70 (LLaDA2.2 agent rounds); ordinary requests' cost per pass follows the occupancy (R² 0.83–0.84), not the context; agent rounds' follows the context (elasticity 0.65); the policy's context price raises the agents' τ to 0.83, a price fitted on decode passes (12.3 + 1.10 ms per 1k tokens) to 0.93.

# Part II. History in the order measured (Sections 0–6 as written at the time)

*The introduction as it stood before Part I was added:* Train-free request scheduling for a diffusion LLM server (LLaDA2.0-mini, block length 64, one RTX PRO 6000). This file collects the results measured **on the real engine**, and says so wherever a number comes from the simulator instead; the design, the simulator studies and every detail are in [`dev_guide.md`](dev_guide.md) (Section 10), the prior art per mechanism in [`dev_note.md`](dev_note.md), the current state in [`status.md`](status.md). Last update: 2026-10-15 (Section 3d, a GH200).

**Read Section 0 first**: the method as it stands (estimate, order, starvation guard) and every result that belongs to it. Sections 1–3b are the history in the order it was measured, on earlier engines; Section 3c is the engine run behind Section 0. Sections 2 and 3 were measured before the native scheduler change `decode_with_prefill`; with it every policy, FCFS included, is 12–45% faster in the mean, and FCFS with the flag is the baseline from here on. Sections 2 and 3 have not been rerun with it.

## 0. The method with its starvation guard on the engine of 2026-10-13 (C = 2.870 req/s; historical, kept for its evidence; Part I is current)

**Status of the numbers in this section (2026-10-13, 16:30).** *Measured on the engine:* the capacity and the output checks (GPU job 3594567); FCFS against A without a guard on six arrival schedules (GPU job 3594643); A with the mask vector, and SJF at admission, on the same schedules (GPU job 3595039). *Simulator only:* everything about the guard, R = 1024, B and the Oracle on this engine; the simulator is `tools/sched/sim_online.py` with the forward costs fitted to job 3594643 (its twelve means are reproduced within −2 to +5%; the twelve cells of job 3595039, predicted before they ran, within +0.4 to +6.0%). **The engine runs of the guard, R = 1024, B and the Oracle are submitted and cannot start: the GPU partition was closed to the user's group on 2026-10-13 (Section 0.7).**

### 0.1 In one paragraph

A diffusion LLM denoises a 64-token block in 1 to 64 forwards and a request is a sequence of blocks, so requests differ in work by two orders of magnitude and the work is not known at arrival. The method (1) estimates the remaining work of every request from prompts the serving model has already run, by retrieval and counting, without training; (2) gives the rows of each forward to the requests with the least estimated remaining work (policy **A**, preemptive SRPT on the estimate); (3) bounds how far a request can be overtaken with a **Boost** rule whose time scale is the present queue (the guard, `--policy-boost 1`). On the engine A's mean latency is 1.67 / 1.49 / 1.32× better than FCFS's in three bursty schedules (1.72 / 1.58 / 1.39× when the estimate is refreshed from the request's first denoising step) and its P99 is 0.59 / 0.41 / 0.67× of FCFS's (worse). In the simulator the guard brings the P99 to 0.91 / 0.80 / 0.82× and keeps 1.45 / 1.28 / 1.25× of the mean (averages over six request orders); the guard has not run on the engine.

### 0.2 What the scheduler decides, and the engine below it

- **The unit of work is one denoising forward of one request** ("step"). A block is finished when all 64 positions are committed (threshold decoder, confidence 0.95); a request ends with an end-of-sequence block or at the length limit. The 5845 evaluation requests need 234 forwards on average in 6.3 blocks (median 147; 1st to 99th percentile 5 to 912; coefficient of variation 0.99).
- **A forward runs up to B_f = 32 requests** (rows), one block position range each; it takes 44 ms with 32 rows and 9 ms with one, so with a full batch one forward of one request costs about 1.4 ms of the server's time. **R requests may hold KV memory at a time** (resident limit; 64 unless stated); the others wait without having run.
- **A scheduling round is a plan of T = 2 forwards** (`--decode-plan-forwards 2`): every two forwards the native scheduler picks the rows again, so a request can be paused inside a block and a freed row is handed on at once. A plan costs 1.8 ms on the host. New requests' prefills share a forward with running decodes (`--scheduler-decode-with-prefill`). The decode step reads the logits once in a fused kernel (`--decode-fused-step`). FCFS capacity of this engine: 2.87 req/s (block-synchronous engine: 2.03); outputs identical to the block-synchronous engine one request at a time (Section 3b).
- **The scheduler's two decisions**: which waiting requests enter the resident set when a slot is free, and which residents get the 32 rows of the next plan. Both follow one number per request, its priority (lower first, ties by arrival), which the request policy sends to the native scheduler. FCFS sends nothing.

### 0.3 The estimate of the remaining work (train-free)

The data are 614 calibration prompts that were run once on the serving model with a trace (steps of every block, per-step statistics); the 5845 evaluation prompts are held out. Nothing is fitted by gradient descent; the estimate is a mean over neighbours.

1. **At admission, no forward** (`PromptNeighbors`). The prompt's vector is the mean of its rows of the model's token-embedding table, centred, with the top two principal directions of the calibration vectors removed. The 20 calibration prompts with the highest cosine similarity give the estimate: the mean of their total forwards.
2. **After the request's first forward, optional** (`--policy-mask-profile`; "mask vector"). The first denoising forward of a request is part of serving it; its layer-12 hidden states averaged over the mask positions are a second vector, and a second neighbour model fitted on the calibration prompts' mask vectors replaces the admission estimate from then on. No extra forward is run. On the GPU (job 3595039): outputs unchanged, capacity unchanged (2.864 against 2.858 req/s), and the vectors read while serving match the calibration trace's (cosine: median 0.9995, minimum 0.9858 over 20,298 requests).
3. **After every finished block** (`NeighborModel`). The request's state is the block that just ended: its forwards, the mean forwards of its blocks so far, the minimum and mean confidence, the largest number of positions committed in one forward, the end-of-sequence probability mass (maximum over the block's forwards, and the maximum single value), the entropy (mean and maximum), the logarithm of the prompt length, and the logarithm of the admission estimate. Each feature is replaced by its rank among the calibration states with the same number of finished blocks; the 20 nearest of them in L1 distance give the estimate: the mean of their remaining forwards.
4. **Inside a block** the estimate is the last one minus the forwards spent since, not below 1.

How good it is: rank correlation with the true total (Kendall τ) 0.34 at admission and 0.62–0.69 with the mask vector (Section 5); on the engine's own logs 0.33 at admission, 0.62 when the mask vector arrives, and 0.38 → 0.55 from the first to the sixth finished block (0.46 → 0.57 with the mask vector). Giving A the true total at admission and its own estimates afterwards reaches the Oracle within 4% in the simulator (66.0 against 63.8 s in the heavy burst, where A has 100.4 s): what is missing is the estimate before the first block.

### 0.4 The order without a guard: policy A

Priority = the estimate of Section 0.3 (`--request-policy srpt`). A request with less estimated work left runs first, is admitted first, and a request can lose its row at any plan to a newcomer with less. This is SRPT on an estimate. It minimises the mean and has no bound on how long a long request waits: every shorter arrival passes it.

### 0.5 The guard: Boost with γ from the work in the system (`--policy-boost C`, default 1)

**Rule.** A request is ranked by its *boosted arrival time*

    key = arrival − b(s),      b(s) = ln(1 / (1 − e^(−γ s))) / γ,

where s is its estimated remaining work in seconds of the whole server (estimated forwards × 1.4 ms) and smaller keys run first. This is Boost of Yu and Scully (arXiv 2404.08826), which is tail-optimal for one server with light-tailed job sizes; UniBoost (arXiv 2606.18431) uses it for LLM serving without a predictor. b is large for a short request and near zero for a long one: the rule is FCFS in which short requests are treated as if they had arrived earlier.

**The one constant.** γ is an inverse time: for requests with little work compared with 1 / γ, a later request j passes an earlier request i exactly when

    s_i / s_j > e^(γ × (arrival_j − arrival_i)),

so a request that has been waiting for a time t can be passed only by requests that are e^(γ t) times shorter. γ → ∞ is arrival order, γ → 0 is A.

**γ from the queue.** The guard sets

    γ(t) = C / (W(t) + 1 s),      W(t) = 1.4 ms × Σ estimated remaining forwards of all requests in the system,

W(t) being the time the server needs to work off what it holds, which is the wait a request arriving now would have under FCFS. With C = 1 and a queue that stays as long, a request that has waited one queue length can be passed only by requests e ≈ 2.7 times shorter, after two queue lengths 7.4 times, after three 20 times. The true work of requests spans two orders of magnitude and the estimates at admission about one (a factor of 13 between the smallest and the largest among 300 calibration prompts), so a request that has waited two to three queue lengths is passed by no newcomer. When the queue is short the order is arrival order; when it is long, short requests may pass over a correspondingly longer time. C has no unit: C = 1 is the reference's γ (the decay rate of FCFS's waiting-time tail, which in heavy traffic is one over the mean wait) read off the present queue; C = 2 protects more, C = 0.5 less.

*Example* (C = 1). The boost of a request with 30, 300 and 1500 estimated forwards left, and how much later a shorter request may arrive and still run before a request with 300 forwards left:

| work in the system W | γ | boost, 30 forwards | 300 forwards | 1500 forwards | a request half as long (150) passes it if it arrives within | a request ten times shorter (30) within |
|---|---|---|---|---|---|---|
| 10 s | 0.0909 /s | 61 s | 36 s | 19 s | 8 s | 25 s |
| 100 s | 0.0099 /s | 786 s | 554 s | 392 s | 70 s | 232 s |
| 400 s | 0.0025 /s | 3675 s | 2752 s | 2107 s | 278 s | 923 s |
| B, whatever the queue | 0.0035 /s | 2521 s | 1864 s | 1405 s | 198 s | 658 s |

A window longer than the queue means that the shorter request always runs first; a window shorter than the queue means that the longer one is protected. With 100 s of work queued a request is passed by one half its size only if that arrived within 70 s of it, and by one a tenth of its size within 232 s. B has the windows of a queue of about 285 s whatever the queue is.

**Why not a fixed rate.** DWS's aging (policy **B**: priority × 0.9 per 30 s of sojourn) is this rule with the constant γ = ln(1 / 0.9) / 30 s = 0.0035 /s: the two orders are identical whenever γ s ≪ 1, which holds for every request here (a unit test checks it). A constant suits one queue length. In the simulator B holds the P99 at 0.86× of FCFS's in the heavy burst, where requests wait minutes, and at 0.57× in BurstGPT W1, where they wait tens of seconds (Section 0.6, second table).

**What the engine does** (`scheduling/policy.py`, no native change). The key is sent as the request's priority. W is read once per second and all keys are sent again then (0.08 ms for 300 requests in Python plus about 1.3 µs per message); a request whose estimate changes in between (a finished block, the mask vector) gets its new key at once with the γ in force. Options: `--policy-boost C`, `--policy-boost gamma=G` for a fixed γ, `--policy-boost-step-ms` (1.4). For A and the Oracle; it replaces `--policy-aging`.

**What it cannot do.** It is a trade, not a gain: any guard of this family lies on one line between A and FCFS when the estimate is the same (dev_guide 10.31), and with the true remaining work in place of the estimate the line is 5–37% better. The reference's theorem (one server, Poisson arrivals, known sizes, a constant γ) does not cover a batch server, an estimate, or a γ that follows the queue.

### 0.6 Results

**Engine: A against FCFS, no guard** (GPU job 3594643; FA4, plans of 2 forwards, fused step, R = 64; arrival rate = load × 2.870 req/s; one run per cell; mean / P50 / P90 / P99 in seconds; details in Section 3c):

| schedule | FCFS | A | FCFS / A: mean / P50 / P90 / P99 | TTFB P90 (s), FCFS → A | per-token mean (ms), FCFS → A |
|---|---|---|---|---|---|
| BurstGPT W2 0.5 (a burst of minutes) | 167.6 / 151.9 / 375.4 / 429.7 | 100.1 / 9.0 / 408.4 / 727.6 | **1.67** / 16.90 / 0.92 / 0.59 | 367.9 → 372.7 | 3631 → 1718 |
| BurstGPT W1 0.9 | 26.8 / 20.3 / 59.8 / 87.3 | 18.0 / 7.1 / 35.4 / 213.1 | **1.49** / 2.84 / 1.69 / 0.41 | 51.6 → 3.0 | 421 → 98 |
| Azure code W1 0.5 | 19.7 / 15.7 / 42.8 / 67.8 | 14.9 / 7.2 / 36.8 / 101.9 | **1.32** / 2.19 / 1.16 / 0.67 | 30.8 → 8.4 | 285 → 105 |
| Poisson 0.9 | 9.8 / 6.4 / 26.0 / 40.5 | 10.0 / 6.3 / 27.6 / 41.7 | 0.98 / 1.03 / 0.94 / 0.97 | 2.3 → 1.8 | 50 → 46 |
| Poisson 0.95 | 10.8 / 7.3 / 27.7 / 42.0 | 10.6 / 6.5 / 28.1 / 47.2 | 1.02 / 1.13 / 0.99 / 0.89 | 4.3 → 1.9 | 63 → 48 |
| Poisson 1.0 | 14.4 / 11.6 / 32.4 / 50.1 | 12.4 / 6.6 / 31.2 / 92.4 | 1.16 / 1.78 / 1.04 / 0.54 | 13.9 → 1.9 | 137 → 56 |

The capacity is the same with the policy (FCFS 2.862, A 2.858 req/s); GSM8K accuracy is 0.910–0.933 under FCFS and 0.912–0.930 under A. Where requests queue, A improves the mean by a third to two thirds and the median several times; its P99 is 1.5 to 2.4 times FCFS's. Poisson arrivals below the capacity leave nothing to schedule on this engine.

**Engine: the estimate refreshed by the mask vector, and the non-preemptive baseline** (GPU job 3595039; the same engine and schedules; one run per cell; FCFS and A are the rows of the table above):

| schedule | A + mask vector, R = 64: mean / P50 / P90 / P99 (s) | FCFS / policy | SJF at admission, our estimate, R = 32 | FCFS / policy | TTFB P90 (s): A / + vector / SJF | per-token mean (ms): A / + vector / SJF |
|---|---|---|---|---|---|---|
| BurstGPT W2 0.5 | 97.4 / 8.9 / 400.3 / 726.5 | **1.72** / 17.02 / 0.94 / 0.59 | 105.5 / 9.7 / 421.2 / 736.2 | 1.59 / 15.72 / 0.89 / 0.58 | 372.7 / 381.9 / 408.1 | 1718 / 1668 / 1905 |
| BurstGPT W1 0.9 | 16.9 / 7.0 / 34.6 / 170.1 | **1.58** / 2.88 / 1.73 / 0.51 | 18.9 / 7.7 / 35.9 / 252.5 | 1.42 / 2.64 / 1.67 / 0.35 | 3.0 / 4.4 / 9.1 | 98 / 83 / 201 |
| Azure code W1 0.5 | 14.2 / 7.1 / 34.9 / 99.3 | **1.39** / 2.22 / 1.23 / 0.68 | 16.0 / 8.4 / 37.6 / 100.3 | 1.23 / 1.86 / 1.14 / 0.68 | 8.4 / 10.7 / 21.5 | 105 / 76 / 181 |
| Poisson 0.9 | 10.1 / 6.3 / 27.6 / 43.5 | 0.97 / 1.02 / 0.94 / 0.93 | 10.0 / 6.4 / 27.1 / 41.1 | 0.98 / 1.00 / 0.96 / 0.98 | 1.8 / 1.9 / 2.1 | 46 / 46 / 50 |
| Poisson 0.95 | 10.5 / 6.4 / 28.7 / 47.3 | 1.03 / 1.14 / 0.96 / 0.89 | 10.8 / 6.9 / 29.1 / 44.2 | 1.00 / 1.06 / 0.95 / 0.95 | 1.9 / 2.0 / 3.0 | 48 / 48 / 63 |
| Poisson 1.0 | 12.2 / 6.5 / 31.6 / 72.8 | 1.18 / 1.78 / 1.03 / 0.69 | 12.8 / 7.1 / 32.7 / 72.9 | 1.12 / 1.64 / 0.99 / 0.69 | 1.9 / 2.1 / 4.4 | 56 / 53 / 85 |

- **The mask vector takes 3–6% off A's mean where requests queue** (100.1 → 97.4 s, 18.0 → 16.9 s, 14.9 → 14.2 s; the simulator had predicted −4.5 / −5.8 / −5.4% before the run) and costs no throughput (2.864 against 2.858 req/s). The texts one request at a time are identical to the reference (60 / 60). It does not protect the tail (P99 727 / 170 / 99 s; A: 728 / 213 / 102 s).
- **Preempting at block boundaries is worth 5–7% of the mean over the same estimate used once at admission** (SJF at admission is the reference paper's discipline with our estimate, without its aging); in BurstGPT W1 and on Azure code it also halves the per-token latency (98 and 105 ms against 201 and 181 ms) and cuts the time to the first block to a third and two fifths (TTFB P90 3.0 and 8.4 s against 9.1 and 21.5 s); in the heavy burst both are 9–10% lower. With the mask vector, which a scheduler that never preempts cannot use, the distance is 8–12%.
- GSM8K accuracy: 0.911–0.933 with the mask vector, 0.911–0.928 for SJF at admission (FCFS 0.910–0.933).

**Engine: the guard, B, the Oracle and R = 1024** (GPU job 3596096, read on 2026-10-18; the same engine and schedules; one run per cell; FCFS / policy for the mean and the P99, then the policy's TTFB P90 in seconds; dev_guide 10.44):

| policy | BurstGPT W2 0.5 | BurstGPT W1 0.9 | Azure code W1 0.5 | Poisson 1.0 |
|---|---|---|---|---|
| FCFS: mean / P99 / TTFB P90 (s) | 167.6 / 430 / 367.9 | 26.8 / 87 / 51.6 | 19.7 / 68 / 30.8 | 14.4 / 50 / 13.8 |
| A, R = 64 (job 3594643) | 1.67 / 0.59 / 372.7 | 1.49 / 0.41 / 3.0 | 1.32 / 0.67 / 8.4 | 1.16 / 0.54 / 1.9 |
| A + mask vector, R = 64 (job 3595039) | 1.72 / 0.59 / 381.9 | 1.58 / 0.51 / 4.4 | 1.39 / 0.68 / 10.7 | 1.18 / 0.69 / 2.1 |
| **A + Boost, C = 1**, R = 64 | **1.46 / 0.90** / 366.2 | **1.25 / 0.78** / 27.2 | **1.25 / 0.81** / 16.4 | **1.08 / 0.85** / 9.5 |
| A + Boost, C = 2, R = 64 | 1.27 / 0.94 / 346.4 | 1.09 / 0.86 / 39.3 | 1.15 / 0.91 / 23.4 | 1.06 / 0.93 / 11.9 |
| A + mask vector + Boost, C = 1, R = 64 | 1.48 / 0.90 / 374.1 | 1.28 / 0.74 / 33.8 | 1.30 / 0.81 / 18.6 | 1.16 / 0.85 / 8.8 |
| B (aging ×0.9 per 30 s), R = 64 | 1.48 / 0.84 / 345.9 | 1.40 / 0.55 / 4.0 | 1.32 / 0.72 / 8.8 | 1.20 / 0.67 / 2.0 |
| A, R = 1024 | 1.81 / 0.58 / 136.8 | 1.49 / 0.37 / 2.0 | 1.34 / 0.62 / 4.7 | 1.14 / 0.53 / 2.0 |
| A + mask vector, R = 1024 | **2.13** / 0.60 / 253.9 | 1.62 / 0.50 / 2.4 | 1.39 / 0.62 / 7.8 | 1.19 / 0.73 / 2.1 |
| **A + mask vector + Boost, C = 1, R = 1024** | **1.81 / 0.92** / 336.9 | 1.31 / 0.71 / 31.2 | 1.31 / 0.79 / 17.3 | 1.08 / 0.78 / 12.9 |
| Oracle (true remaining work), R = 64 | 2.52 / 0.62 / 259.0 | 1.74 / 0.50 / 3.2 | 1.47 / 0.72 / 8.3 | 1.22 / 0.76 / 2.0 |

- **The guard holds the P99 at 0.78–0.90× of FCFS's on the engine**, where A has 0.41–0.67×, for 1.46 / 1.25 / 1.25 / 1.08× of the mean. The simulator had predicted 112.6 / 20.3 / 15.7 / 12.3 s and 474 / 105 / 82 / 55 s; the engine gave 114.8 / 21.4 / 15.8 / 13.3 s and 480 / 112 / 84 / 59 s.
- **Against B at the same resident limit, the guard protects the tail better in every bursty schedule** (P99 0.90 / 0.78 / 0.81 against 0.84 / 0.55 / 0.72), and B keeps more of the mean in BurstGPT W1 (1.40 against 1.25×). In the heavy burst the two are level in the mean (1.46 and 1.48×). Over the four schedules with a queue the geometric mean of the mean ratios is 1.399 for A (worst P99 0.41×), 1.347 for B (0.55×), 1.252 for the guard at C = 1 (0.78×) and 1.140 at C = 2 (0.86×): a frontier, and by the reading rule of dev_guide 6.8 (within 5% of B's mean) no default is claimed. The guard with the mask vector has 1.301 at 0.74×.
- **Share of the Oracle's gain in the mean** (BurstGPT W2, W1, Azure code): A at R = 64 67 / 77 / 76%; with the mask vector 69 / 87 / 88%; A at R = 1024 74 / 78 / 79%; **with the mask vector at R = 1024 88 / 90 / 88%**. The simulator had predicted a median of 73%, 83%, 75% and 88% over 18 schedules (dev_guide 10.36).
- **The full configuration** (mask vector, R = 1024, guard at C = 1) has, in the heavy burst, a better mean and a better P99 than A at R = 64: 92.4 s and 469 s against 100.1 s and 728 s (FCFS: 167.6 s and 430 s). The simulator had predicted 91.5 s and 465 s.
- **The price of the guard is the time to the first block**: its TTFB P90 is 27.2 s in BurstGPT W1 and 16.4 s on Azure code, against A's 3.0 and 8.4 s and FCFS's 51.6 and 30.8 s. V3 (first block first in the guard's order) addresses this and has not run on a GPU (E9).
- No policy costs throughput: capacity at t = 0 is 2.862 req/s with the guard, 2.852 with B and 2.859 with the Oracle (FCFS 2.862). GSM8K accuracy is 0.908–0.933 in every run, and `fused_exact_overflow` is 0.
- The engine's mean was −0.4 to +11.9% above the simulator's over the 48 cells of this job. The largest gaps are under Poisson 1.0 (up to +11.9%) and in BurstGPT W1 (+4.7 to +9.4%); in BurstGPT W2 and on Azure code they are −0.4 to +4.2%.

**Checked on engine data without running the guard** (jobs 3594643, 3595039; dev_guide 10.32): the guard's conversion of 1.4 ms per forward of one request is 1.45 ms on the engine when the batch is full; the work in the system that the guard would read, W(t), is within about 10% of the true work while a queue stands (estimated / true, 5th–95th percentile 0.90–1.09 over the three bursty schedules and both estimates), although single estimates are far off; the γ it would have used ranges from 0.0024 /s in the heavy burst to 0.10 /s under Poisson arrivals (DWS's fixed aging: 0.0035 /s). The simulator, on the 24 engine cells: mean within −2 to +6%, P99 within −3 to +17%, the ratio of a policy's P99 to FCFS's within 0.04 in the bursty schedules.

**Simulator: the guard over six request orders** (R = 64; the same arrival times, six permutations of which request arrives when; FCFS / policy, average ± standard deviation; CPU jobs 3595682, 3595902, 3596107, `m3/bursty_engine/replay_c287_boostw_seeds/SEEDS_GUARD.md`):

| schedule | | A, no guard | B (aging ×0.9 per 30 s) | **Boost, C = 1** | Boost, C = 2 | Boost, C = 1, with the mask vector |
|---|---|---|---|---|---|---|
| BurstGPT W2 0.5 | mean | 1.64 ± 0.03 | 1.47 ± 0.02 | **1.45 ± 0.02** | 1.29 ± 0.01 | 1.49 ± 0.02 |
| | P99 | 0.60 ± 0.01 | 0.86 ± 0.02 | **0.91 ± 0.01** | 0.97 ± 0.01 | 0.92 ± 0.01 |
| BurstGPT W1 0.9 | mean | 1.53 ± 0.06 | 1.46 ± 0.04 | **1.28 ± 0.02** | 1.14 ± 0.01 | 1.35 ± 0.02 |
| | P99 | 0.32 ± 0.05 | 0.57 ± 0.02 | **0.80 ± 0.01** | 0.89 ± 0.01 | 0.78 ± 0.01 |
| Azure code W1 0.5 | mean | 1.31 ± 0.02 | 1.31 ± 0.01 | **1.25 ± 0.01** | 1.16 ± 0.00 | 1.31 ± 0.01 |
| | P99 | 0.63 ± 0.02 | 0.69 ± 0.01 | **0.82 ± 0.03** | 0.91 ± 0.03 | 0.82 ± 0.03 |
| Poisson 1.0 | mean | 1.12 ± 0.07 | 1.11 ± 0.06 | **1.08 ± 0.04** | 1.05 ± 0.02 | 1.11 ± 0.05 |
| | P99 | 0.80 ± 0.14 | 0.78 ± 0.12 | **0.90 ± 0.04** | 0.95 ± 0.03 | 0.89 ± 0.05 |
| worst P99 of the four, per request order | | 0.32 ± 0.05 (0.27–0.41) | 0.57 ± 0.02 (0.54–0.60) | **0.80 ± 0.01 (0.78–0.82)** | 0.89 ± 0.02 (0.87–0.91) | 0.78 ± 0.01 (0.76–0.81) |

Poisson 0.9 and 0.95: every policy has 1.01–1.03× of the mean and a P99 of 0.93–0.98×, with or without a guard.

- **With C = 1 the P99 is at least 0.78× of FCFS's in every schedule and request order** (A: 0.27–0.41×, B: 0.54–0.60× in the worst schedule), for 1.45 / 1.28 / 1.25 / 1.08× of the mean (A: 1.64 / 1.53 / 1.31 / 1.12×).
- **The guard also removes the dependence on the draw**: the standard deviation of A's P99 ratio over the request orders is 0.05 in BurstGPT W1 and 0.14 under Poisson arrivals; with the guard 0.01 and 0.04.
- **On 28 more arrival schedules** (dev_guide 10.33, CPU job 3598403, request order 0). These are other windows and loads of the same traces: 8 BurstGPT windows at 0.5, 0.7 and 0.9 C, and 7 Azure code and conv windows.
  - *Where a tail exists:* 16 of the 30 schedules have one (A's P99 < 0.9× of FCFS's); there, C = 1 holds the P99 at 0.79–0.98× of FCFS's, median 0.83×. A is at 0.27–0.89× and B at 0.49–0.95×. The geometric mean of the mean ratios is 1.245× (A 1.387×, B 1.318×).
  - *As one setting:* the rule with γ from the queue keeps 1.29 / 1.24 / 1.14× of the mean at a worst P99 of 0.7 / 0.8 / 0.9×, against 1.22 / 1.16 / 1.09× for a fixed γ.
  - *Where there is no tail:* in the other 14 schedules no setting changes much (mean 1.00–1.08×, P99 0.83–1.00×; C = 1: 0.92–1.00×).
  - *The price:* the time to the first block. C = 1's TTFB P90 is 0.28–1.03× of FCFS's, against A's 0.06–1.00×.
- **The engine reads the work in the system once per second, the simulator at every plan; this changes nothing** (dev_guide 10.34, CPU job 3598448). On 34 schedules the mean moves by at most 0.8% and the P99 by at most 1.5%.
- **The guard's time to the first block can be halved** (dev_guide 10.35, CPU jobs 3598478 and 3598484; simulator only; the variant was designed after a first variant had failed).
  - *What works:* a request's first block runs before the started residents, while admission and the order among new requests stay the guard's. Over the 18 schedules with a tail problem, the median TTFB P90 falls from 0.65 to 0.34 of FCFS's (with the mask vector 0.69 → 0.32) at the same mean (+0.6% / −1.5%) and P99 (worst −0.01). BurstGPT W1: 25.1 → 14.8 s.
  - *What does not:* first block first in arrival order also admits in arrival order and gives up 10% of the mean.
- **Where A loses to the Oracle on this engine** (dev_guide 10.36, CPU job 3598497; simulator only; 18 schedules).
  - *R = 64:* A reaches 73% of the Oracle's gain, 83% with the mask vector (median). In the heavy bursts the admission estimate decides: the true total at admission closes 94–99% of the gap, the true remaining work after the first block 11–24%.
  - *R = 1024:* A reaches 75%, 88% with the vector (84–89% in the heaviest bursts), and the estimates after the first block decide.
- **B is the right rate for one schedule**: in the heavy burst it is close to C = 1 (1.47× at 0.86× against 1.45× at 0.91×); in BurstGPT W1 it keeps more of the mean and leaves the P99 at 0.57×.
- **As one setting for all four schedules** (seed 0; the geometric mean of the four mean ratios at a given worst P99): 1.36 / 1.33 / 1.26 / 1.17 at a worst P99 of 0.6 / 0.7 / 0.8 / 0.9× for the rule with γ from the queue, against 1.32 / 1.27 / 1.19 / 1.10 for a fixed γ and 1.32 / 1.27 / 1.21 / — for multiplicative aging: 3–6% more of the mean at the same protection. A fixed γ chosen for each schedule separately is 1–4% better than the rule in BurstGPT W1 and on Azure code and 2–10% worse in the heavy burst.
- **The better estimate adds to it**: with the mask vector about the same protection (P99 0.92 / 0.78 / 0.82 / 0.89×) costs less of the mean (1.49 / 1.35 / 1.31 / 1.11× instead of 1.45 / 1.28 / 1.25 / 1.08×).

**Simulator: absolute values, request order 0** (mean / P99 / TTFB P90 in seconds; the first three rows have engine runs, the others are estimates for runs that have not started):

| policy | R | BurstGPT W2 0.5 | BurstGPT W1 0.9 | Azure code W1 0.5 | Poisson 1.0 |
|---|---|---|---|---|---|
| FCFS (engine: mean 167.6 / 26.8 / 19.7 / 14.4) | 64 | 165.5 / 426 / 364 | 25.8 / 83 / 48 | 19.6 / 67 / 30 | 13.7 / 48 / 13 |
| A (engine: mean 100.1 / 18.0 / 14.9 / 12.4) | 64 | 100.4 / 722 / 375 | 17.1 / 201 / 2.7 | 14.9 / 105 / 7.9 | 11.8 / 79 / 1.9 |
| A + mask vector (engine: mean 97.4 / 16.9 / 14.2 / 12.2) | 64 | 95.9 / 730 / 378 | 16.1 / 152 / 4.3 | 14.1 / 93 / 10 | 11.5 / 67 / 2.0 |
| B | 64 | 110.9 / 504 / 341 | 18.0 / 148 / 3.6 | 14.9 / 98 / 8.5 | 11.7 / 71 / 2.0 |
| **A + Boost, C = 1** | 64 | **112.6 / 474 / 361** | **20.3 / 105 / 25** | **15.7 / 82 / 17** | **12.3 / 55 / 7.3** |
| A + Boost, C = 2 | 64 | 127.8 / 443 / 337 | 22.7 / 92 / 35 | 16.9 / 73 / 23 | 12.8 / 52 / 9.8 |
| A + mask vector + Boost, C = 1 | 64 | 109.9 / 470 / 365 | 19.2 / 107 / 29 | 14.9 / 81 / 18 | 11.9 / 56 / 6.9 |
| A + mask vector | 1024 | 78.1 / 700 / 256 | 15.6 / 155 / 2.4 | 13.8 / 101 / 6.9 | 11.5 / 67 / 2.0 |
| **A + mask vector + Boost, C = 1** | 1024 | **91.5 / 465 / 333** | **18.7 / 109 / 27** | **14.6 / 81 / 17** | **11.9 / 56 / 6.9** |
| Oracle (true remaining work, no guard) | 64 | 63.8 / 698 / 241 | 14.7 / 164 / 2.9 | 13.2 / 94 / 7.1 | 11.2 / 61 / 2.0 |

- **The full configuration** (mask vector, R = 1024, guard at C = 1) has, in the heavy burst, a better mean and a better P99 than A has today at R = 64: 91.5 s and 465 s against 100.4 s and 722 s (FCFS: 165.5 s and 426 s).
- **What the guard costs besides the mean: the time to the first block.** A serves a new request's first block within seconds (TTFB P90 2.7 s in BurstGPT W1, 7.9 s on Azure code); with the guard at C = 1 it is 25 s and 17 s, between A's and FCFS's (48 s and 30 s). Per-token latency moves the same way (BurstGPT W1: FCFS 506 ms, A 96 ms, guard 216 ms).
- The Oracle has A's tail (0.51–0.78× of FCFS's P99): the tail comes from the order, not from the estimate.

### 0.7 The GPU queue of 2026-10-13 (historical: the partition was open again by 2026-10-16, and job 3596096 ran)

| job | state | runs (six schedules each unless stated) |
|---|---|---|
| 3595039 | **finished** 15:59 (3 h 18 min) | A with the mask vector at R = 64 (with a text check and a capacity run); SJF at admission with our estimate (R = 32); two short runs for the vocabulary head on masked positions only (texts identical, capacity 2.942 against 2.850 req/s; Section 3b) |
| 3596096 | waited until the partition reopened, ran 2026-10-16 10:44–22:06, **read 2026-10-18** (the engine table above) | (1) A at R = 1024, without and with the mask vector; (2) **A + Boost C = 1 at R = 64**, and **with the mask vector at R = 1024**; (3) B and the Oracle at R = 64; (4) A + Boost C = 2 at R = 64, and A + mask vector + Boost C = 1 at R = 64 |

Since about 14:23 on 2026-10-13 the partition with the RTX PRO 6000 nodes (`rtx-small`) accepts one group only (`AllowGroups=G-828688`), and the user is not in it; job 3595039 was already running and finished. Until the access is back, the guard, R = 1024, B and the Oracle on this engine have simulator numbers only, and the share of the Oracle's gain that A reaches on this engine cannot be stated from measurements.

### 0.8 What is established and what is not

- Established on the engine: the engine changes keep the outputs and raise the capacity 1.41×; A without a guard improves the mean 1.3–1.7× under bursts and worsens the P99 to 0.4–0.7× of FCFS's; the estimate refreshed by the mask vector adds 3–6% (1.4–1.7×); preemption at block boundaries is worth 5–7% over SJF at admission with the same estimate; the policy costs no throughput.
- Measured since (job 3596096, read 2026-10-18): the guard, R = 1024, B and the Oracle on this engine (the engine table of Section 0.6). The guard holds the P99 at 0.78–0.90× of FCFS's for 1.25–1.46× of the mean in the bursty schedules; the full configuration reaches 1.81× of the mean with a P99 of 0.92× in the heavy burst. The text below was written before that run.
- Simulator only (until job 3596096): every number of the guard, R = 1024, B and the Oracle on this engine. The simulator had the ratios of A against FCFS right before the engine run (1.65 / 1.44 / 1.31 predicted, 1.67 / 1.49 / 1.32 measured; P99 0.59 / 0.44 / 0.63 against 0.59 / 0.41 / 0.67) and its levels 1–17% low; it was then fitted to that run, and for the next job (another estimate, another resident limit) its predictions were within +0.4 to +6.0% in the mean and within 0.04 in the P99 ratio of the bursty schedules. What the guard reads (the work in the system) was checked on the engine's logs; the guard's effect was not measured.
- The guard's constant C = 1 was taken from the reference, not tuned; C = 0.5 and 2 are shown for the trade. No claim of optimality is made for the rule with γ from the queue.
- One model, one GPU type, one workload mix (GSM8K, BigCodeBench, Alpaca, LMSYS), arrival times from two trace families; one engine run per cell.

### 0.9 What came next in the plan of 2026-10-13 (dev_guide 6.8; historical, superseded by `experiment.md`)

On the GPU, once the partition is open to the user again, in this order: (E1) the guard at C = 1, B and the Oracle on the engine under test: the guard's P99 and mean, and the share of the Oracle's gain that A reaches; (E2) R = 1024 without and with the mask vector, and with the guard; (E3) the guard at C = 2 and with the mask vector at R = 64; (E4) the remaining baselines: SJF at admission with aging (the reference paper's scheduler with our estimate), Oracle SJF at admission, MLFQ; (E5) five more request orders on the engine for FCFS, A and the guard (prepared); (E6) the second backend, flashinfer; (E9) the guard with first block first in the guard's order (built and prepared 2026-10-14). E1–E3 are one submitted job (3596096). The simulator rows of Section 0.6 are replaced by engine rows as these runs finish.

Without a GPU: the guard on more arrival windows in the simulator (done, dev_guide 10.33); the engine's once-per-second reading of the work in the system in the simulator (done, no effect, dev_guide 10.34); a variant of the guard that serves a new request's first block first, for the time to the first block that the guard costs (done: first blocks first among the residents with admission in the guard's order keeps the guard's mean and P99 and cuts its TTFB P90 in the simulator, by half over 18 tail schedules in one request order and by 12–54% over six orders on the engine's schedules, dev_guide 10.35; built on the engine, not run on a GPU); where A still loses to the Oracle on this engine (done, dev_guide 10.36); engine runs for more request orders (prepared).

Not decided: a trained length predictor as a baseline, a second model or GPU type, taking the masked head into the engine under test (+3% capacity; on a GH200 +4% at saturation but 11% slower one request at a time, Section 3d).

## 1. Setup

- **Engine.** Block-synchronous paged scheduler, plans of at most B_f = 32 rows (one 64-token block per row), resident limit R = 64 (requests holding KV), preemption at block boundaries, decode CUDA graphs. Backends FA4 and flashinfer. FCFS capacity at R = 64: 1.85 req/s (loads below are relative to it).
- **Policies.** FCFS = native arrival order. **A** = predicted SRPT: priority = expected remaining denoising steps, from a kNN (k = 20) over the last block's statistics and, at admission, a cosine-retrieval prior over the calibration prompts' token-embedding means (free, no forward). **B** = A + DWS aging (priority × 0.9 per 30 s of sojourn). Nothing is trained; the predictor is fitted on 614 calibration requests and evaluated on the 5845 held-out requests (GSM8K, BigCodeBench, Alpaca, LMSYS).
- **Metrics.** End-to-end latency mean / P50 / P90 / P99, TTFB (first block) P90, per-token latency; the first 10% of each run is excluded. Ratios are FCFS / policy (> 1 is better).

## 2. Poisson arrivals near saturation (dev_guide 10.17)

2000 requests per run, 3 seeds, pooled; every policy sees the same arrivals. FA4:

| load | policy | E2E mean / P50 / P90 / P99 (s) | vs FCFS | TTFB P90 | per-token mean | mean ratio per seed |
|---|---|---|---|---|---|---|
| 1.0 | FCFS | 28.4 / 24.4 / 59.5 / 90.0 | | 30.6 s | 248 ms | |
| | **A** | 24.6 / 16.3 / 49.0 / 203.6 | **1.15 / 1.50 / 1.21** / 0.44 | **5.1 s (6.0×)** | **124 ms (2.0×)** | 1.01–1.34 |
| | B | 25.1 / 16.5 / 55.2 / 149.6 | 1.13 / 1.48 / 1.08 / 0.60 | 5.2 s (5.9×) | 132 ms (1.9×) | 1.02–1.26 |
| 1.05 | FCFS | 42.3 / 37.6 / 85.4 / 117.0 | | 61.8 s | 476 ms | |
| | **A** | 32.4 / 16.6 / 53.0 / 421.8 | **1.30 / 2.26 / 1.61** / 0.28 | **5.9 s (10.5×)** | **164 ms (2.9×)** | 1.17–1.49 |
| | B | 34.9 / 17.9 / 102.1 / 206.7 | 1.21 / 2.11 / 0.84 / 0.57 | 8.9 s (7.0×) | 223 ms (2.1×) | 1.05–1.41 |
| 1.1 | FCFS | 63.4 / 61.4 / 110.1 / 137.6 | | 86.3 s | 916 ms | |
| | **A** | 43.7 / 17.5 / 65.8 / 577.7 | **1.45 / 3.51 / 1.67** / 0.24 | **16.3 s (5.3×)** | **304 ms (3.0×)** | 1.31–1.58 |
| | B | 47.9 / 19.7 / 149.3 / 261.9 | 1.32 / 3.12 / 0.74 / 0.53 | 63.3 s (1.4×) | 381 ms (2.4×) | 1.20–1.47 |

flashinfer (same absolute arrival rates):

| load | FCFS mean / P50 / P90 / P99 (s) | A vs FCFS | B vs FCFS | A: TTFB P90, per-token | A mean ratio per seed |
|---|---|---|---|---|---|
| 1.0 | 32.4 / 29.0 / 64.7 / 94.5 | **1.19 / 1.75 / 1.29** / 0.38 | 1.15 / 1.70 / 0.95 / 0.53 | 6.8×, 2.2× | 1.09–1.26 |
| 1.05 | 51.4 / 47.7 / 94.9 / 122.8 | **1.43 / 2.76 / 1.69** / 0.26 | 1.33 / 2.57 / 0.84 / 0.54 | 9.5×, 3.4× | 1.34–1.54 |
| 1.1 | 67.8 / 65.5 / 120.6 / 149.6 | **1.52 / 3.70 / 1.93** / 0.25 | 1.32 / 3.24 / 0.76 / 0.55 | 6.2×, 3.4× | 1.37–1.57 |

- A gives 1.15–1.52× mean, 1.5–3.7× median, 1.2–1.9× P90, 5–10× TTFB P90 and 2–3.4× per-token latency at loads 1.0–1.1 on both backends.
- Below load ≈ 0.9 Poisson arrivals leave no queue and no policy differs from FCFS (simulator, dev_guide 10.12 / 10.19).
- P99 is the cost of SRPT: 0.24–0.44× without a guard, 0.53–0.60× with aging (B), which gives back P90 at load ≥ 1.05.

## 3. Bursty real arrival traces at moderate mean load (dev_guide 10.19–10.20)

Arrival times from real traces, request contents from the evaluation split: **BurstGPT** (own time scale, three fixed 45-minute windows W0–W2, thinned at random to the target mean rate; 60 s peak / mean rate 1.26 / 1.5 / 5.0) and **Azure LLM inference 2023** conv and code (4000 consecutive arrivals per window, time scaled to the target mean rate). FA4, one run per cell, 2498–4496 requests per run, all requests completed. **Oracle** = SRPT on the per-block step counts of each request in the traced evaluation run (`--request-policy oracle`, GPU job 3589046; not run on Azure conv W1).

| scenario | policy | mean / P50 / P90 / P99 (s) | FCFS / policy | TTFB P90 | per-token mean |
|---|---|---|---|---|---|
| BurstGPT W1 0.8 | FCFS | 24.4 / 20.6 / 50.2 / 78.6 | | 19.0 s | 185 ms |
| | A | 21.2 / 14.3 / 45.6 / 136.9 | 1.15 / 1.44 / 1.10 / 0.57 | 4.8 s | 99 ms |
| | Oracle | 20.6 / 14.0 / 41.7 / 145.3 | 1.18 / 1.47 / 1.20 / 0.54 | 4.7 s | 94 ms |
| | B | 22.5 / 14.7 / 51.3 / 132.0 | 1.08 / 1.40 / 0.98 / 0.60 | 4.8 s | 106 ms |
| BurstGPT W1 0.9 | FCFS | 50.0 / 45.4 / 100.2 / 124.8 | | 77.2 s | 784 ms |
| | A | 35.7 / 16.1 / 53.4 / 455.6 | **1.40** / 2.82 / 1.88 / 0.27 | 10.7 s | 250 ms |
| | Oracle | 29.4 / 15.1 / 48.0 / 439.7 | 1.70 / 3.01 / 2.09 / 0.28 | 6.9 s | 108 ms |
| | B | 37.8 / 17.0 / 122.1 / 229.2 | 1.32 / 2.67 / 0.82 / 0.54 | 27.6 s | 302 ms |
| BurstGPT W2 0.5 | FCFS | 194.5 / 181.4 / 409.8 / 467.5 | | 389.3 s | 4389 ms |
| | A | 119.0 / 17.3 / 454.2 / 747.3 | **1.63** / 10.5 / 0.90 / 0.63 | 406.3 s | 1663 ms |
| | Oracle | 87.9 / 13.3 / 356.2 / 717.8 | 2.21 / 13.6 / 1.15 / 0.65 | 295.4 s | 203 ms |
| | B | 137.1 / 46.6 / 419.3 / 538.2 | 1.42 / 3.90 / 0.98 / 0.87 | 372.5 s | 2219 ms |
| Azure conv W0 0.9 | FCFS | 19.8 / 16.9 / 42.1 / 61.3 | | 10.6 s | 117 ms |
| | A | 19.2 / 14.7 / 42.4 / 87.2 | 1.03 / 1.15 / 0.99 / 0.70 | 4.5 s | 95 ms |
| | Oracle | 18.6 / 14.3 / 40.2 / 88.8 | 1.06 / 1.18 / 1.05 / 0.69 | 4.6 s | 93 ms |
| | B | 20.1 / 14.7 / 45.2 / 97.8 | 0.99 / 1.15 / 0.93 / 0.63 | 4.6 s | 100 ms |
| Azure conv W1 0.9 | FCFS | 18.5 / 15.8 / 39.6 / 55.5 | | 7.6 s | 110 ms |
| | A | 18.3 / 14.6 / 41.6 / 71.7 | 1.01 / 1.08 / 0.95 / 0.77 | 4.6 s | 96 ms |
| | B | 18.1 / 14.6 / 41.3 / 68.7 | 1.02 / 1.08 / 0.96 / 0.81 | 4.5 s | 94 ms |
| Azure conv W2 0.9 | FCFS | 37.2 / 22.8 / 92.7 / 125.3 | | 69.9 s | 455 ms |
| | A | 24.9 / 15.0 / 42.8 / 295.8 | **1.49** / 1.52 / 2.17 / 0.42 | 5.6 s | 174 ms |
| | Oracle | 21.4 / 14.4 / 39.1 / 215.5 | 1.74 / 1.58 / 2.37 / 0.58 | 5.1 s | 96 ms |
| | B | 28.6 / 15.5 / 53.4 / 214.2 | 1.30 / 1.47 / 1.74 / 0.58 | 6.5 s | 202 ms |
| Azure code W1 0.5 | FCFS | 32.7 / 26.9 / 69.1 / 102.8 | | 47.8 s | 372 ms |
| | A | 25.6 / 15.8 / 57.3 / 166.6 | **1.28** / 1.70 / 1.21 / 0.62 | 15.7 s | 165 ms |
| | Oracle | 23.4 / 14.5 / 51.6 / 164.2 | 1.40 / 1.86 / 1.34 / 0.63 | 9.8 s | 96 ms |

- **With real bursts the gain appears at mean load 0.5–0.9**: 1.28–1.63× mean in the four scenarios that contain bursts (BurstGPT W1 at 0.9, W2 at 0.5, Azure conv W2, Azure code W1), with P50 1.5–10× and per-token latency 2.2–3.1×. Poisson arrivals at the same mean loads give 1.00–1.04×.
- **Share of the Oracle gain on the engine.** A reaches 84% / 69% / 71% / 78% / 76% of the Oracle's mean gain over FCFS (BurstGPT W1 0.8, W1 0.9, W2 0.5, Azure conv W2, Azure code W1): the Oracle is 1.18–2.21× FCFS where A is 1.15–1.63×. The engine Oracle matches the simulator's (20.6 / 29.4 / 87.9 / 21.4 / 23.4 s on the engine, 20.7 / 28.2 / 83.0 / 22.0 / 23.3 s in replay).
- The engine Oracle is not exact: decoding is not reproducible across runs (the same request returns identical text in ≈ 24% of cases; per-block steps equal the traced ones for 8% of requests, output length correlation 0.94). In the simulator a table from another run costs 1–4% of the mean against exact knowledge.
- Smooth windows (Azure conv W0 / W1) behave like Poisson: 1.01–1.03×. Azure conv at 0.9 pooled over its three windows: 1.21×.
- **Tail.** A's P99 is 0.27–0.77× of FCFS in every scenario. Aging (B) halves A's P99 where it is worst (BurstGPT W1 at 0.9: 456 → 229 s) for 6% of the mean, but its P90 is worse than A's and it never reaches FCFS's P99. In BurstGPT W2 (minutes of overload) no policy improves P90 or TTFB P90.

## 3a. Decodes ride along with prefills (dev_guide 10.22–10.23)

The native scheduler never put a prefill and a decode of a started request into one forward operation, so each group of arrivals ran in a small operation of its own (5–6 rows instead of 32; 16–18% of the GPU time in a burst). `--scheduler-decode-with-prefill` keeps the prefill-first order and lets a full decode batch ride along. Same schedules and requests as Section 3, FA4, R = 64, one run per cell, all requests completed (GPU job 3591748). Mean / P50 / P90 / P99 in s; the ratio is against FCFS with the flag:

| scenario | policy | without the flag | with the flag | FCFS / policy, with the flag | TTFB P90, with the flag |
|---|---|---|---|---|---|
| BurstGPT W2 0.5 | FCFS | 194.5 / 181.4 / 409.8 / 467.5 | 150.8 / 129.6 / 329.8 / 381.4 | | 313.0 s |
| | A | 119.0 / 17.3 / 454.2 / 747.3 | 100.2 / 16.6 / 396.0 / 643.8 | **1.50** / 7.79 / 0.83 / 0.59 | 345.6 s |
| | B | 137.1 / 46.6 / 419.3 / 538.2 | 109.0 / 25.0 / 358.7 / 470.2 | 1.38 / 5.18 / 0.92 / 0.81 | 316.6 s |
| | Oracle | 87.9 / 13.3 / 356.2 / 717.8 | 68.1 / 12.9 / 266.6 / 610.9 | 2.21 / 10.0 / 1.24 / 0.62 | 223.6 s |
| BurstGPT W1 0.9 | FCFS | 50.0 / 45.4 / 100.2 / 124.8 | 27.5 / 25.7 / 51.8 / 71.7 | | 28.3 s |
| | A | 35.7 / 16.1 / 53.4 / 455.6 | 22.5 / 15.2 / 42.0 / 198.7 | **1.22** / 1.69 / 1.23 / 0.36 | 6.8 s |
| | B | 37.8 / 17.0 / 122.1 / 229.2 | 23.8 / 15.6 / 48.8 / 146.1 | 1.15 / 1.65 / 1.06 / 0.49 | 7.1 s |
| | Oracle | 29.4 / 15.1 / 48.0 / 439.7 | 20.7 / 14.7 / 37.6 / 150.3 | 1.33 / 1.74 / 1.38 / 0.48 | 6.6 s |
| Azure code W1 0.5 | FCFS | 32.7 / 26.9 / 69.1 / 102.8 | 27.3 / 22.0 / 56.7 / 87.0 | | 37.3 s |
| | A | 25.6 / 15.8 / 57.3 / 166.6 | 22.0 / 14.9 / 45.9 / 124.1 | **1.24** / 1.48 / 1.23 / 0.70 | 9.6 s |
| | B | — | 22.4 / 15.1 / 49.4 / 117.4 | 1.22 / 1.45 / 1.15 / 0.74 | 10.7 s |
| | Oracle | 23.4 / 14.5 / 51.6 / 164.2 | 20.6 / 13.9 / 42.7 / 138.2 | 1.32 / 1.58 / 1.33 / 0.63 | 8.0 s |

- **The change helps every policy**: mean −22 / −45 / −16% for FCFS and −16 / −37 / −14% for A (W2 / W1 0.9 / Azure code). FCFS with the flag (27.5 s in W1 0.9) is faster than the Oracle without it (29.4 s).
- **A over FCFS, both with the flag: 1.50 / 1.22 / 1.24× mean** (1.63 / 1.40 / 1.28× without). The same arrivals are a lighter load now: while more than 64 requests are in the system FCFS completes 2.15–2.19 req/s against 1.88–1.95 (+10–16%, from the client logs). The t = 0 capacity (1000 requests at once, R = 64) is 1.849 → **2.014 req/s** for FCFS (+8.9%) and 1.951 → 2.087 req/s for A, so the loads named in Section 3 (relative to 1.85 req/s) overstate the load with the flag by 9–15%.
- A reaches 61% / 74% / 79% of the Oracle's mean gain; one run per cell.
- P99 with the flag: A 0.36–0.70× of FCFS, Oracle 0.48–0.63×; in absolute terms lower than without the flag for every policy (A in W1 0.9: 456 → 199 s).
- **Outputs are unaffected**: GSM8K accuracy is 88.5–92.3% in all 27 runs of these three scenarios (every policy, with and without the flag, R = 64 and 1024; 518–945 GSM8K requests per run), and the extracted answer agrees with the FCFS run without the flag for 90–93% of the requests in every other run.
- **Resident limit 1024 with the flag** (A; mean / P50 / P90 / P99 in s, then TTFB P90 / P99 in s):

| scenario | A, R = 64 | A, R = 1024 | A + first block first, R = 1024 |
|---|---|---|---|
| BurstGPT W2 0.5 | 100.2 / 16.6 / 396.0 / 643.8; 345.6 / 585.3 | **86.9** / 14.2 / 370.0 / 604.9; 6.3 / 336.4 | 90.9 / 14.2 / 374.2 / 634.3; 5.6 / 7.2 |
| BurstGPT W1 0.9 | 22.5 / 15.2 / 42.0 / 198.7; 6.8 / 17.8 | 22.8 / 15.2 / 42.0 / 212.6; 6.7 / 7.7 | 22.4 / 15.0 / 42.2 / 197.9; 6.6 / 7.5 |
| Azure code W1 0.5 | 22.0 / 14.9 / 45.9 / 124.1; 9.6 / 44.6 | 21.8 / 14.7 / 45.7 / 137.5; 6.4 / 22.5 | 21.8 / 14.7 / 45.4 / 135.7; 6.1 / 7.3 |

  With the flag a large resident limit pays in the heavy burst (W2 mean −13%, FCFS / A 1.74×) and changes nothing elsewhere; without the flag it did not help at all (Section 3, last table). Every new request gets its first block within 6–7 s (P90). First block first also removes the TTFB P99 and costs 0–5% of the mean.
- **Control: the scheduler's own mixed batches** (`--scheduler-mixed-prefill-decode`: started requests decode first, new ones take the rows left, nothing is preempted; FCFS only; GPU job 3593581). Mean latency 167.1 / 34.2 / 29.8 s (W2 / W1 0.9 / Azure code) against 150.8 / 27.5 / 27.3 s with `decode_with_prefill` and 194.5 / 50.0 / 32.7 s with neither; TTFB P90 350 / 48 / 46 s against 313 / 28 / 37 s; t = 0 capacity 1.972 req/s against 2.014 and 1.849. Mixing by the upstream rule gives 54–70% of FCFS's gain; the prefill-first order of `decode_with_prefill` gives the rest. The simulator had expected the two rules to be equal for FCFS and was wrong (9–24%); the cause was not looked into. A with mixed batches was not run.

## 3b. Engine throughput: plans of T forwards and the decode step from one read of the logits (dev_guide 10.25, 10.26, 10.28)

Two engine changes that are not scheduling policies. Both keep the outputs: the text of 60 requests served one at a time is identical to the block-synchronous engine's in every row marked 60 / 60. FA4, R = 64, B_f = 32, `decode_with_prefill`; capacity = FCFS, 1000 requests at t = 0; one run per cell; GPU job 3594567 unless marked.

| engine | texts identical | capacity (req/s) | vs block-synchronous |
|---|---|---|---|
| block-synchronous (a plan = one block per row) | reference | 2.031 | 1.00× |
| plans of 16 forwards, first loop (job 3593581, dev_guide 10.25) | 60 / 60 | 2.559 (block-synchronous in that job: 2.046) | 1.25× |
| plans of 16 forwards, loop state on the device (`--decode-plan-forwards 16`) | 60 / 60 | 2.547 | 1.25× |
| plans of 1 forward = a scheduler round per forward | 60 / 60 | 2.554 | 1.26× |
| plans of 1 forward + `--decode-fused-step` | 60 / 60 | 2.839 | 1.40× |
| plans of 2 forwards + fused step | not run | **2.870** | **1.41×** |
| plans of 4 forwards + fused step | not run | 2.849 | 1.40× |
| plans of 16 forwards + fused step | 60 / 60 | 2.865 | 1.41× |
| plans of 1 forward + fused step, policy A | not run | 2.831 | 1.39× |
| plans of 2 forwards + fused step, again (job 3595039; the reset of the block statistics without a host wait) | 60 / 60 | 2.850 | 1.40× |
| the same + `--decode-head-masked` (job 3595039; not part of the engine under test) | 60 / 60 | 2.942 | 1.45× |

- **Plans that are not tied to block boundaries give 1.25×**: a row whose block ends keeps decoding its request's next block, so a forward stays full (31 of 32 rows live at saturation instead of 18; job 3593581).
- **With the loop's state kept on the device, a scheduler round per forward costs nothing** (2.554 against 2.547 req/s at 16 forwards): a plan costs 1.8 ms of host time next to a 43 ms forward. This is the engine's form of step-level refill: every forward, a freed row goes to the request the policy ranks first.
- **The fused decode step adds 11–12%**: one Triton pass over the logits of the masked positions replaces `argmax`, an fp32 `softmax` and `gather` (3.9 ms per forward of 32 rows) and the fp32 copy of the logits (1.35 ms) at 0.39 ms; positions near a commit decision get their confidence from the reference expression, and the counter of forwards where that was not possible is 0 in all seven runs.
- The request policy costs no throughput (A 2.831 against FCFS 2.839 req/s).
- **The vocabulary head on the masked positions only adds about 3%** (2.942 against 2.850 req/s in the same job; dev_guide 10.30): the decode step reads the logits of the masked positions only, 47% of all positions, so the head's product is computed for those rows. On the GPU the rows of the smaller product have the bits of the full product for every size from 2 rows on (one row differs, and the option never computes one row), and the texts are identical. It is not switched on for the runs of Sections 0 and 3c, whose loads are defined by the capacity 2.870 req/s.
- Loads in the sections above are relative to 1.85 req/s; the engine of the last rows serves 2.87. FCFS and A on loads relative to 2.870 req/s: Section 3c.
- Earlier, with the first loop at plans of 32 forwards and FCFS (job 3593581; the schedules of Section 3a): mean latency 27.5 → 11.7 s in BurstGPT W1 0.9 and 150.8 → 90.9 s in W2 0.5, because those arrival rates are a lighter load for a faster engine.

## 3c. FCFS and A on the engine of Section 3b, loads relative to its capacity (dev_guide 10.27)

The schedules of Sections 2–3a carry loads relative to 1.85 req/s; for an engine that serves 2.87 req/s they are light and its queue is gone. Here the same trace windows and load factors are used with arrival rate = load × 2.870 req/s (BurstGPT keeps the trace's time scale; W1 is its first 35 minutes because every evaluation request is sent once). Engine: FA4, plans of 2 forwards, fused decode step, `decode_with_prefill`, R = 64, B_f = 32. GPU job 3594643, one run per cell, first 10% of the arrivals excluded. t = 0 capacity in that job: FCFS 2.862, A 2.858 req/s.

| schedule | FCFS: mean / P50 / P90 / P99 (s) | A: mean / P50 / P90 / P99 (s) | FCFS / A: mean / P50 / P90 / P99 | TTFB P90 (s), FCFS → A | per-token mean (ms), FCFS → A |
|---|---|---|---|---|---|
| BurstGPT W2 0.5 (3874 arrivals, 60 s peak 2.6× the capacity) | 167.6 / 151.9 / 375.4 / 429.7 | 100.1 / 9.0 / 408.4 / 727.6 | **1.67** / 16.90 / 0.92 / 0.59 | 367.9 → 372.7 | 3631 → 1718 |
| BurstGPT W1 0.9 (5424) | 26.8 / 20.3 / 59.8 / 87.3 | 18.0 / 7.1 / 35.4 / 213.1 | **1.49** / 2.84 / 1.69 / 0.41 | 51.6 → 3.0 | 421 → 98 |
| Azure code W1 0.5 (4000) | 19.7 / 15.7 / 42.8 / 67.8 | 14.9 / 7.2 / 36.8 / 101.9 | **1.32** / 2.19 / 1.16 / 0.67 | 30.8 → 8.4 | 285 → 105 |
| Poisson 0.9 (2000) | 9.8 / 6.4 / 26.0 / 40.5 | 10.0 / 6.3 / 27.6 / 41.7 | 0.98 / 1.03 / 0.94 / 0.97 | 2.3 → 1.8 | 50 → 46 |
| Poisson 0.95 (2000) | 10.8 / 7.3 / 27.7 / 42.0 | 10.6 / 6.5 / 28.1 / 47.2 | 1.02 / 1.13 / 0.99 / 0.89 | 4.3 → 1.9 | 63 → 48 |
| Poisson 1.0 (2000) | 14.4 / 11.6 / 32.4 / 50.1 | 12.4 / 6.6 / 31.2 / 92.4 | 1.16 / 1.78 / 1.04 / 0.54 | 13.9 → 1.9 | 137 → 56 |

- **In the bursty schedules A's mean latency is 1.67 / 1.49 / 1.32× better than FCFS's**, its median 16.9 / 2.8 / 2.2×, its per-token mean 2.1 / 4.3 / 2.7×.
- **A's P99 is worse: 0.59 / 0.41 / 0.67× of FCFS's** (430 → 728 s, 87 → 213 s, 68 → 102 s). A has no starvation guard. B (A + aging), the Oracle and the guard of Section 0.5 on the same schedules are submitted (job 3596096) and cannot start while the GPU partition is closed to the user's group (Section 0.7), so the share of the Oracle's gain is not known for this engine yet.
- Poisson arrivals at 0.9 and 0.95 of the capacity leave almost no queue on this engine and the two policies are within 2% of each other (one run each); at 1.0 A is 1.16× better in the mean and 0.54× in the P99.
- Outputs: GSM8K accuracy per schedule 0.910–0.933 under FCFS and 0.912–0.930 under A (415–1140 GSM8K requests per run); the kernel's overflow counter is 0 in every run.
- The simulator's predictions, written down before the job had results, had the ratios (mean 1.65 / 1.44 / 1.31×, P99 0.59 / 0.44 / 0.63×) and were 1–17% low in the level; its forward-cost curve has since been refitted from this job (then within −2 to +5% of the engine's means; a fit, not a prediction).

**The estimate refreshed by the mask vector, and SJF at admission** (GPU job 3595039, the same engine and schedules, one run per cell; capacity 2.864 and 2.857 req/s; the full table is in Section 0.6):

| schedule | FCFS | SJF at admission, our estimate (R = 32, no preemption) | A (R = 64) | A + mask vector (R = 64) | FCFS / policy, mean: SJF / A / A + vector | P99 (s): FCFS / SJF / A / A + vector |
|---|---|---|---|---|---|---|
| BurstGPT W2 0.5 | 167.6 | 105.5 | 100.1 | **97.4** | 1.59 / 1.67 / **1.72** | 430 / 736 / 728 / 727 |
| BurstGPT W1 0.9 | 26.8 | 18.9 | 18.0 | **16.9** | 1.42 / 1.49 / **1.58** | 87 / 252 / 213 / 170 |
| Azure code W1 0.5 | 19.7 | 16.0 | 14.9 | **14.2** | 1.23 / 1.32 / **1.39** | 68 / 100 / 102 / 99 |
| Poisson 0.9 | 9.8 | 10.0 | 10.0 | 10.1 | 0.98 / 0.98 / 0.97 | 40 / 41 / 42 / 44 |
| Poisson 0.95 | 10.8 | 10.8 | 10.6 | 10.5 | 1.00 / 1.02 / 1.03 | 42 / 44 / 47 / 47 |
| Poisson 1.0 | 14.4 | 12.8 | 12.4 | 12.2 | 1.12 / 1.16 / 1.18 | 50 / 73 / 92 / 73 |

(mean latency in seconds.) Each step of the method shows on the engine: the estimate used once at admission (SJF), the same estimate with preemption at block boundaries (A, 5–7% better in the bursty schedules), and the estimate refreshed from the request's first denoising step (3–6% better again). The simulator had predicted these twelve cells before they ran: its means are within +0.4 to +6.0% of the engine's. None of the three protects the tail.

## 3d. Two exact engine switches on a GH200 (dev_guide 10.38)

**Setup.**
- One GH200 on DeltaAI, user request of 2026-10-15; GPU job 3390035 (one node), with the block-synchronous reference from job 3389382.
- The engine under test as in Section 3b (FA4, plans of 2 forwards, fused step, R = 64, B_f = 32, `decode_with_prefill`), from commit `37f845d`.
- The mix has no LMSYS, because it is not on that cluster: 600 requests at t = 0, 200 each of GSM8K, BigCodeBench and Alpaca. These capacities therefore compare the rows with each other, not with the PRO 6000's 2.870 req/s.

| engine under test + | texts one at a time | latency one at a time, per request vs the engine | GSM8K at concurrency 32 | capacity (req/s, two runs) | vs the engine |
|---|---|---|---|---|---|
| nothing (two servers, first and last in the job) | 60 / 60 | — | 275 and 272 / 300 | 6.296, 6.284; 6.327, 6.301 | — |
| `--decode-head-masked` | 60 / 60 | **+11.2%** | 272 / 300 | 6.561, 6.532 | **+3.9%** |
| SGLang's H200 MoE tables under the GH200's name (the mechanism of `--moe-tuned-configs`) | 60 / 60 | −0.6% | 272 / 300 | 7.168, 7.123 | **+13.4%** |
| `--moe-tuned-configs --fa4-sm120-paged-kv` as built (does nothing on sm_90) | 60 / 60 | −0.3% | 272 / 300 | 6.353 (one run) | +0.8% |

- **Both switches keep the outputs.** On sm_90 the masked head's rows have the full product's bits for every number of rows, one row included. The MoE kernel with the tables has the default tiles' bits at every size from 64 to 4096 tokens (job 3389507). At concurrency 32, every variant shares 212–227 of 300 texts with the engine, as many as a second run of the engine itself (212); batched decoding is not reproducible from run to run.
- **The MoE tables are the larger gain on this GPU**: the kernel is 12–18% faster from 512 tokens per forward on, and capacity rises 13% at no cost one at a time. The PRO 6000's own tables are still unmeasured.
- **The masked head gains 4% at saturation but costs 11% one request at a time on this host.** The step alone is 0.2 ms slower at one row. The rest is probably the host wait it adds to every forward. Whether the PRO 6000 pays this was not reported (Section 3b lists its capacity only). It also shrinks the decode graphs from 6.1 to 0.7 GB.
- Not measured: the two switches together, block length 32, and a forward batch of 64.

## 3e. The TMA variant of the MoE down GEMM on a GH200 (dev_guide 10.39)

**Setup.**
- One GH200 on DeltaAI, GPU job 3390695, on 2026-10-15, after the user made Hopper the core platform. Tree: `37f845d` plus the change, which is now part of `54a6783`.
- SGLang's H200 MoE tables under the GH200's name, with `USE_TMA` (TMA) and without it (plain); the tiles are the same.
- The engine and the request mix are as in Section 3d.

| | texts one at a time | GSM8K at concurrency 32 | capacity (req/s) | latency one at a time, per request |
|---|---|---|---|---|
| plain (two servers) | 60 / 60 | 271, 271 / 300 | 7.117, 7.124, 7.180, 7.154 | — |
| TMA (two servers, alternating with plain) | 60 / 60 | 273, 273 / 300 | 7.134, 7.100, 7.171, 7.155 (−0.05%) | median ratio 1.0006, 1.0018 |

- **Exact:** the MoE output's bits are identical with and without TMA, and to the code before the change, at every size from 64 to 4096 tokens; the same holds under CUDA graphs.
- **No gain yet.** The down GEMM is 3–16% faster (−10% at 32 rows). Its sorted, padded input makes the activation run over 2–8 times as many rows, which costs as much as the GEMM saves.
- **Reading the weights through TMA in the first GEMM** keeps the layout and the bits, and is 2.4–5.5% faster from 1024 tokens on. It is not used by the engine yet.
- Next: the exact options for both GEMMs, measured on one GH200 (dev_guide 10.39, "Next").

## 3f. TMA in both MoE GEMMs and the table fallback on a GH200 (dev_guide 10.40)

**Setup.**
- One GH200 on DeltaAI, GPU job 3390912, 2026-10-15/16. Tree: `37f845d` plus the change of `54a6783`; job 3391698 ran the committed code.
- Same engine and request mix as Sections 3d and 3e.
- All variants use SGLang's H200 MoE tables (tiles unchanged):
  - **plain:** no TMA;
  - **`fb`:** `--moe-tuned-configs`, which on a GH200 now takes the H200 tables through the sm_90 fallback; the down GEMM reads A and B through TMA, with the sorted activation;
  - **`fbb`:** as `fb`, plus the first GEMM reading its weights through TMA.

| | texts one at a time | GSM8K at concurrency 32 | capacity (req/s, 4 runs) | vs plain | latency one at a time |
|---|---|---|---|---|---|
| plain | 60 / 60 | 272, 273 / 300 | 7.321, 7.278, 7.312, 7.271 | — | — |
| `fb` | 60 / 60 | 273, 273 / 300 | 7.394, 7.376, 7.398, 7.359 | +1.2% | −0.4%, −0.8% |
| `fbb` | 60 / 60 | 274, 272 / 300 | 7.464, 7.430, 7.464, 7.443 | **+2.1%** | −1.8%, −1.2% |

- **Exact:** the MoE output's bits are identical in every TMA mode at every size from 64 to 4096 tokens. The texts one at a time are identical.
- **Faster from 2048 tokens per forward on:** the MoE call is 4–9% faster.
- **Why it now gains (job 3390695 did not):** the new activation writes the down GEMM's input in the sorted order itself. It costs what the plain activation costs, while SGLang's layout doubled it.
- **The table lookup by architecture works:** a GH200, which has no table of its own, takes the H200's.
- **Tables tuned on the GH200 itself** (job 3391103):
  - 1–4% faster than the H200 table's entries in the kernels at most sizes, and 11% faster at 3072 tokens;
  - level with `fbb` in the engine (7.314 against 7.319 req/s);
  - exact;
  - now the tree's GH200 tables.
- **The tree as it will be committed** (job 3391698):
  - 363 unit tests passed;
  - `--moe-tuned-configs` on the GH200 (its own tables) against the default tiles: capacity 7.376 against 6.390 req/s (**+15.4%**, every run above every run);
  - latency one at a time 2–3.5% lower;
  - texts 60 / 60.

## 3g. The tree with FluxServe's current code on a GH200 (dev_guide 10.41)

**Setup.**
- FluxServe `665040d`'s code was fused into this tree on 2026-10-17: I-DLM, the KV-exhaustion fix, PR #20's CI and tests. It is code commit `c0ddbfd`.
- One GH200 on DeltaAI, GPU job 3403047. Same engine and request mix as Sections 3d–3f, default MoE tiles.

| LLaDA2.0-mini | texts one at a time | GSM8K at concurrency 32 | capacity (req/s, 1 run) |
|---|---|---|---|
| `44d067e`, block-synchronous | 60 / 60 | 272 / 300 | — |
| fused tree, block-synchronous | 60 / 60, identical | 272 / 300 | — |
| `44d067e`, plans of 2 + fused step | 60 / 60 | 272 / 300 | 6.263 |
| fused tree, plans of 2 + fused step | 60 / 60, identical | 270 / 300 | 6.269 (+0.1%) |

- **The engine under test is unchanged.**
  - The texts one at a time are identical on all four servers.
  - The GSM8K answers at concurrency 32 differ no more than two runs of one tree do.
- **I-DLM-8B on the fused tree matches FluxServe exactly.** GSM8K-200, FA4, decode graphs, greedy, c = 16: the output is identical, 200 / 200, to FluxServe `665040d` in the same env and to FluxServe's own run of 2026-10-16. Accuracy 0.94.
- **GPU unit tests:** 1132 passed.

## 3h. The MoE tables on the PRO 6000 (dev_guide 10.42)

**Setup.**
- GPU job 3607495, 2026-10-16, two PRO 6000. Tree `75d141e`, the engine under test of Section 3c.
- Three settings of the MoE tiles: the default tiles; SGLang's PRO 6000 tables (`--moe-tuned-configs`); tables tuned on this GPU with our TMA options (`tune_moe.py`, 28 min).

| tiles | texts one at a time | concurrency 32 (req/s) | capacity (req/s) | vs default | latency one at a time |
|---|---|---|---|---|---|
| default | 60 / 60 | 2.642 | 2.847 | — | 2.02 s |
| SGLang's tables (2 runs) | 60 / 60, identical | 3.102, 3.086 | 3.335, 3.327 | **+17.0%** | 2.00, 2.03 s |
| ours (2 runs) | 60 / 60, identical | 3.096, 3.066 | 3.276, 3.297 | +15.4% | 2.00, 2.01 s |

- **Exact:** the tuned tables give the default tiles' bits at every size from 16 to 4096 tokens, and the texts one at a time are identical.
- **SGLang's tables give 17% capacity at no cost one at a time.** On the GH200 the tables gave 15.4% (Section 3f).
- **Ours are level with SGLang's:** the same time per forward (22.3–22.5 against 22.4–22.6 ms). Their kernels are 0.1–2.5% faster, too little to show in the engine. The tree keeps SGLang's tables.
- The default tiles give 2.847 req/s, the capacity C = 2.870 that set the loads of Section 3c.

## 3i. Two more models on the PRO 6000: LLaDA2.2-mini and Diffusion-Gemma (dev_guide 10.43)

**Why.** The user asked for the scheduler against FCFS on two more models (2026-10-18). Neither ran the engine of Section 3c as it was, so the engine came first.
- LLaDA2.2-mini's editing decoder (`levenshtein_joint`) is now supported by plans of T forwards.
- Diffusion-Gemma gets continuous batching on the paged native scheduler; FluxServe had static request batches only.

**LLaDA2.2-mini** (FA4, R = 64, B_f = 32, `decode_with_prefill`, decode graphs; GPU jobs 3610177, 3610231, 3610300):

| engine | texts one at a time | GSM8K at c = 32 (n = 54) | capacity (req/s) |
|---|---|---|---|
| block-synchronous | reference | 0.889 | 4.389 |
| plans of 1 forward | 60 / 60 identical | 0.852 | 5.916 |
| **plans of 2 forwards** (the engine under test) | 60 / 60 identical | 0.852 | **5.959** (job 3610300; 5.984 in job 3610231) |
| plans of 4 forwards | 60 / 60 identical | 0.870 | 5.953 |

- Plans of 2 forwards raise the capacity by 36%, as plans and the fused step did for LLaDA2.0-mini (2.031 → 2.870, Section 3b).
- The GSM8K differences are one or two of 54 problems; the batches at concurrency 32 differ from run to run.

**Diffusion-Gemma 26B-A4B** (FlashInfer, decode graphs, every request with its own seeded random stream; GPU jobs 3610177, 3610300):

| engine | texts one at a time | GSM8K at c = 32 (n = 54) | capacity (req/s) |
|---|---|---|---|
| static batches of 4 (FluxServe's path) | reference | 0.907 | 1.017 |
| continuous batching, R = 8, B_f = 8 | **60 / 60 identical** | 0.907 | 1.437 |
| **continuous batching, R = 16, B_f = 8** (the engine under test) | — | 0.907 | **1.680** (+65%) |

- Without per-request seeds, two servers share only 5 of 60 texts, because the sampler drew from the global random number generator.

**Policy profiles.**
- LLaDA2.2-mini: 614 calibration traces, 5845 evaluation traces (job 3610246). The admission estimate ranks the evaluation requests' total forwards with Kendall τ 0.37 (Spearman 0.51); LLaDA2.0-mini: 0.33.
- Diffusion-Gemma: 614 calibration traces (job 3610451, GPU 1). Ten-fold over them, τ 0.41 (Spearman 0.57). Forwards per request: mean 25.6, median 18, P90 58, max 110; 1.95 canvases per request. The runtime admission vectors equal the offline ones (705 admissions, cosine 1.000000).

**FCFS against A, LLaDA2.2-mini** (GPU job 3610425; loads relative to C = 5.959 req/s; one run per cell, the first 10% left out; dev_guide 10.43):

| schedule | FCFS mean / P90 / P99 (s) | A mean / P90 / P99 (s) | FCFS / A: mean, P90, P99 | P50 FCFS / A (s) | per-token mean FCFS / A (ms) | GSM8K FCFS / A |
|---|---|---|---|---|---|---|
| BurstGPT W2 0.5 | 73.4 / 168.7 / 195.3 | 39.1 / 175.3 / 316.9 | **1.88**, 0.96, 0.62 | 64.1 / 3.7 | 2743 / 1193 | 0.917 / 0.918 |
| BurstGPT W1 0.9 | 9.7 / 22.4 / 36.0 | 7.4 / 16.4 / 79.6 | **1.31**, 1.37, 0.45 | 6.5 / 3.0 | 209 / 51 | 0.914 / 0.910 |
| Azure code W1 0.5 | 8.5 / 19.4 / 30.4 | 6.4 / 16.7 / 47.6 | **1.33**, 1.16, 0.64 | 6.2 / 3.0 | 203 / 63 | 0.912 / 0.921 |
| Poisson 0.9 | 4.4 / 11.2 / 22.4 | 4.4 / 11.2 / 23.2 | 1.00, 1.00, 0.97 | 2.6 / 2.6 | 34 / 34 | 0.945 / 0.945 |
| Poisson 0.95 | 4.6 / 11.7 / 22.7 | 4.6 / 11.9 / 23.0 | 1.00, 0.98, 0.99 | 2.8 / 2.8 | 43 / 37 | 0.933 / 0.925 |
| Poisson 1.0 | 5.0 / 12.3 / 23.2 | 5.0 / 12.2 / 28.2 | 1.02, 1.01, 0.82 | 3.3 / 2.7 | 56 / 40 | 0.937 / 0.937 |

- The pattern of LLaDA2.0-mini (Section 3c: 1.67 / 1.49 / 1.32× of the mean, P99 0.59 / 0.41 / 0.67×): gains in the bursts, none under Poisson, a higher P99. Accuracy does not move.
- The simulator, written before the run, had the ratios within 0.10 (BurstGPT W1 1.41) and within 0.06 elsewhere.
- In BurstGPT W1 the shorter half of the requests waits 6.4 → 1.8 s; the longest 10% wait 1.4–1.5× longer. A's slowest 1% are long requests (median at the 93rd percentile of the work) that arrived in the burst, not misranked short ones.

**FCFS against A, Diffusion-Gemma** (GPU job 3610582; loads relative to C = 1.680 req/s; R = 16, B_f = 8; one run per cell, the first 10% left out; dev_guide 10.43). Every request completed. The first 60 requests one at a time gave 60 / 60 texts identical to the static path. The first attempt, job 3610451, found two faults of the new serving path that only GPU runs reach: the trace path's device check, and the prefill's float32 logits, which ran out of memory in the first burst. Both are fixed (tree `src_q19`).

| schedule | FCFS mean / P90 / P99 (s) | A mean / P90 / P99 (s) | FCFS / A: mean, P90, P99 | P50 FCFS / A (s) | per-token mean FCFS / A (ms) | TTFB P90 FCFS / A (s) | GSM8K FCFS / A |
|---|---|---|---|---|---|---|---|
| BurstGPT W2 0.5 | 180.9 / 398.0 / 449.0 | 102.0 / 414.8 / 704.4 | **1.77**, 0.96, 0.64 | 165.0 / 8.2 | 2073 / 574 | 395.1 / 406.1 | 0.955 / 0.959 |
| BurstGPT W1 0.9 | 33.6 / 77.6 / 92.9 | 19.2 / 23.9 / 349.1 | **1.75**, 3.25, 0.27 | 23.7 / 7.7 | 392 / 108 | 75.5 / 15.5 | 0.949 / 0.944 |
| Azure code W1 0.5 | 28.0 / 56.1 / 69.0 | 18.8 / 48.9 / 140.4 | **1.49**, 1.15, 0.49 | 24.9 / 8.0 | 308 / 133 | 53.6 / 41.8 | 0.957 / 0.961 |
| Poisson 0.9 | 12.2 / 20.0 / 25.2 | 9.2 / 16.5 / 37.7 | **1.31**, 1.21, 0.67 | 12.2 / 7.4 | 118 / 72 | 16.9 / 10.1 | 0.933 / 0.943 |
| Poisson 0.95 | 11.4 / 16.5 / 21.2 | 11.2 / 18.5 / 42.9 | 1.02, 0.89, 0.49 | 11.5 / 8.6 | 109 / 85 | 13.4 / 12.1 | 0.943 / 0.947 |
| Poisson 1.0 | 33.1 / 40.1 / 44.3 | 22.4 / 30.2 / 338.9 | **1.48**, 1.33, 0.13 | 33.8 / 9.0 | 355 / 120 | 37.1 / 22.2 | 0.938 / 0.943 |

- In the bursts, the pattern of both LLaDA models: 1.49–1.77× of the mean, P50 7.7–8.2 s, P99 0.27–0.64×. Accuracy does not move.
- Under Poisson, A gains here and did not for LLaDA2.2: Gemma's resident limit is 16, and FCFS's requests wait 2.8–21.6 s for admission (LLaDA2.2 at R = 64: 0.05 s). The Poisson schedules realise 0.92 / 0.96 / 1.04 C, one draw each and one run per cell. The 1.02× at 0.95 is not what the simulator gives for the same draw (1.27×), so its spread is unknown.
- A's tail is SRPT's. At Poisson 1.0, which is above C, the requests estimated longest wait until the arrivals stop: P99 339 s against 44 s. In BurstGPT W1, A's slowest 1% arrived before the burst and finished when it had drained.
- On the engine, the admission estimate ranks the 10443 admissions' forwards with Kendall τ 0.424; held out on the 5845 evaluation traces 0.435, ten-fold on the calibration 0.41.
- The simulator, replayed after the run from this job's evaluation traces (CPU job 3610733):
  - In the bursts it has the ratios within 0.11 of the engine's and its levels within 8%. Under Poisson its levels are 13–24% low, and it expects 1.27× at 0.95 where the engine gave 1.02×.
  - A reaches 60–73% of the Oracle's gain (LLaDA2.2: 72–82%).
  - In the simulator, DWS aging (B) cuts A's P99 in BurstGPT W1 from 403 to 169 s for 11% of the mean. Neither B nor the guard has run on these engines.
- Under load the texts depend on the batch, as for the LLaDA models. FCFS and A share 10–21% of their texts per schedule (LLaDA2.2: 20–43%), and the same request's forwards vary with a median coefficient of variation of 0.12 between schedules. The seeds fix the sampling stream; the bf16 logits still differ with the batch.

## 4. Simulator vs engine

The simulator (`tools/sched/sim_online.py`, R = 64, host overhead 6 ms) replays the engine's FCFS runs: same requests, same arrival times, per-block steps from the traced evaluation run.

- Poisson (Section 2): the engine reaches ≈ 90–95% of the simulator's mean gain; tail ratios agree within ≈ 0.2.
- Bursty (Section 3), mean latency in s, engine / replay; the last columns are simulator-only (Oracle = SRPT on the true remaining steps; v2 = layer-12 mask-vector prior with a probe fused into the next forward):

| scenario | FCFS | A | B | replay Oracle | replay A share of Oracle gain | replay v2 (fused) A |
|---|---|---|---|---|---|---|
| BurstGPT W1 0.8 | 24.4 / 27.0 | 21.2 / 21.9 | 22.5 / 22.6 | 20.7 | 81% | 21.8 |
| BurstGPT W1 0.9 | 50.0 / 49.7 | 35.7 / 34.2 | 37.8 / 36.1 | 28.2 | 72% | 32.8 |
| BurstGPT W2 0.5 | 194.5 / 194.3 | 119.0 / 123.4 | 137.1 / 140.0 | 83.0 | 64% | 122.1 |
| Azure conv W0 0.9 | 19.8 / 21.2 | 19.2 / 19.8 | 20.1 / 19.8 | 19.2 | — | 19.6 |
| Azure conv W1 0.9 | 18.5 / 19.5 | 18.3 / 18.6 | 18.1 / 18.6 | 18.3 | — | 18.5 |
| Azure conv W2 0.9 | 37.2 / 35.0 | 24.9 / 24.8 | 28.6 / 27.6 | 22.0 | 78% | 24.6 |
| Azure code W1 0.5 | 32.7 / 34.0 | 25.6 / 26.1 | — / 26.3 | 23.3 | 74% | 25.2 |

- The simulator predicts the engine: the mean is within 8% in 19 of 20 cells (11% in one), and the tails agree (BurstGPT W1 at 0.9, A's P99: engine 456 s, replay 436 s).
- In the simulator A reaches 64–81% of the Oracle gain under bursts (75–84% under Poisson at loads 1.0–1.1), least in the heaviest burst.
- **With the flag (Section 3a) the simulator was recalibrated (dev_guide 10.24)**: plan rule of the flag (`--dwp`), the forward-cost curve of a run that used decode CUDA graphs (the curve used above came from eager decoding and is 0.7–2.6 ms per forward too high), host overhead 3.0 ms per forward. It reproduces the 12 cells of Section 3a with a mean absolute error of 2.3% on the mean (largest 4.5%); P90 and TTFB P90 agree as well. The numbers in the table above belong to the engine without the flag.

- **On the engine of Section 3c (plans of 2 forwards, fused step; dev_guide 10.27, 10.31).** Predictions written down before job 3594643 had results, with a forward-cost curve measured in the calibration job and nothing fitted: the ratios FCFS / A were right (mean 1.65 / 1.44 / 1.31 predicted, 1.67 / 1.49 / 1.32 measured; P99 0.59 / 0.44 / 0.63 against 0.59 / 0.41 / 0.67), the levels 1–17% low. With the curve refitted from that job's own timing the twelve means agree within −2.0 to +5.3% (a fit, not a prediction). **Out of sample, job 3595039** (A with the mask vector at R = 64 and SJF at admission at R = 32; predictions written at 12:00, the job started at 12:41): engine − simulator +0.4 to +6.0% in the mean, +1.1 to +6.4% in the P50, −2.2 to +3.9% in the P90, −3.3 to +13.6% in the P99 over the twelve cells; the ratio of the mean to FCFS's within 0.03 and the ratio of the P99 within 0.04 in the bursty schedules (0.05 and 0.07 under Poisson arrivals). The simulator is slightly low in the level and right in the ratios. Simulator-only statements made with it:
  - *Request order.* Over six seeds of the client's permutation FCFS / A in the mean is 1.64 ± 0.03 (BurstGPT W2), 1.53 ± 0.06 (W1), 1.31 ± 0.02 (Azure code); the seed the engine ran is a mild draw for W1 (A's P99 is 0.41× of FCFS's there, 0.27–0.35× in the other five).
  - *Starvation guards.* γ-Boost (arXiv 2404.08826; the tail-optimal guard for light-tailed sizes, used for LLM serving by UniBoost, arXiv 2606.18431), additive aging and DWS's multiplicative aging give the same mean at the same P99 within 1.5% when they use the same estimate; γ-Boost is 2–6% better only where the P99 is held within 10% of FCFS's. Holding the P99 within 5% of FCFS's leaves 1.19 / 1.12 / 1.13× of the mean (W2 / W1 / Azure code) instead of 1.65 / 1.51 / 1.32×. The true remaining work in place of the estimate would be worth 37 / 13 / 12% of the mean at a P99 of 0.8× of FCFS's: under a guard the estimate matters more than the guard.
  - *The guard built for the engine* (dev_guide 10.32; `--policy-boost 1`; its GPU run is submitted and cannot start while the partition is closed to the user's group, so this is the simulator). DWS's aging is γ-Boost with the constant γ = 0.0035 /s, and a constant fits one workload: B holds the P99 at 0.85× of FCFS's in the heavy burst and at 0.56× in BurstGPT W1. With γ = 1 / (estimated work in the system in seconds), the reference's γ read off the present queue, the P99 is 0.90 / 0.79 / 0.81 / 0.87× (W2 / W1 / Azure code / Poisson 1.0) for 1.47 / 1.27 / 1.25 / 1.11× of the mean; with the mask vector at R = 1024 it is 0.92 / 0.77 / 0.82 / 0.86× for 1.81 / 1.38 / 1.34 / 1.15×.

## 5. Where the remaining gap is, and what was tried (dev_guide 10.21)

Simulator replay of the engine runs unless marked; mean latency in s.

- **The admission estimate is the bottleneck.** Giving A the true total at admission only: 86.0 s in BurstGPT W2 (A 123.4, Oracle 83.0) and 28.2 s in W1 0.9 (A 34.2, Oracle 28.2). Giving it the true remaining steps after the first block only: 112.1 s and 29.5 s.
- **Priors that need no forward plateau.** Rank correlation (Kendall τ) of the admission estimate with the true total: 0.34 today; 0.43 with similarity weighting, ridge, a lexical TF-IDF neighbour and a retrieval base that grows with completed requests. In replay this is 123.4 → 118.9 s in W2 (114.4 s warm-started) and ≤ 5% elsewhere. Implemented (`--policy-prior grow`), not run on the engine. The layer-12 mask vector reaches τ 0.62–0.69 but needs prefill plus one step.
- **Large resident limit + first block first** (`--policy-first-block`; every new request runs its first block at once, then the block-level prediction orders it). The simulator predicted a 10% better mean at R = 1024 in BurstGPT W2; **the engine does not show it** (GPU job 3590267, mean / P99 / TTFB P99 in s):

| scenario | A, R = 64 | A, R = 1024 | A + first block first, R = 1024 | Oracle, R = 64 (mean) |
|---|---|---|---|---|
| BurstGPT W2 0.5 | 119.0 / 747 / — | 120.5 / 726 / 402 | 124.4 / 741 / 5.5 | 87.9 |
| BurstGPT W1 0.9 | 35.7 / 456 / — | 37.0 / 526 / 9.5 | 36.6 / 497 / 5.5 | 29.4 |
| Azure code W1 0.5 | 25.6 / 167 / — | 25.8 / 185 / 26.2 | 25.8 / 176 / 6.2 | 23.4 |

  First block first removes the tail of the time to the first block (P99 ≤ 6.2 s) for 0–3% of the mean. TTFB here is the first block.
- **Simulator predictions with the flag (dev_guide 10.24); (2) is not measured on the engine.** (1) A large resident limit should now pay in the heavy burst only (W2: 98.3 → 88.9 s at R = 1024; **engine: 100.2 → 86.9 s**, and the simulator was within 3.5% on all six R = 1024 cells of Section 3a), and there the prediction after the first block, not the admission estimate, is what separates A from the Oracle. (2) The mask-vector prior with a fused probe gains 0.5–2.6% at R = 64 and at most 6.5% at R = 1024. (3) **Plans that are not tied to block boundaries**: today 18.3 of 32 rows are live per forward at saturation, and each block of a request waits for the slowest block in its plan. Plans of 32 forwards in which a row keeps decoding its request give 1.29× capacity and a 38–49% lower mean for A on the schedules of Section 3a (W2 97.9 → 49.6 s, W1 0.9 22.1 → 11.8 s, Azure code 22.7 → 14.1 s); handing a freed row on at once gives 1.35×. **The first is now built (`--decode-plan-forwards`, dev_guide 10.25)**: one request at a time its output is identical to the block-synchronous engine, and the t = 0 capacity is 2.559 req/s at 16 forwards per plan against 2.046 (**1.25×**; 1.23× at 32, 1.16× at 64), with 31 of 32 rows live per forward. **On the arrival schedules (FCFS, plans of 32 forwards, GPU job 3593581; one run per cell)**: BurstGPT W1 0.9 mean 27.5 → **11.7 s** (P90 51.8 → 27.6 s, TTFB P90 28.3 → 4.2 s) and BurstGPT W2 0.5 mean 150.8 → **90.9 s** (P90 329.8 → 201.9 s), i.e. 2.35× and 1.66×; the simulator at the fitted costs had 12.6 and 93.4 s. FCFS with such plans is faster than the Oracle with block-synchronous plans in W1 0.9 (20.7 s). The policies on such plans are being measured at loads relative to the new capacity (dev_guide 10.27; runs pending).
- **Why the simulator was optimistic at large R (dev_guide 10.22).** The engine never batches a prefill with decodes of started requests: each group of arrivals gets a small forward operation of its own (5–6 rows instead of 32). In a burst these take 16–18% of the GPU time for 7–9% of the work (measured on a 9-minute ramp); the simulator charged about 12 ms per prefill. At R = 64 simulator and engine still agree (Section 4). Simulator numbers that rely on new requests joining full batches (large R, the mask-vector probe) are therefore unverified.

## 6. Limits of these results

- One model, one GPU type, one workload mix; baselines on the engine: FCFS and, on the engine of Section 3c, SJF at admission with our estimate.
- Section 3d is the only result from another GPU, a GH200. It checks engine switches, not the scheduler, and uses a mix without LMSYS. Its capacities are two runs each on one node, except one single run; two nodes differed by about 1%.
- Section 3b: capacities are one run each (two runs of the same setting differed by 0.5%). Section 3c: one run per cell, FA4; FCFS, A, A with the mask vector and SJF at admission (no B, no Oracle, no guard, no MLFQ baseline, no R = 1024, no seeds yet).
- Section 0: the guard, R = 1024, B and the Oracle are simulator results until job 3596096 has run, which needs the GPU partition to be open to the user again; the simulator is fitted to one engine run of FCFS and A and was checked on one more job.
- Sections 2 and 3 predate `decode_with_prefill`; with it the baseline is faster and the loads relative to 1.85 req/s are about 15% lighter than named. Section 3a: one run per cell, FA4, three scenarios.
- Bursty runs: one run per cell (no seeds), FA4 only, B not run on Azure code; arrival times only (the traces' request lengths are not used); Azure time axes are scaled.
- Section 5's gap analysis and prior screen are simulator-only; the simulator is validated at R = 64 only.
- The engine Oracle uses step counts from a different run of the same requests.
- P99 is worse than FCFS for every SRPT-like policy near or above capacity, the Oracle included (engine Oracle P99: 0.28–0.69× of FCFS).

