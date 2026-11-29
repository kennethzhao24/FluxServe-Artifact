# FluxServe dp-scheduler: results

Train-free request scheduling for diffusion-LLM serving in FluxServe, on one RTX PRO 6000 per model so far. This file collects the results measured **on the real engine**, and says so wherever a number comes from the simulator instead. Details: [`dev_guide.md`](dev_guide.md) Section 10; prior art: [`dev_note.md`](dev_note.md); the evaluation plan: [`experiment.md`](experiment.md); the current state: [`status.md`](status.md). Last update: 2026-10-28 10:58 (job 3652519 GV1, Section I.1). Before: 2026-10-28 10:26 (jobs 3651214 GM1, Section I.1, and 3652052 SM22, Section I.3). Before: 2026-10-28 01:30 (job 3650518, SR20: LLaDA2.0-mini's mixed workload in request orders 1 and 2, Section I.1). Before: 2026-10-27 22:03 (job 3650512, SM20: LLaDA2.0-mini's mixed workload, order 0, Section I.1). Before: 2026-10-27 18:06 (job 3649537, MI2: the mix's inputs for the three LLaDA models with the fixed admission, Sections I.1–I.3). Before: 2026-10-27 15:12 (jobs 3645474, 3645816, 3646285, 3646791, 3646846: SL21, AI1, AG5, NI1, SN1, the short workload done on all five models and the agents on the frozen engine, Sections I.2, I.3, I.5; job 3646348, MI1: the mix's inputs on LLaDA2.0-mini, its memory gate failed and the admission was fixed, MI2 pending, Sections I.1–I.3). Before: 2026-10-26 12:07 (job 3642279, KT6b: the fused vocabulary step enters LLaDA2.1's and 2.2's engines, Sections I.2, I.3; job 3641545, SG1: Diffusion-Gemma's short workload, part 1, Section I.4; SL2, job 3642981, submitted, Section I.1). Before: 2026-10-26 09:56 (job 3640815, SL1: LLaDA2.0-mini's short workload on the frozen engine, Section I.1). Before: 2026-10-24 17:56 (jobs 3635446, 3636081, J9 / J9b: SGLang against FlowServe on LLaDA2.0-mini; SGLang's chosen limit ran out of memory). Before: 2026-10-24 12:32 (jobs 3633575, 3634005, 3635010, J3c / J3d / GPK: Diffusion-Gemma's standard set on the page pool and its probe with keep). Before: 2026-10-23 18:14 (job 3631927, J12: the static rungs on LLaDA2.0-mini; job 3632149, AG4: agent sessions ordered by session); 12:00 (job 3630919, J11: the repetitions at R = 1024 of the three LLaDA models; job 3631048, GP1c: Diffusion-Gemma's KV as a page pool).

**Organisation (user, 2026-10-18 and 2026-10-19: "每次做完记得将结果按模型填进result.md").** Part I has one section per model: the engine, the calibration artifacts, the estimator, and the scheduling results, those on the **final engine** first (`experiment.md` Section 0.3) and then the **legacy** results on earlier engines, which are ablation evidence and are not mixed with final-engine numbers. Part II is the history in the order it was measured (the former Sections 0–6, unchanged).

**Conventions in every table.** One run per cell unless stated. Ratios are FCFS / policy (> 1 is better than FCFS), over the arrivals after the first 10% of each schedule. Schedules: BurstGPT W2 at 0.5 C (heavy burst), BurstGPT W1 at 0.9 C, Azure code W1 at 0.5 C, Poisson at 0.9 / 0.95 / 1.0 C, with C the engine's capacity at t = 0. "Geometric mean, worst P99" is over the four schedules with a queue (the three bursts and Poisson 1.0). The method's rungs: FCFS → A (prompt vector + kNN retrieval at block boundaries) → + mask vector → + calibrated blend → + guard (γ-Boost, C = 1); Oracle as the bound (`CLAUDE.md`, Method).

# Part I. Results by model

## I.0 Where each model stands (2026-11-01 01:02 CST; engines: `CONFIG.md` Section 1; settings: `setting.md`)

Each model's section starts with the results on its current engine with the complete formula (FS without the guard); everything older follows under "Legacy". Ratios are FCFS / FS of the mean, the first 10% of arrivals excluded.

| model | engine (tree) | C (req/s) | results with the complete formula | next |
|---|---|---|---|---|
| LLaDA2.0-mini (main) | `src_q73`, W4A4 + FP8 KV, B_f 128, R 1,024 | 10.630 | J2 order 0: W2 1.99 (P90 1.09, Oracle 2.27); light load 0.977 / 1.037 / 1.485 at 0.9 / 1.0 / 1.1 C | JH: W2 orders 1–2, Poisson 1.5 C; J5 mix |
| LLaDA2.1-mini | `src_q73` (schedules), W4A4 + FP8 KV, fused vocab | 14.568 (P0's rebase) | J1: W2 2.07–2.19 in three orders (Oracle share 74%); Poisson 0.9–1.0 C losses under debugging (DG1) | JH: Poisson 1.5 C; J5 |
| LLaDA2.2-mini | `src_q73`, W4A4 + FP8 KV, fused vocab | 22.160 (J1's GPU: 1.045 x C) | J1: W2 1.99–2.07 (Oracle share 81%) | JH; J5 |
| Diffusion-Gemma 26B-A4B | `src_q88` (`src_q87`'s code), all fusions, CUTLASS MoE, top-64 self-conditioning, B_f 32, R 128 | 5.899 (GL1 5.880) | P0 order 0: W2 1.78 (P90 1.00) | J3; the mix after its memory path |
| Nemotron-Labs-Diffusion-14B | `src_q88` (`src_q86`'s engine), graphs every 8 rows, plans of 2, fused qkv + norms, FP8 KV | 1.056 | none yet | J4; the mix after its memory path |
| Agents (LLaDA2.2) | `src_q73` + the memory path at R 1,024 | — | AG5 removed (older engine) | JA1 |

The table of 2026-10-22 (the BF16 engines of 2026-10-19) is in `archive/result_historical.md`.

**The scheduler's one formula against its decode term alone (CPU checks, 2026-10-31 by 03:42; `m8/rc/degen_check.py`, `dev_guide.md` Sections 10.245–10.246, whole-prompt costs).** priority = prefill + w × decode (`CONFIG.md` Section 2.1). Short workload: prefill / decode median 0.0078 (LLaDA2.0), 0.0201 (LLaDA2.2), 0.0128 (Gemma), 0.0101 (Nemotron E); two waiting requests ordered differently from the decode term alone in 0.34% / 0.49% / 0.14% / 0.26% of random pairs at w = 1 and 0.56% / 0.97% / 0.42% / 0.54% at w = 0.5; 14–22% at the floor (free rows). SL3's and SL22's FS runs had w 0.72–0.93 on average over their full-row time. The mix (LLaDA2.0, 6,000 requests): prefill > decode for 31% of the requests; 20.5% / 27.5% / 47.5% of the pairs change order at w = 1 / 0.5 / 0.01. The formula has not run on the short workload yet.

## I.1 LLaDA2.0-mini (main model)

**J2 on `src_q73` with the complete formula (job 3666399, 2026-10-31 23:35 to 11-01 01:46, cancelled by the user after request order 0; numbers from its client logs, the first 10% of arrivals excluded, paired bootstrap 95%; `dev_guide.md` §10.258).** Order 0 only. FCFS / FS of the mean: W2 1.988 [1.884, 2.106] (P90 1.087; FCFS / Oracle 2.272); Poisson 0.9 C 0.977 [0.953, 1.004] (P90 0.973), 1.0 C 1.037 [1.008, 1.067] (P90 0.979), 1.1 C 1.485 [1.415, 1.557] (P90 1.103; Oracle 1.509), 1.2 C 1.663 [1.564, 1.775] (Oracle 1.881), 1.3 C 1.701 [1.599, 1.827]. FCFS's mean number of requests beyond the batch of 128: 0 at 0.9 C, 12 at 1.0 C, 81 at 1.1 C. The light-load section uses 0.9, 1.0 and 1.1 C (`setting.md`). Not run: the Oracle's Poisson 0.9–1.0 C, orders 1–2 (JH adds W2's orders 1–2 and Poisson 1.5 C).

**P0 pilot of the complete formula** (job 3665880, `src_q73`, order 0; dev_guide §10.252; `m8/sched/p0_read_3665880.txt`).
- Arms: DC is the three stages with the decode term alone; FS adds the prefill and context terms with row contention 0.9,5.
- All requests completed, with no server error.
- **W2:** FCFS/DC 1.848, FCFS/FS 1.977, **DC/FS 1.070 [1.056, 1.085]**. P90 ratios: DC 1.019, FS 1.085.
- **Poisson 1.0:** FCFS/DC 0.959, FCFS/FS 1.042, **DC/FS 1.087 [1.055, 1.119]**. P90 ratios: DC 0.880, FS 0.961.
- w averages 0.96 over the full-row time. Light-load reference: 0.414 s per output block (Poisson 0.2 C, `m8/sched/slo_ref.json`).


### Legacy (older engines, or the scheduler before the complete formula; history)

**The short workload on the final engine (SL3, job 3659885, 2026-10-29 20:00–22:29; `dev_guide.md` Section 10.204): valid. FS without the guard gains 1.32–2.16× FCFS's mean where requests queue (69–94% of the Oracle's gain) and ties or loses below capacity, where the Oracle does too. These cells replace SL1's and SL2's order-0 cells.** Tree `src_q73`, the engine the user fixed: W4A4 + FP8 KV, R = 1024, B_f = 128, cap 2,048. FCFS, FS (prompt + mask vector + blend, no guard) and the Oracle, order 0; SL1's six schedules on GPU 0 and SL2's six on GPU 1, so each comparison stays on one GPU. capacity90 10.527 / 10.725 req/s, 0.990 / 1.009× C = 10.630 ((c1) holds). Every request completed with no server error; GSM8K 0.904–0.935 ((c2) holds). FCFS / policy, paired bootstrap 95%:

| schedule | FCFS / FS mean | FCFS / FS P90 | FCFS / Oracle mean | FS's share of the Oracle's gain |
|---|---|---|---|---|
| W2 | 1.945 [1.842, 2.055] | 1.058 [1.001, 1.108] | 2.177 | 0.80 |
| W1 | 1.319 [1.272, 1.369] | 1.214 [1.152, 1.290] | 1.339 | 0.94 |
| Azure code | 1.003 [0.988, 1.020] | 0.994 [0.956, 1.033] | 1.033 | – |
| Poisson 0.9 | 0.950 [0.925, 0.976] | 0.965 [0.906, 1.030] | 0.996 | – |
| Poisson 0.95 | 0.843 [0.822, 0.865] | 0.809 [0.768, 0.870] | 0.801 | – |
| Poisson 1.0 | 1.021 [0.998, 1.046] | 0.994 [0.911, 1.060] | 1.007 | – |
| W2 ×1.2 | 1.910 [1.812, 2.016] | 1.009 [0.965, 1.090] | 2.256 | 0.72 |
| W1 ×1.2 | 2.158 [2.028, 2.298] | 1.396 [1.283, 1.579] | 2.571 | 0.74 |
| Azure code ×1.2 | 1.029 [1.011, 1.047] | 0.954 [0.917, 0.995] | 1.075 | 0.38 |
| Poisson 1.1 | 1.408 [1.342, 1.477] | 1.077 [0.980, 1.158] | 1.482 | 0.85 |
| Poisson 1.2 | 1.635 [1.538, 1.738] | 1.084 [0.975, 1.202] | 1.777 | 0.82 |
| Poisson 1.3 | 1.734 [1.623, 1.854] | 1.019 [0.887, 1.146] | 2.061 | 0.69 |

- **(l1) holds** at Poisson 1.2 and 1.3. **(p1) names Poisson 0.95** (P90 0.809). Poisson 0.9's P90, named on the old engine (0.859), is now 0.965 [0.906, 1.030].
- **The gain follows the queue beyond the forward batch** (`m8/short/sl3_queue.py`, CPU, after the job). Under FCFS, the mean number of requests beyond B_f = 128 is 0 at Poisson 0.9 and 0.95, 2–7 at Azure code, Poisson 1.0 and Azure code ×1.2, 67–80 at W1 and Poisson 1.1, and 146–517 at Poisson 1.2–1.3 and the bursts. FCFS / FS rises with it: 0.84–0.95, 1.00–1.03, 1.32–1.41, 1.64–2.16.
- **Below capacity no order helps.** At Poisson 0.9 and 0.95 the system never held more than 128 requests, so every request ran in every forward. The means there follow each run's work, which varies by up to 3.3% for the same requests. FCFS's Poisson 0.95 run did the least work of the eight Poisson 0.95 runs on the two engines.
- Every policy is faster than on the old engine (`src_q59`) in every schedule: new / old mean 0.82–0.99. Without the guard, FS's P99 is 0.35–0.69× FCFS's where requests queue.

**The first forward's mask-vector copy without its host wait (OV7, job 3659844, 2026-10-29 19:36–19:57; `dev_guide.md` Section 10.202): the idle of the plans that copy mask vectors falls by 0.78 ms; `src_q73` is the engine (user: "引擎定在q73").** FS without the guard at Poisson 0.9 C, q72 against q73 on both GPUs. `w_mask` per mask plan (37–38% of FS's plans): 30.0–30.9 ms (q72) → 0.04 ms (q73) ((v1) holds). The idle inside a mask plan: −1.05 / −0.51 ms (GPU 0 / 1), pooled −0.78 ((v2) holds; predicted −0.6 to −0.75); over all plans pooled −0.22 ms (predicted about −0.25). Latency q72 / q73: mean 1.031 [1.011, 1.050], P90 1.042 [0.998, 1.087], with cross-GPU noise of 1.01–1.04 for the same tree.

**LLaDA2.0's masked head with its count known one forward ahead (OV6, job 3659530, 2026-10-29 17:36–18:10; `dev_guide.md` Section 10.200): exact (30 of 30 texts on the BF16 engine), no measurable gain.** The idle inside a plan: q72 − q71 +0.10 ms (FCFS), +0.13 ms (FS); latency q71 / q72 0.978 (FCFS), 1.030 (FS), inside the cross-GPU noise. The masked head's host wait was a few microseconds (the worker spins and launches the head the moment the graph ends); the idle inside a plan is the finished blocks' handling after each done read and the results after the last forward.

**Stage A of the overlap scheduling, the engine thread (OV5, job 3659217, 2026-10-29 16:37–17:07; `dev_guide.md` Section 10.198): the host time between plans falls from 0.93–1.16 to 0.46–0.55 ms per plan; the mean improves 2–5% below capacity.** Tree `src_q71` against `src_q70` at Poisson 0.9 C, FCFS and FS without the guard on both GPUs. Between plans, q71 − q70: FCFS −0.57 ms, FS −0.62 ms ((e1) holds); the gaps' P99 falls from 1.2–1.8 to 0.5–0.6 ms. Latency, q70 / q71: FCFS mean 1.023 [1.006, 1.042], FS mean 1.053 [1.034, 1.073] and P90 1.059 (cross-GPU noise 0.98–1.12). Inside a plan the idle is unchanged for FCFS and 0.1–0.3 ms higher for FS. FCFS / FS: 0.886 on q70, 0.911 on q71.

**The deferred policy updates below capacity (OV4, job 3659000, 2026-10-29 15:03–15:26; `dev_guide.md` Section 10.196): 0.55 ms less host time per plan and 4% lower pooled mean, inside the runs' noise; by the rule written before the job, removed (the user decides). FS without the guard stays 7% behind FCFS at Poisson 0.9 C.** Tree `src_q70`, SL1's Poisson 0.9 C, FCFS, two and three on both GPUs after a warm-up: two / three of the mean 1.042 [1.026, 1.059]; FCFS / two 0.890, FCFS / three 0.927 [0.910, 0.945]; the same configuration differs by up to 13% between the GPUs (output tokens vary 2.7% across runs). Host time per plan: FCFS 0.76–0.92 ms, two 1.65–1.77, three 1.09–1.23. Against SL1's FCFS the old engine's FS without the guard was 0.849.

**The deferred policy updates on the short workload (OV3, job 3658738, 2026-10-29 14:27–14:53; `dev_guide.md` Section 10.194): neither faster nor slower on W1 at k = 1.2; by the rule written before the job, removed (the user decides).** Tree `src_q70`, FS without the guard, three changes against two, the order swapped between the GPUs: two / three of the mean 1.010 [0.997, 1.022], P90 1.000 [0.965, 1.044], inside the GPUs' noise (2–4%). It saves 0.69–1.07 ms of host time per plan (0.8–1.2%). Against SL2's FCFS the fixed engine's FS gains 2.06–2.15× the mean, as SL2's + blend (2.09×).
- **Below capacity, FS's loss to FCFS follows its host time between plans** (CPU, SL1's and SL22's logs, Poisson 0.9 C): the gap is +0.3 (Oracle) to +0.8 (estimator rungs) ms per plan on LLaDA2.0-mini and +0.3 to +1.6 ms on LLaDA2.2-mini. With an elastic batch the latency scales with each plan's fixed time (9.5 / 19.1 ms), so the gap predicts FS's loss (7.1% predicted, 7.2% measured on LLaDA2.0; 6.8% / 8.1% on LLaDA2.2). The admission vector is not the cause. OV4 (above) checked this and did not confirm it.

**FS with the decode work priced by the rows' contention (FS-rc) against SPF on the mix (CW1, job 3654857, 2026-10-28 19:06–22:27; `dev_guide.md` Section 10.180): FS-rc does not reach SPF.**
- SPF / FS-rc of the mean (> 1: FS-rc faster): W2 1.017 [0.967, 1.068], W1 0.882, Azure code 0.878, Poisson 1.0 0.844; geometric mean 0.903 (rule (w2): "matches" needs 0.95).
- Against GM1's FS(mean) on another node, FS-rc is 1–5% faster.
- w ≥ 0.5 for 53% of the time (rows full half of the time). FS-rc keeps the long outputs back (W1 wait 40 s against SPF's 0.2 s), and the long contexts gain (17 against 33 s).
- Every request completes, and accuracy is within the tolerances.

**SGLang with an FP8 KV cache (VL1, job 3663452, 2026-10-30 16:50–18:22; `dev_guide.md` Section 10.216): it adds no capacity to SGLang.** Same prompts, decoding, arrival times and cap as SC1; SG256 with `--kv-cache-dtype fp8_e4m3`.
- Capacity at t = 0 on one node: SGLang FP8 KV 4.402 req/s against SGLang BF16 4.629 (0.951×); **FF / SGLang FP8 KV = 2.392** (FF 10.530, 0.991× CI1's). SGLang's 256 running requests fit its BF16 pool, so the smaller cache buys nothing.
- Under load, SC1's SGLang BF16 / SGLang FP8 KV of the mean: 0.978, 0.979, 1.046, 1.044 at Poisson 2–5 and 1.001 in W2 (SGLang FP8 KV 9.9 / 14.2 / 21.0 / 31.2 s and 93.5 s; SC2's FB 7.3 / 9.3 / 10.6 / 12.2 s and 32.9 s).
- Every request completed; GSM8K 0.924 (capacity) and 0.925–0.937 (schedules).

**FlowServe against SGLang 0.5.22 (SC1, job 3654850, 2026-10-28 16:04–19:06; `dev_guide.md` Section 10.177): the full system serves 2.35× SGLang's capacity; the equal-numerics engine (FB) ran with a configuration error and is void.** Same prompts, decoding (block 64, threshold 0.95), arrival times and cap of 2,048 output tokens.
- Capacity at t = 0: FF FCFS 10.444 req/s (0.982× CI1's, so the node is normal) against SG256's 4.436 (SG128 3.690): **FF / SG256 = 2.354**.
- BurstGPT W2 at J1's scale, SG / FF FCFS: mean 16.74 [16.10, 17.41], P90 15.71, TTFB P90 162.4, P99 8.09 [7.78, 8.75] (SG256 93.6 / 220.2 / 304.6 s, FF 5.6 / 14.0 / 37.7 s). SG256 is above its capacity in W2's peaks; FF is not.
- Sustained rate (Poisson): SG256 3 req/s, FF FCFS 10, FF FS 12. FF's mean at 6 req/s, 5.2 s, is below SG256's at 2 req/s, 9.7 s.
- GSM8K 0.906–0.937 over the 25 runs; no SG256 run more than 0.03 below FB FCFS.
- **Equal numerics (SC2, job 3655599, same node; `dev_guide.md` Section 10.183):** FB (BF16 weights and KV, FA4 reading the pages) serves **1.471× SG256's capacity** (6.604 against 4.491 req/s), so the full system's 2.37× is 1.47× from the engine and 1.61× from W4A4 + FP8 KV. SG / FB FCFS of the mean: 1.33, 1.50, 2.09 and 2.66 at 2–5 req/s, and 2.84 in W2 (3.63 with FS); sustained rate 5 req/s against SGLang's 3. FB's forward at 128 rows takes 73 ms against SGLang's 108 ms.
  - SC1's own FB ran without `--fa4-sm120-paged-kv` at `max_model_len` 32,768, so FA4 copied each row's window in every layer (196 ms per forward). Those runs are void and replaced by SC2's.
- Beside the rules, FCFS / FS on FF: 0.939 [0.911, 0.967] at 8 req/s, 0.918 [0.889, 0.949] at 10 and 1.124 [1.084, 1.167] at 12. FS costs 6–8% of the mean below capacity (10.44), as on SL1's Poisson schedules, and gains above it.

**FS against SPF with the guard as the controlled variable (GV1, job 3652519, 2026-10-28 07:23–10:48; `dev_guide.md` Section 10.174): FS does not beat SPF either way.** SPF / FS of the mean (> 1: FS faster), without the guard: 1.042 [0.991, 1.103] (W2), 0.921 (W1), 0.864 (Azure code), 0.980 (Poisson 1.0), geometric mean 0.949; with the guard on both: 1.039, 1.013, 0.853, 0.948 (0.960). SPF's P99 is lower in both (SPF / FS of the P99 0.75–0.88 without, 0.57–0.87 with). The guard costs each policy a few percent of the mean and rescues SPF's long contexts (P99 454 → 238 s in W1). Every request completes; accuracy matches.

**The Gittins index on the mix (GM1, job 3651214, 2026-10-28 01:11–04:39; `dev_guide.md` Section 10.172): it loses to the mean, and SPF still beats FS.** Order 0, one node; FCFS / policy of the mean, geometric mean over the four schedules: FS(mean) 1.143, FS(gittins) 1.048, SPF 1.285. FS(mean) / FS(gittins) 0.917 on the mean and 0.969 on the P99, so rule (g1) fails and the mean stays. SPF / FS(mean) 0.840–0.930 with every interval below 1 (geometric mean 0.889), so GV1 (FS and SPF both without and both with the guard) runs. The Gittins index of a long output falls to 4 forwards while 204 remain (the neighbours' samples clamp at one forward); the mean stays at 592–678. Every request completes and accuracy matches FCFS's.

**The mixed workload over three request orders (SR20, job 3650518, 2026-10-27 21:51 – 10-28 01:11, with SM20; `dev_guide.md` Section 10.171).** FCFS / FS of the mean, median [min, max] over the orders: W2 1.426 [1.375, 1.433], W1 1.269 [1.185, 1.372], Poisson 1.0 1.210 [1.117, 1.337] (each a claim by the rule), Azure code 0.951 [0.948, 0.979] (no claim); geometric mean 1.178 / 1.169 / 1.267. FS's P99 is 1.15–1.60× FCFS's on every schedule (medians 0.752, 0.698, 0.866, 0.624). Every request completes, no run retracts, and accuracy matches FCFS's. SPF and the Oracle ran in order 0 only (SM20: SPF 1.312, Oracle 1.595). GM1 (job 3651214) tests the Gittins index on the same mix.

**The mixed workload, order 0 (SM20, job 3650512, 2026-10-27 18:00–21:22; `dev_guide.md` Section 10.162): FS beats FCFS on the mean where requests queue, but SPF beats FS, and FS's tails are worse than FCFS's.** FCFS / FS of the mean: 1.426 [1.386, 1.507] (W2), 1.269 (W1), 0.951 [0.938, 0.984] (Azure code), 1.117 (Poisson 1.0), geometric mean 1.178; the P90 (0.78–0.94) and the P99 (0.62–0.86) are below 1 on all four schedules. Shortest prompt first (SPF) reaches 1.312 and beats FS on all four (SPF / FS of the mean 0.84–0.98), the Oracle 1.595 (FS has 30% of its gain). Per class, FS speeds the short requests (1.03–2.31×) and the long contexts (0.92–1.53×) and slows the long outputs (0.66–0.87×). Every request completes, no run retracts (at most 476 residents), accuracy matches FCFS's, and FCFS's capacity is 4.106 (0.984× MI2's). The cause is the estimator: a long output's estimate stops falling in its second half (684 at 90% of its blocks, against 205 forwards still to go and the Oracle's 59), so nearly finished long outputs get rows last (206–225 s in service against the Oracle's 140–150 s); and the arrival estimate ranks the short requests with τ 0.25. SR20 (orders 1 and 2) runs since 21:51.

**The mixed workload's inputs again, with the fixed admission (MI2, job 3649537, 2026-10-27 16:23–17:55; `dev_guide.md` Section 10.161): the memory path works.** On 640 pages the stress check (80 long outputs, 30 long contexts, 50 short requests at t = 0) retracts 5 times (853 pages written back, 1,094 loaded back), completes every request, never releases a request while one is retracted, and never runs one request alone while others wait (MI1: 1,699 plans). **C = 4.172 req/s on the mix** (0.996× MI1's), δ 0.851 ms; the capacity run's accuracy matches the eager trace (GSM8K 0.990 vs 0.941, LongBench 34.4 vs 33.9). SM20 (job 3650512) runs FCFS, FS, SPF and the Oracle on it.

**The mixed workload's inputs (MI1, job 3646348, 2026-10-27 06:22–07:25; `dev_guide.md` Section 10.158): valid inputs, but the memory path's gate failed, and the fix is in MI2.** Mooncake × DeepSeek-R1 requests (46% short, 45% long context, 8% long output), the frozen engine + SplitKV + the host tier + `--kv-admission memory`.
- Every request completed (calibration 1,200, the evaluation trace 6,000, the stress check 300, the capacity run 1,000), no server error, no drop; 1–6% end at the cap per class (long contexts 4–6%).
- **C = 4.190 req/s** on the mix (0.394× the short workload's 10.630); δ 0.837 ms; the prefill fit 0.004662 ms per token + 0.000375 ms per token per 1,000 of context (R² 0.998; 127 ms for a 16k-token prompt). Mask vector at layer 16 (τ 0.73). Oracle table: 6,000 requests.
- Accuracy on the memory path matches the eager trace (capacity run: GSM8K 0.951 vs 0.941, LongBench 34.3 vs 33.9, length score 18.0 vs 17.1). The eager trace: GSM8K 0.920, LongBench 31.6, length score 18.9.
- **Rule (x5) failed: the stress check (3,000 pages) never retracted**, so SM20 and SR20 did not run. The records showed two faults of the admission rule (tree `src_q63`): it counted the allocator's free pages, which leave out the pages the native tree keeps from finished requests (1,699 of 3,537 plans held new requests with at most one resident), and it counted no pending prefill (the native token size is the whole prompt; 996 of 1,000 requests released at once). Fixed in `src_q64`.
- MI2 (job 3649537, chained by `m7/chain52.sh`) measures LLaDA2.0's capacity steps again with the fix and runs a stress check that must retract (80 long outputs on 640 pages); MI1's traces, profiles and Oracle table stay. Then SM20 and SR20.

**The short workload at loads where requests queue (SL2, job 3642981, 2026-10-26 18:07–21:47; `dev_guide.md` Section 10.155): FS pays where requests queue; rule (l1) holds.** SL1's engine and schedules with the arrivals k times as fast (Poisson 1.0 at k = 1.1, 1.2, 1.3; W2, W1 and Azure code at 1.2), the whole ladder, three request orders for FCFS and FS.
- (c1) FCFS's capacity at t = 0 is 10.240 req/s, 0.963× CI1's C: outside 3% (SL1's server 0.981×); the loads are stated against CI1's C. (c2) Every request of the 60 runs completed with no server error; 2.7–3.5% end at the cap; GSM8K 0.899–0.945, no run more than 0.03 below FCFS's.
- **The Poisson sweep, FCFS / FS of the mean (median over three orders):** 0.933 (k = 0.9), 0.927 (0.95), 0.905 (1.0), **1.224 (1.1), 1.403 (1.2), 1.403 (1.3)**; every interval at k ≥ 1.1 lies above 1. FS's P99 is 17–29% above FCFS's there (median ratio 0.856, 0.810, 0.778). The Oracle: 1.64, 1.81, 2.00 (order 0).
- The traces at 1.2×: W2 **1.618** (k = 1: 1.614), W1 **1.495** (1.072), Azure code 1.048 (1.011). FS's geometric mean over the six schedules: 1.391 / 1.321 / 1.347 in orders 0 / 1 / 2.
- The ladder over the six (order 0): A 1.532, + mask 1.613, + blend 1.641, FS 1.391, Oracle 1.830. **A, + mask and + blend pass the rung rule** (SL1: none); the guard fails it (0.848: +18.0% of the mean for a P99 1.07–2.22× better than + blend's).
- The queue is for the 128 rows of a forward, not for slots (no wait for a slot outside W2). FCFS's full-batch share 0.74–0.79 at Poisson 1.1–1.3 and 0.90 in W1 × 1.2, against 0.56 and 0.43 at k = 1.
- By the decision written before the job, LLaDA2.0-mini's evaluation shows the load sweep (FCFS, FS and the Oracle against the load) beside the headline cells, and the account reads "the gain is where requests queue".

**The short workload on the frozen engine (SL1, job 3640815, 2026-10-25 23:38 – 10-26 03:24; `dev_guide.md` Section 10.147): valid; the gain is the W2 burst's, and the Oracle's headroom is 1.30×.** W4A4 + FP8 KV, R = 1024, B_f = 128, output cap 2,048, schedules at CI1's C = 10.630.
- (c1) FCFS's capacity at t = 0 is 10.424 req/s (0.981× C). FS's is 1.068× FCFS's, because it finishes its short requests first (capacity90 counts the first 90%); its batch ends later. (c2) Every request of the 52 runs completed with no server error; 2.6–3.6% end at the cap; GSM8K 0.903–0.937, no run more than 0.03 below FCFS's.
- **FS / FCFS of the mean, median over three request orders [min, max]:** W2 **1.614** [1.559, 1.678], W1 1.072 [0.969, 1.150], Azure code 1.011 [1.007, 1.015], Poisson 1.0 0.905 [0.891, 1.145]. Geometric mean 1.104 / 1.138 / 1.178 in orders 0 / 1 / 2 (RW2 at B_f 32: 1.406 / 1.358 / 1.270). P99 ratio: 0.826, 0.760, 0.986, 0.931 (medians).
- The ladder over S1, S2, S3, S6 (order 0): A 1.172, + mask 1.211, + blend 1.202, FS 1.104, **Oracle 1.296** (J1, BF16: 1.62). No rung passes the rung rule: S3–S5 have nothing to reorder. The guard buys W2's and W1's P99 (1.31×, 1.48× + blend's) for 10.5% and 16.7% of the mean.
- Why: a policy chooses only when the forward cannot take every runnable row or a request waits for a slot. FCFS waits for a slot only in W2 (25% of the requests more than 1 s). With 128 rows a forward the batch is full for 0.43 of W1's time and 0.08 of Azure code's, against 0.69 and 0.46 at B_f 32 (RW2), and their gains are gone (1.39 → 0.97, 1.35 → 1.01, order 0). At Poisson 1.0 the rungs without the guard tie FCFS, and the guard raises the TTFB P90 to 9.6 s (FCFS 4.3, + blend 2.3).
- What this means for the plan: the user chose runs at higher load (2026-10-26, "加一组实验看看吧"). **SL2** (job 3642981, read: above; `dev_guide.md` Sections 10.150, 10.155) runs SL1's schedules faster: Poisson 1.0 at 1.1, 1.2, 1.3× (1.09, 1.19, 1.29 C) and the three traces at 1.2×, with the whole ladder and three request orders for FCFS and FS. Its rule (l1), written before the job: FS pays where requests queue if FCFS / FS (mean) is at least 1.10 at 1.2× and 1.3× (median over the orders, order 0's interval above 1).
- The W4A4 experts (KT6b, job 3642279; `dev_guide.md` Section 10.148): no variant of b12x (M tiles 64, 32) or FlashInfer's `sm12x` path is faster at the engine's 8,192 tokens (1.59–2.64× slower); the experts stay on b12x. A forward of 128 rows takes 46.6 ms: BF16 GEMMs 21.1, the experts 12.9, norms 3.9, copies 3.5, attention 1.4, the fused step 0.9.

**The short workload's inputs with the cap of 2,048 (CI1, job 3640495; PI1B, job 3640261; SplitKV's check KT5, job 3640680; 2026-10-25; `dev_guide.md` Section 10.144).** Frozen engine (W4A4 + FP8 KV, R = 1024, B_f = 128), output cap 2,048, window 32,768.
- **C = 10.630 req/s** (the completion rate of the first 90%; n / makespan 9.326), δ = 0.370 ms per row-forward. Schedules: `m8/short/llada20_c2k/arr` (c1063); SL1 runs on them.
- Every request completed (614, 5,845, 1,000), with no server error. 3.0–3.4% end at the cap and carry 18.6% of the output tokens. Output tokens: mean 374, p50 255, p99 2,048; 6.7% above 1,024.
- Mask vector at layer 13 (τ 0.569 / 0.580). The Oracle table holds 5,845 requests (40,201 blocks). GSM8K in the evaluation trace: **0.916** (capped BS1: 0.916).
- PI1B: with two pages of margin at the window, the uncapped traces lose no request (5,845 / 5,845; 1.0% end at the window); GSM8K 0.920. These products (`llada20_f25`) are kept for reference.
- **SplitKV (KT5): exact and adopted for long contexts.** FP8 SplitKV passes at every count; per layer at one row it is 4.7× faster at 4k positions and 8.8× at 32k. On the engine, 40 LongBench requests of 23k tokens one at a time take 1.45× less time (0.556 → 0.384 s) and 200 at concurrency 8 take 1.16× less. The short workload replays no split graph, and its C moves by −1.0%. SplitKV enters the long-context and mixed workloads' engine (`--fa4-split-kv-min-len 4096`).
- **The W4A4 engine is not bitwise reproducible across servers.** Two servers decoded only 3 of 30 texts identically, although no split graph ran. b12x's MoE adds the eight experts' outputs with BF16 atomics in arrival order. Accuracy is unaffected.

**The short workload's inputs without a cap (PI1, job 3639993; PI1B, job 3640261 running; `dev_guide.md` Sections 10.138–10.139).** On the frozen engine (W4A4 + FP8 KV, R = 1024, B_f = 128) with no output cap (window 32,768):
- **1.0% of the requests run to the window** (10 of 1,000 at t = 0, 32,704 tokens each) and carry 44.8% of the output tokens. The mean output is 729 tokens (329 with the old cap of 1,024), p99 19,871; 6.6% of the outputs are above 1,024.
- **C = 10.276 req/s**, newly defined as the completion rate of the first 90% at t = 0 (`m8/short/capacity90.py`). n / makespan gave 4.295, because a runaway's own decode (233 s) set the makespan. δ = 0.374 ms per row-forward. Schedules: `m8/short/l20/arr` (c1028).
- Mask vector at layer 13 (τ 0.570 / 0.579). GSM8K in the evaluation trace: 0.945 over the completed requests (capped BS1: 0.916).
- PI1's eager trace engine lost 99 of 5,845 evaluation requests (and 2 of 614 calibration) to forwards that overran the page table at the window. Fixed in tree `src_q58`; PI1B repeats both traces. The runs (SL1: headline + ladder) are chained after it (`m7/chain42.sh`).

**Two engine options checked (KT4, job 3639538; `dev_guide.md` Section 10.137).**
- **The device plan loop** works: 7,024 device plans, texts one at a time identical. It gains nothing (capacity 0.998× the host loop's with the full head, which itself is 0.964× the masked head's), so it is not adopted.
- **SplitKV** (FA4 on SM120) is exact. Per layer it is 17.5× faster at one row with 32k positions, 4.6× at four rows and 1.0–1.4× at 16–32 rows, and gives nothing at 1,024 positions. It is not wired into the engine; that is the user's call for the long-context and mixed workloads.

**The engine of the new runs (BS1, BS2, jobs 3639424 and 3639479, 2026-10-25; `dev_guide.md` Section 10.135).** W4A4 + FP8 KV keep the accuracy: GSM8K 0.916 (BF16 0.914, KT3). Capacity at t = 0, R = 1024, by forward batch: 6.838 (B_f 32), 9.294 (64), 10.741 (128), 10.985 (256) req/s; **B_f = 128 chosen** (3.11× the BF16 engine at 32), 67.5 ms per plan against 37.3 at 32. Every new run has no output cap (EOS or a window of 32,768). Its runs are planned (`experiment.md` Section 2.0).

**The headline on the W4A4 engine (RW2, job 3638415, 2026-10-25; `dev_guide.md` Section 10.128): valid.** J1's final engine at R = 1024, B_f = 32 with NVFP4 W4A4 experts (tree `src_q55`: the BF16 experts freed, 14,318 KV pages; b12x's kernels warmed before serving). C = 5.949 req/s (1.73× the BF16 engine's 3.432), δ = 0.702 ms, mask layer 12. FCFS / FS of the mean (P99 ratio):

| order | W2 | W1 | Azure code | Poisson 1.0 | geo | worst P99 | BF16 engine's geo |
|---|---|---|---|---|---|---|---|
| 0 | 1.80 (0.90) | 1.39 (0.72) | 1.35 (0.82) | 1.15 (0.76) | 1.406 | 0.72 | 1.366 |
| 1 | 1.82 (0.90) | 1.31 (0.69) | 1.32 (0.79) | 1.09 (0.80) | 1.358 | 0.69 | 1.349 |
| 2 | 1.72 (0.91) | 1.30 (0.66) | 1.32 (0.82) | 0.89 (0.68) | 1.270 | 0.66 | 1.348 |

- Rules (w0)–(w3) hold: the experts freed and no kernel compiled after the warm-up; every request of the 24 schedule runs completed, no server error; C within 3% of KT3's W4A4 arm (1.018); the geometric mean above 1.0 in every order.
- The mean over the three orders is 1.345 against the BF16 engine's 1.354 (−0.7%); the worst P99 ratio is W1's, 0.66–0.72 (BF16 0.66–0.69). Order 2's Poisson 1.0 (0.89) is where the order decides whether a queue builds, as in J11 (BF16 1.13 / 1.07 / 1.02). GSM8K over the 24 runs 0.898–0.923 (BF16 0.899–0.925).
- So the W4A4 engine serves 1.73× the request rate with the same gain from FS. By option 2 this is LLaDA2.0-mini's headline; the ablations below keep the BF16 engine.

**Engine.** Capacity at t = 0 (1000 requests): 2.031 req/s block-synchronous → 2.55 with plans of 1 or 16 forwards → 2.870 with plans of 2 forwards and the fused step (job 3594567, texts identical one request at a time) → 3.33 with SGLang's MoE table as well (job 3607495, exact) (Part II, Sections 3b and 3h). The final engine adds the masked head (+3%, job 3595039). **Final engine (job 3614145): 3.432 req/s**, texts one at a time 60 / 60 identical to the block-synchronous engine (job 3593581), GSM8K at concurrency 32 50 / 54, `fused_exact_overflow` 0, guard step δ = 1.20 ms per row-forward.

**sm_120 kernels and engine options (KT1, job 3637338; KT2, job 3637392; 2026-10-24; `dev_guide.md` Sections 10.117–10.118).** Candidates, not in the engine under test.
- *Where the time goes* (profile of 10 plans of 32 rows under a burst): kernels run 97.4% of the wall time, 36.0 ms per forward; the Triton MoE GEMM is 61.1% of it, the other GEMMs 19.1%, copies 8.7%, attention 3.8%.
- *FP8 KV cache* (`--kv-cache-dtype fp8_e4m3`, FA4 PR #2980's FP8 attention): GSM8K 0.902 against BF16's 0.908 on the 1,219 requests (−0.007, within the 0.02 rule), twice the KV pages (13,008 against 6,503), the same capacity at t = 0 (3.741 req/s both): the pool does not bind at R = 1024, B_f = 32. A candidate option by its rules.
- *The masked head* again: 30 / 30 texts equal to the full head's, capacity 1.024× (3.469 against 3.389 req/s on one GPU).
- *The device plan loop* (`--decode-device-loop`): both servers and the plan graph's GPU test crashed in the driver while instantiating the WHILE graph; nothing measured. Diagnosed in KT3 (job 3637594, pending).
- *NVFP4 experts, one layer*: b12x W4A16 runs in 0.69–0.85× the Triton BF16 MoE's time at T ≤ 2,048 (1.07× at 4,096; rule (u3), ≤ 0.75× at 2,048, fails); W4A4 in 0.35–0.42×, with a layer error of 0.20 against BF16 (W4A16 0.14). The end-to-end accuracy of both is KT3's (QF1 stopped in its PRETEST on a wrong test).
- *SplitKV* (PR #2980's, FP8 paged, one layer): 6.9× faster at batch 1 with 32K of KV, 1.3–1.9× at batch 4, equal from batch 16. Our BF16-paged overlay did not compile in KT1; its fixed version runs in KT3.

**NVFP4 experts end to end, SplitKV, the plan graph (KT3, job 3637594, 2026-10-25; `dev_guide.md` Section 10.121).** On J1's engine at R = 1024, GSM8K on the 1,219 requests and the capacity at t = 0:
- BF16 0.914, 3.458 req/s; **W4A4 0.911 (−0.003), 5.843 req/s (1.69×)**; W4A16 0.918 (+0.004), 3.957 req/s (1.14×). (q1) and (q2) hold for both modes; 3 / 30 texts one at a time equal BF16's; the experts take 8.0 GiB against 28.5.
- *SplitKV*, our BF16-paged overlay (`sm120_splitkv2`): compiles, but is wrong for paged batches above 1 and for FA4's heuristic split counts ((c2), (c3) fail); not a candidate. At batch 32 a correct SplitKV would be 1.20–1.44× faster per attention call for 4K–32K of KV and 1.02× at 1K.
- *The device loop*: WHILE runs here when the round's nodes are all kernels (PyTorch-captured too); a memcpy node in the round crashes the driver; plain graphs without a conditional node run.

**The headline on the W4A4 engine (RW1, job 3637893, 2026-10-25; `dev_guide.md` Section 10.124): not valid.** C = 5.874 req/s, δ = 0.700 ms, mask layer 12 (τ 0.616). FCFS / FS of the mean, geo over the four schedules: 1.317 / 1.306 / 1.265 in orders 0 / 1 / 2 (BF16 engine 1.366 / 1.349 / 1.348), worst P99 ratio 0.61–0.74. Rule (w1) fails: FCFS dropped 13 and 2 of W2's 3,874 requests in orders 1 and 2 ("KV cache exhausted"). The W4A4 server never freed the BF16 experts (`models/llada2.py` keeps views of them), so its KV cache had 2,649 pages against BF16's 6,504 (about 14,900 expected). Fixed in tree `src_q55`; RW2 (job 3638415, submitted 2026-10-25 11:06) runs the table again (valid: the block at the top of this section) (`dev_guide.md` Section 10.125).

**Against SGLang (J9, job 3635446; J9b, job 3636081; `dev_guide.md` Section 10.111).** SGLang 0.5.22 with the same decoding (block 64, threshold 0.95) and `--mem-fraction-static` 0.55. Capacity at t = 0 (1,000 requests): FlowServe FCFS at R = 1024, B_f = 32: 3.472 req/s (J9; 3.449 in J9b); SGLang 1.990 / 2.919 / 3.890 / 4.599 / 4.915 req/s at 32 / 64 / 128 / 256 / 512 running requests, out of GPU memory at 1024. J9b ran SGLang's schedules at its best limit, 512, but both servers ran out of GPU memory in W2 after about 970 of 3,874 requests and returned nothing for the other schedules: **no valid end-to-end comparison yet** (J9's own SGLang runs fell back to 64 and are not one either). FlowServe's side in J9: FCFS / FS of the mean W2 1.85, W1 1.30, Azure code 1.33, Poisson 1.0 1.15. Next proposed: SGLang at 256 (J9c) and FlowServe with B_f = 64 / 128.

**Against DWS: discipline and estimator (J13, job 3636347; `dev_guide.md` Section 10.115; `experiment.md` D.1, D.2).** DWS has no public code, so its two parts are compared one at a time on J1's engine and schedules (request order 0, C = 3.432 req/s). DWS's discipline is non-preemptive SJF at admission with aging (×0.9 per 30 s) at R = B_f = 32. The trained predictor is DWS-style: MiniLM fine-tuned on the 614 calibration prompts, out of fold, with Kendall τ 0.42 at admission against our prompt vector's 0.34. FCFS's capacity at R = 64 was 3.480 req/s, within 2% of J1's (rule (c)). Every request completed, and every admission of the two trained-predictor runs took the table's estimate (rule (t)). Mean / P99 (s) and FCFS at R = 64 / cell of the mean:

| configuration | W2 | W1 | Azure code | Poisson 1.0 | geo |
|---|---|---|---|---|---|
| FCFS, R = 64 (J1) | 136.7 / 354 | 18.5 / 62 | 15.9 / 56 | 11.6 / 41 | 1.000 |
| DWS's discipline, FS's estimator, R = 32 | 93.8 / 450 | 15.4 / 151 | 13.1 / 81 | 10.6 / 70 | 1.234 |
| Oracle-SJF (true totals), R = 32 | 57.0 / 578 | 12.5 / 113 | 11.4 / 67 | 9.7 / 56 | 1.558 |
| FS, trained predictor for stages 1–2, R = 1024 | 80.7 / 449 | 15.3 / 93 | 12.4 / 71 | 9.8 / 47 | 1.327 |
| FS, R = 1024 (J2c) | 74.8 / 397 | 15.6 / 97 | 12.2 / 72 | 9.9 / 47 | 1.350 |
| FS, trained admission prior, R = 64 | 85.4 / 457 | 15.2 / 95 | 11.9 / 66 | 10.0 / 48 | 1.317 |
| FS, R = 64 (J1) | 91.8 / 397 | 15.2 / 89 | 12.2 / 68 | 9.5 / 44 | 1.303 |
| Oracle, R = 1024 (J2c) | 54.9 / 578 | 11.9 / 124 | 11.0 / 81 | 9.3 / 54 | 1.623 |

- *The discipline (rule (d1) does not hold).*
  - Measure: DWS's discipline / FS at R = 1024, same estimator, ratio of means. Geo 1.095 against the pre-registered 1.10; per schedule W2 1.255, W1 0.986, Azure code 1.076, Poisson 1.0 1.078. So the mean gain of FS's discipline is not claimed.
  - Where the two disciplines differ most is the tail. DWS's discipline has 1.13, 1.56, 1.13 and 1.50× FS's P99. Without preemption, its aging lets long requests wait: W1's P99 is 151 s against FCFS's 62 s.
  - Against FS at R = 64 in Poisson 0.9 and 0.95: 1.010 and 1.024 (P99 0.97, 0.94).
- *A perfect estimate at admission without preemption* (Oracle-SJF) has 0.867 of FS's mean at R = 1024 (W2 0.763), but 1.46× its P99 in W2. This is the bound of DWS's discipline: above FS on the mean, at a tail cost.
- *The estimator (rule (d2) holds).*
  - Measure: FS with the trained predictor in place of stages 1–2 (blend and guard kept) / FS at R = 1024. Geo 1.017 ≥ 1.00: W2 1.079, W1 0.981, Azure code 1.016, Poisson 1.0 0.995 (P99 1.13, 0.96, 0.98, 1.00).
  - The train-free stages are as good overall and 7.9% better in W2. The mask vector after the first forward (τ 0.62) outweighs the better admission estimate, as J12 found.
- *Where admission decides (R = 64; (d2b), reported).* The trained admission prior with our mask vector and blend has W2 0.930 of FS's mean but a 1.15× P99; geo 0.989. The P99 is also higher in W1 (1.07) and Poisson 1.0 (1.09).
- DWS as a whole ("re-implemented") and DWS's discipline on A's estimator are in J14 (rules (d3), (d1A)), below.

**Against DWS as a whole (J14, job 3637397, 2026-10-24/25; `dev_guide.md` Section 10.123; `experiment.md` D.3, D.1).** DWS re-implemented = DWS's discipline (non-preemptive SJF at admission with aging, R = B_f = 32) with the fine-tuned MiniLM predictor and nothing of ours. (c) holds (FCFS at R = 64 3.46 req/s), (t) holds, every request completed. DWS / FS at R = 1024, ratio of means (P99 ratio):

| order | W2 | W1 | Azure code | Poisson 1.0 | geo | FCFS / DWS | FCFS / FS |
|---|---|---|---|---|---|---|---|
| 0 | 1.150 (1.29) | 0.922 (1.66) | 1.039 (1.13) | 1.011 (1.20) | 1.027 | 1.314 | 1.350 |
| 1 | 1.159 (1.29) | 0.876 (2.09) | 1.034 (1.13) | 0.978 (0.98) | 1.007 | 1.305 | 1.314 |
| 2 | 1.116 (1.24) | 0.894 (1.85) | 1.065 (1.34) | 1.012 (0.98) | 1.018 | 1.307 | 1.331 |

- **(d3) does not hold**: FS's mean is 0.7–2.7% better (geo), not the pre-registered 10%; DWS is better in W1 (8–12%), FS in W2 (12–16%).
- FS's P99 is 1.13–2.09× better in every schedule except Poisson 1.0 in orders 1 and 2 (0.98).
- **(d1A) does not hold**: DWS's discipline / A + guard on A's estimator, geo 1.009 (P99 ratios 1.16, 1.74, 1.15, 1.46).

**Estimator, held out** (5845 evaluation requests; Kendall τ of the estimate against the remaining forwards, 400k random pairs; `dev_guide.md` Sections 10.53, 10.57; paper Figure 5):

| finished blocks b | 1 | 2 | 3 | 4 | 5 | 6 | pooled 1..6 |
|---|---|---|---|---|---|---|---|
| mask vector alone (P_b) | 0.542 | 0.515 | 0.498 | 0.460 | 0.426 | 0.400 | 0.501 |
| retrieval with the mask prior (R_b) | 0.461 | 0.525 | 0.535 | 0.548 | 0.569 | 0.567 | 0.539 |
| **calibrated blend (FlowServe)** | **0.542** | **0.556** | **0.568** | **0.573** | **0.583** | **0.581** | **0.576** |

Blend weights w_b = 0.05, 0.50, 0.55, 0.70, 0.70, 0.85 (chosen out of fold on the 614 calibration requests only).

**How much calibration the estimator needs** (P.L20.10 offline; CPU job 3617821, `m5/calib_sensitivity.py`, `m5/wl/stats/calib_sensitivity.json`; `dev_guide.md` Section 10.65). Random subsets of the 614 calibration prompts, five draws each. Both models are fitted as the engine fits them, and the blend weights are calibrated out of fold on the subset. Kendall τ on the 5845 held-out requests; mean [min–max] over the draws:

| calibration prompts | arrival (prompt vector) | first forward (mask vector) | b = 1 | b = 3 | b = 6 |
|---|---|---|---|---|---|
| 100 | 0.168 [0.064–0.202] | 0.545 [0.517–0.568] | 0.444 [0.374–0.475] | 0.444 [0.400–0.494] | 0.433 [0.377–0.484] |
| 200 | 0.279 [0.223–0.317] | 0.576 [0.566–0.588] | 0.483 [0.463–0.501] | 0.496 [0.472–0.534] | 0.507 [0.477–0.533] |
| 400 | 0.329 [0.317–0.344] | 0.615 [0.610–0.623] | 0.537 [0.532–0.546] | 0.559 [0.554–0.565] | 0.561 [0.558–0.567] |
| 614 (all) | 0.338 | 0.618 | 0.542 | 0.568 | 0.581 |

- The 614 row reproduces Figure 5 and the weights above.
- 400 prompts come within 0.003–0.020 of all 614 at every stage, with a spread of at most 0.03 over draws.
- The mask vector needs the least calibration: with 100 prompts it ranks better (0.545) than the prompt vector with all 614 (0.338).
- *Across datasets* (two datasets calibrate, 214–400 prompts; τ on the held-out requests of the other two, "unseen", and of the same two, "seen"):
  - The prompt vector does not transfer: unseen 0.03–0.20 against seen 0.25–0.38.
  - The mask vector and the block stages transfer in four of the six splits: unseen first-forward τ 0.54–0.63, at or above seen in three.
  - They fail in the two splits where the calibration has only one kind of task. Code + math tested on instructions + chat: first forward 0.311, b = 3 0.088. Instructions + chat tested on code + math: 0.194, 0.252 at b = 1.
  - So the calibration set has to cover the kinds of task the service sees. One code or math set and one open-ended set sufficed here.
  - The seen τ is measured within two datasets, a narrower population than the full split, so it is lower than the table above.

**The estimate before the first forward, per layer** (CPU job 3618447, `m5/layer_curve.py`; `dev_note.md` Section 15.6). The admission estimate fitted on each layer's calibration vectors, Kendall τ at b = 0 on the 5845 held-out requests; cost of a probe that runs the prompt to that layer and drops its KV, mean per request (estimate from the AG1 prefill fit):

| layer | 0 | 3 | 5 | 8 | 10 | 11 | 12 | 13 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt mean | 0.339 | 0.409 | 0.442 | 0.498 | 0.523 | 0.530 | 0.526 | 0.531 | 0.490 | 0.436 |
| mask mean (needs block 0's first forward too) | – | 0.373 | 0.450 | 0.566 | 0.595 | 0.621 | 0.618 | 0.608 | 0.575 | 0.479 |
| probe cost, prompt / mask (ms) | 0 / – | 0.13 / 0.31 | 0.22 / 0.52 | 0.35 / 0.83 | 0.44 / 1.04 | 0.48 / 1.14 | 0.52 / 1.24 | 0.57 / 1.35 | 0.70 / 1.66 | 0.87 / 2.07 |

Layer 0 of the prompt is stage 1 and layer 12 of the mask is stage 2. Every point costs under 0.5% of the requests' own work on this workload (prompts of 50 tokens at the median).

**Final-engine results: the ablation ladder** (job 3614242, 2026-10-19 02:17–13:45; `experiment.md` P.L20.0–4; schedules `m5/arrivals/llada20/*c343.npy`, C = 3.432 req/s; guard step δ = 1.20 ms; one run per cell; `dev_guide.md` Section 10.62). FCFS / policy, mean / P99:

| policy | BurstGPT W2 0.5 | BurstGPT W1 0.9 | Azure code W1 0.5 | Poisson 0.9 | Poisson 0.95 | Poisson 1.0 | geometric mean, worst P99 |
|---|---|---|---|---|---|---|---|
| FCFS: mean / P99 (s) | 136.7 / 353.9 | 18.5 / 61.9 | 15.9 / 55.6 | 7.9 / 31.9 | 8.6 / 33.6 | 11.6 / 41.0 | |
| A | 1.65 / 0.59 | 1.33 / 0.41 | 1.31 / 0.68 | 0.97 / 0.92 | 1.02 / 0.90 | 1.21 / 0.62 | 1.36, 0.41 |
| + mask vector | 1.68 / 0.58 | 1.41 / 0.54 | 1.38 / 0.69 | 0.99 / 0.93 | 1.01 / 0.89 | 1.21 / 0.77 | 1.41, 0.54 |
| + calibrated blend | 1.70 / 0.59 | 1.41 / 0.50 | 1.39 / 0.71 | 0.98 / 0.94 | 1.02 / 0.87 | 1.22 / 0.79 | 1.42, 0.50 |
| **+ guard C = 1 (the complete method)** | **1.49 / 0.89** | **1.21 / 0.69** | **1.30 / 0.82** | 0.98 / 0.93 | 1.00 / 0.89 | **1.22 / 0.92** | **1.30, 0.69** |
| Oracle | 2.47 / 0.61 | 1.56 / 0.53 | 1.45 / 0.73 | 0.99 / 0.92 | 1.03 / 0.88 | 1.24 / 0.75 | 1.62, 0.53 |

- *The pre-registered reading* (`experiment.md` Section 2.1: a rung helps if its mean ratio over the row above is above 1 in at least four of the six schedules and the geometric mean over the six is above 1). A over FCFS helps (5 of 6, 1.228). The mask vector over A helps (4 of 6, 1.024), and it raises the P99 ratio by ×1.34 in W1 and ×1.25 in Poisson 1.0. The blend over the mask vector helps by the rule (4 of 6), but only by 0.4% (1.004); that is well inside the spread between request orders below. The guard does not help the mean (2 of 6, 0.942): it raises the mean latency by 14% (W2), 16% (W1) and 6% (Azure code) for P99 ×1.51 (W2), ×1.37 (W1), ×1.16 (Azure code) and ×1.18 (Poisson 1.0).
- *Share of the Oracle's gain in the mean* (W2, W1, Azure code, Poisson 1.0): A 66 / 70 / 75 / 89%; + mask vector 68 / 82 / 87 / 88%; + blend 69 / 82 / 89 / 93%; the complete method 55 / 49 / 74 / 94%. The Oracle's own worst P99 ratio is 0.53: without a guard, an exact SRPT also starves.
- *TTFB P90 in W1:* FCFS 33.0 s, A 2.3 s, + blend 3.6 s, the complete method 23.1 s, Oracle 2.3 s.
- *Under Poisson 0.9 and 0.95* every policy is within 3% of FCFS's mean (0.97–1.03): no queue to reorder.
- *Repetitions* (request orders 1 and 2; the complete method over FCFS, mean / P99): W2 1.50 / 0.89 and 1.47 / 0.91; W1 1.22 / 0.69 and 1.28 / 0.71; Azure code 1.30 / 0.79 and 1.31 / 0.84; Poisson 1.0 1.00 / 0.79 and 1.00 / 0.89. Geometric mean 1.24 and 1.25 (order 0: 1.30), worst P99 ratio 0.69 and 0.71. Poisson 1.0's gain depends on the order: FCFS's mean is 11.6, 10.3 and 9.2 s over orders 0, 1, 2, and the complete method's 9.5, 10.3 and 9.2 s.
- *Checks.* Capacity at t = 0 (1000 requests): FCFS 3.463 (GPU 0) and 3.426 (GPU 1) req/s, the complete method 3.432 and 3.455 on the same GPUs, within 1% of FCFS either way (the policy costs no throughput; job 3614145: 3.432). GSM8K 0.899–0.937 in all 52 scenario runs. `fused_exact_overflow` 0 in every run. Blend weights at server start as calibrated (mask prior 0.05, 0.50, 0.55, 0.70, 0.70, 0.85; prompt prior 0.5, 0.7, 0.75, 0.85, 0.75, 0.9).
- *Offline batch* (P.L20.12, from the same job's capacity runs: 1000 evaluation requests at t = 0, all 1000 counted; `dev_guide.md` Section 10.65). GPU 0 / GPU 1:

  | | 50% finished | 90% finished | all finished | mean latency |
  |---|---|---|---|---|
  | FCFS | 139.5 / 134.4 s | 252.3 / 253.6 s | 288.6 / 291.8 s | 140.6 / 139.9 s |
  | complete method | 83.5 / 83.6 s | 225.2 / 224.6 s | 291.3 / 289.4 s | 102.2 / 101.9 s |

  The batch finishes at the same time, within 1%. Half of it is done 1.61–1.67× sooner, and the mean latency is 1.37× lower. The summaries' means over the last 900 requests are 154.5 / 153.8 against 113.0 / 112.7 s, also 1.37×.
- *SLO attainment* (same job; `m5/slo_report.py`, definition fixed before reading: latency ≤ k × (F + 1) × t₁, with F the request's forwards in the evaluation trace and t₁ = 10.11 ms per one-row forward from FCFS's 14,746 one-row plans; warm-up 10% left out; `dev_guide.md` Section 10.65). Attainment at k = 5, request order 0, with the ratio to FCFS:

  | policy | W2 0.5 | W1 0.9 | Azure code 0.5 | Poisson 0.9 | Poisson 0.95 | Poisson 1.0 |
  |---|---|---|---|---|---|---|
  | FCFS | 0.210 | 0.389 | 0.491 | 0.920 | 0.815 | 0.592 |
  | A | 0.561 (2.67×) | 0.828 (2.13×) | 0.753 (1.54×) | 0.938 | 0.932 | 0.908 (1.54×) |
  | + blend, no guard | 0.566 (2.69×) | 0.833 (2.14×) | 0.783 (1.60×) | 0.944 | 0.932 | 0.916 (1.55×) |
  | **complete method** | **0.414 (1.97×)** | **0.656 (1.69×)** | **0.714 (1.46×)** | 0.946 (1.03×) | 0.917 (1.13×) | **0.853 (1.44×)** |
  | Oracle | 0.630 (2.99×) | 0.874 (2.25×) | 0.821 (1.67×) | 0.951 | 0.940 | 0.914 (1.55×) |

  - The complete method against FCFS of the same request order, geometric mean over the four schedules with a queue: 1.63, 1.47 and 1.50× in orders 0, 1, 2.
  - At k = 7 it is 2.09 / 1.50 / 1.40 / 1.33× in order 0 (W2, W1, Azure code, Poisson 1.0).
  - At k = 3 every policy meets only 8–22%, because a forward with 30 or more rows takes about 4.5 times a single row's.
  - Under Poisson 0.95 the mean is unchanged (1.00×) while attainment rises 1.13×: the short requests meet their tighter SLOs.
  - The guard gives up part of the attainment that ordering alone reaches (2.69 → 1.97× in W2) for the tail.
- *Cost of the policy* (P.L20.11, same job; `FLUX_PLAN_TIMING` over each server's whole run: the six schedules and its capacity run).
  - Host time per plan of 2 forwards: `plan_ms` + `post_ms` = 0.039 + 0.104 ms under FCFS, 0.091 + 0.298 ms under the complete method. That is 0.25% and 0.66% of the GPU time per plan (58 ms on average).
  - In plans with at least 30 rows, `post_ms` is 0.175 against 0.484 ms, i.e. +0.31 ms on a 76 ms plan (0.4%).
  - A, + mask and + blend sit between the two (0.53–0.62%). The Oracle, which only looks its table up, is at 0.32%.
  - The guard recomputes γ and every key once per second (median interval 1.03 s) and sends them all. That is a median of 30 priorities per second, P90 255 and at most 1000 (the capacity run with 1000 requests in the system).
  - Together with the capacities above (within 1%), the policy costs no measurable throughput.
- *Against the legacy engine below:* A 1.65 / 1.33 / 1.31 / 1.21 now against 1.67 / 1.49 / 1.32 / 1.16 before (W2, W1, Azure code, Poisson 1.0). The mask vector with the guard was 1.48 / 1.28 / 1.30 / 1.16 at P99 0.90 / 0.74 / 0.81 / 0.85; the complete method is now 1.49 / 1.21 / 1.30 / 1.22 at P99 0.89 / 0.69 / 0.82 / 0.92.

**The arrival probe on the engine (PR1)** (job 3618878, 2026-10-20 04:10–10:24; `m5/submit_probe1.sh`, tree `src_q31`, `dev_guide.md` Sections 6.10 and 10.70). The complete method FS with native admission; FS with admission in the adapter and no probe (the control, gate `queue:100000`); FS + probe of every waiting request (8 probe slots, gate `always`); FS + probe with the cost gate (`cost:0.02:8`). J1's engine, schedules and δ. Mean / P99 (s):

| schedule | FS | control (adapter, no probe) | FS + probe | FS + probe, cost gate |
|---|---|---|---|---|
| BurstGPT W2 0.5, order 0 | 90.4 / 394 | 88.9 / 390 | **81.0 / 418** | 80.0 / 416 |
| BurstGPT W2 0.5, order 1 | 96.4 / 408 | | **86.3 / 431** | |
| BurstGPT W2 0.5, order 2 | 103.3 / 418 | | **91.2 / 441** | |
| BurstGPT W1 0.9 | 15.6 / 92 | 15.0 / 88 | 16.5 / 111 | 16.0 / 105 |
| Azure code W1 0.5 | 12.2 / 66 | 12.1 / 66 | 12.3 / 70 | 12.2 / 70 |
| Poisson 0.9 | 8.0 / 34 | | 8.1 / 34 | |
| Poisson 0.95 | 8.5 / 37 | | 8.6 / 37 | |
| Poisson 1.0 | 9.9 / 47 | 9.9 / 47 | 9.8 / 46 | 9.7 / 46 |

- *The pre-registered reading* (`m5/probe1_read.py`; rules r1–r4 in the script, written before the job): **the rung fails.**
  - (r1) The control is within ±1.7% of FS in W2, Azure code and Poisson 1.0, but 4.0% below it in W1 (rule ±3%); the 30 texts one at a time are identical. The same FS configuration differs between J1 and PR1 by up to 4.9% (Poisson 1.0: 9.47 against 9.93 s; W1 15.24 against 15.63 s), so this miss is within the run-to-run spread.
  - (r2) In W2 FS + probe / FS of the mean is 0.896, 0.895 and 0.883 in request orders 0, 1, 2 (rule ≤ 0.95: met), and of the P99 1.061, 1.058 and 1.053 (rule ≤ 1.05: missed). W1 changes by +5.4% in the mean and +21% in the P99 (rule ±3%: missed); Azure code and the three Poisson schedules stay within ±1.4%.
  - (r3) Capacity at t = 0: 3.415 against 3.426 req/s (−0.3%; rule 2%: met). The mean latency of that batch falls from 113.0 to 102.5 s.
  - (r4) Probes started (reported) per schedule: W2 2414 (2331) of 3874 requests; W1 1167 (1112) of 5424; Azure code 845 (798) of 4000; Poisson none (no queue). Waiting requests when a probe starts, median / P90 / maximum: W2 332 / 595 / 687, W1 58 / 90 / 100, Azure code 15 / 54 / 79. GSM8K 0.908–0.935 in all 24 scenario runs.
- *Why the mean falls in W2* (`m5/probe1_scale.py`): the probe ranks the waiting requests it reaches by their mask vector, Kendall τ 0.53 against the true output (their prompt-vector priority: 0.23).
- *Who gains and who pays* (`m5/probe1_who.py`; all requests, paired by arrival; quintiles of the true output, FS → FS + probe):
  - W2: 57.2 → 14.0 s (−76%), 60.1 → 45.4 (−25%), 54.9 → 49.9 (−9%), 77.5 → 79.0 (+2%), 161.3 → 180.3 s (+12%). The 39 requests above the P99 have about 950 output tokens in both runs. The probe's sharper estimates move the large requests further back; the guard's boost b(s) falls with the estimate s, so C = 1 protects them less than it did with the prompt vector's compressed estimates (an explanation, not a measurement).
  - W1: 4.0 → 2.7 s (−32%) for the smallest fifth, +2 to +10% for the other four. The change is in the time to the first block (TTFB 7.3 → 8.0 s on average); the time after it is unchanged (7.9 → 8.0 s). Against the control, the four larger fifths lose 8–14%.
- *The probe's GPU time* (`m5/probe1_cost.py`; the forwards' `exec_ms`, per schedule): W2 +8.2 s (+0.5%, 3.4 ms per probe), W1 +14.3 s (+0.8%, 12.3 ms per probe), Azure code +2.1 s (+0.1%). The model of the cost (prefill fit + one plan) gives about 3.7 ms. In W1 the GPU computes for 97% of the schedule's span, so the probes' time adds directly to a queue that is short (at most 100 waiting) and gives the reordering little to win.
- *SLO attainment* (`m5/slo_report.py` with J1's FCFS and t₁): at k = 7 in W2, FS 2.10× FCFS's and FS + probe 2.33× (orders 1 and 2: 2.02 → 2.33×, 1.86 → 2.29×); at k = 5 1.98 → 1.99×. W1 at k = 7: 1.47 → 1.48×. The probe raises the share of requests within their SLO where it lowers the mean, and leaves W1's unchanged.
- *Against the simulator* (`dev_guide.md` Section 10.68: 88.0 → 72.7 s in W2, P99 unchanged, other schedules within 2%): the engine gains less in W2 (−10 to −12%), and the P99 rise and W1's loss do not appear in the simulator.
- *The cost gate* (`cost:0.02:8`: below 8 waiting requests only those whose probe costs at most 2% of their estimated work) differs from probing always only where fewer than 8 wait, which is rare where probes start: W2 80.0 / 416, W1 16.0 / 105.

**The arrival probe behind a queue gate (PR2)** (job 3621342, 2026-10-20 12:51–17:19; `m5/submit_probe2.sh`, tree `src_q31`, `dev_guide.md` Section 10.74). FS1 and FS2 = the complete method with the guard at C = 1 and 2 (native admission); PQ1 and PQ2 = the same with 8 probe slots behind the gate `queue:128` (probes start only while at least 2R = 128 requests wait). W2 in request orders 0, 1, 2; W1 0.9 for FS1 and PQ1. Mean / P99 (s), W2:

| order | FS1 | PQ1 | FS2 | PQ2 |
|---|---|---|---|---|
| 0 | 91.7 / 397 | 80.7 / 417 | 104.2 / 377 | 92.3 / 397 |
| 1 | 98.5 / 413 | 86.7 / 433 | 111.5 / 389 | 98.7 / 407 |
| 2 | 104.8 / 423 | 90.8 / 436 | 116.1 / 402 | 103.4 / 420 |

- *The pre-registered reading* (`m5/probe2_read.py`, rules q1–q4): **PASS**. (q1) W2's mean PQ1 / FS1 0.880, 0.880, 0.867 (rule ≤ 0.95); (q3) its P99 1.0498, 1.0492, 1.0316 (rule ≤ 1.05: met, by a hair in orders 0 and 1); (q2) no probe starts in W1, where PQ1 is within 2.2% of FS1 in the mean and 3.2% in the P99 (15.8 against 15.4 s, 92 against 90 s); (q4, not needed for PASS) at FS1's P99 the probe's mean, interpolated between PQ1 and PQ2, is 1.002, 0.975, 0.968 of FS1's (rule ≤ 0.95): missed.
- *What it means:* with the gate the probe no longer costs W1, and in the heaviest burst it trades 12–13% of the mean for 3–5% of the P99; it does not move the guard's mean–P99 frontier, since the probe with the guard at C = 2 lands on FS1's point (PQ2 / FS1: mean 1.006, 1.002, 0.987; P99 0.998, 0.986, 0.994). The guard at C = 2 alone costs 11–14% of the mean for 5–6% of the P99 (FS2 / FS1).
- *Who gains* (W2, order 0, quintiles of the true output, FS1 → PQ1): 58.1 → 14.5 s, 60.4 → 44.1, 55.9 → 50.5, 78.6 → 79.1, 164.3 → 179.7 s, as in PR1.
- Probes per W2 server: 2175–2300 started of 3874 requests. GSM8K 0.914–0.922; every request completed in every run.

**The guard's frontier, DWS's aging and the leave-one-out (J2a)** (job 3621599, 2026-10-20 17:24 to 2026-10-21 03:24; `m5/submit_l20j2a.sh`, `m5/j2a_read.py`; `dev_guide.md` Section 10.77). J1's tree, schedules and δ, request order 0; every request completed in all 36 runs, GSM8K 0.905–0.933. Mean / P99 (s):

| | BurstGPT W2 0.5 | BurstGPT W1 0.9 | Azure code W1 0.5 | Poisson 1.0 |
|---|---|---|---|---|
| FCFS (J1) | 136.7 / 353.9 | 18.5 / 61.9 | 15.9 / 55.6 | 11.6 / 41.0 |
| no guard (J1's + blend) | 80.5 / 601.1 | 13.1 / 122.7 | 11.5 / 78.6 | 9.5 / 52.2 |
| guard C = 0.5 | 84.4 / 438.2 | 14.4 / 104.4 | 11.8 / 71.8 | 9.6 / 51.9 |
| **guard C = 1 (the complete method, J1)** | **91.8 / 397.1** | **15.2 / 89.2** | **12.2 / 67.7** | **9.5 / 44.3** |
| guard C = 2 | 104.6 / 376.9 | 18.4 / 83.1 | 13.2 / 62.3 | 10.4 / 45.0 |
| guard C = 4 | 120.6 / 375.5 | 19.6 / 75.8 | 14.2 / 58.9 | 11.2 / 43.5 |
| DWS's aging (×0.9 per 30 s) instead of the guard | 87.1 / 431.3 | 13.9 / 132.3 | 11.5 / 75.5 | 9.6 / 60.7 |
| − stage 2 (no mask vector) | 92.8 / 394.2 | 17.6 / 90.6 | 13.0 / 66.1 | 10.9 / 48.1 |
| − blend | 92.3 / 396.5 | 15.9 / 91.4 | 12.3 / 67.7 | 10.2 / 49.8 |
| − preemption (R = B_f = 32) | 99.6 / 414.7 | 18.0 / 94.0 | 13.8 / 68.2 | 11.3 / 48.4 |
| FCFS, block-synchronous engine | 270.6 / 588.5 | 193.3 / 320.6 | 30.8 / 94.5 | 96.3 / 153.2 |
| − stage 2, block-synchronous engine | 203.7 / 622.3 | 163.4 / 398.1 | 25.1 / 107.9 | 81.7 / 203.1 |

- *The guard's constant.* C = 1 lies on the mean–P99 frontier in all four schedules and is the best point under Poisson 1.0. The P99 has a floor above FCFS's: C = 4 buys nothing over C = 2 in W2 (375.5 against 376.9 s), and in W1 C = 2 already gives up the whole mean gain (18.4 s) with the P99 at 1.34× FCFS's. No C reaches FCFS's tail in W1.
- *DWS's aging* is 1.7% above the guard's frontier in W2 and 1.1% below it in Azure code (inside the spread); in W1 and Poisson 1.0 its P99 is no better than with no guard (its 30 s period is longer than most waits there).
- *The probe (PR2) on this frontier* (W2, order 0): at C = 1 it has 0.914 of FS's mean at the same P99 (interpolated between C = 1 and 0.5); at C = 2, 1.001.
- *Leave-one-out at R = 64.* In W2 the mask vector and the blend change nothing (1.010, 1.005 of the mean), and the order of admission alone gives 83% of FS's mean gain over FCFS (− preemption). Where the queue is short they matter: the mask vector 6.5–15.6% of the mean, the blend 0.7–8.2%, preemption 13–19% (the order of admission alone gives 56% of the gain in Azure code, 15% in W1, 14% in Poisson 1.0).
- *The plans.* At the final engine's loads the block-synchronous engine is overloaded in W1 and Poisson 1.0; in W2 and Azure code the plans halve the mean (FCFS 0.505 and 0.516 of the block-synchronous engine's), and the policy's own gain over FCFS is similar on either engine (1.47× against 1.33×, 1.22× against 1.23×).

**Load sweep, a larger resident limit, plan length, engine breakdown and calibration size (J2b)** (job 3622842, 2026-10-21 03:24–11:51; `m5/submit_l20j2b.sh`, `m5/j2b_read.py`; `dev_guide.md` Section 10.78). Every request completed in all 44 scenario runs and 8 capacity runs; GSM8K 0.911–0.947.

- *A larger R* (FS, mean / P99 in s, and against FS at R = 64):

  | | FS, R = 64 (J1) | FS, R = 256 | FS, R = 1024 | FCFS (J1) / FS at R = 1024 |
  |---|---|---|---|---|
  | W2 | 91.8 / 397.1 | 77.8 / 395.9 (0.847 / 0.997) | **74.8 / 397.8 (0.814 / 1.002)** | **1.83× / 0.89×** |
  | W1 | 15.2 / 89.2 | 15.3 / 94.7 (1.003 / 1.062) | 15.8 / 97.1 (1.035 / 1.088) | 1.17× / 0.64× |
  | Azure code | 12.2 / 67.7 | 12.1 / 70.1 (0.992 / 1.036) | 12.1 / 69.7 (0.993 / 1.029) | 1.31× / 0.80× |

  In W2, where hundreds of requests queue at R = 64, R = 1024 takes 18.6% off the mean at the same P99 (FCFS / FS 1.49× → 1.83×). In W1 and Azure code, whose queues at R = 64 are short, the mean does not move and the P99 rises 3–9%. No retraction occurred at R = 1024. Which step carries W2's gain is J2c's ladder.
- *Poisson load sweep* (FCFS / FS of the mean, P99): 0.5 C 1.00, 0.99; 0.7 C 0.98, 0.99; 0.8 C 0.99, 0.98; 0.9 C 1.01, 0.88; 1.0 C 1.13, 0.85; 1.1 C 1.19, 0.72; 1.2 C 1.45, 0.70. The Oracle: 1.00–1.04× up to 0.9 C, then 1.23×, 1.78×, 2.53×; A: 1.17×, 1.45×, 1.70× with P99 0.70×, 0.30×, 0.20×. Below capacity nothing has a queue to reorder; above it the guard keeps FS's P99 at 0.70–0.72× of FCFS's where A's falls to 0.20–0.30×. FS's share of the Oracle's mean gain at 1.0, 1.1, 1.2 C: 0.61, 0.36, 0.51.
- *Plan length*: capacity T = 1 3.382, T = 2 3.463 / 3.426 (J1), T = 4 3.469, T = 8 3.494 req/s; FS at T = 4 and 8 within 3% of T = 2 in W2 and W1, at T = 1 4% (W2) and 13% (W1) worse in the mean. T = 2 stays.
- *Engine breakdown* (capacity at t = 0, req/s): block-synchronous 1.843 → + decode with prefill 2.031 → + plans of 2 forwards 2.607 → + fused step 2.859 → + masked head 2.932 → + MoE table 3.463 / 3.426 (J1): 1.86–1.88× in all, the plans the largest step (×1.28).
- *Calibration size* (FS with profiles from 200 / 400 of the 614 requests, one draw each; mean / P99 against 614): W2 1.148 / 0.980 and 1.047 / 0.985; W1 1.102 / 0.930 and 1.028 / 1.007. 400 requests come within 3–5% of the full calibration.

**The ablation ladder at a large resident limit (J2c)** (job 3624350, 2026-10-21 11:51–19:50; `m5/submit_l20bigr.sh`, `m5/j2c_read.py`; `dev_guide.md` Section 10.79). J1's tree, schedules, profiles and δ, request order 0; R = 1024 instead of 64, and FS also at R = 256. Every request completed in all 28 scenario runs; GSM8K 0.907–0.935. FCFS at R = 64 (J1) / policy of the mean, at R = 64 (J1) → at R = 1024; in brackets of the P99 at R = 1024:

| | W2 | W1 | Azure code | Poisson 1.0 |
|---|---|---|---|---|
| FCFS | 1.00 → 0.97 (0.99×) | 1.00 → 0.96 (0.97×) | 1.00 → 0.99 (0.98×) | 1.00 → 1.04 (1.02×) |
| A | 1.65 → 1.79 (0.59×) | 1.33 → 1.33 (0.36×) | 1.31 → 1.31 (0.58×) | 1.21 → 1.15 (0.55×) |
| + mask vector | 1.68 → **2.11** (0.60×) | 1.41 → 1.42 (0.45×) | 1.38 → 1.38 (0.65×) | 1.21 → 1.18 (0.73×) |
| + blend | 1.70 → **2.12** (0.59×) | 1.41 → 1.46 (0.47×) | 1.39 → 1.40 (0.65×) | 1.22 → 1.23 (0.79×) |
| FS | 1.49 → **1.83** (0.89×) | 1.21 → 1.19 (0.64×) | 1.30 → 1.30 (0.77×) | 1.22 → 1.18 (0.87×) |
| Oracle | 2.47 → 2.49 (0.61×) | 1.56 → 1.55 (0.50×) | 1.45 → 1.44 (0.68×) | 1.24 → 1.25 (0.76×) |
| FS at R = 256 | 1.74 (0.89×) | 1.21 (0.67×) | 1.31 (0.79×) | 1.12 (0.80×) |

- *The account holds (rule m1)*: the steps after the prompt (A → + blend) gain 10.4% of the mean at R = 1024 against 4.0% at R = 64 (geometric mean of the four schedules), 17.9% in W2. FCFS and the Oracle do not change with R: an estimate that is exact at admission needs no large R, the estimates that improve after the first forward do. At R = 1024 the blend reaches 89–95% of the Oracle's gain in the mean (69–93% at R = 64).
- *Rule (m2)*, written before the job: W2's mean −18.6% (rule: at least −10%) and the other means at most +4.1% (rule: at most +5%), but the worst P99 ratio against FCFS is 0.640 (W1) against a threshold of 0.644 (J2b's run of the same cell: 0.637). The miss is smaller than the spread of that ratio between runs of one configuration in effect: 0.637–0.671 over the four runs at R = 256 and 1024 in W1, where no request waits for a slot at either limit. FS at R = 256 (read post hoc) misses on Poisson 1.0's mean (+9.4%), where no request waits at any R and four runs of FS range 9.47–10.36 s; it differs from R = 1024 only in W2, where it is 4–5% worse.
- *The main configuration* (user, 2026-10-21): R = 1024 for ordinary inference. After admission a request is re-ordered with its first forward's mask vector and its block statistics, i.e. with more information than its prompt gives; where the prefill fills the memory and R can only be 16 or 64, the arrival probe is the solution.
- *Where a large R pays*: only where requests wait for a slot at R = 64. FS's mean wait for admission at R = 64 is 69 s in W2, 2.6 s in W1, 1.1 s in Azure code and nothing in Poisson 1.0; at R = 1024 no request waits. A large R costs no capacity (at t = 0: FCFS 3.503, FS 3.531 req/s; at R = 64 3.43–3.46).
- *Repetitions at R = 1024 (J11)* (job 3630919, 2026-10-22 19:58 to 2026-10-23 05:02; `m5/submit_l2rep1024.sh`, `m7/j11_read.py`; `dev_guide.md` Section 10.98). FS's geometric mean (FCFS / FS of the mean, four queued schedules) 1.366 / 1.349 / 1.348 in request orders 0 (J2c) / 1 / 2, worst P99 ratio 0.66 / 0.69 / 0.68 (W1); W2 alone 1.88 / 1.82 / 1.80. At R = 64 (J1) the same orders give 1.303 / 1.242 / 1.255. FS at R = 1024 / at R = 64 of the same order: W2 0.814 / 0.844 / 0.848, the other schedules 0.947–1.041. **J2c's rule m2 is met in orders 1 and 2** (worst P99 ratio against FCFS at R = 64 0.010 and 0.026 below R = 64's, against 0.054 in order 0), so J2c's miss was run-to-run variation. Every request completed; GSM8K 0.899–0.925.

**The static rungs and the ladder at R = 256 (J12)** (job 3631927, 2026-10-23 08:04–14:36; `m7/submit_l20static.sh`, tree `src_q39`, `m7/j12_read.py`; `dev_guide.md` Section 10.102; the external review's question: is a prompt predictor with SRPT enough?). P-static = the prompt vector's estimate less the forwards spent, no refresh at block boundaries; M-static = the same after the first forward's mask vector has replaced the estimate. J1's schedules, profiles and δ, request order 0; FCFS's capacity at R = 64 3.433 req/s (rule (c): within 2% of J1's). Every request completed in the 24 schedule runs. FCFS at R = 64 (J1) / policy of the mean, geometric mean over the four schedules, W2 in brackets; the rungs other than P-static and M-static from J1 and J2c:

| rung | R = 64 | R = 256 (W2 only) | R = 1024 |
|---|---|---|---|
| FCFS | 1.000 (1.00) | (1.00) | 0.988 (0.97) |
| P-static (prompt vector + SRPT) | 1.325 (1.60) | (1.60) | 1.328 (1.60) |
| A (+ plain retrieval at boundaries) | 1.365 (1.65) | (1.72) | 1.376 (1.79) |
| M-static (mask vector, no refresh) | 1.414 (1.69) | (2.02) | 1.502 (2.10) |
| + mask vector (+ plain retrieval) | 1.410 (1.68) | (1.97) | 1.487 (2.11) |
| + blend | 1.419 (1.70) | (2.03) | 1.519 (2.12) |
| FS | 1.303 (1.49) | (1.74) | 1.350 (1.83) |
| Oracle | 1.623 (2.47) | (2.46) | 1.623 (2.49) |

- *A prompt predictor with SRPT* is 78% of + blend's gain over FCFS at R = 64 and 63% at R = 1024.
- *What R = 1024 adds is the mask vector's*: the rungs fixed at admission do not change with R (W2: P-static 1.60, the Oracle 2.47–2.49), the ones that learn after the first forward do (M-static 1.69 → 2.02 → 2.10 at R = 64, 256, 1024). Rule (s1) (the mask vector's gain at R = 1024 at least twice R = 64's, geometric mean) is missed by 0.003 (13.1% against 2 × 6.7%); per schedule it grows in W2 (5.8% → 31.8%) and W1 (9.0% → 14.3%), where requests wait for a slot at R = 64, and not in Azure code and Poisson 1.0.
- *The block statistics add 1.1%* on top of the mask vector at R = 1024, in all four schedules (rule (s2) holds), and only with the calibrated blend: plain retrieval after the mask vector is 1.0% worse than no refresh.
- *Tails*: without the guard every rung's P99 in W1 is 114–185 s against FCFS's 61.9 s, the worst P-static's (182.5 s at R = 64, 185.1 s at R = 1024); the guard brings it to 89.2 s (R = 64) and 96.8 s (R = 1024).

**Legacy results, engine of 2.870 req/s without the MoE table and the masked head** (jobs 3594643, 3595039, 3596096; `dev_guide.md` Sections 10.27, 10.29, 10.44). FCFS / policy, mean / P99:

| policy | BurstGPT W2 0.5 | BurstGPT W1 0.9 | Azure code W1 0.5 | Poisson 1.0 |
|---|---|---|---|---|
| A, R = 64 | 1.67 / 0.59 | 1.49 / 0.41 | 1.32 / 0.67 | 1.16 / 0.54 |
| A + mask vector, R = 64 | 1.72 / 0.59 | 1.58 / 0.51 | 1.39 / 0.68 | 1.18 / 0.69 |
| guard C = 1 (A + guard) | 1.46 / 0.90 | 1.25 / 0.78 | 1.25 / 0.81 | 1.08 / 0.85 |
| mask vector + guard C = 1 | 1.48 / 0.90 | 1.28 / 0.74 | 1.30 / 0.81 | 1.16 / 0.85 |
| guard C = 2 | 1.27 / 0.94 | 1.09 / 0.86 | 1.15 / 0.91 | 1.06 / 0.93 |
| B (DWS aging) | 1.48 / 0.84 | 1.40 / 0.55 | 1.32 / 0.72 | 1.20 / 0.67 |
| A + mask vector, R = 1024 | 2.13 / 0.60 | 1.62 / 0.50 | 1.39 / 0.62 | 1.19 / 0.73 |
| mask vector + guard C = 1, R = 1024 | 1.81 / 0.92 | 1.31 / 0.71 | 1.31 / 0.79 | 1.08 / 0.78 |
| Oracle, R = 64 | 2.52 / 0.62 | 1.74 / 0.50 | 1.47 / 0.72 | 1.22 / 0.76 |

- Under Poisson 0.9 and 0.95, A is 0.98× and 1.02× of FCFS's mean, and every policy 1.01–1.03× in job 3596096 (no queue to reorder).
- Share of the Oracle's gain in the mean (W2, W1, Azure code): A 67 / 77 / 76%; A + mask vector at R = 1024 88 / 90 / 88%.
- TTFB P90 in W1: FCFS 51.6 s, A 3.0 s, guard 27.2 s.
- GSM8K 0.908–0.933 in all 48 scenario runs of job 3596096; capacity unchanged by the policies (2.852–2.862 req/s).
- *SLO attainment of A* (job 3594643; `m5/slo_report.py`, latency ≤ k × (F + 1) × t₁, t₁ = 10.02 ms; ratio to FCFS at k = 3 / 5 / 7): W2 1.10 / 2.18 / 2.95, W1 1.22 / 2.32 / 2.23, Azure code 1.15 / 1.47 / 1.52, Poisson 0.9 0.80 / 1.07 / 1.02, 0.95 0.86 / 1.24 / 1.13, 1.0 1.31 / 1.59 / 1.46. At k = 3 both policies meet 2–10%: a forward with 30 or more rows takes 4.5 times a single row's (45.0 against 10.0 ms, FCFS's timing log).
- The guard's reading rule (`dev_guide.md` Section 6.8) gave a frontier, not a default: geometric mean of the mean ratios A 1.399 at a worst P99 of 0.41, B 1.347 at 0.55, guard C = 1 1.252 at 0.78, C = 2 1.140 at 0.86.

## I.2 LLaDA2.1-mini

**J1 on `src_q73` with the complete formula (job 3666314, 2026-10-31 18:20–23:34; `dev_guide.md` Section 10.255; reader `m8/sched/j1_read_3666314_m21.txt`): the current short-workload result, replacing SL21 for the paper.** C 14.568 (P0's rebase; FCFS's t = 0 capacity 14.937 = 1.025 x C). FCFS / FS of the mean, orders 0 / 1 / 2: W2 2.145 / 2.065 / 2.194 and W1 1.253 / 1.322 / 1.234 (gains in every order); Azure code 0.999 / 0.961 / 0.948 and Poisson 0.95 0.962 / 0.913 / 1.022 (no clear difference); **Poisson 0.9 0.883 / 0.961 / 0.883 and Poisson 1.0 0.875 / 0.956 / 0.954 (losses), where the Oracle does not gain (Poisson 1.0: 1.019 / 1.016 / 1.016)**. FS takes 74% of the Oracle's gain in W2 and 60% in W1 (order 0). Every request completed; GSM8K 0.887–0.954 (FS o0 Poisson 1.0 0.916 against FCFS's 0.954). w 0.87–0.90.

**P0** (job 3665880; dev_guide §10.252).
- **Capacity:** on `src_q73` it is 14.568 req/s, 0.946 × CI3's 15.401, while δ 0.429 is close to 0.433. **Rebased on the user's choice** ("按1来吧") to `m8/short/llada21_c2kfv_q73` (schedules `c1457`); J1 = 3666314 runs on it.
- **Oracle:** `m5/oracle/oracle_llada21_c2k.json` holds 5,845 requests.
- **Light-load reference:** 0.217 s per output block.


### Legacy (older engines, or the scheduler before the complete formula; history)

**The mixed workload's inputs (MI2, job 3649537; `dev_guide.md` Section 10.161).** C = 4.668 req/s on the mix (0.303× the short workload's 15.401), δ 0.904 ms, the mask vector at layer 13 (τ 0.732); the stress check retracts 5 times and completes every request. SM21 (FCFS and FS, three orders) follows.

**The short workload on the frozen engine with the fused vocabulary step, headline cells (SL21, job 3645474, 2026-10-27 00:02–01:41; inputs CI3; `dev_guide.md` Section 10.159): valid; FS 1.29–1.33× FCFS's mean.** W4A4 + FP8 KV, R = 1024, B_f = 128, cap 2,048, `--decode-fused-vocab`, schedules at CI3's C = 15.401.
- (c1) FCFS's capacity at t = 0 is 15.032 req/s (0.976× C); FS's is 1.077× FCFS's (capacity90's definition, as on LLaDA2.2). (c2) Every request of the 28 runs completed with no server error; 2.0–2.5% end at the cap; GSM8K 0.905–0.936, no run more than 0.03 below FCFS's.
- **FS / FCFS of the mean, median over three request orders [min, max]:** W2 **1.975** [1.957, 2.041], W1 **1.352** [1.280, 1.356], Azure code 0.972 [0.951, 0.977], Poisson 1.0 **1.187** [1.057, 1.217]. Geometric mean **1.319 / 1.286 / 1.326** in orders 0 / 1 / 2. By the claim rule FS is faster on W2, W1 and Poisson 1.0 and 2–5% slower on Azure code (every interval excludes 1).
- FS's P99 is 5–22% above FCFS's (medians 0.866, 0.821, 0.953, 0.941); its TTFB P90 is 1.2–1.5× better and its per-token P90 2–8× better on W2, W1 and Poisson.
- FCFS's full-batch share: W2 0.50, W1 0.67, Azure code 0.05, Poisson 1.0 0.62; requests wait for a slot only in W2 (5.3 s on average). The gain sits where the batch is full.

**The mixed workload's inputs (MI2, job 3649537, pending since 2026-10-27 15:08; `dev_guide.md` Section 10.158).** The stress check, the capacity steps and the layer calibration on the mix; headline cells only, so no Oracle table. Then SM21: FCFS and FS in three orders (`m8/mix/submit_mx.sh sm21`).

**The capacity with the fused vocabulary step (CI3, job 3644690, 2026-10-26 21:47–21:52; `dev_guide.md` Section 10.156).** CI2's engine + `--decode-fused-vocab`, the capacity run on a fresh server: 1,000 / 1,000 complete, no server error, 2.6% at the cap. **C = 15.401 req/s** (1.012× KT6b's 15.220; 1.39× CI2's 11.068), δ = 0.433 ms; GSM8K in the run 0.914. Schedules `m8/short/llada21_c2kfv/arr` (c1540). The headline cells (SL21, job 3645474) run since 2026-10-27 00:02.

**The fused vocabulary step is adopted (KT6b, job 3642279, 2026-10-26; `dev_guide.md` Sections 10.145, 10.148).** `--decode-fused-vocab` (tree `src_q61`/`src_q62`) takes the joint threshold's decisions from one Triton pass over the head's BF16 logits. One request at a time on the BF16 engine, 30 / 30 texts are identical with and without it. On the frozen engine (W4A4 + FP8 KV, B_f 128, cap 2,048) every request completed; **C 11.493 → 15.220 req/s (1.324×)**, δ 0.580 → 0.433 ms; GSM8K 0.918 → 0.908 (within the rule's 0.010; the W4A4 engine varies from server to server). CI2's C and schedules below are superseded: the capacity step is measured again on this engine before the runs.

**The short workload's inputs with the cap of 2,048 (CI2, job 3640505, 2026-10-25; `dev_guide.md` Section 10.144).** Frozen engine (W4A4 + FP8 KV, R = 1024, B_f = 128), cap 2,048.
- **C = 11.068 req/s** (n / makespan 9.408), δ = 0.581 ms per row-forward. Schedules: `m8/short/llada21_c2k/arr` (c1107).
- Every request completed (614 calibration, 1,000 capacity), with no server error; 1.8–2.6% end at the cap (14.5% of the tokens). Output tokens: mean 366, 6.3% above 1,024.
- Mask vector at layer 11 (τ 0.615 / 0.630). Headline cells only, so no evaluation trace and no Oracle table.
- δ is 1.57× LLaDA2.0-mini's (0.370) on the same backbone: the joint-threshold step copies the logits to fp32 and passes over them three times. The fused vocab pass was built and adopted (KT6b, above).

**B_f = 128 (BS5x on tree `src_q59`, 2026-10-25 21:07; `dev_guide.md` Sections 10.137–10.140).** 10.310 req/s at B_f 64 and **11.048 at 128** (1.37× B_f 32's 8.075; GSM8K in the run 179/197 against 178), 5.2 GB of graph memory. Before the fix, B_f 64 and 128 failed to start at every KV budget (BS1–BS4). The decode graphs kept one fp32 logits tensor per bucket, and every bucket was captured on a new stream, so the allocator never reused the earlier buckets' temporaries. `src_q58` shares the logits; `src_q59` captures all buckets on one stream.

**The engine of the new runs (BS1, BS2, 2026-10-25; `dev_guide.md` Section 10.135).** W4A4 + FP8 KV keep the accuracy: GSM8K 0.916 against this job's BF16 0.915. Capacity at B_f = 32: 8.075 req/s against BF16's 5.037 (1.60×). At B_f = 64 and 128 the decoder's graphs run out of memory (a softmax over the whole vocabulary at every position); BS3 tries them with a smaller KV budget.

**Engine and calibration** (job 3612008; `dev_guide.md` Section 10.46): `joint_threshold`, threshold 0.7, editing threshold 0.5, 16 post steps; plans of 2 forwards, R = 64, B_f = 32.
- Traces: 614 / 614 calibration and 5845 / 5845 evaluation prompts, no failure.
- Texts one request at a time identical in 60 / 60 against the block-synchronous engine, and with the block statistics on and off.
- Capacity at t = 0 **4.201 req/s** (without the MoE table); guard step 1.61 ms per row-forward.
- Profile `m5/profiles/profile_llada21.npz`, Oracle table `m5/oracle/oracle_llada21.json` (5845 requests), schedules `m5/arrivals/llada21/*c420.npy`.

**Final engine (job 3614145):** with SGLang's MoE table **4.801 req/s** (+14.3%), texts one at a time 60 / 60 identical to the block-synchronous engine; δ = 1.42 ms. Mask vector: layer 12 (10-fold sweep over the calibration prompts).

**Estimator, held out** (5845 evaluation requests; Kendall τ against the remaining forwards; `m5/stage_tau_model.py`; blend weights 0.1, 0.5, 0.5, 0.7, 0.75, 0.9):

| finished blocks b | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| prompt vector (static) | 0.368 | 0.396 | 0.399 | 0.336 | 0.250 | 0.171 | 0.127 |
| mask vector (static) | 0.652 | 0.592 | 0.580 | 0.563 | 0.509 | 0.465 | 0.422 |
| prompt + blocks (policy A) | – | 0.463 | 0.552 | 0.578 | 0.559 | 0.539 | 0.566 |
| mask + blocks | – | 0.549 | 0.590 | 0.596 | 0.592 | 0.577 | 0.576 |
| **FlowServe (calibrated blend)** | **0.652** | **0.595** | **0.623** | **0.631** | **0.612** | **0.603** | **0.590** |

**Final-engine results: the ablation ladder** (job 3618276, 2026-10-19 20:08 to 2026-10-20 04:10; `experiment.md` L21, the standard set; schedules `m5/arrivals/llada21f/*c480.npy`, C = 4.801 req/s; guard step δ = 1.42 ms; profiles `m5/profiles/profile_llada21.npz` (prompt vector) and `m5/profiles/profile_llada21_mask.npz` (mask vector), Oracle table `m5/oracle/oracle_llada21.json`; one run per cell; `dev_guide.md` Section 10.69). FCFS / policy, mean / P99:

| policy | BurstGPT W2 0.5 | BurstGPT W1 0.9 | Azure code W1 0.5 | Poisson 0.9 | Poisson 0.95 | Poisson 1.0 | geometric mean, worst P99 |
|---|---|---|---|---|---|---|---|
| FCFS: mean / P99 (s) | 95.9 / 251 | 13.0 / 47 | 10.6 / 41 | 5.3 / 30 | 5.9 / 32 | 8.3 / 37 | |
| A | 2.04 / 0.61 | 1.48 / 0.52 | 1.36 / 0.66 | 0.96 / 0.94 | 0.99 / 0.95 | 1.21 / 0.78 | 1.49, 0.52 |
| + mask vector | 2.06 / 0.61 | 1.46 / 0.52 | 1.41 / 0.71 | 0.94 / 0.92 | 0.96 / 0.87 | 1.19 / 0.78 | 1.50, 0.52 |
| + calibrated blend | 2.10 / 0.62 | 1.50 / 0.60 | 1.42 / 0.70 | 0.97 / 0.91 | 0.99 / 0.94 | 1.14 / 0.68 | 1.50, 0.60 |
| **+ guard C = 1 (the complete method)** | **1.82 / 0.87** | **1.24 / 0.64** | **1.36 / 0.80** | 0.97 / 0.94 | 0.97 / 0.93 | **1.14 / 0.82** | **1.36, 0.64** |
| Oracle | 3.11 / 0.64 | 1.57 / 0.59 | 1.50 / 0.75 | 0.98 / 0.98 | 1.01 / 0.90 | 1.26 / 0.92 | 1.75, 0.59 |

- *The pre-registered reading* (`m5/ladder_rule.py`; a rung helps if its mean ratio over the row above is above 1 in at least four of the six schedules and the geometric mean over the six is above 1):
  - A over FCFS helps (4 of 6, 1.293; −22.7% mean latency).
  - **The mask vector over A does not help** (2 of 6, 0.995; +0.5%).
  - The blend over the mask vector helps (5 of 6, 1.015; −1.4%).
  - The guard does not help the mean (0 of 6, 0.932; +7.3%). It raises the mean latency by 15.8% (W2), 21.2% (W1), 5.0% (Azure code) and 0.6% (Poisson 1.0), for P99 ×1.41, ×1.06, ×1.13 and ×1.21.
- *Share of the Oracle's gain in the mean* (W2, W1, Azure code, Poisson 1.0): A 75 / 89 / 79 / 82%; + mask vector 76 / 87 / 87 / 75%; + blend 77 / 92 / 89 / 60%; the complete method 66 / 53 / 78 / 58%. The Oracle's own worst P99 ratio is 0.59.
- *TTFB P90 in W1:* FCFS 22.5 s, A 1.6 s, + blend 2.1 s, the complete method 16.4 s, Oracle 1.6 s.
- *Repetitions* (request orders 1 and 2; the complete method over FCFS, mean / P99): W2 1.76 / 0.83 and 1.73 / 0.86; W1 1.35 / 0.66 and 1.46 / 0.70; Azure code 1.34 / 0.79 and 1.36 / 0.87; Poisson 1.0 1.05 / 0.85 and 0.95 / 0.83. Geometric mean 1.35 and 1.34 (order 0: 1.36), worst P99 ratio 0.66 and 0.70. FCFS's own mean in Poisson 1.0 is 8.3, 7.7 and 6.8 s over orders 0, 1, 2.
- *Against LLaDA2.0-mini and LLaDA2.2-mini (jobs 3614242, 3614470):* the complete method's geometric mean is 1.36 here against 1.30 on both, at a worst P99 ratio of 0.64 (0.69, 0.67); the Oracle's headroom is larger here (1.75 against 1.62, 1.65). The pattern of the rungs is LLaDA2.2's: the mask vector adds nothing over A on the four schedules with a queue (1.49 → 1.50), and the blend adds 1.5% over all six.
- *Checks.*
  - Capacity at t = 0 (1000 requests): FCFS 4.820 (GPU 0) and 4.761 (GPU 1) req/s, the complete method 4.820 and 4.809 on the same GPUs, i.e. 0.0% and +1.0% (job 3614145: 4.801).
  - GSM8K 0.899–0.942 in all 52 scenario runs; no request failed; no missing cell.
- *Offline batch* (from the capacity runs: 1000 evaluation requests at t = 0, all counted). GPU 0 / GPU 1:

  | | 50% finished | 90% finished | all finished | mean latency |
  |---|---|---|---|---|
  | FCFS | 93.8 / 96.5 s | 176.4 / 179.0 s | 207.4 / 210.0 s | 95.1 / 97.1 s |
  | complete method | 44.9 / 45.3 s | 146.2 / 146.7 s | 207.4 / 207.9 s | 61.6 / 61.9 s |

  The batch finishes at the same time (within 1%). Half of it is done 2.09–2.13× sooner, and the mean latency is 1.54–1.57× lower.
- *SLO attainment* (same job; `m5/slo_report.py`, definition fixed before reading; t₁ = 9.97 ms per one-row forward from FCFS's 11,387 one-row plans; trace `m5/calib21/run_3612008`, `llada21_b64_r32_native_eval`). Attainment at k = 5, request order 0, with the ratio to FCFS:

  | policy | W2 0.5 | W1 0.9 | Azure code 0.5 | Poisson 0.9 | Poisson 0.95 | Poisson 1.0 |
  |---|---|---|---|---|---|---|
  | FCFS | 0.205 | 0.317 | 0.464 | 0.811 | 0.669 | 0.447 |
  | A | 0.389 (1.90×) | 0.600 (1.89×) | 0.584 (1.26×) | 0.780 | 0.699 | 0.641 (1.43×) |
  | + blend, no guard | 0.376 (1.83×) | 0.601 (1.90×) | 0.594 (1.28×) | 0.789 | 0.698 | 0.617 (1.38×) |
  | **complete method** | **0.329 (1.60×)** | **0.499 (1.57×)** | **0.567 (1.22×)** | 0.766 (0.94×) | 0.669 (1.00×) | **0.573 (1.28×)** |
  | Oracle | 0.413 (2.01×) | 0.626 (1.97×) | 0.632 (1.36×) | 0.803 | 0.729 | 0.678 (1.52×) |

  - At k = 7 the complete method is 2.26 / 1.66 / 1.37 / 1.37× in order 0 (W2, W1, Azure code, Poisson 1.0).
  - At k = 3 every policy meets only 5–15%.

**The ladder at R = 1024 (J10)** (job 3627172, 2026-10-21 21:39 to 2026-10-22 04:52; `m5/submit_l2xbigr.sh`, `m6/j10_read.py`; `dev_guide.md` Section 10.84). J7's tree, schedules, profiles and δ with R = 1024; every request completed, GSM8K 0.913–0.940. FCFS at R = 64 / policy of the mean, R = 64 → 1024: A 2.04 → 2.23 (W2), 1.48 → 1.45 (W1), 1.36 → 1.38 (Azure code), 1.21 → 1.21 (Poisson 1.0); + mask vector 2.06 → **2.57**, 1.46 → 1.46, 1.41 → 1.41, 1.19 → 1.19; + blend 2.10 → 2.55, 1.50 → 1.44, 1.42 → 1.45, 1.14 → 1.21; FS 1.82 → **2.17**, 1.24 → 1.31, 1.36 → 1.37, 1.14 → 1.16.
- Rule (m1) **does not hold** by a little: A → + blend gains 4.55% at R = 1024 (threshold 5%) against 1.0% at R = 64; in W2 the mask vector lifts A by 15% at R = 1024.
- Rule (m2) **is met**: FS at R = 1024 against R = 64, mean 0.835 (W2), 0.942 (W1), 0.992 (Azure code), 0.981 (Poisson 1.0); worst P99 ratio 0.658 against 0.637. Capacity at R = 1024 4.966 req/s (R = 64: 4.820).
- *Repetitions at R = 1024 (J11)* (job 3630919; `dev_guide.md` Section 10.98). FS's geometric mean 1.500 / 1.446 / 1.440 in request orders 0 (J10) / 1 / 2, worst P99 ratio 0.68 / 0.65 / 0.68 (W1); W2 alone 2.23 / 2.24 / 2.17. At R = 64 (J7): 1.364 / 1.352 / 1.343. FS at R = 1024 / at R = 64 of the same order: W2 0.835 / 0.808 / 0.817, the other schedules 0.942–1.032; m2's conditions hold in all three orders. Poisson 1.0 depends on the order (FS / FCFS 1.19 / 1.04 / 0.96). Every request completed.

## I.3 LLaDA2.2-mini

**J1 on `src_q73` with the complete formula (job 3666314, 2026-10-31 18:20–23:34; `dev_guide.md` Section 10.255; reader `m8/sched/j1_read_3666314_m22.txt`): the current short-workload result, replacing SL22 for the paper.** C 22.160; **FCFS's t = 0 capacity 23.147 = 1.045 x C, so the loads moved** (about 4% lighter than nominal). FCFS / FS of the mean, orders 0 / 1 / 2: W2 1.988 / 2.072 / 2.063 and W1 1.219 / 1.406 / 1.372 (gains); Azure code 0.927 / 0.962 / 0.963 and Poisson 0.9 0.893 / 0.804 / 0.874 (losses); Poisson 0.95 0.797 / 1.081 / 1.079 and Poisson 1.0 0.953 / 1.112 / 1.131 (no clear difference). FS takes 81% of the Oracle's gain in W2 and 64% in W1 (order 0). The ladder under the formula, order 0 (geo over six schedules): A 1.082, M 1.069, FS 1.073, Oracle 1.157; neither A -> M (1 of 6) nor M -> FS (3 of 6) passes. Every request completed; GSM8K 0.884–0.942. w 0.83–0.89.

**P0** (job 3665880; dev_guide §10.252).
- **Capacity:** on `src_q73` it is 22.071 req/s = 0.996 × 22.160, so the inputs hold.
- **Light-load reference:** 0.183 s per output block.


### Legacy (older engines, or the scheduler before the complete formula; history)

**The overhead removed (OV2, job 3657844, 2026-10-29 11:06–11:31; `dev_guide.md` Section 10.192): FS-rc ties SPF on OV1's slice.** Tree `src_q69` with `--policy-vector-thread --policy-defer-updates`: host time per plan +0.57 ms against SPF (before +13.35). SPF / FS-rc of the mean 1.026 [0.962, 1.100], P90 1.093 [1.001, 1.200] (before 0.757 / 0.759); FS-rc after / before: 1.356× faster mean, 1.439× better P90. One 420-s slice of Poisson 1.0; the full schedules are not rerun yet.

**The estimator's overhead on the mix (OV1, job 3657713, 2026-10-29 10:34–11:05; `dev_guide.md` Section 10.191): FS-rc loses 10.9 ms per plan (5.9%) to SPF in host time, mostly the admission vector on the main thread.** Poisson 1.0's first 420 s (2,529 requests), six runs, per-plan timers (tree `src_q68`).
- Components per plan:
  - the estimator's host work 8.45 ms: the admission vector (24 ms of the main thread per plan) delays the engine's resume by 10.4 against 0.9 ms; the policy's updates add 1.4 ms;
  - the policy log 2.0 ms;
  - the engine features (tap at layer 11, block statistics) 0.45 ms;
  - the GIL's switch interval 0.14 ms (no effect).
- Mean latency on the slice: SPF 16.7 s, SPF with FS's engine features 16.1 s, FS-rc 21.2–23.2 s.
- Fixes in `src_q69` (vector in a worker thread, updates deferred into the next plan's wait, buffered log); OV2 (job 3657844) checks them.

**FS-rc against SPF on the mix (CW1, job 3654857; `dev_guide.md` Section 10.180): far from SPF.**
- SPF / FS-rc of the mean: W2 0.751, W1 0.490, Azure code 0.772, Poisson 1.0 0.499; geometric mean 0.614 (rule (w1) fails).
- FS-rc is 9–19% faster than SM22's FS, and its P99 is better than SPF's in W1 and Poisson 1.0 (SPF / FS-rc 1.37 and 1.32).
- Short requests and long outputs wait as under SPF in W1 and Poisson 1.0. The long contexts wait 2.6–3× longer (65 against 21 s), with a far better P99 (203 against 306 s).
- In W2's burst w rises, and the long outputs wait 41 s against 1.0 s.

**The mixed workload, order 0 (SM22, job 3652052, 2026-10-28 04:39–07:23; `dev_guide.md` Section 10.173): FS gains little and SPF gains 2×, more than the Oracle.** FCFS / policy of the mean: FS 1.357 [1.310, 1.423] (W2), 0.929 [0.903, 0.961] (W1), 1.037 [0.992, 1.065] (Azure code), 1.080 [1.051, 1.119] (Poisson 1.0), geometric mean 1.090; SPF 2.060 / 2.297 / 1.448 / 2.407 (2.015); the Oracle 2.168 / 1.811 / 1.452 / 1.994 (1.836). FCFS / policy of the P99: FS 0.63–0.84 (FS's P99 1.19–1.60× FCFS's), SPF 0.48–1.03, the Oracle 0.27–0.86. SPF is at or above FCFS on the mean of every class on every schedule; FS slows the long contexts and long outputs. Every request completes, no run retracts; named by (c2): FS's GSM8K in Azure code 0.9146 against FCFS's 0.9462 (n = 316). The Oracle's loss to SPF in W1 and Poisson 1.0 points at the ranking terms on this engine (untested: the context cost, the Oracle's eager-trace forwards).

**The mixed workload's inputs (MI2, job 3649537; `dev_guide.md` Section 10.161).** C = 6.040 req/s on the mix (0.273× the short workload's 22.16), δ 1.016 ms, the mask vector at layer 11 (τ 0.707); the Oracle table holds 6,000 requests (48,126 blocks); the stress check retracts 6 times and completes every request. The eager trace: GSM8K 0.915, LongBench 32.0, 39 of 495 long outputs at the cap. SM22 and SR22 follow.

**Agent sessions on the frozen agent engine (AI1, job 3645816, 2026-10-27 02:11–02:48; AG5, job 3646285, 03:25–06:22; `dev_guide.md` Section 10.159): the session order pays 9–11× at t = 0; our estimate adds nothing beyond it (rule (b3) does not hold, as its header expected).** W4A4 + FP8 KV, R = B_f = 16, the prefix cache, 16,384 host pages.
- AI1: the session profile's leave-one-repository-out τ 0.650; **C_A = 15.738 rounds/s, 1.55× AG3b's BF16 engine** (10.168); the cache serves 98.1% of prompt tokens.
- (b1) Every run completed all its rounds, no server error. (b2) **holds:** Continuum's program order (prog-FCFS) against call-FCFS, mean session time 0.111× (64 sessions at t = 0), 0.092× (128), 0.889× (load 1.5); P90 0.152, 0.126, 0.919. Call-FCFS at t = 0 runs at 2.1–2.3 rounds/s with 26–40% of prompt tokens from the cache, the session orders at about 14–15 rounds/s with 98%.
- (b3) **does not hold:** ours + guard against prog-FCFS, mean / P99: 0.986 / 1.003 (256 sessions), 1.068 / 1.056 (300), 0.978 / 1.052 (load 1.5).
- The oracle + guard bounds any session estimate at 0.86–0.98× prog-FCFS's mean; ours is 0.93–1.07× (its share of the oracle's gain −78% to 90%). The online estimates' τ against the true remaining rounds: 0.54–0.56 (AG4: 0.53).

**The mixed workload's inputs (MI2, job 3649537, pending since 2026-10-27 15:08; `dev_guide.md` Section 10.158).** The stress check, the capacity steps, the layer calibration and the evaluation trace (the Oracle table) on the mix. Then SM22 (FCFS, FS, SPF, Oracle) and SR22 (FCFS and FS in orders 1 and 2).

**The short workload on the frozen engine with the fused vocabulary step (SL22, job 3645445, 2026-10-26 22:05 – 10-27 00:01; inputs CI3, job 3644690; `dev_guide.md` Section 10.156): valid; FS 1.19–1.29× FCFS's mean, all of it in W2 and W1.** W4A4 + FP8 KV, R = 1024, B_f = 128, cap 2,048, `--decode-fused-vocab`; CI3's **C = 22.160 req/s** (1.000× KT6b's; 1.46× CI2's 15.222), δ = 0.455 ms; CI2's profiles (mask layer 12) and Oracle table.
- (c1) FCFS's capacity at t = 0 is 22.399 req/s (1.011× C); FS's is 1.072× FCFS's (capacity90 counts the first 90%, which FS finishes sooner). (c2) Every request of the 52 runs completed with no server error; 1.6–2.5% end at the cap; GSM8K 0.903–0.940, no run more than 0.03 below FCFS's.
- **FS / FCFS of the mean, median over three request orders [min, max]:** W2 **1.851** [1.845, 1.858], W1 **1.192** [1.175, 1.274], Azure code 0.981 [0.966, 0.985], Poisson 1.0 1.108 [0.945, 1.185]. Geometric mean **1.188 / 1.244 / 1.287** in orders 0 / 1 / 2 (LLaDA2.0-mini, SL1: 1.104 / 1.138 / 1.178). P99 ratio (medians): 0.818, 0.781, 0.939, 0.926.
- The ladder over S1, S2, S3, S6 (order 0): A 1.208, + mask 1.216, + blend 1.208, FS 1.188, **Oracle 1.370**. No rung passes the rung rule: Azure code and Poisson 0.9–0.95 have nothing to reorder (the Oracle gains at most 3% there). The guard costs +2.4% and +2.5% of the mean in W2 and W1 for a P99 1.19× and 1.35× better than + blend's.
- Where the gain is: FCFS's full-batch share W2 0.46 (requests wait 2.56 s for a slot on average), W1 0.50, Azure code 0.06, Poisson 0.9 0.00, 0.95 0.05, 1.0 0.37. As on LLaDA2.0-mini, FS gains where the batch is full or requests wait for slots.
- CI3's capacity run: 1,000 / 1,000 complete, 2.0% at the cap, GSM8K 0.883 (197 problems; KT6b's run 0.910; no rule for capacity runs). Schedules `m8/short/llada22_c2kfv/arr` (c2216).

**The fused vocabulary step is adopted (KT6b, job 3642279, 2026-10-26; `dev_guide.md` Sections 10.145, 10.148).** `--decode-fused-vocab` takes the Levenshtein step's decisions and block statistics from one Triton pass over the head's BF16 logits. One request at a time on the BF16 engine (block statistics on), 30 / 30 texts are identical with and without it. On the frozen engine every request completed; **C 15.898 → 22.153 req/s (1.393×)**, δ 0.663 → 0.460 ms; GSM8K 0.916 → 0.910 (within 0.010). A forward of 128 rows took 84.2 ms, of which 22.6 ms were the softmax and argmax over the vocabulary; with the step it takes 56.7 ms (the joint kernel 1.7 ms). What is left: BF16 GEMMs 27.2 ms (the head runs over every position of the block), the experts 12.7, copies 5.2. CI2's C and schedules below are superseded: the capacity step is measured again on this engine before the runs.

**The short workload's inputs with the cap of 2,048 (CI2, job 3640505, 2026-10-25; `dev_guide.md` Section 10.144).** Frozen engine (W4A4 + FP8 KV, R = 1024, B_f = 128), cap 2,048.
- **C = 15.222 req/s** (n / makespan 13.403), δ = 0.659 ms per row-forward. Schedules: `m8/short/llada22_c2k/arr` (c1522).
- Every request completed (614, 5,845, 1,000), with no server error; 2.0% end at the cap (13.0% of the tokens). Output tokens: mean 315, 4.8% above 1,024.
- Mask vector at layer 12 (τ 0.626 / 0.637). The Oracle table holds 5,845 requests (34,506 blocks). GSM8K in the evaluation trace: **0.907** (BS1: 0.906).
- δ is 1.78× LLaDA2.0-mini's (0.370) on the same backbone: the Levenshtein step copies the logits to fp32 and passes over them about seven times. The fused vocab pass was built and adopted (KT6b, above).

**The agent engine with W4A4 + FP8 KV (KT4, job 3639538; `dev_guide.md` Section 10.137).** At R = 16 the replay is 2.345 rounds/s, 1.22× the FP8-KV engine (1.916) and 1.61× BF16 (1.457); at R = 32 it is 2.388. Every round completed, and the pool has 35,934 pages. **GSM8K 1,100 / 1,219 = 0.902 misses the rule (≥ BF16 0.923 − 0.02 = 0.903) by one request.** The same numerics gave 0.906 in BS1 against that engine's BF16 0.913. By the rule W4A4 stays out of the agent engine; the user decides.

**B_f = 128 (BS5x on tree `src_q59`; `dev_guide.md` Section 10.140).** 14.034 req/s at B_f 64 and **15.535 at 128** (1.37× B_f 32's 11.381; GSM8K in the run 175/197 against 178), 7.3 GB of graph memory. The earlier failures at every KV budget (BS1–BS4) came from the per-bucket logits and the per-bucket capture stream; both are fixed.

**The engine of the new runs (BS1, BS2, 2026-10-25; `dev_guide.md` Section 10.135).** W4A4 + FP8 KV keep the accuracy: GSM8K 0.906 against this job's BF16 0.913 (−0.007). Capacity at B_f = 32: 11.381 req/s against BF16's 6.907 (1.65×); at 64 and 128 the decoder's graphs run out of memory (BS3 proposed). The agent engine's W4A4 check is KT4's.

**Engine** (jobs 3610177, 3610231, 3610300; Part II Section 3i): `levenshtein_joint`; plans of 2 forwards raise the capacity from 4.389 (block-synchronous) to **5.959 req/s**, texts identical one request at a time (60 / 60); GSM8K at concurrency 32 within one or two of 54 problems. Admission estimate held out: Kendall τ 0.37 (LLaDA2.0-mini 0.33).

**Final engine (job 3614145):** with SGLang's MoE table **6.728 req/s** (+12.9%), texts one at a time 60 / 60 identical to the block-synchronous engine; δ = 1.52 ms. Mask vector: layer 12.

**Estimator, held out** (as LLaDA2.1; blend weights 0.05, 0.55, 0.75, 0.75, 0.75, 1.0):

| finished blocks b | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| prompt vector (static) | 0.368 | 0.388 | 0.364 | 0.267 | 0.156 | 0.059 | −0.009 |
| mask vector (static) | 0.659 | 0.574 | 0.560 | 0.514 | 0.464 | 0.426 | 0.387 |
| prompt + blocks (policy A) | – | 0.443 | 0.564 | 0.599 | 0.574 | 0.589 | 0.600 |
| mask + blocks | – | 0.517 | 0.599 | 0.620 | 0.603 | 0.607 | 0.621 |
| **FlowServe (calibrated blend)** | **0.659** | **0.573** | **0.611** | **0.627** | **0.613** | **0.617** | **0.621** |

**Final-engine results: the ablation ladder** (job 3614470, 2026-10-19 13:44–19:31; `experiment.md` L22, the standard set; schedules `m5/arrivals/llada22f/*c673.npy`, C = 6.728 req/s; guard step δ = 1.52 ms; profiles `m4/profiles/profile_llada22.npz` (prompt vector) and `m5/profiles/profile_llada22_mask.npz` (mask vector), Oracle table `m4/oracle/oracle_llada22.json`; one run per cell; `dev_guide.md` Section 10.66). FCFS / policy, mean / P99:

| policy | BurstGPT W2 0.5 | BurstGPT W1 0.9 | Azure code W1 0.5 | Poisson 0.9 | Poisson 0.95 | Poisson 1.0 | geometric mean, worst P99 |
|---|---|---|---|---|---|---|---|
| FCFS: mean / P99 (s) | 67.8 / 178.3 | 9.2 / 32.4 | 7.5 / 27.8 | 3.6 / 18.3 | 3.9 / 19.8 | 4.6 / 20.9 | |
| A | 1.87 / 0.62 | 1.43 / 0.47 | 1.37 / 0.66 | 0.98 / 0.94 | 1.02 / 1.00 | 1.05 / 0.85 | 1.40, 0.47 |
| + mask vector | 1.90 / 0.62 | 1.45 / 0.53 | 1.41 / 0.72 | 0.98 / 0.92 | 0.96 / 0.91 | 1.00 / 0.76 | 1.40, 0.53 |
| + calibrated blend | 1.94 / 0.62 | 1.41 / 0.50 | 1.42 / 0.73 | 0.96 / 0.89 | 0.95 / 0.94 | 1.06 / 0.83 | 1.43, 0.50 |
| **+ guard C = 1 (the complete method)** | **1.65 / 0.90** | **1.25 / 0.67** | **1.36 / 0.83** | 0.97 / 0.95 | 0.97 / 0.94 | **1.01 / 0.84** | **1.30, 0.67** |
| Oracle | 2.88 / 0.68 | 1.57 / 0.51 | 1.51 / 0.76 | 0.97 / 0.92 | 0.99 / 0.93 | 1.08 / 0.80 | 1.65, 0.51 |

- *The pre-registered reading* (`m5/ladder_rule.py`; a rung helps if its mean ratio over the row above is above 1 in at least four of the six schedules and the geometric mean over the six is above 1):
  - A over FCFS helps (5 of 6, 1.250).
  - **The mask vector over A does not help** (4 of 6, 0.993). It gains 1.7 / 1.4 / 2.6% in the three bursts and 0.3% in Poisson 0.9, and loses 5.9% and 4.1% in Poisson 0.95 and 1.0.
  - **The blend over the mask vector does not help** (3 of 6, 1.005): +2.1, −2.5, +0.8, −2.4, −0.5, +5.8%.
  - The guard does not help the mean (2 of 6, 0.943). It raises the mean latency by 17.9% (W2), 12.9% (W1), 4.3% (Azure code) and 5.1% (Poisson 1.0), for P99 ×1.45, ×1.35, ×1.14 and ×1.01.
  - Under Poisson every policy, the Oracle included, is within 0.95–1.08× of FCFS's mean. The mask vector loses only in Poisson 0.95 and 1.0, and the blend's largest change is in Poisson 1.0. There FCFS's own mean is 4.6, 5.5 and 4.7 s over request orders 0, 1, 2, a spread larger than either rung's effect.
- *Share of the Oracle's gain in the mean* (W2, W1, Azure code, Poisson 1.0): A 71 / 83 / 81 / 57%; + mask vector 73 / 86 / 87 / 3%; + blend 74 / 81 / 88 / 74%; the complete method 60 / 55 / 79 / 11%. Poisson 1.0's shares rest on a gain of 0.35 s (FCFS 4.60 s, Oracle 4.25 s). The Oracle's own worst P99 ratio is 0.51.
- *TTFB P90 in W1:* FCFS 15.8 s, A 1.5 s, + blend 2.0 s, the complete method 11.2 s, Oracle 1.5 s.
- *Repetitions* (request orders 1 and 2; the complete method over FCFS, mean / P99): W2 1.66 / 0.89 and 1.55 / 0.89; W1 1.33 / 0.68 and 1.32 / 0.64; Azure code 1.33 / 0.80 and 1.33 / 0.84; Poisson 1.0 1.03 / 0.82 and 0.94 / 0.86. Geometric mean 1.32 and 1.27 (order 0: 1.30), worst P99 ratio 0.68 and 0.64.
- *Against LLaDA2.0-mini (job 3614242):* the same complete method gives the same geometric mean (1.30 against 1.30) and worst P99 ratio (0.67 against 0.69). The Oracle's headroom is slightly larger here (1.65 against 1.62). A is stronger here (1.40 against 1.36). The mask vector and the blend add 2% to it over the four schedules with a queue (1.43) and fail the rung rule, whereas on LLaDA2.0-mini they add 4% (1.36 → 1.42) and pass it.
- *Checks.*
  - Capacity at t = 0 (1000 requests): FCFS 6.754 (GPU 0) and 6.614 (GPU 1) req/s, the complete method 6.751 and 6.697 on the same GPUs, i.e. −0.04% and +1.3% (job 3614145: 6.728).
  - GSM8K 0.903–0.942 in all 52 scenario runs; no request failed; no error in the 12 server logs.
  - Blend weights at server start: mask prior 0.05, 0.55, 0.75, 0.75, 0.75, 1.0, as calibrated; prompt prior 0.5, 0.7, 0.75, 0.6, 0.75, 1.0.
- *Offline batch* (from the capacity runs: 1000 evaluation requests at t = 0, all counted). GPU 0 / GPU 1:

  | | 50% finished | 90% finished | all finished | mean latency |
  |---|---|---|---|---|
  | FCFS | 72.6 / 72.5 s | 129.9 / 131.1 s | 148.0 / 151.1 s | 71.8 / 71.9 s |
  | complete method | 37.3 / 37.4 s | 110.7 / 111.2 s | 148.1 / 149.3 s | 47.2 / 47.6 s |

  The batch finishes at the same time (within 1.2%), half of it 1.94–1.95× sooner, and the mean latency is 1.51–1.52× lower (LLaDA2.0-mini: 1.61–1.67× and 1.37×).
- *SLO attainment* (`m5/slo_report.py`, latency ≤ k × (F + 1) × t₁, F from the evaluation trace `m4/calib22/run_3610246`, t₁ = 9.80 ms from FCFS's 8317 one-row plans). At k = 5, request order 0, with the ratio to FCFS:

  | policy | W2 0.5 | W1 0.9 | Azure code 0.5 | Poisson 0.9 | Poisson 0.95 | Poisson 1.0 |
  |---|---|---|---|---|---|---|
  | FCFS | 0.189 | 0.282 | 0.381 | 0.723 | 0.637 | 0.491 |
  | A | 0.282 (1.49×) | 0.429 (1.52×) | 0.465 (1.22×) | 0.695 | 0.643 | 0.529 (1.08×) |
  | + blend, no guard | 0.288 (1.53×) | 0.410 (1.45×) | 0.449 (1.18×) | 0.682 | 0.577 | 0.524 (1.07×) |
  | **complete method** | **0.243 (1.29×)** | **0.361 (1.28×)** | **0.431 (1.13×)** | 0.687 (0.95×) | 0.586 (0.92×) | **0.472 (0.96×)** |
  | Oracle | 0.305 (1.62×) | 0.464 (1.65×) | 0.480 (1.26×) | 0.699 | 0.626 | 0.556 (1.13×) |

  - Paired by request order, the complete method's geometric mean over the four schedules with a queue is 1.16, 1.16 and 1.08× (LLaDA2.0-mini: 1.63, 1.47, 1.50×).
  - At k = 7 it is 2.08 / 1.67 / 1.45 / 1.17× in order 0, and 1.56, 1.54, 1.47× paired over the orders.
  - At k = 3 no policy meets more than 13%, and the complete method is at 0.68–0.98× of FCFS.
  - Without the guard (+ blend) the ratios are higher in the bursts, 1.53 / 1.45 / 1.18× in order 0: the guard gives part of the attainment up for the tail, as on LLaDA2.0-mini.
- *Cost of the policy* (`FLUX_PLAN_TIMING` over each server's whole run).
  - Host time per plan of 2 forwards (`plan_ms` + `post_ms`): 0.039 + 0.199 ms under FCFS, 0.091 + 0.550 ms under the complete method. That is 0.36% and 0.96% of the GPU time per plan (65–67 ms).
  - In plans with at least 30 rows, the complete method adds 0.73 ms to a 97.5 ms plan (0.7%).
  - A is at 0.75%, + mask and + blend at 0.91%, the Oracle at 0.42%. FCFS's own `post_ms` is about twice LLaDA2.0-mini's (0.199 against 0.103 ms per plan), so every policy's share is higher on this model.
  - The guard's per-second records: median interval 1.04 s; priorities sent per record median 28, P90 226, at most 1000.

**The ladder at R = 1024 (J10)** (job 3627172; `dev_guide.md` Section 10.84). J6's tree, schedules, profiles and δ with R = 1024; every request completed, GSM8K 0.909–0.957. FCFS at R = 64 / policy of the mean, R = 64 → 1024: A 1.87 → 2.07 (W2), 1.43 → 1.44 (W1), 1.37 → 1.40 (Azure code), 1.05 → 1.07 (Poisson 1.0); + mask vector 1.90 → **2.44**, 1.45 → 1.49, 1.41 → 1.45, 1.00 → 1.06; + blend 1.94 → 2.43, 1.41 → 1.50, 1.42 → 1.45, 1.06 → 1.04; FS 1.65 → **2.08**, 1.25 → 1.35, 1.36 → 1.38, 1.01 → 1.07.
- Rule (m1) **holds**: A → + blend gains 5.4% at R = 1024 against 1.9% at R = 64; in W2 the mask vector lifts A by 18% at R = 1024.
- Rule (m2) **is met**, with every schedule better: FS at R = 1024 against R = 64, mean 0.793 (W2), 0.926 (W1), 0.986 (Azure code), 0.945 (Poisson 1.0); worst P99 ratio 0.694 against 0.670. Capacity at R = 1024 6.983 req/s (R = 64: 6.754).
- *Repetitions at R = 1024 (J11)* (job 3630919; `dev_guide.md` Section 10.98). FS's geometric mean 1.389 / 1.433 / 1.425 in request orders 0 (J10) / 1 / 2, worst P99 ratio 0.69 / 0.68 / 0.65 (W1); W2 alone 2.11 / 2.08 / 2.06. At R = 64 (J6): 1.297 / 1.318 / 1.265. FS at R = 1024 / at R = 64 of the same order: W2 0.793 / 0.802 / 0.773, the other schedules 0.925–1.002; m2's conditions hold in all three orders. Every request completed.

**Agent workload, first job** (AG1, job 3616565, 2026-10-19 19:31–20:08; option B: the prefix cache and the uncached prefill in SRPT, Mooncake's tool-agent window; `dev_guide.md` Section 10.67). Its gate failed, so no scheduling result yet.
- FA4 reading the KV pages (`--fa4-sm120-paged-kv`): GPU tests passed; 30 / 30 texts identical one at a time, also with `max_model_len` 65536 and the prefix cache; capacity on the evaluation set 7.132 req/s against 6.739 for the final engine on the same GPU (+5.8%).
- Prefix cache on the agent window: 57 of 60 requests served cached tokens (median 512); texts with and without it identical in 12 of 60.
- Prefill cost (chunks of 4096 tokens): 0.0104 ms per token plus 0.000605 ms per token per thousand tokens of context before it (R² 0.998, after pairing each chunk with the following plan's time).
- Forward cost in the eager trace on the agent window: 0.66 ms per thousand tokens of the rows' context (R² 0.88; rows alone 0.19).
- Every load run at `max_model_len` 65536 ran out of GPU memory: the KV pool at `gpu_memory_utilization` 0.75 (34.3 GiB) plus about 61 GiB of weights, CUDA graphs and the rest exceed 95 GiB.

**Agent workload, second job** (AG1b, job 3620793, 2026-10-20 12:06–12:51; read 15:30; `dev_guide.md` Section 10.72). Its gate holds (rules c–f); AG2, the schedulers on the agent window (`m5/submit_agent2b.sh`), is chained after J2c (user, 2026-10-20 about 22:08).
- The load runs fit at `gpu_memory_utilization` 0.65: the agent capacity (the first 1000 agent requests at t = 0) is 3.37 req/s with the prefix cache and 2.873 without (1000 / 1000 each); the evaluation set with the cache and 65,536 positions 7.171 req/s.
- Prefill cost: 0.010658 ms per token plus 0.000617 ms per token per thousand tokens of context before it (R² 0.998; 156 chunks, median error 0.7%).
- The guard's step on the agent window: δ = 1.839 ms per row-forward, from the capacity run with the cache (the evaluation set: 1.52 ms).
- The decode trace with per-layer vectors covers all 1966 agent requests; its Oracle table is AG2's bound.

**Agent workload, the schedulers** (AG2, job 3625377, 2026-10-21 19:50–21:39; `m5/submit_agent2b.sh`, `m5/agent2_read.py`; `dev_guide.md` Section 10.81). The 1966 agent requests in trace order at 0.8, 0.9 and 1.0 of C_A = 3.37 req/s; R = 64, B_f = 32; the prefix cache except where stated. Every request completed; GSM8K on the agent tasks 366–375 of 406; the cache served 38.5–39.0% of the prompt tokens. The Oracle's runs did not start (the script passed the mask profile to the Oracle, which the launch refuses). Mean / P90 / P99 (s):

| load | FCFS | FS | FS + prefill | FCFS, no cache |
|---|---|---|---|---|
| 0.8 C_A | 9.08 / 18.71 / 38.82 | 11.27 / 24.05 / 48.35 | 9.28 / 20.79 / 44.03 | 24.55 / 43.61 / 64.03 |
| 0.9 C_A | 11.18 / 22.82 / 45.41 | 15.71 / 31.80 / 59.89 | 11.57 / 26.08 / 53.37 | 51.24 / 90.60 / 108.02 |
| 1.0 C_A | 15.43 / 28.58 / 51.86 | 25.75 / 45.16 / 79.45 | 17.96 / 40.75 / 73.72 | 75.70 / 138.38 / 156.31 |

- The complete method loses to FCFS: FCFS / FS of the mean 0.81, 0.71, 0.60. The uncached prefill in the remaining work takes 18–30% off FS's mean (FCFS / FS + prefill 0.98, 0.97, 0.86) and gives a lower TTFB P90 than FCFS at 0.8 and 0.9 C_A, but the tail stays worse (P99 0.88, 0.85, 0.70).
- The admission estimate is blind here: τ 0.018–0.026 against the request's forwards (0.368 on the evaluation set), because the prompt vector averages about 8,000 tokens of the SYSTEM turn's code and documentation and its neighbours are the 614 ordinary calibration prompts. The mask vector after the first forward still ranks well (τ 0.58; 0.659 on the evaluation set).
- The prefix cache cuts FCFS's mean 2.7–4.9×; without it the server falls behind at 0.9 and 1.0 C_A.

**The real agent workload: its gate and the host tier's gate** (AG3a, job 3628106; AG3h, job 3628231; 2026-10-22 04:52–06:05; `dev_guide.md` Sections 10.82–10.84). OpenHands sessions of nebius/SWE-rebench-openhands-trajectories replayed as SGLang's agentic-trace does (rounds of a session back to back, the served reply fed back), the kNN calibrated on 1,500 rounds of held-out repositories.
- *The agent's own kNN data*: 10-fold τ on the calibration rounds, step 1 (the prompt vector) 0.094, step 2 (the mask vector at layer 12) 0.624. The first forward ranks agent rounds; their prompt barely does.
- *Without the host tier* (R = 8, the size that never overflows a pool of about 650K tokens): 32 concurrent sessions push each other's prefixes out of the device cache (it served 50% of the prompt tokens) and the server does 1.829 rounds/s.
- *With the host tier* (R = 16, 16,384 host pages): evicted prefixes come back from host memory (the cache served 98%), 742 requests were retracted to host and loaded back, no request failed, texts one at a time are unchanged, and the server does **5.331 rounds/s, 2.9×**; the copies take about 60% of that run (synchronous, through pageable memory).
- AG3a's comparison of FCFS and FS was run at a session rate derived from the thrashing capacity, where almost nothing queued (a round took 0.46 s on average); it is not a result.

**The real agent workload: asynchronous copies and the per-call schedulers (AG3b)** (job 3628880, 2026-10-22 18:39–19:55; `dev_guide.md` Section 10.91). The host tier's copies made asynchronous are 5× faster (load-back 15 → 52 GB/s) and lift FCFS's capacity on the replay from 5.15 to 9.41 rounds/s. At session rates 0.5 / 0.75 / 1.0 of it (40 sessions each), the complete method per call is 22–29% slower than FCFS in the mean (with the arrival probe 25–36%, with the context cost 34–43%).

**The real agent workload: orders by session (AG4)** (job 3632149, 2026-10-23 14:37–16:25; `m7/submit_agent4.sh`, tree `src_q41`, `m7/agent4_read.py`; `dev_guide.md` Section 10.103). AG3b's engine (R = 16, the prefix cache, 16,384 host pages), rounds back to back; three disjoint session sets: 48 sessions at t = 0 (B48), 40 sessions at L = 1.0 and at L = 1.25. JCT = a session's last round's end less its first round's arrival; mean against call-FCFS's, P99 (s) in brackets; the share of prompt tokens served by the prefix cache in B48:

| order | B48 | L = 1.0 | L = 1.25 | cache, B48 |
|---|---|---|---|---|
| call-FCFS | 999.2 s (1,203) | 75.4 s (132) | 118.1 s (177) | 0.640 |
| prog-FCFS (Continuum: the session's start) | 0.180 (308) | 1.014 (114) | 0.909 (164) | 0.978 |
| PLAS (Autellix: least attained service) | 0.315 (402) | 1.068 (125) | 1.061 (212) | 0.938 |
| ours + guard (session's estimated remaining rounds) | 0.184 (305) | 1.031 (115) | 0.950 (170) | 0.978 |
| ours, no guard | 0.181 (311) | 1.054 (139) | 1.036 (216) | 0.978 |
| oracle + guard | 0.174 (327) | 1.067 (119) | 0.972 (182) | 0.979 |
| FS per call, native retraction | 0.794 (986) | 1.490 (185) | 1.523 (278) | 0.754 |
| FS per call + retraction by priority | 0.821 (996) | 1.469 (199) | 1.565 (297) | 0.746 |

- *In a closed burst an order that finishes sessions cuts the mean session time 5.6×*, through the KV cache: call-FCFS interleaves the 48 sessions, the cache serves 64% of the prompt tokens, the server recomputes 29.1 M of them and does 2.35 rounds/s; every session order keeps the active prefixes resident (97.8%, 1.7 M recomputed) and does 8.5–9.3 rounds/s. Under open arrivals (L = 1.0, 1.25) every order's cache serves 98.0% and the orders are within −9% to +7% of call-FCFS.
- *Our session estimate adds nothing beyond the session's start*: ours + guard is 1.022 / 1.045 of prog-FCFS's mean in B48 / L = 1.25 (rule (a3) does not hold, as the simulator predicted); the oracle 0.969 / 1.069. Rule (a2) (the session order pays in B48 and L = 1.25) misses by 0.009 at L = 1.25. The online session estimate's Kendall τ is 0.53.
- *The per-call order costs by itself*: FS per call with native retraction is 1.49 / 1.52 of call-FCFS's mean at L = 1.0 / 1.25 (rule (a6)), so AG3b's loss is not the retraction by priority.
- Every run completed all its rounds; no KV exhaustion.

**When an agent round's tool call becomes final (CT1, job 3636751, 2026-10-24 22:36–23:02; `m7/agents/commit_read.py`; `dev_guide.md` Section 10.116).** AG3a's 1,500 calibration rounds traced per position (first commit, last change). 78.9% of the rounds carry a complete tool call. A round decodes for 11 steps at the median (P90 31), and its tool call is final at the same step as the reply's end: the slack is 0 forwards at the median (P90 0.3, mean 0.13). In 15.1% of the rounds the call changed after its first full commit. Rules (d1)–(d3) fail, so dispatching tools while the reply still denoises is not worth building.

**The FP8 KV cache on the agent engine (KV8, job 3637834, 2026-10-25; `dev_guide.md` Section 10.122).** AG4's engine (65,536 positions, utilization 0.65, prefix cache, 16,384 host pages), R = B_f = 16:
- GSM8K 0.916 with FP8 against 0.923 with BF16 (−0.007; rule (v2) holds); the pool profiled from the same memory has 20,321 pages against 10,160.
- **Agent capacity (64 sessions of the replay at t = 0): 1.916 against 1.457 rounds/s (1.315×).** With BF16 the pool was full (10,134 pages in use); with FP8 at most 10,647 are in use, the host tier's copies take 13.6 s against 20.3 s, and the mean round latency falls from 40.7 to 31.0 s.
- FP8 KV goes into the agent engine (the user's rule). The arm at R = 32 was cut by the job's time limit and ran again in RW2 (job 3638415).
- **R = 32 with FP8 KV (RW2, job 3638415; `dev_guide.md` Section 10.128): 1.932 rounds/s, 1.008× R = 16's.** All 4,019 rounds completed; at most 13,235 of the 20,321 pages were in use; host copies 14.0 s, prefix-cache hits 38.6%. The GPU executes plans 99% of the span at both R, and plans carrying a prefill chunk take 97–100% of the execution time: the replay is bound by prefill, not by decode slots or KV pages. R = 16 is enough at FP8 KV; a faster prefill (W4A4, KT4) is what could raise it.

**Legacy results, engine of 5.959 req/s without the MoE table** (jobs 3610425 and 3611702; `dev_guide.md` Sections 10.43, 10.45). FCFS / policy, mean / P99:

| schedule | A | guard C = 1 | guard C = 2 |
|---|---|---|---|
| BurstGPT W2 0.5 | 1.88 / 0.62 | 1.62 / 0.92 | 1.35 / 0.93 |
| BurstGPT W1 0.9 | 1.31 / 0.45 | 1.16 / 0.71 | 0.98 / 0.75 |
| Azure code W1 0.5 | 1.33 / 0.64 | 1.29 / 0.82 | 1.19 / 0.87 |
| Poisson 0.9 | 1.00 / 0.97 | 0.99 / 1.02 | 0.97 / 0.99 |
| Poisson 0.95 | 1.00 / 0.99 | 1.00 / 0.98 | 1.00 / 1.01 |
| Poisson 1.0 | 1.02 / 0.82 | 0.96 / 0.82 | 0.90 / 0.85 |
| geometric mean, worst P99 | 1.350, 0.45 | 1.234, 0.71 | 1.093, 0.75 |

- GSM8K 0.905–0.947 for FCFS, A and guard C = 1 on every schedule; FCFS against A within 0.01 per schedule.
- Under Poisson no request waits for admission (R = 64): the policies have little to reorder.

## I.4 Diffusion-Gemma 26B-A4B

**P0 pilot** (job 3665880, `src_q88`, order 0; dev_guide §10.252). FS is the complete formula with --retract-by-priority.
- **W2:** FCFS/FS 1.776 [1.672, 1.894], P90 ratio 0.996.
- **Poisson 1.0:** FCFS/FS 1.379 [1.262, 1.506], P90 ratio 1.110.
- All requests completed. Light-load reference: 0.305 s per output block.


### Legacy (older engines, or the scheduler before the complete formula; history)

**Long prompts fixed: `src_q87` (GL1, job 3665722, 2026-10-31 12:43–12:51; `dev_guide.md` Sections 10.247–10.248).** `src_q84` failed every prompt in three or more prefill chunks (above 16,384 Gemma tokens; IN1: 16 of 40), because the runner's KV ledger counted only a chunked prefill's last chunk. `src_q87` counts each chunk's end and keeps one page of window margin with the page pool.
- `data/mix/lc_prefill.jsonl` (40 prompts, 8,072–31,163 Gemma tokens): 40 of 40 one at a time (pages 67–124 for the 16 that failed, against 130–219); 40 of 40 eight at a time with the 2,048 cap (29.2 s, at most 490 of 1,088 pages active, no preemption).
- FV6's served burst on `src_q87`: capacity90 5.880 req/s (FV6 on `src_q84`: 5.932, 5.865). The short workload is unchanged.
- The formula's costs refit from the one-at-a-time run: a 0.020656, b 0.000796, B 0.20382 (IN1: 0.020416, 0.000808, 0.20680; kept).

**The served engine's inputs (CPU from FV6; IN1, job 3664930, 2026-10-31 02:30–03:27; `dev_guide.md` Sections 10.245–10.246); prompts above about 16k tokens failed on `src_q84` (fixed in `src_q87`, above).** C 5.899 (FV6's two served bursts), δ 5.896 ms (FV6's `_fv6s2`), schedules `c590`; profiles from 614 calibration prompts (mask layer 18) and the Oracle table of 5,845 from IN1; the formula's costs from 38 whole prompts: a 0.020416 ms per token, b 0.000808, B 0.20680 (r² 0.9992). In IN1's prefill run (prompts sent one at a time), every prompt of at most 16,241 tokens completed but one of 15,081, and all 15 of 16,566–31,000 tokens failed with `N pages for one request, at most 128` (N 130–219, about twice the prompt's pages; HTTP 500). The short workload's prompts (at most 1,371 tokens) are not affected; long-prompt runs on Gemma need a fix first (not yet made). Inputs in `m8/short/gemma_c2k_q84`.

**attn512, the full-attention layers in a Triton kernel (FV5N, job 3664713, 2026-10-31 00:00–00:27; `dev_guide.md` Section 10.234): no capacity cost, full layers -32%, GSM8K kept.** Tree src_q83 `--fused-ops all,attn512` against `all` (onepass in both), pairs on one GPU: 0.986, 1.009. GSM8K 1,219: 0.9508. Profiler window 6.555 ms a canvas step (src_q78: 6.892): attention 0.661 (full layers 0.143 against FlashInfer's 0.209), sampler 0.240 (onepass; 0.476 two reads). Top-64 probe on real logits: the self-conditioning vector's relative error p50 0.0017 / p99 0.095 in the median probe, up to 0.30 in the worst (early, flat steps); dropped mass up to 0.33.

**Top-k self-conditioning, approximate (FV4, job 3664640, 2026-10-30 23:06–23:42; `dev_guide.md` Section 10.231): +14.6% capacity at the same GSM8K.** Tree src_q80, `--fused-ops all` (onepass in) with `--gemma-sc-topk 64`: self-conditioning from each position's 64 most likely tokens (gathered) instead of the whole vocabulary; argmax, sample, entropy and acceptance unchanged.
- Capacity at t = 0: src_q80 `all` 5.017 / 5.044 (two runs, GPU 0); top 64 5.782 (1.146x), top 256 5.682 (1.126x); top 64 with the mean tail 5.846 against 5.126 on GPU 1 (1.140x).
- GSM8K, 1,219 problems: src_q80 `all` 0.9508, top 64 0.9549, top 256 0.9508, top 64 + mean tail 0.9516. Steps per canvas within 0.3% (11.65–11.68 in the runs with GSM8K).
- Profiler window: 5.776 ms a canvas step against src_q78's 6.892 (-16.2%): the dense self-conditioning product (0.87 ms) gone, the gather 0.058, the sampler 0.476 -> 0.242.
- onepass alone (exact): src_q80 / src_q79 1.006 and 0.995 (no difference at this resolution); its bench: the sampler -29%.

**Three more exact kernel changes (FV3, job 3664547, 2026-10-30 22:25–22:48; `dev_guide.md` Section 10.227): +3.2% capacity on average (two pairs: 1.052 and 1.013), 2.0% less kernel time a canvas step, GSM8K kept.** Tree src_q78, `--fused-ops all` (now with `mask`, `router`, `rows` extended) against src_q76's engine, W4A4 + FP8 KV, R 128, B_f 32, CUTLASS MoE; pairs run in turn on one GPU.
- Capacity at t = 0: src_q76 4.725 / 4.812, src_q78 4.969 / 4.873 req/s. By the rule written before the job (both pairs at 1.02 or more), the verdict is "mixed".
- GSM8K, 1,219 problems: 0.9565 (src_q76's engine in VL3: 0.9573). Steps per canvas as src_q76's (14.15–14.40).
- Profiler window (PF3's): 6.892 against 7.031 ms a canvas step. Attention 0.794 -> 0.724, routing 0.054 -> 0.028, copies 0.092 -> 0.036.
- Single-run ablations on GPU 1 (within one run's spread): without `mask` 0.971, without `rows` 0.957.

**With the fused kernels and the CUTLASS MoE, against vLLM (VL3, job 3664325, 2026-10-30 21:24–21:48; `dev_guide.md` Section 10.223): FluxServe 1.06–1.12× vLLM's capacity, +24–26% on the old engine, GSM8K kept.** Tree src_q76, `--fused-ops all --moe-fp4-backend cutlass`, one node:
- Capacity at t = 0: new 4.493 (R 128, B_f 16) and 4.762 (B_f 32) req/s; old 3.615 and 3.770; vLLM NVFP4 + FP8 KV at max-num-seqs 32 4.244 (budget 4,096) and 4.388 (16,384). Output tokens per second new 1,640 / 1,720, vLLM 1,580 / 1,606.
- GSM8K, 1,219 problems: new 0.9573, old 0.9565. Steps per canvas within 1% of the old engine's.

**Against vLLM 0.32.0 (VL2, job 3663951, 2026-10-30 18:33–19:36; `dev_guide.md` Section 10.218): BF16 ties, vLLM's W4A4 + FP8 KV path serves 1.18–1.22× FluxServe's.** Capacity at t = 0 (capacity90, 1,000 requests), same prompts, cap and generation config:
- BF16: FluxServe R 128 B_f 16 3.277, B_f 32 3.486; vLLM's best (max-num-seqs 32, budget 8,192) 3.366. FluxServe / vLLM 0.974 (B_f 16), 1.036 (B_f 32).
- W4A4 + FP8 KV (vLLM: NVIDIA's NVFP4 checkpoint, experts only, as ours): FluxServe B_f 16 3.555, B_f 32 3.674, R 256 B_f 32 3.696; vLLM max-num-seqs 32 at budgets 4,096 / 8,192 / 16,384: 4.391 / 4.348 / 4.475. FluxServe / vLLM 0.81–0.85. From BF16 to W4A4 FluxServe gains 5–9%, vLLM 29–30%.
- Same work per request: denoising steps per canvas BF16 13.4 (both), W4A4 about 14.3 (both); the gap is per-step speed (profiles PF1/PF2, `dev_guide.md` Sections 10.217–10.218).
- vLLM at max-num-seqs 128 or more runs about 8 requests at a time and serves 2.85–2.92 (BF16) and 3.94–4.08 (W4A4).
- GSM8K 0.914–0.949 over all runs; vLLM BF16 at 256 is 0.035 below FluxServe B_f 16.

**Against vLLM 0.32.0 (VL1, job 3663452, 2026-10-30; `dev_guide.md` Section 10.216): void, rerun as VL2 (job 3663951).** vLLM refused every request (HTTP 400: a diffusion request must keep temperature 1.0 and carry no seed). FluxServe's own capacity at t = 0 in that job: W4A4 + FP8 KV (R 128, B_f 16, 1,088 pages) **3.545 req/s** (0.988× CI1's 3.588), 1,305 output tok/s, GSM8K 0.949; BF16 **3.308 req/s**, 1,213 tok/s, GSM8K 0.934. No preemption (at most 301 / 299 pages in use).

**The short workload on the frozen engine, part 2 (SG2, job 3642477, 2026-10-26 10:38–18:07; `dev_guide.md` Section 10.152): valid; FS's gain repeats over the request orders; R = 128 pays against 16; the canvas vector pays only at large R.** SG1's engine and schedules; readers `m8/short/sl_read.py` and `m8/short/sg2_read.py` over SG1's and SG2's runs (outputs `m8/short/sl_read_3641545_3642477.txt`, `m8/short/sg2_read_3642477.txt`).
- (c2) Every request of the 36 runs completed; no server error; no preemption (at most 411 of 1,088 pages held); 0.1–0.6% end at the cap; GSM8K 0.923–0.969, no run more than 0.03 below FCFS's.
- **(g3) FCFS / FS of the mean over S1, S2, S3, S6 per request order: 1.327, 1.385, 1.370**; worst P99 ratio 0.678, 0.785, 0.788. Median over the orders: W2 1.555, W1 1.430, Azure code 1.337, Poisson 1.0 1.201; every mean's paired bootstrap interval above 1 (12 of 12). FS's P99 is 6–47% above FCFS's in every cell.
- **(g1) the account holds:** A → + blend gains 13.0% at R = 128 (geometric mean 1.130) and loses 4.0% at R = 16 (0.960). At R = 16 the prompt vector carries the gain (FCFS / A 1.667) and the canvas vector adds nothing (1.007); at R = 128 it adds 9.0% (SG1).
- **(g2) R = 128 pays against 16:** FS's mean at R = 128 / at R = 16 is W2 0.825, W1 0.697, Azure code 0.903, Poisson 1.0 0.888; worst P99 ratio against FCFS at R = 16 0.711 against 0.729 (within 0.05).
- (g4) R = 128 against 64 (reported): FS's mean ties (geometric mean 1.008: W2 0.948, W1 0.876, Azure code 1.044, Poisson 1.0 1.189), FCFS's falls 5.8% (0.942); FCFS / FS at R = 64 is 1.420 (order 0) against 1.327 at R = 128.
- The guard (C = 1) against + blend on S1, S2, S3, S6: the mean +38.9% at R = 128 and +28.9% at R = 16, for a P99 1.38–2.29× and 1.53–4.48× better.

**The short workload on the frozen engine, part 1 (SG1, job 3641545, 2026-10-26 03:26–10:11; `dev_guide.md` Section 10.149): valid; much to reorder; the prompt and canvas vectors carry the gain, the guard gives back more than half of it.** FP8 KV + W4A4, R = 128 on 1,088 pages, B_f = 16, cap 2,048, schedules at CI1's C = 3.588.
- (c1) FCFS's capacity at t = 0 is 3.575 req/s (0.996× C); FS's is 1.164× FCFS's (capacity90's definition, as in SL1). (c2) Every request of the 44 runs completed; no server error, no KV exhaustion, no preemption (the residents held at most 484 of 1,088 pages); 0.1–0.4% end at the cap; GSM8K 0.923–0.973, no run more than 0.03 below FCFS's.
- **FCFS / rung of the mean over S1, S2, S3, S6 (order 0):** A 1.630, + canvas vector 1.825, + blend 1.843, **FS 1.327**, **Oracle 2.138**; worst P99 ratio 0.212, 0.307, 0.298, 0.678, 0.311. By the rung rule A helps (5 of 6, 1.399) and the canvas vector helps (6 of 6, 1.090); the blend (0.987) and the guard (0.777) do not.
- FS / FCFS per schedule (order 0, paired bootstrap 95%): W2 1.555 [1.495, 1.620], W1 1.435 [1.395, 1.476], Azure code 1.320 [1.268, 1.378], Poisson 1.0 1.053 [1.010, 1.100]; P99 0.937, 0.799, 0.775, 0.678. Orders 1 and 2 and the comparison with R = 16 and 64: SG2, above.
- The guard (C = 1) against + blend: P99 1.38–2.29× better for a mean 4.8–73.1% higher (+28.6% over the six schedules; LLaDA2.0-mini's SL1: +4.0%).
- Why Gemma has more to reorder than LLaDA2.0-mini: FCFS's batch of 16 rows is full for 70–90% of the time in S1, S2, S3, S6 (LLaDA2.0-mini's 128 rows: 8–56%), and in W2 FCFS waits 112 s for a slot on average.

**The short workload's inputs with the cap of 2,048 (CI1, job 3640495, 2026-10-25; `dev_guide.md` Section 10.144).** Frozen engine (FP8 KV + W4A4, R = 128, B_f = 16, 1,088 pages), cap 2,048.
- **C = 3.588 req/s** (n / makespan 3.557), δ = 9.633 ms per row-forward. Schedules: `m8/short/gemma_c2k/arr` (c359); SG1 and SG2 run on them.
- Every request completed (614 on fixed slots, 5,845, 1,000), with no server error; 0.1–0.3% end at the cap (1.1% of the tokens). Output tokens: mean 369, p50 306, p99 1,488; 3.0% above 1,024.
- Canvas vector at layer 18 (τ 0.730 / 0.706). The Oracle table holds 5,845 requests (11,848 blocks). GSM8K in the evaluation trace: **0.954** (GS0: 0.957).

**The short workload's inputs without a cap (PI1, job 3639993; `dev_guide.md` Section 10.138).** Frozen engine: FP8 KV + W4A4, R = 128, B_f = 16, 1,088 pages; no output cap, window 32,768.
- Every request completed: calibration 614, evaluation trace 5,845 (on fixed slots with a window of 16,384), capacity 1,000.
- Output mean 398 tokens (366 with the cap), p99 1,559. One request of 1,000 ran to the window (32,512 tokens, 8.2% of the tokens).
- **C = 3.603 req/s** (the completion rate of the first 90%; n / makespan gave 2.093, set by that request's 478 s), δ = 9.598 ms. Schedules: `m8/short/gemma/arr` (c360).
- Canvas vector at layer 18 (τ 0.725 / 0.691). The Oracle table holds 5,845 requests. GSM8K 0.951 (GS0, capped: 0.957).
- The runs (SG1, SG2: GS1's and GS2's sets) are chained after LLaDA2.0-mini's (`m7/chain42.sh`).

**The forward batch on the new engine (BS1, BS2, 2026-10-25; `dev_guide.md` Section 10.135).** FP8 KV + W4A4 at R = 128 (544 pages): 3.406 (B_f 8), 3.768 (16), 3.788 (32) req/s; **B_f = 16 chosen** (1.30× RW2's BF16 at 8). R = 256 on 1,088 pages fits: 3.837 at B_f 32, at most 572 pages in use, no preemption.

**The new engine's inputs: FP8 KV + NVFP4 W4A4, R = 128 on 544 pages (GS0, job 3638569, 2026-10-25; `dev_guide.md` Section 10.129).** The standard engine (page pool, recompute preemption, fused sampler, MoE table, plans of 2, B_f = 8) with `--kv-cache-dtype fp8_e4m3` and `--moe-fp4 w4a4` (the user's rule: accuracy kept → the engine takes it).
- Accuracy kept: GSM8K 0.957 on the 1,219 requests of the evaluation trace (BF16 0.949, KT3).
- FCFS's capacity at t = 0: 3.333 req/s (BF16 engine at R = 64: 2.933, gate2), no preemption, at most 283 of 544 pages in use; δ = 10.705 ms. A canvas takes 14.185 forwards against 13.312 (+6.6%).
- The estimator transfers unchanged: canvas-vector layer 18 (10-fold τ 0.683); held out, prompt vector 0.431, canvas vector 0.712, blend after one block 0.679 (BF16 engine 0.431, 0.718, 0.678).
- The runs (GS1, GS2) wait for BS1's choice of B_f (Section 10.130); the profiles and the Oracle table stay, C, δ and the schedules are measured again at that B_f.

**Engine** (jobs 3610177, 3610300; Part II Section 3i): continuous batching on the paged scheduler with per-request seeds (FluxServe had static batches), R = 16, B_f = 8: capacity 1.017 → **1.680 req/s**, texts one request at a time identical to the static path (60 / 60), GSM8K 0.907 at concurrency 32. Admission estimate: τ 0.435 held out (5845 evaluation traces), 0.424 on the engine's 10,443 admissions.

**Final engine (gate2, job 3619912, 2026-10-20 10:24–12:06; `dev_guide.md` Section 10.71).** By the gate's rules, written before it ran:
- the one-pass sampler is kept: GSM8K 1158 / 1219 (0.950) against the reference sampler's 1159 / 1219 (0.951); forwards per canvas of its evaluation trace 13.312 against 13.287 in job 3610582 (+0.2%);
- the MoE table is kept: 60 / 60 texts identical with and without it; capacity 2.514 against 2.122 req/s (+18.5%);
- plans of 2 forwards are kept: capacity 2.933 (T = 2), 2.927 (T = 4), 2.834 (T = 8) against the canvas loop's 2.514; T = 4's 60 texts identical to the canvas loop's.
- **C = 2.933 req/s** (the reference sampler with the table: 1.907); guard step δ = 12.92 ms per row-forward (full-forward rule with B_f = 8 over 1599 full plans, 96% of the row-forwards); schedules `m5/arrivals/gemmaF/*c293.npy`; Oracle table `m5/oracle/oracle_gemma_final.json` from the gate's evaluation trace (5845 / 5845).
- **Not done:** the layer calibration failed on every request (a host mask multiplied with device layer outputs in `DecodeTracer._write_layer_means`), so the canvas-vector and prompt profiles of this engine were not built. Fixed in tree `src_q32`; J3b′ (`m5/submit_gemmaladder.sh`) builds them first.

**Final-engine results:** the standard set on the page pool and the probe with keep, below (J3c, J3d, GPK). Before them: the step profile (job 3614145: the sampler step is 21.7% of the plans' time at 6 or more rows; rule 20%) adopted the one-pass sampler, built and CPU-tested (`dev_guide.md` Section 10.58); the MoE table for E = 128, N = 704 was tuned on GPU 1 of job 3614242 (`m5/l20final/run_3614242/moe_gemma`; 13 values of M from 16 to 4096, 432 tile configurations): **its outputs are bit-identical to the default tiles at every M**, the first half of its adoption rule (`experiment.md` P.GEM.A). Their gates (GSM8K within 0.02 of the reference sampler on 1219 requests; capacity +2% with the table) are in gate2 (`m5/submit_gate2.sh`; job 3614358 was cancelled when the user reordered the queue).

**Standard set on the page pool at R = 64 (J3c, job 3633575, 2026-10-23 16:25 to 10-24 00:24; J3d, job 3634005, 10-24 00:24–07:47; tree `src_q44`; `m7/submit_gemmastd.sh`, `m7/submit_gemmastd2.sh`; reader `m7/gemmastd_read.py`, output `m7/gemmastd/j3cd_read_3633575_3634005.txt`; `dev_guide.md` Section 10.106).** gate2's engine on the pool of 272 pages, native admission, recompute preemption (never used: no preemption in any run, at most 207 pages held), C = 2.933 req/s, guard step 12.92 ms. Profiles built in J3c: canvas-vector layer 18 (10-fold τ 0.696), prompt profile `m5/profiles/profile_gemma_final.npz`; **held out on the 5,845 evaluation requests the prompt vector has τ 0.431 at arrival and the canvas vector 0.718 at the first forward** (blend after one block 0.678, two 0.474, three 0.439; `m7/gemmastd/run_3633575/stage_tau_gemma.json`).

FCFS / policy, mean / P99, request order 0, R = 64 (FCFS's mean 174.9, 28.6, 15.6, 5.1, 6.0, 18.6 s):

| schedule | A | + canvas vector | + blend | FS (+ guard) | Oracle |
|---|---|---|---|---|---|
| BurstGPT W2 0.5 | 1.59 / 0.58 | 1.72 / 0.61 | 1.70 / 0.60 | 1.41 / 0.96 | 2.23 / 0.61 |
| BurstGPT W1 0.9 | 1.72 / 0.22 | 2.08 / 0.28 | 2.10 / 0.28 | 1.38 / 0.79 | 2.44 / 0.29 |
| Azure code W1 0.5 | 1.57 / 0.43 | 1.76 / 0.49 | 1.81 / 0.50 | 1.37 / 0.74 | 1.94 / 0.47 |
| Poisson 0.9 | 1.12 / 0.35 | 1.17 / 0.36 | 1.21 / 0.44 | 0.99 / 0.74 | 1.38 / 0.54 |
| Poisson 0.95 | 1.14 / 0.26 | 1.10 / 0.22 | 1.35 / 0.42 | 1.09 / 0.75 | 1.31 / 0.28 |
| Poisson 1.0 | 1.79 / 0.14 | 1.97 / 0.16 | 1.96 / 0.16 | 1.21 / 0.70 | 2.35 / 0.18 |
| geometric mean, worst P99 | 1.66, 0.14 | 1.87, 0.16 | 1.89, 0.16 | 1.34, 0.70 | 2.23, 0.18 |

- Rung rule (each rung over the row above, six schedules): A helps (6 of 6, geometric mean 1.462), + canvas vector helps (5 of 6, 1.084), + blend helps (4 of 6, 1.047); the guard does not (0 of 6, 0.742: +34.8% of the mean), and buys a P99 1.48–4.41× lower than + blend's. + blend reaches 75–92% of the Oracle's gain, FS 30–56%.
- Repetitions (J3d): FS / FCFS 1.341 / 1.325 / 1.306 in request orders 0 / 1 / 2, worst P99 ratio 0.70 / 0.75 / 0.74.
- The resident limit (J3d at R = 16 on the same pool): A → + blend gains 13.5% at R = 64 (W2 7.3%, W1 22.1%, Azure code 15.3%, Poisson 1.0 9.7%) against 3.7% at R = 16, so **rule (g1), the account, holds**; FCFS does not change with R (its means at 64 / 16: 1.007, 1.058, 1.032, 0.969). FS at R = 64 / at R = 16: W2 0.959, W1 0.865, Azure code 0.964, Poisson 1.0 0.938, worst P99 ratio against FCFS at R = 16 0.733 against 0.700: (g2) misses in W2 (rule ≤ 0.90). R = 16, FCFS / policy, four queued schedules: A 1.570, + canvas vector 1.642, + blend 1.628, FS 1.229 (worst P99 0.70).
- Where R binds: FCFS waits for a slot at R = 64 in W2 141.6 s on average (68% of the requests more than 1 s), W1 13.1 s, Azure code 2.6 s, Poisson 1.0 0.55 s; at R = 16 152.5, 20.8, 9.7, 12.4 s. In W2's burst the queue drains at the rate B_f = 8 sets, whatever R.
- Checks: FCFS's capacity at t = 0 2.892 req/s (0.974 of GP1c's), FS's 2.956 (+2.2%: no throughput cost); every request completed; GSM8K 0.919–0.975 over 72 runs, one run more than 0.03 below FCFS (FS at R = 16, Poisson 1.0: 0.919 against 0.952).

**The probe that keeps its forwards (GPK, job 3635010, 2026-10-24 07:47–10:45; `m7/submit_gemmaprobe.sh`, reader `m7/gemmaprobe_read.py`, output `m7/gemmaprobe/gpk_read_3635010.txt`; `dev_guide.md` Section 10.106).** FS at R = 64 with the arrival probe (4 slots, gate queue:128); mean / P99 (s):

| run | W2 | W1 | Azure code | Poisson 1.0 |
|---|---|---|---|---|
| FS + probe, keep | 113.06 / 490 | 21.28 / 119 | 11.27 / 50 | 15.36 / 40 |
| FS + plain probe | 135.12 / 541 | 22.03 / 132 | 11.31 / 50 | 14.87 / 39 |
| FS (this job) | 120.73 / 457 | 22.53 / 120 | 10.91 / 47 | 15.81 / 41 |
| FS (J3c) | 123.98 / 466 | 20.68 / 114 | 11.38 / 51 | 15.37 / 40 |

- (k0) holds: every request completed, no preemption; with keep 2,930 probes and 5,860 steps kept.
- (k1) does not hold: keep / FS 0.936 in W2 (rule ≤ 0.90; P99 1.072), W1 0.945, Azure code 1.033 (rule ≤ 1.03), Poisson 1.0 0.972; against J3c's FS 0.912 in W2.
- (k2) holds: keep / plain probe 0.837 in W2; the plain probe costs 12% of W2's mean and 7.8% of capacity (2.726 against 2.956 req/s), keep 1.2% (2.922).
- The same FS configuration in GPK and in J3c differs by up to 9% (W1 1.089, W2 0.974): the probe's gains are within it.

**KV as a page pool (GP1c, job 3631048, 2026-10-23 05:02–08:04; tree `src_q40`; `m6/submit_gemmapage1c.sh`, `m6/gemmapage1b_read.py`; `dev_guide.md` Section 10.99).** All runs in the memory R = 16 reserves (272 pages of 256 tokens), gate2's engine (C = 2.933, δ 12.92 ms); FS-A = srpt on the prompt profile `m4/profiles/profile_gemma.npz` with the guard (no mask profile yet).
- The pool is exact and costs nothing: the 60 texts one at a time are identical to the fixed slots' (p1); capacity at R = 16 2.970 against 2.973 req/s (p3); at R = 64 2.968 req/s, **no preemption in any run** (the residents held at most 199 pages): once paged, Gemma's memory does not bind at R = 64 on this workload, and R does not raise its capacity (B_f = 8 sets it).
- Mean (s), W2 0.5 / Poisson 1.0: FCFS fixed R = 16 156.70 / 16.37; FS-A fixed R = 16 111.27 / 14.12 (**29 of 3,874 W2 requests dropped**, "KV cache exhausted"); FS-A pool R = 64, native admission 110.85 / 14.85; FS-A pool R = 64, our predictive admission 124.61 / 19.66; FS-A fixed R = 26 at `max_model_len` 2,560 64.02 / 13.90 (489 of 3,874 dropped: not valid). FCFS / FS-A on fixed slots: 1.41 (W2), 1.16 (Poisson 1.0).
- Rules: (p1), (p3), (p7) hold; (p2) fails on the fixed slots only (the drops); (p4) and (p5) fail: our admission is 12% worse in W2 and 32% in Poisson 1.0 than the native one, and 5.4% lower in capacity (2.807 req/s): its convolution costs 9–10.5 ms of CPU per plan at 48–64 residents and it held admission in 790 plans while the pool never overflowed; (p6) is not testable (no preemption, so the kept canvas had nothing to keep).
- The fixed slots' drops are a ledger error, not memory: with plans of T forwards the fixed-slot runner sends a canvas of reserve with every plan, so the native scheduler's page count grows by a page per plan (fixed for the pool in `src_q37`, not for the fixed slots); the KV sits in the reserved slots. J3b′ as prepared (fixed slots) would have dropped requests.
- **Decided (user, 2026-10-23: "按照你的建议来，并且修掉bug"): the standard set runs on the pool with native admission and recompute preemption, R = 64 main, R = 16 on the same pool as the reference** (J3c `m7/submit_gemmastd.sh`, J3d `m7/submit_gemmastd2.sh`, chained; `dev_guide.md` Section 10.100). The fixed slots' ledger is fixed in tree `src_q44` (two CPU tests reproduce the bug on `src_q43`: 31 pages against a slot's share of 17).

**Kernel profile and NVFP4 experts (KT1, job 3637338; `dev_guide.md` Section 10.117).** Under a burst (8.6 rows per plan), kernels run 82.0% of the wall time, 79.6 ms per forward: the MoE GEMM 40.6%, the dense GEMMs 38.1% (the sampler's 4.1%), copies 8.8%, attention 5.4%. The host path's 18% comes first by dev_note §29.6's rule. NVFP4: FlashInfer 0.6.18's b12x W4A16 path refuses Gemma's `gelu_tanh` (it takes `silu` only); W4A4 runs one layer in 0.40–0.62× the Triton BF16 MoE's time, with a layer error of 0.21 against BF16. Its end-to-end accuracy runs in KT3 (job 3637594, pending).

**NVFP4 W4A4 end to end (KT3, job 3637594; `dev_guide.md` Sections 10.121, 10.124).** GSM8K 0.944 against BF16's 0.949 (−0.005; (q1), (q2) hold); the experts take 13.1 GiB against 42.5. Capacity at t = 0 (R = 64, 272 pages): 2.341 against 2.889 req/s (0.81×), but this is a compile artifact: FlashInfer compiled 69 b12x kernels (one per token count up to 80) while serving, 35–39 inside the capacity run. Steps without a compile take 0.78–0.80× BF16's time. Tree `src_q55` warms the kernels before the server starts: in RW2 (job 3638415) **W4A4 has 1.23× BF16's capacity on the same GPU (3.561 against 2.894 req/s)**, with no compile after the warm-up. W4A4 is a candidate for Gemma's engine; using it is the user's call.

**The FP8 KV cache (KV8, job 3637834; `dev_guide.md` Section 10.122).** On the standard engine (B_f = 8, page pool, recompute preemption):
- GSM8K 0.958 with FP8 against 0.953 with BF16 (+0.005; (v2) holds); 544 pages in the bytes of 272.
- Capacity at t = 0 (500 requests): BF16 R = 64 2.893 req/s; FP8 R = 64 2.839 (0.981×); FP8 R = 128 2.844 (0.983×). The pool does not bind at t = 0 (149 pages in use at R = 64; 276 of 544 at R = 128, no preemption): Gemma's capacity is bound by B_f = 8.
- FP8 KV goes into Gemma's engine (the user's rule); it makes R = 128 possible in the same bytes. Whether R = 128 helps Gemma's schedules (W2's requests wait for a slot at R = 64) is for Gemma's rerun, the user's call.

**Legacy results, engine of 1.680 req/s** (jobs 3610582 and 3611702; `dev_guide.md` Sections 10.43, 10.45). FCFS / policy, mean / P99:

| schedule | A | guard C = 1 | guard C = 2 |
|---|---|---|---|
| BurstGPT W2 0.5 | 1.77 / 0.64 | 1.41 / 0.96 | 1.28 / 0.99 |
| BurstGPT W1 0.9 | 1.75 / 0.27 | 1.15 / 0.74 | 1.06 / 0.87 |
| Azure code W1 0.5 | 1.49 / 0.49 | 1.25 / 0.86 | 1.17 / 0.94 |
| Poisson 0.9 | 1.31 / 0.67 | 1.21 / 0.93 | 1.07 / 0.90 |
| Poisson 0.95 | 1.02 / 0.49 | 1.22 / 0.98 | 0.93 / 0.80 |
| Poisson 1.0 | 1.48 / 0.13 | 1.40 / 0.84 | 1.13 / 0.89 |
| geometric mean, worst P99 | 1.616, 0.13 | 1.300, 0.74 | 1.158, 0.87 |

- Unlike the LLaDA models, A gains under Poisson too: R = 16 leaves an admission queue (FCFS waits 2.8–21.6 s for admission).
- At Poisson 1.0 (above capacity) A's P99 is 338.9 s against FCFS's 44.3 s; the guard brings it to 52.7 s and keeps 1.40× of the mean.
- GSM8K 0.923–0.961 for FCFS, A and guard C = 1 on every schedule. The guard's cost is the TTFB P90 (W1: guard 76.1 s, A 15.5 s, FCFS 75.5 s).
- In the simulator A reaches 60–73% of the Oracle's gain (CPU job 3610733); the Oracle has not run on the engine.

## I.5 Nemotron-Labs-Diffusion-14B

**P0** (job 3665880, `src_q88`; dev_guide §10.252).
- **Oracle:** the evaluation trace gives `m5/oracle/oracle_nemotron_c4k_q86.json`, 5,845 requests.
- **Light-load reference:** 0.452 s per output block (300 requests).


### Legacy (older engines, or the scheduler before the complete formula; history)

**The new engine's inputs (IN1, job 3664930, 2026-10-31 02:30–03:27; `dev_guide.md` Section 10.246): C 1.056 req/s = 1.475x the frozen engine; δ 2.566 ms.** Tree src_q86, arm E (graphs every 8 rows, plans of 2, `--fused-ops qkv,norms`). capacity90 of the FCFS burst of 1,000: t90 852.6 s, makespan 1,000.1 s, 45 requests at the 4,096 cap (the frozen engine 0.716, NI1). δ from 2,746 of 3,985 plans with at least 58 rows (2.532 without a prefill, 7.220 with one; frozen 3.812). Schedules `c106` (W2 1,426 arrivals over 44.9 min, W1 1,996 over 35.0, Azure code 600 over 18.9, Poisson 600 each). Profiles from 614 calibration prompts: mask layer 19. The formula's costs from 39 whole prompts: a 0.066697 ms per token, b 0.001526, B 0.04884 (r² 0.9999). Inputs in `m8/short/nemotron_c4k_q86`.

**Graphs every 8 rows + plans of 2 forwards (GB4, job 3664859, 2026-10-31 01:47–02:12; `dev_guide.md` Section 10.244): 1.354x the frozen engine's capacity, 1.421x with the fused attention and norms; GSM8K 1,219 0.9221 (frozen 0.924).** Tree src_q86, bursts of 300 at t = 0: frozen 0.682; graphs every 8 + plans of 2 0.924 / 0.893 (two GPUs); + `--fused-ops qkv,norms` 0.969 / 0.929. Rows a forward rise from 22.6 to 25–31. The schedule results below are on the frozen engine (C 0.716).

**Decode graphs every 8 rows (GB3, job 3664822, 2026-10-31 01:21–01:47; `dev_guide.md` Section 10.240): +9.5–12.7% capacity, outputs unchanged; the fused attention and norms add nothing.** Tree src_q85, the frozen engine (SN1's) with `--cuda-graph-capture-bs 1 2 4 8 16 24 32 40 48 56 64` instead of powers of two; bursts of 300 at t = 0, each arm on both GPUs.
- Capacity of the burst: frozen 0.698 / 0.680, graphs every 8 rows 0.764 / 0.766 (1.095x / 1.127x), with `--fused-ops qkv,norms` 0.751 / 0.763 (0.983x / 0.996x of graphs every 8).
- Why: forwards ran about 22 of B_f 64 rows and were padded to the next power-of-two graph (§10.238). cuBLAS itself runs gate_up at 415 TFLOPS at M = 2,048 (81% of peak, at the 600 W cap).
- Next: GB4 (job 3664859) adds plans of 2 forwards (KT1: 1.29x the block loop) with GSM8K on 1,219.

**The short workload on the frozen engine, headline cells (SN1, job 3646846, 2026-10-27 07:58–14:56; inputs NI1, job 3646791, 07:27–07:55; `dev_guide.md` Section 10.159): valid; FS 1.13–1.18× FCFS's mean.** BS1's engine (R = 1024, B_f = 64) + FP8 KV, cap 4,096, thinking on.
- NI1: **C = 0.716 req/s** (1.144× BS1's 0.626), δ 3.812 ms; mask vector at layer 19 (τ 0.669); 4.6–5.4% at the cap. Schedules: W2 967, W1 1,353, Azure code 600, Poisson 600 requests.
- (c1) FCFS's capacity at t = 0 is 0.704 req/s (0.983× C); FS's is 1.111× FCFS's (capacity90's definition). (c2) Every request of the 24 runs completed, no server error; 3.7–6.0% at the cap; GSM8K 0.897–0.957; two runs named: FS in order 2 on Azure code (0.914 vs FCFS's 0.948) and Poisson 1.0 (0.914 vs 0.957), each on 116 problems.
- **FS / FCFS of the mean, median over three request orders [min, max]:** W2 **1.416** [1.366, 1.424], W1 1.047 [0.999, 1.168], Azure code **1.133** [1.127, 1.139], Poisson 1.0 1.025 [0.992, 1.089]. Geometric mean **1.126 / 1.152 / 1.176**. By the claim rule FS is faster on W2 and Azure code; W1 and Poisson 1.0 have an order whose interval holds 1.
- FS's P99 is 10% above FCFS's on W2 and within 2% elsewhere; its TTFB P90 is 2–9× better. Under FCFS every request waits 1.5–1.9 s for its first plan (60–71% over 1 s), which is why Nemotron gains on Azure code where the LLaDA models do not.

**FP8 KV (NK1, job 3639646; `dev_guide.md` Section 10.137): accuracy kept, so it enters the engine.** GSM8K 0.924 against BF16's 0.907 (+0.016). Every request completed, and the pool is 20,491 pages against 10,245. Capacity is 1.015× at B_f 32: the short workload used at most 2,375 pages. 3 / 30 texts one at a time are equal (FP8 changes the numerics). Nemotron has no routed experts, so W4A4 does not apply.

**The forward batch (BS1, 2026-10-25; `dev_guide.md` Section 10.135).** BF16 at R = 1024: 0.529 (B_f 32), 0.626 (64), 0.643 (128) req/s; **B_f = 64 chosen** (1.18×). FP8 KV needs no code (LLaDA's FA4 runner's path); its accuracy check is NK1 (job 3639646, pending).

**Engine** (job 3612456; `dev_guide.md` Section 10.48): threshold 0.9, block = page = 32, FA4 paged, decode graphs, thinking on, output cap 4096 tokens. Capacity at t = 0 (300 requests): 0.372 (R = B_f = 16), 0.418 (R = B_f = 32), **0.442 req/s (R = 64, B_f = 32)**, texts one request at a time identical (8 / 8) across R and with the statistics on and off. Plans are block-synchronous: 19.6 of 32 rows per forward at saturation. Guard step δ = 5.24 ms per row-forward. Admission estimate: τ 0.395 ten-fold on the calibration prompts, 0.370 held out on 660 evaluation requests.

**Final engine.** The step profile (job 3614145) puts the decode step, statistics and commit step at 4.2% of the plans' time (rule for a kernel: 10%), so Nemotron runs without a decode-step kernel; its time is the denoising forward (82.1%) and the commit forward (13.6%), at 19.4 of 32 rows per forward. The engine adds the prefill token budget (`dev_guide.md` Section 10.58), which removed the OOM: the first-block run over the evaluation split failed after 225 of 5845 requests without it and answered 5845 / 5845 with it. The evaluation split is now complete (5845 requests, 125,541 blocks). Mask vector: layer 18 (graph against eager on 40 requests: cosine median 0.99998; texts one at a time with the tap 8 / 8 identical).

**Estimator, held out** (blend weights 0.3, 0.35, 0.25, 0.4, 0.3, 0.85):

| finished blocks b | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| prompt vector (static) | 0.404 | 0.403 | 0.414 | 0.413 | 0.398 | 0.384 | 0.347 |
| mask vector (static) | 0.661 | 0.608 | 0.599 | 0.585 | 0.576 | 0.558 | 0.542 |
| prompt + blocks (policy A) | – | 0.490 | 0.500 | 0.510 | 0.502 | 0.492 | 0.490 |
| mask + blocks | – | 0.583 | 0.594 | 0.591 | 0.578 | 0.560 | 0.550 |
| **FlowServe (calibrated blend)** | **0.661** | **0.623** | **0.618** | **0.610** | **0.605** | **0.587** | **0.562** |

**Final engine (gate2, job 3619912; `dev_guide.md` Section 10.71).** By the gate's rules:
- the GPU tests pass (10 passed, 3 skipped without the paged-KV overlay; 13 passed with it);
- **plans of T forwards are not kept**: in the plan path a request whose last block runs past its reserved KV pages fails ("KV pages cover 4128 positions, its block ends at 4130"): 1 of the 30 texts one at a time (T = 2), and 32 (T = 2) and 81 (T = 1) of the 300 requests of the capacity runs; the block loop completes all 300. An engine bug of the plan path, not fixed;
- FA4's paged KV on sm_120 is kept: 30 / 30 texts identical; capacity 0.526 against 0.410 req/s (+28%).
- **C = 0.526 req/s** (block loop, paged KV); δ = 4.14 ms per row-forward (plans that start with at least 29 rows, as the legacy δ of 5.24 ms); schedules `m5/arrivals/nemotronF/*c53.npy`, BurstGPT thinned for this capacity as the legacy schedules (W2 710 and W1 994 requests; thinned for 2.87 req/s they would be 3874 requests over 4.1 h); profiles and Oracle table of job 3614145.

**Final-engine results: J8, the standard set at R = 1024** (job 3628257, 2026-10-22 06:05–18:39; `dev_guide.md` Section 10.88). Block-synchronous plans, FA4 paged KV, B_f = 32, R = 1024 (every request resident; the pool holds W2's peak). Capacity at t = 0 0.544 req/s (FCFS; 0.526 at R = 64 in gate2). Every request completed in the 52 runs; GSM8K 0.862–0.948. Mean (P99) in s, then FCFS / policy for the mean / the P99, request order 0:

| rung | W2 0.5 | W1 0.9 | Azure code 0.5 | Poisson 0.9 | Poisson 0.95 | Poisson 1.0 |
|---|---|---|---|---|---|---|
| FCFS | 147.7 (483) | 34.2 (234) | 85.2 (308) | 30.9 (164) | 31.4 (187) | 37.2 (220) |
| A | 102.5 (671) 1.44/0.72 | 37.9 (278) 0.90/0.84 | 68.5 (329) 1.24/0.94 | 36.0 (195) 0.86/0.84 | 29.8 (177) 1.05/1.05 | 37.7 (227) 0.99/0.97 |
| + mask vector | 96.9 (664) 1.52/0.73 | 31.8 (207) 1.07/1.13 | 62.8 (344) 1.36/0.89 | 31.9 (176) 0.97/0.93 | 34.4 (210) 0.91/0.89 | 35.0 (196) 1.06/1.12 |
| + blend | 91.3 (625) 1.62/0.77 | 34.2 (239) 1.00/0.98 | 63.9 (358) 1.33/0.86 | 31.6 (199) 0.98/0.82 | 31.4 (186) 1.00/1.01 | 33.5 (200) 1.11/1.10 |
| **FS** | 98.6 (560) **1.50**/0.86 | 34.2 (238) 1.00/0.98 | 71.9 (336) **1.19**/0.92 | 31.3 (180) 0.99/0.91 | 30.7 (174) 1.02/1.08 | 36.6 (207) 1.02/1.06 |
| Oracle | 82.7 (600) 1.79/0.81 | 32.2 (198) 1.06/1.18 | 57.3 (322) 1.49/0.96 | 33.5 (195) 0.92/0.84 | 30.3 (170) 1.04/1.10 | 36.7 (214) 1.01/1.03 |

- **FS 1.16× FCFS's mean** (geometric mean over the four queued schedules; 1.25 and 1.13 in request orders 1 and 2), worst P99 ratio 0.86 (0.90, 0.80); Oracle 1.30×.
- By the rung rule A does not help (3 of 6), the mask vector does (5 of 6, −5.9% of the mean), the blend does (4 of 6, −1.9%): at R = 1024 Nemotron's gain comes from the estimates made after the first forward (the prompt vector's held-out τ 0.40, the mask vector's 0.66).
- The gain is in the bursts that queue requests (W2, Azure code); in W1 0.9 and Poisson 1.0 even the Oracle gains only 6% and 1%.
- The guard: W2's P99 1.12× better for +8% of the mean, Azure code 1.06× for +12.5%.

**Plans of 2 forwards with the KV ledger (KT1, job 3637338, tree `src_q50`; `dev_guide.md` Sections 10.112, 10.117).** The runner now reserves the pages a plan needs beyond the space already taken (Diffusion-Gemma's ledger), which fixes gate2's "KV pages cover" failure. In bursts of 56 requests every request completed, and plans of 2 forwards served 0.541 req/s against the block loop's 0.419 (1.29×). A burst of 56 is not a capacity run and the profiler covered 20 plans of each, so the ratio is the result. The plans are not in the engine under test (J8 used the block loop). Profile: kernels 90.8% of the wall time, 78.6 ms per forward, the dense GEMMs 87.6% (one CUTLASS kernel 83.5%), attention 4.6%.

**Legacy results** (job 3613371, tree `src_q20`; `dev_guide.md` Section 10.56). Mean / P90 / P99 in seconds, FCFS / policy for the mean and P99:

| schedule | FCFS mean / P90 / P99 | A: mean / P90 / P99 (ratios) | A + guard C = 1: mean / P90 / P99 (ratios) | TTFB P90 FCFS / A / guard |
|---|---|---|---|---|
| BurstGPT W2 0.5 | 185.4 / 382.2 / 581.6 | 124.8 / 429.1 / 726.2 (**1.49**, 0.80) | 133.4 / 379.9 / 681.3 (**1.39**, 0.85) | 303.0 / 170.3 / 203.7 |
| BurstGPT W1 0.9 | 53.3 / 112.0 / 378.8 | 53.4 / 118.8 / 399.2 (1.00, 0.95) | 53.4 / 114.5 / 357.9 (1.00, 1.06) | 17.9 / 9.0 / 9.1 |
| Azure code W1 0.5 | 129.9 / 278.7 / 423.2 | 97.2 / 282.3 / 470.7 (**1.34**, 0.90) | 95.3 / 270.0 / 469.0 (**1.36**, 0.90) | 217.1 / 52.2 / 68.0 |
| Poisson 0.9 | 41.6 / 81.0 / 255.7 | 46.9 / 89.4 / 278.4 (0.89, 0.92) | 42.5 / 90.5 / 247.9 (0.98, 1.03) | 6.8 / 7.3 / 7.4 |
| Poisson 0.95 | 36.0 / 76.0 / 176.5 | 42.0 / 89.4 / 241.0 (0.86, 0.73) | 41.6 / 93.1 / 268.7 (0.87, 0.66) | 7.1 / 8.3 / 7.0 |
| Poisson 1.0 | 56.0 / 111.4 / 315.9 | 53.8 / 105.1 / 313.5 (1.04, 1.01) | 53.2 / 101.5 / 318.6 (1.05, 0.99) | 11.2 / 9.0 / 8.4 |
| geometric mean, worst P99 | | 1.20, 0.80 | 1.19, 0.85 | |

- *The bursts:* A cuts the mean by 1.49× (W2) and 1.34× (Azure code); the shorter half of the requests gains 72% and 64%. W1 (peak 1.43 C, TTFB P90 under FCFS only 17.9 s) has little queueing to remove.
- *Poisson 0.9 / 0.95:* the policies had nothing to decide (no plan started with 32 rows; the admission queue was empty). The differences are the work each run happened to do: under load the texts depend on the batch, and the runs differ by up to 3.8% in row-forwards and 10% in output tokens.
- *The guard changes little here:* worst P99 0.80 → 0.85 for 1% of the mean. A's tail on Nemotron consists of the longest requests (the guard's slowest 1% in W2 took a median of 2160 forwards, the 99th percentile), and γ read off the queue (median 0.003 /s with W ≈ 330 s in the burst) bounds their wait at about one queue length. A's own P99 was 0.80–0.95× in the bursts, against 0.41–0.67× on LLaDA2.0-mini.
- *GSM8K* over the six schedules: FCFS 0.894, A 0.902, guard 0.903 (n = 601 each).
- *SLO attainment* (t₁ = 23.66 ms; ratio to FCFS at k = 5): A 1.12 / 0.99 / 1.05 in the three bursts, guard 1.06 / 0.96 / 1.20; under Poisson 0.87–1.07. Smaller than the mean ratios because the bursts' queues are so long that even the short requests miss k = 7, and because a request's forwards vary between runs (median 16%).
- *The evaluation split:* this job traced 4414 of its 4671 requests; 257 failed with CUDA out of memory in the online prefill, which padded every prefilling request of a plan to the longest prompt with no token budget (`dev_guide.md` Section 10.56). With the budget built, they were traced again on job 3614145's idle GPU (Section 10.59): the split is complete.

## I.6 and Part 0–3 (historical)

The cross-model analysis of 2026-10-22 (Section I.6, on the BF16 engines of 2026-10-19) and the results on the engines before 2026-10-19 (Sections 0–3i) are in `archive/result_historical.md`, with their numbers.

