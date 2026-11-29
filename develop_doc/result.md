# Results

The current results only (restructured 2026-11-06; user: "整理一下repo里的代码和所有doc，保证doc里的内容和代码库都是新的，也不要再有错误记忆了，让doc和代码更结构化"). Every block names its job, code, inputs and reader output; its numbers are the reader's.

**Which runs count.**
- Engine: code `f502990` (`CLAUDE.md` §0) unless a block names another commit or tree; those are archived in `$FS/archive/engines_2026-11-06/` and never run again.
- Baselines: the rule of 2026-11-05 (`CONFIG.md` §2.1; user: "load-aware progressive scheduling和preemptive micro-batching是我们的main idea ... 我们的baseline和任何参与对比的算法都不能有这两个"). FCFS and DWS run block-synchronous with R = B_f; SPF and MLFQ block-synchronous with FS's R; Nemotron's baselines without the masked head. The Oracle is FS's upper bound, not a baseline.
- DWS runs without the refresh at block boundaries from RM2 on (2026-11-06; user: "往后都改，加一次对照"). The check (ab) in RS3b, RM1's DWS entry on LLaDA2.0-mini's mix at Poisson 1.5 C run again without the refresh, moved the mean −1.7% and the P90 −0.5% (rule: each within 5%; `m8/rerun/rs3b_ab_dws.txt`), so the DWS runs before it (RS1, RS2, RS3, RM1) stand.
- A run whose baselines had plans of two forwards and R > B_f (every run before 2026-11-05) stays here only until its rerun lands, marked **earlier baselines** with the rerun that replaces it.
- **Since 2026-11-08 the design is new** (`experiment.md`): four workloads (chat, reasoning, mixed, agent), baselines with plans of two forwards (DP1's `q2`, LLaDA2.0-mini below), Nemotron-8B in place of the 14B. Every block here belongs to the earlier campaign (the short and mixed workloads against block-synchronous baselines, `archive/2026-11-08/experiment.before_redesign.md`) and stays, because the paper still cites it, until the new campaign's results land.

**Superseded results** are not repeated here: `archive/2026-11-07/result.before_rm1.md` (this file before RM1 and RM1b were read, with J5), `archive/2026-11-07/result.before_rs3b_rm2_rm3.md` (this file before RS3b, RM2 and RM3 were read, with J6gb and J6c), `archive/2026-11-06/result.before_restructure.md` (this file before the restructure, with JH2, J3b, J3c, J4b, J5b, J1, J2, P0, DG1, JA1, J6nb, J6nd, MN1c, ND1, NS1, NF1, NG1, GW2b, the inputs jobs GS1, MG1b and MN1d, and the replay simulator), `archive/2026-11-01/final/result.md` and `archive/result_historical.md`.

**Defects of `f502990` that bear on these results** (found by the 2026-11-08 review and fixed on the new commit, `experiment.md` §6, item 11; nothing below is re-measured):
- **The recompute requeue gate** held a preempted request until the server was nearly empty, and a requeued request lost its arrival order. This touches Diffusion-Gemma's short workload and its load sweep (RS2, RL2), which run recompute preemption: FS, the Oracle, SPF and MLFQ ran at R = 128 and preempted, while FCFS and DWS ran at R = B_f = 32 and rarely did. The gains of the R = 128 policies there are, if anything, understated.
- **Diffusion-Gemma's fused sampler** drew a Gumbel uniform that rounded to 1.0 once in 2^24 draws, which put a uniformly random token on the next input canvas at about 1.55% of a canvas's positions every step. The committed text comes from the argmax canvas, so the cost was noise and slower convergence, for every policy alike: every Diffusion-Gemma run, its accuracy included.
- **The block-synchronous baselines' engine loop** (`--decode-plan-forwards 0`: every FCFS, DWS, SPF and MLFQ run of the earlier campaign) was slower than FS's plan loop, apart from the two main ideas: on Nemotron two launches per iteration and per-row host syncs, on LLaDA a smaller gap. FS's ratios against these baselines include it, most on Nemotron (RS3, RS3b, RM3). It is not measured; DP1 measured the FCFS with plans of two that replaces these baselines, on LLaDA2.0-mini.
- **FS's row contention** counted prefill rows as decode rows and weighted each interval with the next plan's fullness. Every FS and Oracle run with `ROWCONT` had w biased high, nearer the remaining work's order where the decode rows were not full; the effect is likely small on the short workload and larger in prefill-heavy phases.
- **Output texts** were decoded chunk by chunk, so a multi-byte character across a block (or plan) boundary became U+FFFD. Latencies and token counts are unaffected. It touches the recorded texts (the LLM judge's rows, identical-text checks): rarely GSM8K and BigCodeBench (ASCII), more often LMSYS, ShareGPT and the mix's long outputs. FS's plans and the baselines' blocks cut different chunks.
- **The host tier** dropped a finished request's device copy after its write-back (`experiment.md` §6, item 9): every mix run with `KVHOST`, every policy alike, reloaded repeated documents from the host or prefilled them again.
- **LLaDA's router** rounded its logits to bf16, where the reference computes them in fp32: every LLaDA run, every policy alike; the accuracies were measured under it.
- **Diffusion-Gemma's embedding scale** was the exact √2816 = 53.066 where HF and vLLM multiply by the bf16-rounded 53.0 (token and self-conditioning embeddings 0.125% larger): every Diffusion-Gemma run, every policy alike; the accuracies were measured under it (fixed on 2026-11-09, `experiment.md` §6, item 12).
- **The load client** dropped failed requests from its latency statistics. The validity rule (v1) required every request to complete, so the runs here are not affected.

**Conventions.**
- Ratios are FCFS / policy (above 1: faster than FCFS); "baseline / FS" is named where used.
- The first 10% of each schedule's arrivals are excluded; intervals are paired bootstrap 95%.
- W2 = BurstGPT window 2 at 0.5 C; Poisson k C = seed 302 at k C; C = the model's capacity on the run's engine (`CLAUDE.md` §0).
- SLO attainment: the share of requests whose latency per output block is within s × the light load's (`m8/sched/slo_ref.json`); s = 5 for the LLaDA models and 10 for Diffusion-Gemma and Nemotron on every setting, as the paper. The reference per model is the larger of the earlier engine's and `f502990`'s (user, 2026-11-07: "slo参考选大的那个就行"; RS3b measured every model's on `f502990`): `20`, `21`, `22` and `n` (P0's) for the LLaDA models and Nemotron, `g_f502990` (RS3b's) for Diffusion-Gemma; Summary, SLO references.
- The protocol and the reading rules are in `experiment.md`; the jobs and their status in its rerun section.

## The new commit's first jobs (2026-11-09)

Not campaign results: these jobs decide whether the 2026-11-08 design may run on the new commit, and with which block. Every entry runs plans of 2 forwards; throughput is a whole burst's (1,000 requests at t = 0), not C.

**G1 = 3700267** (the gate; commit `abd2384`; 31 min; `m8/gate/submit_g1.sh`, reader `g1_read.py`; run `m7/g1/run_3700267`).
- Every LLaDA and Diffusion-Gemma entry served every request without an error line; the 12 GPU test files pass; flux-kernel's CUDA objects were built once and whole.
- GSM8K-200 without / with the fused commit: LLaDA2.0 0.930 / 0.925 (level 0.917), LLaDA2.1 0.915 / 0.930 (0.918), LLaDA2.2 in blocks of 32 with its own template 0.940 / 0.890, Diffusion-Gemma 0.960 / 0.955 (0.953). The fp32 router, the sampler's fix and the bf16 embedding scale cost no accuracy.
- The fused commit saves 1.10 of 37.15 row-forwards a block on LLaDA2.0 (3.0%), 0.48 of 13.98 on LLaDA2.1, 0.58 of 12.68 on Diffusion-Gemma (4.6%); the full forward takes 50.7 against 49.6 ms on LLaDA2.0 with 8 extra graph rows. Burst throughput with / without: LLaDA2.0 8.579 / 8.583 req/s, Diffusion-Gemma 5.817 / 5.696.
- Continuum on the agent replay with tool times (8 sessions, 480 s): 498 rounds, 490 pins, 478 reused, 12 expired, 0 given up as the last resort.
- `PROBE=fc` on Diffusion-Gemma (BF16 experts, GSM8K-200): FC2's inputs have 22.2% of their 16-element blocks at a subnormal scale under global scale 1, holding 0.2% of the energy; none lost (1.9e-8 of the energy). The NVFP4 round-trip error is 0.0478 at scale 1 against 0.0430 at the tensor's own scale (×1.11; rule ×1.25): no fix. FC1's inputs: ×1.00.
- Failed: both Nemotron-8B entries. fi8's host check refused a one-request page table cut from a wider one (186 of 228 requests), fixed in `e711682`; the probe's accumulators were made in inference mode (the probe's defect, fixed in `m8/gate/numerics_probe.py`).
- The fp8 kernel table's `llada@32` entry was measured here (rows 1–256; in the repo's table from `472db54`).

**G1b = 3700386** (Nemotron-8B again; commit `e711682`; 6 min; run `m7/g1b/run_3700386`). The engine entry serves 228 of 228 requests, GSM8K 0.935 (level 0.920). `PROBE=qkv`: the largest magnitudes are 26.8 (K), 12.9 (V) and 24.5 (Q) against E4M3's 448; nothing is clamped; 0.1–0.5% of the values are flushed to 0; the cast's relative error is 0.0267 on each (rule 0.035): no fix.

**BL1 = 3700527** (LLaDA2.0's block length; commit `e711682`; 27 min; `m8/gate/submit_bl1.sh`, reader `bl1_read.py`; run `m7/bl1/run_3700527`; a first submission, 3700455, ended in its PRETEST).

| LLaDA2.0, one GPU | burst req/s | latency one at a time, mean (s) | GSM8K | row-forwards a block | forward at full rows (ms) |
|---|---|---|---|---|---|
| block 64, B_f 128 | 8.795 | 1.245 | 0.910 | 36.69 | 49.45 |
| block 32, B_f 128 | 13.383 | 1.068 | 0.915 | 19.06 | 30.35 |
| block 32, B_f 256 | 15.327 | 1.055 | 0.910 | 19.12 | 51.29 |
| block 64, B_f 128 again | 8.651 | – | – | 38.25 | 49.41 |

- Blocks of 32 at B_f 256 give 1.74× the burst throughput of 64 / 128 at the same accuracy (drift over the lane 1.6%). The user's rule (the faster block at equal accuracy) gives 32, confirmed with B_f 256 for the three LLaDA models ("可以，准备吧"); LLaDA2.2's B_f 256 and LLaDA2.1 at 32 are measured next (BL2).
- The fused commit at block 64 with 0, 2, 4, 8 extra graph rows: 8.729, 8.755, 8.644, 8.680 req/s against 8.643 without it, all within the lane's drift: no measurable gain on LLaDA2.0 at block 64. To be measured again at blocks of 32, where a block has half the forwards.
- LLaDA2.2's fused commit again (FI8=1, B_f 128): 0.920 / 0.925 and 0.915 / 0.890 without / with it. With G1's pair: 29 answers lost and 15 gained over three pairs (sign test p = 0.049), mean −0.023. A read-only study found no defect on the CPU (168 randomized cases with the real decoder agree token for token); two rows of one request in one fi8 launch at pages of 32 can only be checked on the GPU. The fused commit stays off for LLaDA2.2 until a pair with `FI8=auto` is read.

**BL2 = 3700717** (blocks of 32 on the other LLaDA models, the fused commit at 32, the calibration traces; commit `472db54`; 25 min; `m8/gate/submit_bl2.sh`, reader `bl2_read.py`; run `m7/bl2/run_3700717`).

| one GPU | burst req/s | GSM8K | row-forwards a block | forward at full rows (ms) |
|---|---|---|---|---|
| LLaDA2.1, block 64, B_f 128 | 11.855 | 0.905 | 22.55 | 56.79 |
| LLaDA2.1, block 32, B_f 256 | 18.886 | 0.945 | 12.50 | 58.19 |
| LLaDA2.2, block 32, B_f 128, `FI8=auto` | 16.802 | 0.905 | 12.86 | 35.60 |
| LLaDA2.2, block 32, B_f 256, `FI8=auto` | 18.830 | 0.915 | 12.64 | 61.15 |

- LLaDA2.1 at 32 / 256 gives 1.59× the burst throughput of 64 / 128 and holds GSM8K; LLaDA2.2 gains 12% from B_f 256. The three LLaDA models run blocks of 32 at B_f 256.
- The fused commit on LLaDA2.0 at 32 / 256 (bursts of 1,000, GPU 1, in this order): 15.241 req/s without it, 15.337 (H 0), 15.143 (H 4), 14.892 (H 8), 15.434 (H 16), 15.090 without it again. It saves up to 5.7% of the row-forwards a block (18.89 against 20.03 at H 16), and the throughput stays within the lane's own ±1–2%: no measurable gain. (The reader printed the last entry's numbers for the first one too: its tag `_b2hn` also matches `_b2hn2`; the lane log has the two.)
- LLaDA2.2's fused commit with `FI8=auto`: GSM8K 0.910 without, 0.915 with; 5 answers lost, 6 gained. With fi8 alone (G1, BL1): 29 lost, 15 gained (p = 0.049); all four pairs: 34 against 21 (p = 0.105).
- Calibration traces at blocks of 32 (614 of 614 requests each, `data/calib_all.jsonl`, the earlier profiles' configuration): LLaDA2.0 12.64 blocks and 247.6 forwards a request, LLaDA2.1 12.36 and 161.8, LLaDA2.2 12.72 and 166.2. Profiles built on the login node (`m8/gate/bl2_profiles.sh`): `m5/profiles/profile_llada{20,21,22}_b32.npz` and `_mask.npz`, mask layer 11 for each.

**C1 = 3701064** (C per model and workload, Nemotron-8B's B_f and trace; commit `472db54`; 42 min; `m8/c1/submit_c1.sh`, reader `c1_read.py`; run `m7/c1/run_3701064`). C is capacity90 of FCFS on FS's engine, 1,000 prompts at t = 0; the LLaDA models at blocks of 32 and B_f 256, no fused commit.

| C (req/s) | chat | reasoning | mixed |
|---|---|---|---|
| LLaDA2.0 | 14.815 | 22.876 | 17.255 |
| LLaDA2.1, quality mode (not used: speed mode from 2026-11-09) | 17.685 | 38.118 | 23.977 |
| LLaDA2.2 | 17.201 | 38.876 | 22.988 |
| Diffusion-Gemma | 4.747 | 8.804 | 5.790 |

- Nemotron-8B on chat: 1.395 req/s at B_f 32, 1.478 at 64; at B_f 128 the server ran out of GPU memory at start (17.7 GiB of graphs). B_f 32 is within the rule's 90% of the peak and is taken (user: "Nemotron-8B 的 B_f 定为 32吧"). Its calibration trace is complete (614 requests; 21.9 blocks and 383.8 forwards a request).
- The 40 prefill prompts completed on every model.
- **LLaDA2.2 against LLaDA2.1** (user: "llada2.2理论上应该比2.1快，为啥还慢了，是不是有什么bug"). The two tie because they take the same forwards a block and LLaDA2.2's forward costs about 5% more (61–63 against 59 ms at 256 rows). From BL2's traces at blocks of 32: LLaDA2.2 13.06 steps a block (11.68 while masks remain, 1.39 after; masks reappear in 10% of the blocks; 0.2% of the blocks take 40 steps or more, none the cap), LLaDA2.1 in quality mode 13.09 (12.00 + 1.09), LLaDA2.0 19.58 (18.58 + 1.00). The earlier campaign's LLaDA2.2 took 17.0 steps a block of 64 and 100 forwards a request, where it now takes 166: that run decoded blocks of 64 and rendered LLaDA2.0's chat template, so the two changes are not separated. No engine defect is seen; SGLang's decoder on the same prompts is the cross-check (C2). SGLang has never run LLaDA2.2 here: SC1, SC2, VL1 and J9 are LLaDA2.0.

**C2 = 3701311** (LLaDA2.1 in speed mode, Nemotron-8B's C, SGLang's decoders; commit `472db54`; 37 min; `m8/c2/submit_c2.sh`, reader `c2_read.py`; run `m7/c2/run_3701311`).

| C (req/s) | chat | reasoning | mixed |
|---|---|---|---|
| LLaDA2.1, speed mode (0.5 / 0.0) | 21.034 | 42.891 | 27.628 |
| LLaDA2.1, quality mode (C1, not used) | 17.685 | 38.118 | 23.977 |
| Nemotron-8B, B_f 32 (chat from C1) | 1.395 | 2.505 | 1.585 |

- **LLaDA2.1 in speed mode:** GSM8K-200 0.920 (quality mode 0.945 in BL2, 0.915 in G1; rule 0.888). Its trace at blocks of 32: 10.82 steps a block (9.39 while masks remain + 1.42 after) against quality mode's 13.09. Outputs do not degrade: 3.3% of the chat requests end at the cap (quality 3.1%), repeated 8-word sequences 0.4% in both. One request at a time: mean 0.474 s against 0.588 s.
- **SGLang's decoders against ours** (SGLang 0.5.22 + PR #48943, BF16, 32 running requests; the same 1,000 chat prompts; row-forwards a block of 32 from SGLang's per-round log lines and from our plan timing):

  | | SGLang | ours | ours / SGLang |
  |---|---|---|---|
  | LLaDA2.2, row-forwards a block | 17.90 | 17.74 | 0.991 |
  | LLaDA2.1 (speed mode on both), row-forwards a block | 14.69 | 14.82 | 1.009 |
  | LLaDA2.2, GSM8K-200 | 0.920 | 0.915 (BL2), 0.940 (G1) | |
  | LLaDA2.1, GSM8K-200 | 0.905 | 0.920 | |
  | LLaDA2.2, one request at a time, mean (s) | 0.953 | 0.784 | |
  | LLaDA2.1, one request at a time, mean (s) | 0.804 | 0.474 | |

  Our decoders take as many forwards a block as SGLang's (rule: within 10%), so LLaDA2.2 being no faster than LLaDA2.1 is the model's behaviour in its own configuration, not an engine defect. In speed mode LLaDA2.1 is the faster of the two (chat C 21.0 against 17.2). SGLang's burst throughput at 32 running requests (2.44 and 2.86 req/s) is not its capacity and is no baseline number.

**DWS's tables by the paper's predictor** (from 2026-11-10; user: "换成L12重训并且目标换成块*步的概率表吧"; `m8/dws2/dws_surface.py`, whose header lists what the paper states and what is ours; CPU jobs 3704223 and 3704224 on skx-dev, 1 h 41 min each, 3704746 and 3704747 on spr, 1 h 18-20 min each; tables `m8/dws/<name>_w3s/prior_table_dws_surface.json`). all-MiniLM-L12-v2 with a block head and a step head, the paper's two training stages, on the same 614 calibration traces; the table's value is the predicted cost in forwards of one row (Eq. 6 with this engine's fitted costs). Against OT1's measured total forwards on the pools, the same measure for both predictors (Kendall tau over 400,000 sampled pairs; Spearman):

| model | earlier (MiniLM-L6, log of the total forwards): tau | Spearman | the paper's (MiniLM-L12, block-by-step surface): tau | Spearman | total-step MAE (measured mean) | FS's stage 1 (prompt vector, train-free): tau | Spearman |
|---|---|---|---|---|---|---|---|
| LLaDA2.0 | 0.303 | 0.431 | 0.438 | 0.591 | 148.1 (263.0) | 0.328 | 0.458 |
| LLaDA2.1, speed mode | 0.375 | 0.522 | 0.494 | 0.654 | 79.2 (140.0) | 0.347 | 0.490 |
| LLaDA2.2 | 0.407 | 0.568 | 0.503 | 0.665 | 89.8 (159.9) | 0.384 | 0.530 |
| Diffusion-Gemma | 0.470 | 0.634 | 0.522 | 0.691 | 11.2 (28.1) | 0.393 | 0.542 |
| Nemotron-8B | 0.459 | 0.633 | 0.525 | 0.699 | 160.6 (338.7) | 0.368 | 0.524 |

Diffusion-Gemma's table is job 3704787's (spr, 1 h 22 min; its first job, 3704748, was cancelled by the system two minutes after its start, before it wrote anything). All five tables exist. The earlier predictor's five tables (`m8/dws/<name>_w3`) were deleted on 2026-11-10 after this comparison (user: "旧表删了吧，避免污染数据集"); their columns here are the record of them, and the scripts that made them refuse to run.

**FS's estimate at admission on the same prompts** (the last two columns; `m8/dws2/stage1_on_pools.py`, CPU, 2026-11-10; user: "我们admission阶段是多少？"). No run logged the pools' prompt vectors, so they are recomputed as the server computes them (its rendering of the chat, the tokens, the mean of the checkpoint's input-embedding rows) and given to the profile's neighbour model, the call the engine's admission makes. The recomputation is exact: on each model's 614 calibration prompts the recomputed vector has a cosine of 1.000000 with the one the profile holds. FS's estimate at arrival is below the trained predictor's on every model, by 0.11–0.16 in tau; it is replaced after the request's first denoising forward by the mask vector's estimate, which cannot be scored on the pools without a run that logs it (on the calibration traces, out of fold: prompt vector 0.26–0.34 with two folds and 0.32–0.41 with ten, mask vector 0.54–0.69 and 0.59–0.71). The paper reports a total-step MAE of 56 with 100,000 training traces on its own data; ours has 614 traces per model. The main jobs after P1 use these tables; P1's DWS arm used the earlier one and is run again (`p1d`).

**Can the estimate at admission be raised from the prompt alone?** (an exploration, `m8/dws2/stage1_explore.py`, CPU, 2026-11-10; user: "admission有其他办法增加tau吗"; every variant is scored on the evaluation prompts, so none may be picked from this table). Kendall tau on the pools, LLaDA2.0 / LLaDA2.2:
- the engine's setting (the 20 nearest of 614, 2 directions removed, their mean): 0.328 / 0.384;
- other k (5 to 80), other numbers of removed directions (0 to 20), a similarity-weighted mean, the mean of the logs, a ridge readout on 256 directions (alone, averaged with the neighbours, with the log prompt length), the first or last 32 tokens' mean, and the three poolings side by side: 0.169–0.339 / 0.190–0.392, so at most 0.011 / 0.008 above the engine's;
- a base of 8,613 prompts (each pool prompt retrieving from the 614 and the 7,999 other pool prompts with their measured totals, the most a base grown by completed requests could give here): 0.418 / 0.472.

This repeats the finding of 2026-10-19 (the archived dev guide's Q17) on today's prompts: the readout and the pooling are at their ceiling, more retrieval data helps, and the remaining source is the serving model's own state (then: the mean of layer 13's hidden states over the prompt at prefill, 0.531 held out on LLaDA2.0 against 0.339 for the token vector and 0.61 for the mask vector; not built).

**A readout with a ridge regression of the log total** (`m8/dws2/stage2_explore.py` -> `stage2_explore.md` on the calibration traces, `stage1_explore.py` on the pools; CPU, 2026-11-10; user: "复核一下吧", then "admission阶段提高了吗"). The estimate becomes the mean of the similarity-weighted neighbours and of a ridge regression of the log total on the top 128 principal directions (a closed-form fit at start-up, its penalty by leave-one-out; `GrowingPrior` already has a ridge, of the total itself, which does not help here). Kendall tau:

| model | stage 1 on the pools: now | with the readout | DWS's predictor | stage 1, 10-fold on the calibration traces: now | with the readout | stage 2 (mask vector), 10-fold: now | with the readout |
|---|---|---|---|---|---|---|---|
| LLaDA2.0 | 0.328 | 0.341 | 0.438 | 0.318 | 0.375 | 0.592 | 0.666 |
| LLaDA2.1, speed mode | 0.347 | 0.389 | 0.494 | 0.354 | 0.402 | 0.628 | 0.693 |
| LLaDA2.2 | 0.384 | 0.418 | 0.503 | 0.385 | 0.427 | 0.623 | 0.700 |
| Diffusion-Gemma | 0.393 | 0.415 | 0.522 | 0.411 | 0.450 | 0.707 | 0.695 |
| Nemotron-8B | 0.368 | 0.397 | 0.525 | 0.387 | 0.406 | 0.645 | 0.638 |

- **At admission the readout adds 0.013–0.042 on the evaluation prompts**, less than the calibration traces' cross-validation suggests for LLaDA2.0 (0.057 there, 0.013 on the pools), and FS stays 0.08–0.13 below DWS's trained predictor.
- **After the first forward it adds 0.065–0.077 on the three LLaDA models and nothing on Diffusion-Gemma and Nemotron-8B** (−0.012 and −0.007), in cross-validation on the calibration traces; no run has logged mask vectors for the pools, so its size on the evaluation prompts is not known, and stage 1's case says it may be smaller there.
- **The base's size:** with 400 instead of 552 traces stage 2 loses 0.011–0.035; the curve is still rising at 552 on Nemotron-8B (0.610 -> 0.645) and nearly flat on LLaDA2.2 (0.604 -> 0.623 for the neighbours, 0.691 -> 0.700 with the readout).
- Not built into the engine; nothing is changed.

**How many requests the system holds, against R** (from P1's client logs, 2026-11-10; user: "如果想提高收益，还是得让R远大于batch才行，对吧？"). Under FS at R = 1,024 the most requests in the system at once (arrived, not finished) were, on chat / reasoning: 441 / 482 at 1.1 C, 623 / 693 at 1.25 C, 876 / 1,016 at 1.5 C, 1,083 / 1,334 at 1.75 C and 1,276 / 1,644 at 2.0 C; the system was above 1,024 for 0% of the run up to 1.5 C, 3% / 20% at 1.75 C and 16% / 32% at 2.0 C, where 8% / 19% of the requests waited more than 1 s before their first plan. So R binds from 1.75 C on, not at the headline load. Under FCFS (R = 256) the peak is 1,594 / 1,447 at 1.5 C.
- **Diffusion-Gemma's pool** (C1's and OT1's plan timing at R = 128, bursts at t = 0): at most 325–332 of its 1,088 canvas pages were in use, about 2.6 a resident, and the GPU held about 77 GB of 95 GB. By pages R could be about 256–384 without a larger pool; not tried on the GPU. Its sweep has 1,200 requests, so by LLaDA2.0's share of N in the system (0.22–0.25 at 1.5 C, 0.32–0.41 at 2.0 C) it would hold about 260–300 requests at 1.5 C, above R = 128 (an estimate, not measured).
- **The related papers' loads** (read 2026-11-10; neither states its load as a multiple of capacity, the multiples are computed from their tables): DWS's heaviest online load is 7 req/s, 2.3–2.4 times its FCFS's saturated throughput on LLaDA2.0-mini with LMSYS (1,000 requests in 328 s; 517 in 3 min), and 8 req/s on its second deployment, 5.4–6.3 times. DWISE runs all 4,096 requests at t = 0, or half at t = 0 and the rest at 16 req/s, 4.1–4.8 times SGLang's throughput on the LLaDA models (3.34–3.90 req/s); its load sweep on LLaDA2.1-mini is 3.8, 7.5 and 15 req/s, 1, 1.9 and 3.8 times. Our loads are multiples of our own engine's C: 2.0 C on LLaDA2.0 chat is 2.3 times the throughput of the FCFS baseline with our runtime (13.0 req/s) and 5.2 times SGLang's capacity (5.65 req/s).

**OT1 = 3701725** (the Oracle's tables; commit `472db54`; 65 min, 2026-11-10 03:27–04:32 CST, v573-214; `m8/main/submit_ot1.sh`, tables by `m8/main/oracle_from_log.py`; run `m7/ot1/run_3701725`). FS's engine in FCFS order serves each cell's prompts once (`oracle_pool`) and the first 300 of them again (`oracle_again`); the request policy's log gives each request's forwards per block. Every request completed and no server log has an error line, so all five tables were written (`m5/oracle/oracle_<name>.json`, chat and reasoning in one table).

| model (`name`) | requests (chat + reasoning) | blocks a request | forwards a request | served twice: same block count | identical steps | mean abs. difference of the total forwards | rank correlation of the totals |
|---|---|---|---|---|---|---|---|
| LLaDA2.0 (`llada20_b32`) | 4,000 + 4,000 | 14.26 | 263.0 | 0.425 | 0.038 | 61.1 of 254.7 | 0.956 |
| LLaDA2.1, speed mode (`llada21_b32s`) | 4,000 + 4,000 | 13.81 | 140.0 | 0.423 | 0.043 | 27.5 of 136.0 | 0.958 |
| LLaDA2.2 (`llada22_b32`) | 4,000 + 4,000 | 13.14 | 159.9 | 0.410 | 0.057 | 35.9 of 154.5 | 0.949 |
| Diffusion-Gemma (`gemma_w3`) | 4,000 + 4,000 | 2.06 | 28.1 | 0.868 | 0.062 | 5.5 of 28.3 | 0.924 |
| Nemotron-8B (`nemotron8`) | 1,883 + 3,382 | 20.81 | 338.7 | 0.820 | 0.693 | 24.3 of 362.3 | 0.993 |

- **The table is not exact, because a request's decoding depends on its batch.** Of the 600 requests served twice (592 on Diffusion-Gemma), fewer than half of the LLaDA requests have the same block count in both runs, and their total forwards differ by about a quarter on average (the cause was not isolated; the LLaDA models and Diffusion-Gemma run W4A4 experts, and Nemotron-8B, which has none, repeats 69% of its requests step for step). The order of the requests is kept (rank correlation 0.92–0.99), and the Oracle policy only ranks. So the Oracle arm is FS with the best available knowledge of each request's work, an upper bound in that sense, not a run with exact foresight. No threshold was set on these numbers before the job.

**DWS's tables** (CPU; jobs 3701753 and 3702470 on skx-dev, 2026-11-09 23:15 to 11-10 06:10 CST with a wait between them; `m8/main/dws_tables.sbatch`). The fine-tuned MiniLM predictor of each model's forwards a request, trained on its 614 calibration traces and applied to the 8,000 prompts of the chat and reasoning pools; tables `m8/dws/<name>_w3/prior_table_finetuned_MiniLM.json`, each with 8,000 evaluation and 614 calibration entries. The first job ran out of its 01:18:00 after two models (a model takes 29–32 min on a 48-thread node, not the 3 min written before the job); the second made the other three.

| model (`name`) | predicted forwards a request: median | P10 | P90 |
|---|---|---|---|
| LLaDA2.0 (`llada20_b32`) | 161.0 | 46.2 | 393.2 |
| LLaDA2.1, speed mode (`llada21_b32s`) | 61.2 | 22.0 | 208.7 |
| LLaDA2.2 (`llada22_b32`) | 73.7 | 30.9 | 278.9 |
| Nemotron-8B (`nemotron8`) | 201.9 | 80.8 | 609.6 |
| Diffusion-Gemma (`gemma_c2k_fi8`, the earlier model applied to the new pools) | 18.1 | 11.3 | 50.0 |

Against the forwards OT1 measured on the same prompts (the Oracle's tables below; all 8,000 prompts, 5,265 on Nemotron-8B; Kendall tau on a sample of 3,000, Spearman on all):

| model | Kendall tau | Spearman | measured median | predicted median |
|---|---|---|---|---|
| LLaDA2.0 | 0.301 | 0.431 | 151 | 161 |
| LLaDA2.1, speed mode | 0.374 | 0.522 | 66 | 61 |
| LLaDA2.2 | 0.395 | 0.568 | 76 | 74 |
| Diffusion-Gemma | 0.467 | 0.634 | 19 | 18 |
| Nemotron-8B | 0.466 | 0.633 | 229 | 190 |

For scale: two runs of the same request agree with a rank correlation of 0.92–0.99 (OT1 below), so the predictor, not the run-to-run difference, is what limits DWS's ranking.

**SG1 = 3701726** (SGLang's configuration and capacity reference per model; 30 min, 2026-11-10 04:32–05:03 CST, v573-214; `m8/main/submit_sg1.sh`, reader `sg1_read.py`; run `m7/sg1/run_3701726`). SGLang 0.5.22 + PR #48943, BF16 weights and KV, `--max-running-requests` = our B_f, this design's decoding; 1,000 chat prompts at t = 0.

| model | running requests | completed | SGLang's capacity (req/s) | our C, chat (req/s) | SGLang / ours |
|---|---|---|---|---|---|
| LLaDA2.0 | 256 | 1,000 of 1,000 | 5.652 | 14.815 | 0.38 |
| LLaDA2.1, speed mode | 256 | 1,000 of 1,000 | 7.437 | 21.034 | 0.35 |
| LLaDA2.2 | 256 | 1,000 of 1,000 | 6.034 | 17.201 | 0.35 |
| Diffusion-Gemma | 32 | did not start | – | 4.747 | – |
| Nemotron-8B | 32 | 1,000 of 1,000 | 1.073 | 1.395 | 0.77 |

- **The four models that ran fit at B_f** and need no fallback. The two engines differ in precision here by design (ours FP8 KV and NVFP4 experts, SGLang BF16), so the ratio is not an architecture comparison.
- **Diffusion-Gemma did not run, for two reasons in our harness's settings, not in SGLang's serving.** At 32 running requests the server ran out of memory while capturing its decode graphs (memory fraction 0.8, our engine's value: the first batch size left 2.2 GB, the second asked for 3 GB). At the fallback of 16 the server started, and every request was answered 400: SGLang's `Gemma4Renoise` refuses a seed per request, which our client sends for this model. `m8/sglang/inside_sglang4.sh` and `m8/main/inside_sglang5.sh` now send no seed to SGLang's Diffusion-Gemma and use a memory fraction of 0.7 (copies `*.before_gemma_1110`). Neither is verified on the GPU; Diffusion-Gemma's SGLang cells (job s2) wait for that check.
- **Consequence for the load sweep:** the sweep offers SGLang our arrival rates, 0.5–2.0 × our C. On the LLaDA models its capacity is 0.35–0.38 of our C, so every load of the sweep is an overload for it, and each schedule ends by the stop rule written in `m8/main/submit_sgsweep.sh`.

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

FCFS / FS of the mean (of the P90), one order; every model's rerun.

| model | run (code, the schedules' C) | W2 | Poisson 1.5 C | Poisson 2.0 C | status |
|---|---|---|---|---|---|
| LLaDA2.0-mini | RM1 3687265 (`f502990`, MX1's C 4.866) | **12.223** (5.610) | **12.471** (5.204) | **9.130** (4.326) | current (J5: 1.846, 2.087, 2.051) |
| LLaDA2.1-mini | RM1 + RM1b 3691008 (C 5.513) | **11.521** (4.723) | **11.294** (4.597) | **9.542** (4.306) | current (J5: 1.694, 2.100, 2.214) |
| LLaDA2.2-mini | RM1 + RM1b (C 7.101) | **11.429** (4.672) | **11.510** (4.338) | **8.412** (3.546) | current (J5: 2.365, 2.853, 2.700) |
| Diffusion-Gemma | RM2 3690392 (`f502990`, MG1b's C 2.451) | **3.199** (1.556) | **3.866** (1.385) | **3.070** (1.394) | current (J6gb: 1.723, 2.177, 2.067) |
| Nemotron-14B | RM3 3690417 (`f502990`, MN1d's C 0.484) | **4.013** (1.945) | **3.824** (2.169) | **3.595** (2.071) | current (J6c: 1.294, 1.181, 1.329) |

- FS's means are 0.95–1.02× J5b's, 0.98–1.01× J6gb's and 0.97–1.05× J6c's on the same inputs and order; FCFS's are 3.49–7.07× J5b's, 1.50–1.82× J6gb's and 2.63–3.26× J6c's. The ratios rose because the baselines lost the two ideas (on Nemotron also the masked head).
- **On the LLaDA models' mix the baselines fall behind on every schedule, W2 included.** Block-synchronous FCFS and MLFQ complete 0.25–0.36 C, SPF and DWS 0.34–0.58 C; FS completes 0.50 C on W2 and 0.71–0.93 C at Poisson (`m8/rerun/rm1_done_rate.txt`). FCFS's latency is therefore its backlog, which grows with the schedule's length. The limit is prefill: a block-synchronous plan runs one prefill forward of at most 8,192 tokens and then the whole block, so FCFS prefills 11.8k–21.7k prompt tokens per GPU second against FS's 26.2k–55.8k. Its plans carry 9.7–10.5 rows while 121–126 requests are resident (FS on LLaDA2.0-mini's W2: 74.5 of 110.7). On the short workload, where prompts need little prefill, FCFS's plans carry 89.8 rows (FS 81.0; `m8/rerun/rm1_plans.txt`). Diffusion-Gemma's and Nemotron's mixed baselines also run at the budget: 92–100% of Gemma's plans and 64–98% of Nemotron's carry a prefill, of 7,884–8,188 tokens on average against 8,192 and 3,989–4,091 against 4,096. Their short-workload plans stay far below it (`m8/rerun/mix_plans.txt`). Unlike the LLaDA models' baselines, they still keep up with W2's 0.5 C: 0.47–0.51 C, against FlexServe's 0.50–0.51 C (`m8/paper/fig_mix_prefill.py`).

The paper's LLaDA mix is RM1 + RM1b by RM1's decision, written before the job. Their loads are within 3% of C ((v2) 0.983, 0.995, 0.978), the reason J5 was chosen over J5b on 2026-11-03 (user: "llada论文里用j5的数值，因为那样才是标准的0.5c、1.5c和2.0c").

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

Columns: the short workload from RS1 (LLaDA), RS2 (Diffusion-Gemma) and RS3b (Nemotron); the mixed workload from RM1 + RM1b (LLaDA), RM2 (Diffusion-Gemma) and RM3 (Nemotron). BigCodeBench is not graded for RS3b, RM1, RM1b, RM2 and RM3 (–). The Opus 5.5 rows compare the earlier runs' FCFS and FS (JH2, J3c, J4b; J5, J6gb, J6c).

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
| FCFS | 1045.5 | 1463.7 | 1547.9 | 928.5 | 1461.6 | 1660.4 | 552.7 | 893.6 | 972.0 | 509.8 | 505.7 | 595.8 | 428.9 | 431.9 | 521.1 |
| SPF | 336.0 | 409.6 | 465.7 | 309.5 | 419.1 | 481.0 | 165.8 | 252.7 | 276.5 | 255.8 | 234.0 | 288.7 | 194.7 | 189.0 | 227.7 |
| MLFQ | 1070.4 | 1499.5 | 1602.3 | 972.5 | 1496.4 | 1631.1 | 551.8 | 917.9 | 985.2 | 522.7 | 513.0 | 600.5 | 436.8 | 443.1 | 534.6 |
| DWS | 454.1 | 669.4 | 665.7 | 370.8 | 603.8 | 637.1 | 242.7 | 437.2 | 471.3 | 396.5 | 390.0 | 409.2 | 306.4 | 270.9 | 347.7 |
| FlowServe (FS) | **85.5** | **117.4** | **169.5** | **80.6** | **129.4** | **174.0** | **48.4** | **77.6** | **115.6** | **127.0** | **132.2** | **165.7** | **134.1** | **111.7** | **169.8** |
| *Throughput (req/s) ↑* | | | | | | | | | | | | | | | |
| FCFS | 1.30 | 1.46 | 1.46 | 1.45 | 1.63 | 1.59 | 2.26 | 2.59 | 2.59 | 0.24 | 0.29 | 0.28 | **1.22** | 1.72 | 1.73 |
| SPF | 1.76 | 2.30 | 2.32 | 1.90 | 2.46 | 2.47 | 2.99 | 4.02 | 4.13 | **0.25** | 0.36 | 0.36 | **1.22** | 1.92 | 2.01 |
| MLFQ | 1.29 | 1.44 | 1.43 | 1.40 | 1.61 | 1.58 | 2.25 | 2.55 | 2.55 | 0.23 | 0.28 | 0.28 | **1.22** | 1.70 | 1.70 |
| DWS | 1.67 | 2.01 | 2.10 | 1.86 | 2.16 | 2.24 | 2.93 | 3.57 | 3.68 | 0.24 | 0.31 | 0.33 | **1.22** | 1.92 | 1.94 |
| FlowServe (FS) | **2.42** | **4.35** | **4.30** | **2.74** | **3.93** | **4.09** | **3.55** | **6.55** | **6.58** | **0.25** | **0.50** | **0.52** | **1.22** | **2.29** | **2.23** |
| *SLO attainment (%) ↑* | | | | | | | | | | | | | | | |
| FCFS | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8.5 | 4.3 | 3.4 | 2.5 | 0.0 | 0.0 |
| SPF | 19.1 | 12.8 | 0.4 | 9.5 | 0.0 | 0.0 | 15.6 | 1.6 | 0.3 | **45.8** | **48.0** | **40.1** | **21.0** | **16.7** | 0.1 |
| MLFQ | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 7.8 | 4.1 | 3.4 | 2.4 | 0.0 | 0.0 |
| DWS | 12.0 | 13.6 | **16.0** | 8.4 | 8.7 | 10.4 | 9.8 | 9.7 | **11.3** | 9.7 | 7.9 | 3.8 | 13.3 | 16.0 | **14.5** |
| FlowServe (FS) | **24.4** | **14.9** | 12.9 | **18.8** | **10.9** | **10.6** | **21.5** | **10.9** | 8.1 | 35.4 | 20.0 | 15.1 | 15.4 | 3.1 | 1.9 |
| *Task accuracy, FCFS / FS (%) ↑* | | | | | | | | | | | | | | | |
| GSM8K | 92.3 / 92.3 | 92.1 / 92.9 | 90.8 / 91.4 | 92.9 / 93.4 | 93.7 / 92.5 | 92.7 / 93.5 | 91.3 / 93.1 | 91.8 / 92.0 | 92.4 / 92.2 | 88.9 / 93.7 | 90.2 / 88.2 | 90.2 / 90.2 | 96.1 / 96.7 | 96.8 / 96.0 | 95.7 / 96.4 |
| BigCodeBench pass@1 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| LongBench score | 32.3 / 33.1 | 32.0 / 32.0 | 32.1 / 32.2 | 30.5 / 30.0 | 29.5 / 30.0 | 29.5 / 29.7 | 33.5 / 33.0 | 32.4 / 32.6 | 32.2 / 32.8 | 15.5 / 15.3 | 13.8 / 14.4 | 13.8 / 13.2 | 23.9 / 23.8 | 24.5 / 23.8 | 24.2 / 24.0 |
| Long-output length score | 19.3 / 20.3 | 19.2 / 18.2 | 18.9 / 19.3 | 18.9 / 19.2 | 17.9 / 19.6 | 18.0 / 18.0 | 16.4 / 15.6 | 17.1 / 17.4 | 18.1 / 17.4 | 34.4 / 35.2 | 31.2 / 33.0 | 33.9 / 33.2 | 5.9 / 5.7 | 6.0 / 6.0 | 6.1 / 6.1 |
| Opus 5.5 score, alpaca + lmsys | 45.1 / 45.7 (599 pairs, p 0.89; 1 refused by the judge) | – | – | 46.2 / 46.4 (599 pairs, p 1.00; 1 refused by the judge) | – | – | 46.4 / 45.3 (600 pairs, p 0.78) | – | – | 49.5 / 40.3 (206 pairs, p 0.13; 1 refused by the judge) | – | – | 46.0 / 45.5 (600 pairs, p 0.92) | – | – |
| Opus 5.5 score, long-output writing | 45.3 / 50.1 (317 pairs, p 0.40) | – | – | 49.5 / 45.0 (316 pairs, p 0.42; 1 refused by the judge) | – | – | 47.4 / 47.7 (317 pairs, p 1.00) | – | – | 47.5 / 47.5 (54 pairs, p 1.00) | – | – | 51.5 / 47.9 (273 pairs, p 0.58) | – | – |

- The LLaDA models' mixed columns: RM1 (3687265) and RM1b (3691008), read 2026-11-07. LLaDA2.2's W2 and the Poisson DWS and MLFQ that RM1 did not finish come from RM1b, FS from RM1 wherever RM1 finished it (`FROM_RM1B`). Diffusion-Gemma's and Nemotron's mixed columns: RM2 (3690392) and RM3 (3690417), read 2026-11-07; the prompts over the window (Gemma's 13 of W2 and 11 of each Poisson schedule, Nemotron's mix/e00183) are refused under every policy and left out. Judging (`m8/judge/run_judge.sh`): LLaDA2.0 / 2.1 / 2.2 and Diffusion-Gemma 2026-11-04 18:55-22:25, Nemotron's short workload 22:37-22:47, Nemotron's mix 2026-11-05 10:04-10:11; a few lmsys prompts are refused by Claude Code's safety filter and left out.
- **FS's speedup does not lower quality** (the purpose of the accuracy rows; user, 2026-11-04: "准确率或者说评分不重要，只是证明加速之后质量不降"). Mixed workload, FS against FCFS on the same requests (GSM8K, LongBench and the length score; exact McNemar or sign test; `m8/rerun/rm123_pair_score_<schedule>.txt`, BigCodeBench not graded): RM1 + RM1b's 27 tests on the LLaDA models give none at p < 0.05; RM2's and RM3's 18 give one FS drop, Nemotron's LongBench at P2.0 (FS lower on 33 requests, higher on 18; sign test p 0.049; mean −0.61, 95% interval −2.28 to +0.86), none below 0.05 / 18. Short workload (the reruns): 3 of FS's 18 tests below p = 0.05 (two lower, one higher), none below 0.05 / 18 (Accuracy above). The Opus 5.5 scores (15 groups, earlier runs) show no p < 0.05.
- SLO references: each model's attainment is against the larger of its earlier engine's light-load reference and `f502990`'s (user, 2026-11-07: "slo参考选大的那个就行"; Summary, SLO references): P0's `20`, `21`, `22` and `n`, and Diffusion-Gemma's `g_f502990` (0.2805 s). Against `gf` (0.2774 s; 2026-11-06 to 11-07) RS2's FS met 49.7 / 45.2% (short W2 / P1.5) instead of 50.3 / 46.0%, against the older `g` (0.305 s) 54.5 / 52.1% (`m8/rerun/rs2_read_g_gf.txt`, `rs2_read_g.txt`).

## LLaDA2.0-mini

Inputs (`CLAUDE.md` §0): short workload `m8/short/llada20_c2k` (C 10.630); mix `m8/mix/llada20_mix_fi8` (MX1's C 4.866; RM1's reference 0.983 × C).

### Main runs, chat and reasoning: P1 (the pilot; 2026-11-08 design)

**P1 = 3702487** (commit `472db54`; 2026-11-10 05:34–11:12 CST, 5.63 h, v572-233; `m8/main/submit_main.sh p1`, reader `m8/main/sweep_read.py pilot`, full reading `m7/p1/run_3702487/pilot_read.md`). Blocks of 32, B_f 256, plans of 2 forwards, no fused commit. Arms: FCFS and DWS at R = B_f, MLFQ at FS's R with rows changed at block ends (first quantum 64), FS, and the Oracle (FS with OT1's table; an upper bound, not a baseline). One server per arm; Poisson at nine loads with the same 4,000 requests, then BurstGPT W2 (mean 0.5 C) and W1 (mean 1.5 C). GPU 0 chat (C 14.815), GPU 1 reasoning (C 22.876). SLO: latency per output block within s × 0.1965 s (the light run at 0.2 C on the mixed prompts, 300 of 300 completed).

- **Pilot rules:** (p1) 55 of 55 runs read in each cell, every request completed: holds. (p2) capacity reference within 3% of C: chat 0.991, holds; reasoning 1.032, does not hold (reported, no stop: the reasoning loads are 0.48–1.94 of this GPU's capacity). (p3) no arm's mean latency falls from a load to the next, FCFS at 2.0 C / 0.5 C = 15.6 (chat), 14.1 (reasoning): holds. (p4) 5.63 h and 3.73 h against 5.53 h and 3.81 h: holds. The other jobs may be submitted.
- **The DWS rows are p1d's** (3704836, 2026-11-11 03:58–04:55, 58 min, v572-232, the same commit): DWS at R = B_f with plans of 2 and decode with prefill as here, ranked by the paper's predictor's table (MiniLM-L12, the block-by-step surface), after a capacity reference of its own (0.974 of C chat, 1.008 reasoning; P1's GPUs 0.991 and 1.032), the two traces and the seven loads from 0.9 C; 18 of 18 runs read, every request completed. It ran on another node than the four other arms, so a difference of a few percent between DWS and them is inside the node's (FS's own mean differed by 1–7% between P1 and p1b). P1's own DWS arm ran the earlier table (MiniLM-L6); its 74 files were deleted on 2026-11-11 at the user's word ("p1d 跑完后把它们也删掉吧") and its numbers are not kept here. The new table moved DWS's attainment at 1.5 C, s = 10 from 0.638 to 0.665 (chat) and from 0.596 to 0.714 (reasoning). In the last table s = 25 was not read for it.

SLO attainment at s = 5:

| chat | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 0.997 | 0.934 | 0.494 | 0.109 | 0.049 | 0.024 | 0.011 | 0.007 | 0.004 |
| DWS | — | — | 0.364 | 0.188 | 0.166 | 0.152 | 0.141 | 0.128 | 0.123 |
| MLFQ | 0.995 | 0.894 | 0.452 | 0.200 | 0.168 | 0.160 | 0.106 | 0.083 | 0.072 |
| FS | 0.996 | 0.914 | 0.452 | 0.200 | 0.181 | 0.167 | 0.162 | 0.154 | 0.142 |
| Oracle | 0.996 | 0.926 | 0.456 | 0.212 | 0.198 | 0.173 | 0.170 | 0.162 | 0.156 |

| reasoning | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 1.000 | 1.000 | 0.961 | 0.624 | 0.403 | 0.184 | 0.059 | 0.031 | 0.017 |
| DWS | — | — | 0.908 | 0.753 | 0.702 | 0.548 | 0.436 | 0.362 | 0.334 |
| MLFQ | 1.000 | 1.000 | 0.922 | 0.816 | 0.706 | 0.580 | 0.094 | 0.062 | 0.039 |
| FS | 1.000 | 0.999 | 0.943 | 0.849 | 0.725 | 0.649 | 0.579 | 0.481 | 0.400 |
| Oracle | 1.000 | 0.998 | 0.954 | 0.862 | 0.774 | 0.716 | 0.631 | 0.545 | 0.496 |

The largest load that keeps 90% attainment (the design's main number), in C:

| | chat, s = 5 | s = 3 | s = 7 | s = 10 | DiLaServe's | reasoning, s = 5 | s = 3 | s = 7 | s = 10 | DiLaServe's |
|---|---|---|---|---|---|---|---|---|---|---|
| FCFS | 0.76 | 0.51 | 0.91 | 0.92 | 0.65 | 0.92 | 0.73 | 0.97 | 1.04 | 0.88 |
| DWS | below 0.9 | below 0.9 | below 0.9 | 0.99 | below 0.9 | 0.91 | below 0.9 | 1.12 | 1.17 | below 0.9 |
| MLFQ | 0.74 | 0.51 | 0.91 | 1.00 | 0.62 | 0.92 | 0.65 | 1.11 | 1.20 | 0.82 |
| FS | 0.75 | 0.52 | 0.91 | 1.05 | 0.62 | 0.95 | 0.66 | 1.16 | 1.27 | 0.84 |
| Oracle | 0.76 | 0.50 | 0.91 | 1.14 | 0.64 | 0.96 | 0.65 | 1.32 | 1.46 | 0.85 |

Mean latency (s) and P50 (s):

| chat, mean | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS | 5.71 | 8.98 | 12.42 | 21.30 | 30.63 | 45.83 | 64.73 | 80.42 | 89.01 | 51.23 | 73.51 |
| DWS | — | — | 14.04 | 19.24 | 24.23 | 31.93 | 40.92 | 50.02 | 55.60 | 36.32 | 47.22 |
| MLFQ | 5.68 | 9.68 | 12.81 | 21.24 | 31.40 | 42.07 | 54.36 | 66.97 | 74.67 | 46.16 | 61.07 |
| FS | 5.80 | 9.57 | 12.79 | 18.93 | 23.55 | 29.78 | 38.04 | 43.25 | 48.71 | 32.83 | 42.89 |
| Oracle | 5.75 | 9.23 | 12.88 | 18.23 | 20.41 | 25.95 | 30.99 | 36.40 | 40.23 | 27.68 | 35.45 |

| chat, P50 | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS | 3.48 | 5.42 | 7.52 | 14.94 | 27.30 | 45.36 | 64.76 | 82.29 | 89.93 | 48.55 | 77.33 |
| DWS | — | — | 8.60 | 11.50 | 12.20 | 13.57 | 14.67 | 16.85 | 18.75 | 14.20 | 16.10 |
| MLFQ | 3.46 | 5.87 | 7.79 | 11.03 | 11.40 | 11.36 | 25.74 | 49.91 | 66.00 | 19.36 | 33.07 |
| FS | 3.50 | 5.73 | 7.74 | 10.76 | 11.30 | 11.73 | 12.34 | 12.54 | 13.91 | 10.48 | 12.77 |
| Oracle | 3.44 | 5.70 | 7.88 | 10.99 | 11.02 | 11.40 | 11.35 | 11.51 | 11.70 | 9.43 | 11.60 |

| reasoning, mean | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS | 3.89 | 6.13 | 8.64 | 12.24 | 17.85 | 25.26 | 37.41 | 45.99 | 54.98 | 31.04 | 42.02 |
| DWS | — | — | 9.67 | 12.83 | 14.76 | 22.71 | 32.94 | 39.90 | 43.29 | 25.81 | 36.74 |
| MLFQ | 3.88 | 6.65 | 9.46 | 12.08 | 15.09 | 20.91 | 35.13 | 44.81 | 50.92 | 31.92 | 40.86 |
| FS | 3.95 | 6.54 | 9.08 | 11.26 | 14.77 | 18.75 | 24.82 | 31.20 | 36.80 | 24.93 | 31.33 |
| Oracle | 3.91 | 6.68 | 8.85 | 10.73 | 12.95 | 15.59 | 20.53 | 25.47 | 30.78 | 20.48 | 23.81 |

| reasoning, P50 | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS | 2.74 | 4.42 | 6.15 | 9.72 | 14.26 | 21.86 | 34.66 | 43.76 | 54.16 | 27.79 | 41.29 |
| DWS | — | — | 6.89 | 8.13 | 8.58 | 9.51 | 10.70 | 13.08 | 15.92 | 10.44 | 12.18 |
| MLFQ | 2.77 | 4.71 | 6.69 | 7.86 | 8.49 | 9.03 | 24.50 | 34.85 | 41.82 | 29.60 | 31.70 |
| FS | 2.79 | 4.66 | 6.53 | 7.45 | 8.60 | 9.00 | 9.30 | 10.18 | 11.94 | 9.19 | 10.40 |
| Oracle | 2.77 | 4.74 | 6.37 | 7.49 | 8.47 | 8.69 | 8.83 | 8.97 | 9.07 | 7.83 | 8.82 |

Paired ratios of the mean, baseline / FS (95% interval):

| | 1 C | 1.25 C | 1.5 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|
| chat, FCFS / FS | 1.13 [1.10, 1.14] | 1.54 [1.47, 1.61] | 1.70 [1.62, 1.77] | 1.83 [1.76, 1.90] | 1.56 [1.50, 1.63] | 1.71 [1.65, 1.79] |
| chat, DWS / FS | 1.02 [1.00, 1.04] | 1.07 [1.03, 1.12] | 1.08 [1.03, 1.12] | 1.14 [1.10, 1.18] | 1.11 [1.07, 1.14] | 1.10 [1.06, 1.15] |
| chat, MLFQ / FS | 1.12 [1.09, 1.15] | 1.41 [1.35, 1.47] | 1.43 [1.39, 1.48] | 1.53 [1.49, 1.58] | 1.41 [1.37, 1.45] | 1.42 [1.38, 1.46] |
| chat, FS / Oracle | 1.04 [1.02, 1.05] | 1.15 [1.10, 1.20] | 1.23 [1.17, 1.28] | 1.21 [1.17, 1.26] | 1.19 [1.14, 1.22] | 1.21 [1.17, 1.26] |
| reasoning, FCFS / FS | 1.09 [1.06, 1.12] | 1.35 [1.29, 1.41] | 1.51 [1.44, 1.59] | 1.49 [1.44, 1.55] | 1.24 [1.20, 1.30] | 1.34 [1.29, 1.40] |
| reasoning, DWS / FS | 1.14 [1.10, 1.17] | 1.21 [1.16, 1.28] | 1.33 [1.27, 1.39] | 1.18 [1.14, 1.22] | 1.04 [1.00, 1.07] | 1.17 [1.13, 1.22] |
| reasoning, MLFQ / FS | 1.07 [1.03, 1.11] | 1.12 [1.07, 1.17] | 1.42 [1.35, 1.47] | 1.38 [1.34, 1.43] | 1.28 [1.24, 1.32] | 1.30 [1.27, 1.34] |
| reasoning, FS / Oracle | 1.05 [1.02, 1.08] | 1.20 [1.15, 1.26] | 1.21 [1.15, 1.26] | 1.20 [1.15, 1.24] | 1.22 [1.18, 1.26] | 1.32 [1.26, 1.36] |

SLO attainment at the fixed overload point, the headline number from 2026-11-10 (user: "那就选这个：固定过载点的达标率"; the text's scale is s = 10, with s = 5 and DiLaServe's definition beside it: "正文用 s=10，同时把 s=5 和 DiLaServe 定义的数放在旁边"; DWS is p1d's):

| | chat, Poisson 1.5 C, s = 5 | s = 10 | chat, W1, s = 5 | s = 10 | reasoning, Poisson 1.5 C, s = 5 | s = 10 | reasoning, W1, s = 5 | s = 10 |
|---|---|---|---|---|---|---|---|---|
| FCFS | 0.011 | 0.114 | 0.008 | 0.094 | 0.059 | 0.336 | 0.059 | 0.310 |
| DWS | 0.141 | 0.665 | 0.126 | 0.597 | 0.436 | 0.714 | 0.372 | 0.644 |
| MLFQ | 0.106 | 0.367 | 0.087 | 0.290 | 0.094 | 0.367 | 0.077 | 0.209 |
| FS | 0.162 | 0.740 | 0.146 | 0.672 | 0.579 | 0.831 | 0.469 | 0.726 |
| Oracle | 0.170 | 0.811 | 0.165 | 0.756 | 0.631 | 0.890 | 0.567 | 0.821 |

Under DiLaServe's definition (end to end within 5 × the light run's mean) at Poisson 1.5 C: chat FCFS 0.099, DWS 0.566, MLFQ 0.454, FS 0.604, Oracle 0.641; reasoning 0.109, 0.572, 0.165, 0.684, 0.740.

Attainment at Poisson 1.5 C against the SLO scale (the sensitivity figure's data):

| | chat, s = 5 | 6 | 7 | 8 | 10 | 12 | 15 | reasoning, s = 5 | 6 | 7 | 8 | 10 | 12 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS | 0.011 | 0.021 | 0.035 | 0.059 | 0.114 | 0.174 | 0.242 | 0.059 | 0.114 | 0.171 | 0.232 | 0.336 | 0.416 | 0.521 |
| DWS | 0.141 | 0.207 | 0.298 | 0.417 | 0.665 | 0.728 | 0.778 | 0.436 | 0.587 | 0.662 | 0.689 | 0.714 | 0.731 | 0.760 |
| MLFQ | 0.106 | 0.148 | 0.196 | 0.252 | 0.367 | 0.421 | 0.501 | 0.094 | 0.134 | 0.174 | 0.224 | 0.367 | 0.530 | 0.723 |
| FS | 0.162 | 0.234 | 0.323 | 0.468 | 0.740 | 0.797 | 0.842 | 0.579 | 0.733 | 0.788 | 0.803 | 0.831 | 0.851 | 0.874 |
| Oracle | 0.170 | 0.246 | 0.349 | 0.526 | 0.811 | 0.871 | 0.915 | 0.631 | 0.783 | 0.841 | 0.865 | 0.890 | 0.911 | 0.932 |

The largest load that keeps 90% attainment at wider SLO scales (C; the same runs):

| | chat, s = 8 | s = 10 | s = 15 | s = 25 | reasoning, s = 8 | s = 10 | s = 15 | s = 25 |
|---|---|---|---|---|---|---|---|---|
| FCFS | 0.91 | 0.92 | 0.95 | 0.98 | 1.01 | 1.04 | 1.11 | 1.29 |
| DWS | 0.91 | 0.99 | 1.15 | — | 1.15 | 1.17 | 1.22 | — |
| MLFQ | 0.92 | 1.00 | 1.08 | 1.26 | 1.14 | 1.20 | 1.28 | 1.59 |
| FS | 0.92 | 1.05 | 1.29 | 1.61 | 1.22 | 1.27 | 1.40 | 1.62 |
| Oracle | 0.92 | 1.14 | 1.57 | above 2 | 1.38 | 1.46 | 1.64 | above 2 |

- **The design's main number does not separate the arms.** The largest load that keeps 90% attainment at s = 5 is 0.74–0.76 C for FCFS, MLFQ, FS and the Oracle on chat and 0.92–0.96 C on reasoning (FS 0.95, FCFS 0.92); DWS's rerun has no load below 0.9 C and is below it on chat, 0.91 C on reasoning. The 90% line is crossed below capacity, where no request waits long enough for the order to matter; at s = 3, 4, 6 and 7 on chat the arms also tie. The arms separate at s = 10 (chat: FCFS 0.92 C, DWS 0.99, MLFQ 1.00, FS 1.05, Oracle 1.14; reasoning: 1.04, 1.17, 1.20, 1.27, 1.46), the scale the reader prints beside s = 5 (the sensitivity sweep written before the runs was 3–7).
- **From 1.0 C up FS has the lowest mean of the four policies or ties DWS's, at every load and on both traces.** Mean against FCFS 1.5–1.8 times lower from 1.25 C on chat and 1.35–1.5 on reasoning; against MLFQ 1.4–1.55 from 1.5 C; against DWS (p1d, another node) 1.07–1.16 from 1.25 C on chat and 1.18–1.33 on reasoning, with no difference at 1.0–1.1 C on chat (1.02 [1.00, 1.04], 1.03 [0.99, 1.06]) and at 1.1 C on reasoning (1.00 [0.96, 1.05]) and on reasoning's W2 (1.04 [1.00, 1.07]). FS's median is below DWS's at every load but reasoning's 1.1 C (8.60 against 8.58 s). FS's median stays at 7–14 s from 1.0 C to 2.0 C while FCFS's grows to 54–90 s. From 1.25 C attainment stays low for every arm on chat (FS 0.14–0.17, FCFS below 0.03) and is 0.40–0.65 for FS on reasoning (FCFS 0.02–0.18).
- **Below capacity FCFS is the best arm by a few percent.** At 0.75 C and 0.9 C its mean is 3–7% below DWS's, MLFQ's and FS's on chat (intervals exclude 1) and 5–13% below on reasoning. The cause was not examined; FCFS's server was the first of each GPU's five. (DWS's rerun at 0.9 C is 12% and 11% above FCFS, on its own node.)
- **The tail grows under every size-based policy.** From 1.5 C FS's P90 is 1.1–1.4 times FCFS's, and from 1.1 C its P99 is 1.3–2.1 times (chat 2.0 C: P99 253 s against 175 s); DWS and MLFQ show the same. Against the rerun DWS, FS's P90 is lower at every load on chat but 1.5 C (137.7 against 132.8 s) and at every load on reasoning; FS's P99 is above DWS's on chat from 1.0 C (8% at 1.0 C, 29% at 1.1 C: 200.0 against 155.6 s; 4–10% from 1.25 C) and on reasoning at 1.1 C (106.3 against 90.5 s), elsewhere on reasoning below it or within 2%. With the earlier table the three size-based arms' P99 had been within 3% of each other. The Oracle's P90 is below FCFS's up to 1.25 C and within 8% of it at 1.5 C.
- **The Oracle is 1.15–1.23 times below FS in the mean in overload** (1.2–1.3 on the traces): what a better estimate of the remaining work would give.

### Main runs with the baselines in SGLang's execution: P1b (2026-11-10/11)

Job p1b = 3706017 (rtx-small, 2026-11-10 21:07 to 2026-11-11 01:31, 4 h 24 min; commit 472db54): LLaDA2.0-mini, chat on GPU 0 and reasoning on GPU 1, each after a capacity reference: FS as in P1 (plans of 2, decode with prefill), then FCFS, DWS (the paper's predictor, the L12 block-by-step table) and MLFQ with one forward a plan and prefill-first batches (`RR_BASE=fdfo`; user: "基线不要T=2，都是T=1吧", "dws也可以用T=1、prefill 优先来做"). The baselines also ran 0.5 C and 0.75 C. All 86 schedules completed, no server error; the capacity references are 0.976–0.991 of C (chat) and 1.018 (reasoning), inside rule (v2). The Oracle did not run here (P1 has it, on another node). Reader: `m8/main/sweep_read.py cell <workload> 20 m7/p1b/run_3706017`.

SLO attainment at s = 10:

| chat | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 1.000 | 1.000 | 0.976 | 0.444 | 0.242 | 0.136 | 0.083 | 0.068 | 0.052 |
| DWS | 1.000 | 1.000 | 0.957 | 0.820 | 0.764 | 0.681 | 0.595 | 0.531 | 0.482 |
| MLFQ | 1.000 | 0.999 | 0.954 | 0.794 | 0.706 | 0.594 | 0.286 | 0.228 | 0.204 |
| FS | — | — | 0.976 | 0.911 | 0.866 | 0.802 | 0.729 | 0.672 | 0.603 |

| reasoning | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 1.000 | 1.000 | 0.997 | 0.780 | 0.598 | 0.432 | 0.266 | 0.187 | 0.140 |
| DWS | 1.000 | 1.000 | 0.972 | 0.933 | 0.851 | 0.765 | 0.641 | 0.548 | 0.481 |
| MLFQ | 1.000 | 1.000 | 0.988 | 0.949 | 0.860 | 0.593 | 0.097 | 0.045 | 0.033 |
| FS | — | — | 1.000 | 0.989 | 0.948 | 0.887 | 0.811 | 0.710 | 0.640 |

Mean latency (s):

| chat | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 5.88 | 10.13 | 14.49 | 26.68 | 39.20 | 55.66 | 72.31 | 84.13 | 95.87 |
| DWS | 6.04 | 10.71 | 16.68 | 23.11 | 27.53 | 35.78 | 46.67 | 54.86 | 61.30 |
| MLFQ | 5.93 | 10.54 | 17.11 | 27.87 | 36.38 | 48.16 | 62.63 | 74.50 | 83.91 |
| FS | — | — | 14.75 | 20.19 | 24.04 | 30.38 | 38.37 | 43.95 | 49.66 |

| reasoning | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 4.02 | 7.69 | 11.52 | 17.92 | 24.08 | 33.02 | 46.39 | 55.42 | 61.70 |
| DWS | 4.19 | 8.42 | 13.99 | 16.97 | 23.30 | 30.85 | 41.12 | 48.62 | 55.09 |
| MLFQ | 4.33 | 8.60 | 13.38 | 16.09 | 22.13 | 34.31 | 49.57 | 59.13 | 65.38 |
| FS | — | — | 9.19 | 11.09 | 15.24 | 20.87 | 26.68 | 32.96 | 36.90 |

P50 (s):

| chat | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 3.48 | 5.99 | 8.94 | 21.15 | 37.26 | 55.38 | 73.27 | 84.69 | 97.08 |
| DWS | 3.55 | 6.52 | 9.90 | 12.69 | 13.09 | 13.89 | 16.02 | 18.99 | 22.78 |
| MLFQ | 3.49 | 6.34 | 10.55 | 11.68 | 11.47 | 12.66 | 37.80 | 59.60 | 71.76 |
| FS | — | — | 8.91 | 11.29 | 11.46 | 11.66 | 12.21 | 12.97 | 14.42 |

| reasoning | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 2.85 | 5.41 | 8.67 | 14.69 | 20.55 | 29.14 | 43.23 | 53.04 | 59.97 |
| DWS | 2.97 | 5.91 | 8.88 | 10.03 | 10.45 | 11.00 | 13.46 | 18.93 | 34.69 |
| MLFQ | 3.02 | 6.07 | 8.70 | 9.45 | 9.75 | 17.02 | 34.51 | 46.28 | 54.40 |
| FS | — | — | 6.67 | 7.58 | 8.80 | 9.20 | 9.58 | 10.43 | 11.71 |

P90 (s):

| chat | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 15.01 | 25.66 | 36.07 | 55.72 | 71.77 | 94.74 | 119.18 | 139.09 | 157.36 |
| DWS | 15.28 | 27.04 | 41.42 | 58.99 | 73.91 | 111.52 | 152.27 | 167.19 | 179.27 |
| MLFQ | 15.07 | 26.72 | 42.74 | 66.54 | 119.05 | 173.27 | 187.27 | 195.16 | 203.40 |
| FS | — | — | 37.04 | 49.98 | 57.70 | 80.54 | 140.56 | 157.94 | 169.96 |

| reasoning | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 6.29 | 12.16 | 18.61 | 29.34 | 39.81 | 56.23 | 79.23 | 93.97 | 103.35 |
| DWS | 6.66 | 13.15 | 25.35 | 37.66 | 70.33 | 96.93 | 116.48 | 125.65 | 134.35 |
| MLFQ | 6.88 | 13.29 | 19.33 | 34.36 | 68.45 | 104.18 | 116.40 | 123.68 | 127.98 |
| FS | — | — | 14.70 | 18.26 | 30.71 | 62.73 | 91.78 | 103.85 | 108.29 |

P99 (s):

| chat | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 28.2 | 49.1 | 70.9 | 96.8 | 110.2 | 129.2 | 153.3 | 168.9 | 187.0 |
| DWS | 29.2 | 51.5 | 81.7 | 137.2 | 175.3 | 218.0 | 240.6 | 245.6 | 258.3 |
| MLFQ | 28.5 | 51.3 | 84.2 | 245.6 | 249.6 | 254.7 | 261.1 | 266.2 | 266.6 |
| FS | — | — | 71.3 | 125.2 | 206.8 | 232.4 | 245.9 | 250.5 | 257.5 |

| reasoning | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 27.4 | 52.5 | 73.4 | 82.4 | 90.8 | 98.5 | 112.9 | 125.2 | 130.5 |
| DWS | 29.3 | 59.4 | 91.1 | 99.8 | 141.1 | 157.3 | 167.4 | 173.5 | 178.5 |
| MLFQ | 29.2 | 61.0 | 120.1 | 136.0 | 154.6 | 155.5 | 164.3 | 173.2 | 168.1 |
| FS | — | — | 61.6 | 73.7 | 107.1 | 150.7 | 151.9 | 156.5 | 155.3 |

Throughput (req/s):

| chat | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 7.21 | 10.55 | 12.20 | 12.42 | 12.49 | 12.43 | 12.58 | 12.66 | 12.60 |
| DWS | 7.21 | 10.48 | 12.08 | 12.24 | 12.40 | 12.41 | 12.44 | 12.53 | 12.52 |
| MLFQ | 7.21 | 10.47 | 12.09 | 12.36 | 12.61 | 12.47 | 12.59 | 12.61 | 12.55 |
| FS | — | — | 12.16 | 12.62 | 12.86 | 12.91 | 13.00 | 13.18 | 13.05 |

| reasoning | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|---|---|
| FCFS | 11.13 | 15.95 | 18.25 | 18.57 | 19.07 | 19.06 | 18.82 | 18.65 | 19.04 |
| DWS | 11.14 | 15.89 | 17.71 | 18.43 | 18.34 | 18.46 | 18.48 | 18.42 | 18.26 |
| MLFQ | 11.12 | 15.98 | 17.86 | 18.60 | 18.52 | 18.70 | 18.76 | 18.68 | 18.91 |
| FS | — | — | 18.69 | 19.89 | 20.03 | 19.87 | 20.71 | 20.72 | 20.53 |

Chat: (h) SLO attainment at the fixed overload point (the headline number: s = 10)

| | Poisson 1.5 C, s = 10 | s = 5 | DiLaServe's | W1 (mean 1.5 C), s = 10 | s = 5 | DiLaServe's |
|---|---|---|---|---|---|---|
| FCFS | 0.083 | 0.010 | 0.077 | 0.082 | 0.008 | 0.079 |
| DWS | 0.595 | 0.135 | 0.541 | 0.524 | 0.117 | 0.506 |
| MLFQ | 0.286 | 0.091 | 0.394 | 0.236 | 0.077 | 0.324 |
| FS | 0.729 | 0.158 | 0.605 | 0.677 | 0.151 | 0.582 |

Reasoning: (h) SLO attainment at the fixed overload point (the headline number: s = 10)

| | Poisson 1.5 C, s = 10 | s = 5 | DiLaServe's | W1 (mean 1.5 C), s = 10 | s = 5 | DiLaServe's |
|---|---|---|---|---|---|---|
| FCFS | 0.266 | 0.024 | 0.073 | 0.209 | 0.017 | 0.059 |
| DWS | 0.641 | 0.289 | 0.495 | 0.544 | 0.222 | 0.425 |
| MLFQ | 0.097 | 0.028 | 0.059 | 0.065 | 0.024 | 0.046 |
| FS | 0.811 | 0.542 | 0.666 | 0.730 | 0.472 | 0.597 |

Chat, ratios of the mean (95% interval; + / - when it excludes 1)

| | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS / DWS | 0.97 [0.96, 0.99]- | 0.95 [0.94, 0.96]- | 0.87 [0.86, 0.88]- | 1.15 [1.13, 1.18]+ | 1.42 [1.38, 1.47]+ | 1.56 [1.50, 1.62]+ | 1.55 [1.49, 1.61]+ | 1.53 [1.48, 1.59]+ | 1.56 [1.51, 1.62]+ | 1.42 [1.37, 1.47]+ | 1.48 [1.42, 1.53]+ |
| FCFS / MLFQ | 0.99 [0.98, 1.00] | 0.96 [0.95, 0.97]- | 0.85 [0.84, 0.86]- | 0.96 [0.92, 1.00]- | 1.08 [1.04, 1.12]+ | 1.16 [1.11, 1.20]+ | 1.15 [1.12, 1.19]+ | 1.13 [1.10, 1.16]+ | 1.14 [1.11, 1.17]+ | 1.13 [1.09, 1.16]+ | 1.14 [1.11, 1.18]+ |
| FCFS / FS | n/a | n/a | 0.98 [0.97, 0.99]- | 1.32 [1.29, 1.35]+ | 1.63 [1.56, 1.70]+ | 1.83 [1.75, 1.92]+ | 1.88 [1.79, 1.98]+ | 1.91 [1.82, 2.00]+ | 1.93 [1.84, 2.01]+ | 1.77 [1.70, 1.85]+ | 1.86 [1.77, 1.95]+ |
| DWS / FS | n/a | n/a | 1.13 [1.12, 1.14]+ | 1.14 [1.12, 1.17]+ | 1.14 [1.10, 1.19]+ | 1.18 [1.13, 1.22]+ | 1.22 [1.17, 1.27]+ | 1.25 [1.20, 1.30]+ | 1.23 [1.19, 1.28]+ | 1.25 [1.21, 1.29]+ | 1.26 [1.21, 1.31]+ |
| MLFQ / FS | n/a | n/a | 1.16 [1.15, 1.18]+ | 1.38 [1.34, 1.42]+ | 1.51 [1.46, 1.57]+ | 1.59 [1.52, 1.65]+ | 1.63 [1.58, 1.70]+ | 1.70 [1.64, 1.75]+ | 1.69 [1.64, 1.74]+ | 1.57 [1.52, 1.62]+ | 1.62 [1.57, 1.68]+ |

Reasoning, ratios of the mean (95% interval; + / - when it excludes 1)

| | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS / DWS | 0.96 [0.93, 0.99]- | 0.91 [0.89, 0.94]- | 0.82 [0.80, 0.85]- | 1.06 [1.02, 1.09]+ | 1.03 [0.99, 1.08] | 1.07 [1.03, 1.11]+ | 1.13 [1.09, 1.18]+ | 1.14 [1.10, 1.18]+ | 1.12 [1.09, 1.16]+ | 1.07 [1.04, 1.11]+ | 1.13 [1.10, 1.18]+ |
| FCFS / MLFQ | 0.93 [0.91, 0.95]- | 0.89 [0.87, 0.92]- | 0.86 [0.83, 0.89]- | 1.11 [1.08, 1.16]+ | 1.09 [1.05, 1.14]+ | 0.96 [0.93, 1.01] | 0.94 [0.92, 0.96]- | 0.94 [0.92, 0.96]- | 0.94 [0.93, 0.96]- | 0.91 [0.89, 0.93]- | 0.96 [0.93, 0.98]- |
| FCFS / FS | n/a | n/a | 1.25 [1.23, 1.29]+ | 1.62 [1.56, 1.66]+ | 1.58 [1.52, 1.64]+ | 1.58 [1.51, 1.67]+ | 1.74 [1.66, 1.84]+ | 1.68 [1.62, 1.76]+ | 1.67 [1.62, 1.74]+ | 1.49 [1.44, 1.55]+ | 1.72 [1.66, 1.80]+ |
| DWS / FS | n/a | n/a | 1.52 [1.48, 1.58]+ | 1.53 [1.47, 1.58]+ | 1.53 [1.46, 1.60]+ | 1.48 [1.41, 1.56]+ | 1.54 [1.48, 1.62]+ | 1.47 [1.42, 1.53]+ | 1.49 [1.44, 1.54]+ | 1.39 [1.33, 1.43]+ | 1.52 [1.47, 1.58]+ |
| MLFQ / FS | n/a | n/a | 1.46 [1.41, 1.52]+ | 1.45 [1.40, 1.50]+ | 1.45 [1.40, 1.52]+ | 1.64 [1.58, 1.72]+ | 1.86 [1.79, 1.94]+ | 1.79 [1.74, 1.86]+ | 1.77 [1.72, 1.83]+ | 1.64 [1.59, 1.69]+ | 1.80 [1.74, 1.86]+ |

Chat, (tr) W2 (BurstGPT, mean 0.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 57.55 | 54.90 | 111.31 | 156.60 | 0.281 | 0.135 | 0.229 | 3487 |
| DWS | 40.64 | 16.53 | 123.19 | 201.63 | 0.576 | 0.216 | 0.531 | 3487 |
| MLFQ | 51.06 | 20.01 | 149.66 | 222.32 | 0.406 | 0.194 | 0.490 | 3487 |
| FS | 32.59 | 10.15 | 110.03 | 194.49 | 0.719 | 0.261 | 0.625 | 3487 |

Chat, (tr) W1 (BurstGPT, mean 1.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 80.06 | 83.87 | 129.51 | 164.38 | 0.082 | 0.008 | 0.079 | 3488 |
| DWS | 54.20 | 18.87 | 166.98 | 247.45 | 0.524 | 0.117 | 0.506 | 3488 |
| MLFQ | 70.00 | 47.21 | 188.37 | 255.09 | 0.236 | 0.077 | 0.324 | 3488 |
| FS | 43.09 | 12.95 | 154.90 | 244.15 | 0.677 | 0.151 | 0.582 | 3488 |

Reasoning, (tr) W2 (BurstGPT, mean 0.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 37.34 | 34.26 | 73.00 | 117.46 | 0.379 | 0.210 | 0.223 | 3487 |
| DWS | 34.74 | 14.91 | 97.34 | 139.46 | 0.594 | 0.342 | 0.473 | 3487 |
| MLFQ | 41.10 | 36.62 | 91.55 | 145.99 | 0.316 | 0.232 | 0.271 | 3487 |
| FS | 25.08 | 9.36 | 73.02 | 127.02 | 0.720 | 0.521 | 0.610 | 3487 |

Reasoning, (tr) W1 (BurstGPT, mean 1.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 53.34 | 52.77 | 85.40 | 124.74 | 0.209 | 0.017 | 0.059 | 3488 |
| DWS | 47.00 | 20.37 | 121.79 | 169.37 | 0.544 | 0.222 | 0.425 | 3488 |
| MLFQ | 55.74 | 42.81 | 118.17 | 165.03 | 0.065 | 0.024 | 0.046 | 3488 |
| FS | 31.00 | 10.36 | 97.59 | 146.65 | 0.730 | 0.472 | 0.597 | 3488 |

What it shows:
- **Attainment at 1.5 C, s = 10** (the headline): FS 0.729 / 0.811 (chat / reasoning) against DWS 0.595 / 0.641, MLFQ 0.286 / 0.097 and FCFS 0.083 / 0.266; on W1 0.677 / 0.730 against 0.524 / 0.544, 0.236 / 0.065, 0.082 / 0.209. FS is first at every load from 1.0 C on in both cells; at 0.9 C chat it ties FCFS (0.976).
- **Mean**: FS is below every baseline at every load from 1.0 C on, each interval excluding 1: at 1.5 C FCFS / FS 1.88 and 1.74, DWS / FS 1.22 and 1.54, MLFQ / FS 1.63 and 1.86. At 0.9 C chat FCFS is 2% below FS (0.98 [0.97, 0.99]); the size-based baselines are above FCFS at 0.5–0.9 C (FCFS / DWS 0.82–0.97).
- **P50 and P90**: FS's P50 is the lowest at every load from 0.9 C on. FS's P90 is below DWS's and MLFQ's at every load in both cells (1.5 C: 140.6 against 152.3 and 187.3 chat; 91.8 against 116.5 and 116.4 reasoning) and above FCFS's from 1.5 C (chat) and 1.25 C (reasoning) on.
- **P99**: on chat FS is within 2% of DWS at 1.5–2.0 C and 18% above it at 1.1 C (206.8 against 175.3), below MLFQ throughout; on reasoning FS is below DWS and MLFQ at every load. FCFS has the lowest P99 above capacity, as in P1.
- **Throughput under overload**: FS 13.0–13.2 req/s against 12.4–12.7 for the three baselines on chat, 20.5–20.7 against 18.3–19.0 on reasoning (4–5% and 8–12%): the runtime's part of the gap (plans of 2, decode with prefill).
- **The baselines against P1's** (other node; FS's own mean differs by 1% chat and 7% reasoning between the jobs): FCFS's mean at 1.5 C 72.3 against 64.7 (chat) and 46.4 against 37.4 (reasoning); MLFQ's 62.6 against 54.4 and 49.6 against 35.1. DWS changed its table at the same time and is not compared; p1d is that rung.
- **The loads**: every baseline still holds 95% at 0.9 C and loses it by 1.0–1.1 C (90% at 0.91–0.94 C chat, 0.94–1.05 C reasoning; FS 1.02 and 1.22 C), so the seven loads from 0.9 C cover the knee; the other models run without 0.5 C and 0.75 C as decided.
- **Time**: GPU 0 4.41 h and GPU 1 2.97 h against `sweep_estimate.py`'s 4.19 h and 2.85 h with the two low loads added (5% over); the other jobs' limits (a quarter above their estimates) stay.

### FastServe's SLO on the same runs (2026-11-10; user: "slo 可以用FastServe的定义吗")

FastServe (arXiv 2305.05920v3, §6.1, read 2026-11-10) measures "every job's end-to-end latency divided by its output length", reports its mean and P95, sets the SLO to "10× of the latency of a single iteration in the decoding phase" and compares "the maximum throughput each system can achieve under the SLO"; its goodput variant (§6.2) asks that 95% of the jobs meet SLOs of 5, 10 and 20 times the light-load latency of each phase. Ours is the same form per block: latency / output blocks against s × the light run's median per block, s = 10. `m8/main/fastserve_metric.py` computes FastServe's numbers from the runs (SLO 10 × 0.1965 = 1.965 s per block; loads in C, linear between the sweep's points):

| P1, the baselines with our runtime | chat: mean per block at 1.5 C (s) | largest load, mean within the SLO | P95 within the SLO | 95% of requests within 10× | reasoning: mean per block at 1.5 C | largest load, mean | P95 | 95% of requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 16.62 | 0.96 | 0.91 | 0.91 | 3.56 | 1.19 | 1.01 | 1.01 |
| DWS (p1d) | 3.64 | 1.11 | 0.95 | 0.93 | 2.28 | 1.39 | 1.09 | 1.09 |
| MLFQ | 4.21 | 1.17 | 0.96 | 0.94 | 2.53 | 1.39 | 1.11 | 1.11 |
| FS | 2.46 | 1.24 | 0.97 | 0.96 | 1.63 | 1.69 | 1.11 | 1.12 |
| Oracle | 1.75 | 1.72 | 0.99 | 0.98 | 1.24 | above 2 | 1.27 | 1.27 |

On p1b (the baselines in SGLang's execution, FS on the same GPU), the largest load with the mean per block within the SLO, chat / reasoning: FCFS 0.93 / 1.08 C, DWS (new table) 1.05 / 1.21, MLFQ 1.10 / 1.20, FS 1.22 / 1.63; with the P95 within it 0.90 / 0.93, 0.91 / 0.95, 0.90 / 1.00, 0.95 / 1.08. The mean per block at 1.5 C: 18.72 / 4.41 s, 4.29 / 2.95, 5.55 / 3.83, 2.49 / 1.73.
- Under FastServe's main number, the largest load whose mean per-block latency keeps the SLO, the arms separate: FS 1.24 C against FCFS 0.96 C on chat (1.29 times) and 1.69 against 1.19 on reasoning (1.42 times), with DWS and MLFQ between. Under its P95 they are close on chat (0.91–0.97 C) and FS equals MLFQ on reasoning (1.11 C).
- FastServe's reference is one decode iteration, ours the light run's median per block; its main SLO attaches no share of requests, only its goodput variant does (95%); only v3 of the paper was read and it names no venue.

### A trial of FS's admission: FF1 (first forward first, larger R)

**FF1 = 3704885** (2026-11-10 17:06–17:59 CST, 53 min, v572-221; `m8/ff/submit_ff1.sh`, whose header has the arms and the rule written before the job; reader `m8/ff/ff1_read.py` -> `m7/ff1/run_3704885/ff1_read.md`; code `code/472db54_ff1`, 472db54 with `--policy-first-forward`, uncommitted; user: "那要不试试大R + A呢，提交一个短任务"). A = a request that has run no denoising forward takes a decode row in the next plan and is then ranked by its mask vector. Every arm on the same GPU as its reference, Poisson 1.5 C and 2.0 C, the pilot's 4,000 requests; every request completed, no server error; capacity references 0.998 (chat) and 1.007 (reasoning) of C.

| arm | chat 1.5 C: FS / arm of the mean (95%) | attainment s = 10 | chat 2.0 C: FS / arm | attainment | reasoning 1.5 C: FS / arm | attainment | reasoning 2.0 C: FS / arm | attainment |
|---|---|---|---|---|---|---|---|---|
| FS, R 1,024 (the reference) | mean 38.40 s | 0.730 | 49.86 s | 0.603 | 26.59 s | 0.818 | 37.01 s | 0.637 |
| FS + A, R 1,024 | 1.020 [1.006, 1.035] | 0.739 | 1.004 [0.991, 1.017] | 0.605 | 1.018 [0.990, 1.045] | 0.826 | 0.999 [0.978, 1.020] | 0.629 |
| FS + A, R 2,048 | 1.000 [0.985, 1.015] | 0.729 | 1.027 [1.014, 1.042] | 0.636 | 1.049 [1.020, 1.078] | 0.826 | 1.020 [0.996, 1.044] | 0.661 |
| FS + A, R 4,096 | 1.009 [0.995, 1.024] | 0.729 | 1.060 [1.046, 1.073] | 0.646 | 1.018 [0.992, 1.044] | 0.821 | 1.004 [0.980, 1.025] | 0.661 |
| FS, R 2,048 (no A) | – | – | – | – | 1.007 [0.985, 1.029] | 0.807 | 0.981 [0.964, 0.998] | 0.650 |

- **The rule** (FS / arm of the mean above 1 with its interval on both workloads at 1.5 C for one R, without a lower attainment at s = 10): no arm passes. A at R 1,024 is 2% better on chat (interval above 1) and 1.8% on reasoning (interval includes 1); A at R 2,048 is 4.9% better on reasoning and equal on chat; A at R 4,096 is within 2% on both. **FS stays as it is.**
- **At 2.0 C**, where the system holds more than 1,024 requests (P1), A with a larger R gains 2.7–6.0% in the mean on chat and 2–4 points of attainment on both workloads (chat 0.603 -> 0.636 / 0.646, reasoning 0.637 -> 0.661). The larger R alone does not: 1.9% worse in the mean on reasoning. For scale, the Oracle's mean was 1.21–1.23 times below FS's in P1.
- **(f2) was not checked as written.** The reader looked for the option's counters in the plan timing, and the engine writes the policy's record only with memory admission, which these runs do not use; no arm reports any. That the option was on rests on each server's logged configuration (`"first_forward_first": true` for the three A arms, `false` for the two others) and on the launch lines checked before the job.
- Memory and host work at the larger R: at most 14,029 of 57,999 KV pages in use (R 4,096, reasoning), and 1.5–1.7 ms of host work a full plan against 1.4–1.6 at R 1,024.
- This agrees with what P1's logs suggested beforehand: at 1.5 C the window between a request's prefill and its first forward is short for nearly every request (1.6% and 4.5% of the truly shorter half waited more than 5 s for a first output), and FS loses to the Oracle during decoding.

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

### Mixed workload: RM1 (current)

**RM1, settings 3–5 against baselines without the two main ideas** (job 3687265, code `f502990` with MX1's inputs (C 4.866), 2026-11-06 09:37 to 20:51 CST, TIMEOUT at its limit 11:13 as planned, v572-233; one order; J5b's layout: GPU 0 W2 with the capacity reference `_x20CCo0a`, GPU 1 Poisson 1.5 and 2.0 C; `m8/rerun/submit_rm1.sh`, J5b's lanes rewritten by `m8/rerun/transform_lanes.py`, rules written before the job; reader `m8/sched/sched_read.py mix` -> `m8/rerun/rm1_read.txt`; completion rates and means against J5b `m8/rerun/rm1_done_rate.txt`; plans `m8/rerun/rm1_plans.txt`; accuracy `m8/rerun/rm123_pair_score_<schedule>.txt`). FS as in J5b (R = 1,024, plans of two forwards); FCFS and DWS block-synchronous at R = B_f = 128; SPF and MLFQ block-synchronous at R = 1,024; DWS with the refresh at block boundaries (RM1 ran before 2026-11-06 20:40; (ab) holds). RM1 finished both of LLaDA2.0's parts. **These replace J5 as LLaDA2.0-mini's mixed results** (RM1's rule: (v1) holds; J5 is in `archive/2026-11-07/result.before_rm1.md`).
- (v1) Every request completed with no server error, under all five policies on all three schedules.
- (v2) The capacity reference (FCFS on FS's engine, 1,000 requests at t = 0, GPU 0): 4.784 req/s = 0.983 × C, so the loads stand.
- Policy / FS of the mean (of the P90 in parentheses); every interval of the mean above 1:

  | schedule | FCFS / FS | SPF / FS | DWS / FS | MLFQ / FS |
  |---|---|---|---|---|
  | W2 (setting 3) | **12.223** [11.571, 12.947] (5.610) | 3.929 (4.144) | 5.309 (3.865) | 12.514 (5.733) |
  | Poisson 1.5 C (setting 4) | **12.471** [11.801, 13.195] (5.204) | 3.490 (3.127) | 5.704 (3.374) | 12.776 (5.339) |
  | Poisson 2.0 C (setting 5) | **9.130** [8.705, 9.585] (4.326) | 2.747 (2.536) | 3.926 (2.683) | 9.451 (4.469) |

- Against J5b (the same inputs and order on `9b5b5eb`, baselines with plans of two forwards): FS's mean is 0.97–1.02× J5b's (W2 85.5 s), the baselines' 1.91–8.14× (FCFS 4.54–7.06×; W2 1,045.5 s). J5 (MI2's inputs, C 4.172) had FCFS / FS 1.846, 2.087 and 2.051.
- FCFS and MLFQ complete 0.26–0.30 C, SPF 0.36–0.48 C, DWS 0.34–0.43 C, FS 0.50 C on W2 and 0.88–0.89 C at Poisson; FCFS drains 1,386–2,878 s after the last arrival. FCFS's plans carry 10.4 rows (W2) and 10.5 (Poisson) while 121.6 and 125.6 requests are resident, at 641–672 ms per plan, and prefill 11.8k–12.1k prompt tokens per GPU second; FS's carry 74.5 and 120.7 rows at 40 and 141 ms and prefill 26.2k and 36.5k (Summary, Mixed workload).
- Mean latency per class, FCFS → FS (W2 / 1.5 C / 2.0 C): short 1,042 → 47 s, 1,450 → 50 s, 1,534 → 74 s; long contexts 1,051 → 89 s, 1,477 → 124 s, 1,562 → 193 s; long outputs 1,038 → 284 s, 1,468 → 459 s, 1,551 → 580 s. SPF serves the short requests in 15–21 s and the long contexts in 724–991 s; DWS's long outputs wait 1,020–1,452 s.
- SLO attainment at s = 5 (reference `20`), W2 / 1.5 C / 2.0 C (%): FCFS 0.0 / 0.0 / 0.0, SPF 19.1 / 12.8 / 0.4, FS 24.4 / 14.9 / 12.9, DWS 12.0 / 13.6 / 16.0, MLFQ 0.0 / 0.0 / 0.0.
- Accuracy, FCFS against FS on the same requests (`m8/judge/mix_pair_score.py --rerun`; W2 / 1.5 C / 2.0 C): GSM8K 0.923 / 0.923, 0.921 / 0.929, 0.908 / 0.914; LongBench FS − FCFS +0.72 (95% interval +0.01 to +1.41), +0.02, +0.06; the length score +0.99, −0.99, +0.38; no test at p < 0.05. BigCodeBench not graded.
- The formula's w: 0.97 (W2 and Poisson).

### The baselines' execution: DP1

**DP1, LLaDA2.0-mini's FCFS in two more executions** (job 3693473, code `f502990` with `FI8=auto`, 2026-11-08 03:10–04:43 CST; `m8/rerun/submit_dp1.sh`, rules written before the job; reader `m8/rerun/dp1_read.py` -> `m8/rerun/dp1_read_3693473.txt`; user, 2026-11-07: "跑个测试吧", and for the plans of two "可以").
- **Arms:** FCFS block-synchronous at R = B_f = 128 without decode with prefill (`bs`, tags `_d20FC..`), and with plans of two forwards and DWP at R = B_f = 128 (`q2`, tags `_d20FCq2..`). Each ran RM1's (3687265) or RS1's (3686034) FCFS entry of the same schedule on the same GPU index. The block-synchronous FCFS with DWP (`on`) and FS are those jobs' entries, so each ratio pairs arms of two jobs.
- (v1) holds on all four schedules: every request completed, with no server error.
- Completion rate (× C), mean and P90 latency (s):

  | schedule | `bs` | `q2` | `on` | FS |
  |---|---|---|---|---|
  | mix W2 | 0.50, 214.5, 398.9 | 0.50, 137.9, 277.7 | 0.27, 1045.5, 1623.6 | 0.50, 85.5, 289.4 |
  | mix Poisson 1.5 C | 0.73, 359.7, 612.7 | 0.87, 236.2, 406.4 | 0.30, 1463.7, 2446.1 | 0.89, 117.4, 470.1 |
  | short W2 | 0.50, 106.4, 192.9 | 0.50, 57.8, 121.5 | 0.50, 75.3, 146.4 | 0.50, 31.5, 119.0 |
  | short Poisson 1.5 C | 0.72, 74.0, 114.9 | 0.89, 43.8, 70.5 | 0.82, 55.1, 84.2 | 0.90, 21.8, 72.7 |

- Paired latency ratios, arm / arm: the mean with its 95% interval, then the P90.

  | schedule | `q2` / FS | `bs` / FS | `on` / FS | `bs` / `on` | `q2` / `bs` |
  |---|---|---|---|---|---|
  | mix W2 | 1.612 [1.537, 1.697]; 0.960 | 2.508 [2.386, 2.645]; 1.378 | 12.223 [11.562, 12.943]; 5.610 | 0.205 [0.202, 0.209]; 0.246 | 0.643 [0.637, 0.648]; 0.696 |
  | mix Poisson 1.5 C | 2.013 [1.910, 2.127]; 0.865 | 3.064 [2.905, 3.240]; 1.304 | 12.471 [11.805, 13.216]; 5.204 | 0.246 [0.245, 0.247]; 0.250 | 0.657 [0.655, 0.659]; 0.663 |
  | short W2 | 1.835 [1.735, 1.944]; 1.021 | 3.380 [3.188, 3.594]; 1.621 | 2.393 [2.258, 2.539]; 1.230 | 1.413 [1.405, 1.421]; 1.317 | 0.543 [0.537, 0.548]; 0.630 |
  | short Poisson 1.5 C | 2.013 [1.875, 2.164]; 0.969 | 3.398 [3.158, 3.664]; 1.581 | 2.533 [2.354, 2.732]; 1.159 | 1.342 [1.334, 1.350]; 1.364 | 0.592 [0.587, 0.598]; 0.613 |

- **Plans:**
  - Mix Poisson 1.5 C: `bs` ran 5,649 plans of 76.7 rows, 245 ms each, 92% with a prefill, 29,594 prompt tokens per GPU second; `q2` 7,905 plans of 117.7 rows, 146 ms, 69%, 35,552; `on` 10,090 plans of 10.5 rows, 672 ms, 99%, 12,107.
  - Mix W2: `bs`, `q2` and `on` held 60.6, 72.7 and 10.4 rows.
  - The short workload: `bs` 84.1 rows in 699-ms plans, `q2` 81.9 rows in 37-ms plans.
- **Rules:**
  - (d1) DWP slows the block-synchronous FCFS on the mix (`bs` / `on` 0.205 and 0.246);
  - (d2) it helps on the short workload (1.413 and 1.342);
  - (d3) FCFS with plans of two at R = B_f against FS, as in the table.
- **Decision** (user, 2026-11-08: "baseline的fcfs是T=2 但不带抢占（R = B），其他算法（dws）等，则没有progressive scheduling，只有一次"; `experiment.md` §3): in the 2026-11-08 design FCFS and the other non-preemptive baselines run plans of two at R = B_f (DP1's `q2`), and MLFQ and Autellix's PLAS plans of two at FS's R with block-boundary rows.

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

Inputs: short workload `m8/short/llada21_c2kfv_q73` (C 14.568); mix `m8/mix/llada21_mix_fi8` (C 5.513; RM1's reference 0.995 × C).

### Main runs, chat: L2 (the baselines in SGLang's execution; 2026-11-11)

Job l2 = 3707210 (rtx-small, v572-234, 2026-11-11 13:44–17:35, 3 h 50 min against an estimate of 3.71 h; commit 472db54; `m8/main/submit_main.sh l2`): LLaDA2.1-mini (speed mode) chat on GPU 1, C 21.034 req/s. A capacity reference (0.986 of C, inside rule (v2)), then one server per arm, the two traces and the seven loads from 0.9 C: FCFS, DWS (the paper's predictor's table, aging 0.1 / 30 s) and MLFQ with one forward a plan and prefill-first batches, FS and the Oracle with plans of 2 and decode with prefill. Every run read, every request completed, no server error. SLO reference from this job's light run (300 of 300 completed): 0.0837 s per block of 32, written to `m8/main/slo_ref_main.json` as `21_b32s`. Reader: `m8/main/sweep_read.py cell chat 21 m7/l2/run_3707210`.

SLO attainment at s = 10:

|  | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 0.562 | 0.188 | 0.100 | 0.054 | 0.031 | 0.021 | 0.014 |
| DWS | 0.521 | 0.404 | 0.373 | 0.347 | 0.325 | 0.305 | 0.290 |
| MLFQ | 0.641 | 0.452 | 0.395 | 0.372 | 0.243 | 0.161 | 0.124 |
| FS | 0.731 | 0.481 | 0.441 | 0.411 | 0.388 | 0.376 | 0.347 |
| Oracle | 0.801 | 0.513 | 0.461 | 0.429 | 0.404 | 0.398 | 0.386 |

(h) SLO attainment at the fixed overload point (the headline number: s = 10)

| | Poisson 1.5 C, s = 10 | s = 5 | DiLaServe's | W1 (mean 1.5 C), s = 10 | s = 5 | DiLaServe's |
|---|---|---|---|---|---|---|
| FCFS | 0.031 | 0.008 | 0.069 | 0.026 | 0.007 | 0.070 |
| DWS | 0.325 | 0.091 | 0.515 | 0.307 | 0.088 | 0.496 |
| MLFQ | 0.243 | 0.068 | 0.445 | 0.172 | 0.054 | 0.310 |
| FS | 0.388 | 0.086 | 0.556 | 0.373 | 0.080 | 0.542 |
| Oracle | 0.404 | 0.084 | 0.578 | 0.404 | 0.086 | 0.581 |

Mean latency (s):

|  | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 11.86 | 18.82 | 26.35 | 36.90 | 49.46 | 60.07 | 67.84 |
| DWS | 12.46 | 15.85 | 19.45 | 25.87 | 31.95 | 37.73 | 41.70 |
| MLFQ | 10.83 | 16.47 | 22.78 | 29.61 | 40.80 | 48.19 | 56.92 |
| FS | 9.79 | 13.77 | 15.79 | 19.56 | 25.79 | 29.78 | 33.01 |
| Oracle | 9.01 | 12.90 | 14.70 | 17.12 | 21.26 | 24.00 | 26.49 |

P50 (s):

|  | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 6.27 | 14.55 | 24.31 | 35.94 | 49.30 | 60.81 | 69.03 |
| DWS | 6.47 | 7.60 | 8.01 | 8.59 | 9.66 | 10.60 | 12.14 |
| MLFQ | 5.79 | 7.01 | 7.22 | 7.38 | 12.80 | 24.15 | 36.37 |
| FS | 5.30 | 6.74 | 6.99 | 7.42 | 7.75 | 8.25 | 8.65 |
| Oracle | 4.81 | 6.51 | 6.78 | 7.07 | 7.23 | 7.05 | 7.02 |

P90 (s):

|  | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 30.9 | 40.5 | 51.1 | 66.0 | 84.1 | 99.8 | 112.1 |
| DWS | 31.7 | 41.0 | 54.3 | 84.0 | 108.6 | 123.2 | 129.8 |
| MLFQ | 27.8 | 41.7 | 72.9 | 85.8 | 106.4 | 115.0 | 134.1 |
| FS | 25.2 | 35.5 | 39.0 | 54.6 | 92.1 | 109.4 | 116.7 |
| Oracle | 22.9 | 33.3 | 34.5 | 38.1 | 63.1 | 92.4 | 105.1 |

P99 (s):

|  | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 62.8 | 72.5 | 82.8 | 94.6 | 111.5 | 126.9 | 138.4 |
| DWS | 67.6 | 107.7 | 142.9 | 168.2 | 175.4 | 183.6 | 187.2 |
| MLFQ | 56.0 | 120.0 | 171.0 | 173.5 | 178.0 | 182.9 | 187.1 |
| FS | 52.0 | 85.0 | 130.4 | 155.0 | 171.9 | 175.6 | 179.6 |
| Oracle | 46.9 | 81.1 | 128.2 | 151.4 | 168.6 | 170.0 | 176.2 |

Throughput (req/s):

|  | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 16.76 | 17.09 | 17.47 | 17.56 | 17.48 | 17.47 | 17.28 |
| DWS | 16.57 | 16.92 | 17.07 | 16.64 | 17.15 | 17.14 | 17.17 |
| MLFQ | 16.80 | 17.29 | 17.32 | 17.40 | 17.50 | 17.56 | 17.36 |
| FS | 17.03 | 17.59 | 18.24 | 18.55 | 18.46 | 18.46 | 18.41 |
| Oracle | 17.20 | 17.40 | 17.78 | 18.15 | 18.10 | 18.44 | 18.39 |

ratios of the mean (95% interval; + / - when it excludes 1)

| | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS / DWS | n/a | n/a | 0.95 [0.94, 0.97]- | 1.19 [1.16, 1.22]+ | 1.35 [1.30, 1.41]+ | 1.43 [1.37, 1.49]+ | 1.55 [1.49, 1.61]+ | 1.59 [1.53, 1.66]+ | 1.63 [1.56, 1.69]+ | 1.46 [1.41, 1.52]+ | 1.61 [1.54, 1.68]+ |
| FCFS / MLFQ | n/a | n/a | 1.10 [1.08, 1.11]+ | 1.14 [1.10, 1.18]+ | 1.16 [1.10, 1.21]+ | 1.25 [1.20, 1.30]+ | 1.21 [1.17, 1.25]+ | 1.25 [1.21, 1.29]+ | 1.19 [1.16, 1.22]+ | 1.17 [1.13, 1.21]+ | 1.23 [1.19, 1.27]+ |
| FCFS / FS | n/a | n/a | 1.21 [1.19, 1.23]+ | 1.37 [1.33, 1.40]+ | 1.67 [1.61, 1.74]+ | 1.89 [1.80, 1.98]+ | 1.92 [1.83, 2.01]+ | 2.02 [1.92, 2.10]+ | 2.06 [1.96, 2.15]+ | 1.81 [1.74, 1.90]+ | 1.96 [1.88, 2.06]+ |
| FCFS / Oracle | n/a | n/a | 1.32 [1.30, 1.34]+ | 1.46 [1.42, 1.49]+ | 1.79 [1.72, 1.86]+ | 2.16 [2.05, 2.26]+ | 2.33 [2.20, 2.45]+ | 2.50 [2.37, 2.64]+ | 2.56 [2.43, 2.70]+ | 2.15 [2.06, 2.25]+ | 2.42 [2.29, 2.56]+ |
| DWS / FS | n/a | n/a | 1.27 [1.25, 1.29]+ | 1.15 [1.13, 1.18]+ | 1.23 [1.19, 1.27]+ | 1.32 [1.28, 1.38]+ | 1.24 [1.19, 1.28]+ | 1.27 [1.22, 1.31]+ | 1.26 [1.23, 1.30]+ | 1.24 [1.20, 1.28]+ | 1.22 [1.17, 1.26]+ |
| MLFQ / FS | n/a | n/a | 1.11 [1.09, 1.12]+ | 1.20 [1.16, 1.23]+ | 1.44 [1.39, 1.49]+ | 1.51 [1.46, 1.56]+ | 1.58 [1.53, 1.63]+ | 1.62 [1.57, 1.67]+ | 1.72 [1.67, 1.78]+ | 1.54 [1.50, 1.59]+ | 1.60 [1.55, 1.66]+ |
| FS / Oracle | n/a | n/a | 1.09 [1.07, 1.11]+ | 1.07 [1.04, 1.09]+ | 1.07 [1.04, 1.11]+ | 1.14 [1.10, 1.18]+ | 1.21 [1.16, 1.26]+ | 1.24 [1.20, 1.29]+ | 1.25 [1.20, 1.29]+ | 1.19 [1.16, 1.22]+ | 1.23 [1.19, 1.27]+ |

(tr) W2 (BurstGPT, mean 0.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 39.56 | 37.59 | 77.24 | 114.10 | 0.183 | 0.102 | 0.208 | 3487 |
| DWS | 27.09 | 9.04 | 84.59 | 146.67 | 0.394 | 0.172 | 0.522 | 3487 |
| MLFQ | 33.67 | 14.28 | 93.67 | 148.12 | 0.334 | 0.148 | 0.461 | 3487 |
| FS | 21.84 | 6.12 | 73.88 | 136.68 | 0.483 | 0.175 | 0.591 | 3487 |
| Oracle | 18.38 | 5.54 | 64.35 | 131.82 | 0.504 | 0.185 | 0.631 | 3487 |

(tr) W1 (BurstGPT, mean 1.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 56.21 | 58.62 | 91.76 | 124.52 | 0.026 | 0.007 | 0.070 | 3488 |
| DWS | 34.89 | 10.43 | 115.64 | 175.08 | 0.307 | 0.088 | 0.496 | 3488 |
| MLFQ | 45.80 | 22.49 | 114.01 | 176.20 | 0.172 | 0.054 | 0.310 | 3488 |
| FS | 28.61 | 8.04 | 102.97 | 166.06 | 0.373 | 0.080 | 0.542 | 3488 |
| Oracle | 23.27 | 7.13 | 86.19 | 163.76 | 0.404 | 0.086 | 0.581 | 3488 |

- **Mean, P50**: FS is below every baseline at every load and on both traces, each interval excluding 1: FCFS / FS 1.21 at 0.9 C, 1.92 at 1.5 C, 2.06 at 2.0 C; DWS / FS 1.15–1.32; MLFQ / FS 1.11–1.72. FS / Oracle 1.07–1.25.
- **P90, P99**: FS's P90 and P99 are below DWS's and MLFQ's at every load; against FCFS the P90 is lower up to 1.25 C and higher from 1.5 C (92.1 against 84.1 s), the P99 higher from 1.0 C.
- **Attainment at s = 10 is low for every arm, also below capacity**: at 0.9 C FS 0.731, MLFQ 0.641, FCFS 0.562, DWS 0.521; at 1.5 C FS 0.388, DWS 0.325, MLFQ 0.243, FCFS 0.031. At s = 5 the arms are within 0.01 of each other at 1.5 C except FCFS (FS 0.086, DWS 0.091). The light run's median per block (0.084 s; LLaDA2.0-mini's is 0.197 s) is far below what a block takes in a batch of 256: the speed mode's requests finish a block in few forwards when alone. The scale s = 10 was chosen on LLaDA2.0-mini; whether this model keeps it is the user's call.
- **Throughput in overload**: FS 18.4–18.6 req/s against 16.6–17.6 for the three baselines (5–9%).

### Main runs, reasoning: L3 (the baselines in SGLang's execution; 2026-11-11)

Job l3 = 3707659 (rtx-small, v572-234, 2026-11-11 17:35–21:11, 3 h 36 min against an estimate of 3.74 h; commit 472db54; `m8/main/submit_main.sh l3`): GPU 0 LLaDA2.1-mini reasoning, LLaDA2.2-mini reasoning and LLaDA2.2-mini's light run, GPU 1 Diffusion-Gemma chat's two traces. Arms as in l2 (FCFS, DWS and MLFQ with one forward a plan and prefill-first batches; FS and the Oracle with plans of 2 and decode with prefill). Every run read, every request completed, no server error. This cell: C 42.891 req/s, capacity reference 1.010 of C; SLO reference 0.0837 s per block. Reader: `m8/main/sweep_read.py cell reasoning 21 m7/l3/run_3707659`.

SLO attainment at s = 10:

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 0.990 | 0.922 | 0.708 | 0.357 | 0.187 | 0.099 | 0.082 |
| DWS | 0.974 | 0.929 | 0.858 | 0.761 | 0.662 | 0.591 | 0.516 |
| MLFQ | 0.966 | 0.771 | 0.602 | 0.334 | 0.047 | 0.003 | 0.001 |
| FS | 1.000 | 0.999 | 0.987 | 0.935 | 0.828 | 0.702 | 0.614 |
| Oracle | 1.000 | 0.999 | 0.989 | 0.961 | 0.890 | 0.810 | 0.741 |

(h) SLO attainment at the fixed overload point (the headline number: s = 10)

| | Poisson 1.5 C, s = 10 | s = 5 | DiLaServe's | W1 (mean 1.5 C), s = 10 | s = 5 | DiLaServe's |
|---|---|---|---|---|---|---|
| FCFS | 0.187 | 0.004 | 0.020 | 0.161 | 0.003 | 0.019 |
| DWS | 0.662 | 0.165 | 0.375 | 0.585 | 0.142 | 0.341 |
| MLFQ | 0.047 | 0.000 | 0.006 | 0.042 | 0.000 | 0.008 |
| FS | 0.828 | 0.366 | 0.473 | 0.725 | 0.292 | 0.423 |
| Oracle | 0.890 | 0.401 | 0.511 | 0.817 | 0.337 | 0.493 |

Mean latency (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 5.71 | 6.92 | 8.70 | 13.73 | 19.26 | 25.67 | 27.26 |
| DWS | 6.33 | 7.62 | 10.07 | 13.88 | 18.85 | 21.89 | 25.35 |
| MLFQ | 7.24 | 11.21 | 17.81 | 22.02 | 27.90 | 33.42 | 36.05 |
| FS | 3.80 | 4.49 | 5.46 | 7.40 | 10.96 | 15.15 | 17.51 |
| Oracle | 3.82 | 4.33 | 5.38 | 6.77 | 8.93 | 11.48 | 13.70 |

P50 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 4.24 | 5.74 | 7.39 | 12.54 | 17.79 | 24.44 | 26.49 |
| DWS | 4.66 | 5.11 | 5.25 | 5.58 | 6.21 | 6.95 | 9.10 |
| MLFQ | 5.04 | 5.58 | 5.98 | 11.86 | 21.10 | 28.55 | 33.69 |
| FS | 2.78 | 3.35 | 3.94 | 4.39 | 4.73 | 5.42 | 6.16 |
| Oracle | 2.80 | 3.24 | 3.89 | 4.36 | 4.49 | 4.61 | 4.78 |

P90 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 9.2 | 10.7 | 14.0 | 21.8 | 31.6 | 42.5 | 44.8 |
| DWS | 10.9 | 14.1 | 25.8 | 43.8 | 58.6 | 62.1 | 66.1 |
| MLFQ | 11.1 | 27.4 | 46.8 | 49.2 | 53.4 | 58.5 | 59.8 |
| FS | 6.1 | 7.3 | 8.8 | 11.6 | 34.8 | 48.9 | 50.0 |
| Oracle | 6.2 | 7.0 | 8.5 | 10.5 | 22.2 | 38.3 | 45.6 |

P99 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 38.0 | 36.3 | 38.8 | 43.7 | 49.7 | 59.8 | 60.7 |
| DWS | 36.8 | 47.8 | 63.6 | 80.9 | 85.3 | 86.9 | 88.4 |
| MLFQ | 52.4 | 74.0 | 78.6 | 75.7 | 82.1 | 86.8 | 82.4 |
| FS | 26.8 | 27.1 | 40.8 | 59.9 | 69.2 | 70.7 | 70.8 |
| Oracle | 27.3 | 27.8 | 37.5 | 55.2 | 64.6 | 66.6 | 69.2 |

Throughput (req/s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 34.73 | 37.26 | 38.59 | 38.52 | 39.14 | 37.96 | 39.72 |
| DWS | 34.63 | 36.27 | 36.57 | 37.08 | 35.86 | 37.00 | 37.20 |
| MLFQ | 33.76 | 34.27 | 35.13 | 35.74 | 35.88 | 35.70 | 36.70 |
| FS | 35.48 | 38.55 | 40.10 | 39.75 | 42.54 | 41.97 | 43.10 |
| Oracle | 35.66 | 38.22 | 39.87 | 41.24 | 42.48 | 42.50 | 42.87 |

ratios of the mean (95% interval; + / - when it excludes 1)

| | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS / DWS | n/a | n/a | 0.90 [0.88, 0.93]- | 0.91 [0.88, 0.94]- | 0.86 [0.83, 0.90]- | 0.99 [0.95, 1.03] | 1.02 [0.98, 1.07] | 1.17 [1.13, 1.22]+ | 1.08 [1.04, 1.12]+ | 1.02 [0.99, 1.06] | 1.11 [1.08, 1.15]+ |
| FCFS / MLFQ | n/a | n/a | 0.79 [0.76, 0.81]- | 0.62 [0.60, 0.64]- | 0.49 [0.48, 0.51]- | 0.62 [0.61, 0.64]- | 0.69 [0.68, 0.71]- | 0.77 [0.76, 0.79]- | 0.76 [0.74, 0.77]- | 0.76 [0.75, 0.79]- | 0.78 [0.76, 0.80]- |
| FCFS / FS | n/a | n/a | 1.50 [1.46, 1.54]+ | 1.54 [1.51, 1.58]+ | 1.59 [1.55, 1.64]+ | 1.86 [1.79, 1.93]+ | 1.76 [1.68, 1.85]+ | 1.69 [1.62, 1.78]+ | 1.56 [1.50, 1.62]+ | 1.43 [1.38, 1.49]+ | 1.70 [1.63, 1.78]+ |
| FCFS / Oracle | n/a | n/a | 1.49 [1.45, 1.53]+ | 1.60 [1.57, 1.64]+ | 1.62 [1.57, 1.66]+ | 2.03 [1.96, 2.10]+ | 2.16 [2.07, 2.26]+ | 2.23 [2.14, 2.34]+ | 1.99 [1.91, 2.08]+ | 1.74 [1.68, 1.81]+ | 2.15 [2.07, 2.26]+ |
| DWS / FS | n/a | n/a | 1.67 [1.62, 1.71]+ | 1.70 [1.64, 1.75]+ | 1.85 [1.76, 1.92]+ | 1.87 [1.78, 1.98]+ | 1.72 [1.63, 1.81]+ | 1.45 [1.37, 1.51]+ | 1.45 [1.39, 1.50]+ | 1.40 [1.35, 1.45]+ | 1.53 [1.47, 1.60]+ |
| MLFQ / FS | n/a | n/a | 1.90 [1.84, 1.96]+ | 2.50 [2.42, 2.57]+ | 3.26 [3.15, 3.38]+ | 2.97 [2.87, 3.09]+ | 2.55 [2.44, 2.65]+ | 2.21 [2.12, 2.29]+ | 2.06 [1.99, 2.13]+ | 1.86 [1.81, 1.93]+ | 2.18 [2.12, 2.26]+ |
| FS / Oracle | n/a | n/a | 0.99 [0.97, 1.02] | 1.04 [1.01, 1.06]+ | 1.01 [0.99, 1.05] | 1.09 [1.06, 1.13]+ | 1.23 [1.18, 1.28]+ | 1.32 [1.27, 1.38]+ | 1.28 [1.24, 1.32]+ | 1.22 [1.18, 1.25]+ | 1.27 [1.22, 1.31]+ |

(tr) W2 (BurstGPT, mean 0.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 16.31 | 14.88 | 32.17 | 54.01 | 0.373 | 0.214 | 0.210 | 3487 |
| DWS | 15.97 | 6.51 | 45.40 | 68.81 | 0.607 | 0.253 | 0.384 | 3487 |
| MLFQ | 21.33 | 16.29 | 46.45 | 66.87 | 0.296 | 0.183 | 0.193 | 3487 |
| FS | 11.44 | 4.50 | 33.29 | 53.50 | 0.686 | 0.421 | 0.505 | 3487 |
| Oracle | 9.40 | 3.97 | 28.05 | 54.45 | 0.771 | 0.447 | 0.567 | 3487 |

(tr) W1 (BurstGPT, mean 1.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 23.35 | 23.52 | 36.77 | 56.20 | 0.161 | 0.003 | 0.019 | 3488 |
| DWS | 21.02 | 6.93 | 60.23 | 82.78 | 0.585 | 0.142 | 0.341 | 3488 |
| MLFQ | 30.01 | 24.09 | 54.48 | 79.44 | 0.042 | 0.000 | 0.008 | 3488 |
| FS | 13.76 | 5.23 | 42.24 | 67.62 | 0.725 | 0.292 | 0.423 | 3488 |
| Oracle | 10.85 | 4.61 | 34.96 | 63.74 | 0.817 | 0.337 | 0.493 | 3488 |

- **Attainment at 1.5 C, s = 10**: FS 0.828 against DWS 0.662, FCFS 0.187, MLFQ 0.047 (Oracle 0.890); on W1 0.725 against 0.585, 0.161, 0.042. FS holds 0.987 at 1.1 C and 0.935 at 1.25 C; no baseline holds 90% above 1.0 C. The scale s = 10 separates the arms on this workload, unlike on this model's chat.
- **Mean, P50**: FS is below every baseline at every load and on both traces: FCFS / FS 1.50–1.86, DWS / FS 1.45–1.87, MLFQ / FS 1.9–3.3. FS / Oracle is 1.0 up to 1.1 C and 1.23–1.32 from 1.5 C.
- **P90, P99**: FS's P90 and P99 are below DWS's and MLFQ's at every load (1.5 C: P90 34.8 against 58.6 and 53.4 s, P99 69.2 against 85.3 and 82.1 s). Against FCFS the P90 is lower up to 1.25 C and higher from 1.5 C (34.8 against 31.6 s), the P99 higher from 1.1 C.
- **Throughput in overload**: FS 42.0–43.1 req/s against 35.7–39.7 for the baselines.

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

### Mixed workload: RM1 + RM1b (current)

**RM1 + RM1b** (jobs 3687265 and 3691008, code `f502990` with MX1's inputs (C 5.513); RM1 as in LLaDA2.0-mini's block: GPU 0 W2 with the capacity reference `_x21CCo0a`, GPU 1 Poisson. RM1b ran 2026-11-07 13:13 to 17:28 CST (4:15 of 10:13, v573-214): `m8/rerun/submit_rm1b.sh` with the lanes of `m8/rerun/rm1b_lanes.py` (each entry as RM1 ran it, tags `_x` → `_y`), DWS without the refresh at block boundaries; reader `sched_read.py mix --tagx y` -> `m8/rerun/rm1b_read.txt`). RM1 finished W2 and FCFS, SPF and FS at Poisson; RM1b ran Poisson's DWS and MLFQ with FS again on its GPU 0, so DWS / FS and MLFQ / FS there are RM1b's and the other ratios RM1's. **These replace J5 as LLaDA2.1-mini's mixed results** (both rules: (v1) holds).
- (v1) Every request completed with no server error, in both jobs.
- (v2) `_x21CCo0a` (GPU 0): 5.487 req/s = 0.995 × C.
- Policy / FS of the mean (of the P90 in parentheses); every interval of the mean above 1:

  | schedule | FCFS / FS | SPF / FS | DWS / FS | MLFQ / FS |
  |---|---|---|---|---|
  | W2 (setting 3) | **11.521** [10.883, 12.208] (4.723) | 3.841 (3.458) | 4.601 (3.129) | 12.068 (4.940) |
  | Poisson 1.5 C (setting 4) | **11.294** [10.723, 11.924] (4.597) | 3.238 (2.695) | 4.802 (3.036), RM1b | 11.902 (4.799), RM1b |
  | Poisson 2.0 C (setting 5) | **9.542** [9.124, 10.002] (4.306) | 2.764 (2.363) | 3.653 (2.619), RM1b | 9.352 (4.288), RM1b |

- RM1b's FS repeats RM1's: 125.7 s against 129.4 s (0.972×) at 1.5 C, 174.4 s against 174.0 s (1.002×) at 2.0 C.
- Against J5b: FS's mean is 0.99–1.01× J5b's (W2 80.6 s), the baselines' 2.07–7.24× (FCFS 4.61–7.07×; W2 928.5 s). J5 had FCFS / FS 1.694, 2.100 and 2.214.
- FCFS and MLFQ complete 0.25–0.30 C, SPF 0.34–0.45 C, DWS 0.34–0.41 C, FS 0.50 C on W2 and 0.71–0.74 C at Poisson. On W2 FCFS's plans carry 10.0 rows while 120.9 requests are resident and prefill 13.1k prompt tokens per GPU second; FS's 71.4 rows and 29.1k.
- Mean latency per class, FCFS → FS (W2 / 1.5 C / 2.0 C, RM1): short 926 → 31 s, 1,438 → 38 s, 1,634 → 52 s; long contexts 933 → 106 s, 1,482 → 177 s, 1,682 → 248 s; long outputs 922 → 228 s, 1,486 → 379 s, 1,687 → 455 s. SPF serves the short requests in 15–22 s and the long contexts in 666–1,015 s; DWS's long outputs wait 921 s (W2) and 1,479–1,531 s (Poisson).
- SLO attainment at s = 5 (reference `21`), W2 / 1.5 C / 2.0 C (%): FCFS 0.0 / 0.0 / 0.0, SPF 9.5 / 0.0 / 0.0, FS 18.8 / 10.9 / 10.6 (RM1b's FS 11.0 / 10.5), DWS 8.4 / 8.7 / 10.4, MLFQ 0.0 / 0.0 / 0.0.
- Accuracy, FCFS against FS on the same requests (W2 / 1.5 C / 2.0 C): GSM8K 0.929 / 0.934, 0.937 / 0.925, 0.927 / 0.935; LongBench FS − FCFS −0.42, +0.48, +0.18; the length score +0.33, +1.67, −0.08; no test at p < 0.05. BigCodeBench not graded.
- The formula's w: 0.76 (W2), 0.81 (Poisson, in both jobs).

## LLaDA2.2-mini

Inputs: short workload `m8/short/llada22_c2kfv` (C 22.160); mix `m8/mix/llada22_mix_fi8` (C 7.101; RM1b's reference 0.978 × C).

### Main runs, chat: L2 (the baselines in SGLang's execution; 2026-11-11)

Job l2 = 3707210 (rtx-small, v572-234, 2026-11-11 13:44–17:35, 3 h 50 min against an estimate of 3.71 h; commit 472db54; `m8/main/submit_main.sh l2`): LLaDA2.2-mini chat on GPU 0, C 17.201 req/s. A capacity reference (1.011 of C, inside rule (v2)), then one server per arm, the two traces and the seven loads from 0.9 C: FCFS, DWS (the paper's predictor's table, aging 0.1 / 30 s) and MLFQ with one forward a plan and prefill-first batches, FS and the Oracle with plans of 2 and decode with prefill. Every run read, every request completed, no server error. The model's SLO reference (0.1106 s per block of 32) is l3's light run. Reader: `m8/main/sweep_read.py cell chat 22 m7/l2/run_3707210`.

SLO attainment at s = 10:

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 0.407 | 0.152 | 0.089 | 0.054 | 0.036 | 0.026 | 0.020 |
| DWS | 0.471 | 0.369 | 0.355 | 0.333 | 0.310 | 0.291 | 0.271 |
| MLFQ | 0.484 | 0.387 | 0.349 | 0.312 | 0.198 | 0.149 | 0.114 |
| FS | 0.641 | 0.417 | 0.392 | 0.386 | 0.355 | 0.338 | 0.317 |
| Oracle | 0.690 | 0.450 | 0.410 | 0.391 | 0.375 | 0.355 | 0.351 |

(h) SLO attainment at the fixed overload point (the headline number: s = 10)

| | Poisson 1.5 C, s = 10 | s = 5 | DiLaServe's | W1 (mean 1.5 C), s = 10 | s = 5 | DiLaServe's |
|---|---|---|---|---|---|---|
| FCFS | 0.036 | 0.010 | 0.071 | 0.034 | 0.008 | 0.077 |
| DWS | 0.310 | 0.120 | 0.529 | 0.298 | 0.122 | 0.506 |
| MLFQ | 0.198 | 0.078 | 0.436 | 0.153 | 0.066 | 0.329 |
| FS | 0.355 | 0.125 | 0.584 | 0.333 | 0.121 | 0.566 |
| Oracle | 0.375 | 0.130 | 0.612 | 0.367 | 0.129 | 0.601 |

Mean latency (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 15.75 | 25.98 | 35.38 | 47.75 | 63.58 | 75.01 | 83.70 |
| DWS | 15.40 | 19.81 | 24.33 | 30.72 | 39.30 | 45.73 | 51.92 |
| MLFQ | 15.38 | 24.26 | 32.86 | 39.52 | 54.33 | 64.83 | 74.48 |
| FS | 12.71 | 17.43 | 20.44 | 25.18 | 31.73 | 36.32 | 41.12 |
| Oracle | 12.15 | 15.98 | 18.59 | 21.50 | 27.17 | 30.70 | 33.71 |

P50 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 9.21 | 21.61 | 33.95 | 47.46 | 63.54 | 76.52 | 85.27 |
| DWS | 8.73 | 10.27 | 10.87 | 11.74 | 12.70 | 14.15 | 16.01 |
| MLFQ | 8.56 | 9.40 | 10.05 | 9.71 | 27.33 | 47.53 | 60.43 |
| FS | 7.12 | 9.23 | 9.33 | 9.45 | 9.73 | 10.18 | 11.27 |
| Oracle | 6.91 | 8.91 | 9.23 | 9.13 | 9.54 | 9.39 | 9.56 |

P90 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 39.4 | 52.1 | 65.4 | 82.7 | 106.7 | 124.0 | 137.6 |
| DWS | 38.6 | 49.5 | 65.7 | 96.8 | 132.7 | 147.0 | 158.5 |
| MLFQ | 38.7 | 79.7 | 128.4 | 133.8 | 154.1 | 169.5 | 182.2 |
| FS | 32.1 | 43.1 | 49.1 | 65.0 | 113.6 | 134.0 | 145.0 |
| Oracle | 30.3 | 38.9 | 42.0 | 45.8 | 86.2 | 119.4 | 130.2 |

P99 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 80.4 | 91.2 | 103.5 | 117.0 | 139.0 | 151.5 | 166.4 |
| DWS | 82.1 | 134.5 | 173.0 | 196.0 | 214.9 | 223.8 | 229.5 |
| MLFQ | 89.5 | 182.8 | 211.1 | 217.0 | 223.4 | 225.3 | 234.2 |
| FS | 65.9 | 111.1 | 171.5 | 198.0 | 209.6 | 215.6 | 217.4 |
| Oracle | 62.6 | 96.6 | 166.6 | 192.7 | 207.4 | 211.7 | 212.1 |

Throughput (req/s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 13.92 | 14.07 | 14.20 | 14.24 | 14.33 | 14.41 | 14.37 |
| DWS | 13.83 | 14.09 | 14.14 | 14.20 | 14.25 | 14.33 | 14.28 |
| MLFQ | 13.84 | 14.23 | 14.25 | 14.39 | 14.40 | 14.37 | 14.23 |
| FS | 14.07 | 14.55 | 14.79 | 14.86 | 14.99 | 15.04 | 15.00 |
| Oracle | 14.18 | 14.66 | 14.88 | 15.22 | 15.16 | 15.21 | 15.41 |

ratios of the mean (95% interval; + / - when it excludes 1)

| | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS / DWS | n/a | n/a | 1.02 [1.01, 1.04]+ | 1.31 [1.27, 1.35]+ | 1.45 [1.40, 1.51]+ | 1.55 [1.50, 1.62]+ | 1.62 [1.56, 1.69]+ | 1.64 [1.58, 1.70]+ | 1.61 [1.55, 1.67]+ | 1.48 [1.42, 1.53]+ | 1.58 [1.51, 1.63]+ |
| FCFS / MLFQ | n/a | n/a | 1.02 [1.01, 1.04]+ | 1.07 [1.03, 1.11]+ | 1.08 [1.03, 1.12]+ | 1.21 [1.16, 1.25]+ | 1.17 [1.13, 1.21]+ | 1.16 [1.13, 1.19]+ | 1.12 [1.10, 1.15]+ | 1.16 [1.12, 1.20]+ | 1.17 [1.13, 1.21]+ |
| FCFS / FS | n/a | n/a | 1.24 [1.22, 1.26]+ | 1.49 [1.45, 1.53]+ | 1.73 [1.67, 1.80]+ | 1.90 [1.81, 1.99]+ | 2.00 [1.91, 2.10]+ | 2.07 [1.98, 2.16]+ | 2.04 [1.95, 2.13]+ | 1.87 [1.80, 1.96]+ | 1.95 [1.88, 2.05]+ |
| FCFS / Oracle | n/a | n/a | 1.30 [1.28, 1.31]+ | 1.63 [1.59, 1.66]+ | 1.90 [1.83, 1.98]+ | 2.22 [2.12, 2.32]+ | 2.34 [2.22, 2.45]+ | 2.44 [2.32, 2.56]+ | 2.48 [2.36, 2.61]+ | 2.15 [2.04, 2.26]+ | 2.35 [2.23, 2.48]+ |
| DWS / FS | n/a | n/a | 1.21 [1.20, 1.23]+ | 1.14 [1.11, 1.17]+ | 1.19 [1.15, 1.24]+ | 1.22 [1.17, 1.27]+ | 1.24 [1.20, 1.29]+ | 1.26 [1.22, 1.30]+ | 1.26 [1.22, 1.30]+ | 1.27 [1.23, 1.31]+ | 1.24 [1.20, 1.28]+ |
| MLFQ / FS | n/a | n/a | 1.21 [1.19, 1.23]+ | 1.39 [1.35, 1.44]+ | 1.61 [1.55, 1.67]+ | 1.57 [1.51, 1.62]+ | 1.71 [1.66, 1.77]+ | 1.79 [1.73, 1.84]+ | 1.81 [1.75, 1.87]+ | 1.62 [1.58, 1.67]+ | 1.67 [1.62, 1.72]+ |
| FS / Oracle | n/a | n/a | 1.05 [1.03, 1.06]+ | 1.09 [1.07, 1.11]+ | 1.10 [1.07, 1.13]+ | 1.17 [1.12, 1.21]+ | 1.17 [1.12, 1.21]+ | 1.18 [1.14, 1.23]+ | 1.22 [1.18, 1.26]+ | 1.15 [1.12, 1.18]+ | 1.20 [1.16, 1.24]+ |

(tr) W2 (BurstGPT, mean 0.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 50.56 | 48.64 | 97.39 | 140.86 | 0.173 | 0.098 | 0.209 | 3487 |
| DWS | 34.26 | 12.68 | 106.56 | 177.25 | 0.375 | 0.180 | 0.526 | 3487 |
| MLFQ | 43.76 | 22.32 | 138.37 | 181.11 | 0.298 | 0.158 | 0.445 | 3487 |
| FS | 27.03 | 8.20 | 93.35 | 166.93 | 0.451 | 0.205 | 0.615 | 3487 |
| Oracle | 23.54 | 7.49 | 79.70 | 168.52 | 0.465 | 0.213 | 0.652 | 3487 |

(tr) W1 (BurstGPT, mean 1.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 69.93 | 73.72 | 113.10 | 147.22 | 0.034 | 0.008 | 0.077 | 3488 |
| DWS | 44.33 | 14.42 | 142.78 | 217.11 | 0.298 | 0.122 | 0.506 | 3488 |
| MLFQ | 59.75 | 34.71 | 162.50 | 217.27 | 0.153 | 0.066 | 0.329 | 3488 |
| FS | 35.78 | 10.61 | 127.94 | 207.42 | 0.333 | 0.121 | 0.566 | 3488 |
| Oracle | 29.82 | 9.39 | 111.11 | 201.60 | 0.367 | 0.129 | 0.601 | 3488 |

- **Mean, P50**: FS is below every baseline at every load and on both traces: FCFS / FS 1.24 at 0.9 C, 2.00 at 1.5 C, 2.04 at 2.0 C; DWS / FS 1.14–1.27; MLFQ / FS 1.21–1.81. FS / Oracle 1.05–1.22.
- **P90, P99**: FS's P90 is below DWS's and MLFQ's at every load; its P99 is below both at every load but 1.25 C against DWS (198.0 against 196.0 s). Against FCFS the P90 is lower up to 1.25 C and higher from 1.5 C.
- **Attainment at s = 10 is low for every arm, as on LLaDA2.1-mini's chat**: at 0.9 C FS 0.641, MLFQ 0.484, DWS 0.471, FCFS 0.407; at 1.5 C FS 0.355, DWS 0.310, MLFQ 0.198, FCFS 0.036 (Oracle 0.375). The same reference gives 0.81 for FS at 1.5 C on reasoning: the chat requests' latency per block is the long one, not the reference.
- **Throughput in overload**: FS 14.8–15.0 req/s against 14.1–14.4 for the three baselines (4–5%).

### Main runs, reasoning: L3 (the baselines in SGLang's execution; 2026-11-11)

Job l3 = 3707659 (rtx-small, v572-234, 2026-11-11 17:35–21:11, 3 h 36 min against an estimate of 3.74 h; commit 472db54; `m8/main/submit_main.sh l3`): GPU 0 LLaDA2.1-mini reasoning, LLaDA2.2-mini reasoning and LLaDA2.2-mini's light run, GPU 1 Diffusion-Gemma chat's two traces. Arms as in l2 (FCFS, DWS and MLFQ with one forward a plan and prefill-first batches; FS and the Oracle with plans of 2 and decode with prefill). Every run read, every request completed, no server error. This cell: C 38.876 req/s, capacity reference 1.002 of C. The model's SLO reference is this job's light run (300 of 300 completed): 0.1106 s per block of 32, written to `m8/main/slo_ref_main.json` as `22_b32`. Reader: `m8/main/sweep_read.py cell reasoning 22 m7/l3/run_3707659`.

SLO attainment at s = 10:

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 0.991 | 0.953 | 0.795 | 0.347 | 0.162 | 0.104 | 0.071 |
| DWS | 0.969 | 0.921 | 0.873 | 0.793 | 0.678 | 0.593 | 0.524 |
| MLFQ | 0.939 | 0.598 | 0.472 | 0.238 | 0.034 | 0.007 | 0.004 |
| FS | 1.000 | 1.000 | 0.988 | 0.944 | 0.809 | 0.700 | 0.604 |
| Oracle | 1.000 | 1.000 | 0.993 | 0.964 | 0.883 | 0.806 | 0.739 |

(h) SLO attainment at the fixed overload point (the headline number: s = 10)

| | Poisson 1.5 C, s = 10 | s = 5 | DiLaServe's | W1 (mean 1.5 C), s = 10 | s = 5 | DiLaServe's |
|---|---|---|---|---|---|---|
| FCFS | 0.162 | 0.002 | 0.017 | 0.142 | 0.002 | 0.012 |
| DWS | 0.678 | 0.251 | 0.422 | 0.594 | 0.203 | 0.385 |
| MLFQ | 0.034 | 0.000 | 0.005 | 0.037 | 0.000 | 0.004 |
| FS | 0.809 | 0.452 | 0.510 | 0.737 | 0.400 | 0.481 |
| Oracle | 0.883 | 0.544 | 0.583 | 0.819 | 0.519 | 0.578 |

Mean latency (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 6.46 | 7.89 | 9.48 | 16.02 | 24.01 | 28.64 | 32.60 |
| DWS | 7.46 | 9.13 | 11.26 | 14.69 | 20.14 | 23.86 | 26.93 |
| MLFQ | 8.70 | 17.41 | 22.68 | 28.49 | 35.39 | 40.79 | 44.22 |
| FS | 3.98 | 4.78 | 6.12 | 7.93 | 12.98 | 16.89 | 19.94 |
| Oracle | 3.89 | 4.66 | 5.54 | 7.10 | 10.22 | 13.11 | 15.61 |

P50 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 5.21 | 6.73 | 8.42 | 14.89 | 23.54 | 28.10 | 31.94 |
| DWS | 5.85 | 6.04 | 6.18 | 6.37 | 6.95 | 7.97 | 10.46 |
| MLFQ | 6.25 | 7.02 | 9.87 | 19.75 | 31.90 | 40.87 | 46.77 |
| FS | 3.19 | 3.76 | 4.74 | 5.18 | 5.71 | 6.45 | 7.42 |
| Oracle | 3.07 | 3.66 | 4.36 | 5.03 | 5.16 | 5.26 | 5.42 |

P90 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 10.4 | 12.1 | 14.9 | 24.8 | 37.6 | 45.3 | 52.0 |
| DWS | 12.6 | 15.6 | 24.0 | 46.0 | 62.3 | 66.6 | 70.4 |
| MLFQ | 14.1 | 42.6 | 49.5 | 53.6 | 59.4 | 64.9 | 68.5 |
| FS | 6.5 | 7.9 | 9.9 | 12.5 | 41.8 | 52.0 | 55.7 |
| Oracle | 6.3 | 7.3 | 8.9 | 11.1 | 26.1 | 44.6 | 50.3 |

P99 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 32.4 | 33.5 | 36.9 | 42.9 | 51.8 | 55.5 | 63.1 |
| DWS | 39.0 | 60.5 | 78.8 | 85.7 | 90.3 | 91.6 | 94.2 |
| MLFQ | 62.5 | 83.3 | 77.1 | 86.1 | 89.6 | 94.8 | 92.8 |
| FS | 19.2 | 21.7 | 35.1 | 57.8 | 76.4 | 77.1 | 80.2 |
| Oracle | 20.7 | 24.6 | 30.9 | 51.5 | 71.7 | 72.8 | 74.3 |

Throughput (req/s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 32.00 | 33.84 | 34.56 | 34.77 | 34.77 | 35.45 | 35.01 |
| DWS | 31.57 | 32.53 | 33.59 | 33.77 | 33.73 | 33.92 | 34.09 |
| MLFQ | 30.85 | 31.10 | 31.85 | 32.00 | 31.94 | 32.16 | 32.49 |
| FS | 33.13 | 35.24 | 36.73 | 38.50 | 38.50 | 38.63 | 38.42 |
| Oracle | 32.52 | 35.05 | 37.35 | 37.78 | 38.31 | 38.71 | 39.10 |

ratios of the mean (95% interval; + / - when it excludes 1)

| | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS / DWS | n/a | n/a | 0.87 [0.85, 0.88]- | 0.86 [0.84, 0.89]- | 0.84 [0.81, 0.88]- | 1.09 [1.05, 1.14]+ | 1.19 [1.15, 1.24]+ | 1.20 [1.16, 1.24]+ | 1.21 [1.17, 1.25]+ | 1.10 [1.07, 1.14]+ | 1.17 [1.13, 1.22]+ |
| FCFS / MLFQ | n/a | n/a | 0.74 [0.72, 0.76]- | 0.45 [0.44, 0.47]- | 0.42 [0.41, 0.43]- | 0.56 [0.55, 0.58]- | 0.68 [0.67, 0.69]- | 0.70 [0.69, 0.71]- | 0.74 [0.73, 0.75]- | 0.71 [0.69, 0.72]- | 0.72 [0.70, 0.73]- |
| FCFS / FS | n/a | n/a | 1.62 [1.58, 1.67]+ | 1.65 [1.62, 1.69]+ | 1.55 [1.51, 1.58]+ | 2.02 [1.95, 2.11]+ | 1.85 [1.77, 1.94]+ | 1.70 [1.63, 1.77]+ | 1.63 [1.58, 1.70]+ | 1.53 [1.48, 1.60]+ | 1.75 [1.68, 1.83]+ |
| FCFS / Oracle | n/a | n/a | 1.66 [1.62, 1.71]+ | 1.69 [1.66, 1.74]+ | 1.71 [1.68, 1.75]+ | 2.26 [2.19, 2.34]+ | 2.35 [2.25, 2.47]+ | 2.18 [2.09, 2.29]+ | 2.09 [2.01, 2.19]+ | 1.83 [1.76, 1.91]+ | 2.22 [2.13, 2.33]+ |
| DWS / FS | n/a | n/a | 1.88 [1.83, 1.92]+ | 1.91 [1.85, 1.98]+ | 1.84 [1.77, 1.92]+ | 1.85 [1.77, 1.93]+ | 1.55 [1.49, 1.62]+ | 1.41 [1.37, 1.46]+ | 1.35 [1.31, 1.39]+ | 1.39 [1.35, 1.43]+ | 1.50 [1.45, 1.55]+ |
| MLFQ / FS | n/a | n/a | 2.19 [2.12, 2.24]+ | 3.65 [3.54, 3.75]+ | 3.71 [3.59, 3.82]+ | 3.59 [3.47, 3.73]+ | 2.73 [2.63, 2.84]+ | 2.42 [2.34, 2.50]+ | 2.22 [2.15, 2.28]+ | 2.16 [2.10, 2.24]+ | 2.44 [2.36, 2.53]+ |
| FS / Oracle | n/a | n/a | 1.02 [1.00, 1.05]+ | 1.02 [1.00, 1.05]+ | 1.10 [1.08, 1.13]+ | 1.12 [1.08, 1.15]+ | 1.27 [1.22, 1.32]+ | 1.29 [1.24, 1.34]+ | 1.28 [1.24, 1.32]+ | 1.20 [1.16, 1.23]+ | 1.27 [1.22, 1.32]+ |

(tr) W2 (BurstGPT, mean 0.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 19.34 | 18.38 | 37.01 | 57.36 | 0.355 | 0.189 | 0.198 | 3487 |
| DWS | 17.60 | 7.60 | 49.05 | 71.88 | 0.615 | 0.310 | 0.415 | 3487 |
| MLFQ | 27.36 | 21.21 | 53.94 | 76.57 | 0.261 | 0.168 | 0.178 | 3487 |
| FS | 12.66 | 4.91 | 37.21 | 58.52 | 0.708 | 0.490 | 0.557 | 3487 |
| Oracle | 10.56 | 4.41 | 32.86 | 55.66 | 0.778 | 0.547 | 0.621 | 3487 |

(tr) W1 (BurstGPT, mean 1.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 27.03 | 27.61 | 41.37 | 56.51 | 0.142 | 0.002 | 0.012 | 3488 |
| DWS | 23.18 | 8.16 | 65.50 | 90.79 | 0.594 | 0.203 | 0.385 | 3488 |
| MLFQ | 37.70 | 34.27 | 62.46 | 86.64 | 0.037 | 0.000 | 0.004 | 3488 |
| FS | 15.45 | 6.08 | 48.51 | 73.20 | 0.737 | 0.400 | 0.481 | 3488 |
| Oracle | 12.19 | 5.12 | 39.81 | 70.75 | 0.819 | 0.519 | 0.578 | 3488 |

- **Attainment at 1.5 C, s = 10**: FS 0.809 against DWS 0.678, FCFS 0.162, MLFQ 0.034 (Oracle 0.883); on W1 0.737 against 0.594, 0.142, 0.037.
- **Mean, P50**: FS is below every baseline at every load and on both traces: FCFS / FS 1.55–2.02, DWS / FS 1.35–1.91, MLFQ / FS 2.2–3.7. FS / Oracle 1.02 at 0.9–1.0 C, 1.27–1.29 from 1.5 C.
- **P90, P99**: FS's P90 and P99 are below DWS's and MLFQ's at every load (1.5 C: P90 41.8 against 62.3 and 59.4 s, P99 76.4 against 90.3 and 89.6 s). Against FCFS the P90 is higher from 1.5 C (41.8 against 37.6 s), the P99 higher from 1.25 C.
- **Throughput in overload**: FS 38.4–38.6 req/s against 31.9–35.5 for the baselines.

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

### Mixed workload: RM1 + RM1b (current)

**RM1 + RM1b** (jobs 3687265 and 3691008, code `f502990` with MX1's inputs (C 7.101); as LLaDA2.1-mini's block). RM1 did not reach W2 (its GPU 1 part) and stopped in MLFQ's Poisson 2.0 C (GPU 0); RM1b ran the capacity reference `_y22CCo0a` and all of W2 on its GPU 1, then Poisson's MLFQ with FS again. W2's ratios and MLFQ / FS at Poisson are RM1b's, the other Poisson ratios RM1's. **These replace J5 as LLaDA2.2-mini's mixed results** ((v1) holds in both).
- (v1) Every request completed with no server error in every entry used; RM1's unfinished MLFQ at 2.0 C is not used.
- (v2) `_y22CCo0a` (RM1b, GPU 1): 6.942 req/s = 0.978 × C (J5b had measured 1.033 × C on `9b5b5eb`).
- Policy / FS of the mean (of the P90 in parentheses); every interval of the mean above 1:

  | schedule | FCFS / FS | SPF / FS | DWS / FS | MLFQ / FS |
  |---|---|---|---|---|
  | W2 (setting 3), RM1b | **11.429** [10.765, 12.143] (4.672) | 3.428 (3.519) | 5.019 (3.502) | 11.411 (4.721) |
  | Poisson 1.5 C (setting 4) | **11.510** [10.877, 12.200] (4.338) | 3.255 (2.523) | 5.631 (2.995) | 11.428 (4.316), RM1b |
  | Poisson 2.0 C (setting 5) | **8.412** [8.029, 8.813] (3.546) | 2.393 (1.983) | 4.079 (2.370) | 8.301 (3.551), RM1b |

- RM1b's FS at Poisson: 80.3 s against RM1's 77.6 s (1.035×) at 1.5 C, 118.7 s against 115.6 s (1.027×) at 2.0 C.
- Against J5b: FS's mean is 0.95–1.02× J5b's (W2 48.4 s), the baselines' 1.98–5.55× (FCFS 3.49–5.55×; W2 552.7 s). J5 had FCFS / FS 2.365, 2.853 and 2.700.
- FCFS and MLFQ complete 0.32–0.36 C, SPF 0.42–0.58 C, DWS 0.41–0.52 C, FS 0.50 C on W2 and 0.92–0.93 C at Poisson. FCFS's plans carry 9.7 (W2) and 10.0 rows (Poisson) while 120.7 and 125.9 requests are resident, and prefill 21.1k and 21.7k prompt tokens per GPU second; FS's carry 44.9 and 73.9 rows and prefill 41.8k and 55.8k.
- Mean latency per class, FCFS → FS (W2 / 1.5 C / 2.0 C): short 551 → 12 s, 879 → 11 s, 956 → 16 s; long contexts 556 → 85 s, 906 → 150 s, 985 → 218 s; long outputs 551 → 63 s, 909 → 56 s, 987 → 112 s. SPF serves the short requests in 7–10 s and the long contexts in 358–589 s; DWS's long outputs wait 623–1,077 s.
- SLO attainment at s = 5 (reference `22`), W2 / 1.5 C / 2.0 C (%): FCFS 0.0 / 0.0 / 0.0, SPF 15.6 / 1.6 / 0.3, FS 21.5 / 10.9 / 8.1, DWS 9.8 / 9.7 / 11.3, MLFQ 0.0 / 0.0 / 0.0.
- Accuracy, FCFS against FS on the same requests (W2 / 1.5 C / 2.0 C): GSM8K 0.913 / 0.931, 0.918 / 0.920, 0.924 / 0.922; LongBench FS − FCFS −0.47, +0.24, +0.58; the length score −0.83, +0.28, −0.66; no test at p < 0.05. Long outputs at the cap, FCFS / FS: 24 / 16 of 317, 40 / 36 and 36 / 29 of 467. BigCodeBench not graded.
- The formula's w: 0.72 (W2, RM1b), 0.64 (Poisson; RM1b's FS 0.65).

### Residency: JX1

**JX1, residency on the rerun engine** (job 3679727, GPU 1; as LLaDA2.0-mini's JX1 block, inputs `m8/short/llada22_c2kfv`, order 0). **The paper's residency ablation** ((v1)–(v3) hold; at most 1 request per run with hidden tokens).
- FS at R = 1,024 / arm at R = 128 of the mean, W2 / Poisson 1.5 C (P99): FCFS 0.495 / 0.457 (1.354 / 1.426), A 0.773 / 0.762 (0.974 / 1.006), + mask vector 0.780 / 0.737 (0.992 / 1.008), FS 0.760 / 0.730 (0.986 / 0.969). FS at R = 1,024: 14.56 / 9.57 s.
- (a2) holds: FS(R 128) / FS(R 1,024) of the mean 1.317 / 1.370. At R = 128, FS is 1.7 / 4.2% slower than A; at R = 1,024, JH2's ladder (order 0) has FS 1.05× faster than A in the geometric mean.

## Diffusion-Gemma 26B-A4B

Inputs: short workload `m8/short/gemma_c2k_fi8` (GS1 on `9b5b5eb`, C 6.059); SLO reference `g_f502990` 0.2805 s (RS3b's light load on `f502990`, the larger of it and GS1's `gf` 0.2774 s; user, 2026-11-07); mix `m8/mix/gemma_mix` (MG1b on `9b5b5eb`, C 2.451; no capacity reference on `f502990` yet).

### Main runs, chat and reasoning: L3 + G1 (the baselines in SGLang's execution; 2026-11-11/12)

Jobs l3 = 3707659 (GPU 1: chat's two traces; 2026-11-11 17:35–21:11, v572-234) and g1 = 3710119 (GPU 0: chat's seven loads; GPU 1: reasoning's traces and loads, the light run; 2026-11-12 04:03–07:31, 3 h 28 min against an estimate of 3.76 h, v572-233), commit 472db54. B_f 32; R 128 for MLFQ, FS and the Oracle, 32 for FCFS and DWS; FCFS, DWS (the paper's predictor's table, aging 0.1 / 30 s) and MLFQ with one forward a plan and prefill-first batches, FS and the Oracle with plans of 2 and decode with prefill. Every run read, every request completed, no server error. Capacity references: chat 1.018 (loads) and 1.025 (traces) of C 4.747; reasoning 1.044 of C 8.804, outside rule (v2): its loads are 0.86–1.92 of this GPU's capacity. SLO reference: the light run's median is 0.2527 s per block of 256 (300 of 300), below the earlier 0.2805, and the larger is kept as before (`g_main` in `m8/main/slo_ref_main.json`). Readers: `m8/main/sweep_read.py cell chat g m7/l3/run_3707659 m7/g1/run_3710119`, `cell reasoning g m7/g1/run_3710119`.

**Chat** (the traces' arms ran on another GPU and day than the loads' arms):

SLO attainment at s = 10:

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 0.435 | 0.045 | 0.023 | 0.005 | 0.000 | 0.000 | 0.000 |
| DWS | 0.557 | 0.400 | 0.351 | 0.356 | 0.342 | 0.319 | 0.306 |
| MLFQ | 0.363 | 0.053 | 0.017 | 0.003 | 0.000 | 0.000 | 0.000 |
| FS | 0.553 | 0.384 | 0.373 | 0.293 | 0.275 | 0.267 | 0.256 |
| Oracle | 0.541 | 0.404 | 0.388 | 0.356 | 0.328 | 0.324 | 0.317 |

(h) SLO attainment at the fixed overload point (the headline number: s = 10)

| | Poisson 1.5 C, s = 10 | s = 5 | DiLaServe's | W1 (mean 1.5 C), s = 10 | s = 5 | DiLaServe's |
|---|---|---|---|---|---|---|
| FCFS | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| DWS | 0.342 | 0.107 | 0.347 | 0.298 | 0.105 | 0.319 |
| MLFQ | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| FS | 0.275 | 0.038 | 0.330 | 0.259 | 0.031 | 0.312 |
| Oracle | 0.328 | 0.040 | 0.370 | 0.330 | 0.047 | 0.378 |

Mean latency (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 7.47 | 15.02 | 26.04 | 39.85 | 57.61 | 70.45 | 78.14 |
| DWS | 6.96 | 10.60 | 16.82 | 24.92 | 32.74 | 41.48 | 48.59 |
| MLFQ | 9.24 | 19.30 | 31.18 | 44.90 | 61.45 | 73.73 | 82.93 |
| FS | 6.97 | 11.21 | 17.08 | 25.80 | 34.54 | 42.83 | 49.44 |
| Oracle | 7.11 | 10.45 | 13.81 | 20.25 | 27.19 | 31.93 | 37.61 |

P50 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 6.37 | 14.60 | 25.55 | 39.83 | 57.24 | 70.22 | 77.51 |
| DWS | 5.54 | 6.65 | 7.31 | 7.95 | 8.31 | 9.20 | 10.17 |
| MLFQ | 6.43 | 10.31 | 22.30 | 36.14 | 53.55 | 67.67 | 77.25 |
| FS | 5.51 | 6.87 | 7.25 | 8.32 | 9.01 | 9.99 | 11.96 |
| Oracle | 5.66 | 6.53 | 6.60 | 6.75 | 6.92 | 6.97 | 6.99 |

P90 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 15.0 | 23.6 | 40.8 | 63.2 | 92.4 | 114.9 | 129.3 |
| DWS | 14.3 | 20.0 | 45.6 | 87.4 | 109.7 | 130.0 | 143.6 |
| MLFQ | 15.9 | 20.1 | 35.7 | 60.1 | 88.4 | 111.2 | 131.1 |
| FS | 14.4 | 19.6 | 33.6 | 89.4 | 122.4 | 138.2 | 148.2 |
| Oracle | 14.1 | 17.1 | 20.3 | 59.6 | 109.8 | 129.6 | 140.6 |

P99 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 24.7 | 35.3 | 50.9 | 72.6 | 101.8 | 123.4 | 138.9 |
| DWS | 25.9 | 95.2 | 138.7 | 170.2 | 181.9 | 191.0 | 207.3 |
| MLFQ | 59.8 | 201.4 | 201.4 | 210.1 | 218.5 | 222.8 | 225.4 |
| FS | 25.5 | 96.1 | 191.7 | 202.0 | 210.1 | 215.8 | 220.5 |
| Oracle | 32.1 | 118.1 | 174.0 | 193.8 | 201.7 | 204.1 | 212.2 |

Throughput (req/s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 4.27 | 4.51 | 4.53 | 4.55 | 4.55 | 4.55 | 4.56 |
| DWS | 4.28 | 4.49 | 4.48 | 4.51 | 4.59 | 4.56 | 4.49 |
| MLFQ | 4.28 | 4.46 | 4.43 | 4.40 | 4.48 | 4.44 | 4.44 |
| FS | 4.27 | 4.48 | 4.56 | 4.56 | 4.60 | 4.59 | 4.58 |
| Oracle | 4.28 | 4.49 | 4.56 | 4.55 | 4.60 | 4.61 | 4.60 |

ratios of the mean (95% interval; + / - when it excludes 1)

| | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS / DWS | n/a | n/a | 1.07 [1.05, 1.10]+ | 1.42 [1.30, 1.53]+ | 1.55 [1.41, 1.70]+ | 1.60 [1.46, 1.77]+ | 1.76 [1.61, 1.93]+ | 1.70 [1.57, 1.85]+ | 1.61 [1.49, 1.73]+ | 1.59 [1.53, 1.66]+ | 1.61 [1.55, 1.67]+ |
| FCFS / MLFQ | n/a | n/a | 0.81 [0.78, 0.84]- | 0.78 [0.71, 0.84]- | 0.84 [0.78, 0.88]- | 0.89 [0.85, 0.92]- | 0.94 [0.91, 0.97]- | 0.96 [0.93, 0.98]- | 0.94 [0.92, 0.96]- | 0.92 [0.90, 0.93]- | 0.93 [0.92, 0.94]- |
| FCFS / FS | n/a | n/a | 1.07 [1.05, 1.10]+ | 1.34 [1.23, 1.46]+ | 1.52 [1.37, 1.72]+ | 1.54 [1.41, 1.73]+ | 1.67 [1.53, 1.83]+ | 1.64 [1.50, 1.79]+ | 1.58 [1.46, 1.71]+ | 1.54 [1.46, 1.63]+ | 1.69 [1.60, 1.79]+ |
| FCFS / Oracle | n/a | n/a | 1.05 [1.03, 1.08]+ | 1.44 [1.33, 1.56]+ | 1.89 [1.69, 2.09]+ | 1.97 [1.78, 2.17]+ | 2.12 [1.94, 2.33]+ | 2.21 [2.04, 2.41]+ | 2.08 [1.92, 2.25]+ | 2.10 [1.97, 2.25]+ | 2.51 [2.37, 2.69]+ |
| DWS / FS | n/a | n/a | 1.00 [0.98, 1.02] | 0.95 [0.88, 1.01] | 0.98 [0.87, 1.09] | 0.97 [0.87, 1.06] | 0.95 [0.87, 1.02] | 0.97 [0.90, 1.03] | 0.98 [0.92, 1.04] | 0.97 [0.92, 1.02] | 1.05 [1.00, 1.11] |
| MLFQ / FS | n/a | n/a | 1.33 [1.27, 1.38]+ | 1.72 [1.56, 1.90]+ | 1.83 [1.65, 2.02]+ | 1.74 [1.59, 1.93]+ | 1.78 [1.63, 1.94]+ | 1.72 [1.59, 1.85]+ | 1.68 [1.56, 1.79]+ | 1.68 [1.60, 1.77]+ | 1.81 [1.72, 1.92]+ |
| FS / Oracle | n/a | n/a | 0.98 [0.96, 1.00] | 1.07 [0.99, 1.16] | 1.24 [1.11, 1.39]+ | 1.27 [1.15, 1.40]+ | 1.27 [1.16, 1.38]+ | 1.34 [1.24, 1.45]+ | 1.31 [1.22, 1.42]+ | 1.36 [1.29, 1.44]+ | 1.49 [1.40, 1.60]+ |

(tr) W2 (BurstGPT, mean 0.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 123.10 | 119.85 | 265.06 | 299.83 | 0.137 | 0.111 | 0.129 | 3487 |
| DWS | 77.21 | 8.32 | 267.48 | 393.28 | 0.387 | 0.201 | 0.389 | 3487 |
| MLFQ | 134.44 | 121.30 | 280.44 | 444.63 | 0.132 | 0.099 | 0.130 | 3487 |
| FS | 79.85 | 8.35 | 301.25 | 505.94 | 0.352 | 0.137 | 0.375 | 3487 |
| Oracle | 58.73 | 5.33 | 248.43 | 485.93 | 0.418 | 0.156 | 0.443 | 3487 |

(tr) W1 (BurstGPT, mean 1.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 195.54 | 204.04 | 299.57 | 329.22 | 0.000 | 0.000 | 0.000 | 3488 |
| DWS | 121.66 | 19.68 | 342.80 | 490.70 | 0.298 | 0.105 | 0.319 | 3488 |
| MLFQ | 210.22 | 217.86 | 320.78 | 475.88 | 0.000 | 0.000 | 0.000 | 3488 |
| FS | 115.85 | 10.28 | 438.16 | 666.90 | 0.259 | 0.031 | 0.312 | 3488 |
| Oracle | 77.81 | 6.75 | 344.17 | 630.29 | 0.330 | 0.047 | 0.378 | 3488 |

**Reasoning:**

SLO attainment at s = 10:

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 0.988 | 0.746 | 0.108 | 0.020 | 0.000 | 0.001 | 0.000 |
| DWS | 0.985 | 0.834 | 0.742 | 0.685 | 0.604 | 0.540 | 0.485 |
| MLFQ | 0.980 | 0.471 | 0.033 | 0.014 | 0.000 | 0.000 | 0.000 |
| FS | 0.986 | 0.848 | 0.719 | 0.656 | 0.558 | 0.457 | 0.446 |
| Oracle | 0.993 | 0.853 | 0.794 | 0.710 | 0.622 | 0.553 | 0.495 |

(h) SLO attainment at the fixed overload point (the headline number: s = 10)

| | Poisson 1.5 C, s = 10 | s = 5 | DiLaServe's | W1 (mean 1.5 C), s = 10 | s = 5 | DiLaServe's |
|---|---|---|---|---|---|---|
| FCFS | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| DWS | 0.604 | 0.082 | 0.286 | 0.465 | 0.070 | 0.218 |
| MLFQ | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| FS | 0.558 | 0.024 | 0.200 | 0.480 | 0.020 | 0.157 |
| Oracle | 0.622 | 0.021 | 0.224 | 0.568 | 0.024 | 0.209 |

Mean latency (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 2.23 | 4.31 | 9.15 | 15.79 | 28.92 | 32.03 | 38.37 |
| DWS | 2.46 | 4.33 | 7.81 | 11.85 | 18.73 | 23.85 | 27.55 |
| MLFQ | 2.60 | 5.50 | 11.97 | 18.93 | 29.70 | 35.65 | 40.77 |
| FS | 2.33 | 3.85 | 8.03 | 12.52 | 17.55 | 24.45 | 26.57 |
| Oracle | 2.42 | 4.18 | 6.43 | 10.05 | 16.06 | 19.49 | 23.29 |

P50 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 1.83 | 3.93 | 9.38 | 16.47 | 29.79 | 31.93 | 38.67 |
| DWS | 2.03 | 3.37 | 3.55 | 3.63 | 3.83 | 4.23 | 4.65 |
| MLFQ | 2.20 | 4.87 | 11.93 | 19.86 | 30.00 | 35.62 | 40.98 |
| FS | 1.99 | 3.33 | 3.73 | 3.98 | 4.25 | 5.22 | 5.26 |
| Oracle | 2.09 | 3.40 | 3.56 | 3.73 | 4.02 | 4.15 | 4.43 |

P90 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 4.0 | 6.6 | 13.0 | 23.1 | 43.9 | 51.2 | 60.8 |
| DWS | 4.3 | 7.4 | 16.6 | 39.7 | 63.4 | 73.9 | 78.9 |
| MLFQ | 4.6 | 7.7 | 16.7 | 28.0 | 44.5 | 56.4 | 63.9 |
| FS | 3.9 | 6.2 | 12.4 | 41.1 | 63.4 | 76.3 | 78.1 |
| Oracle | 4.0 | 6.3 | 8.6 | 20.9 | 60.5 | 69.4 | 73.3 |

P99 (s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 8.1 | 11.9 | 18.2 | 27.6 | 47.6 | 55.0 | 65.3 |
| DWS | 7.9 | 23.1 | 74.3 | 92.0 | 100.5 | 107.2 | 110.6 |
| MLFQ | 7.9 | 14.6 | 21.9 | 31.8 | 49.9 | 60.5 | 71.3 |
| FS | 7.1 | 13.1 | 93.3 | 105.5 | 103.5 | 110.2 | 109.2 |
| Oracle | 8.8 | 21.1 | 88.7 | 102.5 | 106.4 | 106.2 | 109.5 |

Throughput (req/s):

| | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C |
|---|---|---|---|---|---|---|---|
| FCFS | 7.89 | 8.66 | 8.92 | 9.11 | 8.69 | 9.04 | 9.03 |
| DWS | 7.88 | 8.69 | 8.91 | 9.05 | 9.02 | 8.93 | 8.90 |
| MLFQ | 7.85 | 8.50 | 8.41 | 8.74 | 8.46 | 8.67 | 8.63 |
| FS | 7.90 | 8.75 | 8.93 | 9.08 | 9.22 | 9.06 | 9.18 |
| Oracle | 7.87 | 8.66 | 8.74 | 8.90 | 8.88 | 9.03 | 9.08 |

ratios of the mean (95% interval; + / - when it excludes 1)

| | 0.5 C | 0.75 C | 0.9 C | 1 C | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2 C | W2 | W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FCFS / DWS | n/a | n/a | 0.91 [0.87, 0.94]- | 0.99 [0.95, 1.04] | 1.17 [1.06, 1.28]+ | 1.33 [1.22, 1.50]+ | 1.54 [1.43, 1.71]+ | 1.34 [1.25, 1.47]+ | 1.39 [1.30, 1.51]+ | 1.33 [1.27, 1.40]+ | 1.38 [1.33, 1.43]+ |
| FCFS / MLFQ | n/a | n/a | 0.86 [0.83, 0.88]- | 0.78 [0.74, 0.82]- | 0.76 [0.76, 0.77]- | 0.83 [0.83, 0.84]- | 0.97 [0.96, 0.98]- | 0.90 [0.89, 0.90]- | 0.94 [0.93, 0.95]- | 0.95 [0.94, 0.95]- | 0.94 [0.93, 0.94]- |
| FCFS / FS | n/a | n/a | 0.95 [0.93, 0.98]- | 1.12 [1.09, 1.15]+ | 1.14 [1.01, 1.28]+ | 1.26 [1.14, 1.42]+ | 1.65 [1.51, 1.82]+ | 1.31 [1.20, 1.42]+ | 1.44 [1.33, 1.56]+ | 1.28 [1.21, 1.35]+ | 1.42 [1.35, 1.49]+ |
| FCFS / Oracle | n/a | n/a | 0.92 [0.90, 0.94]- | 1.03 [1.00, 1.06]+ | 1.42 [1.30, 1.60]+ | 1.57 [1.41, 1.76]+ | 1.80 [1.62, 2.01]+ | 1.64 [1.50, 1.81]+ | 1.65 [1.52, 1.80]+ | 1.61 [1.52, 1.71]+ | 2.02 [1.90, 2.16]+ |
| DWS / FS | n/a | n/a | 1.05 [1.02, 1.09]+ | 1.13 [1.08, 1.18]+ | 0.97 [0.85, 1.11] | 0.95 [0.84, 1.06] | 1.07 [0.97, 1.16] | 0.98 [0.91, 1.04] | 1.04 [0.97, 1.10] | 0.96 [0.92, 1.00]- | 1.03 [0.98, 1.08] |
| MLFQ / FS | n/a | n/a | 1.11 [1.09, 1.14]+ | 1.43 [1.36, 1.51]+ | 1.49 [1.32, 1.67]+ | 1.51 [1.37, 1.71]+ | 1.69 [1.55, 1.87]+ | 1.46 [1.34, 1.58]+ | 1.53 [1.41, 1.66]+ | 1.35 [1.28, 1.43]+ | 1.51 [1.44, 1.59]+ |
| FS / Oracle | n/a | n/a | 0.96 [0.94, 0.98]- | 0.92 [0.89, 0.95]- | 1.25 [1.10, 1.44]+ | 1.25 [1.10, 1.41]+ | 1.09 [0.98, 1.21] | 1.25 [1.15, 1.37]+ | 1.14 [1.06, 1.23]+ | 1.26 [1.20, 1.32]+ | 1.43 [1.34, 1.53]+ |

(tr) W2 (BurstGPT, mean 0.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 58.79 | 55.13 | 130.53 | 151.73 | 0.211 | 0.161 | 0.167 | 3487 |
| DWS | 44.16 | 3.96 | 149.31 | 213.14 | 0.535 | 0.218 | 0.342 | 3487 |
| MLFQ | 62.10 | 57.60 | 135.67 | 156.00 | 0.194 | 0.148 | 0.153 | 3487 |
| FS | 46.01 | 4.08 | 167.52 | 254.01 | 0.537 | 0.176 | 0.281 | 3487 |
| Oracle | 36.53 | 3.65 | 142.78 | 238.04 | 0.579 | 0.175 | 0.328 | 3487 |

(tr) W1 (BurstGPT, mean 1.5 C), once per arm

| | mean, s | P50 | P90 | P99 | attainment s = 10 | s = 5 | DiLaServe's | requests |
|---|---|---|---|---|---|---|---|---|
| FCFS | 95.28 | 98.39 | 148.14 | 163.63 | 0.000 | 0.000 | 0.000 | 3488 |
| DWS | 69.24 | 6.79 | 194.27 | 263.97 | 0.465 | 0.070 | 0.218 | 3488 |
| MLFQ | 101.89 | 103.99 | 155.11 | 171.95 | 0.000 | 0.000 | 0.000 | 3488 |
| FS | 67.29 | 4.95 | 239.67 | 344.56 | 0.480 | 0.020 | 0.157 | 3488 |
| Oracle | 47.18 | 4.12 | 200.68 | 329.01 | 0.568 | 0.024 | 0.209 | 3488 |

- **FS does not beat DWS on this model.** Chat: DWS / FS of the mean is 0.95–1.00 at every load and 0.97 / 1.05 on the traces, every interval including 1. Reasoning: 1.05 and 1.13 at 0.9–1.0 C (FS ahead), 0.95–1.07 with intervals including 1 from 1.1 C, 0.96 on W2 (DWS ahead, interval excluding 1) and 1.03 on W1. Attainment at 1.5 C, s = 10: DWS 0.342 against FS 0.275 (chat) and 0.604 against 0.558 (reasoning); on W1 0.298 against 0.259 and 0.465 against 0.480. The medians are within 1 s of each other up to 1.5 C.
- **FS's tail is the longer one.** P99 on chat from 1.1 C: 192–221 s against DWS's 139–207 s; on the traces 506 against 393 s (W2) and 667 against 491 s (W1) on chat, 254 against 213 s and 345 against 264 s on reasoning. P90 on chat's loads 122 against 110 s at 1.5 C, equal on reasoning (63.4 s).
- **Against FCFS and MLFQ FS keeps its lead**: FCFS / FS 1.34–1.67 from 1.0 C on chat and 1.12–1.65 on reasoning (0.95 at reasoning's 0.9 C: FCFS ahead); MLFQ / FS 1.3–1.8. FCFS and MLFQ hold no request within the SLO at 1.5 C (attainment 0.000).
- **The Oracle is 1.24–1.49 times below FS** from 1.1 C on chat and 1.09–1.43 on reasoning, and its attainment (0.328 / 0.622 at 1.5 C) is at DWS's: with the true remaining work FS's mechanism reaches DWS's attainment and a lower mean (27.2 against 32.7 s chat). What is missing on this model is the estimate. DWS's predictor is at its best here (tau at admission 0.522 against FS's 0.393 on the pools); FS's estimate after the first forward was 0.707 out of fold on the calibration set and was not measured on the pools.
- **MLFQ is above FCFS** on chat at every load and on both traces.
- Not examined: how the estimate after the first forward does on this model's evaluation prompts, and how much of the tail is the 128 residents over 32 rows. A request here is a canvas of 256 tokens a block, so most requests have one or two blocks and the block-boundary stage has little to refine.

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

### B200 on HiPerGator (2026-11-20/21; outside the Stampede3 campaign)

These runs use NVIDIA B200s (UF HiPerGator, partition `hpg-b200`) and the B200 engine of branch `sm100_gemma`: W4A4 experts on FlashInfer's CUTLASS MoE, BF16 KV, the sliding layers on FA4 and the full layers as FA4 MLA, mixed graphs, `--fused-ops all` and the fused commit (`dev_note.md` §58-§61). Their inputs were measured on that engine. They are not the paper's RTX PRO 6000 campaign. Their full tables and diagnoses are in `dev_note.md` §62 (this worktree, branch `fs_migration`) and in FluxServe-b200mg's `dev_note.md` §62.3.

**Engines and parallel forms.** FCFS on every engine. Jobs: snapshot `b200mg_grid_20261120` (52135591-618, and SGLang at TP > 1 again as 52140762-66) and snapshot `b200mg_ep1_20261120` (52135821-25). Each job ran GSM8K accuracy, then a closed-loop sweep on GSM8K prompts at 1-512 clients. Source: FluxServe-b200mg `dev_note.md` §62.3.

| form | FluxServe | vLLM | SGLang |
|---|---|---|---|
| one GPU: peak req/s | 10.71 (R 64) | 6.62 | 6.68 |
| TP 2, the best expert split | 15.94 (R 128) | 9.07 | 7.68 |
| TP 4, the best expert split | 20.68 (R 256) | 8.54 | 8.68 |
| DP 2 | 21.09 | 12.92 | 13.23 |
| DP 4 | 40.94 | 25.58 | 27.10 |
| latency at one client (s) | 0.26 | 0.41 | 0.51 |

- **Data parallelism is the way to use more B200s, in every engine.** Over each engine's best one-GPU server, DP 2 gives 1.95-1.98x and DP 4 3.82-4.06x. TP 2 gives 1.15-1.49x and TP 4 1.29-1.93x.
- **FluxServe leads in every form**, at 1.51-2.38x the better of vLLM and SGLang. GSM8K is 0.944-0.961 in every run.
- **TP does not shorten FluxServe's single request.** One client takes 0.26 s on one GPU and 0.28-0.31 s at TP 2 and 4. The W4A4 experts leave the all-reduces (1.4 and 2.1 ms a forward) uncovered (profiles 52167897-901).

**The compared algorithms on DP 2 and DP 4 (final, 2026-11-21).**
- **FS and the Oracle ran again on 2026-11-23**, with FS's final plan length (T 4, and 8 while requests wait) and without moves.
  - Their tables and the statements that use them are in "B200: FS at T 4, 8 while requests wait, without moves" in Nemotron's section below.
  - The other arms' numbers here stand.
- **Jobs.** Snapshot `fluxserve_snapshots/b200base_20261121`; in its `jobs.txt`, the last job of each name counts.
  - fcfs, dws and lo: 52253516-51.
  - mlfq: 52255325-30.
  - fs and oracle: 52255485-96.
  - Five DP 2 runs again, off node c0900a-s25: 52273328-32. On that node one server served 18-28% fewer requests.
  - SGLang: 52173272-77, from snapshot `b200dp_arms_20261121`.
- **Reader.** `experiments/gemma/read_cell.py <w> <dirs> --light <light.jsonl> --full-block 1.188`. All 12 tables are in `dev_note.md` §62.10.
- **Setup.** G one-GPU servers sit behind `experiments/vllm/dp_router.py`, which places each request on the server with the fewest in flight; FS and the Oracle also move requests between GPUs.
  - Workloads: the chat, reasoning and mixed pools.
  - Schedules: Poisson 0.9-2.0 C (2,400 requests on DP 2, 4,000 on DP 4) and BurstGPT W2 and W1.
  - C: each deployment's own, from its own burst. DP 2: 17.652 / 32.565 / 22.043 req/s (chat / reasoning / mixed). DP 4: 34.156 / 64.282 / 43.081.
- **Arms.**
  - At R = B_f = 32: FCFS; DWS (block-synchronous, with its 614 table); and the Length-Oracle, LO (FCFS's execution, ranked by each request's true output length).
  - MLFQ at R 256.
  - FS at R 256, with batched prefills (16 prompts or 1 s) and the B200 profiles of the 854 calibration requests. Its formula is unchanged, row contention included.
  - The Oracle on FS's engine, with the B200 table.
  - SGLang 0.5.22, in DP behind the same front.
- **Decode graphs.** FS and the Oracle capture them at every row count. The baselines capture them at 1, 2, 4, 8, 16 and 32 rows, the engine's default (user, 2026-11-21: "只有fs用这个，因为别的论文并没有改这个").
- **SLO** (user, 2026-11-21: "每块延迟不超过 5 倍满 batch 的每块时间"). A request meets it when its latency per output block is within 5 x the time of a block at a full batch. On this engine that time is 1.188 s (13.33 forwards x 89.1 ms), so the SLO allows 5.94 s a block.

Poisson 1.5 C, SLO attainment / mean latency (s):

| arm | DP 2 chat | DP 2 reasoning | DP 2 mixed | DP 4 chat | DP 4 reasoning | DP 4 mixed |
|---|---|---|---|---|---|---|
| SGLang | 0.005 / 83.3 | 0.028 / 42.2 | 0.010 / 61.5 | 0.011 / 66.4 | 0.037 / 36.7 | 0.012 / 55.6 |
| FCFS | 0.153 / 28.9 | 0.292 / 15.3 | 0.216 / 21.2 | 0.208 / 23.0 | 0.421 / 12.5 | 0.304 / 16.8 |
| MLFQ | 0.071 / 35.4 | 0.141 / 20.6 | 0.080 / 29.2 | 0.123 / 28.1 | 0.218 / 17.4 | 0.166 / 22.1 |
| DWS | 0.743 / 18.4 | 0.765 / 10.4 | 0.830 / 11.2 | 0.783 / 15.1 | 0.781 / 9.05 | 0.840 / 10.0 |
| LO | 0.838 / 14.1 | 0.801 / 8.99 | 0.880 / 9.28 | 0.861 / 11.6 | 0.807 / 8.17 | 0.901 / 7.56 |
| **FS** | **0.854 / 12.9** | **0.826 / 8.15** | **0.892 / 8.64** | **0.873 / 10.8** | **0.853 / 6.93** | **0.910 / 7.11** |
| Oracle | 0.892 / 10.6 | 0.904 / 5.83 | 0.924 / 7.12 | 0.913 / 8.72 | 0.917 / 5.22 | 0.942 / 6.06 |

- **At Poisson 1.5 C, FS has the lowest mean and the highest SLO attainment of every arm except the Oracle, in all six cells.** As a multiple of FS's mean: FCFS 1.80-2.45x, MLFQ 2.51-3.38x, DWS 1.28-1.43x, LO 1.06-1.18x, SGLang 5.2-7.8x.
- **Over all nine schedules, FS beats FCFS, MLFQ, DWS and SGLang everywhere.** Their means are 1.33-2.54x, 1.86-4.44x, 1.07-2.74x and 3.5-29.8x FS's, and FS's SLO attainment is never below theirs.
- **LO, which knows the true lengths, draws level with FS only at the heaviest loads.**
  - FS leads at every Poisson load up to 1.75 C: LO's mean is 1.02-2.54x FS's.
  - At 2.0 C and on BurstGPT on DP 2, LO is within 1-8% of FS on the mean and 1-5 points higher on the SLO.
  - On DP 4 that happens only on chat at 2.0 C.
- **The Oracle bounds FS from above.** It is below FS in 52 of 54 cells (0.67-0.98x FS's mean). The other two are at 0.9 C, at 1.03x.
- **The tail.** In every cell, FCFS has the lowest P90 at the heaviest loads (1.75 C or 2.0 C, and W1): ranking by estimated length trades the tail for the mean.
- **MLFQ at R 256 is worse than FCFS everywhere**, at 1.09-2.78x FCFS's mean.
- **Against DWS, the graphs decide the mean.**
  - With graphs at every row count, DWS matched FS's mean on one B200: 14.63 against 14.65 s, chat at 1.5 C, job 52251715.
  - With the baselines' graphs, DWS's block-synchronous forwards replay larger graphs, about 19% more row-forwards, and its mean at 1.5 C rose 31-37% over the first configuration's.
  - About 4 of FS's 6-11 points of SLO margin at 1.5 C do not depend on the graphs.
  - The paper states the configuration.

**How the configuration was reached** (`dev_note.md` §62.5-§62.9).
- **The first configuration** (§62.5) ran R 128, the RTX PRO 6000's profiles and graphs at every row count for every arm. FS was 1.4-2.6x FCFS, but block-synchronous DWS had a 4-15% lower mean from 1.0 C, though a far lower SLO attainment.
- **Why** (§62.6-§62.7):
  - On the B200, a plan's host work is not hidden behind a forward (89 ms, against the RTX PRO 6000's 177 ms). FS's many small eager prefills, about 20 ms each, cost it 4-7% of its throughput, and the queue amplifies that about 3.6x near capacity.
  - R 128 left the backlog outside residency, ranked by the weak admission estimate: Kendall tau 0.33, against 0.64 after the first step and DWS's 0.53.
  - On the RTX PRO 6000, the block-synchronous baselines had paid about 19% for graphs at powers of two. That is where most of FS's large margin over them came from.
- **Kept:** R 256; batched prefills, which take a run from 422 prefills to 87, at 13.8 prompts each; the B200 profiles and Oracle table.
- **Tried and dropped:** first step first, a factor on unmasked estimates, and Gittins. Gittins changes w, and the user chose the smallest change.
- **Batched prefills elsewhere.** On the RTX PRO 6000 they would win about 1.6% (job 52259187), so they stay a B200 setting.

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

### B200 on HiPerGator: one and two GPUs, FluxServe against SGLang (2026-11-21; outside the Stampede3 campaign)

- **Jobs.** Snapshot `b200nemo_grid_20261121`, jobs 52199726-33, submitted by FluxServe-b200mg's `experiments/vllm/submit_nemo_grid.sh`. Each job ran GSM8K, then the closed-loop sweep on GSM8K prompts at 1-512 clients. Every request was served. Source: FluxServe-b200mg `dev_note.md` §63.
- **FluxServe.** FCFS at R = B_f = 64 (TP 2 also at R 128), with plans of 2, FP8 KV, the masked head, `--fused-ops qkv,norms` and graphs at every row count.
- **SGLang.** 0.5.22, BF16, MAXRUN 128 (one GPU also at 64).
- **Forms.** The 14B is dense, so it has no EP form. vLLM has no Nemotron-Labs-Diffusion model, so SGLang is the only external engine.

| form | FluxServe: peak req/s | SGLang: peak req/s | one client, s (FluxServe / SGLang) | 64 clients, s | GSM8K (FluxServe / SGLang) |
|---|---|---|---|---|---|
| one GPU | 11.05 (R 64) | 10.15 (MAXRUN 128), 9.32 (64) | 0.742 / 1.070 | 5.29 / 6.11 | 0.911 / 0.911, 0.910 |
| TP 2 | 16.55 (R 128), 14.87 (R 64) | 14.74 | 0.682 / 0.885 | 3.92 / 4.65 | 0.912 / 0.908 |
| DP 2 | 21.02 | 20.08 | 0.743 / 1.050 | 2.85 / 3.64 | 0.917 / 0.914 |

- **FluxServe leads SGLang by 5-12% in throughput and by 23-31% at one client.** That is far less than on Diffusion-Gemma. The 14B's forward is dense BF16 GEMMs, the same work on both engines. W8A8 stays off by the user's decision.
- **DP 2 is the fastest use of two GPUs**: 1.90x one GPU on FluxServe and 1.98x on SGLang. TP 2 gives 1.50x at R 128.
- **Unlike Diffusion-Gemma, TP 2 shortens the single request**: -8% on FluxServe and -17% on SGLang.

### B200 on HiPerGator: the compared algorithms on one and two GPUs (2026-11-21/22; outside the Stampede3 campaign)

- **FS and the Oracle ran again on 2026-11-23**, with FS's final plan length and without moves.
  - Their tables and the statements that use them are in "B200: FS at T 4, 8 while requests wait, without moves" below.
  - The other arms' numbers here stand.
- **Jobs.** Snapshot `fluxserve_snapshots/b200nemo_dp_20261121`; in its `jobs.txt`, the last job of each name counts.
  - FCFS and SGLang: 52291830-41.
  - FS and the Oracle: 52291855-66.
  - MLFQ: 52291867-72.
  - LO: 52307359-64.
  - DWS: 52369762-67, run on 2026-11-22 from snapshot `b200nemo_dws_20261122`. Its command line is the one `b200nemo_dp_20261121` gives.
  - Every run was kept off node c0900a-s25.
  - Every request was served, and no schedule reached its time limit.
- **Reader.** `experiments/gemma/read_cell.py <w> <dirs> --light <light.jsonl> --full-block 0.859 --block-tokens 32`. All 12 tables are in `dev_note.md` §64.
- **Setup.** One server a GPU (`experiments/vllm/configs/flux_nemotron_b200.sh` through `experiments/gemma/dp_arm.sbatch MODEL=nemotron`), on the B200 engine of the grid above: diffusion mode at threshold 0.9, blocks of 32, FP8 KV on FA4, B_f 64.
  - **DP 2** puts two servers behind `dp_router.py`, which places each request on the server with the fewest in flight.
  - **No request moved between GPUs.** Nemotron's servers refuse moves, which need Diffusion-Gemma's runner.
  - **Workloads:** the chat, reasoning and mixed pools.
  - **Schedules:** Poisson 0.9-2.0 C (1,200 requests on one GPU, 2,400 on DP 2), and BurstGPT W2 and W1 (3,875 requests each).
  - **C:** each deployment's own (capacity jobs 52288363-66).

    | C (req/s) | chat | reasoning | mixed |
    |---|---|---|---|
    | one GPU | 3.078 | 5.68 | 3.811 |
    | DP 2 | 6.109 | 11.26 | 7.762 |
- **Arms.**
  - FCFS, and the Length-Oracle (LO): R = B_f = 64, one forward a plan. LO is FCFS's execution ranked by each request's true output length, taken from the FCFS runs.
  - MLFQ: R 1,024, with rows changed at block boundaries.
  - FS: R 1,024, plans of 2 with decode-with-prefill, the masked head, batched prefills (16 prompts or 1 s), and the B200 profiles of the 854 calibration requests (mask layer 19).
  - The Oracle, on FS's engine, with the B200 table.
  - SGLang 0.5.22 (`NemotronFastDiffuser`, blocks of 32, threshold 0.9), one server a GPU behind the same front.
  - DWS as published: block-synchronous, R = B_f = 64, the full head, ranked once at admission by its predictor's table, with aging 0.1 every 30 s.
    - The predictor is `experiments/m8/dws2/dws_surface.py` (private branch `dws_training`, 1055de2). It was trained on the CPU on the 614 calibration traces (job 52356165), and the table is in `experiments/m8/dws/nemotron14_b200_w3s/`.
    - On the calibration traces, its Kendall tau is 0.461 (the 614, each predicted by the half it was not fitted on). FS's is 0.408 at admission and 0.690 after the first forward (the 854, out of ten folds).
- **Decode graphs.** FS and the Oracle capture them at every row count, and the baselines at powers of two, as on Diffusion-Gemma.
- **SLO.** A request meets it when its latency per 32-token block is within 5 x the time of a block at a full batch. That time is 0.859 s (18.64 forwards x 46.08 ms), so the SLO allows 4.29 s a block.

Poisson 1.5 C, SLO attainment / mean latency (s):

| arm | one GPU chat | one GPU reasoning | one GPU mixed | DP 2 chat | DP 2 reasoning | DP 2 mixed |
|---|---|---|---|---|---|---|
| SGLang | 0.337 / 129.5 | 0.456 / 62.2 | 0.381 / 89.7 | 0.320 / 120.4 | 0.561 / 53.2 | 0.400 / 87.9 |
| FCFS | 0.409 / 101.1 | 0.578 / 48.5 | 0.436 / 72.6 | 0.409 / 93.5 | 0.658 / 41.8 | 0.494 / 66.9 |
| MLFQ | 0.673 / 101.8 | 0.631 / 59.2 | 0.770 / 63.7 | 0.690 / 94.9 | 0.687 / 53.9 | 0.822 / 60.4 |
| DWS | 0.518 / 153.1 | 0.626 / 79.7 | 0.597 / 105.9 | 0.562 / 144.6 | 0.637 / 78.2 | 0.593 / 106.4 |
| LO | 0.926 / 61.2 | 0.930 / 28.2 | 0.979 / 36.7 | 0.937 / 56.2 | 0.944 / 26.4 | 0.980 / 36.6 |
| FS | 0.866 / 59.3 | 0.901 / 28.1 | 0.935 / 35.5 | 0.896 / 52.2 | 0.899 / 28.7 | 0.939 / 33.8 |
| Oracle | 0.919 / 50.0 | 0.935 / 25.9 | 0.965 / 31.4 | 0.933 / 46.7 | 0.950 / 24.2 | 0.968 / 30.4 |

- **FS beats every deployable baseline in every cell.**
  - Over all nine schedules, the means of FCFS, MLFQ, DWS and SGLang are 1.04-2.68x, 1.17-2.45x, 2.29-8.91x and 1.85-3.43x FS's. At 1.5 C they are 1.46-2.05x, 1.72-2.11x, 2.58-3.15x and 1.85-2.60x.
  - FS's SLO attainment is never below theirs. The one exception is one-GPU chat at 0.9 C, where MLFQ has 1.000 against FS's 0.999.
- **LO, which knows the true lengths, has a higher SLO attainment than FS.**
  - At 1.5 C it leads by 2.9-6.0 points. Over all schedules it is above or equal to FS in 51 of 54 cells, and the other 3 are within 0.2 points.
  - On the mean, FS leads LO on chat and mixed: at 1.5 C, LO's mean is 1.03-1.08x FS's.
  - On reasoning, LO leads on the mean from 1.75 C on one GPU and from 1.25 C on DP 2, at 0.90-0.99x FS's.
- **The Oracle bounds FS on the mean.** It is below FS in 49 of 54 cells, at 0.82-0.97x FS's mean; the other five are at 0.9-1.0 C. At 1.5 C its SLO attainment is 2.9-5.3 points above FS's.
- **Why FS trails LO on the SLO: mid-length requests.** Under FS, requests of 8-31 blocks (256-1,000 tokens) miss more often (at 1.5 C):

  | requests of | FS misses | LO misses | Oracle misses |
  |---|---|---|---|
  | 8-15 blocks | 3-13% | at most 1% | at most 1% |
  | 16-31 blocks | 9-26% | 0-21% | 2-19% |

  - FS gives the longest requests (32-64 blocks) the lowest mean of the three. So its estimate tells short from long but places the middle too late. FS's estimates were not logged, so this is inferred from the outcome.
  - Under this SLO a request's allowance grows with its length. Ordering by true length is therefore close to earliest-deadline-first. This is also why LO's SLO attainment is at or above the Oracle's on chat and mixed at Poisson 1.1-1.75 C, while the Oracle has the lower mean.
- **Unlike Diffusion-Gemma, where FS led LO in all six cells at 1.5 C.** A Nemotron request has up to 64 blocks of 32 tokens, against Diffusion-Gemma's 8 canvases of 256, so far more requests sit in the middle of the length range.
- **The tail.** As on Diffusion-Gemma, FCFS has the lowest P90 at the heaviest loads on chat and reasoning (1.5-2.0 C and W1).
- **MLFQ.** Its mean is 0.88-1.42x FCFS's, but its SLO attainment at 1.5 C is higher (0.631-0.822 against 0.409-0.658). From 1.25 C up, its P90 is the highest of all arms except DWS. The exception is DP 2 chat at 2.0 C.
- **DWS has the highest mean and P90 of all arms in all 54 cells.**
  - **Capacity.** Block-synchronous execution leaves it 0.61-0.64x FCFS's throughput under the 2.0 C schedule (requests over makespan). This matches FCFS's own 36% loss block by block, so even 0.9 C overloads it.
  - **At 0.9 C,** its SLO attainment is 0.661-0.794, against 0.954-1.000 for FCFS, MLFQ, LO, FS and the Oracle. Its mean is 3.85-4.92x FCFS's.
  - **Its shortest-predicted-first order still helps under overload.** Its SLO attainment is above FCFS's in 30 of 54 cells (from 1.25-1.75 C up, and BurstGPT W1 everywhere) and above SGLang's in 39. It is below FS's and LO's everywhere.
  - **Who misses follows DWS's estimate.** On one GPU, chat, at 1.5 C, every request of up to 7 blocks that it predicted in the longer half missed (112-319 s), and long requests predicted short met the SLO.
  - **Not separated:** how much of its gap is the execution and how much the estimate. DWS on one-forward plans was not run, because DWS is block-synchronous by the user's decision.

### B200: why FS trails the Length-Oracle on the SLO (2026-11-22; offline, no GPU; dev_note Section 65)

The question is why FS serves mid-length requests late on Nemotron-14B.
- **Approach.** FS's estimates were replayed out of fold on its own 854 profiles (`experiments/gemma/fs_estimate_check.py`, CPU jobs 52354359, 52354773, 52355534). Other keys were tried in a plan-level simulator (`experiments/gemma/sched_sim.py`), whose engine costs are fitted from job 52354022's plan timing. Simulator numbers are estimates.
- **The estimates are calibrated but weakly discriminating.**
  - E[true | estimate] is within 1-9% of the estimate on average at every stage.
  - Kendall tau with the true total forwards is 0.41 at admission and 0.69 at the mask stage.
  - So a request near its end looks like the average request at its block boundary. An 8-15-block request at 75% of its work is estimated at 3.2x the work it has left; a 32-64-block request at 25% at 0.7x.
  - The blend's floor max(prior - spent, 1) is not the cause: from the sixth block on its weight is 0.1.
- **Other keys in the simulator** (SLO attainment at 1.5 C / 2.0 C):

  | key | FS's estimates | true lengths |
  |---|---|---|
  | FS's SRPT key / the Oracle's | 0.954 / 0.871 | 0.981 / 0.944 |
  | SRPT-Bounce (Scully et al., ITCS 2022) in the blend's prior part | 0.955 / 0.871 | |
  | the Gittins estimate (`--policy-estimate gittins`) | 0.947 / 0.884 | |
  | earliest deadline (arrival + 5 T_full x blocks) | 0.947 / 0.850 | 1.000 / 1.000 |
  | least slack | 0.947 / 0.837 | 1.000 / 1.000 |
  | feasible first (negative slack last) | 0.936 / 0.864 | 0.982 / 0.957 |
  | LO (the true length at R = B_f) | | 0.970 / 0.921 |

  The deadline keys on FS's estimates also raise the mean by 10-33%.
- **Conclusion.** The headroom is in the estimate, not in the key. With FS's estimates no key tried beats FS's own; with exact lengths a deadline key would meet every SLO in these runs. FS is unchanged.

### B200: where the time goes, and the plan length T, both models (2026-11-22; dev_note Section 66)

**Setup.** Snapshot `b200perf_20261122`:
- jobs 52354024 (Diffusion-Gemma) and 52354022 (Nemotron), each T 2, 1, 4, 2 in sequence on one B200;
- job 52354023 (Nemotron, R 1,024 against 256).

Each run takes the chat pool, sent one at a time and at Poisson 0.9 C and 1.5 C. FS's B200 configuration is used throughout, with `FLUX_PLAN_TIMING` and `FLUX_OVERHEAD_TIMING`. The reader is `experiments/gemma/perf_read.py`. Every request was served.

**Where the time goes.**
- **The scheduler.** It takes 0.2-0.6% of the wall time on the critical path, and 1-2% in all. The policy's updates (about 1-1.6 ms a plan) run while the GPU computes, and the cost hardly grows from R 256 to 1,024 (next_plan 0.31 against 0.33 ms a plan at 1.5 C).
- **One request at a time.** The model's forwards take 86% of Nemotron's latency (2.75 s) and 70% of Diffusion-Gemma's (0.33 s). Diffusion-Gemma's eager prefill is another 18%; Nemotron's is 2.5%.
- **At 1.5 C.** The model's forward on the GPU is 90% of Nemotron's wall time and 77% of Diffusion-Gemma's. Diffusion-Gemma's other 22% is its prefills and its step's sampling, commit and bookkeeping.

**T** (mean latency against the mean of the two T = 2 runs; one at a time / 0.9 C / 1.5 C):

| | Diffusion-Gemma | Nemotron |
|---|---|---|
| the two T = 2 runs (drift between them) | 333 ms / 2.30 s / 13.95 s (2% / 6% / 1%) | 2,751 ms / 20.87 s / 58.70 s (0.2% / 1.1% / 0.3%) |
| T 1 | +4.5% / +15% / -0.3% | +2.5% / +4.6% / +1.0% |
| T 4 | +0.3% / -11% / +5.1% | -1.1% / -3.7% / -0.8% |

- **T 1 at high load is never faster.** It doubles the plan boundaries.
- **T 4 helps at 0.9 C.** It has fewer plan boundaries and larger prefill batches.
- **T 4 at full rows.** It costs Diffusion-Gemma 5% at 1.5 C, because a row freed inside a plan waits up to three 80 ms forwards. It costs Nemotron nothing.
- **SLO attainment** does not move with T.
- **The options.** T 4 while the rows are not full and T 2 once they are would keep Diffusion-Gemma's gain without its loss; on Nemotron a static T 4 does as well. Neither was built: it is the user's call, and it would be an FS-only engine setting.

### B200: cross-GPU moves paired on the same servers, and a plan length that follows the load (2026-11-22/23; dev_note Section 67)

**Cross-GPU moves** (Diffusion-Gemma, FS of Section 62.10; jobs 52396878-81, snapshot `b200pair_20261122`).
- **Design.** The moves were turned on and off between runs on the same servers: a warm-up, then on off off on off on on off. Four cells ran: DP 2 chat, reasoning and mixed, and DP 4 chat.
- **With moves, the mean latency is higher.** It is 1.9-6.2% higher at Poisson 1.5 C, 3.8-6.2% on BurstGPT W1 and 5.1-12.1% at Poisson 1.1 C. All 47 on/off pairs agree, and the rule written before the jobs calls 8 of the 12 schedules worse. The SLO attainment is 0.4-1.5 points lower.
- **Where it falls.** Requests that were moved lose 1.0-2.2 s each. Everyone else carries 70-97% of the increase.
- **Decision.** The user stopped the moves' work ("那就别做迁移了，把动态T做完就行"). Section 62.10's FS and Oracle ran with the moves on. They ran again without moves on 2026-11-23 ("B200: FS at T 4, 8 while requests wait, without moves" below).

**The plan length** (one B200, chat; mean latency over the same job's T 2):

| | Diffusion-Gemma, 0.9 C | 1.5 C | BurstGPT W1 | Nemotron-14B, 0.9 C | 1.5 C |
|---|---|---|---|---|---|
| static T 4 | 0.81-0.86 | 0.99-1.02 | **0.90-0.92** | 0.99-1.00 | **0.99** |
| 4 on free rows, else 2 | 0.83-0.85 | 1.00-1.02 | 0.99-1.01 | 0.98 | 1.01 |
| 4 on free rows, else 1 (the user's two steps) | 0.82 | 1.00 | 1.07-1.13 | 1.01 | 1.03 |
| 4, 2 or 1 by the load (the user's three steps) | 0.81-0.86 | 0.98-1.01 | 1.04-1.10 | 0.99 | 1.02 |

- **What helps, and what does not.** Four forwards a plan on free rows gives the light-load gain. A step of one forward on full rows costs throughput: on Diffusion-Gemma through one more eager prefill per plan boundary, on Nemotron through the boundaries themselves.
- **Static T 4 is the lowest or level everywhere.** Adopting it means rerunning FS and the Oracle (the user's call).
- **Jobs.** 52396884-86 (snapshot `b200pair_20261122`) and 52398804-06 (`b200dynt124_20261122`).

**T 8, and 8 forwards on free rows** (Diffusion-Gemma, one B200, chat; jobs 52480369-70, snapshot `b200dynt48_20261123`; mean latency over the same job's T 4, on two nodes):

| | one at a time | Poisson 0.9 C | 1.1 C | 1.5 C | BurstGPT W1 |
|---|---|---|---|---|---|
| static T 8 | 1.043 / 1.002 | 1.004 / 1.032 | 1.028 / 1.032 | 1.041 / 1.068 | **0.957 / 0.981** |
| 8 on free rows, else 4 | 0.997 / 0.970 | 0.975 / 0.997 | 1.036 / 1.002 | 1.021 / 1.015 | 1.042 / 1.017 |
| gap between T 4's two runs | 0.1 / 11.7% | 5.7 / 4.1% | 4.0 / 3.7% | 1.2 / 4.4% | 0.7 / 2.0% |

- **T 8 in bursts.** It halves the plans, and with them the eager prefills, so W1 is 2-4% lower.
- **T 8 under Poisson load.** It costs 4-7% at Poisson 1.5 C (P90 +7-8%, SLO 0.5-1.5 points lower) and gives nothing at 0.9 C.
- **8 on free rows** is within noise of T 4, or above it.
- **Verdict.** Neither passes the rule written before the jobs, so T 4 stays the candidate (dev_note Section 67.5).
- **Nemotron-14B** (job 52480371; Poisson 0.9 / 1.1 / 1.5 C, over its T 4):
  - static T 8 1.009 / 1.028 / 1.011, 8 on free rows 1.027 / 1.024 / 1.015; T 4's gaps 5.5 / 2.3 / 0.1%.
  - Neither beats T 4. Nemotron's prefills are few, so a longer plan saves nothing.
  - Its 1,024 resident places were never full (at most 282 requests in the system), so the queued rule would run T 4 there.

**4 forwards, and 8 while requests wait for a resident place** (`--decode-plan-forwards-queued 8`, q48; Diffusion-Gemma, one B200, chat; jobs 52488796-97, snapshot `b200dynq48_20261123`; mean latency over the same job's T 4, on two nodes):

| | one at a time | Poisson 0.9 C | 1.1 C | 1.5 C | BurstGPT W1 |
|---|---|---|---|---|---|
| q48 | 1.008 / 0.935 | 1.004 / 1.015 | 0.988 / 0.975 | 1.002 / 1.001 | **0.939 / 0.973** |
| static T 8 | 1.008 / 1.005 | 0.920 / 0.998 | 1.011 / 1.052 | 1.060 / 1.043 | 0.950 / 0.969 |
| gap between T 4's two runs | 4.0 / 14.1% | 2.1 / 5.1% | 2.7 / 1.3% | 0.8 / 0.2% | 1.9 / 1.7% |

- **Where it ran 8.** About half of its W1 plans, and none elsewhere.
- **Verdict.** It passes the rule written before the jobs on both nodes:
  - in W1 it is 2.7-6.1% below T 4, with the SLO attainment 1.5-2.8 points higher;
  - elsewhere it is level with T 4, and 4-6% below T 8 at Poisson 1.5 C.
- **It matches the better static length in each scenario.** That is T 8 in bursts (within 1.2%) and T 4 under Poisson load. The one exception, T 8 8% lower at 0.9 C on one node, did not repeat on the other node or in jobs 52480369-70.
- **On Nemotron it never triggers** (1,024 places, at most 282 requests in the system).
- **Adopting it for FS** means rerunning FS and the Oracle (the user's call).
- **Branch.** The code is on `dynamic_T` (pushed 2026-11-22: f63a34c, feb0085, b499fac; 2026-11-23: `--decode-plan-forwards-queued` and these results).

### B200: FS at T 4, 8 while requests wait, without moves: FS and the Oracle again (2026-11-23; dev_note Section 68.3)

FS's final B200 setting takes plans of 4 forwards, and 8 while requests wait for a resident place. It makes no cross-GPU moves (dev_note §67.5, §68.1).
- **Jobs.** FS and the Oracle ran again with this setting on both models: jobs 52502604-28, snapshot `b200fsq48_20261123`.
- **The other arms** are the runs of the two comparisons above.
- **Checks.** Every request was served. In each DP run the servers served within 0.4-3.2% of one another.
- **Where the rest is.** The per-schedule tables, and every statement of the comparisons above checked again, are in dev_note §68.3.

**Diffusion-Gemma, Poisson 1.5 C**, SLO attainment / mean latency (s):

| arm | DP 2 chat | DP 2 reasoning | DP 2 mixed | DP 4 chat | DP 4 reasoning | DP 4 mixed |
|---|---|---|---|---|---|---|
| SGLang | 0.005 / 83.3 | 0.028 / 42.2 | 0.010 / 61.5 | 0.011 / 66.4 | 0.037 / 36.7 | 0.012 / 55.6 |
| FCFS | 0.153 / 28.9 | 0.292 / 15.3 | 0.216 / 21.2 | 0.208 / 23.0 | 0.421 / 12.5 | 0.304 / 16.8 |
| MLFQ | 0.071 / 35.4 | 0.141 / 20.6 | 0.080 / 29.2 | 0.123 / 28.1 | 0.218 / 17.4 | 0.166 / 22.1 |
| DWS | 0.743 / 18.4 | 0.765 / 10.4 | 0.830 / 11.2 | 0.783 / 15.1 | 0.781 / 9.05 | 0.840 / 10.0 |
| LO | 0.838 / 14.1 | 0.801 / 8.99 | 0.880 / 9.28 | 0.861 / 11.6 | 0.807 / 8.17 | 0.901 / 7.56 |
| **FS** | **0.858 / 12.7** | **0.849 / 7.56** | **0.900 / 8.17** | **0.881 / 10.2** | **0.874 / 6.36** | **0.913 / 7.14** |
| Oracle | 0.903 / 10.2 | 0.915 / 5.61 | 0.934 / 6.88 | 0.908 / 9.12 | 0.927 / 5.20 | 0.951 / 5.83 |

- **Against the old FS.** The new FS's mean is lower in 49 of 54 cells, by 1-33%. The other five are within 1.7%. Its SLO attainment moves −0.4 to +5.2 points.
- **At 1.5 C, FS still has the lowest mean and the highest SLO attainment of every arm except the Oracle, in all six cells.** As multiples of FS's mean: FCFS 1.96-2.59x, MLFQ 2.72-3.58x, DWS 1.38-1.48x, LO 1.06-1.28x and SGLang 5.6-7.8x.
- **Over all nine schedules, FS beats FCFS, MLFQ, DWS and SGLang everywhere.** Their means are 1.67-3.19x, 2.10-5.82x, 1.20-3.32x and 3.9-30.1x FS's, and FS's SLO attainment is never below theirs.
- **LO no longer draws level with FS on the mean.** Its mean is 1.00-2.69x FS's. Its SLO attainment is higher in 5 of 54 cells:
  - by 0.6-2.2 points on DP 2 chat at 2.0 C and on BurstGPT;
  - by 0.1 point in two others.
- **The Oracle's mean is below FS's in every cell from 1.5 C on**, 38 of 54 in all (0.71-0.99x). The other 16 are at 0.9-1.25 C, where separate runs differ by the servers' speed (below).
- **The tail.** FCFS's P90 is still below FS's at the heaviest loads in five cells. On DP 2 mixed, FS's P90 is now the lower at every load.

**Nemotron-14B, Poisson 1.5 C**, SLO attainment / mean latency (s):

| arm | one GPU chat | one GPU reasoning | one GPU mixed | DP 2 chat | DP 2 reasoning | DP 2 mixed |
|---|---|---|---|---|---|---|
| SGLang | 0.337 / 129.5 | 0.456 / 62.2 | 0.381 / 89.7 | 0.320 / 120.4 | 0.561 / 53.2 | 0.400 / 87.9 |
| FCFS | 0.409 / 101.1 | 0.578 / 48.5 | 0.436 / 72.6 | 0.409 / 93.5 | 0.658 / 41.8 | 0.494 / 66.9 |
| MLFQ | 0.673 / 101.8 | 0.631 / 59.2 | 0.770 / 63.7 | 0.690 / 94.9 | 0.687 / 53.9 | 0.822 / 60.4 |
| DWS | 0.518 / 153.1 | 0.626 / 79.7 | 0.597 / 105.9 | 0.562 / 144.6 | 0.637 / 78.2 | 0.593 / 106.4 |
| LO | 0.926 / 61.2 | 0.930 / 28.2 | 0.979 / 36.7 | 0.937 / 56.2 | 0.944 / 26.4 | 0.980 / 36.6 |
| FS | 0.879 / 55.1 | 0.889 / 29.4 | 0.936 / 35.3 | 0.897 / 51.7 | 0.910 / 26.8 | 0.941 / 33.3 |
| Oracle | 0.920 / 50.0 | 0.920 / 28.0 | 0.963 / 31.8 | 0.938 / 44.6 | 0.954 / 23.6 | 0.969 / 29.8 |

- **FS still beats FCFS, MLFQ, DWS and SGLang in every cell.**
  - Their means are 1.09-2.75x, 1.22-2.43x, 2.37-9.73x and 1.87-3.48x FS's. At 1.5 C they are 1.56-2.06x, 1.81-2.01x, 2.71-3.20x and 1.99-2.64x.
  - FS's SLO attainment is never below theirs.
- **LO still has the higher SLO attainment**, by 3.4-4.7 points at 1.5 C. It is above FS in 43 of 54 cells, equal in 8, and within 0.2 points below in 3.
  - **The mean.** FS leads LO on chat everywhere, and on mixed except one GPU's BurstGPT scenarios. On reasoning, LO leads from 1.25 C on one GPU, and at 1.5-2.0 C and W1 on DP 2, at 0.92-0.99x FS's mean.
  - **The cause still holds: mid-length requests.** FS misses 3-11% of the 8-15-block requests and 9-28% of the 16-31-block ones. LO misses at most 1% and 0-21%. FS gives the 32-64-block requests the lowest mean.
- **The Oracle's mean is below FS's in every cell from 1.25 C on**, 41 of 54 in all.
- **Against the old FS.** The new FS's mean is 0.82-1.14x the old one's. T 4 itself gained 1-4% on one server, so most of that range is the spread between separate runs (below).

**Separate runs differ by the servers' speed.**
- **At light load, the means follow the server, not the order.** The new FS and Oracle runs of a cell differ only in the ranking, and both serve the shortest requests first.
  - At 0.9-1.1 C on Diffusion-Gemma, and at 0.9-1.0 C on Nemotron, the Oracle's mean over FS's is within 0.03 of the same ratio for the shortest requests alone (0.84-1.19).
- **How large the spread is.** On Nemotron's one-GPU reasoning, the same 43 shortest requests took 1.41 / 1.59 s (new FS / Oracle). In the earlier runs they took 1.15 / 1.29 s.
- **The plan length's own effect** is measured by the paired jobs (dev_note §67.5). These runs give the comparison tables.

### B200: Nemotron-14B's attention, FA4 against FlashInfer (2026-11-23; dev_note Section 68.2)

Job 52503570, snapshot `b200nemoattn2_20261123`. The first run, 52502629, had a void check. The bench times the 40 layers' attention of one forward from a captured graph, at 1-64 rows over 256-8,192 keys. Every kernel matches an fp32 reference within 0.002, against outputs up to 0.40.

- **FA4 as the engine runs it** (E4M3 KV, no splits) beats every FlashInfer variant except at five sizes, all of one or two rows over long keys:
  - 1 row at 2,048 / 4,096 / 8,192 keys, where FlashInfer takes 0.81 / 0.49 / 0.39 of FA4's time;
  - 2 rows at 4,096 / 8,192 keys, where it takes 0.76 / 0.60.
  - Elsewhere FA4 is 1.25-1.59× faster up to 4 rows, and 1.79-4.24× faster from 8 rows on.
- **FA4 with its KV split** (SplitKV, off in the B200 configurations) beats every FlashInfer variant at every size, by 1.30-1.89× at those five.
- **Splitting pays only at 8 rows or fewer over long keys:** up to 4 rows from 2,048 keys, and 8 rows from 4,096.
  - There it cuts FA4's time to 0.24-0.83 of the unsplit time.
  - It slows every other size, including forwards of 16 and 32 rows at every length (1.13-1.50×). The engine's split counts would split those too.
- **Decision.** Nemotron keeps FA4 on the B200, with no FlashInfer table.
  - SplitKV on the B200 with a limit of 8 rows needs new code, and is the user's call.
  - It would only shorten the forwards of a few long requests.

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
