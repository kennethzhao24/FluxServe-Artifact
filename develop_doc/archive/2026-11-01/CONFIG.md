# CONFIG: the current engines, the scheduler settings and the run rules (source of truth)

Written 2026-10-31 01:44–01:54 on the user's request ("你整理一下所有的doc吧，清理掉过时的内容、重点保存最新的配置以及scheduler的设置，避免再出差错").
Updated 2026-10-31 02:34–02:41 on the user's reply to GB4 ("带上fused attention。gemma和nemotron应该都得重新测，cpu可以测的话就直接测吧。然后…我觉得要general一点的方法，就是那个公式在短请求的时候会退化为fs，混合负载则会动态调整。也就是短请求和混合负载共用同一个公式"): Nemotron's engine takes the fusions (Section 1.5); the method is one priority formula for every workload (Section 2.1); the two new engines' inputs are measured again (Section 2.2, IN1).
Updated 2026-10-31 03:40–03:42 after IN1 (job 3664930, dev_guide §10.246): Nemotron's C and δ (Section 1.5), Gemma's IN1 inputs and its long-prompt fault (Section 1.4), the formula's costs from whole prompts (Sections 2.1–2.2).
Updated 2026-10-31 12:44 on the user's "先把gemma的bug修了": Gemma's long-prompt fault found and fixed in tree `src_q87` (Section 1.4, dev_guide §10.247); GL1 (job 3665722) validates it on the GPU. Gemma's served tree stays `src_q84` until GL1 is read.
Updated 2026-10-31 by 12:52 after GL1 (job 3665722, dev_guide §10.248): **Gemma's served tree is `src_q87`** (Section 1.4): every long prompt completes, the short workload's capacity90 is unchanged (5.880).
Updated 2026-10-31 12:56 on the user's "等拍完后，建一颗新树保存所有模型和引擎、scheduler最新的状态": **tree `src_q88`** = `src_q87`'s code + `state/` (every engine's and the scheduler's settings, scripts, inputs and native build, with checksums; dev_guide §10.249). New Gemma and Nemotron runs use it (Sections 1.4, 1.5, 5).
Updated 2026-10-31 13:09 on the user's "那就不迁移llada了，但是一定要弄清楚哪个模型在哪个树上…push到github…就是把attention并入dp- scheduler，千万不能公开我们的仓库": **Section 0 (which model runs on which tree, verified from every result's run directory)**; the LLaDA engines stay on `src_q73` / `src_q62`; `src_q74`–`src_q87` committed one per tree and pushed with the docs to the private repo, `attention` merged into `dp-scheduler` (dev_guide §10.250).
Updated 2026-10-31 14:44 on the user's plan for the schedule runs (dev_guide §10.251): Section 0 (LLaDA2.1/2.2's schedules on `src_q73`), Section 4 (the SLO). P0 = 3665880.
Updated 2026-10-31 20:53 on the user's "所有模型都得跑在目前这个最新的引擎上，并且用最新的scheduler ... 甚至agent也能按照目前的scheduler排session顺序" and "agent 用 R = 1,024 + 按显存准入" (dev_guide §10.254): **the agents move to `src_q73`** (Section 0, 1.6: the current LLaDA2.2 engine + memory admission at R = 1,024 + prefix cache; ours = the formula, no session rule; job JA1, pending), AG5's results superseded; inside script `m8/fused/inside_ov7.sh` (ov6 + agents).
**This file is the only place that states the current configuration.** Where `status.md`, `experiment.md`, `result.md`, `CLAUDE.md` or a dated `dev_guide.md` section disagree with it, this file holds, and the older text is history. Update it in the same step as any engine or scheduler change, and name the job that justified the change.

Paths are relative to `/scratch/11683/mwang26/fluxsched/` (`$FS`) unless they start with `develop_doc/` or `/`. Run-script variables are the lane variables of the inside scripts (`m8/fused/inside_ov5.sh` documents each in its header).

## 0. Which model runs on which tree (verified 2026-10-31 13:08; user: "一定要弄清楚哪个模型在哪个树上")

Verified from each result's run directory: its `COMMIT` file equals the tree's `COMMIT` byte for byte (a tree's `COMMIT` later gained a "committed as" note, so compare up to it), and its `LANES` set no `SRC_ALT` unless named below. Trees are `$FS/src_qNN`. Commits are on the private repo `meiling0131/FluxServe-research`, branches `attention` and `dp-scheduler` (merged, the same commits). Never push research code to `origin` or `upstream` (both public).

| model / workload | engine | **tree for new runs** | results so far: tree (jobs) | commit |
|---|---|---|---|---|
| LLaDA2.0-mini, short | frozen | **`src_q73`** | `src_q73`: SL3 3659885. Before: `src_q59` (CI1 3640495, SL1 3640815, SL2 3642981; superseded) | `5306b03` = `src_q73` |
| LLaDA2.0-mini, mixed | frozen | **`src_q73`** (with the mix flags, Section 1.1) | `src_q64`: MI2 3649537 (inputs), SM20 3650512, SR20 3650518. `src_q67`: CW1 3654857, CN1 3656398 (the formula) | `5306b03` (`src_q63`–`src_q73` in one commit) |
| LLaDA2.1-mini | frozen engine (validated on `src_q62`); **its schedule runs on `src_q73`** (user, by 14:43: "选A": `src_q62` lacks the formula's row contention and SPF) | **`src_q73`** for schedules (P0 checks its C there); `src_q62` stays the engine's validated tree | `src_q62`: CI3 3644690 (C), SL21 3645474 | `3f59966` = `src_q62`; `5306b03` = `src_q73` |
| LLaDA2.2-mini | frozen engine (validated on `src_q62`); **its schedule runs on `src_q73`** (as LLaDA2.1) | **`src_q73`** for schedules (P0 checks its C there) | `src_q62`: CI3 3644690, SL22 3645445. Mix: `src_q64` (MI2), `src_q65` (SM22 3652052) | `3f59966`; `5306b03` = `src_q73` |
| Agents (LLaDA2.2) | **the current LLaDA2.2 engine + the memory path + the prefix cache (Section 1.6; JA1, pending)** | **`src_q73`** (since 2026-10-31 20:53, user: every model on the newest engine and scheduler) | `src_q62`: AI1 3645816 (its calibration trace builds JA1's profiles), AG5 3646285 (**superseded**: R = 16, no overhead fixes, no formula) | `5306b03` = `src_q73` |
| Diffusion-Gemma 26B-A4B | served engine (final) | **`src_q88`** (code = `src_q87`) | `src_q84`: FV6 3664781, IN1 3664930's Gemma lanes (`SRC_ALT=src_q84`). `src_q87`: GL1 3665722 | `ea99789` = `src_q87` = `src_q88`'s code; `src_q84` = `4ec7e54` |
| Diffusion-Gemma, old engine (B_f 16, C 3.588; the paper's current Gemma schedule results) | superseded | none | `src_q59`: CI1 3640495's Gemma lanes, SG1 3641545, SG2 3642477 | `c96dfce` (`src_q53`–`src_q61` in one commit) |
| Nemotron-Labs-Diffusion-14B, new engine E | final | **`src_q88`** (its Nemotron code = `src_q86`'s) | `src_q86`: GB4 3664859, IN1 3664930's Nemotron lanes | `38af831` = `src_q86` (Nemotron's code is unchanged through `ea99789`) |
| Nemotron, frozen engine (SN1's results) | superseded | none | `src_q62`: NI1 3646791, SN1 3646846 | `3f59966` |

- `src_q74`–`src_q87` are one commit each on `attention` (`c9b21ed` ... `ea99789`; `git log --oneline 5306b03..ea99789`), named by their tree in the subject.
- `src_q88` = `src_q87`'s code + `state/` (data, not in git; dev_guide §10.249).
- The trees form one line, so a later tree holds every earlier tree's code. The tree a model runs on is still the one in this table.

## 1. Engines per model (RTX PRO 6000 Blackwell Server Edition, sm_120, 2 GPUs a node, 600 W each)

Common to every engine:
- Paged KV (FA4 or FlashInfer by model), decode CUDA graphs, decode with prefill (`DWP=1` -> `--scheduler-decode-with-prefill`), the native scheduler (`flux-scheduler`, native build `pyenv/site_q35` via `SITE_ALT`).
- C is capacity90: the completion rate of the first 90% of a burst of 1,000 at t = 0 (`m8/short/capacity90.py`). Schedules are rebased to C (`tools/sched/rebase_scenarios.py --capacity C`). A run's tag carries its settings (the inside script builds it).

### 1.1 LLaDA2.0-mini (the main model; block 64): **frozen**

| | |
|---|---|
| tree | `src_q73` (final engine; committed `5306b03`, pushed to `private/attention` with docs `e9dd5a9`) |
| inside script | `m8/ovh/inside_ov2.sh` (SL3) |
| lane variables | `MODEL=llada20 MAXSEQ=1024 FWD=128 SCHEDTOK=8192 DWP=1 PLANFW=2 LOOKAHEAD=2 FUSED=1 HEADMASK=1 MOETUNED=1 MOEFP4=w4a4 KVFP8=1 MAXTOK=2048 MAXLEN=32768 SITE_ALT=$FS/pyenv/site_q35` |
| meaning | R 1,024; B_f 128; step budget 8,192 tokens; plans of 2 forwards with lookahead 2; `--decode-fused-step` and `--decode-head-masked`; the MoE tuning table; NVFP4 W4A4 experts (b12x); FP8 E4M3 KV; output cap 2,048; window 32,768 |
| C | **10.630 req/s** (`m8/short/llada20_c2k/capacity.txt`, CI1); δ 0.370 ms (`delta.txt`) |
| accuracy | GSM8K 0.916 (BF16 0.914) |
| validated by | CI1, SL1/SL2 (src_q62), **SL3 = 3659885 on src_q73** (dev_guide §10.204) |
| mixed workload | the engine above + `SPLITKV=4096 KVHOST=16384 KVADM=memory EVAL_DATA=$FS/data/mix/mix_eval.jsonl ARRDIR=<mix dir>/arr` (FA4 SplitKV from 4,096 positions, host KV tier, KV-memory admission); inside `m8/mix/inside_mx3.sh` (takes `ROWCONT`, `PREFILLCOST_FILE`, `CTXCOST_FILE`, `RETRACTPRIO`). The inputs were built on `src_q64` (MI2, `inside_mx1.sh`); the formula (then called FS-rc) ran on `src_q67` (CW1, CN1); `src_q73` holds both plus the overhead fixes |
| not adopted (user's call) | `--fused-ops qkv` (+5.1% in FV1, src_q74+); the CUTLASS MoE costs LLaDA 8% (FV1): keep b12x |

### 1.2 LLaDA2.1-mini: **frozen**

| | |
|---|---|
| tree / inside | `src_q62` / `m7/bsweep/inside_fv1.sh` (SL21) |
| lane variables | `MODEL=llada21 MAXSEQ=1024 FWD=128 SCHEDTOK=8192 DWP=1 PLANFW=2 LOOKAHEAD=2 MOETUNED=1 MOEFP4=w4a4 KVFP8=1 FUSEDVOCAB=1 MAXTOK=2048 MAXLEN=32768 SITE_ALT=$FS/pyenv/site_q35` |
| meaning | as LLaDA2.0's but `--decode-fused-vocab` (the editing decoder's step from one read of the logits, inside the decode graph) instead of the fused step / masked head |
| C | **14.568 req/s on src_q73** (`m8/short/llada21_c2kfv_q73/capacity.txt`; P0 job 3665880, run _p21cap, capacity90 900/t90; rebased 2026-10-31 17:55 at the user's choice "按1来吧" because P0 (d) found 0.946 x the earlier C); δ 0.429 (0.433 before: the per-forward cost did not move, the capacity run's work did). The earlier 15.401 (`m8/short/llada21_c2kfv`, CI3, src_q62) stays the input of SL21's results |
| accuracy | GSM8K 0.916 (BF16 0.915) |

### 1.3 LLaDA2.2-mini: **frozen**

As LLaDA2.1's with `MODEL=llada22` (SL22, `src_q62`, `m7/bsweep/inside_fv1.sh`). **C = 22.160 req/s** (`m8/short/llada22_c2kfv/capacity.txt`, CI3); δ 0.455. GSM8K 0.906 (BF16 0.913).

### 1.4 Diffusion-Gemma 26B-A4B: **served engine since 2026-10-31 00:51 (user)**

| | |
|---|---|
| tree / inside | **`src_q87`** since GL1 (2026-10-31 12:51; `src_q84` + the long-prompt fix; `src_q84` ran every Gemma result before); **new runs: `src_q88`** (the same code) / `m8/fused/inside_vl4.sh` -> `inside_ov4.sh` (or `inside_vl5.sh` -> `inside_ov5.sh`, the same plus CAPBS with commas) |
| lane variables | `MODEL=gemma SEEDREQ=1 SCHED=paged MAXSEQ=128 FWD=32 SCHEDTOK=8192 DWP=1 GFUSED=1 MOETUNED=1 MOEDIR=$FS/m5/l20final/run_3614242/moe_gemma PLANFW=2 LOOKAHEAD=2 GPAGED=1 PREEMPT=1 MAXTOK=2048 MAXLEN=32768 SITE_ALT=$FS/pyenv/site_q35 MOEFP4=w4a4 KVFP8=1 NUMPAGES=1088 MOEBACKEND=cutlass FUSEDOPS=all SCTOPK=64` |
| meaning | R 128; B_f 32 (8,192 tokens = 32 canvases of 256); plans of 2 forwards; the fused sampler; the KV a page pool by length (1,088 pages) with recompute preemption; NVFP4 W4A4 experts on FlashInfer's CUTLASS MoE; FP8 KV; `--fused-ops all` = qkv, norms, gelu, rows, mask, router, sampler (8 warps), onepass, attn512; **top-64 self-conditioning** (approximate) |
| C | **5.899 req/s** (FV6 = 3664781: 5.932, 5.865 on `src_q84`; GL1 = 3665722: 5.880 on `src_q87`); at vLLM's numerics (`SCTOPK=0`) 5.100 |
| accuracy | GSM8K 1,219: 0.9541 (top 64), 0.9500 (whole vocabulary); BF16 engine 0.949 |
| vs vLLM 0.32.0 | equal numerics 1.16–1.20x, with top 64 1.34–1.39x (VL3's vLLM, another node) |
| **schedule inputs** | **`m8/short/gemma_c2k_q84/`** (`SOURCE.txt`): C 5.899 (the two served bursts' mean, FV6), δ 5.896 ms (FV6's clean burst `_fv6s2`, B_f 32), schedules `arr/*c590` = `*cW` (CI1's arguments); from IN1 (job 3664930): profiles `profile_gemma_c2k_q84*.npz` (mask layer 18), Oracle `oracle_gemma_c2k_q84.json` (5,845), the formula's costs a,b 0.020416, 0.000808 and B 0.20680 (whole prompts). The old engine's inputs (B_f 16, C 3.588, δ 9.633) stay in `m8/short/gemma_c2k` for its results. |
| **long prompts: fixed in `src_q87`, validated by GL1** | `src_q84` failed every prompt in three or more prefill chunks (above 16,384 Gemma tokens at the 8,192 step budget; IN1, dev_guide §10.246) with `N pages for one request, at most 128`, and a failed op fails every request of its plan. The cause (§10.247): the runner's KV ledger counted only a chunked prefill's last chunk. **`src_q87` = `src_q86` + the ledger counting each chunk's end + one page of window margin with the page pool** (`context_margin("gemma")`; a prompt whose output the window clamps gets one canvas less). **GL1 (§10.248): 40 of 40 long prompts one at a time (pages 67–124 against IN1's 130–219) and 40 of 40 eight at a time with the 2,048 cap; the short workload's capacity90 5.880.** |
| defaults in code | `--gemma-sc-topk` defaults to 64 on the CLI (served); `ServerArgs` and library use keep 0; every other `--fused-ops` name is off unless passed. Run scripts pass `SCTOPK=64` explicitly so tags carry `_tk64`. |

### 1.5 Nemotron-Labs-Diffusion-14B (dense, block 32): **new engine = graphs every 8 rows + plans of 2 + the fusions (user, 01:30 and after GB4's read at 02:12: "带上fused attention"); validated by GB4**

| | frozen (SN1; its schedule results) | **new engine** (GB4's arm E) |
|---|---|---|
| tree / inside | `src_q62` / `m7/bsweep/inside_bs1.sh` | `src_q86` (**new runs: `src_q88`**, the same Nemotron code) / `m8/fused/inside_vl5.sh` |
| lane variables | `MODEL=nemotron MAXSEQ=1024 FWD=64 DWP=1 KVFP8=1 MAXTOK=4096 SITE_ALT=$FS/pyenv/site_q35` | **`MODEL=nemotron MAXSEQ=1024 FWD=64 DWP=1 KVFP8=1 MAXTOK=4096 SITE_ALT=$FS/pyenv/site_q35 CAPBS=1,2,4,8,16,24,32,40,48,56,64 PLANFW=2 LOOKAHEAD=2 FUSEDOPS=qkv,norms`** |
| meaning | R 1,024; B_f 64; block loop (a plan runs until its slowest block converges); decode graphs 1, 2, 4, ..., 64 (padded); FP8 KV; FA4; threshold 0.9; cap 4,096 | decode graphs every 8 rows; plans of 2 forwards with per-row causality (KT1: 1.29x the block loop); `--fused-ops qkv,norms`: the fused attention prologue (QKV norm, RoPE and slot write, then FA4's packed forward) and the carried residual (a traced run, `FLUX_TRACE_LAYERS`, keeps the plain layers so that the layer hooks read the stream) |
| C | **0.716 req/s** (`m8/short/nemotron_c4k/capacity.txt`, NI1); δ 3.812 | **1.056 req/s** (capacity90 of 1,000, IN1 = 3664930; **1.475x** the frozen engine; bursts of 300 in GB4 1.421x, 1.354x without the fusions); **δ 2.566 ms** |
| accuracy | GSM8K 0.924 (BF16 0.907) | GSM8K 1,219: **0.9221** (GB4) |
| **schedule inputs** | `m8/short/nemotron_c4k` (this engine's) | **`m8/short/nemotron_c4k_q86`** (IN1; `SOURCE.txt`): C 1.056, δ 2.566, schedules `c106` (NI1's arguments), profiles `profile_nemotron_c4k_q86*.npz` (mask layer 19), the formula's costs a,b 0.066697, 0.001526 and B 0.04884 (whole prompts) |

### 1.6 Agent engine (LLaDA2.2, tool-augmented sessions): **the current LLaDA2.2 engine with the memory path (JA1, pending; 2026-10-31)**

| | |
|---|---|
| tree / inside | **`src_q73`** / `m8/fused/inside_vl7.sh` -> `inside_ov7.sh` (ov6 + PCACHE, AGENTIC, SESSION, the abort file) |
| lane variables | `MODEL=llada22 MAXSEQ=1024 FWD=128 SCHEDTOK=8192 DWP=1 PLANFW=2 LOOKAHEAD=2 MOETUNED=1 MOEFP4=w4a4 KVFP8=1 FUSEDVOCAB=1 MAXLEN=65536 GPU_UTIL=0.65 SPLITKV=4096 KVADM=memory PCACHE=1 KVHOST=16384 SITE_ALT=$FS/pyenv/site_q35 AGENTIC=$FS/m6/agentic/swe_oh_eval.json` |
| meaning | LLaDA2.2's frozen engine (Section 1.3) + the mix's memory path (R 1,024 with KV-memory admission, host tier 16,384 pages, FA4 SplitKV from 4,096) + the prefix cache; 65,536 positions and utilization 0.65 as AG5's |
| method | **FS, the same formula as every workload, no session rule** (Section 2.1): a round is priced by its uncached prompt tokens, so a running session's next round (history in the device cache) goes first. Baselines: call-FCFS, Continuum (`--policy-session fcfs`), Autellix PLAS (`--policy-session plas`); ablation: no host tier |
| inputs | profiles `m8/agent/ja1/profile_llada22_swe_a5{,_mask}.npz` (AI1's calibration rounds; mask layer 16, τ 0.636); δ, prefill and context costs from `m8/short/llada22_c2kfv`; schedules `m8/agent/ja1/arr` (B64, B128 copied from AI1; L1.5 from JA1's capacity run) |
| validated by | JA1 (pending: smoke gate, then the runs; dev_guide §10.254). AG5's engine (`src_q62`, R = B_f = 16, `--policy-session srpt`, 2.345 rounds / s) is superseded |

## 2. Scheduler settings

### 2.1 Policies and their lane variables (inside scripts -> flags)

| policy | lane variables | flags |
|---|---|---|
| FCFS (the baseline) | none (native policy) with `DWP=1` | `--scheduler-decode-with-prefill` |
| **FS, the complete method (no guard): one priority formula on every workload** | `POLICY=srpt PROFILE_NPZ=<prompt profile> MASK_PROFILE=<mask profile> BLEND=1 BOOSTMS_FILE=<data dir>/delta.txt PREFILLCOST_FILE=<data dir>/prefill_cost.txt CTXCOST_FILE=<data dir>/ctxcost.txt ROWCONT=0.9,5`, + `RETRACTPRIO=1` on engines that evict (the mix's host KV tier `KVHOST`; Gemma's `PREEMPT=1`; the flag refuses other engines) | `--request-policy srpt --policy-profile ... --policy-mask-profile ... --policy-blend --policy-boost-step-ms δ --policy-prefill-cost a,b --policy-context-cost B --policy-row-contention 0.9,5` (+ `--retract-by-priority`) |
| FS's decode term alone (the formula with w = 1 and no prefill term; what every short-workload result so far ran: SL3, SL21, SL22, SN1; and "FS" in the mix runs before CW1) | `POLICY=srpt PROFILE_NPZ=<prompt profile> MASK_PROFILE=<mask profile> BLEND=1` | `--request-policy srpt --policy-profile ... --policy-mask-profile ... --policy-blend` |
| FS + the guard (the supplementary P99 section only) | FS's + `BOOST=1` | + `--policy-boost 1` |
| Oracle (bound) | `POLICY=oracle ORACLE=<table> PROFILE_NPZ=<prompt profile>` (+ the formula's variables where it is compared with FS; + `BOOST` where the guard is compared) | `--request-policy oracle --policy-oracle ...` |
| SPF (shortest prompt first; mix, long contexts) | `POLICY=spf` (no profile) | `--request-policy spf` |
| **DWS, re-implemented** (baseline, 2026-10-31; no public code) | `MAXSEQ=<B_f> POLICY=srpt PROFILE_NPZ=<prompt profile> PRIORTABLE=m8/dws/<name>/prior_table_finetuned_MiniLM.json AGING=0.1/30` (inside `m8/fused/inside_vl6.sh` / `ov6`; R = B_f, i.e. no preemption; nothing of ours) | `--max-num-seqs B_f --request-policy srpt --policy-profile ... --policy-prior-table ... --policy-aging 0.1/30` |
| **MLFQ** (baseline: FastServe's skip-join MLFQ, no prediction) | `POLICY=mlfq` (`MLFQQ` for another first quantum; default 64 forwards, doubling) | `--request-policy mlfq` |
| agents (JA1) | FS's lane variables with the agent profiles (`PROFILE_NPZ=m8/agent/ja1/profile_llada22_swe_a5.npz MASK_PROFILE=..._mask.npz`, LLaDA2.2's short-dir costs) + `RETRACTPRIO=1`; baselines `POLICY=fcfs SESSION=fcfs RETRACTPRIO=1` (Continuum), `SESSION=plas` (PLAS) | as FS; `--policy-session fcfs / plas` for the baselines (AG5's `--policy-session srpt` superseded) |

- **The complete method is FS without the guard** (user, 2026-10-31: "fs完整版就是不带guard的，带guard是单独补充一章节应付p99，然后主要是mean latency、p90以及相关slo"). **Main metrics: mean latency, P90 and the related SLO attainment.** The guard appears only in a separate supplementary section on P99.
- The guard (that section only): γ-Boost, γ = C_boost / (W + 1 s) with C_boost = 1; `--policy-boost-step-ms` δ is the whole server's ms per row-forward at saturation, read from `<data dir>/delta.txt`. With the formula, the guard boosts by the priced work while its W stays the work in the system (`policy.py`).
- **FS is one priority formula, the same on the short workload and the mix** (user, 2026-10-31, after GB4: "我觉得要general一点的方法，就是那个公式在短请求的时候会退化为fs，混合负载则会动态调整。也就是短请求和混合负载共用同一个公式"; the formula itself: user, 2026-10-28, "优先级改成 prefill 代价 + w × 剩余解码量，w 取最近一段时间里行满的 plan 所占的比例"). There is no per-workload switch: the formula's terms decide.
  - **priority = prefill + w × remaining decode forwards.** The decode forwards are the three estimation steps' estimate (prompt vector at arrival, kNN k = 20; the first denoising forward's mask vector; the blend at block boundaries), each forward priced by its context: 1 + B·k / (1000 δ) forwards of one row at context k. The prefill is a·n + b·n·(p + n/2)/1000 ms for n uncached prompt tokens after p cached ones, in forwards of one row of δ ms (hence `BOOSTMS_FILE` without the guard); it counts only while the request waits and is dropped once the request is first in a plan (`policy.py: started`).
  - **w** = max(the time-weighted share of recent plans with ≥ 0.9 × B_f rows, τ 5 s, floor 0.01); all priorities are repriced when w moves by 0.02. Full rows (the precondition of a queue) give w near 1: the remaining work. Free rows give w near the floor: the shortest prefill first, where the step budget and the KV pages are what a waiting request takes from the others.
  - **Why it degenerates to the decode term on short requests** (CPU check `m8/rc/degen_check.py`, dev_guide §10.245–10.246, with the whole-prompt costs): short prompts (median 50 tokens) give a prefill of about 1% of the decode work (P / D median 0.0078 LLaDA2.0, 0.0201 LLaDA2.2, 0.0128 Gemma, 0.0101 Nemotron E), and the context factor is about 1.01. Two waiting requests are ordered differently from the decode term alone in **0.14–0.49% of random pairs at w = 1 and 0.42–0.97% at w = 0.5** (LLaDA2.0 0.34% / 0.56%, LLaDA2.2 0.49% / 0.97%, Gemma 0.14% / 0.42%, Nemotron 0.26% / 0.54%). A request waits for a row only while the rows are full, and there w is near 1: SL3's FS run had w 0.72–0.93 on average over its full-row time, SL22's 0.78–0.91. At the floor (free rows, nobody waits for a row) 14–22% of the pairs differ. **On the mix** the same formula reorders: P > D for 31% of LLaDA2.0's mix requests, and 20.5% / 27.5% / 47.5% of the pairs change order at w = 1 / 0.5 / 0.01.
  - Code: the scheduler's request policy, `python/fluxserve/backend/scheduling/policy.py` (`prefill_cost`, `context_cost`, `row_contention`, `observe_plan`, `started`); the native scheduler (`flux-scheduler`, `UpdatePriority`) admits and orders rows by these priorities. `row_contention` needs `prefill_cost` and the mean estimate.
  - Inputs: a, b (prefill) and B (context; B = block tokens × b: 64 for LLaDA, 256 for Gemma, 32 for Nemotron) per model, **fitted from whole prompts** (`m8/rc/fit_prefill_prompt.py`: T = a·N + b·N²/2000 ms over `data/mix/lc_prefill.jsonl` sent one prompt at a time; `--shift 1` on LLaDA and Gemma, whose plan `exec_ms` holds the previous plan's device work; dev_guide §10.246; r² 0.997–0.9999). Stored as `prefill_cost.txt` / `ctxcost.txt` in each short dir (Section 2.2). The mix dirs keep their chunk-pair files (CW1, CN1 ran with them; a about 20% lower) and hold the whole-prompt fit as `prefill_cost_prompt.txt` / `ctxcost_prompt.txt` for new mix runs.
  - Evidence so far: on the mix (CW1 §10.180, CN1 §10.186: 1–19% over the decode term alone, below SPF before the overhead fixes of `src_q68`–`src_q73`, §10.189–10.191). **The formula has not run on the short workload yet**: those results ran the decode term alone, which the CPU check says it equals up to 0.3–0.5% of the pairs where rows are full. Runs of the formula on the short workload are among the remaining experiments (discussed once the three engines are final).
- The mask vector's layer comes from the mask profile itself (its `meta.emb_layer`, chosen by the 10-fold τ sweep `m5/profiles/SWEEP_<name>_mask.md`; `launch.py: profile_vector`). Current profiles (checked 2026-10-31): llada20_c2k 13, llada21_c2k 11, llada22_c2k 12, llada20_mix 16, llada21_mix 13, llada22_mix 11, gemma_c2k 18, nemotron_c4k 19 (an earlier text said 12 / 18; that was wrong).
- Step 1 (prompt vector at arrival, kNN k = 20), step 2 (the first denoising forward's mask vector, replaces the estimate), step 3 (the blend at block boundaries, `--policy-blend`). Older variants are ablation rungs only (`CLAUDE.md`, Method).
- R and B_f are the engine's (Section 1). R = 1,024 is the main configuration of ordinary inference (user, 2026-10-21).
- **Baselines of the short workload** (user, 2026-10-31 19:01: "对照组是 DWS + SPF + MLFQ，你看看别的论文是跑的几个顺序，如果是三个那我们也跑三个"; dev_guide §10.253): each model runs DWS re-implemented in three request orders (AlpaServe and Gandiva repeat three times; DWS is our closest competitor, J14: 0.7–2.7%) and SPF and MLFQ in order 0 (most LLM-serving papers report one run per configuration), in the baseline jobs JB12 / JB20 / JBg / JBn (`m8/sched/submit_jb*.sh`, `jb_common.sh`). Each baseline lane starts with FCFS order 0 and the capacity (tag FB) as the same GPU's reference. DWS's predictor: all-MiniLM-L6-v2 fine-tuned per model on its 614 calibration traces (`m8/dws/dws_model.py`, from `m7/dws_train.py` / `m7/dws_oof.py`, J13/J14's method); R = B_f (LLaDA 128, Gemma 32, Nemotron 64); Gemma's SPF and MLFQ retract by priority as FS. SPF and MLFQ use FS's R.

### 2.2 Inputs per model (profiles, schedules, Oracle)

**Schedules of new runs (2026-11-01 01:31; user: "按'短请求 W2 + P1.2，混合 W2 + W1 + P1.2'来改"; dev_guide §10.257): the short workload runs BurstGPT W2 0.5 C (`bgpt_w2_L0.5cW`) and Poisson 1.2 C (`pois_L1x1.2cW`); the mixed workload W2, W1 0.9 C (`bgpt_w1_L0.9cW`) and Poisson 1.2 C; from `<data dir>_heavy/arr` (links into `<data dir>/arr` and `<data dir>_hl/arr`, `m8/short/hl_sched.py`; the mix's `m8/mix/llada2x_mix_heavy/arr`). Azure code and Poisson 0.9–1.0 C run only in the light-load section's own job (FS does not slow light loads down, or nearly ties). The `arr/` column below lists every schedule a dir holds.

| model | data dir (capacity, δ, `arr/` schedules) | prompt / mask profile | Oracle |
|---|---|---|---|
| LLaDA2.0-mini | `m8/short/llada20_c2k` (10.630, 0.370; the formula's prefill cost 0.005433, 0.000347 and context cost 0.02224, whole prompts of MI2); higher loads `m8/short/llada20_c2k_hl` | `m5/profiles/profile_llada20_c2k.npz` / `..._mask.npz` | `m5/oracle/oracle_llada20_c2k.json` (5,845) |
| LLaDA2.1-mini | **`m8/short/llada21_c2kfv_q73`** (14.568, 0.429; schedules `c1457`; the prefill and context costs copied from `llada21_c2kfv`: 0.005445, 0.000349; 0.02231); before P0: `m8/short/llada21_c2kfv` (15.401, 0.433) | `profile_llada21_c2k*.npz` | `m5/oracle/oracle_llada21_c2k.json` (P0, 5,845) |
| LLaDA2.2-mini | `m8/short/llada22_c2kfv` (22.160, 0.455; 0.005576, 0.000348; 0.02228) | `profile_llada22_c2k*.npz` | `m5/oracle/oracle_llada22_c2k.json` |
| Diffusion-Gemma, **served engine** | **`m8/short/gemma_c2k_q84`** (5.899, 5.896; schedules `c590`; 0.020416, 0.000808; 0.20680) | `profile_gemma_c2k_q84*.npz` (IN1) | `m5/oracle/oracle_gemma_c2k_q84.json` (IN1, 5,845) |
| Diffusion-Gemma, old engine (its results only) | `m8/short/gemma_c2k` (3.588, 9.633) | `profile_gemma_c2k*.npz` | `m5/oracle/oracle_gemma_c2k.json` |
| Nemotron, **new engine** | **`m8/short/nemotron_c4k_q86`** (1.056, 2.566; schedules `c106`; 0.066697, 0.001526; 0.04884) | `profile_nemotron_c4k_q86*.npz` (IN1) | (none; the calibration trace's steps per block in the mask profile) |
| Nemotron, frozen engine (its results only) | `m8/short/nemotron_c4k` (0.716, 3.812) | `profile_nemotron_c4k*.npz` | |
| mix, LLaDA2.0-mini | `m8/mix/llada20_mix` (C 4.172, δ 0.851; prefill cost a,b 0.004516, 0.000385; context cost 0.02464); requests `data/mix/mix_eval.jsonl` | `profile_llada20_mix*.npz` | `m5/oracle/oracle_llada20_mix.json` (+ `_a`, `_b`) |
| mix, LLaDA2.1-mini | `m8/mix/llada21_mix` (C 4.668, δ 0.904; 0.004543, 0.000385; 0.02464) | `profile_llada21_mix*.npz` | |
| mix, LLaDA2.2-mini | `m8/mix/llada22_mix` (C 6.040, δ 1.016; 0.004972, 0.000371; 0.02374) | `profile_llada22_mix*.npz` | `m5/oracle/oracle_llada22_mix.json` (+ `_a`, `_b`) |

The short dirs' `prefill_cost.txt` / `ctxcost.txt` (the formula's a,b and B; `prefill_cost.SOURCE.txt` says where each came from) were added 2026-10-31 02:22. Inside scripts that take the formula's variables: `m8/ovh/inside_ov2.sh` (LLaDA2.0-mini) and `m8/fused/inside_ov5.sh` (every model; LLaDA2.1/2.2's frozen `m7/bsweep/inside_fv1.sh` does not take `ROWCONT`, `PREFILLCOST_FILE` or `CTXCOST_FILE`: check `inside_ov5.sh`'s llada21/22 flags against it before such a run).

Schedules (short workload): `bgpt_w2_L0.5cW`, `bgpt_w1_L0.9cW`, `azcode_w1_L0.5cW`, `pois_L0.9cW` / `L0.95` / `L1cW`; higher loads `..._x1.2cW`, `pois_L1x1.1/1.2/1.3cW` (`cW` = rebased to the model's C). Output caps: short requests and long contexts 2,048; Nemotron's short requests 4,096; long outputs 16,384.

## 3. Kernel and engine options: what is in which engine

| option | models | state | evidence |
|---|---|---|---|
| `--decode-fused-step`, `--decode-head-masked` | LLaDA2.0 | in | job 3595039 |
| `--decode-fused-vocab` | LLaDA2.1/2.2 | in | KT6b (§10.148) |
| NVFP4 W4A4 experts (b12x) + FP8 KV | MoE models | in (Gemma on the CUTLASS MoE) | §10.130–10.138, FV1 |
| `--moe-fp4-backend cutlass` | Gemma | in | FV1 +5.1%; costs LLaDA 8% |
| `--fused-ops qkv,norms,gelu,rows` | Gemma | in | VL3 +24–26% with CUTLASS |
| `--fused-ops mask,router` | Gemma | in | FV3 +3.2% (with rows) |
| `--fused-ops sampler,onepass` | Gemma | in | FV4/FV5N: sampler -50% in the engine |
| `--fused-ops attn512` | Gemma | in (`all` since src_q84) | FV5N: no capacity cost, full layers -32% |
| `--gemma-sc-topk 64` | Gemma | in (CLI default; approximate) | FV4 +14.6%, FV6 C 5.899 |
| `--fused-ops qkv` | LLaDA (FA4) | not adopted | FV1 +5.1% |
| `--fused-ops qkv,norms` | Nemotron | **in** (user, after GB4: "带上fused attention") | GB4 1.04–1.05x over plans of 2 alone, GSM8K 0.9221; GB3 (block loop) 0.98–1.00x |
| decode graphs every 8 rows, plans of 2 | Nemotron | **in** (user 01:30; GB4 1.354x, GSM8K kept) | GB3, GB4 |
| FA4 SplitKV (`--fa4-split-kv-min-len 4096`) | LLaDA long contexts / mix | in for those workloads | KT5 |
| device plan loop | LLaDA | not adopted | KT4 0.998x |

## 4. Run rules (the mistakes they prevent)

**Submitting**
- Submit from login2 (never login1) with `export SBATCH_ACCOUNT=TG-CIS250367`. Check `taccinfo` for the balance; changing projects is the user's call.
- `rtx-small`/qvrtx takes **one running and one pending job** per user. Combine work into one job rather than queue a third.
- Time limits must differ from every limit used since 2026-10-18. Check `grep -rE "\-t HH:MM:SS" m7 m8` and `sacct -S 2026-10-18 -o timelimit` before submitting.
- **Use `m7/lanes5.sbatch`.** `lanes4` runs every `@` entry (benches) on GPU 0, beside LANE0's runs, so older LANE1 benches' absolute numbers are off. lanes5 pins them and writes `$OUT/power.log` each second (power, SM clock, clock-event reasons, utilisation).
- Lane entries split on `;` and on spaces: no `;` inside `@` entries, and no value with spaces. For example, `CAPBS` needs commas and `inside_ov5.sh`. `VAR=$OUT/...` reaches the image unexpanded.
- A PRETEST gates every job. Before the job, put the new code's GPU tests in it, and compile-check each new kernel configuration for every cache dtype the tests use (FV5N failed on BF16 with tiles chosen from an E4M3 bench).

**Code and trees**
- Make a new tree per change: `rsync -a --exclude __pycache__ --exclude "*.pyc" src_qN/ src_qN+1/`, then `README_TREE.txt` + `COMMIT`. Never edit a running job's tree or scripts, and commit only when asked.
- New attention kernels must fall back on shapes they do not support. The engine's start-up probe (`probe_diffusion_gemma_flashinfer`) runs attention on small pages (FV4's attn512 arm failed there).
- Login node: run the suite with `m7/debug/run_suite_login.py` (not in the background while submitting: the per-user process limit then refuses forks).
  - The login node has no Apptainer and cannot map the 28 GB Nemotron checkpoint.
  - Triton's interpreter computes bf16 `tl.dot` wrongly: check with float32 products.

**Measuring**
- **The SLO** (user, by 14:43: "2:按你的建议"; dev_guide §10.251): a request meets it when its latency per output block (block 64 for LLaDA, 256 for Gemma, 32 for Nemotron) is within s times the model's light-load median; s = 2–10, headline s = 5. The light load is Poisson 0.2 C under FCFS, order 0 (`<data dir>/arr_light/pois_L0.2cW.npy`); the medians are in `m8/sched/slo_ref.json` (written by P0's reader).
- **Schedule runs since 2026-10-31** (dev_guide §10.251): FS = the complete formula, FCFS paired on the same GPU, three request orders, the Oracle with the same formula and the true work, the ladder under the formula; reader `m8/sched/sched_read.py`.
- Profiler window (`PROFNAME`, `FLUX_TORCH_PROFILE_SKIP` / `_PLANS` / `_MIN_STATES`): SKIP counts plans with at least MIN_STATES (48) requests held. Scale it to the model's plan length: Gemma 150 / 20 (2 forwards a plan); Nemotron's block loop 20 / 3 (about 23 forwards a plan; NP1 wrote no window at 150).
- Write each reader before its job, with the reading rules in the submit script's header. Quote only finished jobs.
- Compare arms on one GPU (ABAB); the two GPUs differ 10–13% between runs below capacity. Kernel effects under about 3% show in profiles, not in capacity pairs.
- Login-node reads of files a job is writing can be stale (Lustre).
- After every job: `dev_guide.md` Section 10, `result.md` (model section, current engine first), `status.md` Section 0, `experiment.md`, memory. Update this file in the same step when a configuration changes.

## 5. Where things are

- **Trees in use** (which model on which tree: Section 0)**:** `src_q73` (LLaDA2.0-mini), `src_q62` (LLaDA2.1/2.2, agents, Nemotron frozen), `src_q64` (mix), `src_q84` (Gemma's results before 2026-10-31 12:51), `src_q86` (Nemotron new engine), **`src_q87` (= `src_q86` + Gemma's long-prompt fix; Gemma served since GL1, §10.248)**. **`src_q88`** (dev_guide §10.249; index `src_q88/STATE.md`): `src_q87`'s code byte for byte, plus `state/` with every engine's lane variables (`state/config/engines/*.env`), the scheduler's settings (`state/config/scheduler/*.env`), the inside scripts, the native build `site_q35`, Gemma's MoE tables, the scheduler's inputs (data dirs, profiles, Oracle tables; 313 files in `state/SHA256SUMS`) and `state/EXTERNAL.txt` (image sha256, checkpoint revisions, dataset sha256). It is the tree for new Gemma and Nemotron runs. **LLaDA2.0/2.1/2.2 and the agents stay on `src_q73` / `src_q62`** (user, by 13:01: "那就不迁移llada了"). The trees form one line (each is its predecessor plus its own changes; no tree was edited after its successor was made), so `src_q87` holds every other tree's code. The native scheduler build `pyenv/site_q35` was built from `src_q35`'s `flux-scheduler`, which `src_q87`'s equals. Each tree's `README_TREE.txt` has its history.
- **Inside scripts:** `m8/ovh/inside_ov2.sh` (LLaDA2.0), `m7/bsweep/inside_fv1.sh` (LLaDA2.1/2.2), `m7/bsweep/inside_bs1.sh` (Nemotron frozen), `m8/mix/inside_mx1.sh` (mix), `m7/inside_agentic6.sh` (agents), `m8/fused/inside_vl5.sh` -> `inside_ov5.sh` (Gemma, Nemotron candidate, vLLM via `ENGINE=vllm`).
- **Documents** (`develop_doc/`): this file (configuration); `status.md` (current state, queue, waiting for the user); `experiment.md` (plan of record); `result.md` (results per model); `dev_guide.md` (design and findings §10.200 on; earlier findings in `archive/`); `dev_note.md` (prior art); `paper_plan.md`; `archive/` (superseded logs and plans, numbering kept).
- **Results doc:** "FlowServe Results" (https://claude.ai/artifact/N8YdjKQDnM9LM5mkSv2khv).
- **Paper:** `OSDI_2027___FlowServe/main.tex` (25 pages; sources in `sources.md`).
