# CONFIG: the current engine, scheduler settings and inputs (source of truth)

**Scope.** This file says what a job runs: the engine per model, the scheduler's lane variables and flags, and the inputs per model and workload. Every job from 2026-11-05 to 11-08 ran commit `f502990`, and §1 and §2.2 hold that campaign's lane strings and inputs. The 2026-11-08 design runs the commit after it that carries the design's options and the review's fixes (§0.1; `experiment.md` §6): §2.1 gives its execution of the baselines and its policies' lane variables, and its lane strings and inputs are added here once its first jobs measure them. The text before 2026-11-06 is kept verbatim in `archive/2026-11-06/CONFIG.before_restructure.md`, with the trees, the earlier engines and inputs, the options that were tried and not adopted, and their evidence. `archive/2026-11-01/` holds the earlier documents.

**Rules.**
- Read this file before writing any job, and copy lane variables from it or from the files it names.
- Update it in the same step as any change of engine, scheduler setting or input, and name the job that justified the change.
- Paths are relative to `$FS` = `/scratch/11683/mwang26/fluxsched/` unless they start with `develop_doc/` or `/`.

## 0. The engine

| | |
|---|---|
| commit | **`f502990`** ("fix(fi8): causal rows' split ranges keep FlashInfer's guard; the merge ignores chunks without keys", 2026-11-04) |
| checkout | `code/f502990/FluxServe` (detached worktree; `code/f502990/COMMIT` records how flux-kernel's built objects were copied, with their `.build` stamps). Never edit it while a job uses it. |
| repo HEAD | `472db54` on branch `unified` (2026-11-09) = `f502990` + `40278c9` (the synthetic-trace benchmark, off unless its flags are given; Section 3) + the 2026-11-08 design's commits (§0.1) |
| lane script | `m8/fused/inside_vl16.sh` → `inside_ov16.sh` for jobs submitted from 2026-11-06 on (= `inside_vl14.sh` → `inside_ov14.sh`, which the earlier runs used, + `BLENDW`), which turns the lane variables below into flags. Its header and the headers it quotes document every variable. |
| batch script | `m7/lanes5.sbatch`: two lanes, one per GPU (`LANE0`, `LANE1`), plus `PRETEST` |
| native scheduler | `SITE_ALT=$FS/pyenv/site_q35` (`flux_scheduler`; its C++ is unchanged since `91ec4bf`) |
| image | `containers/fluxserve_v0.1-cu130-sm120.sif` (`docker://flxoss/fluxserve:v0.1-cu130-sm120`, torch 2.11, CUDA 13.0) |
| hardware | RTX PRO 6000 Blackwell Server Edition (sm_120), two GPUs a node, one model a GPU (`rtx-small`) |
| FS's lane strings | short workload: `eng_short` in `m8/rerun/rr_common.sh`. Mix: `m7/rm1/run_3687265/LANES` (LLaDA), `m8/rerun/dry_rm2.txt` (Diffusion-Gemma), `m8/rerun/dry_rm3.txt` (Nemotron). Load sweeps: `m8/rerun/dry_rl1.txt`, `dry_rl2.txt`. The baselines' strings come from these through `bsify` (Section 2.1). |
| what `f502990` changed | over `9b5b5eb` (the 2026-11-02 rerun commit, on which MX1, GS1 and MG1b measured their inputs), one fix: fi8's split ranges for causal rows keep FlashInfer's guard (Nemotron's NaN runaways on the mix; NF1 = 3682802: hidden-token runaways 0 / 0 / 2 against FA4's 0 / 3 / 3) |

Common to every model:
- paged KV with FP8 E4M3 values (`KVFP8=1` → `--kv-cache-dtype fp8_e4m3`);
- attention on the faster FP8 kernel per forward (`FI8=auto` → `--fp8-attention-kernel auto`);
- decode CUDA graphs;
- decode with prefill (`DWP=1` → `--scheduler-decode-with-prefill`);
- the paged native scheduler (`--scheduler-policy paged`);
- no policy log (`NOPOLICYLOG=1`);
- the checkout on every entry (`SRC_ALT=$FS/code/f502990/FluxServe`) and the native build (`SITE_ALT=$FS/pyenv/site_q35`).

C is the capacity90 of FCFS on FS's engine: 900 divided by the time at which 900 of a burst of 1,000 requests at t = 0 have finished (`m8/short/capacity90.py`). Section 2.2 gives each model's C and its check on `f502990`.

### 0.1 The new commit (the 2026-11-08 design; not built for jobs yet)

| | |
|---|---|
| commit | `unified` at `472db54` (checkout `code/472db54`, native site `pyenv/site_q36`, built by NB1 = 3700239 for `abd2384`'s unchanged flux-scheduler); `attention` fast-forwarded to it and pushed to `private` |
| over `f502990` | `40278c9`; `d78207a` (comments; Nemotron's modules split); `3f18660` (the design's options: `BBROWS`, `SESSION_TTL`, `KVHOSTKEEP`, LLaDA2.2's template and `LBLOCK`, the agent client's tool times); `94d44fc` and the review's fixes and refactor to `0dbc865` (`experiment.md` §6, item 11; `$FS/review/integration_1109.md`); the fused commit `c8fee26`..`88d63b0`; `abd2384` (Continuum's last resort; Diffusion-Gemma's embedding scale; `experiment.md` §6, item 12); `e711682` (fi8's check accepts a one-request page table cut from a wider one); `472db54` (the kernel table's `llada@32` entry) |
| checkout | to make: `code/<sha>/FluxServe` |
| native scheduler | to build from it in the container: `pyenv/site_q36` (a CPU job). `$FS/build/site_unified` (login node) serves the CPU tests only. |
| flux-kernel objects | built once on the checkout: their stamp hashes the sources, flags and nvcc, so `code/f502990`'s objects do not count (`CLAUDE.md` §6) |
| lane script | `m8/fused/inside_vl17.sh` → `inside_ov17.sh`; checks `m8/rerun/rr_common.sh` (`RR_EXEC=plans2`, the default) and `actual_cfg.py` |
| CPU suite | 133 files: 2,169 passed, 121 skipped, 0 failed (`$FS/wt/unified_1109b_suite.log`) |

What a lane string meets on it:
- **Refused at launch** (`cli/launch_checks.py`, before any GPU work):
  - `PREFILLCOST`, `CTXCOST` or `BOOST` (outside a session order) without δ (`BOOSTMS`, `BOOSTMS_FILE`);
  - `KVHOST` without `KVADM=memory`; `KVHOSTKEEP` without `KVHOST`;
  - `TRACE=1` with plans;
  - `SESSION_TTL` without `SESSION=fcfs` and `PCACHE`; `BBROWS` without plans and a policy;
  - Nemotron on `--attention-backend flashinfer` with FP8 KV; `FUSEDVOCAB` off LLaDA on FA4; `MOEBACKEND` without `MOEFP4=w4a4`;
  - `DEVLOOP`, whose flag is gone;
  - `FUSECOMMIT` without plans or the paged scheduler, for Nemotron and I-DLM, for LLaDA off FA4, or with `GWIN`; `FUSEROWS` without `FUSECOMMIT`.

  `inside_ov17.sh` stops a lane with the first two, or with `DEVLOOP`, before the server starts.
- **Range probes** (`PROBE=fc|qkv`, tag `_pr<kind>`; `m8/gate/numerics_probe.py` wraps the engine's entry point in the server process and writes `<tag>_probe.json`; a probed server is slower, so such a lane measures nothing else). `fc` needs BF16 experts (no `MOEFP4`): the inputs NVFP4 would quantize at global scale 1. `qkv` needs `KVFP8` and `FUSEDOPS` without `qkv` or `all`: K, V and Q at the E4M3 cast. The lane script refuses the other combinations.
- **Defaults:** without `--block-length`, Nemotron's block is its checkpoint's (32), and Diffusion-Gemma's block, page and canvas are tied. The profiled KV pool leaves room for the cache's dummy pages: on LLaDA and Nemotron max(batch sizes) pages fewer, 128 at B_f 128.
- **Memory:** LLaDA frees 614 MiB (an unread copy of the embedding table) and keeps its router gates in fp32 (+19 MiB). Diffusion-Gemma's RoPE tables are sized to the positions served (about 670 MiB less at 32,768), and its start-up probe frees its workspaces (at least 256 MiB). Eager prefills keep no layer's K/V (1–2 GiB less at the peak).
- **Numerics:** LLaDA's router logits in fp32, as the reference (2–3% of the tokens of an MoE layer pick another expert set on synthetic inputs). Diffusion-Gemma's fused sampler draws other numbers (a 23-bit uniform; a renoise stream of its own). Its embedding scale is 53.0, √2816 rounded to bf16 as HF and vLLM apply it to the token and the self-conditioning embeddings (the engine multiplied by 53.066 before `abd2384`). LLaDA's and Nemotron's tokens are otherwise unchanged by the CPU tests.
- **C moves** on every model; every C is measured on this commit anyway (`CLAUDE.md` §0, rule 1).
- **The fused commit** (`FUSECOMMIT=1` → `--decode-fuse-commit`, `FUSEROWS=<H>` → `--decode-fuse-rows H`; off by default): LLaDA's decode graphs are captured to B_f + H rows and Diffusion-Gemma's MoE workspace covers B_f + H canvases. Starting values, to tune on the gate from `fused`, `fused_dropped` and the forward time: H = 8 for LLaDA2.0 / 2.1 (block 64, B_f 128) and Diffusion-Gemma (B_f 32), 16 for LLaDA2.2 (block 32). On for every policy once the gate holds (§2.1). **Decided 2026-11-09: off in every run** ("合并commit这个就不开了"): it saves up to 5.7% of the row-forwards a block but no burst throughput beyond the lanes' ±1–2% at blocks of 64 or 32 (`result.md`, BL1 and BL2).
- **New record fields:** the plan timing's `memory_adm` gains `reserved` (a retracted request's return pages set aside), and `memory_adm` or `admission` may carry `misses` (prior-table or Oracle misses); `/metrics` gains `policy_errors`, `timing_errors` and `dead`; with the fused commit, plan-timing records gain `fused` and `fused_dropped` (when nonzero), and results carry `fused_blocks`, `fused_dropped` and `block_fused_start` (the request and the TP payload: `partial_block_fused`); online_client's: `CLAUDE.md` §7.

## 1. Engines per model

Below, "FS" names FS's string. The baselines run the same string with the changes of Section 2.1. Each table's "short" row is the exact string (Settings 1–2). Its "mix" row lists what the mixed workload changes (Settings 3–5). R = `MAXSEQ` (the resident set), B_f = `FWD` (the forward batch).

### 1.1 LLaDA2.0-mini (`inclusionAI/LLaDA2.0-mini`; MoE; the main model)

**From 2026-11-09 the three LLaDA models run blocks of 32 at B_f 256** (`LBLOCK=32 FWD=256` in `rr_common.sh`'s `eng_short`; pages of 32; decode graphs to 256 rows; the kernel table's `llada@32`). On LLaDA2.0 that is 1.74× the burst throughput of 64 / 128 at the same GSM8K (BL1, `result.md`). The strings below are the earlier campaign's, at blocks of 64 and B_f 128.

| | |
|---|---|
| short (FS) | `FI8=auto NOPOLICYLOG=1 MODEL=llada20 MAXSEQ=1024 FWD=128 SCHEDTOK=8192 DWP=1 PLANFW=2 LOOKAHEAD=2 FUSED=1 HEADMASK=1 MOETUNED=1 MOEFP4=w4a4 KVFP8=1 MAXTOK=2048 MAXLEN=32768 SITE_ALT=... SCEN_TIMEOUT=1800 CAP_TIMEOUT=900 SRC_ALT=... ARRDIR=m8/short/llada20_c2k_heavy/arr` |
| mix (FS) | the short string without `MAXTOK` (each request keeps its own cap) and with `EVAL_DATA=$FS/data/mix/mix_eval.jsonl SPLITKV=4096 KVHOST=16384 KVADM=memory SCEN_TIMEOUT=7200 CAP_TIMEOUT=2700 ARRDIR=m8/mix/llada20_mix_fi8_heavy/arr`; FS and SPF add `RETRACTPRIO=1` |
| meaning | R 1,024; B_f 128; step budget 8,192 tokens; pages of 64 tokens; decode graphs at 1 and every even size up to 128; plans of 2 forwards with lookahead 2; the fused decision step with the masked vocabulary head (`--decode-fused-step --decode-head-masked`; needs no plans on LLaDA, so every policy keeps it); NVFP4 W4A4 experts on b12x (`MOETUNED=1` is set as well, but its Triton tile tables are not read once the experts are NVFP4: `spectrum.md` §3.4); output cap 2,048; window 32,768 positions; GPU memory utilization 0.55 (the lane script's default) |
| accuracy on `f502990` | RS1, pooled over every run: GSM8K FCFS 0.917, FS 0.916; BigCodeBench 0.355, 0.344 |
| checked on `f502990` | BS1 = 3685943 (every baseline configuration starts); RS1 = 3686034 (capacity reference 0.993 × C); RM1 = 3687265 (mix reference 0.983 × C) |

### 1.2 LLaDA2.1-mini (`inclusionAI/LLaDA2.1-mini`; MoE; editing decoder; blocks of 32 at B_f 256 from 2026-11-09, §1.1)

| | |
|---|---|
| short (FS) | as LLaDA2.0's with `MODEL=llada21` and `FUSEDVOCAB=1` in place of `FUSED=1 HEADMASK=1`; `ARRDIR=m8/short/llada21_c2kfv_q73_heavy/arr` |
| mix (FS) | as LLaDA2.0's mix changes, with `ARRDIR=m8/mix/llada21_mix_fi8_heavy/arr` |
| meaning | as LLaDA2.0's, with the editing decoder's fused vocabulary step inside the decode graph (`--decode-fused-vocab`) |
| accuracy on `f502990` | RS1: GSM8K FCFS 0.918, FS 0.911; BigCodeBench 0.322, 0.327 |
| checked on `f502990` | BS1; RS1 (1.015 and 1.026 × C); RM1 (mix 0.995 × C) |

### 1.3 LLaDA2.2-mini (`inclusionAI/LLaDA2.2-mini`; MoE; editing decoder; blocks of 32 at B_f 256 from 2026-11-09, §1.1)

| | |
|---|---|
| short / mix (FS) | as LLaDA2.1's with `MODEL=llada22`; `ARRDIR=m8/short/llada22_c2kfv_heavy/arr` (short), `m8/mix/llada22_mix_fi8_heavy/arr` (mix) |
| accuracy on `f502990` | RS1: GSM8K FCFS 0.918, FS 0.914; BigCodeBench 0.315, 0.322 |
| checked on `f502990` | BS1; RS1 (0.997 × C); the mix's reference is RM1b's `_y22CCo0a` (RM1 does not reach `_x22CCo0a`; J5b measured 1.033 × C on `9b5b5eb`) |

### 1.4 Diffusion-Gemma 26B-A4B (`google/diffusiongemma-26B-A4B-it`; MoE, canvas 256)

| | |
|---|---|
| short (FS) | `FI8=auto GFULL8=1 NOPOLICYLOG=1 MODEL=gemma SEEDREQ=1 SCHED=paged MAXSEQ=128 FWD=32 SCHEDTOK=8192 DWP=1 GFUSED=1 MOETUNED=1 MOEDIR=$FS/m5/l20final/run_3614242/moe_gemma PLANFW=2 LOOKAHEAD=2 GPAGED=1 PREEMPT=1 MAXTOK=2048 MAXLEN=32768 SITE_ALT=... MOEFP4=w4a4 KVFP8=1 NUMPAGES=1088 MOEBACKEND=cutlass FUSEDOPS=all SCTOPK=64 SCEN_TIMEOUT=2700 CAP_TIMEOUT=1800 SRC_ALT=... ARRDIR=m8/short/gemma_c2k_fi8_heavy/arr`; FS, the Oracle and SPF add `RETRACTPRIO=1` |
| mix (FS) | the short string without `MAXTOK PREEMPT NUMPAGES` and with `EVAL_DATA=$FS/data/mix/mix_eval.jsonl GWIN=1 KVBUDGET=1088 KVHOST=1100 KVADM=memory CAPBS=1,2,...,32 SCEN_TIMEOUT=7200 CAP_TIMEOUT=2700 ARRDIR=m8/mix/gemma_mix_heavy/arr`; FS and SPF add `RETRACTPRIO=1` |
| meaning | R 128; B_f 32 (8,192 tokens = 32 canvases); pages of 256 tokens (a canvas); FlashInfer, with the sliding-window layers on the adapted SM120 FP8 FMHA (fi8) and the five full-attention layers on attn512 with E4M3 products (`--gemma-full-attention-fp8`); decode graphs at 1, 2, 4, 8, 16, 32 (short) or every row count to 32 (mix); plans of 2 forwards; the fused sampler (`--gemma-fused-sampler`) and `--fused-ops all` (qkv, norms, gelu, rows, mask, router, sampler, onepass, attn512); self-conditioning from the top 64 tokens (`--gemma-sc-topk 64`, approximate); NVFP4 W4A4 experts on CUTLASS (`--moe-fp4-backend cutlass`; as on LLaDA, `MOETUNED`'s tables are not read); per-request seeds from the clients (`SEEDREQ=1` → the clients' `--request-seeds`); output cap 2,048; window 32,768; utilization 0.8 |
| memory | short: a page pool of 1,088 canvases with recompute preemption (`--gemma-paged-kv --scheduler-num-device-pages 1088 --preempt-recompute`). Mix: the sliding layers' window pages in a pool of their own (`--gemma-window-kv`), the scheduler's pages sized by the budget (`--gemma-kv-budget-pages 1088`: 3,968 pages in J6gb's server), a host tier of 1,100 pages and memory admission. |
| accuracy on `f502990` | RS2 = 3686037: GSM8K FCFS 0.953, FS 0.958; BigCodeBench 0.427, 0.431 |
| checked on `f502990` | BS1; RS2 (0.983 and 1.009 × C); the mix has no reference on `f502990` (its C is MG1b's, on `9b5b5eb`) |

### 1.5 Nemotron-Labs-Diffusion-14B (`nvidia/Nemotron-Labs-Diffusion-14B`; dense, block 32)

| | |
|---|---|
| short (FS) | `NOPOLICYLOG=1 MODEL=nemotron MAXSEQ=1024 FWD=64 DWP=1 KVFP8=1 MAXTOK=4096 SITE_ALT=... CAPBS=1,2,...,64 PLANFW=2 LOOKAHEAD=2 FUSEDOPS=qkv,norms HEADMASK=1 FI8=auto SCEN_TIMEOUT=5400 CAP_TIMEOUT=2700 SRC_ALT=... ARRDIR=m8/short/nemotron_c4k_f502_heavy/arr` |
| mix (FS) | the short string without `MAXTOK` and with `ROWCAP=1` (each request's own cap) `MAXLEN=32768 SPLITKV=4096 KVHOST=12000 NUMPAGES=16000 KVADM=memory EVAL_DATA=$FS/data/mix/mix_eval.jsonl SCEN_TIMEOUT=7200 CAP_TIMEOUT=2700 ARRDIR=m8/mix/nemotron_mix_heavy/arr`; FS and SPF add `RETRACTPRIO=1` |
| meaning | R 1,024; B_f 64; step budget 4,096 tokens (the lane script's default); pages of 32 tokens; threshold decoding at 0.9; FA4 or fi8 per forward; decode graphs at every row count 1–64; plans of 2 forwards with per-row causality; the masked head inside the plan's step (`--decode-head-masked`, FS and the Oracle only: it needs plans); `--fused-ops qkv,norms` (the fused attention prologue and the carried residual); output cap 4,096; window 8,192 (short, the default) or 32,768 (mix); utilization 0.85 |
| accuracy on `f502990` | RS3 = 3686861: GSM8K 0.897–0.948 per GSM8K-200 run (no run more than 0.03 below FCFS); BigCodeBench not graded yet |
| checked on `f502990` | BS1; RS3's references 1.182 and 1.145 req/s gave C 1.163 (`m8/short/nemotron_c4k_f502`; RS3 itself ran at 0.45 C and 1.38 C of it); NF1 (the fi8 fix); MN1d = 3682946 measured the mix's C on this engine; J6c = 3683241 ran the mix |

## 2. Scheduler settings

### 2.1 Policies: lane variables → flags

| policy | lane variables (added to the engine string) | flags |
|---|---|---|
| **FS** (the complete method: one priority formula, no guard; `CLAUDE.md` Section 4; every FS run since JH2 carries it whole, tags `_pf_cc_rc`) | `POLICY=srpt PROFILE_NPZ=<prompt profile> MASK_PROFILE=<mask profile> BLEND=1 BOOSTMS_FILE=<data dir>/delta.txt PREFILLCOST_FILE=<data dir>/prefill_cost.txt CTXCOST_FILE=<data dir>/ctxcost.txt ROWCONT=0.9,5` (LLaDA's mix: `prefill_cost_prompt.txt`, `ctxcost_prompt.txt`) | `--request-policy srpt --policy-profile ... --policy-mask-profile ... --policy-blend --policy-boost-step-ms δ --policy-prefill-cost a,b --policy-context-cost B --policy-row-contention 0.9,5` |
| **Oracle** (FS's upper bound, not a baseline) | `POLICY=oracle ORACLE=<table> PROFILE_NPZ=<prompt profile>` + FS's cost files and `ROWCONT` | `--request-policy oracle --policy-oracle ...` |
| **FCFS** | none (the native policy) | none |
| **DWS** (re-implemented; no public code) | `PROFILE_NPZ=<prompt profile> POLICY=srpt PRIORTABLE=m8/dws/<name>/prior_table_finetuned_MiniLM.json AGING=0.1/30 BLEND=1 BLENDW=0` (`dws` in `m8/sched/jb_common.sh`, then `rr_dws_freeze` in `m8/rerun/rr_common.sh`; `BLENDW` needs `m8/fused/inside_vl16.sh`) | `--request-policy srpt --policy-profile ... --policy-prior-table ... --policy-aging 0.1/30 --policy-blend --policy-blend-weights 0`: the table's total less the forwards spent. srpt alone replaces the table's estimate from the first finished block on by the remaining work retrieved from the block statistics, part of FS's progressive estimate; `BLEND=1 BLENDW=0` turns that off (jobs submitted from 2026-11-06 on: RM2 = 3690392, RM3, RS3b, RM1b, RL1, RL2). RS1, RS2, RS3 and RM1 ran without it; RS3b's check (ab) decides whether they stand. |
| **SPF** (shortest prompt first; the agent workload only from 2026-11-08) | `POLICY=spf` | `--request-policy spf` |
| **MLFQ** (FastServe's skip-join MLFQ, no prediction) | `POLICY=mlfq` (first quantum 64 forwards, doubling; `MLFQQ` changes it); on the new commit with `BBROWS=1` (a resident's row changes only when its block ends) | `--request-policy mlfq --block-boundary-rows` |
| **Continuum** (the agent workload) | `POLICY=fcfs SESSION=fcfs PCACHE=1 SESSION_TTL=<s>` | `--policy-session fcfs` (the session's start) `--policy-session-ttl s` (with `--enable-prefix-cache`): a finished round's session KV pinned on the device during its tool call, for at most s. A pin gives way before that only as vllm-continuum's last resort: at most one request runs and an allocation fails; then the pin with the latest deadline goes (`ttl.yielded`) |
| **Autellix PLAS** (the agent workload) | `POLICY=fcfs SESSION=plas BBROWS=1` | `--policy-session plas` (least attained service per session) `--block-boundary-rows` |
| **SGLang** (external) | its own build, SGLang 0.5.22 + PR #48943 (6dda4e7d2), in its own venv under `/scratch` (`experiment.md` §6) | its stock dLLM runtime, FDFO on, BF16 |

**The fused commit** (`FUSECOMMIT=1 FUSEROWS=<H>`, §0.1) is an engine feature, not one of the two main ideas: once its gate holds, every policy runs it with the same H (Nemotron refuses it). `--block-boundary-rows` does not count a block's fused first forward as being inside the block.

On the new commit δ (`--policy-boost-step-ms`, from `BOOSTMS_FILE`) is required with `--policy-prefill-cost`, `--policy-context-cost` or the guard: FS, the Oracle and a guarded SPF fail to start without it (§0.1).

**The baselines' execution on the new commit** (the 2026-11-08 design; user: "baseline的fcfs是T=2 但不带抢占（R = B），其他算法（dws）等，则没有progressive scheduling，只有一次" and "SPF和MLFQ是要抢占的吗？那也只能块抢占，因为我们的main contribution就是intra-block的抢占"; `experiment.md` §3). No compared algorithm has either main idea (user, 2026-11-05: "load-aware progressive scheduling和preemptive micro-batching是我们的main idea，如果是这样的话，我们的baseline和任何参与对比的算法都不能有这两个"):
- **FCFS, DWS, SPF and Continuum:** FS's engine string, plans of 2 kept (`PLANFW=2 LOOKAHEAD=2`, `DWP=1`), with R = B_f (`MAXSEQ` = `FWD`), so no resident waits and nothing is preempted.
- **MLFQ and Autellix's PLAS:** FS's engine string at FS's R, with the block-boundary rows option, so a resident's row changes only when its block ends.
- **DWS** estimates once, at admission (`BLEND=1 BLENDW=0`).
- **Nemotron's baselines keep `HEADMASK`**, because they all run plans.
- **Everything else stays FS's engine:** decode with prefill, the fused kernels, W4A4 experts, FP8 KV, the memory path.
- **The tools:** `bsify` and `rr_check_lanes` in `m8/rerun/rr_common.sh`, and `m8/rerun/actual_cfg.py`, produce and check this execution by default (`RR_EXEC=plans2`: `BBROWS=1` where R > B_f); `RR_EXEC=blocksync` reproduces the earlier campaign's below.

**The earlier campaign's execution** (2026-11-05 to 11-08; DP1 = 3693473 measured the alternative). `bsify` turns FS's engine string into the baselines' string:
- **FCFS and DWS:** block-synchronous, by removing `PLANFW` and `LOOKAHEAD` (`--decode-plan-forwards 0`: a plan runs every row's block to its end). R = B_f (`MAXSEQ` = `FWD`: LLaDA 128, Diffusion-Gemma 32, Nemotron-14B 64).
- **SPF and MLFQ:** block-synchronous with FS's R (1,024; Diffusion-Gemma 128). They preempt only at block boundaries, and a preempted request keeps its KV on the device.
- **Nemotron's baselines** lose `HEADMASK`, because its masked head runs inside a plan's step. On LLaDA2.0 the masked head belongs to the fused step and stays.
- The lookahead's default (2) appears in a block-synchronous server's Config, but the code reads it only on the plan path.
- **Checks:** `rr_check_lanes` refuses a baseline with plans or the wrong R, and `m8/rerun/actual_cfg.py` checks each server's own start-up Config (`m8/rerun/actual_cfg_runs.txt`, `actual_cfg_dry.txt`).

**Retraction and logging.**
- `--retract-by-priority` (`RETRACTPRIO=1`) needs `--kv-host-pages` or `--preempt-recompute`, and `--request-policy` srpt, oracle or spf (on the new commit also a `--policy-session` order); the launch refuses any other combination. It is set on FS, the Oracle and SPF wherever the engine evicts (in the earlier campaign: Diffusion-Gemma's short workload and every mix).
- FCFS, DWS and MLFQ use the engine's default retraction, the request with the most tokens. DWS gets none, because it is non-preemptive as published.
- Every run sets `NOPOLICYLOG=1` (DG1 = 3667170: the policy log slows FS 3–14% near saturation, and FCFS writes none).

**Tables.** DWS's tables (all-MiniLM-L6-v2 fine-tuned per model on its calibration traces) must cover every request, because the server falls back to our prompt estimate for a request missing from the table (silently on `f502990`; the new commit logs the first miss and counts the misses in the plan timing):
- short workload: 5,845 evaluation and 614 calibration entries (`dws_table` checks the counts; `m8/dws/dws_model.py`);
- mix: `m8/dws/dws_model_mix.py`;
- ShareGPT: `m8/dws/dws_model_sg.py`.

**Orders.** The 2026-11-08 design runs order 0 on every workload. In the earlier campaign every policy ran request orders 0–2 (`SEEDS=k`) on the short workload, except SPF and MLFQ (order 0), and the mix ran one order.

**Not in the main runs:** the guard γ-Boost (`BOOST=C` → `--policy-boost C`), which belongs to the P99 section only; the ablation rungs A and M; the session orders `srpt` and `oracle`. The session orders `fcfs` and `plas` are the agent workload's Continuum and Autellix.

### 2.2 Inputs per model and workload

The requests are 5,845 short ones (`data/eval_all.jsonl`), 6,000 mixed (`data/mix/mix_eval.jsonl`) and 6,000 ShareGPT (`data/sharegpt/sg_eval.jsonl`).

The schedules sit in `<data dir>_heavy/arr`:
- short workload: `bgpt_w2_L0.5cW` (BurstGPT W2 at 0.5 C) and `pois_L1x1.5cW` (Poisson at 1.5 C);
- mix: the same two and `pois_L1x2cW`;
- `cW` means rebased to the data dir's C, by `flux-scheduler/tools/rebase_scenarios.py --capacity C`. Poisson k C is seed 302's draw at C with its times divided by k.

The light load's schedule, `arr_light/pois_L0.2cW`, serves the SLO references.

| model, workload | data dir | C (req/s) | δ (ms) | prefill a, b; context B | prompt / mask profile (mask layer) | Oracle table | DWS table | C measured by → its check on `f502990` |
|---|---|---|---|---|---|---|---|---|
| LLaDA2.0, short | `m8/short/llada20_c2k` | 10.630 | 0.370 | 0.005433, 0.000347; 0.02224 | `profile_llada20_c2k` (13) | `oracle_llada20_c2k.json` | `llada20_c2k` | CI1 → RS1 0.993 |
| LLaDA2.1, short | `m8/short/llada21_c2kfv_q73` | 14.568 | 0.429 | 0.005445, 0.000349; 0.02231 | `profile_llada21_c2k` (11) | `oracle_llada21_c2k.json` | `llada21_c2k` | P0 → RS1 1.015, 1.026 |
| LLaDA2.2, short | `m8/short/llada22_c2kfv` | 22.160 | 0.455 | 0.005576, 0.000348; 0.02228 | `profile_llada22_c2k` (12) | `oracle_llada22_c2k.json` | `llada22_c2k` | CI3 → RS1 0.997 |
| Diffusion-Gemma, short | `m8/short/gemma_c2k_fi8` | 6.059 | 5.687 | 0.017943, 0.000463; 0.11857 | `profile_gemma_c2k_fi8` (18) | `oracle_gemma_c2k_fi8.json` | `gemma_c2k_fi8` | GS1 (`9b5b5eb`) → RS2 0.983, 1.009 |
| Nemotron, short | **`m8/short/nemotron_c4k_f502`** | 1.163 | 2.329 | 0.066697, 0.001526; 0.04884 | `profile_nemotron_c4k_q86` (19) | `oracle_nemotron_c4k_q86.json` | `nemotron_c4k_q86` | RS3's two references (their mean; `SOURCE.txt`) |
| LLaDA2.0, mix | `m8/mix/llada20_mix_fi8` | 4.866 | 0.733 | 0.005615, 0.000179; 0.01147 (`*_prompt.txt`) | `profile_llada20_mix` (16) | none | `llada20_mix` | MX1 (`9b5b5eb`) → RM1 0.983 |
| LLaDA2.1, mix | `m8/mix/llada21_mix_fi8` | 5.513 | 0.804 | 0.005621, 0.000179; 0.01148 | `profile_llada21_mix` (13) | none | `llada21_mix` | MX1 → RM1 0.995 |
| LLaDA2.2, mix | `m8/mix/llada22_mix_fi8` | 7.101 | 0.950 | 0.005576, 0.000189; 0.01210 | `profile_llada22_mix` (11) | none | `llada22_mix` | MX1 → RM1b (J5b on `9b5b5eb`: 1.033) |
| Diffusion-Gemma, mix | `m8/mix/gemma_mix` | 2.451 | 11.205 | 0.017943, 0.000463; 0.11857 | `profile_gemma_mix` (28) | none | `gemma_mix` | MG1b (`9b5b5eb`) → none yet |
| Nemotron, mix | `m8/mix/nemotron_mix` | 0.484 | 3.547 | 0.066697, 0.001526; 0.04884 | `profile_nemotron_mix` (22) | none | `nemotron_mix` | MN1d (`f502990`) |
| LLaDA2.0, load sweep | schedules `m8/load/llada20_sweep/arr` (2,000 at 0.4–1.5 C), inputs `m8/short/llada20_c2k` | 10.630 | as short | as short | as short | none | `llada20_c2k` | CI1 → RL1's `_lbCC` |
| LLaDA2.0, ShareGPT sweep | schedules `m8/load/sharegpt_llada20/arr`, costs and profiles of `llada20_c2k` | 4.256 | 0.370 | as LLaDA2.0 short | `profile_llada20_c2k` (13) | none | `llada20_sg` | JL1 (`src_q73`) → RL1's `_lsCC` |
| Diffusion-Gemma, load sweep | schedules `m8/load/gemma_sweep/arr` (0.4–1.5 C), inputs `m8/short/gemma_c2k_fi8` | 6.059 | as short | as short | as short | none | `gemma_c2k_fi8` | GS1 → RL2's `_gaCC`, `_gbCC` |

Profiles are in `m5/profiles/profile_<name>{,_mask}.npz` (the mask layer is the profile's `meta.emb_layer`), Oracle tables in `m5/oracle/`, DWS's tables in `m8/dws/<name>/prior_table_finetuned_MiniLM.json`.

- **What carries over to a faster engine:** profiles, Oracle tables and DWS's tables count forwards and blocks, not time.
- **What does not:** C and δ belong to the engine they were measured on, and the costs (in ms) follow it.
- **The rule:** a job's C must have a capacity reference on the job's engine within 3% (`CLAUDE.md` Section 0, rule 1).
- **Superseded:** `m8/short/nemotron_c4k_q86{,_hl,_heavy}` (C 1.056 from `src_q86`) is superseded for C, δ and schedules (`SUPERSEDED.txt`). Its profiles, Oracle table and DWS table stay in use.

**SLO references** (`m8/sched/slo_ref.json`: the light load's median latency per output block, Poisson 0.2 C under FCFS on FS's engine, order 0):

| key | value (s per block) | measured by | used for |
|---|---|---|---|
| `20`, `21`, `22` (`20h` = `20`) | 0.4140, 0.2167, 0.1835 | P0 = 3665880 on `src_q73` | LLaDA's short and mixed workloads |
| `g` | 0.3047 | P0 on `src_q88` | Diffusion-Gemma's results before 2026-11-06 (superseded by `gf`: user, 2026-11-06, "gf，当前引擎测的") |
| `gf` | 0.2774 | GS1 = 3675152 on `9b5b5eb` | Diffusion-Gemma on the current engine: `m8/judge/slo_table.py`'s default, and `sched_read.py`'s for runs on `gemma_c2k_fi8` (RS2 on, `SLO_KEY`) |
| `n` | 0.4519 | P0 on `src_q88` | Nemotron's results before RS3b |
| `nf` | written by `m8/short/nf_sloref.py` from RS3b's `_nfslt` | RS3b on `f502990` | Nemotron's short workload from RS3b on |

| `20_f502990`, `21_f502990`, `22_f502990`, `g_f502990` | written by `m8/short/light_sloref.py` from RS3b's `_20fslt`, `_21fslt`, `_22fslt`, `_gfslt` | RS3b on `f502990` (600 at Poisson 0.2 C, FCFS on FS's engine, as P0) | the LLaDA models and Diffusion-Gemma once written (user, 2026-11-06: "补测，塞进空闲尾巴") |

Each model takes the larger of its earlier engine's reference and `f502990`'s (user, 2026-11-07, after RS3b: "slo参考选大的那个就行"): `20` 0.4140 (`20_f502990` 0.4075), `21` 0.2167 (0.2028), `22` 0.1835 (0.1747), `n` 0.4519 (`nf` 0.4490) and `g_f502990` 0.2805 (`gf` 0.2774). `m8/sched/sched_read.py`'s `SLO_MODEL` (`g` → `g_f502990`, `nf` → `n`) holds the choice, and `m8/judge/slo_table.py` and `m8/load/jg1_read.py` default to `g_f502990`; the `used for` column above gives each key's use before that rule. The 2026-11-08 design keeps the rule; Nemotron-8B, and LLaDA2.2 with its own template, get references of their own (`experiment.md` §4).

## 3. Engine options per model on `f502990`

| option (lane variable → flag) | LLaDA2.0 | LLaDA2.1 / 2.2 | Diffusion-Gemma | Nemotron |
|---|---|---|---|---|
| plans of 2 forwards (`PLANFW=2 LOOKAHEAD=2` → `--decode-plan-forwards 2 --decode-plan-lookahead 2`) | FS, Oracle | FS, Oracle | FS, Oracle | FS, Oracle |
| decode with prefill (`DWP=1`), paged scheduler | all | all | all | all |
| step budget (`SCHEDTOK` → `--max-scheduled-tokens`) | 8,192 | 8,192 | 8,192 | 4,096 |
| decode graphs (`CAPBS` → `--cuda-graph-capture-bs`) | 1 and even sizes to 128 | 1 and even sizes to 128 | 1–32 by powers of two (short), every count to 32 (mix) | every count to 64 |
| fused decision step + masked head (`FUSED=1 HEADMASK=1`) | all | — | — | — |
| fused vocabulary step (`FUSEDVOCAB=1` → `--decode-fused-vocab`) | — | all | — | — |
| masked head in the plan's step (`HEADMASK=1`) | — | — | — | FS, Oracle |
| FP8 KV (`KVFP8=1`) | all | all | all | all |
| FP8 attention per forward (`FI8=auto` → `--fp8-attention-kernel auto [--fp8-attention-table tables/fp8_attention_rtx_pro_6000.json]`) | FA4 or fi8 | FA4 or fi8 | sliding layers on fi8 | FA4 or fi8 |
| full layers on attn512's E4M3 products (`GFULL8=1`) | — | — | all | — |
| NVFP4 W4A4 experts (`MOEFP4=w4a4`; `MOETUNED=1` is set, but its Triton tables are unread with these experts) | b12x | b12x | CUTLASS (`MOEBACKEND=cutlass`) | — (dense) |
| fused ops (`FUSEDOPS`) | — | — | `all` + fused sampler (`GFUSED=1`) + top-64 self-conditioning (`SCTOPK=64`) | `qkv,norms` |
| FA4 SplitKV from 4,096 positions (`SPLITKV=4096`) | mix | mix | — (FlashInfer) | mix |
| memory admission (`KVADM=memory` → `--kv-admission memory`) | mix | mix | mix | mix |
| host KV tier (`KVHOST` → `--kv-host-pages`) | mix: 16,384 pages (1.25 MiB each, 20 GiB pinned) | mix: 16,384 | mix: 1,100 | mix: 12,000 |
| device page pool | profiled (28,653 pages in RM1) | profiled | `NUMPAGES=1088` with `PREEMPT=1` (short); `GWIN=1 KVBUDGET=1088` (mix) | profiled (short); `NUMPAGES=16000` (mix) |

These options are off in every current configuration (their history is in `archive/2026-11-06/CONFIG.before_restructure.md`, Section 3):
- `--gemma-sliding-attention fa4|auto` (`GFA4`);
- `--gemma-full-k-from-v` (`GKV`);
- `--moe-bf16-backend cutlass`, `--moe-autotune-cache` and the CUTLASS NVFP4 experts on SM100 (the B200 work on branch `sm100_gemma`, `dev_note.md` Section 53);
- on SM100 (branch `sm100_gemma`, `dev_note.md` Section 54): `--gemma-sliding-attention fa4` with the BF16 cache (the flash-attn-dllm fork's head_dim-256 kernel; on SM120 it stays the E4M3 path) and `--gemma-full-mla` with `--gemma-full-k-from-v` (the full layers as FA4 MLA); `experiments/vllm/configs/flux_fcfs_gemma_b200.sh` runs `SLIDING=fa4` by default from 2026-11-18 23:00 (the fastest setting at vLLM's numerics, Section 54.8) and takes `KFROMV=1 FULLMLA=1`; `--gemma-mixed-graphs` (`MIXEDGRAPHS=1`, variant letter `mg`; Section 55): forwards with committing rows replay decode graphs of their own, with SM100 FA4 and K from V; `R`, `BF` and `SCHEDTOK` set the residents, the forward rows and the step budget (`rN`, `bfN`), `MAXSEQS` vLLM's `--max-num-seqs` (`vllm:rN`);
- on SM100 for the FA4 runners (branch `sm100_gemma`, `dev_note.md` Section 58): `FA4PagedAttention`, LLaDA's and Nemotron's attention, calls the flash-attn-dllm fork's forward when it loads (rows of both causalities as two calls into one output; a forward's later layers replaying its first layer's compiled call; `FLUX_FA4_SM100_FORWARD=0` keeps `flash_attn_varlen_func`), and `--kv-cache-dtype fp8_e4m3` runs there on the fork's E4M3 forward (`--fp8-attention-kernel fi8|auto` stays SM120's). Nothing changes on SM120. `experiments/vllm/configs/flux_fcfs_nemotron.sh` is Nemotron-14B's B200 configuration (FCFS at R = B_f = 64, FP8 KV, the masked head, `--fused-ops qkv,norms`, decode graphs at every row count; `KVFP8=0` for BF16 KV), `b200_variant.sbatch`'s `nemo[:bfN][:kv16][:old][:gmuNN][:m8b]` its variants;
- `--linear-fp8 w8a8` (`LINFP8=1`, variant letter `w8`; branch `sm100_gemma`, `dev_note.md` Section 59): Nemotron's linear layers (QKV and output projections, the MLP) as W8A8 FP8 GEMMs, the weights quantized to E4M3 with one scale a tensor when the model is loaded, the activations at every call; `--linear-fp8-backend scaled_mm|cutlass|cublas|cudnn` (`LINFP8BACKEND`; default `torch._scaled_mm`). SM89 or newer; checked on SM100 (the 14B) and SM120 (the 8B). `--linear-fp8-layers all|mlp|attention` (`LINFP8LAYERS`, letters `w8mlp`, `w8attn`): the 14B's measured setting is `mlp` (on either GPU: with all four its outputs are about 10% longer and 1.8% of the requests run to the limit, its answer to any error of that size in its GEMMs, `dev_note.md` Section 60), the 8B's is `all` (Sections 59.10 and 59.12). `experiments/vllm/diag_fp8_linear.py` (variant letter `diag`, the config's `GRAPHS=0` and `FLUX_LAUNCH`) measures W8A8's error per layer on a served model's own activations. It changes every output and the engine's speed, so a job that runs it needs its own C (Section 0, rule 1);
- the B200 and HiPerGator runs' defaults (branch `sm100_gemma`, `dev_note.md` Sections 61.3 and 61.4; `experiments/vllm/ReadMe.md` says how to run them): Diffusion-Gemma on a B200 is `VARIANT=gemma`, `flux_fcfs_gemma_b200.sh`'s defaults (NVFP4 W4A4 experts on the CUTLASS MoE, the fused commit, `--fused-ops all`, decode graphs at every row count, the sliding layers on FA4, the full layers as FA4 MLA, mixed graphs; R = B_f = 32); Nemotron is `VARIANT=nemo`, the 14B on a B200 and the 8B with `FI8=auto` on an RTX PRO 6000 (R = B_f = 64, FP8 KV, BF16 linear layers). They are FCFS measurements, not the campaign's lanes. The scheduler's time inputs measured there (`experiments/vllm/scheduler_inputs.json`, `dev_note.md` Section 61.5): Diffusion-Gemma on a B200 at R = 128, B_f = 32: δ 2.782 ms, prefill cost 0.007844,0.000115, context cost 0.0509 (`configs/flux_fs_gemma_b200.sh`); Nemotron-14B on a B200 at R = 1,024, B_f = 64: δ 0.732 ms, 0.020098,0.000658, 0.0309 (no profile, so no FS config); C there is of GSM8K prompts only.
- the device plan loop (`DEVLOOP`; removed on the new commit);
- `FA4PAGED`'s BF16 paged-KV overlay;
- the prefix cache (`PCACHE`, agents only);
- the synthetic benchmark's `block_steps`, `--request-stats-file` and `--random-weights`, which exist in `40278c9`, not in `f502990`; the guide is `docs/guides/benchmark.md`.
