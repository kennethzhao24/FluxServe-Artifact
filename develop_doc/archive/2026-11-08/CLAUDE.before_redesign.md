# FluxServe `dp-scheduler`: instructions for Claude

**FlowServe** is the paper's name for this branch of FluxServe: a diffusion-LLM serving system whose block-native engine and train-free request scheduler are designed together.
- **Paper:** OSDI '27, "FlowServe: Efficient Block-Native Diffusion LLM Serving with Intra-Block Preemptive Scheduling". The source is `/work2/11683/mwang26/stampede3/FluxServe/OSDI_2027___FlowServe/main.tex` (not in git), and the source of every number is `sources.md` beside it.
- **Models:**
  - LLaDA2.0-mini (the main model), LLaDA2.1-mini and LLaDA2.2-mini: MoE, block 64;
  - Nemotron-Labs-Diffusion-14B: dense, block 32;
  - Diffusion-Gemma 26B-A4B: MoE, canvas of 256.
- **Platform:** one RTX PRO 6000 Blackwell Server Edition GPU per model (sm_120) on Stampede3. Other targets (B200, H100) are the user's call.
- **Phase:** development is finished (user, 2026-11-01: "我觉得目前develop结束了"). The work is the experiments and the paper:
  - the reruns with baselines that have neither main idea (`develop_doc/experiment.md`);
  - accuracy and SLOs;
  - the paper's baseline text.

## 0. The current engine and its inputs (read before writing any GPU job)

Written 2026-11-06 (user: "你是不是该把就引擎archive掉，然后在CLAUDE.md里写清楚新引擎在哪，配置如何，避免又浪费cu"). RS3 (3686861, 8 node hours) ran Nemotron's short workload on `f502990` with schedules built from a capacity measured on `src_q86`. Its loads were therefore 0.45 C and 1.38 C instead of 0.5 C and 1.5 C. RS3b reruns it.

**One engine for every model and workload.** Its full configuration is in `develop_doc/CONFIG.md`: Section 1 gives each model's exact lane strings, Section 2 the scheduler and inputs, Section 3 the options per model.
- **Code:** `$FS/code/f502990/FluxServe` (commit `f502990`, "fix(fi8): causal rows' split ranges keep FlashInfer's guard"; `code/f502990/COMMIT`). `code/f502990_h100` is the same commit built for H100 (SM90), used only on the user's word.
- **Scripts:**
  - lane script `m8/fused/inside_vl16.sh` → `inside_ov16.sh` (= vl14 / ov14 + `BLENDW`, from 2026-11-06 on; DWS runs with `BLEND=1 BLENDW=0`, no refresh at block boundaries);
  - batch script `m7/lanes5.sbatch`;
  - native scheduler `SITE_ALT=$FS/pyenv/site_q35`.
  The submit script sets `SRCQ` and every entry's `SRC_ALT` to the checkout.
- **FS's lane strings:**
  - short workload: `eng_short` in `m8/rerun/rr_common.sh`;
  - mix: `m7/rm1/run_3687265/LANES` (LLaDA), `m8/rerun/dry_rm2.txt` (Diffusion-Gemma), `m8/rerun/dry_rm3.txt` (Nemotron);
  - the baselines: the same strings through `bsify` (Section 2, rule 4).

| model | R | B_f | FS's engine, besides FP8 KV, `FI8=auto`, `DWP=1` and plans of 2 forwards (`PLANFW=2 LOOKAHEAD=2`) | on the mix, also |
|---|---|---|---|---|
| LLaDA2.0-mini | 1,024 | 128 | fused step and masked head (`FUSED=1 HEADMASK=1`), W4A4 experts on b12x, `SCHEDTOK=8192`, cap 2,048 | `SPLITKV=4096 KVHOST=16384 KVADM=memory`, each request's own cap |
| LLaDA2.1 / 2.2-mini | 1,024 | 128 | fused vocabulary (`FUSEDVOCAB=1`), W4A4 on b12x, `SCHEDTOK=8192`, cap 2,048 | as LLaDA2.0 |
| Diffusion-Gemma | 128 | 32 | `GFULL8=1`, `GFUSED=1 FUSEDOPS=all SCTOPK=64`, W4A4 on CUTLASS; a page pool of 1,088 canvases with recompute preemption (`GPAGED=1 NUMPAGES=1088 PREEMPT=1`) | `GWIN=1 KVBUDGET=1088 KVHOST=1100 KVADM=memory`, graphs at every row count to 32, no `NUMPAGES`/`PREEMPT` |
| Nemotron-14B | 1,024 | 64 | decode graphs at every row count to 64, `FUSEDOPS=qkv,norms`, masked head (`HEADMASK=1`, FS's side only: it needs plans), cap 4,096 | `ROWCAP=1 MAXLEN=32768 SPLITKV=4096 KVHOST=12000 NUMPAGES=16000 KVADM=memory` |

Retraction by priority (`RETRACTPRIO=1`) is on for FS, the Oracle and SPF wherever the engine evicts: Diffusion-Gemma's short workload and every mix.

**Inputs on this engine.** C is the capacity90 of FCFS on FS's engine, 1,000 requests at t = 0. "Checked" is a capacity reference of a job on `f502990`, divided by that C. The full table, with δ, the costs, profiles, Oracle and DWS tables and the SLO references, is `CONFIG.md` §2.2.

| model | workload | data dir | C (req/s) | checked on `f502990` |
|---|---|---|---|---|
| LLaDA2.0-mini | short; Poisson load sweep | `m8/short/llada20_c2k` (sweep schedules `m8/load/llada20_sweep`) | 10.630 | RS1 0.993 |
| LLaDA2.0-mini | ShareGPT load sweep | `m8/load/sharegpt_llada20` (JL1's capacity on `src_q73`) | 4.256 | RL1's `_lsCC` (pending) |
| LLaDA2.1-mini | short | `m8/short/llada21_c2kfv_q73` | 14.568 | RS1 1.015, 1.026 |
| LLaDA2.2-mini | short | `m8/short/llada22_c2kfv` | 22.160 | RS1 0.997 |
| Diffusion-Gemma | short; load sweep | `m8/short/gemma_c2k_fi8` (sweep schedules `m8/load/gemma_sweep`) | 6.059 | RS2 0.983, 1.009 |
| Nemotron-14B | short | **`m8/short/nemotron_c4k_f502`** (from RS3's two references) | 1.163 | RS3 1.016, 0.984 |
| LLaDA2.0 / 2.1 / 2.2 | mix | `m8/mix/llada20_mix_fi8`, `llada21_mix_fi8`, `llada22_mix_fi8` (MX1, on `9b5b5eb`) | 4.866 / 5.513 / 7.101 | RM1 0.983 / 0.995 / RM1b (J5b on `9b5b5eb`: 1.033) |
| Diffusion-Gemma | mix | `m8/mix/gemma_mix` (MG1b, on `9b5b5eb`) | 2.451 | none yet (RM2 has no reference) |
| Nemotron-14B | mix | `m8/mix/nemotron_mix` (MN1d, on `f502990`) | 0.484 | measured on this engine |

- Profiles, Oracle tables and DWS's tables count forwards and blocks, so they carry over to a faster engine. Their names are `SN` in `rr_common.sh`; Nemotron's keep the `nemotron_c4k_q86` name.
- The C, δ and schedules in `m8/short/nemotron_c4k_q86`, `_hl` and `_heavy` are superseded (`SUPERSEDED.txt` there).
- SLO references: Diffusion-Gemma uses `gf`, the current engine's (user, 2026-11-06: "gf，当前引擎测的"). The LLaDA models' (`20`, `21`, `22`) predate `f502990`. RS3b measures all five on `f502990` (`CONFIG.md` §2.2).

**Archived engines: never run them.**
- `$FS/archive/engines_2026-11-06/` holds `src_q`–`src_q89` and the checkouts 022b26a, 1444aad, 9b5b5eb, ac3aca9, b7d62fe, c511867, f32815c, fa25381 and f502990_mp1. Its `README.md` says what each is and how to restore one.
- Old submit scripts that check one of them now refuse, so RM2's lanes are frozen in `m8/rerun/dry_rm2.txt`.

**Rules (they would have saved RS3).**
1. **C belongs to an engine.** A job's schedules come from a C measured on the job's own commit and on the lane variables that change speed. Before writing a job, find its row above. A new engine or setting has no row until a capacity reference exists on it. Then either:
   - take C and δ from a finished job's references on the CPU (`m8/short/capacity90.py`, `m5/step_const.py`, `flux-scheduler/tools/rebase_scenarios.py`; the recipe is in `m8/short/nemotron_c4k_f502/SOURCE.txt`), with no calibration job; or
   - run the capacity reference first and rebuild the schedules before any load point runs.
2. **Every job carries or cites a capacity reference on its engine.** `m8/sched/sched_read.py` compares it with the C of the run's own data dir, read from `LANES`, not with a constant.
3. **Check the lanes before submitting and the servers after they start.** First run `python3 m8/rerun/actual_cfg.py --dry <name>=<DRY output>`, then `actual_cfg.py <run dir>`. The second reads each server's own start-up Config: plan forwards, R, B_f, masked head, fp8 kernel and checkout.
4. **Time limits.**
   - Short workload: as long as the earlier job (RS1–RS3 ran within 3% of JH2, J3c and J4b).
   - Mixed workload with the block-synchronous baselines: 1.3–2.7× the earlier job per server (RM1 against J5b), so about twice the earlier job.
   - A submitted job's limit cannot be raised.
5. **SUs.**
   - Charge `TG-CIS250367`, 2 SUs per rtx-small node hour; read `/usr/local/etc/taccinfo` before planning a queue.
   - qvrtx allows one running and two submitted jobs per user.
   - The chain `m8/rerun/chain_rr3.sh <names>` submits, at each free place, the first name whose `DRY=1` passes.

## 1. Documents

| file | holds |
|---|---|
| `CLAUDE.md` (this file) | the current engine (Section 0); rules; short summaries of the engine and the scheduler, with the code's layout (Sections 3–4); standing decisions; how to run; pitfalls |
| `develop_doc/CONFIG.md` | the source of truth for what a job runs: the engine (§0), each model's lane strings (§1.1–§1.5), the policies' lane variables and flags (§2.1), the inputs per model and workload with their capacity checks and the SLO references (§2.2), the options per model (§3). Read it before writing any job. |
| `develop_doc/spectrum.md` | what the system is made of: the two core techniques and the rule that keeps them out of every baseline (§0); the scheduler: where it runs, the three estimation stages and what each needs, the formula, each plan's decisions, the other policies (§1); the engine: the runtime, the plan loop, the memory path, the options per model (§2); the GPU kernels (§3); each model's optimizations (§4); the code map (§5) |
| `develop_doc/experiment.md` | the experiments: settings, protocol, the current campaign's jobs and decisions |
| `develop_doc/result.md` | the current results per model |
| `develop_doc/dev_note.md` | prior art per mechanism (rule 1) |
| `develop_doc/archive/` | history, never current (below) |
| `$FS/archive/engines_2026-11-06/` | the archived trees and checkouts (Section 0) |
| `$FS/archive/doc_backups_2026-11-06/` | the `*.before_*` working copies of the documents |

The archive in `develop_doc/archive/` holds:
- `2026-11-06/`: `CLAUDE`, `CONFIG`, `experiment` and `result` exactly as they were before the 2026-11-06 restructure (`*.before_restructure.md`), with the trees, the earlier engines, inputs, options and jobs;
- `2026-11-01/final/`: the last version of each document retired on 2026-11-01:
  - `dev_guide.md` (design, environment, findings 10.245–10.258);
  - `status.md`, `setting.md`, `paper_plan.md`, `paper_narrative_notes.md`;
  - the full `result.md` of that day;
- `dev_guide_findings_10.001-10.199.md`, `dev_guide_findings_10.200-10.244.md`: the earlier findings;
- `result_historical.md`, `experiment_superseded.md`, `dev_guide_superseded_design.md`, `roadmap.md`, `instance.md`;
- the snapshots `2026-10-31/` and `2026-11-01/`.

Code comments are self-contained since 2026-11-06 (user: "我希望注释完全不依赖外部文档"): they cite no document, job or tree. Older documents and commits cite the retired design document as "dev_guide §N"; its sections are in these files under `develop_doc/archive/`:

| sections | file |
|---|---|
| §10.1–§10.199 | `dev_guide_findings_10.001-10.199.md` |
| §10.200–§10.244 | `dev_guide_findings_10.200-10.244.md` |
| §1, §2, §4, §5, §6.1–§6.3, §6.10, §9, §10.245–§10.258, §11 | `2026-11-01/final/dev_guide.md` |
| §3, §6.4–§6.9, §7, §8 | `dev_guide_superseded_design.md` |

## 2. Rules

1. **Prior art before building.** Search FluxServe upstream, other serving systems (code, merged and open PRs) and papers. Write the findings with links into `dev_note.md`, and name the reference you follow and what you adapt. Then implement.
2. **Train-free.** Counting, retrieval, least squares, DP over the serving model's own signals. No gradient descent, no extra model.
3. **Evidence.** Every number comes from a finished run and names its job. Mark estimates and simulator results as such. Never quote a running job.
4. **Baseline and method.**
   - The baselines have neither main idea (user, 2026-11-05: "load-aware progressive scheduling和preemptive micro-batching是我们的main idea ... 我们的baseline和任何参与对比的算法都不能有这两个"; `CONFIG.md` §2.1):
     - FCFS and DWS run block-synchronous (`--decode-plan-forwards 0`) with R = B_f;
     - SPF and MLFQ run block-synchronous with FS's R;
     - Nemotron's baselines run without the masked head;
     - everything else is FS's engine.
   - The Oracle is FS's upper bound, not a baseline.
   - The complete method FS runs without the guard. Report the mean latency, the P90 and the SLO attainment. The P99 and the guard belong to their own secondary section (user, 2026-10-31).
   - Check outputs for every engine change: GSM8K, and identical texts one request at a time.
5. **Documents.** After each job:
   - write its results into `result.md` (the model's section);
   - record the job and any decision in `experiment.md`;
   - update the memory.

   When an engine, scheduler setting or input changes, update `CONFIG.md` in the same step. Repository documents are in English; reply to the user in Chinese.
6. **Git.**
   - Commit only when asked, with code and documents in separate commits.
   - Research branches go only to the private remote `private` (github.com/meiling0131/FluxServe-research). Never push research code to `origin` (a public fork) or `upstream` (FLX-OSS), and never change a repository's visibility.
   - FluxServe changes come in as code only, never by rebase, merge, cherry-pick or fetch of FluxServe history.
7. **Cluster:** Section 6.
8. **Fixed by the user:** LLaDA's block length 64; decide the schedule first and the backend second; keep runs minimal ("跑太多没有意义").

## 3. The engine: what is implemented

`develop_doc/spectrum.md` describes the engine: the block-native runtime and the plan loop (§2.1–§2.2), the memory path (§2.3), the options per model (§2.4), the GPU kernels (§3) and each model's optimizations (§4).
- **In short:** a row is one block of L queries over paged FP8 KV; a plan is 2 forwards; R residents share B_f forward rows and pause mid-block with their KV on the device; plans carry decode with prefill; attention runs on FA4 or fi8, chosen per forward; experts are NVFP4 W4A4. On the mix the engine adds memory admission, retraction by priority, a host KV tier and SplitKV.
- The device plan loop (`--decode-device-loop`) exists but is off in every configuration; the host plan loop runs.
- **Numerics:** the evaluation runs the fast mode, whose results depend on the batch. The paper (`sec:runtime`) describes an exact, schedule-invariant mode beside it. `launch.py` has no flag for that mode, which is out of scope (Section 5).
- Every run sets `NOPOLICYLOG=1`: the policy log (`FLUX_POLICY_LOG`) slows FS 3–14% near saturation (DG1 = 3667170).

## 4. The scheduler: what is implemented

`develop_doc/spectrum.md` §1 describes the scheduler: where it runs, the three estimation stages and what each needs, the formula with every term, flag and input file, what each plan decides, and the other policies.
- **One priority formula on every workload** (user, 2026-10-28 and 10-31): q_r = c(r)/δ + w·d̂_r, smaller first. Its terms are the waiting prefill c, the context-priced decode estimate d̂ and the recent row contention w. Every FS run since JH2, RS1–RS3 included, carries the whole formula (tags `_pf_cc_rc`).
- The decode estimate is refined in three train-free kNN stages: the prompt vector at arrival, the mask vector after the first denoising forward, and a blend at every block boundary.
- The Oracle (FS's formula and engine, with the true remaining forwards) is FS's upper bound, not a baseline. The baselines and the guard (γ-Boost, the P99 section only) are in Section 2 rule 4, `CONFIG.md` §2.1, and `spectrum.md` §0 and §1.5.

**Code** (reorganised 2026-11-02; user: "我们改过的代码放进flux-kernel，我们的scheduler放进flux-scheduler").
- The request policy: `flux-scheduler/python/flux_policy/` (`policy.py` with the parameters `prefill_cost`, `context_cost`, `row_contention` and the hooks `observe_plan`, `started`; `neighbors.py`). The package `flux_policy` is put on the path by `fluxserve/__init__.py` and `test/runtime/conftest.py`. Its offline tools (profiles, costs, the Oracle, schedules rebased to C, the simulators) are in `flux-scheduler/tools/`.
- The native scheduler: `flux-scheduler/` (C++ core and bindings, package `flux_scheduler`). Its build is `pyenv/site_q35`, from the C++ of `91ec4bf`, unchanged since.
- The adapter: `backend/engine/scheduler_adapter.py` (`PolicySchedulerAdapter`; the memory admission is in `PagedSchedulerAdapter`).
- The engine loop: `backend/engine/async_llm.py`.
- The runners, one package per model family under `backend/execution/runners/`: the runner on each attention backend (`fa4.py`, `flashinfer.py`); the family's part of the shared plan loop (LLaDA's `plan_decode.py`, Nemotron's and Diffusion-Gemma's `plan.py`); helpers in `utils.py` (LLaDA's; Nemotron's row states and paged metadata); the dense runners and sampling in `block_diffusion.py`. Besides: LLaDA's `device_plan.py` and `forced_plan.py`, Diffusion-Gemma's `serving.py`, and Nemotron's self-speculative paged runner `self_spec.py` (split out of `nemotron/fa4.py` on 2026-11-06, behaviour unchanged).
- Kernels: `flux-kernel/python/flux_kernel/` (CUDA, Triton).
  - `attention/` holds the E4M3 casts and FlashInfer's SM120 FP8 FMHA adapted (`sm120_fp8`).
  - FA4 as the engines run it (flash-attention PRs #2980 and #2954) is vendored as `flux-kernel/python/flash_attn/cute`.
  - Provenance and licenses are in `flux-kernel/third_party/`.
  - Diffusion-Gemma's tuned MoE table is in `backend/layers/moe/fused_moe_triton/configs/`. Only the Triton fused-MoE kernel reads it, and the W4A4 experts bypass that kernel. The fp8 kernel table is in `backend/layers/attention/tables/`.
- The load clients (`calib_client.py`, `online_client.py`): `tools/sched/`.
- The launch flags: `python/fluxserve/cli/launch.py`.
- The synthetic-trace benchmark (`fluxserve bench_synthetic`, commit `40278c9`, after `f502990`; `docs/guides/benchmark.md`) is benchmark-only and off unless its flags are given.

## 5. Standing decisions (do not re-ask)

**Engines.**
- Engines are frozen with FP8 KV and NVFP4 W4A4 experts wherever GSM8K holds within 0.02 of BF16 (2026-10-25).
- Output caps: 2,048 for short requests, 4,096 for Nemotron's short requests; on the mix each request keeps its own cap (up to 16,384 for long outputs).
- Every model runs commit `f502990` (`code/f502990`) since 2026-11-05, with the lane strings of `CONFIG.md` §1. The trees and older checkouts are archived (`$FS/archive/engines_2026-11-06/`). Which engine and which inputs a job uses must always be clear: Section 0.
- Diffusion-Gemma takes all fusions, the CUTLASS MoE, B_f 32 and top-64 self-conditioning. The vLLM comparison is reported at equal numerics separately.
- Nemotron takes decode graphs at every row count (1–64), plans of 2 forwards, `--fused-ops qkv,norms`, the masked head and fi8 with its causal split fix. Its mix keeps B_f 64 (user, 2026-11-05: "算了就64吧"; NB32's B_f 32 is an analysis).
- The team's base settings (for example the 5% memory reserve) stay untouched.

**Method.**
- FS is the three stages in the one formula, without the guard.
- R = 1,024 is the main configuration of ordinary inference (Diffusion-Gemma: 128).
- Probes are a measured alternative that no deployment uses (removed from the paper).
- I-DLM is not evaluated.

**Evaluation.**
- The design is in `experiment.md`:
  - heavy load in the main results (five settings);
  - the light load from LLaDA2.0 alone;
  - the P99 and the guard as a secondary section;
  - the mix on all five models.
- Every model runs on its newest engine with the newest scheduler.
- **Agents and exact mode are out of scope** (user, 2026-11-04: "agent和exact mode都不用管了"). There are no agent runs or redesign (JA1 is the last), no exact-mode implementation or capacity run, and the paper's `\tbr` markers for them are not chased.
- **What remains** (user, 2026-11-04: "跑完nemotron呢可以去测一下所有model的：准确率，短负载和混合负载如果需要llm判断的则用llm判断，以及slo，别的就没事了"; 2026-11-05: "五个模型全部重跑"): nothing beyond the following.
  - The reruns on `f502990` with baselines that have neither main idea. Their status and job ids are in `experiment.md`.
  - Then every model's accuracy on the short and the mixed workloads (an LLM judge where the task needs one) and the SLOs.
  - The paper's baseline text (§6.1).

**Paper.**
- Current data only, with missing runs as blue `\tbr`, and about 20 pages (user, 2026-10-30: "适当缩减到20页左右最好"; 2026-11-01: "整篇文章整理到20页，因为osdi只能有12页对吧"; OSDI's body limit is 12 pages plus references).
- Ken's Figure 1 (FCFS / block-boundary / intra-block preemption) was removed on 2026-11-03 (user). The background figure is block-diffusion decoding alone, `figures/block_diffusion.pdf`, drawn with sysfig (`m8/paper/fig_block_diffusion.py`; `sources.md` S91), with no image-diffusion or serving-components panels. Ken's workload figure stays unless the user asks.
- Data plots and schematics follow the yis-paper-figure skill since 2026-11-02 (`m8/paper/sysfig.py`: open frame, one framed legend bar, printed size, a bare `\includegraphics`). They carry no sentences or section numbers inside and are rendered before reporting.

**Working.**
- Charge `TG-CIS250367`; switching projects is the user's call.
- Run only what the user asks on the GPU.
- Make paper edits in the local `main.tex` (backup, scratch compile), with sources in `sources.md`.

## 6. How to run

**Jobs.**
- **Submit script:** `m8/<area>/submit_<name>.sh`. Its header holds the purpose, the user's words, the reading rules and the decision, written before the job. Its reader is also written before the job runs.
- **Submitting:**
  - from login2 (a chain on login1 hung on 10-23; the rerun submit scripts refuse login1), with `export SBATCH_ACCOUNT=TG-CIS250367`;
  - `sbatch -t <limit> m7/lanes5.sbatch`, with a limit long enough by Section 0, rule 4 and distinct from every limit used since 2026-10-18 (check `sacct -S 2026-10-18 -o timelimit` and the scripts). The rule is kept for the older chains, which found their jobs by time limit; `chain_rr3.sh` counts queued jobs and does not need it;
  - never `sbatch --export`.
- **The partition:** `rtx-small` (qvrtx) allows one running and two submitted jobs per user.
  - The chain `m8/rerun/chain_rr3.sh <names>` (run on login2 with `nohup setsid`) submits, at each free place, the first name whose `DRY=1` passes. A name that is not ready is passed over.
  - Its log is `m8/rerun/chain_rr.log`.
  - Stop a chain by its PID, and never edit a running chain's script.
- **Lanes:**
  - `LANE0` / `LANE1` are `;`-separated entries of lane variables, with no spaces inside a value (use commas: `CAPBS=1,2,4`) and no `;` inside an `@` entry;
  - `VAR=$OUT/...` reaches the image unexpanded;
  - `PRETEST` gates every job; `DRY=1` prints the lanes.
- **Inside script:** `m8/fused/inside_vl16.sh` → `inside_ov16.sh` for every model and policy (jobs up to RM1 ran `inside_vl14.sh`, the same without `BLENDW`). Its header and the older headers it quotes document each variable (`PROFILE` plan timing, `NOPOLICYLOG`, `PRIORTABLE`, `AGING`, `MLFQQ`, ...).

**Code and commits** (user, 2026-11-01: "能不能别用树跑了，就用当前的repo去跑实验").
- One repo for every model. Develop in the worktree `/scratch/11683/mwang26/fluxsched/repo` (branch `unified`), then fast-forward `attention` in `/work2/11683/mwang26/stampede3/FluxServe` to it. Commit with the user's OK.
- A job runs from a detached checkout of a commit, set by the submit script as `SRCQ=$FS/code/<sha>/FluxServe`.
  - Make the checkout with `git worktree add --detach $FS/code/<sha>/FluxServe <sha>`, and write a file `code/<sha>/COMMIT` (`git log -1 --format='%H %s'`).
  - Copy flux-kernel's built objects while their sources are unchanged: activation, rope and moe as `.so`, `.o` and the `.build` stamp, plus `rmsnorm_fused_parallel.so` alone, from a checkout whose job built them in the container. Use plain `cp`, so that they are newer than the sources.
  - Without the stamp, or older than the sources, every job rebuilds them at first use, and two lanes rebuilding at once can load a half-written library (PM1's n0, 2026-11-02).
- Never edit the checkout or the scripts of a running or pending job. Results from different commits are usable when the engine and scheduler settings match.
- The trees `src_qNN` and the older checkouts are archived (`$FS/archive/engines_2026-11-06/`). Never run them, and make no new trees.
- Never build in the `/work2` tree.
- A commit carries its kernels since the 2026-11-02 reorganisation: no overlay goes on PYTHONPATH (`FA4PAGED`'s BF16 paged-KV overlay, unused by the current configurations, excepted).

**Tests.**
- The login-node suite runs one file per process: `m7/debug/run_suite_login.py`, `m7/debug/suite_by_file.sh`.
- There is no Apptainer on login nodes (it fails silently after the banner): run image work on compute nodes (`skx`, `icx` for CPU jobs).

**Readers.** Run them with a python that has numpy (`env PYTHONPATH=pyenv/plot pyenv/sglang_0522/bin/python <reader> ...`, or `pyenv/vllm_0320/bin/python`; the system python3 has none).
- `m8/sched/sched_read.py main <run dirs> --model 20|20h|21|22|g|n|nf` for the short workload. It pools several jobs' dirs, and `p0` reads P0.
  - `nf` is Nemotron on `nemotron_c4k_f502` (RS3b, tags `_mnf`).
  - Its (v2) compares the capacity references with the C of the run's own data dir, read from `LANES`.
  - Its SLO reference is that of the run's own engine, chosen by the data dir (`SLO_KEY`: `gemma_c2k_fi8` → `gf`, `nemotron_c4k_f502` → `nf`, otherwise the model's key). The output names the reference it used.
- `sched_read.py mix [--tagx y]` for the LLaDA mix (`--tagx y` reads RM1b's `_y` reruns of RM1's servers); `m8/mixgn/j6b_read.py g|n` for the Diffusion-Gemma and Nemotron mixes.
- `m8/load/jl1_read.py` and `jg1_read.py` for the load sweeps.
- `m8/sched/acc_table.py` for accuracy (GSM8K, BigCodeBench); `m8/judge/` for the LLM judge, the results table and the SLO table.
- `m8/rerun/actual_cfg.py` for each server's actual configuration against `CONFIG.md` §2.1.
- `m8/mixgn/hidden_tokens.py` for hidden-token runaways.
- `m8/short/nf_sloref.py` and `light_sloref.py` write a light run's SLO reference into `m8/sched/slo_ref.json` (RS3b's `_<m>fslt` / `_nfslt`).

**Environment.**
- **Image:** `docker://flxoss/fluxserve:v0.1-cu130-sm120` (torch 2.11, CUDA 13.0). The SIF is `$FS/containers/fluxserve_v0.1-cu130-sm120.sif`.
- **Running in the image:** on compute nodes, `module load tacc-apptainer/1.4.1` and `apptainer exec --nv --cleanenv -B /work2,/scratch --env CUDA_VISIBLE_DEVICES=N $SIF /opt/venv/bin/python ...`.
- **Native scheduler build:** `pyenv/site_q35`, set through `SITE_ALT`.
- **Paths:**
  - `$FS = /scratch/11683/mwang26/fluxsched/` holds outputs, checkouts, data and profiles. Scratch purges files after about 10 days without access, and `/work2` is out of inodes on its MDT0.
  - Weights are in `HF_HOME=/scratch/11683/mwang26/hf_cache`; on login nodes use `HF_HUB_DISABLE_XET=1` and `RAYON_NUM_THREADS=1`.
- **Balance:** `/usr/local/etc/taccinfo` (2 SUs per rtx-small node hour).

## 7. Pitfalls

**Editing.**
- Assert that every `str.replace` or regex anchor is present and non-empty, and check every match. On 2026-11-01 a regex edit also replaced chain66's queue update and would have resubmitted one job forever.
- Check a job's outputs, not only its exit code. LLaDA2.0's DWS job died at Python start and still printed "exit 0".

**Reading.**
- Do not read a scenario that is still running. Login-node reads of files a job writes can be stale (Lustre).
- Policy logs: request ids recur in the next scenario of the same server, so cut windows at each scenario's start.
- Below capacity, a run's mean follows its total work (W4A4 and FP8 numerics depend on the batch), and near saturation the queue amplifies small delays. Compare arms on one GPU: the two GPUs of a node differ 10–13% between runs.

**Running.**
- **Inputs from another engine.** On 2026-11-06 RS3 found its loads 8–12% light: the schedules' C (1.056) had been measured on `src_q86`, two engines before `f502990`. Eight node hours ran at 0.45 C and 1.38 C, and RS3b reruns them. See Section 0, rule 1.
- **Mixed-workload time limits.** RM1 (limit 11:13) needed about 16 h on one GPU. The block-synchronous baselines drain long overloads 1.3–2.7× slower than the earlier baselines did, so RM1b reruns the rest. See Section 0, rule 4.
- **Readers' constants go stale.** `sched_read.py`'s constant C for Diffusion-Gemma (5.899) flagged RS2's references as "loads moved" wrongly. Its (v2) now reads the run's own C.
- Host–device syncs per step cost throughput: test per-step code under `torch.cuda.set_sync_debug_mode("error")`. Run servers with `OPENBLAS_NUM_THREADS=1`.
- Every run sets `NOPOLICYLOG=1`. The policy log slows FS 3–14% near saturation (DG1), and FCFS writes none, so it biases every comparison against the policy.
- `RETRACTPRIO=1` on an MLFQ, FCFS or DWS lane makes the server refuse to start: `launch.py` allows it only with `--request-policy` srpt, oracle or spf, and only with a host tier or recompute preemption.
- Use `m7/lanes5.sbatch`: `lanes4` runs every `@` bench on GPU 0.
- In a PRETEST, compile-check each new kernel configuration for every cache dtype. New attention kernels must fall back on shapes they do not support, because Diffusion-Gemma's start-up probe runs small pages.
- The server renames its process (`setproctitle`): stop it by its process tree, not by `--port`.
- vLLM refuses diffusion requests that set a temperature other than 1.0 or a seed: use `m7/vllm/vllm_client.py`.
- Below 2.87 req/s, rebase BurstGPT with `--bgpt-ref-capacity C` after the default 2.87, so that the windows are thinned for C and keep their 45 and 35 minutes instead of stretching (`m8/short/inputs_step2.sh`).

**Environment.**
- The HF reference model is wrong in the container (transformers 5.17): use FluxServe's own forward for traces.
- `flux_scheduler` does not import in the conda env: run native-scheduler tests in the image or through the login-node suite.
- Triton's interpreter truncates BF16: use it to check a kernel's indexing, not its numerics.
- A W4A4 engine is not bitwise reproducible across servers.
