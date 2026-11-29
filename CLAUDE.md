# FluxServe `dp-scheduler`: instructions for Claude

**FlowServe** is the paper's name for this branch of FluxServe: a diffusion-LLM serving system whose block-native engine and train-free request scheduler are designed together.
- **Paper:** OSDI '27, "FlowServe: Efficient Block-Native Diffusion LLM Serving with Intra-Block Preemptive Scheduling". The source is `/work2/11683/mwang26/stampede3/FluxServe/OSDI_2027___FlowServe/main.tex` (not in git), and the source of every number is `sources.md` beside it.
- **Models:**
  - LLaDA2.0-mini (the main model), LLaDA2.1-mini and LLaDA2.2-mini: MoE, blocks of 32 at B_f 256 from 2026-11-09 on (the earlier campaign: 64 at B_f 128);
  - Nemotron-Labs-Diffusion-8B: dense, block 32, in diffusion mode without self-speculation; it replaces from 2026-11-08 the 14B, which ran the earlier campaign (Section 5);
  - Diffusion-Gemma 26B-A4B: MoE, canvas of 256.
- **Platform:** one RTX PRO 6000 Blackwell Server Edition GPU per model (sm_120) on Stampede3. Other targets (B200, H100) are the user's call.
- **Phase:** the experiments and the paper, redesigned on 2026-11-08 (`develop_doc/experiment.md`):
  - four workloads (chat, reasoning, mixed, agent) on the commit after `f502990` that adds the block-boundary row option, Continuum's time-to-live, LLaDA2.2's own template, the agent replay's tool times, Nemotron-8B's lanes, the 2026-11-08 review's fixes and the fused commit (Section 0; `experiment.md` §6);
  - nothing runs until the user has reviewed the documents (user: "你设置好spectrum以及experiment.md, claude.md,我确认后继续");
  - the earlier campaign (the short and mixed workloads against block-synchronous baselines) is done, and its results stay in `result.md` as the reference.

## 0. The engine and its inputs (read before writing any GPU job)

This section names the engine and the inputs every job uses (user, 2026-11-06: "你是不是该把就引擎archive掉，然后在CLAUDE.md里写清楚新引擎在哪，配置如何，避免又浪费cu").

**The design of 2026-11-08** (`develop_doc/experiment.md`) runs on **`unified` at `472db54`** (checkout `code/472db54`, native site `pyenv/site_q36`; first jobs in `result.md`, "The new commit's first jobs") (`experiment.md` §6). After `f502990` it holds `40278c9` (the synthetic benchmark), `d78207a` (comments; Nemotron's modules split), `3f18660` (the design's options), `94d44fc` and the review's fixes and refactor up to `0dbc865`, the fused commit `c8fee26`..`88d63b0` (`experiment.md` §6, item 11), and `abd2384` (the user's decisions of 2026-11-09: Continuum's last resort and Diffusion-Gemma's embedding scale; item 12). Its jobs are `m8/gate`'s NB1 (the checkout and the container's native build) and G1 (the first GPU gate). It keeps `f502990`'s engine per model (the table below) and adds:
- block-boundary rows: R > B_f residents whose rows change only when a block ends (MLFQ, Autellix's PLAS, the ablation);
- Continuum's time-to-live for a session's KV during its tool call;
- LLaDA2.2 rendered with its own chat template;
- the agent replay client with tool-call durations;
- Nemotron-8B's lane strings;
- the checks (`bsify`, `rr_check_lanes`, `actual_cfg.py`) for the new execution of the baselines;
- the review's fixes: the requeue gate and order, retracted requests by priority, no silent livelock, load-backs kept, the host copy released after a load-back, FS's row contention over decode rows, LLaDA's router in fp32, Diffusion-Gemma's sampler without +inf noise, incremental detokenization, a failing row that fails alone, δ required (`experiment.md` §6, item 11);
- the fused commit (`--decode-fuse-commit`, `--decode-fuse-rows`): a block's commit in the forward of the next block's first step, off by default and on for every policy once its gate holds (Section 3; `experiment.md` §3).

Every C is measured on that commit, and no job of the new design runs before it exists. SGLang, the external baseline, is one build, "SGLang 0.5.22 + PR #48943 (6dda4e7d2)", for all five models, in its own venv under `/scratch` (`experiment.md` §6, item 8).

**Before its first job:** a detached checkout `code/<sha>/FluxServe`; the native scheduler built from it in the container into `pyenv/site_q36` (a CPU job; the login-node build `$FS/build/site_unified` serves the CPU tests only); and flux-kernel's CUDA ops (activation, MoE, RoPE) built once on that checkout. Their build stamp now hashes the sources, flags and nvcc, so `code/f502990`'s objects and stamps no longer count; later checkouts of the commit copy them from its own build (Section 6).

**The earlier campaign's engine and inputs**, commit `f502990` (`code/f502990/FluxServe`) with the short and mixed workloads' data dirs, their C and their checks, are in `develop_doc/archive/2026-11-08/CLAUDE.before_redesign.md` §0 and in `CONFIG.md` §1–§2.2. `code/f502990_h100` is the same commit built for H100 (SM90), used only on the user's word.

**Scripts** (the earlier campaign's, then the new design's lane script):
- lane script `m8/fused/inside_vl16.sh` → `inside_ov16.sh` (DWS runs with `BLEND=1 BLENDW=0`, no refresh at block boundaries);
- batch script `m7/lanes5.sbatch`;
- native scheduler `SITE_ALT=$FS/pyenv/site_q35`;
- the new design's lane script `m8/fused/inside_vl17.sh` → `inside_ov17.sh` (`BBROWS`, `KVHOSTKEEP`, `SESSION_TTL`, `LBLOCK`, `NEMOHF`, `TOOLTIMES`, `FUSECOMMIT`, `FUSEROWS`), checked by `m8/rerun/rr_common.sh` and `actual_cfg.py` with `RR_EXEC=plans2`, the default. It stops a lane whose `PREFILLCOST`, `CTXCOST` or `BOOST` lacks `BOOSTMS`, or whose `KVHOST` lacks `KVADM=memory`, before the server starts.

The submit script sets `SRCQ` and every entry's `SRC_ALT` to the checkout.

| model | R | B_f | FS's engine, besides FP8 KV, `FI8=auto`, `DWP=1` and plans of 2 forwards (`PLANFW=2 LOOKAHEAD=2`) |
|---|---|---|---|
| LLaDA2.0-mini | 1,024 | 256 (blocks of 32) | fused step and masked head (`FUSED=1 HEADMASK=1`), W4A4 experts on b12x, `SCHEDTOK=8192`, cap 2,048 |
| LLaDA2.1-mini | 1,024 | 256 (blocks of 32; BL2 checks it) | fused vocabulary (`FUSEDVOCAB=1`), W4A4 on b12x, `SCHEDTOK=8192`, cap 2,048 |
| LLaDA2.2-mini | 1,024 | 256 (BL2 checks it against 128) | as LLaDA2.1, in blocks of 32 (`LBLOCK=32`) and rendered with its own chat template (new commit) |
| Diffusion-Gemma | 128 | 32 | `GFULL8=1`, `GFUSED=1 FUSEDOPS=all SCTOPK=64`, W4A4 on CUTLASS; a page pool of 1,088 canvases with recompute preemption (`GPAGED=1 NUMPAGES=1088 PREEMPT=1`) |
| Nemotron-8B | 1,024 | by measurement (`experiment.md` §7) | diffusion mode, threshold 0.9, decode graphs at every row count up to B_f, `FUSEDOPS=qkv,norms`, the masked head (`HEADMASK=1`) for every policy, cap 4,096; lane strings to write (`NEMOHF`) |

- Every compared algorithm runs this engine with plans of 2 (Section 2, rule 4; `experiment.md` §3).
- The agent workload takes JA1's memory path (the prefix cache and memory admission), with the host tier set the same for every policy (`experiment.md` §2). Chat, reasoning and mixed take the earlier short workload's.
- Retraction by priority (`RETRACTPRIO=1`) is on for FS, the Oracle and SPF wherever the engine evicts.

**Inputs.** None yet: each model's C per workload, its δ and costs, and the schedules are measured and built on the new commit (`experiment.md` §2 and §7).
- FS's profiles and DWS's tables for chat, reasoning and mixed come from each model's 614 calibration traces of the earlier short workload (`CONFIG.md` §2.2). The exceptions are LLaDA2.2, traced again with its own template, and Nemotron-8B, traced first.
- Profiles, Oracle tables and DWS's tables count forwards and blocks, so they carry over to a faster engine.
- SLO references: each model takes the larger of its earlier engine's reference and `f502990`'s (user, 2026-11-07: "slo参考选大的那个就行"): `20`, `21`, `22` and `g_f502990`. Nemotron-8B gets its own, and so does LLaDA2.2 with its own template.

**Archived engines: never run them.**
- `$FS/archive/engines_2026-11-06/` holds `src_q`–`src_q89` and the checkouts 022b26a, 1444aad, 9b5b5eb, ac3aca9, b7d62fe, c511867, f32815c, fa25381 and f502990_mp1. Its `README.md` says what each is and how to restore one.
- Old submit scripts that check one of them now refuse, so RM2's lanes are frozen in `m8/rerun/dry_rm2.txt`.

**Rules (they would have saved RS3).**
1. **C belongs to an engine.** A job's schedules come from a C measured on the job's own commit and on the lane variables that change speed. Before writing a job, find its inputs (above, or for the earlier campaign `CONFIG.md` §2.2). A new engine or setting has none until a capacity reference exists on it. Then either:
   - take C and δ from a finished job's references on the CPU (`m8/short/capacity90.py`, `m5/step_const.py`, `flux-scheduler/tools/rebase_scenarios.py`; the recipe is in `m8/short/nemotron_c4k_f502/SOURCE.txt`), with no calibration job; or
   - run the capacity reference first and rebuild the schedules before any load point runs.
2. **Every job carries or cites a capacity reference on its engine.** `m8/sched/sched_read.py` compares it with the C of the run's own data dir, read from `LANES`, not with a constant.
3. **Check the lanes before submitting and the servers after they start.** First run `python3 m8/rerun/actual_cfg.py --dry <name>=<DRY output>`, then `actual_cfg.py <run dir>`. The second reads each server's own start-up Config: plan forwards, R, B_f, masked head, fp8 kernel and checkout.
4. **Time limits.**
   - Estimate a job from the earlier jobs' elapsed times (`experiment.md` §7).
   - With the block-synchronous baselines, a mixed-workload server ran 1.3–2.7× the earlier job's (RM1 against J5b), and RM1 reached its limit.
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
| `develop_doc/experiment.md` | the 2026-11-08 design: models, workloads, policies, the engine work, protocol, plan, open items and the decisions in force (the earlier campaign is in its archive copy) |
| `develop_doc/result.md` | the current results per model |
| `develop_doc/dev_note.md` | prior art per mechanism (rule 1) |
| `docs/guides/scheduler.md`, `flux-scheduler/profiles/`, `experiments/` | for other people (2026-11-12; user: "别人能直接用的那种"): how to launch the scheduler per model, the five models' profiles and costs, and a copy of the main experiments' scripts and inputs with `FLUX_EXP_ROOT` in place of `$FS`. The jobs still run the originals under `$FS/m8`; `experiments/` is a copy made on 2026-11-12 (same relative paths, `experiments/README.md`), so a change to an original that others need is copied there and its `DRY=1` output compared again |
| `develop_doc/archive/` | history, never current (below) |
| `$FS/archive/engines_2026-11-06/` | the archived trees and checkouts (Section 0) |
| `$FS/archive/doc_backups_2026-11-06/` | the `*.before_*` working copies of the documents |

The archive in `develop_doc/archive/` holds:
- `2026-11-08/`: `CLAUDE`, `CONFIG`, `experiment` and `spectrum` as they were before the 2026-11-08 redesign (`*.before_redesign.md`), with the earlier campaign's engine and inputs, its job table, DP1 and the older decisions;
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
   - No compared algorithm has either main idea (user, 2026-11-05: "load-aware progressive scheduling和preemptive micro-batching是我们的main idea ... 我们的baseline和任何参与对比的算法都不能有这两个"; 2026-11-08: "baseline的fcfs是T=2 但不带抢占（R = B），其他算法（dws）等，则没有progressive scheduling，只有一次" and "那也只能块抢占，因为我们的main contribution就是intra-block的抢占"; `experiment.md` §3, `CONFIG.md` §2.1):
     - every baseline runs plans of 2 forwards with decode with prefill;
     - FCFS, DWS, SPF and Continuum at R = B_f, so nothing is preempted;
     - MLFQ and Autellix's PLAS at FS's R, with a resident's row changed only when its block ends (`--block-boundary-rows`, `BBROWS=1`);
     - a baseline that estimates (DWS) estimates once, at admission;
     - SPF, Continuum and Autellix run on the agent workload only, and SGLang 0.5.22 is the external reference on every workload;
     - everything else is FS's engine, Nemotron's masked head included.
   - The earlier campaign's baselines were block-synchronous (`--decode-plan-forwards 0`): FCFS and DWS at R = B_f, SPF and MLFQ at FS's R, Nemotron's without the masked head.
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
8. **Fixed by the user:** LLaDA's block length 64 (LLaDA2.2: 32; user, 2026-11-08: "可以，同意"); decide the schedule first and the backend second; keep runs minimal ("跑太多没有意义").

## 3. The engine: what is implemented

`develop_doc/spectrum.md` describes the engine: the block-native runtime and the plan loop (§2.1–§2.2), the memory path (§2.3), the options per model (§2.4), the GPU kernels (§3) and each model's optimizations (§4).
- **In short:** a row is one block of L queries over paged FP8 KV; a plan is 2 forwards; R residents share B_f forward rows and pause mid-block with their KV on the device; plans carry decode with prefill; attention runs on FA4 or fi8, chosen per forward; experts are NVFP4 W4A4. On long contexts (the earlier mix; the agent workload) the engine adds memory admission, retraction by priority, a host KV tier and SplitKV.
- Every paged runner (LLaDA on FA4 and FlashInfer, Nemotron and its self-speculation, I-DLM, Diffusion-Gemma) runs a plan through one skeleton (`execution/runners/paged_plan.py`) with one KV-space ledger (`kv_ledger.py`) and one block-completion helper. A row that cannot go on fails alone (`finish_reason` "error"); the plan's other rows go on.
- The device plan loop is removed on the new commit; the host plan loop is the only one.
- **The fused commit** (`--decode-fuse-commit`, `FUSECOMMIT=1`; off by default, behaviour unchanged without it): a row whose block has no masked position left runs that block's commit (its KV refreshed from the final tokens) and the next block's first denoising step in one forward, as two rows of the same request. It does so when the next block is within the request's pages, more than a block of tokens is left, the block has no EOS and the forward has a free row; `--decode-fuse-rows H` (`FUSEROWS`) adds decode-graph rows above B_f so that a full forward still has one. LLaDA2.0 and Diffusion-Gemma keep their tokens exactly; LLaDA2.1 / 2.2 take the step speculatively and drop it when the commit edits; Nemotron cannot fuse (its next block's first token is sampled from the commit's logits) and refuses the flag. A request's last block keeps its separate refresh, whose KV feeds the prefix cache (`spectrum.md` §2.2).
- **Numerics:** the evaluation runs the fast mode, whose results depend on the batch. The paper (`sec:runtime`) describes an exact, schedule-invariant mode beside it. `launch.py` has no flag for that mode, which is out of scope (Section 5).
- Every run sets `NOPOLICYLOG=1`: the policy log (`FLUX_POLICY_LOG`) slows FS 3–14% near saturation (DG1 = 3667170).

## 4. The scheduler: what is implemented

`develop_doc/spectrum.md` §1 describes the scheduler: where it runs, the three estimation stages and what each needs, the formula with every term, flag and input file, what each plan decides, and the other policies.
- **One priority formula on every workload** (user, 2026-10-28 and 10-31): q_r = c(r)/δ + w·d̂_r, smaller first. Its terms are the waiting prefill c, the context-priced decode estimate d̂ and the recent row contention w. Every FS run since JH2, RS1–RS3 included, carries the whole formula (tags `_pf_cc_rc`).
- The decode estimate is refined in three train-free kNN stages: the prompt vector at arrival, the mask vector after the first denoising forward, and a blend at every block boundary.
- The Oracle (FS's formula and engine, with the true remaining forwards) is FS's upper bound, not a baseline. The baselines and the guard (γ-Boost, the P99 section only) are in Section 2 rule 4, `CONFIG.md` §2.1, and `spectrum.md` §0 and §1.5.

**Code** (reorganised 2026-11-02; user: "我们改过的代码放进flux-kernel，我们的scheduler放进flux-scheduler").
- The request policy: `flux-scheduler/python/flux_policy/` (`policy.py` with the parameters `prefill_cost`, `context_cost`, `row_contention` and the hooks `observe_plan`, `started`; `neighbors.py`). The package `flux_policy` is put on the path by `fluxserve/__init__.py` and `test/runtime/conftest.py`. Its offline tools (profiles, costs, the Oracle, schedules rebased to C, the simulators) are in `flux-scheduler/tools/`.
- The native scheduler: `flux-scheduler/` (C++ core and bindings, package `flux_scheduler`). The earlier campaign's build is `pyenv/site_q35`, from the C++ of `91ec4bf`. The new commit's C++ differs (the design's options and the review's fixes; the hybrid prefix cache and the L3 / prefetch path removed), so its jobs need `pyenv/site_q36` built from it (Section 0).
- The adapter: `backend/engine/scheduler_adapter.py` (`PolicySchedulerAdapter`; the memory admission and the recompute requeue are in `PagedSchedulerAdapter`, and both count one free figure, the pool less the native `held_kv_pages()`).
- The engine loop: `backend/engine/async_llm.py`.
- The runners, one package per model family under `backend/execution/runners/`: the runner on each attention backend (`fa4.py`, `flashinfer.py`); the family's part of the shared plan loop (LLaDA's `plan_decode.py`, Nemotron's and Diffusion-Gemma's `plan.py`); helpers in `utils.py` (LLaDA's; Nemotron's row states and paged metadata); the dense runners and sampling in `block_diffusion.py`. Besides: LLaDA's `forced_plan.py`, Diffusion-Gemma's `serving.py`, and Nemotron's self-speculative paged runner `self_spec.py` (split out of `nemotron/fa4.py` on 2026-11-06, behaviour unchanged), which no run uses: Nemotron runs in diffusion mode (user, 2026-11-08: "nemotron不开self-spec但是用扩散模型"). Shared by every family: `runners/paged_plan.py` (`PagedPlanRunner` and its hooks) and `runners/kv_ledger.py` (`KVSpaceLedger`).
- Kernels: `flux-kernel/python/flux_kernel/` (CUDA, Triton).
  - `attention/` holds the E4M3 casts and FlashInfer's SM120 FP8 FMHA adapted (`sm120_fp8`).
  - FA4 as the engines run it (flash-attention PRs #2980 and #2954) is vendored as `flux-kernel/python/flash_attn/cute`.
  - Provenance and licenses are in `flux-kernel/third_party/`.
  - Diffusion-Gemma's tuned MoE table is in `backend/layers/moe/fused_moe_triton/configs/`. Only the Triton fused-MoE kernel reads it, and the W4A4 experts bypass that kernel. The fp8 kernel table is in `backend/layers/attention/tables/`.
- The load clients (`calib_client.py`, `online_client.py`, and what they share, `client_common.py`): `tools/sched/`.
- The launch flags: `python/fluxserve/cli/launch.py`. Their cross-flag checks are one table in `cli/launch_checks.py` (`validate(args, family, config)`, run before the GPU check and the tokenizer), and the family normalisation it shares with `bench_offline` is `cli/family.py`.
- The synthetic-trace benchmark (`fluxserve bench_synthetic`, commit `40278c9`, after `f502990`; `docs/guides/benchmark.md`) is benchmark-only and off unless its flags are given.

## 5. Standing decisions (do not re-ask)

**Engines.**
- Engines are frozen with FP8 KV and NVFP4 W4A4 experts wherever GSM8K holds within 0.02 of BF16 (2026-10-25).
- Output caps: 2,048, and 4,096 on Nemotron (the earlier mix kept each request's own cap, up to 16,384 for long outputs).
- The earlier campaign ran commit `f502990` (`code/f502990`) from 2026-11-05 on, with the lane strings of `CONFIG.md` §1; the new design runs one commit after it (Section 0). The trees and older checkouts are archived (`$FS/archive/engines_2026-11-06/`). Which engine and which inputs a job uses must always be clear: Section 0.
- Diffusion-Gemma takes all fusions, the CUTLASS MoE, B_f 32 and top-64 self-conditioning. The vLLM comparison is reported at equal numerics separately.
- Nemotron is Nemotron-Labs-Diffusion-8B from 2026-11-08 (`nvidia/Nemotron-Labs-Diffusion-8B`, revision `16c67f05`, in `HF_HOME`; user: "nemotron不开self-spec但是用扩散模型，跑8Bdense模型"), in diffusion mode with blocks of 32 and no self-speculation: the model's paper calls self-speculation "especially effective in low-concurrency settings" and says "AR remains well suited for compute-bound high-concurrency scenarios". Its B_f is chosen by measurement (user: "8B测一下之后选"; `experiment.md` §7). The 14B of the earlier campaign took decode graphs at every row count (1–64), plans of 2 forwards, `--fused-ops qkv,norms`, the masked head, fi8 with its causal split fix and B_f 64 (user, 2026-11-05: "算了就64吧"; NB32's B_f 32 is an analysis).
- LLaDA2.2 is rendered with its own chat template from the new commit on (user, 2026-11-08: "其中llada2.2修复一下prompt的问题").
- SGLang is the external baseline on every workload and model: one build, SGLang 0.5.22 + PR #48943 (6dda4e7d2), at its own numerics (BF16; user, 2026-11-08: "把那个PR加进来吧，我们肯定得跟sglang比的"; `experiment.md` §3, §6).
- The team's base settings (for example the 5% memory reserve) stay untouched.

**Method.**
- FS is the three stages in the one formula, without the guard.
- R = 1,024 is the main configuration of ordinary inference (Diffusion-Gemma: 128).
- Probes are a measured alternative that no deployment uses (removed from the paper).
- I-DLM is not evaluated.

**Evaluation.**
- The design is in `experiment.md`, redesigned on 2026-11-08:
  - four workloads, chat, reasoning, mixed and agent (user: "没有short和mix了，现在是chat, reasoning, mixed 和agent这四个"), with benchmark prompts and the models' own outputs, and real traces only for arrival times (user: "但是真实trace是llm，所以我觉得就用ShareGPT、LMSYS、GSM8K、HumanEval、MBPP 这类短 prompt就行了，最多加一个LongBench");
  - no thinking mode on any model;
  - the light load and the P99 / guard as secondary sections; whether they rerun with the new baselines is the user's call (`experiment.md` §5 and §8).
- Every model runs on its newest engine with the newest scheduler.
- **Agents are in scope again** (user, 2026-11-08), with Continuum and Autellix as their baselines. **Exact mode stays out of scope** (user, 2026-11-04: "agent和exact mode都不用管了"): no exact-mode implementation or capacity run, and the paper's `\tbr` markers for it are not chased.
- **What remains:** the next campaign (`experiment.md` §6–§7); then every model's accuracy (an LLM judge where a task needs one) and the SLOs; then the paper's text for the new design.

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
  - Copy flux-kernel's built objects while their sources are unchanged: activation, rope and moe as `.so`, `.o` and the `.build` stamp, from a checkout of the same commit whose job built them in the container. Use plain `cp`, so that they are newer than the sources.
  - From `0dbc865` on, the stamp hashes the sources, flags and nvcc. The first checkout of such a commit builds the ops once in a job (two lanes wait on a lock and build once); `code/f502990`'s objects do not count. `rmsnorm_fused_parallel.so` is built only with `FLUX_KERNEL_BUILD_CUDA_RMSNORM=1`, and nothing imports it.
  - Up to `f502990`, objects without the stamp, or older than the sources, were rebuilt by every job at first use, and two lanes rebuilding at once could load a half-written library (PM1's n0, 2026-11-02).
- Never edit the checkout or the scripts of a running or pending job. Results from different commits are usable when the engine and scheduler settings match.
- The trees `src_qNN` and the older checkouts are archived (`$FS/archive/engines_2026-11-06/`). Never run them, and make no new trees.
- Never build in the `/work2` tree.
- A commit carries its kernels since the 2026-11-02 reorganisation: no overlay goes on PYTHONPATH (`FA4PAGED`'s BF16 paged-KV overlay, unused by the current configurations, excepted).

**Tests.**
- The login-node suite runs one file per process: `m7/debug/run_suite_login.py`, `m7/debug/suite_by_file.sh` (native build `pyenv/site_q35`).
- A commit whose C++ differs from that build (every commit from `3f18660` on): build it with `$FS/build/build_native.sh <checkout>/flux-scheduler $FS/build/site_<name>` (a few minutes, four compile jobs), then run `FLUX_SITE=$FS/build/site_<name> bash $FS/build/suite_by_file_site.sh <checkout> <log> [first file]`. At `88d63b0` (`$FS/build/site_unified`) it ran 133 files, 2,164 passed and 121 skipped, in about 20 minutes.
- Serialise full suites with `flock $FS/wt/suite.lock`, and run them in the background with a long limit: the login node caps a user at 300 processes and threads.
- There is no Apptainer on login nodes (it fails silently after the banner): run image work on compute nodes (`skx`, `icx` for CPU jobs).

**Readers.** Run them with a python that has numpy (`env PYTHONPATH=pyenv/plot pyenv/sglang_0522/bin/python <reader> ...`, or `pyenv/vllm_0320/bin/python`; the system python3 has none). The new workloads' readers are still to be written (`experiment.md` §7); the list below is the earlier campaign's.
- `m8/sched/sched_read.py main <run dirs> --model 20|20h|21|22|g|n|nf` for the short workload. It pools several jobs' dirs, and `p0` reads P0.
  - `nf` is Nemotron on `nemotron_c4k_f502` (RS3b, tags `_mnf`).
  - Its (v2) compares the capacity references with the C of the run's own data dir, read from `LANES`.
  - Its SLO reference is `SLO_MODEL`'s per model, the larger of the earlier engine's and `f502990`'s (`g` → `g_f502990`, `nf` → `n`, otherwise the model's own key; user, 2026-11-07: "slo参考选大的那个就行").
- `sched_read.py mix [--tagx y]` for the LLaDA mix (`--tagx y` reads RM1b's `_y` reruns of RM1's servers); `m8/mixgn/j6b_read.py g|n` for the Diffusion-Gemma and Nemotron mixes.
- `m8/load/jl1_read.py` and `jg1_read.py` for the load sweeps.
- `m8/sched/acc_table.py` for accuracy (GSM8K, BigCodeBench); `m8/judge/` for the LLM judge, the results table and the SLO table.
- `m8/rerun/actual_cfg.py` for each server's actual configuration against `CONFIG.md` §2.1; it checks the 2026-11-05 execution until it is changed for the new one.
- `m8/rerun/dp1_read.py` for DP1, the baselines' execution on LLaDA2.0-mini.
- `m8/mixgn/hidden_tokens.py` for hidden-token runaways.
- `m8/short/nf_sloref.py` and `light_sloref.py` write a light run's SLO reference into `m8/sched/slo_ref.json` (RS3b's `_<m>fslt` / `_nfslt`).

**Environment.**
- **Image:** `docker://flxoss/fluxserve:v0.1-cu130-sm120` (torch 2.11, CUDA 13.0). The SIF is `$FS/containers/fluxserve_v0.1-cu130-sm120.sif`.
- **Running in the image:** on compute nodes, `module load tacc-apptainer/1.4.1` and `apptainer exec --nv --cleanenv -B /work2,/scratch --env CUDA_VISIBLE_DEVICES=N $SIF /opt/venv/bin/python ...`.
- **Native scheduler build:** `pyenv/site_q35`, set through `SITE_ALT` (the earlier campaign); the new commit's jobs need `pyenv/site_q36` (Section 0).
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
- `RETRACTPRIO=1` on an MLFQ, FCFS or DWS lane makes the server refuse to start: the launch allows it only with `--request-policy` srpt, oracle or spf (or, from `0dbc865` on, a `--policy-session` order), and only with a host tier or recompute preemption.
- **The new commit's launch checks** (`cli/launch_checks.py`):
  - δ is required wherever the policy divides or multiplies by it: `--policy-prefill-cost`, `--policy-context-cost`, or the guard. A missing `BOOSTMS_FILE` now stops the launch, and `inside_ov17.sh` stops the lane before it, instead of running FS with 1.4 ms.
  - `--kv-host-pages` (`KVHOST`) needs `--kv-admission memory` (`KVADM=memory`).
  - `FLUX_DECODE_TRACE` (`TRACE=1`) runs only without plans, so calibration traces run block-synchronous.
  - Also refused: Nemotron on `--attention-backend flashinfer` with an FP8 KV cache, `--decode-fused-vocab` off LLaDA on FA4, `--moe-fp4-backend cutlass` without `--moe-fp4 w4a4`, packed (GPTQ / AWQ) checkpoints. A policy setting that the chosen policy ignores is warned.
  - `--decode-device-loop` (`DEVLOOP`) is gone.
  - `--decode-fuse-commit` is refused without plans or the paged scheduler, for Nemotron and I-DLM, for LLaDA off FA4 and with `--gemma-window-kv`; `--decode-fuse-rows` without it.
- **The fused commit and the inputs:** a block's statistics still count its commit as one of its forwards, while a request's own path is one forward shorter per fused block (about 2% of LLaDA2.0-mini's forwards per request). Measure profiles, tables, δ and C on the configuration that runs, fused or not (Section 0, rule 1).
- **The new commit's defaults:** without `--block-length`, Nemotron decodes its checkpoint's block (32) and Diffusion-Gemma ties block, page and canvas (the lane script passes them anyway). The profiled KV pool leaves room for the cache's dummy pages (on LLaDA and Nemotron, max(batch sizes) pages less: 128 at B_f 128), so C moves slightly. Triton's default cache is `/tmp/fluxserve-triton-cache-<uid>`, and a `TRITON_CACHE_DIR` that is set is kept.
- **Native bindings renamed:** `retract_count()` is `retracted_size()`; `held_kv_pages()`, `retracted_return_pages()` and `take_dropped()` are new; `ExecutionPlan.forward` and `.cache` return views into the plan. A NaN priority, or a live request id submitted again, raises `ValueError`.
- **online_client** keeps failed and censored requests: in its records (`error`, `censored`, plus `seq` and `server_prompt_tokens`) and in its summary (`failed`, `censored`, `e2e_p50_all` / `e2e_p90_all` / `e2e_p99_all`, `stopped`, `unsent`, `sessions_open`). It has no read limit, and on SIGTERM it writes a censored line per open request. The new design's readers must count `failed` and `censored` for (v1); readers that keep `ok` records read as before.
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
