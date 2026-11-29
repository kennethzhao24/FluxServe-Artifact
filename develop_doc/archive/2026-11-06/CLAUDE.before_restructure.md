# FluxServe `dp-scheduler`: instructions for Claude

**FlowServe** is the paper's name for this branch of FluxServe: a diffusion-LLM serving system whose block-native engine and train-free request scheduler are designed together.
- **Paper:** OSDI '27, `OSDI_2027___FlowServe/main.tex`, titled "FlowServe: Efficient Block-Native Diffusion LLM Serving with Intra-Block Preemptive Scheduling". The source of every number is in `sources.md`.
- **Models:**
  - LLaDA2.0-mini (the main model), LLaDA2.1-mini and LLaDA2.2-mini: MoE, block 64;
  - Nemotron-Labs-Diffusion-14B: dense, block 32;
  - Diffusion-Gemma 26B-A4B: MoE, canvas of 256.
- **Platform:** one RTX PRO 6000 Blackwell Server Edition GPU per model (sm_120) on Stampede3. Other targets (B200, H100) are the user's call.
- **Phase:** development is finished (user, 2026-11-01: "我觉得目前develop结束了"). One piece remains: the memory path for Diffusion-Gemma and Nemotron on the mixed workload (`develop_doc/experiment.md` §8). The work now is the experiments and the paper.

## 0. The current engine and its inputs (read before writing any GPU job)

Written 2026-11-06 (user: "你是不是该把就引擎archive掉，然后在CLAUDE.md里写清楚新引擎在哪，配置如何，避免又浪费cu"). RS3 (3686861, 8 node hours) ran Nemotron's short workload on `f502990` with schedules built from a capacity measured on `src_q86`. Its loads were 0.45 C and 1.38 C instead of 0.5 C and 1.5 C, and RS3b reruns it.

**One engine for every model and workload.**
- **Code:** `$FS/code/f502990/FluxServe` (commit `f502990`, "fix(fi8): causal rows' split ranges keep FlashInfer's guard"; see `code/f502990/COMMIT`). `code/f502990_h100` is the same commit built for H100 (SM90), used only on the user's word.
- **Scripts:** lane script `m8/fused/inside_vl14.sh` (→ `inside_ov14.sh`), batch script `m7/lanes5.sbatch`, native scheduler `SITE_ALT=$FS/pyenv/site_q35`. The submit script sets `SRCQ` and every entry's `SRC_ALT` to the checkout.
- **FS's lane variables:** `eng_short` in `m8/rerun/rr_common.sh` (short workload). For the mix, the rerun jobs' lanes: `m7/rm1/run_3687265/LANES`, `m8/rerun/dry_rm2.txt`, `dry_rm3.txt`. The baselines use the same strings through `bsify` (Section 2, rule 4).

| model | R | B_f | FS's engine besides FP8 KV, W4A4 experts (MoE models), `DWP=1`, `FI8=auto` |
|---|---|---|---|
| LLaDA2.0-mini | 1,024 | 128 | plans of 2 forwards (`PLANFW=2 LOOKAHEAD=2`), fused step and masked head (`FUSED=1 HEADMASK=1`), `SCHEDTOK=8192` |
| LLaDA2.1-mini, LLaDA2.2-mini | 1,024 | 128 | plans of 2, fused vocabulary (`FUSEDVOCAB=1`), `SCHEDTOK=8192` |
| Diffusion-Gemma | 128 | 32 | plans of 2, `GFULL8=1`, paged KV with recompute preemption (`GPAGED=1 PREEMPT=1 NUMPAGES=1088`), `GFUSED=1 FUSEDOPS=all SCTOPK=64`, CUTLASS MoE; `RETRACTPRIO=1` on FS, the Oracle and SPF |
| Nemotron-14B | 1,024 | 64 | plans of 2, decode graphs at 1–64 rows (`CAPBS=1,...,64`), `FUSEDOPS=qkv,norms`, masked head (`HEADMASK=1`, FS's side only, since it needs plans), output cap 4,096 |

On the mix, add the memory path (`KVHOST=16384 KVADM=memory`; LLaDA also `SPLITKV=4096`) and `RETRACTPRIO=1` on FS and SPF.

**Inputs on this engine.** C is the capacity90 of FCFS on FS's engine, 1,000 requests at t = 0. "Checked" is a capacity reference from a job on `f502990`, divided by that C.

| model | workload | data dir (schedules, C, δ, costs) | C (req/s) | checked on `f502990` |
|---|---|---|---|---|
| LLaDA2.0-mini | short; BurstGPT load sweep | `m8/short/llada20_c2k` (sweep schedules `m8/load/llada20_sweep`) | 10.630 | RS1 0.993 |
| LLaDA2.0-mini | ShareGPT load sweep | `m8/load/sharegpt_llada20` (JL1's capacity on `src_q73`) | 4.256 | RL1's `_lsCC` (pending) |
| LLaDA2.1-mini | short | `m8/short/llada21_c2kfv_q73` | 14.568 | RS1 1.015, 1.026 |
| LLaDA2.2-mini | short | `m8/short/llada22_c2kfv` | 22.160 | RS1 0.997 |
| Diffusion-Gemma | short; load sweep | `m8/short/gemma_c2k_fi8` (sweep schedules `m8/load/gemma_sweep`) | 6.059 | RS2 0.983, 1.009 |
| Nemotron-14B | short | **`m8/short/nemotron_c4k_f502`** (from RS3's two references, 2026-11-06) | 1.163 | RS3 1.016, 0.984 |
| LLaDA2.0 / 2.1 / 2.2 | mix | `m8/mix/llada20_mix_fi8`, `llada21_mix_fi8`, `llada22_mix_fi8` (MX1) | 4.866 / 5.513 / 7.101 | RM1 0.983 / 0.995 / pending in RM1b (J5b measured 1.033) |
| Diffusion-Gemma | mix | `m8/mix/gemma_mix` (MG1b, on `9b5b5eb`) | 2.451 | none yet (RM2 has no reference) |
| Nemotron-14B | mix | `m8/mix/nemotron_mix` (MN1d, on `f502990`) | 0.484 | measured on this engine |

- Profiles, the Oracle tables and DWS's tables count forwards and blocks, so they carry over to a faster engine. Their names are `SN` in `rr_common.sh`; Nemotron's keep the `nemotron_c4k_q86` name.
- Superseded: the C, δ and schedules in `m8/short/nemotron_c4k_q86`, `_hl` and `_heavy` (see `SUPERSEDED.txt` there).

**Archived engines: never run them.** `$FS/archive/engines_2026-11-06/` holds `src_q`–`src_q89` and the checkouts 022b26a, 1444aad, 9b5b5eb, ac3aca9, b7d62fe, c511867, f32815c, fa25381 and f502990_mp1. Its `README.md` says what each is, why it was archived and how to restore one. Old submit scripts that check one of them now refuse, so RM2's lanes are frozen in `m8/rerun/dry_rm2.txt`.

**Rules (they would have saved RS3).**
1. **C belongs to an engine.** A job's schedules come from a C measured on the job's own commit and on the lane variables that change speed. Before writing a job, find its row above. A new engine or setting has no row until a capacity reference exists on it:
   - take C and δ from a finished job's references on the CPU (`m8/short/capacity90.py`, `m5/step_const.py`, `flux-scheduler/tools/rebase_scenarios.py`; the recipe is in `m8/short/nemotron_c4k_f502/SOURCE.txt`), with no calibration job;
   - or run the capacity reference first and rebuild the schedules before any load point runs.
2. **Every job carries or cites a capacity reference on its engine.** `m8/sched/sched_read.py` compares it with the C of the run's own data dir (read from `LANES`), not with a constant.
3. **Check the lanes before submitting and the servers after they start.** Run `python3 m8/rerun/actual_cfg.py --dry <name>=<DRY output>`, then `actual_cfg.py <run dir>`. The second reads each server's own start-up Config: plan forwards, R, B_f, masked head, fp8 kernel and checkout.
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
| `CLAUDE.md` (this file) | what the engine and the scheduler implement; rules; standing decisions; how to run; environment; pitfalls |
| `develop_doc/CONFIG.md` | each model's engine settings (lane variables), scheduler flags and inputs, and the history of trees (since 2026-11-05 every model runs `code/f502990`: Section 0). Read it before writing any job. |
| `develop_doc/experiment.md` | the experiments: five main settings; two secondary ones (the light load; the P99 and the guard); supporting runs; the protocol; data and jobs |
| `develop_doc/result.md` | results on the current engines (older results are archived) |
| `develop_doc/dev_note.md` | prior art per mechanism (rule 1) |
| `develop_doc/archive/` | everything else, numbering kept (see below) |

The archive holds:
- `2026-11-01/final/`, the last version of each retired document:
  - `dev_guide.md` (design, environment, findings 10.245–10.258);
  - `status.md`, `setting.md`;
  - `paper_plan.md` (the figure-style survey is its §7), `paper_narrative_notes.md`;
  - the full `result.md` with its legacy parts.
- the earlier findings, `dev_guide_findings_10.001-10.199.md` and `dev_guide_findings_10.200-10.244.md`;
- the earlier experiment sheets and results (`result_historical.md`);
- snapshots `2026-10-31/` and `2026-11-01/` (taken before the tidy).

## 2. Rules

1. **Prior art before building.** Search FluxServe upstream, other serving systems (code, merged and open PRs) and papers. Write the findings with links into `dev_note.md`, and name the reference you follow and what you adapt. Then implement.
2. **Train-free.** Counting, retrieval, least squares, DP over the serving model's own signals. No gradient descent, no extra model.
3. **Evidence.** Every number comes from a finished run and names its job. Mark estimates and simulator results as such. Never quote a running job.
4. **Baseline and method.**
   - The baselines have neither main idea (user, 2026-11-05: "load-aware progressive scheduling和preemptive micro-batching是我们的main idea ... 我们的baseline和任何参与对比的算法都不能有这两个"; `CONFIG.md` §2.1). FCFS and DWS run block-synchronous (`--decode-plan-forwards 0`) with R = B_f. SPF and MLFQ run block-synchronous with FS's R. Nemotron's baselines run without the masked head. Everything else is FS's engine. The Oracle is FS's upper bound, not a baseline.
   - The complete method FS runs without the guard. Report the mean latency, the P90 and the SLO attainment. The P99 and the guard belong to their own secondary section (user, 2026-10-31).
   - Check outputs for every engine change: GSM8K, and identical texts one request at a time.
5. **Documents.** After each job:
   - write its results into `result.md` (the model's section);
   - update `experiment.md` §7 (data and jobs) and §9 (decisions);
   - update the memory.

   When an engine or scheduler setting changes, update `CONFIG.md` in the same step. Repository documents are in English; reply to the user in Chinese.
6. **Git.**
   - Commit only when asked, with code and documents in separate commits.
   - Research branches go only to the private remote `private` (github.com/meiling0131/FluxServe-research). Never push research code to `origin` (a public fork) or `upstream` (FLX-OSS), and never change a repository's visibility.
   - FluxServe changes come in as code only, never by rebase, merge, cherry-pick or fetch of FluxServe history.
7. **Cluster:** §6.
8. **Fixed by the user:** block length 64; decide the schedule first and the backend second; keep runs minimal ("跑太多没有意义").

## 3. The engine: what is implemented

**Block-native runtime.**
- **Virtual rows.** Every unit of work is a block of L queries over its request's paged KV up to the end of that block, which reproduces the block-causal mask with no mask tensor. A prefill chunk of k blocks is k rows, and a commit is one more. Any mix of rows runs as one paged variable-length attention call per layer, with query length L (paper, `sec:runtime`):
  - FA4 (our sm_120 port, 64-token pages) on LLaDA and Nemotron;
  - FlashInfer on Diffusion-Gemma.
- **Plans of T forward passes** (`--decode-plan-forwards 2`, lookahead 2; `PLANFW=2 LOOKAHEAD=2`). The scheduler re-ranks the rows every two passes.
  - One plan loop for every family (`execution/plan_loop.py`, `run_plan`; since fa25381, dev_note 43): the rows, paused blocks, the overlap hook, one host read a forward, a finished block's bookkeeping and the results; each family's `PlanModel` (LLaDA's in `runners/llada/plan_decode.py`, `runners/nemotron/plan.py`, `runners/diffusion_gemma/plan.py`) gives its block start, forward, decision step and commit.
  - Block transitions happen on the GPU. The host sends only a priority order of resident slots, and each row's state lives on the device (`PlanState`). A packer kernel builds each pass's rows from the order and the row states, and the step kernel marks converged rows.
  - A converged block's commit (its KV recomputed from the final tokens) runs together with the next block's first denoising step, so it adds no pass.
  - Decode CUDA graphs cover the row buckets (Nemotron: a bucket every 8 rows).
- **Decode with prefill** (`--scheduler-decode-with-prefill`, `DWP=1`), with a step budget of 8,192 tokens (`SCHEDTOK`).

**Residency and preemption.**
- The resident set R (`MAXSEQ`) is decoupled from the forward batch B_f (`FWD`):
  - LLaDA: R 1,024, B_f 128;
  - Nemotron: R 1,024, B_f 64;
  - Diffusion-Gemma: R 128, B_f 32.
- **Intra-block preemption:** a resident left out of a plan keeps its KV cache and its partially denoised block, and it resumes without recomputation.

**Memory path** (the LLaDA engines and the agents; Gemma and Nemotron: to build; `experiment.md` §8; paper, `sec:memory`).
- **Memory admission** (`--kv-admission memory`, `KVADM=memory`): a request is admitted only when the free pages hold its prefill. The free pages are the pool, less the pages residents hold, less the pages admitted requests still need for their prefills. Pages the prefix tree keeps from finished requests count as free.
- **Retraction by priority** (`--retract-by-priority`, `RETRACTPRIO=1`): when no resident can proceed, the resident the policy would serve last is retracted. A retracted request returns before any new request is admitted.
- **Host KV tier** (`--kv-host-pages`, `KVHOST=16384`, 40 GiB of pinned memory): a retracted request's pages and the pages the prefix cache evicts go to the host, and they come back before the request's next forward pass.
- Prefix cache (`PCACHE=1` for agents).
- Diffusion-Gemma instead pages its KV by canvas length (1,088 pages; `GPAGED=1`) and retracts by recompute preemption, keeping the open canvas (`PREEMPT=1`).

**Kernels and numerics.**
- **Decision steps:**
  - the one-pass fused decision step, a Triton kernel that reads the masked positions' logits once and returns the token, the confidence and the block statistics (`--decode-fused-step`), with the masked vocabulary head (`--decode-head-masked`), on LLaDA2.0;
  - the editing decoders' fused vocabulary step (`--decode-fused-vocab`) on LLaDA2.1/2.2.
- **Precision:** FP8 E4M3 KV (`KVFP8=1`); NVFP4 W4A4 experts (`MOEFP4=w4a4`: b12x on LLaDA, CUTLASS on Gemma); tuned MoE tables (`MOETUNED`).
- **Attention:** FA4 SplitKV from 4,096 positions for long contexts (`SPLITKV=4096`).
- **Diffusion-Gemma:** `--fused-ops all` (qkv, norms, gelu, rows, mask, router, sampler, onepass, attn512) and top-64 self-conditioning (`--gemma-sc-topk 64`, the serving default).
- **Nemotron:** `--fused-ops qkv,norms`.
- **Numerics:** the evaluation runs the fast mode, whose results depend on the batch. The paper (`sec:runtime`) describes an exact, schedule-invariant mode beside it. `launch.py` has no flag for that mode, and the paper marks its capacity as to be run.

**Signals and host overhead.**
- The scheduler reads two signals from the engine: the mask vector of a request's first denoising forward (at its profile's layer) and each finished block's statistics.
- Priorities live in the native scheduler's queues (`flux-scheduler`, `UpdatePriority`).
- The policy's updates are deferred (`defer_policy=True` in `launch.py`). The engine thread (`DistributedGenerationExecutor.offload_execution`, on by default) drains them during the device wait.
- The policy log (`FLUX_POLICY_LOG`) writes one JSON line per admission (with its vector) and per finished block: FS wrote 264 MB per server in J1. Its cost at light load is under test (DG1).

## 4. The scheduler: what is implemented

**One priority formula on every workload** (user, 2026-10-28 and 10-31). Smaller values run first:

  q_r = c(r) / δ + w · d̂_r

- **c(r)**, the prefill time, is a·n + b·n·(p + n/2)/1000 ms for the n uncached prompt tokens after p cached ones. It counts only while the request waits.
- **d̂_r**, the remaining decode forwards, is (1 + β·k_r/δ)·ê_r, priced by the context k_r with β = B/1000.
- **w** = max(the time-weighted share of recent plans with at least 0.9·B_f rows, over τ = 5 s; 0.01). All priorities are repriced when w moves by 0.02.
- **Behaviour:** on short requests the prefill is about 1% of the decode work, so the order is SRPT on the decode estimate. On the mix, long prompts and w reorder.
- **Flags:** `--request-policy srpt --policy-prefill-cost a,b --policy-context-cost B --policy-row-contention 0.9,5 --policy-boost-step-ms δ`. Lane variables: `POLICY=srpt PREFILLCOST_FILE CTXCOST_FILE BOOSTMS_FILE ROWCONT=0.9,5`, files from the model's data dir (`CONFIG.md` §2).

**The decode estimate ê_r: three train-free stages.** All use kNN with k = 20 on the CPU (numpy), over profiles built from the serving model's own calibration traces (`m5/profiles/`).
1. **The prompt vector at arrival** (`PROFILE_NPZ`): the mean of the prompt's input-embedding rows (`TokenVectorizer`, a CPU copy of the table), centred, with the top two principal directions removed. A cosine kNN over the 614 calibration prompts gives the expected forwards.
2. **The mask vector after the first denoising forward** (`MASK_PROFILE`) replaces that estimate. Its layer is set by the profile: llada20 13, llada21 11, llada22 12, gemma 18, nemotron 19; on the mix 16 / 13 / 11.
3. **At every block boundary, the blend** (`BLEND=1`): (1 − α_b)·max(p̂ − S, 1) + α_b·R_b.
   - R_b is retrieved from the finished blocks' statistics (steps, confidence, commits, EOS mass, entropy, ...), rank-transformed, with an L1 kNN.
   - α_b is calibrated per boundary.

**Other policies.**
- The Oracle (`--request-policy oracle --policy-oracle <table>`) uses the true remaining forwards from a trace of the same requests, with the same formula and preemption.
- Baselines:
  - SPF (`spf`);
  - FastServe's skip-join MLFQ (`mlfq`);
  - DWS re-implemented (a MiniLM prior table fine-tuned per model, R = B_f, aging 0.1/30; `PRIORTABLE`, `AGING` in `m8/fused/inside_vl14.sh`).
- The ladder's rungs: A (prompt + retrieval) and M (+ mask vector).
- Agent baselines: Continuum's program order (`--policy-session fcfs`) and Autellix's PLAS (`--policy-session plas`). Ours is FS, whose prefill term keeps a session's rounds together.

**The guard** (the P99 section only). γ-Boost (arXiv 2404.08826; `--policy-boost C`, `BOOST=C`) orders requests by arrival time minus a boost that grows with their priced remaining work, with γ = C / (W + 1 s), where W is the estimated work in the system in seconds. DWS's aging (`--policy-aging 0.1/30`) is the alternative.

**Code** (reorganised 2026-11-02; user: "我们改过的代码放进flux-kernel，我们的scheduler放进flux-scheduler").
- The request policy: `flux-scheduler/python/flux_policy/` (`policy.py`, `neighbors.py`, the cost models; package `flux_policy`, put on the path by `fluxserve/__init__.py` and `test/runtime/conftest.py`). Its offline tools (profiles, costs, the Oracle, schedules rebased to C, the simulators): `flux-scheduler/tools/`.
- The native scheduler: `flux-scheduler/` (C++ core and bindings, package `flux_scheduler`; its build is `pyenv/site_q35`, from the C++ of 91ec4bf, unchanged since).
- The adapter: `backend/engine/scheduler_adapter.py` (`PolicySchedulerAdapter`; the memory admission is in `PagedSchedulerAdapter`).
- The engine loop: `backend/engine/async_llm.py`.
- Kernels: `flux-kernel/python/flux_kernel/` (CUDA, Triton; `attention/`: the E4M3 casts and FlashInfer's SM120 FP8 FMHA adapted, `sm120_fp8`). FA4 as the engines run it (flash-attention PRs #2980 and #2954) is vendored as `flux-kernel/python/flash_attn/cute`. Provenance and licenses: `flux-kernel/third_party/`. Diffusion-Gemma's tuned MoE table is in `backend/layers/moe/fused_moe_triton/configs/`.
- The load clients (`calib_client.py`, `online_client.py`, the agent replays): `tools/sched/`.
- The launch flags: `python/fluxserve/cli/launch.py`.

## 5. Standing decisions (do not re-ask)

**Engines.**
- Engines are frozen with FP8 KV and NVFP4 W4A4 experts wherever GSM8K holds within 0.02 of BF16 (2026-10-25).
- Output caps: 2,048 for short requests and long contexts, 4,096 for Nemotron, 16,384 for long outputs.
- Every model runs commit `f502990` (`code/f502990`) since 2026-11-05, with the lane variables of Section 0. The trees and older checkouts are archived (`$FS/archive/engines_2026-11-06/`). Which engine and which inputs a job uses must always be clear: Section 0.
- Diffusion-Gemma takes all fusions, the CUTLASS MoE, B_f 32 and top-64 self-conditioning. The vLLM comparison is reported at equal numerics separately.
- Nemotron takes decode graphs at every row count (1–64), plans of 2 forwards, `--fused-ops qkv,norms`, the masked head and fi8 with its causal split fix (`f502990`).
- The team's base settings (for example the 5% memory reserve) stay untouched.

**Method.**
- FS is the three stages in the one formula, without the guard.
- R = 1,024 is the main configuration of ordinary inference.
- Probes are a measured alternative that no deployment uses (removed from the paper).
- I-DLM is not evaluated.

**Evaluation.**
- The design is in `experiment.md`: heavy load in the main results (five settings); the light load from LLaDA2.0 alone; the P99 and the guard as a secondary section; the mix on all five models.
- Every model runs on its newest engine with the newest scheduler.
- **Agents and exact mode are out of scope** (user, 2026-11-04: "agent和exact mode都不用管了"): no agent runs or redesign (JA1 is the last; its rule b3 failed), no exact-mode implementation or capacity run; the paper's `\tbr` markers for them are not chased.
- **What remains** (user, 2026-11-04: "跑完nemotron呢可以去测一下所有model的：准确率，短负载和混合负载如果需要llm判断的则用llm判断，以及slo，别的就没事了"; 2026-11-05: "五个模型全部重跑"): the reruns on `f502990` with baselines that have neither main idea (`develop_doc/experiment.md`, "Baselines without the two main ideas"), then every model's accuracy on the short and the mixed workloads (an LLM judge where the task needs one), the SLOs and the paper's baseline text (§6.1). Nothing else.
  - Done: RS1 (LLaDA ×3, short), RS2 (Diffusion-Gemma, short), RS3 (Nemotron, short, run at 0.45 C and 1.38 C; kept as a lower-load run).
  - To run: RM1 + RM1b (LLaDA ×3, mix), RM2 (Diffusion-Gemma, mix), RM3 (Nemotron, mix), RS3b (Nemotron, short, at C 1.163), RL1 and RL2 (load sweeps).

**Paper.**
- Current data only, with missing runs as blue `\tbr`, and at most 25 pages.
- Ken's Figure 1 (FCFS / block-boundary / intra-block preemption) was removed on 2026-11-03, and the background figure is now block-diffusion decoding alone, redrawn in TikZ (no image-diffusion or serving-components panels; user, 2026-11-03; `sources.md` S83). Ken's workload figure stays unless the user asks.
- Data plots follow the yis-paper-figure skill since 2026-11-02 (`m8/paper/sysfig.py`: open frame, one framed legend bar, printed size, a bare `\includegraphics`), with no sentences or section numbers inside, and are rendered before reporting.

**Working.**
- Charge `TG-CIS250367`; switching projects is the user's call.
- Run only what the user asks on the GPU.
- Make paper edits in the local `main.tex` (backup, scratch compile), with sources in `sources.md`.

## 6. How to run

**Jobs.**
- **Submit script:** `m8/<area>/submit_<name>.sh`. Its header holds the purpose, the user's words, the reading rules and the decision, written before the job; its reader is written before the job runs.
- **Submitting:**
  - from login2 (a chain on login1 hung on 10-23), with `export SBATCH_ACCOUNT=TG-CIS250367`;
  - `sbatch -t <limit> m7/lanes5.sbatch`, with a limit distinct from every limit used since 2026-10-18 (check `sacct -S 2026-10-18 -o timelimit` and the scripts);
  - never `sbatch --export`.
- **The partition:** `rtx-small` (qvrtx) allows one running and two submitted jobs per user. The chain `m8/rerun/chain_rr3.sh <names>` (run on login2 with `nohup setsid`) submits, at each free place, the first name whose `DRY=1` passes; a name that is not ready is passed over. Stop a chain by its PID; never edit a running chain's script.
- **Lanes:**
  - `LANE0` / `LANE1` are `;`-separated entries of lane variables, with no spaces inside a value (use commas: `CAPBS=1,2,4`) and no `;` inside an `@` entry;
  - `VAR=$OUT/...` reaches the image unexpanded;
  - `PRETEST` gates every job; `DRY=1` prints the lanes.
- **Inside script:** `m8/fused/inside_vl14.sh` → `inside_ov14.sh` for every model and policy (DWS's `PRIORTABLE`, `AGING` and `MLFQQ` included). Its header and the older ones' headers that it quotes document each variable (`PROFILE` plan timing, `NOPOLICYLOG`, ...). `inside_vl5`–`vl13` ran the archived trees and are history.

**Code and commits** (user, 2026-11-01: "能不能别用树跑了，就用当前的repo去跑实验").
- One repo for every model. Develop in the worktree `/scratch/11683/mwang26/fluxsched/repo` (branch `unified`), then fast-forward `attention` in `/work2` to it. Commit with the user's OK.
- A job runs from a detached checkout of a commit: `git worktree add --detach $FS/code/<sha>/FluxServe <sha>`, a file `code/<sha>/COMMIT` (`git log -1 --format='%H %s'`), and flux-kernel's built objects copied while their sources are unchanged: activation, rope and moe as `.so`, `.o` and the `.build` stamp, from a checkout whose job built them in the container, with plain `cp` so that they are newer than the sources (`rmsnorm_fused_parallel.so` alone). Without the stamp, or older than the sources, every job rebuilds them at first use, and two lanes rebuilding at once can load a half-written library (PM1's n0, 2026-11-02). The submit script sets `SRCQ=$FS/code/<sha>/FluxServe`.
- Never edit the checkout or the scripts of a running or pending job. Results from different commits are usable when the engine and scheduler settings match.
- The trees `src_qNN` and the older checkouts were archived on 2026-11-06 (`$FS/archive/engines_2026-11-06/`, `README.md` there). Never run them, and make no new trees.
- Never build in the `/work2` tree.
- Since the reorganisation (2026-11-02) a commit carries its kernels: no `fa4_overlay/*` or `fi_sm120_overlay` on PYTHONPATH (lane script `m8/fused/inside_vl14.sh`), except `FA4PAGED`'s BF16 paged-KV overlay. Older commits keep `inside_vl13.sh`.

**Tests.**
- The login-node suite runs one file per process: `m7/debug/run_suite_login.py`, `m7/debug/suite_by_file.sh`.
- There is no Apptainer on login nodes (it fails silently after the banner): run image work on compute nodes (`skx`, `icx` for CPU jobs).

**Readers** (python with numpy: `env PYTHONPATH=pyenv/plot pyenv/sglang_0522/bin/python <reader> ...`; the system python3 has no numpy):
- `m8/sched/sched_read.py main <run dirs> --model 20|20h|21|22|g|n|nf` for the short workload (it pools several jobs' dirs; `p0` for P0). `nf` is Nemotron on `nemotron_c4k_f502` (RS3b, tags `_mnf`). Its (v2) compares the capacity references with the C of the run's own data dir, read from `LANES`;
- `sched_read.py mix [--tagx y]` for the mix (`--tagx y` reads RM1b's `_y` reruns of RM1's servers);
- `m8/rerun/actual_cfg.py` for each server's actual configuration against `CONFIG.md` §2.1;
- `m8/sched/abl_read.py` for the ablations;
- `m8/agent/ja1/ja1_read.py` for the agents;
- `m8/sched/dg1_read.py` for DG1.

**Environment.**
- **Image:** `docker://flxoss/fluxserve:v0.1-cu130-sm120` (torch 2.11, CUDA 13.0). The SIF is `$FS/containers/fluxserve_v0.1-cu130-sm120.sif`.
- **Running in the image:** on compute nodes, `module load tacc-apptainer/1.4.1` and `apptainer exec --nv --cleanenv -B /work2,/scratch --env CUDA_VISIBLE_DEVICES=N $SIF /opt/venv/bin/python ...`.
- **Native scheduler build:** `pyenv/site_q35`, set through `SITE_ALT`.
- **Paths:**
  - `$FS = /scratch/11683/mwang26/fluxsched/` holds outputs, trees, data and profiles. Scratch purges files after about 10 days without access, and `/work2` is out of inodes on its MDT0.
  - Weights are in `HF_HOME=/scratch/11683/mwang26/hf_cache`; on login nodes use `HF_HUB_DISABLE_XET=1` and `RAYON_NUM_THREADS=1`.
- **Balance:** `/usr/local/etc/taccinfo` (2 SUs per rtx-small node hour).

## 7. Pitfalls

**Editing.**
- Assert that every `str.replace` or regex anchor is present and non-empty, and check every match. On 2026-11-01 a regex edit also replaced chain66's queue update and would have resubmitted one job forever.
- Check a job's outputs, not only its exit code. LLaDA2.0's DWS job died at Python start and still printed "exit 0".

**Reading.**
- Do not read a scenario that is still running. Login-node reads of files a job writes can be stale (Lustre).
- Policy logs: request ids recur in the next scenario of the same server, so cut windows at each scenario's start.
- Below capacity, a run's mean follows its total work (W4A4 and FP8 numerics depend on the batch), and near saturation small delays are amplified by the queue. Compare arms on one GPU: the two GPUs of a node differ 10–13% between runs.

**Running.**
- **Inputs from another engine.** On 2026-11-06 RS3 found its loads 8–12% light: the schedules' C (1.056) had been measured on `src_q86`, two engines before `f502990`. Eight node hours ran at 0.45 C and 1.38 C, and RS3b reruns them. See Section 0, rule 1.
- **Mixed-workload time limits.** RM1 (limit 11:13) needed about 16 h on one GPU. The block-synchronous baselines drain long overloads 1.3–2.7× slower than the earlier baselines did, so RM1b reruns the rest. See Section 0, rule 4.
- **Readers' constants go stale.** `sched_read.py`'s C for Diffusion-Gemma (5.899) and for the mix (MI2's) flagged RS2's references as "loads moved" wrongly. Its (v2) now reads the run's own C.
- Host–device syncs per step cost throughput: test per-step code under `torch.cuda.set_sync_debug_mode("error")`. Run servers with `OPENBLAS_NUM_THREADS=1`.
- Every run sets `NOPOLICYLOG=1`. The policy log slows FS 3–14% near saturation (DG1), and FCFS writes none, so it biases every comparison against the policy.
- `RETRACTPRIO=1` on an MLFQ or FCFS lane makes the server refuse to start: `launch.py` allows it only for srpt, oracle and spf. DWS runs without it (non-preemptive, as published).
- A DWS lane on `inside_vl5.sh` runs as plain srpt: ov5 ignores `PRIORTABLE` and `AGING`. On 11-01 job 3667364 had to be cancelled at its PRETEST for this.
- Use `m7/lanes5.sbatch`: `lanes4` runs every `@` bench on GPU 0.
- In a PRETEST, compile-check each new kernel configuration for every cache dtype. New attention kernels must fall back on shapes they do not support, because Gemma's start-up probe runs small pages.
- The server renames its process (`setproctitle`): stop it by its process tree, not by `--port`.
- vLLM refuses diffusion requests that set a temperature other than 1.0 or a seed: use `m7/vllm/vllm_client.py`.
- Do not time-scale BurstGPT windows with idle periods (`--thin-ref-rate 1.9`).

**Environment.**
- The HF reference model is wrong in the container (transformers 5.17): use FluxServe's own forward for traces.
- `flux_scheduler` does not import in the conda env: run native-scheduler tests in the image or through the login-node suite.
- Triton's interpreter truncates BF16: use it to check a kernel's indexing, not its numerics.
- A W4A4 engine is not bitwise reproducible across servers.
