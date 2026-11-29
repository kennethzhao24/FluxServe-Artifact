# Status: dp-scheduler (handoff; start here, then `setting.md` and `CONFIG.md`)

Rewritten 2026-11-01 01:59 CDT (the clocks fell back to CST at 02:00 CDT that night) when the documents were tidied (user: "我觉得你真的该清理并整理各个doc了"). Every document as it stood before is in `archive/2026-11-01/`.
- **`setting.md`** holds the evaluation's agreed settings (workloads, loads, models, policies, metrics) and the jobs that serve them.
- **`CONFIG.md`** holds the current engines, the scheduler settings and the run rules. It is the source of truth for every flag.
- This file holds the state, the queue, what waits for the user, the user's standing decisions and the pitfalls.

## 0. Now (2026-11-01 01:59 CDT)

### 0.1 Data in hand (newest engines, the complete formula FS without the guard)

| model | short W2 (real) | short Poisson 1.5 C | mixed (W2, 1.5 C, 2.0 C) |
|---|---|---|---|
| LLaDA2.0-mini | J2 order 0: FCFS / FS 1.99 (P90 1.09), Oracle 2.27 | JH (pending) | J5 (queued) |
| LLaDA2.1-mini | J1, three orders: 2.07–2.19 (P90 1.09–1.17) | JH | J5 |
| LLaDA2.2-mini | J1, three orders: 1.99–2.07 (P90 1.08–1.13) | JH | J5 |
| Diffusion-Gemma | P0 order 0: 1.78 (P90 1.00); J3 (queued) | J3 | memory path first (§0.3) |
| Nemotron-14B | J4 (queued) | J4 | memory path first |

- **Light load (its own section):** LLaDA2.0, J2 order 0, FCFS / FS of the mean 0.977 [0.953, 1.004] at 0.9 C, 1.037 [1.008, 1.067] at 1.0 C, 1.485 [1.415, 1.557] at 1.1 C (first 10% of arrivals excluded). J2 = 3666399 was cancelled after order 0 on the user's word.
- J1's other schedules (W1, Azure code, Poisson 0.9–1.0 C) are not part of the main results; its light-load losses on LLaDA2.1 are being debugged (DG1).

### 0.2 Queue (chain66, `m8/sched/chain66.sh`, log `chain66.log`)

- **DG1 = 3667170 running** (since about 01:47): LLaDA2.1 at Poisson 0.9 and 1.0 C, FS with and without the policy log, timers on GPU 0 (`m8/sched/submit_dg1.sh`, reader `dg1_read.py`; rules in its header).
- **JH = 3667283 pending**: LLaDA2.0 W2 orders 1–2 and Poisson 1.5 C; LLaDA2.1/2.2 Poisson 1.5 C and LLaDA2.2's ladder.
- Then, one at a time: J3 (Gemma) → J4 (Nemotron) → J5 (the LLaDA models' mix) → JB12 → JB20 → JBg → JBn (baselines) → JA1 (agents) → JX1a → JX1b (ablations). All on `setting.md`'s schedules; backups of the earlier versions `*.pre_heavy`, `*.pre_design`, `*.pre_setting`.
- Balance (11-01 01:22): TG-CIS250367 322 SUs; TG-CIS260415 −2 (not renewed). The queue needs roughly 110–130 SUs.

### 0.3 Open items and what waits for the user

1. **The paper:** evaluation restructured around `setting.md` (the five main settings, a table of the benchmarks, the light-load section). In progress (user, 2026-11-01). Main metrics mean and P90 only.
2. **Diffusion-Gemma's and Nemotron's memory path for the mix** (host KV tier, memory admission, SplitKV): a read-only code survey is running (`m8/mixgn/survey.md`); then a new tree, CPU tests, a GPU validation, their mix inputs, their mix runs.
3. **DG1's reading:** its rules decide whether a fix (the policy log, the next_plan path) is needed before more FS runs.
4. Open from the figure review: move the co-design ablation (JX1a) earlier than the end of the queue? Redraw Ken's Figure 3 (binned forward passes per output length)?
5. Older open items kept from 10-31: LLaDA's `--fused-ops qkv` (+5.1% in FV1, not adopted); the Table 1 mock-up (`paper_build_tabalt`); Stage B of the overlapped plans (§10.199–10.201 in the archive).

## 1. The user's standing decisions (do not re-ask)

Current form, newest first within each topic. The verbatim list with the user's words is in `archive/2026-10-31/status.md` Section 2 and `dev_guide.md` / its archive.

**Engines**
- 2026-10-31, by 13:01: the LLaDA engines are not migrated to `src_q88` ("那就不迁移llada了"); which model runs on which tree must always be clear ("一定要弄清楚哪个模型在哪个树上"): CONFIG.md Section 0.
- 2026-10-31, by 13:01: push the work to GitHub, merge `attention` into `dp-scheduler`, and never make the repositories public ("就是把attention并入dp- scheduler，千万不能公开我们的仓库"): only the private remote `private` (FluxServe-research) is pushed.
- 2026-10-31, after GB4's read (02:12): Nemotron also takes the fusions `--fused-ops qkv,norms` ("带上fused attention"), and both new engines' inputs are measured again ("gemma和nemotron应该都得重新测，cpu可以测的话就直接测吧").
- 2026-10-31 01:30: Nemotron gets decode graphs every 8 rows and plans of 2 forwards ("可以，那就每8行一档+两个forward重新排一次。"). GB4 validates.
- 2026-10-31 00:51: Diffusion-Gemma takes all three new proposals (onepass, top-k self-conditioning, attn512); **top-64 self-conditioning is the serving default** ("都放吧，可以把top64设置为serving的默认"). Comparisons with vLLM report equal numerics (`--gemma-sc-topk 0`) separately.
- 2026-10-30 21:56: Gemma takes all fusions + the CUTLASS MoE + B_f 32 ("gemma就全部融合+cutlass moe吧，然后b_f改成32"). Code defaults stay off; per-model settings live in the run scripts.
- 2026-10-30 17:10: LLaDA2.0-mini's engine is final at `src_q73` ("引擎定在q73"); no NVFP4 KV.
- 2026-10-25: engines frozen with FP8 KV and NVFP4 W4A4 experts wherever accuracy holds (GSM8K at least BF16's − 0.02), B_f and R up ("准确率守住就换", "整体引擎基本就定型只剩debug了"). Output caps per service (21:26): short requests and long contexts 2,048; long outputs 16,384; Nemotron's short requests 4,096.
- 2026-10-28: the team's base settings stay untouched (for example, the 5% memory reserve; memory "User's engine parts").

**Method and scope**
- 2026-10-31, after GB4's read: **FS is one priority formula on every workload**, priority = prefill + w × remaining decode forwards; it becomes the decode order on short requests and adapts on the mix ("我觉得要general一点的方法，就是那个公式在短请求的时候会退化为fs，混合负载则会动态调整。也就是短请求和混合负载共用同一个公式"). No per-workload switch (`CONFIG.md` Section 2.1; CPU check §10.245).
- 2026-10-31: **the complete method (FS) is without the guard**: three estimation steps (prompt vector at arrival, the first denoising forward's mask vector, the blend at block boundaries), SRPT on the estimate. **The main metrics are mean latency, P90 and the related SLOs**; the guard (γ-Boost, C = 1) has its own supplementary section for P99 ("fs完整版就是不带guard的，带guard是单独补充一章节应付p99，然后主要是mean latency、p90以及相关slo"). The remaining experiments are discussed once the three models' engines are final.
- The method's three steps were fixed on 2026-10-18; its name is "Dynamic Block-level scheduling" (2026-10-20).
- R = 1,024 is the main configuration of ordinary inference (2026-10-21). This is not a departure from (m2).
- Probes are a measured alternative that no deployment uses (2026-10-24), and are removed from the paper (2026-10-28).
- Agents: the memory path (host tier + asynchronous copies) + our session order. The KV capacity binds (2026-10-23/24). Baselines: FCFS, SGLang, and Continuum's program order (2026-10-25).
- I-DLM is not evaluated (2026-10-19). Block length 64; train-free only; schedule first, backend second.
- Metrics (2026-10-31): mean latency, P90 and the related SLO attainment are primary; P99 only in the guard's section. The paper reports the loads where requests queue (2026-10-29).

**Evaluation**
- 2026-11-01: **`setting.md` holds the agreed settings** — heavy load in every main experiment; the short workload at BurstGPT W2 (real) and Poisson 1.5 C, the mixed workload at W2, Poisson 1.5 C and 2.0 C, both on all five models; the light-load section from LLaDA2.0 alone (J2's order 0 at 0.9, 1.0, 1.1 C); no other light-load run. Keep runs minimal ("跑太多没有意义").
- 2026-11-01: the system serves every model: Diffusion-Gemma and Nemotron get the host KV tier, the memory admission and SplitKV for the mix.
- Baselines: DWS re-implemented (three orders), SPF and MLFQ (order 0); SPF is the baseline where the prompt decides the work (the mix). Agents: call-FCFS, Continuum, Autellix.
- The paper holds current data only (the newest engine and scheduler): no "final engine" narrative, old data deleted, missing runs as blue `\tbr`, at most 25 pages. Figure 1 is Ken's PNG with a third panel in his style (2026-11-01); Ken's other figures stay unless the user asks.

**Working rules**
- Reply in Chinese; repository documents in English. Commit only when asked: code to `private/attention`, never `origin` or `upstream`.
- Charge `TG-CIS250367` (2026-10-27; 322 SUs on 11-01, 2 SUs per rtx-small node hour). Run what the user asks; do not start other GPU work on my own.
- Survey prior art before building, with links in `dev_note.md`. Make paper edits in the local `main.tex` (backup, scratch compile), with sources in `sources.md`.

## 2. How to run

Rules and paths: `CONFIG.md` Sections 4–5. In short:
- A job = a submit script (`m8/<area>/submit_<name>.sh`: header with the reading rules, lane variables, `PRETEST`, `sbatch -t <unused limit> m7/lanes5.sbatch`) + a reader written before it runs.
- Engine settings: copy the lane variables of `CONFIG.md` Section 1 exactly. Scheduler arms: `CONFIG.md` Section 2.
- Login-node tests: `env PYTHONPATH=$T/python:$T/flux-kernel/python <conda python> m7/debug/run_suite_login.py -q -p no:cacheprovider -rf .` in `$T/test/runtime`.
- Readers with numpy: `env PYTHONPATH=pyenv/plot pyenv/sglang_0522/bin/python <reader> <run dir>` (system python3 has no numpy).

## 3. Pitfalls (still valid; the full history is in the archive)

The run rules of `CONFIG.md` Section 4 come first. In addition:
- Python `str.replace` / regex edits: check that the anchor is non-empty (`s.replace("", b)` inserts `b` everywhere), assert it is present, and check every match: a regex edit of chain66's queue also replaced its queue update and would have resubmitted one job forever (2026-11-01).
- Do not read a result file of a scenario that is still running. Login-node reads of files a job writes can be stale for tens of seconds.
- Host–device syncs per denoising step cost throughput: test per-step code under `torch.cuda.set_sync_debug_mode("error")`. CPU work between plans idles the GPU: run servers with `OPENBLAS_NUM_THREADS=1`.
- Do not time-scale long traces with idle periods (BurstGPT); keep `--thin-ref-rate 1.9` so every schedule uses the same windows.
- A saturation estimate from a run that is not saturated is too high. State absolute rates until the capacity is measured on the engine in use.
- Policy-log windows: request ids recur in the next scenario of the same server; end a scenario's window first.
- The FluxServe server renames its process (`setproctitle`), so stop it by its process tree, not by `--port` in the command line.
- The HF reference model is wrong in the container (transformers 5.17); use FluxServe's own forward for traces.
- `flux_scheduler` does not import in the conda env (a stale editable install): native-scheduler tests run in the image or via `m7/debug/run_suite_login.py`.
- A W4A4 engine is not bitwise reproducible across servers: b12x adds the experts' outputs with BF16 atomics (KT5).
