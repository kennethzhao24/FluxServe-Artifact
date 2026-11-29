# Status: dp-scheduler (handoff; start here, then `CONFIG.md`)

Rewritten 2026-10-31 01:50 on the user's request ("你整理一下所有的doc吧，清理掉过时的内容、重点保存最新的配置以及scheduler的设置，避免再出差错").
- **`CONFIG.md`** holds the current engines, the scheduler settings and the run rules. It is the source of truth.
- This file holds the state of the evaluation, the queue, what waits for the user, the user's standing decisions and the pitfalls.
- The previous file (the dated log from 2026-10-08, the plans and records of 2026-10-12 to 10-14, every decision verbatim) is `archive/2026-10-31/status.md`.

## 0. Now (2026-10-31 20:53)

### 0.1 State of the evaluation per model

Results are in `result.md` (per model, the current engine first); the findings in `dev_guide.md` Section 10 (10.1–10.199 in `archive/dev_guide_findings_10.001-10.199.md`, numbering kept).

- **LLaDA2.0-mini (main), frozen engine `src_q73`.**
  - **Short workload:** SL3 (job 3659885, §10.204) on src_q73, order 0. FCFS / FS (no guard) of the mean: W2 1.945, W1 1.319, Azure code 1.003, Poisson 0.9 / 0.95 / 1.0 0.950 / 0.843 / 1.021.
  - **Higher loads:** W2 / W1 / Azure x1.2 1.910 / 2.158 / 1.029; Poisson 1.1 / 1.2 / 1.3 1.408 / 1.635 / 1.734 (the Oracle 1.48–2.57x where requests queue).
  - **Below capacity no order helps:** nothing waits beyond the 128-row batch (memory: gain needs a queue).
  - **Mixed workload:** SM20 / SR20 (§10.162, §10.171): FS beats FCFS in W2, W1 and Poisson 1.0, not in Azure code. SPF beats FS (1.312x against 1.178x, order 0), and the Oracle reaches 1.595x. The causes were found (§10.180–10.189: the estimator's overhead and the long contexts' wait).
  - **Comparisons:** at equal numerics FlowServe's engine serves 1.471x SGLang 0.5.22 (SC2, §10.183). DWS ran on the BF16 engine (J13, J14).
- **LLaDA2.1-mini / LLaDA2.2-mini, `src_q62`.**
  - Short workload SL21 / SL22 (§10.156, §10.159): FS 1.32 / 1.29 / 1.33x and 1.19 / 1.24 / 1.29x over S1, S2, S3, S6.
  - Mixed: inputs MI2; SM22 read (§10.173, §10.175).
- **Diffusion-Gemma: served engine since 2026-10-31 00:51, tree `src_q87` since GL1 (12:51; `src_q84` before)** (C 5.899; at vLLM's numerics 5.100; GSM8K 0.9541 / 0.9500; FV6, §10.237).
  - **Its inputs, measured again (user: "gemma和nemotron应该都得重新测，cpu可以测的话就直接测吧"):** `m8/short/gemma_c2k_q84`: C 5.899, δ 5.896, schedules `c590` (login node, from FV6, §10.245); profiles (mask layer 18), Oracle table (5,845) and the formula's costs from IN1 (§10.246).
  - **Long-prompt fault found by IN1, fixed in `src_q87` (user, by 12:15: "先把gemma的bug修了"; §10.247):** every prompt in three or more prefill chunks (above 16,384 Gemma tokens) failed with `N pages for one request, at most 128`, because the runner's KV ledger counted only a chunked prefill's last chunk. `src_q87` = `src_q86` + the ledger fix + one page of window margin with the page pool. CPU tests pass (runtime suite 1,550 passed, 0 failed). **GL1 = 3665722 (§10.248): 40 of 40 long prompts one at a time and 40 of 40 eight at a time; the short burst's capacity90 5.880 (FV6 5.932 / 5.865). Gemma's served tree is now `src_q87`.**
  - The paper's Gemma schedule results are from the old engine (B_f 16, C 3.588; inputs in `m8/short/gemma_c2k`). Redoing them is among the remaining experiments.
- **Nemotron-14B: new engine `src_q86` = graphs every 8 rows + plans of 2 + `--fused-ops qkv,norms`** (user 01:30, and after GB4: "带上fused attention"; GB4, §10.244: 1.421x the frozen engine's burst capacity, GSM8K 1,219 0.9221 against 0.924).
  - The schedule results so far are the frozen engine's (C 0.716; SN1 FS 1.13 / 1.15 / 1.18x, §10.159). **The new engine's inputs (IN1, §10.246): C 1.056 req/s (1.475x the frozen engine), δ 2.566, schedules `c106`, profiles (mask layer 19), the formula's costs** in `m8/short/nemotron_c4k_q86`.
- **Agents: moved to the current LLaDA2.2 engine on `src_q73` (2026-10-31 20:53, user: every model on the newest engine and scheduler; §10.254).** AG5's results (`src_q62`, R = 16, session order) are superseded. JA1 runs the formula (no session rule) with memory admission at R = 1,024 and the prefix cache, against call-FCFS, Continuum and PLAS, plus FS without the host tier. It is queued by chain62 after J5.
- **Paper** (`OSDI_2027___FlowServe/main.tex`, 25 pages, current data only): 8 runs marked `\tbr{}` (list in §10.208, `sources.md` S49). **13:22 (user: "先把fcfs的gemma跟vllm比的数据放进论文吧，相同设置和topk"): Diffusion-Gemma against vLLM 0.32.0 added** (§7.5 "Comparison with SGLang and vLLM", the introduction, the contributions, the baselines; `sources.md` S55): FCFS on both, 5.10 against 4.24–4.48 req/s at vLLM's numerics (1.14–1.20×), 5.90 with top 64 (1.32–1.39×), the same 14.2–14.7 steps per canvas; FV6 against VL2/VL3's vLLM on other nodes, so a `\tbr` asks for one node with latency under Poisson arrivals. Still 25 pages. 13:36 (user: "更新一部分吧：论文的评测设置更新，不需要待跑…就是除了调度的其他都可以更新了"): **everything but the scheduling results now states the current engines** (`sources.md` S56): the setup (Gemma B_f 32, top 64, C 5.90; Nemotron C 1.06; GSM8K 0.954 / 0.922), §5.2 (Gemma R 128, B_f 32), §5.3 (a burst uses at most 321 of 1,088 pages), a new §5.4 paragraph "Fused Layers for Diffusion-Gemma and Nemotron" (VL3 1.24–1.26×, FV3 +3%, top 64 1.15×, Nemotron plans of 2 1.35× + fusions 5%), the implementation and §7's roadmap; the vLLM `\tbr` removed. Still from the earlier Gemma / Nemotron engines until rerun: §7.2–7.4, the τ and overhead tables, Figure fig:contention. 25 pages, no error.
- **Code:** trees `src_q74`–`src_q86` are not committed (the last commit is `src_q73` = `5306b03` on `private/attention`).

### 0.2 Queue

- **chain64** (`m8/sched/chain64.sh`, nohup on login2 since 21:11, log `m8/sched/chain64.log`; §10.254 addendum; user, 21:10: "可以") replaces chain63, chain62 and chain61 (stopped by PID). Order: J2 (pending) → **JA1 (agents)** → JB12 → JB20 → J3 → JBg → J4 → JBn → J5 → JX1 (ablations). At each slot it submits the first job whose checks pass, so a JB job waits for its DWS table without holding the GPU queue. The DWS predictor jobs moved from skx to icx (3666565–3666569; skx's estimate was 11-03). The JB scripts now fail on a missing DWS table (before, the DWS arms would have run silently as srpt + aging). Readers: `m8/agent/ja1/ja1_read.py`, `m8/sched/abl_read.py`.

- **2026-11-01 01:51: chain66** (`m8/sched/chain66.sh`, log `chain66.log`; `develop_doc/setting.md`, §10.258) replaces chain65: DG1 = 3667170 running → **JH = 3667283** pending → J3 → J4 → J5 → JB12 → JB20 → JBg → JBn → JA1 → JX1a → JX1b; the short workload at W2 + Poisson 1.5 C, the mix at W2 + 1.5 + 2.0 C. J2 = 3666399 cancelled after order 0 (its light load at 0.9, 1.0, 1.1 C is the light-load section). Diffusion-Gemma's and Nemotron's mix wait for their memory path (survey running, `m8/mixgn/survey.md`).
- **chain65** (2026-11-01 01:20; §10.256; user: diagnostic first, then heavy load only, the light load as its own section) replaces chain64 (stopped by PID): J2 = 3666399 running (both load sets) → **DG1 = 3667170** (the light-load loss's diagnosis, pending) → JA1 (resubmitted, 03:47:00) → JH (LLaDA2.1/2.2 at Poisson 1.1–1.3 C) → JB12 → JB20 (waits for LLaDA2.0's DWS table, rebuilt by 3667178 on icx: the first build died at Python start) → J3 → JBg → J4 → JBn → J5 → JX1a → JX1b, every one on the heavy set (W2 0.5, W1 0.9, Poisson 1.1/1.2/1.3 C). Log `m8/sched/chain65.log`.
- **J1 = 3666314 done** (18:20–23:34) **and read** (§10.255; `m8/sched/j1_read_3666314_m21.txt`, `_m22.txt`): (v1) holds; W2 and W1 gain on both models in every order (LLaDA2.1 2.07–2.19x / 1.23–1.32x, LLaDA2.2 1.99–2.07x / 1.22–1.41x), FS 60–81% of the Oracle's gain there; **Poisson 0.9 loses on both (and Poisson 1.0 on LLaDA2.1, Azure code on LLaDA2.2) by 4–20% where the Oracle is flat, not explained yet**; LLaDA2.2's loads moved (capacity 1.045 x C). Its results replace SL21/SL22 in the paper (decision before the job), not yet applied (§0.3 item 11). **J2 = 3666399 running** since 23:35 (LLaDA2.0); JA1 = 3666948 pending behind it. The DWS tables exist (icx jobs done by 21:46).
- **JX1a / JX1b prepared, not submitted (2026-11-01 00:34; waiting for the user, §0.3 item 10):** `m8/sched/submit_jx1a.sh` (limit 03:20:00) = JX1's arm (1a), the co-design 2x2 that the paper's figure review asks for first (FCFS and A x block-synchronous and plans of two forwards, on one GPU, plus FS with plans of two forwards) + arm (1b) on GPU 1; `m8/sched/submit_jx1b.sh` (limit 03:35:00) = the rest of JX1 (guard frontier, (1c), Gemma past saturation). Both dry-run clean; together they are JX1's 21 runs. chain64 still holds JX1 (06:05:00) at the end of its queue; use JX1a + JX1b or JX1, never both.
- (stopped 20:57, replaced by chain63) **chain61** (`m8/sched/chain61.sh`, log `m8/sched/chain61.log`; replaces chain60, stopped by hand before 19:20 because the DWS CPU jobs wait in the skx queue): **J2 = 3666399 queued behind J1**; then JB12 (once J2 has started and the DWS jobs 3666369–3666373 have ended) → JB20 → J3 → JBg → J4 → JBn → J5, each once the previous has started (§10.253). User, by {T}: "那就dws跑三次，剩下的跑一次吧。开始吧".
- **J1 = 3666314 running since 18:20** (`m8/sched/submit_j1.sh`, limit 07:10:00): LLaDA2.1 (GPU 0, rebased inputs `m8/short/llada21_c2kfv_q73`) and LLaDA2.2 (GPU 1): FCFS / FS / Oracle × 3 orders, LLaDA2.2's ladder. Reader `sched_read.py main <run> --model 21|22`.
- **P0 = 3665880 done** 14:43–18:19 and read (§10.252; `m8/sched/p0_read_3665880.txt`): the formula beats the decode term alone on LLaDA2.0 (DC/FS 1.070 W2, 1.087 P1.0); Gemma FS 1.78× / 1.38×; LLaDA2.2's C holds, **LLaDA2.1's moved (0.946×) and was rebased on the user's choice**; both Oracle tables 5,845; `slo_ref.json` written.
- **Then, by the plan (§10.251; user, by 14:43: "先把我说的跑完"):** J1 LLaDA2.1 + 2.2 (`src_q73`), J2 LLaDA2.0 (`src_q73`), J3 Diffusion-Gemma (`src_q88`), J4 Nemotron (`src_q88`): FCFS / FS (the complete formula) / Oracle × 3 orders, the ladder under the formula (order 0); J5 the mix (FCFS / SPF / FS, one order). The supplementary runs wait. About 45 node hours.
- GL1 = 3665722 (Gemma's long prompts and FV6's burst on `src_q87`) ran 12:43:34–12:51:16 and is read (§10.248; `m8/short/gl1_read_3665722.txt`): all reading rules met.
- **Done (user, by 12:40: "等拍完后，建一颗新树保存所有模型和引擎、scheduler最新的状态"): `src_q88`** (§10.249; index `src_q88/STATE.md`) = `src_q87`'s code byte for byte + `state/` (every engine's lane variables, the scheduler's settings, scripts, native build, Gemma's MoE tables, the scheduler's inputs; 313 files with checksums; `EXTERNAL.txt` for the image, checkpoints and datasets). New Gemma and Nemotron runs use it.
- IN1 = 3664930 (the two new engines' inputs) ran 02:30:42–03:27:08 and is read (§10.246; `m8/short/in1_read_3664930.txt`). qvrtx takes one running and one pending job.

### 0.3 Waiting for the user

0. (Answered: baselines = DWS (three orders) + SPF + MLFQ (order 0), §10.253; running through chain60.)
1. **The three engines are final (LLaDA2.0 `src_q73`, Gemma `src_q87` since GL1, Nemotron `src_q86`) and their inputs are measured: the remaining experiments are to be discussed** (the list in item 4).
2. LLaDA's `--fused-ops qkv` (+5.1% in FV1; b12x kept).
3. (Answered by 12:15: fix Gemma's long-prompt fault now; done in `src_q87`, validated by GL1, §10.247–10.248.)
4. **The remaining experiments: discussed with the user once the three models' engines are final** (user, 2026-10-31: "等三个模型的引擎定型了我们再讨论剩下的实验"). Among them: the 8 `\tbr` runs; **the formula (FS) on the short workload** (so far only its decode term ran there; `CONFIG.md` Section 2.1); FS (no guard) on the four other models; the Gemma and Nemotron schedule runs on their new engines (inputs from IN1); the mix reruns on `src_q73`; LLaDA2.0-mini's orders 1 and 2; the guard's P99 section.
5. The paper's DWS text (J14); J9c (SGLang at 256 running requests); B.0f (TP 2) and the B200 (Phase 4).
6. Stage B's next step (launch forward f+1 before handling forward f's finished blocks; §10.199–10.201).
7. The Table 1 mock-up (`paper_build_tabalt`), never answered.
8. (Done 13:09 on the user's word: `src_q74`–`src_q87` committed one per tree, docs committed, pushed to the private repo only, `attention` merged into `dp-scheduler`; §10.250.)
9. (Answered by 13:01: the LLaDA engines and the agents stay on `src_q73` / `src_q62`; which model runs on which tree is CONFIG.md Section 0.)

10. **Move the co-design ablation forward?** (2026-11-01 00:34) The figure review's most valued new figure, the 2x2 of scheduling policy x execution granularity, is JX1's arm (1a), last in chain64's queue (after J5, about two days out). Proposed: JX1a right after JA1 (it would delay J3 by about 3 h), JX1b where JX1 is now. Needs a new chain (chain64 stopped by PID).

11. (Superseded 2026-11-01 01:20, §10.256: heavy load only; J1's W2/W1 + JH's Poisson 1.1–1.3 C are LLaDA2.1/2.2's heavy results; the light-load runs go to the light-load section, whose job follows DG1.) **J1 into the paper.** J1 replaces SL21/SL22 (fig:eval:models, the C of LLaDA2.1 15.40 -> 14.57, §8.2's Poisson sentences), but J1 contradicts the paper at Poisson (FS loses 4–12% on LLaDA2.1 where SL21 gained 1.19x). Apply now with the losses stated, or after checking each run's work first (and with J2–J5, so fig:eval:models is not half old)?

12. **DG1's reading and the light-load section's job** (after DG1 = 3667170): its decision rules pick the fix (the policy log, the next_plan path, or none); then the light-load job (FS against FCFS at light load with repetitions) is designed and shown to the user.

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
- Four workloads: short requests, long contexts (alone), long outputs, and the mixed workload (option a: Mooncake input lengths x ServeGen R1 output classes). Agents are separate. No ablation ladder for Nemotron and LLaDA2.1 (2026-10-25).
- SPF is the baseline where the prompt decides the work (long contexts, the mix).
- The paper holds current data only: no "final engine" narrative, old-engine data deleted, missing runs as blue `\tbr`, at most 25 pages (2026-10-30). Restyle only the user's Figures 4–8 (never Ken's 1–3).

**Working rules**
- Reply in Chinese; repository documents in English. Commit only when asked: code to `private/attention`, never `origin` or `upstream`.
- Charge `TG-CIS250367` (2026-10-27). Run what the user asks; do not start other GPU work on my own.
- Survey prior art before building, with links in `dev_note.md`. Make paper edits in the local `main.tex` (backup, scratch compile), with sources in `sources.md`.

## 2. How to run

Rules and paths: `CONFIG.md` Sections 4–5. In short:
- A job = a submit script (`m8/<area>/submit_<name>.sh`: header with the reading rules, lane variables, `PRETEST`, `sbatch -t <unused limit> m7/lanes5.sbatch`) + a reader written before it runs.
- Engine settings: copy the lane variables of `CONFIG.md` Section 1 exactly. Scheduler arms: `CONFIG.md` Section 2.
- Login-node tests: `env PYTHONPATH=$T/python:$T/flux-kernel/python <conda python> m7/debug/run_suite_login.py -q -p no:cacheprovider -rf .` in `$T/test/runtime`.
- Readers with numpy: `env PYTHONPATH=pyenv/plot pyenv/sglang_0522/bin/python <reader> <run dir>` (system python3 has no numpy).

## 3. Pitfalls (still valid; the full history is in the archive)

The run rules of `CONFIG.md` Section 4 come first. In addition:
- Python `str.replace` edits: check that the anchor is non-empty (`s.replace("", b)` inserts `b` everywhere), and assert it is present.
- Do not read a result file of a scenario that is still running. Login-node reads of files a job writes can be stale for tens of seconds.
- Host–device syncs per denoising step cost throughput: test per-step code under `torch.cuda.set_sync_debug_mode("error")`. CPU work between plans idles the GPU: run servers with `OPENBLAS_NUM_THREADS=1`.
- Do not time-scale long traces with idle periods (BurstGPT); keep `--thin-ref-rate 1.9` so every schedule uses the same windows.
- A saturation estimate from a run that is not saturated is too high. State absolute rates until the capacity is measured on the engine in use.
- Policy-log windows: request ids recur in the next scenario of the same server; end a scenario's window first.
- The FluxServe server renames its process (`setproctitle`), so stop it by its process tree, not by `--port` in the command line.
- The HF reference model is wrong in the container (transformers 5.17); use FluxServe's own forward for traces.
- `flux_scheduler` does not import in the conda env (a stale editable install): native-scheduler tests run in the image or via `m7/debug/run_suite_login.py`.
- A W4A4 engine is not bitwise reproducible across servers: b12x adds the experts' outputs with BF16 atomics (KT5).
