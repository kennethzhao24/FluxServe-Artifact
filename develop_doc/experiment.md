# Experiments (FlowServe, OSDI '27)

This file holds the design of 2026-11-08: the models, the four workloads, the compared algorithms, the engine work they need, the protocol, the plan and the decisions in force. The engine and its lane variables are in `CLAUDE.md` §0 and `CONFIG.md`; the results are in `result.md`.

The user, 2026-11-08: "现在我重新说一遍：三个llada，其中llada2.2修复一下prompt的问题，nemotron 8B扩散模型（帮sglang接近来），gemma。然后四种trace：chat，reasoning, mixed, agent.基线按照上面我们商量好的来即可，基线新加一个sglang，你把之前旧内容归档，这个记录在新的experiment.md上". Nothing of this design has run. It waits for the user's review of the documents ("你设置好spectrum以及experiment.md, claude.md,我确认后继续").

**Everything earlier** — the short and mixed workloads' campaign against block-synchronous baselines (2026-11-05 to 11-08), its job table, DP1, its readers and open items, and the older decisions — is in `archive/2026-11-08/experiment.before_redesign.md`. Its results stay in `result.md`, which the paper still cites.

## 1. Models

| model | kind | in this design |
|---|---|---|
| LLaDA2.0-mini (the main model) | MoE, blocks of 32 at B_f 256 (2026-11-09; 64 at 128 before) | as on `f502990`, apart from the block and B_f |
| LLaDA2.1-mini | MoE, blocks of 32 at B_f 256 (2026-11-09; 64 at 128 before), editing decoder | as on `f502990`, apart from the block and B_f |
| LLaDA2.2-mini | MoE, blocks of 32 at B_f 256, Levenshtein editing decoder | rendered with its own chat template (`user` / `assistant` roles) in the new commit; `f502990`'s server renders every LLaDA model in LLaDA2.0's `HUMAN` / `ASSISTANT` format (user: "其中llada2.2修复一下prompt的问题") |
| Diffusion-Gemma 26B-A4B | MoE, canvas 256 | as on `f502990` |
| Nemotron-Labs-Diffusion-8B | dense, 34 layers, hidden 4,096, 32 / 8 heads, block 32 | replaces the 14B (user: "nemotron不开self-spec但是用扩散模型，跑8Bdense模型"): `nvidia/Nemotron-Labs-Diffusion-8B`, revision `16c67f05` in `HF_HOME`, diffusion mode without self-speculation; its B_f is chosen by measurement (§7; user: "8B测一下之后选") |

- One RTX PRO 6000 Blackwell Server Edition GPU per model (sm_120).
- **No request uses a thinking mode.** LLaDA2.0 / 2.1's templates hard-code thinking off, and LLaDA2.2 is a NO-THINK variant. Only Diffusion-Gemma and Nemotron have a switch, so a thinking workload would differ across models (`dev_note.md` §52 D).
- **Self-speculation** is left out because its paper finds it "especially effective in low-concurrency settings" and says "AR remains well suited for compute-bound high-concurrency scenarios" (`dev_note.md` §52 G). These experiments are heavy-load.
- **Earlier checks on `f502990`:** NF1 (3682802) served the 8B with fi8 fixed: 0 hidden runaways, GSM8K 0.920 against FA4's 0.930.

## 2. Workloads

| # | workload | arrivals | what it shows |
|---|---|---|---|
| 1 | chat | BurstGPT W2 (a real trace thinned to a mean of 0.5 C; its busiest minute is above 2 C) | conversations under real bursty traffic: long-tailed output lengths |
| 2 | chat | Poisson 1.5 C | sustained overload |
| 3 | reasoning | BurstGPT W2 | math and code tasks: concentrated output lengths and fast blocks |
| 4 | reasoning | Poisson 1.5 C | sustained overload |
| 5 | mixed | BurstGPT W2 | chat and reasoning requests in one stream, 1:1 |
| 6 | mixed | Poisson 1.5 C | sustained overload |
| 7 | agent | session starts of a real agent trace (Mooncake's tool-agent trace) rescaled to a mean of 1.0 C_A, and a sweep of k = 0.5, 0.75, 1, 1.25, 1.5 × C_A (user: "agent到达方式按照真实trace来设置即可，也可以做负载扫描，都可以") | multi-round coding-agent sessions with tool-call gaps, long shared prefixes and the prefix cache |

- **Requests are benchmark prompts with the models' own outputs; real traces give only arrival times** (user: "但是真实trace是llm，所以我觉得就用ShareGPT、LMSYS、GSM8K、HumanEval、MBPP 这类短 prompt就行了，最多加一个LongBench"). dLLM serving papers build their workloads this way (`dev_note.md` §52 A).
- **No long-context setting.** The four workloads replace the short and mixed ones (user: "没有short和mix了"). The agent sessions carry long contexts and exercise the prefix cache.
- **Chat and reasoning without thinking** differ in the spread of their output lengths and in the work per block, not in the mean length (`m8/reason/chat_vs_reason.py` → `m8/reason/chat_vs_reason.txt`, RS3b's light runs at Poisson 0.2 C under FCFS on `f502990`).
  - Chat's output p90 / p50 is 4.4–5.2 (Diffusion-Gemma 2.2), reasoning's 1.5–1.7 (Nemotron-14B 2.6).
  - A reasoning block takes 1.5–2.3× less time. Chat / reasoning: LLaDA2.0 0.53 / 0.31 s, LLaDA2.1 0.32 / 0.14, LLaDA2.2 0.27 / 0.14, Diffusion-Gemma 0.33 / 0.22, Nemotron-14B 0.56 / 0.36.
- **Files** (built 2026-11-08 by `m8/reason/build_reason.py`; a rerun gives byte-identical files): `data/chat/`, `data/reasoning/` and `data/mixed/`, each with 4,000 evaluation prompts, a disjoint calibration file and a STATS.md.
  - Grading references are in `data/reasoning/refs.jsonl` (3,269), the graders in `m8/reason/grade_reason.py` (`--check`: HumanEval 164 / 164, MBPP 973 / 973, GSM8K 1,319 / 1,319, GSM8K train 813 / 813).
  - No prompt exceeds any model's window, LLaDA2.2 with its own template included (`m8/reason/window_check.py` → `data/<workload>/WINDOW.md`; the longest is 1,525 tokens).
  - Output caps come from the lanes' `MAXTOK` (2,048; Nemotron 4,096), which overrides the rows' `max_tokens` through the client's `--max-tokens`, as for the earlier short workload.
  - The thinking variants built earlier that day are in `data/archive/2026-11-08_thinking/`.

**Chat.**
- Alpaca and LMSYS-Chat-1M from the earlier short workload's splits: 1,800 evaluation and 200 calibration prompts each (`data/eval_{alpaca,lmsys}.jsonl`, `data/calib_{alpaca,lmsys}.jsonl`).
- ShareGPT first turns fill the evaluation pool to 4,000 distinct prompts, so that no schedule repeats a prompt (a W2 schedule takes up to 3,874). They come from `data/sharegpt/sg_eval.jsonl`: 6,000, filtered as vLLM's serving benchmark filters ShareGPT.
- No system prompt; temperature 0; output cap 2,048 (Nemotron 4,096).

**Reasoning.**
- GSM8K test (1,219 evaluation, 100 calibration) and BigCodeBench (1,026, 114), both the earlier short workload's splits.
- HumanEval (164) and MBPP (974, all four splits; one prompt over 3,072 tokens dropped), with 10% of each for calibration. GSM8K train fills the evaluation pool to 4,000 distinct prompts.
- **Wording:**
  - GSM8K: the earlier prompt, "Solve the following grade school math problem. Return the final answer after the reasoning.";
  - BigCodeBench: the earlier prompt, with its system prompt;
  - HumanEval: the repository's prompts (`repo/data/humaneval.jsonl`);
  - MBPP: its original prompt with the three asserts.
- Caps and temperature as chat.
- MATH-500 is dropped (user: "主要是现在的dllm最大模型也就100B，所以不要给太复杂的任务"). It was downloaded and stays unused.
- **Scored** by GSM8K exact match and pass@1:
  - BigCodeBench by `m8/acc/bcb_grade.sbatch`;
  - HumanEval and MBPP by `m8/reason/grade_reason.py`, whose references pass 164 / 164 and 973 / 973.

  Model-written code runs on a CPU compute node; that sbatch is not written yet.

**Mixed.**
- Chat and reasoning requests 1:1, from the two pools above: each request's class is drawn i.i.d. with probability 0.5 from a fixed seed.
- PASCAL ([arXiv 2602.11530](https://arxiv.org/abs/2602.11530)) builds its chat-and-reasoning scenario the same way, replacing half of the chat requests with reasoning ones.

**Agent.**
- **Sessions:** OpenHands trajectories on SWE-rebench (`data/swe_rebench_oh`, from nebius/SWE-rebench-openhands-trajectories), replayed as JA1 did (`m8/agent/ja1/`).
  - There are 300 evaluation and 100 calibration sessions of about 60 rounds.
  - A round's prompt is the recorded history, so the next round does not depend on whether the model solves the task.
- **The prefix cache** is on, as in JA1.
- **Tool-call durations** are added between a round's answer and the next round's arrival (user: "补回放数据里工具调用的耗时"). They are sampled per tool type from TraceLab's measured latencies (`dev_note.md` §52 E): [arXiv 2606.30560](https://arxiv.org/abs/2606.30560), [github.com/uw-syfi/TraceLab](https://github.com/uw-syfi/TraceLab), 432,510 tool records from Claude Code and Codex sessions, with `tool_wall_latency_ms` and `tool_internal_latency_ms`, under CC BY 4.0. The data and the sampler are in `traces/tracelab/` (SHA256 checked) and `m8/agent/tooltime/` (`build_tooltime.py`, `tooltime_{eval,calib}.json`: `{trajectory_id: [seconds after each round]}`, seeded by SHA-256 of seed, split, trajectory, round and call; `STATS.md`).
  - **Measure:** TraceLab's effective latency, the tool-reported one where present, else the wall time.
  - **Mapping:** `execute_bash` ← Codex's `exec_command`, capped at 30 s (OpenHands' no-output timeout) and at the call's own timeout; `view` ← Claude's Read, the edits ← Edit, `create` ← Write, `task_tracker` ← TodoWrite, each within its execution mode (≤ 1 s; their second mode above 1 s is permission prompts); `think`, `finish` and a session's last round get no gap.
  - **Gaps** (evaluation split): mean 0.60 s, p50 0.09, p90 1.0, p99 10, max 30; a session idles 28.5 s at the median, 28–38% of its span at JA1's paces.
  - **Sensitivity:** a `_claude_bash` variant takes Claude's Bash (blocking, with permission waits; mean gap 5.5 s). Codex returns 30% of its calls at a yield near 1 s while the command runs on, so the default under-represents long commands.
- **The host tier is on for every policy** (user: "所有策略的 host tier 设成一样", then "host tier所有策略统一开吧，毕竟是contribution之一，但是要好好做"). In JA1 the host tier cost FS its prefix-cache share (0.870 / 0.551 of the prompt tokens in the bursts of 64 / 128, against Continuum's 0.95), and FS without it was 5.66 / 6.94× faster than call-FCFS against 2.98 / 1.53× with it. That loss is diagnosed and fixed in the new commit before the agent runs (§6, item 9).
- **Model:** LLaDA2.2-mini only (user: "agent反正只跑llada2.2"), as JA1.
- **Metric:** a session's completion time, its last round's end less its first round's arrival, mean and P90, as in JA1.

**Arrivals and schedules.**
- **Generator:** `flux-scheduler/tools/rebase_scenarios.py --capacity C` of the commit that runs.
  - Below 2.87 req/s it also takes `--bgpt-ref-capacity C`. W2 then keeps its 45 minutes and is thinned, instead of stretching.
  - Poisson k C is seed 302's draw at 1.0 C with its times divided by k (`m8/short/hl_sched.py` → `<data dir>_hl/arr`).
  - `<data dir>_heavy/arr` links W2 and the Poisson schedules the jobs use.
- **Requests per schedule** follow the earlier rules:
  - W2 has 3,874 requests where C is at least 2.87 req/s; below that it keeps its 45 minutes and is thinned to 0.5 C.
  - Poisson 1.5 C has 2,000 requests on the LLaDA models, 1,000 on Diffusion-Gemma and 600 on Nemotron.

  The counts per model and workload are fixed once C is measured. Under overload a schedule's mean depends on its request count, so the paper states each count.
- **The agent's arrivals** (`m8/agent/agent_arrivals.py`; user: "agent到达方式按照真实trace来设置即可，也可以做负载扫描，都可以"):
  - Sessions are recovered from Mooncake's tool-agent trace by prefix chains (a request continues another when that one's whole input blocks are a prefix of its own beyond the application's shared preamble): 19,581 sessions, 2,120 of two or more rounds.
  - The trace's own sessions are short (1.5 rounds) and its round-to-round gaps long (p50 117 s, p99 861 s, model time included), so only its session starts are used; the replay's rounds and TraceLab's tool times give the rest.
  - The first 300 multi-round starts keep their shape and are rescaled to a mean of k × C_A / R̄ session starts per second (R̄ = 59.07 rounds a session over JA1's seed-0 order). At k = 1 the minute peaks reach 1.5× and 10-s windows 2× the mean, so busy periods exceed C_A.
  - C_A is the round capacity (JA1: 23.412 rounds / s on LLaDA2.2 on `9b5b5eb`), measured again on the new commit; the provisional schedules in `m8/agent/arr_trace_provisional/` use JA1's and are rebuilt then.
  - JA1's closed bursts of 64 and 128 sessions stay only as the host tier's gate (§6, item 9).

**FS's and DWS's inputs.**
- **Chat, reasoning and mixed:** FS's profiles and DWS's tables come from each model's 614 calibration traces of the earlier short workload (Alpaca, LMSYS, GSM8K, BigCodeBench).
  - ShareGPT, HumanEval, MBPP and GSM8K train are transfer, as in RL1's ShareGPT test.
  - DWS's tables must cover every request (`CONFIG.md` §2.1), so they are scored on the new prompts on the CPU.
  - LLaDA2.2's traces were rendered in LLaDA2.0's format, so its profiles are traced again with its own template.
- **Nemotron-8B** has no calibration traces: they come first, then its profiles and table.
- **Agent:** JA1's AI1 profiles serve LLaDA2.2 (`m8/agent/ja1/profile_llada22_swe_a5{,_mask}.npz`; traced in LLaDA2.0's format, so they are traced again too); the other models need calibration sessions.
- **δ, the prefill and the context costs:** from each workload's capacity run on the new commit.

**Window refusals.** A prompt longer than the model's window after its own tokenizer is refused under every policy and left out of C and of every comparison (user, 2026-11-03: "按拒绝处理").

## 3. Policies

The two main ideas, load-aware progressive scheduling and intra-block preemptive micro-batching, stay out of every compared algorithm. User, 2026-11-05: "load-aware progressive scheduling和preemptive micro-batching是我们的main idea，如果是这样的话，我们的baseline和任何参与对比的算法都不能有这两个". User, 2026-11-08: "SPF和MLFQ是要抢占的吗？那也只能块抢占，因为我们的main contribution就是intra-block的抢占".

| policy | execution | preemption | ranking | workloads |
|---|---|---|---|---|
| FS | plans of 2 forwards, R > B_f | inside blocks: the rows are chosen again at every plan | the complete progressive formula (`CLAUDE.md` §4) | all |
| Oracle | as FS | as FS | FS's formula with the true remaining work | where a table exists; FS's upper bound, **not a baseline** (user, 2026-11-05: "保留为 FS 的上界，不算基线") |
| FCFS | plans of 2 (`PLANFW=2 LOOKAHEAD=2`) with decode with prefill, R = B_f | none: every resident has a row in every forward | arrival | all; the reference of every ratio |
| DWS | as FCFS | none, as published | its predictor's cost estimate (MiniLM-L12 and the block-by-step surface from 2026-11-10, §9), made once at admission and never refreshed (`BLEND=1 BLENDW=0`), with aging 0.1 / 30 s | all |
| MLFQ | plans of 2, FS's R | at block boundaries only; a preempted request keeps its KV on the device | FastServe's queue levels by attained service; new requests start in queue 0 | all |
| SPF | as FCFS | none | prompt length | agent only (user: "spf只用在agent 上") |
| Continuum | as FCFS | none | program-level FCFS (the session's start); a session's KV stays on the device during its tool call for a time-to-live | agent only |
| Autellix (PLAS) | as MLFQ | at block boundaries only | program-level least attained service | agent only |
| SGLang | one build, SGLang 0.5.22 + PR #48943 (6dda4e7d2), for all five models (§6): its stock dLLM runtime, FDFO on (its default and the PR's requirement), its default schedule policy | — | — | all, on all five models (user: "把那个PR加进来吧，我们肯定得跟sglang比的") |

- **Why plans of 2 for the baselines.**
  - SGLang's dLLM runtime runs one forward per round by default (FDFO, merged 2026-07); a block-level baseline would be the older runtime.
  - Plans of 2 at R = B_f carry neither main idea: no row changes inside a block, and nothing is estimated again.
  - DP1 (3693473; `result.md`, LLaDA2.0-mini) measured this FCFS on `f502990`. Its mean / FS's is 1.6–2.0 on the earlier short and mixed schedules, against 2.4–12.5 for the block-synchronous FCFS.
- **"Only once"** (user: "其他算法（dws）等，则没有progressive scheduling，只有一次"): a baseline that estimates (DWS) estimates once, at admission. MLFQ's and PLAS's levels by attained service are their published rules, not estimates.
- **Engine options:** with plans, every policy shares every engine option, Nemotron's masked head included. The fused commit (§6, item 11) is an engine feature, not one of the two main ideas: once its gate holds it is on for every policy, with the same H per model. **Decided 2026-11-09: off in every run** ("合并commit这个就不开了"): it saves up to 5.7% of the row-forwards a block but no burst throughput beyond the lanes' ±1–2% at blocks of 64 or 32 (`result.md`, BL1 and BL2).
- **SGLang runs its own engine and numerics.** The PR serves BF16 only, with no quantized loading, and disables prefix caching and chunked prefill in block diffusion. So SGLang is compared at its own numerics, as the earlier SGLang 0.5.22 and vLLM 0.32.0 comparisons were reported (`result.md` §E), while every other policy shares FS's FP8 KV and W4A4 experts.
- **Retraction when the KV pool is full:** FS, the Oracle and SPF retract by their own priority (`RETRACTPRIO=1`) where the engine evicts. The others use the engine's default, the request with the most tokens.
- **Order 0** on every workload and policy.

## 4. Metrics and protocol

**Metrics.**
- **Main:** mean and P90 latency as FCFS / policy (and baseline / FS), plus the SLO attainment; on the agent workload, the session completion time. Secondary: TTFB and per-token latency. The P99 appears only in the P99 section (§5).
- **SLO:** a request meets it when its latency per output block is within s × the model's light-load median per block (Poisson 0.2 C under FCFS, order 0). The paper uses s = 5 for the LLaDA models and s = 10 for Diffusion-Gemma and Nemotron (`m8/judge/result_table.py`); readers print s = 2, 5 and 10.
- **SLO references:** `m8/sched/slo_ref.json`, chosen per model by `m8/sched/sched_read.py`'s `SLO_MODEL`.
  - Each model takes the larger of its earlier engine's reference and `f502990`'s (user, 2026-11-07: "slo参考选大的那个就行"): `20` 0.4140 s, `21` 0.2167 and `22` 0.1835 for the LLaDA models, `g_f502990` 0.2805 for Diffusion-Gemma.
  - These light runs ran FCFS on FS's engine with plans of 2, so they stand for this design.
  - Nemotron-8B needs its own reference, and so does LLaDA2.2 with its own template. The larger-reference rule applies there too.
- **Accuracy**, counted over every question (user, 2026-11-01: "应该是统计全部题的准确率吧"):
  - GSM8K exact match on every run's GSM8K requests. A run more than 0.03 below FCFS's or FS's on the same order and schedule is named; a single GSM8K-sized run scatters by about ±0.03.
  - BigCodeBench, HumanEval and MBPP pass@1. 1,135 of BigCodeBench's 1,140 reference solutions pass; the other five tasks are left out.
  - An exact McNemar test per policy against FCFS, with Bonferroni (`m8/sched/acc_table.py`).
  - Accuracy compares FCFS and FS only, and the LLM judge is Claude Opus 5.5 (user, 2026-11-04: "只比 FCFS 和 FS", "用opus5.5吧"; `m8/judge/run_judge.sh`).

**Protocol.**
- **Caps:** 2,048 output tokens, and 4,096 on Nemotron.
- **Standard loads:** the paper's numbers come from W2 (mean 0.5 C) and Poisson 1.5 C (user, 2026-11-03: "因为那样才是标准的0.5c、1.5c和2.0c").
- **C on the job's own engine:**
  - C is the capacity90 of FCFS on FS's engine (plans of 2, FS's R) with 1,000 evaluation prompts at t = 0 (seed 1): 0.9 n / t_90 (`m8/short/capacity90.py`).
  - It is measured per model and workload on the commit that runs (`CLAUDE.md` §0, rule 1).
  - Every job carries a capacity reference on each GPU (tags `…CC…`, `CAP_N=1000`), or cites one from a finished job on the same engine.
  - (v2) holds when each reference lies within 3% of the C its schedules were built from; otherwise the loads are named as moved.
- **One GPU per comparison:**
  - Every policy of a cell sees the same arrival times and prompts in the same order.
  - The policies of one cell run on one GPU of one job, and each ratio comes from one job's arms; the two GPUs of a node differ 10–13%.
  - SGLang runs its own server on a GPU of the same job.
- **Statistics:**
  - The first 10% of each schedule's arrivals are excluded.
  - Ratios come from a paired bootstrap with 95% intervals (10,000 resamples).
  - A schedule shows a gain (or a loss) only if its interval excludes 1.
- **Validity (v1):** every request completes, except window refusals, with no server error; GSM8K as above; hidden-token runaways counted (`m8/mixgn/hidden_tokens.py`).
- **Gates:**
  - an exact engine change: identical texts one request at a time, and the t = 0 capacity;
  - an inexact change: GSM8K within 0.02 of the reference;
  - a new flag or path: a short GPU start before any job relies on it. The new commit's options each get one: block-boundary rows, Continuum's time-to-live, LLaDA2.2's template, the agent replay's tool times and Nemotron-8B's lanes.
- **Configuration check:** `m8/rerun/actual_cfg.py --dry` before submitting and `actual_cfg.py <run dir>` once the servers start. `actual_cfg.py`, `bsify` and `rr_check_lanes` enforce the 2026-11-05 execution today, and are changed to this design's before any job.
- **Evidence:**
  - A job's reading rules and decision go into its submit script's header before it runs, and its reader is written before it runs.
  - Every number names its finished job.
  - Every run sets `NOPOLICYLOG=1`: the policy log slows FS by 3–14%.
- **Minimal runs** (user, 2026-11-01: "跑太多没有意义"): only the loads, orders and arms a claim needs.
- **Time limits:** estimated from the earlier jobs' elapsed times (§7), and distinct from every limit used since 2026-10-18.
- **Submission:**
  - from login2, with `SBATCH_ACCOUNT=TG-CIS250367` (2 SUs per rtx-small node hour);
  - qvrtx allows one running and two submitted jobs per user;
  - `m8/rerun/chain_rr3.sh <names>` submits, at each free place, the first name whose `DRY=1` passes.

## 5. Secondary experiments

All three return with the new baselines (user, 2026-11-08: "次要实验的话都可以"; earlier, 2026-11-01: "五个负载作为主实验，次实验包括：低负载情况，p99和guard两个").
- **Load sweep** (user, 2026-11-08: "其实不是轻负载扫描而是负载扫描，可以一直扫到2然后做一个那种slo 的图"):
  - Poisson loads 0.25, 0.5, ..., 2.0 C (eight), each the same seed-302 draw at 1.0 C with its times divided by the load, so the 1.5 C point is the main experiments' Poisson schedule and is not run twice;
  - chat, reasoning and mixed on every model; FCFS, DWS, MLFQ, SGLang and FS; order 0;
  - the figure is SLO attainment against the load at the paper's s (DistServe's view), with the load at 90% attainment read off each curve;
  - the agent workload's sweep of session-start rates on LLaDA2.2 (§2).
  - RL1 and RL2 swept the earlier short workload against the block-synchronous baselines; both COMPLETED, neither is read, and they belong to the earlier campaign.
- **The P99 and the guard:** FS runs without the guard in every main result. γ-Boost (γ = C_boost / (W + 1 s), C_boost = 0.5, 1, 2) appears only here. Its data so far is JX1 (3679727, `9b5b5eb`), with the earlier FCFS on plans at R > B_f.
- **Ablations**, proposed with the new commit's block-boundary option and not yet ordered:
  - FS with block-boundary preemption only, which isolates intra-block preemption (user: "我们的main contribution就是intra-block的抢占");
  - FS at R = B_f, with no preemption;
  - FS with a one-shot estimate (the prompt stage only), which isolates the progressive estimate.

## 6. Engine and client work for the new commit

One commit after `f502990` carries all of it. Every run of this design moves to it, and every C is measured on it.

**Status (2026-11-09, CPU only):** items 1–7 and 9 (F1) are committed as `3f18660` on `unified` (2026-11-08; 26 files, +1,221 / −48; the suite then: 114 files, 1,859 passed, 123 skipped). The review's fixes and refactor follow it (item 11), up to `0dbc865` (131 files: 1,987 passed, 121 skipped), and then the fused commit, step 3: `88d63b0`, whose runtime suite passes on the login node (133 files: 2,164 passed, 121 skipped, 0 failed; `$FS/wt/step3_suite.log`). The user's decisions of 2026-11-09 follow (item 12, `abd2384`), then `e711682` (fi8's check accepts a one-request page table cut from a wider one: G1 found it on Nemotron-8B) and `472db54` (the kernel table's `llada@32` entry). At `abd2384` (133 files: 2,169 passed, 121 skipped, 0 failed; `$FS/wt/unified_1109b_suite.log`). `attention` is fast-forwarded to `unified` and pushed to `private`.
- New flags and lane variables: `--block-boundary-rows` (`BBROWS=1`; native `pinned_priority_below`), `--policy-session-ttl` (`SESSION_TTL`; native prefix pins), `--kv-host-keep-device` (`KVHOSTKEEP=1`; native `keep_device_after_write_back`, F1), LLaDA2.2's own template (recognised by its delete / split tokens) and its block from `--block-length` (`LBLOCK`, default 32 for LLaDA2.2), the agent client's `--tool-times`, `--tool-names`, `--session-fields` (off by default).
- New lane scripts `m8/fused/inside_vl17.sh` → `inside_ov17.sh` (the 8B through `NEMOHF`, revision checked); `m8/rerun/rr_common.sh` and `actual_cfg.py` check this design's execution by default (`RR_EXEC=plans2`; `blocksync` reproduces the earlier one).
- Still to do before the GPU: the native build for the jobs in the container (a CPU job into `pyenv/site_q36`; `$FS/build/site_unified` serves the CPU tests only); flux-kernel's CUDA ops built once on the new checkout (their stamp now hashes the sources, so `code/f502990`'s objects do not count); an `llada@32` entry of the fp8 kernel table (measured on the GPU; until then `FI8=1` or FA4 for LLaDA2.2); the re-traces at block 32 for LLaDA2.2 (profiles, DWS and Oracle tables, the agent profiles, its SLO reference and C).
1. **Block-boundary rows:** an option that keeps R > B_f residents but changes a resident's row only when its block ends. MLFQ, Autellix's PLAS and the ablation use it.
2. **Continuum's time-to-live:** the request carries its job and tool-call fields, as vllm-continuum's protocol does (`dev_note.md` §23), and a session's KV stays on the device during its tool call for the TTL.
3. **Autellix's PLAS** with block-boundary preemption; the session order `--policy-session plas` exists.
4. **LLaDA2.2's own chat template** in the server's renderer, in place of `prompt_utils.render_openai_messages`'s LLaDA2.0 format for that model, and **LLaDA2.2 decoded in blocks of 32** (user, 2026-11-08: "可以，同意"): its checkpoint declares `block_size` 32 with `expert_capacity` 48 (the top 48 experts per 32-token block, then 8 per token), its card recommends `block_length=32`, and SGLang accepts no other block; `f502990` decoded it in blocks of 64. Its profiles, DWS table and Oracle table are traced again at block 32.
5. **The agent replay client** with tool-call durations from TraceLab (§2).
6. **Nemotron-8B's lane strings** (`NEMOHF`).
7. **The checks** (`bsify`, `rr_check_lanes`, `actual_cfg.py`) for this design's execution.
8. **SGLang: one build, "SGLang 0.5.22 + PR #48943 (6dda4e7d2)", for all five models** (`dev_note.md` §52 F).
   - **The port** (a git check on the CPU, 2026-11-08): the PR is one commit, 6dda4e7d2 (2026-11-06), on main at 0afb736d0, 21 files, +1,142 / −5. Cherry-picked onto v0.5.22 (baa9befa3), 19 files apply cleanly. `python/sglang/srt/configs/all_configs.py` does not exist in v0.5.22, so the PR's two lines there (the `NemotronLabsDiffusionConfig` import and its `__all__` entry) go into `configs/__init__.py` by hand. `test/registered/attention/unittests/dense/test_flashinfer.py` conflicts, a test only.
   - **Why one build serves all five:** the PR only adds a model, a dLLM algorithm, an attention backend and registry lines, so the LLaDA models and Diffusion-Gemma serve as on 0.5.22.
   - **Where:** its own venv under `/scratch` (never `/work2`), from a full checkout, not a sparse one, kept separate from `pyenv/sglang_0522`.
   - **Checks:** a CPU import test, then a GPU smoke test on Nemotron-8B: GSM8K-200 against the PR's 92.5% on GB10 and NF1's 0.920 on our engine. The PR was validated on B200, H100, GB10 and GB200, not on sm_120.
   - **Fallback** if the port fails: the PR's own base (main 0afb736d0) + the PR, for all five models.
   - **Status (2026-11-08, CPU):** built in `$FS/build/sglang_0522_pr48943/` (patch `sglang_0522_pr48943.patch`, 20 files, +1,018 / −5; `SOURCE.md`). Besides the two expected conflicts, `attention_registry.py` needed v0.5.22's missing `get_exec` import, and two of the PR's CPU tests were pointed at v0.5.22's modules. The servers run `pyenv/sglang_0522`'s interpreter and dependencies (torch 2.14.1+cu130, sglang-kernel 0.4.9, flashinfer 0.7.1) with an overlay of the installed package that differs in exactly the 13 port files (`$FS/build/sglang_0522_pr48943_overlay/`). Checks: the port's modules import (the Nemotron attention backend needs libcuda: checked on the GPU node), the 8B's config loads, the registries resolve, the PR's four CPU tests pass, the LLaDA and Gemma paths are byte-identical to 0.5.22's, every model's server command parses, and the LLaDA2.0 / 2.1 chat template reproduces our renderer on 12,045 prompts.
   - **Launch per model** (`m8/sglang/inside_sglang4.sh`, `configs/*.yaml`): BF16, FDFO, FlashInfer, FCFS; LLaDA2.0 LowConfidence (block 64, threshold 0.95); LLaDA2.1 JointThreshold (block 64, 0.7, editing 0.5); LLaDA2.2 JointThresholdInDel (block 32, 0.5, editing 0.0); Diffusion-Gemma Gemma4Renoise with the checkpoint's generation config; Nemotron-8B NemotronFastDiffuser (threshold 0.9, block 32).
   - **Smoke test SG0** (`m8/sglang/submit_sg0.sh`, `DRY=1` passes, not submitted): Nemotron-8B's GSM8K-200 within 0.03 of NF1's 0.920, every other model's server start, and SGLang's prompt token counts equal to ours on 60 prompts. Still to set: `--max-running-requests` per model (SC1 used 256 on LLaDA2.0; 512 ran out of memory under W2) and the context length per workload.
9. **The host tier, done well** (user: "host tier所有策略统一开吧，毕竟是contribution之一，但是要好好做"). **Cause** (`m8/agent/hosttier_diag_1108.md`, from `f502990`'s native scheduler, the same as JA1's `9b5b5eb`): with the host tier on, a finished request's pages are written to the host and its device copy is then removed (`fsm/forward_events.cpp` 236–265 and 288–292, `kv_prefix_cache.cpp` 358–388, `ReleaseDeviceResourcesPresentOnHost`). Every next round of a session therefore reloads its whole history from the host (JA1: 2,451,631 pages over 11,457 rounds, 214 a round), and the host tier (16,384 pages, 1.05M tokens) is smaller than the device pool (35,950 pages, 2.30M), so its LRU drops histories that return as prefill. The extra residents follow from the longer rounds (5.4 s against 1.07 s, by Little's law); memory admission was the same in both runs. The earlier campaign's long-context mix ran under the same demotion. **Fix:** F1, no demotion after a finished request's write-back (an inclusive two-tier cache: next rounds hit on the device, an eviction becomes a reload, not a re-prefill), with three CPU tests in `test/runtime/test_kv_host_tier.py`; F2, the host tier above the device pool (`KVHOST` 65,536 or 98,304 pages, 80 or 120 GiB per server, within a node's 370 GB once the pinned-memory limit is checked on a GPU start); F3 (host-backed device leaves evicted first) only if needed. **Gate** on JA1's bursts: FS with the host tier within 1.03× of FS without it, the cache serving at least 0.95 of the prompt tokens, and almost no loads on B64. JA1's numbers, for reference (`m8/agent/ja1/ja1_diag_3679952.txt`): with the host tier FS admitted more rounds (60.8 residents on average against 23.4 without it), retracted 6,032 times against 0, and its rounds carried 3,897 / 13,221 uncached prompt tokens against 692 / 1,191 (bursts of 64 / 128). The host tier stays on for every policy, and the agent runs only after the gate holds.
10. **The 2026-11-06 work is committed** as `d78207a` on `unified` (2026-11-08; user: "先把11月6号的commit了吧"), before the engine changes. Besides the comment tidy (user, 2026-11-06: "我希望注释完全不依赖外部文档") it moves Nemotron's self-speculation runner and its row helpers into `runners/nemotron/self_spec.py` and `utils.py`, two files that were untracked until then. Checked before the commit: the moved definitions are identical, the other Python changes are string texts only, the C++ / CUDA sources match without comments, the 16 Nemotron runtime test files pass on the login node, and the launcher and the server import. `attention` (checked out in `/work2/11683/mwang26/stampede3/FluxServe`) still points at `1252103`.
11. **The 2026-11-08 review: fixes and refactor** (user: "全部做了吧，1234，做之前记得备份"). Backed up first in `$FS/archive/backup_2026-11-08b/`. The five reviews (`$FS/review/findings_R1..R5_*.md`; plan in `SUMMARY_1108.md` §5) went to four branches on disjoint files (scheduler; engine, CLI and clients; execution; models, layers and kernels), integrated on `unified` from `94d44fc` to `0dbc865`: 90 commits, 196 files, +6,545 / −10,794. `$FS/review/integration_1109.md` lists the commits, what a run sees and what is left.
   - **What a run sees differently:**
     - a request preempted for recompute comes back as soon as the pool less the residents' pages has room, ahead of new requests and in its arrival order (Diffusion-Gemma's short workload, where `f502990` held it and so penalised the R = 128 policies);
     - with R > B_f a retracted request competes for rows by priority, and memory admission sets aside its return pages instead of admitting nobody;
     - no plan loses its load-backs (the prefix cache with the host tier); a request loaded back from the host releases its host copy; no silent livelock (a request is dropped, with its reason logged);
     - FS's row contention counts decode rows only, each interval with the plan that ran in it; session orders price a session's live rounds again together;
     - LLaDA's router in fp32; Diffusion-Gemma's sampler without +inf noise, with a renoise stream of its own;
     - incremental detokenization; a failing row or plan fails only its own requests;
     - δ required with the cost flags or the guard; `KVHOST` only with memory admission (`CONFIG.md` §0.1).
   - **Memory and speed:** LLaDA −595 MiB (the embedding copy less the fp32 gates); LLaDA2.2's block history about 20× smaller; Diffusion-Gemma's RoPE tables about −670 MiB and its probe's workspaces at least −256 MiB; eager prefills without per-layer K/V (1–2 GiB less at the peak); the engine thread's overlap back on LLaDA2.1 / 2.2 and Diffusion-Gemma; less host work per plan. The profiled pool leaves room for the dummy pages, so C moves on every model.
   - **Refactor:** one paged-forward skeleton, one KV-space ledger and one completion helper for every runner; one table of launch checks and one family normalisation; one client module; removed: the device plan loop, the hybrid prefix cache, the L3 / prefetch path, `logits_processor.py`, `attention/selector.py`, DeepEP and the checkpoint-quantization branches.
   - **Left as they were:** the numerics items of §8, item 1; Diffusion-Gemma's mixed forwards under graphs (it needs a GPU capture); the block-synchronous loops, which this design does not run.
   - **Step 3, the fused commit** (`c8fee26`..`88d63b0`, 8 commits): a converged block's commit in the same forward as the next block's first step, as the paper said (`main.tex` line 1072) and `f502990` did not do. Designed read-only first (`$FS/review/step3_design.md`).
     - `--decode-fuse-commit` (`FUSECOMMIT=1`; off by default, behaviour unchanged without it) and `--decode-fuse-rows H` (`FUSEROWS`; decode-graph rows above B_f, default 0). A row whose block has no masked position left runs the block's commit and the next block's first denoising step in one forward, as two rows of the same request, when the next block is within its pages, more than a block of tokens is left, the block has no EOS and the forward has a free row (`spectrum.md` §2.2). A request's last block keeps its separate refresh.
     - Exact for LLaDA2.0 and Diffusion-Gemma; speculative for LLaDA2.1 / 2.2 (the next block's step is dropped, as one extra all-mask input, when the commit edits); refused for Nemotron, whose next block's first token is sampled from the commit's logits, and for I-DLM, LLaDA off FA4 and `--gemma-window-kv`.
     - Expected saving (the design study, on earlier traces): about 1.8% of LLaDA2.0-mini's forwards per request, 2–3% of Diffusion-Gemma's, none for Nemotron.
     - `c8fee26` first made the decode step keep a row's state apart from its KV slot and write back only the blocks (no rows × total-length copy per forward); `test_plan_decode_golden.py` pins 54 configurations to what `0dbc865` produced.
     - H to start, tuned on the gate from `fused`, `fused_dropped` and the forward time: 8 for LLaDA2.0 / 2.1 (block 64, B_f 128) and Diffusion-Gemma (B_f 32), 16 for LLaDA2.2 (block 32). On for every policy once the gate holds (§3). **Decided 2026-11-09: off in every run** ("合并commit这个就不开了"): it saves up to 5.7% of the row-forwards a block but no burst throughput beyond the lanes' ±1–2% at blocks of 64 or 32 (`result.md`, BL1 and BL2).
     - **The paper** (2026-11-09, `sources.md` S100): `main.tex`'s commit sentences are narrowed to what the engine does: no pass except after the request's last block; LLaDA2.1 / 2.2 speculative; Nemotron cannot fuse; "with no round trip to the host" deleted.
   - **The first GPU job's checks** (`integration_1109.md`, "First GPU gate"): LLaDA2.x starts, captures its graphs with the fp32 router and keeps GSM8K within ±0.03 of its level; the forward time and the freed memory; the Triton kernels with the NaN-keeping casts compile on sm_120; Diffusion-Gemma's one-pass and two-pass samplers agree; the CUDA ops build once under their lock; the new host guards and fallback warnings stay silent in serving; the fused-qkv and decode-graph paths unchanged; padded graph replays; LLaDA's pinned host tier at the first plan within the pinned-memory limit; one online run per runner on the skeleton (LLaDA, Nemotron, Diffusion-Gemma); the detokenizer's cost on the HTTP loop; the scheduler changes' effect on latency. For the fused commit: two rows of one request in one forward read the commit's fresh KV on every path (FA4 E4M3 with SplitKV, fi8 with split ranges, the fused `qkv_norm_rope_slots`, LLaDA's graph replay at bucket n + t with duplicate `seq_ids`, Diffusion-Gemma's custom mask and native groups, fi8 sliding, attn512 FP8 with split KV); GSM8K within 0.02; forwards per block and `fused` / `fused_dropped` (LLaDA2.1 / 2.2's drop rate); the forward time, graph memory and capture time at B_f + H; LLaDA2.2's in-graph head memory.
12. **The user's decisions of 2026-11-09** (§9), in code as `abd2384` on `unified`:
   - **Continuum's last resort.** A pin gave way only when its session's next round was in a plan or its deadline passed, and not even then while a round of the session waited. vllm-continuum does one thing more (`Scheduler.pop_running_request_based_on_last_step`): when an allocation fails and at most one request runs, it releases the pin with the latest end time, and with more requests running it preempts one of them and keeps its pins. The adapter now does the same: with one request running and no free page for its next block, and with a plan that schedules nothing while requests wait and at most one runs, the pin with the latest deadline goes (`ttl.yielded` in the plan timing). Without the rule the two cases never finished (5,000 plans without progress in `test_session_ttl.py`'s scenarios: a pool held by pins, with nothing running or with one request outgrowing the free pages).
   - **Diffusion-Gemma's embedding scale** is rounded to the weights' dtype, as HF's `DiffusionGemma` (`embed_scale.to(weight.dtype)`) and vLLM (a buffer in the model dtype) apply it to the token and the self-conditioning embeddings: 53.0 in bf16 where the engine multiplied by the exact √2816 = 53.066 (0.125% larger). Every Diffusion-Gemma output changes slightly; the gate's accuracy check covers it with the sampler's fix.
   - **Two range probes for the gate** (`$FS/m8/gate/numerics_probe.py`, lane variable `PROBE=fc|qkv`, 13 CPU tests in `test_numerics_probe.py`; the engine is not changed). `fc`: on BF16 experts, the inputs NVFP4 would quantize at global scale 1 (FC1's, and FC2's for a few tokens' routed experts): the share of 16-element blocks whose scale is subnormal or rounds to 0, the energy they hold, and the round-trip error at scale 1 against the tensor's own scale. `qkv`: Nemotron's K, V and Q at the E4M3 cast: the largest magnitude, the shares clamped at 448, flushed to 0 and subnormal, and the cast's relative error. A fix follows only if a probe shows a loss.

## 7. Plan and budget

**CPU work** (status of 2026-11-09):
- done: the chat, reasoning and mixed files (§2);
- done: the engine changes with their CPU tests, the review's fixes and refactor and the fused commit (§6, items 9–11), the SGLang build (§6, item 8);
- in progress: the agent tool-time sampler and session arrivals;
- written: the readers for chat, reasoning and mixed, `m8/w4/read_w3.py` (tags `_<w><m><arm>o<k>` in `m8/w4/README.md`; on RS1 it reproduces the earlier tables), the agent workload's in the form of `m8/agent/ja1/ja1_read.py`;
- written: DWS's tables for LLaDA2.0, LLaDA2.1 and Diffusion-Gemma on the new prompts, `m8/dws/dws_model_w3.py` and `.sbatch` (`DRY=1` passes; about 3 minutes a model on an icx node, not submitted); LLaDA2.2 and Nemotron-8B follow their calibration traces;
- written: the code-grading job `m8/reason/code_grade.sbatch` (skx-dev; `DRY=1` checked).

**GPU work, in order:**
1. The commit's gate (§4), which also takes the review's GPU-only checks and the fused commit's, sets each model's H (§6, item 11) and runs the two range probes (§6, item 12), and SGLang's smoke test on Nemotron-8B with a start of each other model's server.
2. Nemotron-8B's B_f and bring-up.
   - B_f is chosen from the capacity on chat at B_f 32, 64 and 128: the smallest power of two within about 90% of the peak, the same for every policy.
   - It is never chosen by FS's gain, because a small B_f caps the concurrency of the R = B_f baselines.
   - Then the 8B's calibration traces, with its light-load SLO reference and LLaDA2.2's.
3. LLaDA2.0's block length, measured once the gate holds (§9, 2026-11-09): block 64 at B_f 128, block 32 at B_f 128 and block 32 at B_f 256 (the same tokens a forward as 64 / 128), on one GPU: capacity, the latency of requests one at a time, tokens decided per forward and GSM8K-200. With equal accuracy (±0.03) the faster block is taken, and 32 if they are within 5%; LLaDA2.1 follows LLaDA2.0, with a GSM8K check of its own. About 2–3 SUs. If 32 is taken, LLaDA2.0 and 2.1 are traced again at 32, as LLaDA2.2 is.
4. C per model and workload.
5. The main runs.

**Rough SUs.** These are estimates from the earlier jobs' elapsed times, not measurements: 2 SUs per node hour, two GPUs per node. The earlier jobs took: RS1 4:51, RS2 3:32, RS3b 7:44, RM1 11:13 (its limit) + RM1b 4:15, RM2 3:55, RM3 4:20, JA1 1:48, DP1 1:33.

| part | assumption | SUs |
|---|---|---|
| gate | one short job | about 1 |
| Nemotron-8B: B_f and bring-up | three capacity bursts, the calibration traces, light runs for the 8B and LLaDA2.2 | about 2–3 |
| C | one burst per model and workload (chat, reasoning, mixed, agent), about 10 min each with the server start | 3–4 |
| chat, reasoning, mixed | 4 policies × 2 schedules per model and workload, order 0. GPU time per run as the earlier short workload's: LLaDA 6.9 min (RS1), Diffusion-Gemma 15.1 (RS2), Nemotron-8B assumed 20 (two thirds of RS3b's 14B) | about 22 |
| SGLang | 2 schedules × 3 workloads × 5 models, about 10 min a run | about 6 |
| agent | JA1 took 1:48 on one node with 5 arms; here 7 policies plus SGLang, with sessions assumed 2–3× longer with tool times | 8–12 per model |

- Without the agent the campaign is about 35 SUs. With the agent on one model it is about 45, and on all five 75–95.
- The budget is about 1,000 SUs, expected in a few days (user: "实际预算1000cu，不过得过几天"); TG-CIS250367 holds 21 SUs now (2026-11-08 13:16, every job charged). The agent workload runs on LLaDA2.2 only, so the campaign is about 45 SUs, and the budget leaves room for the secondary experiments, the ablations and reruns.
- **The load sweep** (§5) adds about 150 SUs: seven loads besides the main 1.5 C point, five policies, three workloads, five models, at RL1's pace (nine loads of two workloads on LLaDA2.0 in 6:03, 12 SUs), Diffusion-Gemma about twice and Nemotron-8B about three times LLaDA's. With the P99 / guard and the ablations the campaign stays within about 250 of the 1,000 SUs.
- **Nothing runs on the GPU before the budget arrives** (user: "你先准备好吧，等过几天有cu了再开始跑"). Until then the CPU work above is prepared, with every job script written and checked by `DRY=1`.

## 8. Open items

1. **For the user:** the five items of 2026-11-09 are decided (§9). What stays open under them:
   - **The paper's description of the device plan loop** waits for this design's results (the user's choice): `main.tex` lines 796, 1065, 1071–1073, 1109, 1130 and 1173 still describe a packer kernel inside each captured pass and block transitions on the GPU, which no configuration ran and the review removed. Every run uses the host plan loop: one host read of a small flag array a pass, the next block started from the host, and graphs per row-count bucket that a block transition does not recapture.
   - **LLaDA2.0 / 2.1's block** is set by the measurement of §7, step 3. Background: 64 was taken on 2026-10-08 because flashinfer's decode graph then accepted only 64, not for speed or quality; both cards recommend 32. On an early engine, requests one at a time (job 3581041, 614 prompts, FA4): 142 / 596 forwards a request (p50 / p90) at block 32 against 144 / 610 at 64, 7.85 against 9.42 ms a forward, latency 1.29 / 5.12 s against 1.52 / 6.26 s. Capacity was never measured at 32 (an estimate then: +20–35%).
   - **Numerics the review only reported:** the NVFP4 activations' global scale of 1 and Nemotron's E4M3 cast of Q, K and V at scale 1 are measured by the gate's probes (§6, item 12) and changed only if they show a loss; fi8's split partials stay BF16 before their FP32 merge.
   - **Still at block 64 / B_f 128, to change before the job that reads them:** `rr_common.sh`'s `SD` and `SN` (the data dirs, profiles, DWS and Oracle tables of the LLaDA models: the block-32 ones follow BL2's traces, `m8/gate/bl2_profiles.sh`); SGLang's `m8/sglang/configs/llada20.yaml` and `llada21.yaml` (`block_size: 64`); the per-block SLO maps in `m8/w4/read_w3.py` and `m8/sched/sched_read.py`; the engine's own fallback without `--block-length` (64 for LLaDA, upstream's; every lane passes the block).
2. **In preparation:** every schedule waits for its C on the new commit (the agent's provisional files use JA1's C_A).
3. **The paper's text and figures** follow this design once its results are read. `m8/rerun/paper_todo.md` was written for the earlier campaign.
4. **The `$FS` script tidy** (user, 2026-11-06: "就是那些，可以一起整理") waited until every rerun had ended. The last, DP1, ended on 2026-11-08 at 04:43, so it can run before this design's scripts are written.
   - It archives, not deletes, every m0–m8 script outside the keep set into `$FS/archive/scripts_2026-11-06/`, with an index.
   - The keep set is what the readers of the earlier campaign and of the paper's data import, and every data and `run_*` dir. The inventory is `$FS/archive/scripts_inventory_2026-11-06.md`.
5. **The earlier campaign's open items** stay in its archive copy, §7: BigCodeBench grading of RS3b, RM1, RM1b, RM2 and RM3; Diffusion-Gemma's unchecked mix C; the LLM-judge rows.

## 9. Decisions in force

**2026-11-10, after the pilot P1** (3702487; `result.md`, LLaDA2.0-mini):
- **The headline number is the SLO attainment at a fixed overload point** ("那就选这个：固定过载点的达标率"): Poisson 1.5 C per arm, at s = 5 and s = 10, with the trace W1 (mean 1.5 C) beside it (`m8/main/sweep_read.py`, table (h)). The largest load that keeps 90% attainment at s = 5, the number written before the pilot, is the same for every arm on LLaDA2.0 (chat 0.74–0.76 C, reasoning 0.88–0.96 C): that line is crossed below capacity, where the queue's order does not matter. It stays in the reader's output.
- **The paper's text uses s = 10; s = 5 and DiLaServe's definition are reported beside it, with a sensitivity figure of the attainment against s** ("正文用 s=10，同时把 s=5 和 DiLaServe 定义的数放在旁边，再附一张达标率随 s 变化的敏感性图。从 s=5 到 s=15 结论方向一致。就这样吧"). s = 10 was chosen after P1's numbers were seen, on LLaDA2.0 alone, and is checked again when the other models are read. The reason given: at s = 5 fewer than half of LLaDA2.0's chat requests meet the SLO at 0.9 C under every policy, so that scale measures the engine under load, not the order of the queue. In P1 FS's attainment at 1.5 C is at or above every baseline's for s = 5 to 15; at s = 25 MLFQ's is above it on reasoning (0.94 against 0.92). DiLaServe's definition, from its paper (arXiv 2606.29094v2, §5.1): one threshold per benchmark on the end-to-end latency, "5× the average latency of a single request running in isolation on a TP-1 model instance"; ours takes that mean from the light run at 0.2 C. Every scale is read from the same runs (`sweep_read.py`: `S_MAIN`, `S_SIDE`, `S_SENS`).
- **The sweep has seven loads, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75 and 2.0 C** ("去掉0.5的", then "0.75也一起去掉吧"): below 1.0 C the arms tie, and 0.5 C and 0.75 C are the longest schedules. P1 ran both; no later job does. The jobs still to run are then about 49 SUs (`m8/main/sweep_estimate.py`).
- **DWS's predictor is the paper's** ("换成L12重训并且目标换成块*步的概率表吧"): all-MiniLM-L12-v2, a block head and a step head that give the block-by-step surface (the paper's Eq. 8), its two training stages, and Eq. 6 with this engine's fitted costs; trained on each model's 614 calibration traces (`m8/dws2/dws_surface.py`, whose header lists what the paper states and what it leaves open; table `m8/dws/<name>_w3s/prior_table_dws_surface.json`). Until now it was MiniLM-L6 regressing the log of the total forwards. P1's DWS arm ran the earlier table and is run again (job `p1d`).
- **The SLO's form is FastServe's** ("slo 可以用FastServe的定义吗", then "可以"): the paper cites FastServe (arXiv 2305.05920) for the length-normalised latency and the factor of 10, and adds FastServe's own number to the tables, the largest load whose mean latency per output block stays within 10 times the light-load value (`m8/main/fastserve_metric.py`; `result.md`, LLaDA2.0-mini). The attainment at 1.5 C stays the headline.
- **What is reported, and where** ("那我们就报平均、P50、P90呗", then "在p99持平的情况下，slo，mean latency, p50 和p90好于其他算法，然后guard一章单独列出来讲如何改善p99，你记一下吧"):
  - the main tables: SLO attainment, mean, P50 and P90 latency per policy, and the throughput as a supporting row (the policies of one runtime complete the same work at the same rate; the ladder's rungs differ in capacity, given in req/s and output tokens/s from each rung's capacity reference);
  - the claim to be checked on every model: FS is better than the other scheduling algorithms (DWS, MLFQ) in attainment, mean, P50 and P90, with a P99 level with theirs. In P1 (LLaDA2.0, the baselines with our runtime, the earlier DWS table) FS's P90 is below DWS's and MLFQ's from 1.0 C up, and at 1.5 C the three P99s are within 3% of each other (FS is up to 8% above DWS at 1.1–1.25 C);
  - P90 rather than P99 in the main tables also because Diffusion-Gemma's 1,200 and Nemotron-8B's 600 requests leave 11 and 5–6 requests above the 99th percentile;
  - the P99 is the guard chapter's: how γ-Boost improves it and what it costs in the mean. Its data is the earlier engine's (JX1) and is run again on this commit, on LLaDA2.0;
  - against SGLang every metric is reported, with the note that its lower capacity explains the tail;
  - FCFS keeps all its columns in every table. Its tail is the best of one runtime's policies because it postpones nothing; the text says so and compares the tail among the size-based policies.
- **The baselines' execution, decided in the afternoon** ("baseline我希望设置得弱一点，你想一想该怎么设置呢", then "可以按照方案1来，不过先等大R+A跑完吧"): the main table's baselines (FCFS, DWS, MLFQ) run SGLang's execution model on our kernels and numerics: plans of 2 forwards, but prefill-first, without decode with prefill (a plan with a prefill holds no decode of a started request: the native scheduler's default, SGLang's `_process_dllm_batches`, and how DWISE's baselines run). The baselines of §3, which also have decode with prefill, become an ablation rung on LLaDA2.0 (P1 and `p1d`), so the results form a ladder: SGLang itself; the baselines in SGLang's execution; the baselines with our runtime; FS. The paper states each rung's execution. Not prepared yet: it waits for FF1 (below), and plans of 2 without decode with prefill have not run on the GPU (DP1's `bs` was block-synchronous). §3's table is rewritten once the first job with it has run. What was ruled out as a way to weaken a baseline: the earlier DWS predictor, a smaller R or B_f without a reason, and block-synchronous execution with decode with prefill (12 times slower than FS on the mix in DP1, a defect of that configuration).
- **The baselines run one forward a plan** ("基线不要T=2，都是T=1吧，我觉得基线就用没有优化过的scheduler，这样才能体现我们的overlapped的优化"; about 18:00, replacing the plans of 2 of the item above): FCFS, DWS and MLFQ run `--decode-plan-forwards 1` without decode with prefill, which is SGLang's FDFO round (one forward, then the scheduler) with its prefill-first batches, on our kernels and numerics. Two things this does and does not show, as told to the user: (i) a plan of one forward is not slower by itself in this engine (the plan loop keeps its state on the device and overlaps the host's work with the forward for every policy; capacity was the same at T = 1 and T = 16 in job 3594567, and in P1 a full plan's host work is 1.0–1.2 ms beside 112–117 ms on the device), so the baseline's handicap is the prefill-first batching, not T; (ii) the overlap itself has no switch, so its worth can only be shown by a separate ablation of our engine, which is not built. Not prepared or run yet.
- **SGLang serves Diffusion-Gemma with 16 running requests, against our B_f 32** ("那sglang用16，我们用32呗，本来就是系统提升"; evening): the one deviation from "SGLang's running requests = our B_f". SG1b (3703985): at 32 SGLang's server starts with memory fraction 0.7 and runs out of memory at its first burst (an allocation of 8 GiB, the size of 32 rows x 256 positions x the vocabulary in fp32, beside 49 GB of BF16 weights); at 16 it completes 1,000 of 1,000 chat prompts, 2.280 req/s, 0.48 of our C. SGLang's cookbook for the model names no value; DWISE ran it with 16 slots a round; vLLM 0.32.0 ran 32 in our October runs, with NVFP4 experts and FP8 KV. The paper states the value and the reason (BF16 only).
- **FF1 = 3704885, a trial of FS's admission** ("那要不试试大R + A呢，提交一个短任务"): `--policy-first-forward` (a request that has not run a denoising forward takes a decode row in the next plan and is then ranked by its mask vector) at R = 1,024, 2,048 and 4,096 on LLaDA2.0, Poisson 1.5 C and 2.0 C, against FS on the same GPU; `m8/ff/submit_ff1.sh` has the arms and the rule written before the job. The option is in the working tree, not committed.
- **The morning's check of the related papers** (then: "就这样吧，不用改"; superseded by the item above for the main table): plans of 2 forwards and decode with prefill for every policy on our engine; FCFS and DWS at R = B_f without preemption; MLFQ with preemption at block boundaries only; SGLang on its own engine. What the check found:
  - DWS (arXiv 2610.00499) ran its own SJF and its FCFS on SGLang 0.5.10 (2026-04-06), which predates FDFO (PR #27551, merged 2026-07-11, first in v0.5.16): every arm of that paper is block-synchronous.
  - DWISE (arXiv 2610.39852) runs every policy on SGLang v0.5.20's dLLM path, one forward a round (FDFO is on by default there; `--no-dllm-fdfo` turns it off); its baselines keep SGLang's prefill-first batches.
  - No paper gives its baselines a coarser execution than its own system. SGLang as we run it (0.5.22 + PR #48943) has FDFO on and forms prefill batches before decode batches, so it has rounds of one forward and no decode with prefill.

**2026-11-09, LLaDA2.1's mode** ("那我们也改成速度模式为默认吧", after "sglang的llada2.1选的质量模式还是速度模式"): LLaDA2.1 runs its card's speed mode, threshold 0.5 and editing threshold 0.0 with at most 16 post steps, on our engine and on SGLang, where it is the default; until now both ran the quality mode (0.7 / 0.5). Every other model already runs its card's values (LLaDA2.0 threshold 0.95; LLaDA2.2 0.5 / 0.0; Diffusion-Gemma its checkpoint's generation config; Nemotron-8B threshold 0.9 in diffusion mode, which is also what SGLang's build serves: self-speculation is a separate SGLang pull request and is not run on either side).
- Done: SGLang's `configs/llada20.yaml` and `llada21.yaml` (blocks of 32; LLaDA2.1 at 0.5 / 0.0).
- To do when C1 (3701064, running) has ended, since it uses the lane script: the lane script's LLaDA2.1 thresholds; then LLaDA2.1 in speed mode needs its GSM8K check, its calibration trace and profiles (BL2's `c21` trace and `profile_llada21_b32*` are quality-mode), and its C (C1's three LLaDA2.1 cells are quality-mode and are not used).

**2026-11-09, evening** ("合并commit这个就不开了，然后把block =32， b_f =256设置成默认情况，然后测试C，Nemotron-8B 先选 B_f 并做 trace"):
- **The fused commit is off in every run.** The paper's sentence that the commit adds no pass then describes an engine option, not the evaluated configuration; it is handled with the paper's other runtime text once the results are in.
- **Blocks of 32 at B_f 256 are the default** for the LLaDA models: the campaign's scripts (above), and the engine's own fallback without `--block-length` (32 for LLaDA2.x, 64 kept for I-DLM; `cli/family.py`).
- **Next:** C per model and workload; Nemotron-8B's B_f by the rule of §7, then its calibration traces.

**2026-11-09, the defaults** ("我觉得默认设置可以改成32/256了"): `m8/rerun/rr_common.sh` (`BF` 256 and `LBLOCK=32 FWD=256` in `eng_short` for the three LLaDA models) and the lane script (`LBLOCK` 32 by default for LLaDA2.0 / 2.1) carry blocks of 32 at B_f 256. The baselines' R = B_f is 256 with it; FS's R stays 1,024.

**2026-11-09, after the first jobs** (`result.md`, "The new commit's first jobs"):
- **LLaDA2.0 and 2.1 run blocks of 32, and the three LLaDA models B_f 256** ("可以，准备吧", after BL1: 1.74× the burst throughput of 64 / 128 at the same GSM8K). LLaDA2.2's B_f 256 and LLaDA2.1 at 32 are measured in BL2 before they are relied on; the three models are traced again at 32.
- **LLaDA2.2 chooses its kernel by the table** ("llada2.2为什么不按表自动选呢"): the `llada@32` entry is in the repo's table from `472db54`.
- **The fused commit:** no measurable gain on LLaDA2.0 at block 64; measured again at 32. Off for LLaDA2.2 until its `FI8=auto` pair is read.
- **The numerics probes need no fix:** NVFP4's activation scale (×1.11 of the own-scale error on Diffusion-Gemma's FC2 inputs) and Nemotron's E4M3 cast (largest magnitude 26.8, nothing clamped).

**2026-11-09** (the budget arrived: "gpu到了，需要我定的五件事先解释再让我选"; the options were explained first, then chosen):
- **The paper's device-plan-loop description:** changed when this design's results are in ("等结果出来再改"), not now.
- **Continuum's pins:** the reference implementation's last resort is added, and nothing softer ("补官方兜底规则"): a pin gives way only when at most one request runs and an allocation fails (§6, item 12).
- **LLaDA2.0 / 2.1's block:** measured first, then chosen ("但是64能更快的话为什么不64呢？我们讨论一下", then "先测再定"): the faster block at equal accuracy, 32 within 5% (§7, step 3).
- **The reported numerics:** Diffusion-Gemma's embedding scale is fixed; the NVFP4 activation scale and Nemotron's E4M3 cast are measured in the gate first; fi8's partials stay ("修 Gemma，两项先测").
- **Branches:** `attention` is fast-forwarded to `unified` and pushed to `private` ("快进并 push attention"); `dp-scheduler` stays at `8e023ba`.

**2026-11-08:**
- **Models:** three LLaDA models, Diffusion-Gemma and Nemotron-Labs-Diffusion-8B. LLaDA2.2 is rendered with its own template ("三个llada，其中llada2.2修复一下prompt的问题，nemotron 8B扩散模型（帮sglang接近来），gemma"). The 8B runs in diffusion mode without self-speculation ("nemotron不开self-spec但是用扩散模型，跑8Bdense模型"), with its B_f measured ("8B测一下之后选").
- **Workloads:** chat, reasoning, mixed and agent ("然后四种trace：chat，reasoning, mixed, agent"; "没有short和mix了，现在是chat, reasoning, mixed 和agent这四个"). Agents are back in scope.
- **Requests:** benchmark prompts with the models' own outputs, and real traces only for arrival times ("但是真实trace是llm，所以我觉得就用ShareGPT、LMSYS、GSM8K、HumanEval、MBPP 这类短 prompt就行了，最多加一个LongBench").
- **Tasks:** within what models of up to about 100B can do ("主要是现在的dllm最大模型也就100B，所以不要给太复杂的任务"). MATH-500 is dropped, and there is no AIME, GPQA or LiveCodeBench.
- **No thinking on any model** (after "llada能开成thinking吗", "reasoning 不靠 thinking的话，那和chat有啥区别" and "都不开thinking的情况下怎么排，chat怎么设置，reasoning怎么设置"): reasoning means math and code tasks. Mixed is chat and reasoning 1:1 (the user's "可以" to the proposal).
- **Baselines:** §3's table ("baseline的fcfs是T=2 但不带抢占（R = B），其他算法（dws）等，则没有progressive scheduling，只有一次"; "SPF和MLFQ是要抢占的吗？那也只能块抢占，因为我们的main contribution就是intra-block的抢占"; "可以：基线按照你这个来"; "基线按照上面我们商量好的来即可"). It replaces the 2026-11-05 block-synchronous execution.
- **SGLang is a baseline on all five models,** Nemotron-8B through PR #48943 ("另外还要加上sglang，0.5.22版本？"; "把那个PR加进来吧，我们肯定得跟sglang比的"; "基线新加一个sglang").
- **The agent workload:** Continuum and Autellix as baselines, the same host tier for every policy, tool-call durations in the replay, SPF there only ("加 agent 专用的基线 Continuum 和 Autellix，所有策略的 host tier 设成一样，补回放数据里工具调用的耗时，spf只用在agent 上").
- **Records:** the earlier contents are archived and this design is recorded in a new experiment.md ("你把之前旧内容归档，这个记录在新的experiment.md上"). Nothing runs until the user has reviewed the documents ("你设置好spectrum以及experiment.md, claude.md,我确认后继续").
- **After the review** ("实际预算1000cu，不过得过几天，host tier所有策略统一开吧，毕竟是contribution之一，但是要好好做，agent反正只跑llada2.2，你先准备好吧，等过几天有cu了再开始跑"):
  - the budget is about 1,000 SUs, arriving in a few days; GPU runs start then, and the CPU work is prepared before;
  - the host tier is on for every policy, and its JA1 loss is fixed first (§6, item 9);
  - the agent workload runs on LLaDA2.2 only.
- **LLaDA2.2's block** ("可以，同意"): decoded in blocks of 32 in the new commit (§6, item 4).
- **The repository's review** ("要不这几天你先备份，然后通读一下整个repo，查查bug，然后refactor整理一下呢？"): backed up in `$FS/archive/backup_2026-11-08/` (a bundle of every ref, the uncommitted changes as a patch, the untracked files, the m0–m8 scripts); five read-only reviewers read the snapshot `$FS/review/d78207a` by subsystem (scheduler, execution, engine and CLI, layers and models, kernels), findings in `$FS/review/findings_R*.md`; the refactor follows the engine changes, behaviour-preserving and gated by the CPU suite, and bug fixes that change behaviour are made only with the user's approval.
- **Then** ("先把11月6号的commit了吧，agent到达方式按照真实trace来设置即可，也可以做负载扫描，都可以，次要实验的话都可以，其实不是轻负载扫描而是负载扫描，可以一直扫到2然后做一个那种slo 的图"):
  - the 2026-11-06 work is committed (`d78207a`, §6 item 10);
  - the agent's sessions start as a real agent trace's do, with a sweep of session-start rates as well;
  - every secondary experiment returns; the light-load sweep becomes a load sweep up to 2.0 C with an SLO-attainment figure (§5).
- **The review's fixes and refactor** ("全部做了吧，1234，做之前记得备份"): all four steps of the review's plan (`$FS/review/SUMMARY_1108.md` §5) — the fixes that keep a run's tokens, the behaviour-changing fixes, the paper's commit claim (implemented as the fused commit, step 3, for LLaDA and Diffusion-Gemma; `main.tex`'s commit sentences narrowed to what the engine does, `sources.md` S100), and the behaviour-preserving refactor. Backed up first (`$FS/archive/backup_2026-11-08b/`); committed on `unified` locally, code apart from the documents (§6, item 11).

**Earlier decisions that still apply:**
- **2026-11-07:** each model's SLO reference is the larger of its earlier engine's and `f502990`'s ("slo参考选大的那个就行").
- **2026-11-06:**
  - DWS without the refresh at block boundaries ("往后都改，加一次对照"). The table's estimate is never replaced by the block statistics (`BLEND=1 BLENDW=0`): DWS's "only once".
  - The documents hold only what is current ("整理一下repo里的代码和所有doc，保证doc里的内容和代码库都是新的，也不要再有错误记忆了，让doc和代码更结构化").
  - The archived engines are never run, and `CLAUDE.md` §0 says which engine and inputs a job uses ("你是不是该把就引擎archive掉，然后在CLAUDE.md里写清楚新引擎在哪，配置如何，避免又浪费cu").
- **2026-11-05:**
  - No compared algorithm has either main idea ("load-aware progressive scheduling和preemptive micro-batching是我们的main idea，如果是这样的话，我们的baseline和任何参与对比的算法都不能有这两个").
  - The Oracle is FS's upper bound, not a baseline ("保留为 FS 的上界，不算基线").
- **2026-11-04:**
  - Exact mode is out of scope ("agent和exact mode都不用管了"; agents returned on 2026-11-08).
  - Accuracy compares FCFS and FS only, judged by Claude Opus 5.5 ("只比 FCFS 和 FS", "用opus5.5吧").
- **2026-11-03:**
  - The paper's numbers come from the standard loads ("因为那样才是标准的0.5c、1.5c和2.0c").
  - Prompts longer than a model's window are refused under every policy ("按拒绝处理").
- **2026-11-01:**
  - Runs are kept minimal ("跑太多没有意义").
  - Accuracy is counted over every question ("应该是统计全部题的准确率吧").
  - The light load and the P99 / guard are secondary ("次实验包括：低负载情况，p99和guard两个").
  - Every run goes without the policy log, and the main experiments come first ("反正修好bug后，先把主实验跑完").
- **2026-10-31:**
  - FS is one priority formula on every workload, and runs without the guard; the main metrics are the mean, the P90 and the SLO ("fs完整版就是不带guard的，带guard是单独补充一章节应付p99，然后主要是mean latency、p90以及相关slo").
  - The baselines are DWS, SPF and MLFQ ("对照组是 DWS + SPF + MLFQ"). Since 2026-11-08 SGLang is added on every workload, Continuum and Autellix on the agent workload, and SPF runs on the agent workload only.
  - Every model runs its newest engine with the newest scheduler ("非常非常重要").
- **2026-10-25** (no quote recorded): engines are frozen with FP8 KV and NVFP4 W4A4 experts wherever GSM8K holds within 0.02 of BF16.
