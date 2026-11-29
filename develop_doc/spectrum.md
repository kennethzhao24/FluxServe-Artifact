# Spectrum: the system, part by part

**Scope.** This file describes FlowServe on the new commit (`unified` at `472db54`: `f502990`, the 2026-11-08 design's options, the review's fixes and refactor, the fused commit, and the 2026-11-09 decisions; `CONFIG.md` §0.1), and the compared algorithms of the 2026-11-08 design (`experiment.md` §3). §2.4 keeps the earlier campaign's configuration on `f502990`, and "(new commit)" marks what `f502990` did differently:
- §0: the two core techniques, and the rule that keeps them out of every compared algorithm;
- §1: the scheduler;
- §2: the engine;
- §3: the GPU kernels;
- §4: what each model adds;
- §5: where the code is.

`CONFIG.md` stays the source of truth for what a job runs. Its §1 holds the exact lane strings, §2.2 the inputs per model and workload, and §3 the options by lane variable. Change this file in the same step as the code it describes.

Paths are written three ways:
- `flux-scheduler/…`, `flux-kernel/…`, `python/…` and `tools/…` are relative to the repository root.
- Other code paths are relative to `python/fluxserve/backend/`.
- `m*/…` and `data/…` are relative to `$FS`.

## 0. Core techniques and the baseline rule

| | load-aware progressive scheduling | preemptive micro-batching |
|---|---|---|
| what | each request gets one priority, q = c/δ + w·d̂ (§1.3); the lowest runs first | plans of T forwards over R residents, many more than the B_f rows a forward holds |
| progressive / preemptive | The remaining work d̂ is estimated again three times (§1.2): at arrival from the prompt vector, after the first denoising forward from the mask vector, and at every block boundary from the finished blocks' statistics. | At every plan boundary the scheduler takes the B_f best residents again, so a request can pause inside a block. Its KV pages and its partly denoised block stay on the device, and it resumes where it stopped. |
| load-aware / micro-batching | w follows row contention, the recent share of plans that filled the forward batch. With free rows the order is the prefill's (shortest prefill first); with full rows it is the remaining work's. | A plan is T = 2 forwards, not one block per row. Inside a plan, a row whose block finishes goes on with its next block. |
| flags | `--request-policy srpt --policy-profile --policy-mask-profile --policy-blend --policy-prefill-cost --policy-context-cost --policy-row-contention --policy-boost-step-ms` | `--decode-plan-forwards 2 --decode-plan-lookahead 2`, with `--max-num-seqs` R above `--max-forward-batch` B_f |
| code | `flux-scheduler/python/flux_policy/` | `execution/plan_loop.py` and each family's `PlanModel` |

**The rule.** The user, 2026-11-06: "core technique是：load-aware progressive scheduling和preemptive micro-batching。所以其他的baseline和算法不能包含这两项。" The rule was first given on 2026-11-05. Its execution since 2026-11-08 (user: "baseline的fcfs是T=2 但不带抢占（R = B），其他算法（dws）等，则没有progressive scheduling，只有一次"; "SPF和MLFQ是要抢占的吗？那也只能块抢占，因为我们的main contribution就是intra-block的抢占"; `experiment.md` §3): every compared algorithm runs FS's engine with plans of 2 forwards, and neither technique.

| policy | orders by | engine | why it has no progressive, load-aware scheduling | why it has no preemptive micro-batching |
|---|---|---|---|---|
| FCFS | arrival | plans of 2 with decode with prefill, R = B_f | it makes no estimate | with R = B_f every resident has a row in every forward: no row changes inside a block, nothing waits |
| DWS | its own predictor's total forwards, with aging | as FCFS | one estimate per request, at admission, from a trained table; never refreshed (`BLEND=1 BLENDW=0`), and nothing tracks load | as FCFS |
| MLFQ | forwards received so far (queue levels) | plans of 2, FS's R, rows changed only at block boundaries (`--block-boundary-rows`) | it makes no estimate | it switches requests only at block boundaries; a preempted request keeps its KV on the device |
| SPF (agent only) | prompt length, fixed | as FCFS | the size is fixed | as FCFS |
| Continuum (agent only) | the session's start (program-level FCFS); a session's KV kept on the device during its tool call for a time-to-live (`--policy-session-ttl`), given up earlier only when at most one request runs and an allocation fails | as FCFS | it estimates no remaining work | as FCFS |
| Autellix PLAS (agent only) | the session's attained service (program-level least attained service) | as MLFQ | it makes no estimate | as MLFQ |
| SGLang | its default schedule policy | its own engine: SGLang 0.5.22 + PR #48943 (6dda4e7d2), FDFO on, BF16 | — | — |

- **Engine options:** with plans, every compared algorithm shares every engine option of FS's engine: decode with prefill, the fused kernels, W4A4 experts, FP8 KV, the memory path and Nemotron's masked head. Retraction by priority is on for FS, the Oracle and SPF wherever the engine evicts (`CONFIG.md` §2.1).
- **The earlier campaign** (2026-11-05 to 11-08) ran the baselines block-synchronous (`--decode-plan-forwards 0`): FCFS and DWS at R = B_f, SPF and MLFQ at FS's R, and Nemotron's without the masked head, which runs inside a plan's step.
- **The Oracle** runs FS's engine and formula, with the true remaining forwards in place of d̂ (§1.5). It is FS's upper bound, not a baseline.
- **Checks:** `rr_check_lanes` (`m8/rerun/rr_common.sh`) and `m8/rerun/actual_cfg.py` enforce the 2026-11-08 execution by default (`RR_EXEC=plans2`; `blocksync` checks the earlier campaign's).

## 1. Scheduler

### 1.1 Where it runs

| part | code | role |
|---|---|---|
| native scheduler | `flux-scheduler/csrc/scheduler/` (C++; Python package `flux_scheduler`; the earlier campaign's build `pyenv/site_q35`, the new commit's `pyenv/site_q36`) | Builds every plan (`Scheduler::NextExecutionPlan`, with `newForwardOperation` in `operations/forward.cpp`): it orders the requests, admits first chunks, picks the decode rows, allocates pages, retracts, writes requests to and loads them from the host tier, and drops what cannot go on (`take_dropped`). It keeps each request's priority (`forward::UpdatePriority`; 0 by default; a NaN is refused). |
| request policy | `flux-scheduler/python/flux_policy/` (numpy, on the CPU) | `RequestPolicy` (`policy.py`) holds each live request's state and computes its priority. `PromptNeighbors` and `NeighborModel` (`neighbors.py`) are the kNN estimators, fitted from the profiles when the server starts. |
| adapter | `engine/scheduler_adapter.py` | `PolicySchedulerAdapter` feeds the policy and sends changed priorities to the native scheduler. The policy receives arrivals with their prompt vectors (`TokenVectorizer`), mask vectors, finished-block statistics and plan sizes. `PagedSchedulerAdapter` runs memory admission and requeues requests dropped for recompute; both gates count one free figure, the pool less the native `held_kv_pages()` (§1.4). |
| engine loop | `engine/async_llm.py`, `engine/distributed_executor.py` | The policy's updates are deferred (`defer_policy=True` in `python/fluxserve/cli/launch.py`). They run on the engine thread (`offload_execution`) while the GPU runs the plan, so they act one plan later. Each plan's updates are applied even when an earlier one raises (the error is counted), and under a session order they are applied before new rounds are submitted. |

### 1.2 The three estimation stages

The decode estimate ê_r is the request's remaining denoising forwards. It is train-free: kNN with k = 20 (numpy, on the CPU) over the serving model's own calibration traces. The earlier short workload has 614 calibration requests and the mix 1,180–1,200, all disjoint from the evaluation requests; the profiles are in `m5/profiles/`. The 2026-11-08 design's chat, reasoning and mixed workloads take the short workload's (`experiment.md` §2).

| stage | when | signal | estimate | needs |
|---|---|---|---|---|
| 1. prompt | at arrival | The mean of the prompt's input-embedding rows (`TokenVectorizer`, which keeps a float16 CPU copy of the table), centred, with the top two principal directions of the calibration vectors projected out. | The mean total forwards of the 20 calibration prompts nearest by cosine. | The prompt profile `profile_<name>.npz` (`PROFILE_NPZ` → `--policy-profile`). |
| 2. mask vector | after the request's first denoising forward | The mean of layer ℓ's residual stream over that forward's masked positions. It is kept on the device and read when the plan ends. | The same kNN over the calibration requests' mask vectors. Its result replaces stage 1 as the prior p̂. | The mask profile `profile_<name>_mask.npz` (`MASK_PROFILE` → `--policy-mask-profile`). ℓ is the profile's `meta.emb_layer`, which the runner taps (`mask_vector_layer`). It also needs plans (`--decode-plan-forwards` > 0). |
| 3. blend | at every block boundary b | The finished blocks' statistics: the last block's steps, the mean steps, the block's minimum and mean confidence, its maximum commits, EOS mass and EOS probability, the mean and maximum entropy, the log prompt length, and the log of p̂. | (1 − α_b)·max(p̂ − S, 1) + α_b·R_b, where S is the forwards spent. R_b is the mean remaining forwards of the 20 calibration states after b blocks nearest in L1 distance; each feature is rank-transformed among the states with the same b. | The profiles' per-block traces, and the engine's per-block statistics (`metrics/block_stats.py`: accumulated on the GPU per KV slot, copied once a plan). `BLEND=1` → `--policy-blend` sets α_1 … α_5, plus one α for every b ≥ 6. Each α is fitted at start-up: the value on the grid 0, 0.05, …, 1 with the highest Kendall τ on 10-fold out-of-fold estimates over the calibration traces. |

The mask layer ℓ of each profile:

| workload | LLaDA2.0 | LLaDA2.1 | LLaDA2.2 | Diffusion-Gemma | Nemotron |
|---|---|---|---|---|---|
| short | 13 | 11 | 12 | 18 | 19 |
| mix | 16 | 13 | 11 | 28 | 22 |

The profiles are built offline by `flux-scheduler/tools/build_profile.py`, from calibration runs that trace every block's steps and in-block statistics and the per-layer vectors. `flux-scheduler/tools/layer_sweep.py` scores each layer's vectors (10-fold Kendall τ).

### 1.3 The priority

**q_r = c(r)/δ + w·d̂_r**, lower first, on every workload (user, 2026-10-28 and 10-31).

| term | what it is | parameters: flag ← lane variable ← file in the data dir |
|---|---|---|
| c(r) | The prefill still to do: a·n + b·n·(p + n/2)/1000 ms for the n prompt tokens that the prefix cache does not hold, after the p that it does. p = 0, because the prefix cache is off. The term is 0 once the request has been in a plan. | `--policy-prefill-cost a,b` ← `PREFILLCOST_FILE` ← `prefill_cost.txt` (LLaDA's mix: `prefill_cost_prompt.txt`) |
| δ | ms per row-forward: a full batch's forward time divided by its rows. It turns ms into forwards of one row. | `--policy-boost-step-ms δ` ← `BOOSTMS_FILE` ← `delta.txt` |
| d̂_r | The remaining decode forwards, priced by context: (1 + β·k_r/δ)·ê_r, with β = B/1000 and k_r the prompt plus L tokens per finished block. | `--policy-context-cost B`, in ms per row-forward per 1,000 context tokens ← `CTXCOST_FILE` ← `ctxcost.txt` (LLaDA's mix: `ctxcost_prompt.txt`) |
| ê_r | the estimate of §1.2 | `--policy-profile`, `--policy-mask-profile`, `--policy-blend` |
| w | max(share of plans with at least θ·B_f decode rows, floor); prefill rows, which run in a forward of their own, do not count (new commit). The share is exponentially weighted over time with time constant τ, each interval with the fullness of the plan that ran in it (new commit), and updated at every plan. Every priority is priced again once w has moved by 0.02. | `--policy-row-contention 0.9,5` ← `ROWCONT=0.9,5`: θ = 0.9, τ = 5 s, floor 0.01 |

- **The two limits of w.** At its floor the order is the prefill's (shortest prefill first). At w = 1 it is the remaining work's.
- **On the short workload** the prefill is about 1% of the decode work. The formula orders two waiting requests differently from the decode term alone in 0.14–0.49% of random pairs at w = 1 and 0.42–0.97% at w = 0.5 (`m8/rc/degen_check.py`). On the mix, long prompts and w reorder requests.
- **Runs:** every FS run since JH2, RS1–RS3 included, carries the whole formula (tags `_pf_cc_rc`). `CONFIG.md` §2.2 gives a, b, B, δ and the profiles per model and workload.
- **Inputs:**
  - δ comes from a capacity reference's plan timing (`m5/step_const.py`).
  - a and b come from a least-squares fit to the plan timing (`m5/fit_prefill.py`; for the mix, `m8/mix/fit_prefill_mx.py`).
  - B is fitted from the plan timing.
  - Profiles and Oracle tables count forwards and blocks, so they carry over to a faster engine. δ and the costs belong to the engine they were measured on.

### 1.4 What each plan decides

At every plan boundary, in this order:
1. **Policy updates.** The last plan's results reach the policy:
   - the finished blocks' statistics (stage 3);
   - the first forward's mask vectors (stage 2);
   - which requests have started (their c drops out);
   - the plan's row count (w).

   Changed priorities go to the native scheduler.
2. **Memory admission** (`--kv-admission memory`, `KVADM=memory`, on every mix).
   - New requests wait in the adapter and are released in the policy's order.
   - A request is released when the free pages cover its prefill, its first block and one page for every resident's next block. The free pages are the device pool less the pages no allocation can take (`held_kv_pages()`: what requests hold, retracted requests' tails and session pins included, and the prefix tree's locked nodes), less the prefills that released requests have not scheduled. Pages the prefix tree keeps from finished requests count as free, because allocations evict them.
   - While a request is retracted, the pages it needs to come back (`retracted_return_pages()`) are set aside, and new requests are released only beyond them (new commit; `f502990` released nobody while a retracted request waited). The residents never exceed R.

   Without memory admission (the short workload), the native scheduler checks only the first chunk.
3. **Order.** The native scheduler sorts the requests by state (prefilling, then new, then decoding, then retracted), then by priority, then by arrival; a request requeued for recompute keeps the arrival position of its first submission. With more residents than rows (R > B_f) a retracted request is ordered with the decoding requests by priority, as a paused resident is, and comes back when its turn comes and its pages fit; with R = B_f it comes back once the running requests have their pages (new commit).
4. **Prefill.** Prefill chunks are scheduled first, up to B_f rows and the step budget (`--max-scheduled-tokens`). With decode with prefill (`--scheduler-decode-with-prefill`, `DWP=1`), the decode rows have a row count and a token budget of their own, so prefills cannot use up the decode batch. The prefill rows run in a forward of their own.
5. **Decode rows and intra-block preemption.** The decode rows are the B_f best residents that get their pages. Every other resident pauses where it is, mid-block, with its KV kept on the device.
6. **Retraction.** When no row at all can be scheduled, one resident is retracted:
   - with `--retract-by-priority` (`RETRACTPRIO=1`), the worst priority, the most tokens among equals;
   - without it, the most tokens;
   - either way only among running requests whose retraction frees device pages (their own full pages, and the prefix pages only they hold), and a request loaded back in the last plan only if no other retraction frees pages (new commit).

   Its pages go to the host tier (`--kv-host-pages`) until it is scheduled again. Without a host tier the victim is dropped, and with recompute preemption (`--preempt-recompute`, Diffusion-Gemma's short workload) it gives its pages back, keeps its open canvas and returns as one prefill, as soon as the free figure of step 2 covers it, ahead of new requests.
   - **No silent livelock** (new commit): when nothing can run or be retracted and no copy, pin or load-back in flight will free pages, a request that holds pages without running is dropped, with its reason logged.
   - **Copies:** a plan carries its rows, its load-backs and its write-backs together, write-backs first, on every path (new commit; `f502990` lost a plan's load-backs when it had no row, and the request then decoded over pages that were never filled).

### 1.5 Other policies

| policy | flags (lane variables: `CONFIG.md` §2.1) | priority |
|---|---|---|
| Oracle | `--request-policy oracle --policy-oracle <table>`, with FS's cost and row-contention flags | FS's formula, with the true remaining forwards of a traced run of the same requests. The tables are built by `flux-scheduler/tools/build_oracle.py` and kept in `m5/oracle/`. A request missing from the table takes the srpt estimate (counted, new commit). The Oracle runs on the short workload only; the mix has no table. |
| FCFS | none | 0 for every request: the native arrival order |
| SPF | `--request-policy spf` | The prompt length in tokens, sent once; ties go in arrival order. |
| MLFQ | `--request-policy mlfq` (`--policy-mlfq-quantum 64`, `MLFQQ`), with block-boundary rows (`--block-boundary-rows`, `BBROWS=1`; with the fused commit a block's fused first forward does not count as inside it: the pin is on `block_forwards − block_fused_start`) | The queue level: a request moves to queue k after 64·(2^k − 1) forwards, and within a queue the order is arrival. FastServe's skip-join (arXiv 2305.05920) puts every request in queue 0 here, because a prefill costs less than one decode forward. At R = B_f MLFQ would admit in arrival order, as FCFS, so it runs at FS's R and switches requests at block boundaries. |
| DWS | `--request-policy srpt --policy-profile <prompt profile> --policy-prior-table <table> --policy-aging 0.1/30` | The table's estimate of each request's total forwards, aged as p·0.9^(sojourn / 30 s). The table comes from all-MiniLM-L6-v2 fine-tuned per model on the calibration traces; DWS is re-implemented, since it has no public code. The table must cover every request, because a request missing from it gets the prompt-kNN estimate (silently on `f502990`; logged at the first miss and counted on the new commit). |
| guard (the P99 section only) | `--policy-boost C` (`BOOST=C`), on srpt or oracle | γ-Boost (arXiv 2404.08826) ranks by arrival time − b(s), with b(s) = log(1/(1 − e^(−γs)))/γ. s is the request's priced remaining work in seconds, and γ = C/(W + 1 s), with W the estimated work in the system. It excludes `--policy-aging`, DWS's aging, which is the other starvation guard. |

The agent workload's baselines (`experiment.md` §3):

| policy | flags | priority |
|---|---|---|
| Continuum | `--request-policy fcfs --policy-session fcfs --policy-session-ttl s` (`SESSION_TTL`, with the prefix cache) | the session's start: the program-level FCFS of Continuum (arXiv 2511.02230; `dev_note.md` §23). When a round that is not its session's last finishes, the session's KV is pinned on the device for s seconds if its tool's mean time, measured between the session's earlier rounds, is at most s. The pin ends when the next round is in a plan, or at the deadline unless a round of the session waits. As in vllm-continuum (`pop_running_request_based_on_last_step`), a pin gives way earlier only as the last resort: with one request running and no free page for its next block, or when a plan schedules nothing while requests wait and at most one runs, the pin with the latest deadline goes. With more requests running the pool is freed by retraction and the pins stay. |
| Autellix PLAS | `--request-policy fcfs --policy-session plas --block-boundary-rows` | the session's attained service, least first (Autellix's PLAS) |

Under a session order, every live round of a session is priced again when the session's attained service or estimate changes (new commit; `f502990` kept a round's first price, often from before its predecessor's finish).

These exist in the code but are not in the current runs:
- the ablation rungs A (prompt and retrieval) and M (plus the mask vector);
- the session orders `srpt` and `oracle` (`--policy-session`);
- `--request-policy gittins`;
- `--policy-first-block`;
- `--kv-admission predictive`.

## 2. Engine

### 2.1 The block-native runtime

- **Rows.** A row is one block of L queries over its request's paged KV, up to the end of that block. Any mix of rows shares one paged variable-length attention per layer. A kernel without per-row causality runs a mixed-causality forward as two calls: FA4, and FlashInfer's own modes.
  - **LLaDA:** blocks of 64 are aligned to position 0, so the prompt's unaligned tail is part of the first block. A prefill of k blocks is k virtual sequences over the same pages, so a non-causal call gives the block-causal mask without a mask tensor (`layers/attention/metadata.py`).
  - **Nemotron:** blocks of 32 start at the prompt's end, so each request is one task. Prefill and commits are causal; denoising is bidirectional over the prefix and the block. Each row's causality is a flag on the device (`row_causal`).
  - **Diffusion-Gemma:** a canvas of 256 tokens, bidirectional over the prefix and the canvas, with self-conditioning.
- **Plans of T forwards** (`--decode-plan-forwards T`). Every policy of the 2026-11-08 design uses T = 2 (§0). T = 0 is block-synchronous: a plan runs every row's block to its end, as the earlier campaign's baselines did.
  - A row that is mid-block when the plan ends is paused. Its block's state stays where it is (§2.2), and it continues in the next plan that takes it.
  - Nothing is copied at a pause. On LLaDA, every decode forward writes the block's KV before attention, and the per-slot statistics keep accumulating.
- **Next block inside the plan.**
  - A row whose block finishes goes on with its next block in the next forward, if its pages cover that block. `--decode-plan-lookahead 2` reserves two blocks ahead (`ForwardStepResult.reserve_tokens`), and the scheduler acquires them at the next plan.
  - A row whose request ends, or whose next block has no page, leaves the batch.
- **A row that cannot go on** (a block past its bound, pages that do not cover its block) ends alone with `finish_reason` "error", and the plan's other rows go on (new commit; `f502990` failed every request of the op).
- **Commit.** A block ends with one forward of its row over the final tokens, which writes their KV.
  - In LLaDA this is the KV-refresh forward: no mask is left and the step changes nothing. It is counted in the block's steps.
  - In Nemotron and Diffusion-Gemma it is a causal commit; on Nemotron the commit also samples the next block's seed token.

  The commit runs beside the other rows' denoising steps in the same forward, so it costs one row of a forward, not a separate pass of the batch. On the request's own path it is one more forward, unless the fused commit (§2.2) runs it in the forward of the request's next block's first step: on LLaDA and Diffusion-Gemma, for every block but the request's last.
- **Decode with prefill** (`--scheduler-decode-with-prefill`). A plan that prefills new requests also carries a full decode batch (§1.4).
- **One host read per forward:** the rows' flags, together with what the host needs at once. On LLaDA that is the next masked counts, for the masked head; on Nemotron and Diffusion-Gemma, the committing rows' tokens.
  - The finished blocks' tokens and statistics are read whenever a forward finishes any.
  - The first forward's mask vectors are read when the plan ends.

### 2.2 The plan loop and the decode graphs

`execution/plan_loop.py` (`run_plan`) is the one loop for every family. Around it, every paged runner's `execute_paged_forward_plan` is one skeleton, `PagedPlanRunner` (`execution/runners/paged_plan.py`; new commit): the KV cache, a slot per request with the plan's requests kept, the page tables, the prefill, the decode rows, every slot back when the op fails, and the finished requests' slots back. Each family supplies hooks (`_plan_cache`, `_plan_tables`, `_plan_prefill`, `_plan_decode`, `_plan_done`). Nemotron's and Diffusion-Gemma's mirrors of the native scheduler's KV space are one `KVSpaceLedger` (`execution/runners/kv_ledger.py`), and the EOS cut, the drop token and `ignore_eos` are one helper (`plan_loop.block_completion`) for every decode path.

Each plan, `run_plan`:
- holds the plan's rows and paused blocks;
- runs at most T forwards, with an overlap hook after each launch: the engine thread's arrivals and the policy's deferred updates run while the GPU computes. Nothing waits for the device between a launch and the hook (new commit): LLaDA2.1 / 2.2's edit budget updates with `torch.where`, and Diffusion-Gemma's per-row steps, seeds and counters go through pinned copies;
- makes one host read per forward;
- does each finished block's bookkeeping: EOS, the token limit, the page cover, the reserve for the next plan;
- returns the plan's results: token ids only. The engine detokenizes each request's whole output incrementally, with vLLM's prefix and read offsets (`IncrementalDetokenizer`, `engine/detokenizer.py`, on the HTTP loop; new commit), so a character whose bytes span two plans survives.

**Failures** (new commit): an exception in one plan fails that plan's requests, and the loop goes on; a dead loop sets `AsyncLLM.dead`, so new and queued requests fail at once and `/health` returns 503; a request id already in flight is refused (409). A masked-head count that disagrees with the device decides nothing for that forward, and the host takes the device's counts.

Each family plugs in a `PlanModel`:

| family | PlanModel | row state between plans | decision step |
|---|---|---|---|
| LLaDA2.x | `LLaDAPlanModel` (`execution/runners/llada/plan_decode.py`) | `PlanState`, on the device per KV slot: the token ids, the block start and the prompt length, plus the editing decoders' edit budget and LLaDA2.2's Levenshtein row state (its block history sized to steps + post steps + 2, not 1,001; new commit). A paused block never leaves the device. | the runner's `_decode_selected_batch`: threshold (2.0), joint threshold (2.1) or Levenshtein joint (2.2) |
| Nemotron | `NemotronPlanModel` (`execution/runners/nemotron/plan.py`) | the runner's `RowState` per request (`execution/runners/nemotron/utils.py`) | `NemotronThresholdDecoder.select`, batched over the rows that share a sampling; the update is a `torch.where`, with no host wait |
| Diffusion-Gemma | `GemmaPlanModel` (`execution/runners/diffusion_gemma/plan.py`) | the request's canvas (`_Canvas`, `execution/runners/diffusion_gemma/serving.py`) | `step_batch`, once per acceptance-history length |

**Decode CUDA graphs** are captured per row count. A forward of n rows replays the smallest captured count that is at least n, with padding rows (`--cuda-graph-decode-mode padded`).
- **LLaDA:** 1 and every even count up to 128 (the default, `python/fluxserve/cli/common.py`).
- **Nemotron:** every count from 1 to 64. Each count has a denoise variant, a commit variant and, with plans on FA4, a mixed variant.
- **Diffusion-Gemma:** 1, 2, 4, 8, 16 and 32 on the short workload (the lane script's default), or every count up to 32 on the mix.
- **With SplitKV,** each count up to 32 rows gets a second graph (§2.3).

**The device plan loop** is removed on the new commit; the host loop above is the only one (§3.5).

**The fused commit** (`--decode-fuse-commit`, `FUSECOMMIT=1`; off by default, behaviour unchanged without it; on for every policy once its gate holds).
- **What.** A row whose block has no masked position left runs that block's commit (its KV refreshed from the final tokens) and the next block's first denoising step in one forward, as two rows of the same request. The next block's state lives in a lane row until the forward is read, then is promoted into the request's slot.
- **When.** The next block is within the request's pages, more than a block of tokens is left, the block has no EOS, the forward has a free row, and no forced plan runs. A request's last block keeps its separate refresh, whose KV feeds the prefix cache.
- **Rows.** `--decode-fuse-rows H` (`FUSEROWS`) adds decode-graph rows above B_f so that transitions fit when a forward is full: LLaDA's graphs are captured to B_f + H, and Diffusion-Gemma's MoE workspace covers B_f + H canvases. Starting values: 8 for LLaDA2.0 / 2.1 and Diffusion-Gemma, 16 for LLaDA2.2 (block 32), tuned on the gate.
- **Per model.**
  - LLaDA2.0: exact; the refresh forward cannot change a token.
  - LLaDA2.1 / 2.2: speculative, because their commit forward also checks for edits. The lane's edit budget, Levenshtein state and statistics are promoted only if the block finished; otherwise the next block is written back as masks: one extra all-mask input, no other trace.
  - Diffusion-Gemma: exact. The next canvas is drawn just before the commit's forward and placed after the denoising rows, so a request's draws keep their order.
  - Nemotron cannot fuse: its next block's first token is sampled from the commit's logits. Nemotron's runners refuse the flag, as do I-DLM, LLaDA off FA4 and `--gemma-window-kv`.
- **Accounting.** Results carry `fused_blocks`, `fused_dropped` and `block_fused_start`, the request `partial_block_fused`, and the plan timing `fused` and `fused_dropped` (when nonzero). A block's statistics still count its commit as one of its forwards.
- **Saving** (the design study, on earlier traces; measured on the gate): about 1.8% of LLaDA2.0-mini's forwards per request, 2–3% of Diffusion-Gemma's, none for Nemotron. The work per block is unchanged, so throughput at saturation barely moves.
- **The decode step under it** (`c8fee26`): LLaDA's `_decode_selected_batch` keeps a row's state apart from its KV slot and writes back only the blocks, with no rows × total-length copy per forward; `test_plan_decode_golden.py` pins 54 configurations to what `0dbc865` produced.

### 2.3 The memory path

| mechanism | flag (lane variable) | what it does | where it is on |
|---|---|---|---|
| paged FP8 KV | `--kv-cache-dtype fp8_e4m3` (`KVFP8=1`) | K and V in E4M3, scale 1, saturated at ±448: twice the tokens per GiB. Pages hold 64 tokens on LLaDA, 32 on Nemotron, and one 256-token canvas on Diffusion-Gemma. | every model |
| device pool | `--gpu-memory-utilization`, `--scheduler-num-device-pages` (`NUMPAGES`) | The pool is sized from free memory: utilization 0.55 on LLaDA, 0.8 on Diffusion-Gemma, 0.85 on Nemotron; on the new commit the profiled pool leaves room for the cache's dummy pages. Setting the page count fixes the size. | fixed size on Diffusion-Gemma's short workload (1,088) and Nemotron's mix (16,000) |
| memory admission | `--kv-admission memory` (`KVADM=memory`) | §1.4, step 2 | every mix; the agent workload |
| retraction by priority | `--retract-by-priority` (`RETRACTPRIO=1`) | §1.4, step 6. It needs `--kv-host-pages` or `--preempt-recompute`, and the srpt, oracle or spf policy (or a session order, new commit); the launch refuses anything else. | FS, the Oracle and SPF, wherever the engine evicts: Diffusion-Gemma's short workload and every mix |
| host KV tier | `--kv-host-pages N` (`KVHOST`), with memory admission (required on the new commit) | Pinned host pages in the device layout, allocated at the first plan (new commit; LLaDA allocated them at the first copy). The native scheduler writes a request it cannot keep on the device to host pages and loads it back later; it also keeps evicted cache pages there. The engine runs the copies on a stream of their own, and later forwards wait for them on the device. With `--kv-host-keep-device` (`KVHOSTKEEP=1`) a finished request's device copy stays after its write-back: an inclusive two-tier cache, so a session's next round hits on the device. A request loaded back from the host releases its host copy at its next schedule event, and the copy stays as an evictable cache entry (new commit; before, it stayed locked until the request ended). | the earlier mix: 16,384 pages on LLaDA (1.25 MiB each, 20 GiB), 1,100 on Diffusion-Gemma, 12,000 on Nemotron; the 2026-11-08 design: the agent workload, every policy |
| SplitKV | `--fa4-split-kv-min-len 4096` (`SPLITKV=4096`) | A decode graph of up to 32 rows gets a second graph whose attention splits each row's KV across CTAs. It replays when the plan's longest KV cover reaches 4,096 positions. Each kernel and bucket has a fixed split count (FA4: 16 at up to 4 rows, 8 at 8, 4 at 16, 2 at 32; fi8: its own per family). | LLaDA and Nemotron on the mix |
| recompute preemption | `--gemma-paged-kv --scheduler-num-device-pages 1088 --preempt-recompute` (`GPAGED=1 NUMPAGES=1088 PREEMPT=1`) | A pool of 1,088 canvas pages, handed out by length. A request dropped when the pool runs out gives its pages back, keeps its open canvas and returns with its prompt and committed canvases as one prefill. Memory admission excludes it, because both admit on their own. | Diffusion-Gemma, short |
| window KV | `--gemma-window-kv --gemma-kv-budget-pages 1088` (`GWIN=1 KVBUDGET=1088`) | The sliding-window layers keep only their window (the last W − 1 positions before a forward's queries) in a pool of their own, by request. The scheduler's pages hold the full-attention layers alone, sized to the memory of 1,088 plain pages after the window pool. | Diffusion-Gemma, mix |

### 2.4 Engine configuration on `f502990`

The exact strings are in `CONFIG.md` §1. This is the earlier campaign's configuration (the new commit's options and refusals are in `CONFIG.md` §0.1; the fused commit's row below is the new commit's alone); "mix" marks an option set on its mixed workload only. The 2026-11-08 design gives every policy plans and the masked head (§0), and runs Nemotron-8B in the Nemotron column (§4.4).

| knob (lane variable → flag) | LLaDA2.0 | LLaDA2.1 / 2.2 | Diffusion-Gemma | Nemotron |
|---|---|---|---|---|
| block; page (tokens) | 64; 64 | 64; 64 | canvas 256; 256 | 32; 32 |
| R (`MAXSEQ` → `--max-num-seqs`) | 1,024 | 1,024 | 128 | 1,024 |
| B_f (`FWD` → `--max-forward-batch`) | 128 | 128 | 32 | 64 |
| step budget (`SCHEDTOK` → `--max-scheduled-tokens`) | 8,192 | 8,192 | 8,192 | 4,096 (the lane script's default) |
| plans (`PLANFW=2 LOOKAHEAD=2`) | FS, Oracle (2026-11-08 design: every policy) | as LLaDA2.0 | as LLaDA2.0 | as LLaDA2.0 |
| decode with prefill (`DWP=1`) | all | all | all | all |
| decode graphs (`CAPBS` → `--cuda-graph-capture-bs`) | 1 and even counts to 128 | as LLaDA2.0 | 1, 2, 4, …, 32 (short); 1–32 (mix) | 1–64 |
| decoder | threshold 0.95 | 2.1: joint threshold 0.7, editing 0.5; 2.2: Levenshtein joint 0.5, editing 0 | the model's sampler | threshold 0.9 |
| decision step | fused step and masked head (`FUSED=1 HEADMASK=1`), every policy | fused vocabulary (`FUSEDVOCAB=1`), every policy | fused sampler (`GFUSED=1`), top-64 self-conditioning (`SCTOPK=64`) | masked head in the plan's step (`HEADMASK=1`), FS and the Oracle (2026-11-08 design: every policy) |
| FP8 KV (`KVFP8=1`) | all | all | all | all |
| attention (`FI8=auto`) | FA4 or fi8 per forward | FA4 or fi8 per forward | FlashInfer; sliding layers on fi8, full layers on attn512 with E4M3 products (`GFULL8=1`) | FA4 or fi8 per forward |
| experts (`MOEFP4=w4a4`) | NVFP4 W4A4, b12x | NVFP4 W4A4, b12x | NVFP4 W4A4, CUTLASS (`MOEBACKEND=cutlass`) | dense |
| fused layer ops (`FUSEDOPS` → `--fused-ops`) | — | — | `all` | `qkv,norms` |
| SplitKV (`SPLITKV=4096`) | mix | mix | — | mix |
| memory admission (`KVADM=memory`) | mix | mix | mix | mix |
| host tier (`KVHOST`) | mix: 16,384 | mix: 16,384 | mix: 1,100 | mix: 12,000 |
| device pool | from memory (28,653 pages in RM1's mix) | from memory | 1,088 canvases with recompute (short); window KV, budget 1,088 (mix) | from memory (short); 16,000 (mix) |
| retraction by priority (`RETRACTPRIO=1`) | mix: FS, SPF | mix: FS, SPF | short: FS, Oracle, SPF; mix: FS, SPF | mix: FS, SPF |
| fused commit (`FUSECOMMIT=1 FUSEROWS=H`; new commit only, every policy once its gate holds) | exact; H = 8 to start | speculative; H = 8 (2.1), 16 (2.2) to start | exact; H = 8 to start | refused |
| output cap (`MAXTOK`) | 2,048 (short); each request's own (mix) | as LLaDA2.0 | as LLaDA2.0 | 4,096 (short); each request's own (`ROWCAP=1`, mix) |
| window (`MAXLEN` → `--max-model-len`) | 32,768 | 32,768 | 32,768 | 8,192 (short); 32,768 (mix) |
| GPU memory utilization | 0.55 | 0.55 | 0.8 | 0.85 |
| also set | `MOETUNED=1` (no effect: §3.4) | `MOETUNED=1` | `MOETUNED=1 MOEDIR=…`; per-request seeds (`SEEDREQ=1`) | — |

`CONFIG.md` §3 lists the options that are off: `GFA4`, `GKV`, `DEVLOOP` (removed on the new commit), `FA4PAGED`, `PCACHE` and the synthetic benchmark's flags.

## 3. GPU execution

### 3.1 Attention

| kernel | code | used by | what it does |
|---|---|---|---|
| FA4 on sm_120 | `flux-kernel/python/flash_attn/cute/` (`flash_fwd_sm120.py`): flash-attention PR #2980's tree with PR #2954's window skip, vendored | LLaDA and Nemotron, when the per-forward choice picks it | E4M3 attention on sm_120 (mma.sync m16n8k32, FP32 accumulation, BF16 output). It reads E4M3 KV pages in place (`paged_load_KV`) and supports SplitKV. A forward with both causal and bidirectional rows takes one call per causality (`fa4_mixed_causal`). |
| fi8 | `flux-kernel/python/flux_kernel/attention/sm120_fp8/` (FlashInfer's SM120 FP8 FMHA at 1c8c8e6, adapted); wrapper `layers/attention/fi8.py` | LLaDA and Nemotron per forward; Diffusion-Gemma's sliding layers in every forward | FA4's E4M3 numerics (P scaled by 256 before its cast, FP32 accumulation), adapted to the engines' caches: NHD pages read in place, pages of 16–256 tokens (a KV tile is one TMA box within a page), a sliding window, per-row causality in one launch, and split KV whose ranges are computed on the device (graph-safe, one Triton launch) and merged by a Triton kernel. There is no split KV with a window. **`f502990`'s fix:** a causal row's split ranges keep FlashInfer's cap at (kv − q) // tile, and the merge ignores chunks with no keys. Before it, a causal row whose queries straddled a tile boundary could get a chunk with no visible key and write NaN: Nemotron's runaways on the mix (NF1 = 3682802). |
| per-forward choice (`FI8=auto`) | `layers/attention/fi8.py` (`fp8_kernel_for`, `fp8_graph_kernel`); table `layers/attention/tables/fp8_attention_rtx_pro_6000.json` | LLaDA, Nemotron | The table holds measured µs per call of fa4, fi8, fa4_split and fi8_split, per family. `llada` covers pages of 64, row counts 1, 2, 4, …, 128 and keys up to 32,768; `nemotron` covers pages of 32, row counts 1, 2, 4, …, 64 and keys up to 32,736. A forward takes the kernel with the least time summed over the table's key points in its key range, at the first row count of at least its rows. A decode graph's kernel is fixed at capture: a mixed-causality graph takes fi8 (one launch instead of FA4's two calls), and a split graph serves the keys from SplitKV's threshold on. On Diffusion-Gemma, auto means fi8 on the sliding layers. |
| attn512 | `flux-kernel/python/flux_kernel/ops/attn512.py` | Diffusion-Gemma's five full-attention layers (`attn512` in `--fused-ops all`; `--gemma-full-attention-fp8` for E4M3 products) | Attention at head_dim 512 with GQA, where FlashAttention-2 stops at head_dim 256 and FlashInfer runs 512 with smaller tiles. One Triton program per (query tile, KV head) serves the whole query group; the 512 dimensions are taken as two halves of 256; each row has its own causal flag. With E4M3 products, the query and P are cast to E4M3 in the kernel. |
| E4M3 casts | `flux-kernel/python/flux_kernel/attention/e4m3.py` | every engine | Casts with scale 1, saturated at ±448. The cache stores K and V this way, and the E4M3 paths cast the query the same way. On the new commit every Triton cast site uses one helper (`e4m3_saturate`) that keeps NaN as NaN, as `to_e4m3` does (finite values unchanged), and the unfused FA4 path casts each tensor in one kernel. |

### 3.2 Decision steps

| kernel | code | used by | what it does |
|---|---|---|---|
| fused step | `execution/decoders/llada/fused_step.py` (`threshold_step`, `threshold_step_masked`); the pass is `vocab_pass` in `metrics/block_stats.py` | LLaDA2.0 (`--decode-fused-step`) | One Triton pass over the masked positions' logits, in the head's dtype, gives the token, its probability, the commits and the block statistics. It replaces an argmax, an fp32 softmax into a second tensor and a gather. Unmasked positions are not read. Confidences within EPS of the decision value are recomputed by the reference expression, so every commit is the reference's. |
| masked head | `--decode-head-masked`; `threshold_step_masked` (LLaDA), `NemotronPlanModel` (Nemotron) | LLaDA2.0, with the fused step and decode graphs; Nemotron, inside the plan's step | The vocabulary head runs after the decode graph, for the forward's masked positions only. On Nemotron it also covers a sampled row's whole block and a commit's last position. In a plan the count comes from the previous host read, so the head adds no wait; a block-synchronous plan waits for the count once per forward. A newly loaded row's count comes from its tokens, and a forward whose count disagrees with the device decides nothing (new commit; on `f502990` one mismatch failed every later request). |
| fused vocabulary | `execution/decoders/llada/joint_vocab.py` (`joint_vocab_pass`) | LLaDA2.1 / 2.2 (`--decode-fused-vocab`) | The editing decoders' step runs inside the decode graph. It takes the token, its confidence, the next two tokens and the block statistics from one read of the logits in the head's dtype, instead of an fp32 copy read three (2.1) to seven (2.2) times. One fp32 read of 128 rows × 64 positions × 157,184 tokens is 5 GB. The graph then returns no logits, and confidences near a decision boundary come from the reference expression. |
| fused sampler | `execution/decoders/diffusion_gemma_fused.py` | Diffusion-Gemma (`--gemma-fused-sampler`; `rows`, `sampler` and `onepass` in `--fused-ops`) | The sampler step from two reads of the head's bfloat16 output (one with `onepass`): the softcap, the argmax, a Gumbel-max sample from each request's stateless Philox stream, the entropy, and the self-conditioning probabilities. It replaces fp32 temporaries of [rows, 256, 262,144]. With `--gemma-sc-topk 64`, self-conditioning uses the 64 most likely tokens of each position; this is approximate. On the new commit the Gumbel uniform keeps 23 bits, ((r >> 9) + 1/2) / 2^23, strictly inside (0, 1) in float32, and the renoise draws are a Philox stream of their own. `f502990`'s 24-bit uniform rounded to 1.0 once in 2^24 draws, a +inf score that put a uniformly random token on the next input canvas at about 1.55% of a canvas's positions every step. |

### 3.3 Fused layer ops

`--fused-ops` is defined in `layers/fused_ops.py`, and its kernels are in `flux-kernel/python/flux_kernel/ops/fused_layer.py`. Each op does in one pass a memory-bound step that reads and writes the [tokens, hidden] stream.

| op | fuses | models |
|---|---|---|
| `qkv` | Q/K/V norms, RoPE, the packing of the forward's tokens, the E4M3 casts and the paged KV append, in one kernel | Diffusion-Gemma (`qkv_norm_rope_append`); Nemotron (`qkv_norm_rope_slots`, without the norms) |
| `norms` | On Diffusion-Gemma: the sandwich norms, residual adds and layer scalar, in two kernels per layer, with the next layer's input norm. On Nemotron: the residual stream is carried apart, and each add runs inside a norm's kernel. | Diffusion-Gemma, Nemotron |
| `gelu` | GELU (tanh) and its multiply | Diffusion-Gemma |
| `router` | the routing (softmax, top-k, renormalisation, per-expert scale), in one kernel | Diffusion-Gemma |
| `mask` | eager attention in FlashInfer's own modes, instead of a custom mask; a plan's rows are ordered denoising first, so a mixed forward is two runs | Diffusion-Gemma |
| `rows`, `sampler`, `onepass` | the fused sampler reads rows through an index, runs 8 warps per program, and makes one read of the head's output (§3.2) | Diffusion-Gemma |
| `attn512` | the full-attention kernel (§3.1) | Diffusion-Gemma |

### 3.4 Experts and small ops

- **NVFP4 W4A4 experts** (`--moe-fp4 w4a4`, `layers/moe/fp4_b12x.py`).
  - At load, every FusedMoE layer's experts are quantized to NVFP4 (ModelOpt's encoding, with a per-expert global scale), and the BF16 experts are freed. The activations are quantized too, with a global scale of 1: a 16-element block whose largest magnitude is below 0.094 gets a subnormal E4M3 scale and one below 0.0059 is lost (`PROBE=fc` measures how many, `CONFIG.md` §0.1).
  - LLaDA runs FlashInfer's b12x fused MoE (`B12xMoEWrapper`, warmed for every token count it can launch).
  - Diffusion-Gemma runs FlashInfer's CUTLASS grouped-GEMM MoE (`cutlass_fused_moe`, autotuned at warm-up; `--moe-fp4-backend cutlass`).
  - Either one is installed as the layer's `b12x_experts`, which the MoE forward takes before the Triton kernel (`layers/quantization/unquant.py`).
- **Tuned MoE tables** (`MOETUNED=1` → `--moe-tuned-configs`; for Diffusion-Gemma, `MOEDIR` also sets `SGLANG_MOE_CONFIG_DIR`). These are tile tables for the Triton fused-MoE kernel, in `layers/moe/fused_moe_triton/configs/triton_3_6_0/`. With W4A4 experts that kernel is never called, so the tables leave these engines unchanged.
- **Small kernels** (`flux-kernel/python/flux_kernel/ops/`, with CUDA sources in `flux_kernel/cuda/`):
  - the MoE router's grouped top-k (`moe_fused_gate`);
  - RoPE;
  - SiLU-and-mul;
  - RMSNorm, a Triton kernel (`ops/rmsnorm.py`).
- **RMSNorm fused parallel** (`flux_kernel/cuda/rmsnorm/fused_parallel.py`, `objs/rmsnorm_fused_parallel.so`) is upstream FluxServe's copy of a FlashInfer kernel: two RMSNorms (two inputs, weights and outputs) in one launch. No engine path calls it; on the new commit flux-kernel's setup builds it only with `FLUX_KERNEL_BUILD_CUDA_RMSNORM=1`.
- **The CUDA ops' build** (new commit): under a file lock, to a temporary file renamed into place, with a stamp over the sources, flags and nvcc, so two lanes starting together build once.

### 3.5 Plan execution

- **The host plan loop** (every policy of the 2026-11-08 design; in the earlier campaign FS and the Oracle, while the baselines ran the runners' block-synchronous loop, which also reads the host once per forward):
  - Each forward gathers its rows' blocks from the device plan state with torch index operations (`PlanState.batch`, `gather_blocks`).
  - It replays the decode graph, and the decision step returns the rows' flags as one device tensor.
  - Block starts advance on the device; the host reads one small tensor per forward.
- **The device plan loop** (a device-side WHILE over rounds of three graphs, adapted from DLMRT's LoopGraph) is removed on the new commit: off in every configuration, it ran at 0.998× the host loop and kept its own copies of the completion logic.

## 4. Per-model optimizations

### 4.1 LLaDA2.0-mini (the main model)

- **Blocks and pages.** Blocks of 32 and pages of 32 from 2026-11-09 (64 and 64 in the earlier campaign): page = block, so a block row covers whole pages, which the prefix cache also requires.
- **Router.** The router logits are computed in fp32, as the reference and the config's `router_dtype` (new commit; `f502990` rounded them to bf16, and 2–3% of the tokens of an MoE layer picked another expert set on synthetic inputs). This holds for every LLaDA model; LLaDA2.2's block routing reads the same logits.
- **Memory.** The unread second copy of the embedding table (614 MiB) is gone on the new commit, and eager prefills keep no layer's K/V.
- **Decision step.** Threshold decoding at 0.95, with the fused step and the masked head. The step reads the masked positions' logits once, and the head runs on those positions only. The masked head needs the fused step and decode graphs, not plans, so every policy keeps both.
- **Attention.** FA4 or fi8 per forward, by the table's `llada` entry.
- **Experts.** NVFP4 W4A4 on b12x.
- **Batching.** R 1,024 and B_f 256; the step budget of 8,192 equals 256 rows × 32 tokens (128 × 64 in the earlier campaign). Decode graphs at 1 and every even count up to B_f. At block 64 a block took about 37 forwards and at 32 about 19, while a forward's cost follows its tokens: 15.3 against 8.8 req/s on a burst of 1,000 (BL1).
- **Mix.**
  - SplitKV from 4,096 positions: a forward of few rows over long prefixes leaves most of the GPU idle, because each row has few query tiles.
  - The host tier of 16,384 pages, memory admission, and retraction by priority for FS and SPF.
  - Each request's own output cap.
  - The prompt-fitted costs (`*_prompt.txt`).

### 4.2 LLaDA2.1-mini and LLaDA2.2-mini

- **Same engine.** As LLaDA2.0, except the decoder.
- **Editing decoders.** LLaDA2.1 uses joint threshold (0.7; editing 0.5), and LLaDA2.2 Levenshtein joint (0.5; editing 0).
- **LLaDA2.2's block** is 32 on the new commit (`LBLOCK=32`, its checkpoint's `block_size`), and its Levenshtein history holds steps + post steps + 2 states instead of 1,001 (about 20× smaller graph buffers).
- **Per-row state.** These decoders keep per-row state across the forwards of a block: the edit budget, and on LLaDA2.2 the block-refinement state. `PlanState` owns that state per KV slot, so it survives a pause and resets when a request takes the slot. Runners opt in with `plan_editing_decoders` (the FA4 runner).
- **Decision step.** It runs inside the decode graph with the fused vocabulary (§3.2). There is no masked head, because the head needs the threshold decoder's fused step.
- **Mix.** As LLaDA2.0.
- **Prompts.** `f502990`'s server renders every LLaDA model in LLaDA2.0's `HUMAN` / `ASSISTANT` format (`backend/entrypoints/prompt_utils.py`, `render_openai_messages`). LLaDA2.2's own template uses `user` / `assistant` roles, and on the new commit LLaDA2.2 is rendered with it (user, 2026-11-08: "其中llada2.2修复一下prompt的问题").

### 4.3 Diffusion-Gemma 26B-A4B

- **Blocks and batching.** A canvas of 256 tokens is both the block and the page. R 128 and B_f 32: 32 canvases fill the 8,192-token step budget. Decode graphs by powers of two up to 32 (short) or at every count up to 32 (mix).
- **Runner.** The FlashInfer paged runner (`execution/runners/diffusion_gemma/flashinfer.py` with `serving.py`).
- **Attention.** The sliding-window layers run on fi8, and the five full-attention layers (head_dim 512) on attn512 with E4M3 products (§3.1).
- **Fusion.** `--fused-ops all` and the fused sampler, over a vocabulary of 262,144 for each of a canvas's 256 positions. Self-conditioning uses the top 64 tokens (approximate).
- **Experts.** NVFP4 W4A4 on CUTLASS.
- **Memory (new commit).** The RoPE tables are sized to the positions the server can reach (about 670 MiB less at 32,768), and the start-up probe frees its workspaces (at least 256 MiB).
- **Seeds.** The clients send per-request seeds (`SEEDREQ=1` → `--request-seeds`). The fused sampler keys its Philox stream by that seed, so a request's draws do not depend on its batch.
- **Memory.** On the short workload, a pool of 1,088 canvas pages with recompute preemption. On the mix: window KV, the budget of 1,088 pages, a host tier of 1,100, memory admission, and retraction by priority for FS and SPF (§2.3).

### 4.4 Nemotron-Labs-Diffusion-8B (from 2026-11-08; the 14B before)

- **The model.** `nvidia/Nemotron-Labs-Diffusion-8B` (revision `16c67f05` in `HF_HOME`): dense, 34 layers, hidden 4,096, 32 query and 8 KV heads, block 32. It replaces the 14B (40 layers, hidden 5,120) in the 2026-11-08 design (user: "nemotron不开self-spec但是用扩散模型，跑8Bdense模型"). NF1 (3682802) served it on `f502990` with fi8's fix: 0 hidden runaways, GSM8K 0.920 against FA4's 0.930.
- **Mode.** Diffusion with blocks of 32. The model also has an AR mode and self-speculation (diffusion drafts, AR verifies); self-speculation is left out, because its paper finds it "especially effective in low-concurrency settings" and says "AR remains well suited for compute-bound high-concurrency scenarios" (`dev_note.md` §52 G). The engine's self-speculative runners (§5) are not run.
- **Blocks.** Pages of 32; without `--block-length` the checkpoint's 32 (new commit). A block starts at the prompt's end, so a request is one variable-length task with per-row causality, not block-aligned virtual rows.
- **Decoding.** Threshold decoding at 0.9 (`NemotronThresholdDecoder`). A block starts with the seed token that its predecessor's commit sampled.
- **Commit rows and attention.** Commit rows run causally next to denoising rows in one forward.
  - The decode graphs have denoise, commit and mixed variants per row count.
  - A mixed-causality graph's attention is fi8: one launch instead of FA4's two calls. Other forwards choose FA4 or fi8 by the table's `nemotron` entry.
  - `f502990`'s fix to fi8's causal split ranges concerns exactly these commit rows (§3.1).
  - A forward that cannot replay a decode graph runs eagerly and is counted (`decode_fallback_count`; new commit).
- **Masked head.** It runs inside the plan's step, so it needs plans: every policy of the 2026-11-08 design has it. In the earlier campaign only FS and the Oracle had it.
- **Fusion.** `--fused-ops qkv,norms` (§3.3).
- **Batching.** R 1,024; the 8B's B_f is chosen by measurement (user: "8B测一下之后选"; `experiment.md` §7). The 14B ran B_f 64, the mix too (user, 2026-11-05: "算了就64吧"), with a step budget of 4,096 and decode graphs at every row count from 1 to 64.
- **Limits.** Output cap 4,096. The 14B's window was 8,192 (short) or 32,768 (mix).
- **The 14B's mix** (earlier campaign): SplitKV from 4,096 positions, a host tier of 12,000 pages, a device pool of 16,000 pages, memory admission, each request's own output cap (`ROWCAP=1`), and retraction by priority for FS and SPF.

## 5. Code map

| area | path | what is there |
|---|---|---|
| request policy | `flux-scheduler/python/flux_policy/policy.py` | `RequestPolicy`: the policies (fcfs, srpt, gittins, oracle, mlfq, spf); the formula's `prefill_cost`, `context_cost` and `row_contention`; the hooks `observe_plan` and `started`; the guard; aging; sessions; `load_profile`, `load_oracle`, `load_prior_table` |
| | `flux-scheduler/python/flux_policy/neighbors.py` | `PromptNeighbors` (stages 1–2), `NeighborModel` (stage 3, `calibrate_blend`) |
| | `flux-scheduler/python/flux_policy/survival.py`, `gittins.py`, `cost_model.py`, `backend_cost.py` | `RequestState` and the count-table predictor; the Gittins index; the cost models that the offline tools use |
| native scheduler | `flux-scheduler/csrc/scheduler/` | `scheduler.cpp` (`NextExecutionPlan`: the write-backs, the forward operation, the load-backs; `take_dropped`, `held_kv_pages`, `retracted_return_pages`); `operations/forward.cpp` (the order, admission, decode rows, the victim choice, retraction, drops). The hybrid prefix cache, the paged-cache groups and the L3 / prefetch path are removed on the new commit (about 3,700 lines; the build no longer needs OpenSSL). |
| offline tools | `flux-scheduler/tools/` | `build_profile.py`, `build_oracle.py`, `layer_sweep.py`, `rebase_scenarios.py` (schedules at loads relative to C), `fit_cost.py`, `sim_policies.py`, `sim_online.py` |
| adapter, engine loop | `engine/scheduler_adapter.py`, `engine/async_llm.py` (`_retire`: one step for a request leaving the engine), `engine/distributed_executor.py`, `engine/detokenizer.py` (`IncrementalDetokenizer`) | §1.1, §2.2 |
| entrypoints | `entrypoints/http_server.py`, `entrypoints/prompt_utils.py` | the HTTP API (`/health` 503 on a dead loop); `render_chat`, the one chat renderer of the server, `fluxserve bench`, `bench_offline` and `agent_trace` |
| launch | `python/fluxserve/cli/launch.py`, `cli/launch_checks.py`, `cli/family.py`, `utils/server_args.py` | the flags in argument groups; `validate(args, family, config)`, the cross-flag checks as one table, run before the GPU check and the tokenizer; the family normalisation shared with `bench_offline` (block, canvas, page, template, EOS ids) |
| plan loop | `execution/plan_loop.py` | `run_plan`, `fail` (a row that cannot go on), `block_completion`; the fused commit's begin and `block_fused_start` bookkeeping |
| paged runner skeleton | `execution/runners/paged_plan.py`, `execution/runners/kv_ledger.py` | `PagedPlanRunner` and its hooks; `KVSpaceLedger` (§2.2) |
| LLaDA runners | `execution/runners/llada/` | `fa4.py` (`FA4DiffusionRunner`, `_decode_selected_batch`); `plan_decode.py` (`PlanState` with its lane rows, `LLaDAPlanModel` with the fused commit's transitions, `run_decode_plan`); `utils.py` (`DecodeEditBudget`); `flashinfer.py`; `block_diffusion.py`; `forced_plan.py` (the synthetic benchmark, after `f502990`) |
| Nemotron runners | `execution/runners/nemotron/` | `fa4.py` (`NemotronFA4DiffusionRunner`); `utils.py` (`RowState`, the phases `DENOISE`/`COMMIT`/`DONE`, `build_nemotron_paged_metadata`); `plan.py` (`NemotronPlanModel`); `self_spec.py` (`NemotronSelfSpecPagedRunner`; not run: the design uses diffusion mode, §4.4); `flashinfer.py`; `block_diffusion.py` (`NemotronSamplingMixin`, `NemotronDiffusionRunner`) |
| Diffusion-Gemma runners | `execution/runners/diffusion_gemma/` | `flashinfer.py` (`DiffusionGemmaFlashInferRunner`); `serving.py` (`DiffusionGemmaServingMixin`, `_Canvas`); `plan.py` (`GemmaPlanModel`, with the fused commit's next canvas); `block_diffusion.py` |
| other runners | `execution/runners/idlm/`, `execution/runners/base.py` | I-DLM (not evaluated); the shared runner set-up (fused ops, MoE options) |
| decode graphs | `execution/fa4_cuda_graph_runner.py`, `execution/flashinfer_cuda_graph_runner.py` | `FA4CudaGraphRunner` (LLaDA), `NemotronCudaGraphRunner`, `FlashInferCudaGraphRunner` (Diffusion-Gemma), `split_kv_splits`; one padded-replay helper (`fill_replay_rows`) and one stats schema for the FA4 and Nemotron runners |
| decoders | `execution/decoders/llada/` (`threshold.py`, `joint_threshold.py`, `levenshtein.py`, `fused_step.py`, `joint_vocab.py`), `execution/decoders/nemotron.py`, `execution/decoders/diffusion_gemma.py`, `execution/decoders/diffusion_gemma_fused.py` | §3.2 |
| block statistics | `metrics/block_stats.py` | `vocab_pass`, the per-slot accumulator |
| attention | `layers/attention/` | `fa4.py`, `fa4_sm100.py` (SM100: the flash-attn-dllm fork's forward, on branch `sm100_gemma`), `fi8.py`, `diffusion_gemma_flashinfer.py`, `metadata.py` (`PagedAttentionMetadata`), `tables/` (the per-forward kernel table) |
| fused ops, MoE | `layers/fused_ops.py`, `layers/moe/fp4_b12x.py`, `layers/moe/fused_moe_triton/configs/` | §3.3–§3.4 |
| kernels | `flux-kernel/python/flash_attn/cute/`; `flux-kernel/python/flux_kernel/attention/` (`sm120_fp8/`, `e4m3.py`); `flux-kernel/python/flux_kernel/ops/` (`attn512.py`, `fused_layer.py`, `rmsnorm.py`, `rope.py`, `activation.py`, `moe.py`); `flux-kernel/python/flux_kernel/cuda/` | §3; provenance and licenses in `flux-kernel/third_party/` |
| load clients | `tools/sched/` | `calib_client.py`, `online_client.py` (with the agent replay's tool times), `client_common.py` (what they share: payloads, SSE parsing, records, the summary with failed and censored requests) |
| removed on the new commit | — | the device plan loop (`device_plan.py`, `plan_graph.py`, `csrc/plan_graph.cu`), the hybrid prefix cache and the paged-cache groups, the L3 / prefetch path, `layers/logits_processor.py`, `layers/attention/selector.py`, DeepEP and the checkpoint-quantization branches, split.py's host planner, `tools/sched/eval_report.py` |
