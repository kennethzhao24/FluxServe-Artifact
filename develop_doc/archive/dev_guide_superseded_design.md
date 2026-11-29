# Dev Guide: superseded design and plans (archive)

Moved here from `dev_guide.md` on 2026-10-31: the method of 2026-10-09, Section 3 (code facts at `54d113a`), Sections 6.4–6.9 (plans of 2026-10-08 to 2026-10-15), Section 7 (the first experiment design; superseded by `experiment.md`) and Section 8 (milestones). The current configuration is `CONFIG.md`.

### Current method (2026-10-09; details in Section 10.5–10.13)

- **Engine constraint.** FluxServe's LLaDA runner is block-synchronous: a plan runs one block for each of up to 32 rows until the slowest is done. Decisions happen at block boundaries, and row utilisation is 41% (Section 10.4).
- **Predictor** (`scheduling/neighbors.py`, train-free kNN):
  - *b ≥ 1 finished blocks:* the 20 nearest calibration states at the same b, over the last block's steps, confidence, commits, EOS and entropy plus prompt length and the admission prior. It returns their mean remaining steps and their block-count pmf.
  - *b = 0 (waiting):* `PromptNeighbors`, i.e. cosine retrieval after centring and removing the top 2 PCs. The best vector is the layer-12 mean over block 0's masked positions from a probe forward; the free fallback is the input-embedding mean.
- **Policy:** predicted SRPT or Gittins (`scheduling/gittins.py`) over resident and waiting requests at every plan, with preemption at block boundaries.
- **Cost:** `scheduling/backend_cost.py`, plan ms = Σ_k f_be(rows with s ≥ k) from measured curves.
- **Result so far (simulation only; held out on the 5845-request evaluation split, Section 10.13):** offline 1.65× / 1.67× vs FCFS (FA4 / flashinfer) with the layer-12 mask prior, 83–84% of the full Oracle gain; 1.47× / 1.48× with the free token-vector prior. Online (Poisson, main table without a guard): mean / P90 1.21 / 1.07× at load 0.95, 1.93 / 2.04× at 1.0. Not yet measured: the real engine (M3, Section 6.6).

---

## 3. Verified Code Facts (`dp-scheduler` @ `54d113a`)

| Topic | Location | Implication |
|---|---|---|
| Requests go straight to the native scheduler | `python/fluxserve/backend/engine/async_llm.py:137` (`self.scheduler.submit([state])`) | There is no Python-side waiting queue, so ordering currently happens only in C++. |
| Native candidate ordering | `flux-scheduler/csrc/scheduler/operations/forward.cpp:399-420` | Requests are sorted by state class (Prefilling=1, Submitted=2, Decoding=3 in non-mixed mode, Retracted=4), then **by the `request_id` string**. The current "FCFS" is **not arrival order** and has to be fixed before it can serve as a baseline. |
| Plan capacity | `forward.cpp:436` | A plan stops at `max_batch_size` ops or when the token budget is used up. When more requests are resident than fit in one plan, the sort order decides who runs. That is the natural place to add preemption. |
| Prefill-first | `forward.cpp:468` | In non-mixed mode, any prefill scheduled in a round skips every decode in that round. New arrivals therefore interrupt decodes, and the cost model has to account for it. |
| Resident slots | `python/fluxserve/backend/execution/runners/llada/flashinfer.py:100` (`_paged_slot`) | Raises `RuntimeError` once more than `max_num_seqs` requests are resident. Native admission must never exceed this limit (to be tested in M0). |
| One plan op = one full block | `runners/llada/flashinfer.py:481` (`_execute_paged_decode`), loop at `:580` | Block boundaries coincide with plan boundaries, so requests can be reordered between plans without leaving any block half-denoised. |
| Host sync on every step already exists | same loop: `.item()` and `torch.any(unfinished)` | Online signals can be copied to the CPU at the same sync point, so no new sync is needed. |
| Results flow back through `ForwardStepResult` | `runners/llada/flashinfer.py` return path → `async_llm.py:_execute_forward_op` | Add a `stats` field here to carry per-block signals to the predictor. |
| Scheduler adapter | `engine/scheduler_adapter.py:PagedSchedulerAdapter`, built in `cli/launch.py:503` with `max_batch_size=max_num_seqs` | The new policy adapter wraps this class. |
| Batch-level backend selector | `python/fluxserve/backend/layers/attention/selector.py` (`AttentionBackendSelector`, `AttentionCostModel.estimate_ms`) | The interface exists but **no runner calls it yet**. It is the hook for per-batch backend dispatch (Section 5.5, level 3). |
| FA4 on sm_120 | `python/fluxserve/backend/layers/attention/fa4.py:71` | Since merging `dev/sm120` (`1caaed2`), sm 9/10/11/12 are allowed. On sm_120 the paged KV is gathered into dense KV before the kernel call, because the sm120 FA4 kernel rejects `page_table` (Section 5.5). |
| Built-in benchmark | `test/benchmark/fluxserve/bench.sh`, `configs/tp1_ep1_mini.sh`, `data/*.jsonl` | evalscope perf, `line_by_line` over GSM8K (1319) and BigCodeBench (1140). Defaults: `--num 1000 --parallel 16 --rates 16`. The mini config uses B=64, τ=0.95, FA4, the paged scheduler and decode CUDA graphs. |
| Upstream prior work | `upstream/dev-dynamic-scheduler` (`f265383`): `block_profile.py`, `metrics/trace.py`, `docs/dynamic-scheduling-fix-plan.md` | The fix-plan lists the native changes that preemption needs (priority updates for active requests, starvation protection, lifecycle fixes). Reuse it. |

---

### 6.4 Planned: fused per-step statistics kernel (proposed 2026-10-08; not started)

**Why.** Every denoising step currently materialises full-vocabulary tensors several times (`decoders/llada/threshold.py:39`):
- the lm_head returns fp32 logits `[rows, 64, 157184]`, which is **1.3 GB at 32 rows**;
- `argmax` reads them;
- `softmax` reads them and writes a probability tensor of the same size;
- `gather` then picks the confidence of the chosen token.

The decode tracer repeats the softmax for P(EOS) and entropy. The scheduler, however, needs only four scalars per masked position: token id, confidence, P(EOS) and entropy. These feed the threshold rule and the predictor features of Sections 10.6–10.7.

**What.** One kernel that reads each position's logits once and keeps online-softmax accumulators:
- the running max and argmax, giving the token and confidence = exp(max − lse);
- Σ exp(l − m), giving the logsumexp;
- Σ exp(l − m)·l, giving entropy = lse − Σ p·l;
- the EOS logits, giving P(EOS).

Its output is `[rows, 64, 4]`. A further step is to fuse this into the lm_head GEMM epilogue, as Liger's fused linear cross-entropy does, so the logits are never written. That step is harder but saves more.

**Expected gain (estimate, not measured).** At 32 rows, the current path makes about 5 passes over 1.3 GB, roughly 3–4 ms of a 44 ms step at ~1.8 TB/s, i.e. 7–8%. A fused kernel needs one pass over bf16 logits (~0.4 ms). It also makes the online features, entropy included, essentially free, which removes the reason `ENTROPY_FEATURES` is not the default (Section 10.7).

**Before starting:**
1. Profile one decode step at 1 / 16 / 32 rows to measure the share of argmax, softmax and gather.
2. Check whether the decoder runs inside the decode CUDA graph.
3. Require **bitwise-equal commit decisions** against the fp32 softmax path. Confidence near τ = 0.95 decides commits, so a numerical difference changes trajectories. Test this position by position on recorded logits.

It is independent of scheduling: it shortens each step, scheduling shortens queueing, and the gains add up. Candidate tooling: the knitter kernel-search harness.

**Note of 2026-10-13 (the user asked whether calibration, a kernel and int8 would solve the decoder's softmax, and what else a kernel could take over). Nothing below is measured except where a job or a trace is named.**

- *What a forward does with the vocabulary today* (code reading: `models/llada2.py::_get_logits`, `decoders/llada/threshold.py`). Inside the decode graph: the head `hidden [rows × 64, 2048] × lm_head [157184, 2048]` in bf16 (0.64 GB written at 32 rows), then `.float()` (1.29 GB written). Outside the graph: `argmax` over the fp32 logits, `softmax` to a second 1.29 GB tensor, `gather` of the chosen token's probability. The only measured reference is the block statistics: a float32 softmax path of the same kind took 12.7 ms per step at 32 rows and the one-pass kernel that replaced it 0.68 ms (Section 10.16). Scaled by memory traffic, the decoder's reads are about 5–6 ms and the cast about 2.5 ms of a 44–50 ms forward of 32 rows (estimate).
- *How much of it is needed* (calibration traces `m1/m1b_3582524`, FA4, 614 requests, 143,896 row-forwards): a row has on average **30.3 of 64 positions masked (47.4%)** when it runs a forward; 2.7% of the row-forwards have no mask at all (the KV refresh); a forward with masks commits 1.64 tokens on average, and **82.8% of them commit exactly one token**.
- *A kernel, yes; int8, no.* The cost is memory traffic, and one pass over the bf16 logits that keeps the running maximum, its index and Σ exp(l − max), for masked positions only, removes most of it; the cast can go as well. Quantizing the logits saves nothing (they exist by then, and the conversion is one more pass). Int8 could only help the head's product, which is a different cost; cuBLAS has no int8 product, so it needs a tensor-core kernel of its own; and its error is not harmless here: with a logit error of 0.1–0.3 the confidence moves by about 0.01, and since most forwards commit the single most confident position, the order of the positions' confidences decides the trajectory. Calibration fixes scales, not that sensitivity; outputs would stop being comparable with the existing runs and quality would have to be shown again.
- *Keeping the decisions.* A one-pass sum differs from `torch.softmax` in the last bits (≈ 1e-7). Positions whose confidence is that close to a decision (the threshold, or the best position minus 1e-5) can be computed again the old way, a handful of rows; requirement 3 above stands and is tested position by position on recorded logits.
- *Other work a kernel, or the graph, could take over*, in the order of the expected gain: (1) the decode step as one kernel (token, confidence, commit, block finished, and the statistics, which today are a second pass); (2) the inputs of a forward and that kernel inside the decode graph: with the plan state on the device (Section 10.26) the graph can read tokens, block starts and page-table rows by KV slot and write the result back, which leaves the host one index copy, one launch and one read per forward instead of about 65 small operations; (3) the head for masked positions only (about half the product; the graph needs static shapes, so buckets by the number of masked positions, which the host can read with the finished flags of the previous forward); (4) FA4's page-table gather, whose cost grows with `max_model_len` (2.3e-5 ms per row × token, measured at 1 and 16 rows, Section 10.3; extrapolated: about 1.9 ms per forward of 32 rows at 2560), trimmed to the pages in use. Already kernels: MoE, RMSNorm, RoPE and activation (`flux-kernel`), attention (FA4), the block statistics (Triton).
- *Built on 2026-10-13 at the user's request: Section 10.28* (items (1) and the logits' dtype; one Triton source, compiled for sm_120 and sm_90).
- *Measurement queued*: `m3/qtest/head_profile2.py` at the end of job 3594567 (first planned as `head_profile.py` with job 3594520, which was replaced) (step 1 of "before starting": head product, cast, argmax, softmax, gather and `batch_decode` at 1 / 8 / 16 / 32 rows, and the existing one-pass kernel at 100% / 47% / 10% masked positions on fp32 and bf16 logits; synthetic tensors of the serving sizes). Decide on (1) and (3) from it.

### 6.5 Idea (next to discuss; preferred over step-level scheduling, D10): reuse a block's last step

Recorded 2026-10-08 from a discussion with the user; nothing is implemented.

**Observation.** The last forward of every block is the KV refresh (`masks == 0`). It recomputes the finished block's KV and produces no new token. Under block-level causal attention, block b's computation does not depend on block b+1. One forward can therefore do *block b's refresh and block b+1's first denoising step* (q_len 128 per row instead of 64): each layer's KV for block b is the same as in a separate refresh, and block b+1 sees the refreshed KV. The difference is numerical only. This equivalence is argued from the attention structure and has not been verified in the code.

**Why it matters, in increasing order:**
1. **One forward saved per block**: about 3% of forwards at a mean of 37 steps per block, more for short last blocks.
2. **Better information at the decision point.** After the fused forward the scheduler sits at a block boundary *with the next block's first-step signals in hand*. That is the signal with AUC 0.96 for "this block is the last" (Section 10.2), against 0.77 for what is available at a boundary today (Section 10.5). It should also sharpen next-block step prediction, which is what grouping lacks (Section 10.7).
3. **Step-level scheduling.** In-block positions are recomputed every step (to verify), and only earlier blocks are cached. If so, pausing a row between steps costs only its 64 token ids and mask state. That allows step-level preemption and step-level continuous batching: a freed row is refilled immediately, which attacks the 41% row utilisation (Section 10.4) directly and makes grouping unnecessary.

**Costs and risks:**
- Mixed q_len in one forward (128 for refresh + next block, 64 mid-block) needs varlen attention and new CUDA-graph buckets; the flashinfer decode graph is gated to `q_len == 64` today.
- Must confirm in the code:
  - that in-block KV is recomputed each step;
  - where the refresh writes KV pages;
  - what per-row state a paused row needs (e.g. editing `row_state`).
- Changing batch shape can flip commit decisions near τ, so outputs must be compared with the current path.

**Proposed validation before any engine work:**
- a step-level variant of `tools/sched/sim_policies.py` (refill at every step, measured forward curve);
- an offline test of the first-step-of-next-block signal on the existing traces.

### 6.6 M3 plan (2026-10-09)

**Decisions.** First version uses the **token-vector admission prior** (input-embedding mean of the prompt tokens, 2 PCs removed; held-out offline 1.47–1.48×, Section 10.13): it is free at admission and needs no probe forward. The mask-vector prior (1.65–1.67×, needs a probe forward and partial-block keep) is a later version. Policy: predicted SRPT without a guard (main table, A) and with DWS's aging ×0.9 per 30 s (comparison row, B); FCFS in true arrival order as the baseline (D9). Grouping is dropped (Section 10.11). Deployment backend: FA4 (Section 10.9), flashinfer as a check.

**What the code allows** (Section 10.10): a resident request that is not picked keeps its KV pages natively; a paused row needs nothing beyond its KV and `input_ids + output_ids`, because plans are whole blocks. So block-boundary preemption needs no runner change, only *control over which residents a plan takes*.

**Steps**, each with its own check. Steps 1–2 are the harness; step 3 is the first real-engine scheduling result.

1. **Harness and true FCFS (no policy yet).**
   - Native: `arrival_seq` in `RequestSpec`; sort key `(class, priority, arrival_seq, id)` (`flux-scheduler/csrc/scheduler/operations/forward.cpp:399`). Today the order within a class is by `request_id` string, i.e. random.
   - Online client: extend `tools/sched/calib_client.py` (or a new `online_client.py`) to Poisson arrivals at a given rate over `data/eval_all.jsonl`, recording arrival, first-output and finish times and output tokens (tokenizer count; the server does not fill `usage`). Report mean / P50 / P90 / P99 of E2E latency, TTFB, per-token latency.
   - Measure the real capacity (req/s) and the FCFS latency curve at loads 0.9 / 0.95 / 1.0 with `max_num_seqs` 32; compare with `sim_online.py` (capacity 1.99 req/s FA4) to calibrate the simulator (host overhead, prefill-first).
   - **Resolve the resident-limit question**: what keeps resident ≤ `max_num_seqs` (the native scheduler has no count limit; `_paged_slot` raises above it)? Test > `max_num_seqs` concurrent requests and read the scheduler path. Online arrivals will exceed 32 at loads ≥ 0.95.
2. **Plumbing for preemption.**
   - Decouple the plan width **B_f** (`max_batch_size`, 32) from the resident slots **R** (`max_num_seqs`): new `--max-forward-batch`; `cli/launch.py:504` passes `max_batch_size=max_num_seqs` today. The FA4 graph check `max(sizes) >= max_num_seqs` (`runners/llada/fa4.py:101`) must become `>= B_f` so R = 64 does not need B = 64 graph capture (which OOMs). Check `PagedKVCache(batch_size=max_num_seqs)` and the dummy-page reserve for R = 64.
   - Python admission: `PolicySchedulerAdapter` keeps a waiting queue and submits to the native scheduler only while resident < R (no `_paged_slot` error).
   - Native `ForwardEvent::UpdatePriority{request_id, priority}` (double, lower first) for any live request; used in the sort key.
   - Prefill-first (`forward.cpp:468`): in non-mixed mode a plan with a prefill skips all decodes. Measure its cost in step 1; if large, try `enable_mixed_prefill_decode` (decodes first; the runner already handles prefill rows then decode rows in one op) or batch admissions.
   - **Simulator first:** add `--resident R` to `sim_online.py` (resident ≤ R, waiting requests are admitted by priority, residents preempted within R) to predict R = 32 / 48 / 64. R = 32 = B_f means non-preemptive admission-time SRPT only.
3. **Runtime predictor and policy.**
   - Block statistics at runtime: the per-step stats of `metrics/decode_trace.py::on_logits` (confidence mean/min over masked positions, P(EOS) max and sum, entropy mean/max, commits) accumulated per row on the GPU and copied once per plan; returned in `ForwardStepResult.stats` from `_execute_paged_decode` (FA4 and flashinfer runners). This is a second full-vocab softmax per step; measure the overhead (the fused kernel of Section 6.4 removes it later).
   - Token vector at admission: mean of `model.word_embeddings` rows of the prompt token ids, computed on the GPU in the executor (one `index_select` + mean, 2048 floats to the CPU). Equal to layer 0 of the per-layer traces (cosine 1.00000, Section 10.8).
   - Policy profile: `tools/sched/build_profile.py` writes the calibration retrieval base and kNN tables from `m1l_3582917` (traces + `layers_*.npz` layer 0) to one file; `--policy-profile PATH` loads it into `NeighborModel` + `PromptNeighbors(n_pc=2)`.
   - `PolicySchedulerAdapter(PagedSchedulerAdapter)`: per-request `RequestState` (steps, block features, prompt tokens, vector); before each plan computes the priority (expected remaining steps; DWS aging optional) for resident and waiting requests, sends `UpdatePriority`, admits the best waiting ones. CPU cost target < 1 ms per plan.
   - CLI: `--request-policy {fcfs,srpt,gittins} --policy-profile PATH --policy-aging RATE/PERIOD --max-forward-batch B_f`.
4. **Evaluation.** Online on the evaluation split, FA4: FCFS vs A vs B at loads 0.9 / 0.95 / 1.0 (relative to the measured capacity), 3 seeds; then flashinfer. Compare with `sim_online.py` held-out predictions for the same R and prior. Correctness: GSM8K accuracy unchanged; output differences from batch composition quantified.

**Risks.** Prefill-first may eat the gain under Poisson arrivals; R > 32 memory on FA4; stats collection overhead per step; TP determinism of the new sort key (keep `id` as the last tie-break).

### 6.7 Next implementation (written 2026-10-12 for a fresh session)

Order proposed by Claude at the user's request; the user may reorder. Each item names its reference (rule 1 of `CLAUDE.md`); where the survey is still owed, it comes before any code.

**State on 2026-10-13.** Step 0: job 3593581 is written up (Sections 10.23 and 10.25); job 3594296 was cancelled in favour of item 3 (Section 10.27 says what of it is still to run). **Item 3 was moved forward by the user on 2026-10-13: loads relative to the new capacity, FCFS and A on the new engine (Section 10.27). At 01:25 the user put the decode-step kernel first: it is built and CPU-tested (Section 10.28), and the re-based runs use it if job 3594567 verifies it.** Item 1: steps 2 and 3 are done on the CPU (Section 10.26; the candidates "device-resident plan state", "page tables" and the two per-forward reads; the profile of step 1 comes with the old-loop capacity job of Section 10.27 and, for the new loop, with job 3594567); the GPU part of step 3 is in job 3594567, pending; the scenario runs are those of Section 10.27. The question asked on 2026-10-13, whether the decoder's pass over the vocabulary can be made cheaper by a kernel or by int8, is answered in Section 6.4 (note of that day); its measurement rides with job 3594567, and the kernel is built (Section 10.28).

**State on 2026-10-13, 09:10 (after job 3594567).** Item 1 is measured: outputs identical one request at a time at T = 1 and 16; FCFS capacity 2.554 / 2.547 req/s against 2.031 block-synchronous; a plan costs 1.8 ms of host time, so step 4 (refill inside a round) is not needed and is dropped. The kernel is verified (Section 10.28): 2.84–2.87 req/s. Item 3: C = 2.870 req/s at T = 2 with the kernel; FCFS and A on the six schedules are running (job 3594643); the simulator's predictions for them are written down (Section 10.27). Item 4 and the first baseline of item 2 (SJF at admission) are queued as job 3595039, together with the checks of the head for masked positions only (Section 10.30). Next for the queue: B and the Oracle on the same schedules (`submit_next.sh <run> std`), then the remaining baselines of item 2, seeds, flashinfer. What is left of the engine's host time is small: per forward of 32 rows the device waits about 2.2 ms of 46.4 for the host (Section 10.26), and the head for masked positions could save at most 1.6 ms (Section 10.30).

**State on 2026-10-13, 16:30 (after jobs 3594643 and 3595039).** Item 3: FCFS and A are measured on the engine under test (Section 10.27, "Result": mean 1.67 / 1.49 / 1.32× in the bursty schedules). Item 4 at R = 64 and the first baseline of item 2 are measured (Section 10.27, "Result 2": A with the mask vector 1.72 / 1.58 / 1.39×, SJF at admission 1.59 / 1.42 / 1.23×). The head for masked positions is exact and worth 3% of the capacity (Section 10.30); it is not part of the engine under test. The P99 guard asked for by the user on 2026-10-13 is built (Section 10.32) and what it reads is checked on engine logs. **Open on the GPU, all in job 3596096, which cannot start because the partition was closed to the user's group at about 14:23:** R = 1024 without and with the mask vector, the guard at c = 1 and 2, B, the Oracle. After that: the remaining baselines of item 2, seeds, flashinfer.

**Step 0, no new code: read the two jobs that were running at handoff.**
- Job 3593581 (**done**): FCFS with upstream mixed batches (three scenarios) → Section 10.23; FCFS at T = 32 on BurstGPT W1 0.9 and W2 0.5 → Section 10.25. In `/scratch/11683/mwang26/fluxsched/m3/bursty_engine`: `python report2.py run_3591748 run_3593009 run_3593581`; in `m3/qtest`: `python compare.py run_3593581` (conda Python, `status.md` Section 6).
- Job 3594296 (**cancelled on 2026-10-13 before it started; Section 10.27 has the command for its capacity part**): capacity at T = 16 (with the loop profile), 8, 4, 2, 1; T = 1 one request at a time; FCFS / A / B / Oracle at T = 16 on the three scenarios → Section 10.25, `result.md`. In `m3/qtest`: `python compare.py run_3594296 run_3593581` (second argument: the run that holds the block-synchronous texts); `python report_prof.py run_3594296 prof_q16l2.jsonl=fa4_b64_r64_f32_native_dwp_q16l2_prof prof_q1l2.jsonl=fa4_b64_r64_f32_native_dwp_q1l2_prof` (where the time of a plan goes). Compare the scenarios with job 3591748 and with the simulator's predictions in `status.md` Section 5c.

**Item 1. Step-level refill by short rounds (engine).**

- *Reference:* `dev_note.md` Section 1. SGLang's FDFO ([#27551](https://github.com/sgl-project/sglang/pull/27551)) makes every forward a scheduler round; that is `--decode-plan-forwards 1` here, already implemented. What keeps short rounds from paying is host time per round, which SGLang removes in [#33047](https://github.com/sgl-project/sglang/pull/33047) (no device-to-host syncs, one batched op instead of one per row), [#27877](https://github.com/sgl-project/sglang/pull/27877) (slots and block KV kept in place) and [#40756](https://github.com/sgl-project/sglang/pull/40756) (block tokens stay on the device in a per-slot buffer). dInfer ([arXiv 2510.08666](https://arxiv.org/abs/2510.08666)) cuts host latency between iterations by loop unrolling.
- *Target* (simulator at the fitted costs, `replay_steps2/`, refill re-ranked every 16 forwards against plans of 16): capacity +2.6% (2.61 → 2.68 req/s), mean latency −8 to −9% (A: BurstGPT W2 52.0 → 47.5 s, W1 0.9 11.8 → 10.8 s, Azure code 14.1 → 13.0 s), TTFB P90 3.0–3.6 → 1.9–2.6 s where no queue builds (W1 0.9, Azure code). Most of it comes from handling arrivals and results at every forward, not from the last idle row (31.0 of 32 are live at T = 16). **The ceiling is small; stop when the measured gain is reached or clearly out of reach.**
- *Known costs* (Section 10.25): ≈ 44 ms per forward of 32 rows, ≈ 4.75 ms host time per forward, ≈ 24 ms per plan. At T = 1 that is ≈ 73 ms per forward against 50 ms at T = 16 (estimate; the old-loop capacity job of Section 10.27 measures it).
- *Steps.*
  1. From `report_prof.py`: split the per-plan cost into setup, finish and "outside the loop", and the per-forward cost into model + decode, check and bookkeeping. Act on the largest shares only.
  2. Candidates, with where they are in the code:
     - **Device-resident plan state** (as SGLang's `dllm_block_tokens_buf`): one token array per KV slot that lives as long as the KV cache, instead of `torch.full` plus one host-to-device copy of `input_ids + output_ids` per row and plan (`plan_decode.py`, setup) and instead of moving every paused block to the host and back (`RequestState.partial_block`). A row is written when its request takes the slot and reset when the slot is released (`_release_paged_slot`); for an unfinished request the array equals `input_ids + output_ids` plus the paused block, so nothing else changes. Only finished blocks are read back.
     - **Page tables**: `PagedKVCache.set_page_tables` writes one row per request and plan (`managers/kvcache/paged.py`); write only rows whose page list changed, in one op.
     - **Results**: no `ForwardStepResult` work for rows without a finished block or a changed reserve.
     - **Per forward**: `_decode_selected_batch` clones the selected rows (`select_seqs`), gathers the block twice and writes it back; with device-resident state these can become in-place block updates. A fused decode step inside the CUDA graph exists upstream for `joint_threshold` and `levenshtein` (`graph_fused_step`) but not for the `threshold` decoder used here, and it hides the logits that the block statistics need (Section 6.4).
  3. Tests: the existing `test_plan_decode*.py` must pass unchanged (outputs and per-block steps independent of T); add slot reuse after finish and after abort. GPU: one request at a time identical to the block-synchronous texts at T = 1 and 16; capacity at T = 1, 2, 4, 16; then FCFS and A at the best T on the three scenarios (`m3/quantum_test.sbatch`).
  4. **Only if rounds of several forwards stay better than T = 1–2** after that: refill inside a round with standby rows (`dev_note.md` Section 1.5, option 3; no precedent found, ≈ 3% ceiling).
- *Not in this item:* overlap scheduling (#40756 in full: 21 files in SGLang), token-budget admission (BlockServe).

**Item 2. The reference paper's method as a baseline (scheduler).** DWS is non-preemptive SJF at admission with aging, driven by a trained predictor. Needed to state what block-boundary preemption and the train-free predictor each give.
- Survey done on 2026-10-13: `dev_note.md` Section 3 (DWS's code is not released; SJF at admission is a per-request priority in SGLang and vLLM; TRAIL, arXiv 2410.01035, is the closest related work and was missing from our documents). The original list: SJF and priority admission in SGLang (`--schedule-policy`) and vLLM; MLFQ in FastServe ([arXiv 2305.05920](https://arxiv.org/abs/2305.05920)).
- Then: `--request-policy sjf` = priority fixed at admission, no preemption (R = B_f), DWS aging; run with (a) our admission prior (`PromptNeighbors`, train-free), (b) the true totals (Oracle SJF; DWS reports 84–94% of its gain), (c) DWS's predictor if it is available or reproducible on a split that is neither calibration nor evaluation. Simulator first (`sim_online.py --resident 32` already is admission-time SRPT without preemption), then the engine.
- State on 2026-10-13: simulator previews on the provisional schedules are in Section 10.27 (SJF at admission: preemption adds 2–9% of the mean; MLFQ and LAS: within 0.96–1.11× of FCFS on the mean, because attained service says nothing about the remaining work here). On the engine SJF at admission needs no policy (R = B_f) and the MLFQ is `--request-policy mlfq` (`dev_note.md` Section 3.6). The engine runs follow the FCFS / A job of Section 10.27 and are not submitted.

**Item 3. Re-based evaluation (experiments, not code).** The scenario names are relative to 1.85 req/s; the engine now does 2.05 (flag) and 2.56 (T = 16). With the faster engine little queue is left in two of the three scenarios (simulator: A = FCFS in BurstGPT W1 0.9), so policies must be compared at loads relative to the new capacity: Poisson 0.9 / 0.95 / 1.0 and the bursty traces rescaled, FCFS + flag as the baseline, three seeds, then flashinfer.

**Item 4. Predictor, still train-free.** (State on 2026-10-13: survey `dev_note.md` Section 4, simulator preview Section 10.27, engine built and CPU-tested Section 10.29; GPU runs not submitted.) A reaches 61–79% of the Oracle's gain. With plans of T forwards the layer-12 mask vector of a request is available after its own first forward, without a probe; the simulator gives −3% mean at R = 64 and −10 to −14% at R = 1024 in the heavy burst (Section 10.24). Also unused so far: the state of a paused block (masks left, forwards spent). Survey first (retrieval-based length prediction in LLM serving), simulator gate before the engine.

---

### 6.8 Plan from 2026-10-13, evening: experiments to run, CPU work meanwhile, outlook

Written at the user's request before a context reset. It replaces the "next" parts of Section 6.7; the short form with the commands is `status.md` Section 0.

**Where the work stands.**
- *Engine (FA4, RTX PRO 6000):* plans of T = 2 forwards with the loop's state on the device (Section 10.26) and the decode step from one read of the logits (Section 10.28): FCFS capacity 2.031 → 2.870 req/s, texts identical one request at a time. The head for masked positions only is exact and adds 3% (Section 10.30); it is not part of the engine under test.
- *Scheduler, measured on that engine at loads relative to its capacity (Section 10.27):* FCFS / policy in the mean, BurstGPT W2 / W1 / Azure code: SJF at admission with our estimate 1.59 / 1.42 / 1.23; A 1.67 / 1.49 / 1.32; A with the mask vector 1.72 / 1.58 / 1.39. Poisson arrivals at 0.9–1.0 of the capacity: 0.97–1.18. No policy costs throughput; GSM8K accuracy is unchanged. A's P99 is 0.41–0.67× of FCFS's.
- *The P99 guard (Section 10.32):* built and CPU-tested; simulator: P99 0.79–0.90× of FCFS's for 1.11–1.47× of the mean; what it reads is verified on engine logs; **not run on a GPU**.
- *Simulator:* on 24 engine cells, 12 of them predicted before they ran, mean within −2 to +6%, P99 within −3 to +17%, ratios to FCFS within 0.03 (mean) and 0.04 (P99) in the bursty schedules.
- *Blocked:* the GPU partition `rtx-small` was closed to the user's group on 2026-10-13 between 13:37 and 14:23 (`allocation failure: User's group not permitted to use this partition`, both accounts). The user knows and decided to pause ("没事了", 17:20). Job 3596096 stays in the queue and starts by itself if the access returns. Still closed on 2026-10-14 at 13:40. Part B items 1–5 were done that day and V3 was built on the engine (commit `0b36b9a`); the user then paused the work.

**A. Experiments on the GPU, in this order** (each lane is one GPU for the six schedules, about 3 h 15 min; one job holds two lanes per set; a GPU node-hour has cost about 3 SUs, 634 SUs were left on 2026-10-13). Simulator expectations are for request order 0 with the cost model fitted to job 3594643 and were written before any of these runs.

| # | experiment | question | how | simulator expects (W2 / W1 / Azure code / Poisson 1.0) |
|---|---|---|---|---|
| E1 | **The guard at c = 1, R = 64; B; Oracle** (job 3596096, sets `guard` lane 0 and `std`) | Does Boost with γ from the queue hold the P99 near FCFS's on the engine, and at what cost in the mean and in the time to the first block? What does DWS's aging give on the same runs? Which share of the Oracle's gain does A reach on this engine? | submitted; if the job is gone: `bash m3/rebase/submit_next3.sh m3/qtest/run_3594643 15:00:00 bigR guard std guardR64` | guard: mean 112.6 / 20.3 / 15.7 / 12.3 s, P99 474 / 105 / 82 / 55 s (FCFS 426 / 83 / 67 / 48); B: 110.9 / 18.0 / 14.9 / 11.7 s, P99 504 / 148 / 98 / 71; Oracle: 63.8 / 14.7 / 13.2 / 11.2 s |
| E2 | **R = 1024 without and with the mask vector; with the vector and the guard** (same job, set `bigR`, set `guard` lane 1) | Does a large resident set pay on the new engine once the estimate is refreshed by the first step (it did not on the old engine, Section 10.22)? Is the full configuration better than A in the mean and in the P99 at once? | same job | A: 93.1 / 17.0 / 14.7 / 11.8 s; with the vector: 78.1 / 15.6 / 13.8 / 11.5 s; with the vector and the guard: 91.5 / 18.7 / 14.6 / 11.9 s, P99 465 / 109 / 81 / 56 |
| E3 | **The guard at c = 2; the guard with the mask vector at R = 64** (same job, set `guardR64`) | The trade between c = 1 and 2 on the engine; the vector's gain under the guard at the standard R | same job | c = 2: 127.8 / 22.7 / 16.9 / 12.8 s, P99 443 / 92 / 73 / 52; vector + c = 1: 109.9 / 19.2 / 14.9 / 11.9 s, P99 470 / 107 / 81 / 56 |
| E4 | **The reference paper's scheduler and the baselines that predict nothing** (`base1`: SJF at admission with aging, Oracle SJF at admission; `base2` lane 1: MLFQ) | The complete baseline row set of the main table: DWS's discipline with its aging and our estimate; what a perfect estimate gives without preemption; MLFQ | `bash m3/rebase/submit_next.sh m3/qtest/run_3594643 base1`, then `base2` (its lane 0 repeats the Oracle of E1) | SJF + aging 114.8 / 18.9 / 15.9 / 12.3 s; Oracle SJF 66.4 / 15.4 / 14.0 / 11.5 s; MLFQ within 0.96–1.11× of FCFS (preview at provisional costs) |
| E5 | **Request-order seeds on the engine** (orders 1–5 for FCFS, A and the guard, at least the three bursty schedules) | Error bars: the simulator says the ratio of the mean moves by 0.02–0.06 with the order and that order 0 is a mild draw for W1's P99 | **Prepared 2026-10-14** (part B item 5): `bash m3/rebase/submit_next4.sh m3/qtest/run_3594643 <time> seeds:fcfs,a,guard:1-5` (15 runs of about 2 h 15 min; one server per run; `report_rebase4.py`, `sim_vs_engine2.py`) | FCFS / A 1.64 ± 0.03, 1.53 ± 0.06, 1.31 ± 0.02; guard, worst P99 0.80 ± 0.01; V3 (`guardfb`, CPU job 3600081) FCFS / V3 1.46 ± 0.02, 1.29 ± 0.02, 1.26 ± 0.01, P99 ratio 0.91 ± 0.01, 0.79 ± 0.02, 0.82 ± 0.02 |
| E6 | **flashinfer** (`fi`: plans of T, the kernel and the masked head on the second backend; 1 h 45 min) | The engine changes on the other backend (never run on a GPU there); then the policies on it | `bash m3/rebase/submit_next.sh m3/qtest/run_3594643 fi` | none (no cost curve for flashinfer with plans) |
| E7 | **Re-basing with `--decode-head-masked`** | +3% capacity for the final numbers | capacity run → `rebase_scenarios.py --capacity C` → FCFS and A again; only if the user wants the option in the engine under test | — |
| E8 | **Old loop: capacity and profile at T = 1–8** (Section 10.27 has the command) | The engine ablation of a paper (what the device-resident loop is worth per plan length) | low priority | — |
| E9 | **V3: the guard at c = 1 with first block first in the guard's order, R = 64; the same with the mask vector** (added 2026-10-14; set `guardfb`, tree `src_q11`; Section 10.35) | Does serving first blocks first among the residents, with admission in the guard's order, cut the guard's time to the first block on the engine at the same mean and P99? | `bash m3/rebase/submit_next4.sh m3/qtest/run_3594643 <time> guardfb` (about 3.2 h per GPU; combines with other sets); read against E1's c = 1 lane | mean 112.5 / 20.1 / 15.5 / 12.2 s, P99 472 / 107 / 84 / 56 s, **TTFB P90 358 / 14.8 / 6.6 / 1.9 s** (c = 1 alone: 361 / 25.1 / 17.0 / 7.3); with the vector 111.6 / 19.7 / 15.2 / 12.0 s, P99 472 / 106 / 81 / 56, TTFB P90 357 / 13.2 / 6.0 / 1.9. Over six request orders (Section 10.35, "Request orders") V3's TTFB P90 is 0.59–0.92× of c = 1's in W1 (order 0 the lowest), 0.38–0.59× in Azure code, and 1.9 s in Poisson 1.0 in every order; the mean and the P99 never move |

Not designed yet and needing the user's word: a **trained length predictor as a baseline** (DWS trains MiniLM; rule 2 forbids training for our method, not for a baseline; first step would be its rank correlation offline and a simulator row); a **second model** (Nemotron-3B, M5) or a **second GPU type** (`h100` is open to the user; every number above is for the PRO 6000 and would need a calibration job of about 3 h); **M4** (RPS sweep, routing between an FA4 and a flashinfer GPU); the growing prior on the engine (`--policy-prior grow`, needs a server per scenario).

**Reading rule for E1–E3, written before the runs (proposed by Claude; the user may change it).** Compare each lane with the simulator rows above and with Section 10.32's tables by `report_rebase3.py` and `sim_vs_engine.py`. The guard at c = 1 is kept as the default if its P99 on the engine is at least 0.7× of FCFS's in every schedule with a queue and its mean stays above B's or within 5% of it at a better worst-case P99; if not, report the frontier over c with B on it and do not claim a default. The `boost` lines of the policy logs must show γ between about 0.002 and 0.1 /s as reconstructed in Section 10.32; a γ outside that range means the engine's W is not the simulator's. **Kept unchanged by the user on 2026-10-14** ("同意不改规则"), after the simulator preview of Section 10.33. In that preview c = 1's geometric mean of the mean ratios is 5.9% below B's, so if the engine agrees, the frontier is reported and no default is claimed.

**Reading rule for E9, written on 2026-10-14 before any run (proposed by Claude; the user may change it).** Compare each V3 lane with E1's c = 1 lane: same schedules, same request order. V3 replaces the plain guard in the configuration we report if all three hold:
1. its TTFB P90 is at most 0.75× of c = 1's in Azure code, and nowhere above 1.1× of c = 1's. Over six request orders the simulator puts Azure code at 0.38–0.59×, and V3 never raised the TTFB P90 in 36 schedule–order pairs. In the bursty schedules the simulator's TTFB P90 was within −2 to +10% of the engine's (Section 10.35, "Limits");
2. its P99 ratio to FCFS is within 0.04 of c = 1's in each of the four schedules with a queue (0.04 is the simulator's error on the ratio, Section 10.27);
3. the geometric mean of its mean ratios over those four schedules is within 3% of c = 1's.

Otherwise both are reported and V3 stays an option. BurstGPT W1 and Poisson 1.0 are reported against the simulator's spread over orders but are not conditions, because their ratio depends on the draw (W1 0.59–0.92×, Poisson 1.0 0.23–0.83×). W2 is not a condition either: there the time to the first block is the wait for admission, which V3 does not change (361 → 358 s).
*Revised on 2026-10-14, before any engine run, after the simulator's spread over request orders (CPU job 3600081).* The first version of condition 1 asked for 0.75× in W1, Azure code and Poisson 1.0. Order 0, which the engine runs, turned out to be V3's best draw in W1 (0.59× against 0.85–0.92× in the other orders), so W1 would have tested the draw more than the mechanism.

**B. Work that needs no GPU** (in the order of its use for the open claims):
1. *The guard on more arrivals in the simulator.* Every guard number comes from four schedules (two BurstGPT windows, one Azure code window, Poisson). Other BurstGPT and Azure windows and loads would show whether one constant c holds the P99 as evenly there. **Done 2026-10-14 (Section 10.33, CPU job 3598403).** 30 schedules, 16 of them with a tail problem. At c = 1 the P99 is 0.79 / 0.83 / 0.98× of FCFS's (worst / median / best) for a geometric mean of 1.245× of the mean. As one setting, γ = c / W is 5–7% ahead of a fixed γ at the same worst P99. In the geometric mean c = 1 is 5.9% below B's mean ratio.
2. *The simulator reads W at every plan, the engine once per second.* Add the engine's refresh period to `simulate_steps` and confirm that the tables do not move (expected: W changes by seconds, not by milliseconds). **Done 2026-10-14 (Section 10.34, CPU job 3598448).** On 34 schedules, reading W once per second changes the mean by at most 0.8% and the P99 by at most 1.5%. The worst and median P99 ratios and the geometric mean of the mean ratios stay the same.
3. *The price of the guard is the time to the first block* (TTFB P90 2.7 → 25 s in BurstGPT W1 at c = 1). A variant that serves a new request's first block before the guard orders the rest (`--policy-first-block` exists for A) is the obvious candidate; survey first (rule 1), then the simulator. **Done 2026-10-14 in the simulator (Section 10.35; `dev_note.md` Section 7; CPU jobs 3598478, 3598484).**
   - First block first in arrival order (V1) and UniBoost-style bounded boosts (V2, the same as V1 here) admit in arrival order: 10% of the mean is lost, and the TTFB falls only from 0.65 to 0.54 of FCFS's.
   - First block first among the residents, with admission in the guard's order (V3), halves the TTFB P90 (median 0.65 → 0.34 of FCFS's) at the same mean and P99 over the 18 tail schedules in request order 0. With the mask vector it meets the three thresholds; with the token prior it misses the TTFB one by 0.016.
   - Over six request orders on the engine's schedules (CPU job 3600081), the mean and the P99 never move. The cut in the TTFB P90 depends on how much of it is the wait behind older residents rather than for admission: Azure code 0.38–0.59× of c = 1's, Poisson 1.0 1.9 s in every order, W1 0.59× in order 0 but 0.85–0.92× in the others, W2 none. Order 0 is V3's best draw there.
   - **Built on the engine 2026-10-14** (user: "同意把V3做进引擎，做完再做B5"; Section 10.35 "On the engine"). `--policy-boost C --policy-first-block`; CPU job 3600061, 957 passed; GPU lanes: E9.
4. *Where A still loses to the Oracle on this engine* (simulator: A reaches 64–78% of the Oracle's gain, with the vector 68–88%): split by block index and by resident / waiting, as Section 10.21 did for the old engine. **Done 2026-10-14 (Section 10.36, CPU job 3598497).** At R = 64 the admission estimate decides the heavy bursts: the true total at admission closes 94–99% of the gap there, the true remaining work after the first block 11–24%. At R = 1024 the later blocks decide (92% of the gap), and A with the mask vector reaches 88% of the Oracle's gain (median), against 83% at R = 64.
5. *Engine seeds (E5) prepared*: a lane variable for the seed tag and the report pattern. **Done 2026-10-14.**
   - *Runs:* the set `seeds:<policies>:<orders>` of `m3/rebase/submit_next4.sh` makes one run per policy and order on the three bursty schedules. Each run is a server of its own with `SEEDS=k TAGSUF=_s<k>`, from the tree its policy was verified with (FCFS and A `src_q5`, the guard `src_q10`, V3 `src_q11`). Runs go to the GPU with fewer hours; `DRY=1` prints the lanes and the hours. The script refuses a time limit that leaves less than 20 minutes over its estimate. `inside_online_v9.sh` and `quantum_test6.sbatch` are used unchanged.
   - *Same requests as the simulator:* the client's request order for seed k equals `synth/<name>s<k>.jsonl` (`rebase_scenarios.py --seed k`), task by task and with the same arrival times, for k = 0–5 on the six schedules.
   - *Checked:* the tag the inside script builds for each planned run, the seed it passes to the client and the tree it uses were evaluated from the dry-run lanes.
   - *Reports:* `m3/qtest/report_rebase4.py` and `sim_vs_engine2.py` read the tags `_fbf` and `_s<k>`. A run in order k is compared with FCFS in order k and with the simulator's row on `<name>s<k>`. A last table gives the spread over the orders, engine and simulator side by side. On jobs 3594643 and 3595039 the output is identical to `report_rebase3.py`'s and `sim_vs_engine.py`'s; a made-up run directory exercised the new tags.
   - *Simulator expectations for V3 in orders 1–5:* CPU job 3600081 (Section 10.35, "Request orders"). FCFS / V3 is 1.46 ± 0.02, 1.29 ± 0.02 and 1.26 ± 0.01 in the mean, with P99 ratios 0.91, 0.79 and 0.82 (W2, W1, Azure code). Against the guard alone the mean and P99 are unchanged in every order, and the TTFB cut depends on the order.
6. *The trained-predictor baseline offline*, if the user wants it.
7. *Writing*: `result.md` Section 0 is the method section in draft; `dev_note.md` holds the related work per mechanism.

**C. Outlook.** Three statements are in reach, and each still lacks one piece of evidence:
1. *A dLLM server should batch by forwards, not by blocks.* Block-synchronous plans leave 14 of 32 rows idle; plans of T forwards with the loop's state on the device and a fused decode step give 1.41× of the capacity with identical outputs. Lacking: the second backend (E6), the per-plan-length ablation (E8).
2. *The serving model's own first denoising step is a free and train-free predictor.* τ 0.33 → 0.62 on the engine at no throughput cost; with block-boundary preemption 1.4–1.7× of FCFS's mean under bursts, 8–12% better than SJF at admission with the same data. Lacking: the Oracle and R = 1024 on this engine (E1, E2), a trained predictor to compare with, seeds (E5).
3. *Aging is Boost with a fixed γ, and γ belongs to the queue.* DWS's multiplicative aging equals γ-Boost at γ = 0.0035 /s; the γ the rule reads off the present queue ranges over a factor of 40 across our schedules, which is why one aging rate protects one workload. Lacking: any engine run of the guard (E1–E3); until then it is a simulator result with a measured error of the simulator.

What could change the picture: the guard's P99 on the engine falling short of the simulator's by more than the measured error (then the estimate under the guard's own order is the place to look; the once-per-second reading of W is ruled out by Section 10.34); R = 1024 giving nothing again (then the mask vector's value stays at 3–6% and the estimate for requests that wait without KV becomes the question, Section 10.29 "Not done"); the access to the PRO 6000 not returning (then the user chooses between `h100` with a new calibration and reporting the guard from the simulator).

### 6.9 Engine work still worth doing (2026-10-15)

Written on 2026-10-15 at the user's request. It keeps what is worth doing from three documents that the user then had removed:
- `optimize.md`, the engine survey of 2026-10-14 (still in git at `df82acc`);
- `op_plan.md`: four directions (masked head, folded KV refresh, prefix cache, guard hysteresis) and three later ideas;
- `GH200_opt.md`, the Hopper tuning plan; its environment facts are in Section 9.

The last two were never committed. When this section was written, nothing in it had run on a GPU. The switches of item 2 were then checked on a GH200 the same day (Section 10.38).

**1. Block length 32 instead of 64: measure first, then the user decides D4.**

Why it is worth measuring:
- LLaDA2.0-mini's model card recommends `block_length=32` and `steps=32`. SGLang (its default for `LLaDA2MoeModelLM`), DWS (B = 32), dInfer and Epoch all run block 32. D4 took 64 because flashinfer's decode graph is gated to `q_len == 64` and upstream's docs use 64; speed and quality were not the reason. FA4 has no such gate.
- M0 (Section 5.5; FA4 with decode graphs at both lengths; B identical GSM8K-style requests, 256 tokens, `ignore_eos`, `max_model_len` 1024):

  | | block 32 | block 64 |
  |---|---|---|
  | B = 1: ms per forward, tok/s | 8.4, 257 | 10.4, 180 |
  | B = 32: ms per forward, tok/s | 19.1, 3516 | 29.1, 2165 |
  | forwards for 256 tokens, B = 1 / B = 32 (derived) | ≈ 119 / 122 | ≈ 137 / 130 |

  Block 32 needs no more forwards per token even though it refreshes twice as often: at block 64 most of the extra positions are computed without being committed. Caveat: identical requests share their experts, which makes the B = 32 forwards cheap, and `ignore_eos` adds easy commits. The real mix was not measured this way.
- FluxServe's announcement blog (GH200, BigCodeBench, concurrency 1–16; block lengths not stated). For LLaDA2.0-mini, FluxServe leads at concurrency 16 (GPU 1290 against 879 tok/s) and SGLang leads at concurrency 1 (371 against 350). SGLang also leads at concurrency 1 for LLaDA2.0-flash (244 / 200) and LLaDA2.1-flash (490 / 394). If SGLang ran its default block 32, this matches M0's B = 1 row.
- Saturation (*estimate*). 32 rows of 32-token blocks are 1024 tokens. A 1024-token forward (16 rows of 64) measured 34.9 ms (job 3594643 curve), so ≈ 36 ms with 32 rows' per-row costs. (The line 7.9 ms + 17.6 µs × token is exact only at 1 and 32 rows and gives 26 ms.) With M0's forwards per token that is +20–35% capacity.

Measurement:
1. Without a GPU: job 3581041 ran block 32 on FA4 as one of its four configurations (614 calibration prompts, batch 1; `m1/calib_3581041/REPORT.md` on Stampede3). Its steps per block, forwards per request and ms per step answer the per-token question on the real mix.
2. One GPU job (≈ 1–2 h), the engine under test at block 32 and at 64:
   - 60 requests one at a time: latency and tokens per forward; texts against a block-32 block-synchronous reference;
   - t = 0 capacity twice at B_f = 32, and at block 32 also B_f = 64 (2048 tokens per forward, today's size);
   - GSM8K accuracy (and HumanEval).

Gate (proposed). Propose block 32 for D4 if, at the same B_f, its capacity is ≥ 10% higher, its latency at concurrency 1 is not worse, and GSM8K is within 1 point. A load-adaptive 32 ↔ 64 is worth considering only if the two curves cross by ≥ 10%; M0 says they do not. It would also be costly: the FA4 decode graph needs page = block, a request would mix block boundaries, and the predictor would need two profiles.

If block 32 is adopted:
- Engine: page 32 (FA4 needs a page that is a multiple of 16 and equal to the block). Flashinfer's graph gate would have to be lifted for E6.
- Everything measured at block 64 is redone: traces of the 614 calibration prompts, the kNN profile, the cost curve and the simulator check, the re-based loads, FCFS and A (all of Section 10.27 is block 64).
- The setting then matches DWS's.
- At block 32 the refresh is a larger share of the work (DWS: 6.7 ± 4.7% of latency at block 32), which reopens item 3(b).

**2. One re-basing for the exact engine changes that are already built.** Put them in the same job as item 1, so the loads are re-based only once.
- `--decode-head-masked`: exact, +3.2% capacity (job 3595039, Section 10.30; Q13).
  - On a GH200 (job 3390035, Section 10.38) it is exact as well and adds 3.9%, but every request is 11% slower one at a time.
  - Check the PRO 6000's latency one at a time before switching it on.
  - A floor on rows (the masked head only for forwards with many rows) would avoid the slowdown; it is not built.
- Engine version 2, part 1 (Section 10.37): `--moe-tuned-configs` (MoE kernel −15–25% expected) and `--fa4-sm120-paged-kv` (up to −1.9 ms per 32-row forward).
  - Neither has run on a PRO 6000. The check is prepared as `m3/engine_v2/gpu_v2.sbatch`.
  - On sm_90 neither applies as built: the MoE table is looked up by device name and only the PRO 6000 files exist, and FA4 already reads the page table there.
  - The table mechanism, tested on a GH200 with SGLang's H200 tables under the GH200's name: bit-exact, +13.4% capacity, unchanged latency one at a time (job 3390035, Section 10.38).
- Forward batch B_f = 64 (exact). The expert weight stream (30.6 GB per forward, 19.2 ms at 1597 GB/s, *analytic*) stays memory-bound up to ≈ 10,000 tokens per forward. So a row costs ≈ 0.51 ms at the margin against 1.38 ms on average (job 3594643): ≈ −30% per row at 64 rows (*estimate*). FA4 ran out of memory capturing 64 rows of 64 in M0; the masked head removes the per-bucket logits and the paged KV removes the gather buffers. R must rise with B_f, because with B_f = R the policy decides only admission.

**3. Cheap exact items, low priority.**
- **(a) Skip the refresh of a request's last block.**
  - The threshold decoder's refresh never changes a token, so texts stay identical.
  - It saves ≈ 0.5% of forwards at block 64; 1–2 days of work.
  - What is needed: a device-side test that the block ends the request (an EOS among the generated positions, or the length limit); `max_new_tokens` per slot goes onto the device.
  - With a prefix cache (item 4), the last page must then stay out of the radix tree.
- **(b) Fold block b's refresh into block b+1's first step:** two rows with the same KV slot in one decode forward.
  - At block 64: −1.7 to −2.1% for a lone request; capacity +0.5% if folds only fill free rows, +1.9% if fold rows may exceed B_f (*estimate*; the refresh is 1/37.7 of the forwards, job 3593581). Not worth it at block 64; reconsider at block 32.
  - Reference implementation: dInfer's `need_cross_block_update` (`python/dinfer/decoding/generate_uniform.py`, Apache-2.0). SGLang's roadmap #39499 lists the item, and nobody has claimed it.
  - What the code already allows: the FA4 graph replay derives the page table, `kv_lens` and the page written per row from `seq_ids` and positions (`fa4_cuda_graph_runner.py:184–186`); every row's K/V is written before attention (`layers/attention/fa4.py:171–175`); `--decode-plan-lookahead 2` already reserves block b+1's page.
  - To watch: block b's statistics must be collected before the folded forward. A 2-row forward changes the GEMM shapes of the one-request identity test, so compare bits first.

**4. Only if shared-prefix workloads enter the evaluation (e.g. a fair comparison with SGLang on few-shot prompts): the block-aligned prefix cache.**
- **What exists.** It is switched off in one line (`cfg.disable_prefix_cache = True`, `engine/scheduler_adapter.py:166`). Matching (`schedulePrefillFirstChunk`, on full pages without the last token), insertion on finish and `NodeRef` locks already exist. In-flight blocks cannot enter the tree, because a block's tokens reach the native scheduler only after its refresh; SGLang's #35270 is open, with its fixes #35470 / #35781 unmerged. `HybridPrefixCache` is not constructed for LLaDA.
- **Hazards.**
  - A literal mask id in a prompt is overwritten by the decoder while the tree keeps the literal id (SGLang #39592's case).
  - Item 3(a) leaves the last page unrefreshed.
  - The reused KV comes from another prefill shape, so its bits are a check.
- **Expected.** ≈ 0 on the current single-turn prompts; +2–6% capacity on 5-shot GSM8K (*estimate*). SGLang #18724's 293 → 412 tok/s was measured at block 32 with 4 running requests on H20-3e.

**5. The target GPUs: Hopper as the core** (user, 2026-10-15: "就是打算支持Hopper，甚至Hopper是核心"; then "主要是要适配H100,GH200,B200和pro6000，也就是sm_90,sm_100和sm_120").
- Targets: sm_90 (H100, GH200; the core), sm_100 (B200) and sm_120 (RTX PRO 6000).
- This reverses the row "GH200-specific tuning" of the table below.
- DeltaAI facts are in Section 9 and the first GH200 results in Section 10.38. Work dir: `/work/nvme/bekz/mwang26/fluxsched_gh200`.
- **(a) The TMA variant of the MoE down GEMM** (SGLang's; `dev_note.md` Section 8.3). Built the same evening. It does nothing unless a down table entry has `USE_TMA`. GPU check: job 3390695 (Section 10.39).
  - Exact, but no gain as SGLang lays it out (job 3390695).
  - The sorted activation, `USE_TMA_B`, the table fallback by architecture and the sm_100 build followed the same night (Section 10.40).
- **(b) MoE tables for the GH200 itself.** The H200 tables under the GH200's name are a stand-in (+13.4%, Section 10.38). SGLang's tuner (`tuning_fused_moe_triton_sep.py`), run on a GH200 for E = 256, N = 512, K = 2048, bf16, would give tables under `NVIDIA_GH200_120GB`, and would decide `USE_TMA` per M.
  - Done 2026-10-16 with our tuner, which also decides `USE_TMA_B` (Section 10.40).
  - With them, `--moe-tuned-configs` gives the GH200 +15.4% capacity against the default tiles (job 3391698), exactly.
- **(c) The masked head** is 11% slower one request at a time on the GH200 (Section 10.38). A floor on rows (item 2) would avoid that.
- **(d) The rest of the dropped plan** (FA4 page 128, host time on Grace): to be surveyed again when it is reached. `GH200_opt.md` was never committed.
- **Open for the user:**
  - whether the GH200 becomes the machine of record for the evaluation (every load, capacity and schedule so far is a PRO 6000 number);
  - whether Hopper also means H100 / H200 (other device names, the same sm_90 kernels).

**Dropped on 2026-10-15, with the reason** (so that the surveys need not be repeated):

| idea | why not |
|---|---|
| live-position packing: committed positions' K/V frozen within a block, live positions packed across requests | lossy, and published with code: FOCUS (arXiv 2601.23278, ICML 2026; Apache-2.0; LMDeploy and SGLang implementations, LLaDA2.0-mini among the models); also SureLock (arXiv 2602.06412) and Epoch's live-position MoE (arXiv 2609.09748) |
| verified speculative pipelining of the next block | exact, but the gain is set by how many tail positions keep their argmax until committed: −4 to −9% per block when a few masks remain (*estimate*); −20% would need ≥ 12 masks guessed right 80% of the time. A second row is not nearly free at low batch (+2.7 ms per added row from 1 to 4 rows, job 3594643). Needs shadow pages, because the speculative row and the denoising row write block b's page in the same forward; helps only when rows are idle. If revisited: trace the per-step argmax of the masked positions and bound the gain offline first |
| load-adaptive block length | item 1 |
| hysteresis for the guard (UniBoost's δ, MemGuard's bins, TRAIL's age limit) | a paused row keeps its KV and tokens on the device, and a retraction cannot occur in a successful run (`engine/async_llm.py:281–286` fails every request on any cache operation), so switches cost nothing here; expected within ±2% |
| in-graph masked head, gather-GEMM (Mosaic), logits-free head | ≤ 0.6% left on the PRO 6000 after the masked head; a custom GEMM changes the bits |
| LLaDA2.2 serving work, multi-GPU EP / DeepEP | needs a second model or M4 (the user's word) |
| GH200-specific tuning (MoE tables per device name, FA4 page 128, host time on Grace) | reinstated by the user the same day: item 5 |

## 7. Experiments

### 7.1 Datasets and splits

All sampling uses a fixed seed (0). The splits are written to jsonl once and never changed. Every file uses the `data/*.jsonl` messages format, so both `bench.sh` and our own tools can read it.

| Dataset | Source | Pool | Calibration | Evaluation | Character |
|---|---|---|---|---|---|
| GSM8K test | repo `data/gsm8k.jsonl` | all 1319 | 100 (random) | 1219 | Medium-length reasoning; has gold answers |
| BigCodeBench | repo `data/bigcodebench.jsonl` | all 1140 | 114 (10%) | 1026 | Code; long prompts |
| Alpaca | HF `tatsu-lab/alpaca` | 2000 sampled from 52K | 200 (10%) | 1800 | Short instructions; varied output length |
| LMSYS-Chat-1M | HF `lmsys/lmsys-chat-1m` | 2000 first user turns, sampled (over-long prompts filtered) | 200 (10%) | 1800 | Real chat; heaviest tail |
| **Total** | | | **614** | **5845** | |

- A pool of 2000 is the default for Alpaca and LMSYS. Taking 10% of the full datasets would mean profiling 5.2K requests one by one and evaluating on 47K, which is impractical.
- `data/humaneval.jsonl` (164 problems) is left out of the main experiments.
- Accuracy is checked on GSM8K only, since it is the only set with gold answers. For the other datasets, outputs are compared across configurations.

### 7.2 Configurations

| Parameter | Value |
|---|---|
| Model | `inclusionAI/LLaDA2.0-mini`, TP = EP = 1 |
| Decoding | `--parallel-decoding threshold --threshold 0.95`, temperature 0, `max_tokens 1024` (as in DWS) |
| Block length | 64 (decision D4) |
| Attention backend | FA4 and flashinfer (`--kv-cache-layout paged --scheduler-policy paged`) |
| Calibration runs | 2 backends × block 64 = 2 configurations (batch 1 and concurrency `B_f` = 32) |

### 7.3 Scenarios and metrics

| Scenario | Setup | Metrics |
|---|---|---|
| Offline (synthetic data generation) | All evaluation requests, shuffled together, submitted at once | Time to complete the first K requests (K = 1000/2000), mean completion time, makespan |
| Online | Poisson arrivals of the mixed workload, RPS swept from light load to saturation | Mean and P90 E2E latency, mean and P90 TTFT |
| Predictor | Calibration (leave-one-out) and evaluation | Remaining-cost MAE, Kendall τ, backend-choice accuracy, CPU time per `rank` |
| Correctness | GSM8K | Accuracy identical to FCFS |

### 7.4 Baselines and ablations

- **Scheduling:**
  - FCFS (true arrival order), LAS, SJF-prompt (S1 only);
  - Gittins-S0/S1/S2/S3 (ablation by level);
  - Oracle-SJF (true cost from a prior run; upper bound).
  - Headline number: **recovered fraction of the Oracle gain** = `(FCFS − ours) / (FCFS − Oracle)`. DWS reports 84–94%.
- **Backend:**
  - all-FA4, all-flashinfer, predicted choice (level 1 and level 2);
  - Oracle choice (whichever backend was actually faster).
- **Prior:** per-dataset versus mixed; frozen versus refreshed online.

### 7.5 Risks

| Risk | Mitigation |
|---|---|
| GSM8K alone is homogeneous, so SJF gains would be small | Mix in three other datasets (decided). M1 still reports the per-dataset cost CV and the gap from FCFS to the Oracle. |
| The calibration set is small (614) | Low-dimensional cost model; bucketed tables with smoothing; frozen and refreshed priors both reported |
| FA4 on sm_120 | Resolved: `upstream/dev/sm120` merged (fast-forward). The SIF ships the matching FA4 build (flash-attn-4 4.0.0b34). |
| Preempted requests keep their KV pages | Cap resident requests at `R`. 96 GB is ample for these context lengths. |
| Backends do not produce identical tokens (confirmed in M0: 5/20 identical at block 64) | Treat `A` as backend-independent only in distribution. M1 tests the distributions of `n` and `s_b` per backend and falls back to per-backend survival tables if they differ. |

---

## 8. Milestones

| ID | Milestone | Exit criteria |
|---|---|---|
| M0 | Environment | SIF built. `dev/sm120` merged. Current tree installed in the container. A 20-request GSM8K smoke test passes on FA4 and flashinfer at block 64. `>max_num_seqs` concurrency tested. Forward latency vs batch size measured (choose `B_f`). Paged-KV layout compatibility of the two backends checked. |
| M1 | Profiling | Splits generated. Calibration run on both backends at block 64, batch 1 and batched, with traces (A, per-step timings, S3 signals; attention cost is the backend difference, since CUDA graphs prevent timing attention alone). Cost models fitted. Per-dataset CV, Oracle headroom, backend token agreement and FA4/flashinfer crossover reported. |
| M2 | Predictor | `survival.py`, `gittins.py` and `backend_cost.py` with CPU unit tests. Leave-one-out results for S0–S3 and backend choice. |
| M3 | Scheduler in the real engine (plan: Section 6.6) | v1 with the token-vector admission prior: true FCFS (`arrival_seq`), `UpdatePriority`, B_f decoupled from resident slots R, runtime block statistics, `PolicySchedulerAdapter` (predicted SRPT, optional DWS aging). Online Poisson runs on the evaluation split, FCFS vs A vs B, compared with `sim_online.py`. Grouping dropped (Section 10.11); deployment-level backend FA4. |
| M4 | Scheduler v1 | Online RPS sweep. Two-GPU request routing (FA4 GPU + flashinfer GPU). |
| M5 | Extensions | Per-batch dispatch through `AttentionBackendSelector`. Nemotron-3B replication. Track B. |

---

