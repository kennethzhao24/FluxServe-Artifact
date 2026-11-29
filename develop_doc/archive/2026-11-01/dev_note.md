# Dev notes: prior art before building

Companion to [`dev_guide.md`](dev_guide.md) (design and findings) and [`status.md`](status.md) (handoff). One section per mechanism. Links were checked on 2026-10-12 (Section 5: 2026-10-13); PR states are those of that day.

## 0. Working rule (user decision, 2026-10-12)

**Do not design a mechanism from zero.** Before any implementation:

1. **Look for existing implementations**, in this order: FluxServe upstream (branches, PRs, code paths that already do part of it), other open-source serving systems (source files, merged PRs, open PRs), then papers.
2. **Write a section here**: what exists, with links to the file, PR or paper; how each maps onto FluxServe; the numbers they report; what we already have that corresponds.
3. **Name the reference the implementation follows**, say what is adapted and why, and say plainly which parts have no precedent.
4. Only then implement. A deviation from the reference is written down with its reason.

A section has: the problem in FluxServe terms, a vocabulary table, the prior art, what it says about our existing code, the options (each tied to a reference), the proposed order, and what was not found.

---

## 1. Step-level refill (逐 step 补位) and the length of a scheduling round

### 1.1 The problem in FluxServe terms

A plan of the native scheduler holds up to B_f = 32 decode rows. The block-synchronous loop runs one block per row and ends with the slowest row, so 18.3 of 32 rows are live per forward. Plans of a fixed number of forwards T (`--decode-plan-forwards`, dev_guide Section 10.25) raise that to 31.0 at T = 16. What is left: a row whose request ends, or that has no KV page for its next block, idles until the plan ends; arrivals and results wait for the plan boundary. Step-level refill hands a freed row to another request at the next forward.

### 1.2 Vocabulary

| FluxServe (this branch) | SGLang dLLM | BlockServe | vLLM-Omni diffusion |
|---|---|---|---|
| block-synchronous plan (`_execute_paged_decode`) | synchronous mode (`_run_sync`, `--no-dllm-fdfo`) | Fast-dLLM static batch (their baseline) | `REQUEST_BATCH` |
| plan of T forwards (`run_decode_plan`) | FDFO round of N forwards (`SGLANG_DLLM_FDFO_STEPS_PER_ROUND`, open PR) | — | — |
| plan of 1 forward (`--decode-plan-forwards 1`) | **FDFO** (`_run_fdfo`, the default) | — | `STEP_BATCH` (`StepScheduler`) |
| paused block (`RequestState.partial_block`) | `Req.dllm_incomplete_ids` | — | `StepRequestState` |
| resident request / KV slot kept between plans | retained `req_pool_idx` and block KV | active set 𝒜 | scheduler capacity `max_num_seqs` |
| `decode_with_prefill`, upstream mixed batches | mixed prefill/decode round (open PR) | — | — |
| request policy (FCFS, A, B, Oracle) | `--schedule-policy`, priority preemption | prompt-length sorting, token budget | FIFO |

### 1.3 Prior art

**A. SGLang's dLLM runtime: the closest existing implementation.** Same model family (LLaDA2.x), same block-diffusion decoding, and the system DWS was built on. Roadmap: [sglang#39499](https://github.com/sgl-project/sglang/issues/39499) (continues [#14199](https://github.com/sgl-project/sglang/issues/14199); RFC [#12766](https://github.com/sgl-project/sglang/issues/12766)). User documentation: [Diffusion Language Models](https://docs.sglang.io/docs/supported-models/diffusion_language_models); design blog: [lmsys.org, 2025-12-19](https://www.lmsys.org/blog/2025-12-19-diffusion-llm).

| PR | State | What it does | Corresponds to, here |
|---|---|---|---|
| [#14883](https://github.com/sgl-project/sglang/pull/14883) Initial dynamic batching | merged 2026-01 | more than one request per forward | native paged scheduler |
| [#17484](https://github.com/sgl-project/sglang/pull/17484) Basic dLLM scheduling strategy | merged 2026-02 | prefill and decode rounds separated; `dllm/mixin/scheduler.py` | flag-off plan rule (Section 10.22) |
| [#17770](https://github.com/sgl-project/sglang/pull/17770) First done first out | closed, superseded | first FDFO: "all requests are refreshed and returned to the scheduler after every single forward pass" | — |
| [**#27551**](https://github.com/sgl-project/sglang/pull/27551) FDFO as a framework capability | **merged 2026-07** | algorithm = one `step()`; the base class owns two loops: synchronous (loop until the block resolves) and FDFO (one forward, one step, back to the scheduler). A request leaves the batch at the forward that resolves its block; the scheduler rebuilds the batch for the next forward from the in-flight requests plus waiting ones | **step-level refill**; our T = 1 |
| [#27877](https://github.com/sgl-project/sglang/pull/27877) Reuse block KV / request slots in place across FDFO rounds | merged 2026-07 | an unresolved block keeps its request slot and KV slots between rounds instead of free + realloc | residents keep pages; `reserve_tokens` = 0 for a paused row |
| [#42846](https://github.com/sgl-project/sglang/pull/42846) Keep the request row across FDFO blocks | merged 2026-10-07 | the row stays with the request from one block to the next | a row goes on with its next block inside a plan |
| [**#33190**](https://github.com/sgl-project/sglang/pull/33190) Several denoise forwards per scheduled FDFO round | open | N forwards per round with the batch frozen; commits, admissions and result processing once per round | **our plans of T forwards** |
| [#33196](https://github.com/sgl-project/sglang/pull/33196) Prefill and decode rows in one mixed round | open | in-flight rows first, then incoming ones; off by default | `decode_with_prefill` (Section 10.23) |
| [#33047](https://github.com/sgl-project/sglang/pull/33047) Cut per-step host overhead | open | removes device-to-host syncs and per-row kernels from the per-forward path; one batched gather for retained blocks | the ≈ 4.75 ms per forward and ≈ 24 ms per plan of Section 10.25 |
| [**#40756**](https://github.com/sgl-project/sglang/pull/40756) Overlap scheduling for FDFO | open | the scheduler submits round N + 1 before round N's results reach the CPU; the block tokens a step produces stay on the device in a per-slot buffer (`FutureMap.dllm_block_tokens_buf`) that the next forward reads | not built |
| [#32992](https://github.com/sgl-project/sglang/pull/32992) Cap the staging token budget | open | admission bounded by block size and free capacity | `max_resident_requests`, page look-ahead |

Code at commit `b4822bae` (main, 2026-10-13 UTC):
- [`dllm/algorithm/base.py`](https://github.com/sgl-project/sglang/blob/b4822bae03589d0a127a0e5b1f06f0d28524f28b/python/sglang/srt/dllm/algorithm/base.py#L90-L171): `run` chooses `_run_sync` or `_run_fdfo`. `_run_fdfo` is one forward and one `step`, and returns every row's block tokens with an accept length of 0 (unresolved) or one block.
- [`dllm/mixin/scheduler.py`](https://github.com/sgl-project/sglang/blob/b4822bae03589d0a127a0e5b1f06f0d28524f28b/python/sglang/srt/dllm/mixin/scheduler.py#L36-L72): `get_new_batch_dllm` builds each round from staging (in-flight) requests, then incoming ones, up to `max_running_requests`; [`process_batch_result_dllm`](https://github.com/sgl-project/sglang/blob/b4822bae03589d0a127a0e5b1f06f0d28524f28b/python/sglang/srt/dllm/mixin/scheduler.py#L74-L169) keeps `dllm_incomplete_ids` for unresolved blocks and commits resolved ones; [`DllmManager`](https://github.com/sgl-project/sglang/blob/b4822bae03589d0a127a0e5b1f06f0d28524f28b/python/sglang/srt/dllm/mixin/scheduler.py#L416-L506) holds the waiting and staging queues.
- [`dllm/mixin/req.py`](https://github.com/sgl-project/sglang/blob/b4822bae03589d0a127a0e5b1f06f0d28524f28b/python/sglang/srt/dllm/mixin/req.py): the four request phases (staging / incoming × prefill / decode).

Numbers they report:
- FDFO against synchronous, LLaDA2.0-mini, H200, GSM8K (#27551): **1.30×** at 4 running requests (525 → 680 tok/s), **≈ 1.45×** at 16. Their synchronous loop forwards every row until the last one resolves; FluxServe's block-synchronous loop already drops finished rows from the forward, so our baseline is stronger and our gain (1.25× at 32 rows) is not comparable one to one.
- Correctness (#27551): "At batch size 1, FDFO and synchronous execution run identical forward shapes, so a correct implementation must produce byte-identical output." The check of Section 10.25 is the same one.
- N forwards per round (#33190): N = 2 against N = 1 is 10.5% faster (LLaDA2.1-mini, Ascend 910B3, 128 parallel). "N has no universal value": the gain is per-round host work over per-round host work plus N forwards. Stated costs: tokens are published up to N − 1 forwards later, and rows that resolve mid-round are re-forwarded frozen until the round ends.
- Slot reuse (#27877): +3.2% at batch 4, within noise at 16.

**B. Papers on dLLM serving.**

| Paper | What is relevant | Code |
|---|---|---|
| BlockServe: Block-Grained Continuous Batching for High-Throughput Diffusion LLM Serving ([arXiv 2607.08930](https://arxiv.org/abs/2607.08930)) | Names the problem "convergence heterogeneity" (compute bubbles, tail latency). Requests are evicted and admitted **at block boundaries only**; rows of one batch sit at different block indices ("mixed-state execution", gather-scatter indexing over the dual cache); admission by a token budget, `Cost(𝒜) = |𝒜| · max(p_i + (b_i + 1)·L)`, filled greedily ("sand filling"). Offline batch inference; online arrivals are left as future work. 1.9–10.6× over Fast-dLLM on LLaDA-8B and Dream-7B, batch 4–16, one H200. No step-level refill | none linked |
| Sangam: Efficiently Serving Diffusion LLMs with the AR Stack ([arXiv 2607.04206](https://arxiv.org/abs/2607.04206)) | Prefill/decode interference for cached dLLMs. Deficit token-budget scheduler: in-flight decodes first, whole prefills only when the accumulated budget allows. Colocated against hybrid serving | [UT-InfraAI/sangam](https://github.com/UT-InfraAI/sangam) |
| dLLM-Serve ([arXiv 2512.17077](https://arxiv.org/abs/2512.17077)) | Phase-multiplexed scheduler that interleaves Refresh (compute-bound) and Reuse (bandwidth-bound) phases; memory budgeting of the logit tensor | [chosen-ox/dLLM-Serve](https://github.com/chosen-ox/dLLM-Serve) |
| Denoising Surface (DWS; [arXiv 2610.00499](https://arxiv.org/abs/2610.00499)) | Cost prediction and admission-time SJF on SGLang; preemption at block boundaries is their future work (dev_guide Section 2.2) | — |
| dInfer ([arXiv 2510.08666](https://arxiv.org/abs/2510.08666)) | Dynamic batching, CUDA graphs, loop unrolling to cut host latency between diffusion iterations | [inclusionAI/dInfer](https://github.com/inclusionAI/dInfer) |
| Fast-dLLM ([arXiv 2505.22618](https://arxiv.org/abs/2505.22618)) | Block-wise KV cache and confidence-aware parallel decoding; the static-batch baseline of BlockServe | [NVlabs/Fast-dLLM](https://github.com/NVlabs/Fast-dLLM) |

**C. Step-level batching for other diffusion models.** vLLM-Omni, [Continuous Batching for Step-Wise Diffusion](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/feature/diffusion_continuous_batching/): the scheduling unit is one denoise step; [`StepScheduler`](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/sched/step_scheduler.py) "advances each request by one denoise step per update" and admits waiting requests between steps when they are compatible with the running ones; per-request state (`StepRequestState`) is gathered into an `InputBatch` for one `denoise_step()` and scattered back. Marked experimental; FIFO admission; first draft [vllm-omni#2652](https://github.com/vllm-project/vllm-omni/pull/2652).

**D. Where the idea comes from (autoregressive serving).**
- Orca (OSDI 2022), [iteration-level scheduling and selective batching](https://www.usenix.org/conference/osdi22/presentation/yu): the batch is re-formed at every model iteration; a finished request leaves and a waiting one joins at once.
- vLLM ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180)), [`Scheduler.schedule()`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py): every engine step schedules the running requests first, then admits waiting ones under a token budget.
- llama.cpp server, [`tools/server/server-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp) (`update_slots`, `get_available_slot`): fixed slots; a released slot takes the next queued task at the next batch.
- Text Generation Inference, [`backends/v3/src/queue.rs`](https://github.com/huggingface/text-generation-inference/blob/main/backends/v3/src/queue.rs) (`next_batch` with a prefill and a total token budget).
- Sarathi-Serve ([arXiv 2403.02310](https://arxiv.org/abs/2403.02310), [code](https://github.com/microsoft/sarathi-serve)): stall-free batching, decodes first and prefill chunks in the budget left. FastServe ([arXiv 2305.05920](https://arxiv.org/abs/2305.05920)): preemption per token with MLFQ.

**E. FluxServe upstream.**
- [FLX-OSS/FluxServe#6](https://github.com/FLX-OSS/FluxServe/pull/6) "add dynamic scheduler" (closed; branch `dev-dynamic-scheduler`, not in `main`). Its `docs/dynamic-scheduling-fix-plan.md` lists as defects "cohort gating causes head-of-line blocking" and "policy and execution are disconnected", and proposes priorities on the native scheduler (which this branch added as `UpdatePriority`) and "block-boundary readiness for each request" instead of a cohort barrier. No step-level refill.
- The offline loop `_decode_batches` (`runners/llada/block_diffusion.py`, `fa4.py`) re-selects its rows on every forward (`_select_decode_sequences`) and lets a row run on into its next block. It is FDFO in everything but name, for a fixed set of requests.
- The FA4 decode graph `replay()` copies tokens, positions, page-table rows and `kv_lens` per row on every call, so the rows of a forward may change freely (dev_guide Section 10.24).

### 1.4 What this says about what is already built

- **Plans of T forwards are SGLang's FDFO round of N forwards** (#33190), with two differences: here a row whose block resolves mid-plan goes on with its next block (SGLang freezes it and re-forwards it), and here the round length was swept on an online workload. Our result (T = 16 best; 64 worse; the optimum set by per-round host cost against idle rows) agrees with "N has no universal value".
- **`decode_with_prefill` is the mixed round** of #33196 and Sangam's "decodes first, prefills in the budget left". Not new, as already stated to the user.
- **The correctness check** (identical text one request at a time) is the one #27551 and #27877 use.
- **T = 1 is FDFO.** `--decode-plan-forwards 1` already makes every forward a scheduler round: the native scheduler re-ranks, a finished request's row goes to the next resident, arrivals are admitted, results leave. It was tested on the CPU only. From the costs fitted in Section 10.25 (44 ms per forward of 32 rows, 4.75 ms host per forward, ≈ 24 ms per plan) a forward would cost ≈ 73 ms against 50 ms at T = 16, i.e. about 0.7× the throughput: an estimate, not a measurement. That per-round cost is exactly what #33190, #33047 and #40756 exist to remove.

### 1.5 Options for refill on FluxServe

| Option | Reference | What it needs here | No precedent for |
|---|---|---|---|
| **1. FDFO: a scheduler round per forward** (T = 1, or 2–4) | SGLang #27551 (merged), #27877, #42846 | Nothing new to run it. To make it pay: cut the per-plan host cost as #33047 and #40756 do. Our plan rebuilds the token array of every row from Python lists, moves each paused block device → host → device, and builds a result per row. The reference keeps the block tokens of a slot on the device between rounds (`dllm_block_tokens_buf`) and reads back only resolved blocks | — |
| **2. Refill at block boundaries under a budget** | BlockServe | Already what the native scheduler does at every plan boundary; short plans approximate it. Its token-budget admission ("sand filling") could replace the fixed row count B_f | online arrivals (they are offline) |
| **3. Refill inside a round of T forwards** (standby rows: the scheduler hands over more decode rows than a forward runs, and a freed row takes the next one) | none found. SGLang #33190 freezes the batch inside a round and names the frozen rows as a known waste; vLLM-Omni admits only between scheduler updates | Python only (`max_batch_size` = B_f + standby rows for the scheduler, B_f for the forward) | the mechanism itself |

Option 3 is the design I had started on 2026-10-12 before this rule; **no code was written for it**. Its ceiling is small: at T = 16 already 31.0 of 32 rows are live (≈ 3% left), and the simulator's refill gain beyond that came from handling arrivals and results at every event, which option 3 does not do and option 1 does.

### 1.6 Proposed order (the working plan with steps and targets is `dev_guide.md` Section 6.7, item 1)

1. **Measure option 1 with the code that exists**: t = 0 capacity and the per-phase profile at T = 1, 2, 4 (as #33190 measured N). Queued as the first runs of job 3594296 (capacity at T = 16 with the profile, T = 8, 4, 2, 1; T = 1 also one request at a time against the block-synchronous texts, and with the profile).
2. **If the per-plan cost is what holds small T back** (expected): port the host-side reductions of #33047 and the device-side block buffer of #40756 / #27877 into `run_decode_plan`: token array and paused blocks stay on the device per KV slot between plans; only resolved blocks are read back. Then repeat step 1. This is the route to step-level refill that has a reference implementation.
3. Option 3 only if, after step 2, plans of several forwards remain clearly better than T = 1–2 and the idle rows inside them are worth more than their ≈ 3%.
4. BlockServe's token-budget admission as a separate, later question (it is about how many rows a forward takes, not about refill).

### 1.7 What the reference code does, and what the implementation takes (2026-10-13; step 2 of Section 1.6)

Read in the diffs, not only in the descriptions: [#40756](https://github.com/sgl-project/sglang/pull/40756) at `d746802c`, [#33047](https://github.com/sgl-project/sglang/pull/33047) at `c14bb88a`, [#27877](https://github.com/sgl-project/sglang/pull/27877) (merged). The implementation is `runners/llada/plan_decode.py` (`PlanState`) and `PagedKVCache.set_page_tables`; results are in dev_guide Section 10.26.

| Reference | What its code does | Taken here | Changed, and why |
|---|---|---|---|
| #40756, `managers/overlap_utils.py`: `FutureMap.dllm_block_tokens_buf`, `stash_dllm_block_tokens`, `resolve_dllm_block_tokens` | A device tensor `[request slots, block size]`, −1 where a slot has no tokens yet. The step writes its block into the slot's row; the next forward of that slot reads the row instead of the host's copy. Block handoff and the end of a request clear the row, "preventing the next block or a new request from reading stale tokens" | `PlanState.tokens[KV slot]`, written when a request takes the slot, updated in place by every forward, read back only for finished blocks. A paused block never leaves the device | The row is as wide as the sequence: FluxServe's decoders take a whole token row (`batch_decode(logits, block_start, x, block_length)`), and block 0 holds the tail of the prompt. No −1 marker: the host keeps who owns a row and where its block starts (`owner`, `start`), and a row that does not match the request is loaded again from the request. The release of a slot only drops that record |
| #40756, `dllm/algorithm/base.py` and `low_confidence.py`: `DllmRunOutput.block_tokens` and `block_done` stay tensors; `step()` returns the done tensor (was `done.tolist()`) | The step leaves nothing for the host to read | The plan reads one tensor per forward (which rows finished). The two reads that the runner's own step made on top of it are off inside a plan: the early-stop scan for an EOS and the edit budget's list of finished rows (neither changes what a plan does: the host ends a request from its finished block, and the decoders supported here do not edit) | The overlap itself (round N + 1 submitted before round N's result is read) is not taken, as planned |
| #27877, `mem_cache/allocation.py`, `managers/scheduler.py` | An unresolved block keeps its request slot and its KV slots between rounds | Already true here for a resident request (`_paged_slot`, pages kept, `reserve_tokens` = 0 for a paused row); new is that the loop's state stays as well | — |
| #33047, `mem_cache/allocation.py`: `_gather_reused_block_locs` (one flat index operation for all rows instead of a slice and a cast per row), one `.tolist()` instead of `int(tensor[i])` per element, one shared constant tensor; `npu_graph_runner.py`: the host copy `seq_lens_cpu` instead of reading the device tensor | Measured there at 128 rows: 5.7 ms → 0.3 ms for the gather, 3.8 ms → 0.05 ms for the scalar reads. The batched gather has a fixed cost, so it is used from 8 rows up | `set_page_tables`: rows are checked on the host (two device reads per row before) and written by one indexed operation; the rows a request takes are loaded in one copy; the index tensors of a forward's rows are built once and reused from plan to plan | No row-count gate: the old path cost a host-to-device copy per row at any count, and the new one does nothing at all for a row whose pages did not change, which the host copy of the table (`_page_rows`) decides |

No precedent in these PRs for: skipping the page-table rows that did not change (small, ours); keeping the request policy's prediction for the whole block (`RequestPolicy.memo`: with a round per forward the policy was asked for the same retrieval at every forward, 3.2 ms per plan of 32 rows on the login node; SGLang's dLLM scheduling has no predictor).

Operations per plan of one forward with 32 paused rows, counted on the CPU with the tests' stub runner (each is a kernel launch, a copy or a sync on the GPU): `run_decode_plan` 666 → 9, `set_page_tables` 455 → 0. The old count explains the cost fitted in Section 10.25 (≈ 24 ms per plan, about 20 µs per operation; an estimate, the GPU measurement is in Section 10.26).

### 1.8 Not found, or not checked

- No open-source dLLM server that refills rows inside a multi-forward round.
- BlockServe has no public code; its numbers are against Fast-dLLM, offline, and not comparable with ours.
- SGLang's FDFO numbers under an arrival process (their PRs report closed-loop or fixed-set runs); which SGLang execution mode DWS ran in was not checked.
- Licences: SGLang and vLLM-Omni are Apache-2.0, FluxServe is MIT. The plan above ports designs, not code; copied code would need its notice kept.

---

## 2. The decode step's pass over the vocabulary: one kernel instead of argmax, softmax and gather (survey 2026-10-13; steps 1–4 of Section 2.4 built the same night, dev_guide Section 10.28; GPU check pending)

### 2.1 The problem in FluxServe terms

After the model, a decode forward needs two numbers per masked position: the most likely token and its probability (the confidence that the threshold rule compares). Today `models/llada2.py::_get_logits` casts the head's bf16 output to an fp32 tensor `[rows × 64, 157184]` (1.29 GB at 32 rows) inside the decode graph, and `decoders/llada/threshold.py` runs `argmax`, an fp32 `softmax` into a second tensor of that size, and `gather` outside it. On average 47% of the positions of a forward are masked, and 83% of the forwards commit exactly one token (dev_guide Section 6.4, note of 2026-10-13). The user approved building the kernel after the re-based runs of dev_guide Section 10.27 and asked whether it must be written per GPU generation.

### 2.2 Prior art

**A. SGLang, the same model and the same decode rule.** `dllm/algorithm/low_confidence.py` on `main` still does `argmax` + `softmax` + `gather` on the full logits. Open work on exactly this:

| PR | State | What it does | Numbers reported |
|---|---|---|---|
| [**#18810**](https://github.com/sgl-project/sglang/pull/18810) Fused Triton post-process kernel with on-device fallback | open (head `ab43153d`) | One Triton program per position: unmasked positions return at once; masked ones read the logits in tiles of `BLOCK_V`, keep the running maximum, its first index and Σ exp(l − max) (online softmax), write token, probability `1 / Σ` and the transfer flag, commit the token in place and count commits with an atomic add. A second one-program kernel commits the most confident position when the count is zero, so the host reads nothing. `triton.autotune` over `BLOCK_V` 1024–8192, 4 or 8 warps and 2–4 stages; **the only per-architecture code is the list of options** (`num_stages` (2, 3, 4) from sm_120, (2, 4) from sm_90, else (2, 3); 8 warps from sm_90). A PyTorch reference stays for tests | kernel 1.20 → 0.13 ms for one block of 32 at vocabulary 128,000 (RTX 5070 laptop); end to end LLaDA2.0-mini on H20: +4.6% at one request, +7.5% at 128 parallel; GSM8K 0.920 → 0.925 (200 questions) |
| [**#33161**](https://github.com/sgl-project/sglang/pull/33161) Stop materializing fp32 `[tokens, vocab]` logits in the denoise step | open (head `1a29184f`; Ascend NPU) | `argmax_and_softmax_prob()`: a fused kernel that carries (max, argmax, Σ exp) and returns (argmax, 1 / Σ); the old expression when the logits are already fp32; else a max plus a vocabulary-chunked exp-sum. The logits processor keeps the head's dtype instead of copying to fp32. Exponentials are taken in fp32 from the bf16 values ("bf16's 8-bit mantissa is coarse enough to move the probability across a strict threshold") | "not bit-identical to the fp32 reference (it accumulates the same sum in a different order)": argmax identical on every row, probability within 3.5e-7 relative, no decision flips at a threshold of 0.5. Per denoise step at 2048 positions and vocabulary 157,184 (Ascend 910B3): 6.34 ms → 2.54 ms with the kernel. Launch-bound below about 512 positions, so gated by the row count there |
| [#39735](https://github.com/sgl-project/sglang/pull/39735) Consumer-sufficient TP vocab state | open | With tensor parallelism, each rank reduces its shard to (max, max-shifted Σ exp, token id) and only that is gathered | — |
| [#42099](https://github.com/sgl-project/sglang/pull/42099) Accelerate BF16 DiffusionGemma block decoding on Blackwell | closed | Among other things: vocabulary statistics split into partial reduction, merge and probability-write kernels; the BF16-to-FP32 logits copy fused with the softcap; "wide-softmax launch geometry" tuned for B200 | "Attention/statistics reduction ordering changes generated sequences"; GSM8K 125 / 128 → 126 / 128 |
| [#34122](https://github.com/sgl-project/sglang/pull/34122) Vectorized JointThreshold decoding on CUDA | open | Batched tensor path instead of a per-row Python loop | — |

**B. FluxServe.**
- `metrics/block_stats.py::_softmax_moments_kernel` (this branch, dev_guide Section 10.16): already a one-pass Triton kernel over the logits, one program per position, masked positions only, tiles of 2048 (m, Σ exp, Σ exp·l), 12.7 ms → 0.68 ms for the statistics at 32 rows. It lacks only the index of the maximum.
- `graph_fused_step` of the joint-threshold and Levenshtein decoders: their decode step is captured inside the decode CUDA graph (torch operations, not a kernel) and returns tokens and flags; the threshold decoder has no such step.
- `flux-kernel`: CUDA kernels for MoE, RMSNorm, RoPE and activation, one source compiled per `FLUX_KERNEL_CUDA_ARCH`.

**C. The recurrence.** Milakov and Gimelshein, *Online normalizer calculation for softmax* ([arXiv 1805.02867](https://arxiv.org/abs/1805.02867)): maximum and normalizer in one pass; the form FlashAttention uses. Liger-Kernel's fused linear cross-entropy (chunked head and loss so that the logits are never whole; [repository](https://github.com/linkedin/Liger-Kernel)) is the training-side relative of "never write the logits"; not re-read for this note.

### 2.3 What this says

- **One source for H and B cards.** The reference kernel (#18810) is a single Triton function; per architecture it changes tuning options only. (Ours compiles for sm_120 and sm_90 from the same source: CPU job 3594570.) Nothing in it uses tensor cores. Kernels that do (attention, a hand-written int8 product) are the ones that need a version per generation; FA4 here already branches on sm_120.
- **The gain is in two places**: the three reads outside the graph (the kernel), and the fp32 copy inside it (#33161: keep the head's dtype). The second needs a decode graph that returns bf16 logits.
- **Nobody claims bit-identical probabilities.** #33161 measures 3.5e-7 and no flips; #42099 reports changed sequences. Identical commit decisions need something on top (below).
- **Small batches can lose** (#33161: launch-bound below about 512 positions on their hardware). The profile queued with job 3594520 measures 1, 8, 16 and 32 rows here.

### 2.4 Plan (reference: #18810 for the kernel, #33161 for the dtype; adapted as stated)

1. Extend `_softmax_moments_kernel` with the first index of the maximum, so that one launch over all rows × 64 positions gives token, confidence and the statistics (the references launch per block and have no statistics). Fixed `BLOCK_V` and warps as today, chosen by a sweep on the PRO 6000; no `autotune`, which would compile and time every option at the first forward.
2. The commit rule of `ThresholdParallelDecoder` on the `[rows, 64]` results: commit where confidence ≥ min(max − 1e-5, threshold). This differs from the reference (strictly above the threshold, else the single best position), so its fallback kernel is not taken over; a few operations on `[rows, 64]` do it, without a host read.
3. **Identical decisions (no precedent).** Rows with a position whose confidence is within 1e-4 of its decision value are decoded again by the existing fp32 expression; the flag rides with the finished flags the plan loop reads anyway. Check position by position on recorded logits (dev_guide Section 6.4, requirement 3), then "identical text one request at a time" against the engine without the kernel.
4. Keep the head's dtype for this decoder (a decode graph that returns bf16 logits), after 1–3 are verified.
5. Later, with the plan state on the device: the step and the inputs of a forward inside the decode graph.

### 2.5 Not found, or not checked

- A merged implementation: both SGLang PRs are open.
- dInfer's and Fast-dLLM's decode steps were not read for this note.
- Timings on H100 for any of it.

---

## 3. Baselines: shortest-job-first at admission as in DWS, and the scheduling work around it (survey 2026-10-13, written while the GPU queue was busy; built since: the MLFQ baseline, Section 3.6)

### 3.1 The problem in FluxServe terms

The engine results compare our policy A with FCFS only. The reference paper's own method is missing: a predicted cost at admission, shortest job first without preemption, aging. Without it we cannot say what preemption at block boundaries adds and what the train-free predictor costs against a trained one (dev_guide Section 6.7, item 2).

### 3.2 Prior art

| Work | What it does | Code | Corresponds to, here |
|---|---|---|---|
| DWS ([arXiv 2610.00499](https://arxiv.org/abs/2610.00499)) | A MiniLM prompt encoder predicts the block-by-step surface (INT8, about 84 requests per second on one CPU core); non-preemptive SJF at admission; a waiting request's predicted cost is discounted 10% per 30 s. Reports 84–94% of the Oracle-SJF gain | **not found**: no link on the arXiv page, and a GitHub repository search for the title returns nothing (2026-10-13) | our B is A plus the same aging; the SJF itself is not implemented |
| SGLang `--schedule-policy`, [`managers/schedule_policy.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_policy.py) | `fcfs`, `lof` (longest output first), `random`, and the cache-aware `lpm`, `dfs-weight`. `--enable-priority-scheduling` sorts the waiting queue by the request's `priority`, then arrival, with an optional preemption threshold. A predicted cost passed as the priority gives SJF at admission; presumably how DWS ran, which the paper does not say | Apache-2.0 | the native scheduler's `UpdatePriority`, set once at admission |
| vLLM `--scheduling-policy`, [`v1/core/sched/request_queue.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/request_queue.py) | `fcfs` or `priority`: a heap of waiting requests, smaller value first, ties by arrival | Apache-2.0 | the same |
| FastServe ([arXiv 2305.05920](https://arxiv.org/abs/2305.05920)) | Preemption per output token; skip-join multi-level feedback queue: a job enters the queue that fits its input length and is demoted as it consumes service; KV offloaded to host memory ahead of need | no public code found | a policy that needs no prediction at all; with `UpdatePriority`: priority = queue level from the forwards a request has used |
| Learning to rank ([arXiv 2408.15792](https://arxiv.org/abs/2408.15792)) | Predicts the relative order of output lengths in a batch instead of the lengths; approximates SJF; "2.8x lower latency in chatbot serving" on vLLM | linked from the paper (not opened for this note) | a trained admission predictor; our admission prior is its train-free counterpart |
| TRAIL ([arXiv 2410.01035](https://arxiv.org/abs/2410.01035)) | "A method to obtain output predictions from the target LLM itself": after each output token an internal embedding goes to a lightweight classifier that predicts the remaining length; an SRPT variant that preempts only early in a request, because a preempted request holds memory | — | **the closest relative of our method**: signals of the serving model, refreshed during execution, SRPT with bounded preemption. Differences: their classifier is trained, ours is retrieval and counting; their unit is a token of an autoregressive model, ours a block of a dLLM; their bound on preemption is memory, ours is the resident limit R |
| SSJF ([arXiv 2404.08509](https://arxiv.org/abs/2404.08509)) | A proxy model predicts the output length; speculative SJF without changing batching or memory management; 30.5–39.6% lower mean completion time | open source per the abstract (not opened) | a trained admission predictor |
| S³ ([arXiv 2306.06000](https://arxiv.org/abs/2306.06000)) | Output-length prediction for batching by memory | — | — |

### 3.3 What this says

- **SJF at admission needs no new mechanism in a serving stack**: SGLang and vLLM both order the waiting queue by a per-request priority. In FluxServe it is `UpdatePriority` once per request and a resident limit equal to the forward batch (R = B_f), so that nothing waits with KV and nothing is preempted.
- **DWS's predictor cannot be taken over**: no code. A baseline "DWS as published" would mean training a MiniLM on our traces, on a split that is neither calibration nor evaluation. What can be run without it: SJF with our admission prior (train-free), and SJF with the true totals (the paper's Oracle-SJF, the upper bound of any admission-time predictor).
- **TRAIL has to be cited and distinguished** (not in our documents so far; Section 4 adds ALISE and, for diffusion LLMs, TeDiServe): predicted SRPT with limited preemption from the model's own embeddings is known for autoregressive serving since 2024. What is ours is the train-free predictor, the block as the unit, and the dLLM engine work.
- An MLFQ needs no prediction and is the standard answer to "why predict at all"; it was listed as LAS in dev_guide Section 7.4 and dropped from the engine baselines in M3. Simulated and built as an engine baseline on 2026-10-13: Section 3.6.

### 3.4 Proposed order (nothing started)

1. Simulator: `sim_online.py` with the priority fixed at admission and R = B_f (the option `--resident 32` exists), for (a) our admission prior, (b) the true totals; with and without aging; on the re-based schedules of dev_guide Section 10.27. Rows: FCFS, SJF (a), SJF (b), A, Oracle. **Done as a preview on the provisional schedules (CPU job 3594574, dev_guide Section 10.27): block-boundary preemption adds 2–9% of the mean and a 2–3× shorter time to the first block over SJF at admission with the same predictor.**
2. Engine: **no new policy is needed.** With the resident limit equal to the forward batch (`--max-num-seqs 32 --max-forward-batch 32`) every resident runs in every plan, so nothing is preempted, and the waiting requests are ordered by their priority at admission: `--request-policy srpt` is then (a), with `--policy-aging 0.1/30` it is DWS's scheduler with our predictor, and `--request-policy oracle` is (b). In the job scripts: `MAXSEQ=32 FWD=32 POLICY=srpt` (the lanes of `quantum_test3.sbatch` set `MAXSEQ=64` before the run's own variables, so the run's value wins). To be run on the schedules of dev_guide Section 10.27 after the FCFS / A job, together with the Oracle at R = 64 (the share of the Oracle's gain).
3. MLFQ in the simulator (levels by forwards used, skip-join by prompt length as FastServe), then the engine if it is competitive. **Simulator done (CPU job 3594632): not competitive on the mean; the engine policy exists as a baseline row. Section 3.6.**
4. A trained predictor (DWS as published, or learning to rank) only if the user wants a trained baseline; it needs a third split.

### 3.6 The MLFQ baseline: reference, what was adapted, what the simulator says (2026-10-13)

**Reference.** FastServe's skip-join MLFQ (arXiv 2305.05920, Section 4; no public code found): queues with quanta that grow by a constant factor, a job is demoted when it has used the quantum of its queue, the highest non-empty queue runs, FCFS inside a queue; "skip-join" puts a new job into the queue whose quantum covers its first iteration, which for an autoregressive model is the prefill and grows with the input length; a job that has waited longer than a threshold is promoted to the first queue. Least attained service (LAS, foreground-background) is the limit of small quanta and the classical optimum among policies that do not know sizes when the hazard rate decreases.

**Adapted to FluxServe.**
- *Unit of service*: one denoising forward of a request (a block is 1 to 64 of them), since plans of T forwards preempt at any forward (dev_guide Section 10.25). Queue k from q (2^k − 1) forwards, quanta doubling as in FastServe's experiments.
- *Skip-join is dropped*: the first iteration here is the prefill, 12 ms + 0.03 ms per token in our cost model against about 44 ms for one decode forward of 32 rows, so every request would join queue 0 for any useful q.
- *Mechanism*: the priority of a request in the native scheduler is its queue number; equal priorities run in arrival order, which is FCFS inside a queue. No new native code (`UpdatePriority`, as for A). The policy counts forwards from the per-block statistics and from `block_progress` and talks to the scheduler only when a request changes its queue (at q = 64 a request of 1000 forwards changes it four times, also with plans of one forward).
- *Starvation guard*: the aging option the other policies use (`--policy-aging`) instead of FastServe's promotion; the promotion was tried in the simulator and changed nothing.
- *What a blind policy cannot do here*: order the waiting requests. With a resident limit R it preempts among R requests and admits in arrival order; FastServe avoids the limit by moving KV to host memory, which FluxServe does not have (a paused request keeps its pages).
- Code: `scheduling/policy.py` (`mlfq`, `mlfq_quantum`), `cli/launch.py` (`--request-policy mlfq`, `--policy-mlfq-quantum`, default 64), `test/runtime/test_sched_policy_mlfq.py`; simulator `tools/sched/sim_online.py --mlfq Q ... [--mlfq-promote S]` (guards `("las",)` and `("mlfq", q, g, promote)` of `simulate_steps`), report `m3/bursty_engine/report_mlfq.py`.

**Simulator** (CPU job 3594632; provisional capacity 2.70 req/s and estimated costs, a preview; table in dev_guide Section 10.27): FCFS / MLFQ is 0.96–1.11× on the mean over q = 16 to 128 and both resident limits, against 1.33–1.83× for A; P90 is worse than FCFS. The reason is the workload: the total forwards of a request have a coefficient of variation of 1.0 and the expected remaining forwards stay near 230 whatever a request has already received, so attained service carries no information. What the MLFQ does give, with KV for every request (R = 1024), is early service: per-token latency 68–92 ms and TTFB P90 2.1 s outside the heavy burst, close to A; A with first block first is better in every cell.

**Consequence for the evaluation.** MLFQ is a baseline row (one engine run per scenario at R = 64 is enough to confirm the simulator), not a contender. The comparison that matters stays the admission predictor (Section 3.3).

### 3.5 Not found, or not checked

- Any release of DWS's code, predictor or traces.
- Which SGLang scheduling mode and which dLLM execution mode (synchronous or FDFO) DWS ran.
- The repositories of the learning-to-rank and SSJF papers were not opened.

---

## 4. A better estimate at admission: the serving model's own state after a request's first forward (survey 2026-10-13, for dev_guide Section 6.7 item 4; nothing built)

### 4.1 The problem in FluxServe terms

A reaches 65–81% of the Oracle's gain on the re-based schedules (simulator preview, dev_guide Section 10.27), and the missing part is the estimate at admission: with the true total at admission and our predictions afterwards the policy is at the Oracle (dev_guide Section 10.21). The token-vector prior has Kendall τ 0.34 with the true total; nothing that needs no forward gets past 0.43; the mean of the layer-12 hidden states over the mask positions of a request's first denoising step reaches 0.62 (0.69 with a ridge readout). Until now that vector needed an extra "probe" forward (dev_guide Section 10.18). With plans of one forward the first forward of a request is its own first denoising step, so the vector costs nothing and arrives one forward after the request starts.

### 4.2 Prior art

| Work | What it does | Trained? | Corresponds to, here |
|---|---|---|---|
| ALISE ([arXiv 2410.23537](https://arxiv.org/abs/2410.23537), ICCAD 2024) | "Retrieval-based length predictor": a pre-trained BERT encoder embeds the prompt, the top-k similar past queries are fetched from a vector database, an all-MLP decoder fine-tuned on Alpaca / ShareGPT turns them into a length; the database is updated with every finished query. Preemptive priority queues with virtual aging; the KV cache of preempted jobs is swapped between GPU and host memory. OPT models, V100 | encoder external, decoder trained | **the closest precedent of our admission prior** (`PromptNeighbors`) **and of the growing base** (`GrowingPrior`). Ours: the vector is the serving model's own (token embeddings, or hidden states), the readout is the neighbours' mean (optionally a ridge), no second model |
| TRAIL ([arXiv 2410.01035](https://arxiv.org/abs/2410.01035), ICLR 2025) | The serving LLM's internal embedding after each output token goes to a lightweight classifier for the remaining length; SRPT with preemption limited to the start of a request | classifier trained | the vector comes from the request's own forward, as proposed here; ours is read once, at the first denoising step, and used by retrieval |
| Entropy-guided representations ([arXiv 2602.11812](https://arxiv.org/abs/2602.11812)) | "Reuses the main model's internal hidden states": entropy-guided token pooling (activations weighted with token entropy) for a static prediction, and a progressive prediction of the remaining length at each decoding step; ForeLen benchmark; MAE −29% against the best baseline | lightweight head (details not read) | pooling: we take the plain mean over the mask positions; an entropy-weighted mean is the train-free counterpart to try (needs a new trace: the stored vectors are means) |
| OUTLETS ([arXiv 2609.01068](https://arxiv.org/abs/2609.01068)) | Length from the draft decoder's latent states in speculative decoding (EAGLE-3), "only a lightweight regression head" | head trained | another "state that is computed anyway" source; no speculative decoder here |
| MAPS ([arXiv 2609.15359](https://arxiv.org/abs/2609.15359)) | Length prediction on the user's device overlapped with the cloud prefill; calibrated upper bounds; global and local scheduling for disaggregated serving | — | prediction that overlaps work that happens anyway |
| TeDiServe ([arXiv 2606.29094](https://arxiv.org/abs/2606.29094); v2 of 2026-09-25 read on 2026-10-15; EuroSys 2027 per its repository; code [uw-mad-dash/TeDiServe](https://github.com/uw-mad-dash/TeDiServe), Apache-2.0, a vLLM fork) | **Diffusion LLM serving** for full-sequence dLLMs (LLaDA-8B, Dream-7B) with Fast-dLLM's approximate KV caching (block 32), on 16-GPU GH200 and H100 clusters. Cluster level: every denoising step is routed to an instance; requests migrate between instances at recompute steps; the parallelism layout is re-planned by an MILP (Gurobi). The SLO knob is a confidence threshold per request (0.5–0.9), capped by a load control. No request ordering or preemption inside an instance (equal priority in the evaluation). The remaining-steps predictor is LightGBM on 11 features: the threshold, the output length (fixed in advance for these models), four progress features and five confidence quantiles (Appendix A; no hidden states). It is trained on 100 requests under every threshold and refreshed during decoding at the coarsest granularity within 5% of per-token updates, in a separate thread ("one-shot" error up to 75%; progress features −34.9%, confidence features a further −15.8%) | LightGBM trained | **the closest dLLM work on refreshing a step prediction during execution**. Our kNN uses the same kind of signals without training, and it also predicts the output length (blocks, EOS), which their models fix in advance. Their prediction chooses thresholds and routes steps; ours orders service inside one engine |
| Characterization of masked dLLM serving ([arXiv 2608.23807](https://arxiv.org/abs/2608.23807)) | LLaDA-8B + D2F on an H200: step counts fall into 11 levels and "no signal we test predicts the level before generation starts (best R2 = 0.150)"; 24% of a single request's wall time is GPU computation, the rest host-side dispatch | — | agrees with both of our findings: admission-time signals are weak (τ 0.34), and host time per forward matters (dev_guide Sections 10.25, 10.26) |
| SkipPredict ([arXiv 2402.03564](https://arxiv.org/abs/2402.03564), NeurIPS 2024) | Queueing analysis of predictions that cost something: a one-bit "cheap prediction" for every job, an "expensive prediction" only for jobs predicted long; cost either external or as server time | theory | the two stages here: the token prior (free, at arrival) and the mask prior (after one forward of the job itself, so its server-time cost is zero unless the job is evicted afterwards) |

DWS, learning to rank, SSJF and S³ are in Section 3.2.

### 4.3 What this says

- **Retrieval over past requests with a base that grows online is published for autoregressive serving (ALISE)**, with an external encoder and a trained decoder. What we add is that the vector is the serving model's own and that nothing is trained. ALISE has to be cited next to TRAIL.
- **Reading a request's own hidden states is the common recent choice** (TRAIL, entropy-guided pooling, OUTLETS); all train a head on them. Retrieval on such a state has no precedent that we found.
- **For diffusion LLMs, TeDiServe already refreshes a step prediction online from progress and confidence features.** Our block-level predictor is the train-free counterpart; the differences that remain are the scheduling inside one engine (block-boundary preemption, plans of T forwards) and the retrieval at admission. It has to be cited and distinguished.
- **A two-stage estimate is the standard structure when the better estimate costs service** (SkipPredict). In our engine the second stage is free when the request stays resident, which is the case at large R; at R = 64 the residents are chosen by the first stage, and the preview shows that limit (the heavy burst stays at 69% of the Oracle's gain).
- The dLLM characterization paper found no useful signal before generation; a signal from the first denoising step is the natural next place to look, and ours is strong there.

### 4.4 Plan (references: the vector as in TRAIL, a state of the request's own forward; the readout as ALISE, retrieval over past requests; the two stages as SkipPredict)

1. Simulator gate on the new engine model: **done as a preview** (dev_guide Section 10.27: 65–81% → 86–91% of the Oracle's gain; mean −4 to −7% at R = 64, −6 to −16% at R = 1024). To be repeated on the final schedules with fitted costs.
2. Engine, behind a flag, FA4 first: (a) the decode forward also returns the mean of the residual stream after layer 12 over each row's mask positions (in the decode graph: one masked mean of `[rows, 64, 2048]`); (b) the plan loop hands the vector of a row that ran the first step of its block 0 to the scheduler adapter with the plan's results (one device-to-host copy per plan that started a request); (c) `RequestPolicy` keeps a second neighbour model fitted on the calibration mask vectors and uses it for a request once its vector is there, as `prio_probed` does in the simulator; (d) `build_profile.py` stores both vectors.
3. Checks: CPU tests of (b) and (c); on the GPU the runtime vector against the calibration vector of the same request (cosine, as `check_policy_log.py` does for the token vector), unchanged texts one request at a time, capacity with the tap, then A with the mask prior at R = 64 and R = 1024 against A.
4. Later, only if 3 holds: entropy-weighted pooling (needs a new calibration trace), the vector for requests that wait without KV (a prefill and one step, then eviction: SkipPredict's server-time cost model says when that pays).

### 4.5 Not found, or not checked

- Code of ALISE and the entropy-guided predictor; the full text of the last one and of OUTLETS (abstracts only). (TeDiServe's code and its feature list were found on 2026-10-15: table above.)
- Any retrieval-based (non-parametric) length or step predictor for diffusion LLMs.



### 4.5 Port to Nemotron-Labs-Diffusion (2026-10-18; dev_guide Section 10.50)

- **Reference:** the LLaDA implementation of Section 4.4, in this repository: `LLaDA2Model.tap_layer`, `mask_vectors` in `runners/llada/utils.py`, `FA4CudaGraphRunner` computing the vector inside the decode graph, and `plan_decode.py` keeping the first step's vector.
- **What changes for Nemotron:**
  - Its block loop serves one block per plan and has no plans of T forwards. The vector is therefore taken at the first denoising forward of the request's first block, inside `_run_block_loop`.
  - Its layers return the residual stream itself; LLaDA2 returns (hidden, residual).
  - Its decode graphs come from `NemotronCudaGraphRunner`.
- **Prior art for the representation stays as in 4.2** (TRAIL: the serving model's intermediate-layer state; ALISE: retrieval over past requests). The Nemotron port adds no new mechanism, so no new survey was needed.

## 5. The vocabulary head for the masked positions only (survey 2026-10-13, written while the GPU queue was full; built the same morning behind `--decode-head-masked`, dev_guide Section 10.30; nothing measured on a GPU)

### 5.1 The problem in FluxServe terms

A decode forward of 32 rows multiplies `hidden [2048, 2048]` by `lm_head [157184, 2048]` and writes 0.64 GB of bf16 logits (dev_guide Section 6.4). The fused decode step (Section 2) reads the logits of the masked positions only, and on the calibration traces 47% of the positions of a forward are masked. So more than half of the product is computed and written and never read. What the product costs is measured by `HEAD_PROFILE.md` of job 3594567 (`gemm`, and `gemm_masked` for 47% of the rows).

### 5.2 Prior art

| Source | What it does | Link |
|---|---|---|
| fairseq, `RobertaLMHead.forward(features, masked_tokens)` | "Only project the masked tokens while training, saves both memory and computation": `features = features[masked_tokens, :]` before the dense layer and the vocabulary projection | [fairseq/models/roberta/model.py](https://github.com/facebookresearch/fairseq/blob/main/fairseq/models/roberta/model.py) |
| Keras Hub, `MaskedLMHead(inputs, mask_positions)` | "The layer will first gather the token encodings at the mask positions", then projects; output `(batch, masks_per_sequence, vocabulary)` | [keras.io MaskedLMHead](https://keras.io/keras_hub/api/modeling_layers/masked_lm_head) |
| Hugging Face Transformers, `logits_to_keep` | Causal models slice the hidden states before the head: `self.lm_head(hidden_states[:, slice_indices, :])`, the last N positions or given positions | [modeling_llama.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py) |
| This repository (from SGLang), `LogitsProcessor` | For autoregressive models the hidden states are pruned to each request's last token before the head (`pruned_states`) | `python/fluxserve/backend/layers/logits_processor.py` |
| SGLang dLLM, `LowConfidence` | Takes the full logits of the block (`full_logits.view(batch_size, block_size, vocab_size)`), `argmax`, `softmax`, `gather` on all of them, and only then restricts the confidence to the masked positions | [dllm/algorithm/low_confidence.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/dllm/algorithm/low_confidence.py) |
| dInfer (arXiv 2510.08666) | The forward of the decode region returns logits in R^{B×L×V}; its system optimizations are tensor and expert parallelism, `torch.compile`, CUDA graphs, loop unrolling and early termination. None restricts the head | [arXiv 2510.08666](https://arxiv.org/abs/2510.08666) |
| cuBLAS documentation, "Results reproducibility" | "all cuBLAS API routines from a given toolkit version, generate the same bit-wise results at every run when executed on GPUs with the same architecture and the same number of SMs". That is about repeating a call; nothing is said about the same row inside products of different shapes | [cuBLAS docs](https://docs.nvidia.com/cuda/cublas/index.html) |

### 5.3 What this says

- **Gathering the positions that are needed before the vocabulary projection is standard**, in masked-LM training (fairseq, Keras) and in autoregressive serving (the last token). The diffusion-LLM serving code we read (SGLang, dInfer) does not do it at inference: both compute every position of the block.
- **The catch is specific to our acceptance test.** Every engine change so far was accepted on "texts identical to the reference, one request at a time". A product with another number of rows may sum a row in another order; bf16 logits then differ in the last bit for some entries, and a decode trajectory can leave the reference's. On the CPU (fp32, the conda environment's BLAS) the rows are the same bits for every size tried except the product of one row. cuBLAS promises bit-wise equal results only for the same call. So whether the option keeps the texts is a measurement, not a property.
- **The number of masked positions is data.** A CUDA graph has fixed shapes, so the head has to leave the decode graph (as it already is on the flashinfer runner), and the host has to read the count: one wait for the forward per step. The head's own product follows that wait, so the device is idle only for the time the host needs to launch it.

### 5.4 What was built (reference: fairseq's `masked_tokens` gather; adapted as stated)

1. `threshold_step_masked` (`decoders/llada/fused_step.py`): the positions that hold the mask token are gathered from the forward's final hidden states, the head runs on those rows, and the same kernel reads every row of the result. The step's decisions are taken by the function the full step uses (`_decide`). **Adapted:** fairseq gathers for the loss in training; here the gather feeds a decode step whose statistics and exact recomputation of confidences near a decision need rows and columns of the logits by position, so a small object (`MaskedLogits`) answers those two lookups from the compact rows.
2. **No precedent:** a floor on the number of rows of the product (`min_rows`, default 2: other positions fill up and their logits are dropped), because of the one-row case above. `m3/qtest/head_invariance.py` measures from which size on the GPU's product gives the full product's bits.
3. FA4: with `--decode-head-masked` the decode graphs end at the hidden states. Flashinfer: the head is outside the graph already; the option only selects the rows. A decode trace (calibration runs) still gets every position's logits.
4. Checks on the CPU with a head whose rows cannot depend on the shape (identity, and a product of small integers); on the GPU the kernel on compact rows against the kernel on the full block for the same logits, the shape question, the cost, and texts one request at a time (dev_guide Section 10.30).

### 5.5 Not found, or not checked

- A serving system for diffusion LLMs that restricts the head to masked positions (vLLM-Omni and TensorRT-LLM not read for this).
- cuBLAS's kernel selection by shape for bf16 `gemm` on Blackwell: not documented where we looked; measured instead.
- Whether a head in fixed-size chunks would make every row's bits independent of the batch (it would also change the reference, so it was not pursued).

---

## 6. A starvation guard with a guarantee: Boost (survey 2026-10-13, after the first engine result on the re-based schedules; simulator rows built the same day, dev_guide Section 10.31; **the guard built on the engine on the user's request: Section 6.6, dev_guide Section 10.32**)

### 6.1 The problem in FluxServe terms

On the engine under test A's mean latency is 1.67 / 1.49 / 1.32× better than FCFS's and its P99 is 0.59 / 0.41 / 0.67× of FCFS's (job 3594643, dev_guide Section 10.27). The guard we have is DWS's aging (B). An earlier simulator study on the block-synchronous engine (dev_guide Section 10.12, 2026-10-09) put aging, additive aging, sojourn caps, skip caps, reserved slots, Kairos buckets and HRRN side by side: all of them lie on one mean–P99 line between SRPT and FCFS, DWS's aging below it. Those guards are heuristics. Does the scheduling literature say what the trade should look like, and has anyone used it for LLM serving?

### 6.2 Prior art

| Work | What it does | Code | Corresponds to, here |
|---|---|---|---|
| Nudge ([arXiv 2106.01492](https://arxiv.org/abs/2106.01492), SIGMETRICS 2021) | FCFS in which a small job may pass a large job that arrived just before it, a bounded number of times. "The first policy to provably stochastically improve upon FCFS" for light-tailed sizes: better at every percentile | — | a bounded reordering of FCFS; not built |
| **γ-Boost** (Yu and Scully, [arXiv 2404.08826](https://arxiv.org/abs/2404.08826), SIGMETRICS 2024) | "γ-Boost operates similarly to FCFS, but it pretends that small jobs arrive earlier than their true arrival times." A job of size s that arrives at a has the *boosted arrival time* a − b(s); "prioritize jobs from least to greatest boosted arrival time"; preemptive and non-preemptive versions. b = 0 is FCFS; a very large boost for small jobs approaches size order. With b_γ(s) = (1/γ) log(1 / (1 − e^(−γ s))) and γ the decay rate of FCFS's response-time tail it is "strongly tail-optimal" in the M/G/1 with light-tailed sizes: no policy has a smaller constant in P[T > t] ~ C e^(−γ t). Section 1.2 is the explanation of what we measure: for light-tailed sizes SRPT's tail decays at a *worse rate* than FCFS's, because a long job can be passed by an unbounded amount of later work. The contribution list says the performance "is robust to using the wrong value of γ or noisily estimated job sizes" | none found | **the reference for the guard**: an order by arrival time minus a function of the estimated work |
| A Gittins Policy for Optimizing Tail Latency (Harlev, Yu, Scully, SIGMETRICS 2025, [PDF](https://ziv.codes/pdf/sigmetrics2025-harlev.pdf)) | The same optimality for unknown or partly known sizes: a Gittins index with a negative discount rate; γ-Boost is its special case for known sizes | — | our case in principle (an estimate with a spread, refreshed after each block; the neighbours' histogram that `gittins.py` uses is such a distribution). Not built |
| **UniBoost**: Beyond Prediction: Tail-Aware Scheduling for LLM Inference (Li et al., [arXiv 2606.18431](https://arxiv.org/abs/2606.18431), ICML 2026) | γ-Boost for LLM serving *without* a length predictor: score = arrival − b_γ(attained service), smallest first, one score for prefill and decode. Priorities change only when the attained service passes k·2^n tokens and a dispatched request cannot be evicted before its next threshold (bounds KV movement). γ is fitted online to the slope of the observed latency tail between P95 and P99. On SGLang / vLLM-style engines (A100) against SRPT with the true lengths (their "TRAIL+"): mean −19%, P99 +35% (their Table 2); "P99 TTLT up to 35–50% lower than SRPT with perfect length prediction". States the limits of the theory for serving: forced preemption by memory, batches, mixed tails | no link found | **the closest precedent**: the same index family in LLM serving, and the same finding (size order loses the tail even with true lengths). Differences: it uses attained service where we have an estimate from the model's signals; autoregressive, token level |
| Learning to rank ([arXiv 2408.15792](https://arxiv.org/abs/2408.15792); code [hao-ai-lab/vllm-ltr](https://github.com/hao-ai-lab/vllm-ltr)) | A starvation counter per scheduling step; at a threshold the request is promoted for a quantum of steps, then demoted. "Mean max_waiting_time is reduced by up to 3.4×" at less than 10% latency in most cases | Apache-2.0 | a skip cap: `("skipcap", K)` in the simulator (Section 10.12: counting skips cumulatively is on the line; a counter that resets when the request runs is not) |
| FastServe ([arXiv 2305.05920](https://arxiv.org/abs/2305.05920)) | A job that waited longer than a threshold returns to the first queue | — | a sojourn cap, `("cap", T)` (Section 10.12: hard caps are not monotone) |
| DWS ([arXiv 2610.00499](https://arxiv.org/abs/2610.00499)) | The predicted cost of a waiting request is discounted 10% per 30 s | — | B. **It is γ-Boost with γ = ln(1 / 0.9) / 30 s = 0.0035 /s wherever γ × work is small** (Section 6.6) |
| A Tale of Two Traffics: Optimizing Tail Latency in the Light-Tailed M/G/k (Yu, Scully et al., SIGMETRICS 2026, [PDF](https://ziv.codes/pdf/sigmetrics2026-yu.pdf)) | γ-Boost with k servers: tail-optimal in heavy traffic; "in lighter traffic, γ-Boost can be worse than FCFS", more so the more servers there are; a variant that gives large jobs more priority | — | our server runs 32 requests per forward: the amount of reordering should shrink when the queue is short, which the rule of Section 6.6 does by itself. Paper not read beyond the abstract |
| Fluid Limits for Shortest Job First with Aging ([arXiv 2011.07758](https://arxiv.org/abs/2011.07758)) | Analysis of SJF whose priority is "initially dictated by its size and is updated as time elapses" (SJFA) | — | the theory of aging rules; abstract only |

### 6.3 What this says

- **A's P99 is the textbook behaviour of size order, not a defect of our predictor.** Our sizes are light-tailed (the output length is capped; the total forwards of a request have a coefficient of variation of 1.0), which is the case where FCFS has the best possible decay rate and SRPT a worse one. The Oracle has the same tail (Section 10.12), and UniBoost reports the same on real LLM traces.
- **The principled guard is an order by arrival time minus a boost that grows as the estimated work shrinks.** Additive aging ("priority − β × sojourn", Section 10.12) is a member of the same family: it orders by arrival + s / β, a linear boost. γ-Boost's boost is logarithmic in s. So the earlier line already contained a Boost policy, and the question for the simulator is whether the logarithmic shape moves the line.
- **A practical point for the engine:** a boosted arrival time changes only when the estimate changes (after a block), like A's priority. Multiplicative aging changes with time and has to be sent again and again (B sends aged priorities once per second in `src_q7`).
- γ from the tail slope of the measured FCFS runs (UniBoost's estimate, job 3594643): 0.064 / 0.089 / 0.095 per second (BurstGPT W2, W1, Azure code), 0.14–0.22 under Poisson arrivals.

### 6.4 Plan (reference: Yu and Scully's Boost; adapted as stated)

1. Simulator, done: guard `("boost", γ, seconds per forward of one row, kind)` in `simulate_steps` (`tools/sched/sim_online.py --boosts γ ...` with `--compare-probe`). **Adapted:** the work s of a request is the *estimate* A already has (kNN, refreshed after each block), in seconds of the whole server (forwards × forward time at 32 rows / 32), and the boost follows the estimate of the *remaining* work (the reference fixes the boost by the size at arrival; rows for the true total and the true remaining work are there to separate the two changes). Rows for other aging rates and for additive aging (`--cmp-adds`) run on the same engine model. Checked on a made-up case (`tools/sched/check_sim_guards.py`): γ → ∞ gives FCFS's latencies exactly, γ → 0 SRPT's.
2. Sweep on the six schedules with the cost model of job 3594643 (CPU jobs 3595750, 3595814): mean against P99 for γ, aging rates, additive rates → dev_guide Section 10.31. **Result: with the same estimate the three guards give the same mean at the same P99 within 1.5%; γ-Boost is 2–6% better only where the P99 is held within 10% of FCFS's; the true work in place of the estimate is worth 5–37%.**
3. Engine only if the simulator shows a better line than aging: the priority sent to the native scheduler is the boosted arrival time; nothing else changes. **Not started: the line is the same** (step 2).
4. **No precedent, as far as found:** Boost with a size estimate that is refreshed during service, and Boost on a server that runs 32 requests per forward with a resident limit (UniBoost names batches and memory as outside the theory, too).

### 6.6 The guard built on the engine: Boost with γ from the work in the system (2026-10-13, user request: "the mechanism you think best, or an optimization of it")

**What the simulator comparison left to decide.** Section 10.31: with the same estimate, γ-Boost, additive and multiplicative aging give the same mean at the same P99. The reason for two of them is exact: multiplicative aging orders by p × (1 − a)^(sojourn / period), which is the order of arrival + log(p) / θ with θ = −ln(1 − a) / period, and γ-Boost's boosted arrival time is arrival + log(1 − e^(−γ s)) / γ ≈ arrival + log(γ s) / γ for γ s ≪ 1. **DWS's aging is γ-Boost with γ = 0.0035 /s** (requests here have at most a few seconds of work, so γ s < 0.01); the two differ only where γ s is not small, near FCFS. So the family is settled, and what is left is its one constant, a time: 1 / γ = 285 s for DWS. The simulator shows why a constant is the weak point: the γ that holds the P99 at 0.9× of FCFS's is about 0.006 /s in the heavy burst and about 0.035, 0.045 and 0.07 /s in BurstGPT W1, Azure code and Poisson 1.0 (read off between the swept values), a factor of ten; and 1 / γ is each time close to the mean latency under FCFS (about 167 against 165 s, 29 against 26 s, 22 against 20 s, 14 against 14 s).

**Reference followed.** Yu and Scully's policy (the boosted arrival time and the boost function, unchanged) and their choice of γ, the decay rate of FCFS's waiting-time tail. In heavy traffic that tail is exponential with mean equal to the mean wait (Kingman's approximation), so γ ≈ 1 / (mean FCFS wait). UniBoost estimates the same quantity online from the P95–P99 slope of finished requests' latencies.

**Adapted.** γ(t) = c / (W(t) + 1 s), where W(t) is the estimated work of all requests in the system in seconds of the whole server: the sum of A's estimates of the remaining forwards × the time of a forward of a full batch per row. W(t) is the wait a request arriving now would have under FCFS (the virtual waiting time); the scheduler can compute it because it has an estimate for every request, which a prediction-free scheduler such as UniBoost does not. c = 1 is the reference's γ read off the present queue instead of a long-run average; c is the one knob (c → ∞ FCFS, c → 0 the order of the estimates), and it has no unit. A bursty trace has no stationary decay rate; the present backlog is what a request faces. When the queue is short, γ is large and the order is arrival order, which is also what the M/G/k paper asks of Boost with many servers in light traffic.

**No precedent, as far as found:** γ from the estimated work in the system; γ-Boost on an estimate that is refreshed after each block (Section 6.4); the identity of DWS's aging with γ-Boost is not stated in either paper.

**Tried and dropped (simulator, a made-up case):** γ fixed per request at its arrival (so that a key never moves): later arrivals of a growing queue get larger boosts than earlier ones by more than their arrival gap, and for small c the order turns into last-come first-served (mean and P99 both worse than SRPT). One γ for all requests at any time does not have this problem.

**Simulator** (dev_guide Section 10.32, CPU job 3595902): as one setting for all schedules the rule gives 3–6% more of the mean than a fixed γ or aging at the same worst-case P99 (the worst of the four schedules with a queue), and at c = 1 the P99 is 0.79–0.90× of FCFS's in all four with 1.47 / 1.27 / 1.25 / 1.11× of the mean; a fixed γ tuned per schedule is within 4% of it and worse by 2–10% in the heavy burst.

**Engine.** `--policy-boost C` (and `--policy-boost gamma=G` for a fixed γ), `scheduling/policy.py` (`boost`, `parse_boost`, `RequestPolicy._boosted`): the priority sent to the native scheduler is the boosted arrival time in seconds since the policy started; W is read once per second and every key is sent again then (the mechanism aged priorities already use), a request whose own estimate changes in between is sent at once with the γ in force. No native change. Tests: `test/runtime/test_sched_policy_boost.py` (the formula, the limits, the reordering window, what is sent when, the order equal to aging's for small γ s, γ following the queue, the native scheduler's admission order). The GPU run is queued (dev_guide Section 10.32).

### 6.5 Not found, or not checked

- Code of γ-Boost's simulations or of UniBoost.
- UniBoost's appendix (its Algorithm 1, the details of the γ update) and its heavy-tailed follow-up were not read.
- Nudge-K / Nudge-M and the negative-discount Gittins index are not built.
- No result for a batch server with a resident limit; the M/G/1 statements above are about one job at a time.

## 7. The time to the first block under the guard (survey 2026-10-14, for dev_guide Section 6.8 part B item 3; user: "B2跑完继续做B3"; **simulator result: Section 7.6, dev_guide Section 10.35; V3 built on the engine 2026-10-14, not run on a GPU**)

### 7.1 The problem in FluxServe terms

The Boost guard (Section 6.6) orders requests by arrival time minus a boost that grows as the estimated remaining work shrinks. A new request has the largest estimate it will ever have, its whole output, so its first block waits behind older requests whose boosted keys are earlier.

The simulator measured this on the 16 schedules with a tail problem (dev_guide 10.33). TTFB P90 at c = 1 is 0.28–1.03× of FCFS's, against A's 0.06–1.00×. In BurstGPT W1 at 0.9 it is 25.1 s, against 47.7 s for FCFS and 2.7 s for A.

A with first block first (`--policy-first-block`; simulator rows "A: SRPT, first block first") serves a new request's first block before any started request continues. Can the guard give the first block back without losing its P99?

### 7.2 Prior art

| Work | New work against work in flight | Code | Here |
|---|---|---|---|
| SGLang, autoregressive scheduler (`get_next_batch_to_run`, v0.4.6) | "Run prefill first if possible": a new prefill batch runs before the decode batch | [scheduler.py v0.4.6](https://github.com/sgl-project/sglang/blob/v0.4.6/python/sglang/srt/managers/scheduler.py) | new work first (the first token; here the first block) |
| vLLM V0 scheduler | `_schedule_default`: "First, it batches as many prefill requests as possible. And it schedules decodes." `_schedule_chunked_prefill`: "Decoding should be always scheduled first by fcfs." The two modes are the two sides of the trade | [scheduler.py v0.6.6](https://github.com/vllm-project/vllm/blob/v0.6.6/vllm/core/scheduler.py) | both orders exist as modes; neither is bounded by a tail guard |
| Sarathi-Serve ([arXiv 2403.02310](https://arxiv.org/abs/2403.02310), OSDI 2024) | chunked prefills and "stall-free schedules that adds new requests in a batch without pausing ongoing decodes" | [microsoft/sarathi-serve](https://github.com/microsoft/sarathi-serve) | work in flight first, new work in the remaining budget; FluxServe's `decode_with_prefill` mixes in the same spirit |
| SGLang dLLM scheduler mixin (main, `srt/dllm/mixin/scheduler.py`) | requests already staged (in flight) before new incoming ones, FIFO up to `max_running_requests` (read through a summary of the source, not line by line) | [dllm/mixin/scheduler.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/dllm/mixin/scheduler.py) | the dLLM reference gives no priority to a first block |
| FastServe skip-join MLFQ (Section 3.2) | a new job joins the highest queue whose quantum covers its first iteration | — | new work first, by queue level |
| UniBoost ([arXiv 2606.18431](https://arxiv.org/abs/2606.18431), Section 3.2) | Φ = arrival − b_γ(w̃) with w̃ = max(attained service, prefill length). A new request is boosted by its prefill length, so it is not first unconditionally, and its boost shrinks as it receives service | no link found | **the closest**: a bounded priority for new work, from the same boost function, with a small "work" standing for the new request |
| FB / LAS and SOAP (Scully, Harchol-Balter, Scheller-Wolf, [arXiv 1712.00790](https://arxiv.org/abs/1712.00790), SIGMETRICS 2018) | FB serves the least attained service first, so new jobs go first. SOAP gives the mean and the transform of the response time for any priority that is a function of a job's descriptor and age, e.g. "first quantum first, then by size" | — | the theory of age-dependent ranks; Boost's key (arrival time minus boost) is not a SOAP rank (abstract and talk only) |
| Gittins index for the tail (Harlev, Yu, Scully, SIGMETRICS 2025; Section 6.2) | for unknown sizes the tail-optimal index depends on age | — | our estimate at admission is weak (Kendall τ 0.33 at admission, 0.62 after the first step, dev_guide 10.29), so ranking a new request by it is the weak point; age-dependent ranks are the principled answer (not built) |

### 7.3 What this says

- **Serving systems pick one side of the trade as a mode.**
  - New work first, for the time to the first token: SGLang's autoregressive scheduler, vLLM V0's default, FastServe.
  - Work in flight first, for the inter-token latency: vLLM with chunked prefill, Sarathi-Serve, SGLang's dLLM scheduler.
  - None of them, as found, bounds the priority of new work by a tail guard.
- **UniBoost is the exception and the reference.** New work gets its priority from the same boost function through a small effective work (the prefill length), so γ sets how far a new request can pass older ones.
- **Two variants to test in the simulator,** both under the guard with γ = c / W:
  - *V1, first block first, then Boost.* A request's first block has top priority, in arrival order among new requests, as in A's first block first and in prefill-first scheduling. It is unbounded: in a burst every new first block passes every started request.
  - *V2, the first block boosted as its own job.* This is UniBoost's floor adapted to blocks. While a request has no finished block, the work in its boost is the estimated work of its first block, min(its estimate, F), with F the mean forwards of a first block in the calibration traces; afterwards it is the request's estimated remaining work. A new request passes an older one only within the difference of their boosts, which scales with 1 / γ = W / c.
- In both variants W, the work in the system the guard reads, keeps every request's full estimate.

### 7.4 Plan (references: UniBoost's effective work for V2, prefill-first scheduling for V1)

1. **Simulator.** The guard ("boostw", ...) gets a first-block mode: none, top (V1), or a boost on the first block's work (V2). Rows at c = 1 and 2 for both variants, on the 34 schedules of dev_guide 10.33–10.34, next to A, A with first block first, B with first block first, c = 1 alone and FCFS. Compare TTFB P90, P99, mean and per-token latency.
2. **Engine,** only if a variant brings the TTFB P90 much closer to A's while its P99 stays within the simulator's error of c = 1's. The policy already has a first-block rule for A (`--policy-first-block`); `--policy-boost` excludes it today.
   *Thresholds, written on 2026-10-14 while CPU job 3598478 ran and before any of its output was read.* Over the schedules with a tail problem, a variant at c = 1 qualifies when all three hold:
   - the median of its TTFB P90 (relative to FCFS's) is at most half of c = 1's;
   - its worst P99 ratio is ≥ 0.75 and its median P99 ratio is within 0.04 of c = 1's (0.04 is the simulator's measured error on the ratio, dev_guide 10.27);
   - its geometric mean of the mean ratios is within 3% of c = 1's.
3. **No precedent found** for a first-block priority bounded by a tail guard in a diffusion LLM server.

### 7.6 Result (simulator, dev_guide Section 10.35; CPU jobs 3598478, 3598484)

- **V2 is V1 here.** With remaining estimates of hundreds of forwards and 1 / γ = W / c of tens to hundreds of seconds, the bounded boost of a first block exceeds every older resident's.
- **V1 fails two of the three thresholds.** A request without a finished block also waits for admission, so "first block first" admits in arrival order. The guard loses 10% of its mean (1.249 → 1.124×), mostly in the heavy bursts, and the TTFB P90 median falls only from 0.65 to 0.54 of FCFS's. A's first block first in arrival order loses in the same way.
- **V3, designed after reading V1's result,** keeps the guard's order for admission and among new requests and puts first blocks first among the residents only. In the simulator, as in A with first block first and new requests by estimate, this is the policy's key with a top class for requests without a finished block. The TTFB P90 median falls from 0.65 to 0.34 of FCFS's (0.69 → 0.32 with the mask vector) at the same mean (+0.6%; −1.5% with the vector) and the same P99 (worst −0.01).
- **Against the thresholds of 7.4.** V3 meets all three with the mask vector. With the token prior it misses the TTFB one by 0.016.
- **The reference V3 follows** is SGLang's autoregressive scheduler: the waiting queue is ordered by the scheduling policy, and "prefill first" applies to the admitted requests. Here the policy is the guard and the first block plays the prefill's role.
- **Request orders (CPU job 3600081, dev_guide Section 10.35 "Request orders").** Over six request orders on the six engine schedules, V3 never moves the guard's mean or P99. Its TTFB cut depends on how much of the time to the first block is the wait behind older residents rather than for admission: Azure code 0.38–0.59× of c = 1's, Poisson 1.0 1.9 s in every order, BurstGPT W1 0.59× in order 0 but 0.85–0.92× in orders 1–5, W2 unchanged. Order 0 is V3's best draw on these schedules.
- **Engine: built 2026-10-14** (dev_guide Section 10.35 "On the engine"). `--policy-boost C --policy-first-block` sends the boosted key minus 10^9 for a request without a finished block, so the native scheduler (priority a double) admits and runs in V3's order. W keeps every estimate. CPU-tested (CPU job 3600061); not run on a GPU (E9).

### 7.5 Not found, or not checked

- The code of Sarathi-Serve and of UniBoost. UniBoost's TTFT table was read through a summary only.
- The SGLang dLLM mixin was read through a summary of the source, not line by line.
- SOAP's analysis of "first quantum first" hybrids was not read beyond the abstract.

---

## 8. Engine version 2, part 1: the tuned MoE tables and FA4 reading KV pages on SM120 (survey `optimize.md` Sections 1.4–1.5, 2026-10-14, removed 2026-10-15 and kept in git at `df82acc`; built the same evening on the user's request, "先把MoE调优表和gather裁剪实现了，gather裁剪可以用上游的那个方法"; dev_guide Section 10.37; **not run on a GPU**)

### 8.1 The problem in FluxServe terms

- **MoE tiles.** The fused MoE kernel looks for `fused_moe_triton/configs/triton_3_6_0/E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition.json` and finds no `configs/` directory, so every engine run used Triton's default tiles. At 32 rows (M = 2048 tokens) those are 64/64/32 with GROUP 8, and both GEMMs use them. 114 of the 116 server logs under `m1/` and `m3/` carry the warning; the other two stop while loading weights. The routed experts are the largest part of the forward: a weight-stream floor of 19.2 ms of 44.2 ms (`optimize.md` Section 1, in git at `df82acc`; *analytic*).
- **FA4's gather on sm_120.** The FA4 build in the image rejects a page table on SM120, so `layers/attention/fa4.py` copies every row's full page table before each call: `max_model_len` tokens of K and V per row and layer, while the kernel reads only `seqused_k` of them. Measured slope 2.3e-5 ms per row × token of `max_model_len` (job 3582303, dev_guide Section 10.3): about 1.9 ms per forward of 32 rows at 2560, and about 48 ms at the 65536 of the LLaDA2.2 serving doc (extrapolated).

### 8.2 Prior art

| Source | What it does | Link |
|---|---|---|
| SGLang #26496 (merged 2026-06-04), "Changes for SM120 perf and usability for NVFP4" | Adds the tuned tables for this GPU, E = 256, N = 512, Triton 3.6.0: one for the first GEMM, one (`_down`) for the second. Reports "Fused MoE speedup: approximately 25%" on Qwen3.6-35B | [PR](https://github.com/sgl-project/sglang/pull/26496), [tables](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0) |
| SGLang `fused_moe_triton_config.py` (main `3b5ae4e`, 2026-10-15) | `down_moe` file suffix; Triton versions searched on disk, newest first; without a down table the first GEMM's tuned table is reused; the down config's `BLOCK_SIZE_M` is set to the first one's, because both GEMMs share one `moe_align_block_size` sort. With deterministic inference on it returns the default tiles (no reason given in the code) | [file](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py) |
| SGLang tuner | The script that produced the tables | [benchmark/kernels/fused_moe_triton](https://github.com/sgl-project/sglang/tree/main/benchmark/kernels/fused_moe_triton) |
| SGLang's TMA variant of the fused MoE kernel (read 2026-10-15 in the DeltaAI clone `/work/nvme/bekz/mwang26/sglang-prhead`, `ad7cd11d`, 2026-07-20: `python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py`, `srt/layers/moe/moe_runner/triton_utils/fused_moe.py`, `benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton_sep.py`) | Used only for the down GEMM, and only when its table entry has `USE_TMA`. The down GEMM then reads A and B through Triton `TensorDescriptor`s; B's descriptor is cached per weight tensor, and a Triton allocator is set once per process. For A, the first GEMM writes its output in sorted, padded order (`c_sorted`), with `min(M·topk, E+1)·(BLOCK_SIZE_M−1)` extra rows, so that each down tile of A is contiguous. The variant is enabled whenever `triton.tools.tensor_descriptor` imports, with no check of the GPU. The tuner times the down GEMM with and without TMA for every config on every GPU, and writes `USE_TMA: true` only when TMA is faster | — |
| SGLang #35374 (commit `dc10483`), H200 tables, Triton 3.6.0 | bf16 tables for E = 256, N = 512, tuned for Qwen3.6-35B-A3B-BF16; all 9 down entries have `USE_TMA: true`. It reports per-GEMM times against the previous tables (H200, M = 1024: up 242 µs, down 131 µs after tuning). It reports no times with TMA against times without it | [PR](https://github.com/sgl-project/sglang/pull/35374) |
| flash-attention #2348 (open since 2026-03-13; restructured 2026-07-16), "Add SM120 kernel-level paged KV cache support" | The SM80-derived SM120 forward reads K and V through the page table: per-row pointers from the table, `cp.async` copies per row, `num_stages = 2` to overlap the table lookups with the MMAs; `seqused_k` required. Stacked on #2336 (SM120 split-KV, open); its own commit is `549649c`. Author's checks on sm_121a: paged output bit-identical to dense (D 64 / 128, pages 16 / 32 / 64, causal, GQA); paged 0.98–1.19× dense time in decode at page 64. 2026-10-14, an outside check of the PR's head on 8 × RTX PRO 6000: "bitwise exact, max diff 0.00e+00" with shuffled pages (b = 2, s_q = 256, s_k = 1024, h = 8, d = 128) | [PR](https://github.com/Dao-AILab/flash-attention/pull/2348), [commit 549649c](https://github.com/blake-snc/flash-attention-dao/commit/549649cd8ec14f3f63d4dbf7baa145afa234491d) |
| flash-attention #2996 (opened 2026-10-14) | FP8 with paged KV on SM120; refers to #2348 for bf16 | [issue](https://github.com/Dao-AILab/flash-attention/issues/2996) |

### 8.3 What this says

- **Tables.** SGLang has them for exactly this GPU, E, N and Triton version, and its loader has the down-table logic ours lacks. SGLang switches tuned tables off for deterministic inference. Our reading of our kernel is that the tiles do not change the order of each sum (dev_guide Section 10.37), but that rests on the compiler, so the bits are a GPU check.
- **TMA** (2026-10-15, after the user asked whether a kernel could replace the warning of dev_guide Section 10.38).
  - Here only Hopper tables ask for TMA. All 37 entries of the PRO 6000 down table have `USE_TMA: false`. For this GPU, E and N, SGLang's tuner therefore never found TMA faster (its K is unchecked, see Section 8.5). All 9 entries of the H200 down table have it true.
  - A port to our kernel would take about 100 lines (estimate): the kernel's loads, the descriptors on the host, and the first GEMM's sorted output. The tiles and the order of the K loop would not change, so the bits should not change either; a GPU would have to confirm that.
  - The port would change nothing on the PRO 6000. Its gain on Hopper is unmeasured: the down GEMM is about a third of the two GEMMs' time (#35374), and the tables without TMA already gave +13.4% on a GH200.
  - Built later the same evening, after the user said Hopper is the core platform. GPU check: job 3390695 (`dev_guide.md` Section 10.39).
    - The variant is exact, but capacity is −0.05%: the activation over the padded rows costs what the down GEMM saves (−10% at 32 rows).
    - Reading only B through TMA, in the first GEMM, gains 2.4–5.5% from M = 1024 on.
  - Compiled offline for sm_90 (Triton 3.6.0), our pointer variant has no async copies and only one stage of shared memory; the TMA variant has three stages. That is the reason to expect a gain on Hopper.
  - The cost is that the activation runs over the padded rows too (32,575 instead of 16,384 rows at 32 rows of 64; *analytic*). SGLang's activation can skip blocks by `expert_ids`; ours cannot.
- **Paged KV.** Upstream's fix exists, has been checked bit for bit on our GPU model by someone else, and is not merged: the PR conflicts with main, and the image's FA4 (`e9515d5`, 2026-10-03) is 63 commits past the PR's base (`2402cb0`, 2026-07-14). Upstream has since moved the SM80/SM120 kernel body under `if work_tile.is_valid_tile:`, so the commit has to be ported by hand.

### 8.4 What was built (references: SGLang's loader and tables; the paged commit of flash-attention #2348; adapted as stated)

1. **Tables**, copied unchanged from SGLang commit `e76d362` (`configs/README.md`), and SGLang's loader logic for them (`fused_moe_triton_config.py`, `fused_moe.py`). *Adapted:* `USE_TMA` is dropped from table entries, because our kernel has no TMA variant (all of them are false). 2026-10-15: the down GEMM now has SGLang's TMA variant, and the down entry's `USE_TMA` selects it (Section 8.3, `dev_guide.md` Section 10.39). The tables are read only with `--moe-tuned-configs`, while SGLang reads them whenever they are present. That way one tree can run the engine under test and the new one.
2. **FA4 paged KV on SM120**: `docker/patches/fa4-sm120-paged-kv.patch` is commit `549649c` ported onto `e9515d5`. *Adapted:* `FastDivmodDivisorV2` is the name upstream uses now; `num_stages = 2` is applied only when a page table is passed (the PR applies it to dense KV too), so dense calls compile as before; the split-KV commit is left out, and SM120 keeps `num_splits == 1`. `paged_kv.py` needs no change, since upstream already has the PR's fix of `page_entry_per_thread`.
3. **Delivery without a new image**: `docker/fa4_paged_overlay.sh` copies the image's `flash_attn/cute`, applies the patch and writes `SOURCE.txt`. The image's FA4 is an editable install that maps `flash_attn.cute` only, so the overlay wins when it is first on `PYTHONPATH`. `--fa4-sm120-paged-kv` makes the FA4 runner check that the loaded FA4 has the paged path, then pass the page table and the cache to every layer.

### 8.5 Not found, or not checked

- The hidden size of the model SGLang tuned on (the K of its runs), against our 2048.
- Why SGLang turns the tables off for deterministic inference.
- The down GEMM's time with TMA against its time without TMA, for this shape on any GPU. The H200 table records only which of the two was faster.
- #2348's speed on the RTX PRO 6000: only DGX Spark timings and one outside bit-identity check were found.
- Whether Triton on sm_120 always folds `accumulator += tl.dot(a, b)` into the MMA chain (the argument for exact tables).

## 9. Two more models: plans for the editing decoders (LLaDA2.2-mini) and continuous batching for Diffusion-Gemma (user request 2026-10-18: "在pro6000上跑一下llada2.2mini，diffusion gemma的结果，跟fcfs对比"; the user chose both engine changes first: "先补 continuous batching", "先把 plans 扩展到编辑解码器"; dev_guide Section 10.43)

### 9.1 The problem in FluxServe terms

- **LLaDA2.2-mini** decodes with `levenshtein_joint` (M2T with a transfer schedule, T2T edits, DELETE / SPLIT tokens), whose step keeps per-row state across the forwards of a block (`LevenshteinRowState`, `DecodeEditBudget`). `run_decode_plan` refused such decoders, because a plan can pause a block and the block-synchronous loop makes that state anew for every plan.
- **Diffusion-Gemma** (26B-A4B, canvas 256, FlashInfer only) had FluxServe's static request batches only (`DefaultSchedulerAdapter`: groups of `max_num_seqs` generated to the end, the next group waits). `--request-policy` needs the paged native scheduler, which Gemma refused. Its sampler is stochastic (random initial canvas, categorical samples, renoise tokens) and drew from the global torch RNG, so what a request generates depended on what ran before it.

### 9.2 Prior art

| Source | What it does | Link |
|---|---|---|
| vLLM, DiffusionGemma (model runner v2, blog of 2026-06-10) | Continuous batching: requests at different stages share forwards; a canvas is rescheduled until it commits; encoder (commit) mode is causal and writes KV, decoder (denoise) mode is bidirectional and reads it; per-request causal flags in one batch (`DiffusionGemmaModelState.prepare_attn`); the commit re-initialises the canvas (`_compiled_sample_step`). Built on the RFC that reuses the speculative-decoding path for dLLMs | [blog](https://vllm.ai/blog/2026-06-10-diffusion-gemma), [RFC #36155](https://github.com/vllm-project/vllm/issues/36155), [module docs](https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/diffusion_gemma/) |
| SGLang, DiffusionGemma cookbook | Served through SGLang's dLLM framework, `--dllm-algorithm Gemma4Renoise`, eager mode, unchunked prefill, block-level streaming (one canvas per chunk) | [cookbook](https://docs.sglang.io/cookbook/autoregressive/Google/DiffusionGemma) |
| SGLang dLLM framework (LLaDA2.0) | Blocks ride on chunked prefill: several diffusion blocks per scheduling round | [LMSYS blog](https://www.lmsys.org/blog/2025-12-19-diffusion-llm) |
| This tree: the Nemotron paged FA4 runner (`runners/nemotron/fa4.py`) | `execute_paged_forward_plan` for a model whose canvas starts after the whole prompt: `full_prompt_prefill`, one canvas per plan and request, denoise forwards and a commit | in tree |
| This tree: Nemotron / I-DLM per-request sampling (`decoders/nemotron.py` `NemotronSampling`) | One `torch.Generator` per request, seeded with the request's `seed` | in tree |
| This tree: `runners/llada/plan_decode.py` (dev_guide 10.26) | Per-KV-slot device state that survives plan boundaries (`PlanState`), after SGLang's `FutureMap.dllm_block_tokens_buf` (sglang#40756) | in tree |

In the sources above, nothing runs LLaDA2.2's editing decoder with step-level refill (plans shorter than a block): FluxServe decodes a block to the end in one scheduling round, and SGLang's dLLM framework schedules whole blocks. A wider search (SGLang's own LLaDA2.2 code, other engines) was not made.

### 9.3 What was built (dev_guide Section 10.43)

1. **Plans with editing decoders**: `PlanState` owns the edit budget and the LLaDA2.2 row state for every KV slot and resets a slot's rows when a request takes it (both reset themselves only when a block finishes or its start changes). The FA4 runner opts in (`plan_editing_decoders`). The block statistics and the decode trace read the decode graph's logits when the decoder's step runs inside the graph. *No precedent* for the plan part (9.2).
2. **Block statistics with -inf logits**: the editing decoders' step inside the graph sets the mask token's logit to -inf, which gave NaN entropies (0 · -inf); a logit of -inf now adds 0 (0 log 0 = 0).
3. **FA4 paged prefill without the vocabulary head**: the prefill's logits were never read; they were a float32 tensor of rows × max prompt × 157k.
4. **Diffusion-Gemma continuous batching** (`runners/diffusion_gemma/serving.py`), following vLLM's design and the Nemotron paged runner: full-prompt prefill; one canvas per plan and decode row; converged rows leave the denoising forwards; a commit forward per plan; one spare sequence id for the decode graphs' padding rows. *Adapted:* block-synchronous plans (a canvas runs to its commit inside one plan), where vLLM can interleave stages of one canvas across steps.
5. **Per-request random streams for Diffusion-Gemma** (after Nemotron's `NemotronSampling`): the request's `seed` seeds a generator; only active rows draw; the static path does the same when requests carry seeds, which makes the two comparable text for text. Rows are processed `gemma_row_chunk` at a time (the vocabulary-wide float32 temporaries are about 1 GiB per row; static batches of 16 ran out of memory in job 3610177).
6. **Diffusion-Gemma block statistics**: the LLaDA decode-trace fields over all canvas positions (a canvas has no masks), `committed` = accepted samples, the commit forward as the step without live positions.

---

## 10. What OSDI serving papers and dLLM serving papers evaluate, and what our experiments still lack (survey 2026-10-18; user: "阅读几篇osdi serving方向和其他（eurosys，mlsys）dllm serving的paper，然后总结一份实验要求出来，看看我们的实验还差什么")

Every paper was read through its evaluation section on arXiv (HTML or abstract page). The notes are what those sections state; where a paper does not say something (error bars, for instance), the note says so. Section 3.2 and 4.2 list the same papers by mechanism; this section is about how they are evaluated.

### 10.1 The papers and their evaluations

*OSDI, LLM serving.*

| Paper | Models | Hardware | Baselines | Workload and arrivals | Metrics | Also evaluated |
|---|---|---|---|---|---|---|
| LMetric, "Simple Is Better: Multiplication May Be All You Need for LLM Request Scheduling" (OSDI '26; [arXiv 2603.15202](https://arxiv.org/abs/2603.15202)) | Qwen2-7B (dense), Qwen3-30B (MoE) | 16 H20, vLLM-v1 instances, a Rust router | vLLM's router, Alibaba Bailian's production scheduler (a tuned linear combination), NVIDIA Dynamo, llm-d | five real traces (Qwen chatbot and agent, Kimi agent and tool-agent, a proprietary Bailian coder trace), replayed at half the testbed's maximum rate; a rate sweep | TTFT and TPOT, P50 / P95 / P99; KV hit ratio; load imbalance | indicator ablations; hyperparameter sensitivity of the baselines; simulator accuracy; no error bars |
| DistServe (OSDI '24; [arXiv 2401.09670](https://arxiv.org/abs/2401.09670)) | OPT-13B / 66B / 175B | 32 A100-80GB in 4 nodes | vLLM (TP 1/4/8), DeepSpeed-MII | ShareGPT (chat), HumanEval (code), LongBench (summarisation); Poisson arrivals, rate swept | **SLO attainment** (90%, 99% in the appendix) against rate and against an SLO scale; **goodput**; SLOs per application as TTFT and TPOT (e.g. chat on 66B: 2.5 s and 0.15 s) | ablations; latency breakdown; the simulator within 2% of the system; the placement algorithm's run time |
| Sarathi-Serve (OSDI '24; [arXiv 2403.02310](https://arxiv.org/abs/2403.02310)) | Mistral-7B, Yi-34B, LLaMA2-70B, Falcon-180B | 1 A100 to 8 A100 / A40, TP and PP | vLLM, Orca | openchat_sharegpt4, arxiv_summarization; Poisson, QPS swept | **capacity** = the largest QPS whose P99 TBT meets an SLO, strict (5× a single request's decode latency) and relaxed (25×); median TTFT | chunk-size ablation; each component alone |
| Llumnix (OSDI '24; [arXiv 2406.03243](https://arxiv.org/abs/2406.03243)) | LLaMA-7B, LLaMA-30B (TP 4) | 16 A10 | round robin, INFaaS++, Llumnix without priorities | ShareGPT, BurstGPT and power-law lengths; Poisson **and Gamma arrivals whose CV sets the burstiness**; 10,000 requests per run | mean and P99 of end-to-end, prefill and decode latency; preemption loss; fragmentation; latency per priority class | migration cost; auto-scaling; a 64-GPU simulation of the scheduler's scalability; no repetitions stated |

*Diffusion LLM serving (EuroSys and arXiv; no MLSys paper on dLLM serving was found).*

| Paper | Models | Hardware | Baselines | Workload and arrivals | Metrics | Also evaluated |
|---|---|---|---|---|---|---|
| TeDiServe, v2 titled DiLaServe (EuroSys '27 per its repository; [arXiv 2606.29094](https://arxiv.org/abs/2606.29094)) | LLaDA-8B, Dream-7B, approximate KV cache, block 32 | 16 GH200; an H100 cluster for the accuracy runs | INFaaS, Llumnix adapted to dLLMs, Proteus | BurstGPT timestamps with ShareGPT contents, a 2-hour trace compressed from two months (63,736 requests, peak about 20 req/s); GSM8K, MMLU-Pro and MBPP under Poisson arrivals | **SLO attainment** with the SLO = 5× a single request's latency, swept 3× to 7×; end-to-end latency; benchmark accuracy and an LLM judge (Llama-3.3-70B) | ablation per mechanism; the remaining-steps predictor's error and its effect on attainment; scheduling overhead (3.4% of a step); MILP period; no error bars |
| DWS, "Denoising Surface" ([arXiv 2610.00499](https://arxiv.org/abs/2610.00499)) | **LLaDA2.0-mini (TP 1) and LLaDA2.0-flash (TP 4)** | **RTX PRO 6000**, SGLang 0.5.10; A6000 for transfer | FCFS, PARS (GPU), PARS-Cost (GPU and CPU) | LMSYS-Chat-1M and ShareGPT (cross-dataset); variable request rate; offline synthetic data generation (3,000 requests at once) | end-to-end latency, TTFT, P90; time to finish 1,000 requests; requests done in 3 minutes | cost-model fidelity (MAE, MAPE, R², Spearman, five-fold); predictor accuracy per block; ablations; **cross-dataset, cross-model and cross-hardware transfer**; predictor cost (84 requests/s on one CPU core) |
| dLLM-Serve ([arXiv 2512.17077](https://arxiv.org/abs/2512.17077)) | LLaDA-8B | RTX 4090, L40S | Fast-dLLM, dLLM-Cache, Sparse-dLLM | LiveBench coding, OpenAI summarisation comparison, BurstGPT, GSM8K, HumanEval; 0.1–1.0 req/s | throughput, latency mean / standard deviation / spread; pass@1 and accuracy | component ablation; input- and output-length sweeps |
| BlockServe ([arXiv 2607.08930](https://arxiv.org/abs/2607.08930)) | LLaDA-8B, Dream-7B | one H200 | vanilla, Fast-dLLM | GSM8K, HumanEval, MBPP, MATH, TruthfulQA; **offline batches only** | valid tokens/s, wall time, accuracy, latency by output length | block length 16 / 32 / 64; batch size 1–16; token budget |
| Sangam ([arXiv 2607.04206](https://arxiv.org/abs/2607.04206)) | LLaDA-8B, Dream-7B | — | colocated against hybrid serving | ShareGPT (decode-heavy), arXiv (prefill-heavy) | mean latency | — |
| dInfer ([arXiv 2510.08666](https://arxiv.org/abs/2510.08666)) | LLaDA-MoE and others | 8 H800 | Fast-dLLM; Qwen2.5-3B on vLLM | six benchmarks | tokens/s at batch size 1 | — |
| SGLang's dLLM framework ([LMSYS blog, 2025-12-19](https://www.lmsys.org/blog/2025-12-19-diffusion-llm)) | LLaDA2.0 from day 0; LLaDA2.0-flash-CAP on TP 8 | 8 H20 | SGLang's AR path | — | — | the engine baseline a reviewer will expect for LLaDA2.x |

*Request scheduling with predictions (NeurIPS, ICLR and arXiv; the single-instance scheduling papers, which is what this project is).*

| Paper | Models | Hardware | Baselines | Workload and arrivals | Metrics | Also evaluated |
|---|---|---|---|---|---|---|
| Learning to rank (NeurIPS '24; [arXiv 2408.15792](https://arxiv.org/abs/2408.15792)) | Llama-3 8B, and 70B on TP 8 | 8 A100-40GB, vLLM 0.4.1 | FCFS, MLFQ, the LLM predicting its own length, a classifier | ShareGPT, LMSYS; up to 64 req/s; bursts of 2,000 | mean and P90 per-token latency; throughput of synthetic data generation; **max waiting time** for starvation | **Kendall τ** of the predictor (0.54–0.62); overhead < 2%; batch size 8–128; cross-dataset |
| TRAIL (ICLR '25; [arXiv 2410.01035](https://arxiv.org/abs/2410.01035)) | Llama-3-8B | one A100, vLLM 0.5.0, chunked prefill | FCFS, SJF with a BERT predictor | Alpaca; rate sweep and a burst | mean and median latency, TTFT | MAE per layer; the preemption limit c; overhead 0.03% |
| UniBoost, "Beyond Prediction: Tail-Aware Scheduling" ([arXiv 2606.18431](https://arxiv.org/abs/2606.18431)) | Llama-3-8B, CodeLlama-34B, Qwen-72B | 8 A100; up to 64 H100 | FCFS, Sarathi, **SJF and SRPT with perfect predictions** (LTR+, TRAIL+), MLFQ+ | Azure conversation traces, ShareGPT, S1K reasoning, mixes; Poisson QPS sweeps and replay of bursts | TTFT, TTLT, TBT: mean, P90, P95, **P99, P99.9**; SLO attainment and the SLO scale at 99% | four-step ablation; parameter sweeps; cluster scalability |

### 10.2 What these evaluations require

Read across the tables, a scheduling paper at these venues shows the following. The number of papers is in brackets.

1. **Baselines**
   - The serving stack's own policy (FCFS in vLLM or SGLang) [all].
   - The closest earlier schedulers with their predictors: learned rankers, SJF with a trained regressor, SRPT with an embedding probe [LTR, TRAIL, UniBoost, DWS].
   - A policy without prediction (MLFQ) [LTR, UniBoost].
   - An upper bound with perfect predictions [UniBoost, DWS: Oracle-SJF].
   - For dLLMs, a public dLLM engine as the reference system (Fast-dLLM, dInfer, SGLang) [dLLM-Serve, BlockServe, dInfer].
2. **Several models and sizes, dense and MoE, and at least one model on several GPUs** [all OSDI papers; LTR 70B on TP 8; DWS LLaDA2.0-flash on TP 4; UniBoost up to 72B].
3. **Real arrival traces and real request contents, several applications**: BurstGPT, Azure, production traces; ShareGPT, LMSYS, Alpaca, code and math. Burstiness is varied explicitly, e.g. Gamma arrivals with a set CV [Llumnix].
4. **Load swept up to and past saturation**: latency-against-load curves, and a capacity or goodput read off them [DistServe, Sarathi-Serve, LMetric, UniBoost, TRAIL, LTR].
5. **Metrics**
   - TTFT and TPOT / TBT besides end-to-end latency, at P50, P90 and P99 (P99.9 for a tail claim) [all].
   - **SLO attainment and goodput under stated SLOs**, often a multiple of the single-request latency, with that multiple swept [DistServe, Sarathi-Serve, TeDiServe, UniBoost].
   - For starvation: the maximum waiting time [LTR].
6. **Quality unchanged**: benchmark accuracy (GSM8K, HumanEval, MBPP, MATH, MMLU-Pro), sometimes an LLM judge [all dLLM papers; TeDiServe; LTR].
7. **The predictor evaluated on its own**: τ or Spearman, MAE; feature ablations; cross-dataset (and for DWS cross-model and cross-hardware) transfer; its cost; how scheduling degrades as predictions degrade [LTR, TRAIL, DWS, TeDiServe, UniBoost].
8. **Ablations and parameter sensitivity**: each component on and off; every constant swept [all].
9. **Overhead and scalability**: the scheduler's time per step and as a fraction of a step; its memory; behaviour with many waiting requests or many instances, by simulation if needed [DistServe, Llumnix, TeDiServe, LTR, TRAIL].
10. **A simulator, where used, validated against the system** [DistServe < 2%; LMetric].
11. **Offline batch generation** where scheduling matters for it: time to finish K requests [LTR, DWS].
12. **Repetitions**: most papers show single runs without error bars (LMetric, Llumnix, TeDiServe state none). A tail claim from single runs is the weak point a reviewer picks.
13. **Venue fit.**
    - The OSDI scheduling papers schedule across instances (Llumnix, LMetric) or change the serving architecture (DistServe, Sarathi-Serve).
    - Single-instance request ordering with predictors is published at NeurIPS / ICLR (LTR, TRAIL) or is still on arXiv (UniBoost, DWS).
    - dLLM serving: EuroSys (TeDiServe) and arXiv (dLLM-Serve, BlockServe, Sangam).

### 10.3 Where our experiments stand, requirement by requirement (2026-10-18)

| # | Requirement | What we have (measured on the engine unless marked) | What is missing |
|---|---|---|---|
| 1 | Baselines | FCFS with `decode_with_prefill`; A; B (DWS's aging); the guard (C = 1, 2); Oracle; SJF at admission with our estimate (DWS's discipline); all on LLaDA2.0-mini. LLaDA2.2 and Gemma have FCFS, A and the guard (B and the Oracle only in the simulator). MLFQ only in the simulator | **A trained predictor on the same split** (DWS's MiniLM regressor: no code, so it would be retrained; LTR's OPT-125M ranker: public code); **MLFQ on the engine**; **an external dLLM engine** as a reference for our FCFS (SGLang's dLLM path for LLaDA2.0-mini on the same GPU); B and the Oracle on the newer models |
| 2 | Models and sizes, multi-GPU | LLaDA2.0-mini, LLaDA2.2-mini, Diffusion-Gemma 26B-A4B; M5 adds LLaDA2.1-mini, Nemotron-14B, I-DLM-8B and -32B: seven models, five decoding families, all on one GPU | **No model on several GPUs** (LLaDA2.x-flash at TP 4, as DWS ran it). rtx-small nodes have two PCIe GPUs; a DeltaAI GH200 node has four |
| 3 | Real traces and contents, several applications | BurstGPT (two windows), Azure code, Poisson; GSM8K + BigCodeBench + Alpaca + LMSYS prompts; 20–45 min per schedule, 900–5400 requests | **A conversation trace** (Azure conversation, Mooncake); **burstiness as a variable** (Gamma CV); **results per application** (chat, code, math: computable from the existing logs); **runs longer than 45 min** (needs resampling beyond the 5845 evaluation prompts) |
| 4 | Load sweeps | Fixed points: BurstGPT at 0.5 / 0.9, Azure 0.5, Poisson 0.9 / 0.95 / 1.0 of C; sweeps only in the simulator | **Latency-against-load curves on the engine** (e.g. Poisson 0.5–1.2 C) for FCFS, A and the guard, and a **capacity at an SLO** read off them |
| 5 | Metrics | Mean, P50, P90, P99; TTFB (time to the first block, our TTFT); per-token latency | **SLO attainment and goodput** with stated SLOs (a multiple of the single-request latency, swept): computable from the per-request logs for the fixed points, goodput needs item 4; **P99.9**; **maximum waiting time** |
| 6 | Quality | GSM8K accuracy per run (unchanged within ±0.01 in every run); texts identical one request at a time; the batch check of job 3611702 | Other benchmarks are not scored (BigCodeBench prompts are sent, not graded). For a scheduler that does not change decoding, GSM8K plus the batch check is probably enough; it must be stated as such |
| 7 | The predictor on its own | τ at admission (0.34–0.44), per finished block, held-out and ten-fold; on the engine's own logs; feature studies (dev_guide 10.x) | **The same metrics for a trained predictor on the same split** (the "why train-free" question); **cross-dataset transfer** (calibrate on three datasets, test on the fourth); **scheduling under degraded predictions** (simulator: noise on the estimate, against UniBoost's perfect-prediction baselines); a clean **cost table** (time per admission, per block, per refresh; profile size) |
| 8 | Ablations and sensitivity | On LLaDA2.0-mini: mask vector, first block first, R = 64 / 1024, plan length T, `decode_with_prefill`, the guard's C, B against the guard, SJF at admission against preemption | One **ablation table** for the paper (prior only → + block refresh → + mask vector → + preemption → + guard) on one engine; the pieces exist in separate runs |
| 9 | Overhead and scalability | The guard's refresh 0.08 ms for 300 keys; a priority message 1.3 µs; the policy's share of a plan not measured as such | **The policy's time per plan on the engine** (from the plan timing log, FCFS against A); behaviour with thousands of waiting requests (the heavy burst has 800 live: measurable from the logs); no multi-instance setting |
| 10 | Simulator validated | Yes: means within a few per cent and ratios within about 0.1, predicted before the runs on four engines | — |
| 11 | Offline batch generation | Capacity runs at t = 0 under FCFS only | **Time to finish K requests under each policy** (all requests at t = 0), as LTR and DWS report |
| 12 | Repetitions | Single runs on the engine; six request orders in the simulator. The single Gemma Poisson 0.95 run disagreed with its guard run and with the simulator | **Repeated engine runs** (at least three) of the key cells, with intervals (E5 is prepared in `m3/rebase/submit_next4.sh`) |
| 13 | A widely used framework | FluxServe (FLX-OSS) | Either the policy in SGLang's dLLM scheduler, or at least FluxServe's FCFS shown competitive with SGLang's on the same GPU (item 1) |

### 10.4 What to add, by cost (recommendation)

*From logs that exist, CPU only (a day of work, no GPU):*
1. SLO attainment for every finished run, with the SLO = k × the single-request latency (k = 3 to 7, as TeDiServe) on the end-to-end latency, and on TTFB and per-token latency separately (DistServe's two-SLO form); P99.9 and the maximum waiting time.
2. Results per application (GSM8K, BigCodeBench, Alpaca, LMSYS) from the per-request logs.
3. The policy's cost per plan from the plan timing logs (FCFS against A, same schedules), the profile's size, and the number of live requests per second in the bursts.
4. Simulator: A and the guard under noisy estimates (log-normal noise on the estimate) next to the Oracle, which is UniBoost's comparison with perfect predictions; and cross-dataset calibration of the prior.

*Short GPU runs (hours):*
5. Repetitions (three request orders) of FCFS, A and the guard on the key cells of one or two models: Gemma's Poisson cells and the bursts.
6. One engine load sweep, Poisson 0.5–1.2 C, for FCFS, A and the guard on one model, giving latency-against-load curves and a goodput at an SLO.
7. Offline batch generation: 1000–3000 requests at t = 0, time to finish K, per policy, for a few models.
8. MLFQ on the engine, one model, the six schedules.

*Larger items (days, or the user's call on scope):*
9. A trained predictor baseline on a third split: DWS-style regressor or LTR ranker, its τ and MAE against our prior, and its engine latency. This answers the first question a reviewer will ask about a train-free method.
10. An external engine reference: SGLang's dLLM serving of LLaDA2.0-mini on the PRO 6000 (FCFS and its priority scheduling), or a port of the policy into it.
11. A multi-GPU model: LLaDA2.x-flash at TP 4, on four GPUs (not available on rtx-small; DeltaAI has four GH200 per node). The user left the flash models out because they do not fit one GPU; for OSDI-style breadth it is the largest remaining gap.
12. A second GPU type for the scheduling results (GH200 or H100), as DWS's cross-hardware transfer.
13. Scope: the OSDI scheduling papers work across instances. Routing across instances is outside this project so far. With single-instance ordering as the contribution, the evaluation above matches NeurIPS / MLSys / EuroSys papers better than OSDI's.

### 10.5 Not found, or not checked

- No MLSys 2026 paper on dLLM serving was found; MLSys was searched once.
- BlockServe's and Sangam's full evaluation sections were read only as far as summarised above; Sangam only from its abstract.
- The PARS baseline of DWS was not looked up.
- Whether SGLang's dLLM path runs on sm_120 in our image is not known.

---

## 11. The decode steps of Nemotron-Labs-Diffusion and Diffusion-Gemma from one read of the logits (survey 2026-10-18, 22:55–23:30, while job 3613371 ran; for dev_guide Section 10.51; the user decides after the step profile of job 3613716 which kernel is built: "先 profile，再决定写哪个 kernel")

### 11.1 The problem in FluxServe terms

*Nemotron-Labs-Diffusion* (`runners/nemotron/fa4.py::_run_block_loop`, `decoders/nemotron.py::NemotronThresholdDecoder`):
- After the denoising forward, the runner calls the threshold decoder once per row (`decoder.step(logits[i:i+1], ...)`). Each call runs `argmax`, a `softmax` over the 131k-entry vocabulary of 32 positions in the logits' dtype (bfloat16 output, float32 accumulation), and a `gather`.
- After each call the host reads twice (`has_masks(...).any()`, `eos_is_terminal(...).all()`), so a forward of 32 rows costs 64 host synchronisations. The commit forward reads once more per row (`int(sample_tokens(logits[i, -1]))`).
- `step_stats` (the one-pass Triton kernel of Section 2) reads the logits again for the block statistics; the vocabulary head runs over all 32 positions.
- The rule differs from LLaDA's in three places (the decoder's docstring): the confidence is the bfloat16 softmax, exactly one position is guaranteed (the first maximum of the masked confidences), and predicting the mask token is allowed.

*Diffusion-Gemma* (`decoders/diffusion_gemma.py::_step_rows`, called by `runners/diffusion_gemma/serving.py`):
- Per row and step: a float32 copy of 256 × 262,144 logits divided by the row's temperature, `argmax`, `log_softmax`, `exp`, the entropy (`probs * log_probs`), the statistics, a `multinomial` with the request's `torch.Generator` (one categorical sample per position), a sort and cumulative sum of the 256 entropies (the entropy-bound acceptance), `randint` for the renoised positions, and the self-conditioning input `probs.to(bf16) @ E` (256 × 262,144 times the embedding table). Rows are processed one at a time (`gemma_row_chunk`); the float32 temporaries are about 1 GiB per row.
- The sampler rewrites every canvas position at every step, so its head cannot be restricted, and the self-conditioning product needs every position's full probability vector.

### 11.2 Prior art

*For Diffusion-Gemma's sampler.*

| Source | What it does | Link |
|---|---|---|
| **NVIDIA TensorRT-Edge-LLM 0.10.0**, `cpp/sampler/diffusionGemma/diffusionGemmaSampling.cu` (release commit `0ce6ce258b`, 2026-08-12) | `diffusionSampleAndEntropyKernel`: **one CUDA block per canvas position, one pass over the vocabulary** (stride = block size), keeping (a) the running maximum of the scaled logit and its index, (b) the Gumbel score `l/T − log(−log u)` and its index, and (c) an online entropy state (maximum, Σ exp(l − max), Σ exp(l − max)·(l − max)) with a merge rule for the block reduction; entropy = log Σ − (Σ exp·shift) / Σ. **Stateless random numbers**: `u = SplitMix64(seed ^ row·c₁ ^ token·c₂ ^ offset)`, 24 bits, in (0, 1]; renoise tokens from the same hash without the token term. Inverse temperature clamped at 1000. `diffusionSampleAndUpdateCanvasKernel`: the entropy-bound acceptance with a sort of the canvas' entropies in shared memory, uniform renoising of rejected positions, convergence by a stability window of argmax canvases and the mean entropy, "matching HF DiffusionGemma history semantics". The decoder (`cpp/runtime/decoding/blockDiffusionDecoder.cpp`) advances the random offset by 2 × rows per step (sample, renoise) | [repository](https://github.com/NVIDIA/TensorRT-Edge-LLM), [API page](https://nvidia.github.io/TensorRT-Edge-LLM/latest/cpp_api/sampler/diffusionGemmaSampling.html) |
| TensorRT-Edge-LLM, `tensorrt_edgellm/models/diffusion_gemma/modeling_diffusion_gemma.py` | Self-conditioning is computed **inside the exported engine graph**: `_next_self_conditioning_embeds` = `softmax(logits.float() / T).to(fp16) @ E` times the embedding scale, over the whole vocabulary; the engine takes the previous step's embeds and returns the next ones (two ping-pong buffers in the C++ decoder) | same repository |
| FlashInfer, `flashinfer.sampling.sampling_from_logits(logits, indices, deterministic, generator, check_nan, seed, offset)` | Fused categorical sampling from logits, "equivalent to sampling from logits after applying softmax"; `seed` and `offset` may be per-row tensors so that the call can be captured in a CUDA graph. The algorithm is not stated on the page | [docs](https://docs.flashinfer.ai/generated/flashinfer.sampling.sampling_from_logits.html) |
| FlashSampling (Ruiz et al., [arXiv 2603.15854](https://arxiv.org/abs/2603.15854)) | Fuses Gumbel-max sampling into the LM-head product: logits are computed tile by tile on chip, Gumbel noise added, one maximiser kept per row and vocabulary tile, then a small reduction; exact "because argmax decomposes over a partition"; the logits never reach HBM | [code](https://github.com/FlashSampling/FlashSampling) |
| vLLM, `random_sample` (`v1/sample/ops/topk_topp_sampler.py`) | `q = exponential_()`, `probs.div_(q).argmax(-1)`: the exponential race, i.e. the Gumbel-max trick on probabilities, chosen because it is cheaper on GPUs than an inverse CDF | [docs](https://docs.vllm.ai/en/stable/api/vllm/v1/sample/ops/topk_topp_sampler/) |
| SGLang, DiffusionGemma cookbook (`Gemma4Renoise`) | "runs `max_denoising_steps` reverse steps over the canvas, feeding the previous step's logits back as self-conditioning and emitting the greedy argmax of the processed logits"; `temperature`, `top_k`, `top_p` "are accepted but have no effect"; entropy-bound acceptance; defaults `max_denoising_steps` 48, `entropy_bound` 0.1, `t_min` 0.4, `t_max` 0.8, `confidence_threshold` 0.005, `stability_threshold` 1; "Not benchmarked for speed" | [cookbook](https://docs.sglang.io/cookbook/autoregressive/Google/DiffusionGemma) |
| SGLang [#42099](https://github.com/sgl-project/sglang/pull/42099) (closed; Section 2.2) | BF16 DiffusionGemma on Blackwell: vocabulary statistics as partial reduction, merge and probability-write kernels; the logits copy fused with the softcap; "reduction ordering changes generated sequences"; GSM8K 125 / 128 → 126 / 128 | — |

*For Nemotron's threshold step.*
- Section 2 (LLaDA): SGLang #18810 (one Triton program per position, online softmax with the first index of the maximum) and #33161 (read the logits in the head's dtype); FluxServe's own `decoders/llada/fused_step.py` (`vocab_pass` + `_decide` with exact recomputation near a decision; texts identical, capacity +11 to +12%, job 3594567) and `threshold_step_masked` (the head for masked positions, +3%, job 3595039).
- The reference rule is `_get_transfer_index` in the checkpoint's `modeling_nemotron_labs_diffusion.py` (cited by `NemotronThresholdDecoder`); SGLang's batched JointThreshold (#34122, Section 2.2) replaces a per-row loop by tensor operations over the batch.

### 11.3 What this says

- **Diffusion-Gemma: the pass has a direct reference.** TensorRT-Edge-LLM computes the argmax, a Gumbel-max sample and the entropy in one read of each position's logits, with random numbers that are a pure function of (seed, row, token, offset). Taking the seed per request and the offset per step keeps a request's draws independent of its batch, which our sampler gets today from one `torch.Generator` per request. The draws are not those of `torch.multinomial`, so texts change; the check is accuracy and the sampled distribution, as the user agreed (dev_guide Section 10.51).
- **The self-conditioning product has no fused reference.** TensorRT-Edge-LLM leaves `softmax(l / T) @ E` to its engine graph; FlashSampling fuses sampling into the head, not into a product over the probabilities. The plan therefore writes the bfloat16 probabilities once from the pass's maximum and normaliser (a second read of the logits) and keeps cuBLAS for the product. A product with an exponential prologue would save that write and read and has no precedent we found.
- **Nemotron: the port is LLaDA's kernel with another decision.** `vocab_pass` already gives every masked position's first argmax and normaliser. Nemotron decides on bfloat16 confidences, so the exactness argument changes: identical decisions need identical bfloat16 values, i.e. a recomputation of the positions whose float32 confidence lies within a few float32 ulps of a bfloat16 rounding midpoint (about 0.4% of positions at 128 ulps), followed by the reference's own selection expressions on the [rows, 32] tensors. The rest is batching: one host read per step instead of 64.
- **What a kernel cannot fix on Nemotron.** Its plans are block-synchronous (a plan takes its rows through one block, and rows whose block has converged wait for the slowest one): at saturation the capacity run of job 3612456 used 19.6 of 32 rows per forward (dev_guide Section 10.48). The step profile measures time per part, not idle rows.

### 11.4 Plan (to be confirmed by the step profile; new tree `src_q25`, new scripts `m5/inside_model11.sh` and a new submit script)

**Decision rule, written on 2026-10-18 at 23:20, before the profile is read** (`m5/step_profile_report.py`, plans with at least 24 rows for Nemotron and 6 for Diffusion-Gemma):
- Nemotron: the batched step is built if `decode_step` + `stats` + `commit_step` take at least 10% of the plans' time (LLaDA's fused step gained 11–12% of capacity). The masked head, which the user asked for together with it, follows; its share is inside `denoise_forward` and is not measured by this profile (the head is about 5% of a forward's FLOPs at 32 positions, so at most a few percent are expected).
- Diffusion-Gemma: the one-pass sampler is built if `decode_step` takes at least 20% of the plans' time. `decode_step` includes the self-conditioning product, which the kernel keeps, so a share near the product's own time (about 0.38 TFLOP per row) means the pass would gain little.
- Below both thresholds: no kernel; Gemma's formal runs start on the present engine.

1. **Nemotron** (if `decode_step`, `stats` or `commit_step` take a visible share):
   - `nemotron_threshold_step(block, logits, mask_id, threshold)` in `decoders/nemotron_fused.py`: `vocab_pass`, float32 confidences, recomputation of positions near a bfloat16 midpoint by `softmax(row.bfloat16)` on the gathered rows (static shapes, at most `EXACT_ROWS`, overflow counted), then the reference's `transfer` expressions; temperature 0 only (otherwise the per-row step stays).
   - Batched `has_masks` / `eos_is_terminal` (one host read per step) and the commit seeds by one `argmax` over the rows.
   - The masked head only if the profile shows the head's share.
   - Check: decisions position by position on recorded logits (CPU), then texts identical one request at a time against the current runner (GPU).
2. **Diffusion-Gemma** (if `decode_step` dominates, as expected from the per-row temporaries):
   - `gemma_sample_pass` (Triton, one program per canvas position): argmax, Gumbel-max sample of `softmax(l / T_row)`, maximum, normaliser, entropy, top-1 probability, and the EOS probabilities, with a stateless counter-based generator keyed by (request seed, step, position, token); renoise tokens and the initial canvas from the same generator on other streams.
   - The bfloat16 probabilities written by a second pass; `@ E` by cuBLAS as now.
   - The acceptance, history and statistics batched over [rows, 256] without the per-row loop.
   - Checks: the CPU tests in the image (`m3/cpu_check.sbatch`: the kernel's torch path and, in Triton's interpreter, the kernel against the float64 reference of argmax, entropy, top-1 and EOS probabilities; a chi-square test of the sampled tokens on small vocabularies) and the compile check without a GPU (`m3/triton_check.sbatch`, sm_120 and sm_90); then on the GPU GSM8K accuracy against the current sampler, the canvas forwards per request, and the capacity.

### 11.5 Not found, or not checked

- The source of FlashInfer's `sampling_from_logits` (Gumbel or inverse transform) was not read.
- vLLM's and SGLang's serving of Nemotron-Labs-Diffusion in diffusion mode: the model card gives only plain launch commands, without flags for diffusion or self-speculation.
- SGLang's Gemma4Renoise source was not read (only its cookbook page).
- No kernel that fuses the self-conditioning product with the softmax was found.

### 11.6 What was built (2026-10-19, dev_guide Section 10.58), and the reference for each choice

| Choice | Reference | What we adapt |
|---|---|---|
| Argmax, Gumbel-max sample and entropy in one read of a position's logits | TensorRT-Edge-LLM `diffusionSampleAndEntropyKernel` (Section 11.2) | One Triton program per canvas position, lane-wise accumulators as FluxServe's `vocab_pass` (`metrics/block_stats.py`) instead of a CUDA block reduction |
| Stateless random numbers keyed by request, step and position | TensorRT-Edge-LLM (SplitMix64 of seed, row, token, offset; 24 bits) | Philox 4x32-10, Triton's own `tl.philox` (Salmon et al., SC'11), key = the request's 64-bit seed, counter (token // 4, position, canvas << 8 \| step, stream): four tokens per call; 24 bits per uniform as TensorRT-Edge-LLM; the canvas index in the counter, because a request decodes several canvases with the same seed |
| Softcap fused into the read of the head's output | SGLang [#42099](https://github.com/sgl-project/sglang/pull/42099) ("the logits copy fused with the softcap"; closed, not merged) | The model returns the head's bf16 output (`sampler_raw_logits`); the kernel applies `tanh(l / c) c` with CUDA's `tanhf` (libdevice), as torch does on the GPU |
| Division rounded as torch's | — | `tl.math.div_rn` for `l / c` and `x / T`: Triton's `/` on float32 is the approximate `div.full`, which can move a near-tie of the argmax |
| Probabilities written once in bf16 for `probs @ E` (cuBLAS) | TensorRT-Edge-LLM leaves `softmax(l / T) @ E` to its engine graph (Section 11.3) | A second read of the logits writes `exp(x - max) / S` in the product's dtype and sums the entropy from the shifted logits (no cancellation between the maximum and the mean) |
| Acceptance (entropy-bound) over all rows at once | The reference's own expressions | `sort`, `cumsum` and `scatter` on [rows, 256] instead of the per-row loop |

**Nemotron's prefill token budget.** The padded prefill of a plan (`runners/nemotron/fa4.py::_plan_prefill`: every prefilling request padded to the longest prompt in one dense launch) had no bound on its tokens (dev_guide 10.56: CUDA out of memory in the MLP when one long prompt joined many short ones). The bound follows the serving systems that bound a prefill batch by tokens:
- SGLang `--max-prefill-tokens` (default 16384; "the maximum number of tokens in a prefill batch") and `--chunked-prefill-size`, enforced by `PrefillAdder` in [`managers/schedule_policy.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_policy.py) (`rem_input_tokens`, `rem_chunk_tokens`);
- vLLM `max_num_batched_tokens` ([`vllm/config/scheduler.py`](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py)), the token budget of one scheduler step with chunked prefill.

Both count real tokens of a ragged batch; Nemotron's launch is dense and padded, so the budget here counts rows x longest prompt, and the plan's rows are split into length-sorted launches inside the runner (the scheduler's plan is unchanged). Chunking a single prompt is not needed: the model length is 8192 and a prompt alone always runs.

---

## 12. The blend's weights: combining two estimates of the same quantity (2026-10-19, for dev_guide Section 10.57; user: "用这个新blend，最重要的是这个blend得有可解释性和数学公式以及系统解释")

### 12.1 The problem in FluxServe terms

At a block boundary the policy holds two estimates of a request's remaining forwards: the prior of the first two stages less the forwards spent (P_b) and the estimate retrieved from the block statistics (R_b). The blend (1 − w_b) P_b + w_b R_b needs a weight per boundary that is never worse than either input and that can be explained.

### 12.2 Prior art

| Source | What it gives | Link |
|---|---|---|
| Bates and Granger, *The Combination of Forecasts*, Operational Research Quarterly 20(4), 1969 | The weight of two unbiased forecasts that minimises the combined error variance, w = (σ_P² − σ_PR) / (σ_P² + σ_R² − 2σ_PR); a combination can beat both inputs when their errors are not perfectly correlated | [doi:10.2307/3008764](https://doi.org/10.2307/3008764) |
| Wolpert, *Stacked Generalization*, Neural Networks 5(2), 1992; Breiman, *Stacked Regressions*, Machine Learning 24, 1996 | Combination weights chosen on out-of-fold (cross-validated) predictions of the base estimators, so that the weights are not fitted on the estimators' own training data | [doi:10.1016/S0893-6080(05)80023-1](https://doi.org/10.1016/S0893-6080(05)80023-1), [doi:10.1007/BF00117832](https://doi.org/10.1007/BF00117832) |
| Nelsen, *An Introduction to Copulas*, Springer, 2nd ed., 2006 | Gaussian copula: dependence modelled through jointly normal normal scores, whatever the marginals; the conditional expectation is then linear in the scores | [doi:10.1007/0-387-28678-0](https://doi.org/10.1007/0-387-28678-0) |
| Random effects / credibility (the weight of Section 10.54) | w_b = bρ / (1 + (b − 1)ρ): b observations against the population mean; with an informative prior the relevant ρ is the residual one | dev_guide Section 10.54 |

### 12.3 What was taken, and what was adapted

- **Taken:** out-of-fold selection of the weight (stacking), and the two-estimate combination problem (Bates–Granger).
- **Adapted:** the objective is Kendall's τ of the combination (the scheduler orders requests), not the squared error; the weights are chosen per block boundary from a grid that contains 0 and 1, which gives the never-worse property on the calibration estimates. Bates–Granger's minimum-variance weight on log errors was tried and ranks worse (dev_guide Section 10.57).
- **The explanation:** under a Gaussian copula the conditional expectation's share of the retrieval is (c_R − r c_P) / ((1 − r)(c_P + c_R)), from three correlations; it reproduces the trend of the searched weights (0.19 → 0.91 against 0.05 → 0.85 on LLaDA2.0-mini). We found no serving system that combines a static and a refreshed remaining-work estimate this way.

### 12.4 Not checked

- Weights that depend on the block's own statistics (for example the end-of-sequence mass), which might beat the mask vector after one block instead of equalling it.

---

## 13. Sub-block plans for Nemotron-Labs-Diffusion and Diffusion-Gemma (survey 2026-10-19, 02:50–03:30; user: "可以那就做gemma和nemotron的plan，然后实验就改成llada2.2和llada2.1先做"; dev_guide Section 10.60)

### 13.1 The problem in FluxServe terms

Both runners execute a plan block-synchronously: a plan takes its rows through one block (Nemotron, 32 tokens) or one canvas (Gemma, 256 tokens); a row whose block has converged leaves the forwards and its row stays empty until the slowest row of the plan is done; requests join only between plans. At saturation Nemotron runs 19.4 of 32 rows per denoising forward and Gemma 4.4 of 8 (job 3614145's step profiles). A separate commit forward writes the converged block's clean (causal) KV: Nemotron launches one whenever some rows have just converged, Gemma one per plan; they take 13.6% and 4.2% of the plans' time.

**What filling the rows can give** (job 3614145's step profiles, forward time against rows per forward, weighted least squares): Nemotron t = 21.0 + 3.30 · rows ms per denoising forward, so full rows (32 against 19.4) give ×1.11 on those forwards; Gemma t = 39.2 + 8.95 · rows ms, ×1.29 (8 against 4.4). Both forwards are near compute-bound (on Nemotron, B_f 16 → 32 raised the capacity by 12%, job 3612456), so filling the rows gives far less than the row ratio. The fixed part of a launch (21 ms, 39 ms) is what a separate commit forward over one or two rows costs: merged into a denoising forward the commit costs about 3.3 or 9 ms per row instead.

**A second cost on Nemotron: FA4's KV gather on sm_120.** The image's FA4 rejects a page table on sm_120, so `layers/attention/fa4.py` copies every row's whole page table (max_model_len = 8192 tokens) of K and V before each layer's call (Section 8.1). Scaled from LLaDA2.0-mini's measured slope (2.3e-5 ms per row and token, Section 8.1) by the KV bytes per token (163,840 against 40,960), it is about 0.75 ms per row per forward on Nemotron: about a quarter of the per-row cost, 17% of a 19-row forward. `--fa4-sm120-paged-kv` (flash-attention #2348 ported, Section 8.4) removes it and has never run on a GPU.

### 13.2 Prior art

| Source | What it does | Link |
|---|---|---|
| FluxServe's own LLaDA plans (dev_guide 10.25–10.26) | `--decode-plan-forwards T`: a plan runs at most T forwards; rows go on with their next block, pause mid-block across plans, leave when the request ends; the loop's state lives on the device per KV slot (`PlanState`); pages reserved ahead (`--decode-plan-lookahead`); texts identical to the block-synchronous engine; capacity +25% (LLaDA2.0-mini), +36% (LLaDA2.2) | `runners/llada/plan_decode.py` |
| SGLang dLLM scheduling | FDFO step-level rounds and per-slot block buffers that stay in place between rounds (the references of `plan_decode.py`) | [#27551](https://github.com/sgl-project/sglang/pull/27551), [#27877](https://github.com/sgl-project/sglang/pull/27877), [#40756](https://github.com/sgl-project/sglang/pull/40756) |
| vLLM's DiffusionGemma (model runner v2, `DiffusionGemmaModelState`, `DiffusionSampler`; blog 2026-06-10) | **Continuous batching at denoising-step granularity**: "vLLM mixes requests at different stages in the batch during each forward pass" (prefill, denoise, commit). Per-request state in pre-allocated GPU tensors updated in place: a phase flag (`is_encoder_phase`), the canvas and the argmax canvas `[max_num_reqs, canvas_length]`, the step counter, the self-conditioning embeddings `[max_num_reqs, canvas_length, hidden]`, a history for convergence. **"The single boolean argument `causal` is replaced by a tensor indicating the causality of each request"**: prefill and commit rows causal, denoise rows bidirectional, in one forward; supported by vLLM's Triton attention and FlashAttention 4, **not by FlashInfer** ("DiffusionGemma does not support FlashInfer, as it uses mixed causal/bidirectional attention"). Denoise (decoder mode) reads the prompt's KV and writes none; the commit (encoder mode) writes 256 tokens of KV; the canvas is a "large set of draft tokens that will be either fully rejected or fully accepted" (speculative-decoding accounting, no scheduler change) | [blog](https://vllm.ai/blog/2026-06-10-diffusion-gemma), [module docs](https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/diffusion_gemma/), [recipe](https://recipes.vllm.ai/Google/diffusiongemma-26B-A4B-it) |
| vLLM RFC #36155 (dLLM support) | Block-based scheduling: "every single worker schedule/batch call is a single diffusion step, and a single forward call to the model"; the draft block attends causally to the committed context; only committed tokens are written to the KV cache | [RFC](https://github.com/vllm-project/vllm/issues/36155) |
| BlockServe (arXiv 2607.08930) | Block-grained continuous batching for dLLMs: requests evicted at block boundaries as soon as they converge, "mixed-state execution" of heterogeneous batches by gather–scatter indexing (dual cache, parallel decoding), a compute-aware admission controller with token-budgeted refill; 1.9–10.6× the throughput of Fast-dLLM on Dream and LLaDA | [paper](https://arxiv.org/abs/2607.08930) |
| Sangam (arXiv 2607.04206) | Serving dLLMs on the AR serving stack (not read beyond the title and abstract) | [paper](https://arxiv.org/abs/2607.04206) |
| DiffusionGemma technical report (arXiv 2608.00146) | Two forward types with different attention masks (denoising, KV-cache update) handled on the GPU without host synchronisation, by extending asynchronous scheduling to text diffusion and a per-sequence causal flag (search-engine summary; the PDF's serving section was not readable here) | [paper](https://arxiv.org/abs/2608.00146) |
| The image's FA4 (`flash_attn.cute`, CPU job 3614488) | `flash_attn_varlen_func(..., seqused_q, seqused_k, gather_kv_indices, page_table, causal: bool, window_size, mask_mod, aux_tensors, block_sparse_tensors, ...)`, the same with the sm120 paged-KV overlay. `causal` is one flag per call; `seqused_q` lets a call skip the queries of chosen rows | — |
| Nemotron-Labs-Diffusion (arXiv 2607.05722, model card) | Tri-mode model (AR, diffusion with blocks of 32, self-speculation); the card gives SGLang and vLLM launch commands without diffusion-mode flags. No open implementation of step-level batching for its diffusion mode was found | [paper](https://arxiv.org/abs/2607.05722), [card](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-14B) |

### 13.3 What this says, and the design

- **The pattern is settled** (vLLM's DiffusionGemma, BlockServe, SGLang's rounds, our LLaDA plans): per-row state on the device that outlives a scheduler round, rows that join and leave between forwards, and one forward that carries rows in different phases. The one thing a runner must add for these two models is the commit: a converged block is written once more with causal attention, and that forward has to be merged into the others' denoising forward, or its fixed cost (21 / 39 ms) eats the gain.
- **Nemotron (FA4):** per-row causality without a new kernel, by two FA4 calls per layer over the same packed rows: the bidirectional call with `seqused_q` = 0 for commit rows, the causal call with `seqused_q` = 0 for denoise rows, and a per-token select of the two outputs. Shapes stay static, so the decode graphs keep working (one graph per bucket with a per-row phase tensor in place of the denoise and commit variants). Each row's attention is the arithmetic of today's separate launch, so a request alone decodes exactly as now. *Adapted from vLLM's per-sequence causal flag*, which our FA4 does not take as a tensor. With fixed-length plans (`--decode-plan-forwards T`, LLaDA's interface: pause mid-block, lookahead pages, `decode_blocks = 0` with `blocks_stats` / `block_forwards`), and `--fa4-sm120-paged-kv` checked on the GPU at the same time.
- **Gemma (FlashInfer):** the same per-slot state as vLLM's `DiffusionGemmaModelState` (canvas, argmax canvas, soft embeddings, history, step; the fused sampler's Philox counters already depend only on seed, canvas, step and position). FlashInfer cannot mix causal and bidirectional rows in one call, so the merged commit is two FlashInfer calls per layer (a causal wrapper over the commit rows, a bidirectional one over the denoise rows) or one call with a custom mask; the MoE and the other layers run once over all rows. To be decided by the API of the image's FlashInfer.
- **Checks** (as for LLaDA's plans): texts one request at a time identical to the block-synchronous runner (Nemotron exactly; Gemma with per-request seeds), the t = 0 capacity, GSM8K at concurrency; the step profile again.

### 13.4 Not found, or not checked

- The source of vLLM's per-sequence causal FA4 path (whether it uses two calls, a mask_mod or a kernel change).
- Whether the image's FA4 on sm_120 honours `seqused_q` = 0 by skipping the row (a GPU check before relying on it) and whether `gather_kv_indices` works on sm_120 (it could replace the dense gather without the overlay).
- The DiffusionGemma report's serving section in full.

---

## 14. Agent workloads: what they are, what serving them takes, and what it would mean here (survey 2026-10-19, 04:00–04:30; user: "另外llada2.2似乎支持agent？我在想要不要为agent也做适配（即非常多的prefill），你先去调研一下再说"; nothing built)

### 14.1 LLaDA2.2 and agents

- inclusionAI's model card ([LLaDA2.2-mini](https://huggingface.co/inclusionAI/LLaDA2.2-mini)): "LLaDA2.2-mini extends the context window to **128K**"; Levenshtein editing (DELETE / INSERT control tokens) "to edit sequence structure, remove redundant content"; a "Block Routing mechanism, which restricts MoE expert activation at the diffusion block level"; agentic RL (L-EBPO). Agent benchmarks: τ²-Bench 57.50, Claw-Eval 57.16, PinchBench 62.33 (average 59.00), BFCL v3 69.02 / v4 47.68. "We strongly recommend using SGLang as the serving backend" (`--context-length 131072`); recommended decoding `block_length=32`, `threshold=0.5`, `editing_threshold=0.0`, `max_post_steps=16` (our engine and FluxServe's serving doc use block 64 and max-model-len 65,536).
- SGLang serves block-diffusion LLMs inside its chunked-prefill machinery with block-wise causal masks, radix caching and batching ([LMSYS blog, 2025-12-19](https://www.lmsys.org/blog/2025-12-19-diffusion-llm)), so on agent workloads SGLang has prefix caching for these models.

### 14.2 What agent workloads look like

| Source | Finding |
|---|---|
| Agentic AI Workload Characteristics ([arXiv 2605.26297](https://arxiv.org/abs/2605.26297); ADE-Bench, DABStep, GAIA, SWE-bench Pro, Terminal-Bench 2.0; Gemma and Qwen, thinking and instant) | Contexts accumulate to 52–80K tokens on average (SWE-bench Pro 68.7–80.1K, max 146–166K); tens to hundreds of turns; per turn the appended input is only 1.5–7.3× the output. Cache-hit ratio 84.6–99.5% in practice, so **decode takes 91.0–98.6% of LLM time and prefill 1.4–9.0%**. LLM time is 71–98% of runtime (tools up to 28.7%). Over-subscription thrashes the cache: Terminal-Bench at concurrency 20 instead of 15 drops the hit rate from 98.85% to 16.78% and per-request throughput by 44%. "Preserving long-lived KV cache state across turns" matters more than optimising single long prompts |
| TraceLab ([arXiv 2606.30560](https://arxiv.org/abs/2606.30560); about 4,300 Claude Code and Codex sessions, 350K LLM steps; [traces](https://tracelab.cs.washington.edu)) | Long contexts with short outputs, heavy-tailed tool calls, high but imperfect prefix hit rates, long autonomous loops; recommends append-length-aware prefill and KV management around human-paced gaps |
| Mooncake FAST'25 traces ([toolagent / conversation / synthetic](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces); timestamps, input / output lengths, 512-token block hashes) | Our statistics (`traces/mooncake/`): **toolagent** 23,608 requests in 0.98 h (6.7 req/s), input P50 / P90 / P99 6,346 / 16,805 / 61,660 tokens, **output P50 30** / P90 507, input : output 47 : 1, 55.3% of input blocks reusable with an unbounded cache (uncached input per request: median 1,024 tokens). **conversation**: 12,031 requests (3.4 req/s), input P50 6,909, output P50 350, 36.6% reusable |

So "very many prefills" holds in raw tokens (input : output 35–760 : 1); with prefix caching most of that input is reused, and the workload becomes decode-dominated with short outputs.

### 14.3 How agent serving is done

| System | Mechanism | Link |
|---|---|---|
| SGLang RadixAttention | Radix tree over token sequences, KV reuse across requests; 3–5× on multi-turn with long shared prefixes | [docs](https://www.mintlify.com/sgl-project/sglang/concepts/prefix-caching) |
| Autellix (arXiv 2502.13965) | Program-level scheduling: PLAS (least attained service of the whole program, non-clairvoyant) and ATLAS for DAG programs; 4–15× program throughput over vLLM | [paper](https://arxiv.org/abs/2502.13965) |
| Continuum (ICLR 2026, arXiv 2511.02230) | Pins a request's KV in GPU memory during its tool call with a time-to-live from the reload cost and the ordering benefit; program-level FCFS; SWE-Bench and BFCL with Llama-3.1 8B / 70B; up to 8.18× less delay | [paper](https://arxiv.org/abs/2511.02230) |
| KVFlow (arXiv 2507.07400) | Workflow-aware prefix caching for multi-agent workflows (evict by the agents' step graph, prefetch) | [paper](https://arxiv.org/abs/2507.07400) |
| ConServe (arXiv 2606.01839), ThunderAgent (2602.13692), SAGA (2605.00528), MORI (2606.00866) | Conversation-level disaggregation; program-aware agentic inference; workflow-atomic cluster scheduling; offloading in tool-call idle windows | [ConServe](https://arxiv.org/abs/2606.01839), [ThunderAgent](https://arxiv.org/abs/2602.13692), [SAGA](https://arxiv.org/abs/2605.00528), [MORI](https://arxiv.org/abs/2606.00866) |
| BICACHE (EMNLP 2026, arXiv 2606.07571) | Shared-prefix KV caching for fully bidirectional diffusion LMs (not needed for block-diffusion models, whose committed prefix is block-causal) | [paper](https://www.alphaxiv.org/abs/2606.07571) |

### 14.4 What it would take in FluxServe

- **Prefix caching exists but is off.** The native scheduler has a radix-tree KV prefix cache with device and host tiers, insertion at a request's finish and matching at admission (`flux-scheduler/csrc/resource/kv_prefix_cache/`, `hybrid_prefix_cache/`; `prefix_cache_hit_tokens` statistics). `engine/scheduler_adapter.py` sets `cfg.disable_prefix_cache = True` (since the import, `b6372b8`, without a stated reason). The runners' prefills already take a cached prefix (`extend_prefix_lens`).
- **Why it is valid for these models in principle:** a committed block's KV depends only on the tokens of that block and of the blocks before it (LLaDA: block-causal, blocks aligned to multiples of the block length from position 0; Nemotron and Gemma: causal prefill and causal commit, i.e. autoregressive KV). Pages of complete blocks are reusable.
- **The correctness risk to check first:** the cache inserts the request's token ids (prompt plus published output) and reuses pages by those ids, so the KV pages must hold exactly those tokens at those positions. LLaDA's published output drops masks and EOS, and LLaDA2.2's editing has DELETE / INSERT control tokens: a dropped token inside a block would shift positions against the KV. The last, partial block is never reusable.
- **Long contexts on the PRO 6000:** FA4's gather on sm_120 copies max_model_len tokens per row and layer, about 48 ms per forward of 32 rows at 65,536 (Section 8.1, extrapolated): agent contexts need `--fa4-sm120-paged-kv` (on Nemotron in the gate of job gate2) or another paged backend.
- **Scheduling:** SRPT's remaining work would include the uncached prefill (known at admission once the cache is matched), not only the predicted decode forwards; outputs are short (median 30 tokens in the toolagent trace: one block), so the block-boundary refresh (stage 3) matters less and the admission estimate (stages 1–2, the mask vector at the first forward) more. Program-level scheduling (Autellix's PLAS, Continuum's TTL) needs a session identity from the client.
- **Workloads for an experiment:** Mooncake's toolagent trace replayed with synthetic prompts that keep its prefix structure (one synthetic 512-token block per hash), or closed-loop LLaDA2.2 runs on τ²-Bench / BFCL (the model card's benchmarks), or TraceLab's coding-agent sessions.

### 14.5 Not checked

- SGLang's dLLM radix-cache code (whether it caches only complete blocks, and how it handles LLaDA2.2's edits).
- Whether FluxServe's native prefix cache handles pages whose tokens are written after admission (decode), as block diffusion writes them.
- The DiffusionGemma report's and TraceLab's full texts.

### 14.6 Prior art in code: SGLang's block-diffusion radix cache (read 2026-10-19, `sgl-project/sglang` at `a90e9c5`)

- [`dllm/algorithm/base.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/dllm/algorithm/base.py), the contract of `step`: "Algorithms that retain generated-block KV must not report completion until a forward has persisted their final tokens." `LowConfidence.step` decides `done` on the forward's input (no mask left), so a block ends one forward after its last unmasking; [`joint_threshold_indel.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/dllm/algorithm/joint_threshold_indel.py) (LLaDA2.2's DELETE / SPLIT) budgets "one forward that persists the cleaned block in KV cache".
- [`dllm/mixin/scheduler.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/dllm/mixin/scheduler.py): after a block resolves, "Mirror the resolved block into the committed fill ids so the prefix cache keys on the real tokens, not the mask block"; a finished request releases its KV into the tree (`release_kv_cache(..., checkpoint=True)`). [`dllm/mixin/req.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/dllm/mixin/req.py) asserts that a matched prefix is a multiple of the block size.
- [`dllm/algorithm/gemma4_renoise.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/dllm/algorithm/gemma4_renoise.py): DiffusionGemma's renoising sampler runs with `disable_radix_cache=True`.
- SGLang's default LLaDA2 block is 32 (`dllm/config.py`); ours is 64.

FluxServe's LLaDA2.x path has the same three properties, so the native cache can be turned on for it without changing the decode:
1. A block ends only after a forward on its final, unedited tokens (`runners/llada/fa4.py`, `block_finished = ~had_mask & ~changed`), so a finished block's KV is that of its final tokens.
2. Only finished blocks are published (block loop and `plan_decode.py`); masks and EOS are dropped only from the request's last block. The native scheduler's token list (prompt plus published tokens) therefore matches the KV positions block for block.
3. Prefill and decode use the same block-causal attention, blocks aligned at position 0 (`build_block_diffusion_paged_metadata`), so a block's KV depends on that block and the blocks before it.

With page = block (64 for LLaDA2.x), the native cache inserts at a request's finish only `GetFullPagedTokens(except_last=True)`: whole pages before the page of the last token, i.e. complete blocks. A match is page-aligned and therefore block-aligned, at most the prompt's block-aligned floor; a fully cached prompt goes straight to block decode without a prefill row (`flux-scheduler/csrc/scheduler/operations/forward.cpp`, "A fully cached prompt has no query rows for paged prefill"). Today `disable_prefix_cache` only makes `Match` return the root: finished requests are still inserted and evicted when pages are needed.

Not bit-exact: a cached block's KV comes from the decode forward of the request that wrote it, a recomputed block's from a prefill of the reader. The arithmetic is the same and the kernels and batch shapes differ, so bf16 values can differ (vLLM and SGLang accept the same). To check on the GPU: texts with and without the cache, accuracy.

### 14.7 Design of option B (user, 2026-10-19: "暂时先做B")

1. **`--enable-prefix-cache`.** The native cache on (host tier stays off) and its KV events on. Refused unless the paged scheduler, an LLaDA2.x model and page = block. Per request, the cached prompt tokens go to the policy log and the response's metrics event; totals to `/metrics`.
2. **SRPT with the uncached prefill.** `--policy-prefill-cost a,b`: a request waiting for admission carries the prefill it still needs, a·n + b·n·(p + n/2)/1000 ms for n uncached tokens after a p-token cached prefix, converted to row-forwards with the guard's step constant δ (so the guard's W includes it). n comes from a Python mirror of the device cache, kept from the KV events (each stored block carries its parent hash and tokens); the term is dropped when the request first appears in a plan. a and b are fitted on the GPU from the prefill rows of `FLUX_PLAN_TIMING` (which now records prefill and cached tokens per plan).
3. **Workload.** `tools/sched/agent_trace.py`: a window of Mooncake's toolagent trace becomes token-id prompts: `<role>SYSTEM</role>`, then one 512-token block of real text per hash id (code and documentation of the local repositories, opening with the hash id so that different ids differ and equal ids are equal), then the HUMAN turn of an evaluation request; the trace's last, partial block is replaced by that turn. Requests whose prompt plus 1,024 output tokens exceed 65,536 are left out (0.9% of the trace). Arrival times are the trace's, scaled for the target load. `online_client.py --completions` sends `input_ids` to `/v1/completions`.
4. **Engine for these runs.** LLaDA2.2's final engine, `--max-model-len 65536`, `--fa4-sm120-paged-kv` (the dense gather would copy 65,536 positions per row and layer), `--enable-prefix-cache`, a larger KV pool.

### 14.8 Real agent benchmarks for serving: what vLLM and SGLang use (survey 2026-10-22, written 00:32; user: "肯定是要用真实的benchmark，用vllm测agent的那个benchmark（或者sglang）")

Why: AG2 (job 3625377, `dev_guide.md` Section 10.81) ran the synthetic option-B workload (Mooncake's toolagent shapes, code and documentation filler, an evaluation task as the last turn) with the kNN calibrated on the 614 ordinary prompts; its step-1 estimate had τ 0.02 there. The user asked for a real agent benchmark, the one vLLM (or SGLang) uses, and for the agent's own kNN data.

| Source | What it is | Text in the data? | Fit here |
|---|---|---|---|
| **AgentX** (SemiAnalysis): [vLLM blog, 2026-09-08](https://vllm.ai/blog/2026-09-08-vllm-agentx); harness [SemiAnalysisAI/agentx-harness](https://github.com/SemiAnalysisAI/agentx-harness) (Apache-2.0, `pip install agentx-harness`); dataset `semianalysis_cc_traces_weka_062126` ([InferenceX datasets](https://inferencex.semianalysis.com/datasets)); also in SGLang's AMD CI ([PR #38813](https://github.com/sgl-project/sglang/pull/38813)) | 393 Claude Code sessions: median 43 turns per session, 142K input and 444 output tokens per request, prefix hit rate above 96%, 44% of sessions with subagents; variants up to 1M and 256K tokens | **No.** Prompts, code, tool arguments and results are removed; inputs are session-scoped chained hashes of 64-token blocks, with lengths and timing | Shapes only, like Mooncake's traces; the median request is beyond LLaDA2.2's 128K and the 65,536 positions served here |
| **vLLM `vllm bench serve`, BFCL** (`BFCLDataset` in [`vllm/benchmarks/datasets/datasets.py`](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/datasets/datasets.py), vLLM at `8420dd2`) | Berkeley Function Calling Leaderboard v3 categories (default simple, live_simple, multiple) from [gorilla-llm/Berkeley-Function-Calling-Leaderboard](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard), schemas translated to OpenAI `tools`; output 512 tokens by default | Yes | Real tool-calling prompts, but single turn and short: no growing context, no reuse across turns |
| vLLM [`benchmarks/multi_turn`](https://github.com/vllm-project/vllm/tree/main/benchmarks/multi_turn) | synthetic or ShareGPT conversations, for KV offloading | ShareGPT only | Not agentic |
| **SGLang `agentic-trace`** ([PR #29215](https://github.com/sgl-project/sglang/pull/29215), merged 2026-07-07; `python/sglang/benchmark/datasets/agentic_trace.py` and `wrap_multi_turn_request_func` in `python/sglang/benchmark/serving.py`, SGLang at `d9ce511`) | Replays pre-built multi-turn agent traces ("OpenHands / SWE-smith") round by round: each round appends the trace's new non-assistant messages (system, user, tool results) to the history and sends it; the server's own reply is appended as the assistant turn. Trace JSON `{"conversations": [[{"messages": [...], "prompt_tokens": N}, ...], ...]}`; chat backend; per-turn output 220 tokens by default, with `ignore_eos` on unless `--disable-ignore-eos`; `--dataset-offset`, `--agentic-max-turns`; concurrency over conversations, no tool-time gaps | **Yes** | Real agent text and growing contexts, with the served model's own replies |
| Trajectories for it | [nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories): 67,074 OpenHands v0.54 sessions by Qwen3-Coder-480B with function calling, 64.3 turns on average (at most 100), context about 27K tokens on average at the deepest turn (P50 23K, P95 69K, at most 131K), CC-BY-4.0; AIPerf's proposed loader ([ai-dynamo/aiperf#1019](https://github.com/ai-dynamo/aiperf/issues/1019)). Also [SWE-bench/SWE-smith-trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) and [nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) (207,489 OpenHands and SWE-agent trajectories) | | | |

Also seen, not read in full: TraceLab's coding sessions (UW; replayed by NVIDIA's AIPerf), Weka's agentic coding traces (AIPerf), EvalScope's SWE-smith pipeline and trie agentic replays, and the papers XPerf (arXiv 2608.20370), AgentPerfBench (arXiv 2609.34683) and SWE-Serve (arXiv 2609.26777).

**Reading for this project.**
- The agent benchmark on which vLLM's and SGLang's teams publish numbers (AgentX) carries no text, so it can neither calibrate nor test an estimator that reads the prompt; its contexts are also beyond what LLaDA2.x serves here.
- SGLang's `agentic-trace` replays real agent sessions with their text and keeps the served model's own replies, so the outputs are LLaDA2.2's, and held-out sessions of the same corpus can calibrate the kNN.
- Three changes would be needed for a scheduling study: natural output lengths (EOS and a cap) instead of 220 tokens with `ignore_eos`, since an estimate of the output is meaningless when every output has the same length; sessions cut at the first round beyond 65,536 tokens; and session arrivals at loads relative to the agent capacity, with the rounds of a session back to back, as in SGLang's replay.

## 15. Paying for a better estimate before admission: the cost of predictions, and estimators read from the serving model's prefill (survey 2026-10-19, 20:10–20:25; user: "但这个相比token向量也有很多代价吧我感觉，比如会用gpu做prefill，感觉可以找一个Pareto 最好的点？你觉得呢，你去调研一下相关实现看看呢"; nothing built)

### 15.1 The question

In W2 at R = 64 the whole gap to the Oracle lies before a request's first forward, where only the token vector (stage 1) is known (status.md, 2026-10-19 19:45–20:02; dev_guide Q17). The layer-12 mean of the prompt's hidden states ranks better (10-fold τ 0.53 against 0.39, dev_guide Section 10.13), but it needs a prefill, and this engine prefills at admission. Moving the prefill ahead of admission costs GPU time, and memory if the KV is kept. Which point of cost against accuracy is best?

### 15.2 Prior art

| Work | Predicts from what, and when | Where the cost goes, and how large | Code | What we take |
|---|---|---|---|---|
| SkipPredict / DelayPredict (Shahout, Mitzenmacher; NeurIPS 2024; [arXiv 2402.03564](https://arxiv.org/abs/2402.03564)) | A cheap one-bit prediction (short / long) for every job; an expensive prediction only for the jobs predicted long (SkipPredict), or only for jobs still running after a time limit (DelayPredict) | Modelled both as an external cost and as server time shared with the jobs. SkipPredict beats always predicting when the expensive prediction costs much more than the cheap one and at high load; the threshold is not optimised (no Pareto analysis) | none found | the cascade: pay for the expensive signal only where it can change the order, and charge its cost to the same server |
| Non-clairvoyant scheduling with partial predictions (Benomar, Perchet; ICML 2024; [arXiv 2405.01013](https://arxiv.org/abs/2405.01013)) | Predictions for only B of the n jobs | bounds and algorithms for a prediction budget | — | the budgeted form: which requests to probe |
| Queueing, Predictions, and LLMs (Mitzenmacher, Shahout; [arXiv 2503.07545](https://arxiv.org/abs/2503.07545), Stochastic Systems 2025) | survey | the cost of predictions is listed as an open problem | — | — |
| TRAIL (Shahout et al.; ICLR 2025; [arXiv 2410.01035](https://arxiv.org/abs/2410.01035)) | The serving model's own layer embeddings (Llama-3-8B: layers 10–15 best, layer 11 used): the prompt mean at prefill for the first prediction, then one per generated token, through a trained linear classifier with a Bayesian update | about 0.03% of the FLOPs; the classifier on the GPU or on the CPU in parallel with layers 12–32. vLLM 0.5.0. Limited preemption: a job is preempted only in its first 0.8 × (predicted size) iterations | no link found | the same layer band as ours (layers 10–13 of 20); its first prediction comes after admission (in vLLM the prefill is the admission), so it ranks running requests, not the waiting queue |
| ALPS (Google Research, 2026; [page](https://research.google/pubs/alps-activation-based-length-prediction-for-intelligent-llm-inference-scheduling-2/), [data](https://zenodo.org/records/19078431)) | A ridge probe on the last-token activation of intermediate layers at prefill | R² 0.86–0.94 (Llama-3.1-8B, Gemma-2-9B, Qwen-2.5-7B); the probe is one dot product; the last token beat pooling there. Partial forwards are not discussed | data only | — |
| EGTP / PLP (Xie et al.; ICLR 2026; [arXiv 2602.11812](https://arxiv.org/abs/2602.11812)) | Entropy-weighted pooling of the prefill's hidden states (the final layer is competitive), refreshed while decoding | 0.67 ms and 7 MB per request on Qwen2.5-7B, against 2–12 ms and about 250 MB for auxiliary-model predictors; SJF in vLLM | [xiehuanyi/LP_Bench](https://github.com/xiehuanyi/LP_Bench), [ForeLen](https://huggingface.co/datasets/abinzzz/ForeLen) | — |
| Learning to rank (Fu et al.; NeurIPS 2024; [arXiv 2408.15792](https://arxiv.org/abs/2408.15792)) | A separate OPT-125M / 350M scores the prompt, batched over the new requests at every iteration, **before admission** (it ranks the waiting queue) | its prompt processing costs 10–15% of the served model's, under 2% overall | [hao-ai-lab/vllm-ltr](https://github.com/hao-ai-lab/vllm-ltr) | the closest system to "rank the waiting queue with a paid-for estimate"; the payment is a second model's prefill |
| TetriInfer (Hu et al.; [arXiv 2401.11181](https://arxiv.org/abs/2401.11181)) | An OPT-125M length classifier on the prefill instance, in parallel with the prefill; prefill and decode are disaggregated, so the prediction is ready before the decode is placed | +10% prefill latency and −12% throughput under stress; bucket accuracy 58.9 / 74.9 / 85% for 100 / 200 / 400-token buckets | no link found | prefill before the decode decision, as a system design |
| MAPS ([arXiv 2609.15359](https://arxiv.org/abs/2609.15359)) | A light LLM on the client device predicts the length, overlapped with the cloud prefill; calibrated upper bounds | −42.6% mean and −84.8% tail latency; full text not read | — | — |
| DAEDAL (Li et al.; [arXiv 2508.00819](https://arxiv.org/abs/2508.00819); LLaDA-8B) | The EOS confidence in a 32-token window at the end of a fully masked canvas, at the first denoising step, signals whether the length suffices (used to expand the canvas, not to schedule) | extra forwards for the expansion | [Li-Jinsong/DAEDAL](https://github.com/Li-Jinsong/DAEDAL) | the same kind of signal as our first-forward stage |

### 15.3 What is new here, and the costs on our engines

- In every autoregressive system above, the prompt-side estimate comes either from a separate small model before admission (learning to rank, TetriInfer) or from the serving model's prefill after admission (TRAIL, ALPS, EGTP), because in autoregressive serving the prefill is the admission. None found runs the serving model's prefill ahead of admission only to rank the waiting queue, or stops the forward at an intermediate layer for that purpose. SkipPredict's question (when is the expensive prediction worth its server time) is the one that matters here.
- Costs on our engines:
  - token vector: on the CPU, well under a millisecond per request (dev_guide 10.13; the policy's host time per plan, result.md I.1 and I.3);
  - prefill of LLaDA2.2-mini, in chunks of 4096 tokens: a = 0.0104 ms per token and b = 0.000605 ms per token per thousand tokens before it (AG1, job 3616565: each prefill-only plan's chunk paired with the next plan's time, R² 0.998; dev_guide 10.67). A 200-token prompt is about 2 ms, a 6,200-token agent prompt (the window's median) about 77 ms, against about 49 ms for a forward of 32 rows (δ = 1.52 ms per row);
  - a prefill stopped after layer 12 of 20: about 60% of the layers' compute (estimate; the layers are identical);
  - the mask vector: the prefill plus one denoising forward of block 0, whose progress is kept when the request stays resident;
  - kept KV: 40,960 bytes per token, i.e. 8 MB for a 200-token prompt and 254 MB for a 6,200-token one.
- The variables of the Pareto search:
  1. the signal: token vector, layer-L prompt mean, or mask vector;
  2. whether a probed request keeps its KV (memory) or drops it (the probe's compute is then spent twice);
  3. which requests are probed: all; only while the queue is long; only those whose token estimate lies near the admission cut; only short prompts;
  4. a truncated probe: the first N tokens, or the layers up to L.
- The benefit exists only where a queue forms in front of admission (W2 here). Under Poisson at or below C, no order helps on these engines.

### 15.4 First steps proposed (not started; the user deferred improvements until the current experiments are read)

1. Offline, CPU only: the held-out τ of the prompt mean at every layer (layers 0–20 of the 5845 requests in `eval/evall_3583448/layers_fa4.npz`; calibration from `m1/m1l_3582917`), and of truncated prompts. With the costs above this gives the accuracy–cost curve of the signals.
2. Simulator (`tools/sched/sim_online.py`, the probe charged to the server): which signal and which gating maximise W2's mean at R = 64, against R = 1024 with the first block first.
3. Engine work only for the point that wins.

### 15.5 Not checked

ALPS's and MAPS's full texts; whether TRAIL's code is public; the exact layer count assumed above (20 decoder layers, from the 21 entries per request of the layer trace, embedding included).

### 15.6 Step 1 done: the accuracy–cost curve (CPU job 3618447, 2026-10-19 20:35–20:37; user, 20:30: "离线曲线现在就做，并且确实可以加那种只针对长队列的分级付费制度")

`m5/layer_curve.py` (`m5/layer_curve.sbatch`; outputs `m5/wl/stats/layer_curve.json` and the per-request estimates `layer_curve_preds.npz` for the simulator). LLaDA2.0-mini; the admission estimate fitted as the engine fits it on the 614 calibration requests' vectors of each layer; Kendall τ at b = 0 on the 5845 held-out requests. Layer 0 of the prompt (0.339) and layer 12 of the mask (0.618) reproduce stages 1 and 2 (`result.md` I.1). Held-out prompts are short: median 50 tokens, mean 83; a whole prefill costs 0.87 ms on average (estimate from the AG1 fit).

The Pareto frontier (cost of a probe whose KV is dropped, mean per request; all other points are dominated):

| point | τ | cost (ms) | row-forwards | share of the request's own work |
|---|---|---|---|---|
| prompt, layer 0 (token vector, stage 1) | 0.339 | 0 | 0 | 0 |
| prompt, layer 3 | 0.409 | 0.13 | 0.11 | 0.05% |
| prompt, layer 5 | 0.442 | 0.22 | 0.18 | 0.08% |
| prompt, layer 8 | 0.498 | 0.35 | 0.29 | 0.12% |
| prompt, layer 10 | 0.523 | 0.44 | 0.36 | 0.15% |
| prompt, layer 11 | 0.530 | 0.48 | 0.40 | 0.17% |
| prompt, layer 13 (the plateau's top) | 0.531 | 0.57 | 0.47 | 0.20% |
| mask, layer 8 | 0.566 | 0.83 | 0.69 | 0.29% |
| mask, layer 10 | 0.595 | 1.04 | 0.86 | 0.37% |
| mask, layer 11 (best overall) | 0.621 | 1.14 | 0.95 | 0.40% |

- Both vectors peak in the middle (prompt 0.53 at layers 11–13, mask 0.62 at 11–12) and fall towards the last layer (0.436 and 0.479), as the calibration-set sweep had shown (dev_guide 10.13).
- The first layers buy the most per cost: layer 3 already adds 0.07 τ for 15% of a prefill; layer 8 gets 94% of the prompt's plateau for 40% of a prefill.
- On this workload every point costs at most 1.2 ms per request, under 0.5% of the requests' own work: probing every request is cheap. The gate by queue length matters where prompts are long or KV cannot be kept: at the agent window's median prompt (6,216 tokens) a probe to layer 3 / 8 / 12 costs about 11 / 31 / 46 ms, i.e. 8 / 20 / 30 row-forwards of LLaDA2.2 (estimate).
- Where the engine admits every request at arrival (a large R), the prefill happens at arrival anyway, and a layer-12 tap in the prefill (as the mask vector's tap in the first forward) gives the prompt plateau for free; only KV memory is spent.

### 15.7 Step 2: the queue-gated arrival probe in the simulator (built 2026-10-19 20:40–20:50; tree `src_q30`, `tools/sched/sim_online.py`, also in the repository's working tree, uncommitted)

- `simulate_steps` (plans of T forwards) takes an arrival probe: `prio_pre`, `gate`, `probe_ms`. A request that arrives while the gate holds is probed at arrival. Its probe's server time is spent before the next plan (batched), and it is ranked by the probe's estimate until its first forward, then by the mask vector as before.
- Gates (`--arrival-gates`): `free` (every arrival, no cost: the bound), `always` (every arrival, at its cost), `qN` (only while the resident set is full and at least N requests already wait for admission; `q0` = the new request will have to wait). This is SkipPredict's idea with the queue as the signal: pay for the better estimate only where the admission order can change.
- Cost of a probe to layer L of a model with 20 layers, KV dropped: (L / 20) · (a n + b n (n / 2) / 1000) ms for an n-token prompt (a = 0.0104, b = 0.000605 from AG1), plus one row-forward (1.20 ms) for a mask probe (`--arrival-probe EMB:LAYER`, `--probe-ms-per-token`, `--probe-ms-per-ktoken`, `--probe-row-ms`, `--model-layers`).
- Rows `P:`: no arrival probe (must equal the `Predicted SRPT` row, a check of the change); the true total until the first forward (the bound of any stage 1); each gate.
- The forward cost by live rows of the final LLaDA2.0-mini engine, fitted from J1's FCFS server (105,051 decode plans of 2 forwards without prefill; `m5/sim/curve_llada20_final_q2.json`: 10.11 ms at 1 row, 37.02 ms at 32 rows).
- Job `m5/sim/arrival_probe.sbatch` (skx-dev): J1's FCFS requests and arrival times on W2, W1, Azure code and Poisson 1.0 (c343), R = 64, probes prompt@8, prompt@13, mask@11; and W2 at R = 1024 with prompt@13. A first submission (3618481) wrote the three probes of a schedule to one file (a shell quoting error) and was cancelled; job 3618493 is the run.

### 15.8 Prior art for the engine side of the arrival probe (2026-10-19, 21:55–22:10; user, 21:50: "第 2 条的引擎改动现在就开始写")

- **SGLang's scheduler** ([architecture](https://www.mintlify.com/sgl-project/sglang/developer/scheduler), `python/sglang/srt/managers/scheduler.py`, `schedule_policy.py`): the waiting queue is held in Python, and a request is admitted from it under a request budget (`max_running_requests`), a token budget and a memory budget. With `--enable-priority-scheduling` a high-priority pending request preempts the lowest-priority running one, which goes back to the waiting queue while its prefix cache is kept. Taken: admission by the policy in Python, from a waiting queue, under a request budget; a request may run and go back to waiting, and its cached prompt may stay behind.
- **vLLM pooling (embedding) requests**: one prefill, the hidden states returned, the KV freed. Not read in code; the same shape as a probe, a request whose whole life is a forward that returns a hidden-state summary.
- **What has no precedent found:** running a waiting request's first denoising forward as a separate short-lived request (a shadow) only to read a hidden-state summary for the order of admission, in extra resident slots, and aborting it.
- **Constraint of this repository:** the native scheduler (`flux_scheduler`) is one build in `pyenv/site`, shared by every job and tree. A native change would need a second install that only the probe's jobs load. So the probe is built in Python on the native scheduler as it is: admission moves into `PolicySchedulerAdapter` (at most R requests are submitted natively; the pool is R + P), and a probe is an internal request (`RequestState.probe_clone`, id suffix `#probe`) that the native scheduler runs before every request (priority −2e9). Its first forward's mask vector goes to the waiting request (`RequestPolicy.mask_vector`), and it is aborted (tree `src_q31`; dev_guide Section 6.10).

## 16. How OSDI serving papers write their design and implementation sections (survey 2026-10-20, read before 22:40; user: "参考之前OSDI上的serving文章来写", for the re-conceived engine section of `main.tex`)

Read through arXiv's HTML (or abstract) pages; the notes are what the pages show.

| Paper | Design sections | How a mechanism subsection runs | Implementation section |
|---|---|---|---|
| Sarathi-Serve (OSDI '24; [arXiv 2403.02310](https://arxiv.org/abs/2403.02310)) | §3 Motivation (cost of prefill and decode, the throughput-latency trade-off, pipeline bubbles); §4 Design and Implementation: 4.1 chunked prefills, 4.2 stall-free batching, 4.3 the token budget, 4.4 implementation | opens with a measurement (decode batches are memory-bound), states the insight (a modest prefill saturates compute), gives the mechanism and an algorithm (Algorithm 3: running decodes first, then partial prefills, "only after all the running requests have been accommodated, we admit new requests"), then a figure | a subsection: built on vLLM, paged chunked prefill with FlashAttention v2 and FlashInfer, NCCL, telemetry, code link; no line count |
| Llumnix (OSDI '24; [arXiv 2406.03243](https://arxiv.org/abs/2406.03243)) | §3 Motivation (preemptions, interference, fragmentation, priorities; the opportunity); §4 Design: 4.1 overview, 4.2 live migration (mechanism), 4.3 distributed scheduling architecture, 4.4 scheduling policy (virtual usage) | the mechanism is kept apart from the policy; each starts from a measured problem (migration stalls up to 50× a decode step), the key observation (the KV cache is append-only), the mechanism (pipelined copy, handshake) and figures | §5: a library of 3,300 lines of Python on vLLM; components: multi-instance serving on Ray, KV transfer with Gloo, block fusion, fault tolerance |
| NanoFlow (OSDI '25; [arXiv 2408.12757](https://arxiv.org/abs/2408.12757)) | §3 Analysis (a cost model, the gap to the optimum); §4 Design: 4.1 automated pipeline search, 4.2 runtime (4.2.1 request scheduling, 4.2.2 KV-cache management) | a measured gap (40% utilization against 80% per operation), the insight (nano-batches overlap resources), the search, an example pipeline figure | §5: about 10K lines of CUDA and 6K of Python; batch formation to a fixed dense batch; scheduling one iteration ahead to hide host work; KV offload |
| DistServe (OSDI '24; [arXiv 2401.09670](https://arxiv.org/abs/2401.09670)) | §3 Trade-off analysis; §4 Method: placement algorithms, 4.3 online scheduling (bubbles, burstiness, replanning, preemption and fault tolerance) | algorithms with simulation; the online subsection lists practical problems and states what is not done ("does not implement advanced runtime policies like preemption") | §5: 6.5K lines of Python and 8.1K of C++/CUDA; components; NCCL, Ray; continuous batching, FlashAttention, PagedAttention |
| LMetric (OSDI '26; [arXiv 2603.15202](https://arxiv.org/abs/2603.15202)) | a policy paper: §3 the analysis framework (the system), §5 the method; no separate implementation section | problem, measurement (weight sweeps), insight, mechanism; a failure-case analysis with a detector | the router in Rust, code link; a §7 Discussion of limits |
| vLLM (SOSP '23; [arXiv 2309.06180](https://arxiv.org/abs/2309.06180)) | batch as many requests as the KV cache allows (the abstract); preemption by swapping or recomputation when it runs out (its §4.5, from memory of the paper, not re-read here) | | |
| FastServe ([arXiv 2305.05920](https://arxiv.org/abs/2305.05920)) | preemption at the granularity of an output token with a skip-join MLFQ, and proactive offload of KV state to host memory | | |

**What the engine section of `main.tex` takes from them** (draft of 2026-10-20, `paper_backups/main.tex.before_engine_1020` is the file before): a section of its own after the policy (as Llumnix keeps mechanism and policy apart); an opening that names the two decision points and which estimate each sees; one subsection per mechanism that opens with the problem and a measurement and ends with its cost (Sarathi-Serve, NanoFlow); the limits stated where they apply (DistServe, LMetric): the retraction with the host cache disabled, the probe's three costs, the KV reuse that is not built. The implementation section is left to the team with a note on what these papers put there (built on what, lines per language and component, integration points, hidden host work).

**Not read in this survey:** Orca (OSDI '22, no arXiv HTML), the vLLM paper's §4.5 itself, ServerlessLLM, dLoRA and Parrot (OSDI '24), and InferCept (ICML '24, KV during tool calls), which the probe subsection could cite for agents.


## 17. DeepInfer, DeepSeek's production inference engine: what it does and what this project can take (survey 2026-10-22, written 02:22; user: "话说你去搜一下deepinfer，看看学到什么"; nothing built)

**What it is.** [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer) (Apache-2.0, released 2026-10-16; read at `9bd9cf2`, clone in `/scratch/11683/mwang26/fluxsched/survey/deepinfer`): the engine behind DeepSeek's services, "originally built primarily on vLLM, with additional inspiration from SGLang and TensorRT-LLM". The open release runs offline inference of DeepSeek-V4.1-Flash on NVIDIA SM100 or Ascend 950. It leaves out the KV cache system (3FS), E/P/D disaggregation and load balancing across data-parallel replicas; `doc/inference_deployment_qa.md` describes them. Sources: the README, that Q&A, `csrc/engine/scheduler.hpp`, `csrc/engine/flops_estimator.hpp`, [a walkthrough](https://agentspulse.github.io/tutorials/deepseek-deepinfer/); DeepSeek's Zhihu post on the system was not read.

**Scheduling, from the code and the Q&A.**
- *Admission:* a FIFO waiting queue; chunked prefill within `max_num_batched_tokens`. A step is either prefill or decode, never both: prefill is tried every `prefill_attempt_interval` decode steps (all data-parallel ranks agree by an all-reduce) and only while the GPU's KV usage is at most 0.9 (`GPU_CACHE_PREFILL_WATERMARK`).
- *Prefill chunks by time (production):* each prefill step gets a time budget, and a fitted quadratic cost model `cost(q, c)` (q new tokens after c already computed) is solved for the largest q that fits it, within 32,768 tokens. This is the form of AG1b's prefill fit here (a · n + b · n · (p + n / 2), `dev_guide.md` Section 10.72).
- *Memory pressure in decode:* the running requests are sorted by output length, slots are given from the shortest output up, and when KV blocks run out the request with the longest output so far is preempted and recomputed (pushed to the front of the waiting queue); the code calls it LCFS. It is least-attained-service preemption. FluxServe instead retracts the request with the most tokens (prompt and output) and writes its KV back to host memory (`flux-scheduler/csrc/scheduler/operations/forward.cpp`, `newForwardOperation`).
- *Zero-overhead asynchronous scheduling:* while the GPU runs forward(N), the CPU runs schedule(N+1), launch(N+1) and post-process(N−1), following SGLang and NanoFlow.
- *DSpark, confidence-scheduled verification:* a confidence head (trained) predicts each draft token's acceptance; verification compute goes to the draft tokens of highest marginal return against a profiled throughput curve, which cuts the verified tokens from 5 to 3.2–4.4. Under asynchronous scheduling the CPU fixes only the total budget and a TileLang kernel computes the per-request lengths on the GPU.
- *Batch-invariant inference* (`DEEPINFER_BATCH_INVARIANT=1`) keeps a request's results identical whatever else is in the batch; with a fixed `seq_seed`, sampling is deterministic.
- *A FLOPs estimator* per request from its query and key lengths (attention and the rest), for MFU accounting.
- *KV retention:* 3 days for agent traffic and 7 days for chatbot traffic on about 100 PiB of SSD (3FS); decode's KV is written too; the sliding-window KV stays in host memory, and a missing window is rebuilt by recomputing only the last 128 tokens ("bounded replay").
- *Decode load balancing across replicas* weighs request count (batch size) and total KV length (attention cost).

**What this project can take** (proposals; the user decides; none is built):
1. *Price a row's forward by its context in SRPT's key.* DeepInfer prices requests by FLOPs(q, k) and balances decode by total KV length. In the real agent workload (prompts of 30–60K tokens, `dev_guide.md` Section 10.82) a row's forward costs grow with its context (AG1's eager fit: 0.66 ms per thousand tokens, Section 10.67), so remaining forwards alone mis-rank; remaining forwards times a fitted per-forward cost of the row's context is train-free.
2. *Choose the memory victim by the estimate.* Under memory pressure FluxServe retracts the largest request and DeepInfer the one with the longest output so far (least attained service). The complete method could retract the request with the largest estimated remaining work, weighed by what the retraction costs it (host write-back and load, or recompute). This is the memory-capped case of the account (AG3).
3. *Size prefill chunks by time with the fitted cost model* instead of a fixed 4096 tokens, so that a long-context chunk does not stretch the plans of the decode rows that share it (decode with prefill). An engine change.
4. *Admit prefills only under a KV-usage watermark* (DeepInfer: 0.9), against retraction churn when the memory caps the residents.
5. *Batch invariance for the evaluation.* With it, every policy would serve the same work per request (texts and forwards independent of the batch) and the Oracle would be exact; threshold commits make a dLLM's work sensitive to batch-dependent numerics (GSM8K varies 0.905–0.935 between runs here). Costly on sm_120's kernels; the cheaper course is to report the variation, as the documents do.
6. *Asynchronous scheduling.* Plans of T forwards with their state on the device already amortize the host; overlapping the policy's CPU work (retrieval at block boundaries) with the next plan would remove the rest. Low priority.
7. *Keep agent sessions' KV off the GPU.* FluxServe's prefix cache has a host tier (off here, Section 14.4); with it, a memory-capped server would keep a session's prefix between rounds instead of prefilling it again, which also changes what a probe costs.
8. *For the paper:* a production engine admits FIFO, preempts by attained service and spends compute where predicted acceptance is high (DSpark), but does not order requests by predicted remaining work; DSpark's use of per-token confidence is the closest analogue to the signals this project reads, with a trained head where this project retrieves.


## 18. Prior art for the three agent changes: context-priced remaining work, the retraction victim, the host KV tier (survey 2026-10-22, written 02:41; user: "1、2、5都做吧。R最好还是8、16那种数据。做之前还是先去github查看相关实现不要凭空改")

Sources read in code (clones under `/scratch/11683/mwang26/fluxsched/survey/`): vLLM `8420dd2` (`vllm/v1/core/sched/scheduler.py`, `vllm/v1/kv_offload/`), SGLang `d9ce511` (`python/sglang/srt/managers/schedule_batch.py`, `python/sglang/srt/mem_cache/l2_transfer.py`, `memory_pool_host.py`), DeepInfer `9bd9cf2` (Section 17), FluxServe upstream `6a69e7b` (FLX-OSS/FluxServe, read-only clone, its history not fetched into the research repository) and this tree (`src_q33`); TensorRT-LLM from its [runtime options](https://nvidia.github.io/TensorRT-LLM/legacy/performance/performance-tuning-guide/useful-runtime-flags.html).

### 18.1 Remaining work priced by the context (change 1)

| System | What it prices | Where |
|---|---|---|
| DeepInfer | FLOPs per request from its query and key lengths, attention counted per query-key pair (MFU accounting); decode load balancing across replicas by request count and total KV length | `csrc/engine/flops_estimator.hpp`; `doc/inference_deployment_qa.md` |
| DeepInfer (production prefill) | step time from a fitted quadratic cost(q, c), q new tokens after c computed | the same Q&A |
| this project | the uncached prefill a · n + b · n · (p + n / 2) / 1000 ms in the remaining work (`--policy-prefill-cost`, AG1b's fit); a row-forward's cost against its context, eager fit 0.66 ms per 1000 tokens (AG1, `dev_guide.md` Section 10.67) | `scheduling/policy.py` |
| vLLM, SGLang | no cost model in the order of requests (FCFS, priority, longest prefix match) | — |

**Design.** `--policy-context-cost B` (ms per row-forward per 1000 tokens of context, srpt and oracle): a request's remaining decode forwards count (1 + B · k / (1000 · δ)) row-forwards of δ each, k its context (prompt plus 64 tokens per finished block), δ `--policy-boost-step-ms`; the guard's W sums the same. B is fitted per workload by least squares from the plan timing (as the prefill fit), not trained.

### 18.2 Which request leaves the device when the KV pool is full (change 2)

| System | Victim | What happens to it |
|---|---|---|
| vLLM v1, `--scheduling-policy priority` | `max(running, key=(priority, arrival_time))`: the lowest priority, the latest arrival among equals | KV freed, recomputed later (the prefix cache may still hold its blocks; a KV connector can offload them) |
| vLLM v1, FCFS | `running[-1]`, the last scheduled | the same |
| SGLang, default | the fewest output tokens, the longest input among equals (`_get_decode_retraction_order`) | recomputed; in decode disaggregation its KV is backed up to host first (`retraction_backup`) |
| SGLang, `--retraction-policy priority` | the lowest priority first, then the default order | the same |
| DeepInfer | the longest output so far ("LCFS", least attained service) | recomputed, put at the head of the waiting queue |
| TensorRT-LLM | `GUARANTEED_NO_EVICT` (default) admits only what can finish without eviction; `MAX_UTILIZATION` packs and pauses requests when the KV cache is full | — |
| FluxServe (native) | the most tokens (prompt and output) | written back to host and loaded back later (Retracting → WritingBack → Retracted), **only with the host tier**; without it (this project's setting, and upstream's adapter) the request is dropped and fails ("KV cache exhausted", `async_llm._fail_dropped`) |

**Design.** Follow vLLM's priority preemption and SGLang's `--retraction-policy priority`: with a request policy, the native scheduler retracts the request of the worst priority (the largest estimated remaining work under srpt), the most tokens among equals; FluxServe's write-back to host stays. A new `SchedulerConfig` field (off by default, upstream's rule unchanged), set by the adapter when a remaining-work policy is on. It is C++ (`flux-scheduler/csrc/scheduler/operations/forward.cpp`, `newForwardOperation`), so the native module is built anew in its own install. It needs change 5, without which nothing is retracted.

### 18.3 A host tier for the KV (change 5)

| System | Design |
|---|---|
| SGLang HiCache | `L2TransferEngine`: device-to-host and host-to-device copies on two CUDA streams of their own, with events; host pools that allocate host slots; write back all layers at once, load back layer by layer so that loading overlaps the forward; write-through or write-back policies |
| vLLM | `CPUOffloadingWorker`: one handler per direction, asynchronous transfers polled for completion, pinned (registered) host memory, a Triton kernel (`swap_blocks_batch`) that copies many small blocks in one launch on a few SMs |
| DeepInfer | KV on 3FS (SSD) for 3 days of agent traffic, fetched into host shared memory and swapped in per layer with GPUDirect RDMA |
| FluxServe | the native scheduler has the host tier (L2: a host page allocator, `WriteBackOp` device → host with `is_retract`, `LoadBackOp` host → device, the `WriteBackDoneEvent` it waits for, retraction through it) and L3 storage; **its executor side is missing in this tree and upstream alike**: the adapter sets `disable_l2_cache = True` and gives the host allocator no pages |

**Design.** In the adapter: `--kv-host-pages N` turns the tier on (`disable_l2_cache = False`, `host_allocator.total_pages = N`). In the executor: a pinned host buffer of N pages in the KV layout of every layer; each plan's `WriteBackOp` is executed device → host (on a stream of its own, one gather per layer, then `WriteBackDoneEvent(op_id, success)`), and its `LoadBackOp` host → device before the plan's forwards read those pages (SGLang's and vLLM's division of the work, without their per-layer overlap at first). Block diffusion: the KV of the block a request is in needs no saving, since every decode forward writes it before attention (`plan_decode.py`), but its slot's plan state (the partly denoised block, LLaDA2.2's edit state) is lost if another request takes the slot; a request that is retracted or loaded back restarts its current block from masks (at most one block of forwards repeated). Tests on the CPU with the native scheduler and a stub KV pool (as `test_prefix_cache.py`), then a GPU gate: texts of retracted requests against a run without retraction, and the agent replay at R = 16 without drops.

### 18.4 The host tier's copies, made asynchronous (survey and design 2026-10-22, 10:50–11:02; user: "a先优化拷贝然后跑的时候用agent的benchmark去做")

**Why.** AG3h (job 3628231, `dev_guide.md` Section 10.84) ran the tier as built in Section 18.3: the copies took 210 s of FCFS's 363 s capacity run (and 278 s of 449 s with FS) for about 717K pages of 2.5 MiB, i.e. about 9 GB/s. That path gathered a chunk of 64 pages on the device, copied it to new pageable host memory (`.to("cpu")`), and scattered it into the pinned host buffer with a CPU `index_copy_` (the reverse for a load-back), synchronously, so the host waited for every copy and memory was copied three times.

**What the reference systems do** (read in the clones of Section 18.3: SGLang `d9ce511`, vLLM `8420dd2`).

| | SGLang HiCache | vLLM CPU offloading |
|---|---|---|
| Streams and ordering | `L2TransferEngine` ([`mem_cache/l2_transfer.py`](https://github.com/sgl-project/sglang/blob/d9ce511646afbdc951cf067b3daaf0fd88952718/python/sglang/srt/mem_cache/l2_transfer.py)): a device-to-host and a host-to-device stream; a load first waits for the forward stream (`load_fence_stream`, [`managers/cache_controller.py` `start_loading`](https://github.com/sgl-project/sglang/blob/d9ce511646afbdc951cf067b3daaf0fd88952718/python/sglang/srt/managers/cache_controller.py#L981), "reclaimed pages might still be written by the forward thread"); completion by events, acknowledged later (`ack_write_queue`, `ack_load_queue`) | [`gpu_worker.py` `transfer_async`](https://github.com/vllm-project/vllm/blob/8420dd20fb9ac229a0e7f6e2a565557f747109f9/vllm/v1/kv_offload/cpu/gpu_worker.py#L563): a stream pool per direction; `stream.wait_stream(current_stream)` before stores and loads (L694), each transfer after the previous one's end event; `get_finished` polls `end_event.query()` (L735) |
| Overlap with the forward | loads layer by layer, one event per layer (`LayerLoadingEvent`, `LayerDoneCounter`); the KV accessor of layer l waits for its event on the forward stream ([`mem_cache/memory_pool.py` L1674](https://github.com/sgl-project/sglang/blob/d9ce511646afbdc951cf067b3daaf0fd88952718/python/sglang/srt/mem_cache/memory_pool.py#L1674)) | none inside a forward; a transfer runs while other requests compute |
| Host layout and copy | `layer_first`, `page_first` (a host page holds every layer) or `page_first_direct`; `io_backend` `kernel` (GPU kernels that read and write pinned host memory directly) or `direct` (memcpy per run); write-back staged through a 64-page device buffer into the `page_first` host pool ([`pool_host/base.py` `_WRITE_BACK_STAGING_PAGE_CHUNK`](https://github.com/sgl-project/sglang/blob/d9ce511646afbdc951cf067b3daaf0fd88952718/python/sglang/srt/mem_cache/pool_host/base.py#L30)); host memory pinned with `cudaHostRegister` | pinned (registered) CPU blocks; `swap_blocks_batch` copies a list of (source, destination, size) descriptors in one call, or a Triton kernel through unified addresses for batches of 16 or more ([`swap_blocks_triton.py`](https://github.com/vllm-project/vllm/blob/8420dd20fb9ac229a0e7f6e2a565557f747109f9/vllm/v1/kv_offload/cpu/swap_blocks_triton.py)) |

**Design taken** (tree `src_q36`; `paged.py`, `PagedKVCache._copy_pages`).
- Host pages in SGLang's `page_first` layout: a host page is every layer of a device page in one block of 2.5 MiB, so a run of consecutive host pages moves in one DMA, whatever the device pages are.
- On a GPU a write-back gathers the device pages into a staging buffer of 128 pages (`index_select` and a permuted copy, on the device) and moves one DMA per run of consecutive host pages into the pinned buffer; a load-back moves the runs into the staging buffer and scatters them with `index_copy_`. Chunks of 128 pages reuse the buffer in stream order.
- Ordering, as vLLM's and SGLang's: one copy stream of its own waits for the current (forward) stream before it starts, and the forward stream waits for the copy's end event; no host synchronisation. One stream for both directions keeps a load-back behind a write-back of the same host page (both orders hold by FIFO).
- A write-back is reported done when it is issued (the native scheduler then demotes or frees its device pages): whatever later reuses those pages is a forward behind the copy's event, or another copy on the same stream.
- The copies' device time comes from timing events polled at the next plan with copies (`host_copy_ms`); the plan timing's `kv_host` record gains `gpu_ms` and `running`.

**Not taken yet.** SGLang's layer-by-layer overlap of a load-back with the forward: the wait sits inside the forward, and LLaDA2.x's decode forwards are CUDA graphs (`--use-decode-cuda-graph`), where a wait on an event recorded outside the capture cannot be captured as SGLang's eager accessor does; it could apply to the eager prefill forwards. Copy kernels on unified addresses (SGLang's `kernel` backend, vLLM's Triton kernel): useful when runs are short, since each run costs a launch here. Registering host memory with `cudaHostRegister` instead of PyTorch's caching host allocator, which rounds an allocation up to a power of two (`roundSize = c10::llvm::PowerOf2Ceil(size)` in `ATen/core/CachingHostAllocator.h` of PyTorch 2.8: 16,385 pages of 2.5 MiB become 64 GiB pinned).

**Check.** CPU tests (`test_kv_host_tier.py`: the page-first layout, runs, chunks smaller than a copy, the engine's order and `gpu_ms`; skx-dev job 3628835); on the GPU the same round trip on its own stream (`test_copies_in_chunks_and_runs_round_trip_exactly[cuda]`), texts one request at a time with and without the tier, and the agent replay's capacity with the old and the new copies in one job.

## 19. How vLLM allocates Diffusion-Gemma's KV (survey 2026-10-22, written 14:12; user: "先去看看 vLLM 的 DiffusionGemma 是怎么分配 KV 的")

**The question** (`dev_guide.md` Section 10.86). FluxServe's Gemma runner reserves `max_model_len` = 4,096 positions in every layer for each of R + 1 slots, so R = 16 fills the memory while a request uses 587 tokens on average. How does vLLM, whose DiffusionGemma our runner follows for its per-request state (Section 13.3), lay out the KV? Read in a clone of vLLM at `c722f3a` (2026-10-22) and in vLLM's post [How vLLM Serves DiffusionGemma](https://vllm.ai/blog/2026-06-10-diffusion-gemma).

| | vLLM | Source |
|---|---|---|
| The canvas | Rides the speculative-decoding path: the served canvas length is the number of speculative tokens, so every step a running request is scheduled its committed tokens plus one canvas of "draft" positions, and the KV manager allocates blocks for them. A denoising step reports `num_rejected = query_len` (the post: "the KV cache position does not move; only a commit advances it"); the commit runs causally ("encoder mode"), writes the canvas's KV as an autoregressive model would and advances the position, so the prefix cache "works out of the box" | [`config/vllm.py` `num_speculative_tokens`](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/config/vllm.py#L611), [`core/sched/diffusion_scheduler.py`](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/v1/core/sched/diffusion_scheduler.py), [`models/diffusion_gemma.py` `_compute_num_rejected`](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/model_executor/models/diffusion_gemma.py#L357) |
| The pool | One pool of blocks for all requests; a request holds blocks for prompt + committed canvases + the current canvas, growing at each commit. Nothing is reserved per request for `max_model_len`; `max_num_seqs` is a separate cap on running requests | [`core/sched/scheduler.py` `allocate_slots`](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/v1/core/sched/scheduler.py#L834) |
| Admission | A waiting request starts when its whole prompt's blocks fit (`scheduler_reserve_full_isl`, default on) above an optional watermark (default 0); its later canvases are not reserved | [`scheduler.py` L1320](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/v1/core/sched/scheduler.py#L1320), [`config/scheduler.py` L190–201](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/config/scheduler.py#L190) |
| A full pool | Preemption by recompute: the victim is the last admitted running request (FCFS) or, with `--scheduling-policy priority`, the one of the worst (priority, arrival); its blocks are freed, its computed tokens reset to 0 and it goes back to the front of the waiting queue, where the prefix cache can return its committed blocks if they were not evicted | [`scheduler.py` L851–890](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/v1/core/sched/scheduler.py#L851), [`_preempt_request`](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/v1/core/sched/scheduler.py#L1658) |
| Two layer geometries (25 sliding-window layers of 8 KV heads × 256, 5 full layers of 2 × 512) | The hybrid KV manager keeps one block table per group of same-type layers and makes every page the same size in bytes by raising the block size of the layers with smaller pages: Gemma's full layers (4,096 B per token and layer) get blocks of twice the tokens of the sliding layers (8,192 B) | [`core/kv_cache_planning.py` `unify_kv_cache_spec_page_size`](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/v1/core/kv_cache_planning.py#L346), [`_get_kv_cache_groups_uniform_page_size`](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/v1/core/kv_cache_planning.py#L416), [`models/gemma4.py` `per_layer_sliding_window`](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/model_executor/models/gemma4.py#L509) |
| Sliding-window layers | Blocks wholly before a layer's window are freed as the request grows; while denoising, a canvas token also attends to the W tokens after it (the post: a window of 2W + 1) | [`single_type_kv_cache_manager.py` `SlidingWindowManager.get_num_skipped_tokens`](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/v1/core/single_type_kv_cache_manager.py#L1144), [`remove_skipped_blocks`](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/v1/core/single_type_kv_cache_manager.py#L681) |
| Mixed batches | Prefill, denoising and commit rows share a forward with a causal flag per request; FlashAttention is raised to FA4 for it | [`DiffusionGemmaModelState.prepare_attn`](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/model_executor/models/diffusion_gemma.py#L1069), [`attention/backends/fa_utils.py` L155](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/v1/attention/backends/fa_utils.py#L155) |

**Against FluxServe's Gemma runner** (`runners/diffusion_gemma/serving.py`, `layers/attention/diffusion_gemma_flashinfer.py`).
- *Allocation:* fixed slot ranges (`DiffusionGemmaPagedKVCache.page_table` is `arange`), every layer at full length, the scheduler given exactly R slots' pages; vLLM allocates by length from a shared pool. Our LLaDA and Nemotron runners already take the native scheduler's pages per plan (`op.occupied_pages` → `PagedKVCache.set_page_tables`), so the scheduler side (pages by length, a block's pages at its start) exists; the Gemma cache lacks `set_page_tables` and a pool sized from the memory.
- *A full pool:* vLLM recomputes the victim; FluxServe's native scheduler retracts only through the host tier (dev_guide 10.83) and otherwise drops a request. For Gemma's requests (at most 2,395 tokens in this workload) a recompute is one causal prefill of the prompt and the committed canvases; with the fused sampler, whose draws depend only on the seed, canvas, step and position (Section 13.3), the output should not change (not checked). SGLang also retracts by recompute (`--retraction-policy priority`, Section 18.2).
- *Sliding windows:* vLLM frees what lies outside the window; for this workload it saves nothing (99.5% of the requests are within 1,280 tokens, dev_guide 10.86).

**What to take** (proposed to the user, not started): (1) pages by length for Gemma: `set_page_tables` on Gemma's cache from `op.occupied_pages`, the pool sized from the memory and given to the scheduler (vLLM's allocation, our LLaDA and Nemotron path), the decode graphs' page indices checked; R then up to 27–34 with every resident at its longest, more with over-commitment (dev_guide 10.86). (2) For over-commitment, preemption by recompute with the victim chosen by priority (vLLM's priority policy = our retraction by priority), instead of porting the host tier, which pays for long contexts, not for Gemma's short ones. (3) No sliding-window trimming for this workload.

## 20. Paged KV and recompute preemption for Diffusion-Gemma: prior art and our design (survey and design 2026-10-22, written 14:25; user: "分页和重算抢占要一起做吧，另外也不要照抄vllm，最好有自己的insight，在他们的设计上面做出更好的优化（从最新的paper里学习）")

### 20.1 Prior art

| System or paper | Admission under a KV budget | A full pool | What a preempted request loses |
|---|---|---|---|
| vLLM (`c722f3a`, Section 19) | myopic: the prompt's blocks fit now | recompute the last admitted, or the worst static priority ([`scheduler.py` L851](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/v1/core/sched/scheduler.py#L851)) | its KV; for DiffusionGemma also the canvas: the worker treats a preempted request as finished ([`gpu/model_runner.py` L1178](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/v1/worker/gpu/model_runner.py#L1178)) and re-adding it draws a new random canvas with step 0 and no self-conditioning ([`DiffusionGemmaRequestStates.add_request`](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/model_executor/models/diffusion_gemma.py#L755)), so the canvas's denoising is repeated and the output changes |
| SGLang (`a90e9c5`) | each running request reserves its remaining `max_new_tokens` times one global ratio (0.7, decaying to 0.098 over 600 steps, reset from the observed decoded share after a retraction), and the future peak is checked by walking the requests in order of tokens left ([`schedule_policy.py` L1238–1262](https://github.com/sgl-project/sglang/blob/a90e9c5dd8973cdb84af4ff6154c7b4958083b31/python/sglang/srt/managers/schedule_policy.py#L1238), [`new_token_ratio_tracker.py`](https://github.com/sgl-project/sglang/blob/a90e9c5dd8973cdb84af4ff6154c7b4958083b31/python/sglang/srt/managers/scheduler_components/new_token_ratio_tracker.py)); skipped for sliding-window hybrids | recompute; fewest output tokens or worst priority | its KV |
| TensorRT-LLM `GUARANTEED_NO_EVICT` | the worst case of every request fits | none | — (here R = 27, Section 10.86) |
| MC-SF, Jaillet et al. ([arXiv 2502.07115](https://arxiv.org/abs/2502.07115)) | shortest predicted output first; the largest prefix whose memory stays within M at every future step under predicted lengths (upper bounds), a margin α = 0.1 of M for noisy predictions; O(1)-competitive in restricted cases | none (non-preemptive) | — |
| Sorted-F, Wang, Ye, Zhou ([arXiv 2508.06133](https://arxiv.org/abs/2508.06133)) | batches by an F-metric; online refinement õ ← max(õ, generated + 1) | evict in order of õ (stated, not evaluated; restart cost left out) | — |
| Service-induced congestion ([arXiv 2606.15555](https://arxiv.org/abs/2606.15555)) | myopic admission creates synchronized memory peaks and eviction cascades (up to 50% throughput lost); rate-limit admission to the eviction-free throughput; mix decode lengths | eviction | — |
| Non-clairvoyant KV scheduling, Feng, Yang, Zhang ([arXiv 2601.22996](https://arxiv.org/abs/2601.22996)) | geometric slicing with restarts, no length knowledge | kill and restart (swap I/O "often prohibitively expensive") | its progress |
| dLLM servers: BlockServe ([arXiv 2607.08930](https://arxiv.org/abs/2607.08930)), Sangam ([arXiv 2607.04206](https://arxiv.org/abs/2607.04206)), HERALD ([arXiv 2606.21633](https://arxiv.org/abs/2606.21633)) | token-budget refill; deficit token budget; KV in host DRAM | BlockServe preempts only at block boundaries; Sangam re-prefills at every block boundary by design | none keeps a partly denoised block across a memory preemption |
| FluxServe native (`forward.cpp`) | the first chunk's pages fit (myopic) | a request that cannot get its next block's pages is skipped while others run; only when no forward can be formed is a victim retracted (most tokens, or worst priority with `--retract-by-priority`); without the host tier it is dropped | everything (the request fails) |

### 20.2 Our design (what is ours, and why it fits a block-diffusion model)

1. **Recompute preemption that keeps the canvas.** A Gemma request's state has two parts of very different cost: its KV (prompt and committed canvases), rebuilt by one causal prefill, and its open canvas (tokens, argmax, step, self-conditioning embeddings, acceptance history: about 1.4 MB), which took up to tens of denoising forwards. A preemption drops the KV and keeps the canvas and the request's seed; the resumed request prefills its prompt and its committed canvases, then continues the same canvas at its step. With the fused sampler the draws depend only on (seed, canvas, step, position) (Section 13.3), so the continuation draws what an uninterrupted run draws. Cost: one prefill (gate2, job 3619912: plans with prefill rows 219 ms at the median against 189 ms for full decode plans) against vLLM's repetition of the open canvas (on average half of about 13 forwards, about 84 ms of row-forwards at δ = 12.92 ms) and a changed output.
2. **Chance-constrained admission from the scheduler's own estimator.** The kNN model that orders the requests already gives each request a distribution of its remaining blocks (`NeighborModel.remaining_blocks_pmf`: the prompt neighbours' block counts at arrival, the block or mask neighbours later). For Gemma a block is a canvas is a page, so a request's final footprint is its pages now plus its remaining canvases. A waiting request is admitted, in the policy's order, only while the probability that the residents' final footprints, convolved, exceed the pool (less a margin of B_f pages for the next plan) stays at most ε. Against vLLM's myopic check, SGLang's one global ratio and MC-SF's deterministic upper bounds: per-request distributions from the same estimates that order the queue, refined as blocks finish (Sorted-F's refinement follows from conditioning on the blocks done) and after the first forward (the mask profile); the bound uses final footprints, so it is conservative, and what slips through is caught by (1).
3. **The victim is the worst estimated priority**, the most tokens among equals (`--retract-by-priority`, the native victim choice): under SRPT it is served last anyway, and with (1) its restart costs one prefill.
4. **One page table for every layer.** Gemma's 25 sliding-window layers (8 KV heads × 256) and 5 full layers (2 × 512) keep tensors of their own shapes but share page ids; vLLM's per-group tables exist to free sliding-window blocks, which saves nothing when 99.5% of the requests stay within 1,280 tokens (Section 10.86).
5. **Raw canvases for KV accounting.** Gemma's output drops pad tokens, while the KV holds all 256 positions of a committed canvas; the native scheduler's token count, its pages and a restart's prefill use the raw canvas tokens.

Not now: preempting a worse-priority resident when a better one cannot get its next canvas's pages (vLLM's priority mode; a change in the native scheduler, which skips such a request until a page frees), since (2) is meant to make shortages rare; the arrival probe as admit-then-preempt (with (1) a probed request's prefill and first forward are not wasted, unlike the shadow's).

### 20.3 Build (tree `src_q37` = `src_q36` + these; Python only, native build `pyenv/site_q35`)
- `DiffusionGemmaPagedKVCache`: a pool of N pages plus one dummy page, `set_page_tables` from the plan's `occupied_pages` (as `PagedKVCache`), page ids in `build_metadata` from the table; the spare slot of the graphs' padding rows on the dummy page.
- The runner: `--gemma-paged-kv` (the pool from `--scheduler-num-device-pages`, or profiled with Gemma's bytes per page: the sum over its layer geometries); `preempt_paged_requests` releases the slot and keeps the canvas, generator and seed; `kv_token_ids` (raw canvases) in `ForwardStepResult`.
- The engine: with `--preempt-recompute`, a request the native scheduler drops is preempted in the runner and requeued in the adapter (prompt + raw committed tokens as its prefill) instead of failed; counts in the plan timing.
- The adapter: `--kv-admission predictive` with `--kv-admission-eps` and `--kv-admission-margin`; the waiting queue in the adapter (as the probe's), the convolution of the residents' pmfs.
- Tests: the stand-in model through the real native scheduler: paged pages against fixed slots (identical outputs), a pool too small for the requests (preemptions, identical outputs, the canvas kept), admission never over the bound when the estimates are exact; GPU gate prepared, its place in the queue the user's.

## 21. How OSDI serving papers write sentences and lay out their sections (survey 2026-10-22, evening; user: "看看osdi的其他serving类文章来整理语句和排版，向他们学习")

Read in their LaTeX sources (arXiv e-prints, `fluxsched/survey/osdi_src/`): DistServe ([2401.09670](https://arxiv.org/abs/2401.09670)), Sarathi-Serve ([2403.02310](https://arxiv.org/abs/2403.02310)), Llumnix ([2406.03243](https://arxiv.org/abs/2406.03243)), ServerlessLLM ([2401.14351](https://arxiv.org/abs/2401.14351)), InfiniGen ([2406.19707](https://arxiv.org/abs/2406.19707)), all OSDI '24, and NanoFlow ([2408.12757](https://arxiv.org/abs/2408.12757), OSDI '25). Statistics by `fluxsched/m7/style/style_stats.py` (comments, figures, tables, math and citations stripped):

| text | words/sentence (mean, P90) | sentences > 40 words | median words/paragraph |
|---|---|---|---|
| the six OSDI papers | 21.1–23.9, 32–36 | 4–7% | 29–86 |
| our §2.2 / §3 / §4 / §6.3–6.5 (before the rewrite) | 50.2–56.6, 74–96 | 67–70% | 181–256 |
| the team's introduction | 25.5, 35 | 6% | 96 |

What they do, and what the rewrite of our sections takes:
- **One idea per sentence**, about 20–25 words; numbers in their own short sentences; "This is because ..." as a separate sentence after a result.
- **Short paragraphs** (3–6 sentences) that open with their claim; a roadmap sentence opens a section ("In this section, we first ... We then ...", Sarathi-Serve §3).
- **Motivation as measured takeaways:** after each analysis, a bold-italic "Takeaway-N: ..." (Sarathi-Serve §3) or a bold "Observation"/"Insight" (InfiniGen, NanoFlow).
- **Design subsections** open with the problem and its cost, name the key characteristic they exploit ("the KV cache is append-only", Llumnix §4.2), state the mechanism, and point to its evaluation (§x); the overview's first sentence is the key idea (Llumnix §4.1).
- **Run-in heads** (`\paragraph{}`, `\textbf{}`, DistServe's `\parabf{}`) for sub-topics; lists for goals and for the evaluation's questions (NanoFlow §6: an itemized list of questions with § references; setup with bold Hardware / Models / Baselines / Datasets).
- **Results paragraphs** state the figure and the headline number first ("Figure X shows ...; NanoFlow has on average 2.62× higher ... than vLLM"), then the reason; per-workload paragraphs under bold heads (DistServe §6.2: Chatbot., Code completion., Summarization.).
- **Captions** are one or two sentences: what is plotted, and often the takeaway (NanoFlow: "NanoFlow outperforms all baselines for all the workload settings").

## 22. What agent-serving systems predict, and for what (survey 2026-10-22, written by 21:03; user: "那agent的叙事可能就要改改？还是说agent有别的预测方法？我的预测方案能适配agent吗？")

Section 14.3 lists the systems; this section asks what each one estimates. Read: the arXiv abstracts of SMetric and HexAGenT; the rest from their abstracts as listed by search (not the full papers).

| System | The unit it schedules | What it estimates, and how | What the estimate decides |
|---|---|---|---|
| Autellix ([arXiv 2502.13965](https://arxiv.org/abs/2502.13965)) | the program (session) | nothing ("non-clairvoyant"): the program's attained service so far, PLAS; ATLAS takes the maximum over a DAG program's threads (the critical path) | the order of the LLM calls (least attained program first); routing over engines |
| Continuum ([arXiv 2511.02230](https://arxiv.org/abs/2511.02230), ICLR 2026; [code](https://github.com/Hanchenli/vllm-continuum)) | the program | a time-to-live per tool call from the KV reload cost and the benefit of keeping the program's order | whether a program's KV stays pinned on the GPU during its tool call; program-level FCFS |
| KVFlow ([arXiv 2507.07400](https://arxiv.org/abs/2507.07400), NeurIPS 2025) | the agent of a multi-agent workflow | steps-to-execution, read off a known agent step graph | eviction of prefix-cache nodes; prefetching from the CPU before an agent's turn |
| SMetric ([arXiv 2607.08565](https://arxiv.org/abs/2607.08565)) | the session | no trained predictor: the session's turn and the local KV hit of a request | routing: first turns for load balance, later turns to the instance with the highest hit |
| HexAGenT ([arXiv 2605.16637](https://arxiv.org/abs/2605.16637)) | the workflow | a running estimate of the workflow's standalone completion horizon | priority of ready calls by the risk of missing the horizon; prefill and decode placement on heterogeneous GPUs |
| Talaria ([arXiv 2607.17181](https://arxiv.org/abs/2607.17181)) | the session | characterizes sessions (median 11 model calls, P95 49, maximum 187) | serverless placement of sessions |
| SAGA ([arXiv 2605.00528](https://www.alphaxiv.org/abs/2605.00528)), PASTE ([arXiv 2603.18897](https://arxiv.org/abs/2603.18897)) | the workflow | KV reuse across tool calls from agent execution graphs; future tool calls from recurring patterns | workflow-atomic cluster scheduling; running tools in parallel with generation |

**What follows for FlowServe.** No system above estimates the length of one LLM call: the agent-serving literature schedules the session or program and estimates at that level (attained service, a completion horizon, steps to the next turn, tool-call time-to-live), and its metric is the job's (program's) completion time. None estimates a session's remaining work from the serving model's own states; Autellix's PLAS assumes that more attained service means more left (decreasing hazard), which our offline check finds reversed on SWE sessions (dev_guide 10.94). The adaptation keeps our method's parts (retrieval among calibration sessions on the model's own vectors, train-free, the estimate refreshed as the request proceeds) and changes the target: from the forward passes a call has left to the rounds and the context-weighted work a session has left, and whether this round is its last.

## 23. Session-level orders for agent rounds: the implementations we follow (survey 2026-10-22, written by 21:33; user: "我同意走扩展路线")

| Reference | What it does, as implemented | What we take |
|---|---|---|
| Continuum, [vllm-continuum](https://github.com/Hanchenli/vllm-continuum) (commit `316a587`, 2026-03-19; clone `survey/vllm_continuum`) | The request carries `job_id` (and `is_last_step`, `this_func_call`, `last_func_call`) as extra fields of the OpenAI request (`vllm/entrypoints/openai/protocol.py`). `ContinuumRequestQueue` (`vllm/v1/core/sched/request_queue.py`) records each job's first entry time and pops the waiting request whose job entered first, pinned jobs first. The preemption victim (`Scheduler.pop_running_request_based_on_last_step`, `vllm/v1/core/sched/scheduler.py`) is the running request whose job entered last, among those not at their job's last step. TTL: argmax over the recorded durations of the tool (an empirical CDF per tool name) of P(the tool returns within τ) × (cache-miss + out-of-order cost) − memory × τ (paper, arXiv 2511.02230). `--scheduling-policy continuum`. | Job-level FCFS as `--policy-session fcfs`; its victim as retraction by priority (the session served last); the session from the request id the replay client already sends (`<session>/r<k>`), not a new request field. `is_last_step` comes from the client in Continuum; we estimate it (AUC 0.985 offline, dev_guide 10.94). No TTL: the replay has no tool time. |
| Autellix, [arXiv 2502.13965](https://arxiv.org/abs/2502.13965) (no public code found) | PLAS: a program's service is "the total runtime of all prior completed LLM calls", updated when a call finishes; priorities binned into K queues with demotion after a quantum; anti-starvation promotes a call to the top queue when (waiting / service) of program and call ≥ β; the scheduler runs every N decode steps; the frontend opens a session (`start_session`) and annotates every call with session, program and thread ids. | PLAS as `--policy-session plas`: attained service = the wall time of the session's finished rounds from their first plan to their end, without the queues (our native scheduler takes continuous priorities) and without the anti-starvation (the order is a baseline). |
| γ-Boost ([arXiv 2404.08826](https://arxiv.org/abs/2404.08826); our guard, `policy.py`) | Ranks by arrival − b(s). | Over sessions: the session's start − b(its remaining work), so γ → ∞ is Continuum's job-level FCFS and γ → 0 the order of the estimates. |

No precedent found for estimating a session's remaining rounds from the serving model's own states (dev_note 22).

## 24. Tensor parallelism for the scheduler's parts of the engine (survey 2026-10-22, written by 22:08; user: "可以改代码支持TP4（我记得原本引擎已经支持TP，EP那些了，你可以先看看）")

**What FluxServe already does.** It serves LLaDA2.0-flash at TP = EP = 4 (`docs/serving/llada2.X/llada2.0.md`). Rank 0 runs the engine and broadcasts every plan (`engine/distributed_executor.py`: `broadcast_object_list` of the forward op and the requests' state); the other ranks run the same plan on their shard; the decode loop broadcasts rank 0's tokens and loop predicates after each forward so that every rank takes the same branches (`runners/llada/fa4.py`, `broadcast_if_needed`, the fused step's broadcast); the vocabulary head gathers the ranks' logits (`models/llada2.py`, `_get_logits`), which our masked head calls, so it is TP-aware as it is.

**What was single-rank, and the reference each fix follows.**

| Ours | Why it broke under TP | Reference | Fix (tree `src_q42`) |
|---|---|---|---|
| Plans of T forwards (`plan_decode.py`) | workers rebuilt every request from the payload at each plan; `PlanState` recognises a paused block's owner by the request object, so the workers restarted blocks that rank 0 continued, and `partial_block_forwards` was not sent | vLLM v1's workers keep `CachedRequestState` per request (`vllm/v1/worker/gpu_model_runner.py` line 677, `self.requests`) and update it from the scheduler's output (`_update_states`, line 1167; `NewRequestData` once, `CachedRequestData` deltas, `vllm/v1/core/sched/output.py` lines 41 and 138; clone `survey/vllm_main` at `8420dd2`) | `_WorkerStates`: one object per request on each worker, updated in place, dropped on release; the payload carries `partial_block_forwards` |
| Admission vectors (`TokenVectorizer`) | read `word_embeddings.weight`, one rank's vocabulary shard | the vocabulary head's own all-gather of the shards (`_get_logits`); `VocabParallelEmbedding`'s layout (rank r holds rows r·n to (r+1)·n of the padded table) | `full_input_embedding_table`: all ranks gather the shards once at startup, in chunks of 8,192 rows to the CPU, padding cut off |
| The KV host tier's copies | run on rank 0 only, while each rank holds its heads of every page | vLLM's KV connectors: the scheduler's decisions travel to every worker in `SchedulerOutput.kv_connector_metadata` (`output.py` line 283) and each worker moves its own shard (`offloading_connector.py`); SGLang's HiCache controller runs per TP rank | the copy is broadcast as a command before rank 0 issues its own; every rank copies on its own stream, ordered before its next plan's forwards as on rank 0 |
| Recompute preemption (`--preempt-recompute`) | the runner's slot hand-back is single-rank | — | unchanged: Diffusion-Gemma runs on one GPU |

Not covered: `--enable-dp-attention` (the table is gathered over the tensor-parallel group), and anything GPU-specific (CUDA graphs with plans at TP > 1, FA4's paged KV with split heads), which only a GPU run checks (`experiment.md` B.0f).

## 25. SGLang's dLLM serving for J9: version, flags, sm_120 (survey 2026-10-22, written by 22:35; user: "可以" to preparing the SGLang environment before its turn)

- **Version.** The team's harness (`test/benchmark/sglang/`) ran 0.5.12.post1 (PyPI, 2026-05-23: torch 2.11.0, flashinfer 0.6.11.post1, sglang-kernel 0.4.2.post2). The newest on PyPI on 2026-10-22 is **0.5.22** (2026-10-16: torch 2.14.1 on CUDA 13.0, flashinfer 0.7.1, sglang-kernel 0.4.9, transformers 5.19.0, triton 3.8.0). J9 is prepared with 0.5.22, the version a reviewer expects at the time of measurement; `m7/sglang/install_sglang.sh <version>` builds any other (the choice can be revisited with the team).
- **dLLM support** ([docs](https://docs.sglang.io/docs/supported-models/diffusion_language_models)): LLaDA2.0 (mini, flash), SDAR, Diffusion-Gemma; algorithms LowConfidence (`threshold` default 0.95, `block_size` default 32), JointThreshold (LLaDA2.1), Gemma4Renoise; **FDFO scheduling on by default** (`--dllm-fdfo`): a request leaves the batch as soon as its block resolves, i.e. step-level refill as our plans of T forwards do. So the comparison is engine against engine, both with step-level refill.
- **Flags of 0.5.22 against the team's 0.5.12 harness** (checked with 0.5.22's argument parser): `--max-running-requests`, `--mem-fraction-static`, `--context-length`, `--chunked-prefill-size`, `--schedule-policy` (fcfs, lof, lpm, priority, hrrn, shortest-prefill-first, ...), `--disable-radix-cache`, `--dllm-algorithm(-config)`, `--attention-backend` (flashinfer, triton, fa3, fa4, `llada2_cfg_flashinfer`, ...) exist; `--disable-piecewise-cuda-graph` and `--model-type` do not: the graphs are now `--disable-prefill-cuda-graph` / `--disable-decode-cuda-graph` / `--cuda-graph-backend-decode`.
- **sm_120.** `sgl_kernel` loads `sm90/common_ops` on Hopper and `sm100/common_ops` on every other GPU (`sgl_kernel/load_utils.py`); the sm100 library carries `sm_120a` code. On the login node it fails only for want of `libcuda.so.1` (no driver there); DWS ran SGLang 0.5.10 on the same GPU.
- **Same prompts.** The model's own chat template renders the same text in SGLang's environment (transformers 5.19.0) and FluxServe's (5.15.1): `<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>…<role>ASSISTANT</role>`; both servers call `apply_chat_template`, so the team's separate `llada2_chat_template.jinja` (missing from our copy) is not needed.
- **Token counts.** SGLang streams OpenAI's usage chunk on request (`stream_options.include_usage`), with `prompt_tokens_details.cached_tokens`; our client reads it with `--usage` (tree `src_q42`). SGLang reports no admission wait.

## 26. Diffusion-Gemma at R = 64 in bursts: the first forward before the order, and keeping it (survey and design 2026-10-23, written 13:17; user: "或者能按照agent的处理办法来处理这个吗", then "可以，开始移植", then, after the correction below, "那就按照你的建议来")

**The problem** (GP1c, job 3631048; `dev_guide.md` Section 10.99). On the page pool at R = 64, Diffusion-Gemma's BurstGPT W2 burst puts up to 942 requests in the system; half the requests wait more than 1 s for a slot (mean 94.5 s, P90 352 s) and the wait is 85% of the latency, so the order of admission decides W2 and it is made with the prompt vector alone (held-out tau 0.435). Poisson 1.0 has no wait at R = 64 (at most 65 in the system). A large R as on the LLaDA models is out of reach: a token's KV is 225 KB (5.5x LLaDA2.2-mini's), so W2's peak would need about 120 GB of KV.

**A correction: the KV host tier does not make R large.** The agents' host tier (dev_note 18) was first proposed for Gemma (dev_guide 10.100's answer to the user). The native scheduler (`flux-scheduler/csrc/scheduler/operations/forward.cpp`, `newForwardOperation`, `schedulePrefillFirstChunk`) admits a request only with a free request slot and free device pages for its prompt (it evicts unlocked prefix-cache pages, never a resident), and retracts a resident to the host only when a round can form no operation at all. With a host tier the resident set therefore stays what the 272 device pages hold (about 100–130 of Gemma's requests); the tier only saves a retracted request's committed canvases from recomputation, which for Gemma's short prompts (83 tokens on average) is cheap anyway. Porting it was stopped before any code (user agreed).

**Prior art for "run the first part, then decide, then park".**
- FastServe (Wu et al., NSDI '26; arXiv 2305.05920): skip-join MLFQ, a job's first iteration decides the queue it joins; token-level preemption with proactive KV swapping between GPU and host overlapped with compute. No public code found.
- InferCept (Abhyankar et al., ICML '24; arXiv 2402.01869): for a paused request, preserve the KV, discard and recompute it, or swap it, by the least waste (memory held over time against recomputation); recomputation wins for short contexts. No public code found.
- TRAIL (Shahout et al., ICLR '25; arXiv 2410.01035): the remaining length from the model's own layer embeddings during decoding (our mask vector's idea), SRPT with limited preemption, only early in a request (low memory then).
- Our own: the arrival probe (dev_guide 6.10, PR1/PR2; tree `src_q25` on): a shadow of a waiting request runs its prefill and first denoising forward in an extra slot, its mask vector ranks the waiting request, and the shadow is aborted, so the request later repeats the shadow's work; and recompute preemption that keeps Diffusion-Gemma's open canvas (dev_note 20, `src_q37`): a request whose KV is dropped comes back with one prefill of its prompt and committed canvases and continues its canvas at the step it reached, drawing what an uninterrupted run draws.

**Design: the probe keeps its forwards (`--policy-probe-keep`, tree `src_q44`).** The two built mechanisms compose. A shadow is the request under another id with the same prompt and seed, so its open canvas is the canvas the request will draw, at the step the request would reach. When the shadow is aborted, its canvas (tokens, argmax, step, self-conditioning embeddings, acceptance history, step records), generator and seed go to the request; the request is admitted later in the probe's order, is prefilled again (its prompt only, the cheap part), and continues the canvas instead of repeating the shadow's denoising forwards. This is "probe, then park by discarding the KV" (InferCept's choice for short contexts) without new parking logic: the probe's admission order and queue gate stay as they are.
- *Rules.* Only with plans of T forwards (the canvas loop draws every canvas anew). A shadow never commits a canvas: once its canvas has converged it leaves the plan's remaining forwards, so the handed-over canvas is always at the first block (phase "denoise" or "commit"). The canvas goes only to a request that has none yet (a request admitted and decoding before its probe reported keeps its own) and only if the request is still alive (the engine checks; a request aborted while waiting was released already). One rank only, as recompute preemption.
- *What is saved.* Per probed request, the shadow's denoising forwards of its first plan (two with T = 2; 1 of about 28 row-forwards of an average Gemma request each); what remains is the prompt's second prefill. On the CPU stand-in (two residents, two probe slots, seven requests): five shadows handed over, ten denoising steps kept, no forward repeated; without the hand-over the five probed requests repeat ten forwards.
- *Open questions for the GPU.* The probe slots take decode rows first (shadow priority) while B_f = 8, so the slot count trades probing speed against the residents' progress (4 chosen: at most half the rows); the queue gate at 2R (PR2's) limits probing to bursts; whether the canvas vector ranks Gemma's waiting requests better than the prompt vector (J3c measures its tau) decides whether the probe pays at all.

## 27. Agent serving in 2026: what the problem needs that our replay lacks, and where a dLLM differs (survey 2026-10-24, written by 17:17; user: "但是这样似乎没有更好的insight了，你再去调研一下呢，看看有没有什么更好的解决办法？")

Context: on our replay (OpenHands sessions on SWE-rebench, rounds back to back, no tool time, R = B_f = 16 with the host tier) the agent result reduces to the memory path plus an order of sessions, and our estimate ties session-FCFS (AG4, dev_guide 10.103; the free-probe bound 10.108; the first prompt predicts nothing, 10.109). What the 2026 systems do:

| System | Problem it solves | Signal | Needs tool time? |
|---|---|---|---|
| Continuum ([arXiv 2511.02230](https://arxiv.org/abs/2511.02230), ICLR'26; code read in §23) | keep or evict an agent's KV during a tool call | TTL from reload cost and queueing; tool duration from history; program-level FCFS | yes |
| TokenCake ([arXiv 2510.18586](https://arxiv.org/abs/2510.18586)) | multi-agent KV: offload idle KV during function calls | event-driven, opportunistic | yes |
| MORI ([arXiv 2606.00866](https://arxiv.org/abs/2606.00866)) | which programs' KV sit in HBM vs DRAM | "relative idleness": busy phases of short tool calls vs idle phases of long ones; Claude Code traces; 20–71% throughput | yes |
| Ask the Tool, Don't Guess ([arXiv 2609.18849](https://arxiv.org/abs/2609.18849)) | the same eviction decision | tools report their own progress; pre-call predictions of duration rank poorly; p90 TTFT after tool calls −21% vs LRU | yes |
| CacheScout ([arXiv 2608.14624](https://arxiv.org/abs/2608.14624)) | eviction and prefetch for multi-agent | online-learned execution transitions; hit rate +10–18 points | partly |
| ConServe, "Observation, Not Prediction" ([arXiv 2606.01839](https://arxiv.org/abs/2606.01839)) | per-turn PD disaggregation needs unknowable predictions | conversation-level unit: turn-1 prefill, then pin the conversation to one decoder | no |
| SPORK ([arXiv 2607.03333](https://arxiv.org/abs/2607.03333)) | the GPU idles while tools run | a probe fork predicts the next tool (74.6–99.6%) and dispatches it during the remaining chain of thought; GAIA P95 −18%; tool wait 16–37% of wall time | yes (real tools) |
| PASTE ([arXiv 2603.18897](https://arxiv.org/abs/2603.18897)) | same | application control-flow patterns; task time −48.5% | yes |
| DLLM-Searcher, P-ReAct ([arXiv 2602.07035](https://arxiv.org/abs/2602.07035)) | a dLLM decodes the tool call first and keeps thinking while the tool runs | model trained (agentic SFT + VRPO) to prioritise the tool_call span; ~15% faster | yes |
| DLLM Agent ([arXiv 2602.07451](https://arxiv.org/abs/2602.07451)) | dLLMs as agent backbones | fewer rounds and tool calls, >30% faster end to end; more invalid tool schemas | — |
| Bitter Lesson of dLLMs for agents ([arXiv 2601.12979](https://arxiv.org/abs/2601.12979)) | reliability | dLLMs lose JSON precision under diffusion noise | — |

Readings for FlowServe:
1. **Every KV-retention paper needs tool time**, the idle window between rounds. Our replay (SGLang's agentic-trace replay of nebius/SWE-rebench-openhands-trajectories) has none, and the dataset records no timing (its card: no timestamps or durations); Continuum's released results have job durations only. Without idle windows, R = B_f and the only decision left is the order of sessions, where even the Oracle gains 3% (AG4).
2. **Prediction before a call is the weak signal in the literature too** ("Ask the Tool", ConServe): observation (progress, the conversation unit) beats pre-call estimates, which matches 10.94–10.95 and 10.109.
3. **What is dLLM-specific.** (a) A block is denoised in parallel, so the tool call can be known before the round ends: the first forward's mask vector predicts the round's tool (accuracy 0.69 against 0.45; `finish` AUC 0.99, 10.94), and the tool span may commit before the block's last forward. AR systems must speculate (SPORK, PASTE) or train (P-ReAct is a dLLM, but trained). Limits: block diffusion is autoregressive across blocks, so only the last block's denoising can overlap; on LLaDA2.1/2.2 (editing decoders) a committed token can still change, so early dispatch is speculative there and exact only on threshold decoders without remasking (LLaDA2.0). Not measured: the forward at which the tool span completes (no per-position commit log exists; a short GPU trace would give it). (b) A round reads its context once per denoising forward, about 9.4 times for a one-block reply, against one read per token (about 53) for an AR model, so for dLLM agents the KV capacity rather than decode bandwidth binds; this is why the memory path pays (host tier 2.9×, asynchronous copies 1.83×) and why an order that interleaves sessions loses (per-round SRPT 1.47–1.57× slower: the scheduling problem has sequence-dependent setup costs, the reload of a session's context, and minimising setups dominates ordering by remaining work).
4. Options (proposed to the user, none started): (i) add modelled tool time to the replay (no public timing found for these trajectories; a per-tool model would be labelled as such), which makes KV retention, an effective R above B_f and the order of ready rounds real decisions; (ii) a per-position commit trace of the agent rounds (GPU, about 30–45 min) to measure how early the tool call is decided, the precondition of a train-free "act while denoising"; (iii) the locality account of (b) as the agent section's insight, with a working-set admission tested under memory pressure.

## 28. Fixed-shift softmax (FLX-OSS/flash-attn-dllm, branch `fixed-shift-softmax`): usable here? an sm_120 port? (survey 2026-10-24, written by 19:08; user: "去看一下：https://github.com/FLX-OSS/flash-attn-dllm.git里的AI/FIXED_SHIFT_SOFTMAX.md，看一下这个attention我们的能不能直接用？能不能写sm120的支持")

Source: [FLX-OSS/flash-attn-dllm](https://github.com/FLX-OSS/flash-attn-dllm), branch `fixed-shift-softmax` (head `a02ec08` "feat: add llada2 block casual support" on `9bdd4a5` "feat: add fixed shifted softmax implementation (forward)", both on FA4 `e9515d5`, the same FA4 commit as our image and our sm_120 paged-KV overlay `fa4_overlay/sm120_paged_kv`); `AI/FIXED_SHIFT_SOFTMAX.md`; paper: Stashuk, Yu, Shah, *Efficient FlashAttention on Blackwell via Fixed-Shift Softmax and Persistent Scheduling*, arXiv 2610.02229. Local clone `/scratch/11683/mwang26/fluxsched/survey/flash-attn-dllm`.

- **What it is.** `softmax_mode="fixed_shift"` in `FlashAttentionForwardSm100`: a constant shift instead of the running row max (no row max, no O rescale), a packed bf16 exp2 evaluator without MUFU (`fma.rn.f32x2`, `prmt`, `add.s32`, `fma.rn.relu.bf16x2`; weights within ±1.2% of 2^y), fp32 row sums of the rounded weights (`add.rn.f32.bf16`); forward only, bf16, non-causal, no softcap / mask_mod; varlen, paged KV (TMA and cp.async pages) and split-KV supported. Unchecked range contract: −87 < z < 88.7 − ln N − ln max|V| (z = scale·q·k − shift), otherwise NaN / garbage rows (a `HARDEN` option removes the NaN band). Accuracy: O's relative ℓ2 error about 2× the online kernel's (5.2e-3 against 2.35e-3).
- **Measured there (B200):** dense d = 128 +12.3% TFLOP/s (+21% sustained), d = 64 +37.8%. For FluxServe's own LLaDA2 FA4 pattern (one non-causal varlen task per 64-query block over the request's paged KV; page 64 = block length; tests `test_flash_attn_fixed_shift_paged_block_diffusion`, `..._paged_decode_split_kv`): prefill +3–8% at page 64 but +14–23% at page 128 (cp.async load warps compete with the denser softmax at page 64); decode is dominated by split-KV, not the softmax (FA4's split heuristic: 12× at batch 1 and 64K context), fixed-shift adds 7–20% on top only with page 128. Its own implications: split-KV for small-batch decode, page 128 (TMA paging; FluxServe's FA4 decode graph needs page == block length).
- **Direct use here: no on the RTX PRO 6000.** On sm_120, FA4 dispatches `FlashAttentionForwardSm120`, which subclasses `FlashAttentionForwardSm80` and forces the SM80 (`mma.sync`) code path (`flash_fwd_sm120.py`), with `num_splits == 1` asserted (`interface.py`); the fixed-shift code is only in the SM100 (tcgen05/TMEM, warp-specialised) kernel and `SoftmaxSm100`. On a B200 (`experiment.md` B.0e) it applies to our calls as they are, with three conditions: outputs are no longer those of the exact online kernel (texts one at a time, GSM8K and the forwards per block must be re-checked, and the team's schedule-invariant exact mode cannot use it); its gain on LLaDA2.0-mini needs page 128; the range contract is unchecked.
- **An sm_120 port: possible, small gain expected.** Checked with CUDA 13.4's ptxas (`pyenv/sglang_0522`'s `nvidia/cu13`) and nvdisasm: every instruction of the evaluator assembles for sm_120 (also `add.rn.f32.bf16` → native `FHADD.BF16`, `max.bf16x2`), none for sm_90 / sm_80; but `fma.rn.f32x2` becomes two scalar `FFMA` on sm_120 (one `FFMA2` on sm_100a): consumer Blackwell has no packed FP32 FMA. In the SM80 path the softmax shares warps with `mma.sync`, and on this GPU the tensor cores, not MUFU, bound d = 128 (order of magnitude: 4d = 512 MMA FLOPs per score against one exp per score), so the port would save mainly the row max, its shuffles and the O rescale; long-KV decode is bound by K/V loads. Work: a fixed-shift branch in `FlashAttentionForwardSm80`'s softmax (no row max / rescale; exp2 by MUFU or the evaluator), the LSE as shift + ln(sum), tests from the branch's `testing.attention_fixed_shift_ref`. Not measured: attention's share of a forward on the PRO 6000.
- **What would pay more on the PRO 6000:** split-KV in the sm_120 forward (not supported there now; FA4's `flash_fwd_combine.py` exists): agent rounds decode 64 queries against ~31K tokens at batch 16, i.e. 16 × 4 KV heads = 64 CTAs on 188 SMs.

## 29. Faster sm_120 kernels and engine paths for ordinary serving: what exists, first estimates, what to build (survey 2026-10-24, written by 20:09; branch `attention`; user: "另外你可以读一下那个库里的其他实现，看看能不能给dllm的llada，nemotron和gemma写一些在sm120上更快的kernel，重点还是普通非agent情况下的优化，尤其是对scheduler和引擎的优化，attention怎么写，以及其他fused kernel的")

### 29.1 The fork and upstream FA4 on SM120

- **The fork.** [FLX-OSS/flash-attn-dllm](https://github.com/FLX-OSS/flash-attn-dllm) adds two commits to FA4 `e9515d5` on branch `fixed-shift-softmax`: the fixed-shift softmax and its LLaDA2 block-diffusion shape (varlen, paged KV and split-KV on SM100). Its `main` is upstream FA4. Section 28 covers it: SM100 only, and a port to sm_120 would save only the row max and the rescale.
- **Upstream FA4's SM120 pull requests** (GitHub API, 2026-10-24; the image has FA4 4.0.0b34.dev3 = `e9515d5`):
  - [#2348](https://github.com/Dao-AILab/flash-attention/pull/2348) (open): BF16 paged KV on SM120. It is the base of our overlay `sm120_paged_kv`.
  - [#2336](https://github.com/Dao-AILab/flash-attention/pull/2336) (open, branch `blake-snc:feat/sm120-splitkv`): the original SM120 SplitKV (FlashDecoding) with FP32 partial outputs written straight from registers; #2348 was stacked on it.
  - [#2980](https://github.com/Dao-AILab/flash-attention/pull/2980) (open, branch `joeyearsley:sm120-fp8-forward`): E4M3 forward, BF16 and FP8 SplitKV, and FP8 paged KV on SM120, on FA4 `1fc0221`. Its SplitKV adapts #2336 and has our design; we took its FP32 partial epilogue (Section 29.3). I found both after the first draft of ours, whose bf16 partials went through the shared-memory epilogue.
  - [#2998](https://github.com/Dao-AILab/flash-attention/pull/2998) (open): SM120 BF16 tile defaults, 64×64 for head dims above 64 instead of 128×64. It measures 1.19× (geometric mean, 47 shapes) on an RTX PRO 6000, and D256 runs again. Our varlen paged calls are not among its shapes.
  - [#2954](https://github.com/Dao-AILab/flash-attention/pull/2954) (open): the SM80 forward skips KV blocks left of a local window, so a sliding window costs linear time (4.7× at 64K). Our overlay's loops now start at the first block too.
  - [#3060](https://github.com/Dao-AILab/flash-attention/pull/3060) (open) is another SM80/SM120 paged-KV port. [#2758](https://github.com/Dao-AILab/flash-attention/pull/2758) (merged 10-13) maps an automatic `num_splits` to 1 on SM120. [#2553](https://github.com/Dao-AILab/flash-attention/pull/2553) (closed) is the SM120 store-atom bug, which our build avoids (`FlashAttentionForwardSm120` sets `arch = sm_80`).

### 29.2 Other kernels for sm_120 within reach

- **FlashInfer** (the image has 0.6.18; upstream merges SM120 work daily):
  - NVFP4 MoE on SM12x in CuTe DSL: W4A16 [#5735](https://github.com/flashinfer-ai/flashinfer/pull/5735) (merged 10-02) and W4A4 [#5863](https://github.com/flashinfer-ai/flashinfer/pull/5863) (merged 10-16). [#6948](https://github.com/flashinfer-ai/flashinfer/pull/6948) (open) adds GeGLU-tanh for Gemma-4 26B-A4B (H 2816, I 704, 128 experts, top 8), which is Diffusion-Gemma's shape. Its authors call it "the fastest NVFP4 MoE we measured on SM120 from 1 to 2048 tokens".
  - BF16 grouped tensor-core MoE decode on SM120 ([#7194](https://github.com/flashinfer-ai/flashinfer/pull/7194), merged 10-24): 4 or 8 tokens only.
  - FP8 attention on SM12x: prefill [#6466](https://github.com/flashinfer-ai/flashinfer/pull/6466) and decode with E4M3 queries [#6574](https://github.com/flashinfer-ai/flashinfer/pull/6574), both merged.
- **Triton 3.6.** Our MoE kernel is SGLang's `fused_moe_kernel` with the PRO 6000 table; it runs `mma.sync` on sm_120 and has an FP8 (E4M3) path (`use_fp8_w8a8`).
- **quack 0.6.5 and CUTLASS DSL 4.8.** Their memory-bound kernels (norms, softmax, cross-entropy) do not depend on the architecture; their GEMMs target SM90 and SM100.
- **dLLM serving systems.** [dInfer](https://github.com/inclusionAI/dInfer) relies on system-level means (TP and EP, torch.compile, CUDA graphs, loop unrolling, vLLM's FusedMoE). SGLang's dLLM path (Section 25) and vLLM's Diffusion-Gemma (Section 13) bring no sm_120 kernels of their own.
- **In short.** No library offers a faster BF16 MoE at our token counts than the tuned Triton kernel. The large steps are format changes (FP8 or NVFP4 weights, FP8 KV), and they change the model's numbers.

### 29.3 SplitKV on sm_120 (built; GPU check KT1)

- **The overlay.** `fa4_overlay/sm120_splitkv` is `sm120_paged_kv` plus SplitKV. Each split takes its KV-block range from `BlockInfo`, and an empty split writes O = 0 and LSE = −∞. The prologue, the mainloop and the prefetches stop at the split's first block. The FP32 partials go straight from registers to memory (PR #2980's `epilogue_partial`), and FA4's combine kernel merges them. `num_splits ≤ 0` uses FA4's heuristic on SM120 too.
- **Where it pays.** It pays for small batches with long KV, i.e. agent rounds and decode at batch 1–4. At B_f = 32 rows the heuristic chooses one split, so ordinary serving is unchanged.
- **KT1's rules.** (c0)–(c3) of `m7/kernels/fa4_splitkv_check.py`, on LLaDA's and Nemotron's shapes, written before the job.

### 29.4 How attention should be written for these engines

- **The shapes.** A row's forward is one block of queries (LLaDA 64, Nemotron 32, Gemma's canvas 256) against the row's whole KV: prompt, committed blocks and the block itself. Denoising is non-causal; Nemotron's commits and all prefills are causal. Gemma adds a 1,024-token sliding window on 25 layers (head dim 256) and full attention on 5 layers (head dim 512, 2 KV heads).
- **The kernel.** FA4's SM80 path on sm_120 already fits LLaDA and Nemotron:
  - packed GQA puts the 4 query heads of a KV head next to the block's positions, so the 128-row tile is full (LLaDA 4 × 64 = 256 rows, Nemotron 4 × 32 = 128);
  - the KV is read from its pages inside the kernel (page = block);
  - SplitKV applies when rows × KV heads × M-tiles stay below the 188 SMs.
- **For Gemma.** The window should skip whole KV tiles (#2954 for FA4, `window_left` for FlashInfer). The packed custom masks of today's path (Section 29.5, A3) prevent that.
- **For the scheduler.** One CTA walks a row's whole KV, so a forward's attention time follows its longest row. SplitKV of the long rows evens this out (#2980 has per-batch dynamic splits). At ordinary lengths (LLaDA2.0 at most 2,560 tokens) the imbalance is small.

### 29.5 Where the ordinary engines' time should go (estimates before the profile)

- **The GPU.** The RTX PRO 6000 has 188 SMs, about 1.6–1.8 TB/s and 99 KB of shared memory per block. It has `mma.sync` only (no WGMMA, no TMEM), hence FA4's SM80 path.
- **The fits** (job 3614145, time per denoising forward): Nemotron t = 21.0 + 3.30 · rows ms, Gemma t = 39.2 + 8.95 · rows ms. LLaDA2.0 / 2.2 / 2.1: δ = 1.20 / 1.52 / 1.42 ms per row-forward.
- **Weight streaming sets the fixed part.** Each forward reads the weights it touches. That is 28 GB for Nemotron (about 16 ms of its 21 ms). Gemma's experts are 45.7 GB (128 × 30 layers × 11.9 MB), and its 2,048 tokens give each expert about 128 tokens, so all are read: about 26 ms of its 39 ms. LLaDA's experts are 30.6 GB (256 × 19 layers × 6.3 MB, 64 tokens each): about 17 ms. Only fewer bytes or more rows per forward lower this floor.
- **Per-row compute.** Nemotron runs its dense GEMMs at about 270 TFLOP/s per row (M ≈ 620). Gemma runs at about 290 TFLOP/s; its LM head and its self-conditioning product (2 × 2816 × 262,144 FLOPs each per position) are 30% of a position's FLOPs. LLaDA runs at only 100–120 TFLOP/s per row (64 tokens of about 2 GFLOP each), so it has the most kernel headroom.
- **Attention is small at ordinary lengths.** For LLaDA it is about 21 GFLOP per row at 2K tokens of KV, against about 130 GFLOP of projections and experts. Gemma's FlashInfer path builds packed custom masks for every forward (window and causality as bits), so it skips no KV tile outside the 1,024 window.

### 29.6 Candidates

| # | Candidate | Models | Expected | Same outputs? | Work | State |
|---|---|---|---|---|---|---|
| E1 | Nemotron's plans of T forwards with a KV ledger (gate2, job 3619912: 0.751 against 0.526 req/s, but 32 of 300 requests failed on the reservation) | Nemotron | up to +40% capacity | yes (29 of 30 texts identical; the 30th was the bug) | small | built, Section 29.8; GPU in KT1 |
| A1 | SplitKV on sm_120 | all; small batches, long KV | agent rounds; decode at batch 1–4 | up to the FP32 combine | done | KT1 |
| A2 | SM120 tile defaults (#2998) on our calls | LLaDA, Nemotron | attention × 0.8–0.9 | rounding only | small | waits for KT1's attention share |
| A3 | Gemma: native masks per phase (denoising rows non-causal with the left window, commits causal with the window) in two FlashInfer plans instead of packed custom masks | Gemma | attention × 0.5–0.8; no mask build per forward | yes | medium | waits for KT1's attention share |
| K1 | the MoE GEMM at 64–128 tokens per expert: if KT1's achieved weight bandwidth is below ~70% of peak, a persistent TMA kernel | LLaDA, Gemma | down to the weight floor | rounding only | large | waits for KT1 |
| Q1 | FP8 (E4M3) expert weights (Triton's `use_fp8_w8a8`, or W8A16) | LLaDA, Gemma | weight floor halved: LLaDA ≈ −8 ms, Gemma ≈ −12 ms per forward | no (accuracy gate) | medium | the user's call |
| Q2 | NVFP4 MoE (FlashInfer SM12x, GeGLU-tanh in #6948) | Gemma's exact shape | weight floor ÷ ~3.5 | no; needs an NVFP4 checkpoint | medium | the user's call |
| Q3 | FP8 KV cache (FA4 #2980 or FlashInfer) | all | twice the KV per GB, more residents in Gemma's pool | no | medium | the user's call |
| H1 | the host path: graphs around the decode step and head, fewer host synchronisations, the next plan prepared while the forward runs | all | the host share of KT1's windows | yes | medium | waits for KT1 |
| F1 | LM head and confidence in one pass, without writing the logits | all | ~1–2% | yes | medium | low |
| F2 | Gemma's self-conditioning over the top-k tokens instead of all 262,144 | Gemma | ≈ 6% of a forward | no | small | the user's call |

### 29.7 KT1's profile and the rule that orders the kernels

- **The profile.** KT1's GPU 1 runs `m7/kernels/kt1_prof_lane.sh` with tree `src_q50` (`FLUX_TORCH_PROFILE`, `metrics/torch_profile.py`). It profiles a window of plans inside a burst at t = 0 on four engines: LLaDA2.0-mini's final engine at R = 1024, Nemotron's block loop, Nemotron's plans of 2 with the ledger, and Diffusion-Gemma's standard engine. The reader is `m7/kernels/prof_read.py`: kernel time per forward by class, the device's busy share of the wall time, and the largest kernels.
- **The rule** (written before KT1). A kernel candidate is pursued only if its class takes at least 10% of an engine's kernel time (the rule of Section 11.4). If kernels cover less than 85% of a window's wall time, the host path (H1) comes before any kernel. E1 does not wait for the profile: it is a bug with a measured gain.

### 29.8 E1, built: the Nemotron plans' KV ledger

- **Root cause** (read in `flux-scheduler`). The native scheduler's reserve is space to acquire beyond the space already taken (`LocalKVAllocator::Acquire`), not beyond the pages held. Nemotron prefills the whole prompt and its blocks follow it. When the prompt is off the page, the unused tail of the last page is space already taken, and the plans' reserve (need minus the pages held) came out short by that tail: one page at the request's end ("KV pages cover 4128 positions, its block ends at 4130"). LLaDA's blocks start at the block-aligned prefill length, so its tail is 0 and the same formula holds. Gemma has kept a ledger since `src_q44`.
- **The fix** (`src_q50`, `runners/nemotron/fa4.py`). The runner keeps Diffusion-Gemma's ledger: the first prefill chunk takes its tokens plus a page, a later chunk its tokens, and each decode schedule the reserve last sent. The reserve is max(0, need − space taken). A request the ledger does not know gets one page more than its pages lack.
- **Tests** (`test_nemotron_fa4.py`, 14 new cases over the two runner classes). One set uses a model of the allocator. The other drives the real native scheduler (`PagedSchedulerAdapter` with full-prompt prefill, page 16), with prompts of 5, 13, 16, 34 and 50 tokens, plans of 1 and 2 forwards, and prefills whole or in chunks of 24. Every request completes and the ledger empties. With the old formula, the real scheduler fails as job 3619912 did. Runtime suite on the login node: 1373 passed, 83 skipped.
- **On the GPU.** KT1's P5 (plans of 2, lookahead 2) runs against P3 (the block loop) on the same burst of 56 requests. If every request completes, gate2's check follows before Nemotron's standard set changes engine: texts one at a time identical to the block loop's, and the capacity at t = 0 with 300 requests.

### 29.9 Porting #2998 and #2954; FlashInfer's NVFP4 MoE already in the image (2026-10-24, written by 20:29; user: "Dao-AILab/flash-attention#2998和Dao-AILab/flash-attention#2954 能直接移植到我们的框架里吗？sm120 NVFP4 MoE kernel 的能用吗？")

- **#2998 ports as it is, but its gain on our calls is not known.**
  - The change is 17 lines in `_get_fwd_config`, and it applies to our overlay unchanged. It is now in `sm120_splitkv` as an opt-in (`FA4_SM120_TILES=pr2998`).
  - For head dim 128 it picks 64×64 tiles instead of 128×64. Its 1.19× was measured on dense, non-paged inputs, where 64×64 fits two CTAs per SM (48 KB of shared memory).
  - Our paged calls keep two K/V stages (#2348). That is 80 KB at 64×64 against 96 KB at 128×64: one CTA per SM either way.
  - With packed GQA, 64-row tiles double the M-blocks of each (row, KV head), and each M-block reads the row's whole KV.
  - A tile's height does not change a row's arithmetic (the KV block width stays 64), so the outputs may be bitwise equal.
  - KT1 measures both: rule (t1), and columns p1 and p0 of the speed tables. It becomes the default only if it is faster on our shapes.
- **#2954 is already in the overlay, and it changes nothing we run today.**
  - The change is one line (the unmasked loop stops at the window's first block). Our SplitKV change has the same bound, plus the prefetch guards.
  - No FA4 call in our engines has a local window: LLaDA and Nemotron have none, and Gemma's windowed layers run on FlashInfer.
  - It would matter only if Gemma's 25 sliding-window layers (head dim 256) moved to FA4. That move needs three things:
    - #2998's D256 fallback;
    - a one-stage paged path at D = 256, since two stages need 160 KB;
    - FlashInfer kept for the 5 global layers, since FA4's SM80 path stops at head dim 256 and those layers use 512.
  - For Gemma the direct route is FlashInfer's own window (A3).
- **NVFP4 MoE: the kernels are in our image; the weights and the engine path are not.**
  - FlashInfer 0.6.18 (commit `a7d243e`) ships `flashinfer.b12x_fused_moe` and `B12xMoEWrapper` for SM120/121. Their contract:
    - input: BF16 activations;
    - weights: FP4 in NVFP4 (E4M3 scale per 16 elements) or MXFP4;
    - modes: W4A16 (FP4 weights, BF16 activations) and W4A4;
    - activations: `silu`, `gelu_tanh`, `relu2` and SwiGLU-OAI;
    - routing passed in (top-k ids and weights), so ours stays;
    - an intermediate size that is not a multiple of 128 is padded (Gemma 704 → 768, 9% more work);
    - a CUDA-graph wrapper; no expert parallelism.
  - Both of our MoE models therefore fit without upgrading FlashInfer. #6948 (open) adds GeGLU-tanh to the other, "canonical-layout" SM12x family.
  - FC1's halves are [up; gate] in FlashInfer's reference, against our [gate; up], so they are swapped at load.
  - What is missing:
    - NVFP4 weights. I know of no NVFP4 checkpoint of these exact models. We would quantize them ourselves: round to nearest in ModelOpt's encoding, as FlashInfer's tests do (train-free, a lower bound), or calibrated PTQ (ModelOpt is not in the image).
    - An engine path: FluxServe's MoE layer calls `fused_moe_triton`; a `--moe-backend b12x` would quantize at load and call the wrapper.
    - An end-to-end accuracy gate (GSM8K and the forwards per block), since every output changes.
  - **Expected:** the experts take about 3.6× fewer bytes (4.5 bits per weight with the scales). Gemma's ≈ 26 ms weight floor per forward would drop to ≈ 7 ms, LLaDA's ≈ 17 ms to ≈ 5 ms, if the kernel streams at the BF16 kernel's bandwidth.
  - **First measurement in KT1** (`m7/kernels/moe_fp4_check.py`, after the SplitKV check on GPU 0, at most 20 min). It uses one real MoE layer of each model, both modes, 256–4096 tokens, against our Triton BF16 kernel with the PRO 6000 tables. Rules written before the run:
    - (u1) it runs;
    - (u2) W4A16 against an FP32 reference on the same dequantized weights has a relative L2 error ≤ 2e-2;
    - (u3) W4A16 at 2,048 tokens takes ≤ 0.75× Triton BF16's time.
    The quantization's own error is reported, not ruled: accuracy is the end-to-end gate's question.

### 29.10 NVFP4 experts in the engine (built; accuracy check QF1) (2026-10-24, written by 21:04; user: "可以做，做完检查准确率就是了")

- **What `--moe-fp4 {w4a16,w4a4}` does** (tree `src_q51`, `layers/moe/fp4_b12x.py`):
  - Right after the model is loaded (`model_loader.get_model`), every unquantized FusedMoE layer's experts are quantized in ModelOpt's NVFP4 encoding, as FlashInfer's b12x tests build it: per-expert scale_2 = amax / (448 · 6), E2M1 payload with an E4M3 scale per 16 elements, round to nearest, train-free. The BF16 experts are then freed, before the KV cache takes the memory.
  - FC1's halves are swapped to b12x's [up; gate].
  - An intermediate size that is not a multiple of 128 is padded with zero rows and columns. This is exact: a zero gate and up give a zero activation. It spares b12x a padding copy on every call (Gemma 704 → 768).
  - The layer then runs FlashInfer 0.6.18's `B12xMoEWrapper`: one CUDA-graph-safe workspace per expert geometry, shared by the layers, with each layer's own wrapper for its weight views and folded scales.
  - The output is copied before the next layer reuses the buffer. Above 4,096 tokens (a large eager prefill) it takes the functional API.
  - LLaDA's routed scaling factor (2.5) goes into the routing weights, as the Triton runner's combine applies it.
  - W4A16 keeps BF16 activations; W4A4 quantizes them to NVFP4 with global scale 1.
- **Memory.** W4A16's prepared weights are a second FP4 copy, kept in FlashInfer's cache keyed by our tensors' addresses. The experts therefore take about 9 bits per weight under W4A16 and 4.5 under W4A4, against 16. The server logs the GiB before and after.
- **Tests.** 12 on the CPU with fakes of FlashInfer: the layout keeps the MoE, the padding is exact, the scales are per expert, the routed scaling, the shared buffer is copied, the functional fallback, the conversion frees the BF16 experts, the method's dispatch, the flag. 2 on SM120: W4A16 against an FP32 reference on the dequantized weights, relative L2 ≤ 2e-2; W4A4 finite. The GPU tests run first in QF1. Runtime suite 1385 passed.
- **QF1** (`m7/kernels/submit_qf1.sh`, limit 01:50:00; between KT1 and J14 through `m7/chain31.sh`):
  - Models: LLaDA2.0-mini on J1's final engine at R = 1024, and Diffusion-Gemma on its standard engine. Each has three arms: BF16, W4A16, W4A4.
  - Each arm runs the 1,219 GSM8K requests, then 30 texts one at a time, then the capacity at t = 0.
  - An FP4 arm stops at once if KT1's microbenchmark found b12x failing on its shape.
  - Rules: (q1) every request completes with no server error; (q2) GSM8K within 0.02 of the BF16 arm. Reported: capacity, tokens per forward, texts equal to BF16's, the experts' GiB.
  - A mode is a candidate option for a model only if (q1) and (q2) hold. Making it a default changes the model's outputs and is the user's call.

## 30. Rewriting our kernels and engine paths in C++/CUDA or CuTe DSL for dLLMs: what others did, and what it would buy here (survey 2026-10-24, written by 21:38; branch `attention`; user: "另外我的那些优化的kernel，以及优化的引擎，有没有哪些是可以用c++(cuda, c++ {template}) 或者cute dsl重写来加速的呢？尤其是专门为dllm重写。你可以先去github和paper里看看相关实现")

### 30.1 What dLLM engines rewrote, and what each piece measured

- **[DLMRT](https://github.com/Introspective-Diffusion/DLMRT)** is the inference engine of ORL ([arXiv 2610.20687](https://arxiv.org/abs/2610.20687)). It runs one request at a time, with no batching. It serves LLaDA2.1-mini and DiffusionGemma-26B, among others, on H100, B200, B300 and the RTX 5090 (sm_120).
  - *Device loop, in C++/CUDA* (`ops/csrc/block_graph.cu`, 138 lines). Each block is one CUDA graph: begin → `WHILE(remaining > 0 && step < limit){round}` → commit. A one-thread kernel sets the conditional handle from device counters, so the host launches a block and reads back its tokens. The PyTorch-captured begin, round and commit graphs are child graphs of that node.
  - *Triton row kernels.* Q/K norm + RoPE + KV write as one program per row; routing and slot assignment; Triton grouped MoE GEMMs; and the round's accept / edit / re-noise decisions on the device (`models/llada2/kernels.py`: `begin`, `decide`, `decide_pair`, `carry_save`).
  - *PDL everywhere*: about 0.4 µs saved per kernel boundary.
  - *H100-only CUDA megakernels* (DeepGEMM / ThunderKittens, WGMMA + TMA): gate_up + SwiGLU (−3 to −4% per round) and a post-attention persistent kernel (O projection → RMSNorm → gate_up → down, −1.6 to −2.3% per round).
  - *Gemma.* A single-pass BF16 softmax for self-conditioning (50 µs against 412 µs in FP32). Our fused sampler already writes BF16 probabilities in one pass (dev_guide 10.58).
  - *Low precision.* NVFP4 experts: on the RTX 5090 a Triton MoE for LLaDA2, FlashInfer's CUTLASS MoE for Gemma. Also an FP8 KV cache.
  - *RTX 5090, one request:* a round takes 3.47 ms for LLaDA2.1-mini and 15.41 ms for Gemma, with NVFP4 experts.
- **[JetEngine](https://github.com/Labman42/JetEngine)** (SDAR, LLaDA, dLLM-Var) uses FA3 or FlashInfer attention and CUDA graphs for batch sizes 1–128. Its "chain" runs up to 5 denoising steps per scheduler step; that is our plans of T forwards.
- **[dInfer](https://github.com/inclusionAI/dInfer)** ([arXiv 2510.08666](https://arxiv.org/abs/2510.08666)) combines torch.compile fusion, CUDA graphs and loop unrolling. The loop unrolling lets Python keep launching without stream synchronization, worth 5–10% per iteration.
- **SGLang's dLLM roadmap** ([#14199](https://github.com/sgl-project/sglang/issues/14199)):
  - done: the low-confidence step as a fused Triton kernel with on-device fallback (#18810, which our fused step follows) and CUDA graphs;
  - open: optimizing block-wise causal attention for dLLM prefill, custom attention masks, and overlap scheduling;
  - host-overhead PRs: #33047, #27877, #40756 (dev_guide 10.25–10.26).
- **NVIDIA [TensorRT-Edge-LLM](https://nvidia.github.io/TensorRT-Edge-LLM/latest/cpp_api/sampler/diffusionGemmaSampling.html)** has C++ DiffusionGemma sampling kernels: a Gumbel-max sample, argmax and entropy in one pass. Our fused sampler follows them.
- **Where the time goes.** [arXiv 2608.23807](https://arxiv.org/abs/2608.23807) (LLaDA-8B + D2F, H200) finds GPU computation is only 24% of a single request's wall time; one forward per denoising step shared by 16 requests gives 16× throughput. Host dispatch is the first target, and batching already removes most of it.
- **Kernels for long contexts.** [SparseD](https://arxiv.org/abs/2509.24014) (head-specific sparse patterns reused across steps; 1.5× over FlashAttention at 64K) and Step-dLLM (a fused Triton block-sparse kernel; 4.2× at 16K with 90% sparsity). They pay at long contexts, not at our ordinary lengths.
- **Kernels already in our image** (FlashInfer 0.6.18, CuTe DSL / CUDA, SM120): the b12x NVFP4 MoE (in `--moe-fp4`), `mm_bf16_fp4` (dense W4A16), FP8 attention, and NVFP4 dense prefill attention (Section 29.9).

### 30.2 Our pieces: what a rewrite would buy

| Piece (now) | Rewrite | dLLM-specific? | What it buys, by the evidence | Decided by |
|---|---|---|---|---|
| Attention: FA4 (CuTe DSL already), FlashInfer for Gemma | in CuTe DSL: SplitKV (done, KT1), block-causal prefill as KV-tile ranges (SGLang's open item), FP8 KV (#2980); Gemma: native window masks | yes | attention is a small share at ordinary lengths; Gemma's packed masks (A3) and long contexts gain most | KT1's attention share |
| MoE: Triton fused MoE (BF16), b12x NVFP4 (`--moe-fp4`) | a CuTe DSL BF16 grouped GEMM for sm_120 | no | DLMRT and SGLang use Triton for BF16 MoE too; FP4 changes the bytes, a rewrite only the efficiency | KT1's achieved weight bandwidth; QF1 |
| Decode steps: Triton vocab pass (LLaDA), Triton sampler (Gemma) | CUDA C++ | partly | none worth it: already one or two reads of the logits, memory-bound, with Triton near the bandwidth. Only fusing into the LM-head GEMM's epilogue (a CuTe DSL GEMM) removes a logits write and read: ~1–2% | — |
| QK-norm (Triton), RoPE (CUDA), KV write (separate) | one row kernel (DLMRT's, in Triton) | no | < 1% of a forward (≈ 0.6 GB of Q/K traffic per LLaDA forward) | — |
| The plan loop: device-resident for LLaDA (1.8 ms of host time per plan, dev_guide 10.26); Python per forward for Nemotron and Gemma | C++: a CUDA graph with a WHILE node per plan (DLMRT's `block_graph.cu`, ~150 lines), rows' state on the device | yes | removes the host's per-forward launches and synchronizations; worth it only where KT1 shows host gaps (rule: kernels < 85% of the wall time) | KT1's busy share per engine |
| Every kernel boundary | PDL in Triton 3.6 / FlashInfer launches | no | ~0.4 µs per boundary × ~600 per plan ≈ 0.2 ms: < 1% at our batch sizes | — |
| Post-attention / MLP | a persistent megakernel (DLMRT's is H100 WGMMA + TMA; on sm_120 it would be CuTe DSL with `mma.sync`) | no | 2–4% per round for one request; less in batched forwards | after the above |

### 30.3 Reading

- **Rewriting a kernel's language buys little where it is already memory-bound and fused** (the decode steps, the norms). What DLMRT gained comes from three things, not from C++ itself: the device loop (no host per round), fewer bytes (NVFP4 experts, FP8 KV), and fusion across layers' ops.
- **For our batched engine on sm_120, the order follows KT1's profile (rules of Section 29.7).** Host gaps first, if kernels cover less than 85% of a window: a C++ device loop for the Nemotron and Gemma plan paths. Then the largest kernel classes (MoE: FP4 in QF1, or a better BF16 kernel if its bandwidth is low), then attention (Gemma's masks, SplitKV and FP8 KV where contexts or memory bind).
- **dLLM-specific candidates worth writing:**
  - the C++ plan loop with a WHILE node;
  - block-causal prefill tiles in FA4;
  - FA4 FP8 KV;
  - the LM head with the decode step in its epilogue (small).

## 31. The FP8 KV cache with FA4's FP8 attention, and block-causal prefill (built 2026-10-24, written by 22:38; branch `attention`, tree `src_q52`; GPU check KT2; user: "那就把1和2做了再说吧，反正做完push到attention brach")

### 31.1 What others built

- **[FA4 PR #2980](https://github.com/Dao-AILab/flash-attention/pull/2980)** (commit 4be17b0, on upstream 1fc0221) adds FP8 forward attention to FA4's SM80-path kernel, which SM120 runs.
  - Q, K and V in E4M3; the QK and PV products use `mma.sync.m16n8k32`; P is rounded to E4M3 inside the kernel, as on SM100.
  - The output is BF16. Optional descales of shape (batch, num_head_kv), float32.
  - FP8 paged KV is supported; on SM120 its tree takes paged KV only in FP8 (BF16 paged KV is refused there, so our BF16 paged path keeps `fa4_overlay/sm120_paged_kv`).
  - Between e9515d5 (our overlays' base) and 1fc0221 the SM80/SM120 kernel files are unchanged.
- **vLLM** ([quantized KV cache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html)) and **SGLang** take `--kv-cache-dtype fp8_e4m3` with per-tensor scales that default to 1.0 (calibrated `k_scale` / `v_scale` optional). **DLMRT** (Section 30.1) keeps an FP8 KV cache for its dLLMs.

### 31.2 `--kv-cache-dtype fp8_e4m3` (tree `src_q52`)

- **Pages.** `managers/kvcache/paged.py` allocates the cache as bytes and views it as `float8_e4m3fn`. A page takes half the bytes of a BF16 page (`utils/runtime_utils.paged_kv_bytes_per_page`), so the same memory holds twice the pages.
- **Writes.** The FA4 adapter (`layers/attention/fa4.py`) writes K and V at the slots as E4M3 with scale 1, clamped to ±448, through `uint8` views (`index_copy_`; no float8 indexing is needed). The query is cast the same way, because the kernel's products take FP8 Q and K.
- **Reads.** FA4 reads the FP8 pages itself through the page table. The dense gather path refuses an FP8 cache.
- **Requirements**, checked when the LLaDA FA4 runner starts: an SM120 GPU; `FlashAttentionForwardSm120.supports_fp8`, i.e. the overlay `fa4_overlay/sm120_fp8` (PR #2980's tree) first on `PYTHONPATH`; the paged native scheduler; no host KV tier. Only the LLaDA FA4 runner is wired; Nemotron's runner is not.
- **Scale 1 without calibration.** Values beyond 448 saturate, and E4M3's three mantissa bits give about 6% relative error per element. If accuracy drops, per-layer or per-head scales are the next step; the kernel's descale arguments already exist.
- **Tests** `test_fp8_kv_cache.py` (7): saturation and rounding; the option's names; half the bytes per page; the cache allocated through bytes; the adapter writing E4M3 bytes at the slots and handing FA4 an E4M3 query; the gather path refused; the flag reaching the server arguments.

### 31.3 Block-causal prefill: already what SGLang's open item asks for

- SGLang's roadmap ([#14199](https://github.com/sgl-project/sglang/issues/14199)) lists block-wise causal attention for dLLM prefill as open.
- Our LLaDA prefill already gives FA4 one varlen task per block, with that block's queries and kv_len = q_offset + local_end. No key tile beyond a block's end is read, and no mask is evaluated inside a tile. Nothing is left to build here.

### 31.4 GPU check (KT2, GPU 0)

- `m7/kernels/fa4_fp8_check.py --bench`: rules (f1)–(f3) on FluxServe's calls (varlen tasks of one block, paged KV, packed GQA; LLaDA2.x-mini and Nemotron-14B shapes), and per-call times against KT1's BF16 tables.
- Then LLaDA2.0-mini on J1's final engine, BF16 KV read by FA4 against FP8 KV. Each arm: GSM8K 1,219, 30 texts one at a time, capacity at t = 0. Rules (k1)–(k3) in `m7/kernels/submit_kt2.sh`.

## 32. The plan loop on the device: one CUDA graph per plan with a WHILE node (built 2026-10-24, written by 22:38; branch `attention`, tree `src_q52`; GPU check KT2; user: "那就把1和2做了再说吧")

### 32.1 What others built

- **DLMRT** ([`dlmrt/ops/csrc/block_graph.cu`](https://github.com/Introspective-Diffusion/DLMRT), Apache-2.0; Section 30.1) runs a block as one CUDA graph: begin → `WHILE(remaining > 0 && step < limit){round}` → commit. A one-thread kernel sets the conditional handle from device counters, and the PyTorch-captured graphs are child graphs of the node. One request at a time.
- **CUDA conditional nodes** (CUDA 12.3+; [programming guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#conditional-graph-nodes), [NVIDIA blog](https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes/)): `cudaGraphConditionalHandleCreate`, `cudaGraphSetConditional` in a kernel, WHILE / IF (and SWITCH from 12.8) bodies with kernel, memcpy, memset and child graph nodes.
- **PyTorch** `torch.cuda.CUDAGraph(keep_graph=True)` keeps the captured `cudaGraph_t` (`raw_cuda_graph()`) for composition, and `instantiate()` builds the executable for ordinary replays.
- **dInfer** unrolls its loop so Python keeps launching without stream synchronization (5–10% per iteration).

### 32.2 What a plan still did on the host per forward

- With `--decode-plan-forwards T` the LLaDA plan state already lives on the device (dev_guide 10.25–10.26).
- Each forward still read which rows finished their block (`(decoding_start[pending] != starts).cpu().tolist()`). It also kept the rows' bookkeeping in Python and launched the graph runner's input refresh.
- The masked head reads its row count on the host. The device loop does not remove that read: it runs with the full head.

### 32.3 `--decode-device-loop` (tree `src_q52`)

- **The round is three graphs, run one after the other** (`runners/llada/device_plan.py`):
  - `pre` gathers the bucket's rows' blocks from the plan state into the decode graph's static inputs, as `FA4CudaGraphRunner.replay` sets them.
  - The bucket's decode graph itself is the second graph, so the model is captured once. With a device loop, the graph runner keeps its `cudaGraph_t` (`keep_graph=True`, then `instantiate()` for the host's replays).
  - `post` runs the decoder's step: the fused threshold step from one read of the logits, or the joint-threshold step the decode graph already holds. Then it makes the host loop's commits (block, edit budget, next block) and its bookkeeping of a finished block: an EOS in the completion, the token limit, the KV pages the next block needs.
- **The loop.** `execution/csrc/plan_graph.cu` (C++, adapted from DLMRT's LoopGraph) makes WHILE(remaining > 0 && step < limit) over the chain of child graphs. A one-thread kernel turns two counters the round writes, and the plan's length, into the condition. All three are int32 device scalars, so one graph serves plans of any length up to the capacity. `execution/plan_graph.py` builds it with PyTorch's JIT loader on first use.
- **Rows that stop** keep their place in the bucket and are computed as padding rows (mask ids, dummy pages), with every write masked. Padding rows use scratch rows after the real slots in the plan state, the edit budget and the block statistics, so no two rows of a round write the same slot. A plan keeps its bucket while rows stop; the host loop moves to smaller buckets. With plans of 2 the two hardly differ.
- **Statistics and mask vectors.** Each finished block's statistics are snapshotted into a ring on the device, and the first forward's mask vectors are copied once.
- **The host's work per plan.** It launches the plan once and reads it once: the rows' block starts, which rows still decode, when the others stopped, and the finished blocks. Then `plan_decode._finish_device_plan` rebuilds the host loop's per-request results (completion up to an EOS or the token limit, finish reasons, reserves, forwards spent in a paused block).
- **Supported:** FA4 decode graphs with the threshold decoder under `--decode-fused-step` and the full head, and the joint-threshold decoder (LLaDA2.1). **Not:** the Levenshtein decoder (its new-block reset stays on the host), the masked head, the decode trace, tensor parallelism.
- **Tests.**
  - `test_device_plan_loop.py` (18): the device loop under an eager stand-in of the WHILE node against the host loop, plan by plan. Every result field is compared, statistics and first-forward mask vectors included. Cases: plans of 1–64 forwards; capacity above the plan length; `ignore_eos`; one bucket padding every plan; KV pages beyond a request's last block; the joint-threshold decoder with drafts that are edited; padding rows writing only scratch rows.
  - Eight mutations of the round are each caught by these tests: no cover check, no EOS stop, no token limit, stopped rows' statistics not kept, statistics not reset, block begin not moved, edit budget not reset, stopped rows committing.
  - `test_plan_graph_cuda.py` (3, GPU): the loop stops on either counter; the round's graphs run in order; a child graph still replays alone; a launch on another stream.
  - The C++ file compiles with `-Wall` against CUDA 12.9 and 13.4 headers on the login node, and its argument checks were run there.

### 32.4 What it should buy, and the check (KT2, GPU 1)

- Host time per LLaDA plan was about 1.8 ms (dev_guide 10.26). At saturation a plan of 2 forwards takes about 60 ms, so the device loop should give about 3% there (*estimate*), and more one request at a time. The masked head gives +3.2% at saturation (dev_guide 10.30), and the two cannot be combined yet.
- KT2 runs three arms on J1's final engine: host loop with the masked head, host loop with the full head, device loop. A fourth arm runs the device loop under the request policy's inputs (SRPT with the prompt and mask profiles and the blend, block statistics on). Rules (d0)–(d4) are in `m7/kernels/submit_kt2.sh`: the 30 texts one at a time must equal the host loop's; capacity, latency one at a time and wall time per forward are reported.
- **Next, if KT2 holds:** an in-graph masked head. A SWITCH node over row-count buckets of the masked positions would keep the head's savings without a host read.

## 33. The FP8 KV cache where the memory binds: the agent engine and Diffusion-Gemma (built 2026-10-25, written by 01:10; branch `attention`, tree `src_q54`; GPU check KV8; user: "FP8 KV 应该能用在agent和gemma上吧？如果可以就进入引擎呗？甚至R可以变得更大吧？如果 W4A4 准确率达标，要用它。")

### 33.1 Why there and not on LLaDA2.0-mini

- KT2 (dev_guide §10.118): on LLaDA2.0-mini at R = 1024 the FP8 pool has twice the pages and the same capacity. Every request of every schedule is already resident there (J2c, J8), so more pages change nothing.
- The memory binds in two places:
  - the agent engine (R = 16, 65,536 positions, the prefix cache, a host tier of 16,384 pages): its histories decide what stays on the device (§10.110);
  - Diffusion-Gemma: R = 64 on a 272-page pool, and in W2's burst requests wait for a slot for 85% of their latency (GP1c, §10.99).
- NVFP4 experts (W4A4, if KT3's accuracy holds) free memory too: one LLaDA layer's experts take 432 MiB instead of 1,536 MiB (KT1). That memory can go to the KV pool as well.

### 33.2 What others do

- **FlashInfer 0.6.18 (in the image).**
  - On SM120, `determine_attention_backend` returns `fa2` (FA3 needs SM90a). The paged prefill wrapper builds its module from (q dtype, kv dtype, o dtype, ...), so BF16 queries with E4M3 pages are one module.
  - `append_paged_kv_cache` dispatches on the cache's dtype (F16, BF16, E4M3, E5M2, E2M1) and reads its inputs as that type (`page.cu`, `static_cast<c_type*>(append_key.data_ptr())`). A BF16 key appended into an E4M3 cache would be read as E4M3 bytes, so K and V must be cast first.
- **SGLang and vLLM** keep FP8 KV through their FlashInfer backends with per-tensor scales that default to 1.0 (§31.1).

### 33.3 Built (tree `src_q54` = `src_q53` + this)

- **Agents (LLaDA2.x FA4 runner).**
  - The runner no longer refuses `--kv-cache-dtype fp8_e4m3` with `--kv-host-pages`.
  - `PagedKVCache` allocates an E4M3 cache's host pages as bytes, half a BF16 host page. It moves pages between the pool and the host tier through `uint8` views, which is exact and needs no float8 gather or scatter kernels.
  - The prefix cache works on page ids and is unchanged.
- **Diffusion-Gemma (FlashInfer).**
  - The runner takes the cache's dtype from `--kv-cache-dtype`.
  - `DiffusionGemmaPagedKVCache` allocates and resets an E4M3 cache as bytes.
  - The attention layer casts K and V to E4M3 before the append (scale 1, saturated at 448: `to_e4m3`, as LLaDA's FA4 path). The plans, eager and in the decode graphs, already pass the cache's dtype as `kv_data_type`; the query stays BF16.
  - `kv_bytes_per_page`, the pool's unit when it is profiled from the memory, uses the cache's element size, so a profiled pool doubles.
- **Tests** (`test_fp8_kv_cache.py`, +5): the host tier round-trips E4M3 pages byte for byte; Gemma's cache is allocated and reset as bytes; Gemma's attention appends E4M3 (saturated) and plans the cache's dtype with BF16 queries; the pool's unit halves. Runtime suite on the login node: 1414 passed, 89 skipped.

### 33.4 The check (KV8) and what follows

- `m7/kernels/submit_kv8.sh`, rules (v1)–(v4).
  - GPU 0, Gemma: BF16 at R = 64 / 272 pages, FP8 at R = 64 / 544 pages, FP8 at R = 128 / 544 pages.
  - GPU 1, the agent engine: BF16 (FA4 reading BF16 pages) at R = 16, FP8 at R = 16, FP8 at R = 32.
  - Accuracy: GSM8K within 0.02 of BF16. Capacity: req/s, or rounds/s on the agent replay. The pool's pages, Gemma's pages in use and preemptions, the agents' cache hits and host copies.
- What a larger R buys is a scheduling question, not a capacity one: on Gemma, R did not raise the t = 0 capacity (2.97 req/s at R = 16 and 64, GP1c, B_f = 8). The account (R decides which estimate pays) predicts that more resident requests let the mask vector and the blend pay in bursts, as R = 1024 did on LLaDA2.0-mini (W2 −18.6% at the same P99). That needs the schedules (Gemma's standard set at the new R), which are the user's call after KV8.
- Scale 1 without calibration, as on LLaDA. If an accuracy rule fails, per-layer or per-head scales come next.

## 34. Heavier workloads: long contexts, long outputs, more agent sessions (survey, 2026-10-25, written by 16:13; user: "准确率守住就换，长上下文和长输出，更多agent对话也可以加进来。先容量扫描")

### 34.1 What our workload lacks

- The ordinary-inference mix (5,845 evaluation prompts: alpaca 1,800, lmsys 1,800, gsm8k 1,219, bigcodebench 1,026) is light per request: prompts of 83 tokens on average (p50 50, p99 459, at most 1,371), outputs of 335 (p50 259, p90 845; the cap of 1,024 reached by 7.9%; RW2's W2 run).
- The arrival rates are not what is missing: every schedule is rebased to the engine's capacity (bursts up to 2.4 C, Poisson 0.9–1.0 C), so a faster engine gets proportionally more requests.
- Heavy requests change two things. Memory binds, so FP8 KV, W4A4's freed memory and R decide how many requests are resident (on LLaDA2.0-mini at R = 1024 the pool never bound: 14,318 pages with W4A4 against a peak demand near 2,650). And the spread of remaining work widens, which is where ordering by an estimate pays most.
- The agent replay already has long contexts: its last prompts are 54,749 tokens at the median (p90 64,263; `m6/agentic/swe_oh_eval.json`, 300 sessions, 17,722 rounds, 59 rounds per session); the capacity test used 64 of the 300 sessions.

### 34.2 Constraints

- **Real text.** The estimator embeds the prompt (step 1), reads the first forward's mask vector (step 2) and the finished blocks (step 3). Length-only traces (BurstGPT, Mooncake, ServeGen) can give arrival times and length distributions but not the requests; the text must come from real datasets, as today (BurstGPT's and Azure's arrival times with our prompts).
- **Context windows** (HF configs): LLaDA2.0-mini and 2.1-mini 32,768 positions (LLaDA2.0's paper: strong on RULER within 32k, 64k with YaRN); LLaDA2.2-mini 131,072; Diffusion-Gemma 262,144 (25 of its 30 layers use a 1,024-token sliding window); Nemotron-14B 262,144 (RoPE scaled from 16,384). Our ordinary engines run at `--max-model-len` 2,560 (LLaDA), 4,096 (Gemma), 8,192 (Nemotron); the agent engine at 65,536.
- **Accuracy needs a metric per workload** (the rule "accuracy kept → the engine takes it" applies per workload too): LongBench's per-task scorers (F1, ROUGE-L, accuracy, edit similarity); for long outputs the length-following score of LongBench-Write.
- **dLLM outputs are blocks.** A long output is many blocks (64 tokens for LLaDA, canvases of 256 for Gemma), each several forwards, so remaining work grows with the output and the KV grows during generation.

### 34.3 What others use

- **Long contexts.**
  - LongBench v1 ([THUDM/LongBench](https://github.com/THUDM/LongBench), HF `THUDM/LongBench`, MIT): 21 tasks, 16 of them English (3,750 prompts): multi-doc QA (HotpotQA 9,151 words on average, 2WikiMultihopQA 4,887, MuSiQue 11,214), single-doc QA (MultiFieldQA-en 4,559, NarrativeQA 18,409, Qasper 3,619), summarization (GovReport 8,734, QMSum 10,614, MultiNews 2,113), few-shot (TriviaQA, SAMSum, TREC), synthetic (PassageRetrieval-en, PassageCount) and code (LCC, RepoBench-P, 500 each). LongBench-E stratifies 13 tasks into 0–4k, 4–8k and 8k+ tokens (about 100 per bracket). Serving papers use it for long-context traces.
  - LongBench v2 (HF `THUDM/LongBench-v2`, MIT): 503 multiple-choice questions on 8k–2M words; mostly beyond our 32k models.
  - Serving work on long contexts: P-PAS ([arXiv 2608.15171](https://arxiv.org/pdf/2608.15171)) adapts vLLM's token budget to prefill pressure on mixed 8k–128k contexts with 16–256-token outputs; Medha ([arXiv 2409.17264](https://arxiv.org/html/2409.17264v5)) targets the heterogeneity of long and short requests. Mooncake's FAST'25 traces ([kvcache-ai/Mooncake, `FAST25-release/traces`](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces): conversation, toolagent, synthetic) carry timestamps, input and output lengths and block hashes, no text.
  - dLLMs: LLaDA2.0 ([arXiv 2512.15745](https://arxiv.org/pdf/2512.15745)) checks long contexts with RULER; Focus-dLLM ([arXiv 2602.02159](https://arxiv.org/pdf/2602.02159)) accelerates long-context dLLM inference.
- **Long outputs.**
  - LongBench-Write and LongWriter-6k ([THUDM/LongWriter](https://github.com/THUDM/LongWriter), [arXiv 2408.07055](https://arxiv.org/pdf/2408.07055)): writing instructions with required lengths from under 500 to over 4,000 words, and 6,000 SFT samples with outputs of 2k–32k words (their prompts are usable as requests).
  - HelloBench (about 300 samples, about 8k output tokens) and LongGenBench (about 1k samples at about 4k tokens; a later version about 100 at about 8k), as compared in LongWeave ([arXiv 2510.24345](https://arxiv.org/pdf/2510.24345)), which itself has inputs up to 64K and outputs of 1–8K.
  - ServeGen ([alibaba/ServeGen](https://github.com/alibaba/ServeGen), [arXiv 2505.09999](https://arxiv.org/html/2505.09999v2)): production distributions including reasoning workloads (DeepSeek-R1's bimodal reasoning lengths), lengths and block hashes only.
- **Agents.** Continuum ([arXiv 2511.02230](https://arxiv.org/pdf/2511.02230), ICLR 2026) evaluates on 100 mini-swe-agent SWE-bench traces and reports up to 3.22× throughput from tool-aware KV time-to-live and program-level order; it plans to release its traces. Our replay (nebius/SWE-rebench-openhands-trajectories) has 300 evaluation and 100 calibration sessions.

### 34.4 Proposal (for the user's choice)

- **W-LC, long contexts:** LongBench v1's 16 English tasks (3,750 prompts), truncated in the middle to the model's window minus the output (LongBench's practice), split by task into calibration (20%) and evaluation (80%) as our current mix; scored with LongBench's scorers. Two forms: LC alone, and a heterogeneous mix with the current short requests (for example one long request in five), which is where the order of long prefills and short decodes matters.
- **W-LO, long outputs:** prompts of LongBench-Write and LongWriter-6k with a cap of 8,192 output tokens (16,384 on LLaDA2.2 and Gemma), scored by LongBench-Write's length-following score; optionally a reasoning subset (GSM8K or MATH with a step-by-step instruction) for a checkable answer.
- **W-AG, more sessions:** the same agent replay with 128, 256 and all 300 sessions at t = 0, and open session arrivals at higher rates; R and the host tier sized by the FP8 + W4A4 pool (KT4 decides W4A4 for the agent engine).
- **Engines and estimator.** `--max-model-len` up (LLaDA2.0/2.1 32,768; LLaDA2.2, Gemma and Nemotron 65,536 or more); the step's token budget matters for long prefills (P-PAS: a large budget makes prefill efficient, a small one keeps decodes moving), so it joins the sweep for these workloads. For long prompts the remaining work includes the prefill: the agents' context-cost term (`src_q35`) carries over.
- **Models.** LLaDA2.0-mini (main), Diffusion-Gemma (memory-bound, longest window) and LLaDA2.2-mini (128k, the agent model) first; LLaDA2.1 and Nemotron (C = 0.53 req/s) if time allows.
- **Steps and cost.** (1) Data on the CPU: download, filter, tokenize per model, truncate, splits and length statistics (about half a day). (2) Per model and workload on the GPU: the calibration trace for the profiles, the capacity at t = 0, FCFS and FS on the four schedules in one to three request orders (about 5–8 h). (3) Accuracy from the runs' outputs. Each job's reading rules are written before it runs.

### 34.5 The user's choice (2026-10-25, by 16:27)

- **Long contexts are a workload of their own** (not mixed with the short requests).
- **The evaluation's four workloads:** short requests (the current mix), long contexts, long outputs, more agent sessions.
- Baselines per workload, beside FCFS: a shortest-prompt-first order where the prompt decides the work (long contexts), and Continuum's program order for the agents (already measured in AG4); the guard's tails per request class.

### 34.6 Built (2026-10-25, by 16:41)

`m8/workloads/build_heavy.py` → `data/heavy/{lc,lo}_{calib,eval}.jsonl` and `STATS.md` (dev_guide §10.132): W-LC 3,750 LongBench prompts (10.5k tokens on average, cut at 31,000; LongBench's caps of 32–512 output tokens); W-LO 2,376 LongWriter-6k English prompts and 60 LongBench-Write prompts (cap 8,192). Raw files in `data/heavy/raw/` (LongBench `data.zip`, its `config/` and `metrics.py`, `longwriter6k.jsonl`, `longbench_write*.jsonl`).


## 35. Faster W4A4 experts and fused copies on the frozen engines: what exists, what the engines spend, what was built (survey and design 2026-10-26, written by 02:22; branch `attention`, tree `src_q61`; GPU check KT6; user: "可以优化w4a4 kernel和拷贝路由的fused kernel，反正commit到attention分支，如果写出来效果好就用，写不出来就算了")

### 35.1 What the frozen engines spend

- **KT1's profile** (LLaDA2.0-mini, BF16, 32 rows per forward; dev_guide 10.117): kernels cover 97.4% of the wall time. Of the kernel time, the Triton MoE GEMM takes 61.1%, the dense GEMMs 19.1%, copies 8.7%, attention 3.8% and MoE routing 3.6%.
- **Most of the copy and routing classes belonged to the Triton BF16 MoE.** By kernel name (`prof_llada20.1555466.json`): `vectorized_gather_kernel` 6.0% (the TMA-sorted down GEMM's input), `_moe_sum_reduce_kernel` 2.1%, `count_and_sort_expert_tokens` + `moe_align_block_size` 0.6%, `act_and_mul` 1.4%. b12x does the routing, the permutation, the activation and the top-k combine inside its one persistent kernel, so the W4A4 engines run none of them.
- **What remains around the W4A4 experts** (shares at 32 rows in BF16): `moe_fused_gate` 0.9% (already one fused kernel, sgl-kernel), RMSNorm 2.8% (4 per layer; the residual add is already fused into it, `flux_kernel/ops/rmsnorm.py`), the router + shared-expert add 0.4% (`CUDAFunctor_add`, one per MoE layer), KV writes 0.4%, small copies 0.7%. Our b12x wrapper adds one copy per MoE layer (`out.clone()`, the shared workspace's output). At 8,192 tokens the clone is 67 MB and the add 100 MB per layer, ≈ 1.5–3% of a forward together.
- **The largest copy is in LLaDA2.1/2.2's decode step.** CI1/CI2 measured δ = 0.370 ms per row-forward on LLaDA2.0-mini and 0.581 / 0.659 on LLaDA2.1 / 2.2, on the same backbone at B_f 128, i.e. 27 / 37 ms more per forward of 128 rows.
  - LLaDA2.0-mini runs the masked head and the fused vocab pass (`--decode-fused-step --decode-head-masked`).
  - LLaDA2.1/2.2 keep the logits as an fp32 copy (5.15 GB at 128 rows × 64 positions × 157,184) and read it three times (joint threshold: `argmax`, `softmax` into a second tensor, `gather`) or about seven (Levenshtein: two more `argmax` with a `scatter` and its restore). With the block statistics on, it is read once more.
  - On 2026-10-1x the user had set these two decoders' kernels aside ("llada2.2和2.1的kernel就不管了"), when their step was a small share of the BF16 engine at 32 rows. At B_f 128 with W4A4 experts it is the largest avoidable cost left, and it is a copy: it falls under the request of 2026-10-26.
- **The W4A4 experts themselves:** KT1 timed one LLaDA2.0-mini layer at 556–572 µs at 2,048–4,096 tokens. Reading the layer's 432 MiB of NVFP4 weights once at 1,792 GB/s takes 253 µs, so b12x runs at about 45% of that floor there. 8,192 tokens (B_f 128) were not measured.

### 35.2 What exists

- **b12x in the image** (FlashInfer 0.6.18, `fused_moe/cute_dsl/blackwell_sm12x/`, CuTe DSL).
  - Backends: micro, static (up to 640 routed pairs, i.e. 80 tokens at top-8), dynamic above.
  - The dynamic backend is one persistent cooperative kernel per layer. It zeroes the output and the routing state, builds a per-CTA histogram of the routes (global atomics, then a grid barrier) and quantizes each token once (Q0). Then each (expert, M tile) task runs FC1 as two N64 halves (gate and up from one A stage), SwiGLU and NVFP4 quantization into shared memory (Q1), FC2 over every N tile, and the scatter.
  - **The scatter adds each (token, expert) result with `red.global.add.noftz.v4.bf16x2`** in arrival order (`_moe_dynamic/gated.py`). The eight experts' sum is therefore rounded in BF16 in an order that changes from run to run. This is KT5's 3 / 30 equal texts.
  - **The dynamic M tile is fixed when the workspace is allocated** (`allocate_sm120_dynamic_workspace` → `_select_dynamic_tile_m` on the workspace's maximum; the launch takes `workspace.tile_m`). The engine's workspace holds 8,192 tokens, so every forward above 80 tokens runs tile 128. The per-call rule would take 64 below 96 routed rows per expert (fewer than 3,072 tokens for LLaDA), i.e. on every forward of fewer than 48 rows.
- **FlashInfer 0.7.x has a second W4A4 path on SM12x**, `moe_nvfp4_w4a4.py` (runner `sm12x_nvfp4` of the unified MoE API; [v0.7.2.post1](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.2.post1/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_nvfp4_w4a4.py), released 2026-10-23, byte-identical to 0.7.1 in `pyenv/sglang_0522`).
  - Pipeline: a route + quantize kernel; a grouped NVFP4 GEMM1 with SwiGLU and the intermediate's NVFP4 quantization in its epilogue; a grouped GEMM2 that reduces router-weighted BF16 partials into the output (also `red.global.add` in BF16).
  - It is self-contained (CuTe DSL 4.8.0, the image's version) and specialized per token count, compiled before capture. Weights stay in the canonical layout ([gate; up], 128×4-swizzled E4M3 scales, per-expert FP32 global scale). SwiGLU only, so it cannot serve Gemma's GeGLU-tanh.
  - v0.7.2's notes list more SM12x MoE work not in our image: "#5319 optimize CuTe DSL W4A4 and W4A16 unfused finalize", "#5451 skip unrouted expert IDs", "#5736 fused quant+router and epilogue-triggered FC1 programs".
- **CUTLASS's NVFP4 grouped GEMM on SM120 is not a candidate.** Its TMA warp-specialized tactics fail at initialization on the RTX PRO 6000 ([CUTLASS #3096](https://github.com/NVIDIA/cutlass/issues/3096); [vLLM forum report](https://discuss.vllm.ai/t/sm120-rtx-pro-6000-nvfp4-moe-performance-report-qwen3-5-397b/2536)). That is why b12x exists.
- **A deterministic finalize** (FlashInfer's SM100 CuTe DSL MoE has one: `use_fused_finalize=False`, a two-stage sum) needs an expanded [T, k, H] buffer. At 8,192 tokens that is 268 MB per layer, written and read: ≈ 0.3 ms per layer, ≈ 6 ms per forward. It buys reproducibility, not speed, so it was not built.
- **Decode steps.**
  - SGLang's dLLM joint threshold (`srt/dllm/algorithm/joint_threshold.py`, `joint_threshold_indel.py` in SGLang 0.5.22) runs torch `argmax` + `softmax` + `gather`, with no fused kernel. Its comment notes that on NPU this beat a max + logsumexp variant.
  - Our LLaDA2.0 fused step is the model: one online-softmax pass with the first argmax ([sglang#18810](https://github.com/sgl-project/sglang/pull/18810)), the logits read in the head's dtype ([sglang#33161](https://github.com/sgl-project/sglang/pull/33161)), and decisions kept exact by recomputing near-boundary confidences.
  - Online normalizer: Milakov & Gimelshein, [arXiv 1805.02867](https://arxiv.org/abs/1805.02867).

### 35.3 Built (tree `src_q61`, `--decode-fused-vocab`)

- **The pass** (`decoders/llada/joint_vocab.py`, Triton `_joint_vocab_kernel`). Per position, one read of the BF16 logits with the mask token's column at -inf gives:
  - the largest logit, and s and t of the online softmax (as `block_stats._vocab_pass_kernel`);
  - the first three indices by (logit descending, index ascending). Each of the 2,048 lanes keeps a top-3 (strictly greater keeps the earlier index, because a lane sees its indices in increasing order); at the end the lanes' lists are merged three times by (max value, min index).
  - Positions no decision reads are skipped: prompt positions; for 2.1 the unmasked positions of rows whose edit budget is spent; for 2.2 finalized rows (padding rows included).
- **What the steps take from it.** x0 = top[0], its confidence 1 / s. 2.2's top2 (argmax with top1 removed) = top[1]. 2.2's alt_x0 (argmax with DELETE and SPLIT removed) = the first of the three that is neither: at most two of them can be edit tokens.
- **Exact decisions.** The pass sums in another order than `torch.softmax` (≈ 1e-7). A position within EPS = 4e-6 of a decision boundary takes its confidence from the reference expression (`softmax` of its gathered row in fp32 with the mask column at -inf, which `torch.softmax` computes row by row as in the full tensor). Up to 16 positions per round; more set `fused_overflow`.
  - 2.1: the decision level, and the positions that can be the row maximum behind it (as `fused_step._decide`); the editing threshold.
  - 2.2, round 1: the M2T threshold; the schedule floor's rank cut (the take-th and (take+1)-th masked confidences, when they are within 2 EPS); the editing threshold.
  - 2.2, round 2, before the anti-loop escape: rows that repeat a seen state, the changed positions within EPS of the six smallest confidences (at most five picks).
- **The block statistics** come out of the same pass (`stats_from_pass`'s formulas; `BlockStatsAccumulator.on_stats`). The decode graph then returns no logits, so no fp32 buffer is kept: about 2.6–4.6 GB less graph memory at B_f 128 (BS5x measured 5.2 / 7.3 GB on LLaDA2.1 / 2.2).
- **Expected:** most of the 27 / 37 ms per forward of 128 rows. The head's product stays, because every non-prompt position of a block can be edited.
- **Tests** (`test_joint_vocab.py`, 55 CPU + 4 CUDA).
  - The kernel runs in Triton's interpreter on the CPU, against the torch pass: ties across and within lanes, the mask column holding the maximum, inactive rows.
  - Both fused steps are checked against the reference steps on random blocks over several iterations, with final rounds, edit tokens on top, the escape, and padding rows. They are run once with a pass perturbed by 1% at EPS = 0.05: the exact rounds alone keep the decisions.
  - The statistics are checked against `step_stats_torch`. Overflow is reported, and the launcher takes the flag.
  - On the GPU, the Triton kernel at 157,184 tokens is checked against the torch pass, and the fused steps against the reference steps under `torch.softmax`'s CUDA rounding.

### 35.4 Measured next (KT6), and not built

- **KT6** (`m7/kernels/submit_kt6.sh`; rules (v1)–(v4), (m1)–(m3), (p1) in its header).
  - The fused step's texts on deterministic BF16 engines (30 / 30), and its GSM8K and capacity on the frozen engines.
  - `m7/kernels/moe_w4a4_bench.py`: b12x as the engine runs it, b12x with M tiles 64 and 32, and 0.7.2's `sm12x` path, at 1,024–8,192 tokens; times, errors, repeatability.
  - Profiles of the frozen engines at B_f 128.
- **Built only if KT6 shows it pays:**
  - a second dynamic workspace with tile 64 for forwards below 3,072 tokens (if tm64 beats tm128 there);
  - the 0.7.2 path as `--moe-fp4-backend` (if ≥ 10% faster at 8,192 tokens, SwiGLU models only);
  - the shared expert's output as the scatter's initial value (it would remove the clone, the add and b12x's zeroing, ≈ 2.5 ms per forward at 8,192 tokens, but needs a change inside b12x's kernel).
- **Not pursued:** a new MoE kernel from scratch. b12x is already a persistent, fully fused kernel; the gap to the weight floor is a factor of about two at most, and the first measurements decide whether a tile or the other FlashInfer path closes part of it.

## 36. SwarmX: prediction-driven routing and scaling for agentic applications (read 2026-10-27, written by 16:58; user: "https://arxiv.org/pdf/2606.21401 这篇文章讲的什么，有什么可以学习的吗")

[SwarmX: Agentic Scheduling for Low-Latency Agentic Systems](https://arxiv.org/abs/2606.21401) (Edinburgh and Tencent, arXiv 2606.21401 v2, 2026-06-28; not yet open source). Read from the PDF (`curl` and `pdftotext`; 14 pages).

**What it does.** Cluster-level scheduling (which replica serves a request, how many replicas each model gets) for agentic applications on GPU and CPU clusters, above the inference engines (vLLM 0.16 under Ray). Two motivating effects: a call's inference time depends on the prompt's semantics (three similar prompts: 194, 886 and 1,569 output tokens), and so does the call structure (one call, a chain, or a DAG decided at run time).
- **Predictors (trained).** A small "isomorphic" semantic model (a reduced variant of the target model, e.g. 35M parameters for an 8B Qwen3, trained to predict the target's output length) plus an MLP that adds device (GPU type, FLOPS), runtime (utilization, concurrency, engine settings) and target-model (hidden size, layers) features. The MLP outputs quantiles (weighted pinball loss): a latency distribution for routers, a downstream call-count distribution for scalers. The model size is chosen at the knee of an error-against-size sweep.
- **Distribution-aware decisions.** Predictions stay quantile sketches; a router composes a request's distribution into each candidate queue's completion sketch, evaluates a tail cost (P99) over the whole state, samples among candidates and dispatches; a scaler does the same with demand sketches, with a threshold against small changes.
- **Online adaptation.** Per (prompt class, device type) a sliding window of the tail pinball loss; above a threshold the MLP alone is retrained asynchronously (the semantic model only when the target model changes); after a 71% capacity loss, P90 recovers within 100 s.
- **Scheduler-agent framework.** Routers and scalers become "agents" with a predictor, a coordinator, a memory (training data) and an action set of state reads and bounded operations (Dispatch, Deploy, Drain); a plug-in over Ray and Kubernetes that falls back to the default policy if a predictor fails.
- **Evaluation.** 128 H20 GPUs plus production (320 H20, 560 L20, over a million CPU cores); Deep Research, Text-to-Video, OpenClaw (MCP Atlas), a coding agent (SWE-bench Pro trace), and three production services; baselines Murakkab (OSDI '26), Ray round robin, power of two choices, random, the production scheduler. End-to-end P95 up to 61.5% lower than Ray on Deep Research, 11–32% on the open-ended agents; in production 2x the throughput at the same SLO and 44–52% lower P99. A 35M predictor takes 30 ms on a CPU, 4 ms on a GPU. The ablation of the semantic model and of the distributions is "omitted due to space".

**Against FlowServe.** A different layer (across replicas and models, not inside one engine); the two compose. Its predictors are trained per target model; ours are train-free and read the serving model's own states (embedding rows, the first forward's mask vector, block statistics), and they predict work in forward passes, which does not change with load or hardware, where SwarmX predicts latency and has to feed runtime state and retrain under drift.

**What to take.**
1. Related work: cite it as the cluster-level, trained, distributional counterpart; state the contrast above.
2. Tails: our kNN already returns 20 neighbours, i.e. an empirical distribution of the remaining work, of which FS uses the mean; a quantile- or Gittins-based priority from the same neighbours (`gittins.py` exists) is a cheap way to probe FS's P99 cost (5–37% above FCFS on the queued schedules). Not built; an option for the user.
3. Evaluation layout: component microbenchmarks with the other component at its default (as AB1), then end to end; a small overhead table (served-model time against the predictor's time and memory); a drift experiment (calibrate on one workload, serve another, with and without the growing retrieval base).
4. A workload table as their Table 1 (category, service, models, input source) for our short, mixed and agent workloads with their trace sources (BurstGPT, Azure, Mooncake, ServeGen DeepSeek-R1, OpenHands sessions).
5. Baselines described by their role (production default, robust heuristic, lower bound), as their Section 5.1 does.

### 10.6 Update (2026-10-29): which metrics dLLM serving papers report (user: "看看别的dllm的serving paper有哪些统计量")

New since §10.1:
- Optimus ([arXiv 2605.24832](https://arxiv.org/abs/2605.24832));
- the characterization paper "Serving Masked Diffusion LLMs" ([arXiv 2608.23807](https://arxiv.org/abs/2608.23807));
- TeDiServe's v2, retitled DiLaServe ([arXiv 2606.29094](https://arxiv.org/abs/2606.29094)).

Each was read for its metric definitions.

| Paper | Throughput | Latency | TTFT | TPOT | SLO |
|---|---|---|---|---|---|
| DiLaServe (EuroSys '27) | requests/s, implied | mean end-to-end | no | no | **end-to-end ≤ k × the mean latency of a request alone on a TP-1 instance, k = 5 by default, swept 3–6**; attainment in % |
| Optimus (LLaDA2.0-16B and SDAR-8B on A100; against SGLang with block 32) | output tokens/s excluding prefill; tokens/step | P90 TPOT against the rate | no | **P90 TPOT** | **TPOT ≤ 50 ms (chat) or 100 ms (long context)**; "SLO-compliant request-rate capacity" = the largest rate meeting it |
| DWS (LLaDA2.0-mini on the PRO 6000) | no | end-to-end mean, P90 | **TTFT** | no | no |
| BlockServe | valid tokens/s, wall time | latency by output length (offline batches) | no | no | no |
| dLLM-Serve | throughput | mean and standard deviation | no | no | no |
| Sangam | no | mean | no | no | no |
| dInfer | tokens/s at batch 1 | no | no | no | no |
| Characterization (LLaDA / D2F on H200) | requests/s | mean against utilization, CV, percentiles | no | no | no; notes that unpredictable step counts complicate SLAs |

Reading:
- Throughput appears in almost every paper.
- Where an SLO appears, it is either on the end-to-end latency, as a multiple of the single-request latency (DiLaServe), or on TPOT with an absolute threshold, plus a capacity under it (Optimus).
- No dLLM paper sets a TTFT SLO.
- DWS reports TTFT as a metric. For a block model that streams blocks it is our TTFB.
- Strict inter-token TPOT has no meaning when tokens arrive 64 at a time. Optimus's TPOT averages over the output, which is our per-token latency.

### 10.7 W4A4 for dLLMs: who was first (2026-10-29; user: "如果我们是第一个用W4A4的，那还要引用一个半年前说dllm的W4A4很难实现的论文，并讲我们的技术实现")

We are not first. Each source was read on 2026-10-29.
- **Quantization Meets dLLMs** ([arXiv 2508.14896](https://arxiv.org/abs/2508.14896), August 2025). The first systematic PTQ study of dLLMs.
  - W4A4 gives "sharp and often significant performance drops (>4%)", and SmoothQuant nearly collapses (>20%).
  - It traces this to activation outliers, normal and massive.
  - Weight-only 4-bit (GPTQ) is nearly lossless.
- **FAIR-Calib** ([arXiv 2606.06547](https://arxiv.org/abs/2606.06547), 2026-06-04). W4A4 calibration on LLaDA and Dream: PTQ error flips borderline decisions at the write frontier, which are then locked in.
- **STaR-Quant** ([arXiv 2606.04945](https://arxiv.org/abs/2606.04945), 2026-06-03). W4A4 (and W8A8) on LLaDA-8B, LLaDA-1.5 and Dream.
  - It names the difficulty: "directly applying these PTQ methods to DLLMs often leads to substantial performance degradation, especially under aggressive low-bit weight-activation quantization".
  - It runs real W4A4 kernels (QuaRot's) for a 1.69× speedup on Dream.
- **ORL** with its **dlmrt** engine ([arXiv 2610.20687](https://arxiv.org/abs/2610.20687), 2026-10-14; Yifan Yu et al., the I-DLM authors). It serves LLaDA2.1-mini with NVFP4 W4A4 routed experts and an FP8 KV cache, our engine's numerics.
  - The checkpoint is [yifanyu/LLaDA2.1-mini-ORL-NVFP4](https://huggingface.co/yifanyu/LLaDA2.1-mini-ORL-NVFP4), made with ModelOpt (local-Hessian calibration).
  - It reaches 5,046 tokens/s for one request on a B200 and 7,708 tokens/s on eight.
  - Its model card states that the ORL repository's SGLang pipeline on H100 runs it with the experts dequantized to BF16. *Corrected 2026-10-30 15:20:* this was first read here as "SGLang has no native W4A4 path for LLaDA2.x", which the card does not say; SGLang's `llada2.py` passes `quant_config` to its MoE, so NVFP4 experts take SGLang's generic path (untested on our GPU; sources.md S51).
- Weight-only NVFP4 checkpoints exist too (W4A16, e.g. LLaDA2.1-flash).

**Consequences for the paper.** No "first" claim. These go into related work, and STaR-Quant / Quantization Meets dLLMs support the statement that W4A4 is hard for dLLMs.

Ours is an engineering contribution with its accuracy check:
- conversion at load to ModelOpt's NVFP4 encoding (per-expert scale_2, E4M3 scales per 16, round to nearest), with no calibration data;
- FlashInfer's SM120 b12x kernels, with CUDA-graph-safe shared workspaces;
- FC1 halves reordered for the kernel, and padding;
- GSM8K 0.916 against 0.914 in BF16, and 1.69× the BF16 engine's capacity at B_f = 32, or 1.61× together with the FP8 KV cache at 128.

The W4A4 throughput comparison was planned as FlowServe W4A4 against SGLang in BF16. *Corrected 2026-10-30:* SGLang has generic FP8 KV and NVFP4 paths, so SGLang with those numerics is a possible full-system baseline (not run).

## 37. Overlap scheduling: keeping the GPU fed between and inside plans (survey and design 2026-10-29, written by 15:46; tree `src_q71`; user: "三项都保留吧，把1, 2,3和4也做了吧，顺便看看这个llada2.0能不能像 LLaDA2.1/2.2 的 fused vocab 那样提速。先解决overlap scheduler")

### 37.1 What others built

- **SGLang's overlap scheduler** ("zero-overhead batch scheduler", [v0.4 blog](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4); [`scheduler.py` `event_loop_overlap`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py), [`overlap_utils.py` `FutureMap`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/overlap_utils.py)).
  - Each iteration builds the next batch, launches its forward on a forward stream without waiting, and only then processes the previous batch's results.
  - The next batch's input tokens are "future" indices into a device buffer that the forward fills, so the host never waits for them.
  - A request that finishes is only known one step later, so it runs one extra step whose output is dropped.
  - It is on by default. The gain is largest for small models and large TP.
- **vLLM V1** ([`vllm/v1/engine/core.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/core.py); [V1 blog](https://vllm.ai/blog/v1-alpha-release); [Model Runner V2 blog](https://vllm.ai/blog/mrv2)).
  - The engine core is a busy loop in its own process. Tokenization, detokenization and streaming live in the API server process.
  - Async scheduling keeps a batch queue of depth 2: step N+1 is scheduled and enqueued while step N runs, and sampled tokens go device to device.
  - Finished requests are reconciled after the fact. The worker compares the step's request set with the previous one.
  - Model Runner V2 makes this a design rule: GPU-native bookkeeping, and no blocking device reads on the CPU's path.
- **TensorRT-LLM** ([overlap scheduler](https://nvidia.github.io/TensorRT-LLM/1.2.0/torch/features/overlap_scheduler.html)): "At step n, the system launches GPU computation for step n+1 without waiting for CPU tasks (e.g., stop criteria checks) from step n". The cost is one extra decoding step. It is on by default.
- **Ours so far.** `--decode-device-loop` (Section 32) removes the per-forward host reads inside a plan with a WHILE node. KT2/KT4 found it "works and gains nothing" at saturation (0.998×). It cannot run with the masked head (LLaDA2.0's `--decode-head-masked`), the Levenshtein decoder or TP. dInfer unrolls its loop so Python keeps launching without stream synchronization (Section 32.1).

### 37.2 Where FluxServe's GPU waits (timers of OV3 and OV4, LLaDA2.0-mini, tree `src_q70`)

| GPU idle per plan | below capacity (OV4, plans about 60 ms) | W1 at k = 1.2 (OV3, plans about 88 ms) |
|---|---|---|
| between plans (resume lag + host gap) | FCFS 0.76–0.92 ms, FS 1.09–1.77 ms | FS 1.76–2.83 ms |
| inside a plan (worker wall − device time) | FCFS 0.85–1.08 ms, FS 1.05–1.32 ms | FS 1.74–2.09 ms |

- **Between plans, in order:**
  1. The worker thread reads the last forward's flags and builds the results (`w_blocks`, `w_results` with the text decode: 0.4–0.6 ms).
  2. Control returns to the HTTP loop (the resume lag, 0.3–0.7 ms; the loop may be busy).
  3. The HTTP loop builds the outputs (`e_results` 0.1–0.26 ms) and tells the scheduler (`e_adv`, 0.1 ms with the deferral).
  4. It releases finished requests with a second trip to a worker thread (`e_release` 0.2–0.47 ms).
  5. It builds the next plan (`plan_ms` 0.07–0.46 ms) and hands it to a worker thread again.
- **Inside a plan, per forward:**
  - The masked head reads its row count on the host after the graph (LLaDA2.0), then launches the head.
  - The plan loop reads which rows finished their block after the head (`done = (...).cpu().tolist()`), handles them, and launches the next forward.
- **Below capacity these milliseconds matter more than their share of a plan.** The batch is elastic there, so the latency scales with each plan's fixed time (dev_guide 10.194; about 8 ms there). OV4 also showed that single runs vary by up to 13%.

### 37.3 Design, in three stages

- **Stage A, the engine thread (`src_q71`; every model and policy).**
  - The plan loop runs in its own thread with its own event loop, as vLLM's engine core does in its own process. The executor runs inline there, so there are no thread hops per plan, and no loop that serves HTTP stands between two plans.
  - The HTTP loop keeps the requests' streams. It hands new requests and aborts to the engine thread through a queue and receives outputs through `call_soon_threadsafe`.
  - The engine thread takes queued arrivals at each plan boundary and also while the plan's first forward runs on the GPU (`plan_wait_hook`). The policy's admission (the prompt estimate) and its deferred updates therefore run in the GPU's time.
  - Finished requests are released inline.
  - Outputs of finished requests are posted at once; nothing a client waits for is deferred.
  - Expected: the between-plans idle falls to roughly the scheduler's own work (advance, next plan, launch: about 0.5 ms). *Estimate.*
  - Risk: the GIL. The HTTP thread's Python can delay the engine thread by up to the switch interval (5 ms). Tokenization moves to the pool (item 3) to keep that thread light, and the timers will show any such delay.
- **Stage B, inside a plan (item 2).** Launch forward f+1 before reading forward f's flags. The device must then stop rows on its own (EOS, token limit, pages), as the device loop's `post` graph does. LLaDA2.0's masked head needs its host row count, so this goes together with an in-graph head for LLaDA2.0 (the user's fused-vocabulary question; Section 32.4's SWITCH-over-buckets idea).
- **Stage C, across plans.** Launch plan k+1 before plan k's results are processed: the scheduler plans from one plan stale, rows that finished run one extra plan whose output is dropped, and the device owns the rows' progress (Model Runner V2's rule). It needs B's device-side stops and a native scheduler that can plan with one plan in flight.
- **Order.** A now, measured on the GPU against `src_q70` (FCFS and FS, below capacity and at W1 k = 1.2). Then B with LLaDA2.0's head, then C if what is left is worth it.
- **With A also:**
  - the deferral becomes the server's default with no flag (user: "三项都保留吧");
  - tokenization and the prompt estimate run in the HTTP side's pool (items 3, 4a);
  - the per-block policy updates are batched (item 4b).

### 37.4 Stage B, first step: LLaDA2.0's masked head without its host wait (survey and design 2026-10-29, written by 17:25; user, on the plan of dev_guide 10.198: "可以，去调研再动手")

- **What the wait is.** `fused_step.threshold_step_masked` (dev_guide 10.30) runs the vocabulary head on the masked positions only.
  - 47% of positions are masked on the calibration traces.
  - At 32 rows the product takes 1.64 ms against 3.21 ms for the full head; at B_f = 128 the tail is 6.8 ms per forward (OV3).
  - To size the product it reads the positions with `nonzero()`, one host wait per forward. Everything after it (`vocab_pass_masked`, `MaskedLogits`, `_decide`) has fixed shapes or host-known sizes and never waits.
- **Why not LLaDA2.1/2.2's fused vocabulary step.** Their gain (1.32–1.39× C, dev_guide 10.148) came from one Triton pass over the BF16 logits of a head computed inside the graph for every position.
  - LLaDA2.0's decision is already one fused pass. Its tail is the masked head's product, which is compute.
  - A head for every position inside the graph would roughly double that product at B_f = 128 (§10.30: 3.21 against 1.64 ms at 32 rows), so it would cost more than the wait it removes.
- **Ways to keep the masked head inside the graph, surveyed.**
  - PyTorch lowering `torch.cond` / `while_loop` / `switch` to CUDA conditional nodes: a 2026 PyTorch Conference poster ([IBM Research](https://research.ibm.com/publications/shape-stable-dynamic-control-flow-in-pytorch-cuda-graphs)). NVIDIA's guide says it is not exposed as of PyTorch 2.9 and recommends padding, bucketing or graphing the static part ([handling dynamic patterns](https://docs.nvidia.com/dl-cuda-graph/latest/torch-cuda-graph/handling-dynamic-patterns.html)).
  - Our own WHILE node (`plan_graph.cu`, Section 32) could loop over chunks of masked rows with a device-side count.
  - SGLang's dLLM CUDA graphs are a pool by batch size and forward length, and they compute every position's logits ([LMSYS blog](https://www.lmsys.org/blog/2025-12-19-diffusion-llm)).
  - A Triton GEMM that exits on a device-side count would lose more to cuBLAS on this shape (157,184 × 2,048) than the wait costs.
- **The design: know the count one forward ahead** (the idea behind SGLang's `FutureMap` and vLLM's async scheduling: the next step's sizes are resolved before it runs).
  - After each forward the device counts every row's masked positions in the block it will decode next, after the commit and the block advance.
  - The plan loop reads these counts in the same copy as the done flags: no new wait.
  - The next forward's product size is then known on the host. The masked positions are compacted on the device without a wait (cumsum and scatter into a buffer read for exactly n entries), and the head runs on the same n rows as before. **The product's shape is unchanged, so the texts must be bitwise the reference's.**
  - The rows that take a slot at a plan's start get their count on the host: the block holds the request's tokens and then masks.
  - A device-side check compares the count with the block's masked positions and is read at the next done copy. A mismatch raises.
- **Expected.** One of the two host waits per forward is removed (the inside-a-plan idle was 0.9–1.5 ms per plan, OV5). With no wait inside `forward_step`, the engine thread's wait work runs during the whole forward, instead of during the head alone.
- **Next step of stage B (after a GPU check of this one).** Launch the next forward before reading the done flags. The device then has to stop rows on its own (EOS, token limit, KV cover), as `device_plan.py`'s `post` graph does.

### 37.5 The first forward's mask-vector copy without its host wait (2026-10-29, written by 19:36; tree `src_q73`; user, on the wait OV6 found: "那就改这个")

- **What waits.** The plan loop copies the first forward's mask vectors of the rows at their request's first step. Their index was `torch.tensor(first, device=cuda)`.
  - PyTorch builds that tensor on the host and copies it with `non_blocking=False`: `cudaMemcpyAsync`, then `cudaStreamSynchronize`.
  - With `forward_step` no longer waiting (§37.4), the sync waited for the whole first forward: `w_mask` 30 ms on the plans that copy vectors (about 38% of FS's plans, OV6).
  - The forward's wait work (the deferred policy updates, the arrivals) then ran with the device idle.
- **How others copy small host data without a wait.**
  - CUDA's rules ([API synchronization behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)): an asynchronous copy from pageable memory may synchronize with the stream to stage it; from pinned memory it is fully asynchronous.
  - PyTorch's guide ([non_blocking and pin_memory()](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)): pin the host tensor and copy it with `non_blocking=True`. The caching host allocator keeps the pinned block until the copy's event completes.
  - FluxServe's device loop already copies its plan inputs with `non_blocking=True` (`device_plan.py`).
- **The fix.** `plan_decode._device_index` builds the index in pinned memory and copies it with `non_blocking=True`; the values are unchanged.
- **Expected.** On those plans the wait work runs under the first forward: about −0.6 to −0.75 ms of idle per plan, about −0.25 ms over all of FS's plans (dev_guide 10.201).

## 38. An NVFP4 KV cache: survey and design (survey 2026-10-30, written by 16:07; user: "另外我们能加NVFP4 KV吗？"; proposed, not started)

### 38.1 What others built

- **SGLang main** ([d9ce511](https://github.com/sgl-project/sglang/tree/d9ce511646afbdc951cf067b3daaf0fd88952718), 2026-10-22) takes `--kv-cache-dtype nvfp4` (or `fp4_mx_block16`).
  - It stores `torch.float4_e2m1fn_x2` and warns that the cache "might lead to an accuracy drop" ([`kv_cache_dtype.py`](https://github.com/sgl-project/sglang/blob/d9ce511646afbdc951cf067b3daaf0fd88952718/python/sglang/srt/mem_cache/kv_cache_dtype.py)).
  - The layout is TRT-LLM GenMHA's native NVFP4 KV: packed E2M1 data in the NHD pool, one E4M3 scale per 16 elements, and V scales in a four-token interleave ([`nvfp4_kv_cache.py`](https://github.com/sgl-project/sglang/blob/d9ce511646afbdc951cf067b3daaf0fd88952718/python/sglang/srt/layers/quantization/nvfp4_kv_cache.py)).
  - Decode reads the cache natively through the `trtllm_mha` backend. FlashInfer's prefill takes FP8, so `MHATokenToKVPoolFP4` dequantizes each request's cached prefix into an FP8 workspace, in a Python loop over requests ([`memory_pool.py`](https://github.com/sgl-project/sglang/blob/d9ce511646afbdc951cf067b3daaf0fd88952718/python/sglang/srt/mem_cache/memory_pool.py)).
  - An SM120 end-to-end test serves Llama-3.1-8B-Instruct-NVFP4 (NVFP4 weights too) with an NVFP4 KV cache: GSM8K threshold 0.60, 30 runs on an RTX 5090 averaging 0.620 ([test](https://github.com/sgl-project/sglang/blob/d9ce511646afbdc951cf067b3daaf0fd88952718/test/registered/e2e/quantization/test_llama8b_nvfp4_kv_cache_sm120.py)).
- **TensorRT-LLM** needs offline ModelOpt quantization for an NVFP4 KV cache and allows only FP8 weights and activations with it. Its hardware matrix lists the NVFP4 KV cache for SM100/103 and SM107, not for SM120 ([quantization docs](https://nvidia.github.io/TensorRT-LLM/features/quantization.html), read 2026-10-30).
- **NVIDIA's blog** (2025-12-08): the cached K and V are dequantized from NVFP4 to FP8 before the attention math. The cache takes 50% of FP8's memory, and the accuracy loss against FP8 stays under 1% on Qwen3-480B-A35B (LiveCodeBench, MMLU-PRO, MBPP, Ruler 64K) ([blog](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/)).
- **vLLM**: its quantized-KV page lists FP8 only ([docs](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html), read 2026-10-30).
- **dLLMs**: no serving system or paper found with a 4-bit KV cache. dlmrt (ORL) keeps an FP8 KV cache (Section 10.7).
- **Ours to build on**: FA4's FP8 paged path on SM120 (Section 31, the PR #2980 port), FlashInfer's `append_paged_kv_cache`, which dispatches E2M1 (Section 33.2), and our FP8 pool (`managers/kvcache/paged.py`).

### 38.2 What it would buy

- **Pool size.** A K or V element takes 0.5 byte of E2M1 plus 1/16 byte of E4M3 scale, i.e. 0.5625 against FP8's 1. The same memory therefore holds 1.78× the tokens.
- **Where memory binds.**
  - The agents: KV capacity binds, and the host tier's loads would fall.
  - Diffusion-Gemma's page pool.
  - Long contexts alone.
- **Where it would not help.**
  - The short workload on the LLaDA models is compute-bound at B_f = 128: attention is 1.4 of 46.6 ms per forward.
  - LLaDA2.2-mini's mix is bound by prefill throughput before admission (dev_guide 10.181), not by pages.
- **dLLM-specific risk.** A noisier KV can lower a block's confidences. The block then needs more forward passes, which can cost more than the memory saves. The forward passes per block must be measured together with the accuracy.

### 38.3 Design (proposed)

1. **Pool.** Packed E2M1 K and V, with one E4M3 scale per 16 elements along `head_dim` and a per-layer FP32 global scale set from the calibration trace (amax / (6 × 448)), as in ModelOpt's NVFP4. Page bytes come from `paged_kv_bytes_per_page`.
2. **Writes.** A Triton kernel quantizes K and V at their slots with round-to-nearest, as SGLang's `_store_nvfp4_kv_kernel` does. Today the FA4 adapter writes every forward's K and V, the denoised block's included, so two variants are measured:
   - (a) everything in NVFP4;
   - (b) the block being denoised kept in FP8 in a one-block tail per row, and only committed blocks stored in NVFP4.
3. **Reads, step A (accuracy first).** Dequantize the pages a forward reads into an FP8 workspace and call today's FP8 FA4 kernel, as SGLang's prefill path does. This is slow but exact to the 4-bit format.
4. **Reads, step B (speed).** FA4's SM120 paged kernel loads the E2M1 tiles and their scales and dequantizes them to E4M3 in shared memory before the existing FP8 MMA, the blog's "dequantized to FP8 before attention". SplitKV gets the same change.
5. **Gates.**
   - GSM8K within 0.02 of BF16 on every model (the rule of dev_guide 10.130).
   - Forward passes per block within 2% of FP8.
   - Texts one at a time.
   - Capacity at t = 0.
   - Then the agents' rounds per second and Diffusion-Gemma's residents.

### 38.4 Cost

- **Step A.** About a day of code with CPU tests, then one GPU job of about an hour: GSM8K and forward passes per block on the five models, and capacity.
- **Step B.** Two to four days of CuTe DSL work in our FA4 port. Only worth it if step A keeps the accuracy and the agents or Gemma gain.

## 39. Fused layer kernels and the CUTLASS NVFP4 MoE (built 2026-10-30, by 20:56; user: "1、2、3、4一起做吧，融合也可以为llada做"; tree src_q74; FV1 = job 3664275)

### 39.1 Why

PF1 and PF2 (dev_guide 10.219) profiled Diffusion-Gemma at about 30 canvases a step. FluxServe's W4A4 step costs 9.05 ms a canvas row; vLLM 0.32.0's costs 8.05 ms. The two engines take the same denoising steps per canvas, so the gap is per-step speed.

- **Small kernels: 1.94 ms a canvas step in FluxServe, about 0.70 in vLLM.** Ours break down as:
  - attention packing 0.57: `transpose().contiguous()`, `index_select`, the output's `new_zeros`, `index_copy_` and transpose back, and E4M3 clamp and cast before FlashInfer's append;
  - norms 0.42;
  - residual adds, layer scalar and hidden copies 0.37;
  - vocabulary-sized row gathers 0.17;
  - RoPE 0.14;
  - GELU and multiply 0.09.
- **MoE experts:** b12x takes 1.96 ms a canvas step; vLLM's FlashInfer CUTLASS NVFP4 grouped GEMM takes 1.30 ms on the same checkpoint scope.
- **Where we are ahead:** our fused sampler (0.48 against 0.87), dense GEMMs (3.97 against 4.31) and attention (0.70 against 0.87).

### 39.2 What exists (survey)

- **vLLM 0.32.0.**
  - torch.compile (Inductor) fuses the residual add with RMSNorm and the MoE output: kernels `triton_red_fused_add_moe_forward_mul_rms_norm`, `triton_red_fused_add_mul_rms_norm`.
  - Its pass config has a q/k-norm + RoPE fusion (`enable_qk_norm_rope_fusion`); the KV write is `reshape_and_cache_flash`.
  - Its NVFP4 MoE on SM120 is FlashInfer's `cutlass_fused_moe`: `vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py`.
  - Weight preparation is in `quantization/utils/flashinfer_fp4_moe.py`: `reorder_w1w3_to_w3w1`, then `swizzle_blockscale` (`nvfp4_utils.py`).
  - Repository: https://github.com/vllm-project/vllm (read in `pyenv/vllm_0320`).
- **FlashInfer 0.6.18** (the image; extracted from the SIF with `unsquashfs`). Repository: https://github.com/flashinfer-ai/flashinfer.
  - `cutlass_fused_moe` has an SM120 module (`gen_cutlass_fused_moe_sm120_module`, JIT), NVFP4 quant scales and `ActivationType.GegluTanh`; the TRT-LLM kernels come from https://github.com/NVIDIA/TensorRT-LLM.
  - `fused_add_rmsnorm` and `gemma_fused_add_rmsnorm` fuse the pre-norm pattern (residual += x; x = norm(residual)). They do not fit Gemma 4's sandwich: norm(branch) + residual, then a norm of the sum.
  - `rope_quantize_fp8_append_paged_kv_cache` fuses RoPE, the FP8 cast and the append, but not the q/k norms or our packing.
  - `gelu_tanh_and_mul` rounds once; torch rounds the GELU first.
- **Conclusion.** Take the CUTLASS MoE as it is, following vLLM's glue. Write the memory-bound fusions ourselves in Triton, extending `rmsnorm.py`'s kernels, so that the existing kernels' rounding and reduction order are kept. CuTe brings nothing to memory-bound kernels.

### 39.3 Design (tree src_q74; flags off by default)

- **`--fused-ops`** takes a comma list: qkv, norms, gelu, rows, or all. It is handled in `layers/fused_ops.py` and set in `runners/base.py`.
- **`flux_kernel/ops/fused_layer.py`** (Triton), five kernels:
  - `qkv_norm_rope_append` (Gemma). One program per (token, head) does Q/K RMSNorm, V's weightless norm (V is the raw key projection in full-attention layers), neox RoPE as FlashInfer computes it (`x*cos + (±x')*sin`, the second product fused), packing through the gather index, and the paged append (page = `kv_indices[kv_indptr[b] + pos // page_size]`, E4M3 with `to_e4m3`'s clamp). The slot arithmetic reads the metadata tensors the decode graph already keeps static.
  - `qkv_norm_rope_slots` (LLaDA2, FA4 path). The same, with partial RoPE (64 of 128 dimensions), E4M3 queries for an FP8 cache, and the write to `slot_mapping`.
  - `attn_residual_norms` (Gemma). `h = norm_B(attn) + residual`; from `h` the dense MLP's and the experts' input norms, and the router's input (weightless norm, root size, scale).
  - `ffn_residual_norms` (Gemma). `norm_G(norm_D(dense) + norm_F(moe)) + residual`, times the layer scalar, plus the next layer's input norm (the model's final norm after the last layer). The model's loop passes `normed_input` / `next_norm`.
  - `gelu_tanh_mul`. torch's formula, with the GELU rounded to BF16 before the multiply.
- **Numerics.** Every BF16 intermediate of the unfused code is rounded to BF16 here. The weighted norms reduce like `_rmsnorm_kernel` / `_qk_rmsnorm_kernel`: one row per program, the same block, 4 warps. Torch's weightless norms, the RoPE FMA order and `tanh` may differ in the last bit.
- **`rows`.** `gemma_sample_pass(row_index=...)` reads the denoising group's logits rows through the index. The `index_select` of [rows, 256, 262144] goes away (about 3 GB a call).
- **`--moe-fp4-backend cutlass`** (`CutlassFp4Experts` in `fp4_b12x.py`). It keeps b12x's encoding: ModelOpt NVFP4, per-expert scale_2 as the alpha, activation global scale 1.
  - FC1 is [up; gate]; the scale factors stay in the 128x4 swizzled layout of `fp4_quantize`.
  - The intermediate size is not padded (704 = 11 × 64).
  - `warm()` runs FlashInfer's autotuner over the powers of two up to the workspace size.
- **Wiring.** The Gemma attention gains `DiffusionGemmaPagedAttention.attend`; FA4 gains `forward_packed`; neither changes the unfused path.

### 39.4 Tests

- **`test_fused_layer.py`** (+19 tests).
  - On the GPU each kernel is compared with the unfused path, using the real kernels on both sides. Equal-rounded outputs must agree bit for bit; the rest may differ in at most 0.1% of elements, by one BF16 step.
  - The CUTLASS MoE is compared with b12x and with the float32 MoE, with times.
  - On the CPU, the flags.
- **Login suite:** 1,564 passed, 99 skipped, 0 failed, as src_q73.
- **Triton interpreter:** each kernel's indexing was checked on BF16 caches. The interpreter truncates on BF16 conversion and its E4M3 conversion differs from the GPU's, so values agree to 1–2 BF16 steps there.

### 39.5 Not done (each the user's call)

- **LLaDA's MoE sum.** Folding the routed + shared sum into the next layer's fused add-norm crosses `LayerCommunicator`. KT6 had it at 1.4% of LLaDA's kernel time.
- **FP8 for the BF16 GEMMs** (q/k/v/o, dense MLP: 1.6 ms a canvas step). This changes numerics.
- **The two vocabulary-sized GEMMs** (LM head 0.81 + self-conditioning `probs @ embed` 0.84 ms a canvas step). Options: skip the self-conditioning product for rows that commit after the step, as vLLM does when the whole tile commits, or fuse the probabilities into the GEMM's prologue (a CuTe kernel).


### 39.6 Round 2: the profile, a second survey, and three more changes (2026-10-30, 22:09–22:25; user: "你去github以及相关论文处搜一下对gemma的优化，以及我们细节读读我们自己的repo。做个profile。然后把1、2、3优化了，如果有新的也可以提出来"; trees src_q77, src_q78; PF3 = job 3664498, FV3 = job 3664547)

**The profile** (PF3: src_q76's engine, W4A4 + FP8 KV, R 128, B_f 32, PF1's window of 20 plans in a burst of 1,000; `m8/prof/pf3_read_3664498.txt`): 7.031 ms a canvas step, against vLLM 0.32.0's 8.047 (PF2).

| class | ms a canvas step | share | the largest kernels |
|---|---|---|---|
| GEMM (dense) | 3.969 | 56.4% | CUTLASS SM80 BF16 128x256 tn 2.545, 256x128 nn 0.793, 256x128 tn 0.489 (LM head, self-conditioning, q/k/v/o, dense MLP) |
| MoE experts | 1.307 | 18.6% | the grouped FP4 GEMMs 0.487 + 0.368, expandInputRows 0.178, doActivation 0.160 |
| attention | 0.794 | 11.3% | FlashInfer prefill with the custom mask (MaskMode 2) 0.407 + 0.205; `_attn_residual_norms_kernel` 0.150 (counted here by its name) |
| sampler | 0.476 | 6.8% | `_gemma_sample_kernel` 0.473 |
| other | 0.195 | 2.8% | `_qkv_prep_kernel` 0.183 |
| norm, routing, copies, activation | 0.290 | 4.1% | |

- Attention's custom-mask kernels are 0.61 of its 0.64 ms: about 88% of the forwards mix denoising and committing rows and run eagerly with a custom mask. The decode CUDA graph (denoising rows only) already runs FlashInfer's own non-causal mode with `window_left` (`_GemmaAttentionGraphState`).
- PF3's benches on GPU 1 (`attn_mask_bench.log`, `moe_opts_bench.log`): the native modes make the sliding layers' attention 15–19% faster with an E4M3 cache, and leave the full layers (head_dim 512, about 2.4 ms a call against 0.8) unchanged. The CUTLASS MoE's PDL changes nothing, and its fused finalize is already the default.

**The second survey** (Gemma-specific; links checked in the session):
- vLLM's DiffusionGemma ([blog](https://vllm.ai/blog/2026-06-10-diffusion-gemma), [model](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/model_executor/models/diffusion_gemma.py)) mixes requests at different stages in one forward through per-sequence causal flags. This is what `mask` below does with FlashInfer's own modes.
  - The blog and the [technical report](https://arxiv.org/html/2608.00146v1) name the sampler as untuned for batches. They expect top-k truncation of the sampling step to bring "significant throughput gains at higher batch sizes" (future work there).
- An LM head that never writes its logits: [Cut Cross-Entropy](https://github.com/apple/ml-cross-entropy), and Liger-Kernel's fused linear cross-entropy. Both are training losses, so neither drops into a sampler with temperature, entropy bounds and noise.
- Approximate KV reuse across denoising steps (dKV-Cache, Fast-dLLM, Elastic-Cache, FreeCache) changes the outputs, so none of it is adopted here.
- [Colfax's SM120 NVFP4 block-scaled GEMM](https://research.colfax-intl.com/optimizing-an-nvfp4-blockscaled-gemm-on-rtx-pro-6000-blackwell-gpu-sm120/) reaches 83% of peak on large GEMMs; our MoE runs at about 29% of FP4 peak, at 512 tokens an expert.
- NVIDIA's [TensorRT-Edge-LLM DiffusionGemma sampler](https://nvidia.github.io/TensorRT-Edge-LLM/latest/cpp_api/sampler/diffusionGemmaSampling.html) is the reference for a C++ sampler.

**The three items** (each a `--fused-ops` name, all in `all`, off by default; `layers/fused_ops.py`):
1. **`mask`**: the eager attention in FlashInfer's own modes (`layers/attention/diffusion_gemma_flashinfer.py`: `_native_groups`, `_attend_native`).
   - A denoising row is non-causal; a prefill or committing row is causal. The custom mask's symmetric window |q - k| < W is `window_left = W - 1` for both kinds; the right side never binds while a row's queries number at most W (the graph's condition).
   - The runner orders a plan's rows denoising first (`serving.py`, stable sort at each forward; every row's state lives on its row object), so a mixed forward is two runs of rows, each one plan and one slice of the packed queries. Any other layout keeps the custom mask.
   - FlashInfer's own modes align a row's queries to the end of its keys, so a row whose queries do not end at its keys keeps the custom mask too.
   - The native wrappers share one 256 MiB float workspace per device (src_q78); their runs follow one another on the stream.
   - Agreement with the custom mask (FV3's PRETEST): identical on every row whose keys fit in the window. On the two rows past the window, 20–28% of the elements differ, each by at most one or two steps (max 0.0156); there the key tiles start at the window's edge instead of the row's first key, so the online softmax rounds in another order. The full layers differ in 6e-6 of the elements.
2. **`router`**: Diffusion-Gemma's routing (softmax, top-8, renormalisation, the per-expert scale) as one Triton kernel (`flux_kernel/ops/fused_layer.py: router_topk`), float32 like `DiffusionGemmaMoE.forward`. It replaces about eight small kernels (0.054 ms a canvas step). In FV3's PRETEST every token picks the same experts in the same order.
   - **The MoE itself has no cheap knob left.** TRT-LLM's fused gated activation (GEMM 1 with the activation) needs a non-TMA kernel (`isFusedGatedActivation`: `!gemm_config.is_tma_warp_specialized`). SM120's FP4 path has only TMA warp-specialised kernels, with the default epilogue only (`isValidSM120MOESpecialisation`), so the expand (0.178) and activation (0.160) kernels stay separate.
3. **`rows` extended**: the LM head runs on the denoising rows of a mixed forward only (`DiffusionGemmaForConditionalGeneration.forward(logit_rows=)`), and not at all for a forward of committing rows (`skip_logits`). No caller reads a committing forward's logits.
   - The fused sampler's warps are now a parameter (`gemma_sample_pass(num_warps=)`; default 4, unchanged).
   - FV3's `sampler_bench.log` (31 rows x 256 x 262,144, 12.48 GB moved a call): block 1,024 with 8 warps 9.21 ms against 10.28 (-10.4%; 1.36 against 1.21 TB/s, 76% against 68% of the GPU's 1.79 TB/s), with identical argmax, sample and noise outputs. Block 512 with 4 warps takes 9.57 ms; larger blocks are slower. The bench's GB/s column is 1,000x low (a units slip).

**Expected size** (from PF3's classes): mask about 0.06 ms a canvas step (10% of the custom-mask kernels); router about 0.04; rows about 0.06 (commit rows are about 7% of a mixed forward's rows). In all, 2–3% of the 7.03 ms, near the spread of one capacity run, so FV3 measures the pair new / old twice on one GPU and profiles the new engine in PF3's window.

**New proposals (not built; each the user's call):**
- **Top-k truncated sampling and self-conditioning** (Google's and vLLM's own suggestion). This is approximate: self-conditioning sums the top k probabilities' embeddings instead of all 262,144. It would remove most of the self-conditioning GEMM (0.84 ms) and the sampler's probability write. Estimate: 8–12%.
- **One read of the logits**: the LM head's epilogue keeps each position's running max, sum and entropy terms, so the sampler reads the logits once instead of twice. This is exact up to rounding; it needs a CuTe GEMM with a custom epilogue. Estimate: 2–4%.
- **A head_dim-512 attention kernel** for the five full layers, about 3x a sliding layer's time a call. Estimate: 2–3%.
- **Approximate cross-step KV reuse** (dKV-Cache, Elastic-Cache). Large reported gains, but it changes the outputs.

### 39.7 The three proposals built (2026-10-30, 22:42–23:06; user: "把新提议都做了吧"; tree src_q80; FV4 = job 3664640)

**Survey for this round** (links checked in the session):
- NVIDIA's [TensorRT-Edge-LLM DiffusionGemma sampler](https://nvidia.github.io/TensorRT-Edge-LLM/latest/cpp_api/sampler/diffusionGemmaSampling.html) (`sampleDiffusionTokensAndComputeEntropy`) "computes argmax, Gumbel sample, and entropy in one vocab pass and removes the separate entropy scan". It does not cover self-conditioning.
- vLLM's [DiffusionGemma](https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/model_executor/models/diffusion_gemma.py) computes self-conditioning as `probs @ embed_weight` over the whole vocabulary (each tensor-parallel rank over its slice, then an all-reduce). For constrained reads it narrows the product to the allowed tokens (`embed_weight[allowed]`), which is a gathered product over a token subset. Neither vLLM nor the [technical report](https://arxiv.org/html/2608.00146v1) has top-k self-conditioning; both name top-k truncation as future work.
- Head_dim 512: FlashAttention-2 stops at 256. vLLM runs Gemma 4's global layers on its Triton backend, and FlashInfer's trtllm-gen kernels take 512 on SM100 only. The [DualKV paper](https://arxiv.org/pdf/2605.15422) extends FA2 to 512 (64 x 64 tiles, 4 warps, dynamic shared memory). [FFPA](https://ffpa-attn.readthedocs.io/en/latest/assets/papers/ffpa-tech-report-v1.pdf) splits D for head dims above 256 (dense prefill, no paging).

**(1) One read of the head's output: `--fused-ops onepass`** (in `all`; exact up to rounding).
- `gemma_sample_pass1` runs pass 1 of the two-read kernel, so argmax, sample, noise, the largest logit and the normaliser are the same numbers.
- The entropy is accumulated lane by lane as `t = sum exp(x - m)(x - m)`. When the running maximum moves from m to m', it becomes `exp(m - m')(t + (m - m') s)`. At the end, H = log S - T/S with T taken against the largest logit.
- The softcap bounds every scaled logit by `ref = cap / T`. So the probabilities are written in the same pass as `exp(x - ref)` (at most 1), and the self-conditioning product is scaled per position by `exp(ref - big) / S`.
- A position whose largest probability would fall below exp(-60) against `ref` gets a second loop with the probabilities themselves (scale 1). The tokens that can underflow carry less than 2e-12 of the top token's weight each.

**(2) Top-k self-conditioning: `--gemma-sc-topk K`, `--gemma-sc-tail none|mean`** (approximate; off by default).
- The one-read pass keeps every lane's two largest. At the end it takes the K largest of those 2 x 1,024 candidates with `tl.topk`, over int64 keys of (order-preserving value bits, V - 1 - index), with their exact probabilities.
- A token of rank r is missed only where two of the r - 1 above it share its lane: about K^3 / 6 / 2^20 tokens a position (0.04 at K = 64, 2.7 at 256).
- `gemma_topk_sc` gathers `sum_i p_i E[id_i]`; with `mean` it adds `(1 - sum_i p_i)` times the embedding's mean row (mean-field for the dropped tokens). There is no probability write and no dense product.
- Argmax, sample, entropy and acceptance stay exact; only self-conditioning's input changes, by the dropped mass.
- `FLUX_SC_PROBE=N` computes the exact product every N steps and logs the error quantiles and the dropped mass.

**(3) `--fused-ops attn512`** (opt-in, not in `all`, until a run shows it pays).
- `flux_kernel/ops/attn512.py`: one program per (BLOCK_Q queries of one row x the 8 query heads of a KV head, KV head), so each key or value tile serves the whole group.
- The 512 dimensions are taken as two halves of 256 in both products (shared memory 64 KB a stage at BLOCK_N 32). The softmax is online, in base 2.
- A per-row causal flag (vLLM's per-sequence flags) gives one launch a mixed forward; the queries end at the row's last key, and a key tile stays within a page.
- Triton's interpreter computes bf16 `tl.dot` wrongly, so the interpreter check used float32 products. On paged rows of mixed causality the error was within 0.94 of a bfloat16 step of each head's largest value.

**Expected size, from FV3's window** (6.892 ms a canvas step):
- `onepass` removes one of the sampler's three passes over 4.16 GB a forward: about 0.15 ms (2%).
- Top-k removes the probability write and the dense product (about 0.8 ms; 0.06 left for the gather): about 0.95 ms (14%), if accuracy holds.
- `attn512` can save at most about 0.07 ms (1%) if it matches the sliding layers' efficiency; FlashInfer's full layers run at 0.69 of it.

## 40. The formula on agent rounds: prior art for ordering by the uncached prefill (written 2026-10-31, by 20:53; user: "甚至agent也能按照目前的scheduler排session顺序你能懂吗？因为目前的scheduler也很在乎prefill了"; dev_guide §10.254)

What exists, from the entries above:

| system | what orders the waiting calls | the session | where |
|---|---|---|---|
| SGLang `lpm` / `dfs-weight` | the longest prefix matched in the radix cache first (a length, no time and no decode term) | not modelled | §3 table, [`schedule_policy.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_policy.py) |
| Continuum ([arXiv 2511.02230](https://arxiv.org/abs/2511.02230), [code](https://github.com/Hanchenli/vllm-continuum)) | program-level FCFS (the session's start) | pins the session's KV during a tool call (time-to-live) | §23, table above |
| Autellix ([arXiv 2502.13965](https://arxiv.org/abs/2502.13965)) | PLAS: the program's attained service | the program | table above |
| vLLM | FCFS or a client priority | not modelled | §3 table |

**What ours does and what is new.**
- FlowServe's agents run the same priority as every workload: the prefill of the uncached prompt tokens, priced in time (a·n + b·n·(p + n/2)/1000 ms, in forwards of δ), plus w times the decode estimate of the three stages. There is no session rule.
- A round arrives as its session's previous round ends. Its history is then in the device cache, so it is priced by its new tokens, and the running session continues. The session order thus follows from pricing the cache, not from a program identifier.
- Against `lpm`: ours prices the work left (prefill time plus decode), not the matched length, and it weighs decode by the rows' contention. Against Continuum and Autellix: no session id and no program state, and the same formula serves single requests.
- Not found elsewhere: a dLLM server that orders agent calls by this priced uncached prefill plus a per-call decode estimate.
- **Limit (measured on CPU, dev_guide §10.254):** the prefix mirror sees device pages only. A history that the host tier holds is priced as uncached, although loading it is a copy.
- JA1 tests the account: FS against Continuum and PLAS, rule (b3).

## 41. DWISE (arXiv 2610.39852, 2026-10-29): the closest concurrent work (read 2026-10-31, by 22:50; user: "这篇文章是不是跟我的设计很像")

**Paper:** "DWISE: Denoising Workload-Informed Scheduling Engine", by Lie Li, Wen Li, Junxiao Shen, Jindong Gu and Guosheng Hu (Bristol / Oxford), [arXiv 2610.39852](https://arxiv.org/abs/2610.39852). It is 17 pages, code "will be released". It is a scheduler patched into SGLang 0.5.20's dLLM path, evaluated on a GH200.

**What it does:**
1. **Remaining work in one unit:** R_i = P_i + r̂_i, the unprocessed prefill blocks plus the estimated denoising rounds; preemptive SRPT with the round (one forward pass) as its quantum.
2. **Two estimates:**
   - At admission, LightGBM on three prompt features (words, newlines, tokens).
   - After the first denoising round, a trained survival MLP (1.79M parameters, three seeds) on the mean-pooled final-layer hidden rows, mapped to rounds by isotonic calibration.
   - It refines once; refining per block, per 4 rounds or per round raises the mean latency (preemptions 0.34 → 1.14 per request).
3. **Mixed-phase batching:** prefill and denoising blocks share each round, with no prefill priority.
4. **Preemption keeps the KV and the partially denoised block** ("resumes without recomputation").
5. **Residency separate from execution:**
   - at most kB residents (k = 8, B = 128 → 1,024);
   - admission needs the worst-case KV of all residents to fit (no overcommit, no deadlock).
6. **Results:**
   - Models: LLaDA2.0 / 2.1 / 2.2-mini, SDAR-8B, DiffusionGemma.
   - Arrivals: bursts of 4,096 at t = 0, or half at t = 0 plus Poisson above SGLang's rate.
   - Output budget 256 tokens, bf16.
   - Baselines: SGLang prefill-first FCFS, MLFQ, SSJF, S3, LTR, TRAIL.
   - Gains: 5.4× mean latency on average (up to 14.9×), throughput up to 2.2×. The ablation on LLaDA2.1: mixed-phase batching alone 2.35×; ranking by P_i 8.15×; + admission estimate 10.33×; + refinement 11.06×; Oracle 13.10×.
   - Hidden state after the first round: Spearman 0.868 against 0.740 for prompt features (LLaDA2.1-mini); within category 0.64 against 0.16.
   - It does not cite DWS; it cites Sangam, dLLM-Serve and TeDiServe.

**Overlap with FlowServe** (the same ideas, built independently: our mask-vector stage ran on the GPU by 2026-10-13, job 3595039; R = 1,024 by 2026-10-21):
- Ordering by remaining work with prefill and decode on one scale (our q_r = c(r)/δ + w·d̂_r).
- The first denoising forward pass refines the estimate (our stage 2, the mask vector).
- Prefill and decode share a forward pass (our decode with prefill; virtual rows).
- Preemption keeping the KV and the partial block, with no recomputation (our title's intra-block preemptive scheduling).
- R = kB = 1,024 residents over B = 128 rows (our R and B_f).
- Re-ranking every forward pass (ours every T = 2).
- The same LLaDA2.x-mini and DiffusionGemma models, and the same MLFQ / S3 / LTR / TRAIL family of baselines.

**What differs (FlowServe's claims to keep):**

| | DWISE | FlowServe |
|---|---|---|
| estimator | trained: LightGBM on 3 prompt features + a survival MLP on final-layer states; refined once | train-free kNN retrieval on the serving model's own vectors (prompt vector with the length direction removed, the mask vector of an intermediate layer) + block-boundary statistics blended with calibrated α_b |
| priority | unit count P_i + r̂_i | time-priced: prefill of the uncached tokens a·n + b·n(p + n/2) (prefix cache), decode priced by context, weighted by the row contention w (load) |
| engine | SGLang unchanged ("model, denoising kernels, KV memory manager, and CUDA-graph path stay unchanged"); round loop on the host | block-native runtime (any mix of prefill / denoise / commit rows in one pass, block transitions on the GPU, plans of T), fused decision step producing the statistics, FP8 KV / W4A4 / split-KV; beats SGLang 1.47× at equal numerics under FCFS |
| memory | worst-case KV reservation per resident | admission by what residents hold + retraction by priority to a host tier; prefix cache; agents |
| workloads | synthetic bursts of 4,096 at t = 0, burst + Poisson above capacity; 256-token outputs | real arrival traces (BurstGPT, Azure), load sweep across capacity, mixed long context / long output, agent sessions; 2,048-token caps |
| reference | SGLang's prefill-first scheduler (the 5.4× includes mixed batching) | FCFS on the same engine (scheduling alone), and the engines against SGLang / vLLM separately |
| tail | none (p99 falls with throughput) | the optional work-adaptive γ-Boost guard |

**Points of disagreement to address:**
- **Per-block refinement:** DWISE finds that refining more often adds preemptions and hurts. Our stage 3 refines at block boundaries with a blend that keeps the prior's weight (α_1 = 0.05), so churn is small. Our ladder shows + blend passing only at 1.1–1.3 C; JX1 / J2's ladder under the formula will tell.
- **Final layer vs intermediate:** DWISE uses the final layer; our sweep picks layers 11–13 of 20 (τ peaks there, declines toward the last layer).

**Consequences for the paper:**
- Cite DWISE in Related Work and add it to Table 1 (estimate at arrival ✓, refined while decoding ✓ once, prefill with decode ✓, preempt w/o recompute ✓, block-native runtime ✗, kernel co-design ✗, host tier / agents ✗).
- Avoid "first" claims on remaining-work ordering, first-pass refinement or preemption without recomputation. Position FlowServe by the block-native engine, train-free three-stage estimation, the time-, cache- and load-priced priority, memory for large resident sets and agents, and the realistic workloads.
- A DWISE-style baseline on our engine (rank by prefill blocks + rounds; a trained prompt predictor + one refinement) would answer the reviewer's obvious question. That is the user's call.
- **Decision (2026-10-31 23:05, user: "不需要管他，毕竟是同时期文章，dwise连dws都没引用"):** DWISE is treated as concurrent work. The paper is not changed for it: no citation, no Table 1 column, no DWISE-style baseline. Do not raise it again unless the user asks.
