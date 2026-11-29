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
| Continuum, [vllm-continuum](https://github.com/Hanchenli/vllm-continuum) (commit `316a587`, 2026-03-19; clone `survey/vllm_continuum`) | The request carries `job_id` (and `is_last_step`, `this_func_call`, `last_func_call`) as extra fields of the OpenAI request (`vllm/entrypoints/openai/protocol.py`). `ContinuumRequestQueue` (`vllm/v1/core/sched/request_queue.py`) records each job's first entry time and pops the waiting request whose job entered first, pinned jobs first. The preemption victim (`Scheduler.pop_running_request_based_on_last_step`, `vllm/v1/core/sched/scheduler.py`) is the running request whose job entered last, among those not at their job's last step. TTL: argmax over the recorded durations of the tool (an empirical CDF per tool name) of P(the tool returns within τ) × (cache-miss + out-of-order cost) − memory × τ (paper, arXiv 2511.02230). `--scheduling-policy continuum`. Pins under memory pressure (`Scheduler.schedule`, read on 2026-11-09): a running request that cannot grow preempts the running request whose job entered last, and only when at most one request runs does `pop_running_request_based_on_last_step` release a pin instead, the one with the latest end time; a waiting request that cannot be placed releases a pin only when nothing runs. So a pin is hard except as the last resort. | Job-level FCFS as `--policy-session fcfs`; its victim as retraction by priority (the session served last); the session from the request id the replay client already sends (`<session>/r<k>`), not a new request field. `is_last_step` comes from the client in Continuum; we estimate it (AUC 0.985 offline, dev_guide 10.94). No TTL: the replay has no tool time. |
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

## 42. Diffusion-Gemma's sliding-window layers on our SM120 FA4 (survey and design 2026-11-01, written by 19:39; user: "那先实现gemma的SM120 FA4吧，然后把plan合并"; working copy `/scratch/11683/mwang26/fluxsched/repo`, branch `unified` = `src_q89`'s code)

Diffusion-Gemma has 30 layers: 25 sliding-window layers (head_dim 256, 16 query and 8 KV heads, window 1,024) and 5 full-attention layers (head_dim 512, 2 KV heads). Today every layer runs FlashInfer; outside the decode graphs the full layers run our attn512 kernel (Section 39.7).

### 42.1 What exists

- **Upstream FluxServe**, branch `dev/diffusion-gemma-fa4` ([compare](https://github.com/FLX-OSS/FluxServe/compare/main...dev/diffusion-gemma-fa4); [5af7c36](https://github.com/FLX-OSS/FluxServe/commit/5af7c366775d6c2f063f8dcd1eb905b556e958bb), 2026-10-26; [1f0d563](https://github.com/FLX-OSS/FluxServe/commit/1f0d563ecbb40a680dd42810a7679760cf9acc1d), 2026-10-28). It is not on main, whose Gemma guide still says "Diffusion-Gemma currently only supports Flashinfer backend".
  - Sliding layers: one paged varlen FA4 call per layer ([attention L480-512](https://github.com/FLX-OSS/FluxServe/blob/1f0d563ecbb40a680dd42810a7679760cf9acc1d/python/fluxserve/backend/layers/attention/diffusion_gemma_flashinfer.py#L480-L512)) with a BF16 cache, 128-token pages, scale 1 and GQA in the kernel.
  - Two window modes ([window L55-101](https://github.com/FLX-OSS/FluxServe/blob/1f0d563ecbb40a680dd42810a7679760cf9acc1d/python/fluxserve/backend/layers/attention/diffusion_gemma_window.py#L55-L101)). `per_query` (the default) is |q − k| < W. `per_row` lets every canvas row see the last W − 1 cached tokens plus the canvas, the Hugging Face reference's reading. The two differ once the prefix reaches 769 tokens.
  - Full layers as FA4 MLA ([attention L443-478](https://github.com/FLX-OSS/FluxServe/blob/1f0d563ecbb40a680dd42810a7679760cf9acc1d/python/fluxserve/backend/layers/attention/diffusion_gemma_flashinfer.py#L443-L478)). These layers have no `v_proj`: V = v_norm(u) and K = RoPE(k_norm(u)). With k_norm's weight one scalar c, K = c·RoPE(V), and RoPE turns 128 of the 512 dims, so 128 dims of K are cached next to V: 640 values per token and KV head instead of 1,024. Our checkpoint meets the condition (k_norm scalars 0.0601–0.0635 on layers 5, 11, 17, 23 and 29).
  - SM100/SM110 only: the head_dim-256 2-CTA kernel with 128-token TMA pages and the MLA kernel. The runner refuses other compute capabilities ([fa4.py L147](https://github.com/FLX-OSS/FluxServe/blob/1f0d563ecbb40a680dd42810a7679760cf9acc1d/python/fluxserve/backend/execution/runners/diffusion_gemma/fa4.py#L147)). It serves static batches, with decode graphs for denoising forwards only.
- **flash-attention**, main [4616f51](https://github.com/Dao-AILab/flash-attention/blob/4616f5116d33e3ba3cbb71d582caffcfcb49649c/flash_attn/cute/flash_fwd_sm120.py#L22-L61) (2026-10-30). On SM120 it runs the SM80-derived `mma.sync` forward. At head_dim 256 its 128×64 tile needs 131,072 B of shared memory against a limit of 101,376 ([config L553-556](https://github.com/Dao-AILab/flash-attention/blob/4616f5116d33e3ba3cbb71d582caffcfcb49649c/flash_attn/cute/config.py#L553-L556)). Paged KV is rejected, and FP8 is SM100-only.
  - Open PRs: [#2980](https://github.com/Dao-AILab/flash-attention/pull/2980) (E4M3 forward with paged KV and SplitKV, head dims up to 256; its author qualified rows with a 1,024 window; **our overlay `fa4_overlay/sm120_fp8` is its head 4be17b0**); [#3060](https://github.com/Dao-AILab/flash-attention/pull/3060) (BF16 paged KV on SM120, head_dim 256 at 64×64; mergeable); [#2954](https://github.com/Dao-AILab/flash-attention/pull/2954) (skips KV blocks left of a window); [#2998](https://github.com/Dao-AILab/flash-attention/pull/2998); [#2348](https://github.com/Dao-AILab/flash-attention/pull/2348); [#2336](https://github.com/Dao-AILab/flash-attention/pull/2336).
  - Issues: [#2653](https://github.com/Dao-AILab/flash-attention/issues/2653) (Python-int windows rejected on SM80/SM12x with older DSLs) and [#3084](https://github.com/Dao-AILab/flash-attention/issues/3084) ((-1, 0) read as local, so pass None for an unbounded side). No PR adds head_dim 512 on SM120 ([#2427](https://github.com/Dao-AILab/flash-attention/issues/2427)).
- **vLLM 0.32.0** on SM120 runs both layer types on TRITON_ATTN: its FA4 takes compute capability 9.x–11.x only, and it refuses FlashInfer for DiffusionGemma (our job 3664088's log). Its window is `per_query`.
- **SGLang** ([d9ce511](https://github.com/sgl-project/sglang/blob/d9ce511646afbdc951cf067b3daaf0fd88952718/python/sglang/kernels/ops/attention/fa4_sm120/flash_fwd.py#L401-L560)) has a BF16-only FA4 SM120 fork: head_dim-256 tiles, paged KV through a DMA warp, and a masked loop for windows.
- **Ours.**
  - `sm120_fp8` runs E4M3 Q, K and V with BF16 output: head dims up to 256, one stage, 64×64 tiles, causal or local windows, SplitKV. Paged calls take tile_n 128 (88 KB), and pages may have any size (per-row page lookups, no TMA).
  - Our engine blocks it: `layers/attention/fa4.py` allows head_dim ≤ 128 on SM120 and passes no window.
  - KT2 checked the overlay only at head_dim 128, page 64, no window.

### 42.2 What it buys (estimate)

PF3 measured the sliding layers' FlashInfer kernel at about 0.41 of 7.03 ms per canvas step, and the native masks (Section 39.6) have since cut 15–19% of it. A kernel 1.5× faster would therefore save about 1–2% of a step.

The value is that every model's main attention layers run on one backend, our FA4. The five 512-dim layers keep attn512 and FlashInfer, because no SM120 FA4 kernel takes head_dim 512.

### 42.3 Design (the FP8 cache Gemma already runs)

1. **`layers/attention/fa4.py`.** Allow head_dim ≤ 256 on SM120 for an E4M3 cache. Add an optional window, passed to the single call and to both calls of `_mixed_causal`, with unbounded sides as None.
2. **`layers/attention/diffusion_gemma_flashinfer.py`.** Add `--gemma-sliding-attention fa4` (default `flashinfer`). The Gemma runner stays FlashInfer's: the launcher's `--attention-backend fa4` checks mean LLaDA or Nemotron in a dozen places.
   - A sliding layer's attention goes to FA4. The query is cast to E4M3 at scale 1 (the cache's format), and the pages are used as they are (a page is a 256-token canvas).
   - One FA4 view of a forward's metadata is shared by its 25 layers: a page table [rows, pages] (int32, from `kv_indices`), the KV lengths, and a causal flag per row.
   - A denoising row is non-causal with window (W − 1, W − 1); a prefill or committing row is causal with window (W − 1, 0). Both equal the custom mask's |q − k| < W when a row's queries end at its keys and q_len ≤ W, the condition of the native masks. Other forwards fall back to FlashInfer.
   - Mixed forwards make the two calls of `_mixed_causal`.
3. **Decode graphs.** The denoise graphs capture the FA4 call with a static page table and static lengths, which the graph runner copies in place at replay.
4. **Start-up probes** compile FA4's variants: causal and non-causal, windowed, paged FP8.
5. **Accuracy gate.** FA4's FP8 path also casts Q and P to E4M3, which FlashInfer does not (its Q stays BF16). GSM8K on the 1,219 questions must stay within 0.02 of BF16 (0.934) and be compared with the current 0.954. Texts are not expected to match FlashInfer's bitwise.
6. **GPU checks.** First the kernel against FlashInfer at head_dim 256, 16/8 heads, 256 queries, 256-token pages, window 1,023 and mixed rows. Then the engine's GSM8K and capacity90 against C 5.899.

### 42.4 Not now

- The `per_row` window (the Hugging Face reference's reading): our serving and vLLM both use `per_query`.
- K = c·RoPE(V) in attn512. It cuts K loads from 512 to 128 dims and a page from 28.8 to 27.9 MB, but needs attn512 inside the decode graphs.
- Storing K/c with softmax scale c. This is exact, and it moves K (c ≈ 0.12 on the sliding layers, 0.06 on the full ones) away from E4M3's smallest normal. It changes the numerics, so it needs its own GSM8K check.

### 42.5 Status (2026-11-01, by 20:02)

- Built in commit 1c18bb7 (with f32815c's start-up line naming the sliding layers' kernel), as designed in 42.3. The CPU tests are `test_diffusion_gemma_fa4_sliding.py` (13): FA4 is a fake computing its paged varlen contract in fp32, and the custom mask is the reference. The related files pass too (301 tests).
- GF1 (`m8/gfa4/submit_gf1.sh`, reader `gf1_read.py`) checks the kernel (`m8/gfa4/gemma_fa4_check.py`: an FP32 reference, FlashInfer, per-call times) and the engine. The engine check covers GSM8K, capacity ABBA on one GPU, and texts one at a time, FI against FA.
- chain73 queues GF1 first, after MN1. MG1 and J6g take its verdict.

### 42.6 Windows from their first block (2026-11-01, by 20:55; found while answering the user: "如果gemma的fa4测试成功，则之后Gemma也按fa4来，这样的话也能用上spitkv和其他相关内容了对吧")

- **The problem.** In the FP8 overlay's forward (`fa4_overlay/sm120_fp8/flash_attn/cute/flash_fwd.py:1016`), an unsplit call starts its KV loop at block 0 (`n_block_min_load = n_block_min if is_split_kv else 0`). With a local window, the blocks left of the window are walked and masked out (the mask carries `mask_local` in every iteration, so the output is right). Only the split path starts at the window's first block.
- **The cost.** On the short workload, contexts stay within the window plus a canvas, so nothing is lost. At the mix's 31K prefixes, a sliding layer's denoising or causal rows would walk about 25× the blocks they need.
- **The fix.** flash-attention [#2954](https://github.com/Dao-AILab/flash-attention/pull/2954) (open, mergeable; "Skip KV blocks left of the window") changes the same loop bound upstream in one line. `fa4_overlay/sm120_fp8_w` is `sm120_fp8` with `n_block_min_load = n_block_min if is_split_kv or is_local else 0`, and its `SOURCE.txt` says so.
  - Only `GFA4=1` lanes take it (`m8/fused/inside_ov9.sh`, first on PYTHONPATH); LLaDA and Nemotron make no local calls and keep `sm120_fp8`.
  - The FA4 compile cache is in-process (`FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED` unset), so the change compiles fresh.
- **The check.** GF1's kernel check now runs on `sm120_fp8_w`. Its 31K-prefix case checks the result against the FP32 reference, and its per-call times include 31,488-token prefixes. The added rule (e4) adopts FA4 only if those calls take at most 1.1× FlashInfer's.
- **SplitKV for Gemma.** It buys little: the window caps a sliding layer's keys at about 1,300, and the long contexts' attention sits in the five 512-dim layers, which FA4 does not cover on SM120. Splitting those layers, and the K = c·RoPE(V) identity (42.4), belong to attn512.

## 43. One plan loop for every model family (survey and design 2026-11-01, written by 20:07; user: "plan loop能合并成一份供三类模型一起用吗？", "底层runner分开，上层的plan合并", "开始合并吧"; working copy `/scratch/11683/mwang26/fluxsched/repo`, branch `unified`)

Plans of T forwards (Section 13) exist three times: LLaDA's `runners/llada/plan_decode.py` (`run_decode_plan`), Nemotron's `_plan_decode_fixed` in `runners/nemotron/fa4.py`, and Diffusion-Gemma's `_serving_decode_fixed` in `runners/diffusion_gemma/serving.py`. Engine features reach only the copy they were written in.
- The overlap hook (Section 37) and the pinned copy of the first forward's vectors (Section 37.5) exist only in LLaDA's copy.
- Nemotron reads the host once per denoising row and forward (`bool(has_masks(...))`, `bool(eos_is_terminal(...))`, and the masked assignment inside `decoder.step`), and twice per committing row. That is up to about 130 waits a forward at B_f 64.
- Gemma reads once per acceptance-history group and once per committing row.

### 43.1 What others built

- **vLLM model runner v2** (vLLM 0.32.0, `vllm/v1/worker/gpu/model_runner.py` with `model_states/`; local copy `pyenv/vllm_0320`). One runner loop serves every model. A model plugs in through a `ModelState`: `add_request` / `remove_request`, `prepare_inputs` / `prepare_inputs_embeds`, `prepare_attn`, `postprocess_state`, and a custom sampler. DiffusionGemma is such a state (`model_executor/models/diffusion_gemma.py`: `DiffusionGemmaModelState`, with its sampler class providing `__call__`): the canvas, self-conditioning and acceptance live in the model's state, the loop is shared.
- **SGLang's dLLM path** ([#40756](https://github.com/sgl-project/sglang/pull/40756), Section 37.1). One scheduler and overlap loop; the decoding rule is a pluggable algorithm (`dllm/algorithm/base.py`, `low_confidence.py`) whose `step()` returns the rows' done flags as a device tensor, so the loop reads the host once.

### 43.2 Design

- **Engine layer, shared** (`backend/execution/plan_loop.py`, `run_plan`):
  - the decode rows of a plan;
  - the paused blocks (a request's `partial_block_forwards`);
  - the loop of at most T forwards with the overlap hook after each launch;
  - one host read per forward;
  - the first forward's mask vectors copied through pinned memory and read at the plan's end;
  - a finished block's bookkeeping (EOS, token limit, the pages that cover the next block, lookahead reserve);
  - the results.
- **Model layer, per family** (a `PlanModel` next to each runner): its block's start, how a new block begins (LLaDA masks; Nemotron masks after the seed token sampled at the previous commit; Gemma a canvas of noise from the request's generator), the forward (attention metadata, graphs, mixed causal rows), the decision step and its flags as a device tensor, the commit, and its statistics. LLaDA's commit is fused into the next block's first step; Nemotron and Gemma commit in a forward of their own, so their rows pass through a commit phase.
- The models' numerics stay as they are; what changes is how often the host waits.
  - Nemotron's step runs batched over the rows of one sampling (temperature 0 rows together; a row with its own generator keeps its own call) and writes with `torch.where` instead of a boolean-mask assignment.
  - Its next seed and the committed tokens of a forward's committing rows come back in the forward's one read.
  - Gemma's history groups and committing rows are read together.
- **Acceptance.** Each family's runtime suite passes, and texts one at a time match the current code's on the GPU (30 short and 40 long prompts, LLaDA2.0-mini, Nemotron, Diffusion-Gemma). Capacity is measured on one GPU against the current code (a GPU job after GF1).

### 43.3 Status (2026-11-01, by 20:42)

- Built in commit fa25381.
  - `execution/plan_loop.py` (`run_plan`, `PlanRow`) holds the shared part.
  - `LLaDAPlanModel` lives in `runners/llada/plan_decode.py`. `--decode-device-loop` keeps its own path; it was not adopted (KT4).
  - `runners/nemotron/plan.py` and `runners/diffusion_gemma/plan.py` hold the other two families.
  - The three old entry points (`run_decode_plan`, `_plan_decode_fixed`, `_serving_decode_fixed`) now call `run_plan`.
- The families' suites pass unchanged: LLaDA's plan files 415, Nemotron 170, Gemma 85. New tests:
  - `test_plan_loop.py` (7): the loop on a fake model, with one host read and one hook call a forward, EOS, the token limit, rows leaving without pages, paused blocks, vectors, and row order.
  - A hook test each for Nemotron and Gemma. Nemotron's also checks that its plans never call the per-row `decoder.step`, and that the batched `has_masks` runs at most once a forward.
- The runtime suite: 98 files, 1,601 passed, 0 failed. Two Nemotron graph files fail at import (a circular import, the same on `src_q89`).
- PM1 (`m8/pm/submit_pm1.sh`, reader `pm1_read.py`) checks fa25381 on the GPU against each family's previous code. The rules are written in its header: Nemotron's texts equal, the W4A4 families' texts as reproducible as a same-code repeat, capacity at least 0.98×.
  - chain74 queues PM1 after GF1.
  - MG1, J6n and J6g take their code from PM1's verdict (`m8/pm/pm1_verdict.sh`).

## 44. Diffusion-Gemma's KV: the full layers' K from V, split-KV in attn512, and the sliding layers' window (survey and design 2026-11-01, written by 21:08; user: "把这两件事都做了：给 attn512 加 split-KV，并利用 K = c·RoPE(V) 这个关系，让那 5 层全注意力层读 K 的量降到 1/4；25 层滑窗层只需要最近 1,024 个位置的 KV，长请求可以丢掉更早的页，KV 占用能降一个数量级，混合负载就能多放请求")

### 44.1 What exists

- **K from V.**
  - Upstream FluxServe's `dev/diffusion-gemma-fa4` (Section 42.1) runs the full layers as FA4 MLA. It caches RoPE(V) on the 128 rotated dims next to V and scores with `qv` (q with those dims zeroed) against V, scale c. The kernel is SM100-only, and it checks that every k_norm weight is equal.
  - vLLM 0.32.0's Gemma 4 loads the K weights into both the K and the V slots of `attention_k_eq_v` layers (`model_executor/models/gemma4.py:90-118`), so it caches both.
  - Our checkpoint meets the condition (Section 42.1). In our model, `k_norm` and `v_norm` are the same RMSNorm (`config.rms_norm_eps`), one with weight c and one without (`models/diffusion_gemma.py:237-239`). So K = RoPE(c·v̂) = c·RoPE(v̂), and RoPE turns only the pairs (0..63, 256..319).
- **Split-KV.** This is flash-decoding: the key range is split across programs that write partial outputs and log-sum-exps, and a second kernel combines them. FA2/FA3/FA4 do it with `num_splits`, FlashInfer with its split-KV scheduler (our Gemma graphs plan it off: `disable_split_kv=True`), and vLLM's Triton unified attention with its segments.
- **The sliding layers' window.**
  - vLLM V1's hybrid KV cache manager gives each attention type its own block table over one block pool. `SlidingWindowManager.remove_skipped_blocks` frees the blocks wholly left of the window and puts the null block in their place (`v1/core/single_type_kv_cache_manager.py:672-720, 933-`).
  - SGLang has a separate pool for its SWA layers (`SWAKVPool`), and TensorRT-LLM a cyclic KV cache.

### 44.2 Design A: the full layers' K and split-KV (attn512)

- **Cache.** In a full layer, K is [pages, page, 2, 128] in E4M3: RoPE(v̂) on the rotated pairs (dims 0..63 and 256..319 laid out as 0..127), with no c. V stays [pages, page, 2, 512].
  - The fused Q/K/V kernel writes it (`_qkv_prep_kernel`, a K-from-V mode: the K head normalised without the weight, rotated, and its rotated pairs stored).
  - A layer with an unequal k_norm weight keeps the full K.
- **Kernel** (`attn512`, K-from-V variant). A key tile is assembled in registers from k_R (the rotated dims of each half) and the V tile (every other dim: K / c = RoPE(v̂) is v̂ there), and the score is full K's two 256-dim products; the V tiles serve the PV product too. K loads go from 512 to 128 dims a key, c goes into the scale, and the online softmax is unchanged. (The first version scored q_R·k_R + q_{¬R}·V_{¬R} as three products, 25% more score work; Section 44.4.)
- **Split-KV.** A third grid dimension S splits a row's key range. Each split writes fp32 partial outputs with their max and sum, and a combine kernel merges them.
  - S = 1 when the tiles times KV heads fill the GPU twice over; otherwise S = min(8, ⌈2·SMs / programs⌉).
  - In a decode graph, S is fixed by the bucket, and the workspace is static.
- **Graphs.** The full layers run attn512 inside the denoise graphs too (today they fall back to FlashInfer there), with the forward's tiles, KV lengths and causal flags as static tensors refreshed at replay. With K from V, FlashInfer can no longer read these layers.

### 44.3 Design B: the sliding layers keep only their window

- **Two pools.**
  - The native scheduler's pages hold the 5 full layers only: 2.6 MB a 256-token page at FP8, or 1.6 MB with K from V, against 28.8 MB for all 30 layers today.
  - The 25 sliding layers get a pool of their own (26.2 MB a page) and a page table per sequence that maps a logical page to a physical one, or to the dummy page.
- **Eviction.** Before each forward, a row's sliding pages are made to cover its window. Its queries start at q₀, so the window starts at q₀ − 1,023; pages wholly left of that are freed and their entries point to the dummy page. A row's positions only grow, so a freed page is never needed again.
  - A slot that loses its request frees both pools' pages.
  - Recompute preemption rebuilds the window with the prefill.
- **Metadata.** The forward's metadata carries a second page index for the sliding layers (the same `kv_indptr` and lengths). Every sliding path reads it: the FA4 view, FlashInfer's own modes and custom mask, the decode graphs' FlashInfer state, and the fused and unfused appends. The full layers keep the scheduler's.
  - Keys left of the window are never read: FA4 starts at the window's first block (Section 42.6), and FlashInfer masks them (the dummy page holds finite values).
- **Sizing.** A row's window and canvas cover at most 6 sliding pages. The pool holds R × 6 pages plus the step budget's prefill chunk (8,192 + 1,023 tokens, 38 pages): 808 pages, 21.2 GB at R 128. So the pool never runs short, and the scheduler's admission stays the full pool's.
  - The full pool takes the rest of today's 31.3 GB: about 6,200 pages with K from V, about 1.6M tokens against 278K today.
  - A 31K-token request then takes about 0.36 GB instead of 3.6 GB.
- **The host tier** (user, 2026-11-01: "要支持 host tier").
  - The scheduler's host tier keeps working on its own pages, now only the full layers' (1.6–2.6 MB a page).
  - The sliding pages belong to a request, not to its slot. A retracted request that loses its slot keeps its window on the device while the sliding pool has room.
  - When the pool runs short, the window of the request used longest ago that is not in the forward goes to a host area of sliding pages (`--gemma-window-host-pages`), and its device pages are freed.
  - A request whose window is on the host gets device pages and its window back before its next forward, on the cache's copy stream, as the full pages come back.
  - Recompute preemption frees both; the prefill rebuilds them.
- **Checks.** CPU tests: the eviction's page sets, metadata against a full-table reference, the K-from-V kernel against full K under Triton's interpreter, and split against unsplit. On the GPU (a job after PM1): kernel times, texts one at a time and GSM8K against the current engine, capacity on the short workload, and long prompts.

### 44.4 As built (repo commits 3ee113e, 3d38020, c0d6447, 04529c7; 2026-11-01, CPU-tested)

- **K from V** (`--gemma-full-k-from-v`, lane `GKV=1`).
  - The runner takes a full layer only if its k_norm weight is one value c and its RoPE turns exactly the first 64 pairs; it logs the layers taken and their c. The others keep full K.
  - The cache's geometry carries the K width (`key_head_dim` 128); the fused Q/K/V kernel writes RoPE(v̂) on the pairs from the v̂ it stores; the unfused path writes k_R = K_R / c by a scatter.
  - These layers run attn512 in every forward. A decode graph's metadata carries a static attn512 plan (the bucket's tiles, causal flags, splits and their workspace), whose KV lengths are refreshed at replay.
  - **The key tile is assembled (c0d6447).** A Gemma canvas puts 256 queries × 8 heads of a group on every key, so the full layers' attention is bound by its products, not its reads (about 4,000 FLOP a byte against a ridge of a few hundred). The first version's three products cost about 12% of the attention; the assembled tile costs what full K's does while K's reads stay a quarter.
  - **Split-KV** in attn512: eager forwards split from 2,048 keys when the tiles × KV heads do not fill the GPU twice over; a graph bucket's split is fixed by its rows (at 188 SMs, buckets of 1, 2 and 4 canvases split 6, 3 and 2 ways, each with a workspace of 50–67 MB).
  - The memory: a full-layer token takes 1,280 bytes instead of 2,048 at FP8.
- **Window pages** (`--gemma-window-kv`, lane `GWIN=1`; needs `--gemma-paged-kv`).
  - The cache keeps the sliding layers' tensors in a pool of `window_pages` pages and a dummy page; a request holds {logical page: page}. A forward's metadata carries a second view for the sliding layers (`sliding`, the same rows and tensors over the window pages), and every sliding path reads it through `for_layer`: the FA4 view, FlashInfer's own modes and custom mask, the decode graphs' FlashInfer state and static FA4 view, and both appends.
  - A forward gives back each row's pages wholly left of its window, takes the pages it writes, and raises if a page it needs on the left was never kept. A prefill chunk's pages left of the next window go back after its forward.
  - A request's window goes when it finishes, fails or is recomputed, and stays when its slot goes to another (take_slot under the host tier).
  - **Host tier.** When the pool is short, the window of the request used longest ago that is not in the forward (requests without a slot first) goes to the window pool's host pages and comes back before its next forward, on the cache's copy stream. The scheduler's host pages hold the full layers only (`_HostArea` per layer set). With the memory admission no request loses its slot while one is retracted, so the window host pages are a safety net there.
  - **Sizes.** The pool defaults to every slot's window and canvas (⌈(W − 1 + canvas) / page⌉ + 1 = 6 pages) plus a step's prefill chunks (the step budget in pages): 128 × 6 + 32 = 800 pages, 21.0 GB at FP8. `--gemma-kv-budget-pages 1088` sizes the scheduler's pages to the memory of 1,088 plain pages after the window pool: 6,349 pages of the full layers with K from V (1.63M tokens, against 278K today). The window host pages default to the pool's 800 with `--kv-host-pages` (21 GB pinned; the nodes have 370 GB).
  - A log line once a minute reports the pool's use, its peak, and the pages moved out and back.
  - **Host cost (04529c7).** The bookkeeping cost about 77 µs a forward of 32 rows on the login node, on the host's path between a plan's forwards (about 1.3% of a 6 ms forward). A request's version now moves whenever its device pages do, and a row whose start, length and version are its last forward's (a canvas's denoising steps) reuses its ids: 15 µs.
- **Tests (CPU):** `test_attn512_kfromv.py` (11, Triton's interpreter: K from V and splits against full K), `test_gemma_k_from_v.py` (6: the fused write, attention against full K, the graph plan, the runner's check, the page unit), `test_gemma_window_kv.py` (23: the page sets; a reference attention over window pages equal to a one-pool cache forward after forward; host round trips; sizes; end to end with the stand-in model reading every window position against the full pages, under recompute preemption, the host tier, chunked prompts, graph padding, and windows of requests without a slot through the host). The Gemma, host-tier, preemption, plan-loop and FA4 suites pass unchanged.
- **The interpreter's E4M3 conversion is wrong** (found 2026-11-01): it rounds ties away from zero, flushes subnormals and drops a carry into the exponent (−1.97 → −1.0), in the code path that writes V today too. CPU tests of FP8 writes use BF16; the GPU uses the hardware conversion.

### 44.5 GW1, the GPU check (`m8/gemma_engine/submit_gw1.sh`, 01:56:00; chain75 after GF1 and PM1)

- One commit (c511867: 04529c7 + Section 45's decode graphs + Section 47's masked head for Nemotron + Section 48's trace), two arms on GF1's engine: C as served (`NUMPAGES=1088`, buckets 1, 2, 4, 8, 16, 32) and N (`GKV=1 GWIN=1 KVBUDGET=1088`, buckets of every row count, `CAPBS=1,...,32`). GPU 1 also runs Nemotron with buckets of every row count (Section 45) and the masked head (Section 47), its own decision.
  - GPU 0: capacity ABBA (C, N, N, C), the first two with GSM8K.
  - GPU 1: the kernel check `m8/gemma_engine/gemma_kv_check.py --bench`: K from V against full K, split against unsplit, window pages against one pool on every sliding backend with the dummy page at 448, the fused write, host round trips; per-call times at key tiles of 32 and 64. Then texts one at a time (30 short, 40 long) under C and N, and the host tier on N (64 of `mix_stress` on 160 scheduler pages, `KVHOST=1100`, the memory admission).
- Rules in the script's header: (g0) runs and log lines, (k) the check, (t1) K from V at most 1.05 × full K at 8 rows over 31K, (e1) GSM8K, (e2) capacity ≥ 0.98×, (e4) 40/40 long prompts, (e5) the host tier completes with retractions. Its reader writes `GW1_VERDICT` and, on adoption, `m8/gemma_engine/READY` ("04529c7 GKV=1 GWIN=1 KVBUDGET=1088" + GF1's variable), from which MG1 and J6g take their code and variables.
- The check's CPU smoke run (`--cpu`) passes. At c = 0.0883 both layouts are 4.9% from the unquantized reference and 6.3% from each other: two roundings of equal error (full K keeps c·RoPE(v̂) in E4M3, many of its values subnormal).

## 45. Decode graphs at every row count: shared logits buffers (Nemotron, Diffusion-Gemma; 2026-11-01, user: "Nemotron的graph 按 8 行分桶的 padding 浪费解决了")

- **The waste, measured.** A forward of n rows replays the next bucket's graph. From the plan timings (decode plans; exec time per forward fitted against the bucket's rows):
  - Nemotron (J4b, buckets every 8 rows): t = 16.4 + 2.26 · rows ms; padding rows were 4.4% of the rows computed and **3.5% of the decode time**. 33% of its forwards ran 1 row and 19% ran 64.
  - Diffusion-Gemma (J3b, buckets 1, 2, 4, 8, 16, 32): t = 12.5 + 5.08 · rows ms; padding rows 5.8%, **4.7% of the decode time**.
  - LLaDA2.x already captures every 2 rows (at most one padding row).
- **Why the buckets were coarse.** Each graph kept its own logits: Nemotron 8.4 MB a row (32 × 131k BF16), 7.70 GB over J4b's 33 graphs (its final metrics); Gemma 134 MB a row (256 × 262k), 8.4 GB over six buckets, with the GPU's reserved memory at 93.7 of 96 GB in J3b. Gemma's graphs also had private pools and captured lazily (1.2 s in all).
- **The change (commit f05a642).**
  - The graphs of one variant write their rows into one buffer as wide as the largest bucket (`_get_logits(out=...)`: one `torch.mm` into the buffer). A forward's logits are read before the next replay of its variant. Nemotron keeps one buffer per variant (denoise, commit, mixed: 1.6 GB in all); self-speculation's runners keep their own (a draft's logits outlive its verify). Gemma keeps one, with the fused sampler's raw output on one GPU.
  - Nemotron: three warm-up forwards before a variant's first capture, one before each later bucket (192 captures with every row count).
  - Gemma: the graphs share a pool, captured largest first, and every bucket is captured at start-up over rows of the spare sequence, so no capture stalls a measured run.
  - Every row count is then a lane setting: `CAPBS=1,...,64` (Nemotron), `CAPBS=1,...,32` (Gemma).
- **Tests (CPU):** `test_nemotron_graph_buckets.py` (4), `test_diffusion_gemma_graph_buckets.py` (4: the shared head equals the model's; start-up captures every bucket, largest first, uncounted; a serving forward of any row count asks for a graph start-up captured).
- **GPU check:** GW1 (Section 44.5). Gemma's N arm has every row count; rule (e6): 32 graphs, no fallback. Nemotron runs J4b's engine with every row count, GSM8K and capacity in one server; rules (n1) completion, (n2) GSM8K ≥ 0.9121, (n3) 192 graphs, no padded row, graph memory below 3 GB, (n4) capacity90 ≥ 0.95 × 1.056. Its decision goes to `m8/gemma_engine/NEMO_VERDICT`; MN1b and J6n take their code and buckets from it (`nemo_graphs.sh`), MG1 and J6g from `READY`. If GW1 keeps an old engine, those runs wait (Nemotron since 2026-11-02, user: "别又用成旧引擎了"; before, Nemotron fell back to PM1's code with buckets every 8 rows).

## 46. Survey: the scheduler's information and decisions, engine and kernel co-design (2026-11-01; user: "再看看scheduler获取信息以及做决策方面的优化，有无任何更多engine co-design, kernel co-design的方案呢")

The full survey (about 70 works, links, mechanisms, applicability) is `$FS/m8/survey/survey_sched_codesign_20261101.md`; numbers are the authors' own, read from arXiv pages.

- **DWISE** (arXiv 2610.39852, 29 Oct 2026) schedules dLLM requests by remaining work with a prompt predictor and one first-round hidden-state refinement. The user had already read it: concurrent work, no action (2026-11-01: "dwise不用管，这是concurrent的工作，我之前看过了").
- **Information:** a ranking by the Gittins index (or a tail-inflated mean) of the kNN distribution instead of prefill + w·E[decode]; per-block refinement from statistics the runner already reports (EOS probability, top-1 histogram, entropy, top-2 gap) with hysteresis (DWISE found refining more than once raised preemptions); entropy-weighted pooling of the mask vector, an adaptation of EGTP (Xie et al., arXiv 2602.11812: prompt tokens' hidden states at prefill weighted by the softmax of each position's next-token entropy; 29.16% lower MAE than the best baseline on their ForeLen benchmark, autoregressive models; no venue on the paper): for us the first denoising forward's canvas positions weighted by their predictive entropy, untested on dLLMs; a test needs per-position hidden states and entropies at the first forward (the traces keep means only).
- **Decisions:** waste-based retraction (keep, recompute or host tier by bytes × pause), admission by the resident set's predicted future KV peak, γ-Gittins for the P99 section, bucket-aware plan formation (done in part by Section 45).
- **Engine / kernels:** device-resident acceptance with event-driven host reads; a joint two-forward plan with adaptive T; prefix-attention reuse across a block's steps (FlashBlock; approximate); skipping the LM head for settled canvas positions.

## 47. Nemotron: the vocabulary head where the plan's step reads it (2026-11-01; user: "把7做了吧")

- **Why.** Nemotron's decode graphs computed the head over every position of every row (32 × 131k BF16, about 5% of a forward), while a denoising step reads only its masked positions and a commit only its last position (the next seed). LLaDA2.x has had the masked head since dev_guide 10.30; Nemotron did not.
- **The change (commit b1556bb).**
  - With `--decode-head-masked` (lane `HEADMASK=1`, `inside_ov10.sh`; needs plans of T forwards), the graphs end at the final hidden states (one shared buffer per variant), and the plan's step applies the head in one product. That product covers the greedy rows' masked positions, every position of a row with its own generator (it draws over its whole block, as before), and each committing row's last position.
  - A greedy row's masked count comes from the last host read (`left` joins the read's flags; a fresh block is counted once at the plan's start), so `masked_positions` finds the positions on the device without a wait. A device count that is not the host's is refused at the next read.
  - `NemotronThresholdDecoder.select_masked` and `block_stats.step_stats_masked` give what `select` and `step_stats` give on the full logits.
- **Tests (CPU):** `test_nemotron_head_masked.py` (14). The selection and statistics equal the full ones. Plans with the masked head decode, launch and report statistics as with the full head, greedy and sampled rows together, and the head ran on fewer rows. A wrong count is refused.
- **Expected effect.** About half of a denoising step's positions are masked on average, and a commit needs 1 of 32. That is roughly 2–3% of Nemotron's forward time (not measured). GW1's Nemotron server runs it (`HEADMASK=1`) with its every-row buckets; its GSM8K rule covers the numerics (the product has another number of rows, so its last bits can differ, as with any change of batch).

## 48. The mask vector pooled by entropy (EGTP), an experiment (2026-11-01; user: "可以看看熵加权池化的效果")

- **Dropped (user, 2026-11-02 01:22: "那就不跑ep1了，我觉得均值池化也够了，就照目前的scheduler设计走吧").** EP1 never ran; the mask vector stays the plain mean over block 0's masked positions. `m8/egtp/` (`submit_ep1.sh`, `ep1_read.py`, `gate.sh`) is kept as written and unused; chain79 runs the queue without it. The bullets below record the plan as it stood before the decision.
- **Removed (user, 2026-11-02: "把分支删了吧，主线里的trace选项也可以关了").** Branch `egtp-online` (8fe9425) is deleted. Commit 022b26a reverts c511867's EGTP trace (`FLUX_TRACE_EGTP`, `mask_egtp` / `mask_conf` in the layer file, `test_trace_egtp.py`). GW1 and the runs after it use 022b26a, whose engines are c511867's.
- **The method.** EGTP (Xie et al., arXiv 2602.11812; no venue on the paper) pools a prompt's hidden states at prefill, weighted by w_i = softmax(H_i) of each position's next-token entropy, for output-length prediction on autoregressive models. It reports 29.16% lower MAE than the best baseline on its ForeLen benchmark. Adapted here, untested on dLLMs: our mask vector, block 0's masked positions at the first denoising forward, weighted by softmax(H) of each position's predictive entropy at that forward, and the reverse, softmax(−H).
- **Trace (commit c511867).** `FLUX_TRACE_EGTP=1` (lane `EGTP=1`) adds `mask_egtp`, `mask_conf` and the positions' entropies to the trace's `block0_layers` records (Diffusion-Gemma's entropy with its final softcap). `merge_layer_trace.py` carries them into the layer file. Tests: `test_trace_egtp.py` (3).
- **EP1** (`m8/egtp/submit_ep1.sh`, 01:11:00; chain78 runs it first, after J5, and MN1 waits for its verdict: user, 2026-11-02, "EP1可以先跑，万一效果好呢就可以后面的都用"). It runs one eager layer calibration per family on the 614 calibration prompts, with the engines that built the current profiles. Its outputs (`m8/egtp/<name>/layers.npz`, `SWEEP.md`) leave the profiles untouched.
- **Rule.** The reader (`ep1_read.py`) compares the 10-fold Kendall τ (k = 20, two directions removed) at the profile's layer and at each pooling's best layer, with a paired bootstrap of the difference. A difference counts if its interval excludes zero and it is at least 0.01: a 5% noise on the plain vectors moved τ by +0.005 with an interval above zero (IN1's Gemma file). A pooling better on two of three models and worse on none passes (the user decided ahead to use it, below).
- **Adopted ahead (user, 2026-11-02: "EP1可以先跑，万一效果好呢就可以后面的都用"; superseded at 01:22, above).** A pooling that passes the rule is used by every later run. `ep1_read.py --verdict` writes `m8/egtp/EP1_VERDICT`: "ADOPT <pooling>" (if both pass, the larger mean difference at the best layers), then each model's best layer for the rebuilt profile; or "KEEP mask"; or "UNREAD" (fewer than two models read). chain78 holds MN1 until the verdict (experiment.md §7). The policy's jobs wait for `m8/egtp/gate.sh <label>`.
- **The pooling online (branch `egtp-online`, commit 8fe9425; merged only on ADOPT).** The profile names its pooling: `build_profile.py --emb mask_egtp` (`mask_conf`). At launch, `profile_pooling` maps the profile's array to `server_args.mask_vector_pooling` ("mean", "entropy", "confidence"); a pooled profile needs `--decode-plan-forwards` without `--decode-device-loop`. One module, `metrics/mask_pooling.py`, holds the math for the trace and the runners: `position_entropy`, `pool_weights`, `pooled_vectors`, `first_step_vectors`.
  - **Graphs.** A pooled profile's LLaDA and Nemotron graphs leave the tapped layer per position in a buffer every bucket shares (`_pool_buffer`, 16 MB at 128 rows × 32 × 2,048 BF16), in place of the in-graph mean. A graph whose decoder step runs inside it (LLaDA2.1/2.2's) also keeps its hidden states there for the head: that step writes into the logits (joint_threshold's mask column). Gemma's graphs already return their tap.
  - **The first rows only.** The plan's first rows are pooled with their forward's logits, or with its hidden states through the head (masked-head graphs, and graphs with the step inside), four rows at a time. Logits are read in place one row at a time: a Gemma canvas is 134 MB of BF16 logits. Entropies go through in chunks of 16M logits in fp32.
  - **Before the step.** LLaDA's plan names its first rows to the forward (`pool_rows`), which pools them before the step, because the editing decoders write into the logits. Nemotron's and Gemma's plans pool in `vectors()`, before their step reads the output.
  - **Cost.** Each new request costs one head product on its block (LLaDA2.0: 32 × 2,048 × 157k, 21 GFLOP) and one entropy pass over its logits. Nothing runs at the other forwards.
  - **Tests.** `test_mask_pooling.py` (17): math against direct computation; the trace's weights; LLaDA eager, fused and masked-head plans; Nemotron with the full and masked head; Gemma's `vectors` with `logit_pos` and the softcap, and its plans. `test_trace_egtp.py` still passes on the shared math. The graphs' buffers are GPU work, for the first job that serves a pooled profile.
- **On ADOPT** (CPU work first; each job joins `m8/egtp/POOL_READY` when its script is ready):
  1. Merge `egtp-online` into `unified` and `attention`, and make a `code/<sha>` checkout.
  2. Rebuild the short-workload profiles of LLaDA2.0, Gemma and Nemotron from EP1's layer files. Use the verdict's layers (`build_profile.py --emb <array> --emb-layer <layer>`) and keep them next to the current profiles.
  3. MN1e: MN1 with `EGTP=1` in its trace lanes, its profile built from the pooled array.
  4. Move MG1, J6n, J6g, JL1, JA1, JX1a and JX1b to the new commit and the pooled profiles. LLaDA2.1/2.2 and the agents need traces with `EGTP=1` first.
  5. The first job also checks the served vectors against the trace's: the graphs' shared buffers are GPU work.
  Finished FS results (J3b, J4b, J5 and earlier) keep the plain mean. Rerunning their FS lanes is the user's call; the baselines do not read the vector.


## 49. Diffusion-Gemma's sliding layers on E4M3 FA4, chosen per forward (2026-11-02; user: "那把gemma的attention也改成E4M3的fa4 kernel吧。另外可以不可以动态分配呢？比如fa4快的时候用fa4，flashinfer快的时候用flashinfer")

- **Precision.** LLaDA2.0/2.1/2.2 and Nemotron have computed attention in E4M3 since Section 31: K and V are stored in E4M3, the query is cast to E4M3, and FA4's E4M3 kernel rounds P to E4M3. Diffusion-Gemma stores E4M3 KV but computes in BF16 (FlashInfer's FA2 template on its sliding layers, attn512 on its full layers). This change puts Gemma's 25 sliding layers on the same E4M3 kernel. Its 5 full layers (head_dim 512) stay on attn512, since SM120's FA4 FP8 path stops at head_dim 256. The user asked for this after the precision was explained (2026-11-02: "我们不做量化啊", then the line above).
- **GF1 re-measured** (`m8/gfa4/fa4_kernel_bench.py`, log `bench_1036.log`; on the idle GPU 0 of JL1's node). GF1's per-call times were each call alone from an idle GPU, host overhead included; its "2.0× at 1 canvas" was mostly the CuTe DSL call path and two extra kernels. Under CUDA graphs (the engine's decode path), FA4 / FlashInfer is 0.90–1.27 at 1 canvas and 0.62–0.89 at 2–16. The query's cast (`clamp`, then the cast) took 13–41% of the FA4 path at 32–48 canvases. On this GPU, mma.sync runs at 458 TFLOPS for BF16 → FP32 and 909 for E4M3 → FP32 (E4M3 → FP16: 901, so FP32 accumulation is full rate); cuBLAS reaches 406 and 818. FA4's kernel reached about 28% of the E4M3 rate, FlashInfer about 42% of BF16's.
- **Why GF1's servers did not start.** `--gemma-sliding-attention fa4` checked `fa4_supports_sm120_paged_kv()`, which looks for PR #2348's `paged_load_K` (the BF16 paged overlay). PR #2980's FP8 tree (`fa4_overlay/sm120_fp8`, `sm120_fp8_w`) loads pages with `paged_load_KV` and sets `FlashAttentionForwardSm120.supports_paged_kv`, so the check was False on the very tree it needs. `fa4_supports_fp8_paged_kv()` reads the FP8 tree's own flags now. The kernel check had passed because it never ran the runner's check.
- **Found on the way (commit 043609a).** An end-to-end start on JL1's idle GPU 0 found two refusals that would have kept GW1's every-row servers from starting: RunnerConfig and FlashInfer's graph runner took only 1 and even capture sizes (a teammate's 4736682), and Nemotron's runner ran LLaDA's `--decode-head-masked` check (fused step needed). Any positive size is accepted now (the default sizes are unchanged), and `own_masked_head` skips LLaDA's check for Nemotron. On the GPU, Gemma started with buckets 1..32 (32 graphs) and Nemotron with 1..64 and the masked head (192 graphs, no padded row, no fallback, 0.35 GB of graph memory, GSM8K 182 / 200). GW1 = 3672848 was cancelled while pending and runs b7d62fe instead.
- **The change (commit b7d62fe, on 043609a).**
  - `fa4.to_e4m3_fused`: one Triton kernel that saturates to ±448, rounds to nearest even and stores E4M3, for contiguous CUDA tensors. It gives `to_e4m3`'s bits on every finite BF16 and FP16 value (`m8/gfa4/e4m3_cast_check.py`, on the GPU); anything else falls back to `to_e4m3`, including Triton's interpreter, whose E4M3 conversion is wrong. Gemma's FA4 path casts its query with it, and Gemma's K/V writes use it before FlashInfer's append (the same bits as before). LLaDA's and Nemotron's FA4 adapter keeps `to_e4m3`, so their finished results stand.
  - `--gemma-sliding-attention auto` with `--gemma-sliding-table <json>`. Each forward takes FA4 or FlashInfer by its size (`gemma_sliding_choice`), in units of 256 query tokens, from a table with decode and prefill entries; `fa4` may take its KV splits from a table as well. A decode graph fixes its kernel at capture, by its bucket's rows; the static FA4 view is `False` for a FlashInfer bucket, whose sliding layers then run FlashInfer's graph path. FA4's view carries `num_splits`.
  - The FA4 probe at start-up compiles every variant the table can pick (non-causal, causal and mixed forwards, once without splits and once per split count). It uses four pages a row so that a split has keys. A compile inside a graph capture would break the capture.
  - Lane `GFA4=auto` in `m8/fused/inside_ov11.sh` (vl11), tag `_gfa4a`. It passes the commit's table, `python/fluxserve/backend/layers/attention/tables/gemma_sliding_rtx_pro_6000.json`.
- **The table** (`m8/gfa4/fa4_dispatch_bench.py`, log `dispatch_1101.log`). One sliding layer through the engine's `attend`, each variant captured in a CUDA graph. The rule, written before the run: per row count, the least mean time over prefixes 256, 512 and 1,024; a sliding layer reads at most 1,024 keys before a query, so longer prefixes cost what 1,024 does.
  - **Decode.** FlashInfer at 1 canvas: 38.3 µs against FA4's 38.9, a tie; FA4 wins at prefixes 0–512 and loses at 1,024. FA4 from 2 canvases up: 39.7 against 67.8 µs at 2, 106.7 / 149.7 at 8, 230.6 / 294.0 at 16, 476.9 / 554.2 at 32 and 950.8 / 1,084.3 at 64. FlashInfer is ahead only at prefix 0 with 24 or more canvases.
  - **Prefill.** FA4 at every measured shape, 14–26% faster: 256 to 8,192 queries, with and without a prefix, and four-row chunks.
  - **KV splits** were never chosen. They are slower at prefix 0 at every row count. At longer prefixes their outputs differ from unsplit FA4 by 1.3e-2 relative L2, which the run's own check (at most 1e-2) refused. That check rested on a wrong premise ("only the order of the FP32 sums changes"): each split takes its own maximum before P is rounded to E4M3. Splits remain available to a table but are not used.
  - **Error.** FA4 against FlashInfer is 4.4–4.8e-2 relative L2, from E4M3 queries against BF16 ones, as in GF1's check (FA4 against the FP32 reference on E4M3 inputs: 1.4–1.5e-2).
- **Expected effect.** Sliding layers are 4–12% of Gemma's execution time (J3b and GF1 timing logs, with the kernel times above), so the end-to-end gain is a few per cent at most; GF2 measures it.
- **Tests (CPU).** `test_diffusion_gemma_fa4_sliding.py` 20 (7 new): the table's reading and lookup; auto's kernel per eager forward and per decode graph bucket (splits kept across replays); the probe compiling every split; the fused cast's fallback; the FP8 tree's check. These files pass unchanged: `test_fp8_kv_cache.py`, `test_nemotron_fa4.py`, `test_plan_decode_fa4.py`, `test_fa4_split_kv.py`, `test_gemma_window_kv.py`, `test_diffusion_gemma_graph_buckets.py` and `test_diffusion_gemma_serving.py`.
- **GF2** (`m8/gfa4/submit_gf2.sh`, 01:47:00; reader `gf2_read.py`, verdict `GF2_VERDICT` through `gf2_verdict.sh`) checks auto against FlashInfer on GW1's engine and decides MG1's and J6g's sliding layers. Its rules are in its header: GSM8K at least C − 0.01, capacity at least 0.98 × C (ABBA), the kernel and cast checks, long prompts, the host tier's stress check, and A's graphs.
- **For the kernel itself (later; the user wants the main experiments first).** A survey (2026-11-02) of SM120 FP8 attention found the following.
  - [FlashInfer's cute-dsl SM120 FP8 prefill](https://github.com/flashinfer-ai/flashinfer/pull/6393) runs Q128 × KV128 with 8 MMA warps and a TMA warp over a 3-slot K/V ring. Q and P stay in registers. It reaches about 2.9× FA2 at head_dim 256 on this GPU, but takes pages of 16–128 and has no sliding window.
  - Our [PR #2980](https://github.com/Dao-AILab/flash-attention/pull/2980) kernel runs one stage with 64-bit cp.async and 4 warps, and sends P through shared memory behind a barrier.
  - [FA4 #3109](https://github.com/Dao-AILab/flash-attention/pull/3109) (BF16 only) adds TMA K/V, head_dim 256, paged KV and per-batch splits.
  - Others: SageAttention2/2++/3 (arXiv 2411.10958, 2505.21136, 2505.11594), SGLang's `fp8_fa_sm120` (head_dim 128) and TensorRT-LLM's fmha_v2 QMMA.
  - These kernels point to Q and P in registers, a K/V ring with more stages, and more warps per CTA as the gap between our kernel (28% of the E4M3 rate) and theirs (about 70%).

## 50. FlashInfer's SM120 FP8 FMHA for every family, measured first (2026-11-02; user: "先测量，如果可以就作为主实验之后的下一版引擎，并将改kernel让他支持滑动窗口和256页")

- **The kernel.** FlashInfer's `cute-dsl-prims` SM120 FP8 FMHA (PRs #4714, #6393; `flashinfer/cute_dsl/attention/fmha/sm120/fmha_prefill_fp8_tma.py`): E4M3 Q, K, V with FP32 accumulation and E4M3 P, as our FA4 path (same precision class). Q128 x KV128 tiles, 8 MMA warps, one TMA warp and register-donating warps, a K/V TMA ring of 3 stages at head_dim 256, Q and P in registers, GQA heads packed into a Q tile, split-KV by tile ranges. Its limits: paged K/V only in HND `[pages, Hkv, page, D]` (ours are NHD `[pages, page, Hkv, D]`), pages of 16–128 that divide the KV tile (Gemma's are 256), causal or not but no sliding window, head_dim 32–256 (Gemma's full layers are 512), CuTe DSL >= 4.7.0 with `cutlass.experimental` (the container has 4.8.0).
- **Vendored** as `$FS/fi_sm120_overlay/fi_sm120_fp8` (`SOURCE.txt`: commit 1c8c8e6 of flashinfer-ai/flashinfer; the kernel file verbatim; `compile.py` without FlashInfer's JIT cache; `paged.py` = `sm120_fmha_fp8_paged_prefill` without FlashInfer's imports). Apache-2.0, but the kernel's helper section keeps an NVIDIA proprietary notice, so the copy stays in our private tree. The engine's FlashInfer is the team's fork (FLX-OSS/flashinfer-dllm a7d243e), which is not upgraded.
- **Shapes.** LLaDA2.x: 16 / 4 heads x 128, blocks and pages of 64, 20 layers. Nemotron: 32 / 8 x 128, blocks and pages of 32, 40 layers. Diffusion-Gemma's sliding layers: 16 / 8 x 256, canvases and pages of 256, window 1,024, 25 layers. With GQA 4, a LLaDA block fills two packed Q tiles of 128 rows and a Nemotron block one.
- **M1 (measurement first; `m8/fi8/fi8_bench.py`).** Per call under a CUDA graph, one layer: FA4 E4M3 on our NHD pages against the vendored kernel on an HND copy of the same E4M3 data, on each family's decode forwards (rows x prefixes; Gemma's at pages of 128 over the window's keys). It also checks the relative L2 between the outputs. It needs a free GPU: it runs over ssh on a lane of a main job that has finished early, not as a job of its own (the queue's one running job a user goes to the main experiments). Then the attention share of each family's forward, from the timing logs, bounds the end-to-end gain.
- **M1 results** (2026-11-02 13:04, GPU 0 of GW1's node v573-211 after its lane 0 ended; logs `m8/fi8/idle_1302/fi8_*.log`). FA4 / FlashInfer's kernel per call:
  - **LLaDA2.x:** 0.75–1.09 at prefix 0; 1.11–1.28 with 1–4 rows over 1K–16K prefixes; 1.44–1.93 with 16–128 rows over 1K–16K. At 128 rows and 16K: 2,881 against 1,803 µs.
  - **Nemotron:** 1.10–1.81 with 1–16 rows; 1.12–1.14 at 64 rows.
  - **Gemma's sliding layers:** 1.46–2.23 from 4 canvases. These used pages of 128 and the window's keys for every query, so the kernel did slightly more work; at 1–2 canvases 0.88–1.13.
  - **Outputs:** the two kernels differ by 1e-5 relative L2 where the comparison is exact. Both scale P by 2^8 before E4M3, so the numerics are the same. Gemma's 1,024 prefix differs by 0.32 because of the emulated window.
- **Attention's share and the bound** (LLaDA2.0, FCFS, median decode forward: JL1 for the short workload, J5 W2 for the mix).
  - **Forward times:** short workload 6.2 / 13.6 / 19.4 / 46.4 ms at 1 / 16 / 32 / 128 rows; mix 6.1 / 14.5 / 27.9 / 70.0 ms. The mix's extra time at 32 and 128 rows (8.5 and 23.6 ms) is the long contexts' attention.
  - **Attention share:** about 10% of a short-workload forward at 128 rows (20 layers × 222 µs over a 1K prefix), and about 40% of a mix forward at 128 rows.
  - **Bound:** with FA4 / FlashInfer about 1.6 at those sizes, the kernel saves about 3% of the forward on the short workload and about 15% on the mix, at high load. Nemotron's shapes give similar ratios. Gemma's sliding layers are 4–12% of its time; its full layers (attn512, head_dim 512) dominate its long contexts and gain nothing.
- **Decision (user's rule, "如果可以就作为主实验之后的下一版引擎"):** worth it, mainly for the mixed workload. The next engine version takes the kernel after the main experiments. Before that it needs:
  - NHD pages (or the caches moved to HND);
  - for Gemma, the 256-token pages and the sliding window;
  - the per-forward choice among FA4, FlashInfer's FA2 and this kernel for every family;
  - validation, then the main experiments rerun.
- **GW2's engine started end to end on the same idle GPU first** (Gemma, GWIN=1 KVBUDGET=1088 CAPBS=1..32, full K; `m8/fi8/idle_1302`): GSM8K 192 / 200, 32 graphs, no fallback, no error. The budget of 1,088 plain pages gives 3,968 scheduler pages (2.6 MB each) and a window pool of 21.0 GB.
- **If M1 shows a gain worth an engine version** (after the main experiments): NHD pages through the TMA descriptor's strides; Gemma's 256-token pages (a KV tile inside a page) and its window (the KV tile range from the window's first tile, a per-element left bound); the per-forward choice among FA4, FlashInfer's FA2 and this kernel by a measured table (Section 49's mechanism) for every family; validation jobs; the main experiments rerun on that version.
- **M2: the kernel adapted** (`$FS/fi_sm120_overlay`, a git repository of its own: 94564e8 vendored as is).
  - **NHD pages** (8403ca3): the engines' `[pages, page, Hkv, D]` caches are read in place, as `(pages, Hkv, page, D)` views. The kernel builds its TMA descriptors from the view's strides (`create_tensor_map_tiled_from_view` with the kernel's `stride_order`), so only `compile.py` and `paged.py` change.
  - **256-token pages** (4eabec8): when a page is longer than the KV tile, each KV tile is one TMA box of kv_tile tokens at its offset within one page (`tile_in_page`, `tma_box_tokens`). The loaders take the tile's sequence index.
  - **Sliding window** (ffa5506, `window_left`, a query at position p sees keys k >= p - window_left):
    - the first K/V tile is raised to the Q tile's first visible key, which also bounds the producer's loads;
    - the tiles the left bound crosses run masked in a third loop phase after the unmasked ones;
    - the per-element left bound is added to the three masking sites, next to the tail and causal masks;
    - queries are positioned at the end of their keys for the window too;
    - no split-KV with a window.
  - **Check** `m8/fi8/fi8_check.py`: per family on NHD pages of its own size, against FA4 (rel L2 <= 1e-3) and an FP32 reference on small cases (<= 5e-2), with timings of FA4, the kernel in place, and the kernel on an HND copy.
- **M3: the dLLM-specific items** (user 2026-11-02: "我觉得现在就可以把12345都做了，到时候测试直接跑").
  - Each item has its own switch and commit. The GPU checks run on the dev node (job 3673846) through `m8/fi8/run_check.sh`.
  - Item 5 (a block's K/V kept out of the cache until its commit) is left out. A block's K/V is 32–256 tokens against prefixes of thousands, and `--fused-ops qkv` already writes it in the projection's epilogue, so little is saved for a large change. Item 6 (reusing the prefix's results across steps) is approximate and not done.
  - **Item 1, per-row causality in one launch** (overlay 205f08b; `paged_prefill(..., row_causal=)`):
    - the causal code paths are compiled, and each request's flag decides its bound: the causal clamp of the K/V tile count and the causal column bound at the three masking sites;
    - a non-causal row only drops that bound; no balanced scheduler with per-row flags;
    - today the engines' mixed forwards make two FA4 calls, each with the other kind's lengths set to 0 (`fa4_mixed_causal`).
  - **Item 4, split KV for dLLM rows** (overlay 5104153; `fi_sm120_fp8/split.py`):
    - the chunk count comes from FlashInfer's own cost model (`_paged_kv_split_bounds`: the longest CTAs' waves against the total work over the SMs, 4 tiles of overhead a CTA);
    - `SplitPlan` holds the ranges and partial buffers, built on the host outside the graph; a Triton kernel merges the chunks by their base-2 LSEs;
    - on 188 SMs it picks 22 chunks for one LLaDA or Nemotron row over 16K keys, 5 for 4 rows, 4 for 16 rows, 2 for 128 rows, and none for 64 rows over 4–16K;
    - no split with a window (the kernel refuses it).
  - **Item 3, Gemma's full layers in E4M3** (`--gemma-full-attention-fp8`; `attn512(..., fp8=True)`):
    - attn512's two products take E4M3 operands: the query cast in the kernel (saturated at ±448, round to nearest even), K and V as the E4M3 cache holds them, and P scaled by 256 before its cast with the output divided back, as FA4's and FlashInfer's SM120 FP8 kernels do;
    - `fp8_pv=False` keeps PV in BF16; an E4M3 V in row-major [keys, dims] may cost Triton a transposition through shared memory, so the GPU check times both;
    - the flag puts the 5 full layers on attn512 in every forward, decode graphs included (a static plan refreshed at replay, as with K from V). Without it they keep FlashInfer in decode graphs and attn512's BF16 products in eager forwards;
    - this is a precision change for Gemma's full layers (the query and P to E4M3), agreed with items 1–5; not with K from V;
    - CPU tests 6 (`test_gemma_full_fp8.py`, attn512 replaced by a recorder; Triton's interpreter has no E4M3 product);
    - GPU check `m8/fi8/attn512_fp8_check.py`: E4M3 and QK-only against BF16 products (relative L2 at most 8e-2) and an FP32 reference, with times per call under CUDA graphs.
  - **Item 2, one KV read per block** (a block's Q tiles share one read of the prefix): little headroom, by M1's own times.
    - The kernel's achieved E4M3 rate: LLaDA 470–616 TFLOPS at 16–128 rows over 1K–16K prefixes; Gemma's sliding layers 585–595 TFLOPS at 16–32 canvases over 1K. That is 52–68% of mma.sync's 909 TFLOPS, the most the kernel reaches anywhere.
    - LLaDA's 612 TFLOPS at 128 rows x 16K is above the 458 TFLOPS that one DRAM read per Q tile would allow (256 FLOP a byte x 1.79 TB/s), so L2 already serves most of the second read.
    - Nemotron's block of 32 queries x 4 heads is one Q tile per row and KV head, so there is nothing to share. At 64 rows x 16K it runs at 379 TFLOPS, 83% of that memory bound.
    - At 1–4 rows the kernel runs at 5–128 TFLOPS, too few CTAs to fill the GPU; item 4 is the remedy there.
    - `fi8_check.py` (r) checks this on the GPU. It times LLaDA's 64-query rows (two Q tiles) against 32-query rows (one) and prints the E4M3 rate and KV traffic. Item 2 is built only if (r) shows room.
- **M4: the GPU checks and the engine path** (dev job 3673846 on v573-212 from 13:51; logs `m8/fi8/check_1351`).
  - **The adapted kernel on the engines' caches** (`fi8_check.py`; every case passes):
    - NHD pages read in place equal the HND copy bit for bit; against FA4 the outputs differ by at most 4.9e-5 relative L2, against FP32 by at most 2.7e-2.
    - FA4 / fi8 per call: LLaDA 1.06–1.94 with prefixes; Nemotron 1.08–1.80; Gemma's sliding layers, on 256-token pages with the window, 1.05–2.11, and prefill chunks 1.46–2.11.
    - Without a prefix it is 0.75–1.00 (LLaDA and Nemotron at 1–16 rows) and 0.87–0.88 (Gemma at 1–2 canvases), a gap of 1–2 µs.
  - **Item 1** (m): one launch for mixed rows against FA4's two calls is 2.0–2.9x faster on LLaDA, 2.0–3.1x on Nemotron and 2.4–2.6x on Gemma, with the same outputs (at most 5.4e-5 apart).
  - **Item 4** (s; `fi8_split_sweep.py`):
    - one row over 16K keys takes 266 µs unsplit, 23 µs with FlashInfer's bounds (22 chunks) and 29 µs with the engine's device ranges;
    - the engine's counts by rows are `FI8_SPLITS`. LLaDA's are FA4's KT4 counts, except 8 at 2 rows. Nemotron's are 16, 8, 4 and 2 up to 8 rows and 1 beyond (its rows read twice LLaDA's KV);
    - split and unsplit outputs are both 2.6e-2 from FP32 and 2.9–3.5e-2 from each other. The check's 1e-2 bound between them was too tight: each chunk rounds its P to E4M3 against its own maximum.
  - **Item 2** (r): not built, no headroom.
    - 64-query LLaDA rows take 1.01–1.24x the time of 32-query rows for twice the work, and run at 488–613 E4M3 TFLOPS;
    - the second Q tile's read already comes from L2.
  - **Item 3** (`attn512_fp8_check.py` passes; `attn512_fp8_tiles.py`):
    - E4M3 products are 1.37–1.78x faster per call than BF16's (QK only: 1.14–1.36x);
    - the error against FP32 is 2.7–2.8e-2 (BF16 products 2.3e-3), the sliding layers' class;
    - the tiles are now 4 x 32 with 4 warps and 2 stages, 0.93x FV4's tiles in total.
  - **The engine path:**
    - `--fp8-attention-kernel fi8` puts LLaDA's and Nemotron's attention (FA4's adapter, `layers/attention/fi8.py`) and Gemma's sliding layers (`--gemma-sliding-attention fi8`, set by the same flag) on the kernel;
    - mixed rows take one launch; SplitKV keeps its graph buckets, with `FI8_SPLITS`;
    - the variants are compiled at start-up, before the decode graphs (6 in 10 s, Gemma's 3 in 9.5 s);
    - lane variables `FI8=1` and `GFULL8=1` (`m8/fused/inside_ov12.sh`);
    - CPU tests 10 (`test_fi8_attention.py`, with a fake kernel that computes its contract in fp32).
- **M5: the per-forward choice between FA4 and fi8** (user 2026-11-02: "可不可以弄成根据prompt（负载强度）和行数动态选择fa4和flashinfer呢，在最初我们肯定设计过这个"; M1's decision had it, the first integration took fi8 everywhere).
  - **`--fp8-attention-kernel auto --fp8-attention-table <json>`:**
    - eager forwards: by their rows and longest keys;
    - decode graphs: fixed per bucket at capture (`PagedAttentionMetadata.fp8_kernel`). A plain graph covers the keys below SplitKV's threshold when its bucket has a split graph, else every length; the split graph covers the keys from the threshold;
    - mixed causality: always fi8 (one launch);
    - split counts follow the chosen kernel (FA4's KT4 counts or `FI8_SPLITS`);
    - Gemma: as fi8;
    - lane `FI8=auto` in `m8/fused/inside_ov13.sh`.
  - **The table** (`tables/fp8_attention_rtx_pro_6000.json`, `m8/fi8/fp8_table_bench.py`, dev job 3673846 GPU 1 at 14:57–15:01): µs a call for FA4, fi8 and both split, at 1–128 rows (Nemotron 1–64) x keys from one block to 32K.
    - FA4 is faster unsplit only at 2–8 rows over 1–2 blocks of keys (6.2 against 7.7–8.2 µs); at 1, 16, 64 and 128 rows it ties or loses there.
    - fi8 is faster from 256 keys on at every row count: 1.2–1.6x at 1K–32K.
    - fi8's split first lost at 1–4 rows over 0.5–4K keys (16.4 against 10.3 µs at one row): its ranges took about 8 small launches. They are now one Triton launch (overlay beaf76b), and fi8's split is within about 2 µs of FA4's there and 1.4–1.7x faster from 8K.
    - FA4 wins 31 of LLaDA's 160 cells and 12 of Nemotron's 140, by at most 2–8 µs.
  - **What auto picks on our workloads:** fi8 in every decode graph (a plain graph's range is dominated by long keys, a split graph's is all long keys). FA4 only in eager forwards of 2–8 rows over 1–2 blocks (a short prompt's prefill), about 2 µs a layer. So auto and fi8 differ by well under 1% of a forward.
- **FK1, the engines end to end** (`m8/fi8/fk1/run_1417`, read by `fk1_read.py` into `fk1_read_run_1417.txt`; code ac3aca9; A = as the engines run, B = fi8, Gemma's B also its full layers' E4M3 products; capacity90 on one GPU in the order A, B, B, A): (g0) and (e1) pass.

  | model, workload | A capacity90 (req/s) | B capacity90 | B / A | GSM8K A / B |
  |---|---|---|---|---|
  | LLaDA2.0 short (1,000) | 10.675, 10.653 | 10.775, 10.860 | **1.014** | 0.9081 / 0.9139 (1,219) |
  | LLaDA2.0 mix (500) | 3.996, 4.030 | 4.526, 4.559 | **1.132** | – |
  | Nemotron short (300) | 1.041, 1.020 | 1.034, 1.041 | **1.007** | 0.905 / 0.920 (200) |
  | Diffusion-Gemma short (500) | 5.617, 5.651 | 5.861, 5.992 | **1.052** | 0.9508 / 0.9541 (1,219) |

  - The inside script's "capacity ... req/s" line is the whole burst's throughput (1,000 over the makespan), not capacity90; the first report to the user quoted it (short 0.990, mix 1.184, Gemma 1.067) and was corrected the same afternoon.
  - Every server ran without error; each B server logged its kernel lines, no A server did.

## 51. The repo reorganised before the rerun (2026-11-02; user: "那么主实验现在是不是得重跑？重跑前先整理一下代码：我们改过的代码放进flux-kernel，我们的scheduler放进flux-scheduler")

- **Kernels into flux-kernel** (no file changed in content):
  - FA4 as the engines run it: `fa4_overlay/sm120_fp8_w` as `flux-kernel/python/flash_attn/cute`. That tree is PR #2980's plus PR #2954's one line, which only local-window calls take, so LLaDA's and Nemotron's calls are the ones `sm120_fp8` made.
  - FlashInfer's SM120 FP8 FMHA adapted: `fi_sm120_overlay` at beaf76b as `flux_kernel.attention.sm120_fp8`.
  - The E4M3 casts: `flux_kernel.attention.e4m3`, re-exported by `fluxserve/backend/layers/attention/fa4.py`.
  - Diffusion-Gemma's tuned MoE table: in `fused_moe_triton/configs/triton_3_6_0/`, next to LLaDA's, so `MOEDIR` is no longer needed.
  - Provenance and licenses: `flux-kernel/third_party/` (BSD-3 for flash-attention, Apache-2.0 for FlashInfer). The FlashInfer kernel keeps upstream's NVIDIA notice in its helper section; the user (2026-11-02): "flashinfer已经开源了，我们就能用", no rewrite.
- **The scheduler into flux-scheduler:**
  - the request policy (`fluxserve/backend/scheduling`, 7 files): `flux-scheduler/python/flux_policy`, imports rewritten, nothing else changed;
  - its 18 offline tools (profiles, costs, the Oracle, schedules rebased to C, the simulators and validators): `flux-scheduler/tools`;
  - the load clients stay in `tools/sched`;
  - `flux_policy` is a package of its own next to the native `flux_scheduler`, so that a policy change needs no native build. `fluxserve/__init__.py` and `test/runtime/conftest.py` append `flux-scheduler/python` to the path (appended: the installed `flux_scheduler`, `pyenv/site_q35`, keeps precedence over the source package beside it);
  - the wheel takes both packages;
  - the native core is unchanged since 91ec4bf, the C++ `site_q35` was built from.
- **Lane script** `m8/fused/inside_vl14.sh`: KVFP8, GFA4 and FI8 no longer put overlays on PYTHONPATH; FA4PAGED's BF16 paged-KV overlay stays.
- **CPU suite:** 107 files, one process each, 1,725 passed, 123 skipped, 0 failed. One test pointed at a moved tool and was fixed. The 18 tools import and parse their arguments; `check_sim_guards.py` passes.
- **RV1 on the GPU** (`m8/fi8/rv1/run_1541`, dev job 3673846, 15:41–15:53; code `code/9b5b5eb`, `inside_vl14.sh`, `FI8=auto`, Gemma also `GFULL8=1`):
  - in the container, `flash_attn.cute`, `flux_kernel.attention.sm120_fp8` and `flux_policy` load from the commit's own copies; PRETEST 108 passed;
  - capacity90 with no server error: LLaDA2.0 short 10.680 (FK1's fi8 runs 10.775 and 10.860, FA4's 10.675 and 10.653), Nemotron 1.031 (fi8 1.034 and 1.041), LLaDA2.0 mix 4.625 (fi8 4.526 and 4.559; FK2's auto run 4.648), Gemma 5.889 (fi8 + E4M3 full layers 5.861 and 5.992);
  - GSM8K's first 200: LLaDA2.0 0.930, Nemotron 0.925, Gemma 0.965;
  - so the reorganised commit serves as the commits before it; it is the commit for the rerun.

## 52. Workloads as application scenarios: long inputs in dLLM serving, reasoning workloads, the models' thinking switches (survey 2026-11-08, written by 14:07, E–G added by 15:17; user: "我想把trace改成：chat, reasoning, chat&reasoning mixed，最后再加个agent", then "主要是现在的dllm最大模型也就100B，所以不要给太复杂的任务 ... 现在的话先准备reasoning和Chat + reasoning吧" and "你觉得mixed那种长上下文的有意义吗？有没有别的dllm serving的测这个")

**A. Long inputs in dLLM serving papers.** Each line was checked against the paper's arXiv page (Optimus also against its PDF).

| Paper | Kind | Long-input workload | Numbers |
|---|---|---|---|
| Optimus: Elastic Decoding for Efficient Diffusion LLM Serving ([arXiv 2605.24832](https://arxiv.org/abs/2605.24832), 2026-05-24; Duke; [code](https://github.com/dubcyfor3/Optimus)) | online serving, Poisson arrivals; SDAR-8B and LLaDA2.0-16B on one A100-80GB, scaling to SDAR-4B, SDAR-30B-A3B and LLaDA2.0-100B with TP | three serving workloads: ShareGPT (input 213 ± 508, output 321 ± 214 tokens), LMSYS-Chat-1M (89 ± 133, 183 ± 163) and **LongBench (4,015 ± 2,057, 116 ± 138)**; TPOT SLO 50 ms for chat, 100 ms for LongBench ("these tasks are less sensitive to fine-grained token latency and prioritize throughput over immediacy") | up to 6.1× the throughput of AR decoding, 4.3× of fixed-block dLLM decoding; baselines SGLang (block-level batching, FCFS, prefill first) and LMDeploy; quality on GSM8K, HumanEval, MBPP, IFEval |
| Sangam ([arXiv 2607.04206](https://arxiv.org/abs/2607.04206), 2026-07-05; Kedia, Agarwal, Lee, Akella) | serving, LLaDA-8B and Dream-7B | ShareGPT as the decode-heavy workload, **arXiv as the prefill-heavy one** (input lengths not on the abstract page) | colocated serving −9–20% mean latency on LLaDA-8B ShareGPT; hybrid −8–20% on Dream-7B arXiv |
| TeDiServe / DiLaServe, DWS, dLLM-Serve, BlockServe, dInfer (§10.1) | serving or batch inference | none: BurstGPT with ShareGPT, LMSYS, LiveBench coding, OpenAI's summarisation comparison, GSM8K, HumanEval, MBPP, MATH, MMLU-Pro, TruthfulQA | — |
| Prefilling-dLLM ([arXiv 2606.10537](https://arxiv.org/abs/2606.10537), EMNLP 2026 main) | one request at a time | LongBench and InfiniteBench, 8K–32K contexts; a training-free prefill/decode split for dLLMs | 9.1–28.0× speedup |
| Focus-dLLM ([arXiv 2602.02159](https://arxiv.org/abs/2602.02159)) | one request at a time | contexts up to 32K; confidence-guided attention sparsification | more than 29× lossless speedup at 32K |
| Sparse-dLLM ([arXiv 2508.02558](https://arxiv.org/abs/2508.02558)) | one request at a time | dynamic cache eviction; existing caches "impose substantial memory usage that limit long-context applications" (lengths not on the abstract page) | up to 10× the throughput of vanilla LLaDA / Dream |
| Mosaic ([arXiv 2601.06562](https://arxiv.org/abs/2601.06562)) | one request at a time | memory planning against the transient activations of every step | 15.89–32.98× longer maximum sequence on the same hardware; peak-to-average memory 2.71× lower |
| Affix Cache ([arXiv 2608.26140](https://arxiv.org/abs/2608.26140)) | cross-request reuse of affix KV inside an inference engine | workloads not on the abstract page | recompute latency −56.7%, up to 1.71× end-to-end throughput, peak KV memory −45.8% |

- Long inputs are an active cost problem for dLLMs (the single-request papers), but among the serving papers only Optimus (LongBench inputs of about 4k tokens, with a relaxed SLO) and Sangam (arXiv) serve them. Our mix's long-context class averages 18,339 tokens and reaches 31,000: longer than any of them.

**B. Long inputs and reasoning outputs in the local production traces** (`traces/`; ServeGen request-weighted by `m8/workloads/servegen_shares.py`, run again on 2026-11-08):

| trace | requests | input > 4k | > 8k | > 16k | input mean |
|---|---|---|---|---|---|
| Mooncake conversation (Kimi) | 12,031 | 0.659 | **0.450** | 0.227 | 12,035 |
| Mooncake tool-agent | 23,608 | 0.705 | 0.217 | 0.103 | 8,596 |
| Azure 2023 conversation | 19,366 | 0.021 | 0.000 | 0.000 | 1,155 |
| Azure 2023 code | 8,819 | 0.141 | 0.000 | 0.000 | 2,048 |
| BurstGPT (all; its conversation log: > 8k 0.001) | 1,404,294 | 0.000 | 0.000 | 0.000 | 622 |
| ServeGen language m-large / m-mid / m-small | — | 0.026 / 0.015 / 0.002 | 0.006 / 0.005 / 0.001 | 0.001 / 0.002 / 0.000 | 1,197 / 669 / 504 |
| ServeGen DeepSeek-R1 | — | 0.068 | 0.044 | 0.020 | 1,268 |

- ServeGen's DeepSeek-R1 outputs: mean 1,527 tokens; above 1k 0.425, above 2k 0.159, above 4k 0.080, above 8k 0.026 (its language models' outputs average 50–131).
- 45% of inputs above 8k is Kimi's long-document service; the other production traces have at most 4.4%.

**C. Reasoning workloads in serving papers.**
- ServeGen ([arXiv 2505.09999](https://arxiv.org/abs/2505.09999), NSDI '26): DeepSeek-R1 and R1-distill-Qwen-32B traffic in production has longer and more variable outputs than language models, the reasoning longer than the answer. Its R1 output shares are in B.
- PASCAL ([arXiv 2602.11530](https://arxiv.org/abs/2602.11530), 2026-02-12): phase-aware scheduling for reasoning LLMs (DeepSeek-R1-Distill-Qwen-32B, 8 H100). Chat traces come from AlpacaEval 2.0 and Arena-Hard, and "a scenario where 50% of Arena-Hard requests are replaced with reasoning-heavy requests sampled uniformly from MATH-500, GPQA, and LiveCodeBench"; Poisson arrivals at three rates. The closest precedent for chat + reasoning at 1:1.
- UniBoost (§10.1): S1K reasoning, and mixes with Azure conversations and ShareGPT.
- The dLLM papers score GSM8K, MATH(-500), HumanEval and MBPP (BlockServe; Optimus with IFEval; TeDiServe GSM8K and MBPP; dLLM-Serve GSM8K and HumanEval). The reasoning workload takes these four, nothing harder (no AIME, GPQA, LiveCodeBench or SWE tasks), because the largest dLLMs are about 100B (user: "不要给太复杂的任务").

**D. The thinking switch per model** (read 2026-11-08: the checkpoints in `/scratch/11683/mwang26/hf_cache`, the jobs' `HF_HOME`; `code/f502990`'s server and clients; prompts rendered with transformers 5.19.0 on the login node, the SIF has 5.15.1).
- **Server** (`backend/entrypoints/http_server.py`): `/v1/chat/completions` renders with the checkpoint's template only when `apply_template` is on, which `cli/launch.py` forces for Diffusion-Gemma, Nemotron and I-DLM. Then a request's `chat_template_kwargs` (e.g. `{"enable_thinking": true}`) reach the template. LLaDA chats are rendered by `prompt_utils.render_openai_messages` (`<role>HUMAN</role>…<|role_end|><role>ASSISTANT</role>`, no template). `/v1/completions` takes `input_ids` as given. Every runner decodes with `skip_special_tokens=True`.
- **Clients** (`tools/sched/online_client.py`, `calib_client.py`, `request_payload`): a row with `input_ids` goes to `/v1/completions`; otherwise only `messages`, `max_tokens` and temperature 0 are sent. A row's `chat_template_kwargs` is not forwarded.
- **LLaDA2.0-mini, LLaDA2.1-mini:** the template hard-codes `{% set thinking_option = 'off' %}` and renders `<role>SYSTEM</role>detailed thinking off<|role_end|>`. The model cards compare against "Qwen3-8B (no thinking)" and "(no_think)", and the vocabularies have no `<think>` token. A row whose system message is "detailed thinking on" makes the server's renderer produce exactly the template's rendering with `thinking_option = 'on'`. Neither card says the models were trained to think; a pilot must show whether they do.
- **LLaDA2.2-mini:** the template calls itself the "NO-THINK variant" and has no switch; the vocabulary has `<think>` and `</think>`; the card reports AIME 2026 at 37.71. There is no thinking mode to turn on. (Aside, outside this section: its template renders `<role>user</role>…<role>assistant</role>`, while the server renders LLaDA2.0's `HUMAN` / `ASSISTANT` roles for every LLaDA model.)
- **Diffusion-Gemma:** `enable_thinking | default(false)`. On, the prompt gains a system turn `<|turn>system\n<|think|>\n…<turn|>\n` (16 → 23 tokens for a one-line question). The thought channel `<|channel>thought\n…<channel|>` is made of special tokens, which the server strips: today's outputs start with "thought\n" (998 of 1,000 requests of RS2's FCFS run at Poisson 1.5 C), and a thinking answer cannot be split from its reasoning in the returned text.
- **Nemotron-14B:** `enable_thinking ... else False`. Off, the generation prompt ends `<think></think>`; on, `<think>\n`. `<think>` and `</think>` are ordinary tokens and stay in the text (9 of 600 outputs of RS3b's FCFS run at Poisson 1.5 C contain `</think>`). The note of 2026-10-18 that Nemotron's template "thinks by default" does not hold for this checkpoint: the current runs do not think.
- **Without a code change:** LLaDA2.0 / 2.1 rows carry the system message; Diffusion-Gemma's and Nemotron's rows carry `input_ids` rendered with `enable_thinking=True` by the model's own tokenizer (the agent replays already send `input_ids`); LLaDA2.2 runs without thinking. With a client change that forwards a row's `chat_template_kwargs`, Gemma and Nemotron could keep `messages` rows; the clients belong to `code/f502990`, so that change would be a new commit (not made).
- **Decision (2026-11-08):** no request uses a thinking mode, on any model (`experiment.md` §1 and §9). The 8B's template also defaults to `enable_thinking` False (`chat_template.jinja`, line 12).

**E. Tool-call durations for the agent replay: TraceLab** (read 2026-11-08; user: "补回放数据里工具调用的耗时"). Our replay of OpenHands sessions on SWE-rebench records no timing (§27, item 1), so its rounds ran back to back.
- **TraceLab** ([arXiv 2606.30560](https://arxiv.org/abs/2606.30560); data and code [github.com/uw-syfi/TraceLab](https://github.com/uw-syfi/TraceLab)):
  - **Scale:** about 4,300 coding-agent sessions of Claude Code and Codex, about 350K LLM steps and 430K tool calls.
  - **Findings:** "diverse and heavily-tailed tool calls"; it recommends "semantic-aware tool-latency prediction, and improved KV-cache management around human-paced gaps".
- **The README's fields:**
  - `tool_name` and `tool_call_id`;
  - `emitted_at` and `result_at`;
  - `tool_wall_latency_ms`, "trace-observed wall latency, computed as `result_at - emitted_at`";
  - `tool_internal_latency_ms`, the tool-reported duration when available;
  - for Codex, `command_status`, `command_exit_code` and `executables`.
- **Size and licence:** 357,161 LLM rounds and 432,510 tool records from 43 pseudonymous users, in `syfi_coding_trace.duckdb` and `syfi_coding_trace.jsonl.gz` (GitHub release v0.0.1). The code is Apache-2.0 and the dataset CC BY 4.0. It is "fully sanitized — ids are pseudonymized and local context (paths, `cwd`, tool inputs) is stripped before release".
- **Use** (`experiment.md` §2, agent):
  - sample each replayed round's tool time from the distribution of its tool type;
  - map OpenHands' actions (shell commands, file edits and reads, finishing) to TraceLab's tool names;
  - prefer `tool_internal_latency_ms` where a wall latency includes a person's approval.

  Not downloaded yet.

**F. SGLang as the external baseline** (read 2026-11-08; user: "另外还要加上sglang，0.5.22版本？", then "把那个PR加进来吧，我们肯定得跟sglang比的").
- **SGLang 0.5.22** (PyPI 2026-10-16; installed as `pyenv/sglang_0522` on 2026-10-22):
  - FDFO is on by default: the flag's help reads "Enable First-Done-First-Out (FDFO) scheduling for diffusion LLM inference. Enabled by default; use --no-dllm-fdfo to fall back to synchronous block scheduling." (`srt/arg_groups/fields/exec_.py`).
  - Its dLLM models are `llada2.py`, `sdar.py`, `sdar_moe.py` and `gemma4_diffusion.py`, and its dLLM algorithms (`srt/dllm/algorithm/`) `low_confidence`, `joint_threshold`, `joint_threshold_indel` and `gemma4_renoise`.
  - It has no Nemotron-Labs-Diffusion model: its Nemotron files are other families (`nemotron_h*.py`, `nemotron_nas.py`, `jet_nemotron.py`, `nano_nemotron_vl.py`).
- **SGLang's documentation** ([diffusion language models](https://docs.sglang.io/docs/supported-models/diffusion_language_models)):
  - It lists LLaDA2.0 (mini, flash), SDAR (8B-Chat, 30B-A3B-Chat) and DiffusionGemma (`google/diffusiongemma-26B-A4B-it`).
  - Under FDFO, "each request leaves the batch as soon as its block is resolved, instead of advancing in lockstep"; `--no-dllm-fdfo` falls back to synchronous lockstep scheduling.
- **SGLang 0.5.23** (2026-10-30; [release notes](https://github.com/sgl-project/sglang/releases/tag/v0.5.23)): no dLLM change. Its diffusion section is about image and video models.
- **PR #48943** ([sgl-project/sglang#48943](https://github.com/sgl-project/sglang/pull/48943), "[Feat] nemotron_labs_diffusion: Add AR and block-diffusion support"; by rystewart-nvidia, opened 2026-11-06, open, against main):
  - **What it adds:** native serving of `nvidia/Nemotron-Labs-Diffusion-8B` in AR mode and in block-diffusion mode with greedy decoding (`--dllm-algorithm NemotronFastDiffuser`), on Llama's layers and loading. Its example pins revision `16c67f0560b912e93e0cabb6e0c4f5c3086d95fc`, ours.
  - **Requirements:** "The new decoder requires FDFO; pipeline/context parallelism and attention DP are unsupported for diffusion". Decode uses CUDA graphs.
  - **Validation:** B200, H100, GB10 (DGX Spark) and GB200, the FA4 path on GB200 and B200; not on sm_120.
  - **GSM8K-200:** on GB10, AR 189 / 200 (94.5%) and block diffusion 185 / 200 (92.5%); on GB200, 94.5% and 188 / 200 (94%).
  - **Related:** [#49009](https://github.com/sgl-project/sglang/pull/49009) ("[Fix] dllm: Preserve requests across retraction") and [#49014](https://github.com/sgl-project/sglang/pull/49014) (self-speculative decoding). The coordinator's check of 2026-11-08 adds the tracking issue [#25802](https://github.com/sgl-project/sglang/issues/25802) and the stack's first PR [#25803](https://github.com/sgl-project/sglang/pull/25803), still open.
  - **Limits** (the same check): BF16 only, with no quantized loading; prefix caching and chunked prefill are disabled in block diffusion.
- **The port** (a git check on the CPU, 2026-11-08):
  - The PR is one commit, `6dda4e7d2` (2026-11-06), on main at `0afb736d0`: 21 files, +1,142 / −5.
  - Cherry-picked onto v0.5.22 (`baa9befa3`), 19 files apply cleanly.
  - `python/sglang/srt/configs/all_configs.py` does not exist in v0.5.22. Its registry is `configs/__init__.py`, so the PR's two lines (the `NemotronLabsDiffusionConfig` import and its `__all__` entry) go there by hand.
  - `test/registered/attention/unittests/dense/test_flashinfer.py` conflicts; it is a test only.
- **Plan** (`experiment.md` §6, item 8): one build, "SGLang 0.5.22 + PR #48943 (6dda4e7d2)", serves all five models.
  - The PR only adds a model, a dLLM algorithm, an attention backend and registry lines, so the LLaDA models and Diffusion-Gemma serve as on 0.5.22.
  - It lives in its own venv under `/scratch`, from a full checkout.
  - Checks: a CPU import test, then a GPU smoke test on Nemotron-8B, GSM8K-200 against 92.5% (GB10) and NF1's 0.920.
  - Fallback: the PR's own base (`0afb736d0`) + the PR for all five.
  - SGLang is compared at its own numerics (BF16), as the earlier SGLang 0.5.22 and vLLM 0.32.0 comparisons were.

**G. Nemotron-Labs-Diffusion's modes and the 8B** (read 2026-11-08; user: "nemotron不开self-spec但是用扩散模型，跑8Bdense模型").
- **The paper** ([arXiv 2607.05722](https://arxiv.org/abs/2607.05722)) describes a tri-mode model: AR, diffusion and self-speculation.
  - **Self-speculation:** "We append k mask tokens to the verified prefix ... The model denoises all k mask positions in parallel using the diffusion pathway, producing draft tokens". It then runs "a second forward pass over the draft tokens with causal attention, again reusing the prefix KV cache", and accepts "the longest prefix of draft tokens that passes the verification criterion".
  - **Where it pays:** "up to 3.3× speedup over AR on GB200" at batch size 1. It is "especially effective in low-concurrency settings", while "AR remains well suited for compute-bound high-concurrency scenarios".
  - **Accuracy:** for the 8B Instruct (its Table 5) the average is 63.61 in AR mode, 63.18 in diffusion mode (2.57 tokens per forward) and 62.81 with linear self-speculation (5.99).
  - **The abstract:** "Nemotron-Labs-Diffusion-8B decodes 6x more tokens per forward than Qwen3-8B with comparable accuracy, translating to 4x higher throughput on SPEED-Bench with SGLang on a GB200 GPU".
- **The 8B's card** ([nvidia/Nemotron-Labs-Diffusion-8B](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B)): dense, BF16. The modes are methods: `ar_generate()`, `generate()` with `block_length` (the example: `block_length=32, threshold=0.9`) and `linear_spec_generate()`. The family has 3B, 8B and 14B models (base, instruct and vision-language).
- **The local checkpoint** (`hf_cache`, revision `16c67f05`): 34 layers, hidden 4,096, intermediate 14,336, 32 / 8 heads, 262,144 positions, block 32, a vocabulary of 131,072. It ships `linear_spec_lora`, self-speculation's adapter. The 14B has 40 layers and hidden 5,120.
- **Our choice:** diffusion mode without self-speculation, because the experiments are heavy-load. The engine's self-speculative runners are not run.


## 53. Diffusion-Gemma's experts on a B200 (SM100): FlashInfer's CUTLASS MoE in BF16 and NVFP4, and the Triton table (2026-11-18; branch `sm100_gemma`; user: "可以先把MoE kernel优化了，做一个调优表并且实现BF16和W4A4，以及decode with prefill")

### 53.1 Why

- **The gap, measured on one B200 (GSM8K, about 645 output tokens, evalscope).** Runs in `experiments/vllm/outputs/` of the sm100 checkout, which is gitignored.
  - Concurrency 1: vLLM 0.40 s (`20261113_121919`), FluxServe FCFS 0.61 s (`20261116_154712`, `20261116_155837`).
  - Poisson 1–6 req/s, mean latency (s):
    - vLLM (`20261117_123351`): 0.54, 0.64, 0.96, 1.29, 1.99, 3.30.
    - FluxServe (`20261117_125207`): 0.82, 1.09, 1.74, 2.69, 4.98, 12.1; at 6 req/s it completes only 5.25 req/s.
- **The experts.**
  - vLLM's log: "Using FlashInfer CUTLASS Unquantized MoE backend out of potential backends: ['FlashInfer TRTLLM', 'FlashInfer CUTLASS', 'TRITON', 'BATCHED_TRITON']", with the autotuner's tactics for `trtllm::fused_moe::gemm1` / `gemm2`.
  - FluxServe's log: "Using default MoE kernel config ... E=128,N=704,device_name=NVIDIA_B200.json". The Triton kernel ran on its default tiles (BLOCK 64×64×32 for BF16 above E tokens), because the tree had no B200 table for this shape.
  - The experts are 45.7 of the model's ~50 GB. A forward of one canvas (256 tokens, top-8 of 128) touches every expert.

### 53.2 Prior art

- **vLLM** (the image `vllm-cu129.sif`, 0.26.1rc1.dev1133, read 2026-11-18):
  - `model_executor/layers/fused_moe/oracle/unquantized.py` orders the CUDA backends FlashInfer TRTLLM, FlashInfer CUTLASS, Triton, and moves both FlashInfer backends to the back on SM90.
  - `experts/trtllm_bf16_moe.py` takes SiLU and ReLU² only (`_supports_activation`), so Gemma's GELU (tanh) falls to CUTLASS.
  - `experts/flashinfer_cutlass_moe.py` takes GELU_TANH on SM90, SM100 and SM120. For BF16 it passes `quant_scales=[]` and the BF16 weights. `convert_to_unquantized_kernel_format` swaps w13 to [w3; w1] (`swap_w13_to_w31`). Its NVFP4 branch is the same on SM100 and SM120: the quantization scales, `int32` views of the block scales, and weights viewed as `long`.
  - `experts/trtllm_nvfp4_moe.py` (SM100 family only) takes GELU_TANH. It is not built here; see 53.5.
- **FlashInfer 0.6.18** (the B200 venv):
  - `cutlass_fused_moe` dispatches on the device's arch (`get_cutlass_fused_moe_module("100")`) and takes BF16 inputs.
  - `ActivationType.GegluTanh` is 8.
  - `autotune(tune_mode, cache=path)` loads tactics from a JSON file on entry, profiles only shapes it lacks, and writes new results back on exit. Serving maps a token count to the default power-of-two buckets, so the warm-up keeps those buckets.
- **This tree.**
  - `CutlassFp4Experts` (Section 39.3) already ran the NVFP4 experts on this kernel on SM120.
  - `convert_model_moe_fp4` refused every GPU but SM120 because b12x needs it.

### 53.3 As built (off by default; the Triton experts unchanged without the flags)

- **`--moe-bf16-backend {triton,cutlass}`** (default triton). `CutlassBf16Experts` (`layers/moe/fp4_b12x.py`) hands the layer's BF16 weights to `cutlass_fused_moe`:
  - FC1 is a swapped [up; gate] copy that replaces the layer's w13. FC2 is the layer's own tensor, so the experts take the memory they took before, as `check_experts_freed` sees it.
  - `quant_scales=[]`; GELU (tanh) runs as `GegluTanh`.
  - The tactics come from the autotuner in `warm()`.
  - SM90, SM100 and SM120. Not bitwise the Triton kernel's sums.
- **`--moe-fp4 w4a4 --moe-fp4-backend cutlass` on SM100.** The gate is per kernel family: b12x and W4A16 need SM120 / SM121, with a message that names the B200's flags; the CUTLASS NVFP4 MoE needs SM100 or SM120. The FlashInfer pin (0.6.18) binds b12x's shared workspaces only.
- **`--moe-autotune-cache PATH`** (either CUTLASS backend). FlashInfer's tactics file:
  - The first server on a GPU tunes and writes it; the next ones read it and pick the same tactics.
  - It is refused without a CUTLASS backend.
- **The shared code.** `_CutlassExperts` holds `run` and `warm` for both CUTLASS classes. The model loader converts when `converts_experts()` is true.
- **The Triton table.**
  - `experiments/vllm/tune_moe_gemma_b200.sbatch` runs `tools/moe/tune_moe.py` on a B200 for E = 128, N = 704, K = 2816, top-8, GELU (tanh).
  - M runs 256–8192 (canvases) and 16–128 (prefills), and the PRO 6000's table is timed there as the reference.
  - The job copies `E=128,N=704,device_name=NVIDIA_B200[_down].json` into `configs/triton_3_6_0/`. Not run yet.
- **Decode with prefill.** `experiments/vllm/configs/flux_fcfs_gemma_b200.sh` runs FCFS at R = B_f = 32 with plans of 2 forwards and `--scheduler-decode-with-prefill`, the 2026-11-08 design's baseline execution. `MOE` selects cutlass (default), tuned, triton or w4a4.
- **The evalscope script.** `evalscope_fluxserve.sh` takes `CONFIG` and `TAG`. It now puts its own checkout's `python/` first on `PYTHONPATH`, because the venv's fluxserve is an editable install of `~/osdi_sys/FluxServe-research`.

### 53.4 Tests (login node, CPU; 2026-11-18)

- `test_moe_fp4_b12x.py` (+4 CPU tests, the server-args test extended) runs against a fake FlashInfer whose kernel computes the MoE in [up; gate] order:
  - the BF16 experts keep the layer's function and their memory;
  - the bucket list and the tactics file reach `autotune`;
  - each kernel family accepts only its own GPUs;
  - the flag validation in `set_moe_fp4` and the server args.
- One GPU test (SM100 or SM120, two shapes) is skipped here. It compares the real kernel with the FP32 reference: BF16 within 1e-2 relative L2, W4A4 within 0.3. It also checks that the warm-up writes the tactics file.
- `test_launch_validation.py` (+2 refusals).
- Results: 20 passed and 5 skipped (GPU), and 17 passed.
- On a B200 (2026-11-18): the GPU test passed in jobs 51909212 (1,204 s, FlashInfer's SM100 CUTLASS MoE module JIT-built on first use: 266 objects), 51910739 and 51917844 (about 60 s each).

### 53.6 Measured on B200 (2026-11-18; GSM8K, evalscope Poisson sweeps of 120 s per rate, about 645 output tokens; FCFS at R = B_f = 32, plans of 2, decode with prefill unless named)

Mean latency in seconds per Poisson rate, replicas averaged (n runs), GSM8K accuracy from `gsm8k_acc.py` (1,319 prompts, no thinking), and the latency relative to vLLM's at the same rate. Every run completed every request. Jobs: vLLM 51909212, 51918670, 51918671; cutlass 51909212, 51918672; triton 51909212, 51910739; tuned 51910739; w4a4 51909212; cutlass:fo 51918673; cutlass:fo:g 51918674, 51918675; w4a4:fo 51918676; w4a4:fo:g 51918677; cutlass:fo:g:fc 51920573; cutlass:fo:g:kfv 51920574; cutlass:fo:g:kv8:gf8 51920575; w4a4:fo:g:kv8:gf8 51920576; w4a4:fo:g:kv8:gf8:fc 51920577. Variant letters: `experiments/vllm/b200_variant.sbatch`.

| config | n | 1 | 2 | 3 | 4 | 5 | 6 req/s | GSM8K | vs vLLM, rate 1 → 6 |
|---|---|---|---|---|---|---|---|---|---|
| vLLM 0.26 (`tp1_gemma_vllm.sh`) | 3 | 0.52 | 0.62 | 0.87 | 1.26 | 1.74 | 3.04 | 0.951 | 1.00 |
| w4a4:fo:g:kv8:gf8:fc | 1 | 0.42 | 0.51 | 0.62 | 0.74 | 0.89 | 1.08 | 0.946 | 0.81 → 0.36 |
| w4a4:fo:g:kv8:gf8 | 1 | 0.44 | 0.48 | 0.68 | 0.82 | 0.83 | 1.08 | 0.944 | 0.84 → 0.35 |
| cutlass:fo:g:fc | 1 | 0.48 | 0.51 | 0.66 | 0.76 | 0.96 | 1.29 | 0.943 | 0.93 → 0.43 |
| w4a4:fo:g | 1 | 0.47 | 0.51 | 0.65 | 0.85 | 0.99 | 1.21 | 0.946 | 0.89 → 0.40 |
| cutlass:fo:g (BF16) | 2 | 0.49 | 0.53 | 0.66 | 0.84 | 1.02 | 1.22 | 0.949 | 0.94 → 0.40 |
| cutlass:fo:g:kv8:gf8 | 1 | 0.48 | 0.58 | 0.70 | 0.81 | 0.97 | 1.23 | 0.953 | 0.92 → 0.41 |
| cutlass:fo:g:kfv | 1 | 0.47 | 0.54 | 0.69 | 0.83 | 1.01 | 1.31 | 0.952 | 0.89 → 0.43 |
| cutlass:fo | 1 | 0.48 | 0.57 | 0.68 | 0.88 | 1.12 | 1.44 | 0.949 | 0.92 → 0.47 |
| w4a4:fo | 1 | 0.48 | 0.56 | 0.74 | 0.96 | 1.18 | 1.55 | 0.953 | 0.93 → 0.51 |
| w4a4 | 1 | 0.69 | 0.85 | 1.21 | 1.87 | 2.43 | 3.32 | 0.948 | 1.32 → 1.09 |
| cutlass | 2 | 0.70 | 0.93 | 1.37 | 1.82 | 2.44 | 3.51 | 0.952 | 1.34 → 1.15 |
| tuned (Triton, B200 table) | 1 | 0.86 | 1.20 | 1.90 | 2.46 | 3.09 | 4.05 | 0.948 | 1.65 → 1.33 |
| triton (default tiles; the earlier B200 engine's experts) | 2 | 0.85 | 1.18 | 1.81 | 2.69 | 4.19 | 9.25 | 0.952 | 1.64 → 3.04 |

- **What closed the gap.** The CUTLASS MoE first, then the fused layer kernels. The CUTLASS MoE took rate 6 from 9.25 s to 3.51 s against Triton's default tiles. The fused layer kernels then took every rate's latency down by 30–60% at the same experts: cutlass to cutlass:fo, or cutlass:fo:g with the graphs. The B200 Triton table helps only above 4 req/s.
- **Against vLLM.** BF16 at vLLM's numerics (cutlass:fo:g) is 6% faster at 1 req/s and at 40% of vLLM's latency at 6 req/s. The research engine's numerics (W4A4, FP8 KV, attn512 E4M3, fused commit) give 0.81 → 0.36. Throughput at 6 req/s is 5.9 req/s against vLLM's 5.83.
- **Small or within noise.** Replicas of one configuration differ by up to 0.05 s at a rate, about 5–7%. Within that:
  - decode graphs at every row count help at 5–6 req/s (10–15%);
  - the fused commit helps at 4–5 req/s;
  - K from V and FP8 KV with BF16 experts show no clear gain at these short contexts.
- **Accuracy.** GSM8K stays at 0.943–0.953 in every configuration, against vLLM's 0.948–0.953. That is one standard error (about 0.006) around each other.

### 53.5 Not done (the user's call)

- **Identical texts one request at a time** (Section 2, rule 4): not run. GSM8K holds for every configuration (53.6).
- **FA4's SM100 path for the attention layers.** The sliding layers on the hd256 2-CTA kernel and the full layers as FA4 MLA, from FLX-OSS `dev/diffusion-gemma-fa4` (5af7c36, 1f0d563) on the flash-attn-dllm fork (`gemma-hd256-local`, 2dc319e, the B200 venv's FA4). It is not in this repository; porting it means about 1,500 lines with its tests, as code (Section 2, rule 6).
- **FlashInfer's TRT-LLM NVFP4 MoE.** `trtllm_fp4_block_scale_routed_moe` runs on SM100 only and takes GELU (tanh) in vLLM. It needs the TRT-LLM weight shuffle; a candidate after the CUTLASS W4A4 numbers.
- **The other B200 levers from the same survey:**
  - `--fused-ops all` (portable Triton kernels);
  - decode graphs at every row count;
  - FA4's SM100 path from `dev/diffusion-gemma-fa4`;
  - more than 32 residents.

## 54. Diffusion-Gemma's attention on a B200 (SM100): the sliding layers on FA4's head_dim-256 kernel and the full layers as FA4 MLA (2026-11-18; branch `sm100_gemma`; user: "FA4我记得我当时不是也移植了吗？不过移植过来是可以的，然后针对B200还可以做哪些优化呢")

### 54.1 Why

- **The profile** (jobs 51931053–56, `FLUX_TORCH_PROFILE` on `cutlass:fo:g`, per forward): the sliding layers (FlashInfer's own modes, `--fused-ops mask`) took 1.85 ms at concurrency 1 and 5.4 ms at 32; attn512 (the full layers, `--fused-ops attn512`) 6.2 ms at 32, about 9% of the B200's BF16 peak. Together they are the largest share of a forward after the GEMMs.
- **attn512 is portable Triton** written for SM120, and FlashInfer's BF16 prefill path on SM100 is not FA4. The B200 has its own kernels for both layer kinds in the flash-attn-dllm fork the venv already carries.

### 54.2 Prior art

- **FLX-OSS `dev/diffusion-gemma-fa4`** (read 2026-11-18 in `~/pr-branch/FluxServe`):
  - 5af7c36 "feat: add fa4 for gemma": the sliding layers on FA4's SM100 hd256 kernel through `flash_attn_varlen_func` with `seqused_k`, a page table and `window_size` (W-1, W-1) for a canvas, (W-1, None) causal (`diffusion_gemma_window.fa4_window_kwargs`, per_query mode). It requires the whole cache at page size 128 (`FA4_SLIDING_PAGE_SIZE`, "the SM100 hd256 TMA page") and runs one phase per forward.
  - 1f0d563 "feat: run gemma full-attention layers as fa4 mla": a full layer whose K is c * RoPE(V) caches only the rotated dims of K (k_pe) and calls FA4 with `q = q[R]`, `qv = q` with R zeroed, `softmax_scale = scale * c`, causal for prefill and commit.
  - Measured there: +0.5% end to end on GSM8K and +4.9% at 4K prompts (Section 53.5).
- **The fork** (FLX-OSS/flash-attn-dllm `gemma-hd256-local` at 2dc319e, installed in the B200 venv as `flash_attn.cute`; flux-kernel's vendored copy is the SM120 FP8 tree and has neither kernel path):
  - `sm100_hd256_2cta_fmha_forward.py` takes local windows, varlen queries (`cu_seqlens_q`, `seqused_q`), split KV and paged KV, but "supports TMA paged KV only (page_size must equal tile_n=128)".
  - `interface._flash_attn_fwd`: an MLA call with a 128-wide rope part (`qv`, head_dim 128 and head_dim_v 512) is 2CTA-only (`mla_rope128`); the MLA 2CTA kernel's `tile_n` is 128, and its pages load by TMA when they are 128 tokens.
  - Its docstring: rows past `seqused_k` in a sequence's last TMA page are loaded and must be finite.
- **This tree.** Section 49 put the sliding layers on our SM120 FA4 over the E4M3 cache, reading the 256-token pages as they are (`GemmaFA4View`, `fa4_mixed_causal`, a static view per decode graph, `probe_diffusion_gemma_fa4`). Section 53's `--gemma-full-k-from-v` keeps exactly the K cache MLA reads (RoPE(v-hat) on the pairs 0..63 and 256..319).
- **Followed and adapted.** FLX-OSS's kernel calls and window arguments as they are. Adapted: (1) no engine page-size change: a 256-token page is two TMA pages of a view of the cache (`[pages, 256, H, D]` as `[2 * pages, 128, H, D]`, page p as 2p and 2p + 1); (2) Section 49's view, mixed causality, decode-graph static views and probe instead of FLX-OSS's per-phase metadata; (3) MLA on the K-from-V cache that `--gemma-full-k-from-v` already writes.

### 54.3 As built

- **`--gemma-sliding-attention fa4` on SM100** (`_SLIDING` `kv_dtype` BF16, `tma_page` 128): the runner takes FA4 by the GPU, SM120 with the E4M3 cache as before or SM100 with the BF16 cache, and refuses another GPU, cache or a page size that is not a multiple of 128. `_fa4_rows` expands the page table into TMA pages; `_attend_fa4` views the cache and passes the BF16 query; `load_fa4_sm100_varlen_func` loads the fork and checks for `window_left_anchor` and `qv`. A forward on pages that are not whole TMA pages (the start-up probes' small pages) stays on FlashInfer with a warning. The launch check no longer ties `fa4` / `auto` to `--kv-cache-dtype fp8_e4m3`; `fi8` still needs it.
- **`--gemma-full-mla`** (needs `--gemma-full-k-from-v` and the BF16 cache; SM100): `_attend_fa4_mla` runs the K-from-V layers as MLA (`q_pe` 128 wide over the K cache, `qv` 512 over V, scale times c) over the same TMA pages. A forward MLA cannot take runs attn512 with a warning.
- **The SM100 call** (`_fa4_sm100`, `fa4.fa4_sm100_forward`; 54.7): the fork's `_flash_attn_fwd` without its autograd wrapper, its compiled kernel recorded at a forward's first layer and replayed by the others, and a forward whose rows differ in causality as two calls into one output (the view's `split_lens`), with no merge. A decode graph carries a static MLA view (`gemma_fa4_mla_static_view`, refreshed in `_copy_gemma_metadata`) and then no attn512 plan. `probe_diffusion_gemma_fa4_mla` compiles the non-causal, causal and mixed calls before any graph is captured.
- **Configs:** `flux_fcfs_gemma_b200.sh` `SLIDING=fa4` (variant letter `fa`).
- **Benchmarks:** `experiments/vllm/bench_gemma_sliding_b200.py` (writes a `--gemma-sliding-table` candidate) and `bench_gemma_full_b200.py`; `experiments/vllm/b200_fa4_check.sbatch` runs the GPU tests and both.

### 54.4 Tests

- CPU (login node), against `fa4_sm100_fake.py` (the fork's forward with its interface's contract and call convention, so that the recording and the replay run as on the GPU): `test_diffusion_gemma_fa4_sm100.py` (19: TMA pages against the custom mask on every row kind, mixed rows into one output, a forward's later layers replaying its first call, a call the replay does not understand, the static view, the probe, the configuration, the loaders and the runner), `test_diffusion_gemma_fa4_mla.py` (12: MLA against attn512's attention, later layers replaying with their own factor c, the fallbacks, the static view without an attn512 plan, the probe, the runner), `test_launch_validation.py` (+7). With the Section 49 FA4 and fi8 tests and the launch tests: 99 passed; the other Gemma attention and graph-runner files: 336 passed, 39 skipped.
- B200: `test_diffusion_gemma_fa4_sm100_gpu.py` (15) and `test_diffusion_gemma_fa4_mla_gpu.py` (11), 26 passed in job 51935978 (the first version's 11 + 9 in jobs 51932793 and 51933508): FA4 against FlashInfer's custom mask and MLA against attn512 (relative L2 below 1e-2) on denoising, committing, prefill (fresh and chunked) and mixed rows over permuted pages with the model's geometry (16 / 8 heads, head_dim 256, window 1024; 16 / 2 heads, head_dim 512, K 128); both against fp32; 2 and 4 KV splits; a forward's later layers replaying the recorded kernel, bit for bit a call of their own; captured CUDA graphs replayed after their views were refreshed, one of them with replays inside the capture.

### 54.5 Kernel times on a B200 (job 51932793; one sliding layer, GPU time per call in µs; decode rows of a 256-token canvas with 300–1,300 keys)

| forward | FA4 | FA4, 2 splits | FA4, 4 splits | FlashInfer, own modes (today's) | FlashInfer, custom mask |
|---|---|---|---|---|---|
| decode, 1 row | 22.9 | 27.4 | 27.0 | 44.0 | 69.0 |
| decode, 4 rows | 24.4 | 52.2 | 68.2 | 73.1 | 127.3 |
| decode, 8 rows | 44.1 | 103.2 | 142.0 | 133.8 | 246.7 |
| decode, 16 rows | 83.5 | 194.9 | 275.7 | 214.8 | 389.0 |
| decode, 32 rows | 145.7 | 365.6 | 505.9 | 391.7 | 718.3 |
| prefill, 1,024 tokens | 22.6 | 52.9 | 67.4 | 60.3 | 110.0 |
| prefill, 4,096 tokens | 96.3 | 203.7 | 277.2 | 231.7 | 1,512.9 |

- FA4 without splits is 1.9–3.0× faster than FlashInfer's own modes at every size; splits only cost here (keys within the window are few), so the server takes `fa4` without a table.
- 25 sliding layers at 16–32 rows: about 2.1–3.6 ms a forward instead of 5.4–9.8 ms (an estimate from these kernel times).

### 54.6 The first end-to-end runs: slower (2026-11-18; jobs 51932892–97 and 51933621–24, each variant on its own B200, from frozen snapshots of the tree)

GSM8K evalscope Poisson sweeps as Section 53.6 (mean latency in seconds; `fa` the sliding layers on FA4, `mla` the full layers as FA4 MLA; vLLM the three runs of 53.6):

| config | 1 | 2 | 3 | 4 | 5 | 6 req/s | GSM8K |
|---|---|---|---|---|---|---|---|
| vLLM | 0.52 | 0.62 | 0.87 | 1.26 | 1.74 | 3.04 | 0.951 |
| cutlass:fo:g (rerun beside these) | 0.53 | 0.55 | 0.68 | 0.82 | 0.99 | 1.30 | 0.949 |
| cutlass:fo:g:fa | 0.52 | 0.62 | 0.81 | 1.02 | 1.23 | 1.45 | 0.948 |
| cutlass:fo:g:mla | 0.51 | 0.56 | 0.72 | 0.92 | 1.12 | 1.31 | 0.946 |
| cutlass:fo:g:fa:mla | 0.49 | 0.56 | 0.81 | 0.93 | 1.27 | 1.33 | 0.954 |
| w4a4:fo:g:fc | 0.45 | 0.52 | 0.64 | 0.71 | 0.92 | 1.10 | 0.950 |
| w4a4:fo:g:fc:fa | 0.44 | 0.50 | 0.67 | 0.81 | 1.03 | 1.21 | 0.951 |
| w4a4:fo:g:fc:fa:mla | 0.40 | 0.51 | 0.68 | 0.85 | 1.04 | 1.24 | 0.957 |

- **The GPU did less** (profiles at concurrency 32, 51931054 against 51933624): attention 3.5 ms a forward (FA4 2.6, MLA 0.8) against 11.6 (FlashInfer 5.4, attn512 6.2).
- **The host did more.** At concurrency 32 no forward is a decode graph's (decode with prefill and committing rows make every forward eager), and the host's launch time rose from 37 to 57 ms a forward (`FLUX_PLAN_TIMING`), above the GPU's 89 ms of work once its waits are counted. On a B200 node (job 51935615): `flash_attn_varlen_func` takes 88 µs of host time a call (75 for MLA), `_flash_attn_fwd` 64, the compiled kernel's own call 4.8 (4.1), FlashInfer's `run` 16.9. A forward made up to 60 such calls (25 sliding and 5 full layers, two calls each where the rows differ in causality), and `fa4_mixed_causal` added about ten small kernels a layer and a full-output `torch.where` (2.4 ms of GPU a forward).
- **Concurrency 1** (51932896 against 51931053): attention 0.98 against 1.85 ms a forward, the wall time unchanged at 15.0 ms: the forward waits on the host (GPU busy 65–70%).

### 54.7 The fix: one interface call a forward and kind, one output for mixed rows

- **Replayed calls** (`fa4.fa4_sm100_forward`, `replay`): a forward's layers call FA4 with the same lengths, page table and flags, only q, k, v (qv), the output and the scale differing. The forward's first call of each kind goes through `_flash_attn_fwd` with its compile cache wrapped (`_record_fa4_call`), which records the compiled kernel and its arguments; `_replay_entry` finds q, k, v, qv and the output in them by address and shape and the scale as the only float, and the forward's other layers call the kernel with theirs in place. A call that is not understood (two kernels, a tensor found twice, a split call) takes the interface every time. The kernel and its arguments are the interface's, so a replay is bit for bit the call through the interface (GPU test).
- **Mixed rows** (`_split_lens`, `_fa4_sm100`): the view holds both calls' `seqused_q` / `seqused_k` (a row's lengths in its own call, 0 in the other's), made once a forward from the host's metadata; both calls write one output, and a row whose `seqused_q` is 0 is left as it is (checked on the B200: NaN-filled rows of the other call stay NaN, and the result equals the merged one), so the merge and the per-layer helper kernels go.


### 54.8 Measured with the fix (2026-11-18; jobs 51936102–08, snapshot `sm100_gemma_fa4r_20261118`, each variant on its own B200)

| config | 1 | 2 | 3 | 4 | 5 | 6 req/s | GSM8K | vs vLLM, rate 1 → 6 |
|---|---|---|---|---|---|---|---|---|
| vLLM (53.6) | 0.52 | 0.62 | 0.87 | 1.26 | 1.74 | 3.04 | 0.951 | 1.00 |
| w4a4:fo:g:fc:fa:mla | 0.38 | 0.44 | 0.53 | 0.63 | 0.76 | 0.94 | 0.954 | 0.72 → 0.31 |
| w4a4:fo:g:fc | 0.42 | 0.46 | 0.57 | 0.70 | 0.82 | 1.05 | 0.947 | 0.80 → 0.35 |
| cutlass:fo:g:fa | 0.46 | 0.47 | 0.58 | 0.70 | 0.84 | 1.04 | 0.949 | 0.89 → 0.34 |
| cutlass:fo:g:fa:mla | 0.46 | 0.52 | 0.68 | 0.84 | 0.95 | 1.17 | 0.949 | 0.88 → 0.39 |
| cutlass:fo:g:mla | 0.48 | 0.53 | 0.71 | 0.84 | 0.95 | 1.19 | 0.955 | 0.93 → 0.39 |
| cutlass:fo:g (rerun beside these) | 0.52 | 0.55 | 0.69 | 0.89 | 1.17 | 1.42 | 0.945 | 0.99 → 0.47 |

- **Concurrency 32** (profile 51936108, `cutlass:fo:g:fa:mla`, against 51931054 and the first version's 51933624): the host's launch time 41.5 ms a forward (37.2 without FA4, 56.7 in the first version), copies and elementwise kernels 1.3 ms (0.8; 4.1), attention 3.6 ms (11.6): the hd256 kernel 2.8 ms, MLA 0.9, its query split 0.3.
- **The sliding layers on FA4** take 12–28% off the rerun baseline at every rate. With BF16 experts they bring the latency to 0.89 → 0.34 of vLLM's; with the research engine's W4A4 experts and fused commit, FA4 and MLA give 0.72 → 0.31.
- **MLA** takes 8–19% off the baseline at 4–6 req/s, but not on top of the sliding layers' FA4. With two more runs of each (jobs 51937176–79, every run on its own node), three runs averaged:

  | config | 1 | 2 | 3 | 4 | 5 | 6 req/s | GSM8K |
  |---|---|---|---|---|---|---|---|
  | cutlass:fo:g:fa (n = 3) | 0.45 | 0.48 | 0.59 | 0.74 | 0.88 | 1.06 | 0.948 |
  | cutlass:fo:g:fa:mla (n = 3) | 0.45 | 0.51 | 0.66 | 0.80 | 0.92 | 1.11 | 0.950 |

  Run by run the spread within a configuration is ±5–8% (`fa`: 1.04, 1.04, 1.10 s at 6 req/s; `fa:mla`: 1.17, 1.07, 1.09); `fa` stays ahead at 2–3 req/s (0.58–0.62 against 0.63–0.68 s at 3 req/s), and the two overlap at 4–6. Work per block is the same (10.6–10.7 row-forwards a block in every profile), so MLA's numerics do not add denoising steps.
- **At saturation MLA pays** (profiles at concurrency 32 after the profiler's window, 51938564 `fa` against 51938565 and 51936108 `fa:mla`, 51931054 the baseline): 100.8 against 91–92 ms a forward (baseline 104.1), 27.0 against 30.1–30.2 blocks/s (26.6), the host's launch time 30.8 against 24.1–24.7 ms a forward: without MLA the full layers still run attn512 in the eager forwards (7.5 ms a forward).
- **W4A4 experts with the fused commit** (51938561 `fa`, 51936106 and 51938562 `fa:mla`, the last two runs on one node):

  | config | 1 | 2 | 3 | 4 | 5 | 6 req/s | GSM8K | vs vLLM, rate 1 → 6 |
  |---|---|---|---|---|---|---|---|---|
  | w4a4:fo:g:fc:fa:mla (n = 2) | 0.36 | 0.43 | 0.52 | 0.63 | 0.73 | 0.90 | 0.955 | 0.70 → 0.30 |
  | w4a4:fo:g:fc:fa | 0.38 | 0.43 | 0.52 | 0.68 | 0.76 | 0.89 | 0.955 | 0.74 → 0.29 |

- Job 51937180 (`w4a4:fo:g:fc:fa`) did not run: its port was taken on the node (`Port 37180 is still in use`); 51938561 repeated it, and `b200_variant.sbatch` now takes a free port when its own is taken.
- **The configuration.** `flux_fcfs_gemma_b200.sh` runs the sliding layers on FA4 by default (`SLIDING=fa4`): the fastest setting at vLLM's numerics (BF16 experts, BF16 KV), 0.87 → 0.35 of vLLM's latency. MLA stays opt-in (`KFROMV=1 FULLMLA=1`): it pays at saturation and with W4A4 experts, not below saturation with BF16 experts.
- **Accuracy**: GSM8K 0.945–0.955 in every configuration (vLLM 0.948–0.953).

## 55. Diffusion-Gemma's committing forwards in decode graphs on a B200 (`--gemma-mixed-graphs`; 2026-11-18; branch `sm100_gemma`; user: "把第一个优化了吧", the first of the next B200 levers: the GPU waiting on the host at low concurrency)

### 55.1 Why

- **Concurrency 1** (profile 51932896, `cutlass:fo:g:fa`, its trace): a decode forward replays its graph every 11.6 ms (median) over 9.9 ms of kernels. The host's work between the forward's one read and the next graph's first kernel takes 1.0 ms (median), of which `cudaGraphLaunch` itself 0.66 ms (a graph of about 670 kernels). A forward at a block's end is another matter: the commit forward (the canvas written into the KV) runs eagerly, `_gemma_decode_forward` sending phase "commit" to `_forward_model`, and its cycle takes 45–47 ms over 19 ms of kernels (152 eager `aten::linear`, 25 FA4 calls, the MoE's host work), about 34 ms more than a graph cycle. One commit in about eleven forwards is about 2.9 ms a forward, a fifth of the time at concurrency 1.
- **Above concurrency 1** a committing row shares its forward with denoising rows (a mixed forward), and `DiffusionGemmaPlanModel.forward` runs every mixed forward eagerly: at concurrency c about 1 - (10/11)^c of the forwards (17% at 2, 44% at 6), and at concurrency 32 all of them (no decode graph replayed in profile 51931054).
- The eager commit was a memory choice ("retaining a full logits graph for it roughly doubles graph memory with little replay benefit"); on a B200 the memory is there.

### 55.2 Prior art

- **vLLM** captures FULL decode graphs and runs prefills and mixed batches eagerly or piecewise (`cudagraph_mode` FULL_DECODE_ONLY in `tp1_gemma_vllm.sh`); its attention backends give each request of a batch its own causal flag through per-request lengths in one kernel, so a mixed batch needs no second graph.
- **This tree.** Section 49's decode graphs carry a static FA4 view and refuse a forward whose rows' causality differs from the capture's; attn512 takes a causal flag a row in one launch (Section 45 era) and its static plan refreshed only the key lengths; Section 54.7's eager mixed path already runs SM100 FA4 as two calls into one output with per-call lengths.
- **Followed and adapted.** vLLM's per-request lengths in place of a per-forward mask: a mixed graph's static view holds the rows' causality and both calls' `seqused_q` / `seqused_k`, refreshed at every replay, so one graph a bucket serves every pattern of committing and denoising rows.

### 55.3 As built (off by default; without the flag every path is as before)

- **`--gemma-mixed-graphs`** (needs `--use-decode-cuda-graph`, `--gemma-sliding-attention fa4` on SM100 and `--gemma-full-k-from-v`; refused otherwise by the launch check and the runner): a forward with committing rows, alone or next to denoising rows (the fused commit's included), builds its embeddings (denoising rows with self-conditioning, committing rows plain) and replays a mixed graph (`_gemma_decode_forward` phase "mixed"); the head covers every row, so a live row's logits row is its own (`logit_pos` None).
- **Each row's causality in the graph.** Sliding layers: a mixed static view (`_static_view`, `mixed=True`: `row_causal` and `split_packed` [4, rows], one pinned copy a replay; `_copy_view`), two FA4 calls into one output. Full layers: the MLA view likewise, or attn512 with K from V, whose static plan now refreshes its causal flags (`copy_gemma_attn512_plan`). FlashInfer's graph attention, planned for denoising rows, never serves a mixed graph: `gemma_mixed_graph_ok` sends a forward the graph cannot take (queries not ending at their keys, pages not whole TMA pages) to the eager path.
- **Capture.** `_capture_gemma_buckets` captures each bucket's mixed graph at start-up next to its denoising graph (64 graphs for 32 buckets; `gemma_max_entries` twice the buckets).
- **Configs.** `flux_fcfs_gemma_b200.sh` `MIXEDGRAPHS=1`; variant letter `mg`.

### 55.4 Tests

- CPU: a mixed view captured with one row committing and replayed with other patterns gives the eager attention (sliding layers and MLA, the fake FA4 of `fa4_sm100_fake.py`); attn512's static plan takes each replay's causal flags; `gemma_mixed_graph_ok`; the runner's and the launch's refusals (+4 in `test_launch_validation.py`). 107 passed with the Section 49 and 54 tests; the other Gemma attention and graph-runner files 336 passed, 39 skipped.
- B200 (job 51942863): 29 passed, among them a captured mixed graph replayed with rows of every causality pattern against the eager forward and FlashInfer's custom mask (sliding layers), attn512 (MLA) and fp32 (attn512 with K from V).

### 55.5 Measured on B200 (2026-11-18/19; snapshot `sm100_gemma_mg_20261119`)

- **Concurrency 1** (profile 51942938, `cutlass:fo:g:fa:mla:mg`, against 51931053 the baseline and 51932896 `fa`; the warm-up and the profiler's window left out): a decode forward 10.30 ms (13.03, 12.36), and with the prefills and the gaps between plans 11.62 ms a decode forward (15.52, 15.13), 23% less than `fa`. No graph cycle in the trace runs eagerly: every cycle is 10–12 ms (the eager commit's were 45–47).
- **Concurrency 32** (profile 51942939 against 51938565 `fa:mla`): the host's launch time 3.5 ms a forward (24.7): the forwards replay graphs; the time a forward and the blocks a second stay those of `fa:mla` (93.0 against 91.9 ms, 29.7 against 30.2), the GPU's 66 ms being the bound there. The plans' eager prefill forwards (one in most plans with decode with prefill, about 22 ms of mostly host time for a short prompt) are the next host cost at this load.
- **The sweep** (51942935–36, two runs; GSM8K 0.955):

  | config | 1 | 2 | 3 | 4 | 5 | 6 req/s | vs vLLM, rate 1 → 6 |
  |---|---|---|---|---|---|---|---|
  | cutlass:fo:g:fa:mla:mg (n = 2) | 0.38 | 0.43 | 0.53 | 0.65 | 0.78 | 0.95 | 0.73 → 0.31 |
  | cutlass:fo:g:fa (n = 3, 54.8) | 0.45 | 0.48 | 0.59 | 0.74 | 0.88 | 1.06 | 0.87 → 0.35 |
  | cutlass:fo:g:fa:mla (n = 3, 54.8) | 0.45 | 0.51 | 0.66 | 0.80 | 0.92 | 1.11 | 0.87 → 0.37 |

  10–16% below `fa` at every rate, at vLLM's numerics (BF16 experts and KV).

## 56. Larger R and B_f on a B200 (2026-11-18; user: "我觉得B200上gemma的batch和r都可以变大，毕竟显存变大了")

### 56.1 As run

- `flux_fcfs_gemma_b200.sh` takes `R` (`--max-num-seqs`), `BF` (`--max-forward-batch`, default `R`: FCFS keeps R = B_f) and `SCHEDTOK` (`--max-scheduled-tokens`, default max(8192, 256 B_f): with decode with prefill the decode rows have a token budget of their own, 256 a canvas, so B_f 64 needs 16,384), with decode graphs at every row count to B_f; `GMU` sets `--gpu-memory-utilization`. Variant letters `rN`, `bfN`, `gmuNN`; `vllm:rN` runs vLLM at `--max-num-seqs N` (`MAXSEQS`, the run tagged `rN`).
- Poisson sweeps of 1–10 req/s (120 s each), every configuration on its own B200 (snapshot `sm100_gemma_batch_20261118`, jobs 51941859–65).

### 56.2 Results (mean latency in seconds; achieved throughput in parentheses where it falls short of the rate)

| config | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 req/s | GSM8K |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM, max-num-seqs 32 | 0.53 | 0.61 | 0.81 | 1.11 | 1.76 | 3.19 | 8.06 (6.32) | 17.9 (6.29) | 26.1 (6.34) | 34.5 | 0.954 |
| cutlass:fo:g:fa (R = B_f = 32) | 0.49 | 0.51 | 0.68 | 0.83 | 1.02 | 1.18 | 1.53 | 2.07 | 3.21 (8.72) | 7.69 (8.91) | 0.952 |
| cutlass:fo:g:fa:r48 | 0.46 | 0.49 | 0.60 | 0.70 | 0.91 | 1.12 | 1.36 | 1.82 | 2.94 | 6.05 (9.34) | 0.954 |
| cutlass:fo:g:fa:r64 | 0.45 | 0.49 | 0.59 | 0.72 | 0.84 | 1.06 | 1.33 | 1.86 | 2.56 | 63 failed | 0.951 |
| cutlass:fo:g:fa:r96 | 0.44 | 0.47 | 0.62 | 0.73 | 0.92 | 1.12 | 1.41 | 1.99 | 2.78 | 104 failed | 0.952 |
| cutlass:fo:g:fa:mla:r64 | 0.40 | 0.47 | 0.60 | 0.68 | 0.82 | 1.00 | 1.21 | 1.58 | 1.95 | 2.95 (9.68) | 0.946 |
| w4a4:fo:g:fc:fa:mla:r64 | 0.40 | 0.44 | 0.52 | 0.67 | 0.86 | 1.06 | 1.27 | 1.62 | 1.98 | 2.58 (9.69) | 0.958 |

- **vLLM saturates at about 6.3 req/s** (achieved throughput at 7–9 req/s), and its latency runs away from 7 req/s on. FluxServe at R = B_f = 32 holds to about 8.9 req/s; with B_f 64 and MLA to 9.7 req/s at 10 offered, with 2.6–3.0 s latency.
- **Below saturation (1–6 req/s)** a larger R changes little: the forwards hold few rows.
- **Larger B_f wants MLA**: without it the full layers run attn512 in the eager mixed forwards (3.3 ms a layer at 32 rows, 54.5), and at R = 64 and 96 such a forward ran out of memory at 10 req/s (`torch.OutOfMemoryError`, 6.62 GiB asked, 157.8 GiB held: the KV pool fills `--gpu-memory-utilization 0.8`), failing 63 and 104 requests. GSM8K needs about 4 pages a request, so `GMU` lowers the pool's share at large R.

### 56.3 Mixed graphs at larger R (2026-11-19; snapshot `sm100_gemma_mgbatch_20261119`, jobs 51944105–08; vLLM 51941865–66; Poisson 1–12 req/s, one run each)

| config | 1 | 2 | 4 | 6 | 8 | 10 | 11 | 12 req/s | peak req/s | GSM8K |
|---|---|---|---|---|---|---|---|---|---|---|
| vLLM, max-num-seqs 32 | 0.53 | 0.61 | 1.11 | 3.19 | 17.9 | 34.5 | – | – | 6.37 | 0.954 |
| vLLM, max-num-seqs 64 | 0.54 | 0.64 | 1.18 | 2.83 | 25.8 | 42.7 | – | – | 5.95 | 0.949 |
| cutlass:fo:g:fa:mla:mg (R = 32) | 0.39 | 0.44 | 0.66 | 1.02 | 1.65 | 3.42 | 7.50 | 13.7 | 9.94 | 0.946 |
| cutlass:fo:g:fa:mla:mg:r64:gmu60 | 0.38 | 0.42 | 0.65 | 0.97 | 1.57 | 3.43 | 5.37 | 10.8 | 10.37 | 0.954 |
| cutlass:fo:g:fa:mla:mg:r96:gmu60 | 0.39 | 0.43 | 0.64 | 0.95 | 1.61 | 3.12 | 4.98 | 9.67 | 10.74 | 0.945 |
| w4a4:fo:g:fc:fa:mla:mg:r64:gmu60 | 0.30 | 0.35 | 0.48 | 0.72 | 1.21 | 2.17 | 3.61 | 8.10 | 10.88 | 0.958 |

- Below 9 req/s R matters little; at 10–12 req/s R = 96 lifts the peak from 9.9 to 10.7 req/s (BF16), 1.7 times vLLM's 6.4. No request failed with `GMU=0.6` at R = 64 and 96.
- At 6 req/s FluxServe's latency is 0.30–0.32 of vLLM's with BF16 experts and 0.23 with W4A4 and the fused commit.

## 57. The eager prefill's host time (2026-11-19; user: "先做第一条吧": first cut the host's work of the eager prefill, before prefill graphs)

### 57.1 Where it goes

- A prefill forward is eager (the Gemma runner refuses prefill graphs). At concurrency 1 a plan's prefill of one short prompt took 22.6 ms (median, profile 51942938) of mostly host work over 2–3 ms of GPU work; at concurrency 32 most plans carry one (decode with prefill), about 7 ms of GPU idle a decode forward.
- `FLUX_PREFILL_PROFILE=<prefix>` (`metrics/prefill_profile.py`, off by default) runs cProfile around prefill forwards 21–40 of a server. On `cutlass:fo:g:fa:mla:mg` at concurrency 1 (job 51945715; times inflated by the profiler) per forward: FlashInfer's CUTLASS MoE wrapper 6.7 ms, of which its autotuner lookups (`choose_one`, two a call) 3.0 ms; 151 Triton launches 5.9 ms (about 35 µs each, mostly the JIT's binding and cache key); 150 `linear` calls 3.5 ms; allocations and `nn.Module` overhead about 2.5 ms; FA4 (replayed, Section 54.7) 1.3 ms.

### 57.2 The MoE's tactics once a forward

- FlashInfer's `cutlass_fused_moe` takes `profile_ids` (the two GEMMs' tactics) and then skips its autotuner. `_CutlassExperts.run` records the tactics the autotuner returns at a token count's first call (`_recorded_tactics` wraps `AutoTuner.choose_one` for that call) and passes them at the next calls of that count; the key holds the kernel's kind, the token count, dtypes, top-k, activation and the weights' shapes. Nothing is recorded while the autotuner tunes, the warm-up clears the record, and a call that does not make two lookups records nothing.
- Measured (job 51946171, concurrency 1): the prefill plan's median 19.8 ms (22.6), a decode forward 9.8 ms (10.3). CPU test: three layers of one forward look the tactics up once, a new token count again, tuning never records (`test_moe_fp4_b12x.py`); the GPU test checks a recorded call against a looked-up one bit for bit.

### 57.3 What is left

- 151 Triton launches (about 5 ms): the fused layer ops' kernels in flux-kernel. A launch could record the compiled kernel by its signature and call it directly (the JIT's binding, cache key and globals check skipped), about 20 µs a launch, about 3 ms a forward. The servers import flux-kernel from the venv's editable install (`~/osdi_sys/FluxServe-research`, the same sources as this tree), so it means running this tree's flux-kernel.
- `linear` (3 ms): cuBLAS's per-call cost at a new token count.
- Prefill graphs (the second option) would remove nearly all of it: about 17 of the 20 ms a prefill.

## 58. Nemotron's attention on a B200 (SM100): mixed rows into one output, replayed calls, FP8 KV, and a larger B_f (2026-11-19; branch `sm100_gemma`; user: "然后可以把3，4，5做了", items 3–5 of the Nemotron-14B list for a B200)

### 58.1 Why

- Nemotron-Labs-Diffusion-14B (40 layers, hidden 5,120, FFN 16,384, 32 query and 8 KV heads of 128, vocabulary 131,072) runs every linear layer (QKV / O projections, MLP, LM head) as a BF16 GEMM. FP8 serves two places only: the KV cache in E4M3 (`KVFP8=1`) and attention in E4M3 (on SM120 `FI8=auto` picks fi8 or FA4 per forward; fi8 is SM120's).
- Its runner already puts committing rows (causal) and denoising rows (bidirectional) in one forward, decode graphs included (`row_causal`, the `mixed` graphs). `FA4PagedAttention` computed them with `fa4_mixed_causal`: two calls, then a `torch.where` over the whole output, and about ten small kernels a layer.
- Every eager forward (prefill; any forward no graph serves) went through `flash_attn_varlen_func` at every layer: 64–88 µs of host time a call on a B200 (Section 54.6), 40 layers a forward, twice for mixed rows.
- A B200 has 180 GB against the RTX PRO 6000's 96, so B_f can grow from the campaign's 64 to 128.
- `--kv-cache-dtype fp8_e4m3` was refused off SM120 (`FA4DiffusionRunner` checked for flux-kernel's vendored SM120 FA4), although the flash-attn-dllm fork runs E4M3 on SM100.

### 58.2 Prior art

- The two mechanisms are Section 54.7's, made there for Diffusion-Gemma's head_dim-256 and MLA kernels; here they serve the fork's generic SM100 kernel (head_dim 128, 32-token pages read without TMA). Hoisting a forward's attention set-up out of its layer loop is what FlashInfer's wrappers do (`plan` once a batch, `run` a layer; github.com/flashinfer-ai/flashinfer) and what vLLM's FlashAttention backend does with FA3's scheduler metadata (computed once a batch by its metadata builder, `get_scheduler_metadata`, and passed to every layer; github.com/vllm-project/vllm, `vllm/v1/attention/backends/flash_attn.py`). FA4's interface has no such split, so the replay records the compiled call instead.
- The per-row causality is Section 13's (two FA4 calls over the same rows, each skipping the other's rows; adapted from vLLM's per-sequence causal flag); what changes is that both calls write one output, so the per-token select goes.

### 58.3 As built (SM100 only; SM120 and the other GPUs keep their path)

- `FA4PagedAttention.forward_packed` on SM100, when the fork's forward loads (`_sm100_fork`), goes through `_forward_sm100` and `fa4.fa4_sm100_forward`. `FLUX_FA4_SM100_FORWARD=0` keeps `flash_attn_varlen_func` (the path before, for comparisons).
  - Rows of one causality: one call a layer, replayed after the forward's first layer (key `("rows", causal)`).
  - Rows of both: `_mixed_lens` makes each call's `seqused_q` / `seqused_k` on the device once a forward (a row's lengths in its own call, 0 in the other's); both calls write one output (BF16 for E4M3 inputs); keys `("mixed", False)` and `("mixed", True)`. SplitKV with mixed rows keeps `fa4_mixed_causal`; a split call takes the interface every time.
  - The record lives on the forward's metadata (`_forward_record`; a frozen dataclass, set through `object.__setattr__`). A decode graph's static metadata serves warm-up forwards and then the capture, so a capture takes a record of its own (`_capturing`): its first layer's interface call, and the lengths that call reads, are made inside the graph, and every replay makes them again from the rows it writes. A record from the warm-up would have frozen the warm-up's lengths (every row denoising) into the graph.
  - E4M3: the interface hands E4M3 tensors to the kernel as bytes; a replay slot keeps the recorded dtype and views a layer's tensor as it (`_replay_entry`, slots `(index, dtype)`).
- FP8 KV on SM100: `fa4_supports_sm100_fp8` (the fork's forward loads and maps E4M3); `FA4DiffusionRunner` accepts `--kv-cache-dtype fp8_e4m3` on SM100 with it. `--fp8-attention-kernel fi8|auto` stays SM120's.
- Scripts: `experiments/vllm/configs/flux_fcfs_nemotron_b200.sh` (Nemotron-14B, FCFS at R = B_f = 64 by default, FP8 KV, `--decode-head-masked`, `--fused-ops qkv,norms`, plans of 2 with decode with prefill, decode graphs at every row count); `b200_variant.sbatch` `nemo[:bfN][:kv16][:old][:gmuNN][:m8b]`; `evalscope_fluxserve.sh` takes `MODEL_REPO`, `PERF_EXTRA` (Nemotron's template thinks only when asked: `'{}'`), `NUM_PER_POINT` and `NUM_MIN`; `bench_nemotron_fa4_b200.py`; `b200_fa4_check.sbatch` takes `GPU_TESTS` and `BENCH=nemotron`.

### 58.4 Tests

- CPU (login node): `test_fa4_sm100_adapter.py` (8, on the fake fork `fa4_sm100_fake.py`, which now takes E4M3 as the interface does): rows of both causalities as two calls into one output, each call's `seqused_q` a row's length or 0; a forward's later layers replaying (2 interface calls and 6 kernel calls for 3 layers of mixed rows); an E4M3 cache; a capture's own record after a warm-up whose rows differ; other GPUs keeping their path; no fork, no SM100 path. `test_diffusion_gemma_fa4_sm100.py`'s replay-entry test now checks the dtype slots, E4M3 bytes included.
- GPU (job 51951559, snapshot `sm100_nemotron_20261119`): 41 passed, the 29 of Diffusion-Gemma's FA4 and MLA and 12 new (`test_fa4_sm100_adapter_gpu.py`, Nemotron's geometry, 8 rows of 32 to 4,096 keys over permuted pages, BF16 and E4M3): a row whose `seqused_q` is 0 is left as it is (a sentinel survives); three layers of denoising, mixed and committing rows on the new path equal the old path bit for bit and fp32 within 1e-2 (BF16) and 6e-2 (E4M3) relative L2; a captured graph, warmed up on its static metadata over dummy rows, follows the rows written into it before each replay (two replays, the causal flags inverted between them), bit for bit against the old path.

### 58.5 Attention per forward on a B200 (job 51951560, `bench_nemotron_fa4_b200.py`; µs for the 40 layers' attention of one forward; mixed: every other row commits)

| cache | rows | keys | kind | graph, old | graph, new | eager, old | eager, new |
|---|---|---|---|---|---|---|---|
| BF16 | 1 | 512 | mixed | 1,203 | 473 | 10,386 | 1,372 |
| BF16 | 1 | 512 | denoise | 375 | 375 | 3,140 | 936 |
| BF16 | 64 | 512 | mixed | 3,307 | 1,596 | 10,284 | 2,012 |
| BF16 | 64 | 2,048 | mixed | 5,975 | 4,286 | 10,268 | 4,474 |
| BF16 | 64 | 2,048 | denoise | 4,227 | 4,265 | 4,221 | 4,163 |
| BF16 | 128 | 2,048 | mixed | 11,063 | 8,809 | 11,262 | 8,295 |
| E4M3 | 1 | 512 | mixed | 1,076 | 442 | 14,042 | 2,004 |
| E4M3 | 64 | 512 | mixed | 2,884 | 1,314 | 10,549 | 1,759 |
| E4M3 | 64 | 2,048 | mixed | 5,033 | 3,374 | 12,191 | 3,803 |
| E4M3 | 64 | 2,048 | denoise | 3,125 | 3,087 | 3,438 | 3,408 |
| E4M3 | 128 | 512 | mixed | 4,813 | 2,152 | 10,635 | 2,692 |
| E4M3 | 128 | 2,048 | mixed | 8,919 | 6,474 | 10,743 | 6,719 |

- **Mixed rows in a graph** (item 3): the merge and its helper kernels cost 0.6–2.8 ms of GPU a forward (16–69 µs a layer, more with more rows); one output takes 20–61% off a mixed forward's attention, most where the keys are short. A forward of one causality is unchanged (the same kernel; within 3%).
- **Eager forwards** (item 4): at 1–8 rows, 3.1–4.1 ms of host time a forward of one causality goes to 0.9–1.3 ms, and 10.3–14.0 ms for mixed rows to 1.4–2.3 ms; from there the GPU's work takes over (64 rows of 2,048 keys of one causality: 4.2 ms either way).
- **E4M3 against BF16** (new path, graphs): 7–9% less attention time at one row, 10–31% from 8 rows up, more with more rows and keys (half the bytes of keys and values).
- The full results are in the job's `nemotron_fa4_b200.json` (`experiments/vllm/outputs/fa4_check_51951560/` in the snapshot).

### 58.6 Served on a B200 (2026-11-19; jobs 51951561–66, snapshot `sm100_nemotron_20261119`, each variant on its own B200, one run each; GSM8K prompts without thinking, about 230 output tokens; closed loop at each concurrency, 5 requests a client and at least 64; FCFS at R = B_f, plans of 2, decode with prefill, the masked head, `--fused-ops qkv,norms`)

Requests per second (mean latency in seconds):

| variant | c = 1 | 32 | 64 | 128 | 256 | GSM8K |
|---|---|---|---|---|---|---|
| `nemo` (B_f 64, FP8 KV) | 1.35 (0.74) | 10.13 (2.84) | 10.28 (5.33) | 10.77 (10.57) | 11.02 (21.10) | 0.919 |
| `nemo:bf128` | 1.32 (0.76) | 10.05 (2.87) | 10.27 (5.52) | 10.71 (10.36) | 11.29 (20.89) | 0.914 |
| `nemo:kv16` (BF16 KV) | 1.33 (0.75) | 9.78 (2.91) | 10.92 (5.29) | 10.92 (10.35) | 11.31 (20.65) | 0.920 |
| `nemo:bf128:kv16` | 1.32 (0.75) | 9.54 (2.98) | 10.46 (5.40) | 11.48 (10.27) | 11.63 (20.32) | 0.914 |
| `nemo:old` (`flash_attn_varlen_func`) | 1.34 (0.74) | 9.62 (3.00) | 10.15 (5.58) | 10.06 (11.07) | 10.50 (22.00) | 0.920 |
| `nemo:bf128:old` | 1.34 (0.75) | 9.66 (2.99) | 9.81 (5.61) | 10.40 (10.76) | 10.82 (21.80) | 0.913 |

- **The server is bound by its GEMMs.** 32 clients already draw 10 req/s, 256 draw 11: a forward's time grows with its rows, so more rows a forward buy nothing. B_f 128 against 64 is within ±3% at every concurrency (one run each; GPUs differ by ±5–8%).
- **Items 3 and 4** (new against old path): +1–7% at B_f 64 and +3–5% at B_f 128 from 32 clients up, the same at one client (0.74–0.76 s: decode graphs of one causality, where the kernel is the same). Within the spread between GPUs for one run each, though all eight pairs point the same way; Section 58.5's kernel times are the measurement.
- **FP8 against BF16 KV:** the same within the spread at these short contexts (about 500 keys a row); GSM8K 0.919 against 0.920.
- **GSM8K by B_f:** 0.919–0.920 at B_f 64 and 0.913–0.914 at B_f 128, in all three pairs (1,212–1,214 against 1,204–1,205 of 1,319; the accuracy run holds 32 requests either way). One standard error of the benchmark is 0.0075, so it is not a finding; it is noted because the three pairs agree.
- **Next:** the linear layers' GEMMs (W8A8, Section 59).

## 59. Nemotron's linear layers as W8A8 FP8 GEMMs (`--linear-fp8 w8a8`; 2026-11-19; branch `sm100_gemma`; user: "感觉也可以把FP8 GEMM（W8A8) 做了，分别是sm120上做8B的FP8 GEMM,sm100上做14B的fp8")

### 59.1 Why

- Nemotron is dense: its 40 (14B) or 34 (8B) layers' four projections are BF16 GEMMs, about 25 GFLOP a token on the 14B, and Section 58.6 shows the server bound by them (32 clients already draw the peak; more rows a forward buy nothing). FP8 so far served the KV cache and attention only.
- Blackwell's tensor cores run E4M3 at twice BF16's rate, and an E4M3 weight is half the bytes a forward of few rows has to read.

### 59.2 Prior art

| system | what it does | link |
|---|---|---|
| vLLM, online quantization | `--quantization fp8_per_tensor`: a BF16 checkpoint's linear (and MoE) weights become E4M3 with one fp32 scale a tensor when the model is loaded, no calibration; the activations are E4M3 with one fp32 scale a tensor, made at every call (per token on Ada and Hopper). `fp8_per_block` (128×128 weight blocks, 1×128 activation groups) and `mxfp8` are its other FP8 schemes. The LM head is left out unless a target names it | [docs](https://docs.vllm.ai/en/latest/features/quantization/online.html) |
| vLLM, kernels | the FP8 `scaled_mm` linear kernels: CUTLASS (`ops.cutlass_scaled_mm`, sizes padded to multiples of 16), PyTorch (`torch._scaled_mm`, cuBLASLt) and FlashInfer backends, chosen per platform | [docs](https://docs.vllm.ai/en/v0.22.1/api/vllm/model_executor/kernels/linear/scaled_mm/) |
| FlashInfer 0.6.18 | `bmm_fp8` (per-tensor scales; backends cuBLASLt, cuDNN, CUTLASS on SM100 / SM120), `gemm_fp8_nt_groupwise` (1×128 groups), `mm_fp8` (TRT-LLM's low-latency kernel, small M, SM100) | installed package, `flashinfer/gemm/gemm_base.py` |
| vLLM, FP8 checkpoints | `Fp8LinearMethod`: static weight scale, dynamic or static activation scale, E4M3 only (`torch._scaled_mm`'s limit); Marlin's weight-only FP8 where the GPU has no FP8 tensor cores. The engine's `LinearBase` / `quant_method` layers have this structure, so a method object carries the W8A8 product here too | [docs](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/quantization/fp8/) |

- **Followed:** vLLM's online `fp8_per_tensor` (per-tensor weight scale at load, dynamic per-tensor activation scale, the LM head left BF16).
- **Adapted:** the activations' quantization is one reduction (`torch.aminmax`) and one Triton kernel (scale, saturate, round to nearest even, store E4M3), with the scale kept on the device, so that decode graphs capture it and requantize at every replay; the kernel is chosen by measurement on the two GPUs (Section 59.4).

### 59.3 As built (off by default; without the flag every linear layer is as before)

- `layers/quantization/fp8_linear.py`: `set_linear_fp8` (the runner, before the model is loaded), `convert_model_linear_fp8` (`model_loader.get_model`, after the weights and before the KV cache is sized): every unquantized `LinearBase` with a BF16 weight whose sizes are multiples of 16 gets `quantize_weight`'s E4M3 weight and scale (448 / the largest magnitude) as buffers and `Fp8LinearMethod`; its BF16 parameter is freed. The vocabulary head (`ParallelLMHead`, not a `LinearBase`) and the embeddings stay BF16.
- `Fp8LinearMethod.apply`: `quantize_activation` (the call's tensor, largest magnitude at 448) and the GEMM with both scales folded into its BF16 output. Backends (`--linear-fp8-backend`): `scaled_mm` (`torch._scaled_mm`, the default), `cutlass` / `cublas` / `cudnn` (FlashInfer's `bmm_fp8`); `emulated` (the dequantized operands in fp32) for CPU tests.
- A call's scale is its batch's, so a row's result depends on the rows it is computed with, as the engine's other batched FP8 and NVFP4 paths.
- Launch: `--linear-fp8 w8a8` is Nemotron's only (the other families' layers are not checked with it); `--linear-fp8-backend` needs it. `configs/flux_fcfs_nemotron.sh` (the renamed `flux_fcfs_nemotron_b200.sh`) takes `LINFP8=1`, `LINFP8BACKEND` and, for SM120, `FI8=auto`; `b200_variant.sbatch` the letters `w8`, `w8cut`, `fi8`, and `FLUX_KERNEL_PATH` (flux-kernel's vendored FA4 before the venv's fork on SM120).

### 59.4 The kernels on the two GPUs (jobs 51952440 on a B200 at the 14B's shapes and 51952441 on an RTX PRO 6000 at the 8B's; random operands; µs a call, eager, CUDA events; the first version of `bench_fp8_gemm.py`, whose quantization was torch ops)

| GPU | layer (in → out) | tokens | BF16 | `torch._scaled_mm` | FlashInfer cuBLASLt | CUTLASS | cuDNN |
|---|---|---|---|---|---|---|---|
| B200 | qkv 5,120 → 7,168 | 2,048 | 110 | 54 | 80 | 100 | 105 |
| B200 | o 5,120 → 5,120 | 2,048 | 71 | 36 | 80 | 73 | 100 |
| B200 | gate_up 5,120 → 32,768 | 2,048 | 423 | 243 | 255 | 580 | 240 |
| B200 | down 16,384 → 5,120 | 2,048 | 248 | 139 | 145 | 271 | 151 |
| B200 | gate_up | 256 | 75 | 40 | 76 | 72 | 103 |
| RTX PRO 6000 | qkv 4,096 → 6,144 | 2,048 | 326 | 200 | 202 | 184 | 203 |
| RTX PRO 6000 | o 4,096 → 4,096 | 2,048 | 200 | 130 | 132 | 112 | 133 |
| RTX PRO 6000 | gate_up 4,096 → 28,672 | 2,048 | 1,218 | 656 | 669 | 714 | 655 |
| RTX PRO 6000 | down 14,336 → 4,096 | 2,048 | 608 | 411 | 404 | 356 | 405 |
| RTX PRO 6000 | gate_up | 256 | 203 | 103 | 104 | 117 | 105 |

- **The FP8 GEMM is 1.5–2.0× the BF16 one** on both GPUs from 256 tokens up (B200: 1.6–2.1×; RTX PRO 6000: 1.5–2.0×), and at 32 tokens where the weight is large (gate_up on the RTX PRO 6000: 164 → 35 µs).
- **`torch._scaled_mm` is the default:** the fastest or within a few percent everywhere; FlashInfer's CUTLASS kernel is up to 2.4× slower on the B200's wide layers and 10–14% faster on three of the RTX PRO 6000's four at 2,048 tokens. FlashInfer's wrappers add 40–70 µs of host time a call eagerly.
- **The quantization must be fused:** as torch ops (abs, max, multiply, clamp, cast) it took 67–690 µs a call on the B200, as much as the GEMM saves (down at 2,048 tokens: 360 µs against 109 saved). Hence the one-reduction, one-kernel form.
- **Error:** 3.75% relative L2 a product on random operands (BF16: 0.17–0.3%), the same for every backend and with a scale per token and per output channel (`torch._scaled_mm` takes those on both GPUs): E4M3's three mantissa bits on both operands, not the scales' granularity.

### 59.5 The activations' quantization

- **Why it matters:** with the quantization as torch ops plus one cast kernel (the first served version: `torch.aminmax`, five scalar ops, a Triton cast), a layer's four W8A8 projections took 1.35× the BF16 ones at 32 tokens and 0.67× at 2,048 on a B200 (job 51953145), the quantization 20–98 µs a call in a graph against 6–29 µs for the small GEMMs.
- **Measured apart** (jobs 51953410 on a B200 and 51953411 on an RTX PRO 6000; µs a call in a graph): `torch.aminmax` alone 10–53 µs (B200) and 6–28 µs (RTX PRO 6000); a Triton kernel writing each 4,096-element block's largest magnitude 1.4–20 µs; the cast 1.4–30 µs. Block maxima, `amax` over them and the cast together: 4.7 µs at 32 × 5,120 and 20.9 µs at 2,048 × 16,384 on the B200 (11.2 and 42.7 with `aminmax`), 4.0 and 36.3 µs on the RTX PRO 6000 (8.2 and 35.5; its cast of 2,048 × 16,384 alone takes 60 µs once the tensors leave the cache).
- **As built:** `_block_absmax_kernel`, `Tensor.amax`, `_scaled_e4m3_kernel` (reads the maximum, scales, saturates, rounds to nearest even, stores E4M3 and, from its first program, the scale). Three launches, the scale never on the host.
- **The same codes as torch ops** but for values on a rounding boundary: the kernel divides 448 by the maximum in its own arithmetic, so the fp32 scale can differ in its last bit. The GPU test bounds the differing codes to 0.1% and to neighbouring codes.
- **Eager forwards:** Triton's JIT launch costs about 30 µs of host time (binding, cache key, globals check), twice a linear layer and 160 layers a forward. `_Launcher` keeps the compiled kernel the JIT returns at a specialization's first call (dtypes; pointers aligned to 16 bytes; a count that is not 1 and fits 32 bits) and launches it through `CompiledKernel[grid]` afterwards; any other call takes the JIT.

### 59.6 Tests

- CPU: `test_fp8_linear.py` (13): the weight's and the activations' largest magnitude at 448 and their dequantized values within 3%; an all-zero tensor; the converted layer on the emulated backend within 5% of its BF16 product, with and without a bias; the conversion frees the BF16 weight, leaves odd-sized layers and `nn.Linear`; `--linear-fp8-layers` picks the MLPs' or the attention's layers; the settings are checked. `test_launch_validation.py`: the flags reach the runner, need each other, and are refused off Nemotron.
- GPU, both cards (`test_fp8_linear_gpu.py`; jobs 51954158 on a B200 and 51954159 on an RTX PRO 6000, 30 passed each; 51954587 and 51954588 with the direct launch, 31 each): the kernels' codes against torch ops at three magnitudes; the compiled kernels launched directly after a specialization's first call, an unaligned tensor through the JIT, the same codes; `torch._scaled_mm` and FlashInfer's three backends within 5e-3 of the emulated product at the 14B's four shapes; any token count (1, 33, 137); a converted layer within 6% of its BF16 product at six shapes of both models; a captured graph replayed with activations 100× smaller and 50× larger equals the eager product bit for bit (the scale is made at every replay).

### 59.7 A layer's four projections in a graph (µs; `bench_fp8_gemm.py`; the quantization of Section 59.5 with `aminmax`, jobs 51953998 on a B200 and 51953999 on an RTX PRO 6000, whose test step failed on the bit-equality assertion that Section 59.5 replaces)

| GPU, model | tokens | BF16 | W8A8 | ratio |
|---|---|---|---|---|
| B200, 14B | 32 | 108 | 78 | 0.72 |
| B200, 14B | 256 | 145 | 103 | 0.71 |
| B200, 14B | 1,024 | 489 | 296 | 0.60 |
| B200, 14B | 2,048 | 961 | 560 | 0.58 |
| B200, 14B | 4,096 | 1,881 | 1,096 | 0.58 |
| RTX PRO 6000, 8B | 32 | 225 | 88 | 0.39 |
| RTX PRO 6000, 8B | 256 | 404 | 228 | 0.57 |
| RTX PRO 6000, 8B | 1,024 | 1,239 | 733 | 0.59 |
| RTX PRO 6000, 8B | 2,048 | 2,377 | 1,480 | 0.62 |
| RTX PRO 6000, 8B | 4,096 | 4,616 | 2,688 | 0.58 |

The B200's two attention projections are still slower at 32 tokens (qkv 10.4 against 8.3 µs, o 11.3 against 9.5): their BF16 GEMMs are short there, and the MLP's two carry the layer.

### 59.8 Served, first version (2026-11-19; snapshot `sm100_nemotron_w8a8_20261119`, the quantization as torch ops plus a cast; one run each, each on its own GPU; the protocol of Section 58.6)

Requests per second, output tokens per second, and the median output tokens; "capped": requests that reached the 2,048-token limit.

| variant | c = 1 latency | 32 | 64 | 128 | 256 | capped at 128 | GSM8K |
|---|---|---|---|---|---|---|---|
| B200, 14B, BF16 (51953147) | 0.74 s | 10.00 req/s, 2,209 tok/s, 200 | 10.15, 2,389, 206 | 10.41, 2,450, 200 | 10.78, 2,581, 203 | 3 / 640 | 0.912 |
| B200, 14B, `w8` (51953148) | 1.10 s | 9.81, 2,588, 220 | 9.76, 2,785, 222 | 10.47, 3,074, 220 | 11.19, 3,106, 220 | 16 / 640 | 0.912 |
| B200, 14B, `w8:bf128` (51953149) | 1.11 s | 7.94, 2,184, 230 | 9.54, 2,840, 228 | 11.73, 3,445, 228 | 11.90, 3,387, 224 | 15 / 640 | 0.913 |
| RTX PRO 6000, 8B, BF16 (`m8b:fi8`, 51953150) | 1.21 s | 5.39, 1,055, 160 | 6.25, 1,259, 162 | 6.35, 1,222, 159 | 6.23, 1,232, 162 | 1 / 640 | 0.887 |
| RTX PRO 6000, 8B, `m8b:fi8:w8` (51953151) | 0.94 s | 7.93, 1,512, 167 | 9.23, 1,848, 168 | 9.18, 1,794, 162 | 8.95, 1,770, 164 | 1 / 640 | 0.898 |

- **The 8B on SM120:** +45–48% requests a second from 32 clients up, 22% less latency at one client, GSM8K 0.898 against 0.887 (one standard error of the benchmark is 0.008), the outputs' length unchanged (medians 162–168 against 159–162 tokens).
- **The 14B on a B200:** +17–25% output tokens a second (41% with B_f 128 at 128 clients), GSM8K the same (0.912), but hardly more requests a second: the outputs are longer (median 220 against 200–206 tokens) and more requests run to the limit (2.5% against 0.5% at 128 clients). One client was slower (1.10 against 0.74 s) with this version's quantization.
- **The conversion** (server logs): 160 layers, 22.7 → 11.3 GiB (14B); 136 layers, 13.8 → 6.9 GiB (8B).
- **GSM8K's spread:** the BF16 14B gave 0.919 in job 51951561 and 0.912 here on the same configuration, so Section 58.6's 0.006 between B_f 64 and 128 is a run's spread.

### 59.9 Where the time goes on the B200 (profiles 51954160–63, snapshot `sm100_nemotron_w8a8c_20261119`: block maxima and the cast, the JIT's launch; `FLUX_PLAN_TIMING`, plans under 1 s)

| | BF16 | W8A8 |
|---|---|---|
| one client: a decode forward (plans without prefill) | 6.38 ms | 5.48 ms |
| one client: a plan with a prefill | 15.2 ms | 33.2 ms |
| one client: row-forwards a block | 14.15 | 14.57 |
| 64 clients, 60–64 rows: a decode forward (plans without prefill) | 45.7 ms | 29.9 ms |
| 64 clients: a forward of a plan with a prefill (the prefill's time spread over the plan's 2 forwards) | 52.1 ms | 42.3 ms |
| 64 clients: row-forwards a block | 14.32 | 14.72 |

- **A decode forward is 35% shorter at 60–64 rows** and 14% at one row; the BF16 profile's kernels are three quarters cuBLAS GEMMs (`nvjet_sm100_*`).
- **W8A8 adds no denoising steps:** 14.6–14.7 against 14.2–14.3 row-forwards a block. The longer outputs are more blocks a request, not more forwards a block.
- **The eager prefill pays for the quantization on the host:** a plan with a prefill takes 18 ms longer at one client (33.2 against 15.2 ms) and its prefill about 12 ms longer at 64 clients, where most plans carry one (decode with prefill): 320 JIT launches a forward. Hence `_Launcher` (Section 59.5).

### 59.10 Served on the B200 with the quantization of Section 59.5, and which layers (2026-11-19; jobs 51954536–38, snapshot `sm100_nemotron_w8a8d_20261119`: block maxima and the cast, `--linear-fp8-layers`; the 14B, FCFS at R = B_f = 64, one run each on its own B200; BF16: job 51953147 of Section 59.8)

Requests per second, output tokens per second, median output tokens:

| variant | c = 1 latency | 32 | 64 | 128 | 256 | capped at 256 | GSM8K |
|---|---|---|---|---|---|---|---|
| BF16 | 0.74 s | 10.00, 2,209, 200 | 10.15, 2,389, 206 | 10.41, 2,450, 200 | 10.78, 2,581, 203 | 7 / 1,280 | 0.912 |
| `w8` (all four projections) | 0.85 s | 10.00, 2,996, 206 | 12.46, 3,419, 219 | 11.82, 3,311, 220 | 12.04, 3,390, 212 | 23 / 1,280 | 0.907 |
| `w8mlp` (gate_up and down) | 0.60 s | 11.29, 2,821, 207 | 12.31, 3,021, 208 | 13.63, 3,366, 210 | 13.30, 3,315, 208 | 9 / 1,280 | 0.905 |
| `w8attn` (QKV and output) | 0.82 s | 8.25, 2,109, 210 | 9.48, 2,412, 210 | 9.64, 2,530, 206 | 9.79, 2,606, 208 | 18 / 1,280 | 0.918 |

- **The MLPs alone are the setting for the 14B:** +13–31% requests a second (11.3–13.6 against 10.0–10.8), 19% less latency at one client, the outputs' length about the BF16 engine's (median 207–210 against 200–206 tokens) and 0.7% of the requests at the limit (BF16: 0.5%). The MLPs' two projections are four fifths of a layer's GEMM work.
- **All four projections** give the most tokens a second (+31–43%) but no more requests than the MLPs alone: the outputs are longer (median 212–220) and 1.8% of the requests run to the limit. One client is slower than BF16 in this run (0.85 s; 0.75 s over the requests under the limit, with a median of 232 tokens against 200).
- **The attention's projections alone** gain nothing in requests (their BF16 GEMMs are a fifth of the work, and the B200's short ones are slower in FP8, Section 59.7) and carry most of the runaways (1.4% at the limit).
- **GSM8K** 0.905–0.918 against 0.912–0.919 for BF16 (two runs): within one standard error (0.008) of each other.
- **What the longer outputs are:** more blocks a request, not more forwards a block (Section 59.9); the texts read as answers of the same kind, more spelled out (two prompts compared at one client). The perf prompts are GSM8K's lines sent as they are in the file; the accuracy run sends chats, and its wall time does not shrink with `w8` on the B200 (145 s BF16, 151 s `w8` at 32 clients), which says the same.

### 59.11 The direct launch (profile 51954589, snapshot `sm100_nemotron_w8a8e_20261119`, `w8` at 64 clients, against 51954163)

- A plan with a prefill at 60–64 rows: 82.5 ms against 84.6 with the JIT's launch (plans without one: 59.3 and 59.8 ms; BF16: 104.3 and 91.5 ms). The eager prefill still costs about 23 ms a plan against BF16's 13.
- The host's time per call under the profiler: `aten::_scaled_mm` 50 µs (`aten::mm`: 31), `aten::amax` 14 µs, a kernel launch 3.4 µs. What is left is `torch._scaled_mm`'s own host work and the reduction's second stage, 160 times a forward.
- **Left:** the second stage as a kernel of the quantization's own (about 1 ms an eager forward); prefill graphs would remove all of it, as for Diffusion-Gemma (Section 57.3).

### 59.12 The 8B on the RTX PRO 6000 with the quantization of Section 59.5 (job 51954539, snapshot `sm100_nemotron_w8a8d_20261119`; `m8b:fi8:w8`, all four projections; BF16: job 51953150 of Section 59.8)

| variant | c = 1 latency | 32 | 64 | 128 | 256 | capped at 256 | GSM8K |
|---|---|---|---|---|---|---|---|
| BF16 | 1.21 s | 5.39 req/s, 1,055 tok/s, 160 | 6.25, 1,259, 162 | 6.35, 1,222, 159 | 6.23, 1,232, 162 | 2 / 1,280 | 0.887 |
| `w8` | 0.80 s | 8.65, 1,703, 157 | 9.78, 1,872, 162 | 9.44, 1,925, 159 | 9.35, 1,909, 164 | 6 / 1,280 | 0.879 |

- **+49–60% requests a second** from 32 clients up and 34% less latency at one client (0.80 against 1.21 s; 0.94 s with the first version's quantization); the outputs' length is unchanged (median 156–164 tokens), 0.5% of the requests at the limit against 0.2%.
- **GSM8K:** 0.879 here and 0.898 in job 51953151, against 0.887 for BF16 (one run): the two W8A8 runs straddle it, a run's spread being about 0.01.
- **On SM120 the paper's engine is frozen:** this is a measurement on HiPerGator's RTX PRO 6000 with FCFS at R = B_f = 64, not a capacity reference; a campaign that turns `--linear-fp8` on needs its own C, profiles' δ and costs (CLAUDE.md Section 0, rule 1), and that is the user's call.

### 59.13 Summary and what is left

- `--linear-fp8 w8a8` runs on both Blackwell GPUs through `torch._scaled_mm`. The 8B on SM120 takes all four projections (+49–60% requests a second); the 14B on a B200 takes the MLPs' (`--linear-fp8-layers mlp`: +13–31% requests a second, outputs as long as BF16's), all four giving more tokens a second but longer outputs and 1.8% of the requests at the limit.
- GSM8K stays within a run's spread in every setting.
- The 14B's longer outputs are examined in Section 60: no fault of the kernels or the scales, the 14B's answer to any error of this size in its GEMMs, and not the attention's projections in particular.
- Left: the vocabulary head in FP8 (the masked head keeps its share small); the quantization fused into the kernels that produce the activations (the fused norms, SiLU-and-mul), which would drop its reduction pass; prefill graphs for the eager forwards' host time.

## 60. Why W8A8 lengthens the 14B's outputs (2026-11-19; branch `sm100_gemma`; user: "查一下为什么 14B 的 attention 投影对量化更敏感，可能有bug")

**Answer.** No fault was found in the W8A8 path. The 14B answers any error of about 2.5% in its GEMMs with longer outputs, whatever its source (Gaussian noise, the weights' rounding alone, the activations' alone), and more error lengthens them more; the 8B does not. It follows the model, not the GPU or the attention path, and it is not particular to the attention's projections: the MLPs' alone lengthen the outputs too, and the two add up.

### 60.1 What was checked

Tool: `experiments/vllm/diag_fp8_linear.py`, a wrapper of `fluxserve launch` that replaces the conversion by a shadow (each layer keeps its BF16 weight; no decode graphs; `b200_variant.sbatch` option `diag`, the config's `GRAPHS=0` and `FLUX_LAUNCH`). It measures on the served model's own activations and can serve a variant (`FP8_DIAG_SERVE`). The length runs are the protocol of Section 58.6 (GSM8K's lines as prompts, limit 2,048 tokens); lengths below are at 256 clients, 1,280 requests: the mean over the requests under the limit, and the requests at the limit.

| suspect | check | finding |
|---|---|---|
| the FP8 GEMM (`torch._scaled_mm`) | its product against the fp32 product of the same quantized operands, every layer, served activations (jobs 51982795 14B on a B200, 51982796 8B on a B200, 51982797 8B on an RTX PRO 6000) | 0.17% relative L2 at most, which is the BF16 output's rounding (the BF16 GEMM against fp32: 0.17%) |
| one scale a tensor | the same with one scale a token ("row") | 2.25% against 2.34% (14B, QKV, decode); only a prefill's `down_proj` gains (2.3% of its tokens above 10% error with the tensor's scale, none with a token's), on both models |
| an outlier in a weight or the merged QKV weight under one scale | weight ranges, and q, k, v apart | every weight at E4M3's floor, 2.65% relative error, q, k and v alike; at most 0.6% of a weight's elements in the subnormals |
| larger errors in the 14B's layers | per-layer error, both models | the same: QKV 2.4% (8B 1.9%), output 3.6% (3.8%), gate-up 2.6% (2.4%), down 3.3% (3.2%), medians over layers on decode forwards |
| the B200 or the fork's FA4 path (Section 58) | the two models on the other GPU (jobs 51982798–51982801) | Section 60.2: the 14B lengthens on both GPUs, the 8B on neither |
| the quantization kernels of Section 59.5 | the first version (torch ops, job 51953148) against the final one (51954536) | the same lengthening (17 and 23 requests at the limit) |

### 60.2 The model, not the GPU (one run each; BF16 on the B200: seven runs)

| model, GPU | BF16 | W8A8, all four projections |
|---|---|---|
| 14B, B200 | 226–231 tokens, 4–8 at the limit (51951561–66, 51953147) | 248–254, 17–26 (51953148, 51953149, 51954536) |
| 14B, RTX PRO 6000 | 231, 4 (51982800) | 251, 21 (51982801) |
| 8B, RTX PRO 6000 | 195, 2 (51953150) | 195–196, 2–6 (51953151, 51954539) |
| 8B, B200 | 193, 5 (51982798) | 194, 2 (51982799) |

Paired by prompt (the 1,280 prompts are the same in every run):
- Two BF16 runs give the same length for 80% of the prompts; a BF16 and a W8A8 run for 6%, and two W8A8 runs for 6.5% (8B: 6.7%). With one scale a tensor a row's result depends on the rows it is computed with, so W8A8 answers are far less repeatable than BF16's; this is the same on both models.
- 14B: every length class moves up (BF16 100–200 tokens: 147 → 180; 200–400: 278 → 340), and the tail grows: of W8A8's 23 requests at the limit, one is at the limit in BF16. Their texts are complete answers followed by repeated re-checks ("Let me check the problem statement again").
- 8B: the same scatter, symmetric (short answers longer, long ones shorter; mean 197.7 → 197.7 on the RTX PRO 6000).

### 60.3 One forward, end to end (jobs 51983553 14B and 51983554 8B, B200; decode forwards; each measured forward run as BF16, W8A8 everywhere, in the MLPs only, in the attention only, and BF16 with Gaussian noise of 2.5% of each token's output added by every GEMM, on the same inputs and the same BF16 context in the cache)

| | 14B all | 14B MLPs | 14B attention | 14B noise | 8B all | 8B MLPs | 8B attention | 8B noise |
|---|---|---|---|---|---|---|---|---|
| final hidden states, relative L2 | 13.6% | 10.7% | 12.2% | 13.2% | 16.1% | 13.2% | 14.6% | 16.1% |
| tokens whose most likely token changes | 6.3% | 5.2% | 5.6% | 6.2% | 8.2% | 6.7% | 7.1% | 8.3% |
| KL(BF16 ‖ variant) | 0.014 | 0.009 | 0.012 | 0.013 | 0.041 | 0.025 | 0.034 | 0.037 |
| tokens crossing the 0.9 threshold | 0.9% | 0.7% | 0.8% | 0.8% | 2.3% | 1.9% | 2.1% | 2.2% |
| end of sequence: lost / gained (of tokens where BF16 puts it first) | 108 / 68 (7,374) | 92 / 51 | 77 / 51 | 89 / 71 | 100 / 73 (6,554) | 96 / 70 | 78 / 58 | 88 / 71 |

- A single forward of the 14B is disturbed less than the 8B's, in every measure: the 14B does not amplify the error more.
- W8A8 and Gaussian noise of its size disturb a forward equally: the quantization's error has no structure that matters to one forward.
- The attention's projections cost a little more than the MLPs' in both models, and the two together less than their sum.
- End of sequence is lost more often than gained in both models and under noise too (14B: net 0.5% of its tokens; 8B: 0.4%; noise: 0.2–0.3%): a small pull toward longer outputs, about the same in both.

### 60.4 Served with other errors (BF16 GEMMs, eager; 14B on a B200 unless said)

| what every GEMM carries | tokens | at the limit | job |
|---|---|---|---|
| nothing (BF16) | 226–231 | 4–8 | Section 60.2 |
| Gaussian noise, 2.5% | 245 | 12 | 51984574 |
| weights rounded to E4M3 and back, exact activations | 244 | 11 | 51985561 |
| activations rounded to E4M3 and back, exact weights | 240 | 12 | 51986283 |
| W8A8 in the MLPs only | 236 | 9 | 51954537 |
| W8A8 in the attention only | 241 | 18 | 51954538 |
| W8A8, all four | 248–254 | 17–26 | Section 60.2 |
| 8B: Gaussian noise, 2.5% | 200 | 9 | 51984576 |
| 8B: weights rounded | 197 | 3 | 51985569 |

- Each source alone gives a half to two thirds of W8A8's lengthening and about half of its runaways; both together (W8A8) give the rest. Noise that has nothing of W8A8 but its size does the same as either rounding.
- The 8B stays at its BF16 lengths under each (noise: 9 at the limit against 1–5, one run).
- Jobs 51985561 and 51985568 (activations rounded) started in the same second on one node and shared an output directory; 51985568 failed and 51986283 repeats it. Of 51985561 only the point at 256 clients, which it ran alone, is read. `b200_variant.sbatch` now puts `FP8_DIAG_SERVE` in the tag.

### 60.5 What follows

- **Nothing to fix in the kernels or the scales.** E4M3's three mantissa bits put every weight and activation at 2.65% relative error whatever the scale's granularity; a scale a token or a channel would not lower it (Section 60.1).
- **The lever is which layers are quantized.** The 14B's setting stays `--linear-fp8-layers mlp` (Section 59.10): four fifths of the GEMM work for the smallest lengthening (236 tokens against 226–231, 9 at the limit against 4–8). The 8B keeps all four.
- **Not explained:** why the 14B's generation turns this error into longer answers and the 8B's does not. One forward is disturbed less in the 14B, and the pull on the end-of-sequence token is the same, so it lies in how the 14B continues after an answer on these prompts (its BF16 answers are already longer: median 203 tokens against 160) rather than in the numerics.
- **GSM8K** is unchanged by W8A8 on both models (Section 59.10, 59.12), so this is a cost in tokens, not in accuracy.
- **Correction to Section 59.4 and 59.7:** `bench_fp8_gemm.py` took the 14B's QKV projection as 5,120 → 7,168 and its output projection as 5,120 → 5,120; they are 5,120 → 6,144 and 4,096 → 5,120 (32 query heads of 128 under a hidden size of 5,120). The script is corrected; those sections' 14B attention rows were measured at the larger shapes (the MLP's rows, which carry the layer, and the served results are unaffected).

## 61. The refactor of the B200 work (2026-11-19; branch `sm100_gemma`; user: "commit之后把目前的code refactor一下，然后写个readme，包括每个baseline怎么跑，每个模型保持哪些参数和设计")

No behaviour changes; the names of Sections 54, 55 and 58 map as below.

### 61.1 What moved

- **`layers/attention/fa4_sm100.py`** (new) holds the flash-attn-dllm fork's side of FA4, out of `fa4.py`: the loaders (`load_fa4_sm100_varlen_func`, `load_fa4_sm100_fwd`), `fa4_sm100_forward` with its recording and replay (`_record_fa4_call`, `_replay_entry`), the switch (`_SM100`, `sm100_forward_on`, formerly `_sm100_forward_on`), `fa4_supports_sm100_fp8`, and the TMA page as one constant (`TMA_PAGE`, 128).
- **`fa4_sm100_rows`** (new) is the one place that runs a forward's rows: one call, or two calls into one output for rows of both causalities. `FA4PagedAttention._forward_sm100` (Nemotron, LLaDA) and Diffusion-Gemma's `_fa4_sm100` (the sliding layers and MLA) both call it; each had its own copy of the loop and of the output's allocation.
- **Diffusion-Gemma.** `_tma_pages` views a cache as TMA pages (four copies before); `gemma_sliding_fa4_sm100()` and `gemma_full_k_from_v()` replace the runner's reads of the layer module's private `_SLIDING` and `_KFROMV`; the runner's two SM100 checks (the fork, the BF16 cache, pages of whole TMA pages) are one function, `_require_fa4_sm100`; the two warnings of a sliding forward that FA4 cannot take are one.
- **CLI.** The MoE flags stand together and the `--linear-fp8*` flags after them (`launch.py`, `ServerArgs`).
- **Scripts.** `evalscope_common.sh` holds what `evalscope_fluxserve.sh` and `evalscope_vllm.sh` shared as two copies (the evalscope environment, the sweep, the server's start and stop, `run_perf`); the vLLM driver takes `CONFIG`, `MODEL_REPO`, `PERF_EXTRA`, `NUM_PER_POINT` and `NUM_MIN` as the FluxServe one does, and `tp4_gemma_vllm.sh` reads `PORT`. New: `read_runs.py` (a run's table) and `compare_texts.py` (the same texts at one client). `experiments/vllm/ReadMe.md` says how each configuration runs and what each model keeps.

### 61.2 Checked (snapshot `sm100_refactor_20261119`; each job on its own GPU)

- **CPU tests**, one file a process: the nine files of the touched modules pass (137 tests). In one process three tests of `test_gemma_k_from_v.py` fail after any file that imports Triton without its interpreter, before the refactor as after it: the suite runs one file a process.
- **GPU tests on a B200** (job 52010893): 72 passed (`test_fa4_sm100_adapter_gpu.py`, `test_diffusion_gemma_fa4_sm100_gpu.py`, `test_diffusion_gemma_fa4_mla_gpu.py`, `test_fp8_linear_gpu.py`).
- **The same texts at one client** (64 GSM8K prompts, `compare_texts.py`): the 14B on a B200 (`nemo`, job 52010895) gives 64 of 64 texts of the run before the refactor (51954160); the 8B on an RTX PRO 6000 (`nemo:m8b:fi8`, 52010897) 64 of 64 of 51953150's.
- **Diffusion-Gemma on a B200** (`cutlass:fo:g:fa:mla:mg`, 52010898): GSM8K 0.947 (0.946–0.955 before, Sections 55.5 and 56.3), 0.36 s at one client. Its texts cannot be compared: three earlier runs of this configuration at one client share none of 64 texts (the model samples).
- **vLLM through the shared driver** (52010899): 16 requests at one client, none failed, 0.52 s.
- **Latency at one client, the 14B.** 0.79 s after the refactor (52010895, and 52011815 on another node), against 0.74 s in the night's runs (Section 58.6). The commit before the refactor measured in the same hour gives 0.81 s (52012226, snapshot `sm100_prerefactor_5536f29_20261119`), and the night's own snapshot `sm100_nemotron_w8a8_20261119` run again gives 0.82 s (52012681; 0.74 s at 01:27). So the refactor is not slower, and the 0.05 s is the hour or the nodes, not the code. One-client latencies of different hours differ by about 10%: compare runs of the same hour.

### 61.3 The defaults (2026-11-19; user: "把gemma和nemotron实测最快的设置为默认值 ，nemotron是pro6000上跑8B，B200上跑14B")

- **Diffusion-Gemma on a B200.** `flux_fcfs_gemma_b200.sh` now defaults to `KFROMV=1 FULLMLA=1 MIXEDGRAPHS=1` beside `MOE=cutlass FUSED=1 GRAPHBS=all SLIDING=fa4`: the fastest configuration measured at vLLM's numerics (Section 55.5: 10–16% below the same without MLA and mixed graphs at every rate). With `KVFP8=1`, which takes neither FA4 kernel, the defaults fall back to FlashInfer attention without them. `VARIANT=gemma[:option]` runs these defaults; the letters `<MOE>[:letter...]` still start from the bare engine, for ablations, and `gemma` gives the command line of `cutlass:fo:g:fa:mla:mg` argument for argument. Not made defaults: W4A4 experts and the fused commit (other numerics), and R above 32 (vLLM's 32 sequences; `gemma:r96:gmu60` for the peak).
- **Nemotron.** `configs/nemotron_defaults.sh` chooses by the GPU's name: the 14B on a B200, the 8B with `FI8=auto` on an RTX PRO 6000 (the paper engine's setting; no 8B run here is without it, so it is not a measured choice here). `VARIANT=nemo` is both; `m8b`, `m14b`, `fi8` and `fa4` override. W8A8 stays off (user, the same day: "暂时保留现状（不做量化）"), so R = B_f = 64 with FP8 KV is the fastest BF16 setting of Section 58.6 as before.
- **Checked** (snapshot `sm100_defaults_20261119`): with a launcher that prints its arguments, the new defaults give the command lines of `cutlass:fo:g:fa:mla:mg`, of the 14B's `nemo` and of the 8B's `nemo:m8b:fi8` before the change, and the letters give theirs as before. On the GPUs: `nemo` on a B200 chose the 14B (job 52013984) and on an RTX PRO 6000 the 8B with `FI8=auto` (52013985), each with 64 of 64 texts of the earlier runs at one client; `gemma` (52013983) started with FA4 MLA and a mixed graph a bucket and served 16 requests. That run had no accuracy run before it, so its first two requests took 3.9 and 2.7 s on cold kernels (the others 0.18–0.57 s, one of 2,047 tokens 1.48 s): a short sweep without `ACC=1` measures the warm-up.
- `MAX_TOKENS` (default 2,048) is the sweep's limit of output tokens.

### 61.4 W4A4 and the fused commit as Diffusion-Gemma's defaults; the scheduler's configs (2026-11-19; user: "我觉得W4A4 和 fused commit也设置为默认，然后输出上限2048，gemma的thinking打开，另外把scheduler的setting也写进readme里，别人拿到我们的code和readme就能直接复现")

- **Defaults.** `flux_fcfs_gemma_b200.sh` defaults to `MOE=w4a4 FUSECOMMIT=1` beside Section 61.3's; `VARIANT=gemma` gives the command line of `w4a4:fo:g:fc:fa:mla:mg` argument for argument, `gemma:cutlass` is the same at vLLM's numerics (BF16 experts), and `gemma:cutlass:nofc` is `cutlass:fo:g:fa:mla:mg`. The sweep keeps 2,048 output tokens and Diffusion-Gemma's thinking.
- **The default measured** (job 52016099, snapshot `sm100_defaults2_20261119`, one run on one B200, 14:56–15:13; R = B_f = 32, which no earlier run had with W4A4, the fused commit and mixed graphs together): GSM8K 0.955 (1,260 of 1,319); mean latency 0.31, 0.37, 0.42, 0.49, 0.59, 0.78 s at 1–6 req/s, every request completed. That is 0.60 → 0.26 of vLLM's (Section 53.6: 0.52 … 3.04 s), against 0.73 → 0.31 for `cutlass:fo:g:fa:mla:mg` (Section 55.5) and 0.70 → 0.30 for `w4a4:fo:g:fc:fa:mla` without mixed graphs (Section 54.8). vLLM's runs are the night's and this one the afternoon's, when the same server measured slower (Section 61.2), so the ratio is not flattered by the hour.
- **The scheduler's configs.** `configs/flux_fs_nemotron.sh` is the scheduler guide's FS command for Nemotron-8B on an RTX PRO 6000 (the same arguments but the port); `VARIANT=config:<name>` runs any config through the job script. First runs, to see that they start and serve (not a comparison of schedulers): `config:flux_fs_nemotron` on an RTX PRO 6000 (job 52016100: 64 requests at one client, 1.23 s; 320 at 64 clients, 5.06 req/s; none failed; the server's start-up Config shows `request_policy` srpt) and `config:flux_fs_gemma` on a B200 (52016101: 32 at one client, 128 at 64 clients, none failed). `flux_fs_gemma.sh` runs a BF16 engine with the RTX PRO 6000's δ and costs of the paper's engine, so on a B200 its δ and costs are placeholders.
- `experiments/vllm/ReadMe.md` now holds the environment and its versions, each configuration's command, each model's engine and the scheduler's settings (Section 5 there).

### 61.5 The scheduler's time inputs on a B200, and how they are measured (2026-11-19; user: "把B200 自己的 C、δ 和代价测了，把nemotron的也测了，并在readme里写好该怎么测（也就是scheduler的流程）")

- **Prior art.** The campaign's own procedure (`spectrum.md` §1.3; `develop_doc/archive/2026-11-01/final/dev_guide.md`, the whole-prompt fits): C as the completion rate of a burst's first 90% (`experiments/m8/short/capacity90.py`), δ from the burst's full decode plans without a prefill (`m5/step_const.py`), a,b by non-negative least squares of T = a·N + b·N²/2000 over whole prompts sent one at a time (`m8/rc/fit_prefill_prompt.py`), B = L·b. The fitting scripts are not in the repository (`experiments/README.md`), so they are written again here from those definitions: `experiments/vllm/capacity.sbatch`, `measure_capacity.py` (one server under FCFS at the scheduler's R and B_f with `FLUX_PLAN_TIMING`; a warm-up, a burst of 1,000 GSM8K prompts at t = 0, a ladder of prompt lengths one at a time, and B_f prompts of one length at once for a few lengths) and `fit_scheduler_inputs.py`. What is adapted: a prompt's prefill time is bracketed in the plan timing (its first prefill plan's start to its first decode plan's end, less that plan's own time); B is measured directly.
- **Checked on Nemotron-8B on an RTX PRO 6000**, the paper's engine and GPU model (jobs 52020570, 52021210, 52021804; shipped values in `flux-scheduler/profiles/costs.json`): δ 1.532, 1.560, 1.556 ms against the shipped 1.545 / 1.527 / 1.563 (chat / reasoning / mixed), with a plan's time taken from its start to the next plan's start (the executor's time alone gives 0.5% less). The prefill pair reproduces the shipped T(N) within 3% (180 against 174 ms at 4,000 tokens).
- **Two corrections to the procedure.**
  - *Prompts of 1,000 tokens and more.* An eager prefill has about 10 ms of host time whatever its length (14–18 ms at 70–250 tokens on every model); the form has no constant, and with the short prompts in the fit b came out 0 on both Nemotron runs.
  - *a and b are a pair.* The three 8B runs give (0.042970, 0.000760), (0.044743, 0.000077) and (0.042304, 0.001127) with r² 0.983–0.999: the same T(N), b over a factor of 15. The quadratic term is a few percent of T inside the window and nearly collinear with the linear one. B as L·b inherits it (0.0025 to 0.036 from those three).
- **B measured directly.** B_f prompts of one length decode together; over the decode plans after the last prefill that hold at least half of B_f rows, a plan's time is fitted as forwards·f + row-forwards·(r + B·k/1000). (Full plans alone are too few at long contexts: the prompts are prefilled over many plans, in which the first rows finish. Diffusion-Gemma's first context lengths, to 24,000 tokens, left fewer than half the rows together, so its lengths are 1,000–8,000.) Nemotron-8B on the RTX PRO 6000: B = 0.0623 (r² 0.96; the full plans' slope over four lengths 0.0533, r² 0.999), 2.4 times the shipped 0.02575. One row alone pays 0.54 ms a forward per 1,000 context tokens there, ten times a row of a full batch.
- **Measured** (one server a job; C on GSM8K prompts, Diffusion-Gemma's with thinking; `experiments/vllm/scheduler_inputs.json` has every run):

  | | Diffusion-Gemma, B200 | Nemotron-14B, B200 | Nemotron-8B, RTX PRO 6000 |
  |---|---|---|---|
  | engine, R, B_f | `flux_fcfs_gemma_b200.sh`'s defaults, 128, 32 | `flux_fcfs_nemotron.sh`, 1,024, 64 | the same with `FI8=auto`, 1,024, 32 |
  | jobs | 52020571, 52021211, 52021805, 52023070 | 52020572, 52021212, 52021806 | 52020570, 52021210, 52021804 |
  | δ (ms) | 2.775, 2.799, 2.781, 2.771 (2.782) | 0.731, 0.731, 0.734 (0.732) | 1.532, 1.560, 1.556 (1.549) |
  | a,b, the best fit | 0.007844, 0.000115 (r² 0.9987) | 0.020098, 0.000658 (0.998) | 0.044743, 0.000077 (0.9987) |
  | B | 0.0509 (r² 0.97; full plans 0.0473) | 0.0309 (r² 0.94) | 0.0623 (r² 0.96) |
  | C on GSM8K (req/s) | 9.25, 9.05, 9.06, 9.11 | 10.45, 10.42, 10.37 | 3.74, 3.68, 3.69 |

  Diffusion-Gemma's third run (52021805) had the noisiest ladder (r² 0.90, pair 0.006341, 0.000318) and is not taken for the pair.
- **C is the workload's** (user: "这个C是按照gsm8k定义的，但是那些都是混合任务呀"). The scheduler takes no capacity: `flux_policy` and the launch flags have none, and the load reaches the policy as the share of full plans. C sets an experiment's load levels and differs by workload (the RTX PRO 6000's Diffusion-Gemma: 4.7, 8.8, 5.8 req/s for chat, reasoning, mixed), while δ differs by 1–2%. The values above are of GSM8K only; `CAP_DATA=<prompts>` gives the burst another workload's prompts. The paper's three pools are not on this machine: `build_reason.py` counts prompt lengths with LLaDA2.0-mini's tokenizer, which is not downloaded here (the site's rule on models from Chinese organisations), and LMSYS-Chat-1M is gated; the built files can be copied from the campaign's machine instead.
- **FS on a B200.** `configs/flux_fs_gemma_b200.sh` (`POLICY=fs` on `flux_fcfs_gemma_b200.sh`: R = 128, B_f = 32, the profiles, `--retract-by-priority`, δ 2.782, a,b 0.007844,0.000115, B 0.0509). Its first run (job 52021728, snapshot `sm100_fsb200_20261119`, with the values of the first two runs: δ 2.787, 0.008322,0.000096, B 0.02458 as L·b): GSM8K 0.962, 32 requests at one client and 256 at 128 clients, none failed. FS against FCFS on a B200 is not measured: it needs C of its workload. Nemotron-14B has no profile in the repository, so it has inputs and no FS config.
- **Not changed:** `flux-scheduler/profiles/costs.json` and `flux_fs_nemotron.sh` keep the shipped values (the paper's); whether the paper's B is measured again directly is the user's call.

## 62. Diffusion-Gemma on four B200s: tensor and expert parallelism, the all-reduce, data parallelism, and moving requests between GPUs (2026-11-20; branch `b200_multigpu`; user: "去优化B200的4卡（TP/EP，以及各种通信kernel的问题），另外抢占甚至可以跨卡？")

### 62.1 Prior art (read 2026-11-20; vLLM main `e2bab26e`, SGLang main `53b8e56e`, TensorRT-LLM main `6ef751b7`, FlashInfer 0.6.18 as installed)

Sizes for Diffusion-Gemma: hidden 2816 in BF16 is 5,632 bytes a token, and a forward carries 256 tokens a canvas row, so one all-reduce of a forward is 1.4 MB at one row and 46 MB at 32 rows (92 MB for a [2, tokens, hidden] pair).

- **vLLM's all-reduce on SM100** ([cuda_communicator.py L389-470](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/vllm/distributed/device_communicators/cuda_communicator.py#L389-L470)): FlashInfer's standalone all-reduce first (on a single node its `mnnvl` backend, else `trtllm`; `kAllReduce` through `allreduce_fusion`, up to 32 MiB at TP 4), then vLLM's custom all-reduce below 2 MiB, then PyTorch symmetric memory (two-shot, up to 32 MiB at TP 4; multimem only at TP 6 and 8: [symm_mem.py L140-175](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/vllm/distributed/device_communicators/symm_mem.py#L140-L175), [all_reduce_utils.py L31-121](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/vllm/distributed/device_communicators/all_reduce_utils.py#L31-L121)), then NCCL. So above about 5,957 tokens (32 MiB) vLLM's TP 4 runs NCCL. The FlashInfer and symmetric-memory paths copy into workspaces allocated at start-up and are captured into CUDA graphs without registration; the custom all-reduce registers the captured buffers when capture ends ([custom_all_reduce.py L476-578](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/vllm/distributed/device_communicators/custom_all_reduce.py#L476-L578)).
- **The all-reduce + RMSNorm fusion** ([allreduce_rms_fusion.py L104-178](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/vllm/compilation/passes/fusion/allreduce_rms_fusion.py#L104-L178)) fuses `AR -> + residual -> RMSNorm` (FlashInfer `kARResidualRMSNorm`) up to 32 MiB at TP 4 (one-shot to 4 MiB). Gemma's sandwich norm is `RMSNorm(AR(x)) + residual`: vLLM's generic pattern only takes `RMSNorm(AR(x))`, with a zero residual ([L488-543](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/vllm/compilation/passes/fusion/allreduce_rms_fusion.py#L488-L543)), and FlashInfer 0.6.18 has no post-norm pattern. NVIDIA's model-local kernel for a sandwich-norm model ([vllm/models/beam/nvidia/allreduce.py](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/vllm/models/beam/nvidia/allreduce.py#L1-L155)) fuses AR + post-norm + residual + next norm, needs hidden % 1024 == 0 (2816 is not), and at 40 MiB and more at TP 4 goes back to a plain all-reduce followed by one fused norm-residual-norm kernel. TensorRT-LLM's table for SM100 TP 4 at this hidden size ([customAllReduceUtils.h L191-224](https://github.com/NVIDIA/TensorRT-LLM/blob/6ef751b774349785036cecd4a8632d5effb9a39d/cpp/tensorrt_llm/common/customAllReduceUtils.h#L191-L224)) runs one-shot below 2,048 tokens and NCCL from 2,048 (with the fused norm: two-shot to 4,095, NCCL above); its MoE finalize + all-reduce fusion stops at 128 tokens ([ops.py L1769-1860](https://github.com/NVIDIA/TensorRT-LLM/blob/6ef751b774349785036cecd4a8632d5effb9a39d/tensorrt_llm/_torch/distributed/ops.py#L1769-L1860)). SGLang's custom all-reduce v2 keeps a two-shot pull kernel up to 128 MB inside graphs on B200 TP 4 ([configs/custom_all_reduce_v2.py L155-215](https://github.com/sgl-project/sglang/blob/53b8e56e4a065af5993ade615f0dc434947038e2/python/sglang/srt/distributed/device_communicators/configs/custom_all_reduce_v2.py#L155-L215)) and fuses AR + norm only to 2,048 tokens.
- **Gemma4 in vLLM** ([gemma4.py L770-830](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/vllm/model_executor/models/gemma4.py#L770-L830)) runs three all-reduces a layer (o_proj, the dense down_proj, the experts), each before its own norm; DiffusionGemma adds one in the sampler (self-conditioning over a vocabulary shard).
- **Experts with `--enable-expert-parallel` at TP 4, DP 1** ([fused_moe/config.py L1180-1300](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/vllm/model_executor/layers/fused_moe/config.py#L1180-L1300), [moe_runner.py L504-538](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L504-L538)): EP 4 with 32 experts a rank, every rank holding every token, and the experts' output summed by the same TP all-reduce (all-to-all only with DP > 1). `FlashInferExperts` passes the router's global ids with `ep_size` / `ep_rank` to `cutlass_fused_moe`, which skips the other ranks' experts itself ([flashinfer_cutlass_moe.py L372-396](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py#L372-L396)); SGLang does the same ([moe_runner/flashinfer_cutlass.py L298-395](https://github.com/sgl-project/sglang/blob/53b8e56e4a065af5993ade615f0dc434947038e2/python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py#L298-L395)).
- **Data parallelism against TP on one node.** vLLM: TP when the model does not fit on one GPU ([parallelism_scaling.md](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/docs/serving/parallelism_scaling.md#L8-L23)); SGLang recommends independent servers behind `sgl-router` (least-load `power_of_two`, or `cache_aware`) over its native DP ([dp_dpa_router_guide.mdx](https://github.com/sgl-project/sglang/blob/53b8e56e4a065af5993ade615f0dc434947038e2/docs/docs/advanced_features/dp_dpa_router_guide.mdx#L241-L431)); AMD's vLLM MoE guide measures TP+EP 40-86% ahead at 128 clients or fewer and DP+EP 16-47% ahead at 512 or more ([ROCm blog](https://rocm.blogs.amd.com/software-tools-optimization/vllm-moe-guide/README.html)); TensorRT-LLM runs DeepSeek-R1 on B200 with attention DP for throughput and TP 8 for the lowest latency ([blog03](https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog03_Optimizing_DeepSeek_R1_Throughput_on_NVIDIA_Blackwell_GPUs.html), [blog01](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog01_Pushing_Latency_Boundaries_Optimizing_DeepSeek-R1_Performance_on_NVIDIA_B200_GPUs.html)).
- **Plans to the other ranks.** vLLM's workers receive the scheduler's output over a shared-memory message queue on the host (`vllm/distributed/device_communicators/shm_broadcast.py`), with requests they hold sent as deltas (`CachedRequestData` against `NewRequestData`).
- **Moving a request between GPUs.** Llumnix (OSDI '24, [arXiv 2406.03243](https://arxiv.org/abs/2406.03243)) migrates a decoding request's KV in stages while it keeps decoding and stops it only for the last stage: about 20-30 ms of downtime whatever the length, on A10s over PCIe with Gloo, against up to 111 times that for recompute or a blocking copy, and at most 1% slower decoding on the source. DistServe ([arXiv 2401.09670](https://arxiv.org/html/2401.09670v3)) moves prefill KV over intra-node NVLink at under 0.1% of a request's latency. MELL ([arXiv 2501.06709](https://arxiv.org/html/2501.06709)) chooses between moving KV and re-prefilling per request. vLLM's NIXL connector moves KV between processes on one host over UCX `cuda_ipc` ([nixl_connector_usage.md](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/docs/features/nixl_connector_usage.md#L83-L95)); SGLang's Mooncake engine has an intra-node NVLink mode. None publishes a same-node NVLink migration time.

**What is followed here.** vLLM's and SGLang's EP contract for the CUTLASS MoE (global ids, `ep_size` / `ep_rank`, the TP all-reduce); FlashInfer's TRT-LLM all-reduce (`allreduce_fusion`, `kAllReduce`) below a size limit and NCCL above, as all three dispatch; one all-reduce launch for the dense MLP's and the experts' outputs together ([2, tokens, hidden]: each is normalised after its own sum, so the values do not change); the norms after the all-reduce stay in the engine's own fused kernels (`attn_residual_norms`, `ffn_residual_norms`), which is what NVIDIA's kernel does at these sizes. What is ours: the vocabulary-parallel sampler (Section 62.3), since no reference shards Diffusion-Gemma's one-read sampler; the plan deltas over a gloo group follow vLLM.

### 62.4 Cross-GPU preemption: what a move changes in the outputs (2026-11-20)

The first check (job 52127976, the default W4A4 engine) found 2 of 24 texts equal between two runs without any move, so it could not judge the moves: the CUTLASS MoE sums the experts' outputs with atomics, so neither its W4A4 nor its BF16 form repeats from run to run (BF16 CUTLASS: 4 / 24, job 52134782). The Triton MoE (`MOE=triton`, BF16) repeats: 24 / 24 (job 52134781). The checks below run it, one request at a time, two FS servers on two B200s behind `dp_router.py`.

- **A move at a repeatable point** (`dp_router.py --test-migrate-at C,F`: the server takes the request out at the plan boundary where it has reached F forwards into canvas C; `migrate_check.sbatch AT_POINTS`), to the other GPU (x) and back into the same one (s), job 52137518:

| point | moved | x against s | s against no move |
|---|---|---|---|
| 0,4 (no canvas committed) | 20 | 24 / 24 | 24 / 24 |
| 1,0 | 15 | 24 / 24 | 15 / 24 |
| 1,6 | 14 | 24 / 24 | 15 / 24 |
| 2,2 | 10 | 24 / 24 | 16 / 24 |

- **What follows.** (1) Moving to another GPU changes nothing beyond what taking the request out and back on its own GPU changes: the token state (canvas, argmax, step, self-conditioning embeddings, history, generator, seed) arrives whole. (2) Before a canvas is committed the move changes nothing at all. (3) After one, a moved request diverges from an unmoved one some way past the move point (here 9 of the moved requests), on one GPU as on two: the committed canvases' KV is rebuilt by one prefill of the prompt and the raw canvases, while the unmoved request's came from each canvas's commit forward (with the fused commit, in the next canvas's first forward). Same tokens and positions, other GEMM and attention shapes, so other BF16 roundings; diffusion sampling then amplifies a last-bit difference into another token later. This is the recompute preemption FS already runs on one GPU (`--preempt-recompute`), and under load the fast mode's results depend on the batch anyway (`CLAUDE.md` §3), so a run with moves is as reproducible as one without.
- Time-based moves (job 52136219: every request moved 400 ms after it was placed, to the other GPU or back into its own) diverge on the same six requests at nearly the same characters, which pointed at the KV rebuild before the repeatable points confirmed it.
- Not built: a bit-exact rebuild (replaying each canvas's commit forward at its original shape) would make one-at-a-time runs repeat across a move, at one forward a committed canvas instead of one prefill, and still not across batches.

### 62.5 The compared algorithms on data-parallel B200s (2026-11-21; branch `fs_migration`; user: "可以，开始做吧，记得算法我们是854，然后dws是block level"; snapshot `b200dp_arms_20261121`, jobs in its `jobs.txt`; inputs from snapshot `b200dp_inputs2_20261121`)

**Setup.**
- **Deployment.** G = 2 or 4 one-GPU servers of `experiments/vllm/configs/flux_gemma_b200.sh` (the B200 engine: NVFP4 W4A4 experts on FlashInfer's CUTLASS MoE, BF16 KV, the sliding layers on FA4 and the full layers as FA4 MLA, mixed graphs, `--fused-ops all`, canvases of 256, recompute preemption) behind `experiments/vllm/dp_router.py`, which places each request on the server with the fewest in flight (`experiments/gemma/dp_arm.sbatch`, one job a cell; `submit_dp_arms.sh`). FS and the Oracle also move requests (`--migrate --move-preempt`): every 50 ms the front reads each server's scheduling snapshot, gives free rows to the best requests waiting elsewhere, then moves a waiting request to a full server whose worst row-holder it outranks by more than 20%, a request only after two snapshots agree and at most once in 2 s, eight moves a poll at most; a move carries the token state and the destination rebuilds the KV by one prefill (Section 62.4). `fsnm` is FS without moves.
- **Arms.** `fcfs`: R = B_f = 32, one forward a plan, prefill first. `mlfq`: R = 128, one forward a plan, rows changed at block boundaries only. `dws`: block-synchronous as published (no plans, so no fused commit), R = B_f, ranked once at admission by its predictor's table on the 614 traces, aging 0.1 / 30 s. `lo`: the Length-Oracle, FCFS's execution ranked once by the true output length (a table from this engine's FCFS runs of these cells: `build_lo_table.py`, 4,000 prompts a workload, the rest of the pools from the Oracle's blocks), with the 854's profile. `fs`: R = 128, plans of 2 forwards with decode with prefill, the 854's profiles, delta, prefill and context costs, row contention and retraction by priority. `oracle`: FS's engine ranked by the true remaining forwards of `experiments/m5/oracle/oracle_gemma_w3.json` (the RTX PRO 6000's FCFS runs, not this engine's) with the 614 profile. `sglang`: SGLang 0.5.22 + PR #48943, G servers behind `dp_proxy.py`, MAXRUN 96, MEMFRAC 0.35 (at 0.5 a TP 1 server ran out of memory in the denoiser's fp32 probabilities of a 61-request batch).
- **Inputs** (`experiments/gemma/b200_inputs.py` -> `experiments/gemma/inputs_b200/inputs.json`). Each server's delta (chat 2.774, reasoning 2.806, mixed 2.751 ms), prefill cost 0.008026, 0.000105 (reasoning's ladder, r2 0.998) and context cost 0.04959 come from one B200 (`capacity.sbatch CAP=gemmab200`, jobs 52167804-06). Each deployment's C comes from its own burst of 1,000 G requests at t = 0 (C = 0.9 n / t90; jobs 52169430 and 52169431): DP 2 17.652 / 32.565 / 22.043 req/s, DP 4 34.156 / 64.282 / 43.081 (chat / reasoning / mixed), 0.96-1.05x G times one GPU's. The SLO reference is the median latency per block of a light run (300 requests at 0.2 C on the mixed pool, the first 10% not measured): 0.115 s a block on both deployments.
- **Schedules** (`schedules.py`): Poisson at 0.9-2.0 C with 2,400 requests on DP 2 and 4,000 on DP 4 (seed 302), and BurstGPT's W2 at 0.5 and W1 at 1.5 scaled by 4.747 / C. Statistics are over the requests after the first 10%; SLO attainment is the share whose latency per block of output is within 10 x 0.115 s.

**DP 2** (jobs 52171634-58, LO 52179060-62, SGLang 52173272-74; every request served, except one of SGLang's 24,554 on reasoning, an HTTP 500 at once on W2):

*DP 2, chat: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| 0.9 C | 2.82 | 3.21 | 2.06 | 2.11 | 2.34 | 1.78 | 1.95 | 48.42 |
| 1.0 C | 6.50 | 9.35 | 3.03 | 4.57 | 4.15 | 3.26 | 3.21 | 57.42 |
| 1.1 C | 12.98 | 15.40 | 5.26 | 6.54 | 6.88 | 5.68 | 5.37 | 63.85 |
| 1.25 C | 20.04 | 23.93 | 9.04 | 9.98 | 11.15 | 9.65 | 8.26 | 72.32 |
| 1.5 C | 30.28 | 32.96 | 13.98 | 15.18 | 17.36 | 15.44 | 12.48 | 83.34 |
| 1.75 C | 37.45 | 40.12 | 17.57 | 19.85 | 21.47 | 19.71 | 15.72 | 89.64 |
| 2.0 C | 42.95 | 45.14 | 20.46 | 21.34 | 24.12 | 23.46 | 18.48 | 95.37 |
| BurstGPT W2 | 34.92 | 38.91 | 17.82 | 18.10 | 21.61 | 19.63 | 15.99 | 106.56 |
| BurstGPT W1 | 57.28 | 61.20 | 24.89 | 24.68 | 30.89 | 28.20 | 21.91 | 139.64 |

*DP 2, chat: SLO attainment at 10 x the reference a block*

| schedule | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| 0.9 C | 0.578 | 0.491 | 0.731 | 0.793 | 0.724 | 0.887 | 0.850 | 0.000 |
| 1.0 C | 0.010 | 0.055 | 0.323 | 0.256 | 0.214 | 0.428 | 0.443 | 0.000 |
| 1.1 C | 0.000 | 0.001 | 0.001 | 0.248 | 0.196 | 0.212 | 0.219 | 0.000 |
| 1.25 C | 0.000 | 0.000 | 0.000 | 0.251 | 0.174 | 0.210 | 0.214 | 0.000 |
| 1.5 C | 0.000 | 0.000 | 0.000 | 0.238 | 0.149 | 0.173 | 0.196 | 0.000 |
| 1.75 C | 0.000 | 0.000 | 0.000 | 0.228 | 0.155 | 0.168 | 0.187 | 0.000 |
| 2.0 C | 0.000 | 0.000 | 0.001 | 0.237 | 0.150 | 0.168 | 0.190 | 0.000 |
| BurstGPT W2 | 0.148 | 0.139 | 0.214 | 0.353 | 0.284 | 0.316 | 0.351 | 0.000 |
| BurstGPT W1 | 0.000 | 0.000 | 0.000 | 0.255 | 0.146 | 0.161 | 0.185 | 0.000 |

*DP 2, reasoning: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| 0.9 C | 1.55 | 1.41 | 1.00 | 1.70 | 0.96 | 0.93 | 1.11 | 23.29 |
| 1.0 C | 2.76 | 2.90 | 1.41 | 2.65 | 1.41 | 1.47 | 1.68 | 31.24 |
| 1.1 C | 5.03 | 7.89 | 2.29 | 3.76 | 2.06 | 2.47 | 2.76 | 30.81 |
| 1.25 C | 9.84 | 12.14 | 4.69 | 6.23 | 5.20 | 5.12 | 4.62 | 35.06 |
| 1.5 C | 16.60 | 17.19 | 7.94 | 9.01 | 8.12 | 8.61 | 7.67 | 42.18 |
| 1.75 C | 18.85 | 21.74 | 10.37 | 11.61 | 10.33 | 11.14 | 10.26 | 45.46 |
| 2.0 C | 22.06 | 24.06 | 11.85 | 13.91 | 12.49 | 12.81 | 12.04 | 47.31 |
| BurstGPT W2 | 18.03 | 21.48 | 10.55 | 12.48 | 11.23 | 11.54 | 10.82 | 53.88 |
| BurstGPT W1 | 28.15 | 31.77 | 14.87 | 17.13 | 15.82 | 16.80 | 14.41 | 71.46 |

*DP 2, reasoning: SLO attainment at 10 x the reference a block*

| schedule | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| 0.9 C | 0.863 | 0.913 | 0.992 | 0.792 | 0.990 | 0.993 | 0.975 | 0.000 |
| 1.0 C | 0.235 | 0.161 | 0.889 | 0.497 | 0.918 | 0.872 | 0.789 | 0.000 |
| 1.1 C | 0.007 | 0.003 | 0.373 | 0.476 | 0.614 | 0.462 | 0.418 | 0.000 |
| 1.25 C | 0.000 | 0.000 | 0.167 | 0.454 | 0.373 | 0.400 | 0.396 | 0.000 |
| 1.5 C | 0.000 | 0.000 | 0.177 | 0.431 | 0.335 | 0.322 | 0.329 | 0.000 |
| 1.75 C | 0.000 | 0.000 | 0.166 | 0.396 | 0.316 | 0.281 | 0.258 | 0.000 |
| 2.0 C | 0.000 | 0.000 | 0.192 | 0.363 | 0.287 | 0.261 | 0.245 | 0.000 |
| BurstGPT W2 | 0.181 | 0.142 | 0.409 | 0.446 | 0.462 | 0.439 | 0.403 | 0.000 |
| BurstGPT W1 | 0.000 | 0.000 | 0.194 | 0.379 | 0.309 | 0.268 | 0.269 | 0.000 |

*DP 2, mixed: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| 0.9 C | 1.78 | 1.92 | 1.42 | 1.52 | 1.24 | 1.24 | 1.44 | 34.05 |
| 1.0 C | 3.66 | 4.19 | 2.00 | 3.02 | 1.97 | 2.07 | 2.37 | 40.44 |
| 1.1 C | 8.59 | 9.95 | 3.46 | 4.37 | 3.37 | 3.72 | 3.86 | 46.44 |
| 1.25 C | 15.27 | 16.41 | 5.46 | 6.27 | 5.63 | 5.78 | 5.58 | 52.24 |
| 1.5 C | 23.37 | 23.59 | 8.34 | 9.22 | 8.66 | 9.25 | 8.11 | 61.47 |
| 1.75 C | 28.83 | 30.09 | 10.79 | 11.47 | 11.45 | 11.79 | 9.88 | 67.02 |
| 2.0 C | 33.70 | 32.86 | 13.44 | 13.26 | 13.66 | 13.99 | 12.00 | 69.97 |
| BurstGPT W2 | 26.45 | 28.95 | 12.17 | 12.72 | 12.29 | 12.88 | 11.10 | 77.34 |
| BurstGPT W1 | 43.87 | 44.46 | 15.03 | 15.62 | 16.20 | 16.75 | 13.91 | 101.96 |

*DP 2, mixed: SLO attainment at 10 x the reference a block*

| schedule | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| 0.9 C | 0.828 | 0.786 | 0.942 | 0.902 | 0.976 | 0.971 | 0.935 | 0.000 |
| 1.0 C | 0.152 | 0.185 | 0.698 | 0.473 | 0.775 | 0.740 | 0.628 | 0.000 |
| 1.1 C | 0.006 | 0.002 | 0.028 | 0.389 | 0.398 | 0.365 | 0.348 | 0.000 |
| 1.25 C | 0.000 | 0.000 | 0.006 | 0.390 | 0.388 | 0.354 | 0.340 | 0.000 |
| 1.5 C | 0.000 | 0.000 | 0.012 | 0.369 | 0.334 | 0.317 | 0.321 | 0.000 |
| 1.75 C | 0.000 | 0.000 | 0.038 | 0.352 | 0.297 | 0.290 | 0.310 | 0.000 |
| 2.0 C | 0.000 | 0.000 | 0.043 | 0.368 | 0.285 | 0.266 | 0.282 | 0.000 |
| BurstGPT W2 | 0.196 | 0.176 | 0.274 | 0.464 | 0.459 | 0.436 | 0.441 | 0.000 |
| BurstGPT W1 | 0.000 | 0.000 | 0.036 | 0.376 | 0.303 | 0.287 | 0.291 | 0.000 |

Drain throughput under overload (blocks a second from the first arrival to the last completion, the mean of 1.5 C, 2.0 C and W1):

| workload | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| chat | 38.2 | 37.3 | 42.1 | 38.6 | 39.7 | 40.8 | 40.7 | 23.2 |
| reasoning | 57.8 | 55.7 | 65.0 | 57.5 | 63.3 | 62.4 | 61.4 | 36.0 |
| mixed | 43.4 | 43.9 | 49.4 | 45.6 | 49.2 | 48.5 | 47.6 | 27.7 |

Moves over a cell's nine schedules (24,554 requests): FS 154 / 578 / 499 (0.6%, 2.4%, 2.0%; chat / reasoning / mixed), the Oracle 861 / 581 / 1,163 (3.5%, 2.4%, 4.7%); mostly preemptions (73% of FS's on chat, 95-99% elsewhere), none failed (a few requests finished before their move: "gone").

What DP 2 says:
1. **FS against the baselines without estimates.** FS's mean is 1.4-1.7x lower than FCFS's at 0.9 C and 1.6-2.6x lower at every higher load and on both BurstGPT windows, on every workload; MLFQ is mostly worse than FCFS (its mean 0.91-1.57x FCFS's). FS's drain throughput is 7-12% above FCFS's.
2. **FS against block-synchronous DWS.** FS's mean is 7-14% lower at 0.9 C, and 4-15% higher from 1.0 C on, on all three workloads. Its SLO attainment is far higher where DWS's collapses: on chat and mixed from 1.1 C DWS meets the SLO for at most 4% of the requests and FS for 16-37%; on reasoning DWS keeps 17-37% and FS 26-46%. On reasoning and mixed FS's median is below DWS's and its P90 and P99 above (it serves short requests sooner and long ones later; DWS's aging favours the old); on chat DWS is below FS in both from 1.5 C on.
3. **On a B200, block-synchronous execution is the fastest.** DWS drains 2-4% more blocks a second than FS and 10-14% more than FCFS. On the RTX PRO 6000 the same block-synchronous DWS had a 2.5-4x higher mean than FCFS at 0.9-1.0 C (that GPU's campaign, jobs 52122147-49). Section 62.6 finds why: here every row count has its decode graph, so a block-synchronous plan's shrinking forwards waste nothing (there, graphs at powers of two padded them), and FS loses about 4% to its many small eager prefills (about 20 ms of host work each), which DWS batches between its block-long plans. Part of DWS's lower mean from 1.0 C on is this throughput.
4. **The Length-Oracle** (true lengths, but FCFS's execution) has the highest SLO attainment from 1.25 C on (0.23-0.45), and its mean there is between 13% below and 22% above FS's; below capacity it is behind FS (reasoning at 0.9 C: 1.70 s against 0.93).
5. **The Oracle**'s mean is 6-22% below FS's under overload (1.5 C, 1.75 C, 2.0 C and W1) on every workload, but 4-19% above it at 0.9-1.1 C on reasoning and mixed: its true forwards are the RTX PRO 6000's, not this engine's.
6. **The moves are not resolved by these runs.** FS against fsnm: FS lower by 3-24% on chat, higher by up to 20% on reasoning and mixed. The jobs run on different nodes: at chat 0.9 C, where neither moved a request, FS and fsnm differ by 24% (equal for the first 100 requests, then 17-32% apart a request), and the three FS-engine arms' drain throughput spreads 1-4%, which queueing near capacity amplifies. With 0.6-2.4% of requests moved, the moves' effect is below this noise; serving both on the same servers (the front started again without moves) would measure it.
7. **SGLang** is saturated at every load (its drain throughput is 0.57x FS's), so its mean is 3.7-27x FS's.

**DP 4** (jobs 52171638-40 and 52171659-75, LO 52179063-65, SGLang 52173275-77; every request served, except one of SGLang's 35,754 on mixed, again an HTTP 500 on W2):

*DP 4, chat: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| 0.9 C | 1.37 | 1.53 | 1.72 | 1.70 | 1.50 | 1.56 | 1.49 | 38.06 |
| 1.0 C | 2.86 | 2.99 | 2.59 | 3.22 | 2.52 | 2.53 | 2.55 | 47.11 |
| 1.1 C | 7.07 | 8.76 | 4.19 | 4.97 | 4.69 | 4.82 | 4.66 | 52.74 |
| 1.25 C | 13.33 | 16.37 | 6.62 | 8.21 | 7.42 | 7.77 | 7.14 | 59.01 |
| 1.5 C | 21.80 | 23.77 | 11.06 | 11.66 | 11.69 | 12.02 | 10.18 | 66.39 |
| 1.75 C | 27.50 | 29.92 | 13.97 | 14.37 | 15.73 | 15.35 | 12.74 | 71.85 |
| 2.0 C | 31.71 | 34.48 | 16.60 | 17.19 | 18.40 | 18.73 | 15.01 | 76.92 |
| BurstGPT W2 | 16.54 | 17.67 | 9.75 | 10.19 | 10.42 | 10.60 | 9.07 | 53.08 |
| BurstGPT W1 | 25.12 | 27.02 | 12.92 | 13.59 | 14.29 | 14.82 | 12.36 | 69.51 |

*DP 4, chat: SLO attainment at 10 x the reference a block*

| schedule | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| 0.9 C | 0.982 | 0.961 | 0.901 | 0.917 | 0.972 | 0.960 | 0.973 | 0.000 |
| 1.0 C | 0.519 | 0.446 | 0.490 | 0.393 | 0.634 | 0.636 | 0.633 | 0.000 |
| 1.1 C | 0.016 | 0.038 | 0.007 | 0.249 | 0.213 | 0.203 | 0.209 | 0.000 |
| 1.25 C | 0.001 | 0.000 | 0.000 | 0.249 | 0.204 | 0.201 | 0.194 | 0.000 |
| 1.5 C | 0.000 | 0.000 | 0.000 | 0.246 | 0.179 | 0.176 | 0.198 | 0.000 |
| 1.75 C | 0.000 | 0.000 | 0.000 | 0.242 | 0.165 | 0.169 | 0.187 | 0.000 |
| 2.0 C | 0.000 | 0.000 | 0.000 | 0.238 | 0.156 | 0.154 | 0.184 | 0.000 |
| BurstGPT W2 | 0.226 | 0.236 | 0.251 | 0.398 | 0.376 | 0.366 | 0.384 | 0.000 |
| BurstGPT W1 | 0.000 | 0.000 | 0.000 | 0.249 | 0.168 | 0.158 | 0.179 | 0.000 |

*DP 4, reasoning: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| 0.9 C | 1.20 | 1.51 | 1.02 | 1.53 | 1.00 | 1.08 | 0.93 | 19.87 |
| 1.0 C | 2.13 | 2.84 | 1.56 | 2.30 | 1.53 | 1.62 | 1.66 | 24.23 |
| 1.1 C | 4.08 | 5.68 | 2.44 | 3.25 | 2.45 | 2.70 | 2.61 | 27.43 |
| 1.25 C | 7.24 | 10.21 | 4.21 | 4.45 | 4.41 | 4.54 | 3.81 | 31.25 |
| 1.5 C | 12.16 | 14.20 | 6.89 | 7.70 | 7.45 | 7.90 | 6.12 | 36.68 |
| 1.75 C | 16.49 | 17.65 | 9.07 | 9.48 | 9.61 | 10.43 | 8.19 | 38.81 |
| 2.0 C | 18.21 | 19.94 | 10.23 | 11.56 | 11.49 | 11.80 | 10.37 | 40.97 |
| BurstGPT W2 | 9.28 | 10.53 | 6.05 | 6.98 | 6.47 | 6.68 | 6.21 | 28.26 |
| BurstGPT W1 | 14.08 | 16.30 | 8.08 | 9.21 | 9.09 | 9.30 | 7.43 | 37.04 |

*DP 4, reasoning: SLO attainment at 10 x the reference a block*

| schedule | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| 0.9 C | 0.973 | 0.905 | 0.984 | 0.878 | 0.994 | 0.989 | 0.996 | 0.000 |
| 1.0 C | 0.565 | 0.196 | 0.843 | 0.558 | 0.887 | 0.838 | 0.839 | 0.000 |
| 1.1 C | 0.016 | 0.015 | 0.289 | 0.495 | 0.449 | 0.391 | 0.420 | 0.000 |
| 1.25 C | 0.001 | 0.000 | 0.106 | 0.510 | 0.371 | 0.363 | 0.390 | 0.000 |
| 1.5 C | 0.000 | 0.000 | 0.128 | 0.430 | 0.296 | 0.273 | 0.334 | 0.000 |
| 1.75 C | 0.000 | 0.000 | 0.117 | 0.407 | 0.264 | 0.244 | 0.284 | 0.000 |
| 2.0 C | 0.000 | 0.000 | 0.170 | 0.372 | 0.238 | 0.218 | 0.239 | 0.000 |
| BurstGPT W2 | 0.233 | 0.202 | 0.376 | 0.448 | 0.451 | 0.435 | 0.430 | 0.000 |
| BurstGPT W1 | 0.000 | 0.000 | 0.123 | 0.397 | 0.270 | 0.251 | 0.296 | 0.000 |

*DP 4, mixed: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| 0.9 C | 1.33 | 1.23 | 1.32 | 1.25 | 1.07 | 1.07 | 1.24 | 33.09 |
| 1.0 C | 3.01 | 2.04 | 1.91 | 2.55 | 1.92 | 1.65 | 2.03 | 39.02 |
| 1.1 C | 5.92 | 5.76 | 2.98 | 3.65 | 2.82 | 2.84 | 3.25 | 44.13 |
| 1.25 C | 10.18 | 10.80 | 4.62 | 5.39 | 4.51 | 4.85 | 4.86 | 49.49 |
| 1.5 C | 16.59 | 16.84 | 7.35 | 7.73 | 7.85 | 7.48 | 7.11 | 55.63 |
| 1.75 C | 21.71 | 22.27 | 9.39 | 9.19 | 9.44 | 9.88 | 8.69 | 61.02 |
| 2.0 C | 25.08 | 25.36 | 11.39 | 11.28 | 11.33 | 11.68 | 9.96 | 64.61 |
| BurstGPT W2 | 12.86 | 13.07 | 6.99 | 7.26 | 6.89 | 7.20 | 6.43 | 44.76 |
| BurstGPT W1 | 19.26 | 19.87 | 8.74 | 9.14 | 8.86 | 9.11 | 8.23 | 56.48 |

*DP 4, mixed: SLO attainment at 10 x the reference a block*

| schedule | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| 0.9 C | 0.948 | 0.979 | 0.965 | 0.970 | 0.994 | 0.994 | 0.980 | 0.000 |
| 1.0 C | 0.409 | 0.751 | 0.753 | 0.599 | 0.791 | 0.895 | 0.749 | 0.000 |
| 1.1 C | 0.019 | 0.090 | 0.146 | 0.403 | 0.464 | 0.474 | 0.379 | 0.000 |
| 1.25 C | 0.004 | 0.003 | 0.003 | 0.393 | 0.363 | 0.344 | 0.320 | 0.000 |
| 1.5 C | 0.000 | 0.000 | 0.009 | 0.381 | 0.305 | 0.318 | 0.300 | 0.000 |
| 1.75 C | 0.000 | 0.000 | 0.016 | 0.388 | 0.304 | 0.279 | 0.291 | 0.000 |
| 2.0 C | 0.000 | 0.000 | 0.031 | 0.360 | 0.290 | 0.266 | 0.279 | 0.000 |
| BurstGPT W2 | 0.249 | 0.258 | 0.295 | 0.490 | 0.466 | 0.454 | 0.456 | 0.000 |
| BurstGPT W1 | 0.000 | 0.000 | 0.018 | 0.360 | 0.311 | 0.284 | 0.276 | 0.000 |

Drain throughput under overload (blocks a second, the mean of 1.5 C, 2.0 C and W1):

| workload | fcfs | mlfq | dws | lo | fsnm | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|---|
| chat | 78.0 | 76.8 | 83.4 | 77.0 | 81.3 | 80.6 | 80.4 | 46.0 |
| reasoning | 114.1 | 110.5 | 126.8 | 112.7 | 121.4 | 120.6 | 121.6 | 68.7 |
| mixed | 89.3 | 89.7 | 97.0 | 89.1 | 95.6 | 95.6 | 93.1 | 50.7 |

Moves over a cell's nine schedules (35,754 requests): FS 640 / 1,292 / 1,585 (1.8%, 3.6%, 4.4%; chat / reasoning / mixed), the Oracle 2,219 / 1,614 / 2,845 (6.2%, 4.5%, 8.0%), 89-98% of them preemptions, none failed.

What DP 4 adds:
1. **Four servers drain twice what two do**: FS's drain throughput is 1.93-1.98x DP 2's, and the order of the arms is the same (DWS 1.5-5% above FS, FS 3-7% above FCFS, SGLang 0.53-0.57x FS).
2. **FS against FCFS**: from 1.0 C on FS's mean is 1.1-2.2x lower on every workload (chat 1.0 C 1.13x, reasoning 1.0 C 1.31x, mixed 1.0 C 1.82x; 1.4-2.2x from 1.1 C on). At 0.9 C FCFS has the lowest mean of all arms on chat (1.37 s against FS's 1.56) and FS is 10% and 20% lower on reasoning and mixed: a likely reading, not measured: with four servers behind one least-load front a 0.9 C load rarely fills a server's 32 rows, so FS's plans of two forwards and its preemption have little to win there.
3. **FS against block-synchronous DWS**: on reasoning DWS's mean is lower at every load (4-13%), on chat from 1.1 C on (8-15%), on mixed from 1.25 C on (2-5%); FS's is lower on chat at 0.9 C (9%) and on mixed at 0.9-1.1 C (5-19%). The SLO attainment stays FS's: from 1.1 C on DWS meets the SLO for at most 1% of chat's requests, 0.3-15% of mixed's and 11-29% of reasoning's, FS for 15-20%, 27-47% and 22-39%.
4. **The Oracle and the Length-Oracle** as on DP 2: the Oracle 7-23% below FS's mean from 1.25 C on (chat and reasoning; mixed 5-15% from 1.5 C on), the Length-Oracle the highest SLO attainment from 1.1 C on (mixed from 1.25 C on; 0.24-0.51).
5. **The moves still show no gain**: FS against fsnm is 2% lower to 5% higher on chat, 2-10% higher on reasoning, 14% lower to 8% higher on mixed. Chat's two jobs ran one after the other on the same node (c1006a-s25), the closest to a paired run here, and differ by -2% to +5%.

**Summary of the B200 DP cells.** FS's estimate-driven, intra-block-preemptive scheduling keeps its mean 1.4-2.6x below FCFS's (and MLFQ's) from 1.1 C on, on both deployments, and SGLang, at 0.53-0.57x FS's throughput, is saturated at every load. Against block-synchronous DWS, FS keeps a much higher SLO attainment but not a lower mean: on a B200 the block-synchronous engine drains 1.5-5% more than FS's plans of two forwards, and above capacity DWS's mean is 2-15% lower on most cells. Moving requests between GPUs (0.6-8% of requests) changes nothing measurable under a least-load front whose servers stay balanced. What would settle the open points: the moves on the same servers with and without moves; and an Oracle table from this engine's own forwards (traced on the B200 and run again: below). Why the block-synchronous engine drains more here is Section 62.6: FS's small eager prefills, and on the RTX PRO 6000 DWS's padding to graphs at powers of two.

### 62.6 Why FS does not beat block-synchronous DWS on a B200 (2026-11-21; user: "调查一下为啥FS比不过block level的dws，在pro6000上应该是轻松超过的")

**The swing is DWS's execution, not FS's scheduling.** Drain throughput under overload (blocks a second, the mean of 1.5 C, 2.0 C and W1):

| | chat | reasoning | mixed |
|---|---|---|---|
| RTX PRO 6000, one GPU: FS / block-synchronous DWS (jobs 52097646-47, 52097926; 52122147-49) | 10.65 / 9.03 (-15%) | 16.42 / 14.21 (-13%) | 12.60 / 10.78 (-14%) |
| B200, DP 2 a GPU: FS / block-synchronous DWS (Section 62.5) | 20.4 / 21.05 (+3%) | 31.2 / 32.5 (+4%) | 24.25 / 24.7 (+2%) |

On the RTX PRO 6000, FS's mean was 1.5-2.6x below DWS's at every load: DWS was past its own capacity already at 0.9 C (its median at 0.9 C on chat 9.6 s against FS's 5.5). On a B200 the two engines drain about as much, and the comparison is left to the policies.

**Diagnosis on one B200** (jobs 52236758-61, snapshot `b200prof_20261121`: chat at 1.5 x one GPU's C, 1,200 requests, `dp_arm.sbatch` with one server and no moves, `FLUX_PLAN_TIMING`; FS and DWS on the same node, at the same time):

| | FCFS | DWS (block-synchronous) | FS |
|---|---|---|---|
| drain, blocks a second | 18.76 | 20.94 | 20.13 |
| mean latency (s) | 36.66 | 15.44 | 18.78 |
| row-forwards an output block | 15.97 | 15.98 | 15.84 |
| plans: decode / with a prefill | 1,492 / 801 | 92 / 87 | 276 / 477 |
| prompts a prefill | 1.5 | 13.8 | 2.5 |

1. **A forward costs what its rows cost.** A forward of 32 rows (canvases of 256, 8,192 tokens) takes about 87 ms, 2.6-2.9 ms a row-forward whatever the row count (FS's decode-only plans: 12.9 ms + 2.62 ms a row-forward). A block-synchronous plan runs every row's block to its end, so its rows finish one after another and its forwards shrink (DWS: 30.9 forwards a plan, 15.4 live rows a forward); with decode graphs at every row count (this engine) a shrinking forward replays the graph of its own size and nothing is wasted. The three arms need the same row-forwards an output block (15.84-15.98; at full forwards the fused commit seldom finds a free row).
2. **The prefill is where FS loses.** A prefill is an eager forward with about 20 ms of mostly host work whatever its size (Section 57: 2-3 ms of GPU work for a short prompt): FCFS's prefill-only plans take 21.5 ms for one prompt and 25.7 ms for four, DWS's 34-42 ms for 7-20 prompts; an FS plan of 32 rows takes 178.2 ms without a prefill and 196-200 ms with one of 1-7 prompts. FS admits arrivals as they come (R = 128), so 63% of its plans carry a prefill of 2.5 prompts; block-synchronous DWS prefills only between its block-long plans, 13.8 prompts at a time; FCFS (one forward a plan, prefill first) prefills 801 times. That is about 6 s more of FS's 137 s than DWS's spent in prefills, -4% drain, as measured.
3. **Near capacity a few percent of throughput is a lot of latency.** The two FS runs differ only in their node (and the policy log, which costs FS time): 20.13 against 20.75 blocks a second, 18.78 against 16.66 s mean. So FS's 4% of drain behind DWS is 10-20% of mean latency above capacity, the gap Section 62.5 found (and also why two arms on different nodes differ as much).
4. **Why the RTX PRO 6000 was different: decode graphs at 1, 2, 4, 8, 16 and 32 rows only** (the main experiments' engine, `experiments/gemma/README.md` §2; every arm there, DWS's command included). A block-synchronous forward with 17-31 live rows replays the 32-row graph. Simulated over this workload's per-block forwards (16,508 blocks of the B200 trace, plans of 32 rows): 14.1 live rows a forward, and graphs at powers of two compute 1.19x the live row-forwards, the size of DWS's 13-15% deficit there; FS's forwards are mostly full and lose little to padding. (On the RTX PRO 6000 the decode forward is also several times longer, so the 20 ms of a prefill weighed less.)
5. **The policies.** FS is faster for short requests and slower for long ones (DP 2, 1.5 C: one-block requests 3.55 against 3.72 s, median 1.35 against 2.38 s on chat; four blocks and more 43.2 against 37.5 s on chat, 39.0 against 32.2 on mixed), which is why its SLO attainment is far higher while above capacity the long requests set the mean. FS's ranking at admission is weak and good after the first denoising step (policy log of job 52236761: Spearman of the priority with the true forwards 0.47 at admission, 0.81 after the mask vector; a one-block request ranked behind a request of three blocks or more in 24% of pairs at admission, 4.7% after). DWS's aging (0.1 / 30 s) bounds how long a long request waits; FS has none.

**What would change it.** (a) Prefill graphs (Section 57.3: about 17 of a prefill's 20 ms), for every arm: FCFS gains most (801 prefills), DWS least (87). (b) FS batching its prefills: admit arrivals together (when k are waiting or the oldest has waited T) while the residents keep the forwards full, which FS's R = 128 allows; FS's own admission, at a small delay to new requests. (c) For the RTX PRO 6000 results: block-synchronous DWS with decode graphs at every row count would lose about 16% of its row-forwards to padding less (the simulation's 1.19x); the main experiments' FS-over-DWS margin there partly comes from the padding.

### 62.7 Why FS's scheduling gains nothing on Diffusion-Gemma, and what was tried (2026-11-21; user: "你就分析gemma的问题", "多卡可以让R变得很大吗", "把这些试试吧", "854条的calibration效果是怎么样的")

**FS's scheduling gain on Diffusion-Gemma is near zero on either GPU.** On LLaDA (the main experiments, Stampede3) FS beats the one-forward DWS, which runs FS's engine, by 1.22-1.72x at 1.5 C. On Diffusion-Gemma, RTX PRO 6000 (jobs 52097646-51, 52097926): FS's mean over the one-forward DWS's is 0.95-1.03 on chat, 0.95-1.41 on reasoning, 0.99-1.25 on mixed (1.5 C: 0.98, 1.05, 1.04). The 1.3-3.9x over block-synchronous DWS there came from Section 62.6's padding.

**Estimates.** On the 1,200 chat requests of the B200 diagnosis (Kendall tau with the forwards they took): DWS's predictor 0.533, FS at admission 0.329, FS after the first denoising step 0.642 (LLaDA: 0.44-0.51, 0.32-0.39, 0.57-0.64). FS's refined estimate is the better one, but a request has it only after its first denoising step.

**Mechanism, from FS's policy log** (job 52236761, R = 128): 40% of the latency is before the first denoising step (6.39 of 16.08 s; 4.77 s of it waiting for a resident's place beyond R = 128), ordered by the weak admission estimate; requests ranked much too long wait 14.0 s for their first step (mostly short: 1.27 blocks); one-block requests ranked in the longer half take 11.59 s against 1.28 s.

**Paired runs on one B200** (`experiments/gemma/diag_seq.sbatch`: arms one after another on the same GPU, chat at 1.5 x one GPU's C, 1,200 requests, policy logs; jobs 52238603 and 52246741, snapshot `b200fix_20261121`; the two jobs ran an hour apart, so compare within a job):

| run | mean | P90 | drain | 1 block | 4+ blocks | wait for the first step | SLO@10 |
|---|---|---|---|---|---|---|---|
| DWS (block-synchronous) | 15.27 / 15.45 | 54.2 / 53.9 | 20.79 / 21.06 | 4.09 / 4.29 | 40.6 / 40.4 | | 0.000 |
| FS, R 128 | 18.66 | 65.0 | 20.13 | 5.60 | 47.3 | 7.80 s | |
| FS, R 256 | 16.90 / 17.62 | 66.6 / 70.5 | 20.62 / 20.22 | 2.71 / 2.66 | 46.1 / 46.7 | 3.36 / 3.55 s | 0.172 |
| FS, R 384 | 16.90 | 67.1 | 20.53 | 2.67 | 46.2 | 3.33 s | |
| FS, R 256, first step first | 17.34 | 68.2 | 20.44 | 1.79 | 47.4 | 0.61 s | 0.171 |
| FS, R 256, Gittins estimate (no row contention) | 16.78 | 65.9 | 20.45 | 1.90 | 48.1 | 1.94 s | 0.181 |
| FS, R 256, unmasked factor 1.5 | 18.41 | 72.3 | 20.54 | 7.69 | 40.8 | 14.07 s | 0.154 |
| FS, R 256, unmasked factor 2.0 | 19.53 | 74.6 | 20.51 | 8.76 | 40.6 | 15.63 s | 0.152 |

1. **R.** One B200's pool holds 2,180 pages (BF16 KV, GMU 0.8) and a resident takes about 3, so R = 256-600 fits one GPU; data parallelism does not raise a server's R relative to its load (each server has its own pool and load), TP would at a throughput cost. R = 256 removes the wait for a resident's place (one-block requests 5.60 -> 2.71 s, 34% below DWS's); 384 adds nothing.
2. **The remaining gap is a priority inversion between the estimate stages.** The admission estimate regresses to the mean (true forwards 9 / 31 / 50 / 67 / 87 for 1-5 blocks, estimates 22.5 / 32.1 / 35.6 / 39.6 / 49.3), the mask vector's spreads (7.5 / 46.7 / 54.3 / 59.9 / 71.0): any new request (median 31) outranks a started request of 2-5 blocks (47-71) and pauses it, again and again above capacity (two-block requests: mean 10.4 s from their first step to their end, median block 1.8 s). DWS never preempts a started request. Requests of two blocks lose most (DWS 9.5-10.7 s, FS 12.8-15.4 s).
3. **First step first** (`--policy-first-step`, new: a request in a plan runs its first denoising step before every other, then is ranked by its mask vector) removes the short requests' wait (0.61 s; one-block requests 1.79 s); **the unmasked factor** (`--policy-unmasked-factor`, new) brings the long requests to DWS's (40.6-40.8 s) but starves the short ones, which cannot be told apart before their first step; **Gittins** (`--policy-estimate gittins`, existing; the row contention off, since it prices the mean only) gives the best mean, 8.6% above DWS's.
4. **The rest is throughput.** The FS runs drain 0.8-4.0% less than DWS (2.5-4.0% in the second job) (Section 62.6: the small eager prefills), and near capacity the mean moves about 3.6x the drain (two identical FS runs: +3.1% drain, -11.3% mean). Gittins's 2.9% less drain accounts for about 10% of mean, more than its 8.6% gap: with DWS's drain, FS's order is at least as good on the mean, and far better for short requests and the SLO.

**The 854 calibration requests against the 614** (offline: the policy log's admission and mask vectors and forwards of the 1,200 requests replayed through `RequestPolicy` with each profile; `fluxserve_snapshots/test_logs/calib_eval.py`, job 52247747; two logs agree): tau at admission 0.375 (614) / 0.381 (854) / 0.383 (854 traced on the B200), after the first step 0.700 / 0.715 / 0.715; the 854 calibrate the ends better (one block 11 -> 8 forwards, true 9; five blocks 65 -> 73, true 87) and the middle as little (two blocks 47-49, true 31). Retracing them on the B200 (Section 62.5's rebuild: mask vectors cosine 0.9985 to the RTX PRO 6000's, 87% the same block count) changes nothing measurable; the B200 Oracle table does (the Oracle below DWS nearly everywhere on DP 2 and DP 4 chat).

**Which flux_policy runs.** The venv's editable install of flux-scheduler (scikit-build-core's finder, first on `sys.meta_path`) served `~/osdi_sys/FluxServe-research`'s flux_policy and flux_scheduler to every server, whatever PYTHONPATH; that flux_policy is byte for byte the snapshots' (`diff -rq` against `b200dp_arms_20261121` and `b200prof_20261121`), so the results above stand. `fluxserve/__init__.py` (and the tests' conftest) now put a finder for flux_policy alone first, so a tree's policy is the one that runs (`FLUX_POLICY_FROM_VENV=1` restores the old order; the start-up banner names `policy_module`); flux_scheduler, the native build, stays the installed one. Tests: `test/runtime/test_sched_policy_first_step.py` (4) with the policy suites, 74 passed (job 52246596).

**Next.** FS with R = 256, first step first or the Gittins estimate, and prefills batched (admit arrivals together while the residents keep the rows full) to recover the 3-4% of drain; then the cells of Section 62.5 again.

### 62.8 Decode graphs: every row count for FS, the engine's default for the baselines (2026-11-21; user: "只有fs用这个，因为别的论文并没有改这个，加上这个就搞笑了啊")

The decision: FS and its Oracle capture decode graphs at every row count to B_f (FS's engine optimization); the baselines (FCFS, DWS, the Length-Oracle, MLFQ) take the engine's default, graphs at 1, 2, 4, 8, 16 and 32 rows, as their published systems and the RTX PRO 6000 campaign (`experiments/gemma/README.md` §2) run; the capacity reference stays on FS's engine. `configs/flux_gemma_b200.sh` sets this per arm (`GRAPHBS` overrides it). What it does, from the B200 diagnosis (Section 62.6): with graphs at powers of two FS would compute 1.8% more row-forwards than it does (its forwards are mostly full), FCFS 0.8%, and block-synchronous DWS about 19% (its plans' forwards shrink as rows finish, 15.6 live rows of 32 on average, and replay the next larger graph). The paper states the configuration and these numbers.

The baselines run again with it on DP 2 and DP 4 (snapshot `b200base_20261121`, jobs 52253516-51: fcfs, mlfq, dws, lo); FS runs again once its configuration from the prefill-batching runs is chosen.

### 62.9 The final B200 configuration and the SLO (2026-11-21; user: "SLO 达成率，Poisson 1.5 C（每块延迟不超过 5 倍满 batch 的每块时间）。slo是这个，改掉w所有的都得重跑，当然是改动越小越好，我的想法就是除了fs，其他的graph都用2的幂次")

**The SLO** is the paper's: a request meets it when its latency per output block is within 5 times the time of a block at a full batch. On the B200 engine that time is 1.188 s: 13.33 forwards a block (the mixed pool's blocks in the B200 trace; chat 15.95, reasoning 10.17) times 89.1 ms, the median forward of 32 rows without a prefill on FS's engine (FCFS's: 88.3 ms); the threshold is 5.94 s a block. `read_cell.py --full-block 1.188` prints it as `slo_fb`. The earlier columns (`slo5`, `slo10`: times the light run's 0.115 s a block) are the RTX PRO 6000 campaign's form and much stricter. On the prefill-batching runs (job 52251715, chat 1.5 C, one B200, DWS with graphs at every row count): DWS 0.777, FS with Gittins 0.788, every FS with batched prefills 0.815-0.822.

**FS's configuration, the smallest change that keeps the formula** (the row contention w stays, so no Gittins estimate; no first step first): R = 256 and `--prefill-batch 16 --prefill-batch-wait-ms 1000`, with the B200 profiles (`profile_gemma_b200_c854[_mask].npz`). On job 52251715 it matched DWS-with-full-graphs on the mean (14.65 against 14.63 s) and passed it on the SLO (0.815 against 0.777); against the baselines' configuration of Section 62.8 (graphs at powers of two) DWS computes about 19% more. MLFQ runs at FS's R (Section 2's rule), so at 256; the Oracle runs FS's engine (R 256, batched prefills, graphs at every row count) with the B200 Oracle table; fsnm (no measurable effect of the moves, Sections 62.5-62.7) is not run again.

The runs (snapshot `b200base_20261121`, `jobs.txt`): fcfs, dws, lo with graphs at powers of two, 52253516-51 (their mlfq at R 128 cancelled); mlfq at R 256, 52255325-30; FS (with moves) and the Oracle with the B200 tables, 52255485-96 (a first submission without the B200 tables, 52255331-43, cancelled before it ran).

**Prefill batching elsewhere?** (user: "那这个赞批需要对别的模型也一起优化吗"; measured on the RTX PRO 6000, job 52259187: the campaign's FS as it ran, snapshot `gemma_rtx_arms_20261120`, chat at 1.5 C, `FLUX_PLAN_TIMING`). A decode-only plan of 32 rows takes 353.4 ms there (176.7 ms a forward, twice the B200's), and a plan that also prefills 1-6 prompts 7.7-13 ms more (B200: 18-22 ms): the eager prefill's host work hides behind a long forward. FS prefilled 518 times (2.3 prompts each, as on the B200), about 2.0% of its GPU time; batching 13.8 a prefill would win about 1.6%. So batching is the B200's setting for Diffusion-Gemma only; the RTX PRO 6000 runs (and LLaDA's, with forwards as long) stay as they are.

### 62.10 The final comparison on data-parallel B200s (2026-11-21; the configuration and SLO of Section 62.9; snapshot `b200base_20261121`, the last job of each name in its `jobs.txt`)

*FS and the Oracle ran again on 2026-11-23, at T 4 (8 while requests wait) and without moves. Their tables, and the findings below checked again with them, are in Section 68.3.*

**Runs.** fcfs, dws and lo with graphs at powers of two, 52253516-51; mlfq at R 256, 52255325-30; FS (with moves) and the Oracle, both at R 256 with batched prefills, graphs at every row count and the B200 tables, 52255485-96; SGLang, Section 62.5's runs (52173272-77). Every run's options were checked in its `command.txt`. Five DP 2 runs had landed on node c0900a-s25 (52253521 dws reasoning, 52253536 lo reasoning, 52255326 mlfq reasoning, 52255485 fs chat, 52255490 Oracle mixed). In each of them server 0 served 18-28% fewer requests than server 1 (the front's counts in `dp_stats.jsonl`; FS on chat 10,415 against 14,139). So one GPU or host of that node is slow, and the least-in-flight front sent it less. The servers of every other run are within 5.2% of each other (all but one within 3%). The five ran again on other nodes (52273328-32, with the same options). The exclusion was set with `scontrol update JobId=<id> ExcNodeList=c0900a-s25`, as HiPerGator's sbatch ignores `SBATCH_EXCLUDE`. The tables use the new runs, whose servers are within 1.1% of each other. In a data-parallel run, check the front's `served` counts before reading its latencies. Read with `read_cell.py <w> <dirs> --light <light.jsonl> --full-block 1.188`. The statistics cover the requests after the first 10%, and a request that did not complete misses the SLO. Every request was served, except one of SGLang's on DP 2 reasoning and one on DP 4 mixed (W2, an HTTP 500, as in Section 62.5).

*DP 2, chat: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 3.62 | 4.25 | 4.48 | 3.62 | 1.74 | 1.80 | 48.42 |
| 1.0 C | 5.21 | 10.27 | 5.90 | 4.52 | 3.02 | 2.91 | 57.42 |
| 1.1 C | 11.10 | 18.03 | 8.73 | 6.96 | 4.66 | 4.49 | 63.85 |
| 1.25 C | 18.89 | 27.14 | 12.63 | 9.69 | 7.67 | 6.86 | 72.32 |
| 1.5 C | 28.87 | 35.40 | 18.43 | 14.10 | 12.91 | 10.64 | 83.34 |
| 1.75 C | 35.44 | 44.00 | 22.35 | 17.41 | 16.87 | 13.56 | 89.64 |
| 2.0 C | 40.69 | 48.34 | 25.28 | 20.28 | 20.54 | 16.19 | 95.37 |
| BurstGPT W2 | 34.35 | 41.51 | 22.90 | 18.22 | 18.57 | 15.13 | 106.56 |
| BurstGPT W1 | 53.25 | 63.38 | 31.70 | 24.38 | 24.57 | 19.48 | 139.64 |

*DP 2, chat: SLO attainment (latency per block within 5.94 s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 | 0.041 |
| 1.0 C | 0.999 | 0.926 | 0.982 | 1.000 | 1.000 | 1.000 | 0.023 |
| 1.1 C | 0.606 | 0.375 | 0.917 | 0.962 | 0.999 | 0.999 | 0.015 |
| 1.25 C | 0.274 | 0.147 | 0.843 | 0.916 | 0.950 | 0.961 | 0.008 |
| 1.5 C | 0.153 | 0.071 | 0.743 | 0.838 | 0.854 | 0.892 | 0.005 |
| 1.75 C | 0.101 | 0.040 | 0.688 | 0.781 | 0.788 | 0.832 | 0.003 |
| 2.0 C | 0.081 | 0.038 | 0.644 | 0.737 | 0.698 | 0.788 | 0.002 |
| BurstGPT W2 | 0.309 | 0.273 | 0.696 | 0.781 | 0.734 | 0.809 | 0.015 |
| BurstGPT W1 | 0.045 | 0.017 | 0.675 | 0.776 | 0.730 | 0.824 | 0.000 |

*DP 2, reasoning: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 1.99 | 2.49 | 2.05 | 2.01 | 1.18 | 1.08 | 23.29 |
| 1.0 C | 2.44 | 6.79 | 3.02 | 2.30 | 1.75 | 1.56 | 31.24 |
| 1.1 C | 5.64 | 11.11 | 4.82 | 3.55 | 2.50 | 2.32 | 30.81 |
| 1.25 C | 10.29 | 15.32 | 7.45 | 5.49 | 4.45 | 3.62 | 35.06 |
| 1.5 C | 15.26 | 20.55 | 10.44 | 8.99 | 8.15 | 5.83 | 42.18 |
| 1.75 C | 19.94 | 24.29 | 13.25 | 11.33 | 10.84 | 7.91 | 45.46 |
| 2.0 C | 21.87 | 27.11 | 14.46 | 13.56 | 13.56 | 10.38 | 47.31 |
| BurstGPT W2 | 17.84 | 23.48 | 13.47 | 12.11 | 12.61 | 9.88 | 53.88 |
| BurstGPT W1 | 28.50 | 36.93 | 19.15 | 15.94 | 17.41 | 11.62 | 71.46 |

*DP 2, reasoning: SLO attainment (latency per block within 5.94 s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.117 |
| 1.0 C | 1.000 | 0.841 | 0.994 | 1.000 | 1.000 | 1.000 | 0.032 |
| 1.1 C | 0.941 | 0.450 | 0.933 | 0.970 | 1.000 | 1.000 | 0.064 |
| 1.25 C | 0.547 | 0.244 | 0.844 | 0.909 | 0.946 | 0.974 | 0.051 |
| 1.5 C | 0.292 | 0.141 | 0.765 | 0.801 | 0.826 | 0.904 | 0.028 |
| 1.75 C | 0.172 | 0.101 | 0.679 | 0.724 | 0.745 | 0.827 | 0.017 |
| 2.0 C | 0.150 | 0.086 | 0.651 | 0.662 | 0.671 | 0.752 | 0.014 |
| BurstGPT W2 | 0.381 | 0.294 | 0.699 | 0.721 | 0.709 | 0.765 | 0.072 |
| BurstGPT W1 | 0.110 | 0.040 | 0.665 | 0.728 | 0.699 | 0.804 | 0.002 |

*DP 2, mixed: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 2.69 | 3.53 | 3.25 | 2.72 | 1.58 | 1.27 | 34.05 |
| 1.0 C | 3.43 | 8.44 | 4.17 | 3.14 | 2.50 | 2.00 | 40.44 |
| 1.1 C | 8.30 | 13.59 | 5.97 | 5.22 | 3.40 | 3.20 | 46.44 |
| 1.25 C | 13.21 | 20.70 | 8.41 | 7.43 | 5.37 | 4.99 | 52.24 |
| 1.5 C | 21.15 | 29.23 | 11.24 | 9.28 | 8.64 | 7.12 | 61.47 |
| 1.75 C | 27.04 | 34.44 | 13.68 | 11.53 | 10.94 | 9.04 | 67.02 |
| 2.0 C | 30.79 | 38.18 | 16.31 | 13.35 | 12.95 | 10.59 | 69.97 |
| BurstGPT W2 | 25.51 | 33.25 | 15.34 | 12.82 | 12.69 | 9.70 | 77.34 |
| BurstGPT W1 | 40.18 | 49.92 | 19.22 | 14.91 | 15.82 | 11.81 | 101.96 |

*DP 2, mixed: SLO attainment (latency per block within 5.94 s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.059 |
| 1.0 C | 1.000 | 0.943 | 0.996 | 1.000 | 1.000 | 1.000 | 0.040 |
| 1.1 C | 0.765 | 0.491 | 0.953 | 0.968 | 1.000 | 1.000 | 0.030 |
| 1.25 C | 0.435 | 0.197 | 0.895 | 0.924 | 0.965 | 0.975 | 0.023 |
| 1.5 C | 0.216 | 0.080 | 0.830 | 0.880 | 0.892 | 0.924 | 0.010 |
| 1.75 C | 0.138 | 0.050 | 0.779 | 0.829 | 0.834 | 0.876 | 0.006 |
| 2.0 C | 0.113 | 0.045 | 0.706 | 0.782 | 0.781 | 0.831 | 0.006 |
| BurstGPT W2 | 0.348 | 0.279 | 0.744 | 0.786 | 0.781 | 0.850 | 0.046 |
| BurstGPT W1 | 0.077 | 0.021 | 0.760 | 0.835 | 0.810 | 0.871 | 0.001 |

*DP 4, chat: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 3.41 | 3.78 | 4.28 | 3.47 | 1.56 | 1.40 | 38.06 |
| 1.0 C | 3.84 | 6.64 | 5.25 | 3.92 | 2.89 | 2.33 | 47.11 |
| 1.1 C | 7.86 | 13.14 | 7.28 | 5.46 | 4.08 | 4.00 | 52.74 |
| 1.25 C | 14.30 | 19.98 | 10.82 | 7.89 | 6.62 | 5.76 | 59.01 |
| 1.5 C | 23.00 | 28.11 | 15.10 | 11.58 | 10.78 | 8.72 | 66.39 |
| 1.75 C | 28.85 | 35.90 | 18.76 | 14.27 | 13.56 | 11.39 | 71.85 |
| 2.0 C | 32.68 | 39.26 | 21.16 | 16.98 | 17.03 | 13.31 | 76.92 |
| BurstGPT W2 | 17.86 | 21.37 | 12.90 | 10.68 | 9.45 | 8.20 | 53.08 |
| BurstGPT W1 | 26.42 | 33.28 | 17.26 | 13.63 | 13.19 | 10.71 | 69.51 |

*DP 4, chat: SLO attainment (latency per block within 5.94 s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.071 |
| 1.0 C | 1.000 | 0.954 | 0.998 | 1.000 | 1.000 | 1.000 | 0.036 |
| 1.1 C | 0.827 | 0.691 | 0.955 | 0.981 | 1.000 | 1.000 | 0.026 |
| 1.25 C | 0.434 | 0.284 | 0.875 | 0.937 | 0.958 | 0.974 | 0.014 |
| 1.5 C | 0.208 | 0.123 | 0.783 | 0.861 | 0.873 | 0.913 | 0.011 |
| 1.75 C | 0.143 | 0.061 | 0.716 | 0.803 | 0.803 | 0.856 | 0.011 |
| 2.0 C | 0.115 | 0.047 | 0.671 | 0.748 | 0.735 | 0.808 | 0.007 |
| BurstGPT W2 | 0.432 | 0.373 | 0.755 | 0.803 | 0.811 | 0.860 | 0.092 |
| BurstGPT W1 | 0.184 | 0.091 | 0.732 | 0.804 | 0.806 | 0.865 | 0.011 |

*DP 4, reasoning: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 2.00 | 2.40 | 2.22 | 2.20 | 0.99 | 1.02 | 19.87 |
| 1.0 C | 2.41 | 5.61 | 2.97 | 2.37 | 1.66 | 1.45 | 24.23 |
| 1.1 C | 4.72 | 9.23 | 4.13 | 2.94 | 2.52 | 2.10 | 27.43 |
| 1.25 C | 7.78 | 14.48 | 6.28 | 4.73 | 3.63 | 3.44 | 31.25 |
| 1.5 C | 12.45 | 17.42 | 9.05 | 8.17 | 6.93 | 5.22 | 36.68 |
| 1.75 C | 16.16 | 21.89 | 11.35 | 10.14 | 9.25 | 6.72 | 38.81 |
| 2.0 C | 18.08 | 23.94 | 12.75 | 11.23 | 11.23 | 8.46 | 40.97 |
| BurstGPT W2 | 9.66 | 12.19 | 7.57 | 6.99 | 6.18 | 5.02 | 28.26 |
| BurstGPT W1 | 14.50 | 20.32 | 10.04 | 8.80 | 8.48 | 6.68 | 37.04 |

*DP 4, reasoning: SLO attainment (latency per block within 5.94 s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.172 |
| 1.0 C | 1.000 | 0.912 | 0.997 | 1.000 | 1.000 | 1.000 | 0.117 |
| 1.1 C | 0.984 | 0.621 | 0.957 | 0.984 | 1.000 | 1.000 | 0.088 |
| 1.25 C | 0.758 | 0.297 | 0.877 | 0.931 | 0.970 | 0.982 | 0.064 |
| 1.5 C | 0.421 | 0.218 | 0.781 | 0.807 | 0.853 | 0.917 | 0.037 |
| 1.75 C | 0.281 | 0.152 | 0.704 | 0.726 | 0.770 | 0.850 | 0.037 |
| 2.0 C | 0.238 | 0.131 | 0.655 | 0.679 | 0.700 | 0.779 | 0.033 |
| BurstGPT W2 | 0.569 | 0.454 | 0.762 | 0.767 | 0.797 | 0.861 | 0.172 |
| BurstGPT W1 | 0.345 | 0.173 | 0.734 | 0.769 | 0.781 | 0.846 | 0.039 |

*DP 4, mixed: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 2.62 | 2.86 | 2.99 | 2.82 | 1.11 | 1.06 | 33.09 |
| 1.0 C | 2.83 | 4.45 | 4.00 | 2.91 | 1.80 | 1.65 | 39.02 |
| 1.1 C | 5.24 | 8.77 | 4.97 | 3.64 | 2.89 | 2.73 | 44.13 |
| 1.25 C | 10.59 | 15.06 | 6.97 | 5.95 | 4.57 | 4.02 | 49.49 |
| 1.5 C | 16.81 | 22.10 | 10.03 | 7.56 | 7.11 | 6.06 | 55.63 |
| 1.75 C | 21.50 | 26.45 | 11.88 | 9.32 | 9.15 | 7.54 | 61.02 |
| 2.0 C | 24.80 | 29.94 | 14.13 | 11.79 | 10.80 | 8.93 | 64.61 |
| BurstGPT W2 | 13.68 | 16.21 | 9.06 | 8.34 | 6.74 | 5.62 | 44.76 |
| BurstGPT W1 | 19.63 | 24.55 | 11.03 | 8.80 | 8.79 | 7.16 | 56.48 |

*DP 4, mixed: SLO attainment (latency per block within 5.94 s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.080 |
| 1.0 C | 1.000 | 0.978 | 0.999 | 1.000 | 1.000 | 1.000 | 0.046 |
| 1.1 C | 0.994 | 0.818 | 0.981 | 0.994 | 1.000 | 1.000 | 0.028 |
| 1.25 C | 0.584 | 0.374 | 0.926 | 0.947 | 0.978 | 0.992 | 0.019 |
| 1.5 C | 0.304 | 0.166 | 0.840 | 0.901 | 0.910 | 0.942 | 0.012 |
| 1.75 C | 0.213 | 0.107 | 0.789 | 0.849 | 0.851 | 0.901 | 0.009 |
| 2.0 C | 0.169 | 0.082 | 0.726 | 0.790 | 0.801 | 0.856 | 0.006 |
| BurstGPT W2 | 0.479 | 0.415 | 0.791 | 0.808 | 0.848 | 0.901 | 0.102 |
| BurstGPT W1 | 0.270 | 0.144 | 0.804 | 0.853 | 0.855 | 0.902 | 0.015 |

**Findings** (from the tables):
1. **At Poisson 1.5 C, FS has the lowest mean latency and the highest SLO attainment of every arm except the Oracle, in all six cells.**
   - SLO attainment on DP 2 (chat / reasoning / mixed) and on DP 4:
     - FS: 0.854 / 0.826 / 0.892 and 0.873 / 0.853 / 0.910.
     - The Length-Oracle, the strongest baseline: 0.838 / 0.801 / 0.880 and 0.861 / 0.807 / 0.901.
     - DWS: 0.743 / 0.765 / 0.830 and 0.783 / 0.781 / 0.840.
     - FCFS 0.153-0.421, MLFQ 0.071-0.218, SGLang at most 0.037.
   - Mean latency as a multiple of FS's: FCFS 1.80-2.45x, MLFQ 2.51-3.38x, DWS 1.28-1.43x, LO 1.06-1.18x, SGLang 5.2-7.8x.
2. **Over all nine schedules, FS beats FCFS, MLFQ, DWS and SGLang in every cell, and leads LO except at the heaviest loads.**
   - FS's mean is below FCFS's (1.33-2.54x), MLFQ's (1.86-4.44x), DWS's (1.07-2.74x) and SGLang's (3.5-29.8x), and its SLO attainment is never below theirs.
   - Against LO, FS leads at every Poisson load up to 1.75 C: LO's mean is 1.02-2.54x FS's, and FS's SLO attainment is equal to or up to 4.6 points above LO's.
   - At 2.0 C and on BurstGPT, LO draws level with FS or passes it on DP 2:
     - Chat at 2.0 C, W2 and W1: LO's mean is 0.98-0.99x FS's, and its SLO attainment is 3.9-4.7 points higher.
     - Reasoning W2 and W1: means 0.96x and 0.92x, SLO 1.2 and 2.9 points higher.
     - Mixed W1: mean 0.94x, SLO 2.5 points higher. On mixed 2.0 C and W2, LO's SLO is 0.1-0.5 points higher.
   - On DP 4, LO draws level only on chat at 2.0 C: the means are equal and LO's SLO is 1.3 points higher.
3. **The Oracle (FS's engine with the B200 table) now bounds FS from above.** It has the lowest mean in 52 of 54 cells, at 0.67-0.98x FS's. The other two are at 0.9 C, at 1.03x, within noise. From 1.25 C its SLO attainment is 1.0-10.5 points above FS's. Section 62.5's Oracle, on the RTX PRO 6000 table, did not bound FS.
4. **The tail: ranking by estimated length trades the tail for the mean.**
   - In every cell, FCFS's P90 is below FS's at the heaviest loads (1.75 C or 2.0 C) and on BurstGPT W1. For example, on DP 4 reasoning at 1.5 C, FCFS's P90 is 19.84 s against FS's 23.04 s.
   - FS's P90 is below DWS's in every cell. It is below LO's too, except on DP 2 reasoning (2.0 C, W2, W1), DP 2 mixed (W2, W1) and DP 4 chat at 1.25 C.
5. **MLFQ at R 256 is worse than FCFS in every cell**: its mean is 1.09-2.78x FCFS's. At R 128 (Section 62.5) it was 0.68-1.57x.
6. **What moved since Section 62.5** (means at 1.5 C):
   - DWS: +31 to +37% (DP 2 chat 13.98 s to 18.43 s). The cause is the baselines' graphs at powers of two (Section 62.8): DWS's block-synchronous forwards shrink and replay the next larger graph. That costs about 19% more row-forwards, amplified near capacity.
   - FCFS (-10 to +6%) and LO (-7 to +6%): their forwards are full, so the graphs barely matter. The changes are the node's and the hour's (Section 62.6).
   - FS: -5 to -16% (R 256, batched prefills, the B200 profiles).
   - The Oracle: -12 to -24% (the same changes plus the B200 table).
   - MLFQ: +7 to +31% (R 128 to 256, and the graphs).
   - Conclusion on DWS: with DWS on graphs at every row count, FS matched its mean and passed its SLO attainment by about 4 points (job 52251715, Section 62.9). So **FS's margin over DWS on the mean comes from the graph configuration of Section 62.8; about 4 of its 6-11 points of SLO margin at 1.5 C do not.** The paper states that configuration.

## 64. Nemotron-Labs-Diffusion-14B: the compared algorithms on one and two B200s (2026-11-21/22; branch `fs_migration`; user: "然后把nemotron的也跑了", then "14B（B200 默认）" and "1 卡 + DP2"; snapshot `b200nemo_dp_20261121`, the last job of each name in its `jobs.txt`; DWS on 2026-11-22 from `b200nemo_dws_20261122`, after "pull过来train nemotron 14B吧")

*FS and the Oracle ran again on 2026-11-23, at T 4 and without moves. Their tables, and the findings of Section 64.3 checked again with them, are in Section 68.3.*

Section 63, on branch `b200_multigpu`, has the 14B's TP/DP grid against SGLang. This section compares the algorithms on the 14B with Section 62.9's configuration and SLO rule, carried over to Nemotron.

### 64.1 Setup

**Engine and arms.** The servers run `experiments/vllm/configs/flux_nemotron_b200.sh`, one server a GPU, through `experiments/gemma/dp_arm.sbatch MODEL=nemotron`. The engine is Section 61.3's B200 default: diffusion mode at threshold 0.9, blocks and pages of 32 tokens, FP8 KV on FA4, the paged scheduler, `--fused-ops qkv,norms`, B_f = 64. The arms:
- **FCFS**: R = B_f, one forward a plan, prefill first, graphs at powers of two.
- **MLFQ**: R 1,024, one forward a plan, rows change at block boundaries only, graphs at powers of two.
- **LO**: FCFS's execution, ranked once by the true output length. The tables come from the FCFS runs' output tokens (`build_lo_table.py --block-tokens 32`, one table a workload). Prompts FCFS did not serve take the Oracle's block count times 32.
- **FS**: R 1,024, plans of 2 forwards with decode-with-prefill, and the masked head. Graphs at every row count. Prefills are batched (16, or 1,000 ms). It ranks by the 854's B200 profiles and refreshes the estimate inside a request.
- **Oracle**: FS's engine, ranked by the true remaining forwards (the B200 table).
- **SGLang**: `NemotronFastDiffuser` (blocks of 32, threshold 0.9) on FlashInfer, with `--max-running-requests 128` and memory fraction 0.8. One server a GPU behind `dp_proxy.py`; dp_arm.sbatch starts SGLang again before every schedule.
- **DWS** (run on 2026-11-22 from snapshot `b200nemo_dws_20261122`, whose engine, config and `dp_arm.sbatch` give the same command line as `b200nemo_dp_20261121`'s): block-synchronous as published, so there are no plans and a plan runs every row's block to its end. R = B_f, with graphs at powers of two. It ranks each request once, at admission, by its predictor's table, ages it by 0.1 every 30 s, and never refreshes the rank. Without plans the full head runs, because Nemotron's masked head is the plan's step.
  - **Its predictor** is `experiments/m8/dws2/dws_surface.py` (private branch `dws_training`, commit 1055de2) with a `nemotron14_b200` entry (cap 2,048). It was trained on the CPU on the 614 calibration traces (`profile_nemotron14_b200.npz`): job 52356165, 1 h 51 min with 32 threads. The table and its `report.md` are in `experiments/m8/dws/nemotron14_b200_w3s/`, and the table covers every prompt of the three workloads.
  - **Its accuracy, against FS's, on the calibration traces** (Kendall tau with the forwards taken):

    | estimate | traces | tau |
    |---|---|---|
    | DWS, at admission | the 614, each predicted by the model fitted on the other half | 0.461 |
    | FS, at admission | the 854, out of ten folds (Section 65.1) | 0.408 |
    | FS, after the first forward | the 854, out of ten folds (Section 65.1) | 0.690 |

    The two sets and their splits differ. At admission DWS's estimate ranks better than FS's, and FS's ranks better once the first forward has run.
  - **Block-synchronous decoding costs the 14B much of its capacity.** On chat, FCFS block by block reaches C 1.901 against 2.986 with one-forward plans, 36% less (job 52288368). Three things cause this:
    - Without plans the full head runs, because Nemotron's masked head is the plan's step.
    - The shrinking batches replay the next graph at a power of two.
    - Each block waits for its slowest row: rows take 21.8 steps a block on average and 32 at most.
- **No arm retracts by priority.** Recompute preemption belongs to Diffusion-Gemma's paged runner.

**No cross-GPU moves.** dp_arm.sbatch turned the front's moves on for FS and the Oracle, and the servers refused every one with HTTP 409: a move needs `--preempt-recompute` and a runner that hands its token state over, and only Diffusion-Gemma's does. A refused move leaves the request on its server; `dp_router.py` counts it as failed and goes on. Each run had 502-2,457 refusals and moved nothing. So on DP 2, FS and the Oracle had only the least-in-flight placement that every arm has. dp_arm.sbatch now leaves the moves off for MODEL=nemotron.

**Time inputs.** Measured on the cap engine: one B200 with `capacity.sbatch CAP=nemob200` (jobs 52288363-65), DP 2 from its own bursts (`dp_arm.sbatch ARM=cap`, job 52288366):

| | chat | reasoning | mixed |
|---|---|---|---|
| C, one B200 (requests/s) | 3.078 | 5.68 | 3.811 |
| C, DP 2 (requests/s) | 6.109 | 11.26 | 7.762 |
| δ (ms) | 0.766 | 0.741 | 0.728 |

The prefill cost is 0.020503, 0.000636 and the context cost 0.03114.

**Profiles and tables.** The 854 were traced on a B200 (`trace_b200.sbatch MODEL=nemotron`, jobs 52288360-62) and built by `build_nemotron_b200.py` (job 52291788):
- The mask vectors are layer 19's, the layer with the best 10-fold cross-validated Kendall tau (0.676 at no PCA).
- A request takes 329 forwards and 17.5 blocks on average.
- The Oracle's table covers the 8,000 evaluation prompts.

**Schedules and SLO.**
- **Schedules.** `b200_inputs.py --model nemotron`: 1,200 requests a Poisson schedule on one B200 and 2,400 on DP 2; 3,875 in each BurstGPT schedule. SCEN_TIMEOUT is 3,600 s, since W2 on one GPU spans 2,515 s.
- **SLO.** A request meets it when its latency per 32-token block is within 5 x T_full = 4.29 s. T_full = 0.859 s, which is 18.64 forwards a block × 46.08 ms:
  - 18.64 is the mixed pool's mean in the evaluation traces (chat 20.79, reasoning 15.66).
  - 46.08 ms is the median decode-only forward at 64 rows (cap job 52288365).
- **Reading.** `read_cell.py <w> <dirs> --light <dp2_mixed_cap_52288366/light.jsonl> --full-block 0.859 --block-tokens 32`. The statistics cover the requests after the first 10%.

**Runs.**

| arm | jobs |
|---|---|
| FCFS | 52291830, 32, 34, 36, 38, 40 |
| SGLang | 52291831, 33, 35, 37, 39, 41 |
| FS and the Oracle | 52291855-66 |
| MLFQ | 52291867-72 |
| LO | 52307359-64 |
| DWS | 52369762-67 (snapshot `b200nemo_dws_20261122`) |

- Node c0900a-s25 was excluded from every run.
- Every FluxServe run's options were checked in its `command.txt`.
- Every request completed, and no schedule reached its time limit.
- On DP 2, the two servers' counts for each Poisson schedule are within 9.2% of each other. At the lightest loads the router's tie-break sends a few more requests to server 0.

### 64.2 Results

*One B200, chat: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 23.83 | 26.59 | 103.88 | 23.74 | 21.23 | 20.15 | 54.53 |
| 1.0 C | 38.19 | 45.90 | 113.37 | 32.63 | 26.77 | 25.09 | 73.25 |
| 1.1 C | 55.88 | 61.50 | 124.41 | 39.96 | 35.00 | 31.28 | 86.82 |
| 1.25 C | 76.69 | 78.21 | 136.36 | 49.64 | 44.85 | 38.84 | 107.55 |
| 1.5 C | 101.12 | 101.84 | 153.05 | 61.17 | 59.30 | 49.96 | 129.52 |
| 1.75 C | 119.51 | 115.96 | 160.57 | 70.02 | 68.24 | 57.94 | 146.29 |
| 2.0 C | 133.64 | 122.35 | 173.59 | 77.13 | 75.89 | 64.11 | 157.11 |
| BurstGPT W2 | 218.05 | 234.11 | 392.89 | 115.11 | 119.05 | 98.81 | 283.32 |
| BurstGPT W1 | 339.25 | 347.47 | 507.25 | 158.38 | 158.62 | 130.40 | 432.37 |

*One B200, chat: SLO attainment (latency per 32-token block within 4.29 s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 0.954 | 1.000 | 0.661 | 1.000 | 0.999 | 1.000 | 0.733 |
| 1.0 C | 0.731 | 0.944 | 0.625 | 0.999 | 0.991 | 0.998 | 0.566 |
| 1.1 C | 0.602 | 0.868 | 0.594 | 0.999 | 0.963 | 0.983 | 0.488 |
| 1.25 C | 0.487 | 0.755 | 0.563 | 0.968 | 0.926 | 0.962 | 0.389 |
| 1.5 C | 0.409 | 0.673 | 0.518 | 0.926 | 0.866 | 0.919 | 0.337 |
| 1.75 C | 0.357 | 0.551 | 0.481 | 0.881 | 0.823 | 0.878 | 0.283 |
| 2.0 C | 0.335 | 0.511 | 0.458 | 0.840 | 0.785 | 0.846 | 0.251 |
| BurstGPT W2 | 0.288 | 0.497 | 0.364 | 0.798 | 0.775 | 0.813 | 0.225 |
| BurstGPT W1 | 0.082 | 0.256 | 0.361 | 0.793 | 0.771 | 0.817 | 0.038 |

*One B200, reasoning: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 10.87 | 11.45 | 53.48 | 10.93 | 6.00 | 6.83 | 20.58 |
| 1.0 C | 14.62 | 18.97 | 58.87 | 12.60 | 10.95 | 11.40 | 30.07 |
| 1.1 C | 22.72 | 30.94 | 64.94 | 16.01 | 15.18 | 14.70 | 37.66 |
| 1.25 C | 32.93 | 44.26 | 70.19 | 21.14 | 20.38 | 19.36 | 48.04 |
| 1.5 C | 48.54 | 59.19 | 79.68 | 28.17 | 28.08 | 25.85 | 62.16 |
| 1.75 C | 58.40 | 71.08 | 88.91 | 33.28 | 34.38 | 31.10 | 71.07 |
| 2.0 C | 65.69 | 80.79 | 93.83 | 37.42 | 39.15 | 35.19 | 74.29 |
| BurstGPT W2 | 104.26 | 142.57 | 223.33 | 57.74 | 61.00 | 55.36 | 136.67 |
| BurstGPT W1 | 159.65 | 202.52 | 267.04 | 76.80 | 82.50 | 71.68 | 206.50 |

*One B200, reasoning: SLO attainment (latency per 32-token block within 4.29 s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 1.000 | 1.000 | 0.754 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.0 C | 0.997 | 0.983 | 0.735 | 1.000 | 1.000 | 1.000 | 0.941 |
| 1.1 C | 0.942 | 0.942 | 0.710 | 0.993 | 0.987 | 0.993 | 0.806 |
| 1.25 C | 0.775 | 0.751 | 0.677 | 0.969 | 0.959 | 0.973 | 0.620 |
| 1.5 C | 0.578 | 0.631 | 0.626 | 0.930 | 0.901 | 0.935 | 0.456 |
| 1.75 C | 0.472 | 0.391 | 0.580 | 0.891 | 0.845 | 0.901 | 0.395 |
| 2.0 C | 0.413 | 0.253 | 0.524 | 0.854 | 0.806 | 0.868 | 0.365 |
| BurstGPT W2 | 0.373 | 0.334 | 0.336 | 0.788 | 0.776 | 0.795 | 0.275 |
| BurstGPT W1 | 0.124 | 0.122 | 0.433 | 0.791 | 0.767 | 0.806 | 0.061 |

*One B200, mixed: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 16.84 | 17.46 | 64.77 | 16.59 | 12.65 | 11.76 | 31.22 |
| 1.0 C | 24.70 | 28.16 | 74.57 | 19.03 | 17.03 | 16.97 | 47.90 |
| 1.1 C | 38.75 | 36.72 | 80.89 | 23.90 | 21.30 | 20.14 | 54.83 |
| 1.25 C | 52.25 | 46.40 | 92.81 | 30.03 | 27.53 | 24.50 | 71.89 |
| 1.5 C | 72.59 | 63.73 | 105.92 | 36.71 | 35.48 | 31.37 | 89.68 |
| 1.75 C | 85.71 | 78.73 | 115.20 | 43.31 | 41.46 | 36.83 | 105.00 |
| 2.0 C | 98.15 | 86.76 | 123.01 | 48.26 | 46.55 | 41.51 | 118.89 |
| BurstGPT W2 | 153.36 | 150.52 | 293.06 | 67.99 | 72.53 | 60.68 | 202.14 |
| BurstGPT W1 | 243.41 | 215.52 | 344.16 | 87.74 | 90.78 | 75.32 | 308.66 |

*One B200, mixed: SLO attainment (latency per 32-token block within 4.29 s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 0.996 | 1.000 | 0.786 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.0 C | 0.897 | 0.981 | 0.738 | 0.999 | 1.000 | 1.000 | 0.772 |
| 1.1 C | 0.720 | 0.952 | 0.687 | 1.000 | 0.990 | 0.997 | 0.660 |
| 1.25 C | 0.581 | 0.893 | 0.655 | 0.999 | 0.967 | 0.990 | 0.495 |
| 1.5 C | 0.436 | 0.770 | 0.597 | 0.979 | 0.935 | 0.965 | 0.381 |
| 1.75 C | 0.365 | 0.631 | 0.562 | 0.953 | 0.906 | 0.944 | 0.328 |
| 2.0 C | 0.329 | 0.571 | 0.538 | 0.927 | 0.870 | 0.919 | 0.283 |
| BurstGPT W2 | 0.359 | 0.468 | 0.411 | 0.833 | 0.812 | 0.859 | 0.272 |
| BurstGPT W1 | 0.094 | 0.336 | 0.433 | 0.852 | 0.828 | 0.868 | 0.042 |

*DP 2, chat: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 21.85 | 22.14 | 93.07 | 22.50 | 16.45 | 18.53 | 42.02 |
| 1.0 C | 28.82 | 36.00 | 102.85 | 27.96 | 22.92 | 22.84 | 55.61 |
| 1.1 C | 46.84 | 50.97 | 117.86 | 35.93 | 29.12 | 28.59 | 72.54 |
| 1.25 C | 65.07 | 71.93 | 127.47 | 46.37 | 38.91 | 36.56 | 94.10 |
| 1.5 C | 93.47 | 94.85 | 144.63 | 56.22 | 52.16 | 46.71 | 120.44 |
| 1.75 C | 111.83 | 109.79 | 157.58 | 65.47 | 61.31 | 54.25 | 141.56 |
| 2.0 C | 126.77 | 120.15 | 167.57 | 72.24 | 69.20 | 60.92 | 153.69 |
| BurstGPT W2 | 113.52 | 119.03 | 193.36 | 66.67 | 63.65 | 56.93 | 146.43 |
| BurstGPT W1 | 169.94 | 165.95 | 239.44 | 87.50 | 83.82 | 74.33 | 205.77 |

*DP 2, chat: SLO attainment (latency per 32-token block within 4.29 s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 0.999 | 1.000 | 0.701 | 1.000 | 1.000 | 1.000 | 0.990 |
| 1.0 C | 0.816 | 0.986 | 0.668 | 0.998 | 1.000 | 1.000 | 0.736 |
| 1.1 C | 0.650 | 0.937 | 0.631 | 0.994 | 0.982 | 0.991 | 0.558 |
| 1.25 C | 0.538 | 0.796 | 0.605 | 0.970 | 0.949 | 0.970 | 0.417 |
| 1.5 C | 0.409 | 0.690 | 0.562 | 0.937 | 0.896 | 0.933 | 0.320 |
| 1.75 C | 0.358 | 0.590 | 0.519 | 0.900 | 0.852 | 0.898 | 0.271 |
| 2.0 C | 0.315 | 0.522 | 0.478 | 0.859 | 0.815 | 0.866 | 0.251 |
| BurstGPT W2 | 0.430 | 0.613 | 0.477 | 0.846 | 0.832 | 0.860 | 0.346 |
| BurstGPT W1 | 0.220 | 0.511 | 0.474 | 0.820 | 0.808 | 0.843 | 0.143 |

*DP 2, reasoning: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 10.74 | 11.13 | 47.58 | 10.98 | 5.95 | 5.42 | 13.74 |
| 1.0 C | 11.17 | 12.29 | 56.29 | 11.68 | 10.47 | 9.46 | 20.27 |
| 1.1 C | 16.46 | 23.23 | 60.71 | 14.31 | 13.21 | 12.73 | 28.68 |
| 1.25 C | 27.40 | 38.88 | 67.59 | 19.13 | 19.27 | 17.40 | 39.74 |
| 1.5 C | 41.81 | 53.85 | 78.16 | 26.43 | 28.69 | 24.18 | 53.18 |
| 1.75 C | 52.08 | 67.63 | 83.93 | 31.46 | 33.31 | 29.53 | 64.51 |
| 2.0 C | 60.48 | 78.15 | 89.67 | 35.74 | 38.19 | 34.08 | 72.91 |
| BurstGPT W2 | 53.57 | 74.50 | 106.58 | 33.89 | 34.32 | 30.01 | 65.69 |
| BurstGPT W1 | 79.06 | 102.82 | 126.08 | 42.66 | 47.65 | 40.59 | 95.37 |

*DP 2, reasoning: SLO attainment (latency per 32-token block within 4.29 s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 1.000 | 1.000 | 0.794 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.0 C | 1.000 | 1.000 | 0.747 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.1 C | 0.992 | 0.978 | 0.716 | 0.999 | 1.000 | 1.000 | 0.964 |
| 1.25 C | 0.868 | 0.846 | 0.681 | 0.980 | 0.969 | 0.984 | 0.769 |
| 1.5 C | 0.658 | 0.687 | 0.637 | 0.944 | 0.899 | 0.950 | 0.561 |
| 1.75 C | 0.546 | 0.474 | 0.597 | 0.910 | 0.861 | 0.915 | 0.434 |
| 2.0 C | 0.465 | 0.284 | 0.558 | 0.875 | 0.809 | 0.882 | 0.366 |
| BurstGPT W2 | 0.548 | 0.427 | 0.530 | 0.857 | 0.836 | 0.882 | 0.480 |
| BurstGPT W1 | 0.336 | 0.328 | 0.554 | 0.846 | 0.805 | 0.856 | 0.267 |

*DP 2, mixed: mean latency (s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 16.28 | 16.77 | 67.47 | 16.59 | 10.49 | 10.76 | 30.03 |
| 1.0 C | 17.59 | 19.82 | 73.43 | 18.63 | 16.97 | 17.05 | 40.87 |
| 1.1 C | 29.19 | 29.49 | 85.82 | 22.90 | 20.35 | 19.82 | 54.33 |
| 1.25 C | 46.11 | 43.03 | 96.82 | 29.17 | 25.37 | 24.54 | 68.99 |
| 1.5 C | 66.89 | 60.39 | 106.43 | 36.59 | 33.81 | 30.39 | 87.93 |
| 1.75 C | 82.88 | 73.40 | 118.08 | 43.08 | 39.58 | 36.19 | 100.81 |
| 2.0 C | 93.68 | 82.07 | 122.08 | 48.36 | 44.52 | 40.85 | 114.16 |
| BurstGPT W2 | 81.45 | 82.44 | 139.27 | 44.32 | 40.89 | 37.28 | 109.33 |
| BurstGPT W1 | 121.10 | 107.27 | 169.15 | 54.91 | 52.16 | 46.86 | 156.93 |

*DP 2, mixed: SLO attainment (latency per 32-token block within 4.29 s)*

| schedule | fcfs | mlfq | dws | lo | fs | oracle | sglang |
|---|---|---|---|---|---|---|---|
| 0.9 C | 1.000 | 1.000 | 0.790 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.0 C | 0.994 | 1.000 | 0.758 | 1.000 | 1.000 | 1.000 | 0.884 |
| 1.1 C | 0.838 | 0.981 | 0.695 | 1.000 | 0.995 | 0.999 | 0.695 |
| 1.25 C | 0.653 | 0.908 | 0.637 | 0.997 | 0.977 | 0.987 | 0.534 |
| 1.5 C | 0.494 | 0.822 | 0.593 | 0.980 | 0.939 | 0.968 | 0.400 |
| 1.75 C | 0.402 | 0.661 | 0.553 | 0.957 | 0.909 | 0.942 | 0.340 |
| 2.0 C | 0.350 | 0.602 | 0.534 | 0.934 | 0.877 | 0.924 | 0.299 |
| BurstGPT W2 | 0.489 | 0.600 | 0.538 | 0.900 | 0.867 | 0.907 | 0.390 |
| BurstGPT W1 | 0.257 | 0.569 | 0.520 | 0.875 | 0.862 | 0.892 | 0.192 |

### 64.3 Findings

**1. FS beats every baseline that can be deployed (FCFS, MLFQ, DWS, SGLang) in every cell.**
- **Mean latency.** Over all nine schedules, FS's mean is below FCFS's (1.04-2.68x), MLFQ's (1.17-2.45x), DWS's (2.29-8.91x) and SGLang's (1.85-3.43x).
- **SLO attainment.** FS's is never below theirs. The one exception is chat at 0.9 C on one B200, where MLFQ has 1.000 against FS's 0.999.
- **At Poisson 1.5 C:**

  | | chat | reasoning | mixed |
  |---|---|---|---|
  | FS's SLO attainment, one B200 | 0.866 | 0.901 | 0.935 |
  | FS's SLO attainment, DP 2 | 0.896 | 0.899 | 0.939 |

  - FCFS reaches 0.409-0.658, MLFQ 0.631-0.822, DWS 0.518-0.637 and SGLang 0.320-0.561.
  - As multiples of FS's mean latency: FCFS 1.46-2.05x, MLFQ 1.72-2.11x, DWS 2.58-3.15x, SGLang 1.85-2.60x.

**2. The Length-Oracle has the highest SLO attainment of the arms other than the Oracle. It is above FS's in 43 of 54 cells, equal in 8, and at most 0.2 points below in the other 3 (1.0-1.1 C).**
- **At 1.5 C,** LO is 2.9-6.0 points above FS:

  | LO's SLO attainment at 1.5 C | chat | reasoning | mixed |
  |---|---|---|---|
  | one B200 | 0.926 | 0.930 | 0.979 |
  | DP 2 | 0.937 | 0.944 | 0.980 |

- **On the mean, FS leads LO on chat and mixed.** At 1.5 C LO's mean is 1.03-1.08x FS's. LO leads only on the one-GPU BurstGPT schedules (0.94-1.00x).
- **On reasoning, LO leads from 1.75 C on one B200, from 1.25 C on DP 2, and on BurstGPT:** 0.90-0.99x FS's mean.
- **LO against the Oracle.** LO is within -2.6 to +1.6 points of the Oracle's SLO attainment:
  - above it on chat at Poisson 1.1-1.75 C (equal on DP 2 at 1.25 C) and on mixed at 1.1-2.0 C;
  - below it on reasoning, on BurstGPT, and on chat at 2.0 C.

**3. The Oracle bounds FS on the mean.**
- Its mean is below FS's in 49 of 54 cells, at 0.82-0.97x. The other five are at 0.9-1.0 C (1.00-1.14x).
- At 1.5 C its SLO attainment is 2.9-5.3 points above FS's.

**4. Why FS trails LO and the Oracle on the SLO: it serves mid-length requests late.** These are requests of 8-31 blocks (256-1,000 tokens). Per output length at 1.5 C (`experiments/gemma/slo_by_length.py pois_L1.5cW <dirs> --full-block 0.859 --block-tokens 32`), one B200, chat:

| blocks | share of requests | FS: misses / mean latency | LO: misses / mean latency | Oracle: misses / mean latency |
|---|---|---|---|---|
| 1-7 | 36% | 0-2% | 0% | 0-1% |
| 8-15 | 13% | 13% / 37.5 s | 0% / 14.7 s | 0% / 14.2 s |
| 16-31 | 21% | 17% / 65.3 s | 0% / 32.6 s | 4% / 37.4 s |
| 32-64 | 28% | 28% / 135.5 s | 26% / 179.3 s | 26% / 136.8 s |

- **The same pattern holds in all six cells.**
  - FS misses 3-13% of the 8-15-block requests, against at most 1% for LO and the Oracle.
  - It misses 9-26% of the 16-31-block requests, against 0-21% for LO and 2-19% for the Oracle.
  - It gives the 32-64-block requests the lowest mean latency of the three: 84.6-135.5 s, against LO's 127.7-179.3 s and the Oracle's 105.3-136.8 s.
- **So FS's estimate tells short requests from long ones but places mid-length requests too late.** This is what a compressed prediction does: the longest requests are estimated shorter than they are and the middle ones longer. The mask layer's tau is 0.676. FS's estimates were not logged, so this cause is inferred from the outcome, not measured.
- **Why LO beats the Oracle on SLO attainment in chat and mixed, though the Oracle has the lower mean.** Under this SLO a request's allowance grows with its length, 4.29 s a block.
  - Ordering by true length is therefore close to earliest-deadline-first among the requests that wait together.
  - Ranking by remaining work, as the Oracle does, minimizes the mean. But it lets long requests near their end pass fresh mid-length ones, and those have less slack.
- **On Diffusion-Gemma (Section 62.10), FS led LO at 1.5 C in all six cells.** There a request has at most 8 canvases of 256 tokens; here it has up to 64 blocks of 32. So many more requests sit in the middle of the length range, where FS's order differs from LO's.

**5. The tail.** As on Diffusion-Gemma (Section 62.10, finding 4), FCFS has the lowest P90 at the heaviest loads:
- on chat and reasoning, at 1.5-2.0 C and on BurstGPT W1 (and W2 on reasoning), on both deployments;
- on mixed, only at 1.75 C, and also at 1.0 C and 2.0 C on DP 2.

**6. MLFQ.**
- **Mean.** MLFQ's mean is 0.88-1.42x FCFS's. It is lower than FCFS's in 17 of 54 cells, at the heavier loads of chat and mixed.
- **SLO attainment.** MLFQ's is above FCFS's at 1.5 C in every cell, 0.631-0.822 against 0.409-0.658, because short requests finish first. Its P90 is the highest of all arms except DWS from 1.25 C up and on BurstGPT. The exception is DP 2 chat at 2.0 C, where LO's is higher.

**7. DWS has the highest mean and the highest P90 of all arms in all 54 cells, because block-synchronous execution leaves it about 0.62 of FCFS's throughput.**
- **Capacity.** The 2.0 C schedule keeps every arm saturated. Under it, DWS completes 0.61-0.64x the requests a second that FCFS does (requests over makespan; on one B200, chat, 1.771 against 2.758).
  - This matches FCFS's own loss when it runs block by block: C 1.901 against 2.986 on chat, 36% less (Section 64.1).
  - So the 0.9 C schedule is already about 1.4x DWS's own capacity.
- **Light load.** At 0.9 C DWS's SLO attainment is 0.661-0.794. FCFS, MLFQ, LO, FS and the Oracle have 0.954-1.000 there, and SGLang 0.733-1.000. DWS's mean is 3.85-4.92x FCFS's and 4.89-8.91x FS's.
- **Every cell.** DWS's mean is 1.03-3.46x SGLang's.
- **Its order still helps under overload.** It serves the requests it predicts short first. Its SLO attainment is:
  - above FCFS's in 30 of 54 cells: from 1.25-1.75 C up, and on BurstGPT W1 in every cell;
  - above SGLang's in 39 (equal in one);
  - above MLFQ's in 10: reasoning at 1.75-2.0 C on both deployments, and 6 of the 12 BurstGPT cells;
  - below FS's and LO's in all 54.
- **Who misses is set by DWS's estimate.** The table below covers one B200, chat, at 1.5 C. Each request falls in a quartile of DWS's predicted cost among the schedule's measured requests; each entry is misses / mean latency (requests).

  | true output | lowest quartile | second | third | highest |
  |---|---|---|---|---|
  | 1 block | 4% / 2.6 s (107) | 28% / 6.2 s (18) | 100% / 112.1 s (23) | 100% / 270.8 s (2) |
  | 2-7 blocks | 0% / 6.9 s (120) | 14% / 11.6 s (78) | 100% / 128.0 s (44) | 100% / 318.7 s (11) |
  | 32-64 blocks | 0% / 98.5 s (7) | 0% / 91.1 s (51) | 67% / 239.2 s (78) | 100% / 416.0 s (168) |

  - Under overload DWS serves, in effect, only the requests it predicts in the shorter half. Every request of up to 7 blocks in the longer half missed, and long requests predicted short met the SLO.
  - By true length (`slo_by_length.py`), DWS misses 23% of the 1-block requests and 72% of the 32-64-block requests. Their means are 23.4 s and 308.8 s, against FS's 1.6 s and 135.5 s and LO's 1.1 s and 179.3 s.
- **What these runs cannot separate.** LO ranks once at admission, as DWS does, but by the true length and on one-forward plans, and it has the best SLO attainment of the baselines. DWS's gap to LO is part execution (the measured capacity) and part estimate. DWS on one-forward plans would separate the two, and it was not run, because DWS is block-synchronous by the user's decision of 2026-11-21.

**What is left.**
- **DWS on one-forward plans** (the execution of FCFS and LO, ranked by DWS's table): not run. It would separate DWS's ranking from its block-synchronous execution (finding 7). Whether to run it is the user's call.
- **FS's order of mid-length requests.** Nothing was changed for this comparison. Section 65 measures the cause offline (regression to the mean of calibrated, weakly discriminating estimates) and finds no key that does better with FS's estimates.

## 65. Nemotron-14B: why FS trails the Length-Oracle on the SLO, and deadline keys (2026-11-22; branch `fs_migration`; user: "FS 在 Nemotron 上的排序问题：要不要查？可以先在 CPU 上离线比对 FS 的估计和真实长度，不占 GPU；也可以考虑按截止时间排序的 key" and "这俩做了")

Section 64.3 found that FS serves mid-length requests (8-31 blocks) late. This section measures why, offline on the CPU, and tries other keys in a simulator. Nothing here ran on a GPU; the simulator's engine costs come from Section 66's plan timing.

### 65.1 FS's estimates against the truth

**The replay.** `experiments/gemma/fs_estimate_check.py` replays FS's three stages out of fold (10 folds) on its own profiles, `profile_nemotron14_b200_c854[_mask].npz`.
- The models are fitted exactly as the server fits them (`flux_policy.policy.load_profile`). The mask model's blend weights are calibrated on its own training folds.
- The priority's context price uses B 0.03114 and δ 0.766 ms.
- CPU jobs: 52354359; 52354773 (with the blend's retrieved part); 52355534 (with the Gittins values).

**Results.**
- **Blend weights.** w_1..w_6 are 0.30, 0.30, 0.25, 0.35, 0.45 and 0.90, so from the sixth boundary on the retrieval carries 90% of the estimate.
- **Discrimination is weak.** Kendall tau with the true total forwards is 0.408 at admission and 0.690 at the mask stage. Within a boundary, the blend's tau is 0.62-0.66 for b = 1-5 and 0.55 from b = 6.
- **Calibration is good.** E[true | estimate] is close to the estimate at every stage and boundary. The ratio of means is 0.99-1.09, and within each quintile of the estimate the two differ by at most 20%.
- **By true length**, the estimate over the truth (median):

  | true blocks | share | true forwards | admission | mask | remaining at 25% | at 50% | at 75% |
  |---|---|---|---|---|---|---|---|
  | 1 | 0.089 | 15 | 17.76 | 2.72 | - | - | - |
  | 2-3 | 0.073 | 46 | 4.90 | 2.35 | 2.32 | 7.15 | 3.64 |
  | 4-7 | 0.186 | 96 | 1.59 | 1.43 | 1.67 | 2.12 | 4.03 |
  | 8-15 | 0.218 | 194 | 1.14 | 1.25 | 1.39 | 1.84 | 3.19 |
  | 16-31 | 0.274 | 441 | 0.86 | 0.99 | 1.00 | 1.19 | 1.88 |
  | 32-64 | 0.160 | 892 | 0.53 | 0.77 | 0.70 | 0.82 | 1.15 |

- **Order errors against fresh requests.** Take a started request at a block boundary and a fresh one after its first forward, where the fresh one has less work left. FS runs the started one first:
  - in 23% of such pairs for a started request of 32-64 blocks against a fresh one of 8-15 blocks;
  - in 35% against a fresh one of 16-31 blocks;
  - in 24% for a started request of 16-31 blocks against a fresh one of 8-15 blocks.

**The mechanism is regression to the mean, not a bias.** The estimates are calibrated but discriminate weakly, so a request near its end looks like the average request at its boundary.
- An 8-15-block request at 75% of its work is estimated at 3.2 times the work it has left, so it never gets SRPT's finish-up priority.
- A 32-64-block request at 25% is estimated at 0.7 times, so it runs ahead of fresh mid-length requests.
- Nemotron's outputs span 1-64 blocks, so many requests are mid-length. Diffusion-Gemma's span 1-8 canvases, where there are few.
- **What is not the cause.** The blend's floor max(prior - spent, 1) is the failure of SRPT on estimates that SRPT-Bounce fixes (Section 65.2). It carries little weight here: from the sixth block on its weight is 0.1.

### 65.2 Other keys in a simulator

**Prior art** (read 2026-11-22):
- **SRPT-Bounce.** Scully, Grosof and Mitzenmacher, "Uniform Bounds for Scheduling with Job Size Estimates", ITCS 2022 ([arXiv 2110.00633](https://arxiv.org/abs/2110.00633)). SRPT on estimates can be arbitrarily worse than SRPT: underestimated large jobs reach a negative estimated remaining size while still holding much work, and block the jobs behind them. Their rank is min{|z - a|, z}, for estimate z and age a.
- **Gittins on a retrieved distribution.** SageSched ([arXiv 2603.07917](https://arxiv.org/abs/2603.07917)), FS's `--policy-estimate gittins`.
- **Deadline keys in LLM serving.**
  - Tempo ([arXiv 2504.20068](https://arxiv.org/abs/2504.20068)) serves each request just enough to meet its SLO deadline.
  - SCORPIO ([arXiv 2505.23022](https://arxiv.org/abs/2505.23022)) reorders by least deadline first and rejects unattainable requests, with a length predictor.
  - [arXiv 2504.14966](https://arxiv.org/abs/2504.14966) orders requests by SLO, input length and predicted output length (simulated annealing).
- **What is adapted.** A request's deadline here is its arrival + 5 T_full × its blocks (the SLO of Section 62.9). The keys take FS's estimated blocks (remaining forwards over forwards a block) or the true ones.

**The simulator.** `experiments/gemma/sched_sim.py` is a plan-level simulator; its numbers are estimates.
- **Engine.** Its costs are fitted from job 52354022's plan timing (T 2, R 1,024): a forward takes 4.88 + 0.679 × rows ms, 0.49 ms pass between plans, and a prefill adds 7.4 + 0.037 × tokens ms. The fit is from 10,892 decode plans, and at 64 rows it gives 48.3 ms against the measured median of 47.9.
- **FS's engine.** Prefill batching 16 / 1 s, R 1,024, B_f 64, T 2. A prefilled request decodes from the next plan on, as Nemotron's runner does.
- **FCFS and LO** run at R = B_f, one forward a plan, prefill first.
- **Population.** The 854 with the replay's estimates. Each run draws 1,200 arrivals with replacement, Poisson at L × C, with C 3.99 requests/s from the simulated cap burst. Five seeds; T_full 0.909 s.

**Validation at 1.5 C** (SLO / mean latency):

| | FCFS | LO | FS | Oracle |
|---|---|---|---|---|
| simulator | 0.548 / 60.6 s | 0.970 / 30.4 | 0.954 / 31.1 | 0.981 / 27.8 |
| measured, mixed, one B200 (Section 64.2) | 0.436 / 72.6 s | 0.979 / 36.7 | 0.935 / 35.5 | 0.965 / 31.4 |

The ranks match: LO is above FS on the SLO, and the Oracle has the lowest mean. The simulator's gaps are smaller.

**The keys.** SLO attainment / mean latency (s), five seeds:

| key | 1.1 C | 1.25 C | 1.5 C | 1.75 C | 2.0 C |
|---|---|---|---|---|---|
| LO (the true length, R = B_f) | 1.000 / 18.8 | 0.995 / 23.5 | 0.970 / 30.4 | 0.948 / 36.4 | 0.921 / 41.8 |
| FS | 0.995 / 18.2 | 0.986 / 23.3 | 0.954 / 31.1 | 0.914 / 37.7 | 0.871 / 43.1 |
| FS with SRPT-Bounce in the blend's prior part | 0.995 / 18.1 | 0.986 / 23.3 | 0.955 / 31.1 | 0.914 / 37.6 | 0.871 / 43.0 |
| FS with the Gittins estimate | 0.995 / 18.2 | 0.984 / 23.5 | 0.947 / 31.7 | 0.913 / 37.8 | 0.884 / 43.2 |
| earliest deadline, FS's estimate | 0.997 / 19.9 | 0.986 / 28.0 | 0.947 / 38.2 | 0.899 / 45.9 | 0.850 / 52.1 |
| least slack, FS's estimate | 0.998 / 21.6 | 0.987 / 30.3 | 0.947 / 41.4 | 0.889 / 49.7 | 0.837 / 56.4 |
| feasible first (negative slack last), FS's estimate | 0.981 / 19.0 | 0.968 / 25.6 | 0.936 / 34.1 | 0.898 / 41.4 | 0.864 / 48.1 |
| Oracle (SRPT on the true remaining work) | 1.000 / 17.4 | 0.998 / 21.8 | 0.981 / 27.8 | 0.961 / 32.8 | 0.944 / 36.8 |
| earliest deadline, true lengths | 1.000 / 18.4 | 1.000 / 24.2 | 1.000 / 30.9 | 1.000 / 36.5 | 1.000 / 41.2 |
| least slack, true lengths | 1.000 / 19.3 | 1.000 / 25.3 | 1.000 / 32.6 | 1.000 / 38.8 | 1.000 / 44.1 |
| feasible first, true lengths | 1.000 / 17.4 | 0.998 / 21.8 | 0.982 / 28.0 | 0.968 / 33.4 | 0.957 / 37.6 |

At 0.9 C every key meets every SLO.

**Findings.**
1. **SRPT-Bounce** in the blend's prior part changes nothing (±0.1 points), as Section 65.1 predicts.
2. **The Gittins estimate** is within -0.7 to +1.3 points of FS's SLO attainment, at a mean 0-2% higher.
3. **Deadline keys on FS's estimates** are worse than FS's own key. From 1.5 C their SLO attainment is 0.7-3.4 points lower, and their mean 10-33% higher. The deadline inherits the estimate's error.
4. **Deadline keys on the true lengths** meet every SLO at every load, at a mean 6-20% above SRPT on the true lengths. These runs are finite: 1,200 requests whose budgets of 4.5 s a block outlast the backlog.

**Conclusion.** The headroom is in the estimate, not in the key.
- With FS's estimates, none of the keys tried does better than FS's own.
- With exact lengths, a deadline key would meet every SLO.
- So FS is unchanged.
- The lever left is a sharper estimate at block boundaries for requests near their end. It was not tried.

## 66. Where the time goes, and the plan length T, on one B200 (2026-11-22; branch `fs_migration`; user: "可以做一个分析，就是一次完整的解码过程，scheduler的时间，解码的时间做一个perf分析" and "你觉不觉得我们应该设置为动态的T，高负载T= 1，低负载T = 4之类的", then "这俩做了")

**Setup.**
- **Runs.** `experiments/gemma/diag_seq.sbatch` with `TIMING=1` (`FLUX_PLAN_TIMING` with `FLUX_OVERHEAD_TIMING` in every run) and `NOPLOG=1`, on one B200 and the chat pool. Each run sends:
  - the 50 requests every schedule starts with, one at a time (`seq_50`);
  - then the cell's Poisson 0.9 C and 1.5 C schedules, 1,200 requests each.
- **Configuration.** FS's B200 configuration of each model, changing only `PLANFW` (T) or `R`.
  - Diffusion-Gemma: R 256, prefill batching 16 / 1 s, the B200 profiles (Section 62.9).
  - Nemotron-14B: R 1,024 and the same batching (Section 64.1).
- **Pairing.** Each job runs its configurations one after another on one GPU, and T = 2 again at the end. Two identical FS runs on two nodes once differed by 11% in mean latency (Section 62.6).
- **Jobs.** Snapshot `b200perf_20261122`:
  - 52354024: Diffusion-Gemma, T 2, 1, 4, 2;
  - 52354022: Nemotron, T 2, 1, 4, 2;
  - 52354023: Nemotron, R 1,024 then 256, at T 2.
  Every request was served.
- **Reader.** `experiments/gemma/perf_read.py` splits a forward's wall time into three parts:
  - **the model's forward on the GPU**: CUDA events around the forward (the graph replay and its eager tail);
  - **the rest of the plan**: the step's sampling and commit, the prefills, the launches, and the host's reads and block bookkeeping, while the GPU waits on the host;
  - **between plans**: next_plan, the native scheduler's update and the engine loop.
  - The policy's updates after a plan (mask vectors, finished blocks) are deferred: they run while the next plan's forwards are on the GPU, and so do the arrivals. The reader lists them apart, as overlapped.

### 66.1 One request at a time (T 2)

| | Diffusion-Gemma | Nemotron-14B |
|---|---|---|
| latency | 333 ms (34 forwards, 2.1 canvases) | 2,751 ms (422 forwards, 19.4 blocks) |
| the model's forwards on the GPU | 70% | 86% |
| the prefill plan | 18% | 2.5% |
| the rest of the plans | 10% | 10% |
| next_plan and the native scheduler's update | 0.3% | 0.4% |
| the engine loop | 0.4% | 0.6% |
| outside the plans (HTTP, tokenization, the front) | 1.2% | 0.2% |

- **A forward of one row.** On Diffusion-Gemma it takes 10.3 ms of wall time, 7.0 of them on the GPU; on Nemotron 6.6 ms, 5.6 on the GPU.
- **The scheduler.** On a request's path it takes 0.02 ms a forward on both models.

### 66.2 Under load (T 2; the two T = 2 runs)

| | Gemma 0.9 C | Gemma 1.5 C | Nemotron 0.9 C | Nemotron 1.5 C |
|---|---|---|---|---|
| rows a plan | 12.5-13.3 | 30.1-30.6 | 39.0-39.1 | 53.0 |
| wall time a forward (ms) | 40.8-43.6 | 81.4-83.3 | 32.4-32.6 | 41.5 |
| the model's forward on the GPU | 71-72% | 77% | 89% | 90% |
| the rest of the plan | 27-28% | 22% | 10% | 9% |
| between plans | 0.9% | 0.9-1.0% | 0.8-0.9% | 1.0% |
| the scheduler on the critical path | 0.2% | 0.2% | 0.4% | 0.5-0.6% |
| the scheduler in all, with the overlapped part | 1.0-1.1% | 1.1-1.2% | 1.7-1.8% | 1.8-2.0% |

A plan at 1.5 C:
- **Nemotron.** next_plan takes 0.38 ms (0.26 of it the native plan, 0.08 the priorities sent), the native scheduler's update 0.09 ms and the engine loop 0.37 ms. The policy's deferred updates take about 1.0 ms, overlapped.
- **Diffusion-Gemma.** next_plan takes 0.28 ms, the update 0.11 ms and the engine loop 1.31 ms. The deferred updates take 1.56 ms, overlapped.

**R** (Nemotron, job 52354023, T 2, the same GPU):
- At 1.5 C, R 1,024 and R 256 give the same mean (58.6 against 58.4 s) and SLO attainment (0.869 against 0.864).
- next_plan takes 0.33 against 0.31 ms a plan, and the scheduler is 0.5% of the wall time on the critical path in both.
- At 0.9 C, R 256's mean is 10% lower (17.8 against 19.8 s), with 36 rows a plan against 40.

**Findings.**
1. **The scheduler is not where the time goes.**
   - It takes 0.2-0.6% of the wall time on the critical path, and 1-2% in all.
   - The rest of its work, the policy's updates of about 1-1.6 ms a plan, runs while the GPU computes.
   - It hardly grows from R 256 to 1,024, because the residents the native plan orders change only by the rows' worth each plan.
2. **What is not the model's forward is the plan's own work.** The GPU's forward is 89-90% of Nemotron's wall time under load and 77% of Diffusion-Gemma's at 1.5 C. Diffusion-Gemma's rest of the plan is 18 ms a forward at 1.5 C (22%): its eager prefill, which is also 18% of a lone request's latency (Section 62.6: about 20 ms of host work a prefill), and its step's sampling, commit and canvas bookkeeping.

### 66.3 The plan length T (paired on one GPU)

Mean latency, in seconds (one at a time: ms):

| T | Gemma, one at a time | Gemma 0.9 C | Gemma 1.5 C (SLO) | Nemotron, one at a time | Nemotron 0.9 C | Nemotron 1.5 C (SLO) |
|---|---|---|---|---|---|---|
| 2, first | 336 | 2.37 | 14.02 (0.816) | 2,754 | 20.76 | 58.60 (0.868) |
| 1 | 348 | 2.65 | 13.90 (0.819) | 2,820 | 21.82 | 59.28 (0.865) |
| 4 | 334 | 2.04 | 14.65 (0.815) | 2,722 | 20.09 | 58.24 (0.868) |
| 2, again | 330 | 2.23 | 13.87 (0.818) | 2,748 | 20.98 | 58.79 (0.867) |

**Drift.** The two T = 2 runs differ by 2%, 6% and 1% on Diffusion-Gemma (one at a time, 0.9 C, 1.5 C), and by 0.2%, 1.1% and 0.3% on Nemotron.

**Against the mean of the two T = 2 runs** (one at a time / 0.9 C / 1.5 C):

| | Diffusion-Gemma | Nemotron |
|---|---|---|
| T 1 | +4.5% / +15% / -0.3% | +2.5% / +4.6% / +1.0% |
| T 4 | +0.3% / -11% / +5.1% | -1.1% / -3.7% / -0.8% |

The SLO attainment does not move with T beyond noise: 0.815-0.819 on Diffusion-Gemma, 0.865-0.868 on Nemotron.

**Why.**
- **T 1** takes a scheduler round and a plan boundary every forward, twice T 2's plans. Its time between plans and its rest of the plan rise: on Nemotron at 0.9 C, 0.44 against 0.28 ms and 3.74 against 3.2 ms a forward. A freed row is refilled one forward sooner, but that gains nothing measurable.
- **T 4** halves T 2's plan boundaries. On Nemotron at 0.9 C it spends 0.18 ms between plans and 2.95 ms in the rest of the plan a forward. It also batches more prompts a prefill: on Diffusion-Gemma at 0.9 C, 667 plans had a prefill against 778-804.
- **T 4's cost** is that a row freed inside a plan waits up to three forwards for the next one. On Diffusion-Gemma at 1.5 C, where the rows are full and a forward takes 80 ms, that costs 5%.

**On the proposal** (T 1 at high load, T 4 at low load):
- **T 1 at high load is not supported.** It is never faster: equal on Diffusion-Gemma at 1.5 C, +1% on Nemotron.
- **T 4 at low load is supported:** -11% on Diffusion-Gemma and -3.7% on Nemotron at 0.9 C.
- On Nemotron T 4 is no worse at 1.5 C either (-0.8%), so a static T 4 already does about as well as any switch.
- On Diffusion-Gemma a dynamic rule would keep the gain at 0.9 C without the loss at 1.5 C: T 4 while the rows are not full, T 2 once they are. The row contention w that FS already measures could switch it.
- Neither was built. Either one is an FS-only engine setting (the baselines run one forward a plan, or block by block), to be stated as Section 62.8's graphs are.


## 67. Cross-GPU moves paired on the same servers, and the plan length on free rows (2026-11-22; branch `fs_migration`; user: "把Gemma 迁移的配对测试和动态 T做了看看呢")

Two questions left open by Sections 62.5-62.10 and 66.3:
- **Do FS's cross-GPU moves change latency on Diffusion-Gemma?** Separate jobs could not tell. Two runs on two nodes differ by more than the moves change: 24% at 0.9 C with no move at all (Section 62.5).
- **Does a plan length that follows the load keep T 4's gain at light load without its loss at heavy load?** Section 66.3 measured static T 1, 2 and 4 only.

### 67.1 Prior art: a step count that changes at run time

- **vLLM V0's multi-step scheduling** (`--num-scheduler-steps`; [PR #7000](https://github.com/vllm-project/vllm/pull/7000), design in [RFC #6854](https://github.com/vllm-project/vllm/issues/6854)) runs n decode steps per scheduler call. n is fixed, and a batch that holds prefills runs one step. vLLM V1 replaced it with asynchronous scheduling ([RFC #20727](https://github.com/vllm-project/vllm/issues/20727)).
- **SGLang** declares `--num-continuous-decode-steps`: "Run multiple continuous decoding steps to reduce scheduling overhead ... may also increase time-to-first-token latency". In the installed 0.5.22 (the baseline's build) the field is declared in `srt/arg_groups/fields/schedule.py` and no code reads it.
- Neither changes the count with how full the batch is. The rule here does: a plan runs longer only while its forward rows are not all taken, when no request is waiting for one.

### 67.2 As built (uncommitted; off by default, every path as before without the flags)

**The plan length on free rows** (`--decode-plan-forwards-idle T_idle`, Diffusion-Gemma and Nemotron):
- `plan_loop.plan_forwards(server_args, rows)` returns T_idle when the plan has fewer decode rows than `--max-forward-batch`, and T otherwise. Gemma's `serving.py` and Nemotron's `fa4.py` call it before `run_plan`.
- **Why free rows mean nobody waits.** With decode with prefill, the native scheduler gives the decode rows a row count and a token budget of their own (`forward.cpp`, `split`). A plan with free rows therefore holds every request that can decode. The exception is one whose pages could not be found.
- The choice reads the plan alone, so the ranks of a tensor-parallel group make the same one.
- `launch_checks.py` refuses it without `--decode-plan-forwards T > 0`, with T_idle ≤ T, and for LLaDA.
- A plan's KV reserve still follows its own length. Gemma's `_reserve_tokens` reserves ahead for plans longer than 2, by `--decode-plan-lookahead`. `PLANIDLE` in `flux_gemma_b200.sh` and `flux_nemotron_b200.sh` sets T_idle for FS, its Oracle and cap, with the lookahead max(2, T, T_idle) = 4, as Section 66's T 4 ran.
- **How often the rows were free**, read beforehand from Section 66's T 2 runs (`FLUX_PLAN_TIMING`, share of decode plans with free rows, mean decode rows):

  | | Diffusion-Gemma (B_f 32) | Nemotron-14B (B_f 64) |
  |---|---|---|
  | 0.9 C | 97.7% (12.6 rows) | 80.8% (38.9) |
  | 1.5 C | 17.5% (29.0) | 29.3% (52.8) |

  So the rule should run like T 4 at 0.9 C and like T 2 for most of 1.5 C.

**The busy step** (`--decode-plan-forwards-busy T_busy`, `--decode-plan-busy-queue Q`; user, 2026-11-22: "我觉得动态T应该是1，2，4来选，满就是1，不满就是4", then "我觉得是动态的选1，2，4，是最好的"):
- A plan with every row taken runs T_busy forwards (fewer than T) while at least Q requests wait outside it. Q defaults to B_f, and the requests counted are paused residents and arrivals not yet prefilled.
- With T_idle the length follows the load in three steps:
  - free rows: T_idle;
  - every row taken and a short queue: T;
  - every row taken and a long queue: T_busy.
  The user's setting is 4, 2, 1 (`PLANIDLE=4 PLANFW=2 PLANBUSY=1`, d124). The user's first rule, one forward with every row taken and four with free rows, is `PLANFW=1 PLANIDLE=4` (d14).
- **Why a shorter plan under a long queue.** A row freed inside the plan has a taker at once, and the policy re-ranks at every boundary. Under a short queue, the scheduler round each forward costs more than the refill saves (Section 66.3: static T 1 was +15% at 0.9 C on Diffusion-Gemma).
- **Where the queue is counted.** The engine counts it before each plan, as `len(_states)` less the plan's requests, and hands it to the runner (`runner.plan_queue`). Only that rank knows it, so `launch_checks.py` requires `--tp-size 1`. Each server of a data-parallel deployment is one engine.
- **Expected split**, from the T 2 runs of jobs 52396884-85: the share of time with at least 2 B_f requests in the system is 0% at 0.9 C, 29-37% at 1.1 C and 78-79% at 1.5 C.
- **Tests.** `test_plan_loop.py` checks the three steps and `test_launch_validation.py` the checks. CPU job 52398559: 246 passed, 2 skipped, which includes `test_model_dispatch.py`.

**Moves on and off on the same servers:**
- `dp_router.py` takes `POST /internal/moves {"migrate", "move_preempt"}`. While the moves are off, its planner reads no snapshots, as a front without `--migrate`. Turning them on makes a move again need two snapshots that agree.
- `dp_arm.sbatch` runs `<schedule>@m<0|1><tag>`: the schedule with the moves off or on, the servers kept.

**Readers.** `experiments/gemma/pair_read.py` reads the paired runs. `perf_read.py` now also counts the plans longer than T.

**Tests.** CPU job 52396622: 214 passed, 2 skipped. This includes new cases in `test_plan_loop.py` (the rule and a plan at T_idle), `test_dp_router_moves.py` (the switch) and `test_launch_validation.py` (the checks), plus `test_diffusion_gemma_serving.py` and `test_nemotron_fa4.py`. The router's switch was also checked on the login node with the job's own `curl` line.

### 67.3 The runs and their reading rules (written before the jobs; `experiments/gemma/submit_pairs.sh`)

Snapshot `b200pair_20261122`; the job IDs are in its `jobs.txt`.

**Moves, paired: jobs 52396878-83.**
- FS as in Section 62.10: R 256, prefill batches of 16 or 1 s, the B200 854 profiles, graphs at every row count, T 2.
- Cells: DP 2 and DP 4, each on chat, reasoning and mixed, one job a cell.
- Schedules: Poisson 1.5 C, BurstGPT W1 and Poisson 1.1 C. These had the most moves in Section 62.10 (up to 442 per 4,000 requests).
- Each schedule runs nine times: a warm-up, then the moves on and off in the order on off off on off on on off.
- **Rule.** The moves help (or hurt) a schedule when both hold:
  - the mean with them over the mean without (4 runs each) is below (or above) 1 by more than twice the larger group's relative SD;
  - all four on/off pairs agree in direction.
  Otherwise the effect is not measurable. The P90 ratio and the SLO attainment's difference are reported beside.

**The plan length: jobs 52396884-86.**
- The order on one B200 is t2 dyn t4 t4 dyn t2, where dyn is T 2 with `--decode-plan-forwards-idle 4`.
- Diffusion-Gemma ran on two nodes (52396884, 52396885) and Nemotron-14B on one (52396886).
- Scenarios: the chat pool, one at a time (`seq_50`), Poisson 0.9, 1.1 and 1.5 C, and BurstGPT W1 on Diffusion-Gemma.
- **Rule.** The dynamic length is better than T 2 when both hold:
  - its mean is lower at 0.9 C by more than the two T 2 runs differ;
  - at 1.5 C it is no higher than that spread (Section 66.3: 1-6% on Diffusion-Gemma, 0.2-1.1% on Nemotron).
- Either way it is an FS-only engine setting, stated as Section 62.8's graphs are. Adopting it means rerunning FS and the Oracle, which is the user's call.

**The user's rules: jobs 52398804-06** (snapshot `b200dynt124_20261122`, which adds the busy step).
- The three-step rule d124 (4, 2, 1) and the two-step rule d14 (1 with every row taken, 4 with free rows) run in the order t2 d124 d14 t4 t4 d14 d124 t2.
- Diffusion-Gemma ran on two nodes (52398804, 52398805) with the scenarios above. Nemotron ran on one (52398806) at Poisson 0.9, 1.1 and 1.5 C. One at a time was left out for Nemotron: every dynamic rule runs T 4 there.
- Jobs 52397474-76 ran d14 alone. They were cancelled five minutes after they started, when the user asked for the three steps.
- **Rule.**
  - d124 and d14 are each read against their job's T 2 by the rule above, and against each other in the same job.
  - They are read against the 2-or-4 rule (jobs 52396884-86) as each rule's mean over its own job's T 2.

### 67.4 Results: the moves cost latency (jobs 52396878-81)

Four cells ran (2026-11-22, 20:31-21:40), out of the six planned. The user then said "那就别做迁移了，把动态T做完就行", and the rest were cancelled: DP 2 chat (52396878) during its last run of Poisson 1.1 C, DP 4 reasoning (52396882) in its first schedule, DP 4 mixed (52396883) before it started. Every request of every finished run was served, with no failures.

The tables are read by `pair_read.py --full-block 1.188`. Each entry is the mean latency with the moves over the mean without (4 runs each), then the P90's ratio and the SLO attainment's difference in points. DP 2 chat's Poisson 1.1 C has 3 runs each.

| cell | moves a run | Poisson 1.5 C | BurstGPT W1 | Poisson 1.1 C |
|---|---|---|---|---|
| DP 2 chat | 51-74 | **1.019** (P90 1.024, -0.5) | **1.044** (1.034, -0.7) | **1.053** (1.019, -0.4) |
| DP 2 reasoning | 62-158 | **1.054** (1.072, -1.1) | 1.062 (1.045, -1.5) | 1.121 (1.151, 0.0) |
| DP 2 mixed | 134-153 | **1.062** (1.199, -0.9) | **1.057** (1.060, -1.0) | 1.067 (1.080, 0.0) |
| DP 4 chat | 160-307 | **1.029** (1.074, -0.5) | 1.038 (1.050, -0.7) | **1.051** (1.050, 0.0) |

- **The moves hurt everywhere they were tested.** All 47 on/off pairs ran slower with the moves.
  - By the rule written before the jobs, 8 of the 12 schedules are worse with the moves (bold).
  - The other 4 point the same way in all their pairs, but their run-to-run spread is larger than the rule allows.
  - No schedule is better with the moves. The same-server spread was 0.2-3.5% (relative SD), against 24% between nodes in Section 62.5. The pairing worked, and it shows a cost where separate jobs saw nothing.
- **Where the cost falls** (`experiments/gemma/move_split.py`: each request's latency in the runs with moves against its mean in the runs without, the moved ones from the front's log).
  - The moved requests, 1.4-8.4% of a run, are themselves 1.0-2.2 s slower each.
  - Every other request is 0.12-1.15 s slower. They carry 70-97% of the increase.
  - So most of the cost is on the servers, not in the hand-over. A move re-prefills the request's prompt and committed tokens on its new GPU. A cross-GPU preemption pauses a row-holder there. The front reads every server's snapshot every 50 ms, which builds a dict per live request on the engine's loop.
  - These runs cannot tell those causes apart. A run that reads the snapshots and plans the moves without making them would. It is built (the front's `"dry"`, a schedule's `@m2`; 58 router, plan-loop and launch tests pass) and not run.
- **Consequence for Section 62.10.** Its FS and Oracle runs had the moves on (`MIGRATE=1`, dp_arm.sbatch's default for them on Diffusion-Gemma). By these pairs, both would be 2-6% lower in mean latency at 1.5 C without them. Whether to rerun them without moves, and whether to drop the moves from FS's DP configuration, is the user's call.

### 67.5 Results: the plan length

Every request of every run was served, with no failures. Each entry is a condition's mean latency, averaged over its two runs, divided by the same job's T 2 mean, so lower is better. The last column is the gap between the job's two T 2 runs. The rules are:
- **dyn24**: T 2, and 4 with free rows (jobs 52396884-85);
- **d14**: 1 with every row taken, 4 with free rows;
- **d124**: 4 with free rows, 2 with every row taken and a short queue, 1 with a long one (jobs 52398804-05).

**Diffusion-Gemma, one B200, chat** (`perf_read.py --full-block 1.188`; nodes A1, A2 ran dyn24 and C1, C2 ran d124 and d14):

| scenario | dyn24 (A1 / A2) | d124 (C1 / C2) | d14 (C1 / C2) | static T 4 (A1 / A2 / C1 / C2) | T 2 gap (A1 / A2 / C1 / C2) |
|---|---|---|---|---|---|
| one at a time | 0.856 / 0.965 | 0.912 / 0.907 | 0.884 / 0.851 | 0.889 / 0.981 / 0.998 / 0.913 | 8.8 / 4.6 / 10.4 / 2.2% |
| Poisson 0.9 C | 0.846 / 0.826 | 0.811 / 0.859 | 0.822 / 0.821 | 0.806 / 0.830 / 0.860 / 0.813 | 14.9 / 3.0 / 8.3 / 2.3% |
| Poisson 1.1 C | 0.954 / 0.961 | 0.997 / 1.048 | 0.980 / 1.012 | 0.973 / 0.949 / 1.014 / 0.974 | 6.8 / 0.1 / 3.7 / 1.9% |
| Poisson 1.5 C | 1.000 / 1.016 | 0.977 / 1.011 | 0.998 / 1.000 | 0.997 / 0.997 / 1.020 / 0.990 | 0.1 / 0.5 / 1.7 / 0.6% |
| BurstGPT W1 | 0.990 / 1.011 | 1.040 / 1.104 | 1.072 / 1.125 | 0.923 / 0.897 / 0.907 / 0.905 | 1.9 / 1.3 / 3.4 / 1.4% |

- **The rules did what they were built to do** (`FLUX_PLAN_TIMING`, decode plans by their rows and forwards):
  - At 0.9 C, d124's plans with free rows ran 4 forwards (1,006 of 1,010).
  - At 1.1 C, its full plans ran 2 (442) or 1 (215) by the queue.
  - At 1.5 C and in W1's bursts, almost every full plan ran 1 (1,061 of 1,139; 4,078 of 4,159).
- **Light load.** Every rule that runs 4 forwards on free rows is 9-19% below T 2 at 0.9 C and one at a time, as static T 4 is.
- **Poisson 1.1 and 1.5 C.** All rules are within 2-5% of T 2, either way, and static T 4 is within 1-3%. The same order did not repeat on both nodes, and the T 2 gaps are 0.1-6.8%. Section 66.3's +5% for T 4 at 1.5 C did not come back: the four jobs give -1.0 to +2.0%.
- **Bursts (BurstGPT W1): longer plans win, and one forward a plan loses.**
  - Static T 4 is 7.7-10.3% below T 2 on all four nodes.
  - dyn24, which runs T 2 there because the rows are full, is within 1%.
  - d124 is 4.0-10.4% above T 2, and d14 7.2-12.5% above.
  - **Why.** It is the prefills. Decode with prefill gives each plan boundary a chance to start one. In W1's window on node C1, the plans with a prefill numbered about 1,830 for the one-forward rules, 1,345 for T 2 and 830 for T 4. Each runs eagerly with about 20 ms of host work (Section 62.6). The GPU was busy 70-71%, 73% and 76% of the window, which took 437-446 s, 429-433 s and 410-418 s.
- **Against the rule written before the jobs.** Lower than T 2 at 0.9 C by more than the T 2 gap, and no higher at 1.5 C than that gap:
  - d14 passes on both nodes; d124 and dyn24 pass on one node each.
  - Static T 4 passes on three of four. On C1 it is +2.0% at 1.5 C against a gap of 1.7%.
  - The rule did not name the bursts. There every rule with a step of one forward is clearly worse, and static T 4 clearly better.
- **Conclusion for Diffusion-Gemma.**
  - The three-step rule's step of one forward costs throughput in bursts. Its other steps match static T 4 at light load and T 2 under Poisson overload.
  - Static T 4 is as good as the best rule everywhere except within noise at Poisson 1.1-1.5 C, and better in bursts.
  - Making it FS's T is an FS-only engine setting, and means rerunning FS and the Oracle. That is the user's call.

**Nemotron-14B, one B200, chat, dyn24** (job 52396886; `perf_read.py --full-block 0.859 --block-tokens 32`):

| scenario | dyn24 | static T 4 | T 2 gap |
|---|---|---|---|
| one at a time | 0.986 | 0.985 | 0.0% |
| Poisson 0.9 C | 0.981 | 0.991 | 1.8% |
| Poisson 1.1 C | 0.976 | 0.960 | 0.7% |
| Poisson 1.5 C | 1.007 | 0.986 | 0.3% |

- The plan length moves Nemotron by 1-4% at most. Its prefills are few: about 300 plans with a prefill in 5,100 at 1.5 C, with the GPU about 90% busy. Static T 4 is the lowest or level at every load.
**Nemotron-14B, the user's rules** (job 52398806, order t2 d124 d14 t4 t4 d14 d124 t2):

| scenario | d124 | d14 | static T 4 | T 2 gap |
|---|---|---|---|---|
| Poisson 0.9 C | 0.993 | 1.007 | 0.995 | 1.8% |
| Poisson 1.1 C | 1.006 | 1.051 | 0.985 | 1.2% |
| Poisson 1.5 C | 1.018 | 1.029 | 0.992 | 0.0% |

- **The one-forward step costs Nemotron under load.** Its plans of one forward were most of d124's at 1.5 C (5,232 of 6,988) and nearly all of d14's full plans. They add plan boundaries without saving a prefill: Nemotron has few, about 300 plans with a prefill at 1.5 C under every rule. At 1.5 C the GPU was busy 89.2-89.7% of the window under d14 and d124, 90.5% under T 2 and 91.3% under T 4. d14 is 5.1% above T 2 at 1.1 C and 2.9% at 1.5 C, beyond a gap of 0.0-1.2%.
- **Static T 4 is again the lowest or level**: -0.5 to -1.5% here, and -0.9 to -4.0% in job 52396886.

**Conclusion (both models).**
- No dynamic rule beat static T 4.
  - The steps that run 4 forwards on free rows give the light-load gain: 9-19% on Diffusion-Gemma, at most a few percent on Nemotron. Static T 4 gives it too.
  - The step of one forward with every row taken never helped. It costs throughput:
    - on Diffusion-Gemma in bursts, +4.0 to +12.5%, because every plan boundary can start one more eager prefill;
    - on Nemotron at 1.1-1.5 C, +1.8 to +5.1%, because of the plan boundaries themselves.
- Static T 4 was level with or below T 2 in every scenario of both models. Its ratios to T 2 are 0.81-1.02 on Diffusion-Gemma, the best being -7.7 to -10.3% in bursts, and 0.96-1.00 on Nemotron. The exception is one node at Poisson 1.5 C (+2.0% against a gap of 1.7%).
- The candidate is FS at static T 4 (`PLANFW=4`; lookahead 4) on both models. Adopting it is an FS-only engine setting, stated as Section 62.8's graphs are. It means rerunning FS and the Oracle in Sections 62.10 and 64. That is the user's call.
- The flags stay in the code, off by default: `--decode-plan-forwards-idle`, `-busy` and `--decode-plan-busy-queue`.

**T 4 against T 8, and 4 or 8 by the rows** (user, 2026-11-23: "跑一下T=4和T=8呢？动态4，8和固定8"; jobs 52480369-71, snapshot `b200dynt48_20261123`; `submit_pairs.sh DT=48`).
- **Design.**
  - On one B200 the order is t4 d48 t8 t8 d48 t4, where d48 runs 4 forwards with every row taken and 8 with free rows (`PLANFW=4 PLANIDLE=8`).
  - Diffusion-Gemma ran on two nodes with the scenarios above; Nemotron on one, at Poisson 0.9, 1.1 and 1.5 C.
  - The anchor is T 4, which the jobs above relate to T 2.
  - Every run reserves 4 KV blocks ahead (`LOOKAHEAD=4`, T 4's default). In 8 forwards a row passes at most one canvas boundary, and the default's 8 would bring KV pressure into the comparison.
- **Rule (written before the jobs).** T 8, or d48, is better than T 4 when both hold:
  - its mean is lower at 0.9 C, and on Diffusion-Gemma in BurstGPT W1, by more than the two T 4 runs differ;
  - at 1.5 C it is no higher than that spread.
  The P90 and the SLO attainment are read beside, since a longer plan holds arrivals to its boundary.

**Results, Diffusion-Gemma** (jobs 52480369 on node D1, c0910a-s5, and 52480370 on D2, c1110a-s5; `perf_read.py --full-block 1.188`). Every request of every run was served, with no failures. Each entry is a condition's mean latency, averaged over its two runs, divided by the same job's T 4 mean, so lower is better.

| scenario | static T 8 (D1 / D2) | d48 (D1 / D2) | T 4 gap (D1 / D2) |
|---|---|---|---|
| one at a time | 1.043 / 1.002 | 0.997 / 0.970 | 0.1 / 11.7% |
| Poisson 0.9 C | 1.004 / 1.032 | 0.975 / 0.997 | 5.7 / 4.1% |
| Poisson 1.1 C | 1.028 / 1.032 | 1.036 / 1.002 | 4.0 / 3.7% |
| Poisson 1.5 C | 1.041 / 1.068 | 1.021 / 1.015 | 1.2 / 4.4% |
| BurstGPT W1 | 0.957 / 0.981 | 1.042 / 1.017 | 0.7 / 2.0% |

- **Against the rule, neither passes on either node.**
  - T 8 is not lower at 0.9 C (+0.4% and +3.2%). At 1.5 C it is higher by more than the gap: +4.1% against 1.2%, and +6.8% against 4.4%. There its P90 is 6.7% and 8.0% higher (55.9 against 52.4 s, 61.8 against 57.2 s), and its SLO attainment 0.5 and 1.5 points lower.
  - d48 is lower at 0.9 C only within the gap (-2.5% against 5.7%, -0.3% against 4.1%). It is higher in W1 (+4.2% and +1.7%). At 1.5 C it is +2.1% against a gap of 1.2% on D1, and +1.5% against 4.4% on D2.
- **Bursts: T 8 is lower, for the reason T 4 was lower than T 2.**
  - T 8 is 4.3% and 1.9% below T 4 in W1. That is beyond the gap on D1 (0.7%) and level with it on D2 (2.0%). Its SLO attainment is 1.8 and 1.0 points higher.
  - Fewer plan boundaries start fewer eager prefills. In W1, T 8 ran 623-625 plans, 484-492 of them with a prefill. T 4 ran 1,182-1,192, with 833-838. The GPU was busy 78.2-78.3% of the window against 76.3-76.6%, and the window took 398-411 s against 408-416 s.
  - d48 runs T 4 there: 4 forwards in 1,083-1,084 of its 1,136-1,142 plans, and 8 in 49-58. It gains nothing over T 4.
- **Poisson overload: T 8 is higher, and not by losing throughput.**
  - At 1.5 C, T 8 ran 212-216 plans, 85-90 with a prefill. T 4 ran 396-404, with 104-110. The GPU was busy 78.4-78.7% against 78.1-78.2%, and the window took the same 125-129 s.
  - With few prefills there is little to save. A longer plan costs time because every decision waits for its boundary: an arrival's admission, a preemption, and a finished request's row passing to another. A plan of 8 holds them twice as long. This is a reading of the counts, not a separate measurement.
- **Light load: no gain past T 4.**
  - At 0.9 C, T 8 ran 562-615 plans against T 4's 994-1,073, with the GPU busy 75.6-76.6% against 73.6-74.4%. Fewer boundaries cut the host's time per forward (33.5 against 37.8 ms on D1), but arrivals wait longer for a boundary. The net is nil: T 8 is +0.4% and +3.2%, d48 -2.5% and -0.3%.
  - One at a time, every plan has one row, so d48 and T 8 run the same plans of 8 forwards. Their gap there, 3-4%, is noise.
- **Why a rule on the rows cannot take T 8's gain** (the same runs' plan records and client records).
  - T 8's gain in W1 and its loss at Poisson 1.5 C both come with every row taken. d48 ran its full-row step of 4 forwards in 95% of its W1 plans and in 87% of its 1.5 C plans.
  - What differs is the 256 resident places. In W1, more than 256 requests were in the system (sent and not yet answered) 67-69% of the time, with a mean of 436-463 and a peak of 877-926. At 1.5 C that held 0-1% of the time, with a mean of 126-139 and a peak of 225-262.
  - With the places full, each plan boundary admits the few requests whose places just freed, and each such admission is an eager prefill. T 4's W1 plans with every row taken and a prefill took 70-71% of the plan time and averaged 4.7 new requests each. T 8 cut them to 451-457 plans of 8.1-8.3.
  - With places free, `--prefill-batch 16` already groups the arrivals. T 4's full-row prefill plans at 1.5 C averaged 15.6-16.7 new requests and took 19-21% of the plan time. A longer plan saves little there, and costs its coarser decisions.
  - So a 4/8 rule keyed on the queue beyond the resident places might take T 8's W1 gain and keep T 4 elsewhere: 8 while requests wait for a place, 4 otherwise. This is untested. Today's busy step can only be shorter than T (`launch_checks`), so the rule needs a small change and its own paired run.
- **Conclusion for Diffusion-Gemma.** T 4 stays the candidate.
  - From T 2 to T 4, the plan length gave 14-19% at 0.9 C and 7.7-10.3% in bursts, at no cost under Poisson overload.
  - From T 4 to T 8, it gives 2-4% in bursts, nothing at 0.9 C, and costs 4-7% at Poisson 1.5 C.
  - d48 is level with T 4 or above it.

**Results, Nemotron-14B** (job 52480371 on c1110a-s5; `perf_read.py --full-block 0.859 --block-tokens 32`). Every request of every run was served, with no failures. Entries as above, over the job's T 4.

| scenario | static T 8 | d48 | T 4 gap |
|---|---|---|---|
| Poisson 0.9 C | 1.009 | 1.027 | 5.5% |
| Poisson 1.1 C | 1.028 | 1.024 | 2.3% |
| Poisson 1.5 C | 1.011 | 1.015 | 0.1% |

- **Neither passes the rule.** Neither is lower at 0.9 C. At 1.5 C both are higher than T 4 by more than its gap: +1.1% and +1.5%, against 0.1%. At 1.1 C they are 2.4-2.8% higher, against a gap of 2.3%.
- **T 8 halves the plans and saves nothing.** At 1.5 C it ran 1,297-1,302 plans against T 4's 2,567-2,571, and 256-261 of them carried a prefill, against 286. The GPU was busy 91.9% of the window against 91.3-91.4%. Nemotron's prefills are few, as the T 2 jobs found, so a longer plan has little to save, and its boundaries still delay admissions.
- **The queued rule would not trigger.** Nemotron runs R 1,024 and B_f 64. In runs t4a and t8a, the most requests in the system at once were 77-79 at 0.9 C, 138-143 at 1.1 C and 278-282 at 1.5 C. No request waited for a place, so `PLANQUEUED` would run T 4 throughout. DT=q48 leaves Nemotron out for this reason.

**Conclusion, T 4 against T 8 (both models).** T 4 stays the candidate on both.
- On Diffusion-Gemma, T 8 gains 2-4% in bursts, where the resident places are full, and costs 4-7% at Poisson 1.5 C.
- On Nemotron, T 8 costs 1-3%.
- Eight forwards on free rows (d48) is level with T 4 or above it on both models.

**4 forwards, and 8 while requests wait for a resident place** (user, 2026-11-23: "可以，改吧", after the reading above; `submit_pairs.sh DT=q48`).
- **As built.**
  - `--decode-plan-forwards-queued T_q` (`PLANQUEUED`): while the engine holds more live requests than `--max-num-seqs`, every plan runs T_q forwards, more than T.
  - The engine counts those requests before each plan (`len(_states)` less R, handed to the runner as `runner.plan_waiting`). Only its rank knows the count, so the launch refuses the option with `--tp-size` above 1.
  - The rule comes before the idle and busy steps. It is off by default, and every path runs as before without it.
  - Tests: CPU job 52488743, 250 passed (the plan length, the launch checks, the TP refusal).
- **Prior art.** The systems of Section 67.1 fix the step count at launch; vLLM's multi-step drops to one step when a prefill is scheduled. The trigger here applies `--prefill-batch`'s idea through the plan boundary: a request is held so that several are prefilled together, as NVIDIA Triton's dynamic batcher holds them, with a maximum delay. No new search was made for this variant.
- **Design.**
  - On one B200 the order is t4 q48 t8 t8 q48 t4, where q48 is `PLANFW=4 PLANQUEUED=8`. Every run uses `LOOKAHEAD=4`, as in DT=48.
  - Diffusion-Gemma ran on two nodes with DT=48's scenarios. Nemotron is left out unless `NEMO=1`.
- **Rule (written before the jobs).** q48 is better than T 4 when both hold:
  - its mean in BurstGPT W1 is lower by more than the two T 4 runs differ;
  - at Poisson 0.9, 1.1 and 1.5 C it is no higher than that spread. It should run T 4 there, and perf_read's counts of forwards a plan show how many plans ran 8.
  The P90 and the SLO attainment are read beside, and W1 against T 8 too.

**Results** (jobs 52488796 on node A, c0910a-s5, and 52488797 on node B, c1109a-s15, snapshot `b200dynq48_20261123`; `perf_read.py --full-block 1.188`). Every request of every run was served, with no failures. Entries are over the same job's T 4, as above.

| scenario | q48 (A / B) | static T 8 (A / B) | T 4 gap (A / B) |
|---|---|---|---|
| one at a time | 1.008 / 0.935 | 1.008 / 1.005 | 4.0 / 14.1% |
| Poisson 0.9 C | 1.004 / 1.015 | 0.920 / 0.998 | 2.1 / 5.1% |
| Poisson 1.1 C | 0.988 / 0.975 | 1.011 / 1.052 | 2.7 / 1.3% |
| Poisson 1.5 C | 1.002 / 1.001 | 1.060 / 1.043 | 0.8 / 0.2% |
| BurstGPT W1 | 0.939 / 0.973 | 0.950 / 0.969 | 1.9 / 1.7% |

- **The rule fired where it was built to.** q48 ran 8 forwards in 402-405 of its 806-820 plans in W1, and in none of its plans in the other scenarios. There it ran T 4's plans, so its entries there compare T 4 with itself.
- **Against the rule, q48 passes on both nodes.**
  - In W1 it is 6.1% and 2.7% below T 4, against gaps of 1.9% and 1.7%.
  - Elsewhere it is within the gap: +0.4% and +1.5% at 0.9 C, -1.2% and -2.5% at 1.1 C, and +0.2% and +0.1% at 1.5 C.
- **It matches the better static length in each scenario.**
  - In W1 it is level with T 8: -1.2% on A and +0.4% on B, within T 8's own run-to-run gap of 1.5% and 1.0%. Its SLO attainment is 2.8 and 1.5 points above T 4's (0.715 and 0.712 against 0.687 and 0.697), and its P90 4.5% and 1.9% lower.
  - At Poisson 1.5 C it is level with T 4, and 4-6% below T 8 (P90 56.5 and 54.8 s, against 61.4 and 58.7 s).
  - In W1, q48 ran 502-510 plans with a prefill, against T 4's 832-844 and T 8's 486-490. The GPU was busy 77.4-77.9% of the window, against 75.6-76.4% and 77.7-78.1%.
  - q48 also ran fewer forwards than T 8 in W1: 4,833-4,882 against 4,966-4,981. A reading, not measured separately: plans of 4 between the bursts leave fewer rows idle at a plan's end.
- **One exception, not repeated.** At 0.9 C on node A, T 8 was 8.0% below T 4, beyond the gap. It was -0.2% on node B, and +0.4% and +3.2% in DT=48. Node A's T 4 ran slower in this job than on the same node in DT=48 (2.43 against 2.12 s). The host's speed may decide whether fewer plan boundaries pay at light load, but that is not established.
- **Conclusion.** q48 is the best plan-length rule measured on Diffusion-Gemma.
  - It equals T 4 where T 4 is best and T 8 where T 8 is best.
  - On Nemotron it never triggers, so it is T 4 there.
  - Adopting it is an FS-only engine setting and means rerunning FS and the Oracle. That is the user's call.

## 68. FS at T 4, with 8 while requests wait for a place, and without moves: FS and the Oracle again (2026-11-23; branch `dynamic_T`; user: "FS 的 plan 长度要不要从 T=2 改成"T=4，有请求排队时 8"。然后重跑FS 和 Oracle，关掉迁移，同时文档更新提交推送，nemotron的测速也做")

### 68.1 The runs and their reading (written before the jobs)

- **FS's new engine setting.** Plans of 4 forwards, and 8 while more requests are live than R (`PLANFW=4 PLANQUEUED=8 LOOKAHEAD=4`; Section 67.5).
  - It is FS's own, as its decode graphs are (Section 62.8), so the Oracle takes it too.
  - The baselines keep their execution: FCFS, LO and MLFQ one forward a plan, DWS block by block.
  - On Nemotron the rule never triggers (1,024 places), so FS runs T 4 there.
- **No moves.** Section 67.4 found that the moves cost 2-12%, and the user stopped them. FS and the Oracle run with `MIGRATE=0`. Nemotron's servers never moved.
- **Everything else is as in Sections 62.10 and 64.** That covers the inputs, δ and costs, the profiles and the Oracle's tables, R (256 on Diffusion-Gemma, 1,024 on Nemotron), prefill batches of 16 or 1 s, the schedules and scenarios, and the time limits. Node c0900a-s25 is excluded (`submit_dp_arms.sh` now does it by default).
- **Jobs.**
  - Diffusion-Gemma: fs and oracle, DP 2 and DP 4, chat, reasoning and mixed. That is 12 jobs, limit 2:30; last time each took 16-35 min.
  - Nemotron: fs and oracle, one B200 and DP 2, the three workloads. That is 12 jobs, limits 4:00 and 3:00; last time each took 0:46-1:59.
  - About 35 GPU hours in all.
- **Reading.** `read_cell.py` per cell as in Sections 62.10 and 64 (`--full-block 1.188`; Nemotron `--full-block 0.859 --block-tokens 32`), with the new FS and Oracle in place of the old in the tables.
  - Per cell and schedule: the new FS over the old one (mean, P90, SLO attainment), and the same for the Oracle.
  - Sections 62.10's and 64's statements about FS against FCFS, MLFQ, DWS, LO and SGLang are checked again with the new FS.
  - **Expected, from the paired jobs (one GPU, chat).** These come from other jobs and are not a rule on these:
    - on Diffusion-Gemma, T 4 lowers the mean 14-19% at 0.9 C and 8-10% in bursts, and leaves 1.1-1.5 C within 2-5% either way;
    - the queued rule lowers bursts another 3-6%;
    - dropping the moves lowers DP cells 2-12%;
    - on Nemotron, T 4 lowers the mean 1-4%.
  - These are separate jobs on other nodes and hours than the baselines'. Before reading a cell, check that its servers served about as many requests each (the front's `served` counts), as before.

### 68.2 Nemotron's attention on a B200: FA4 against FlashInfer (written before the job)

- **What.** `experiments/vllm/bench_nemotron_attn_b200.py` (`b200_fa4_check.sbatch BENCH=nemoattn GPU_TESTS=none`). It times the 40 layers' attention of one forward from a captured graph at Nemotron-14B's geometry, for 1-64 rows and 256-8,192 keys.
  - FA4 with E4M3 queries and KV (the engine's setting), and FA4 in BF16.
  - FlashInfer's paged prefill wrapper on each backend the installed FlashInfer (0.6.18) accepts (fa2, auto, trtllm-gen, cutlass, cudnn), over a BF16 and an E4M3 cache.
  - Every row denoises, which is FlashInfer's best case. Before timing, the bench checks every kernel against attention computed in fp32 from the same cache.
  - FA4 is also timed with its KV split 2, 4, 8 and 16 ways (SplitKV, which the B200 configurations leave off). The fp32 check and the split variants were added after the first run (below).
- **Rule.** If no FlashInfer variant is more than 3% faster than FA4 in E4M3 at any measured size, Nemotron keeps FA4 on the B200 with no table, as Diffusion-Gemma does (Section 54.5). Otherwise the bench lists those sizes. Serving them would need Nemotron's FlashInfer path to take its E4M3 cache and forwards whose rows also commit, which is the user's call.
- **Result** (job 52503570, snapshot `b200nemoattn2_20261123`, node c0910a-s25). A time is the 40 layers' attention of one forward.
  - **The first run is void.** Run 52502629 compared FA4's output, laid out [rows, heads, 32, D], with FlashInfer's [tokens, heads, D] through a reshape. Its check (0.458) therefore compared different elements. Its timings name the same five sizes as below, at ratios within 0.03 of the rerun's, but only the rerun counts.
  - **Checks.** The largest |kernel − fp32| at 4 rows and 1,024 keys, against outputs up to 0.397 in magnitude:
    - FA4 0.0020, and FA4 with 16 splits 0.0014;
    - FlashInfer's fa2 and auto 0.0015, and trtllm-gen 0.0010.
    - FlashInfer 0.6.18 refuses cutlass for paged prefill (fa2 or fa3 only). cudnn wants its query offsets in elements where the bench passes tokens. Neither is timed.
  - **FlashInfer against FA4 as the engine runs it** (E4M3, no splits). FlashInfer is more than 3% faster at five sizes, all of one or two rows over long keys. Its best there is fa2 (or auto, the same kernel) over a BF16 cache:

    | rows | keys | FA4 E4M3 (us) | FlashInfer (us) | FlashInfer / FA4 | FA4 split (us, splits) |
    |---|---|---|---|---|---|
    | 1 | 2,048 | 841 | 679 | 0.81 | 521 (8) |
    | 1 | 4,096 | 1,515 | 738 | 0.49 | 567 (16) |
    | 1 | 8,192 | 2,860 | 1,101 | 0.39 | 678 (16) |
    | 2 | 4,096 | 1,528 | 1,157 | 0.76 | 699 (8) |
    | 2 | 8,192 | 2,875 | 1,739 | 0.60 | 920 (8) |

  - At 2 rows over 2,048 keys and at 4 rows over 8,192, FlashInfer is 2-3% faster, within the rule's margin. Everywhere else FA4 is faster than FlashInfer's best variant: 1.25-1.59× up to 4 rows, and 1.79-4.24× from 8 rows on.
  - **FA4 with its KV split beats every FlashInfer variant at every size.** Take FA4's best of no split and 2, 4, 8 or 16 splits. The best FlashInfer then takes 1.30-1.89× FA4's time at the five sizes, and at least 1.30× at all 42.
  - **Where splitting pays.** Splitting shortens FA4's time only at 8 rows or fewer over long keys, and lengthens it everywhere else. As fractions of the unsplit time:
    - up to 4 rows, from 2,048 keys: 0.62, 0.37 and 0.24 at 1 row (2,048, 4,096 and 8,192 keys), and 0.83, 0.60 and 0.44 at 4 rows;
    - 8 rows, from 4,096 keys: 0.82 and 0.68 (1.11 at 2,048);
    - 1,024 keys or fewer: up to 2.1×;
    - 16 and 32 rows, at every length: 1.21-1.50× and 1.13-1.48× from 2,048 to 8,192 keys, and more over fewer keys.
  - **The engine's split counts.** `split_kv_splits` takes 16 up to 4 rows, 8 up to 8, 4 up to 16 and 2 up to 32. They were measured on the RTX PRO 6000 for LLaDA.
    - They match the best counts wherever splitting pays.
    - They also split forwards of 9-32 rows. `--fa4-split-kv-min-len` compares its threshold with the forward's longest row, so at 2,048 a forward of 16 rows holding one long request would run its attention 1.2-1.5× slower.
    - On a B200 the splits would have to stop at 8 rows, and start from 4,096 keys above 4 rows.
  - **Besides.**
    - FlashInfer over an E4M3 cache takes 1.02-1.21× its BF16 time.
    - FA4 over BF16 KV takes 0.84-1.01× its E4M3 time: 0.97-1.00 up to 4 rows, and up to 16% less from 8 rows on. The engines keep E4M3 KV for its capacity.
    - trtllm-gen is FlashInfer's fastest at 1,024 keys or fewer, and still takes 1.40-1.59× FA4's time there up to 4 rows. Its time doubles with the keys, so from 2,048 keys it is FlashInfer's slowest.
- **Decision, by the rule.** The rule lists the five sizes above, where FlashInfer beats FA4 as the engine runs it.
  - At each of them FA4 with its KV split is 1.30-1.89× faster than FlashInfer, so FlashInfer is not the better way to serve them. Nemotron keeps FA4 on the B200, with no FlashInfer table.
  - Turning SplitKV on for the B200 is the user's call. It needs a B200 row limit of 8 that the code does not have yet: `--fa4-split-kv-min-len` alone would also split forwards of 9-32 rows.
  - It would shorten the forwards of a few long requests running alone, at light load and as a scenario drains. Forwards of more than 8 rows would not change.

### 68.3 Results: FS and the Oracle at T 4, 8 while requests wait, without moves (jobs 52502604-28)

- **Jobs.** Snapshot `b200fsq48_20261123` (its `jobs.txt`): Diffusion-Gemma 52502604-15 and Nemotron 52502616 and 52502618-28. They took 0:15-0:31 and 0:46-1:56.
  - Every request of every run was served, with no failures and none censored.
  - Every front's `dp_stats.jsonl` records the moves off and none made. The servers' start-up configurations (checked on 52502610 and 52502616) show plans of 4, 8 while requests wait, and lookahead 4.
  - In each DP run the servers served within 0.4-3.2% of one another (the front's `served` counts).
- **Reading.** `read_cell.py` reads each cell, with the new FS and Oracle directories in place of those of Sections 62.10 and 64. The other arms are those sections' runs. Nemotron's finding 4 is checked again with `slo_by_length.py`. Every range below covers the six cells and nine schedules of a model (54 cells), unless it says otherwise.

**Diffusion-Gemma** (DP 2 and DP 4; `--full-block 1.188`).

*The new FS: SLO attainment / mean latency (s)*

| schedule | DP 2 chat | DP 2 reasoning | DP 2 mixed | DP 4 chat | DP 4 reasoning | DP 4 mixed |
|---|---|---|---|---|---|---|
| 0.9 C | 1.000 / 1.65 | 1.000 / 0.93 | 1.000 / 1.16 | 1.000 / 1.29 | 1.000 / 0.87 | 1.000 / 1.10 |
| 1.0 C | 1.000 / 2.48 | 1.000 / 1.27 | 1.000 / 1.67 | 1.000 / 1.93 | 1.000 / 1.22 | 1.000 / 1.54 |
| 1.1 C | 1.000 / 4.31 | 1.000 / 1.91 | 1.000 / 2.60 | 1.000 / 3.29 | 1.000 / 1.86 | 1.000 / 2.55 |
| 1.25 C | 0.954 / 7.38 | 0.966 / 3.92 | 0.981 / 4.77 | 0.976 / 5.84 | 0.983 / 3.23 | 0.989 / 4.27 |
| 1.5 C | 0.858 / 12.7 | 0.849 / 7.56 | 0.900 / 8.17 | 0.881 / 10.2 | 0.874 / 6.36 | 0.913 / 7.14 |
| 1.75 C | 0.791 / 16.7 | 0.769 / 10.2 | 0.837 / 10.8 | 0.802 / 13.7 | 0.787 / 8.71 | 0.854 / 9.18 |
| 2.0 C | 0.731 / 20.2 | 0.706 / 12.1 | 0.787 / 12.8 | 0.750 / 16.4 | 0.713 / 10.6 | 0.797 / 11.0 |
| BurstGPT W2 | 0.759 / 17.9 | 0.742 / 10.7 | 0.804 / 12.0 | 0.814 / 9.51 | 0.816 / 5.80 | 0.851 / 6.67 |
| BurstGPT W1 | 0.762 / 23.8 | 0.751 / 14.7 | 0.834 / 14.4 | 0.812 / 12.7 | 0.798 / 8.00 | 0.859 / 8.61 |

*The new Oracle: SLO attainment / mean latency (s)*

| schedule | DP 2 chat | DP 2 reasoning | DP 2 mixed | DP 4 chat | DP 4 reasoning | DP 4 mixed |
|---|---|---|---|---|---|---|
| 0.9 C | 1.000 / 1.66 | 1.000 / 0.96 | 1.000 / 1.32 | 1.000 / 1.39 | 1.000 / 0.95 | 1.000 / 1.01 |
| 1.0 C | 1.000 / 2.63 | 1.000 / 1.28 | 1.000 / 1.86 | 1.000 / 2.17 | 1.000 / 1.36 | 1.000 / 1.46 |
| 1.1 C | 1.000 / 4.27 | 1.000 / 1.96 | 1.000 / 2.84 | 1.000 / 3.90 | 1.000 / 2.13 | 1.000 / 2.17 |
| 1.25 C | 0.965 / 6.64 | 0.987 / 3.35 | 0.984 / 4.64 | 0.976 / 5.86 | 0.993 / 3.23 | 0.997 / 3.88 |
| 1.5 C | 0.903 / 10.2 | 0.915 / 5.61 | 0.934 / 6.88 | 0.908 / 9.12 | 0.927 / 5.20 | 0.951 / 5.83 |
| 1.75 C | 0.832 / 13.5 | 0.840 / 7.74 | 0.885 / 8.86 | 0.854 / 11.6 | 0.853 / 6.88 | 0.907 / 7.35 |
| 2.0 C | 0.793 / 16.0 | 0.777 / 9.56 | 0.842 / 10.4 | 0.808 / 13.6 | 0.781 / 8.56 | 0.868 / 8.66 |
| BurstGPT W2 | 0.821 / 14.1 | 0.796 / 8.43 | 0.854 / 9.49 | 0.865 / 8.12 | 0.862 / 5.08 | 0.907 / 5.50 |
| BurstGPT W1 | 0.833 / 18.1 | 0.828 / 10.4 | 0.875 / 11.8 | 0.869 / 10.6 | 0.862 / 6.45 | 0.913 / 6.89 |

*New over old (Section 62.10's runs), over the nine schedules*

| cell | FS mean | FS P90 | FS SLO (points) | Oracle mean | Oracle SLO (points) |
|---|---|---|---|---|---|
| DP 2 chat | 0.82-0.99 | 0.81-1.09 | +0.0 to +3.3 | 0.90-0.99 | +0.0 to +1.2 |
| DP 2 reasoning | 0.73-0.94 | 0.68-0.94 | +0.0 to +5.2 | 0.82-0.98 | +0.0 to +3.1 |
| DP 2 mixed | 0.67-0.99 | 0.64-1.01 | +0.0 to +2.4 | 0.89-1.04 | +0.0 to +1.1 |
| DP 4 chat | 0.67-1.01 | 0.65-1.01 | -0.1 to +1.8 | 0.93-1.05 | -0.5 to +0.5 |
| DP 4 reasoning | 0.73-0.94 | 0.71-0.96 | +0.0 to +2.1 | 0.93-1.02 | +0.0 to +1.6 |
| DP 4 mixed | 0.86-1.02 | 0.82-1.00 | -0.4 to +1.1 | 0.79-0.98 | +0.0 to +1.2 |

- **The new FS's mean is lower than the old one's in 49 of 54 cells**, by 1-33%. The other five are within 1.7%: DP 4 chat at 1.75 C and W2, and DP 4 mixed at 1.5-2.0 C.
  - The ratio of new to old, by load:

    | 0.9 C | 1.0 C | 1.1 C | 1.25 C | 1.5 C | W2 | W1 |
    |---|---|---|---|---|---|---|
    | 0.73-0.99 | 0.67-0.86 | 0.74-0.93 | 0.88-0.96 | 0.92-1.00 | 0.85-1.01 | 0.84-0.98 |

  - SLO attainment moves −0.4 to +5.2 points.
  - The P90 is higher in five cells: DP 2 chat at 2.0 C, W2 and W1 (by 4-9%), and DP 2 mixed and DP 4 chat at W2 (by 1%).
  - **Against the paired jobs.** These expected, from T 4, 14-19% less at 0.9 C and 8-10% less in bursts, and 3-6% less again in bursts from the queued rule. Dropping the moves was expected to save 2-12% (5-12% at 1.1 C).
    - The gains here are of that order at 0.9 C and in bursts, and larger at 1.0-1.1 C (7-33%).
    - These runs also carry the spread between runs (below), so they measure neither change alone.
- **The new Oracle's mean** is 0.79-1.05 of the old one's.

*Section 62.10's findings, with the new FS and Oracle:*
1. **At Poisson 1.5 C, FS still has the lowest mean and the highest SLO attainment of every arm except the Oracle, in all six cells.**
   - FS's SLO attainment is 0.858 / 0.849 / 0.900 on DP 2 (chat / reasoning / mixed) and 0.881 / 0.874 / 0.913 on DP 4. Section 62.10 had 0.854 / 0.826 / 0.892 and 0.873 / 0.853 / 0.910.
   - As multiples of FS's mean: FCFS 1.96-2.59x, MLFQ 2.72-3.58x, DWS 1.38-1.48x, LO 1.06-1.28x and SGLang 5.6-7.8x. Section 62.10 had 1.80-2.45x, 2.51-3.38x, 1.28-1.43x, 1.06-1.18x and 5.2-7.8x.
2. **Over all nine schedules, FS beats FCFS, MLFQ, DWS and SGLang in every cell.**
   - Their means are 1.67-3.19x, 2.10-5.82x, 1.20-3.32x and 3.9-30.1x FS's. Section 62.10 had 1.33-2.54x, 1.86-4.44x, 1.07-2.74x and 3.5-29.8x.
   - FS's SLO attainment is never below theirs.
   - **LO no longer draws level with FS on the mean.** Its mean is 1.00-2.69x FS's, and 1.00 only on DP 2 chat at 2.0 C. In Section 62.10 it was 0.92-0.99x at 2.0 C and on BurstGPT on DP 2, and equal on DP 4 chat at 2.0 C.
   - **LO's SLO attainment is above FS's in 5 of 54 cells** (Section 62.10: 9):
     - DP 2 chat at 2.0 C, W2 and W1: +0.6, +2.2 and +1.4 points, with LO's mean at 1.00-1.02x FS's;
     - DP 2 mixed W1 and DP 4 chat at 1.75 C: +0.1 each.
   - It is equal in 12 cells (0.9-1.0 C), and below FS's in 37, by up to 6.7 points (DP 4 reasoning at 1.5 C).
3. **The Oracle's mean is below FS's in 38 of 54 cells**, at 0.71-0.99x. Section 62.10 had 52, at 0.67-0.98x.
   - The other 16 are all at 0.9-1.25 C, at 1.00-1.19x:
     - DP 2 chat at 0.9-1.0 C;
     - DP 2 reasoning and mixed at 0.9-1.1 C;
     - DP 4 chat and reasoning at 0.9-1.25 C.
   - These 16 come from the spread between runs, not from the order (below).
   - From 1.5 C on, the Oracle's mean is below FS's in every cell. At 1.5 C its SLO attainment is 2.7-6.6 points above FS's.
4. **The tail.** FCFS's P90 is still below FS's at the heaviest loads in five cells:
   - DP 2 chat at 1.75 C, 2.0 C, W2 and W1;
   - DP 2 reasoning from 1.5 C, and on both BurstGPT scenarios;
   - DP 4 chat and reasoning at 1.75 C, 2.0 C and W1;
   - DP 4 mixed at 2.0 C and W1.
   - On DP 2 mixed, FS's P90 is now below FCFS's at every load. In Section 62.10 it was above at 1.75 C and W1.
   - FS's P90 is below DWS's in every cell. It is below LO's except on DP 2 chat at 2.0 C and W2, and on DP 2 mixed at W2. In Section 62.10 the exceptions were DP 2 reasoning at 2.0 C, W2 and W1; DP 2 mixed at W2 and W1; and DP 4 chat at 1.25 C.
5. **MLFQ.** Its findings do not involve FS, and they stand.

**Nemotron-14B** (one B200 and DP 2; `--full-block 0.859 --block-tokens 32`).

*The new FS: SLO attainment / mean latency (s)*

| schedule | one B200 chat | one B200 reasoning | one B200 mixed | DP 2 chat | DP 2 reasoning | DP 2 mixed |
|---|---|---|---|---|---|---|
| 0.9 C | 1.000 / 17.9 | 1.000 / 6.84 | 1.000 / 11.9 | 1.000 / 15.4 | 1.000 / 4.89 | 1.000 / 9.52 |
| 1.0 C | 0.997 / 23.9 | 0.999 / 12.0 | 1.000 / 17.2 | 1.000 / 22.3 | 1.000 / 8.76 | 1.000 / 16.2 |
| 1.1 C | 0.972 / 31.6 | 0.987 / 15.5 | 0.992 / 20.9 | 0.983 / 28.7 | 1.000 / 12.6 | 0.996 / 19.1 |
| 1.25 C | 0.940 / 40.5 | 0.951 / 21.7 | 0.964 / 27.6 | 0.947 / 39.0 | 0.974 / 18.4 | 0.976 / 25.2 |
| 1.5 C | 0.879 / 55.1 | 0.889 / 29.4 | 0.936 / 35.3 | 0.897 / 51.7 | 0.910 / 26.8 | 0.941 / 33.3 |
| 1.75 C | 0.837 / 64.6 | 0.839 / 35.4 | 0.907 / 40.8 | 0.849 / 61.5 | 0.866 / 32.6 | 0.910 / 39.1 |
| 2.0 C | 0.805 / 71.9 | 0.804 / 39.7 | 0.878 / 45.6 | 0.819 / 68.6 | 0.817 / 37.4 | 0.882 / 44.2 |
| BurstGPT W2 | 0.787 / 108.1 | 0.775 / 61.5 | 0.815 / 70.2 | 0.835 / 62.8 | 0.846 / 32.5 | 0.871 / 39.8 |
| BurstGPT W1 | 0.785 / 143.0 | 0.764 / 83.8 | 0.829 / 88.7 | 0.807 / 83.1 | 0.816 / 45.3 | 0.863 / 51.5 |

*The new Oracle: SLO attainment / mean latency (s)*

| schedule | one B200 chat | one B200 reasoning | one B200 mixed | DP 2 chat | DP 2 reasoning | DP 2 mixed |
|---|---|---|---|---|---|---|
| 0.9 C | 1.000 / 19.8 | 1.000 / 8.07 | 1.000 / 12.3 | 1.000 / 13.7 | 1.000 / 5.16 | 1.000 / 9.52 |
| 1.0 C | 0.997 / 25.1 | 0.999 / 12.7 | 1.000 / 17.4 | 1.000 / 22.3 | 1.000 / 9.11 | 1.000 / 16.3 |
| 1.1 C | 0.982 / 31.2 | 0.990 / 16.2 | 0.997 / 20.6 | 0.994 / 26.7 | 1.000 / 12.6 | 0.999 / 19.2 |
| 1.25 C | 0.961 / 39.2 | 0.969 / 20.9 | 0.990 / 25.4 | 0.974 / 34.7 | 0.986 / 16.9 | 0.990 / 23.6 |
| 1.5 C | 0.920 / 50.0 | 0.920 / 28.0 | 0.963 / 31.8 | 0.938 / 44.6 | 0.954 / 23.6 | 0.969 / 29.8 |
| 1.75 C | 0.872 / 58.8 | 0.891 / 32.9 | 0.943 / 37.2 | 0.905 / 52.8 | 0.915 / 29.2 | 0.949 / 35.5 |
| 2.0 C | 0.845 / 64.8 | 0.853 / 37.2 | 0.917 / 41.9 | 0.874 / 59.3 | 0.891 / 33.1 | 0.931 / 39.5 |
| BurstGPT W2 | 0.816 / 96.2 | 0.791 / 56.4 | 0.857 / 61.6 | 0.868 / 53.9 | 0.885 / 29.6 | 0.912 / 35.9 |
| BurstGPT W1 | 0.821 / 126.0 | 0.793 / 75.7 | 0.868 / 75.7 | 0.857 / 69.8 | 0.862 / 39.2 | 0.895 / 45.3 |

*New over old (Section 64's runs), over the nine schedules*

| cell | FS mean | FS P90 | FS SLO (points) | Oracle mean | Oracle SLO (points) |
|---|---|---|---|---|---|
| one B200 chat | 0.84-0.95 | 0.79-0.96 | +0.1 to +2.0 | 0.97-1.01 | -0.6 to +0.4 |
| one B200 reasoning | 1.01-1.14 | 1.00-1.15 | -1.2 to +0.0 | 1.02-1.18 | -1.5 to +0.0 |
| one B200 mixed | 0.94-1.01 | 0.91-1.04 | -0.3 to +0.8 | 1.01-1.05 | -0.2 to +0.0 |
| DP 2 chat | 0.94-1.00 | 0.94-1.00 | -0.3 to +0.4 | 0.74-0.98 | +0.0 to +1.4 |
| DP 2 reasoning | 0.82-0.98 | 0.82-0.99 | +0.0 to +1.1 | 0.95-0.99 | +0.0 to +0.9 |
| DP 2 mixed | 0.91-0.99 | 0.90-1.02 | -0.1 to +0.5 | 0.88-0.98 | +0.0 to +0.7 |

- **New against old.** The new FS's mean is 0.82-1.14x the old one's, and the new Oracle's 0.74-1.18x.
  - One-B200 reasoning is slower for both arms: FS 1.01-1.14x, the Oracle 1.02-1.18x.
  - On DP 2 the new FS's mean is 0.82-1.00x the old one's.
  - The paired jobs measured T 4 at 1-4% faster on one server (Section 67.5), and Nemotron's servers never moved. So these differences are the spread between runs (below), not T 4.

*Section 64's findings, with the new FS and Oracle:*
1. **FS still beats FCFS, MLFQ, DWS and SGLang in every cell.**
   - Their means are 1.09-2.75x, 1.22-2.43x, 2.37-9.73x and 1.87-3.48x FS's. At 1.5 C they are 1.56-2.06x, 1.81-2.01x, 2.71-3.20x and 1.99-2.64x.
   - FS's SLO attainment is never below theirs. Section 64's one exception is gone: on one B200, chat at 0.9 C, FS now has 1.000, as MLFQ does.
   - At 1.5 C, FS's SLO attainment is 0.879 / 0.889 / 0.936 on one B200 (chat / reasoning / mixed) and 0.897 / 0.910 / 0.941 on DP 2. Section 64 had 0.866 / 0.901 / 0.935 and 0.896 / 0.899 / 0.939.
2. **LO still has the highest SLO attainment of the arms other than the Oracle.**
   - It is above FS's in 43 of 54 cells, equal in 8, and 0.1-0.2 points below in 3 (1.0-1.1 C), as in Section 64.
   - At 1.5 C it leads by 3.4-4.7 points (Section 64: 2.9-6.0).
   - **The mean, chat and mixed.**
     - On chat FS leads LO in every cell (LO 1.05-1.46x FS's), BurstGPT included, where LO had led on one B200.
     - On mixed FS leads except on one B200's BurstGPT scenarios (LO 0.97x and 0.99x).
     - At 1.5 C, LO's mean is 1.04-1.11x FS's on chat and mixed (Section 64: 1.03-1.08x).
   - **The mean, reasoning.**
     - On one B200, LO leads from 1.25 C on, BurstGPT included, at 0.92-0.97x (Section 64: from 1.75 C).
     - On DP 2, LO leads at 1.5-2.0 C and W1, at 0.94-0.99x (Section 64: from 1.25 C, W2 included).
   - **LO against the Oracle:** −3.7 to +1.7 points.
     - LO is above the Oracle on one B200's chat at 1.0-1.75 C, and on mixed at 1.1-2.0 C on both deployments.
     - On one B200's reasoning LO is 0.1-1.0 points above at four loads.
     - On DP 2 chat, LO is now equal to or below the Oracle at every load.
3. **The Oracle's mean is below FS's in 41 of 54 cells**, at 0.84-0.99x (Section 64: 49).
   - The other 13 are all at 0.9-1.1 C (1.00-1.18x), where the spread between runs decides (below).
   - From 1.25 C on, the Oracle's mean is below FS's in every cell.
   - At 1.5 C its SLO attainment is 2.7-4.4 points above FS's (Section 64: 2.9-5.3).
4. **Mid-length requests** (`slo_by_length.py pois_L1.5cW`, the six cells; misses and mean latency per range of output blocks):

   | blocks | FS | LO | the Oracle |
   |---|---|---|---|
   | 8-15: misses | 3-11% | at most 1% | none |
   | 16-31: misses | 9-28% | 0-21% | 2-24% |
   | 32-64: mean latency | 79.7-126.6 s | 127.7-179.3 s | 103.5-136.6 s |

   FS still misses more of the mid-length requests and gives the longest ones the lowest mean of the three, so the finding stands. On one B200, chat, FS's misses are 11% (8-15 blocks, 32.6 s) and 16% (16-31 blocks, 60.7 s), against Section 64's 13% and 17%.
5. **The tail.**
   - FCFS has the lowest P90 at 1.5-2.0 C and W1 on chat, and at 1.5-2.0 C, W2 and W1 on reasoning, on both deployments, as before.
   - On mixed it has the lowest P90 only at 1.75 C on one B200 and at 2.0 C on DP 2. Section 64 also had 1.0 C and 1.75 C on DP 2.
6. **MLFQ.** Its findings stand. That includes its P90, the highest of all arms except DWS from 1.25 C up, with the exception of DP 2 chat at 2.0 C, where LO's is higher.
7. **DWS** still has the highest mean and the highest P90 in all 54 cells, and its SLO attainment is below FS's in all 54. At 0.9 C its mean is 5.46-9.73x FS's (Section 64: 4.89-8.91x).

**The spread between runs (both models).**
- **At light load the means follow the server, not the order.**
  - The new FS and Oracle runs of a cell share every setting but the ranking, and both serve the shortest requests first. These are one canvas on Diffusion-Gemma (677-1,510 requests a cell) and 1-3 blocks on Nemotron (44-568).
  - On Diffusion-Gemma at 0.9-1.1 C, the Oracle's mean over FS's is within 0.03 of the same ratio for the shortest requests alone. Over these 18 cells that ratio is 0.84-1.19, and the two correlate at 0.99-1.00 at each load.
  - On Nemotron the same holds at 0.9-1.0 C: within 0.03, at 0.89-1.17 for the shortest requests, with correlations 0.99 and 0.91 over the six cells. It no longer holds at 1.1 C, where the order already matters.
  - 25 of the 29 cells where the Oracle's mean is not below FS's lie there (14 on Diffusion-Gemma, 11 on Nemotron). They measure the servers' speed, and they do not show FS beating the Oracle. Of the other four, three are within 0.3% (Diffusion-Gemma at 1.25 C, Nemotron's DP 2 mixed at 1.1 C), and one is at 1.05x (Nemotron's one-B200 reasoning at 1.1 C).
- **How large the spread is: Nemotron's one-B200 reasoning.**
  - At 0.9 C, take the 43 requests of 1-3 blocks in all four runs. Their mean is 1.41 s for the new FS and 1.59 s for the new Oracle, against 1.15 s and 1.29 s in Section 64's runs.
  - All 1,200 requests are the same in the four runs, and their outputs total the same within 0.5%.
  - So this cell's 1-14% loss for FS is not T 4's.
- **At saturation** (Poisson 2.0 C; output tokens over the span from the first arrival to the last completion):
  - The new FS serves 2.1-6.8% more than the old on Diffusion-Gemma. That is the plan length's gain.
  - On Nemotron it serves −1.0% to +3.4% more, against the 1-4% that T 4 gained on one server.
  - The new Oracle serves −0.2% to +5.2% more than the old on Diffusion-Gemma, and −3.0% to +2.2% on Nemotron.
- **The paired jobs of Section 67.5 remain the measure of the plan length.** These runs give the comparison tables.

**Conclusion.**
- **The deployable baselines.** FS's final B200 setting (T 4, 8 while requests wait, no moves) keeps every statement of Sections 62.10 and 64 against FCFS, MLFQ, DWS and SGLang. On Diffusion-Gemma the margins are larger.
- **LO on Diffusion-Gemma.** LO no longer draws level with FS on the mean anywhere: its mean is at least FS's in every cell. It keeps an SLO lead of 0.6-2.2 points on DP 2 chat at 2.0 C and on BurstGPT.
- **LO on Nemotron.** LO still leads FS on the SLO, by 3.4-4.7 points at 1.5 C. The cause is Section 64's finding 4, which holds.
- **The Oracle** has a lower mean than FS at every load from 1.5 C on Diffusion-Gemma and from 1.25 C on Nemotron. Below that, the spread between runs decides.
- **The 1.5 C tables in `result.md`** now take the new FS and Oracle.
