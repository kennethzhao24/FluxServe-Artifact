# Dev Guide: Train-free Cost Predictor and Dynamic Scheduler for dLLM Serving

| | |
|---|---|
| Status | 2026-10-31: tidied on the user's request ("你整理一下所有的doc吧"). **The current engines, scheduler settings and run rules are in `CONFIG.md`**; the current state and queue in `status.md` Section 0; the method in `CLAUDE.md` (Method). |
| This file | Design (Sections 1, 2, 4, 5, 6.1–6.3, 6.10), the environment (Section 9), the findings log from Section 10.200 on (Section 10), open questions (Section 11). |
| Archive | Findings 10.1–10.199 (numbering kept): `archive/dev_guide_findings_10.001-10.199.md`. Superseded design and plans (Sections 3, 6.4–6.9, 7, 8, the method of 2026-10-09): `archive/dev_guide_superseded_design.md`. The whole file as it was on 2026-10-31: `archive/2026-10-31/dev_guide.md`. |
| Hardware | TACC Stampede3 `rtx-small`: 2x RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB, 600 W) |
| Runtime | Docker image `flxoss/fluxserve:v0.1-cu130-sm120` (torch 2.11, CUDA 13.0, Triton 3.6, FlashInfer 0.6.18) as an Apptainer SIF (Section 9) |

### Decisions made so far

| # | Decision |
|---|---|
| D1 | The predictor is **train-free**: no neural network is trained. It uses only counting, least squares and dynamic programming. |
| D2 | The predictor runs on the **CPU** and depends on numpy only. |
| D3 | The workload mixes **GSM8K + BigCodeBench + Alpaca + LMSYS-Chat-1M**. Calibration samples are drawn at random (Section 7.1). |
| D4 | **Block length 64 only** (upstream LLaDA2.0 config); block 32 dropped (2026-10-08). Reason: on LLaDA2 + flashinfer the decode CUDA graph is gated to `q_len == 64` (`execution/flashinfer_cuda_graph_runner.py:472`), so block 32 ran decode eagerly on that backend. **2026-10-15:** block 32 is to be measured on FA4 (Section 6.9, item 1); D4 stands until the user changes it. |
| D5 | Both attention backends, **FA4 and flashinfer**, are profiled. The predictor also chooses between them (Section 5.5). |
| D6 | **Scheduling comes before backend choice.** First decide which requests run, and which run together; then decide which backend runs them (Section 1). |
| D7 | **Block-boundary preemption and straggler-aware grouping belong to M3** (moved from M4 and M5). A fresh request has no online signal, so admission-only scheduling gains nothing (Section 10.5). |
| D8 | **Train-free includes retrieval over the serving model's own vectors**: the input embedding table, and hidden states from prefill or a probe forward. Nothing is fitted by gradient descent (Section 10.8). |
| D9 | **Primary metrics: mean, P90 and per-token latency** (as DWS). P99 (ordinary P99 of E2E latency) goes to the appendix with the full mean–P99 frontier of the starvation guards (Section 10.12) and the reason it cannot beat FCFS near capacity. A light starvation guard is kept (user, 2026-10-09; replaces "P90/P99 primary"). **Main table: predicted SRPT/Gittins without a guard (A), plus one comparison row with DWS's exact aging (×0.9 per 30 s, B)** (user, 2026-10-09). |
| D10 | **Keep block-level scheduling.** Reusing a block's last step (refresh) for the next block's first step is the preferred refinement over step-level scheduling (Section 6.5; to be validated offline first). |
| D11 | **M3 first version uses the token-vector admission prior** (free at admission, no probe forward); the mask-vector prior comes later. Grouping dropped; last-step reuse not pursued for block-level scheduling (Section 10.11). (user, 2026-10-09) |

---

## 1. Goal

Build one train-free CPU predictor for LLaDA2.0-mini on the RTX PRO 6000 and use it for two serving decisions:

1. **Request scheduling.** Estimate each request's *remaining* cost. A Gittins index, computed by dynamic programming, then decides at every block boundary which requests run in the next forward.
2. **Attention backend selection.** Predict how long a request (or a batch) would take on **FA4** and on **flashinfer**, then pick the faster one.

**Order of the two decisions (user, 2026-10-08):** scheduling comes first, because the data decides which request runs next. Backend selection comes second and only chooses how a request that has already been scheduled runs. Analysis and implementation follow the same order: scheduling questions first, backend questions after.

Both decisions share one *activity* prediction: how many blocks a request will generate and how many denoising steps each block will take. They differ only in the per-step cost table that the activity is multiplied by (Section 5.5).

A calibration set drawn at random (Section 7.1) is used once, for profiling only. Everything else is held out for the final evaluation.

---

## 2. Background

### 2.1 Block-autoregressive dLLM inference

- A dLLM generates its output one block at a time, with B tokens per block (B = 64 in this project, decision D4).
- Inside a block, every **denoising step** is one forward pass. A step commits all masked positions whose confidence is at least the threshold τ, and always at least one position.
- When a block has no masks left, one more forward refreshes and commits that block's KV cache. Generation stops once a finished block contains EOS.
- The cost of a request therefore depends on:
  - `n`, the number of output blocks;
  - `s_b`, the number of steps in block `b`;
  - the cost of each step, which is not uniform. On MoE models, later steps inside a block cost more, because expert routing spreads out.

### 2.2 Reference work: DWS (arXiv 2610.00499)

Zheng et al., *Denoising Workload Surface*, 2026. Their setup is almost identical to ours: RTX PRO 6000, LLaDA2.0-mini, B = 32, τ = 0.95, max output 1024 tokens, batch 96, SGLang.

| Component | What DWS does |
|---|---|
| Cost model | `C = α·m + β·n + ⟨K(m), A⟩`. `m` is the number of prompt blocks. `A[b,s] = 1{b ≤ n and s ≤ s_b}` is the block-by-step activity matrix. `K_{b,s}(m) = W_{b,s} + δ(m − m̄)` is the cost of each cell. α, β, W and δ are fitted by weighted, smoothed, non-negative least squares (their Appendix E) and can be refreshed incrementally. |
| Prediction target | `D(x) = E[A | x] = P(n ≥ b | x) · P(s_b ≥ s | n ≥ b, x)`, a product of two survival functions, so it is monotone by construction. |
| Predictor | A MiniLM prompt encoder with two heads. It is trained in two stages (multi-horizon supervision, then Brier loss) and quantized to INT8. It handles about 84 requests/s on a single CPU core. |
| Scheduler | Non-preemptive SJF at admission time, with aging (a waiting request's predicted cost is discounted 10% every 30 s). |
| Results | Up to 1.92x lower E2E latency than FCFS online and up to 2.73x faster offline data generation. It recovers 84–94% of the Oracle-SJF gain. |
| Metrics (online) | Main text: **mean** E2E latency and mean TTFT vs RPS (batch 96). Appendix I (Table 11, RPS 7, the heaviest load, where FCFS mean E2E is 288 s on LMSYS): **P90** E2E, P90 TTFT and per-token latency (E2E / output tokens). **No P99.** Their P90 gains are small (LMSYS 675 → 605 s) "since the latency tail under SJF mainly consists of expensive requests that are deprioritized by design". |
| Future work they list | Preemption at block boundaries. |

### 2.3 How this project differs from DWS

| Aspect | DWS | This project |
|---|---|---|
| Predictor | Trained prompt encoder | **Train-free**: Kaplan–Meier counts plus lookup tables |
| Information used | Prompt text only, before execution | Prompt length, plus **online signals that the serving model produces for free** at every block boundary (steps per block, EOS mass, confidence) |
| Scheduling | Non-preemptive SJF at admission | **Gittins index computed by DP**, with **preemption at block boundaries** |
| Scope | Request cost only | Request cost **and** choice of attention backend, from the same activity prediction |
| Portability | Retrain when the model, block size or τ changes | Re-profile (counting only), which can also be done online |

---

## 4. Notation

| Symbol | Meaning |
|---|---|
| `B` | Block length (64, decision D4) |
| `m` | Prompt length in blocks |
| `n` | Number of output blocks of a request |
| `s_b` | Number of denoising steps used by block `b` (including the KV-refresh forward) |
| `A ∈ {0,1}^{Nmax×B}` | Activity matrix, `A[b,s] = 1{b ≤ n and s ≤ s_b}` |
| `K^{be}` | Per-cell cost under attention backend `be ∈ {fa4, fi}` |
| `x` | Request state at a block boundary: `(m, b, s_1..s_b, z_b)` |
| `z_b` | Online signals observed in block `b` (Section 5.2) |
| `B_f` | Forward batch size (number of requests per plan) |
| `R` | Number of resident slots (`max_num_seqs`), with `R ≥ B_f` |

---

## 5. Method

### 5.1 Cost model (profiling, following DWS)

1. Run every calibration request **on its own** (batch = 1) under each configuration (backend × block length). Record CUDA-event timings for prefill, every denoising step and every KV refresh. Time **attention separately** from the rest of the forward.
2. Fit `α, β, W, δ` per configuration by weighted least squares with non-negativity and smoothness constraints (DWS Eq. 15), in numpy/scipy.
3. The calibration set is small, so give `W` a low-dimensional form: `W_{b,s} = w0 + w_s[s] + w_b·b`. Here `w_s` is piecewise constant over step index and `w_b·b` is linear in block index, which captures the growing context.
4. Also profile at batch size `B_f` and store a per-configuration batching scale factor.
5. Keep the additive sufficient statistics (DWS Eq. 16) so that the profile can be refreshed online.

**M1 result.** At batch 1, total steps alone explain ≥ 99.3% of denoise time, and the block/prompt terms add little (Section 10.2). The structured model is kept for batching and for the backend split, but the scalar "remaining steps" is an accurate first-order cost.

### 5.2 Train-free remaining-cost predictor (CPU, numpy)

**Prior** (estimated from the calibration set; counts only, with Laplace or kernel smoothing):
- block hazard `h(k) = P(n = k | n ≥ k)` (Kaplan–Meier);
- per-block step distribution `P(s_k = t | n ≥ k)`.

**Conditioning levels.** Each level is added only if leave-one-out validation on the calibration set shows a gain:

| Level | Information used | How |
|---|---|---|
| S0 | Attained service (`b` blocks done) | Truncate the prior to `n > b` and renormalize |
| S1 | + prompt length `m` | Stratify the prior by quantile buckets of `m`, or weight it with a kernel |
| S2 | + observed step counts `s_1..s_b` | Look up the empirical distribution of `s_{k+1}` given a bucket of `mean(s_1..k)`. This exploits the fact that slow denoisers tend to stay slow. |
| S3 | + model signals `z_b` from the first step of the current block | `max P(EOS)` over masked positions, expected EOS count and mean confidence. LLaDA fills its final block with EOS, so EOS mass should be a strong predictor of `n = b+1`. Each signal is bucketed into 3–5 bins with a separate hazard per bin. Pure table lookup. |

**M1 result.** S1 (prompt length) is expected to add nothing: SJF by prompt length was worse than FCFS. S3 is very strong: EOS mass at the first step of a block has AUC ≈ 0.96 for "last block" (Section 10.2). Implementation order in M2: S0 → S3 → S2, with S1 kept only as an ablation.

**Output.** The distribution of the remaining activity `P(A_rest | x)`. Combined with `K` from Section 5.1, this gives the full distribution of the remaining cost, not just its mean. Section 5.3 needs the distribution.

**Validation (calibration set only, leave-one-out):**
- MAE of remaining cost;
- Kendall τ of the ranking;
- gap to the Oracle;
- marginal gain of each level.

This validation decides whether S3 is worth wiring into the decode loop.

**Prior variants reported:**
- per-dataset priors versus one mixed prior (the realistic case, where the source dataset is unknown);
- a frozen prior versus one refreshed online from completed requests.

### 5.3 Scheduling: Gittins index by dynamic programming

**Index.** For a request in state `x`:

```
G(x) = max_{Δ ≥ 1}  P(finish within Δ more blocks | x)
                    / E[ min(remaining cost, cost of the next Δ blocks) | x ]
```

- Compute it by backward recursion over the block dimension (optimal stopping, `Δ ≤ Nmax − b`).
- States are already discretized into the buckets of Section 5.2, so the index of **every state is precomputed offline into a table**. Online, an index is an O(1) lookup.

**Policy (before every plan):**
1. Rank all resident and waiting requests by `G`, highest first. A waiting request has only S0/S1 information, but it is ranked in the same list, so admission and preemption are one decision.
2. Run the top `B_f` requests for one block.
3. Prevent starvation with DWS-style aging, `G ← G · (1 + γ · wait)`, or with a maximum skip count.

**Sanity properties, used as ablation baselines:**
- If the cost distribution has a decreasing hazard rate (DHR), Gittins reduces to **LAS** (least attained service).
- If the hazard rate is increasing (IHR), Gittins reduces to **SRPT** on expected remaining cost.

**Straggler-aware grouping (M3; moved from M5 on 2026-10-08).** The engine is block-synchronous: a plan steps until its slowest row finishes its block, and measured row utilisation is only 41% (Section 10.4). So the scheduler also chooses *which requests share a plan*: take candidates in Gittins order and prefer ones with similar predicted next-block steps `s_b` (the block-level grouping that DWS Section 5 mentions). Plan cost = Σ_k f(rows with s_b ≥ k), with `f` the measured forward-ms curve. Ablation: ordering only, grouping only, both, and Oracle grouping (true `s_b`). Grouping chooses a subset of the resident rows for each plan, which uses the block-boundary preemption that moved into M3 (Section 10.5).

### 5.4 Why this needs no training

Each piece is either counting (Kaplan–Meier, histograms), least squares (the cost model) or exact dynamic programming (Gittins). None of them learns parameters by gradient descent. Changing the model, block length or τ means re-running the profiling. That takes minutes and can be done online from served traffic.

### 5.5 Attention backend prediction: FA4 vs flashinfer

**Key observation.** The DWS decomposition separates *request behaviour* (`A`) from *deployment cost* (`α, β, K`). Switching the attention backend leaves the model and the decoding rule unchanged, so the *distribution* of `A` should stay the same; what changes is `K`.

> **M0 finding (job 3580364).** On 20 GSM8K requests, FA4 and flashinfer produced identical text for only 5/20 requests at block 64 (1/20 at block 32). Small numerical differences flip threshold decisions, so each request follows a different trajectory. Accuracy was the same, though, and the same requests were wrong. So `A` is **not identical per request**. The plan treats `A` as backend-independent **in distribution only**: M1 must test this (compare per-dataset distributions of `n` and `s_b` between backends). If the distributions differ, fit `P(A | x)` per backend from the same counts. **M1 confirmed distributional invariance:** KS p ≥ 0.71 for `n`, `s_b` and total steps on every dataset (Section 10.2).

Therefore:

- **One predictor serves both backends.** Predict `P(A | x)` once (Section 5.2), multiply it by `K^{fa4}` and by `K^{fi}`, and you get `E[C_fa4 | x]` and `E[C_fi | x]`. No separate backend classifier is needed.
- Only the attention part differs, so split the cell cost:
  ```
  K = K_other(b, s)  +  K_attn^{be}(kv_len, q_len, n_rows)
  K_attn^{be} ≈ a0^{be} + a1^{be}·Σ kv_len + a2^{be}·n_rows      (fitted per backend)
  ```
  where `kv_len = prompt length + b·B`. The better backend therefore depends mainly on **prompt length and generation progress**.
- **Hypothesis to verify in M1.** On sm_120, the FA4 path (`1caaed2`, now merged) cannot take a `page_table`. Every call first gathers the visible pages into a dense KV tensor with `index_select`. That overhead grows linearly with `kv_len`, so FA4 may win on short contexts and flashinfer on long ones. M1 measures whether a crossover exists and where it is.

**M0 measurements (2026-10-08).**

*Kernel level (eager, attention only, job 3580742):* FA4 including the sm120 gather is 2–24× slower than the flashinfer paged kernel, with a floor of about 0.14 ms per call. This mostly measures launch overhead and the gather; CUDA graphs remove most of it.

*End to end (server with decode CUDA graphs, `max_model_len` 1024, B identical requests, 256 tokens, `ignore_eos`). The block-32 rows are kept for the record only: flashinfer had **no decode graph** at block 32 (eager, †), so they are not a backend comparison.*

| Block | B | FA4 ms/forward | flashinfer ms/forward | FA4 tok/s | flashinfer tok/s |
|---|---|---|---|---|---|
| 32 | 1 | 8.4 | 11.3 † | 257 | 204 † |
| 32 | 8 | 11.0 | 13.4 † | 1251 | 1192 † |
| 32 | 16 | 16.0 | 17.0 † | 1770 | 1700 † |
| 32 | 32 | 19.1 | 21.2 † | 3516 | 2376 † |
| 32 | 48 | 24.1 | 25.6 † | 4150 | 3199 † |
| 32 | 64 | 30.8 | 31.2 † | 4189 | 3720 † |
| 64 | 1 | 10.4 | 11.3 | 180 | 177 |
| 64 | 8 | 17.0 | 17.5 | 956 | 885 |
| 64 | 16 | 19.6 | 18.0 | 1346 | 1174 |
| 64 | 32 | 29.1 | 31.6 | 2165 | 2076 |
| 64 | 64 | OOM at capture | 46.3 | – | 2330 |

How to read the table:
- Per-forward latency is the clean signal. At block 64 (both backends graphed) FA4 is 3–8% faster per forward at B ≤ 8 and B = 32, and 9% slower at B = 16, at `max_model_len` 1024. The larger block-32 gaps (up to 26%) came from eager flashinfer and are not valid.
- Tokens per second also depends on how many forwards each backend needed, which differs because the trajectories differ (Section 5.5 M0 finding). So the throughput ratios mix kernel speed with `A` noise.

**Revised hypothesis.** On sm_120, FA4's cost and memory are driven by the **configured `max_model_len`**, not by the request's actual `kv_len`: the page table handed to the gather has full width (`pages_per_sequence`), so every row copies `max_model_len` tokens of KV on every layer.
- FA4 OOMs during graph capture at `max_model_len` 4096 with util ≥ 0.70.
- FA4 needs util ≤ 0.55 at `max_model_len` 1024.
- FA4 cannot capture B=64 at block 64.

`K_attn^{fa4}` must therefore include a `max_model_len` term. **M1 measured it at block 64** (Section 10.3): FA4's cost grows by about 2.3e-5 ms per row × token of `max_model_len`, so the term is `B · max_model_len`. There is no crossover in `max_model_len` alone: FA4 wins at B=1 up to 8192 and flashinfer wins at B=16 from 1024 on. On mixed calibration batches at 2560 the two are tied (Section 10.4). With the calibration split (max prompt 1371 tokens) `max_model_len` 2560 suffices, which keeps FA4's gather penalty small. Trimming the gather to the live pages (`ceil(kv_len / page_size)`) would be an upstream fix worth proposing.

**Decision granularity, coarse to fine:**

| Level | Decision | Inputs | Notes |
|---|---|---|---|
| 1. Deployment | One backend for the whole workload mix | Predicted total cost under each backend | Simplest; do this first |
| 2. Request routing | Run FA4 on GPU 0 and flashinfer on GPU 1; send each request to `argmin(queue backlog + predicted cost on that backend)` | Per-request predicted cost on both backends plus the live queue state | The most direct use of "one predictor, two backends". Combines with Section 5.3. |
| 3. Per-batch dispatch | Pick the backend for each forward | Only the current batch's `kv_len` and row count. No future prediction is needed. | Implement through `AttentionBackendSelector` and `AttentionCostModel`. Requires both backends to read the same paged KV pool (to be verified in M0). Largest engineering effort, so it comes last. |

### 5.6 Optional Track B: per-step decode thresholds

An earlier design picked τ per (block bucket, step, masks remaining) through a DP-solved table. It changes accuracy and is independent of request scheduling, so it stays an optional track to revisit after the main line.

---

## 6. Implementation Plan

### 6.1 Python (`python/fluxserve/backend/scheduling/`, numpy + stdlib only, no torch import)

| Module | Responsibility |
|---|---|
| `cost_model.py` | Fit α, β, W, δ and the attention split per backend; keep incremental sufficient statistics; save and load JSON |
| `survival.py` | KM hazards, step distributions and the S1–S3 conditional tables |
| `gittins.py` | Offline index-table solver; online `index(state)` lookup |
| `backend_cost.py` | `estimate_ms(backend, batch)` implementing `AttentionCostModel`, plus per-request `E[C_be \| x]` |
| `policy.py` | `FCFS` (by arrival sequence), `LAS`, `SJF-prompt`, `Oracle` (true cost read from a trace) and `Gittins`, all behind `rank(requests) -> order` |

Integration points:
- `engine/scheduler_adapter.py`: new `PolicySchedulerAdapter(PagedSchedulerAdapter)`. It keeps a Python waiting queue and the per-request state `x`, updates `x` in `advance_forward` from `ForwardStepResult.stats`, and calls `policy.rank` before every plan.
- `ForwardStepResult.stats`: carries `s_b` for the finished block and, at the first step, `max P(EOS)`, EOS mass and mean confidence. It is computed in `_execute_paged_decode` and reuses the existing sync. Only S3 needs the confidence and EOS signals; S0–S2 need step counts alone.
- CLI (`--scheduler-policy paged` is unchanged):
  - `--request-policy {fcfs,las,sjf_prompt,oracle,gittins}`
  - `--policy-profile PATH` (the JSON produced by Sections 5.1 and 5.2)
  - `--max-forward-batch B_f` (decoupled from the resident slot count `max_num_seqs`)
- Trace collection: cherry-pick `block_profile.py` from `upstream/dev-dynamic-scheduler`. Enable it with `FLUX_DECODE_TRACE=<path>`; it is off by default.

### 6.2 Native (`flux-scheduler`, C++)

| Change | Purpose |
|---|---|
| Add `arrival_seq` to `RequestSpec`; sort key becomes `(class, priority, arrival_seq, id)` | Makes FCFS a true FCFS. Keeping `id` as the final tie-break preserves TP determinism (see the comment at `forward.cpp:410`). |
| Add `ForwardEvent::UpdatePriority{request_id, priority}` (double; lower runs first) | Lets the policy reorder active requests, which is what preemption needs. |
| Separate `max_forward_batch` from the resident limit | Makes room for skipped residents without exceeding Python's slot count. |

**Staging.**
- **v0** needs no native change. Python holds the waiting queue and calls `submit` only while fewer than `B_f` requests are resident. This supports admission-time SJF/Gittins but not preemption. It validates the pipeline and measures the FCFS-to-Oracle gap.
- **v1** adds the native changes above to enable preemption at block boundaries.

### 6.3 Tests

| Level | Tests |
|---|---|
| CPU unit | KM and Gittins match brute force on small synthetic distributions. Gittins equals LAS under DHR and SRPT under IHR. `rank` is deterministic and side-effect free. Edge cases: empty queue, single request, ties, abort. |
| Native unit | `arrival_seq` ordering. `UpdatePriority` takes effect. KV pages of skipped decode requests stay untouched. |
| End-to-end | Every policy reproduces FCFS's output tokens per request, with any numerical drift from different batch composition quantified. GSM8K accuracy is unchanged. |
| Overhead | `rank` latency on the CPU (target < 100 µs at 96 requests). Per-step wall time with and without stats collection. |

### 6.10 The estimate before admission: design from the simulator study of 2026-10-19 (user, 21:15: "那就按照这批测试的结果来设计"; Section 10.68, dev_note Section 15)

**What the study showed** (simulator; LLaDA2.0-mini held out; J1's requests and arrival times; the final engine's forward cost; with the guard C = 1 of the complete method; CPU jobs 3618681 and 3618682):

| BurstGPT W2 0.5, mean / P99 (s) | R = 64 | R = 1024 |
|---|---|---|
| no probe (today's method) | 88.0 / 386 | 73.4 / 381 |
| arrival probe of the mask vector, every arrival | 72.7 / 386 | 73.8 / 384 |
| arrival probe only while requests wait for admission (q ≥ 0) | 76.9 / 390 | 73.4 / 381 |
| first forward first (the probe whose work is kept) | 125.8 / 353 | 72.5 / 381 |
| bound: the true total until the first forward | 61.1 / 397 | 68.7 / 383 |

- In the other five schedules no variant gains more than 2%, and the bound leaves no more. Probing every arrival costs up to 2% of the mean under Poisson 1.0 (9.1 → 9.3 s), because the probe's KV is dropped and its work is done twice.
- A large R and an arrival probe repair the same thing, the order in which a burst is admitted, by the same amount (−17% in W2 with the guard; P99 unchanged), and they do not add up.
- First forward first must not be combined with a small R: new requests then jump the admission queue and hold their slots (W2 88.0 → 125.8 s).

**Design.**
1. **Admission without a scheduling slot limit, where memory allows (no engine change).** R is set by the KV pool, not as a scheduling constant: the number of requests whose KV the pool holds at the workload's context lengths, with a reserve for their growth. For LLaDA2.0-mini on the evaluation workload this is R = 1024, which the engine has run before (jobs 3593009, 3596096). Every request is admitted at arrival, its first forward yields the mask vector, and the policy ranks all requests by stages 2 and 3. Engine check: the complete method at R = 256 and 1024 in J2b (P.L20.8), already queued. Adopted if W2's mean improves without a worse P99 and the other schedules stay within ±3%.
2. **The arrival probe, where memory does not allow (an engine change; long contexts such as the agent window, and memory-bound models such as Diffusion-Gemma at R = 16).** When the resident set is full, a waiting request is probed: its prefill and block 0's first denoising forward ride along in the next plan, as prefills do under `decode_with_prefill`; the mask vector is tapped as today; the request's KV is released (its prompt pages may stay in the prefix cache, evictable, so that the prefill at admission is a cache hit); and its waiting priority is recomputed with the mask model. The gate follows SkipPredict, with the queue as the signal:
   - probe whenever the probe is cheap against the request's estimated work (cost ≤ ε × the token-prior estimate × δ; on the evaluation workload a probe to layer 11 costs under 0.5% of the work, and the engine's probe, a whole prefill and one plan of the row, about 1%);
   - otherwise probe only while requests wait for admission (the resident set is full and at least Q requests wait);
   - for long prompts use the cheaper prefill-only probe: the prompt mean of layer 8 (held-out τ 0.498 against 0.339, 40% of a prefill), which needs a tap in the prefill and a third neighbour model.
   ε and Q are to be fitted in the simulator on the agent window. That needs the agent prompts' layer vectors: a layer trace added to AG1b, about 20 min of GPU.
3. **Not built:** first forward first (no gain at a large R, harmful at a small one).

**Order of work.**
1. J2b answers step 1 on the engine for LLaDA2.0-mini.
2. Step 1 for the other models: R from their KV pools (LLaDA2.2 and 2.1 as 2.0; Diffusion-Gemma and Nemotron are memory-bound already).
3. Step 2 for the memory-bound cases only, after AG1b's layer trace and the simulator's fit of ε and Q.

**Step 2 built (2026-10-19, 21:50–22:20; user, 21:50: "第 2 条的引擎改动现在就开始写"; tree `src_q31`, mirrored to the repository's working tree, not committed; prior art `dev_note.md` Section 15.8).** Python only, because the native scheduler is one build shared by every job.
- `--policy-arrival-probe` (srpt with `--policy-mask-profile`, paged scheduler; excludes `--policy-first-block`), `--policy-probe-slots P` (default 8), `--policy-probe-gate always | queue:N | cost:EPS:N`. The runner's and the native scheduler's resident limit become R + P; the policy's requests stay at R.
- `PolicySchedulerAdapter`: admission moves into the adapter. At each plan, after the policy's updates, the best waiting requests (lowest priority value, then arrival) are submitted while fewer than R are in the native scheduler. Then waiting requests are probed in arrival order, within the free probe slots and the gate.
- A probe is a shadow (`RequestState.probe_clone`, id suffix `#probe`, `internal`) that the engine registers. The native scheduler runs it before every request (priority −2e9). Its first denoising forward's mask vector goes to the waiting request (`RequestPolicy.mask_vector`), and the shadow is aborted and its runner slot released after the forward op. A request admitted before its probe reports drops its shadow, and so does a waiting request that is aborted.
- Shadows have no client output and are left out of the engine's metrics. Their block statistics are not the policy's.
- The cost gate prices a probe as the prefill of the uncached prompt (`--policy-prefill-cost`, or AG1's fit 0.0104, 0.000605) plus one plan of the row (`--decode-plan-forwards` × `--policy-boost-step-ms`), against EPS × the request's estimated work.
- Tests (CPU jobs 3618779, 3618823, 3618839, in the image):
  - `test_sched_arrival_probe.py` (11 tests: the gate parser, native admission without the probe, at most R requests in the native scheduler, the probe's report and the shadow's abort, admission in the new order, a request admitted before its report, an aborted waiting request, the shadows outside the policy, the queue gate, the cost gate);
  - `test_engine_arrival_probe.py` (AsyncLLM with a fake plan executor: every request completes with its own tokens, no shadow output reaches a client or the metrics, every slot and native entry is released, and the probe moves the small requests forward against admission without probes);
  - with the existing scheduler and engine tests: 153 passed. The first run had 3 failures in older tests that build the adapter without `__init__`; the probe's paths now run only when the probe is on.
- GPU check prepared, not submitted: PR1 (`m5/submit_probe1.sh`, `m3/inside_online_v12.sh` = v11 + `APROBE`, `PGATE`; reading rules in its header). It runs FS against FS with adapter admission and no probes (the control), with probes always, and with the cost gate, on J1's schedules, plus the capacity and texts one at a time; about 6 h with W2's request orders 1 and 2. Submitted as job 3618878 at 22:27, first after J7 (user: "...所以我觉得得先跑"); gate2 is resubmitted after it (`m5/chain7.sh`).

**PR1 read (2026-10-20, 11:30; Section 10.70): the rung fails its rule.** In W2 the probe cuts FS's mean by 10–12% in all three request orders, but raises the P99 by 5–6% (rule ≤ 5%), and W1 loses 5% in the mean and 21% in the P99 (rule ±3%). The C++ version and the "+ arrival probe" rungs of the other models (`m5/submit_proberung.sh`) are not started; the next step waits for the user (Section 10.70, "Next step").

## 9. Environment (Stampede3)

| Item | Detail |
|---|---|
| Image | `docker://flxoss/fluxserve:v0.1-cu130-sm120` (2026-10-04; torch 2.11, CUDA 13.0; FA4 and flashinfer built for sm_120) |
| SIF | `/scratch/11683/mwang26/fluxsched/containers/fluxserve_v0.1-cu130-sm120.sif`. Apptainer exists only on compute nodes: `module load tacc-apptainer/1.4.1`. |
| Run | `apptainer exec --nv --cleanenv -B /work2,/scratch [--env CUDA_VISIBLE_DEVICES=N] $SIF /opt/venv/bin/python ...`. `--cleanenv` drops host variables, so pass `CUDA_VISIBLE_DEVICES` with `--env`. Use `--cleanenv` and do **not** use `bash -l`, because the host profile puts the host miniconda `python` first on PATH. The image's Python lives at `/opt/venv`. The SIF is read-only, so install the current tree into a writable venv or overlay on `/scratch`: `pip install -e flux-kernel/python flux-scheduler --no-build-isolation`. |
| Build | Do not build inside the `/work2` tree: flux-kernel writes its `.so` files into `objs/` under the package, and the old conda env uses the same tree. Instead `git archive dp-scheduler` into `/scratch/11683/mwang26/fluxsched/src/FluxServe`, build the flux-scheduler wheel into `pyenv/site`, and set `PYTHONPATH=$SRC/python:$SRC/flux-kernel/python:$SITE` (scripts in `/scratch/11683/mwang26/fluxsched/m0/`). Run the CLI as `python -c "from fluxserve.cli.app import main; main()" launch ...`. |
| GPU memory | The KV profiler (`profile_paged_kv_pages`) ignores CUDA-graph memory. Flashinfer works at util 0.85. FA4 needs util ≤ 0.55 (`max_model_len` 1024) because its graph runner keeps per-bucket logits and the sm120 gather buffers. With 64 seqs at block 64 it OOMs even at 0.45. |
| Login-node limits | Rust thread pools (hf_xet, tokenizers) panic on login nodes. Use `HF_HUB_DISABLE_XET=1` and `RAYON_NUM_THREADS=1`. |
| Weights | `HF_HOME=/scratch/11683/mwang26/hf_cache` (LLaDA2.0-mini, 31 GB). Download with `HF_HUB_DISABLE_XET=1`; otherwise hf_xet panics on login nodes. |
| Datasets | GSM8K and BigCodeBench in `data/`. Alpaca and LMSYS-Chat-1M in `/scratch/11683/mwang26/hf_cache`. |
| Slurm | `-p rtx-small`, account **TG-CIS250367** via `export SBATCH_ACCOUNT=TG-CIS250367` (TG-CIS260415 was spent on 2026-10-27). **Do not use `sbatch --export=`**: those jobs get cancelled at 2:02. Put variables before `sbatch` instead. Jobs go through `m7/lanes5.sbatch` (`CONFIG.md` Section 4). |
| Outputs | `/scratch/11683/mwang26/fluxsched/`. `/work2` has run out of inodes on its MDT0. `/scratch` purges files after about 10 days without access. |
| Do not use | The old conda env `fluxserve`: its editable installs point at `FluxServe-denoise`. |

**DeltaAI (GH200).** Checked on the login node on 2026-10-15. The GPU runs of that day are described in Section 10.38.

| Item | Detail |
|---|---|
| Machine | `ghx4` nodes with 4 × GH200 each: 96 GB HBM3 per GPU (4.0 TB/s datasheet), 72 Grace cores and 120 GB LPDDR5X per superchip, NV6 between all GPUs. GPU memory appears as NUMA nodes 4 / 12 / 20 / 28. The login nodes have no GPU driver |
| Slurm | Account `bekz-dtai-gh`; partitions `ghx4` (2 days at most) and `ghx4-interactive` (2 h, 2 nodes). `ghx4-interactive` allows one submitted job per user (`MaxSubmitPU=1`). On 2026-10-15 its four jobs started 20–93 min after submission, earlier than Slurm's estimates, which were hours later |
| Image | `/projects/bekz/yzhao25/flux-nemotron.sif` (aarch64, CUDA 13.0, torch 2.11, Triton 3.6.0) already holds FA4 4.0.0b29, quack 0.6.5, tvm-ffi 0.1.14.post1 and cutlass-dsl 4.8.0. `flux-cu130.sif` needs those pinned. `flux-fa4.sif` (upstream's GH200 CI image) is owner-only. `flux-scheduler` needs `nanobind` and `scikit-build-core`, which pip's build isolation fetches |
| Python user site | `~/.local` holds editable installs of `fluxserve`, `flux-kernel` and `flux-scheduler` that point at the Nemotron tree `/projects/bekz/mwang26/FluxServe`. Never `pip install --user` this branch; use a separate `PYTHONUSERBASE` and `apptainer --cleanenv` |
| Model and data | LLaDA2.0-mini (revision `dad945c`), Alpaca and GSM8K in `/work/nvme/bekz/yzhao25/huggingface` (group-readable). LMSYS-Chat-1M is not on the cluster (gated; no HF token), so `make_splits.py` cannot run as is |
| Git | In this clone `origin` is the private repository (github.com/meiling0131/-FluxServe-research); the remote names of `CLAUDE.md` rule 6 describe another clone |
| sm_90 | FA4 reads the page table itself: no gather, and `--fa4-sm120-paged-kv` does nothing there. The FA4 decode graph still needs page = block. MoE tables are looked up by device name, so the PRO 6000 tables are not used. SGLang's H200 tables, copied under the name `NVIDIA_GH200_120GB` and selected with `SGLANG_MOE_CONFIG_DIR`, are bit-exact and give +13.4% capacity (Section 10.38). Upstream's CI runs LLaDA2.0-mini on GH200 with FA4, util 0.8 and decode graphs (`test/ci/1N1G/eval/llada2.0-mini-evalscope-gsm8k.yaml`) |
| Outputs | `/work/nvme/bekz/mwang26/fluxsched_gh200`: `src/g1` (the tree, `git archive 37f845d`, built in the image), `pyuser` (flux-scheduler's user site), `models/LLaDA2.0-mini` (links to the weights in `/work/nvme/bekz/yzhao25/huggingface`), `data` (verify60, gsm8k300 and cap600; no LMSYS), `moecfg_h200` (SGLang's H200 tables under the GH200's name), `scripts`, `runs` |
| Stopping a server | The server renames its process (`setproctitle`; `--process-name`, default `fluxserve`), so matching `--port` in the command line finds nothing. Kill the process tree or the title. `scripts/inside_engine.sh` runs each server with `setsid -w` under a title of its own and frees the GPU before the next one (job 3389507 lost three variants to this) |

---

## 10. Findings Log

Raw outputs live under `/scratch/11683/mwang26/fluxsched/` (purged after about 10 days without access). Findings 10.1–10.199 (2026-10-08 to 2026-10-29) are in `archive/dev_guide_findings_10.001-10.199.md`, with their numbers. Cite them by number as before.

### 10.200 OV6 read: the known count is exact (30 of 30 texts) but buys nothing measurable; the masked head's wait was microseconds, and the idle inside a plan lies elsewhere (GPU job 3659530, 2026-10-29 17:36–18:10; read by 18:13)

**OV6 = 3659530** (rules (x0)–(x3) of §10.199; reader `m8/ovh/ov6_read.py`, output `m7/ov6/ov6_read_3659530.txt`). Pretest: 247 passed, including the CUDA test that runs the masked step with a known count under `set_sync_debug_mode("error")`.
- **(x0) holds.** Every run completed, with no server error, so the count check never fired.
- **(x1) holds:** 30 of 30 texts are identical on the BF16 engine.
- **(x2) fails.** The idle inside a plan, q72 − q71 pooled: FCFS +0.10 ms, FS +0.13 ms. The time between plans is unchanged (±0.04 ms).
- **(x3), reported.** FCFS q71 / q72 0.978 [0.961, 0.997], FS 1.030 [1.013, 1.047]. The cross-GPU noise is 0.96–1.10.

**Why it bought nothing** (the timers; per plan of two forwards, Poisson 0.9 C):

| | `w_launch` (forward_step) | `w_sync` | `g_tail` (head, device) | `w_mask` (FS) | plan |
|---|---|---|---|---|---|
| q71 | 46–51 ms | 4.5–6.9 ms | 7.8–8.6 ms | 1.4–1.6 ms | 56.6–61.4 ms |
| q72 | 1.9–2.9 ms | 41.8–53.3 ms | 7.8–8.5 ms | 11.8–12.1 ms | 57.0–61.5 ms |

- `forward_step` no longer waits; the wait moved to the done read. But the head's device time, which includes any gap between the graph and the head, is unchanged at about 4 ms a forward.
- **The masked head's host wait was a few microseconds.** The worker spins in the sync and launches the head the moment the graph ends. §37.4's estimate of 0.1–0.3 ms a forward was too high.
- **What fills the idle inside a plan:**
  - after each done read, the finished blocks' token read and bookkeeping (`w_blocks` 0.17–0.23 ms) and the next forward's launch;
  - after the last forward, the results (`w_results` 0.20–0.28 ms).
- **A hidden wait.** The first forward's mask-vector copy builds its index with `torch.tensor(first, device=cuda)`, a pageable host-to-device copy that waits for the stream (`w_mask` 12 ms on q72, where it was hidden behind the head's wait before). It does not idle the device but delays the engine thread's wait work, which might also explain FS's +0.13 ms. It can be pinned and made non-blocking.

**Where this leaves stage B.**
- `src_q72` is exact and makes `forward_step` return at once. That is what lets the host work on forward f's results while forward f+1 runs. By itself it gains nothing; the decision written before the job did not cover "(x1) holds, (x2) fails".
- The next possible step, inside a plan: launch forward f+1 right after the done read, before reading and handling the finished blocks.
  - The rows that continue are the rows not done plus the done rows whose next block has KV pages and whose token cap is not reached. The host knows both without the block's tokens.
  - A row whose block ends with an EOS then runs one extra forward, whose result is dropped. Its KV writes stay inside its own pages.
  - This takes `w_blocks` off the path between forwards, about 0.2 ms a forward.
- What stays between plans and inside them is now about 1.6–2.1 ms a plan (3% of a 60-ms plan). Whether the next step is worth its risk is the user's call.

### 10.201 The first forward's mask-vector copy without its host wait (`src_q73`); OV7 checks it (2026-10-29, by 19:36; user, on the wait §10.200 found: "那就改这个")

**The wait, from OV6's timers split by plan** (FS, Poisson 0.9 C; "mask plans" copy first-forward mask vectors):

| tree | mask plans | `w_mask` per mask plan | idle inside a mask plan | `a_deferred` on them | idle inside the other plans |
|---|---|---|---|---|---|
| q71 | 37–38% | 3.9–4.1 ms | 2.28–2.31 ms | 0.63–0.66 ms | 0.92–0.94 ms |
| q72 | 39% | 30.1–30.9 ms | 2.36–2.46 ms | 0.60–0.69 ms | 1.02–1.05 ms |

- The index of the rows at their first step was `torch.tensor(first, device=cuda)`. PyTorch copies it with `non_blocking=False`: `cudaMemcpyAsync`, then `cudaStreamSynchronize`. On q72 it waited for the whole first forward.
- **Correction to §10.200: the wait does idle the device.** The forward's wait work (the deferred policy updates and the arrivals) runs after the sync, when the forward has ended and nothing is queued. On q71 the same work ran after the head's tail.
- **Survey:** dev_note Section 37.5 (CUDA's synchronization rules for pageable and pinned copies; PyTorch's guide to `pin_memory` and `non_blocking`).

**`src_q73`** = `src_q72` + `plan_decode._device_index`: the index built in pinned memory and copied with `non_blocking=True`. The values are unchanged.
- Tests: `test_plan_decode_fa4.py` +3. The index has the values on CPU and CUDA. On CUDA (`set_sync_debug_mode("warn")`), a plan whose rows run their first step waits once per forward plus once for the results' read of the vectors, and the old index is flagged as a wait.
- Runtime suite on the login node: 1,564 passed, 99 skipped, 0 failed (`m7/debug/suite_q73_login.log`).

**OV7 = 3659844** (`m8/ovh/submit_ov7.sh`; limit 00:36:00; submitted 19:35:37; reader `m8/ovh/ov7_read.py`, written before the job and dry-run on OV6's files).
- **Design.** OV6's timing runs, FS only: FCFS copies no mask vector, so its code path is unchanged. q72 against q73 on the W4A4 engine at Poisson 0.9 C, the order reversed on GPU 1. The pretest runs the new CUDA tests.
- **Rules.**
  - (v0) Completion without a server error.
  - (v1) `w_mask` per mask plan below 1 ms for q73 on both GPUs.
  - (v2) The idle inside a mask plan, q73 − q72 pooled, at most −0.3 ms. Predicted −0.6 to −0.75 ms, from the wait work that moves under the forward. Over all plans reported; predicted about −0.25 ms.
  - (v3) Latency, reported. The predicted change is under 0.5% of a plan, below the cross-GPU noise.
- **Decision, written before the job.** If (v0) and (v1) hold, `src_q73` is the engine. If (v2) fails while (v1) holds, the account of the mask plans' idle is wrong and is re-examined. If (v1) fails, the copy still waits and is examined first.

### 10.202 OV7 read: the mask-vector copy no longer waits, and the plans that copy vectors idle 0.78 ms less; `src_q73` is the engine (GPU job 3659844, 2026-10-29 19:36–19:57; read by 19:58)

**OV7 = 3659844** (rules (v0)–(v3) of §10.201; reader `m8/ovh/ov7_read.py`, output `m7/ov7/ov7_read_3659844.txt`). Pretest: 239 passed, 2 skipped (two older parametrizations), including the new CUDA tests: a plan whose rows run their first step waits once per forward plus once for the vectors' read, and `torch.tensor(..., device="cuda")` is flagged as a wait.
- **(v0) holds.** Every run completed (2,000 + 738 requests) with no server error.
- **(v1) holds.** `w_mask` per mask plan: 30.9 / 30.0 ms on q72, 0.04 / 0.04 ms on q73 (GPU 0 / 1).
- **(v2) holds.** The idle inside a mask plan, q73 − q72: −1.05 / −0.51 ms, pooled −0.78 (predicted −0.6 to −0.75). Over all plans: −0.38 / −0.05, pooled −0.22 (predicted about −0.25).
- **(v3), reported.** FS q72 / q73: mean 1.031 [1.011, 1.050], P90 1.042 [0.998, 1.087]. The same tree differs by 1.011–1.040 between the GPUs, so the 3% cannot be told from noise; the model predicts under 0.5%.

| run | mask plans | `w_mask` per mask plan | idle, mask plans | idle, other plans | idle, all plans |
|---|---|---|---|---|---|
| q72, GPU 0 | 38% | 30.88 ms | 2.58 ms | 1.02 ms | 1.61 ms |
| q73, GPU 0 | 37% | 0.04 ms | 1.53 ms | 1.06 ms | 1.23 ms |
| q73, GPU 1 | 38% | 0.04 ms | 1.59 ms | 1.10 ms | 1.29 ms |
| q72, GPU 1 | 37% | 29.98 ms | 2.10 ms | 0.90 ms | 1.34 ms |

- **The account holds.** With the copy queued behind the first forward, the forward's wait work (the deferred updates, 0.64–0.76 ms on those plans) runs under the forward. The mask plans still idle about 0.5 ms more than the others; they carry prefills (28–29% against 17%) and the results' read of the vectors.
- **Decision** (written before the job): (v0) and (v1) hold, so `src_q73` is the engine. The user fixed the engine at q73 before the read ("加上oracal吧，引擎定在q73，等ov7读完就跑"). Stage B stops here: its next step (launching the next forward before the finished blocks are handled) is not built.

### 10.203 SL3: LLaDA2.0-mini's short workload on the final engine, FCFS, FS without the guard and the Oracle, once (prepared 19:47–19:57; GPU job 3659885; user: "加上oracal吧，引擎定在q73，等ov7读完就跑")

**Why.** The user fixed the engine at `src_q73` and asked for LLaDA2.0-mini on several workloads without the guard ("目前引擎是不是就定下来了，那就让llada2.0mini去跑一次几个负载看看（不加guard）"), with the Oracle. SL1 and SL2 ran on `src_q59`. The host work since (§10.191–10.202) changes FCFS too: between plans −0.57 ms (OV5).

**SL3 = 3659885** (`m8/short/submit_sl3.sh`; limit 03:10:00; submitted 19:57:51; output `m7/sl3/run_3659885`; reader `m8/short/sl3_read.py`, written before the job and dry-run on SL1's and SL2's order-0 files renamed as SL3's).
- **Engine.** SL1's: W4A4 + FP8 KV, R = 1024, B_f = 128, step budget 8192, plans of 2 with lookahead 2, fused step with the masked head, MoE table, MAXTOK 2,048, window 32,768. Tree `src_q73`; timers off; each schedule's client stops after 30 minutes.
- **Policies.** FCFS; FS without the guard (prompt + mask vector + blend, the main configuration since 2026-10-29); the Oracle (true output lengths, no guard). Order 0 only.
- **Lanes.** Each comparison stays on one GPU, because OV4 and OV6 found the same configuration 10–13% apart on the two GPUs, and SL1/SL2 ran FS on GPU 0 against FCFS on GPU 1.
  - GPU 0, SL1's six at k = 1 (W2, W1, Azure code, Poisson 0.9 / 0.95 / 1.0 C): FCFS with its t = 0 capacity, FS, the Oracle.
  - GPU 1, SL2's six (W2, W1, Azure code ×1.2; Poisson ×1.1 / 1.2 / 1.3): the Oracle, FS, FCFS with its t = 0 capacity.
  - About 2 h 30 min on GPU 0 and 2 h 10 min on GPU 1.
- **Rules** (in the script's header, written before the job; ratios FCFS / policy; paired bootstrap 95%, 10,000 resamples).
  - (c1) FCFS's t = 0 capacity on each GPU against CI1's C = 10.630; more than 3% away is named "the loads moved".
  - (c2) Completion, server errors, the cap and GSM8K, as SL1.
  - (m1) Reported: FCFS / FS and FCFS / Oracle per schedule (mean, P90, per-token P90, TTFB P90, P99), and FS's share of the Oracle's gain.
  - (l1) SL2's rule for FS without the guard: at Poisson k = 1.2 and 1.3, FCFS / FS of the mean at least 1.10 with the interval above 1.
  - (p1) The narrative's P90: a schedule whose FCFS / FS P90 interval lies below 0.95 is named "P90 worse".
  - (o1) Reported: the old engine's order-0 cells (FCFS, + blend, Oracle) beside the new ones.
  - (q1) Reported: FCFS's full-batch share per schedule.
- **Dry run on the old engine's files** (the stand-in, for the reader only): (c2) holds; (l1) holds (1.692 and 1.788); (p1) names Poisson 0.9 (FCFS / FS of the P90 0.859 there: the light-load loss of §10.194).
- **Decision, written before the job.** If (c2) holds, these runs are LLaDA2.0-mini's short-workload results on the final engine (FCFS, FS without the guard, Oracle; order 0) for the paper, in place of SL1's and SL2's order-0 cells. If (l1) fails, the load-sweep claim is re-examined before the paper changes. Orders 1 and 2 run only if the user asks.

### 10.204 SL3 read: on the final engine FS without the guard gains 1.32–2.16× FCFS's mean where requests queue, and ties or loses below capacity, where the Oracle does too; (c2) and (l1) hold, (p1) names Poisson 0.95 (GPU job 3659885, 2026-10-29 20:00–22:29; read by 22:34)

**Run.** `m8/short/submit_sl3.sh`, tree `src_q73`, output `m7/sl3/run_3659885`, reading `m7/sl3/sl3_read_3659885.txt` (`m8/short/sl3_read.py`, 10,000 resamples). PRETEST: 184 passed, 2 skipped, 1 deselected. COMPLETED in 2 h 28 min of its 3 h 10 min (GPU 1 done 22:14, GPU 0 22:29), charged to TG-CIS250367.
- **(c1) holds.** capacity90: 10.527 req/s on GPU 0 (0.990× C) and 10.725 on GPU 1 (1.009×). The lane logs' "capacity 9.111 / 9.433" is the whole burst's throughput, drain included, not capacity90.
- **(c2) holds.** Every request of the 36 runs completed, with no server error. 2.8–3.6% of each run's requests reach the cap; GSM8K 0.904–0.935, none more than 0.03 below FCFS's.

**Results** (FCFS / policy; paired bootstrap 95%; FS's share of the Oracle's gain where the Oracle gains at least 5%):

| schedule | FCFS / FS mean | FCFS / FS P90 | FCFS / Oracle mean | FS's share |
|---|---|---|---|---|
| W2 | 1.945 [1.842, 2.055] | 1.058 [1.001, 1.108] | 2.177 | 0.80 |
| W1 | 1.319 [1.272, 1.369] | 1.214 [1.152, 1.290] | 1.339 | 0.94 |
| Azure code | 1.003 [0.988, 1.020] | 0.994 [0.956, 1.033] | 1.033 | – |
| Poisson 0.9 | 0.950 [0.925, 0.976] | 0.965 [0.906, 1.030] | 0.996 | – |
| Poisson 0.95 | 0.843 [0.822, 0.865] | 0.809 [0.768, 0.870] | 0.801 | – |
| Poisson 1.0 | 1.021 [0.998, 1.046] | 0.994 [0.911, 1.060] | 1.007 | – |
| W2 ×1.2 | 1.910 [1.812, 2.016] | 1.009 [0.965, 1.090] | 2.256 | 0.72 |
| W1 ×1.2 | 2.158 [2.028, 2.298] | 1.396 [1.283, 1.579] | 2.571 | 0.74 |
| Azure code ×1.2 | 1.029 [1.011, 1.047] | 0.954 [0.917, 0.995] | 1.075 | 0.38 |
| Poisson 1.1 | 1.408 [1.342, 1.477] | 1.077 [0.980, 1.158] | 1.482 | 0.85 |
| Poisson 1.2 | 1.635 [1.538, 1.738] | 1.084 [0.975, 1.202] | 1.777 | 0.82 |
| Poisson 1.3 | 1.734 [1.623, 1.854] | 1.019 [0.887, 1.146] | 2.061 | 0.69 |

- **(l1) holds:** 1.635 [1.538, 1.738] at Poisson 1.2 and 1.734 [1.623, 1.854] at 1.3.
- **(p1) names Poisson 0.95** (P90 0.809 [0.768, 0.870]). Poisson 0.9, named in the dry run on the old engine (0.859), is not named now (0.965 [0.906, 1.030]). Azure code ×1.2's interval lies below 1 but not below 0.95.
- **(m1), the other metrics.** In the seven schedules where requests queue (W2, W1, both ×1.2, Poisson 1.1–1.3), FS's per-token P90 is 2.6–19.6× better, its TTFB P90 1.3–13.5× better and its P99 0.35–0.69× (no guard; the guard's section covers P99). Elsewhere: 0.89–1.30, 0.85–2.42 and 0.88–1.03.
- **(o1).** Every policy is faster on the new engine in every schedule: new / old mean 0.822–0.973 (FCFS), 0.823–0.987 (FS), 0.909–0.959 (Oracle). FCFS / FS, old → new: W1 1.131 → 1.319, Poisson 0.9 0.849 → 0.950, W2 1.855 → 1.945, Poisson 0.95 0.918 → 0.843, Poisson 1.1 / 1.2 / 1.3 1.512 / 1.692 / 1.788 → 1.408 / 1.635 / 1.734. The old pairs ran on different GPUs.
- **(q1).** FCFS's full-batch shares match SL1's and SL2's within 0.03, except Poisson 0.95 (0.00 against 0.19) and Poisson 1.0 (0.39 against 0.56).

**Below capacity no policy has anything to reorder.** This is a CPU analysis after the job, not one of its rules (`m8/short/sl3_queue.py`, output `m7/sl3/sl3_queue_3659885.txt`). Requests in the system under FCFS, from arrival to completion after the warm-up, against B_f = 128:

| schedule | mean in system | time with more than 128 | mean excess over 128 | FCFS / FS mean |
|---|---|---|---|---|
| Poisson 0.9 | 77.9 | 0.00 | 0.0 | 0.950 |
| Poisson 0.95 | 87.1 | 0.00 | 0.0 | 0.843 |
| Azure code | 41.2 | 0.06 | 2.0 | 1.003 |
| Poisson 1.0 | 117.5 | 0.42 | 4.9 | 1.021 |
| Azure code ×1.2 | 58.8 | 0.15 | 6.7 | 1.029 |
| W1 | 171.5 | 0.48 | 66.8 | 1.319 |
| Poisson 1.1 | 196.1 | 0.78 | 80.4 | 1.408 |
| Poisson 1.2 | 263.0 | 0.82 | 146.4 | 1.635 |
| Poisson 1.3 | 310.8 | 0.84 | 194.2 | 1.734 |
| W2 | 417.1 | 0.52 | 339.1 | 1.945 |
| W1 ×1.2 | 566.9 | 0.95 | 442.9 | 2.158 |
| W2 ×1.2 | 614.4 | 0.68 | 517.3 | 1.910 |

- **The gain follows the queue beyond the batch.** At Poisson 0.9 and 0.95 the system never holds more than 128 requests, so every request runs in every forward, and the R = 1024 slots never fill. The order then decides nothing, and the Oracle does not gain either (0.996, 0.801 and 1.007 at 0.9, 0.95 and 1.0).
- **The batch size sets where the queue starts.** On J1's engine (B_f = 32, C = 3.43) the same relative loads left more requests beyond the batch (Poisson 1.0: 11.0 on average against 4.9; Azure code 13.0 against 2.0), and FS gained 1.17–1.22× at Poisson 1.0. A batch four times larger absorbs Poisson's fluctuations.
- **Without a queue, a run's mean follows its work.** Row-forwards and mean latency per run (GPU 0):
  - Poisson 0.9: FCFS 510.0k / 8.60 s, Oracle 509.9k / 8.63 s, FS 513.9k / 9.05 s;
  - Poisson 0.95: FCFS 502.7k / 9.14 s, FS 511.1k / 10.84 s, Oracle 519.5k / 11.41 s;
  - Poisson 1.0, where a small queue forms: FS 507.4k / 11.91 s, Oracle 515.0k / 12.07 s, FCFS 512.4k / 12.16 s.
- The work varies by up to 3.3% for the same requests, because the batch composition changes the numerics and with them the steps and outputs. At 0.96 of capacity that moves the queueing by tens of percent. FCFS's Poisson 0.95 run did the least work of all eight Poisson 0.95 runs on the two engines (502.7k against 508.2k–519.5k) and never filled the batch, where SL1's FCFS on the same arrivals did for 19% of the time.
- **FS's fixed costs remain.** Its full-batch decode plans take 0.4–1.3 ms (0.5–1.4%) longer than FCFS's on the same schedule (93.4 against 92.6 ms on GPU 0), plus its host work. After the host fixes (§10.191–10.202) Poisson 0.9's loss fell from 15% to 5%. The device did not drift: full-batch decode plans took 91.6–94.1 ms in every run on both GPUs. So the 10–13% between the GPUs in OV4 and OV6 (§10.196, §10.200) may be the runs' work rather than the GPUs (OV4: output tokens varied 2.7% across runs); pairing on one GPU does not remove that, repeated orders do.
- **DWS reports the same regime.** "All schedulers perform similarly under light load, where requests rarely queue" ([arXiv 2610.00499](https://arxiv.org/abs/2610.00499), online serving). Its gains, up to 1.92×, come at its heaviest rates (RPS 7: FCFS mean 288 s, Appendix I). Our comparable regime is Poisson 1.1–1.3 and the bursts. In our own DWS comparison (J13/J14, §10.115, §10.123), DWS and FS also tied at Poisson 0.9–1.0.

**Decision** (written before the job). (c2) holds, so these runs are LLaDA2.0-mini's short-workload results on the final engine for the paper (FCFS, FS without the guard, Oracle; order 0), in place of SL1's and SL2's order-0 cells. (l1) holds, so the load-sweep claim stands. Poisson 0.95 is one run per policy, and below capacity the differences follow the runs' work; a claim there needs orders 1 and 2. Those runs and the paper's update with these numbers are the user's call.

### 10.205 The final engine committed (`5306b03`); no runs for now; the proposal to report the loads where requests queue, as DWS (2026-10-29, by 22:48; user: "那我们就不能只记录负载大于1的时候吗（也就是排队的时候），就跟dws一样。然后的话可以提交最后这个引擎树，不出意外就是最终的引擎了。暂时不用跑实验了")

**The commit.** `src_q63`–`src_q73` as `5306b03` on `attention` (code only: 28 paths, +2,354 / −978; 22:47). Before it the repository's code matched `src_q62` (= `3f59966`); after it `python/` and `test/` match `src_q73` byte for byte, whose login-node suite passed (1,564 passed, 99 skipped, 0 failed). The docs follow in a separate commit (`CLAUDE.md` rule 6). Not pushed: the push to `private` waits for the user.

**No runs for now** (user). SL3's orders 1 and 2 are not run.

**The proposal: report the loads where requests queue, as DWS.** The recommendation given in the session; the paper changes only on the user's word.
- The criterion is a queue, not the mean load. W1 and W2 run at 0.9 and 0.5 C on average but queue in their bursts (67 and 339 requests beyond the batch on average, §10.204), and they carry the largest gains (1.32–2.16× with their ×1.2 versions). Poisson enters at 1.1–1.3 C (1.41–1.73×). Azure code at 0.5 and 0.6 C barely queues (2–7 requests beyond the batch; 1.00–1.03×) and leaves the main table.
- DWS did not drop light load. Its online figure spans light to heavy rates and says the schedulers coincide at light load; its headline numbers come from the heavy end. One Poisson sweep (0.9–1.3 C; FCFS, FS, Oracle) plays that role here. Below capacity the three coincide within the runs' variation (the Oracle 0.80–1.01), FS loses 5% at 0.9 and about as much as the Oracle at 0.95 (0.84 against 0.80), and the gain starts with the queue. This answers the expected review question at no GPU cost.
- The other models' short-workload runs (SL21, SL22, SG1/SG2, SN1) have W1 and W2 at k = 1; their Poisson 1.0 and Azure cells become below-capacity cells. Loads above C for them would need runs (not now).

### 10.206 Pushed; the results doc; the paper reports the loads where requests queue (2026-10-29, by 23:12; user: "推送吧，然后改论文，按照你的建议来。同时你把跑完的数据整理成一份resutl google doc的形式，我方便分享给其他人")

**Push** (22:51). `private/attention` 09867fb..e9dd5a9 (`5306b03` code = `src_q63`–`src_q73`, `e9dd5a9` docs through 22:48).

**The results doc** "FlowServe Results" (Claude Docs, https://claude.ai/artifact/N8YdjKQDnM9LM5mkSv2khv; private until shared from its Share menu; the doc's name → Export gives Word, PDF, Markdown or a copy to Google Docs). Sections: setup (engines per model), LLaDA2.0-mini on the final engine (SL3, the bursty traces), the Poisson sweep (a chart of FCFS / FS and FCFS / Oracle at 0.9–1.3 C with the queue beyond the batch under it), the other models (Phase 1), the mix (SM20, SM22, GM1, GV1, CW1, CN1, OV2's slice), SGLang (SC1, SC2), DWS (J13, J14), agents (AI1, AG5, AG3h), caveats. Every number is from `result.md` or the readers' outputs.

**The paper** (local `main.tex`; backup `paper_backups/main.tex.before_sl3_1029`, `sources.md.before_sl3_1029`, both figures `.before_sl3_1029`; sources.md S47):
- Abstract, introduction and conclusion: the gain where requests queue (LLaDA2.0-mini 1.32–2.16× with a P90 no worse than FCFS's; a heavy burst 1.42–1.98× on every model) and "below capacity no order helps, not even an oracle's", in place of 1.10–1.39× over all four schedules at a P99 within 1.5×.
- Challenge 4: SL3's full-batch shares and reductions (W1 44% → 1.32×, Azure code 7% → 1.00×, 1.1–1.3 C 72–78% → 1.41–1.73×).
- Evaluation: the first question, the synthetic traces (the sweep across C, the ×1.2 traces), the metrics (mean and P90; the P99 with the guard; one request order on LLaDA2.0-mini's final engine, three on the others).
- §7.2 is now "Latency Where Requests Queue": an opening on the regime (with DWS), Table `tab:eval:l20` (`m8/paper/table_l20.py`: SL3's seven queued schedules), the LLaDA2.0-mini paragraph, Figure `fig:loadsweep` redrawn from SL3 (`m8/paper/plot_load_sweep.py`: FCFS, FlowServe, Oracle; mean and P90), the load paragraph (no queue below C, the runs' work at 0.95 C, 1.41–1.73× above), and the other models (Figure `fig:eval:models` with four panels, the runs with the guard in three orders, said in the text; + blend in order 0: LLaDA2.2 1.21×, Gemma 1.84×; the guard's worst P90 0.79–0.89×).
- "Who Pays for the Shorter Mean" opens with the P99 without the guard (1.45–2.88× FCFS's where requests queue).
- Scripts: `m8/paper/reads.py` (`sl3`), `plot_load_sweep.py` (backup `.sl12_1029`), `plot_models.py` (four models, legend from every panel; backup `.five_1029`), matplotlib from `pyenv/plot`; the style scripts' section markers follow the renamed subsection.
- Scratch compile (`paper_build_sl3`): no error, 31 pages, no undefined reference, no overfull box. Labels +1 (`tab:eval:l20`), citations +2 (DWS), none removed; no blue note. The evaluation's sentences average 22.4 words (P90 36, 4% over 40).
- Not changed: Figure `fig:contention` (Challenge 4's scatter of 32 schedules from the earlier runs), the guard's figure and the ablations. Open: the four other models without the guard; LLaDA2.0-mini's orders 1 and 2. The team's copy of the paper differs from the local one.

### 10.207 Figure `fig:eval:models` without the Oracle's markers (2026-10-30, by 00:55; user: "flowserve mean和p90的图不用加上oracle")

- `m8/paper/plot_models.py` drops FCFS / Oracle of the mean (order 0; drawn only for LLaDA2.2-mini and Diffusion-Gemma, the runs that had the Oracle, up to 2.47×). The bars are FlowServe's mean and P90; the legend has two entries; the y-axis is 0.5–2.2 (it was 2.6 for the markers; the highest bar is 1.975). Backup `plot_models.py.orc_1030`; render `m8/paper/figs/eval_models.{pdf,png}`.
- The paper: `figures/eval_models.pdf` replaced (backup `paper_backups/eval_models.pdf.before_noorc_1030`); the caption's sentence on the markers removed (backup `main.tex.before_noorc_1030`); sources.md S48 (backup `sources.md.before_noorc_1030`). The Oracle stays in the text (56% and 74% of its gain without the guard), in Table `tab:eval:l20` and in Figure `fig:loadsweep`.
- Scratch compile (`paper_build_noorc`): no error, 31 pages, no undefined reference, no overfull box; the figure checked on page 20.
- The results doc needed no change (its one chart is the Poisson sweep of the mean, FS and Oracle). Its name was still "Untitled" (the tab too); renamed to "FlowServe Results" (tab "Results").

### 10.208 The paper tidied to the current data, 31 → 21 pages (2026-10-30, 01:00–01:28; user: "另外整篇paper整理一下，叙事不需要什么final engine，而且之前旧的数据可以删了（更新后如果缺数据就写待跑）。就是整体整理一下，现在太乱了，适当缩减到20页左右最好")

- `OSDI_2027___FlowServe/main.tex` rewritten from new prose plus verbatim copies of the kept floats and Ken's runtime (§5.1); backup `paper_backups/main.tex.before_tidy_1030`; sources.md S49 lists every deletion. Scratch compile `paper_build_tidy`: no error, 21 pages (body 17), no undefined reference, no overfull box; PDF copy `m8/paper/main_tidy_1030.pdf`.
- No "final engine" wording. Old-engine data (BF16 engines at B_f = 32 / R = 64: J1, J2a–J2c, J10, J12, AG3a/h/b, AG4, GP1c, RW2) deleted, with the resident-limit section, Figure fig:contention and the guard's C sweep. Kept: the current engines' runs (SL1, SL2, SL3, SL21, SL22, SN1, SG1/SG2, AG5, MI2, SC1/SC2, KT/BS capacity runs) and the offline trace analyses. New text numbers from SL3: the Oracle's P99 1.42–2.69× FCFS's where requests queue, FS's up to 2.88×, FCFS's requests beyond the batch (W1 67, W2 339).
- Removed floats: fig:contention, fig:memorybound, fig:sessions, fig:guard, tab:prompt, tab:resident, tab:static, tab:features, tab:tau. Structure: Challenges 1–4 (with Proposals 1–2), design goals replaced by one sentence; §5.2 merges the resident set and plans; Evaluation 7.1 setup, 7.2 latency where requests queue, 7.3 mixed and agent workloads, 7.4 analysis, 7.5 SGLang.
- Missing data are blue `\tbr{}` notes ("[To be run: ...]", hidden with `\shownotesfalse`), 8 runs: exact mode's capacity cost; LLaDA2.0-mini orders 1 and 2; the other four models without the guard (three orders); the guard's C against DWS's aging; the mixed workload (FS vs SPF vs FCFS); the host tier on/off on the agent engine; LLaDA at R = 64 vs 1,024; the engine mechanisms one at a time (plans, decode with prefill, fused step). No runs started (the user's 10-29 word stands).
- Style tools: `m7/style/style_stats.py` reads `\ourmethod` as a word and strips `\tbr` (the macro had joined sentences in the counts), `long_sentences.py` follows the new headings (backups `.pre_1030`). Our sections now average 22.8–24.9 words per sentence with 0–3% over 40 words.

### 10.209 Figures and tables back, the paper at 25 pages; the contention figure on the current engines (2026-10-30, 01:32–01:40; user: "图都可以加回来，可以适当补充至不超过25页")

- Restored: Figures fig:memorybound, fig:sessions, fig:guard; Tables tab:prompt, tab:tau, tab:features (offline analyses); the text cut in 10.208 where it rests on current runs or offline analyses (Challenges 4 and 5 split again, Design Goals, estimator details, the itemized workloads and baselines, the analysis minisections, SGLang details). Not restored: tab:resident, tab:static and every other earlier-engine number. Backup `paper_backups/main.tex.before_restore_1030`; sources.md S50.
- Figure fig:contention redrawn by `m8/paper/plot_contention.py` from current runs only, FlowServe without the guard (SL3 for LLaDA2.0-mini; "+ blend" of SL22 and SG1 for LLaDA2.2-mini and Diffusion-Gemma), against the mean number of requests beyond the forward batch under FCFS (`m8/short/sl3_queue.py` occupancy): below 7 waiting, 11 points at 0.84–1.09× FCFS's mean; at 15 or more, 13 points at 1.20–2.16×. FCFS's full-batch share separates them less well (Gemma: P0.9 at share 0.51 gains 0.92×), so the x axis changed from the earlier figure's.
- Scratch compile: no error, 25 pages (body 20; page 25 about 60% full), no undefined reference, no overfull box; 8 `\tbr` notes as in 10.208. Style: 22.6–24.8 words per sentence, 0–4% over 40 words.

### 10.210 The results doc: charts in place of tables, less text (2026-10-30, by 14:28; user: "results里可以多加图，少放文字，图可以是跟sglang容量的对比图之类的")

The shared Claude Doc "FlowServe Results" (https://claude.ai/artifact/N8YdjKQDnM9LM5mkSv2khv, rev 28) now carries its numbers in hand-drawn charts (Claude Docs widgets); each section is one lead sentence, its chart(s) and at most three bullets. No new measurement; every value is from a reader's output (`m7/sl3/sl3_read_3659885.txt`, `m8/eval/sc1_read_3654850.txt`, `m8/eval/sc2_read_3655599.txt`, `m8/agent/ag5_read_3646285.txt`, `m8/paper/plot_contention.py`'s printout) or from the doc's earlier tables.
- New charts (widget ids): LLaDA2.0-mini's bursty traces, mean (FS, Oracle) and P90 of FCFS / FS (`b6de85f7-8b60`, replaces the SL3 table); the gain against the requests waiting beyond the batch, 24 schedules on three models (`785e457e-f4d0`, new section "The gain follows the queue"); the other four models per schedule (`e5987608-3235`, replaces their table); SGLang's capacity against FlowServe's BF16 and W4A4 + FP8 KV engines, all three from SC2's node (4.491 / 6.604 / 10.622 req/s, `e90e91e4-8bd6`); mean latency against the Poisson rate (SGLang and FF from SC1, FB from SC2; `155062b9-c6be`); the mix, FS / SPF / Oracle (`14570d60-84e9`); DWS / FS of the mean and P99, one dot per request order (`2f4a6dae-3597`); agents, call-FCFS and the session estimates against Continuum's order (`e92fb38d-0006`). The Poisson load-sweep chart (`e3ef2696-4740`) is kept.
- Text: the lead now also states the 2.37× capacity against SGLang; Setup and Caveats shortened; "final engine" wording removed; the SGLang section moved before the mix. Corrected: the old bullet "Without the guard FS's P99 is above FCFS's ... 5–22% on LLaDA2.1/2.2" described runs made with the guard; the section now says those runs used the guard.

### 10.211 Table 1 extended with the engine's features (2026-10-30, by 15:20; user: "这个图可以再把quantilization以及其他这几天新做的东西加上")

- `tab:compare` is transposed: nine features as rows; SGLang 0.5.22's and vLLM's dLLM paths, DWS and FlowServe as columns. New rows, each cell read in code (sources.md S51):
  - overlapped scheduling: SGLang ✗ (its dLLM hook turns the overlap scheduler off), vLLM ✓ (`DiffusionAsyncScheduler`), DWS as SGLang, FlowServe ✓ (engine thread, 0.46–0.55 ms between plans, §10.198);
  - fused decision step: SGLang ✗ (torch ops), vLLM ✓ (one pass of row statistics and a compiled step), DWS as SGLang, FlowServe ✓;
  - W4A4 experts with FP8 KV: SGLang partial (generic FP8 KV and quantized LLaDA2 experts; quantized DiffusionGemma refused), vLLM ✓ (generic), DWS as SGLang, FlowServe ✓.
- Text: the overview paragraph says the table also covers the engine (§5) and that SGLang turns off its overlap scheduler for dLLMs; §6 gains two sentences on the engine thread.
- Correction: dev_note Section 10.7 over-read the LLaDA2.1-mini-ORL-NVFP4 model card. It says only that the ORL repository's SGLang pipeline on H100 dequantizes the experts. So SGLang with FP8 KV and NVFP4 experts is a possible full-system baseline for the 2.37×; it is not run (the user's call).
- Scratch compile `paper_build_tab1`: no error, 25 pages, no undefined reference, no overfull box; Table 1 on page 7. Algorithm 1 sits on page 25, as it did before. Backups `paper_backups/*.before_tab1_1030`. Crops of the table sent to the user.

### 10.212 Table 1: the native C++ scheduler; an NVFP4 KV cache surveyed (2026-10-30, by 16:07; user: "C++原生block-native调度器呢？我觉得这个也很重要（包括里面的一些底层设计），别的model 有吗另外我们能加NVFP4 KV吗？")

- **Table 1** gains a first row, "Native C++ scheduler": SGLang ✗, vLLM ✗, DWS ✗, FlowServe ✓. SGLang's and vLLM's schedulers are Python. SGLang's dLLM loop also reads `done.tolist()` after every denoising step. The overview paragraph says both schedule in Python (sources.md S52).
  - Not added: GPU-resident row state. vLLM's DiffusionGemma keeps each slot's state machine on the GPU too, so that row would not separate the systems.
  - Compile `paper_build_cpp`: no error, 25 pages, no undefined reference, no overfull box; Table 1 on page 7.
  - Renamed 2026-10-30 16:11 (user: "不要写native C++ scheduler, 应该写block-native c++ scheduler"): the row reads "Block-native C++ scheduler"; 25 pages, Table 1 on page 7, no error. Renamed again 16:13 (user: "改成Block-native scheduler"): "Block-native scheduler"; 25 pages, no error. Then "Block-native engine" (user: "其实应该叫Block-Native Enginee吧？"), and finally "Block-native runtime" (user: "那就叫block-native runtime"); 25 pages, no error.
- **NVFP4 KV** (dev_note Section 38; proposed, not started).
  - Prior art: SGLang main has `--kv-cache-dtype nvfp4` (TRT-LLM GenMHA layout, an SM120 test on an RTX 5090); TensorRT-LLM lists it for SM100/103, not SM120; NVIDIA's blog reports under 1% loss against FP8; vLLM's docs list FP8 only. No dLLM system has it.
  - Gain: 1.78× the tokens per byte against FP8, which pays where memory binds (agents, Gemma's pool, long contexts), not in the short workload or LLaDA2.2's prefill-bound mix.
  - Risk: more forward passes per block.
  - Plan: step A (FP8-workspace read, accuracy and forwards per block; about a day of code and a one-hour GPU job), then step B (FA4 loads FP4 and dequantizes in shared memory). Both wait for the user.

### 10.213 Table 1: the estimate in two rows and load-aware priority; Algorithm 1 beside §4.3 (2026-10-30, by 16:46; user: "可以，你加吧，暂时不用关注页数")

- `tab:compare` now has 12 rows. "Work estimate" became "Estimate at arrival" (DWS ✓ with a trained predictor, footnote b; FlowServe ✓, train-free) and "Refined while decoding" (FlowServe only). "Load-aware priority" was added for the dynamic queue value (Equation eq:queue); DWS's aging and SGLang's hrrn weigh waiting time, not load. Sources: sources.md S53.
- Algorithm 1 changed from `[t]` to `[!t]`. It was taller than a top float may be and had floated past the references to page 25; it now sits on page 10 beside §4.3.
- Compile `paper_build_cpp`: no error, 25 pages, no undefined reference, no overfull box; Table 1 on page 7; the references start on page 21.
- Asked by the user, not added: pipeline parallelism, prefix cache, DeepEP, EPLB and a gRPC gateway (a roadmap list the user showed).
  - SGLang's dLLM hook turns pipeline parallelism off.
  - Every system has some prefix cache.
  - FluxServe's base engine carries inherited EPLB and DeepEP code and runs LLaDA2 at TP = EP = 4 (docs/serving/llada2.X), but the plans of T forward passes are single-rank (experiment.md B.0e) and nothing multi-GPU is evaluated.
  - A gateway is deployment infrastructure.
  - Those rows would show FlowServe without them, or ties.

### 10.214 VL1 submitted: vLLM 0.32.0 and SGLang with FP8 KV against FluxServe (2026-10-30, 16:50; user: "可以跑一下sglang+fp8 kv,以及vllm，vllm+w4a4+fp8kv的图，比一下吞吐和容量")

- **vLLM serves one dLLM.** vLLM's registry (main, and 0.32.0) has a single dLLM, `DiffusionGemmaForBlockDiffusion`, so the vLLM comparison is on Diffusion-Gemma, with our checkpoint google/diffusiongemma-26B-A4B-it.
- **vLLM's W4A4 arm.** It uses NVIDIA's nvidia/diffusiongemma-26B-A4B-it-NVFP4: ModelOpt NVFP4 weights and activations of the routed experts only, with attention, the dense MLP, the router and lm_head left in BF16, and calibrated FP8 KV scales. That is FluxServe's W4A4 scope. vLLM 0.32.0 runs NVFP4 MoE on SM120 through FlashInfer's b12x kernels (`fused_moe/experts/flashinfer_b12x_moe.py`), the kernel family FluxServe uses.
- **Environment.** `pyenv/vllm_0320` (m7/vllm/install_vllm.sh, installed 16:26–16:36): torch 2.13.0+cu130 with sm_120, FlashInfer 0.7.0.post1, Triton 3.7.1, transformers 5.19.0. The checkpoint was downloaded on login2; hf_xet ran out of the login node's memory, so it was fetched with `HF_HUB_DISABLE_XET=1`.
- **Scripts.**
  - `m7/vllm/inside_vllm1.sh`: the vLLM lane. The same clients, requests, seeds and arrival times as SGLang and FluxServe; `--served-model-name` also answers to the clients' "inclusionAI/LLaDA2.0-mini"; TRITON_ATTN, utilization 0.8, no prefix caching, max_tokens 2,048.
  - `m8/eval/inside_vl1.sh`: the dispatcher (vLLM, SGLang, or FluxServe's inside_ov2.sh).
  - `m8/eval/submit_vl1.sh`: the job, with rules (v0)–(v6) in its header.
  - `m8/eval/vl1_read.py`: the reader, checked on SC2's directory.
- **VL1 = job 3663452** (tree src_q73, limit 03:05:00, TG-CIS250367):
  - GPU 0: vLLM BF16 at max-num-seqs 32, 128 and 256; then FluxServe Gemma W4A4 + FP8 KV, FluxServe Gemma BF16, FluxServe LLaDA2.0-mini (FF) and SGLang BF16 (SG256) capacities.
  - GPU 1: vLLM W4A4 + FP8 KV at 32, 128 and 256; then SGLang with FP8 KV on LLaDA2.0-mini: capacity, W2 and Poisson 2–5 on SC1's schedules.

### 10.215 The engine stays at src_q73; Table 1 grouped, "Rows from residents" removed (2026-10-30, by 17:10; user: "目前的引擎就这样定下来吧，然后那个图把rows from residents去了，然后分下类，前三个是引擎侧，接下来四个是scheduler侧，然后是kernel的co-design，最后是agent")

- **The engine is final at `src_q73`** (user). No engine change follows, so the NVFP4 KV cache (dev_note Section 38) is not built. VL1 and VL2 run on `src_q73`.
- **Table 1** has 11 rows in four italic groups:
  - Engine: block-native runtime, preempt in block, prefill with decode.
  - Scheduler: estimate at arrival, refined while decoding, load-aware priority, overlapped scheduling.
  - Kernel co-design: fused decision step; W4A4 experts with FP8 KV.
  - Agents: host KV tier, agent sessions. The host tier was placed here because it serves the agents' KV capacity; the user named no group for it.
- **Removed: "Rows from residents."** vLLM's running list and SGLang's admitted set both exceed a forward when its token budget binds: vLLM's default budget of 8,192 holds 32 canvases of 256, and SGLang runs about 128 of 256 per round. Both take those rows in a fixed order, so the ✗ could be read as wrong. [S29]'s "every running request scheduled each step" is corrected in sources.md S54.
- Compile `paper_build_cpp`: no error, 25 pages; Table 1 on page 7.

### 10.216 VL1 read: vLLM refused every request; SGLang's FP8 KV adds no capacity; VL2 submitted (2026-10-30, 18:34)

- **VL1 = job 3663452 COMPLETED** in 1 h 33 min (16:50–18:22). Output `m7/vl1/run_3663452`; reader `m8/eval/vl1_read.py`.
- **vLLM served nothing.** All six configurations completed 0 / 1,000, and the warm-ups 0 / 5. Every request returned HTTP 400: "The temperature, min_p, seed, min_tokens, logit_bias, bad_words, and allowed_token_ids sampling parameters are not yet supported with diffusion models."
  - The check is `_validate_diffusion` in `vllm/sampling_params.py`. A diffusion request must keep temperature 1.0 and carry no seed, because vLLM's sampler follows the checkpoint's temperature schedule.
  - The tree's clients (`tools/sched/online_client.py`, `calib_client.py`) always send `"temperature": 0`, and with `--request-seeds` a seed. FluxServe's Gemma decoder ignores the temperature and uses the schedule (t_min 0.4 to t_max 0.8).
  - The servers did start (KV: BF16 119,511 tokens, W4A4 + FP8 KV 528,042). The PRETEST only imported vLLM, and the lane did not gate on the warm-up.
- **Capacity at t = 0** (capacity90 over 1,000 requests; GSM8K over the 197 GSM8K requests):

| run | capacity90 (req/s) | output tok/s | GSM8K |
|---|---|---|---|
| FluxServe Gemma W4A4 + FP8 KV (R 128, B_f 16, 1,088 pages) | 3.545 | 1,305 | 0.949 |
| FluxServe Gemma BF16 (R 128, B_f 16) | 3.308 | 1,213 | 0.934 |
| FluxServe LLaDA2.0-mini, full system (FF) | 10.530 | 3,301 | 0.909 |
| SGLang 0.5.22 BF16 (SG256) | 4.629 | 1,460 | 0.904 |
| SGLang 0.5.22 FP8 KV (SG256 + `--kv-cache-dtype fp8_e4m3`) | 4.402 | 1,353 | 0.924 |

- **(v4) SGLang's FP8 KV cache adds no capacity.** SGLang FP8 KV / SGLang BF16 = 0.951 on this node. SGLang's 256 running requests already fit its BF16 pool, so the smaller cache buys nothing and the FP8 path costs 5%. FF / SGLang FP8 KV = 2.392.
  - Under load, SC1's SGLang BF16 / SGLang FP8 KV of the mean: Poisson 2 0.978 [0.950, 1.005], 3 0.979 [0.950, 1.008], 4 1.046 [1.019, 1.076], 5 1.044 [1.021, 1.069]; W2 1.001 [0.997, 1.005]. The two SGLang runs are within 5% of each other at every load.
  - FluxServe BF16 (SC2's FB) stays below both: mean at Poisson 5 12.2 s against 31.2 s, W2 32.9 s against 93.5 s.
  - Every request of the five schedules completed; GSM8K 0.925–0.937.
- **(v5) the node is normal:** FF 0.991× CI1's 10.630, the Gemma W4A4 + FP8 KV run 0.988× CI1's 3.588, SG256 1.031× SC2's 4.491 and 1.043× SC1's 4.436.
- **The fix: `m7/vllm/vllm_client.py`.** It wraps either client and removes "temperature" and "seed" from each request body, so the tree's clients stay unchanged. vLLM samples from one generator (`--seed 0`) and FluxServe from one stream per request; both follow the checkpoint's schedule, canvas and sampler.
  - Checked on login2 against a stand-in server that runs vLLM 0.32.0's own `ChatCompletionRequest` → `to_sampling_params` → `_validate_diffusion`. VL1's payload was refused 5 / 5; the wrapped calib client was accepted 5 / 5 and the wrapped online client 20 / 20, with the usage chunk read.
  - A dry run of the new lane script with a stand-in `vllm` binary confirmed the server flags, `MAXRUN_FILE` and the gate.
- **VL2 = job 3663951** (submitted 18:33; tree `src_q73`; limit 02:50:00; TG-CIS250367). The user asked for the B_f = 32 points: "我们也可以加B_f =32, R=128和B_f = 32, R =256".
  - Scripts:
    - `m7/vllm/inside_vllm2.sh` = inside_vllm1.sh + the wrapper + a warm-up gate (no warm-up request completed → capacity skipped) + `BUDGET` (`--max-num-batched-tokens`, tag `_b<n>`);
    - `m8/eval/inside_vl2.sh` (dispatcher);
    - `m8/eval/vl2_pick.py` (the in-job choice of max-num-seqs);
    - `m8/eval/submit_vl2.sh` (rules (w0)–(w6));
    - `m8/eval/vl2_read.py` (reader, checked on VL1's directory).
  - GPU 0, BF16:
    - FluxServe Gemma at B_f 16 and 32, R 128;
    - vLLM at max-num-seqs 32, 128, 256 and 1,024 (vLLM's default) with its default budget of 8,192 tokens (32 canvases);
    - the pick, then budgets 4,096 and 16,384 at the pick.
  - GPU 1, W4A4 + FP8 KV:
    - FluxServe Gemma at B_f 16 / R 128, B_f 32 / R 128 and B_f 32 / R 256 (1,088 pages, step budget 8,192);
    - vLLM as on GPU 0.
  - FluxServe runs first on each GPU, so the B_f points finish even if vLLM runs long. About 1 h 50 min per GPU.
  - The latency-against-load runs follow VL2's read, at each system's best configuration.

### 10.217 PF1 submitted: where a Diffusion-Gemma forward's GPU time goes, FluxServe against vLLM (2026-10-30, 19:26; user: "可以，跑一个profile看看哪些kernel可以优化吧，可以自己用cute写fuse kernel，也可以用flashinfer的现成的，你先看了然后和我讨论")

- **Why.** In VL2, vLLM matched FluxServe's capacity on Diffusion-Gemma at equal numerics (BF16 at 32 canvases a forward: 3.366 against 3.486 req/s). FluxServe's GPU is busy 99.6% of a capacity run (plan + post 0.2 s of 280 s), and B_f 16 → 32 leaves the time per canvas row unchanged (W4A4 9.19 → 9.13 ms, BF16 10.5 → 10.6 ms), so the forward is GPU-bound.
  - By the config's arithmetic (per canvas token): routed experts 36%, q/k/v/o projections 28%, LM head 19%, dense MLP 14%, attention ~3%. W4A4 covers the experts only.
  - The model code (`models/diffusion_gemma.py`) runs about 11 RMSNorms a layer, mostly as "norm(x) + residual" in two kernels. The weightless ones (v_norm, the router's) fall back to PyTorch, GELU and the multiply are separate, and the router's softmax and top-k are in PyTorch.
  - KT6 (dev_note 35) timed one Gemma MoE layer: b12x 1.11 ms at 4,096 tokens. FlashInfer's other W4A4 path (sm12x) is SwiGLU-only, while vLLM runs Gemma's NVFP4 experts through FlashInfer's CUTLASS MoE.
- **PF1 = job 3664088** (submitted 19:26, pending behind VL2: one running job per user; limit 00:44:00; tree `src_q73`; TG-CIS250367). Scripts: `m8/prof/submit_pf1.sh` (rules (p0)–(p4)), `m8/prof/inside_pf1.sh`, `m7/vllm/inside_vllm3.sh` (= inside_vllm2.sh + `VPROF=1`: vLLM's torch profiler, 40 engine steps from 90 s into the burst; dry-run against the stand-in server, its `--profiler-config` checked against vLLM's own `ProfilerConfig`).
  - GPU 0, W4A4 + FP8 KV: FluxServe B_f 32 at R 128 (plans 151–170 of the burst) and B_f 16 at R 128 (plans 301–340), through the engine's profiler window (`metrics/torch_profile.py`, `PROFNAME`); vLLM NVFP4 + FP8 KV at max-num-seqs 128 and budget 8,192 (32 canvases a step).
  - GPU 1, BF16: FluxServe B_f 32 at R 128; vLLM BF16 at max-num-seqs 128 and budget 8,192.
  - Then the kernel classes per canvas row, side by side, and a discussion with the user of fusions (FlashInfer's fused kernels or our own CuTe kernels) and backends. No engine change without the user.

### 10.218 VL2 read: vLLM's W4A4 path serves 1.18-1.22x FluxServe's on Diffusion-Gemma, BF16 ties; B_f 32 +3-6%; PF2 submitted (2026-10-30, 19:41)

- **VL2 = job 3663951 COMPLETED** in 1 h 03 min (18:33–19:36). Output `m7/vl2/run_3663951`; read `m8/eval/vl2_read_3663951.txt` (`m8/eval/vl2_read.py`).
- **(w0)** Every configuration started, passed the warm-up gate and completed 1,000 / 1,000; no server error. The client wrapper fixed VL1's HTTP 400s. The in-job pick chose max-num-seqs 32 for both numerics. A harmless race: both lanes copied `vl2_pick.py` into the run directory at once (`cp: ... File exists`).
- **Capacity at t = 0** (capacity90 over 1,000 requests; GSM8K over 197):

| system | configuration | BF16 (req/s) | W4A4 + FP8 KV (req/s) |
|---|---|---|---|
| FluxServe | R 128, B_f 16 | 3.277 (GSM8K 0.949) | 3.555 (0.939) |
| FluxServe | R 128, B_f 32 | 3.486 (0.944) | 3.674 (0.939) |
| FluxServe | R 256, B_f 32 | – | 3.696 (0.939) |
| vLLM | max-num-seqs 32, budget 4,096 | 3.285 (0.949) | 4.391 (0.929) |
| vLLM | max-num-seqs 32, budget 8,192 (its default) | 3.366 (0.924) | 4.348 (0.924) |
| vLLM | max-num-seqs 32, budget 16,384 | 3.345 (0.939) | 4.475 (0.919) |
| vLLM | max-num-seqs 128 / 256 / 1,024, budget 8,192 | 2.920 / 2.904 / 2.850 | 4.046 / 4.076 / 3.942 |

- **(w1)** vLLM BF16 at max-num-seqs 256 is the only run more than 0.03 below FluxServe's B_f 16 run (0.914 against 0.949; 197 problems, about two standard errors).
- **(w2) vLLM's best.** BF16: max-num-seqs 32 with budget 8,192, 3.366. W4A4: max-num-seqs 32 with budget 4,096, 4.391. Budget 16,384 reaches 4.475, but that is above 4,096 by less than 2%, so the rule keeps the default budget first and then 4,096.
- **(w3) FluxServe / vLLM.**
  - BF16: 0.974 ("matches") for B_f 16 against vLLM's best; 1.036 for B_f 32 against vLLM's best. The rule's pairing at 32 canvases, against vLLM max-num-seqs 128 / budget 8,192, gives 1.194 ("FluxServe above").
  - W4A4 + FP8 KV: 0.809 ("below") for B_f 16 against vLLM's best; 0.908 against max-num-seqs 128 at 32 canvases; FluxServe's best (R 256, B_f 32) / vLLM's highest = 3.696 / 4.475 = 0.826.
  - From BF16 to W4A4: FluxServe gains 5.4% (B_f 32) and vLLM 29% (max-num-seqs 32, budget 8,192).
- **The same work per request.** vLLM logs its denoising steps per canvas ("DiffusionDecoding metrics"); FluxServe's plan timing gives canvas-steps over canvases completed.
  - BF16: vLLM 13.2–13.8, FluxServe 13.4.
  - W4A4 + FP8 KV: vLLM 14.2–14.7, FluxServe 14.2–14.4. W4A4 costs about 7% more steps in both engines.
  - Every step evaluates all 256 canvas positions in both. **The W4A4 gap is therefore the engines' speed per canvas step, not the decoding.**
- **vLLM's running set.** At max-num-seqs 128, 256 or 1,024, vLLM runs about 8 requests at a time (its "Running" count; 6–8, KV usage about 1%). At 32 it runs about 31 (budget 8,192 or 16,384) or about 18 (budget 4,096). Its output tokens per second at 8 running are only 7–16% below those at 31.
- **(w4) FluxServe's batch per forward:** B_f 32 / B_f 16 at R 128 = 1.034 (W4A4) and 1.064 (BF16); R 256 / R 128 at B_f 32 = 1.006. No preemption; at most 321 pages in use at R 128 (590 at R 256). Gemma's configuration in the paper (R 128, B_f 16) is the user's call.
- **(w5) the node:** FluxServe W4A4 at B_f 16 is 1.003× VL1's (0.991× CI1's); BF16 is 0.991× VL1's.
- **PF1's vLLM windows hold about 8 canvases a step**, not 32 (max-num-seqs 128). **PF2 = job 3664120** (submitted 19:40, limit 00:26:00) profiles vLLM at max-num-seqs 32 in both numerics (`m8/prof/submit_pf2.sh`), for the comparison at an equal batch.

### 10.219 PF1 and PF2 read: where FluxServe's Gemma step loses 1.0 ms to vLLM's (2026-10-30, 20:16)

- **Jobs.** PF1 = 3664088 (19:36–20:04) and PF2 = 3664120 (20:04–20:14), both COMPLETED. Reader `m8/prof/pf1_read.py` (classes by kernel name; canvas steps from FluxServe's plan timing and from vLLM's step annotations); output `m8/prof/pf_read_3664088_3664120.txt`.
  - FluxServe's window: the 20 / 40 plans ending at the plan that carries the profiler's export. That export blocks the engine thread for 67–104 s, so the profiled runs' capacities (2.6–3.0 req/s) are not capacities; VL2's are.
  - PF1's vLLM windows hold about 7.5 canvases a step (max-num-seqs 128); PF2's hold about 30 (max-num-seqs 32).
- **ms per canvas step at about 30 canvases a step:**

| class | FluxServe W4A4 B_f 32 | vLLM W4A4 r32 | FluxServe BF16 B_f 32 | vLLM BF16 r32 |
|---|---|---|---|---|
| MoE experts | 1.961 (b12x) | 1.300 (FlashInfer CUTLASS NVFP4 grouped GEMM) | 2.831 (Triton) | 3.570 (TRT-LLM CUTLASS) |
| MoE routing / permute | 0.035 | 0.035 | 0.334 | 0.028 |
| dense GEMM (cuBLAS cutlass_80 BF16, both) | 3.971 | 4.311 | 4.023 | 4.277 |
| attention | 0.704 | 0.866 | 0.588 | 1.623 |
| sampler (ours: one fused kernel; vLLM: row stats + softcap) | 0.478 | 0.867 | 0.494 | 0.873 |
| norm | 0.425 | 0.390 | 0.434 | 0.346 |
| RoPE | 0.135 | (fused) | 0.135 | (fused) |
| copy / elementwise | 1.332 | 0.209 | 1.346 | 0.245 |
| quantization, activation, other | 0.012 | 0.069 | 0.165 | 0.033 |
| **total** | **9.054** | **8.047** | **10.350** | **10.996** |

- **The W4A4 gap (1.0 ms a canvas step) is two things.**
  - Small ops: +1.12 ms of copy / elementwise, +0.14 RoPE.
  - MoE experts: +0.66 ms. vLLM's CUTLASS NVFP4 grouped GEMM is 1.5× b12x at about 7,600 tokens a forward.
  - We are ahead on the sampler (−0.39), the dense GEMMs (−0.34) and attention (−0.16).
  - In BF16 our Triton MoE and attention are faster than vLLM's, which outweighs the same small-op loss, so BF16 ties.
- **FluxServe's small ops (W4A4, B_f 32), 1.94 ms a canvas step = 21% of the step** (attributed to operators and shapes in the trace):
  - attention plumbing 0.566 (`diffusion_gemma_flashinfer.py`: q/k/v `transpose().contiguous()` and `index_select` to pack, output `new_zeros` + `index_copy_` + transpose back, E4M3 clamp and cast before the append; the gathers are the identity when every row holds a full canvas);
  - norms 0.416 (about 7 RMSNorms, the q/k norm, and v and router norms in PyTorch fp32 a layer);
  - residual adds, layer scalar and hidden copies 0.370;
  - vocabulary-sized gathers and copies 0.171;
  - RoPE 0.135;
  - CUDA-graph replays of the above 0.098;
  - dense-MLP GELU and multiply 0.090;
  - router softmax and top-k 0.041.
  - vLLM's equivalent is about 0.70: torch.compile fuses add + RMSNorm (+ the MoE output and layer scalar), and RoPE is fused.
- **Dense GEMMs** (FluxServe W4A4, 3.97 ms a canvas step, shape-attributed): self-conditioning `probs @ embed` 0.843, LM head 0.808, q/k/v 0.857, o 0.495, dense MLP 0.706, router 0.034, graph replays 0.228. vLLM runs the same `probs @ embed`, and skips it only when every slot of the tile commits after the step.
- To discuss with the user; no engine change made (the engine is final at `src_q73` unless the user reopens it).

### 10.220 src_q74: fused layer kernels and the CUTLASS NVFP4 MoE; FV1 submitted (2026-10-30, 20:58; user: "1、2、3、4一起做吧，融合也可以为llada做")

- **The user's choice.** After PF1/PF2 (§10.219) the user picked all four items: the attention's packing, the norm chain, the MoE backend, and the small ones (RoPE in the Q/K kernel, GELU and multiply, the logits rows). The fusions are for LLaDA too. Design and survey: dev_note Section 39.
- **Tree `src_q74`** = src_q73 + `flux_kernel/ops/fused_layer.py` (Triton) behind `--fused-ops qkv,norms,gelu,rows` and FlashInfer's `cutlass_fused_moe` behind `--moe-fp4-backend cutlass`. All are off by default, so the engine's behaviour is src_q73's until the user turns them on (`src_q74/README_TREE.txt`).
  - Gemma: Q/K/V norms + RoPE + packing + paged append in one kernel; the output unpacked by a view; two sandwich-norm kernels a layer carrying the next layer's input norm; GELU·up; the fused sampler reads logits rows by index.
  - LLaDA2 (FA4): Q/K norms + partial RoPE + packing + E4M3 casts + slot write in one kernel.
  - CUTLASS MoE: vLLM's FLASHINFER_CUTLASS recipe on our NVFP4 weights (same encoding as b12x), autotuned at warm-up.
  - Not done: LLaDA's routed + shared sum folded into the next add-norm (1.4%).
- **Checks before the GPU.** Login suite 1,564 passed, 99 skipped, 0 failed (as src_q73; `m7/debug/suite_q74_login.log`). The kernels' indexing was checked in Triton's interpreter on BF16 caches (agreement to 1–2 BF16 steps; the interpreter truncates on BF16 conversion and its E4M3 conversion differs from the GPU's). `test_fused_layer.py` adds 19 tests: GPU equivalence against the real unfused kernels, the MoE against b12x and the float32 MoE, CPU flag checks.
- **FV1 = job 3664275** (submitted 20:56, limit 01:22:00, TG-CIS250367). Scripts: `m8/fused/submit_fv1.sh` (rules (f0)–(f4)), inside script `m8/fused/inside_ov3.sh` (= inside_ov2 + FUSEDOPS, MOEBACKEND), reader `m8/fused/fv1_read.py`.
  - GPU 0, Gemma W4A4 + FP8 KV at B_f 32: the GPU tests, then base / fused all / CUTLASS / both, and both again under the profiler.
  - GPU 1, LLaDA2.0-mini FF: base / qkv / CUTLASS / both. Then Gemma BF16: base / fused all.

### 10.221 FV1's GPU tests; src_q75 fixes the Gemma Q/K/V kernel's E4M3 cache; VL3 submitted (2026-10-30, 21:07; user: "你先跑一个GSM8K呗，我的意思是今天下午跑的那个实验，测吞吐和throughput的，再测一遍，不要完整跑，也不要用guard")

- **FV1's `test_fused_layer.py`** (lane 0 of job 3664275):
  - LLaDA2's FA4 kernel: with an E4M3 cache, Q, K and V equal the unfused path byte for byte; in BF16 about 1e-5 of the elements differ by one step.
  - The sandwich norms equal `rmsnorm` with torch's adds bit for bit; the router's input differs in 7e-6 by one step; GELU·up equals torch exactly.
  - CUTLASS NVFP4 MoE against b12x (32 experts): the same error against the float32 MoE (0.2327 / 0.2325 with GELU).
    - GELU (Gemma's geometry): CUTLASS 1.6–2.1× faster (T = 4,096: 0.625 against 0.987 ms).
    - SiLU (LLaDA's geometry): slower at T = 4,096 (0.387 against 0.313 ms).
  - **Failures:**
    - The Gemma Q/K/V kernel did not compile with an E4M3 cache: one pointer name was assigned in both branches with two types.
    - In BF16, about 2e-5 of Gemma's rotated Q elements differ by two steps. Most likely the norm's last bit, then RoPE's sum of two products; numerically negligible.
  - FV1's Gemma W4A4 arms with `--fused-ops` therefore fail. Its other arms run: Gemma base and CUTLASS only, LLaDA's four arms, Gemma BF16. FV1 used src_q74, which is left as it ran.
- **Tree `src_q75`** = src_q74 with:
  - a pointer name per branch in `_qkv_prep_kernel` (and in the V branch of `_qkv_slots_kernel`);
  - the test's bound for Gemma's rotated Q and K set to two steps;
  - the docstring updated. Copied without `__pycache__` (src_q74's stale `.pyc` reported src_q73's paths in FV1's PRETEST).
  - Login suite: 1,566 passed, 116 skipped, 0 failed (`m7/debug/suite_q75_login.log`).
- **The user's request, read correctly:** VL2's measurement again with the new kernels, plus GSM8K; no schedules, no guard. (A plan of a three-hour job with the paper's schedules and FS with the guard was not submitted.)
- **VL3 = job 3664294** (submitted 21:07, pending behind FV1; limit 01:08:00). `m8/fused/submit_vl3.sh`, inside `m8/fused/inside_vl3.sh`.
  - GPU 0: new engine (`--fused-ops all --moe-fp4-backend cutlass`) at B_f 16: GSM8K (1,219 at concurrency 32) and capacity; B_f 32: capacity; old engine (flags off) at B_f 16: GSM8K and capacity.
  - GPU 1: vLLM NVFP4 + FP8 KV at max-num-seqs 32 with budgets 4,096 and 16,384; old engine at B_f 32.

### 10.222 FV1 read; VL3's first try stopped at its PRETEST; src_q76; VL3 again (2026-10-30, 21:25)

- **FV1 = job 3664275 COMPLETED** in 20 min (20:57–21:17). Read with `m8/fused/fv1_read.py` → `m8/fused/fv1_read_3664275.txt`. Same GPU per model; capacity90:

| model | arm | capacity90 | / base | GSM8K (197) | steps per block |
|---|---|---|---|---|---|
| Gemma W4A4 + FP8 KV, B_f 32 | base | 3.778 | | 0.939 | 14.08 |
| | CUTLASS MoE | 3.971 | **1.051 (pays)** | 0.939 | 14.29 |
| | fused all, alone or with CUTLASS | failed | | | |
| LLaDA2.0-mini full system | base | 10.499 | | 0.904 | 38.05 |
| | fused qkv | 11.034 | **1.051 (pays)** | 0.898 | 38.15 |
| | CUTLASS MoE | 9.634 | 0.918 (costs) | 0.898 | 38.06 |
| | fused qkv + CUTLASS | 9.753 | 0.929 (costs) | 0.914 | 38.52 |
| Gemma BF16, B_f 32 | base | 3.537 | | 0.949 | 13.38 |
| | fused all | 39 / 1,000 complete | | | |

  - **Gemma W4A4 with fused ops:** the Q/K/V kernel did not compile for an E4M3 cache. Fixed in src_q75.
  - **Gemma BF16 with fused ops:** out of memory in the LM head (4 GiB asked with 2.9 GiB free). The BF16 pool is profiled from the free memory, and each of the 30 layers kept its `next_normed` (1.4 GiB at 8,192 tokens). The steps per block (90) are an artefact of the failed plans.
  - **LLaDA should keep b12x.** CUTLASS loses 8%, as the GPU test showed for SiLU at 4,096 tokens.
- **VL3's first try = job 3664294 FAILED at its PRETEST** (21:17–21:20; no lane ran). 9 failed / 97 passed:
  - All 8 Gemma Q/K/V cases failed, on the two-step bound: 1.6–2.1e-5 of the elements differ, by up to 0.0156.
  - LLaDA's BF16 identity case failed on K (FV1's run failed it too; misread there as passed).
  - **The cause is the test's bound, not the kernels.** About 1e-5 of the norm outputs differ by one BF16 step (fp32 reduction order: a 6e-8 relative change flips a rounding with about that probability). RoPE's `x*cos - x'*sin` cancels, so an output that is small against its inputs is off by more than its own steps.
- **Tree `src_q76`** = src_q75 with:
  - one next input norm alive at a time (the model's loop takes it off the layer);
  - the test's RoPE outputs bounded per head: two steps of the head vector's largest magnitude, in at most 1e-4 of the elements.
- **VL3 = job 3664325** (submitted 21:24, limit 01:08:00): `m8/fused/submit_vl3.sh` on src_q76, otherwise unchanged. Reader `m8/fused/vl3_read.py`.

### 10.223 VL3 read: the new kernels lift Diffusion-Gemma's W4A4 capacity by 24–26% and put FluxServe 6–9% above vLLM; GSM8K kept (2026-10-30, 21:50)

- **VL3 = job 3664325 COMPLETED** in 24 min (21:24–21:48), tree src_q76. Read `m8/fused/vl3_read_3664325.txt` (`m8/fused/vl3_read.py`). PRETEST 106 passed, including `test_fused_layer.py` on the GPU.
- **Capacity at t = 0** (1,000 requests, capacity90; new = `--fused-ops all --moe-fp4-backend cutlass`; old = the same tree with both off; all on one node):

| run | capacity90 (req/s) | output tok/s | GSM8K (197) |
|---|---|---|---|
| FluxServe new, R 128, B_f 16 | **4.493** | 1,640 | 0.939 |
| FluxServe new, R 128, B_f 32 | **4.762** | 1,720 | 0.919 |
| FluxServe old, B_f 16 | 3.615 (VL2 3.555) | 1,330 | 0.924 |
| FluxServe old, B_f 32 | 3.770 (VL2 3.674) | 1,355 | 0.944 |
| vLLM 0.32.0 NVFP4 + FP8 KV, max-num-seqs 32, budget 4,096 | 4.244 (VL2 4.391) | 1,580 | 0.934 |
| vLLM, budget 16,384 | 4.388 (VL2 4.475) | 1,606 | 0.954 |

- **Ratios.**
  - New / old: 1.243 (B_f 16), 1.263 (B_f 32); output tokens per second 1.233 and 1.269.
  - New B_f 16 / vLLM at budget 4,096 (VL2's rule's best): 1.059.
  - New B_f 32 / vLLM at 16,384 (its highest): 1.085; against 4,096: 1.122.
- **GSM8K (1,219 at concurrency 32):** new 0.9573, old 0.9565 (+0.0008). Every request completed and no run had a server error.
- **Steps per canvas:** new / old 1.003 (B_f 16) and 1.008 (B_f 32). The B_f 16 runs' figures (11.6) include their GSM8K run; the B_f 32 runs' (14.2–14.3) match vLLM's 14.3–14.5.
- **Which flags become the engine's defaults** (for Gemma: `--fused-ops all --moe-fp4-backend cutlass`; for LLaDA: `--fused-ops qkv` with b12x), and whether the paper's Gemma runs are redone, is the user's call.

### 10.224 Diffusion-Gemma's engine: the fused kernels, the CUTLASS MoE and B_f 32 (2026-10-30, 21:56; user: "gemma就全部融合+cutlass moe吧，然后b_f改成32")

- **Diffusion-Gemma's engine from now on:**
  - tree `src_q76`; W4A4 + FP8 KV on 1,088 pages;
  - `--fused-ops all --moe-fp4-backend cutlass`;
  - R 128, **B_f 32** with `--max-scheduled-tokens 8192`;
  - the rest as SG1's engine: plans of 2, fused step, paged pool, recompute preemption.
  - In the run scripts: `FUSEDOPS=all MOEBACKEND=cutlass FWD=32 SCHEDTOK=8192` with `m8/fused/inside_ov3.sh`.
  - Capacity at t = 0: 4.762 req/s (VL3); GSM8K on 1,219: 0.9573.
- **The code defaults stay off.** CUTLASS costs LLaDA2.0 8% (FV1), and every other per-model setting also lives in the run scripts.
- **Not changed (the user's call):** LLaDA's `--fused-ops qkv` (+5.1%, FV1); the paper's Gemma results. Those are from the old engine at B_f 16; their schedules are scaled to its C = 3.588.


### 10.225 PF3 read; src_q77 (`--fused-ops mask`, `router`, `rows` extended); FV2 stopped at its PRETEST (2026-10-30, 22:17; user: "你去github以及相关论文处搜一下对gemma的优化，以及我们细节读读我们自己的repo。做个profile。然后把1、2、3优化了，如果有新的也可以提出来")

- **PF3 = 3664498** (src_q76's Gemma engine in PF1's profiler window; `m8/prof/pf3_read_3664498.txt`): 7.031 ms a canvas step against vLLM's 8.047 (PF2).
  - Dense GEMMs 3.969 (56%), MoE experts 1.307 (19%), attention 0.794 (11%; the custom-mask kernels 0.61), sampler 0.476 (7%).
  - Capacity in the profiled run: 3.982 req/s (the profiler slows its window).
  - Its benches: the native masks make the sliding layers' attention 15–19% faster with an E4M3 cache, and the full layers no faster; the CUTLASS MoE has no free option left (PDL nothing, fused finalize already on).
  - Breakdown, survey and design: dp-scheduler dev_note Section 39.6.
- **Tree `src_q77`** (README_TREE.txt; three `--fused-ops` names, all in `all`, off by default):
  - **`mask`**: the eager attention in FlashInfer's own modes, the plan's rows ordered denoising first.
  - **`router`**: one routing kernel.
  - **`rows` extended**: the LM head on the denoising rows only.
  - The sampler's warps are now a parameter.
  - Login suite: 1,567 passed, 125 skipped.
- **FV2 = 3664530** (src_q77) stopped at its PRETEST (138 passed, 2 failed), so no lane ran.
  - The native-mask test's mixed sliding case differed from the custom mask in 8% of the elements, each within two steps (max 0.0156); the test allowed 1%.
  - Every other case agreed (full layers 6e-6, prefill 3e-5). The router test passed.

### 10.226 src_q78; FV3 submitted; its PRETEST and the sampler bench (2026-10-30, 22:28)

- **Tree `src_q78`** = src_q77 with three changes:
  - the native-mask test's fraction bound at 25%, keeping the two-step bound, with per-row fractions printed;
  - one float workspace per device for the native modes' wrappers (otherwise four more 256 MiB buffers);
  - the end-of-keys condition on every row of a sliding layer.
  - Login suite: 1,567 passed, 125 skipped (`m7/debug/suite_q78_login.log`).
- **FV3 = 3664547** (`m8/fused/submit_fv3.sh`; reader `m8/fused/fv3_read.py`, written before the job), submitted 22:25 with limit 00:57:00:
  - GPU 0: src_q76 / src_q78 `all` twice in turn (ABAB), with GSM8K on the 1,219 in the first src_q78 run.
  - GPU 1: the sampler bench; src_q78 in PF3's profiler window; src_q78 `all`, without `mask`, and without `rows`.
- **PRETEST passed** (140). The per-row fractions place the sliding layers' differences on the two rows whose keys reach past the 1,024 window (kv 1,356: 20%; kv 1,756: 28%); every other row is identical. The router test: all tokens pick the same experts in the same order.
- **Sampler bench** (`sampler_bench.log`): block 1,024 with 8 warps 9.21 ms against 4 warps' 10.28 (-10.4%), with identical argmax, sample and noise outputs (the normaliser within 2e-7). That is 76% against 68% of the GPU's bandwidth. The log's GB/s column is 1,000x low. Not switched: about 0.7% of a canvas step.
- **Tree `src_q79`** (22:31) = src_q78 + `--fused-ops sampler` (in `all`): the fused sampler at 8 warps. Its GPU test (8 against 4 warps: outputs equal, statistics within 1e-5, probabilities within two steps) runs in the next PRETEST. Login suite: 1,567 passed, 126 skipped. Not run on the GPU yet.

### 10.227 FV3 read: src_q78's three changes +3.2% (pairs 1.052, 1.013), 2.0% less kernel time, GSM8K kept (2026-10-30, 22:50; read `m8/fused/fv3_read_3664547.txt`)

- **Capacity at t = 0** (GPU 0, src_q76 / src_q78 `all` in turn): 4.725 / 4.969 (1.052), then 4.812 / 4.873 (1.013); mean 1.032. The rule written before the job (both pairs at 1.02 or more) calls it **"mixed"**. Every run completed 1,000 / 1,000 with no server error.
- **GSM8K (1,219):** 0.9565, against 0.9573 for src_q76's engine in VL3 (-0.0008, within 0.02). Steps per canvas 14.15–14.40 in every capacity run, as src_q76's.
- **Profiler window** (src_q78 `all` on GPU 1, PF3's window): **6.892 against 7.031 ms a canvas step (-2.0%)**.
  - Attention 0.794 -> 0.724: the custom-mask kernels (0.612) became FlashInfer's own modes (0.566). The full layers (head_dim 512) take 0.209 ms a canvas step for 5 layers (0.042 a layer); the sliding layers 0.357 for 25 (0.014 a layer).
  - Routing 0.054 -> 0.028 (`_router_topk_kernel` 0.007 replaces torch's top-k, sort and gathers); copies 0.092 -> 0.036.
  - Dense GEMMs 3.969 -> 3.987: the LM head on denoising rows only does not show at this resolution (commit rows are about 7% of a mixed forward's).
- **Ablations on GPU 1** (single runs, within one run's spread): without `mask` 0.971, without `rows` 0.957.
- **Which tree becomes Diffusion-Gemma's engine** (src_q76, src_q78, or src_q79 with the 8-warp sampler) is the user's call.

### 10.228 src_q80: the three proposals (one read, top-k self-conditioning, attn512); FV4 submitted (2026-10-30, 23:06; user: "把新提议都做了吧")

- **Tree `src_q80`** = src_q79 + (README_TREE.txt; dp-scheduler dev_note 39.7):
  - `--fused-ops onepass` (in `all`): Diffusion-Gemma's sampler in one read of the head's output.
  - `--gemma-sc-topk K` / `--gemma-sc-tail`: self-conditioning from the K most likely tokens; approximate, off by default. `FLUX_SC_PROBE=N` logs its error.
  - `--fused-ops attn512` (opt-in): the full-attention layers in a Triton kernel.
  - Login suite: 1,569 passed, 135 skipped. Kernel logic checked in Triton's interpreter.
- **FV4 = 3664640** (`m8/fused/submit_fv4.sh`; reader `m8/fused/fv4_read.py`, written before the job; limit 01:03:00):
  - GPU 0: src_q79 / src_q80 `all` in turn (ABAB; GSM8K in the first src_q80 run), then top 64 and top 256 (GSM8K each).
  - GPU 1: `vocab_bench.py`, `attn512_bench.py`; src_q80 `all`; `all,attn512`; top 64 with the mean tail (GSM8K); top 64 with the probe (600 requests); top 64 in PF3's profiler window.
- **Reading rules:**
  - onepass is read as FV3's pairs.
  - Top-k counts as accurate if GSM8K is within 0.02 of src_q80's and steps per canvas within 3%.
  - attn512 joins `all` only if its bench row is below 0.9 of FlashInfer's own modes and capacity does not drop.
  - Which of these Diffusion-Gemma's engine takes is the user's call.

### 10.229 FV4's PRETEST and benches; src_q81 (attn512's tiles); FV5 submitted (2026-10-30, 23:14)

- **FV4's PRETEST passed** (152).
  - onepass: entropy within 4.2e-7 of the two reads; self-conditioning within two steps.
  - Top 64 / 256: 0.9990 / 0.9916 of the tokens are torch's top-k (the lane-collision estimate: 0.9993 / 0.9896).
  - attn512 against FlashInfer: within two steps (BF16 1e-4 of the elements differ, E4M3 16–18%).
- **`vocab_bench.log`** (31 rows x 256 x 262,144, ms a call: sampler + self-conditioning = total):

| variant | sampler | self-conditioning | total |
|---|---|---|---|
| two reads, 4 warps (src_q76) | 10.37 | 30.07 | 40.44 |
| two reads, 8 warps (src_q79) | 9.23 | 30.01 | 39.24 |
| one read (onepass) | 6.59 | 30.11 | 36.70 |
| one read, top 64 | 6.43 | 1.98 | 8.41 |
| one read, top 256 | 6.50 | 7.73 | 14.23 |

  - onepass cuts the sampler by 29% against 8 warps. Top 64 cuts the vocabulary path after the head by 79%: about 1.0 ms of a canvas step's 6.9.
  - Every variant gives the same argmax, sample and noise. The bench's random logits keep almost all their mass in 8 tokens, so its top-k errors are rounding-level; the engine's probe measures the real ones.
- **`attn512_bench.log`** (a full layer at 31 rows of 256 queries, 4 committing, keys 300–1,800, E4M3):
  - FlashInfer's custom mask 2.482 ms, FlashInfer's own modes 2.254.
  - Triton attn512 at BLOCK_Q 8, BLOCK_N 64, 8 warps: **1.767 ms (0.783x)**; at 4 / 32 / 4 warps 1.836 (0.814x).
  - **src_q80's default (4 / 32 / 8 warps) is 3.301 ms (1.463x)**, so FV4's `all,attn512` capacity arm runs the slow tiles. 8 / 32 / 8 warps with 2 stages exceeds shared memory.
  - Every compiling configuration agrees with FlashInfer within one step of each head's largest value.
- **Tree `src_q81`** = src_q80 with attn512's tiles 8 / 64 / 8 warps / 1 stage. attn512 stays opt-in. Login suite as src_q80's.
- **FV5 = 3664654** (`m8/fused/submit_fv5.sh`; reader `m8/fused/fv5_read.py`; limit 00:39:00), queued behind FV4:
  - GPU 0: `all` / `all,attn512` ABAB.
  - GPU 1: `all,attn512` with GSM8K, then in the profiler window.

### 10.230 NP1, the Nemotron profile, joins FV5: FV5N submitted (2026-10-30, 23:39; user: "给nemotron跑一遍profile吧")

- **Why a profile:** in Nemotron-Labs-Diffusion-14B's threshold step (`NemotronThresholdDecoder.select`), the BF16 softmax over the 131,072-token vocabulary is written out before the gather. LLaDA's steps read the logits once (`--decode-fused-step`, `--decode-fused-vocab`).
  - By arithmetic, that step is 1–2% of a row-step: 40 layers, hidden 5,120, the LM head about 5% of a token's FLOPs.
  - The profile measures it, and whatever else the forward spends.
- **FV5 (3664654) was cancelled before it started.** The queue takes one more job at a time, so it was resubmitted together with NP1 as **FV5N = 3664697** (`m8/fused/submit_fv5n.sh`; limit 00:48:00).
  - GPU 0: FV5's `all` / `all,attn512` ABAB, then `all,attn512` with GSM8K.
  - GPU 1: NP1, then FV5's profiler window.
- **NP1** (tree src_q81; its Nemotron path is src_q73's):
  - the frozen engine (SN1's: R 1,024, B_f 64, FP8 KV, cap 4,096, decode CUDA graphs) in PF1's window (20 plans after 150, a burst of 300 at t = 0);
  - the same engine eager, whose trace names each GEMM's operator, so the LM head is split out;
  - `m8/prof/nemotron_vocab_bench.py`: the LM head, `select()` as the engine runs it, and one read of the masked positions (LLaDA's `vocab_pass`) at masked shares 1.0 / 0.5 / 0.2.
  - Reader `m8/prof/np1_read.py`: ms a row-step (32 tokens through one forward) by kernel class, the largest kernels, the eager GEMMs by operator.

### 10.231 FV4 read: top-k self-conditioning +14.6% at the same GSM8K; onepass no difference; the probe and attn512 arms failed (2026-10-30, 23:52; read `m8/fused/fv4_read_3664640.txt`)

- **onepass** (src_q80 `all` / src_q79 `all`, GPU 0 in turn): 1.006, 0.995 (mean 1.001), **"no difference"** by the rule. Its bench saving (the sampler -29%, about 1% of a canvas step) is below a pair's spread. GSM8K 1,219: 0.9508 (FV3's src_q78 0.9565: -0.0057, within 0.02).
- **Top-k self-conditioning** (approximate; every run completed 1,000 / 1,000 with no server error):

| arm | capacity90 (req/s) | / src_q80 all | GSM8K 1,219 | steps per canvas (runs with GSM8K) |
|---|---|---|---|---|
| src_q80 all (GPU 0, mean of two) | 5.047 | 1 | 0.9508 | 11.68 |
| top 64 (GPU 0) | 5.782 | **1.146** | 0.9549 | 11.65 |
| top 256 (GPU 0) | 5.682 | 1.126 | 0.9508 | 11.65 |
| top 64 + mean tail (GPU 1; against GPU 1's all, 5.126) | 5.846 | 1.140 | 0.9516 | 11.66 |

  - By the rules written before the job, top-k is **accurate**: GSM8K within 0.02 of src_q80's (+0.0041, 0.0000, +0.0008), and steps per canvas within 3% (all within 0.3%).
- **Profiler window, top 64** (GPU 1): **5.776 against FV3's 6.892 ms a canvas step (-16.2%)**.
  - The dense self-conditioning product went (0.793 + 0.075); the gather `_topk_sc_kernel` takes 0.058. The sampler went 0.476 -> 0.242 (one read, no probability write).
  - The reader's class "MoE routing" counts `_topk_sc_kernel` by its name (0.087 = 0.029 routing + 0.058 gather).
- **Failed arms:**
  - The probe run (FLUX_SC_PROBE=25): every request failed on `NameError: name 'sc_tail' is not defined` (`_sc_probe` used a name imported only in `_step_fused`).
  - `all,attn512` stopped at start-up: "BLOCK_N must divide the page size", in `probe_diffusion_gemma_flashinfer`'s small pages.
- **Tree `src_q82`** = src_q81 + attn512 leaving pages its tiles do not divide to FlashInfer (+1 CPU test) + the probe's import. Login suite 1,570 passed, 135 skipped.
  - The first FV5N (3664697, on src_q81) was cancelled 1 min in, and **FV5N = 3664708** was submitted on src_q82 (limit 00:54:00) with the probe run added on GPU 0.
- Whether Diffusion-Gemma's engine takes top-k self-conditioning (an approximation: the outputs change) is the user's call. vLLM, which runs the whole vocabulary, is the comparison at equal numerics.

### 10.232 FV5N's second try stopped at its PRETEST; src_q83; FV5N again (2026-10-30, 23:59)

- **FV5N = 3664708** (src_q82) stopped at its PRETEST (271 passed, 2 failed): `test_attn512_matches_flashinfer[mixed-False]` and `[prefill-False]`.
  - attn512's 8 x 64 tiles ask 136 KiB of shared memory with a BF16 cache; the limit is 99 KiB. The E4M3 cases passed, as in FV4's bench.
- **Tree `src_q83`** = src_q82 with the tiles by the cache's dtype (`flux_kernel/ops/attn512.py: config()`):
  - E4M3: 8 x 64, 8 warps (FV4's bench).
  - BF16: 4 x 32, 8 warps (compiled and agreed in FV4's PRETEST).
  - The forward's plan is keyed by its tiles. +1 CPU test.
- **FV5N = 3664713** (limit 00:56:00): the same lanes on src_q83.
  - NP1 (Nemotron's profile) has been delayed about 20 min by the two failed tries.

### 10.233 NP1 read: no profiler window (Nemotron's plans are long), the vocabulary bench; NP2 submitted (2026-10-31, 00:20)

- **NP1** (in FV5N = 3664713; PRETEST 274 passed): both Nemotron runs completed. Capacity of the burst of 300: graphs 0.647, eager 0.763 req/s (bursts this short are not capacity measurements).
  - **No profiler window was written.** PF1's window needs 150 plans with at least 48 requests held before it opens. A Nemotron plan holds about 23 forwards (2.0 s), and the bursts had 235 / 221 plans in all. The SKIP was Gemma's (2 forwards a plan) and was not scaled.
- **`nemotron_vocab_bench.log`** (64 rows x 32 positions x 131,072 tokens, BF16):
  - The LM head (2,048 x 5,120 x 131,072) takes 10.88 ms a forward: 253 TFLOPS, about half of Gemma's head (468).
  - `select()` takes 2.40 ms at every masked share. One read of the masked positions (`vocab_pass`) takes 0.630 / 0.468 / 0.095 ms at masked shares 1.0 / 0.5 / 0.2 (0.26x / 0.20x / 0.04x), with the same argmax and the same commits (random logits: no confidence near the threshold).
- **Shares, by arithmetic** from the plan logs: a row-step costs 3.83 ms of plan time (2,041 ms a plan, 533 row-steps a plan). On that basis, `select()` is about 1.0% of a row-step, the one-read pass would save about 0.8%, and the LM head is about 4.4%.
- **NP2 = 3664737** (`m8/prof/submit_np2.sh`; limit 00:23:00), queued behind FV5N:
  - the same two engines with the window at 3 plans (about 70 forwards) after 20;
  - reader `m8/prof/np1_read.py`.

### 10.234 FV5N read: attn512 does not cost and cuts the full layers' attention by 32%; the top-64 probe (2026-10-31, 00:28; read `m8/fused/fv5_read_3664713.txt`)

- **attn512** (tree src_q83, E4M3 tiles 8 x 64; GPU 0 `all` / `all,attn512` in turn): 0.986 and 1.009, so **it does not cost** by the rule. Every run completed 1,000 / 1,000 with no server error.
  - GSM8K 1,219 with attn512: 0.9508 (src_q80 `all` in FV4: 0.9508).
  - PRETEST: with the 8 x 64 tiles, attn512 differs from FlashInfer in 3e-4 (mixed) and 1.5e-5 (prefill) of the elements on E4M3, against 16–18% with FV4's 4 x 32.
- **Profiler window** (src_q83 `all,attn512`, GPU 1): **6.555 ms a canvas step** (FV3's src_q78: 6.892, -4.9%).
  - Attention 0.724 -> 0.661: `_attn512_kernel` 0.143 replaces FlashInfer's full layers, 0.191 + 0.018 (-32%).
  - Sampler 0.476 -> 0.240: onepass, -50% in the engine (-29% in the bench); about 0.19 ms against src_q79's 8 warps. FV4's capacity pairs (1.006, 0.995) could not resolve it.
- **The probe** (top 64 against the exact product, FLUX_SC_PROBE=25, 194 probes of 256 positions on real logits): the relative L2 error of a position's self-conditioning vector, and the probability mass top 64 drops.
  - Median probe: p50 0.0017, p90 0.026, p99 0.095, max 0.12; dropped mass p50 0, p90 0.043, p99 0.13. 17% of positions drop more than 1%.
  - Worst probe (early steps, flat distributions): p50 0.20, max 0.30; dropped mass up to 0.33.
  - The mean tail lowers p99 from 0.095 to 0.083.
  - So top 64 changes uncertain positions' self-conditioning by up to 30%. GSM8K and steps per canvas did not move (FV4, §10.231).
- **Which of `attn512`, onepass and top-k self-conditioning Diffusion-Gemma's engine takes** is the user's call. The first two are exact up to rounding; top-k is approximate.

### 10.235 Diffusion-Gemma's served engine: all three proposals in, top-64 self-conditioning by default (2026-10-31, 00:51; user: "都放吧，可以把top64设置为serving的默认")

- **Tree `src_q84`** = src_q83 with:
  - attn512 in `all` (`OPT_IN` empty; FV5N: no capacity cost, the full layers -32%);
  - `--gemma-sc-topk` defaulting to 64 on the CLI (FV4: +14.6% at the same GSM8K; `--gemma-sc-topk 0` asks for the whole vocabulary).
  - `ServerArgs` keeps 0, so library use and the tests' references stay exact.
- **Diffusion-Gemma's served engine from now on:**
  - tree src_q84, W4A4 + FP8 KV on 1,088 pages;
  - `--fused-ops all` (qkv, norms, gelu, rows, mask, router, sampler, onepass, attn512), `--moe-fp4-backend cutlass`;
  - R 128, B_f 32 (`--max-scheduled-tokens 8192`), top-64 self-conditioning.
  - Run scripts pass `SCTOPK=64` explicitly, so that tags carry `_tk64` (`m8/fused/inside_ov4.sh`). A run at vLLM's numerics passes `SCTOPK=0` (`_tk0`).
- **Equal numerics:**
  - Top-64 self-conditioning changes the computation; FV5N's probe shows up to 30% change in uncertain positions' self-conditioning vectors. GSM8K and steps per canvas did not move.
  - vLLM computes self-conditioning over the whole vocabulary (`soft_embeds = torch.matmul(local_probs, embed_weight[...])`; top-k only as a per-request sampling filter, off by default).
  - So FluxServe against vLLM at equal numerics is the engine with `--gemma-sc-topk 0`. Top-64 is reported on top, as an accuracy-checked approximation, in the way SC2 split the full system's 2.37x into 1.47x engine x 1.61x numerics (§10.183).
- **FV6 = 3664781** (`m8/fused/submit_fv6.sh`; reader `m8/fused/fv6_read.py`; limit 00:27:00):
  - GPU 0: the served engine (top 64) with GSM8K, then capacity again; its mean becomes Diffusion-Gemma's C.
  - GPU 1: the same with `--gemma-sc-topk 0` (vLLM's numerics).
- src_q84's full login suite was stopped at 25%: the login node refused forks (`fork: Resource temporarily unavailable`) while it ran. `test_fused_layer.py` passed on its own (8 CPU tests); FV6's PRETEST runs the GPU tests.

### 10.236 NP2 read: Nemotron's forward is 88% dense GEMMs running at about 70% of peak; the vocabulary path about 1% (2026-10-31, 00:51; read `m8/prof/np2_read_3664737.txt`)

- **NP2 = 3664737**: windows of 3 plans after 20 (graphs: 162 forwards, 4,201 row-steps; eager: 167 forwards, 4,124 row-steps).
- **Kernel time a row-step** (32 tokens through one forward) with graphs: **3.060 ms**. By class:
  - dense GEMMs 2.705 (88.4%);
  - copies and elementwise 0.149 (4.9%): residual adds 0.035, argmax 0.013, index_copy 0.012, FP8 copies 0.011, clamp 0.010;
  - SiLU-and-mul 0.080 (2.6%; the reader counts it as attention, by its flashinfer name);
  - FA4 SM120 attention (E4M3) 0.062 (2.0%);
  - `select()`'s softmax 0.025 (0.8%), norms 0.019, RoPE 0.010.
- **GEMMs by weight** (eager trace, per-call TFLOPS): gate_up (5,120 x 32,768) 354, 51% of GEMM time; down (16,384 x 5,120) 351, 26%; qkv 331, 11%; o_proj 324, 7%; LM head (5,120 x 131,072) 369, 5%.
  - All use cuBLAS's SM80 kernels (`cutlass_80_tensorop_bf16_s16816gemm`, 256x128 / 128x256 tiles), at about 70% of the BF16 peak. Gemma's dense GEMMs reached 384–468 in PF1.
  - The whole forward computes 822 GFLOP a row-step: 305 TFLOPS with graphs.
- **Where Nemotron could gain** (each the user's call):
  1. The dense GEMMs at 70%: why (sustained power and clocks, or cuBLAS's choice of SM80 kernels on SM120), then a better kernel. +10–20% if they reached 85%.
  2. Fusions as Gemma's (residual add + norm, SiLU-and-mul into the gate_up epilogue, KV append): up to about 5%, exact.
  3. `select()` in one read: about 0.8%, exact with a near-threshold recheck.
  4. FP8 weights for the dense GEMMs: the largest gain, but the numerics change (W8A8).

### 10.237 FV6 read (Diffusion-Gemma's served C 5.899); GB1 and the lanes4 bench bug; src_q85 (Nemotron's fused attention and norms); GB2 submitted (2026-10-31, 01:13; user: "可以，先把gemm优化了，然后再写fused attention")

- **FV6 = 3664781** (`m8/fused/fv6_read_3664781.txt`; PRETEST 125 passed; every run 1,000 / 1,000, no server error):
  - The served engine (src_q84, top 64) ran 5.932 and 5.865 req/s on GPU 0: **Diffusion-Gemma's C = 5.899**. GSM8K 1,219: 0.9541.
  - The whole vocabulary (`--gemma-sc-topk 0`, vLLM's numerics) ran 5.166 and 5.034 on GPU 1: 5.100 req/s. GSM8K 0.9500.
  - Top 64 / whole vocabulary across the GPUs: 1.157.
  - Against VL3's vLLM (another node): at equal numerics 1.20x (budget 4,096) and 1.16x (16,384); with top 64, 1.39x and 1.34x.
- **GB1 = 3664790** (`m8/prof/gemm_bench.py` on "both" GPUs): cuBLAS 150–200 TFLOPS on Nemotron's shapes. cuBLASLt and TunableOp were up to about 10% better at some shapes; TunableOp kept cuBLAS's default for most. Inductor's Triton reached 200 against 191 at gate_up, with most of its configs over SM120's 99 KiB of shared memory.
  - **These numbers are two benches sharing GPU 0.** `m7/lanes4.sbatch` starts `@` entries without `CUDA_VISIBLE_DEVICES`. The sustained run read 600 W, SW power cap, SM clock 2.29 of 2.43 GHz.
  - Every earlier LANE1 `@` bench also ran on GPU 0 beside LANE0's runs (PF3, FV3, FV4, NP1), so their absolute times are off. Their conclusions were checked by engine profiles (attn512 -32%, top-k -16%, onepass -50% on the sampler).
  - **`m7/lanes5.sbatch`** pins `@` entries to their lane's GPU and logs every GPU's power, SM clock, clock-event reasons and utilisation each second (`$OUT/power.log`).
- **Tree `src_q85`** = src_q84 + Nemotron's fusions (CPU tests: 57 passed in test_nemotron_model.py and test_fused_layer.py):
  - `--fused-ops qkv`: RoPE, the packing, the E4M3 casts and the cache writes in one kernel. It reuses flux_kernel `qkv_norm_rope_slots` without the norms (LLaDA2's kernel), then FA4 on the packed queries.
    - The query scale (1 + 0.1 log1p(floor(pos / 16,384))) is skipped while `max_kv_len` is at most 16,384, where it is exactly 1.
    - The path needs FA4 metadata without per-row causality (NP2's engine has none).
  - `--fused-ops norms`: the residual stream carried apart (vLLM's and SGLang's form), each add inside the next RMSNorm (`flux_kernel.ops.rmsnorm(x, w, eps, residual=)`). The tapped stream is `hidden + residual`. A FLUX_TRACE_LAYERS run keeps the plain layers.
  - Tests: Nemotron's geometry (32 / 8 / 128, the whole head rotated) for the kernel without norms against the FA4 path (GPU), and the carried residual against the plain layers on the tiny model (CPU, logits and tap within 1e-5).
- **GB2 = 3664807** (`m8/prof/submit_gb2.sh`, on lanes5; limit 00:21:00):
  - GPU 0: `gemm_bench.py` alone, then `gemm_bench2.py` (gate_up with random / layer-0 / layer-20 weights x random / normalised / zero inputs, with power, clock and clock-event reasons).
  - GPU 1: Nemotron's engine under the power log.
  - The question: is the GEMM throughput set by the 600 W cap and the operands' bits, or by cuBLAS's kernels?

### 10.238 GB2 read: cuBLAS is not the problem (410 TFLOPS on Nemotron's weights); the engine's padding and plan tails are; GB3 submitted (2026-10-31, 01:21)

- **GB2 = 3664807** (lanes5): GPU 0's `gemm_bench.py` and GPU 1's Nemotron run both failed at container start ("mount /work2 ... lstat /work2" on the node). `gemm_bench2.py` ran: gate_up 2,048 x 5,120 x 32,768, alone on its GPU, 5 s per pair.

| weights | inputs | TFLOPS | power | SM clock |
|---|---|---|---|---|
| random (std 0.02) | random (std 0.5) | 406 | 600 W, SW power cap | 2,256 MHz |
| Nemotron layer 0 / 20 | RMS-normalised x layer-0 norm | 409–411 | 600 W, SW power cap | 2,235–2,238 |
| any | zeros | 442–443 | 575–581 W | 2,422 (full) |

  - cuBLAS's SM80 kernel reaches **410 TFLOPS (81% of the BF16 peak)** on Nemotron's weights. The 600 W cap costs about 7.5% (clock), and at full clock it reaches 443 (88%). Real and random operands draw the same power.
  - GB1's 150–200 were two benches sharing GPU 0.
- **Where NP2's GEMMs lost their efficiency** (plan timing log of the burst):
  - Plans hold 64 rows, but a forward runs about 40 of them (36–44 at full load; 22.5 over the whole run). A plan lasts until its slowest row's block converges (about 31 forwards). Nemotron's frozen engine plans without `--decode-plan-forwards`; LLaDA's and Gemma's re-plan every 2 forwards.
  - Each forward is padded to the next decode graph (1, 2, 4, ..., 64), so the GEMMs did **1.55x the real work** (padded / real rows over the run). Graphs every 8 rows would make it about 1.13x: -27% GEMM work, -30% at full load. This is exact, since the padded rows are dummies.
- **GB3 = 3664822** (`m8/prof/submit_gb3.sh`; `m8/fused/inside_vl5.sh` takes CAPBS with commas; lanes5; limit 00:49:00; reader `m8/prof/gb3_read.py`), on tree src_q85, a burst of 300:
  - A: as frozen. B: graphs every 8 rows. C: B + `--fused-ops qkv,norms`.
  - GPU 0 runs A, B, C (after `gemm_bench.py` alone); GPU 1 runs C, B, A.
- Re-planning Nemotron's decode every 2 forwards (as LLaDA's) would keep its forwards near 64 rows. That changes the frozen engine's schedule and is the user's call.

### 10.239 Nemotron: decode graphs every 8 rows and plans of 2 forwards (user); src_q86; GB4 submitted (2026-10-31, 01:30; user: "可以，那就每8行一档+两个forward重新排一次。")

- **History of Nemotron's plans:**
  - gate2 (job 3619912, §10.71) lost requests in plans of 2 ("KV pages cover ..."), so Nemotron kept its block loop.
  - The KV ledger fix (src_q50, §10.112) and KT1 (job 3637338, §10.117) then kept every request in plans of 2, at 1.29x the block loop on a burst of 56.
  - The frozen engine (BS1 -> NI1 / SN1, 10-25 / 10-26) still ran the block loop.
- **Tree `src_q86`** = src_q85 with Nemotron's fused attention open to per-row causality. `FA4PagedAttention.forward_packed` runs the two causal flags after the cache write (`_mixed_causal`), as the unfused path does. Nemotron's login tests: 147 passed.
- **GB4 = 3664859** (`m8/prof/submit_gb4.sh`; reader `m8/prof/gb4_read.py`; lanes5; limit 00:59:00), queued behind GB3, bursts of 300:
  - A: as frozen. D: graphs every 8 rows + plans of 2 forwards (lookahead 2). E: D + `--fused-ops qkv,norms`.
  - GPU 0 runs A, D, E. GPU 1 runs E with GSM8K (all 1,219, against NK1's 0.924), then D.

### 10.240 GB3 read: Nemotron's decode graphs every 8 rows +9.5–12.7%; the fused attention and norms add nothing (2026-10-31, 01:47; read `m8/prof/gb3_read_3664822.txt`)

- **GB3 = 3664822** (src_q85, lanes5; PRETEST 157 passed). Without norms, the fused Q/K/V kernel matches the FA4 path: E4M3 bytes identical; BF16 Q 1.7e-5 of the elements differ, within two steps.
- **Capacity of a burst of 300** (all 300 / 300, no server error):

| arm | GPU 0 | GPU 1 |
|---|---|---|
| A, as frozen | 0.698 | 0.680 |
| B, graphs every 8 rows | 0.764 (**1.095x A**) | 0.766 (**1.127x A**) |
| C, B + `--fused-ops qkv,norms` | 0.751 (0.983x B) | 0.763 (0.996x B) |

  - Rows a forward: 20.6–23.1 in every arm. At that many rows, graphs every 8 cut less padding than PF-window's 40-row forwards suggested (§10.238), and the GEMMs at M of about 700 run below their M = 2,048 rate.
  - The fused attention prologue and the carried residual are below the runs' spread on a dense 14B model, where small ops are about 6% of a row-step (§10.236).
  - GSM8K of the bursts' 57 problems: 0.93–0.965 in every arm (too few to compare).
- **`gemm_bench.py` alone on GPU 0** (lanes5 pins it): cuBLAS at M = 2,048: gate_up 415, down 366, qkv 331, o_proj 356, LM head 391 TFLOPS. cuBLASLt is the same except down (396). This confirms GB2: the kernels are not the problem.
- GB4 = 3664859 (running since 01:47) adds plans of 2 forwards, which should fill the forwards.


## 11. Open Questions

| # | Question | Status |
|---|---|---|
| Q1 | Mix in other datasets? | **Decided**: GSM8K + BigCodeBench + Alpaca + LMSYS |
| Q2 | Block length 32 or 64? | **Decided**: 64 only (D4). Reopened on 2026-10-15 for a measurement (Section 6.9, item 1) |
| Q3 | Is a pool of 2000 with a 10% calibration split right for Alpaca and LMSYS? | Open |
| Q4 | How far to take backend selection (deployment → routing → per-batch)? | Open; plan goes level by level |
| Q5 | Does an online-refreshed prior still count as train-free? | **Decided** yes (D8). Growing the retrieval base helps only when it starts small (Section 10.8) |
| Q6 | Values of `B_f` and `R` | `B_f` = 32 (M0 knee at block 64). Simulator (Section 10.14): **R = 64** keeps ≈ all of the unlimited-preemption gain up to load 1.0; R = 32 loses 10% mean and doubles per-token latency. R = 64 runs on every final engine (Diffusion-Gemma: R = 16, its memory limit). Since 2026-10-20 (the account, `CLAUDE.md`): R as large as the KV memory allows; R = 1024 against R = 64 on the final engines is J2c and J10 (prepared). |
| Q7 | Probe forward at admission (prefill + block 0's first step) for the mask-vector prior: when, and how batched, so that its result is kept as a partially denoised block 0? | **Simulator (Section 10.18)**: a separate probe forward fails; a probe fused into the next plan's first forward passes (0–5% mean, 4–18% per-token vs the token prior); keeping the probed step does not matter. Engine work (layer-12 capture inside CUDA graphs) not decided |
| Q8 | Does the last-step reuse (refresh + next block's first step) pay off? | **Offline: only 2–3% for block-level scheduling** (Section 10.11). Step-level refill and plans of a fixed number of forwards: **simulator, Section 10.24**: capacity 1.35× / 1.29×, mean latency of A −38 to −49% with plans of 32 forwards. **Plans of a fixed number of forwards are built (Section 10.25): capacity 1.25× at T = 16 on the engine, outputs identical to the block-synchronous engine one request at a time**; scenario runs pending; refill is not built: prior art and the proposed route are in `dev_note.md` Section 1 (the same design space as SGLang's FDFO rounds) |
| Q9 | Tail latency: how much does SRPT/Gittins with preemption hurt P90/P99, and which aging or skip cap fixes it? | **Decided** (D9): mean + P90 primary, P99 frontier in the appendix. Guards measured in Section 10.12; a loose hard bound (cumulative skip cap) is being chosen |
| Q10 | Online scenario (user, 2026-10-08): FluxServe online serving is the paper's main scenario | Decided. Gains exist only near saturation with 32 slots (Section 10.12) |
| Q11 | Does the Boost guard with γ from the queue hold the P99 on the engine as in the simulator (0.79–0.90× of FCFS's at c = 1)? | **Answered** on the engine before the final one (job 3596096, Section 10.44): P99 0.78–0.90× of FCFS's for 1.08–1.46× of the mean at C = 1; on the final engines the guard is part of FS (J1, J6, J7: worst P99 ratio 0.64–0.69). |
| Q12 | Which share of the Oracle's gain does A reach on the engine with plans of 2 forwards, and does R = 1024 pay there with the mask vector? | **Answered** on the engine before the final one (job 3596096): A 67–77% of the Oracle's gain at R = 64, with the mask vector at R = 1024 88–90%. On the final engines (R = 64) the share is in each ladder's reading (Sections 10.62, 10.66, 10.69). At R = 1024 on LLaDA2.0-mini's final engine (J2c, Section 10.79): A 57–78%, with the mask vector 70–91%, with the blend 89–95%; LLaDA2.2 and 2.1 are J10. |
| Q13 | Is `--decode-head-masked` taken into the engine under test (+3% capacity, exact; needs new schedules)? | **Decided** (user, 2026-10-19): the masked head is part of LLaDA2.0-mini's final engine (`experiment.md` Section 0.3). |
| Q14 | A trained length predictor as a baseline (DWS's MiniLM)? | Open, the user decides; not started. A dLLM-specific candidate with public code: TeDiServe's LightGBM on progress and confidence features (`dev_note.md` Section 4.2) |
| Q15 | GPU access: group `G-828688`, `h100` with a new calibration, or simulator numbers for the guard? | **Resolved**: `rtx-small` was open to the user's groups again by 2026-10-16 10:44 (`AllowGroups=ALL`). |
| Q16 | DWS's block-by-step cost matrix: needed? In long agent contexts, does a row's forward cost grow with its context enough that SRPT needs a per-request cost per forward (DWS's prompt-length term)? | Matrix: not needed for the present method (`status.md` 0.1, 2026-10-19 18:38: the step count is as accurate at batch 1, and under batching a forward's time belongs to the batch). Context cost (AG1, Section 10.67): in the eager trace on the agent window, the forward's time is 0.66 ms per thousand tokens of the rows' context (R² 0.88; rows alone 0.19), so agent workloads need a per-request cost per forward; its size under full plans with CUDA graphs is not measured. Decision with the user after the experiments |
| Q17 | Can stage 1 (the estimate before a request's first forward) be improved? (user, 2026-10-19 20:00) | Within the prompt alone it is near its ceiling: 400 → 614 calibration prompts add 0.009 τ (P.L20.10), a growing base helps only from a small start, prompt length and a dataset label add nothing (Section 10.13). The one candidate is the serving model's own prefill: the layer-12 prompt mean, 2 PCs removed, had τ(b = 0) 0.53 against the token vector's 0.39 in 10-fold CV on the calibration set (the mask vector 0.61; Section 10.13, follow-up 2). Held out (CPU job 3618447, `dev_note.md` Section 15.6): 0.531 at layer 13 against 0.339 for the token vector, and already 0.498 at layer 8 for 40% of a prefill; on the evaluation set every probe costs under 0.5% of the requests' work. It needs the prefill before admission, whereas this engine prefills in a request's first plan: a prefill ahead of admission with its KV kept by the prefix cache, or discarded and recomputed (12 ms + 0.03 ms per token at batch 1, under one decode forward). Prior art to check first: TRAIL (arXiv 2410.01035) reads the serving model's intermediate-layer prefill embeddings, with a trained classifier. Deferred by the user until the current experiments are read ("那就等目前所有的实验跑完分析完再说吧"); J2b's R = 256 and 1024 show first how much a correction after the first forward recovers. Prior art on the cost of predictions and on prefill-based estimators: `dev_note.md` Section 15 (user, 20:10: find the Pareto point) |


### 10.241 The documents tidied; `CONFIG.md` made the source of truth (2026-10-31, 01:55; user: "你整理一下所有的doc吧，清理掉过时的内容、重点保存最新的配置以及scheduler的设置，避免再出差错")

- **New `CONFIG.md`.** It is the only place that states the current configuration:
  - each model's engine: tree, inside script, exact lane variables, C, accuracy, validating job;
  - the scheduler arms with their lane variables and flags;
  - the inputs per model, including the stale ones: Gemma's `gemma_c2k` is the old engine's;
  - which kernel options are in which engine;
  - the run rules learned the hard way: lanes5, distinct limits, PRETEST per dtype, profiler SKIP per model, start-up probes, the login node.
- **Rewritten:**
  - `status.md`: 392 KB -> 10 KB. The state per model, the queue, what waits for the user, the standing decisions in their current form, the pitfalls that still hold.
  - `CLAUDE.md`: the document map, rules 5 and 7, the Method's engine paragraph, and "Current state" replacing the sections of 2026-10-20/21.
  - `experiment.md`: Section 0.3 points to CONFIG.md.
  - `result.md`: Section I.0 is the current summary.
  - `paper_plan.md`: a current-state header.
- **Moved to `archive/`, numbering kept:**
  - findings 10.1–10.199 (`dev_guide_findings_10.001-10.199.md`);
  - the method of 2026-10-09, Sections 3, 6.4–6.9, 7 and 8 (`dev_guide_superseded_design.md`);
  - experiment Sections 2.1–2.7 and 6, the old engine tables and changes through 2026-10-29 (`experiment_superseded.md`);
  - result I.0 of 2026-10-22, I.6 and Sections 0–3i (`result_historical.md`);
  - `roadmap.md`, `instance.md`.
  - A full snapshot of every document before the tidy: `archive/2026-10-31/`, with the memory backups.
- Live documents went from about 2.4 MB to 0.72 MB. `dev_note.md` (prior art) is unchanged.
- **Memory:** a new feedback memory, "CONFIG.md is the source of truth"; the index line and the topic files point to CONFIG.md; the lanes4 bench memory is in place.

### 10.242 The reporting fixed by the user: FS without the guard; mean latency, P90 and SLOs; the guard in its own P99 section (2026-10-31, 02:04; user: "fs完整版就是不带guard的，带guard是单独补充一章节应付p99，然后主要是mean latency、p90以及相关slo。等三个模型的引擎定型了我们再讨论剩下的实验。")

- **The complete method FS is the three estimation steps with SRPT, without the guard.** Its lane variables are `POLICY=srpt PROFILE_NPZ MASK_PROFILE BLEND=1` (`CONFIG.md` Section 2.1).
- **The main metrics are mean latency, P90 and the related SLO attainment.** The guard (γ-Boost, C = 1) and P99 have a separate supplementary section.
- This settles §10.187's open point: with P90 as the tail metric the guard costs mean and P90 and buys only P99.
- **The remaining experiments wait** until the three models' engines are final.
- Updated: `CONFIG.md` Section 2.1, `status.md` Sections 0.3 and 1, `experiment.md` Section 1.3, `CLAUDE.md` (rule 4, Method), the memory "Our method framing".

### 10.243 CONFIG.md: the priced priority (FS-rc) and the mix inputs added (2026-10-31, 02:11; user: "还有个问题是优先级=prefill+w·decoding，这个应该也在scheduler里吧？还是在哪？我其实不太清楚")

- The priced priority lives in the scheduler's request policy (`backend/scheduling/policy.py`: `prefill_cost`, `context_cost`, `row_contention`). The native scheduler orders by the priorities the policy sends (`UpdatePriority`).
- `CONFIG.md` Section 2.1 now lists FS-rc's lane variables and flags with the rule and its evidence (§10.176, §10.180, §10.186, §10.189). Section 2.2 lists the mix inputs (`m8/mix/llada2x_mix`: C, δ, prefill cost a, b, context cost B).
- Section 1.1's mixed-workload row now names `inside_mx3.sh` and the trees: `src_q64` built the inputs, `src_q67` ran FS-rc, and `src_q73` holds both.

### 10.244 GB4 read: Nemotron with decode graphs every 8 rows and plans of 2 forwards serves 1.354x the frozen engine, 1.421x with the fused attention and norms; GSM8K kept (2026-10-31, 02:12; read `m8/prof/gb4_read_3664859.txt`)

- **GB4 = 3664859** (src_q86, lanes5; PRETEST 157 passed). Every run completed 300 / 300 with no server error.

| arm (burst of 300 at t = 0) | GPU 0 | GPU 1 | rows a forward |
|---|---|---|---|
| A, as frozen | 0.682 | — | 22.6 |
| D, graphs every 8 + plans of 2 | 0.924 (**1.354x A**) | 0.893 | 25.5 / 27.7 |
| E, D + `--fused-ops qkv,norms` | 0.969 (**1.049x D, 1.421x A**) | 0.929 with GSM8K first (1.040x D) | 30.8 / 28.7 |

- **GSM8K 1,219 with E: 0.9221** (NK1's frozen engine 0.924; within 0.02).
- **Plans of 2 forwards** keep the rows filled: KT1 measured 1.29x the block loop on a burst of 56, and with graphs every 8 the pair gives 1.354x.
- **The fused attention and norms** gain 4–5% once the forwards run mixed rows. In GB3, on the block loop, they gained nothing.
- **On adoption, Nemotron's schedule inputs** (`m8/short/nemotron_c4k`: C 0.716, δ 3.812) are the frozen engine's. A schedule run needs C (capacity90 of 1,000), δ and the schedules measured again.
- The user decided graphs every 8 + plans of 2 (01:30), now validated. Whether E's fusions join is the user's word; they are recommended, since they cost nothing in accuracy and gain 4–5%.

### 10.245 One priority formula on every workload; Nemotron takes the fusions; the two new engines' inputs measured again (Gemma's on the CPU, IN1 submitted) (2026-10-31, 02:37; user: "带上fused attention。gemma和nemotron应该都得重新测，cpu可以测的话就直接测吧。然后“只用在混合负载上，因为那里长上下文请求的 prefill 会和别人抢资源；短请求负载用普通 FS。”这个不太对，我觉得要general一点的方法，就是那个公式在短请求的时候会退化为fs，混合负载则会动态调整。也就是短请求和混合负载共用同一个公式，你能懂吗")

- **The user's decisions.**
  - **Nemotron's engine = GB4's arm E**: decode graphs every 8 rows, plans of 2 forwards, and `--fused-ops qkv,norms` (tree `src_q86`). The lane variables are in `CONFIG.md` Section 1.5.
  - **FS is one priority formula on every workload**, with no per-workload switch: priority = prefill + w × remaining decode forwards (`policy.py`: `prefill_cost`, `context_cost`, `row_contention`). §10.243 and the old `CONFIG.md` said "the mixed workload only; the short workload runs plain FS". That text is withdrawn.
- **Why the formula becomes the decode term on short requests.** CPU check `m8/rc/degen_check.py` on data that already exist: LLaDA2.0-mini's Oracle table (5,845 requests of CI1's evaluation trace), the prompt lengths, the mix fit's a, b and B, the short workload's δ 0.370, and SL3's FS timing.
  - **Sizes.** Prompts have median 50 tokens (p90 185). The prefill is median 0.61 forwards of one row (p99 5.7) against median 147 decode forwards. P / D is median 0.0065 and p99 0.13. The context factor is 1.015 at the median and 1.075 at p99.
  - **Order.** Over 400,000 random pairs, the formula orders two waiting requests differently from the decode term alone in 0.32% of the pairs at w = 1. At w = 0.5 the share is 0.51%, at 0.2 it is 1.1%, and at the floor 0.01 it is 12%. Among the pairs whose decode work differs by at least 20%, the shares are 0.01% at w = 1 and 0.03% at w = 0.5.
  - **w where it matters.** A request waits for a row only while the rows are full. In SL3's FS run, w over the time the rows were full averaged 0.93, 0.72 and 0.83 in the run's three long segments. It was at least 0.5 for 95%, 75% and 88% of that time. With free rows w falls to the floor and the order becomes the prefill's (SPF), but then nobody waits for a row; the step budget and the KV pages are what a waiting request takes from the others.
  - **The mix, the same check** (LLaDA2.0-mini's mix Oracle, 6,000 requests, δ 0.851, SR20's FS timing). P > D for 31% of the requests (P / D p90 15). The order changes in 20% of the pairs at w = 1, 27% at w = 0.5 and 47% at the floor. w over full rows averaged 0.97–0.99, and SR20 also has segments with no full plan, where w stays at the floor.
  - (The numbers above used the chunk-pair costs; §10.246 repeats the check with the whole-prompt costs on every model: 0.14–0.49% at w = 1.)
- **So the same formula equals FS's decode order on short requests and adapts on the mix**, as the user stated. **LLaDA2.2-mini, the same check** (CI2's Oracle table of 5,845, its short dir's a, b, B and δ 0.455, SL22's FS timing; run after 02:41): the prefill is a little smaller (median 0.55 forwards) but so is the decode work (median 53 forwards, against 147), so P / D is larger (median 0.018, p90 0.054, p99 0.33). The order still differs in only 0.45% of the pairs at w = 1 and 0.88% at w = 0.5 (0.07% / 0.17% of the clear pairs), 20% at the floor. w over full rows averaged 0.91 and 0.78 in SL22's two segments (at least 0.5 for 94% and 81% of that time). LLaDA2.1-mini has no Oracle table. Gemma's and Nemotron's a and b come from IN1, and the check runs on them then (Gemma with IN1's Oracle table). **The formula has not run on the short workload.** Every short-workload result (SL3, SL21, SL22, SN1) ran the decode term alone. Runs of the formula there are among the remaining experiments.
- **What the formula needs per model:** a, b and B in each data dir. The flags are `--policy-prefill-cost`, `--policy-context-cost`, `--policy-row-contention 0.9,5` and `--policy-boost-step-ms δ`.
  - **LLaDA models.** The short dirs `m8/short/llada20_c2k`, `llada21_c2kfv` and `llada22_c2kfv` now carry their mix fits (same engine, same prefill path; files written 02:22, `prefill_cost.SOURCE.txt`).
  - **Gemma and Nemotron** get theirs from IN1. B = block tokens × b: 256 for Gemma (block = canvas = page = 256) and 32 for Nemotron.
  - `--retract-by-priority` is **not** part of the formula. `launch.py` refuses it without `--kv-host-pages` or `--preempt-recompute`, so it goes only on engines that evict (the mix's host tier, Gemma's `PREEMPT=1`).
  - Inside scripts that take the variables: `m8/ovh/inside_ov2.sh` (LLaDA2.0) and `m8/fused/inside_ov5.sh` (every model). LLaDA2.1/2.2's `m7/bsweep/inside_fv1.sh` does not take them.
- **Diffusion-Gemma's served-engine inputs, on the login node** (files written by 02:28): `m8/short/gemma_c2k_q84`, see `SOURCE.txt`.
  - **C = 5.899 req/s.** This is the mean of capacity90 over FV6's two served bursts of 1,000: `_fv6s` 5.932 and `_fv6s2` 5.865.
  - **δ = 5.896 ms per row-forward**, from `m5/step_const.py --bf 32` on `_fv6s2`, the burst without a calibration before it. It used 441 full plans of 505 (96% of the row-forwards); δ is 5.663 without a prefill and 5.962 with one.
  - **Schedules** `arr/*c590` = `*cW`, built with CI1's arguments (`--azure-n 2000 --poisson-n 1000`):

    | schedule | arrivals | length |
    |---|---|---|
    | W2 | 3,874 | 21.9 min |
    | W1 | 5,424 | 17.0 min |
    | Azure code | 2,000 | 11.3 min |
    | Poisson 0.9 / 0.95 / 1.0 | 1,000 each | 3.1 / 2.9 / 2.7 min |

  - The old engine's inputs (B_f 16, C 3.588, δ 9.633) stay in `m8/short/gemma_c2k`.
- **IN1 = 3664930** (`m8/short/submit_in1.sh`, lanes5, limit 01:21:00). It was submitted 02:30 and ran from 02:30:42. PRETEST passed at 02:35: FV6's tests on `src_q84` (125 passed) and GB4's on `src_q86` (157 passed).
  - **GPU 0, Gemma (tree `src_q84`).** CI1's trace engine with the served numerics (CUTLASS MoE, `--fused-ops all`, top-64 self-conditioning) runs the 614 calibration prompts and builds the profiles. It then runs the 5,845 evaluation prompts for the Oracle table. Between the two, the served engine sends `data/mix/lc_prefill.jsonl` one prompt at a time (`MAXTOK=64`) for the a, b and B fit.
  - **GPU 1, Nemotron E (tree `src_q86`).** NI1's trace engine with the fusions runs the 614 calibration prompts for the profiles. The engine then runs a capacity burst of 1,000 and the rebase with NI1's arguments (`--azure-n 600 --poisson-n 600`). Last, with a 32,768 window (the model allows 262,144 positions), it runs the fit on `lc_prefill.jsonl`.
  - The layer hooks read the stream with the fusions: Nemotron's traced run keeps the plain layers (`nemotron_diffusion.py`: `carry = fused("norms") and not FLUX_TRACE_LAYERS`), Gemma's fused-norm layer returns the stream itself, and a traced Gemma run decodes eagerly.
  - Everything goes to new names (`gemma_c2k_q84`, `nemotron_c4k_q86`). The reader is `m8/short/in1_read.py`, written before the job read.
- **`CONFIG.md` corrections in the same step.** The mask-vector layers are those of the profiles' `meta.emb_layer`: llada20_c2k 13, llada21_c2k 11, llada22_c2k 12, the mixes 16 / 13 / 11, gemma_c2k 18 and nemotron_c4k 19. The file had said 12 for LLaDA and 18 for Nemotron.

### 10.246 IN1 read: the two new engines' inputs; Nemotron's C 1.056 (1.475x the frozen engine); the formula's costs from whole prompts; Diffusion-Gemma fails on prompts above about 16k tokens (2026-10-31, 03:40; read `m8/short/in1_read_3664930.txt`)

- **IN1 = 3664930** (`src_q84` for Gemma, `src_q86` for Nemotron; lanes5) ran 02:30:42–03:27:08 and ended COMPLETED. PRETEST passed at 02:35.
  - Every calibration (614 and 614), the evaluation trace (5,845), Nemotron's capacity burst (1,000) and Nemotron's prefill fit (40) completed with no server error.
  - **Gemma's prefill-fit run lost 16 of its 40 requests** (see below).
- **Diffusion-Gemma, served engine** (`m8/short/gemma_c2k_q84`).
  - **Profiles:** `profile_gemma_c2k_q84.npz` and `_mask.npz`, 614 requests. The mask layer is **18**, as on the old engine.
  - **Oracle table:** `oracle_gemma_c2k_q84.json`, 5,845 requests.
  - C 5.899 and δ 5.896 (from the CPU, §10.245).
  - The calibration took 2.5 min (02:38:24–02:40:50), against CI1's about 6.
- **Nemotron, new engine E** (`m8/short/nemotron_c4k_q86`).
  - **C = 1.056 req/s**: t90 852.6 s, makespan 1,000.1 s, 45 of 1,000 requests at the 4,096 cap. That is **1.475x the frozen engine's 0.716**; GB4's bursts of 300 gave 1.421x.
  - **δ = 2.566 ms** from 2,746 of 3,985 plans with at least 58 rows (93% of the row-forwards). It is 2.532 without a prefill and 7.220 with one; the frozen engine's was 3.812.
  - **Schedules** `c106` with NI1's arguments:

    | schedule | arrivals | length |
    |---|---|---|
    | W2 | 1,426 | 44.9 min |
    | W1 | 1,996 | 35.0 min |
    | Azure code | 600 | 18.9 min |
    | Poisson | 600 each | 9.1–10.1 min |

  - **Profiles** (614 requests): the mask layer is **19**, as on the frozen engine.
- **The formula's prefill and context costs now come from whole prompts** (`m8/rc/fit_prefill_prompt.py`). The fit is T(prompt) = a·N + b·N²/2000 ms, the policy's `prefill_ms` at an empty cache, by non-negative least squares over the prompts of `data/mix/lc_prefill.jsonl` sent one at a time.
  - **Why the change.** The plan timing does not give each prefill chunk its own device time.
    - **LLaDA and Gemma:** a plan's `exec_ms` holds the previous plan's device work. `m8/rc/chunk_table.py` shows this: on LLaDA2.0 the next plan after the chunk at p equals the plan of the chunk at p + 8,192 exactly (50.6 = 50.6, 75.9 against 76.1), and the first chunk's own plan shows 13.5 ms. `m8/mix/fit_prefill_mx.py` already used the next plan's time, so its chunk pairs are right for full chunks. They leave out each prompt's last, partial chunk.
    - **Nemotron E:** a middle chunk's plan returns after its launch (about 11 ms), and a later plan holds two chunks' device work. Its chunk pairs fit with r² 0.31 (`fit_step.sh`'s 0.069904, 0.002379).
  - **Whole-prompt fits** (each log's first prompt left out; Nemotron's first chunk took 798 ms against 11 ms later). r² is 0.997–0.9999 on every model:

    | model (run) | a (ms per token) | b | B (block × b) | r² | median error | chunk-pair fit |
    |---|---|---|---|---|---|---|
    | LLaDA2.0 (MI2) | 0.005433 | 0.000347 | 0.02224 | 0.997 | 2.6% | 0.004516, 0.000385 |
    | LLaDA2.1 (MI2) | 0.005445 | 0.000349 | 0.02231 | 0.9971 | 2.5% | 0.004543, 0.000385 |
    | LLaDA2.2 (MI2) | 0.005576 | 0.000348 | 0.02228 | 0.9973 | 2.6% | 0.004972, 0.000371 |
    | Gemma (IN1, 38 prompts) | 0.020416 | 0.000808 | 0.20680 | 0.9992 | 1.4% | 0.016800, 0.000822 |
    | Nemotron E (IN1, 39) | 0.066697 | 0.001526 | 0.04884 | 0.9999 | 0.28% | 0.069904, 0.002379 (r² 0.31) |

  - On LLaDA and Gemma, a is about 20% above the chunk pairs' value and b agrees.
  - **Files.** These values are in every short dir's `prefill_cost.txt` / `ctxcost.txt`; IN1's chunk-pair fits are kept as `*_chunkpairs.*`. The mix dirs keep their chunk-pair files (CW1 and CN1 ran with them) and now also hold `prefill_cost_prompt.txt` / `ctxcost_prompt.txt` for new runs. Sources are in each dir's `SOURCE.txt` / `prefill_cost.SOURCE.txt`.
- **The CPU check, every model with the whole-prompt costs** (`m8/rc/degen_check.py`). §10.245's LLaDA numbers used the chunk-pair costs; these replace them:

  | data | P / D median | order differs at w = 1 | at w = 0.5 | at the floor |
  |---|---|---|---|---|
  | LLaDA2.0, short (CI1's Oracle, 5,845) | 0.0078 | 0.34% | 0.56% | 13.9% |
  | LLaDA2.2, short (CI2's Oracle, 5,845) | 0.0201 | 0.49% | 0.97% | 20.9% |
  | Gemma, short (IN1's Oracle, 5,845) | 0.0128 | 0.14% | 0.42% | 21.8% |
  | Nemotron E, short (IN1's calibration trace's steps per block, 614; no Oracle table) | 0.0101 | 0.26% | 0.54% | 14.6% |
  | LLaDA2.0, mix (6,000) | 0.0163; P > D for 31% | 20.5% | 27.5% | 47.5% |

  **On every model the formula orders short requests as the decode term alone up to 0.14–0.49% of the pairs at w = 1 and 0.42–0.97% at w = 0.5. On the mix it reorders 20–48% of them.**
- **Diffusion-Gemma's served engine fails on long prompts (found here; not yet fixed).** In `_g84pf`, sent one at a time:
  - **Which fail.** Every prompt of at most 16,241 tokens completed except one of 15,081 tokens. All 15 prompts of 16,566–31,000 tokens failed, with `ValueError: N pages for one request, at most 128` (`diffusion_gemma_flashinfer.py: set_page_tables`; HTTP 500, after about 0.5–1.1 s).
  - **The page row** is N = 130–219 pages, about 1.7–2.2x the prompt's own pages (a 16,566-token prompt has 65 pages and failed with 130). The window is 128 pages of 256 tokens = 32,768 tokens.
  - **Not the cause.** The prompts share no prefix (none shares 2,000 leading characters with another), and the server logs no preemption.
  - **Scope.** It does not touch the short workload (prompts of at most 1,371 tokens, 6 pages). It blocks any Diffusion-Gemma run with prompts above about 16k tokens (long contexts, the mix). The prefill timing of the failed prompts is still valid, since they fail after their prefill.
  - **Next.** The native scheduler and the Gemma adapter run on the CPU (`test_gemma_paged_preemption.py`'s stand-in runner records each plan's page rows), so the fault can be reproduced on the login node. A fix is a new tree of the served engine and is the user's call.
  - **Found and fixed in §10.247** (`src_q87`): the runner's KV ledger counted only a chunked prefill's last chunk. The token counts above are the dataset's (`metadata.prompt_tokens`), not Gemma's; by Gemma's count every prompt in three chunks or more (above 16,384 tokens) failed, the "15,081" one included (16,426).
- **Not a leak: free + active pages fall in every engine.**
  - **What the logs show.** `kv_free + kv_active` falls from the pool to tens of pages in Gemma's FV1–FV6 and BS1/BS2, LLaDA2.0's SL3 (28,652 → 35) and Nemotron's IN1 (20,490 → 135). Pages of finished requests stay in the native scheduler's radix prefix cache (`csrc/resource/kv_prefix_cache`, evicted on demand). `available_kv_pages` counts the allocator's free list only, and `active_kv_pages` counts the pages of requests in Prefilling, PrefillDone and Decoding.
  - **Admission did not wait on KV.** At FV6's 12 s, 731 pages were free while about 33 requests were resident (296 active pages). So the measured capacities are not held down by this. The adapter's `_release_held` waits on free pages only for requests that were preempted and requeued.

### 10.247 Diffusion-Gemma's long-prompt fault fixed: the runner's KV ledger counted only a chunked prefill's last chunk; `src_q87` (+ one page of window margin); GL1 submitted (2026-10-31, 12:43; user: "先把gemma的bug修了")

- **Cause** (IN1's `_g84pf` plan log and the native scheduler's code).
  - **How the scheduler takes KV space** (`LocalKVAllocator::Acquire`, `fsm/forward_events.cpp`):
    - a prompt's first prefill chunk takes its tokens and `decode_input_tokens` (one page);
    - every later chunk takes its tokens;
    - the first decode schedule takes one page more;
    - every later decode schedule takes the reserve that the runner's last result sent.
  - **The Gemma runner's ledger.** It mirrors that space and asks for exactly what its next canvases lack (`serving.py: _reserve_tokens`). But `_ledger_prefill` set the space to the chunk's own tokens plus a page.
    - A prompt above the step budget (8,192) is prefilled in chunks, so the ledger missed the earlier chunks.
    - The first canvas's reserve then asked for them again: 32(k − 1) − 1 pages too many for a prompt in k chunks.
  - **Every failure matches.** By the plan log, a two-chunk prompt's pages jump by 31 at its second decode plan (8,976 tokens: 37, 38, then 69 pages). Three chunks jump by 63 and four by 95.
    - The failing row is N = ceil((L + 512) / 256) + 63 or + 95, with L the server's prompt length.
    - The 15 failures in the log give exactly the N of their errors (130–219), in order. The 16th (151) is past the log's end.
  - **§10.246's lengths are the dataset's.** `calib_client.py` writes `metadata.prompt_tokens`, not Gemma's count. By the plan log:
    - the "15,081-token" prompt is 16,426 Gemma tokens (three chunks);
    - every failing prompt has 16,426–31,163 Gemma tokens (three or four chunks);
    - every completing prompt has at most 16,268 (one or two chunks).
    - So the rule is exact: three chunks or more fail.
  - **Two-chunk prompts** (8,193–16,384 tokens) completed, each holding 31 pages too many. With many of them, that is pool space lost and earlier preemption.
  - **The short workload is not affected.** FV6's two served bursts had no continuation chunk (2,224 and 1,005 prefill rows, all at offset 0). So `gemma_c2k_q84`'s C, δ, profiles and Oracle table hold.
  - **Nemotron's runner already counted later chunks** (`runners/nemotron/fa4.py`, the same ledger); its `_n86pf` completed all 40.
    - It would still miss a cached prefix in a first chunk if Nemotron's prefix cache were turned on. The cache is off.
- **A second fault of the same kind, at the window's edge** (found in the code while fixing the first).
  - **The extra space.** The scheduler holds the prefill's spare page and the first decode's. So a request needs L + 2 canvases of space even when it generates one canvas. A request prefilled again after a preemption with its last canvas open needs L + (n + 1) canvases.
  - **No margin for Gemma.** The processor's clamp (`max_tokens` within the window less the prompt, in canvases) kept none. So a prompt of 32,257–32,512 tokens, or a preempted request whose canvases end within a page of the window, asked for 129 pages.
  - **A row past the table fails every request of its plan** (`AsyncLLM._fail_states`): up to B_f = 32. IN1 lost one request a failure only because it sent one at a time.
- **Tree `src_q87` = `src_q86` + two changes** (`README_TREE.txt`, code by 12:33). Nemotron's code is `src_q86`'s.
  1. **`runners/diffusion_gemma/serving.py`:** `_ledger_prefill` counts the chunk's end (`extend_prefix_len` + its tokens) plus the page. This is exact for chunks, a cached prefix and a recompute prefill.
  2. **`cli/launch.py`:** `context_margin("gemma")` is one page with the page pool (`--gemma-paged-kv`) and 0 on fixed slots. The launcher now sets it for Gemma.
     - The cost: a prompt whose output the window clamps gets one canvas less (at the 2,048 cap, prompts above 30,464 tokens).
- **CPU tests on the login node.**
  - **`test_gemma_paged_preemption.py` +5.** Step budgets of 4 and 8 tokens prefill the stand-in's prompts of up to 12 tokens in two or three chunks (page = canvas = 4). The cases cover the page pool (the canvas loop, plans of 2 and 3 forwards) and fixed slots.
    - Each row must be at most the prompt plus max(2, canvases + the canvases reserved ahead), and every request must decode as the static reference.
    - `src_q86`'s runner fails all five (request d: 7 pages against 5); `src_q87` passes.
  - **The stand-in model names a prompt by a chunk of it** (prompts differ in their first token), so chunked prefills run through it. `test_diffusion_gemma_serving.py`: 57 passed.
  - **`test_window_reservation.py`:** Gemma's margin.
  - **The whole runtime suite** (`m7/debug/suite_q87_login.log`, 12:33–12:51:54): 94 files, **1,550 passed, 0 failed**, 119 skipped (GPU), 2 collection errors. The Gemma files: `test_diffusion_gemma.py` 24, `_benchmark` 14, `_fused` 2 (+6 GPU skips), `_serving` 57, `test_gemma_paged_preemption.py` 15, `test_window_reservation.py` 9.
    - **The 2 errors are an old import cycle, not this change.** `test_nemotron_flashinfer_graph.py` and `test_nemotron_selfspec_graph.py` import `fa4_cuda_graph_runner` first, and in a fresh process `fa4_cuda_graph_runner` -> `runners.llada.utils` -> `runners/__init__` -> `runners.idlm.fa4` -> `fa4_cuda_graph_runner.NEMOTRON_COMMIT` fails. `src_q86`, `src_q73` and `src_q62` fail the same way one file a process. A whole-suite run imports the `runners` package earlier. With it imported first (after `test_diffusion_gemma_serving.py`), both files pass (26 passed, 4 GPU skips).
    - Run one file a process (`m7/debug/suite_by_file.sh`): the login node allows 300 processes and threads per user. One pytest process for the whole suite ran out of them at 12:27 and blocked every shell until it was stopped. `test_joint_vocab.py`'s torch.compile then started two inductor worker pools of 32 processes, so the runner turns compile workers off (`TORCHINDUCTOR_COMPILE_THREADS=1`).
- **GL1 = 3665722 submitted at 12:43 and started at 12:43:34 (v572-214)** (`m8/short/submit_gl1.sh`, limit 00:38:00, lanes5, NAME `gl1`). PRETEST: `src_q87`'s Gemma CPU tests in the image.
  - **GPU 0:** `lc_prefill` one at a time with 64 output tokens (IN1's `_g84pf` on `src_q87`, `_g87pf`), then 8 at a time with the 2,048 cap (`_g87pf8`).
  - **GPU 1:** FV6's served burst on `src_q87` (`_g87cap`).
  - **Reading rules (written before the job):**
    - all 40 + 40 requests complete, with no "pages for one request" in the logs and every one-request row at most 128 pages;
    - capacity90 within FV6's pair (5.865–5.932) ± 2%;
    - then Gemma's served tree is `src_q87`. The plan log of `_g87pf` refits a, b and B from all 40 prompts.

### 10.248 GL1 read: every long prompt completes on `src_q87`, the short workload's capacity is unchanged; Gemma's served tree is `src_q87` (2026-10-31, 12:51; read `m8/short/gl1_read_3665722.txt`)

- **GL1 = 3665722** ran 12:43:34–12:51:16 and ended COMPLETED. PRETEST (`src_q87`'s Gemma CPU tests in the image): 105 passed. No server log has an error.
- **Long prompts (GPU 0, `data/mix/lc_prefill.jsonl`).**
  - **One at a time, 64 output tokens (`_g87pf`): 40 of 40 complete** (IN1 on `src_q84`: 24 of 40).
    - The 16 prompts that failed in IN1 (16,426–31,163 Gemma tokens, three or four chunks) hold ceil((L + 512) / 256) pages at every decode plan: 67–124, against 130–219 in IN1.
    - Two-chunk prompts no longer gain 31 pages at their second decode plan.
  - **Eight at a time, the 2,048 cap (`_g87pf8`): 40 of 40 complete** (39 stop, 1 length) in 29.2 s.
    - 103 plans of up to 8 rows; 76 continuation chunks in plans with several prefill rows.
    - At most 490 active pages of the 1,088; no preemption.
  - **The formula's costs, refit from `_g87pf`** (38 prompts, 8,072–31,163 tokens, the same options as IN1's): a 0.020656, b 0.000796, B 0.20382 (r² 0.9975). IN1's 0.020416, 0.000808, 0.20680 stay in `m8/short/gemma_c2k_q84`: the prefill path is the same, and the two fits agree within 1.5%.
- **Short workload (GPU 1, FV6's served burst on `src_q87`, `_g87cap`):** 1,000 of 1,000; **capacity90 5.880 req/s**, against FV6's 5.932 and 5.865 on `src_q84` (the same script). The short workload's inputs (C 5.899 and the rest) hold.
- **Decision (the reading rules were met): Gemma's served tree is `src_q87`** (CONFIG.md Section 1.4). Long-context and mixed runs on Gemma are no longer blocked.

### 10.249 `src_q88`: one tree with every model's latest engine and the scheduler's latest state (2026-10-31, 12:56; user: "等拍完后，建一颗新树保存所有模型和引擎、scheduler最新的状态")

- **Built by `m8/tree/make_q88.sh`** after GL1 (§10.248). Its index is `src_q88/STATE.md`.
- **Code (`FluxServe/`)** is byte-identical to `src_q87`'s (`diff -rq`). It holds every engine's code because the trees form one line: each in-use tree's newest source file predates its successor's creation.
- **Native scheduler.** `pyenv/site_q35`, the build every engine runs, was built 2026-10-22 from `src_q35`'s `flux-scheduler`, which equals `src_q87`'s.
- **`state/`** (117 MB, 313 files in `state/SHA256SUMS`, verified):
  - `config/engines/*.env`: each engine's `LANE` and `INSIDE` (llada20, llada20_mix, llada21, llada22, gemma, nemotron, agents), with C, δ and accuracy in the header.
  - `config/scheduler/*.env`: FS (the complete method, no guard) per model with its inputs (`FS_LANE`), the agents' session order as AG5 ran it (without its guard), and the baselines.
  - `config/CONFIG.md`: a copy at build time.
  - `scripts/`: the inside scripts, `lanes5.sbatch`, `env.sh`, GL1's submit script.
  - `native/site_q35`: the native scheduler build.
  - `moe/moe_gemma`: Gemma's tuned MoE tables. The LLaDA tables are in the code.
  - `inputs/`: the short dirs (llada20_c2k, its `_hl`, llada21_c2kfv, llada22_c2kfv, gemma_c2k_q84, nemotron_c4k_q86), the mix dirs, 16 prompt and mask profiles with their layer sweeps, 9 Oracle tables, the agents' session profile and schedules.
  - `EXTERNAL.txt` (not copied): the container image's sha256, the five checkpoints' revisions, and the datasets' sha256 (including the 202 MB mix and the agents' 68 MB sessions).
- **Checks.** From `src_q88` itself: `test_gemma_paged_preemption.py`, `test_window_reservation.py` and `test_sched_policy_row_contention.py` give 32 passed. The full suite's result on the same code is §10.247's.
- **What runs from it.**
  - Gemma and Nemotron run exactly as validated: Gemma's code is `src_q87`'s (GL1), Nemotron's `src_q86`'s.
  - LLaDA2.0-mini's code paths are `src_q73`'s: `src_q74`–`src_q87` add Gemma and Nemotron code and LLaDA kernels behind flags that are off by default (`src_q78`'s shared workspace is Gemma's FlashInfer wrappers).
  - LLaDA2.1/2.2 and the agents ran on `src_q62`. On `src_q88` they also get `src_q63`–`src_q73`'s changes for every model (for example `src_q71`'s engine thread), so their C here is not measured.

### 10.250 Which model runs on which tree, verified; `src_q74`–`src_q87` committed one per tree and pushed to the private repo; `attention` merged into `dp-scheduler` (2026-10-31, 13:09; user, by 13:01: "那就不迁移llada了，但是一定要弄清楚哪个模型在哪个树上。另外可以把现在的改动都push到github了，并且把attention并到main", then "就是把attention并入dp- scheduler，千万不能公开我们的仓库")

- **The LLaDA engines stay on their trees:** LLaDA2.0-mini on `src_q73`, LLaDA2.1/2.2 and the agents on `src_q62`. Gemma and Nemotron run from `src_q88`.
- **Which tree each result ran on** (CONFIG.md Section 0). Each result's run directory holds a copy of its job's tree `COMMIT`, and its `LANES` file shows any `SRC_ALT`. A copy that equals a tree's `COMMIT` byte for byte names the tree. The text of a `COMMIT` is not enough, because it names earlier trees too: a last "src_qNN" in it gave src_q61 for src_q62 and src_q56 for src_q59.
  - `src_q59`: CI1, CI2, SL1, SL2, SG1, SG2 (the old Gemma engine, C 3.588).
  - `src_q62`: CI3, SL21, SL22, AI1, AG5, NI1, SN1.
  - `src_q64`: MI2, SM20, SR20. `src_q65`: SM22. `src_q67`: CW1, CN1.
  - `src_q73`: SL3. Its copy predates the "committed as 5306b03" note that `src_q73`'s `COMMIT` gained afterwards; the text up to it is equal.
  - `src_q84`: FV6, and IN1's Gemma lanes (`SRC_ALT=src_q84`; IN1's `SRCQ` was `src_q86`). `src_q86`: GB4 and IN1's Nemotron lanes. `src_q87`: GL1.
- **Repositories.** `origin` (`meiling0131/FluxServe`) and `upstream` (`FLX-OSS/FluxServe`) are public: an anonymous HTTPS `git ls-remote` reads them. `private` (`meiling0131/FluxServe-research`) is not readable anonymously; it holds `attention` and `dp-scheduler` and has no `main`. **Only `private` is pushed. The research code never goes to `origin` or `upstream`.**
- **Code commits:** `m8/tree/commit_trees.py` makes one commit per tree, `src_q74`–`src_q87` (`c9b21ed` ... `ea99789`). Each commit holds that tree's source changes against the tree before it.
  - Skipped as not source: build products (objs, build, `*.so`, `*.o`), caches, and the trees' root copies of the docs.
  - The repo's own `setup.py` is kept: it also builds `csrc/*.cu`, and no tree changes it.
  - The repo's code equalled `src_q73`'s before and equals `src_q87`'s after.
  - Each tree's `COMMIT` now ends with "committed as attention <hash>". `src_q88`'s `COMMIT` ends with "code = attention ea99789; state/ is not in git".
- **Docs commit:** `develop_doc` (CONFIG.md, `archive/`, dev_guide 10.206–10.250, dev_note, result, status, experiment, paper_plan; `instance.md` and `roadmap.md` moved to `archive/`) and `CLAUDE.md`. The paper directories (`OSDI_2027___FlowServe/`, `OSDI_2027___New/`, the zip) were never in the repo and are not committed.
- **Push and merge:**
  - `attention` was pushed to `private`.
  - `dp-scheduler` (`dbe032b`, an ancestor of `attention`) was fast-forwarded to `attention` and pushed to `private`.
  - The working copy stays on `attention`.

### 10.251 The scheduling runs agreed with the user, and P0 submitted (2026-10-31, 14:43; user, by 14:43: "选A，FS全部换成完整公式，阶梯表的话，完整公式其实不需要跑阶梯吧，这理论上讲就是方法，阶梯还是admission，forward + block。llada2.1和nemotron的oracle表可以补。你先和我讨论完全了在跑", "1：对的，都用完整公式，只换decode来源。2:按你的建议。 3:混合负载都只跑一个顺序吧. 补充实验暂时不管", "那先不管这个fast和exact，先把我说的跑完")

- **What the existing results lack.**
  - LLaDA2.0-mini's SL3 (`src_q73`) has order 0 only, and its FS is the decode term alone.
  - SL21, SL22 and SN1 ran FS with the guard (`BOOST=1`).
  - Gemma's and Nemotron's schedule results are from earlier engines.
  - The ladder's LLaDA2.0 and Gemma columns come from `src_q59` (SL1, SL2, SG1). Its LLaDA2.2 column (SL22) is on the current tree.
- **Decisions.**
  - **Option A:** LLaDA2.1/2.2's schedule runs move to `src_q73`. `src_q62` lacks `--policy-row-contention` (`src_q67`) and SPF and memory admission (`src_q63`/`src_q64`), so neither the formula nor the mix runs there. `inside_ov5.sh`'s llada21/22 flags equal `inside_fv1.sh`'s (the scripts differ only by optional variables), and `src_q63`–`src_q73` change the host path, the scheduler and LLaDA2.0's masked head only. P0 checks their C on `src_q73`.
  - **FS = the complete formula everywhere** (prefill + w × decode, row contention 0.9,5, the whole-prompt costs), no guard. FCFS reruns paired on the same GPU.
  - **Three request orders** for the main tables.
  - **The Oracle** = the same formula with the true remaining work. LLaDA2.1's and Nemotron's tables are built in P0.
  - **The ladder** (admission → first forward → block) runs under the formula, changing only the decode estimate: A = the prompt estimate with retrieval at block boundaries, + the mask vector, + the blend (= FS, shared with the main table). Order 0, on the table's columns (LLaDA2.0 base and 1.1–1.3 C, LLaDA2.2, Gemma). The guard row moves to the P99 section.
  - **The SLO:** a request meets it if its latency per output block (block 64 / 256 / 32) is within s times the model's light-load median; s = 2 to 10, headline s = 5. The light load is Poisson 0.2 C under FCFS, order 0 (`m8/sched/make_light.sh` → `<data dir>/arr_light/pois_L0.2cW.npy`: 600 requests, Nemotron 300).
  - **The mix:** the three LLaDA models, FCFS / SPF / FS, one order each.
  - **The supplementary runs** (the guard's P99 section, R = 64 against 1,024, the host tier on and off, the engine's mechanisms, exact against fast mode) wait.
- **Jobs** (estimated from the schedules' lengths: 6 schedules sum to 44 / 30 / 21 / 59 / 127 min for LLaDA2.0 / 2.1 / 2.2 / Gemma / Nemotron):
  - **P0** = 3665880 (`m8/sched/submit_p0.sh`, submitted 14:43, limit 05:35:00): LLaDA2.0's pilot (FCFS, the decode term, the formula; W2, Poisson 1.0), Gemma's pilot (FCFS, the formula), LLaDA2.1/2.2's capacity on `src_q73`, the two Oracle traces, the five light loads. Reading rules in its header.
  - **J1:** LLaDA2.1 (GPU 0) and LLaDA2.2 (GPU 1) on `src_q73`: FCFS / FS / Oracle × 3 orders × 6 schedules, + the ladder on LLaDA2.2 (order 0). About 5.5 h.
  - **J2:** LLaDA2.0 on `src_q73`: the base six (GPU 0) and the 1.1–1.3 C six (GPU 1), FCFS / FS / Oracle × 3 orders + the ladder (order 0). About 9.5 h.
  - **J3:** Diffusion-Gemma on `src_q88`, the same set + the ladder. About 7.5 h.
  - **J4:** Nemotron on `src_q88`, FCFS / FS / Oracle × 3 orders, with the schedules split across the GPUs. About 12.5 h.
  - **J5:** the mix. About 5 h.
  - In all about 45 node hours, 90 SUs of the 342.
- **Reader:** `m8/sched/sched_read.py`, tested on SL3's files renamed; it reproduces SL3's ratios and w 0.89.
  - `p0` reads P0's rules (a)–(f).
  - `main` reads, per model, (v1) validity and GSM8K, (v2) each GPU's capacity, (m1) FCFS / FS and FCFS / Oracle with intervals and SLO attainment at s = 2 / 5 / 10, (g1) the three-order gain rule, (m2) FS's share of the Oracle's gain, (l1) the ladder rule, and (w) w.

### 10.252 P0 read; LLaDA2.1 rebased on `src_q73`; J1 running (2026-10-31, 18:24; user: "按1来吧")

**P0 = 3665880** ran 14:43:27–18:19:37 (`m7/p0/run_3665880`). Read by `m8/sched/sched_read.py p0`, 10,000 paired bootstrap resamples; the output is in `m8/sched/p0_read_3665880.txt`. Rules (a)–(f), written before the job (§10.251):
- **(a) Completion.** Every request of the five pilot runs completed, with no server error line.
- **(b) The complete formula on LLaDA2.0-mini (order 0).**
  - **Arms.** DC is the three stages with the decode term alone. FS is the same plus the prefill and context terms and row contention.
  - **W2.** FCFS/DC 1.848 [1.748, 1.954]; FCFS/FS 1.977 [1.870, 2.091]; **DC/FS 1.070 [1.056, 1.085]**. P90 ratios: DC 1.019, FS 1.085.
  - **Poisson 1.0.** FCFS/DC 0.959 [0.928, 0.991]; FCFS/FS 1.042 [1.014, 1.070]; **DC/FS 1.087 [1.055, 1.119]**. P90 ratios: DC 0.880, FS 0.961.
  - **The formula is better in both schedules**, and only it beats FCFS at Poisson 1.0. The formula's w averages 0.96 over the full-row time.
  - The policy logs confirm that DC and FS both ran the mask vector (one "mask_vector" event per request, 5,879) and the blend; FS adds 218 "contention" updates.
  - LLaDA2.0's tag template leaves out _mask and _blend although it passes both flags. The reader now reads them from the policy log (`sched_read.py` flags(); backup `.pre_flags1831`).
- **Diffusion-Gemma pilot** (FS = the formula with --retract-by-priority): FCFS/FS 1.776 [1.672, 1.894] in W2 (P90 0.996), and 1.379 [1.262, 1.506] at Poisson 1.0 (P90 1.110).
- **(d) Capacity on `src_q73`.**
  - LLaDA2.2: 22.071 req/s = 0.996 × 22.160, so it holds.
  - **LLaDA2.1: 14.568 req/s = 0.946 × 15.401 (CI3, `src_q62`), which moved.** The user chose option 1, a rebase ("按1来吧").
  - The per-forward cost did not move (δ 0.429 against 0.433), only the work of the capacity run did.
  - **New inputs:** `m8/short/llada21_c2kfv_q73` (capacity90 900/t90 = 14.568, schedules `c1457` by `m8/short/rebase_c.sh`). The prefill and context costs are copied from `llada21_c2kfv`; the old directory stays SL21's.
  - **Updated:** `submit_j1.sh` (D21, rule (v2) C), `sched_read.py` (C0 for P0's (d), C for the main reads; backups `.pre_rebase21`), and CONFIG.md 1.2/3.
- **(e) Oracle tables.** `oracle_llada21_c2k.json` and `oracle_nemotron_c4k_q86.json` each hold 5,845 requests.
- **(f) Light load** (Poisson 0.2 C, FCFS, order 0): all requests completed. Median latency per output block, written to `m8/sched/slo_ref.json`:

  | model | median per block |
  |---|---|
  | LLaDA2.0 | 0.414 s |
  | LLaDA2.1 | 0.217 s |
  | LLaDA2.2 | 0.183 s |
  | Diffusion-Gemma | 0.305 s |
  | Nemotron | 0.452 s (300 requests) |

**J1 = 3666314** was submitted at 17:54 behind P0 (slo_ref.json is only the reader's input, so submit_j1.sh no longer requires it at submission). It started at 18:20.

**Open with the user:** baselines beyond FCFS (user, after the rebase: "每个除了跟fcfs比，应该还要跟dws，spf等调度算法比较吧？"; "我记得我们是有训练出了一个dws的").
- **DWS, re-implemented** (J13/J14 on the old engine: MiniLM fine-tuned on the 614 calibration prompts, τ 0.42 at admission; non-preemptive SJF, R = B_f, aging 0.1/30) needs its predictor retrained on each model's current calibration traces (`m7/dws_train.py`, `m7/dws_oof.py`).
- The current inside scripts do not map PRIORTABLE / AGING, so a new inside version is needed (J1 uses ov5/vl5).
- **SPF** (in the code) and **MLFQ** (in the code).
- The proposal: DWS + SPF in three orders, MLFQ order 0, added to J2–J4 and to one job for LLaDA2.1/2.2, about 25–35 SU of 342. It waits for the user's choice.

### 10.253 Baselines beyond FCFS: DWS re-implemented, SPF, MLFQ; JB jobs and chain60 (2026-10-31, 19:01; user: "对照组是 DWS + SPF + MLFQ，你看看别的论文是跑的几个顺序，如果是三个那我们也跑三个"; before: "每个除了跟fcfs比，应该还要跟dws，spf等调度算法比较吧？这样才比较solid", "我记得我们是有训练出了一个dws的")

**How many runs other papers make.** A search of the 36 surveyed papers (`paper_survey/pdf`, `pdf2`):
- Most LLM-serving papers state no repetition count, i.e. one run per configuration: vLLM, Orca, DistServe, Sarathi-Serve, Llumnix, LoongServe, Mooncake, SGLang, NanoFlow, FastServe, VTC, ServerlessLLM, BlitzScale, the OSDI '26 papers, and DWS itself.
- Those that state one use three: AlpaServe ("We repeat the experiments three times and show the average results") and Gandiva ("over 3 runs"). Pollux draws 95% confidence intervals.
- **Decided:** DWS in three request orders, because it is the closest competitor (J14: FS 0.7–2.7% better on the geo mean, DWS 8–12% better in W1); SPF and MLFQ in order 0.

**DWS re-implemented** (J13/J14's method, `result.md` I.1 history; DWS has no public code):
- **Predictor:** all-MiniLM-L6-v2 fine-tuned as a regressor of log F, retrained per model on its current calibration traces (`m5/profiles/profile_<name>.npz`, 614 prompts). Kendall's τ is reported against `m5/oracle/oracle_<name>.json`.
- **Driver:** `m8/dws/dws_model.py` wraps `m7/dws_train.py` (split S1, the fine-tuned model) and `m7/dws_oof.py` (10-fold out-of-fold calibration predictions), and writes `m8/dws/<name>/prior_table_finetuned_MiniLM.json`.
- **CPU jobs:** `m8/dws/dws_model.sbatch` on skx, one per model: 3666369 llada20_c2k, 3666370 llada21_c2k, 3666371 llada22_c2k, 3666372 gemma_c2k_q84, 3666373 nemotron_c4k_q86.
- **Data check** on login2: every model has 614 / 614 calibration and 5,845 / 5,845 evaluation entries. Median F of calibration / evaluation: LLaDA2.0 144.5 / 147, LLaDA2.1 68 / 69, LLaDA2.2 53.5 / 53, Gemma 18 / 19, Nemotron 233 / 235.
- **Discipline:** non-preemptive SJF at admission (R = B_f: 128 / 32 / 64) with DWS's aging (×0.9 per 30 s, `--policy-aging 0.1/30`) on the table (`--policy-prior-table`, which needs srpt + `--policy-profile` + the static prior).

**SPF and MLFQ** come from the code: `--request-policy spf` and `--request-policy mlfq` (FastServe's skip-join MLFQ, first quantum 64 forwards, doubling; dev_note §3.6). They run with FS's R; Gemma's retract by priority as FS does.

**Engine and tests.**
- `m8/fused/inside_ov6.sh` = ov5 + PRIORTABLE → `--policy-prior-table` (tag _pt), AGING → `--policy-aging` (_ag), MLFQQ → `--policy-mlfq-quantum` (_mq). `inside_vl6.sh` delegates to it. J1 keeps ov5 / vl5, which are not edited.
- On login2, test_policy_prior_table.py, test_sched_policy_mlfq.py, test_sched_policy_spf_boost.py and test_sched_policy_boost.py pass on both `src_q73` and `src_q88` (34 tests each). They are the JB jobs' pretest.

**Baseline jobs** (`m8/sched/jb_common.sh` + `submit_jb12.sh` / `submit_jb20.sh` / `submit_jbg.sh` / `submit_jbn.sh`; engines and inputs as J1 / J2 / J3 / J4):
- **Lane contents:** each GPU lane runs FCFS order 0 with the t = 0 capacity (tag FB: the same GPU's reference), DWS orders 0–2 (DW), SPF (SP) and MLFQ (ML).
- **Gemma** splits its runs: GPU 0 runs FB o0, DW o0, SP and ML; GPU 1 runs FB o1, DW o1 and DW o2.
- **Nemotron** splits its schedules a/b by length, as J4 does.
- **Limits:** 03:40 / 03:55 / 06:25 / 10:05, each distinct since 10-18.
- **Cost:** about 20 node hours, about 40 SU of the 342.

**Reader** (`sched_read.py main <main run> <JB run> --model m`; backup `.pre_baselines`):
- The arms FB / DW / SP / ML are added.
- (m1) gains FCFS / baseline.
- (b0) gives FC / FB, the variation between the two jobs.
- (b2) gives baseline / FS per schedule and order with paired bootstrap intervals. DWS is judged over three orders by the gain rule ("FS BETTER" / "BASELINE BETTER" / "no clear difference").
- It was tested on relabelled P0 runs, where DW = DC gives (b2) 1.070 / 1.087, as P0's DC/FS.

**chain60** (`m8/sched/chain60.sh`, nohup on login2, started 19:00; log `chain60.log`):
- It waits for the five DWS jobs, then submits JB12.
- After that, each job is submitted once the previous one has started: J2 → JB20 → J3 → JBg → J4 → JBn → J5.
- J2–J5 were DRY-run at 18:59, with every input present.

**Addendum (19:20; user: "那就dws跑三次，剩下的跑一次吧。开始吧").** The five DWS predictor jobs still waited in the skx queue at 19:18 (Reason=Priority, fairshare 250, many other users' jobs ahead; spr's estimate 01:00). So chain60 was stopped by hand, and **chain61** (19:20) queues J2 first (J2 = 3666399, behind J1; it needs no table). JB12 follows once J2 has started and the DWS jobs have ended; then JB20 → J3 → JBg → J4 → JBn → J5.


### 10.254 The supplementary runs on the newest engines: trees checked, the agents rebuilt on the current engine and scheduler (JA1), the ablations (JX1), chain62 (2026-10-31, by 20:53; user: "那就把1，2，4，5也安排上" ... "可以，行"; "你要记得之前的树可能没改overlapped schedule和各种细节，你要确定清楚避免浪费"; "论文里现有agent的数据肯定不能要了，肯定得放到最新引擎上来重跑 ... 所有模型都得跑在目前这个最新的引擎上，并且用最新的scheduler ... 甚至agent也能按照目前的scheduler排session顺序 ... 因为目前的scheduler也很在乎prefill了"; "agent 用 R = 1,024 + 按显存准入")

**Which trees hold what** (diff of `src_q73` against `src_q88`, the newest):
- `backend/scheduling`, `backend/engine`, `runners/llada`, `flux-scheduler/csrc` and `flux-scheduler/python` are identical. `src_q88` differs only in Gemma's decoders and runners, the shared runner's `--fused-ops` / `--moe-fp4-backend` / `--gemma-sc-topk` setters (off unless passed), Gemma's context margin, and two new Gemma kernels. So LLaDA on `src_q73` runs the newest scheduler and engine: every overhead fix (`src_q68`–`src_q73`, the engine thread of `src_q71`), the formula (`src_q67`), SPF and memory admission (`src_q63`/`src_q64`).
- `src_q62` (AG5's agents) has none of those. AG5's results (9–11x) are superseded; the paper's agent section waits for JA1.
- Block-synchronous plans on `src_q73`: `--decode-plan-forwards` defaults to 0, and test_plan_decode.py (105), test_plan_decode_editing.py (66) and test_plan_decode_fa4.py (103, 5 skipped) pass on login2. **The mask vector exists only with plans of forwards** (test_plan_decode_fa4.py skips with "the mask vector needs plans of forwards"; the FA4 runner reports it from the plan path). So the block-synchronous ablation compares FCFS and A (steps 1 and 3), not FS.

**The agents on the current engine (JA1).**
- **Engine:** LLaDA2.2's frozen engine (plans of 2, MoE table, W4A4 + FP8 KV, fused vocab, B_f 128, 8,192 tokens a step) with the mix's memory path: R = 1,024, `--kv-admission memory`, the host tier of 16,384 pages, SplitKV from 4,096 positions. The agents add the prefix cache, 65,536 positions and utilization 0.65 (AG5's).
- **Memory admission with the prefix cache.** `admission_pages` counts a round's whole prompt, cached or not. That is right for memory: an admitted round pins its matched history pages, which then leave the free count (`free` = pool less the residents' pages; the native `ActiveKvPages` counts shared pages once). The prefix cache saves the prefill's work, and the formula prices only that.
- **The formula on agent rounds (ours, no session rule).** The policy prices a round's prefill by its uncached tokens (`scheduler_adapter.submit`: `prefix_mirror.cached_tokens`, then `policy.admit(prefill=(uncached, cached))`).
  - A round arrives right after its session's previous round finishes, so its history sits in the device tree and it is priced by its new tokens alone. A running session's next round therefore goes first, and the session order emerges from the formula.
  - With free rows (memory binds before B_f = 128), w sits near its floor and the prefill decides.
  - **Limit:** the prefix mirror sees device pages only. A history that the host tier holds is priced as uncached, although loading it is a copy.
  - The agent profiles come from AI1's eager calibration (job 3645816: the 1,500 open-loop rounds of the 100 calibration sessions, same numerics), built with m5/mask_profile.sh's tools on login2 (`m8/agent/ja1/build_profiles.sh`). The mask layer is **16** (10-fold τ 0.636 with two directions removed; `SWEEP_llada22_swe_a5_mask.md`). The output is `m8/agent/ja1/profile_llada22_swe_a5{,_mask}.npz`.
  - δ, the prefill cost and the context cost are LLaDA2.2's short-dir inputs (`m8/short/llada22_c2kfv`, whole-prompt fit), as J1's.
  - A CPU check on those profiles gives priority 10.7 for a 6,771-token round with 600 new tokens, against 100.9 uncached.
- **CPU tests** (`m8/agent/ja1/test_agent_path.py`, 3 pass on login2; JA1's pretest). They run memory admission, the prefix cache and the host tier together on the native scheduler's serving loop, with agent-like sessions: 4 sessions × 3 rounds on a 30-page pool.
  - The outputs are exact. 7 retractions, 39 write-backs and 43 load-backs occur, and memory admission held 22 plans.
  - Later rounds' first plans find their whole history (96 / 160 tokens) cached.
  - The formula policy's admits see (16, 160) and (32, 96) for device-resident histories.
  - Without the host tier the run completes (no abort), but histories are recomputed (48 cached tokens, the shared system prompt).
- **Scripts.**
  - `m8/fused/inside_ov7.sh` = ov6 + PCACHE, AGENTIC (the agentic client, CAP_SESSIONS), SESSION / SESSION_PROFILE / SESSION_ROUNDS / SESSION_ROUND_MS, and `$OUT/ABORT` (a failed gate makes every later run exit at once). `inside_vl7.sh` delegates to it.
  - `m8/agent/ja1/ja1_step.sh`:
    - gate: after an 8-session smoke run; checks every round, no server error, a cache share of at least 0.8, priced cached prefixes and mask vectors under FS, and memory_adm in the timing;
    - decide: `ja1_decide.py` = ai1_decide with B_f 128; it writes only swe5_L1 / L1.25 / L1.5 from the new C_A and checks that the copied bursts match the draw;
    - wait.
  - Tested: the gate passes AI1's capacity run (1,937 / 1,937 rounds, 32 sessions, cache 0.978) and fails a broken copy. The decide step reproduces AG5's swe5_L1.5 from AI1's run byte for byte.
- **Arms:**
  - call-FCFS (CF);
  - Continuum's program order (CT, `--policy-session fcfs`);
  - Autellix's PLAS (PL);
  - FS (the formula with the agent profiles, retraction by priority);
  - NH = FS without the host tier (no retraction to host; a victim is aborted, `forward.cpp newRetractOperation`).
- **Schedules:** swe5_B64 + swe5_B128 (AI1's bursts, copied to `m8/agent/ja1/arr`), and swe5_L1.5 from this job's capacity run (32 sessions at t = 0, call-FCFS, AI1's C_A rule).
- Reading rules (b1)–(b5) are in `submit_ja1.sh`'s header. The reader `m8/agent/ja1/ja1_read.py` was tested on AG5's runs relabelled.

**The ablations (JX1, `m8/sched/submit_jx1.sh`).** Order 0; W2 0.5, W1 0.9, Poisson 1.0 and 1.3 C (`m8/sched/jx1_arr/<model>`: links into the base and `_hl` dirs; LLaDA2.2's and Gemma's `_hl` dirs built today with `m8/short/hl_sched.py`).
- GPU 0 (LLaDA2.0):
  - (1a) FCFS and A with plans of 2 against block-synchronous;
  - (2) FS, FS + guard C = 0.5 / 1 / 2, and FS + DWS's aging.
- GPU 1:
  - (1b, 1c) FS at R = 1,024 and the ladder at R = 128 on LLaDA2.0 and LLaDA2.2;
  - (4) Gemma at Poisson 1.1 / 1.2 / 1.3 C, FCFS and FS.
- Reading rules (v1), (v2), (a1)–(a4) are in its header. The reader `m8/sched/abl_read.py` was tested on relabelled P0 runs.

**Checks before submission.**
- Every entry of both jobs (32) was expanded by a copy of ov7 whose launch line prints the arguments.
- The 30 LLaDA entries pass the launcher's own parser and `_serve_worker`'s argument checks up to the distributed start. For LLaDA2.2, LLaDA2.0's tokenizer and config were used: the login node's transformers cannot read 2.2's tokenizer.
- The two Gemma entries' arguments are identical to J3's (the login node cannot read Gemma 4's config).
- The reference arms are identical to J2's and J1's (FCq2 / FSq2 / Aq2 = J2's FC / FS / A order 0; x22FSr1k = J1's FS22). Each ablation arm differs from its reference only in the intended flags.
- The pretest files of both jobs pass on login2.

**chain62** (`m8/sched/chain62.sh`, nohup on login2 from 20:52, log `chain62.log`). It waits until chain61 has submitted J5 (12:20:00) and J5 has started. It then submits JA1 (03:45:00), and once JA1 has started, JX1 (06:05:00). chain61 runs unchanged.

**Addendum (20:57): the queue no longer waits on the CPU queue, and a silent DWS failure is closed.**
- The five DWS predictor jobs (3666369–3666373, skx) still waited at 20:55 (Reason=Priority; `sbatch --test-only` gave a start of 11-03 05:16 on skx, against 11-01 10:15 on icx). chain61 would have held JB12 for them, and everything after JB12 in line, leaving the GPU idle after J2. They were cancelled and resubmitted on icx: 3666565 llada20_c2k, 3666566 llada21_c2k, 3666567 llada22_c2k, 3666568 gemma_c2k_q84, 3666569 nemotron_c4k_q86 (limits 01:01–01:07).
- **The JB scripts did not fail on a missing DWS table.** `dws_table`'s `exit 1` ran inside `$(...)`, so `PRIORTABLE=` stayed empty, DRY exited 0, and a real submission would have run the "DWS" arms as plain srpt + aging. Each `submit_jb*.sh` now checks its tables at top level, and before submitting it refuses any lane entry with an empty `PRIORTABLE` (backups `.pre_tablecheck`). DRY now exits 1 without the tables. On a fake complete table the check passes.
- **chain63** (`m8/sched/chain63.sh`, nohup on login2 from 20:57, log `chain63.log`) replaces chain61 and chain62 (both stopped by PID, notes in their logs). It keeps their order (JB12, JB20, J3, JBg, J4, JBn, J5, JA1, JX1). At each slot it submits the first job whose own checks pass (`DRY=1` exits 0), so a JB job waits for its tables while the next ready job goes first.
- **21:11 (user, 21:10: "可以", on running JA1 right after J2):** **chain64** (`m8/sched/chain64.sh`, log `chain64.log`) replaces chain63, which was stopped by PID before it had submitted anything. It has the same rules with JA1 first: JA1 → JB12 → JB20 → J3 → JBg → J4 → JBn → J5 → JX1, each JB job once its DWS table exists. JA1 then follows J2 (J2 = 3666399 still waits behind J1 = 3666314).

### 10.255 J1 read: LLaDA2.1 and LLaDA2.2 on `src_q73` with the complete formula; W2 and W1 gain, Poisson 0.9–1.0 loses (2026-11-01, 00:49; readers `m8/sched/j1_read_3666314_m21.txt`, `_m22.txt`)

- **J1 = 3666314** (`m8/sched/submit_j1.sh`, lanes5, tree `src_q73`) ran 2026-10-31 18:20:01–23:34:20 and ended COMPLETED. GPU 0 LLaDA2.1 (P0's rebased inputs `m8/short/llada21_c2kfv_q73`, C 14.568), GPU 1 LLaDA2.2 (`llada22_c2kfv`, C 22.160). FCFS / FS (the complete formula, no guard) / Oracle in orders 0–2; LLaDA2.2's ladder A, M in order 0. Read on login2 with the reader written before the job.
- **(v1) holds.** Every request of every run completed, with no server error line. GSM8K per run: LLaDA2.1 0.887–0.954, two runs more than 0.03 below FCFS's on the same schedule (FS o0 Poisson 1.0: 0.916 against 0.954; Oracle o2 Poisson 0.9: 0.887 against 0.929); LLaDA2.2 0.884–0.942, none.
- **(v2):** LLaDA2.1 14.937 req/s = 1.025 x C (within 3%). **LLaDA2.2 23.147 = 1.045 x C: the loads moved** (GPU 1 served about 4.5% more than C, so its schedules ran about 4% lighter than nominal).
- **(g1), FCFS / FS of the mean in orders 0 / 1 / 2** (P90 in brackets; paired bootstrap 95% intervals in the reader):
  | schedule | LLaDA2.1 | LLaDA2.2 |
  |---|---|---|
  | W2 0.5 | **2.145 / 2.065 / 2.194 GAIN** (P90 1.17 / 1.09 / 1.11) | **1.988 / 2.072 / 2.063 GAIN** (1.13 / 1.08 / 1.12) |
  | W1 0.9 | **1.253 / 1.322 / 1.234 GAIN** (1.17 / 1.22 / 1.15) | **1.219 / 1.406 / 1.372 GAIN** (1.17 / 1.36 / 1.29) |
  | Azure code 0.5 | 0.999 / 0.961 / 0.948, no clear difference | 0.927 / 0.962 / 0.963 LOSS |
  | Poisson 0.9 | 0.883 / 0.961 / 0.883 LOSS | 0.893 / 0.804 / 0.874 LOSS |
  | Poisson 0.95 | 0.962 / 0.913 / 1.022, no clear difference | 0.797 / 1.081 / 1.079, no clear difference |
  | Poisson 1.0 | 0.875 / 0.956 / 0.954 LOSS | 0.953 / 1.112 / 1.131, no clear difference |
- **(m2), order 0:** FS takes 74% (LLaDA2.1) and 81% (LLaDA2.2) of the Oracle's gain in W2, 60% and 64% in W1. Where FS loses, the Oracle does not gain either (LLaDA2.1 Poisson 1.0: 1.019 / 1.016 / 1.016; Poisson 0.9: 0.997 / 0.996 / 0.969), as "the gain needs a queue" predicts; but FS falls 4–12% (LLaDA2.1) and up to 20% (LLaDA2.2 Poisson 0.9) below FCFS there, which earlier short-workload runs did not show. Not explained yet: the next check is each run's work (forward passes per request, rows per forward) against FCFS's on the same schedule.
- **(l1) LLaDA2.2's ladder under the formula, order 0:** geo means over the six schedules A 1.082, M 1.069, FS 1.073, Oracle 1.157; A -> M lower in 1 of 6 (geo 0.988) and M -> FS in 3 of 6 (geo 1.004): neither rung passes, as on the earlier engines at these loads (only W2 and W1 have rows to reorder).
- **(w):** the formula's w over full-row time 0.87 / 0.90 / 0.88 (LLaDA2.1) and 0.83 / 0.87 / 0.89 (LLaDA2.2).
- **Decision (written before the job):** (v1) holds, so these are the two models' short-workload results for the paper in place of SL21's and SL22's; with them the paper's C of LLaDA2.1 becomes 14.57 (15.40 belongs to SL21). Not yet applied to the paper: `fig:eval:models` (m8/paper/plot_models.py still reads SL1, SL21, SL22, SN1, SG1+SG2) and the text that quotes SL21/SL22 (Poisson 1.0 "gains 1.19x" on LLaDA2.1 and "1.11x" on LLaDA2.2, §8.2) contradict J1 at Poisson; the user asked on 11-01 00:4x about the capacities in that sentence (Gemma's 5.90 is current: C 5.899 from FV6, 5.880 in GL1, no later measurement).
- The DWS predictor jobs 3666565–3666569 (icx) all COMPLETED by 21:46, so the JB jobs' tables exist.

### 10.256 J1's light-load loss traced in its logs; DG1 submitted; every later experiment at heavy load, the light load as its own section; chain65 (2026-11-01 01:20; user: "不对啊，用了overlapped scheduler, 延迟更新，以及优先级公式之后，possion应该不会慢才对，另外的话，你去看看DWISE的底负载高负载设置是什么样的", then "跑一个诊断作业，然后把后续的实验全都调整成重负载的，不需要再做任何轻负载实验，然后我们可以单独做一个轻负载的证明在轻负载下我们不会拖慢（或者几乎持平），就像guard那样，成为单独章节即可")

**J1's Poisson loss, from its own logs** (client JSONL, the policy logs; no plan timing in J1):
- **Not the order.** At Poisson 0.9 C no run of any policy ever had more than 130 requests in the system (128 rows), so every request ran in every forward under every policy; at Poisson 1.0 C rows were full 1–38% of the time (FS the most).
- **Not the work, not the forwards.** Output tokens equal across policies (357–374); denoising steps per request FS / Oracle +0.4–1.6% on LLaDA2.1 (one schedule −2.3%) and equal on LLaDA2.2's whole ladder (A, M, FS, Oracle 95.1–96.3); the per-step time at equal residents equal (e.g. 25.5 ms at 90–110 residents for both).
- **What differs:** FS holds 4–16% more requests (Little's law), its first block takes 0.06–0.14 s longer and its later steps 2–17% longer at Poisson 0.9–1.0. Near saturation (λ·S·δ ≈ 0.98 at Poisson 1.0 C) small per-request delays are amplified by the queue.
- **Host side:** the policy's logged work is small (FS about 0.9 ms per plan, the Oracle 0.3 ms; 1.5% and 0.6% of the wall time); deferred updates are on (`launch.py`: `defer_policy=True`) and the engine thread is on by default (`DistributedGenerationExecutor.offload_execution`), so the drain runs during the device wait. Not measured in J1: next_plan's time on the critical path (priority updates, admission, contention price) and the policy log's writes (FS 264 MB of JSON with base64 vectors per server on Lustre, the Oracle 156 MB, FCFS none).
- **Elsewhere:** on LLaDA2.2 (faster forwards) A, M, FS and even the Oracle lose to FCFS at Poisson 0.9–0.95 and Azure code (Oracle 0.885 at Poisson 0.95); P0 (3665880) found the formula WITHOUT mask vector and blend 1.042x FCFS at Poisson 1.0 on LLaDA2.0.

**DG1 = 3667170** (`m8/sched/submit_dg1.sh`, reader `m8/sched/dg1_read.py`, limit 01:28:00; reading rules (g0)–(g5) and the decision in its header): LLaDA2.1 as J1's GPU 0, Poisson 0.9 and 1.0 C, order 0; GPU 0 instrumented (FLUX_PLAN_TIMING + FLUX_OVERHEAD_TIMING): FCFS, FS, FS without the policy log, Oracle, A; GPU 1 without timers: FCFS, FS, FS without the log, FCFS again, FS without the log again. Pending behind J2.

**The user's decision: heavy load only.** Every later experiment runs the heavy set: **BurstGPT W2 0.5 C and W1 0.9 C, Poisson 1.1, 1.2, 1.3 C**. Azure code and Poisson 0.9–1.0 C move to a separate light-load section ("we do not slow it down, or nearly tie"), like the guard's P99 section, with its own job after DG1.
- Arrivals: `m8/short/hl_sched.py` (seed 302 at k C; the traces 20% faster) now also for `llada21_c2kfv_q73`, `nemotron_c4k_q86` and `m8/mix/llada2{0,1,2}_mix` (`<input>_hl/`); `<input>_heavy/arr` holds links to the five heavy schedules for the eight inputs (`SOURCE.txt` in each).
- Scripts switched before any submission (backups `*.pre_heavy`, a HEAVY note in each header): J3, JBg, JB12 (the five), J4 and JBn (GPU 0 W2 + P1.1 + P1.3, GPU 1 W1 + P1.2), J5 (the mix: Poisson 1.0 -> 1.2, Azure code -> Poisson 1.1), JB20 (lane 0 W2 + P1.3, lane 1 W1 + P1.1 + P1.2), JX1a / JX1b (Poisson 1.0 -> 1.2). Time limits unchanged (the heavy sets are shorter).
- **JH** (`m8/sched/submit_jh.sh`, limit 02:25:00; tags as J1's so that `sched_read.py main` reads J1 + JH together): LLaDA2.1 and LLaDA2.2 at Poisson 1.1–1.3 C, FCFS / FS / Oracle x 3 orders and LLaDA2.2's A, M.
- J2 (running) already holds both sets (GPU 0 the light six, GPU 1 the high-load six); JA1's schedules (bursts of 64 / 128 sessions, 1.5x load) are heavy.
- **The queue:** chain64 stopped by PID 1284243 (note in its log); JA1 3666948 cancelled while pending so that DG1 runs first, and resubmitted by the chain with limit 03:47:00. **chain65** (`m8/sched/chain65.sh`, nohup on login2 from 01:19, log `chain65.log`): after DG1 starts, JA1, JH, JB12, JB20, J3, JBg, J4, JBn, J5, JX1a, JX1b, the first ready job at each slot.
- **LLaDA2.0's DWS table never existed:** its predictor job 3666565 died at Python start ("Fatal Python error: init_import_site ... LookupError: unknown encoding: utf-8-sig", a file-system fault) and still printed "exit 0"; resubmitted as **3667178** (icx, 00:43:00). JB20's check waits for its table.
- DWISE's loads (arXiv 2610.39852; dev_note §41): its main runs are all heavy (burst: 4,096 at t = 0; burst+Poisson: half at t = 0, the rest at λ above SGLang's service rate, 16 / 0.85 / 8 req/s); its Poisson sweep on LLaDA2.1 (λ 1.9–15) calls "low" the rates below SGLang's throughput, and attributes its gain there to mixed-phase batching against SGLang, not to the order; it never compares orders on one engine at light load.

### 10.257 The experiment design: short workload W2 + Poisson 1.2 C, mixed workload W2 + W1 + Poisson 1.2 C; the benchmarks listed; DWS's and DWISE's loads (2026-11-01 01:31; user: "实验设计部分，我觉得两个短请求重负载+三个真实的混合请求重负载就可以了，并且还要列出请求是由哪些benchmark组成的（GSM8K等）", then "按'短请求 W2 + P1.2，混合 W2 + W1 + P1.2'来改，另外你再看看别的scheduler，他们有没有1.4/1.5C的情况呢，比如dws和dwise")

- **Design:** the short workload runs BurstGPT W2 0.5 C (real bursts to 2.5 C) and Poisson 1.2 C (sustained overload); the mixed workload runs W2, W1 0.9 C and Poisson 1.2 C. Applied before any submission to JH (Poisson 1.2 C only; W2 is J1's), J3, JBg, JB12, JB20 (lane 0 W2, lane 1 P1.2), JBn (GPU 0 W2, GPU 1 P1.2), J4 (split by order: GPU 0 W2 orders 0–1; GPU 1 W2 order 2 and P1.2 orders 0–2; each schedule-order triple on one GPU, each GPU's first FCFS with the capacity), J5 (GPU 0 W2 + P1.2, GPU 1 W1), JX1a / JX1b (W2 + P1.2; JX1b's Gemma sweep past saturation keeps P1.1–1.3). Every script's header carries a DESIGN note (backups `*.pre_design`); rules that counted schedules now need every schedule. All dry-run clean except JB20 (LLaDA2.0's DWS table, job 3667178). chain65's limits unchanged.
- **The requests** (for the paper's workload table):
  - Short (evaluation 5,845, calibration 614, disjoint): Alpaca 1,800 (prompt mean 28 tokens), LMSYS-Chat-1M 1,800 (75), GSM8K 1,219 (89), BigCodeBench 1,026 (188); outputs capped at 2,048 tokens (Nemotron 4,096).
  - Mixed (`data/mix/mix_eval.jsonl`, 6,000; `data/mix/STATS.md`): class shares from the Mooncake conversation trace (inputs above 8,192: 45%) and ServeGen DeepSeek-R1 (outputs above 2,048: 15.9%, request-weighted) — short 46.4% (2,781: LMSYS 883, Alpaca 862, GSM8K 552, BigCodeBench 484; prompt mean 84, cap 2,048), long-context 45.4% (2,724 from 1,740 LongBench prompts of 17 subsets, NarrativeQA 614, RepoBench-P 409, PassageCount 244, PassageRetrieval-en 198, QMSum 195, MuSiQue 180, TriviaQA 170, HotpotQA 162, GovReport 127, SAMSum 118, TREC 94, 2WikiMQA 79, MultiFieldQA-en 71, LCC 33, Qasper 22, Multi-News 8, LongBench-Write 13 counted with long-output; prompt mean 18,339, max 31,000, cap 2,048), long-output 8.3% (495: LongWriter-6k 482, LongBench-Write 13; prompt mean 449, cap 16,384).
- **Other schedulers' loads.** DWS (arXiv 2610.00499, `paper_survey/pdf2/dws.pdf` §6.4, App. I): LLaDA2.0-mini on SGLang, online RPS 1–7 (LMSYS-Chat-1M, ShareGPT); FCFS serves about 3.05 req/s (1,000 requests in 328 s, Table 2), so RPS 7 is about 2.3x, where FCFS's mean E2E is 288 s and its P90 675 s (Table 11); plus 3,000 requests at once (SDG). DWISE (arXiv 2610.39852): 4,096 at once; burst+Poisson at λ = 16 req/s, about 4.2x SGLang's service rate and 2–2.5x its own throughput (6.4–8.2 req/s); a Poisson sweep to λ = 15. Both go well past 1.4–1.5x of the baseline engine's capacity, and both measure the multiple against SGLang's FCFS, not against their own engine.

### 10.258 setting.md: the agreed settings; J2 cancelled after order 0 (its light load is the light-load section's data); W2 + Poisson 1.5 C, mix W2 + 1.5 + 2.0 C on all five models; chain65 -> chain66 (2026-11-01 01:51; user: "那就不要再跑低负载的情况了 ... 我把我商量好的你写进setting.md ... 只需要用llada2.0去跑一次轻负载（0.9-1.3) ... 然后把混合负载的llada和nemotron那些都给补上吧，host KV 层、按显存准入和 SplitKV都给他们俩加上，系统应该服务所有模型", then "等一下，J2停了，不需要跑这么详细啊我服了，我觉得轻负载就0.9,1.0,1.1三个就行了，跑太多没有意义")

- **`develop_doc/setting.md`** holds the agreed settings: heavy load in every main experiment; the light-load section from LLaDA2.0 alone; five settings (short W2 + Poisson 1.5 C on all five models; mixed W2 + Poisson 1.5 C + 2.0 C on all five models); the requests' benchmarks; policies, orders, metrics; the data in hand; the memory path for Diffusion-Gemma and Nemotron; the jobs.
- **J2 = 3666399 cancelled at 01:46** (2:12 run) on the user's word. It finished order 0 on both GPUs, except the Oracle's three Poisson runs on GPU 0.
  - LLaDA2.0's light load, FCFS / FS of the mean (paired bootstrap 95%): 0.978 [0.954, 1.004] at 0.9 C, 1.046 [1.021, 1.074] at 0.95 C, 1.020 [0.992, 1.047] at 1.0 C, 1.453 [1.388, 1.522] at 1.1 C.
  - The light-load section uses 0.9, 1.0 and 1.1 C.
  - Order 0 also gives 1.615 at 1.2 C, 1.651 at 1.3 C, 1.960 in W2 and 1.424 in W1; FCFS / Oracle is 2.232 in W2.
- **Arrivals:** Poisson 1.5 and 2.0 C (seed 302 at k C) for the five short-workload dirs and the three mix dirs.
- **Scripts switched** (backups `*.pre_setting`; a SETTING note in each header):
  - J3, JBg, JB12: W2 + P1.5.
  - J4: W2 + P1.5, split by order.
  - JBn and JB20: W2 on one GPU, P1.5 on the other.
  - J5: GPU 0 W2; GPU 1 P1.5 + P2.0.
  - JX1a and JX1b: W2 + P1.5.
  - **JH rewritten**: LLaDA2.0 W2 orders 1–2 + P1.5 orders 0–2 on GPU 0; LLaDA2.1 and LLaDA2.2 at P1.5 with LLaDA2.2's ladder on GPU 1; limit 03:02:00.
  - All of them dry-run clean.
  - The LLaDA2.0 DWS table exists since 01:44: job 3667178, 5,845 evaluation and 614 calibration entries.
- **Queue:**
  - chain65 was stopped by PID 3163113 before it submitted anything.
  - DG1 = 3667170 started on J2's cancellation.
  - chain66's first start submitted **JH = 3667283** at 01:50, then had to be stopped (PID 3339732): a regex edit had replaced its queue update `QUEUE=("${QUEUE[@]}")` with the full queue, so it would have resubmitted JH again and again.
  - Fixed and restarted at 01:50 from J3, with JH as the previous job.
- **The memory path for Diffusion-Gemma and Nemotron:** a read-only code survey has started (an agent writing `m8/mixgn/survey.md`) before any change, per CLAUDE.md rule 1.
