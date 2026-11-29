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

Raw outputs live under `/scratch/11683/mwang26/fluxsched/` (purged after about 10 days without access). Findings 10.1–10.199 (2026-10-08 to 2026-10-29) are in `archive/dev_guide_findings_10.001-10.199.md`, findings 10.200–10.244 (2026-10-29 to 10-31) in `archive/dev_guide_findings_10.200-10.244.md`, with their numbers; cite them by number as before. This section keeps the findings since 10.245 (2026-10-31 onward). The evaluation's settings are in `setting.md`.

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
  - **Correction (2026-11-01):** the numbers above kept the first 10% of arrivals. With the warm-up excluded, as the protocol requires: 0.977 [0.953, 1.004] at 0.9 C, 1.037 [1.008, 1.067] at 1.0 C, 1.485 [1.415, 1.557] at 1.1 C, 1.663 at 1.2 C, 1.701 at 1.3 C, 1.988 in W2 (FCFS / Oracle 2.272). `result.md` holds the corrected set.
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


## 11. Open Questions

The open items are in `status.md` §0.3. The old table (Q1–Q17, most of them decided) is archived with findings 10.200–10.244.
