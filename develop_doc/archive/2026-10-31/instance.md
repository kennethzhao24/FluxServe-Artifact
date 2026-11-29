# Cross-instance scheduling for diffusion-LLM serving with the train-free predictor

> **NOT BEING DONE FOR NOW.** The user deferred the cross-instance part on 2026-10-18: "跨实例的部分先不做，仅保留一份instance.md，并在最开头写清楚暂时不做".
> - This file is kept as the design survey for later.
> - Nothing in it is planned, built, simulated or scheduled on a GPU.
> - It is not part of the current paper plan (`paper_plan.md`).

Design survey and proposal, 2026-10-18. User request: "你可以再去github和论文里找一下dllm的跨instance调度该怎么设计，尤其是要配合我们设计出来的这个predictor，写成instance.md".

**Status.** Nothing is built and nothing has been simulated. Section 5 is the plan for checking the design, simulator first. The single-instance method this builds on is in `result.md` Section 0, `dev_guide.md` Sections 10.32 and 10.43–10.45, and `dev_note.md` Sections 3, 4, 6 and 10.

**Scope.**
- K instances of one dLLM model (data parallel; an instance is one FluxServe server on one GPU or on a TP group), with one router in front.
- Each instance keeps its own scheduler: A (preemptive SRPT on the estimate) with the Boost guard.
- The question is what the router does: where a request goes, whether it waits at the router, and whether a running request moves.
- Not in scope:
  - several models;
  - prefill / decode disaggregation (Sangam, [arXiv 2607.04206](https://arxiv.org/abs/2607.04206), measures it for dLLMs);
  - prefix-cache affinity (our workloads share no prefixes; Section 4.6 says where it would enter).

---

## 1. What the predictor offers a router

These are facts of the single-instance system, not new assumptions.

| Signal | Where it exists | Cost | Quality |
|---|---|---|---|
| **Admission estimate ê** (total forwards), from the prompt vector: the mean of the prompt's rows of the serving model's input-embedding table, 20 nearest calibration prompts (`PromptNeighbors`) | anywhere the tokenizer, the embedding table (0.6–1.6 GB in CPU memory for our models) and the profile are; **a router can compute it before choosing an instance** | a tokenisation, a table lookup and a 20-NN over 614 vectors; no GPU | Kendall τ against the true total: 0.33–0.44 (LLaDA2.0-mini 0.33 on the engine's logs; Diffusion-Gemma 0.424 on the engine, 0.435 held out) |
| **Refreshed estimate** after every finished block (`NeighborModel` on the block's statistics) and, optionally, after the first denoising step (mask vector) | inside the instance only | already computed by the policy | τ 0.38 → 0.55 from the first to the sixth finished block; 0.62 with the mask vector |
| **Work in the system** W_i = step_i × Σ estimated remaining forwards of the instance's live requests | computed once per second by the guard (`RequestPolicy._boosted`) | free | **Sums are accurate where single estimates are not.** The sum over the queue is within about 10% of the truth (estimated / true: median 0.94–1.01, P5–P95 0.90–1.09 in the bursts). Single estimates regress to the mean: 0.59–0.80 of the truth for the third of the requests with the most work, 2.1–3.6× for the third with the least (`dev_guide.md` 10.32, check 2) |
| **Step constant** step_i (wall time per row-forward at saturation) | measured per engine | free | 1.45 ms LLaDA2.0-mini, 1.72 ms LLaDA2.2-mini, 22.8 ms Diffusion-Gemma (`dev_guide.md` 10.32, 10.45) |

Two consequences for the design:
- **Forwards are a hardware-independent unit.** The estimate does not depend on the GPU; only step_i does. Heterogeneous instances are a matter of step_i (DWS, [arXiv 2610.00499](https://arxiv.org/abs/2610.00499), makes the same point for its predictor).
- **The router should use the estimate through sums and through order, not as a per-request deadline.** Work per instance and work per size class are accurate. One request's estimate is right in rank about two times in three.

---

## 2. Prior art

### 2.1 Open-source routers (read in their repositories, 2026-10-18)

| System | Placement rule | Load signal | Predictions | Migration | What we take |
|---|---|---|---|---|---|
| vLLM v1 data-parallel client (`vllm/v1/engine/core_client.py`, as in TeDiServe's fork) | the engine with the fewest (waiting, running) requests | request counts | no | no | the JSQ baseline |
| SGLang model gateway ([`sgl-model-gateway/src/policies`](https://github.com/sgl-project/sglang/tree/main/sgl-model-gateway/src/policies): `cache_aware.rs`, `power_of_two.rs`, `round_robin.rs`, `random.rs`, `consistent_hashing.rs`, `prefix_hash.rs`, `bucket.rs`) | `cache_aware`: the worker with the longest prefix match in an approximate radix tree of past requests. When the system is imbalanced (max − min > `balance_abs_threshold` **and** max > `balance_rel_threshold` × min), the shortest queue instead | pending requests | no | no | a balance test with an absolute and a relative threshold, and a fallback to the least loaded instance |
| NVIDIA Dynamo KV router ([docs](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/kv-aware-routing.md)) | the lowest projected cost: the prompt work not covered by cached KV, plus the active prefill and decode load | KV events, active blocks | no | no | cost = work that the instance must still do, in one unit |
| llm-d inference scheduler ([latency predictor](https://llm-d.ai/docs/architecture/advanced/latency-predictor)) | the lowest predicted TTFT / TPOT. With an SLO, the headroom (SLO − prediction), either "least" (pack near the SLO) or "most" (spread); a weighted random pick among scores | queue depth, running requests, KV utilisation, prefix hit, input length | **an online-trained latency model** (XGBoost, sliding window, stratified buckets, about 5% MAPE) per pod; homogeneous pools only | no | prediction used for placement, and the weighted random pick against herding |
| AIBrix gateway ([`pkg/plugins/gateway/algorithms`](https://github.com/vllm-project/aibrix/tree/main/pkg/plugins/gateway/algorithms), [`queue/slo_queue.go`](https://github.com/vllm-project/aibrix/blob/main/pkg/plugins/gateway/queue/slo_queue.go)) | `load-balance`: (running + λ · queued) / EWMA(output tokens per s) × (1 + α (1 − free KV)²), so a faster GPU gets more traffic. **`SLOQueue`**: a router-side queue, served in pull mode when an instance can take a request, ranked per request against each deployment's latency profile, FIFO fallback | committed requests over measured drain rate; KV pressure | an output-length predictor per model feeds the SLO ranking | no | **capacity (drain rate) kept apart from load (committed work)**; **a central queue with reordering at the router** |
| Llumnix (OSDI '24; [llumnix-project/llumnix-ray](https://github.com/llumnix-project/llumnix-ray), `llumnix/global_scheduler/`) | dispatch `Load`, `Queue`, `Balanced`, `RoundRobin`, `CacheAware`, a random pick among the top k | a load metric per instance ("virtual usage" in the paper) | no | **live KV migration**. `Balanced` pairs the most and least loaded instances and migrates only if the difference shrinks; also `Defrag`, P/D and `Failover`. The request to move is chosen by length: last, longest or shortest running, or first waiting (`llumlet/local_migration_scheduler.py`) | migration as continuous rebalancing, with a test that a move improves the balance |
| TeDiServe (EuroSys '27; [uw-mad-dash/TeDiServe](https://github.com/uw-mad-dash/TeDiServe), `vllm/v1/core/sched/tediserve_scheduler.py`) — **the only dLLM cross-instance scheduler found** | **one central scheduler over all executors, every step.** Requests not yet placed go in arrival order to the executor with the smallest projected batch, if that lowers the profiled step latency (`find_best_executor`). A running request may move, but with approximate KV caching **only at the start of a new block** (`can_migrate`) | projected batch size; a latency profile per TP degree and batch | LightGBM remaining steps × profiled step latency. These estimates decide SLO feasibility and the per-request confidence threshold, **not the order or the placement** | at block starts, by re-placing the request | block boundaries as migration points; the projected batch between updates |

### 2.2 Papers

- **LMetric** (OSDI '26, [arXiv 2603.15202](https://arxiv.org/abs/2603.15202)): the score is (new prefill tokens if routed there) × (current batch size). The product needs no weight, because the weights of a linear combination cancel when two instances are compared. Our analogue would multiply a cache term (none for our workloads) with a work term.
- **Intelligent Router** ([arXiv 2408.13510](https://arxiv.org/abs/2408.13510)): a trained response-length predictor, an estimate of the cost of mixing prefill-heavy and decode-heavy requests on one instance, and a reinforcement-learning agent; 11% lower end-to-end latency on public data.
- **BalanceRoute** ([arXiv 2605.06113](https://arxiv.org/abs/2605.06113)): imbalance between data-parallel ranks at every decode step, a lookahead with a termination classifier; 144 NPUs.
- **Calibrate, Then Route** ([arXiv 2609.16206](https://arxiv.org/abs/2609.16206)): a router that estimates the added completion time per instance from the prompt length, the predicted output length and KV pressure.
  - It needs cost constants calibrated on the hardware: constants from the simulator alone lose 4.5 points of goodput.
  - It helps with larger pools and heterogeneous traffic.
  - The gain disappears with three instances, and under extreme scarcity greedy cost minimisation concentrates load, so blind spreading is better.
- **TeDiServe's evaluation** is in `dev_note.md` Section 10.
- **Load balancing guardrails** (Grosof, Scully, Harchol-Balter, SIGMETRICS '19; [arXiv 1905.03439](https://arxiv.org/abs/1905.03439)). The central theory result for this design.
  - With **SRPT at the servers**, the dispatching rules that are good for FCFS servers go wrong: Least-Work-Left with SRPT servers can be **5× worse than random dispatching** at high load. Unguarded random dispatching with SRPT servers is k times worse than optimal as load → 1.
  - The fix (Algorithm 1, "Guarded-P"):
    - sizes are grouped into ranks r = ⌊log_c x⌋, with c = 1 + 1 / (1 + ln(1 / (1 − ρ)));
    - every server s keeps a counter G_s^r of rank-r work dispatched to it;
    - a job of size x and rank r may go only to the servers with G_s^r + x ≤ min_s′ G_s′^r + g · c^(r+1) (tightness g ≥ 1);
    - among those, any policy P chooses: random, round robin, least work left;
    - a server that empties resets its counters to the current minimum.
  - **Any guarded policy is heavy-traffic optimal**: its mean response time tends to that of one k-times-faster SRPT server. In simulation, guards also help at moderate load (a factor of 3 at ρ = 0.8 for LWL).
  - Assumptions: Poisson arrivals, known sizes, one job at a time per server.
- **SRPT for multiserver systems** (Grosof, Scully, Harchol-Balter, Performance '18; [arXiv 1805.07686](https://arxiv.org/abs/1805.07686)): SRPT with a central queue over k servers (SRPT-k) is heavy-traffic optimal in the M/G/k. With unknown sizes the analogue is monotonic Gittins ([Scully et al., Performance '20](https://www.performance2020.deib.polimi.it/wp-content/uploads/2020/11/Performance_2020_paper_107.pdf)).
- **Scheduling with predictions and the price of misprediction** (Mitzenmacher, ITCS '20; [arXiv 1902.00732](https://arxiv.org/abs/1902.00732)): the performance of shortest-*predicted*-(remaining)-processing-time for a single queue, as a function of the prediction error. It applies inside an instance; we found nothing on dispatching with predicted sizes.

---

## 3. What is different for dLLMs, and for this engine

1. **The unit of work is a forward of one request, and requests differ by two orders of magnitude** (LLaDA2.2-mini in A's run: median 51 forwards, P90 245, P99 475). The estimate is in forwards; seconds need step_i.
2. **An instance is a small multiserver, not one server.**
   - A plan runs up to B_f rows (32 for LLaDA, 8 for Gemma), and R requests hold KV (64 / 16).
   - A preempts among the residents and admits the smallest waiting estimate, so an instance behaves like an **SRPT-k server with k = B_f**, behind an admission limit R.
   - The cluster is therefore "dispatch to SRPT-k servers". The two results of Section 2.2 bracket it: guardrails (dispatch to single SRPT servers) and SRPT-k (one central queue).
3. **Natural migration points.**
   - At a block boundary, a request's state is its KV pages (prompt and finished blocks) plus the next block's seed, with no half-denoised block.
   - TeDiServe moves requests only there.
   - Moving one costs either a KV transfer (proportional to its context) or a recomputation on the target. For a dLLM, the recomputation is one prefill-like forward over the prompt and the generated tokens, about 12 ms + 0.03 ms per token in our cost model, against hundreds of decode forwards still to run for a long request.
4. **Estimates improve while a request runs** (τ 0.33 at admission, 0.55 after six blocks), and requests are long enough for that to matter: the router's view of running requests sharpens with every block. Migration can use the refreshed estimate; dispatch at arrival cannot.
5. **Rows leave forwards as they converge.** Diffusion-Gemma averages 4.5 rows per forward at saturation, against B_f = 8; BlockServe ([arXiv 2607.08930](https://arxiv.org/abs/2607.08930)) calls this convergence heterogeneity. Capacity is not rows × forward time; step_i measured at saturation absorbs it.
6. **Texts depend on the batch** in bf16 (`dev_guide.md` 10.43, 10.45). Moving a request changes its text the way any change of batch does, not its quality.

---

## 4. Proposed design

### 4.1 Architecture

```
clients ──► router ─────────────┬──► instance 1: FluxServe, A + guard, R residents, B_f rows
            │ estimator          ├──► instance 2
            │ instance monitor   └──► ...
            │ dispatch (4.2) / central queue (4.3)
            └ migration controller (4.4, phase 2)
```

- **Estimator.** The tokenizer, the input-embedding table and the policy profile of the model, the same file the instances load (`--policy-profile`). For each request: the rendered prompt, its vector, ê, and its rank r = ⌊log_c ê⌋. A few milliseconds of CPU.
- **Instance monitor.** Every 0.5–1 s it reads from each instance:
  - residents, waiting requests and free resident slots;
  - W_i;
  - the work per rank, V_i[r] = step_i × Σ remaining estimates of the live requests of rank r;
  - step_i as an EWMA of the measured time per row-forward;
  - the γ in force.

  Between two readings the router adds what it has dispatched itself, as TeDiServe's projected batch and LMetric's local counts do, so decisions within a second do not pile onto one instance.
- **Engine side.** One new endpoint per instance (or fields in `/metrics`) with those numbers. The policy already holds the estimate of every live request (`RequestPolicy.base`); W and V[r] are sums over it, computed whether or not the guard is on.

### 4.2 Dispatch at arrival: least relevant work, with guardrails (G-LRW)

For a request with estimate ê and rank r on instance i:

    relevant work   V_i(≤ r) = step_i × Σ_{rank ≤ r} remaining estimates on i        (what an SRPT instance runs first)
    score_i         = V_i(≤ r) + ê × step_i                                           (its predicted completion, SRPT view)

1. **Guardrails** on dispatched work, with sizes = ê × step_i (Algorithm 1 of Grosof et al.).
   - Each instance keeps the counters G_i^r; the safe set is S_safe = {i : G_i^r + ê·step_i ≤ min_j G_j^r + g · c^(r+1)}.
   - An instance with no live request resets its counters to the minimum.
   - g and c are taken from the paper first, then tuned in the simulator.
2. Among S_safe, the instances with a free resident slot; if none has one, Section 4.3.
3. **The smallest score_i**. Ties go to the instance with fewer residents, then at random.

*Why relevant work and not least work left or the shortest queue.*
- With SRPT inside an instance, a request waits only for work smaller than its own.
- LWL looks at all the work. It can send every short request to the instance whose total is smallest while that instance's short work grows, which is the failure the guardrails paper measures (5× worse than random).
- LRW looks only at the work that would run before the request. It is the SRPT-aware form of Dynamo's "work the instance must still do".

*Why the guardrails as well.*
- They hold whatever the base policy does wrong, including mistakes caused by bad estimates.
- They give the theory's guarantee for known sizes. For estimated sizes no analysis exists, so this is checked in the simulator.

*Why this suits our predictor.*
- It uses ê only through its rank and through sums per rank, which are the accurate parts of the estimate (Section 1).
- A misranked request moves one rank, and the error is spread over all instances by the guardrails.

### 4.3 Late binding: one queue at the router, ordered by the guard's key

**When dispatch at arrival commits too early.** In a burst every instance's resident set is full. A request dispatched at arrival then waits in one instance's queue for the rest of the burst, even if a slot frees elsewhere first.

**The alternative: one queue at the router.**
- The router keeps the waiting requests. When an instance reports a free resident slot, the router sends it the head of the queue; with several free slots, the choice among instances is by 4.2.
- The queue order is A's key (ê) or **the guard's key**, the boosted arrival time with γ = C / (W_total / K + 1 s), where W_total = Σ_i W_i + the queue's estimated work.

**What this is.**
- At the admission level it is SRPT-k with a central queue: heavy-traffic optimal for known sizes, Section 2.2.
- With the guard's key it is the same trade between mean and tail that the guard makes inside one instance.
- AIBrix's `SLOQueue` (pull mode) and TeDiServe's central scheduler have the same structure with other orders (an SLO rank; arrival order).

**What it costs.**
- One hop: the request waits at the router instead of in the instance. A waiting request has not been prefilled in FluxServe either, so no work is lost.
- The router becomes a single point of state.

**It matters only when resident sets are full.** Below that, every request is admitted at once and 4.2 decides alone. Inside each instance, A and the guard still preempt among the residents.

### 4.4 Migration at block boundaries (phase 2)

**Triggers**, checked once per second, as Llumnix's `Balanced` does: move only if the move reduces the imbalance.
- **Work imbalance**: max_i W_i − min_i W_i > θ × mean W.
- **Rank imbalance**: a guardrail broken at run time, V_i(≤ r) − V_j(≤ r) > g · c^(r+1) for a small rank. This is the case where short requests queue on one instance and not on another.
- **Starvation**: a resident whose sojourn exceeds a multiple of its instance's W. The guard reorders it inside the instance; migration lets it run somewhere less busy.

**Which request.** The one with the largest refreshed remaining estimate whose transfer is small against its remaining work: benefit / cost = (remaining estimate × step_i) / (transfer or recompute time).
- Moving a long request frees a resident slot for the short requests waiting on the busy instance, and lets the long one progress, which is a tail fix.
- Moving a short request gains little: under SRPT it runs soon anyway.
- This is the opposite of choosing by length so far (Llumnix): the refreshed estimate is the better signal.

**Mechanics.** At the request's next block boundary.
1. *Recompute (first)*: the target prefills the prompt and the generated tokens. This needs a prefill path that reproduces the block-causal KV of finished blocks; in exact arithmetic that is the commit forward's KV. It is to be checked per decoder.
2. *KV transfer (later)*: export and import of the request's pages (FluxServe's paged KV), with the next block's seed and the decoder's row state (edit budget, Gemma's random stream).

### 4.5 Heterogeneous instances and SLOs (phase 3)

- **Heterogeneous instances** (another GPU, another TP size) differ only in step_i. Work in seconds = forwards × step_i is comparable across them. This is AIBrix's drain-rate denominator and the calibration that "Calibrate, Then Route" shows is necessary.
- **SLO-aware placement**: the predicted completion on i is score_i of 4.2. Place where it meets the deadline, either packing near it or spreading, as llm-d's headroom does; otherwise the smallest. Use the refreshed estimate for requests that are already running.
- TeDiServe's knob, the confidence threshold as a load control, changes outputs and is left out.

### 4.6 Where other signals would enter

- **Prefix-cache affinity** (SGLang `cache_aware`, Dynamo, LMetric): multiply score_i by the uncached prefill work, as LMetric multiplies two indicators. This is relevant only when prompts share prefixes.
- **P/D disaggregation**: it would split the prefill, which for a dLLM is one forward among hundreds; Sangam reports 8–20% for prefill-heavy traffic. It is not a scheduling question for this design.

---

## 5. How to check it

### 5.1 Simulator first (CPU)

- **Model.** K instances, each the step-level engine model of `sim_online.py` (`simulate_steps`, `--engine quantum`, with the curves of each engine), on one event clock.
- **Workloads.** The existing schedules re-based to K × C, and the same request contents.
- **Dispatch policies.** Round robin, random, JSQ (residents + waiting), power of two, LWL, LRW, and the guarded G-RR, G-LWL and G-LRW. Then the central queue with A's key and with the guard's key, then migration.
- **Each with three kinds of size**: our estimates; the true sizes (the Oracle); the estimate with extra noise.
- **K** = 2, 4 and 8; homogeneous instances first, then two step_i values.
- **Metrics.** Mean, P50, P90, P99, TTFB and per-token latency; the slowdown per rank; the dispatcher's decisions per second.

**Expectations, to be confirmed or refuted:**
- *Guards.* The guardrails paper predicts that LWL loses to random with SRPT inside, and that G-* fixes it.
- *Size of the gain.* "Calibrate, Then Route" predicts small gains at K = 2–3. The bursts, where every resident set fills, are where the central queue should matter.
- *Estimates against true sizes.* The difference between the two shows what the predictor costs at the cluster level.

### 5.2 Engine

- *K = 2*: one rtx-small node (two PRO 6000), two FluxServe servers and the router on the node's CPU. LLaDA2.0-mini (C = 2.87 req/s per instance) and Diffusion-Gemma (1.68), at loads relative to 2C, A + guard inside both.
- *K = 4*: a DeltaAI GH200 node (four GPUs), or two rtx-small nodes. The network adds milliseconds to latencies of seconds.
- *Baselines*: the vLLM-style fewest-requests rule, SGLang's power of two, Llumnix's `Load`; each with A inside the instances, so that the comparison isolates dispatch, and with FCFS inside, to show the combined gain.
- *Metrics* as in `dev_note.md` Section 10, and the router's own cost: estimate time per request, decision time, and its CPU.

### 5.3 Phases

| Phase | What | Needs | Decides |
|---|---|---|---|
| 0 | K-instance simulator; the policies of 4.2–4.3 with estimates and true sizes | CPU | whether G-LRW / the central queue beat JSQ and LWL by enough to build |
| 1 | Router (estimator, monitor, G-LRW, central queue), the engine endpoint, K = 2 on rtx-small | engine endpoint + router process; GPU hours | the engine numbers |
| 2 | Migration at block boundaries, recompute first | prefill of generated blocks with block-causal KV; per-decoder state hand-over | whether migration adds to the central queue |
| 3 | Heterogeneous instances, SLO-aware placement, K = 4–8 | a second GPU type or more nodes | breadth |

---

## 6. Risks

- **Small K.** With two instances there is little to choose between ("Calibrate, Then Route": no gain at three). The guardrails theory is for a fixed K as load → 1, not for small K at moderate load. The simulator should say before the engine runs whether K = 2 shows anything.
- **Estimates in the guardrails.** The paper assumes known sizes. With τ ≈ 0.4, a request's rank is often wrong by one. The counters are sums, which are accurate, but there is no theory for this case.
- **Herding between monitor readings.** Bursts deliver tens of requests per second, and every decision moves W_i by the dispatched work. The local projection of 4.1 and a weighted random pick among close scores (llm-d) address it.
- **The router as a bottleneck or single point.** Arrival rates here are below 100 per second, and an estimate costs milliseconds. Its state (queue, counters) has to be rebuilt from the instances after a restart.
- **Migration correctness.** Recomputing the KV of finished blocks has to equal the committed KV for each decoder family (threshold, editing, Gemma's canvas, Nemotron, I-DLM). This is the same check as "texts identical one request at a time" for every engine change so far.

## 7. Not found, or not checked

- No dLLM cross-instance scheduler besides TeDiServe; searched for "diffusion language model multi-instance scheduling routing migration".
- No analysis of guardrails, or of any dispatching rule, with predicted (rather than known) sizes.
- llm-d's and AIBrix's predictors were read from their documentation and code headers, not run.
- Llumnix's virtual-usage formula was taken from the paper, not traced in `llumnix-ray`.
- Whether SGLang's dLLM path does data-parallel routing for LLaDA2.x was not checked.
