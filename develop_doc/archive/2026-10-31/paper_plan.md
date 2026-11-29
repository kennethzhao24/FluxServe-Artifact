# OSDI '27 plan: FlowServe (the paper's name for FluxServe)

**Decisions** (user, 2026-10-18):
- "肯定是合成一篇": one paper presents the team's dLLM serving engine together with this branch's scheduling work.
- "跨实例的部分先不做": the cross-instance layer is deferred; `instance.md` keeps its design survey.
- The team's draft is **`OSDI_2027___FlowServe/main.tex`** (repository root; read 2026-10-18). This plan follows the draft and lists what this branch contributes to it, what is missing, and what the team has to decide.

**Deadlines** ([OSDI '27 call](https://www.usenix.org/conference/osdi27)): abstract registration Tuesday 2026-12-01, 5:59 pm EST; full paper Tuesday 2026-12-08, 5:59 pm EST. As of 2026-10-18 that is 7 weeks.

---

## 1. What the draft says (state of 2026-10-18)

- **Title.** "FlowServe: Efficient Diffusion Language Model Serving with Dynamic Block-level Scheduling".
- **Authors.** Anonymous in the build. The commented author list has Youpeng Zhao (UCF, corresponding) and Meiling Wang (Purdue) as equal contributors, then Depeng Zhu, Yuzhang Shang, Haoran You and Jun Wang.
- **Thesis.**
  - Execution of a dLLM is easier to predict at block boundaries than that of an AR model, because denoising goes coarse to fine.
  - Hence a dynamic block-level scheduler with a *confidence-guided* priority. The intro describes it as "the likelihood of a request to be finished at the next block, from a weighted sum of prior blocks' confidence scores", inspired by speculative execution.
  - A fairness part, "Balancing with Fairness", with a note "Proposed Local Sum Technique", still to be written.
  - A hybrid attention runtime (FA4 + FlashInfer).
- **Implementation.** 32K lines of Python, 7.5K of C++/CUDA. flux-kernel (mixed prefill-decode attention, RMSNorm, MoE GEMM, CUDA graphs); flux-scheduler based on tokenspeed-scheduler, with the confidence-aware scheduler in C++.
- **Claim.** "Up to 6.4× higher throughput under the same latency constraint" against vLLM and SGLang. This comes from the team's runs; it is not in this branch's logs.
- **Evaluation set-up as written.**

  | Item | What the draft states |
  |---|---|
  | Hardware | **a DGX B200** (8 × B200-180GB SXM) |
  | Models | LLaDA2.0 mini (16B-A1B) and flash (100B-A6B); Nemotron-Labs-Diffusion 3B / 8B / 14B; Diffusion-Gemma 26B-A4B; FP16 |
  | Metrics | TTFT and TPOT are said not to fit, and a "block-level token latency" is proposed. Its definition as written, blocks divided by tokens, needs fixing |
  | Baselines | SGLang 0.5.12.post1 with FCFS and with longest-output-first (LOF); an Oracle. vLLM 0.26.1 for Diffusion-Gemma is commented out |
  | Workloads | GSM8K and HumanEval, offline batches and online Poisson arrivals, the `evalscope` client. "Chatbot / agentic / synthetic traces" still empty |

- **Empty so far.** Background and challenges; all results; block-size and concurrency studies; ablations; related work on serving systems.
- **Written by this branch (2026-10-18, user request).** Section 3.2, "Dynamic Block-level Scheduler":
  - workload analysis, with the full-split numbers of LLaDA2.0-mini;
  - predictability at block boundaries (τ 0.33 at admission, 0.38 to 0.56 after one to six blocks);
  - the train-free estimator (A's kNN);
  - confidence-aware scheduling (SRPT at sub-block plans), with Algorithm 1;
  - balancing with fairness (the Boost guard with γ = C / (W + 1 s), Equations 1–2).
  - New bib entries `boost`, `srpt`, `trail`, `dws`.
  - Outside Section 3.2 only one sentence of the introduction changed: the weighted-sum description, aligned with Section 3.2.
  - **Workload analysis of three models** (user request, same evening; `dev_guide.md` Section 10.47). Figure 3 now has three subfigures:
    - (a) the team's LLaDA2.0-mini panel, unchanged;
    - (b) Diffusion-Gemma and (c) Nemotron-14B, from this branch's HumanEval traces in the same layout.
    - The paragraph gives the CV, the same-length spread and the within-request CV of all three models.
    - The figure takes about two thirds of a page. A compact 2 × 3 grid is possible if space is short, but (a) would then have to be redrawn from our own trace.
  - **Estimator split and analysis** (user request, same evening; `dev_guide.md` Section 10.49):
    - Offline Calibration (prompt vector, layer-12 mask vector, Eq. 1);
    - Analysis of the Prompt Representation (Eqs. 2–3, Table 1: why centre and remove two directions);
    - Dynamic Adjustment at Block Boundaries; Algorithm 1 with `OnFirstForward`.
    - Corrections: the P99 ratios are FCFS / policy (now written as "1.2× / 1.8× that of FCFS"), and τ with two directions removed is 0.38, not 0.39.
  - **Platform (user, 2026-10-18):** Blackwell is the main platform; the PRO 6000 first, the B200 second.
  - **Evaluation with the latest results** (user, 2026-10-19: "还是模仿过去osdi和serving paper的写作风格，把最新的结果写进paper"; `dev_guide.md` Section 10.63): §5.1 extended for the PRO 6000 runs, §5.3 Latency under Bursty and Steady Load (Figure 8: mean and P99 on a log scale, request order 0, no whiskers; the user preferred this to a version normalized to FCFS), §5.4 Ablation (Table 2), accuracy across models (Table 3) and overhead; §3.4, §3.5 and Figure 5's note moved to the final engine's numbers.
  - **Figure style** (user, 2026-10-19 16:20; `dev_guide.md` Section 10.64): the user's figures (4 to 8) share one style, following DistServe, Sarathi-Serve, Llumnix, VTC and ServerlessLLM.
    - Font and colours: DejaVu Sans Condensed; FlowServe blue, the references grey, the alternatives orange and green; the diagrams fill with tints of the same hues.
    - Definitions: `m5/paperstyle.py` for the plots; the `fs*` colours and `\figfont` in `main.tex`'s preamble for TikZ.
    - Ken's figures (1 to 3) stay as they are.
- **Writing rules from the user (2026-10-18).**
  - The system is always `\ourmethod` (FlowServe, defined at line 89 of `main.tex`). The anonymized name is required by the OSDI '27 call, because FluxServe is public.
  - The user is responsible for the engine and the scheduler parts.
  - Other sections already written (Implementation and the rest) are not changed unless they conflict.
  - No dashes; long sentences with subordinate clauses where they fit.
  - The draft compiles with texlive/2025 without errors.
- **Figures.**
  - `fcfs.png`: five requests in two lanes; confidence-guided order cuts the total queuing from 9 to 3 units.
  - `nfw.png`: LLaDA2.0-mini on 100 HumanEval samples; forwards against generated tokens per sample, and the median forwards per block index.
  - `bg.png`: background.

**2026-10-20, 22:43: the engine part re-conceived** (user: the narrative made general, a large R runs the three steps, a small R on agents and Diffusion-Gemma adds probes, and the engine part is written after OSDI serving papers). `main.tex` now has Section 4, "The FlowServe Engine" (4.1 a resident set bounded by memory, 4.2 sub-block plans and preemption without recomputation, 4.3 probes for memory-bound resident sets, 4.4 signals from one read of the logits), in place of Section 3.6 and Section 3.4; survey in `dev_note.md` Section 16; `status.md` Section 0.1.

**2026-10-20, 23:02: Figures 2 and 3 after the team's comments.** Figure 2 (c), the components of a standard LLM serving system, drawn over the empty right third of `bg.png`; Figure 3 redrawn in two rows of (a)'s size, LLaDA2.0-mini and Nemotron-Labs-Diffusion-14B, without Diffusion-Gemma; the workload paragraph follows (`status.md` Section 0.1).

## 2. What this branch brings to each part of the draft

| Draft part | Measured in this branch (`result.md`, `dev_guide.md` Section 10) | To decide or add |
|---|---|---|
| Workload analysis (`nfw.png`) | Traces of the full splits (614 calibration + 5845 evaluation prompts) for LLaDA2.0-mini, LLaDA2.2-mini and Diffusion-Gemma; M5 adds four models. A request's forwards: coefficient of variation 0.99, 1st to 99th percentile 5 to 912 on LLaDA2.0-mini. Steps per block vary within a request | The figure on a full split and on several models instead of 100 HumanEval samples; the per-model numbers are ready |
| **"Easier to predict at block boundaries"** (the key insight) | Kendall τ of the estimate against the true remaining work: 0.33 at admission, **0.38 → 0.55 from the first to the sixth finished block** (engine logs, LLaDA2.0-mini); 0.62 with the first denoising step's mask vector. Gemma at admission 0.424 | **This is the measured evidence for the thesis**: τ rising block by block. A figure of τ against the block index, per model |
| Confidence-guided scheduling | Policy **A**: features of each finished block (confidence mean and minimum, entropy, EOS mass, positions committed per forward) → the 20 nearest calibration states → expected remaining forwards; preemptive SRPT at block and sub-block boundaries; a train-free admission prior from the prompt's token embeddings. A vs FCFS: mean 1.3–1.9× better in bursts on three models | **Which estimator the paper presents.** A is measured on three models (four more running) and predicted by a validated simulator. The draft's weighted sum of prior confidences is not built. Recommendation: present A as the confidence-aware scheduler (its features are prior blocks' confidence statistics); the weighted sum can be an ablation row if the team wants it |
| Balancing with fairness, "Local Sum" | The **Boost guard**: priority = arrival time − a boost that shrinks with the remaining estimate, with γ = C / (W + 1 s), where **W is the local sum of estimated remaining work**. At C = 1 on LLaDA2.2 / Gemma / LLaDA2.0-mini: worst P99 0.71 / 0.74 / 0.78× of FCFS's (A: 0.45 / 0.13 / 0.41×), keeping 1.23 / 1.30 / 1.25× of the mean (A: 1.35 / 1.62 / 1.40×; geometric means over the four schedules with a queue) | Probably what "Local Sum" means; to confirm with the team |
| Hybrid attention runtime | FA4 for the LLaDA models, FlashInfer for Diffusion-Gemma | The team's part |
| Engine mechanisms not in the draft | Plans of T forwards decoupled from blocks + fused decode step: 2.03 → 2.87 req/s (+41%); `decode_with_prefill`: 12–45% lower mean; MoE tables +17%; Gemma continuous batching 1.02 → 1.68 req/s | Which of these the paper includes |
| Implementation | The policy is Python on top of flux-scheduler's C++ priority interface (`UpdatePriority`); the fused step is a Triton kernel | The draft says "in C++"; the wording has to match what exists |
| Evaluation: platform | Everything on the RTX PRO 6000 (Stampede3) | **The draft's platform is a DGX B200.** This branch's sm_100 path is compile-checked only: FA4 targets Blackwell natively, and the fused step was compiled for sm_90 and sm_120, not sm_100. Who runs the B200 and with which access |
| Evaluation: models | Done: LLaDA2.0-mini, LLaDA2.2-mini, Diffusion-Gemma. Running (M5): LLaDA2.1-mini, Nemotron-14B, I-DLM-8B / 32B | **Missing against the draft**: LLaDA2.0-flash (TP / EP 4: fits a B200 node) and Nemotron 3B / 8B. **Extra against the draft**: LLaDA2.1/2.2, I-DLM. Keep them as breadth (appendix), or drop |
| Evaluation: baselines | FluxServe FCFS with `decode_with_prefill`, A, guard, B (DWS's aging), Oracle, SJF at admission (DWS's discipline with our estimate); MLFQ in the simulator | SGLang 0.5.12.post1 FCFS and LOF on the same GPU and models (harnesses in `test/benchmark/sglang`); FluxServe FCFS as the engine-only point, so that engine and scheduler gains are separate; vLLM for Gemma |
| Evaluation: workloads | GSM8K + BigCodeBench + Alpaca + LMSYS prompts on real bursty arrival traces (BurstGPT, Azure code) and Poisson, re-based to each engine's capacity | Use the bursty traces as the draft's "chatbot traces" (they are where scheduling matters: under Poisson below capacity A gains nothing on LLaDA2.2); GSM8K + HumanEval Poisson as the second workload; evalscope and/or our client |
| Evaluation: metrics | Mean, P50, P90, P99, TTFB (time to the first block), per-token latency, GSM8K accuracy | "Throughput under the same latency constraint" needs load sweeps (capacity at an SLO); the block-level token latency's definition |
| Sensitivity and ablations | R = 64 / 1024; plan length T; mask vector; first block first; guard C; SJF at admission against preemption | Block size (the branch fixed 64; LLaDA2's graphs are gated to 64 with FlashInfer); concurrency |

## 3. Decisions for the team

1. The scheduler the paper presents: A + guard (measured), or the draft's weighted sum of confidences (not built).
2. The B200: access, who runs it, and when. The branch's code has to be brought to sm_100 first.
3. Models: add LLaDA2.0-flash and Nemotron 3B / 8B; keep or drop LLaDA2.1/2.2 and I-DLM.
4. Workloads and metrics: bursty traces with our metrics, and/or GSM8K + HumanEval Poisson with evalscope; the definition of block-level token latency.
5. Which engine mechanisms of this branch are in the paper.
6. Section ownership.

## 4. Timeline (assuming the B200 is available from week 2)

| Week | Dates | GPU | CPU, code, writing |
|---|---|---|---|
| 1 | Oct 19–25 | <ul><li>PRO 6000: M5 continues; add Nemotron 3B / 8B.</li><li>SGLang FCFS / LOF baselines on the PRO 6000.</li></ul> | <ul><li>A branch package for the B200: source tree, job scripts, sm_100 compile of the fused step.</li><li>The workload figure on the full splits.</li><li>τ by block per model.</li><li>SLO attainment from the existing logs.</li></ul> |
| 2 | Oct 26–Nov 1 | **B200**: FluxServe FCFS vs SGLang FCFS / LOF; FluxServe + A and + guard; Oracle. LLaDA2.0-mini, Gemma, Nemotron | design text (scheduler, guard) |
| 3 | Nov 2–8 | B200: LLaDA2.0-flash (TP / EP 4); load sweeps for throughput at a latency constraint | evaluation text |
| 4 | Nov 9–15 | B200: ablations, block size and concurrency; reruns | figures |
| 5 | Nov 16–22 | reruns | full draft |
| 6 | Nov 23–29 | — | revision; **abstract Dec 1** |
| 7 | Nov 30–Dec 8 | — | **paper Dec 8** |

What to cut, in this order:
1. LLaDA2.1/2.2 and I-DLM (to an appendix or out);
2. the trained-predictor baseline;
3. the PRO 6000 as a second platform.

## 5. Hardware

| Platform | Role |
|---|---|
| **DGX B200** (team; 8 × B200-180GB SXM) | the draft's platform |
| **RTX PRO 6000** (Stampede3 rtx-small) | development; every number of this branch so far; a possible second platform |
| **H100 / GH200** | not needed by the draft. FluxServe's sm_90 path is validated on the GH200; Stampede3's h100 nodes have 4 × H100 SXM5 96 GB |

## 6. Risks

- **The branch's code on sm_100 has not run.** A short B200 check comes before any long B200 run: texts one request at a time, then a burst.
- **The draft's scheduler and the measured one differ.** The paper must describe what was measured.
- **Comparisons must be fair**: the same decoding parameters and output caps on both systems, each tuned, and FluxServe FCFS reported next to the scheduler.
- **Texts depend on the batch** (`dev_guide.md` 10.43, 10.45). Quality is stated as accuracy, not as identical text.
- **Time.**

- 2026-10-19 22:40 (user: "方法描述（CLAUDE.md）和论文也相应更新"): the method now includes the arrival probe. `main.tex` §3.4 "Probing Waiting Requests Before Admission", Algorithm 1 (OnProbe, a probe step per round), Figure 4's Stage 2 and control plane, the overview, `skippredict` in `ref.bib`; the engine numbers come from PR1 (a blue note until then). Evaluation to add after PR1: the probe's rung in Table 2 and, if it helps, W2 in Figure 8.
