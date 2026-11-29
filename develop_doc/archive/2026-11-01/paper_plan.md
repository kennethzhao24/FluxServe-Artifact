# OSDI '27 plan: FlowServe (the paper's name for FluxServe)

**Current state (2026-10-31).** The paper is the local `OSDI_2027___FlowServe/main.tex` (25 pages, current data only, 8 runs marked `\tbr{}`; sources in `sources.md`; `status.md` Section 0). The engines it reports are `CONFIG.md`'s; the content plan below is of 2026-10-18 to 10-20 and is kept for its decisions and deadlines. The cross-instance survey moved to `archive/instance.md`.

**Decisions** (user, 2026-10-18):
- "肯定是合成一篇": one paper presents the team's dLLM serving engine together with this branch's scheduling work.
- "跨实例的部分先不做": the cross-instance layer is deferred; `archive/instance.md` keeps its design survey.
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

**2026-10-20, 22:43: the engine part re-conceived** (user: the narrative made general, a large R runs the three steps, a small R on agents and Diffusion-Gemma adds probes, and the engine part is written after OSDI serving papers). `main.tex` now has Section 4, "The FlowServe Engine" (4.1 a resident set bounded by memory, 4.2 sub-block plans and preemption without recomputation, 4.3 probes for memory-bound resident sets, 4.4 signals from one read of the logits), in place of Section 3.6 and Section 3.4; survey in `dev_note.md` Section 16; `archive/2026-10-31/status.md` Section 0.1.

**2026-10-20, 23:02: Figures 2 and 3 after the team's comments.** Figure 2 (c), the components of a standard LLM serving system, drawn over the empty right third of `bg.png`; Figure 3 redrawn in two rows of (a)'s size, LLaDA2.0-mini and Nemotron-Labs-Diffusion-14B, without Diffusion-Gemma; the workload paragraph follows (`archive/2026-10-31/status.md` Section 0.1).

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

## 7. Figure and narrative style (survey of 20 systems papers, 2026-10-31 15:48)

User, 2026-10-31: "你去看下其他system paper怎么画图的，图里文字一定要少，总体架构图可以是几个大部分：runtime, scheduler和control plan，里面不加细节，等底下专门讲到scheduler和runtime的时候再补充细节图。但不管是什么图，字都要少。你可以去多读读别的系统会议图风格，叙事风格".

**Papers read** (PDFs in `/scratch/11683/mwang26/fluxsched/paper_survey/pdf/`; overview figures cropped in `paper_survey/fig/`):
- vLLM, SOSP '23 ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180))
- Orca, OSDI '22 ([PDF](https://www.usenix.org/system/files/osdi22-yu.pdf))
- Sarathi-Serve, OSDI '24 ([2403.02310](https://arxiv.org/abs/2403.02310))
- DistServe, OSDI '24 ([2401.09670](https://arxiv.org/abs/2401.09670))
- Llumnix, OSDI '24 ([2406.03243](https://arxiv.org/abs/2406.03243))
- SGLang ([2312.07104](https://arxiv.org/abs/2312.07104))
- NanoFlow, OSDI '25 ([2408.12757](https://arxiv.org/abs/2408.12757))
- Mooncake, FAST '25 ([2407.00079](https://arxiv.org/abs/2407.00079))
- LoongServe, SOSP '24 ([2404.09526](https://arxiv.org/abs/2404.09526))
- AlpaServe, OSDI '23 ([2302.11665](https://arxiv.org/abs/2302.11665))
- FastServe ([2305.05920](https://arxiv.org/abs/2305.05920))
- VTC, OSDI '24 ([2401.00588](https://arxiv.org/abs/2401.00588))
- ServerlessLLM, OSDI '24 ([2401.14351](https://arxiv.org/abs/2401.14351))
- Clockwork, OSDI '20 ([2006.02464](https://arxiv.org/abs/2006.02464))
- Pollux, OSDI '21 ([2008.12260](https://arxiv.org/abs/2008.12260))
- Shinjuku, NSDI '19 ([PDF](https://www.usenix.org/system/files/nsdi19-kaffes.pdf))
- Caladan, OSDI '20 ([PDF](https://www.usenix.org/system/files/osdi20-fried.pdf))
- Shenango, NSDI '19 ([PDF](https://www.usenix.org/system/files/nsdi19-ousterhout.pdf))
- Tiresias, NSDI '19 ([PDF](https://www.usenix.org/system/files/nsdi19-gu.pdf))
- Gandiva, OSDI '18 ([PDF](https://www.usenix.org/system/files/osdi18-xiao.pdf))

**What their figures do.**
- **Overview figures are small.**
  - Single column (about 8 cm wide): vLLM Fig. 4, Orca Fig. 4, DistServe Fig. 6, Llumnix Fig. 8, LoongServe Fig. 5, AlpaServe Fig. 11, FastServe Fig. 4, Shinjuku Fig. 3, Caladan Fig. 2, Pollux Fig. 4, Tiresias Fig. 6.
  - Full width only when that figure is the whole paper's picture (Mooncake Fig. 1, Shenango Fig. 2).
- **Boxes carry names only.**
  - 3–8 components: no formulas, no prose, no parameter values, and arrows mostly unlabelled or labelled with one or two words.
  - FastServe and LoongServe put the section number in each box ("Skip-Join MLFQ (4.1)", "Global Manager (§5)").
- **Numbered steps.** Orca (①–④), Shinjuku (❶–❻) and Tiresias (❶–❹) number a request's path in the figure and walk through the numbers in the text, not in the figure.
- **Captions of 2–6 words** ("vLLM system overview.", "Llumnix architecture.", "FastServe architecture.", "Shinjuku system design."). About 40 words only when the caption defines the figure's markers (Orca, Caladan, Shenango).
- **Detail figures sit in the component sections and show one small concrete example**, not text:
  - vLLM Fig. 6, block table translation, with the actual tokens;
  - Orca Fig. 5, selective batching, with tensor shapes;
  - Sarathi-Serve Fig. 7, four schedules of requests A–D on one timeline;
  - Llumnix Fig. 7, the migration handshake as a timeline.

**Rules for our figures** (applied 2026-10-31, sources.md [S59]):
1. **Overview** ([fig:arch], §4.1):
   - single column, three parts (Scheduler, Control plane, Runtime), each with its CPU/GPU tag and section numbers;
   - numbered arrows (1) requests, (2) priorities, (3) plans, (4) signals, walked through in §4.1's text;
   - caption "FlowServe's architecture. The numbers follow one request."
2. **Details where the sections explain them:**
   - [fig:estimator] at §4.2: three stages, their signals, kNN, the blend, and q_r.
   - [fig:vrows] at §5.1: the virtual rows of one forward pass, each over its request's KV.
   - [fig:plans] at §5.2: the plans of T passes.
3. **Few words in every figure.** Labels of one to three words; a sentence belongs in the caption or the text.
   - [fig:plans]: "E arrives and waits for the round to end" / "... gets a row at the next plan" became "E arrives".
   - [fig:guard]: "SRPT: any shorter newcomer overtakes" became "SRPT".
   - [fig:memorybound]: "mean 587 (14% of a slot)" became "mean 587".
4. **Evaluation figures** are redrawn on J1–J5's data under the same rule: legends and axis labels only, numbers in the text.

**Correction (2026-10-31 16:00; user: "你是不是有点太极端了 ... 不需要讲的太详细，后面可以细讲，而不是直接变成这样").** The three-box overview of S59 was too bare. "Few words" means names, section numbers, icons and 1–2-word arrow labels, never sentences or formulas. It does not mean dropping the modules.
- **Skills.** `~/.orchestra/skills/20-ml-paper-writing/academic-plotting` and `systems-paper-writing`.
- **Recent papers** (sources.md [S60]):
  - OSDI '26: Prism, Strata, ECHO, DirectKV, "Simple Is Better";
  - OSDI '25: BlitzScale;
  - MLSys '26: SuperInfer, Stream2LLM, MorphServe, TokenWeave;
  - MLSys '25: FlashInfer.
- **What their overviews have:** each component's modules with section numbers, small icons (queues, request blocks, GPU, tables), numbered steps, single column.
- **Our [fig:arch]** now follows that: the scheduler (priority, kNN estimator with its three signals), the control plane (waiting, residents, B_f rows), the runtime (rows × passes, fused decision step) and the KV cache (device pages, host tier), with steps ①–⑤.

**Narrative style (2026-10-31 16:00).** A survey of the same 20 papers is in `develop_doc/paper_narrative_notes.md`.
- **How overviews are written:**
  - The overview figure is introduced as "Figure N shows the architecture of X", then "X consists of A, B, C".
  - Each component gets one role and one § pointer.
  - When there is a numbered walkthrough, it has one sentence per marker.
  - No overview holds a feature table; such tables sit in Background or Related Work.
- **Narrative patterns:**
  - Intros give 2–4 headline numbers and state the key idea as an italic phrase.
  - Motivation ends at 2–4 challenges, and the design is described twice (intro and overview).
- **Suggestions for main.tex** are in §4 of that file and wait for the user's choice. In order:
  1. move tab:compare out of the overview;
  2. name the figure's parts in the overview's first paragraph;
  3. order the overview as figure → walkthrough → contrast, and take the guard out of the request's path;
  4. give the overview its own section, or retitle §4;
  5. describe the design twice: cut the Design Goals list or Takeaways 3–6;
  6. keep 3–4 headline numbers in the intro;
  7. make the key idea an italic phrase;
  8. rename §5.2 and §5.3.

**Revised again (2026-10-31 16:29; user: "不要加4.3，4.4这种东西，可以加简短的公式和简短文字说明，图片可以稍微大一点（中心架构图），我觉得目前很空洞").** [fig:arch] spans both columns (figure*).
- No section numbers.
- Each module carries one short formula or phrase: q_r = c(r)/δ + w ê_r, "smaller runs first", the three stages' kNN outputs, the blend ê_r = (1−α_b)P_b + α_b R_b, "admit if KV fits", "B_f smallest q_r → plan", "retract largest q_r", "B_f rows × T passes", "fused decision step → block stats".
- Steps are bold numbers opening their arrow labels.
- [fig:estimator] was removed, because the overview now contains it (sources.md [S62]).

**Applied (2026-10-31 17:06; user: "paper的其他部分也可以整理了，scheduler就变成了一个公式+三个阶段decode信息"; sources.md [S63]).** The scheduler is one priority plus a three-stage estimate throughout: the abstract, the introduction, the contributions, design goal 1, §4.1, the conclusion.
- §4.2 is now "One Priority for Every Workload" and §4.3 "Estimating the Remaining Work in Three Stages".
- Table [tab:compare] moved to the end of §2.
- §5.2 and §5.3 renamed.
- The key insight is an italic phrase.
- Algorithm 1's blend weight is α.
- Not yet applied from the narrative notes: trimming Takeaways 1–6 or Proposals 1–2, and cutting the introduction's results paragraph to 3–4 numbers, which waits for J1–J5.

## 8. The framing: engine–scheduler co-design (2026-10-31, by 21:59; user: "我觉得我这篇论文可以叫engine scheduler co-design。也就是耦合设计")

- **Title:** "FlowServe: Engine–Scheduler Co-Design for Diffusion Language Model Serving" (`sources.md` S64).
- **Structure:**
  - **§4 Engine–Scheduler Co-Design:** the overview figure, the path of one request, and the four couplings. Evidence: the kernels emit the signals. Granularity: the runtime re-ranks every T = 2 forward passes. Residency: R ≫ B_f, with preemption without recomputation; a large R pays only under a priority. Memory: admission and retraction in the scheduler's order, and the priority prices the uncached prefill.
  - **§5 Scheduler:** first the priority formula with its short / long / agent cases, then the three-stage decode cost, then the optional guard.
  - **§6 Engine:** the runtime; residency with preemption without recomputation; memory and agents; kernel co-design.
- **What the evaluation must show for the co-design claim:** each coupling pays only with both sides.
  - JX1 (a1): the ordering gain with plans of two forwards against block-synchronous plans.
  - JX1 (a2): R = 1,024 against B_f = 128.
  - JA1 (b3): the formula alone reaches the session order on agents.
  - JA1 (b4): the host tier on and off.
  - Table [tab:overhead] and §6.4: the signals cost nothing.
  - These are §8.4's "What the Co-Design Buys" placeholders.
- AG5's agent data are removed from the paper (user). The agent results wait for JA1.

### 8.1 Name and title, open (2026-10-31, by 22:29; user: "我觉得，我们还是一个 Efficient block native Diffusion Language Model Serving，因为就算没有scheduler，我们也能赢vllm/sglang ... 感觉是subblock-level ... 你去看看别的引擎怎么取名字的，然后你提出一些出名字的想法呢")

- **Taken names (web search, 2026-10-31):**
  - "FlowServe" is the in-house serving engine of Huawei's DeepServe (USENIX ATC '25, arXiv 2501.14417).
  - "FluxServe" is the public repository's name, unusable under double-blind review.
  - "Tessera" is a kernel-disaggregation inference system.
- **Crowded terms:**
  - "block-grained" (BlockServe, arXiv 2607.08930);
  - elastic, chunked decoding granularity (Optimus, arXiv 2605.24832; "sub-block" also means token chunks in Fast-dLLM v2);
  - "the diffusion block as the execution unit" (Epoch, arXiv 2609.09748).
  - So "step-level" or "intra-block" says our temporal granularity better than "sub-block".
- **Prior art not yet cited:** Optimus (saturation-aware chunk sizing, close to the row contention w), dLLM-Serve (arXiv 2512.17077), Epoch, DiLaServe (arXiv 2606.29094, possibly TeDiServe's new title).
- **Proposed titles (the user chooses; main.tex keeps S64's until then):** "<Name>: Efficient Block-Native Diffusion LLM Serving with Step-Level Scheduling" / "... with Intra-Block Preemption", among others (reply of 2026-10-31).
- **Decided (2026-10-31 22:37, user: "可以，然后你写吧"):** "FlowServe: Efficient Block-Native Diffusion LLM Serving with Intra-Block Preemptive Scheduling". The name FlowServe is kept. Applied in main.tex (`sources.md` S65).

## Evaluation structure: heavy load in the main results, light load in its own section (2026-11-01 01:21)

User, 2026-11-01: "把后续的实验全都调整成重负载的，不需要再做任何轻负载实验，然后我们可以单独做一个轻负载的证明在轻负载下我们不会拖慢（或者几乎持平），就像guard那样，成为单独章节即可".
- Main results (per model, baselines, mix, ablations): BurstGPT W2 0.5 C and W1 0.9 C, Poisson 1.1 / 1.2 / 1.3 C.
- A light-load section, built like the guard's P99 section: FS against FCFS at Azure code and Poisson below capacity, showing no slowdown (or near parity), from its own job after the diagnosis DG1 (dev_guide §10.256).
- DWISE (concurrent) reports burst and burst+Poisson (both heavy) and one Poisson sweep against SGLang; its light-load gain is the engine's (mixed-phase batching), not the order's.
- 2026-11-01 01:31 (dev_guide §10.257): the main design is two heavy short-workload schedules (BurstGPT W2 0.5 C, Poisson 1.2 C) and three heavy mixed-workload schedules (W2, W1 0.9 C, Poisson 1.2 C); the workload table lists the benchmarks (short: Alpaca 1,800, LMSYS-Chat-1M 1,800, GSM8K 1,219, BigCodeBench 1,026; mixed: short 46.4% from the same four, long-context 45.4% from 17 LongBench subsets, long-output 8.3% from LongWriter-6k and LongBench-Write, shares from Mooncake and ServeGen).
