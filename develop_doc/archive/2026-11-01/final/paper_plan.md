# OSDI '27 plan: FlowServe (the paper's name for FluxServe)

Tidied 2026-11-01 (user: "我觉得你真的该清理并整理各个doc了"). The paper is `OSDI_2027___FlowServe/main.tex` (sources of its numbers in `sources.md`). The draft's state of 2026-10-18, what the branch brought to each part, the team's decisions, the timeline, hardware and risks (former Sections 1–6) are archived in `archive/2026-11-01/paper_plan.md`. The narrative survey behind Section 7 is `paper_narrative_notes.md`.

## Current decisions

- **Title (2026-10-31):** "FlowServe: Efficient Block-Native Diffusion LLM Serving with Intra-Block Preemptive Scheduling"; framed as an engine–scheduler co-design (§4 couplings, §5 scheduler, §6 engine).
- **Evaluation (2026-11-01, `setting.md`):**
  - the main results are the five heavy settings: the short workload at BurstGPT W2 (real) and Poisson 1.5 C, and the mixed workload at W2, Poisson 1.5 C and 2.0 C, on all five models;
  - a table of the two workloads' benchmarks;
  - the light load in its own subsection (LLaDA2.0, 0.9, 1.0, 1.1 C), like the guard's;
  - mean and P90 as the metrics; the P99 only with the guard.
- **Data:** current data only (the newest engine and the complete formula); missing runs as blue `\tbr`; at most 25 pages.
- **Figures:**
  - Figure 1 is Ken's PNG with a third panel in his style (S69);
  - the architecture is two layers with the engine–scheduler loop (S70);
  - the runtime figure merges virtual rows and plans (S71);
  - the old style rules hold (bordered modules, no sentences or section numbers in figures, render before reporting).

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
