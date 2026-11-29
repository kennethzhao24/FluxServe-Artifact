# Narrative style of systems papers: overview figure, walkthrough, deferral

Survey for the FlowServe OSDI '27 draft. Written 2026-10-31 15:55 CDT.

**Inputs.** The 20 PDFs in `paper_survey/pdf/`. Most are the arXiv versions, so page numbers (p.N) are PDF pages of these files, not proceedings pages. FastServe is the arXiv paper (no venue), SGLang is NeurIPS, and Mooncake is the 23-page arXiv report (FAST'25 camera-ready is shorter).

**Our paper.** `main.tex` as of 15:47 (the build in `paper_build_vllm/main.pdf`, 25 pages). The 15:47 revision already has the three-part overview figure, the 8-word caption, the `\flowstep` markers in the walkthrough, and the new detail figures `fig:estimator` and `fig:vrows`. The comparison in Section 4 is against that version.

**Method.**
- Text comes from `pdftotext`.
- Sentence length is the mean words per sentence over body blocks of at least 40 words on the design pages. It counts citations and numbers as words. On the six papers whose LaTeX source `m7/style/style_stats.py` reads, the two methods agree within about ±3 words.
- Run-in heads come from `pdftohtml -xml` font data: a bold or italic span that starts a line and is followed by body text.
- Caption words were counted by hand.
- Intro paragraph counts are approximate because pdftotext merges paragraphs.

---

## 1. Per-paper table

"Comp." is the number of components that the overview names. "Numbered" means the text cites, in order, numbered markers drawn in the figure. "Detail figs" means the later component sections bring their own mechanism figures; algorithms and equations alone count as "no".

| Paper | Venue | Overview figure: where | Comp. | Numbered walkthrough | Caption words | Detail figs later |
|---|---|---|---|---|---|---|
| vLLM | SOSP'23 | Fig 4, opening of §4 Method (p.5) | 3 | n | 3, names only | y (Figs 5-10) |
| Orca | OSDI'22 | Fig 4, in §3 Challenges & Solutions, under "S1" (p.6) | 4 | **y** (①-④) | ~95, notation + example | y (Figs 5-8, Alg 1) |
| Sarathi-Serve | OSDI'24 | none; §4 opens with one sentence; the §3 timeline (Fig 7) is reused in §4.2 | (2 techniques) | n | n/a | y (Fig 9, Alg 3) |
| DistServe | OSDI'24 | Fig 6, late in §4.3 Online scheduling (p.8) | 3 | n | 4 | n (Algs 1-2) |
| Llumnix | OSDI'24 | §4.1 Overview reuses intro Fig 1; the architecture (Fig 8) comes only in §4.3 (p.5-6) | 4 | n | 2 | y (Figs 6, 7, 9) |
| SGLang | NeurIPS'24 | Fig 1 in the intro (p.2); the boxes carry section pointers | 2 (+3 techniques) | n | 10 | y (Figs 2-4) |
| NanoFlow | OSDI'25 | none; §4 opens with one sentence naming 2 components (p.7) | 2 | n | n/a | y (Figs 4-6) |
| Mooncake | FAST'25 | Fig 1 in the intro (p.2); request workflow Fig 4 in §3 (p.5) | 5 | **y** (s1-s4; the intro has 1)-3)) | 2 (Fig 1); 50 (Fig 4) | y |
| LoongServe | SOSP'24 | Fig 5, §3 Overview (p.4) | 6 | n | 3 | y (Figs 6-9) |
| AlpaServe | OSDI'23 | Fig 11, opening of §4 (p.7) | 3 | n | 4 | n (Algs 1-2) |
| FastServe | arXiv'23 | Fig 4, §3.2 Overall Architecture (p.4) | 5 | n (life of a job in prose) | 2 | y (Figs 5-7, 9-10) |
| VTC | OSDI'24 | Fig 1 in the intro, one-sentence reference (p.2) | 3 | n; the caption narrates the flow | 97 | n (Alg 2, theorems) |
| ServerlessLLM | OSDI'24 | Fig 1 in §2 Background, reused by the run-in "Overview." in §3 (p.3, p.5) | 3 new designs on a 4-part cluster | n | 14 | y (Figs 2-5) |
| Clockwork | OSDI'20 | Fig 3 in §4.1 plus timeline Fig 4 (p.4-5) | 2 | **y** (①-④, twice) | 28; 6 | n (run-in paragraphs) |
| Pollux | OSDI'21 | Fig 4, opening of §4 (p.7) | 2 | n ("First... Second...") | 6 | n (equations) |
| Shinjuku | NSDI'19 | Fig 3, §3.1 Design Overview (p.5) | 3 | **y** (①-⑥) | 3 | n (table, algorithm) |
| Caladan | OSDI'20 | Fig 2, §5.1 Design Overview (p.6) | 4 | n | 36, explains data flow | y (Fig 3, Algs 1-3) |
| Shenango | NSDI'19 | Fig 2, cited in parentheses in §3.1 Approach (p.4-5) | 3 | n; the caption has lettered panels (a)-(c) | 47 | n (Alg 1) |
| Tiresias | NSDI'19 | Fig 6, §3.1 Overall Architecture, "Job lifecycle:" (p.5) | 4-5 | **y** (①, ②a/②b, ③, ④) | 28 | y (Figs 7-9) |
| Gandiva | OSDI'18 | Fig 6 (mechanism options), §4 / §4.1 (p.5-6) | 3 mechanisms + profiler | partial (First/Second/Third ↔ labels (1)-(3)) | 5 | y (Figs 7-8) |
| **FlowServe (ours, 15:47)** | OSDI'27 draft | Fig 7, §4.1 inside §4 "FlowServe Design" (build p.6-7) | 3 boxes | **y** (①-④ in figure and text) | 8 | y (Figs 8 estimator, 9-11, 12 virtual rows, 13 plans) |

**Intro and design habits per paper.**
- Paragraph counts are approximate.
- "Run-ins" counts bold or italic run-in heads on the design pages.
- "w/s" is words per sentence on the design pages.

| Paper | Intro ¶ (≈) | Contribution list | Headline numbers in intro | Design w/s | Run-ins (design pages) | Takeaway boxes | Explicit "naive/strawman → ours" |
|---|---|---|---|---|---|---|---|
| vLLM | 8 | 4 bullets | 1 (2-4×) | 21.4 | 6 | – | OS-paging analogy |
| Orca | 9 | none | 1 (36.9×) | 26.6 | C1:/C2:/S1:/S2: | – | C/S pairs in §3 |
| Sarathi-Serve | 10 | 3, numbered | 3 | 24.7 | few | **4, in §3 only** | "Naively, ... However, ... To tackle this challenge, we present" |
| DistServe | 9 | 3 bullets | 2 | 22.2 | 12 | – | – |
| Llumnix | 10 | 4 bullets | 4 | 22.0 | 9 | – | "Naive solutions include recomputing or copying ... >50×" |
| SGLang | 8 | none | 1 | 18.5 | 8 | – | "Unlike existing systems that discard ..., our system retains ..." |
| NanoFlow | 11 | 2 bullets | 4 | 20.4 | 11 | – | – |
| Mooncake | 12 | none (prose roadmap) | 2 | 22.2 | 5 | – | – |
| LoongServe | 10 | 3 bullets | 2 | 21.2 | 11 | – | **"Existing solution: ..." / "Our solution: ..."** run-ins |
| AlpaServe | 8 | 3 bullets | 3 | 21.1 | 8 | – | worked example with arithmetic in the intro |
| FastServe | 9 | none | 2 | 19.1 | 13 | – | **"Strawman: ..." / "Our solution: ..."** run-ins |
| VTC | 8 | 3 bullets | 0 (bound 2×) | 23.6 | 5 | – | networking analogy, 3 differences |
| ServerlessLLM | 8 | numbered prose (1)-(3) | 3 | 20.5 | 20 | – | – |
| Clockwork | 8 | 4 bullets | qualitative | 20.8 | 15 | "Observation:" in §2 | – |
| Pollux | 6 | 5 bullets, with results | 4 | 23.0 | 8 | – | – |
| Shinjuku | 9 | none (roadmap ¶) | 3 | 21.4 | 10 | – | theory (PS) vs d-FCFS/c-FCFS |
| Caladan | 8 | none | 2 | 21.1 | few | – | the overview contrasts with Shenango |
| Shenango | 8 | none | 2 | 22.3 | 6 | – | rhetorical "Why do today's systems ...?" |
| Tiresias | 9 | bullets | 2 | 21.0 | 6 | – | "SJF and SRTF are also inapplicable because ..." |
| Gandiva | 9 | 3 bullets | 3 | 20.8 | 9 | – | "Traditional schedulers ... misfit" |
| **FlowServe** | 8 (971 words) | 4 bullets | **≈9 ranges** | 24.3 (scheduler), 24.2 (engine), 19.0 (runtime); LaTeX count | yes (`\minisection`, `\paragraph`) | **6 in §3** + 6 Design Goals | in places (§4.4 aging, §5.4 SGLang step) |

---

## 2. Per-paper notes (evidence)

**vLLM (p.5).**
- The overview figure opens §4: "In this work, we develop a new attention algorithm, PagedAttention, and build an LLM serving engine, vLLM, to tackle the challenges outlined in §3. The architecture of vLLM is shown in Fig. 4. vLLM adopts a centralized scheduler to coordinate the execution of distributed GPU workers."
- Two sentences on the KV cache manager follow, then a pure roadmap: "Next, We describe the PagedAttention algorithm in §4.1. With that, we show the design of the KV cache manager in §4.2 ..."
- Intro order: cost → batching needs memory → two inefficiencies (Fig 2) → key idea → system → result → 4 bullets.

**Orca (p.6-7).**
- The figure is introduced while presenting solution S1: "Figure 4 depicts the system architecture and the overall workflow of ORCA using the iteration-level scheduling."
- The walkthrough is numbered: "In the example shown in Figure 4, the scheduler ① interacts with the request pool to decide which requests to run next and ② invokes the engine to run four selected requests ... The engine ③ runs an iteration ... and ④ returns generated output tokens".
- §4 then skips re-describing: "We have already discussed the system components and the overall execution model of ORCA while describing Figure 4. In this section, we answer the remaining issues ..."

**Sarathi-Serve (p.7).**
- No architecture figure. §4 is one sentence naming "two key techniques", then 4.1 to 4.4.
- Design justification: "Naively, this can be done by creating hybrid batches ... However, in many practical scenarios, input prompts contain several thousand tokens ... To tackle this challenge, we present a technique called chunked-prefills".
- It has 4 "Takeaway-N:" boxes, all in §3 (motivation).

**DistServe (p.6, p.8).**
- §4 opens with the system's inputs and outputs, then "(§4.1) ... (§4.2) ... (§4.3)".
- The architecture appears only in §4.3: "The runtime architecture of DistServe is shown in Figure 6. DistServe operates with a simple FCFS scheduling policy." The caption has 4 words.

**Llumnix (p.5-6).**
- §4.1 Overview has no architecture figure. It walks the four rescheduling goals of intro Fig 1 and then defers one mechanism per sentence, each with a pointer.
- Example of a pointer sentence: "Llumnix addresses this challenge with a live migration mechanism that pipelines and coordinates the KV cache copying and the token generation computation, thereby bringing negligible downtime (§4.2)." The (§4.3) and (§4.4) sentences follow the same form.
- Fig 8 ("Llumnix architecture.") appears only in §4.3.

**SGLang (p.2).**
- The architecture is Fig 1 in the intro: "The core idea is to systematically exploit the multi-call structure in LM programs for efficient execution. As shown in Fig. 1, it has two parts: a front-end language and a back-end runtime."
- The boxes carry section pointers ("RadixAttention (Sec. 3)"). Each later section has one technique and one figure.

**NanoFlow (p.7).**
- No architecture figure. §4 is one sentence: "We introduce NanoFlow's key components: the auto-search engine for automatic nano-batch pipeline computation (§4.1) and the LLM serving runtime for pipeline execution (§4.2)."
- The intro italicizes the claim: "*LLM serving is often compute-bound when considered as a whole*".

**Mooncake (p.2, p.4-5).**
- Fig 1 in the intro with a numbered 3-step request flow.
- The §3 overview opens: "As depicted in Figure 1, Mooncake employs a disaggregated architecture ..."
- Then: "Specifically, Figure 4 demonstrates the typical workflow of a request. ... starts a workflow comprising four steps: 1) KVCache Reuse: ... 2) Incremental Prefill: ... 3) KVCache Transfer: ... 4) Decoding:". These match labels s1-s4 in the figure, and each step ends with a pointer ("further discussed in §6").

**LoongServe (p.4).**
- "To address these challenges, we design and build a distributed LLM serving system, LoongServe, to fully unleash the potential of ESP. Figure 5 shows the architecture of LoongServe. LoongServe consists of a set of elastic instances and a global manager." This is one paragraph with (§4) and (§5) pointers.
- Design run-ins pair "Existing solution: reactive migration." with "Our solution: proactive migration."

**AlpaServe (p.7).**
- "We built AlpaServe to specifically tackle these challenges. The runtime architecture of AlpaServe is shown in Fig. 11. AlpaServe utilizes a centralized controller to dispatch requests to different groups."
- The intro motivates with a worked example in Fig 1 and arithmetic (2.5y vs 1.85y). This is the same device as our Fig 1.

**FastServe (p.4-5).** Closest in topic.
- §3.1 lists Desired Properties, then the opportunity and two challenges as run-ins. §3.2 starts: "Figure 4 shows the architecture of FastServe. Jobs are submitted to the job pool. The scheduler utilizes information from the job profiler to determine the initial job priority and then places the job in the skip-join MLFQ (§4.1) to mitigate head-of-line blocking."
- Every component sentence ends with a §-pointer.
- §4 run-ins: "Strawman: fixed priority scheduling.", "Strawman: naive MLFQ.", "Our solution: skip-join MLFQ.", "Avoiding perpetual starvation."

**VTC (p.2).**
- The figure gets one sentence in the intro ("The serving architecture of VTC is illustrated in Figure 1."), and a 97-word caption carries the walkthrough.
- No overview section; §4 is the algorithm and theorems.

**ServerlessLLM (p.3, p.5).**
- One figure serves Background and Overview: "Overview of GPU serverless clusters, LLM inference and new designs introduced by ServerlessLLM."
- §3 ends with the run-in "Overview. ServerlessLLM addresses these concerns with three novel designs, as depicted in Figure 1. Firstly, ... (Section 4) ... (Section 5) ... (Section 6)".

**Clockwork (p.4-5).**
- "Architecture. Fig. 3 illustrates Clockwork's architecture. Users submit inference requests (①) which are queued centrally on Clockwork's controller. ... decides when to execute each request (②). To execute a request, the scheduler explicitly decides when to load models into GPU memory (③) and when to execute requests on the GPU (④)."
- A second numbered pass follows: "Illustrative example. ... consider the key steps for serving the inference requests illustrated in Fig. 4. ① Upon receiving ..."
- The caption points back to the text: "See §4.1 for a detailed description."

**Pollux (p.7).**
- "Pollux adapts DL job execution at two distinct granularities. ... To achieve this co-adaptivity in a scalable way, Pollux's design consists of two primary components, as illustrated in Fig. 4. First, a PolluxAgent ... Second, the PolluxSched ..."

**Shinjuku (p.5).**
- §3 opens with a "departure from IX and ZygOS" paragraph.
- §3.1 then begins: "Figure 3 summarizes the key components in Shinjuku and the typical request flow. Incoming requests are first processed by the networking subsystem that handles all network protocol processing and identifies request boundaries ①." Steps ② to ⑥ follow.

**Caladan (p.6).**
- Structure: §2 Motivation, §3 Background (Table 1: "A comparison of Caladan to state-of-the-art systems ..."), §4 Challenges and Approach, §5 Design.
- §5.1 opens: "Figure 2 presents the key components of Caladan and the shared memory regions between them."
- The only contrast in its overview is one sentence against its closest predecessor: "Despite these commonalities, Caladan adopts a radically different approach to scheduling and relies on different scheduling mechanisms."

**Shenango (p.4-5).**
- "Shenango addresses these challenges with two key ideas. First, ... Second, ... a centralized software entity called the IOKernel (§4). ... Application logic runs in per-application runtimes (§5), which communicate with the IOKernel via shared memory (Figure 2)."
- The caption explains panels (a)-(c).

**Tiresias (p.5).** Closest scheduling analogue: unknown durations, Gittins/LAS, preemption, starvation.
- §3 opens with a one-sentence roadmap.
- §3.1 lists objectives and constraints, then: "Job lifecycle: ... Figure 6 presents Tiresias's architecture along with the sequence of actions that take place during a job's lifecycle. As soon as a job is submitted, its GPU requirements become known, and it is appended to a WAIT QUEUE (①). The scheduler (§3.2) periodically schedules jobs from the WAIT QUEUE and preempts running jobs ... (②a and ②b) ..."
- Every step names its component and that component's section.

**Gandiva (p.5-6).**
- "In Gandiva, we address these inefficiencies by removing the exclusivity and fixed assignment of GPUs to DLT jobs in three ways (Figure 6). First, ... Second, ... Third, ..." It then says "We now describe each of these mechanisms."

---

## 3. Cross-paper patterns

1. **Most papers have exactly one overview figure, and most place it at the start of the design (10/18).**
   - 18 of 20 papers have one; Sarathi and NanoFlow have none and open the design with one sentence that names their 2 techniques.
   - At the start of the design: vLLM, LoongServe, AlpaServe, FastServe, Clockwork, Pollux, Shinjuku, Caladan, Tiresias, Gandiva.
   - In the intro: SGLang, Mooncake, VTC. In the background: ServerlessLLM.
   - In the motivation: Orca, Shenango. Late, inside a component section: DistServe, Llumnix.
2. **The figure is introduced the same way almost everywhere.**
   - Sentence one is "Figure N shows / presents / depicts / illustrates the architecture of X" (vLLM, Orca, LoongServe, FastServe, Clockwork, Shinjuku, Caladan, Tiresias, AlpaServe, DistServe).
   - Sentence two is "X consists of A and B" (LoongServe, Pollux, NanoFlow, Caladan), or a request already entering the system (FastServe, Clockwork, Shinjuku, Tiresias).
   - A conceptual frame before the figure is common and short: Pollux's "two distinct granularities", Gandiva's "three ways", Shenango's "two key ideas".
3. **Overviews name few components and are short.** The median is 3 components (range 2-6). They run 1-3 paragraphs, about 150-400 words. They give each component a role, not numbers or implementation.
4. **Deferral is one pointer per component.** Eleven papers attach a §-pointer to each component or step: vLLM and DistServe (a roadmap sentence), Llumnix, LoongServe, FastServe, Tiresias, Mooncake, ServerlessLLM, SGLang (pointers inside the figure), NanoFlow, Shenango. Orca states the hand-off explicitly at the start of §4. Pollux and Clockwork give no pointers.
5. **Numbered walkthroughs are a minority, but a uniform one (5/18, plus Gandiva in part).** Orca, Mooncake, Clockwork, Shinjuku and Tiresias cite every marker in figure order. Each step is one sentence, the subject is a component, and the verb is in the present tense. Tiresias and Mooncake also append the component's section to each step. The other papers use a prose "life of a job" (FastServe) or only name roles.
6. **Overview captions are short.**
   - The median is 5.5 words, and 10 of 18 are 6 words or fewer and only name the figure ("vLLM system overview.", "FastServe architecture.").
   - The 6 long captions (28-97 words) explain notation (Orca), data flow (Caladan, VTC) or panel roles (Shenango), or point to the walkthrough: Clockwork's "See §4.1 for a detailed description."; Tiresias's "Job lifecycle under Tiresias is described in Section 3.1."
   - No caption restates the design.
7. **Later sections bring their own mechanism figures (13/20).** The overview figure stays boxes and arrows, and formulas or timelines go to the component's own figure: vLLM Fig 5 (PagedAttention), Tiresias Fig 8 (discretized queues), LoongServe Figs 7-8 (scale down/up), FastServe Fig 9 (reactive vs proactive swapping). The other 7 (DistServe, AlpaServe, VTC, Clockwork, Pollux, Shinjuku, Shenango) rely on algorithms, equations or tables.
8. **No overview holds a feature-comparison table.** Feature tables sit in Background (Caladan Table 1, p.4) or the evaluation setup (FastServe Table 2, Shenango Table 1). Inside an overview, at most one or two sentences contrast with the nearest system (Caladan vs Shenango).
9. **Intros follow one order.** Problem (often a worked example or measurement figure) → key idea or insight → design (2-3 ideas or mechanisms) → results (all 20) → contribution list.
   - 12 of 20 use a bulleted contribution list, ServerlessLLM numbers its contributions in prose, and 7 use none.
   - Results paragraphs give 2-4 headline numbers.
   - Intros run about 8-12 paragraphs, 1.5-2 pages.
   - Key ideas are emphasized as an **italic phrase**, never a bold sentence: vLLM *virtual memory with paging*; Orca *at the granularity of iteration*; Sarathi *new requests to join a running batch without pausing ongoing decodes*; NanoFlow *intra-device parallelism for heterogeneous operations*.
10. **The motivation ends at challenges; the design is described twice.** The design is described once in the intro (ideas) and once in the overview (parts, with pointers). Motivation sections end with 2-4 challenges (Orca C1/C2, Caladan "Sensitivity"/"Scalability", Shenango and LoongServe two each, FastServe two). Only Orca pairs challenges with solutions in the motivation, and its §4 then says it will not repeat them. Takeaway boxes are rare: Sarathi has 4 and Clockwork has one "Observation:", both in the motivation and none in the design.
11. **Design-paragraph habits.**
    - Design sentences average about 21 words (18.5-26.6).
    - Bold run-in heads (noun phrase plus period) appear in almost every paper.
    - Choices are justified as problem → naive or existing approach → why it fails, with a number → ours. Sometimes this is the run-in itself: FastServe "Strawman:" / "Our solution:", LoongServe "Existing solution:" / "Our solution:".

**Good overview / figure-introduction quotes:**
1. Tiresias, p.5: "Figure 6 presents Tiresias's architecture along with the sequence of actions that take place during a job's lifecycle. As soon as a job is submitted, its GPU requirements become known, and it is appended to a WAIT QUEUE (①). The scheduler (§3.2) periodically schedules jobs from the WAIT QUEUE and preempts running jobs from the cluster to the WAIT QUEUE (②a and ②b) ..."
2. Clockwork, p.4: "Fig. 3 illustrates Clockwork's architecture. Users submit inference requests (①) which are queued centrally on Clockwork's controller. ... The centralized scheduler has a global view of system state, including all workers, and decides when to execute each request (②)."
3. Shinjuku, p.5: "Figure 3 summarizes the key components in Shinjuku and the typical request flow. Incoming requests are first processed by the networking subsystem that handles all network protocol processing and identifies request boundaries ①."
4. vLLM, p.5: "The architecture of vLLM is shown in Fig. 4. vLLM adopts a centralized scheduler to coordinate the execution of distributed GPU workers."
5. FastServe, p.4: "Figure 4 shows the architecture of FastServe. Jobs are submitted to the job pool. The scheduler utilizes information from the job profiler to determine the initial job priority and then places the job in the skip-join MLFQ (§4.1) to mitigate head-of-line blocking."
6. Llumnix, p.5: "Llumnix addresses this challenge with a live migration mechanism that pipelines and coordinates the KV cache copying and the token generation computation, thereby bringing negligible downtime (§4.2)." This is a one-line deferral per mechanism.
7. Orca, p.7: "We have already discussed the system components and the overall execution model of ORCA while describing Figure 4. In this section, we answer the remaining issues ..."
8. Caladan, p.6: "Figure 2 presents the key components of Caladan and the shared memory regions between them. ... Despite these commonalities, Caladan adopts a radically different approach to scheduling and relies on different scheduling mechanisms."

---

## 4. Our draft against the patterns, with suggestions

**Already in line with the patterns.**
- The 15:47 overview figure has 3 boxes, matching the median of 3.
- Its caption has 8 words ("FlowServe's architecture. The numbers follow one request."), within the names-only majority.
- The boxes carry section pointers, as in SGLang Fig 1.
- The walkthrough cites ①-④ in order, as Orca, Clockwork, Shinjuku and Tiresias do.
- Mechanism details live in their own figures: estimator (§4.2), virtual rows (§5.1), plans (§5.2), guard (§4.4).
- The intro follows the standard order. Its Fig 1 is a worked example like AlpaServe's.
- Sentence length (21.8 words in the Overview, 24 in the design) is within the surveyed range (18.5-26.6). Sentence length is not the issue.

**Suggestions (most important first).**

1. **Move Table `tab:compare` and the SGLang/vLLM/DWS paragraph (main.tex l.515-519) out of the Overview.**
   - No surveyed overview holds a feature table (Pattern 8).
   - Put it at the end of §2 Background after "LLM Serving Systems", as Caladan does with its Table 1, or in §9 Related Work.
   - In the Overview, keep at most one Caladan-style contrast sentence after the walkthrough. For example: "Unlike the dLLM paths of SGLang and vLLM, which run every request they batch until it finishes, \ourmethod takes the rows of every plan from a larger resident set and preempts inside blocks (Table~\ref{tab:compare})."
   - The paragraph's details ("turns off its overlap scheduler", "partial canvas") belong in Related Work.
2. **Make the first Overview paragraph name the figure's three boxes, with one role and one pointer each (Patterns 2-4).**
   - The text now says "two decisions and the memory", "scheduling policy", "C++ control plane" and "GPU", while the figure says Scheduler / Control plane / Runtime.
   - The numbers and implementation details already appear later, so cut them here: `C++` (also dropped from the figure in the review of 10-31), "native priority queues", "on the CPU between scheduling rounds ... only when it changes", `T = 2`, 1,024 and 128. §5.2 states R, B_f and T; §6 states C++, the native queues and "only when they change".
   - Draft:
     > Figure~\ref{fig:arch} shows \ourmethod's three parts. The \textit{scheduler} estimates each request's remaining work and turns it into a priority (\S\ref{sec:estimate}--\ref{sec:schedule}). The \textit{control plane} uses the priorities for two decisions: which waiting requests enter the resident set, which the KV cache bounds, and which residents receive the rows of the next plan, which the compute bounds (\S\ref{sec:engine:resident}--\ref{sec:memory}). The \textit{runtime} executes each plan on the GPU and returns the signals that refresh the estimates (\S\ref{sec:runtime}, \S\ref{sec:engine:kernels}).
3. **Order the Overview as: figure and parts → numbered walkthrough → optional one-line contrast.** This is the order of Tiresias, Clockwork, Shinjuku and Mooncake. In the walkthrough:
   - Use the box names consistently ("scheduler", "control plane", "runtime").
   - Write "the residents with the smallest $q_r$" instead of "the highest priority", to match "smaller runs first" in `fig:estimator`.
   - Move the guard sentence (l.527) out of the request's path. FS is the method without the guard, so give it a closing pointer such as "For deployments that must bound the P99, §4.4 adds an optional guard", or move it to the end of §4.3.
4. **Make the Overview a section of its own, or retitle §4.**
   - The figure's boxes point into both §4 (scheduler) and §5 (engine), but the Overview sits as §4.1 under "FlowServe Design", which otherwise covers only the scheduler.
   - Surveyed overviews either open the single design section (Tiresias §3.1, Shinjuku §3.1, Clockwork §4.1, Caladan §5.1) or form their own section (LoongServe §3, FastServe §3, Mooncake §3).
   - Option A: a short §4 "Overview" (figure plus 2-3 paragraphs), then §5 "The FlowServe Scheduler" and §6 "The FlowServe Engine".
   - Option B: keep the numbering and retitle §4 "Overview and Scheduler".
5. **Describe the design twice, not four times (Pattern 10).**
   - Before §4.2 the reader now meets the design in the intro (First/Second/Third), in Proposals 1-2, in the 6 Design Goals (each with §-pointers), and in the Overview.
   - Cut the Design Goals list: its content and pointers are exactly what the Overview's part sentences now carry. Alternatively, keep the goals and drop Takeaways 3-6, which the goals restate.
   - Fold Proposals 1-2 into the takeaways, or, if they stay, say once at the start of the Overview that they were already introduced (Orca p.7).
   - The 6 takeaways are more than in any surveyed paper (Sarathi has 4; the others 0-1). 3-4 would match. Candidate merges: T1+T2 (hidden but revealed work), T3+T4 (rows not blocks; residency vs batch), T5+T6 (memory and sessions).
6. **Intro, results paragraph (l.265-271): keep 3-4 headline numbers (Pattern 9).**
   - Keep: 1.32-2.16× over FCFS where requests queue, with the P90 no worse; 9-11× for agent sessions; 2.37× over SGLang.
   - Keep the sentence about where no order helps. Stating limits in the intro has precedent: Caladan lists its "two new requirements".
   - Move to §8: the 69-94% of the oracle, the 1.42-1.98× heavy burst, the 1.47× with the same BF16 numerics, the vLLM/Diffusion-Gemma 1.14-1.20× and 1.32-1.39×, and the fused-step 1.32-1.39× from the "Third" paragraph (l.262).
7. **Intro emphasis (l.243, l.249-251).**
   - Replace the bold full-sentence key insight with an italic phrase: "The key insight behind \ourmethod is that \textit{a dLLM reveals its work as it decodes}: ...". vLLM, Orca, Sarathi and NanoFlow emphasize this way; none bolds a sentence.
   - Keep one emphasized element in the intro. The italic "key observation" about confidence can become plain text.
8. **Two §5 heads are nearly identical: 5.2 "A Resident Set Bounded by Memory" and 5.3 "When Memory Bounds the Resident Set".**
   - Surveyed heads name the mechanism: vLLM "KV Cache Manager", Llumnix "Live Migration of LLM Requests", FastServe "Proactive Key-Value Cache Management".
   - For example: 5.2 "Residency Decoupled from the Forward Batch" and 5.3 "Admission, Retraction, and the Host Tier".
9. **Optional run-in sharpening (Pattern 11).** Where a section already argues naive → ours, the run-in can say so, as FastServe and LoongServe do:
   - §4.4: "Fixed aging." / "A work-adaptive guard."
   - §5.4: "A straightforward decision step." / "One pass over the logits."
   - Optional: the team's §5.1 opener (l.894) is 10 sentences and could split after "...how many passes the request needs."

**Caption and figure: no change needed.** The 8-word caption already matches Pattern 6. If anything, add the pointer "(§4.1)" as Clockwork and Tiresias do. Keep the formula and the row grid out of the overview figure; they now live in `fig:estimator` and `fig:vrows`, which is Pattern 7.
