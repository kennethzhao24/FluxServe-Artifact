#!/bin/bash
# inside_ov17.sh (2026-11-08) = inside_ov16.sh + the 2026-11-08 design's lane variables (repo experiment.md §3 and §6; they
# need the commit after f502990 that has the flags, and its native build):
#   NEMOHF=<repo>   the checkpoint MODEL=nemotron serves, default nvidia/Nemotron-Labs-Diffusion-8B (user, 2026-11-08:
#                  "nemotron不开self-spec但是用扩散模型，跑8Bdense模型"; diffusion mode, threshold 0.9, no self-speculation);
#                  NEMOREV (default 16c67f05) must start the revision HF_HOME's refs/main holds for it; tag nemo<size>.
#                  Its decode graphs cover every row count up to FWD unless CAPBS is given (tag _cb<n>); HEADMASK=1
#                  gives every policy the masked head (it runs inside the plans that every policy has now).
#   BBROWS=1       --block-boundary-rows: a request a plan leaves inside a block keeps its row until the block ends
#                  (MLFQ, Autellix's PLAS and FS's ablation, at FS's R); needs PLANFW and a POLICY; tag _bb.
#   KVHOSTKEEP=1   --kv-host-keep-device: a finished request's device copy stays after its host write-back (an inclusive
#                  two-tier cache: the next agent round hits the device, an eviction becomes a load-back); needs KVHOST;
#                  tag _kk. KVHOST sizes the host tier; for the agent workload it is meant above the device pool (65536
#                  or 98304 pages of LLaDA2.2's 1.25 MiB, 80 or 120 GiB per server), which the compute node's limit on
#                  pinned memory must allow: check it in the new commit's short GPU start before a job relies on it.
#   FUSECOMMIT=1   --decode-fuse-commit (2026-11-09, commit 88d63b0 on): a block with no masked position left runs its
#                  commit and the next block's first step in one forward (LLaDA2.0 and Diffusion-Gemma exact, LLaDA2.1 / 2.2
#                  speculative; refused for Nemotron); needs PLANFW; tag _fc. FUSEROWS=<H> --decode-fuse-rows H: decode-
#                  graph rows above FWD so transitions fit when a forward is full (start: 8 for LLaDA2.0 / 2.1 and
#                  Diffusion-Gemma, 16 for LLaDA2.2; tune on the gate); needs FUSECOMMIT; tag _fc<H>.
#   PROBE=fc|qkv   m8/gate/numerics_probe.py in the server process (2026-11-09): range statistics on real requests,
#                  written to ${TAG}_probe.json (the engine is not changed; the server is slower, so a probed lane
#                  measures nothing else). fc: the inputs NVFP4 experts would quantize, on BF16 experts (no MOEFP4).
#                  qkv: K, V and Q at the E4M3 cast (needs KVFP8 and FUSEDOPS without qkv or all). Tag _pr<kind>.
#   SESSION_TTL=<s>  --policy-session-ttl s: Continuum's time-to-live, with SESSION=fcfs and PCACHE (a session's KV kept on
#                  the device for s seconds after a round whose tool's mean time is at most s); tag _ttl<s>.
#   L21TH, L21ETH   LLaDA2.1's threshold and editing threshold: 0.5 and 0.0 by default since 2026-11-09, its model card's
#                  speed mode and SGLang's default (user: "那我们也改成速度模式为默认吧"); 0.7 and 0.5 are the card's
#                  quality mode, which every run before used.
#   LBLOCK=<32|64>  LLaDA2.0's and LLaDA2.1's decode block and page too (default 32 since 2026-11-09, as LLaDA2.2's; the
#                  kernel table has llada@32 from commit 472db54 on); tag llada2x_b<LBLOCK>.
#   LBLOCK=<32|64>  LLaDA2.2's decode block and page (default 32, the checkpoint's block_size and its card's block_length;
#                  user, 2026-11-08: LLaDA2.2 in blocks of 32 with its own template; 64 is the earlier campaign's); tag
#                  llada22_b<LBLOCK>. With FI8=auto at 32 the table needs an entry llada@32 measured on the GPU.
#   TOOLTIMES=<json>  the agent replay waits each round's tool time before the next round (online_client.py --tool-times:
#                  {session: [seconds after round k]}); tag _tt. SESSIONFIELDS=1 sends Continuum's job / tool-call fields
#                  with every round (--session-fields); tag _sf; TOOLNAMES=<json> names each round's tool for them
#                  (--tool-names, m8/agent/tooltime/tooltime_<split>_tools.json; default: the next round's tool message).
# inside_vl17.sh delegates here. ov16's header follows.
# inside_ov16.sh (2026-11-06) = inside_ov14.sh (not ov15, which is NS1's NEMOHF variant) + BLENDW=<w>: --policy-blend-weights
#   <w> (with BLEND=1), tag _bw<w> after _pt / _ag. DWS runs with BLEND=1 BLENDW=0 from 2026-11-06 on (user: "往后都改，加一次
#   对照"): its estimate is its table's total less the forwards spent, without the refresh from the finished blocks'
#   statistics that srpt does by itself (part of FS's progressive estimate, which no baseline may have). ov14's header follows.
# inside_ov14.sh (2026-11-02) = inside_ov13.sh for the reorganised repo (commit after 1444aad: FA4's tree and the adapted
# SM120 FP8 FMHA vendored in flux-kernel/python, the request policy in flux-scheduler/python/flux_policy, found by
# fluxserve/__init__.py): KVFP8, GFA4 and FI8 no longer put fa4_overlay/* or fi_sm120_overlay first on PYTHONPATH (the
# commit's own copies in $SRC/flux-kernel/python are used); FA4PAGED still puts fa4_overlay/sm120_paged_kv first (BF16
# paged KV is not in the vendored tree). MOEDIR is optional for Diffusion-Gemma: its tuned table is in the commit's
# fused_moe_triton/configs. Older commits keep ov13. ov13's header follows.
# inside_ov13.sh (2026-11-02) = inside_ov12.sh + FI8=auto (dp-scheduler dev_note 50 M5; repo commit with
# --fp8-attention-kernel auto): --fp8-attention-kernel auto --fp8-attention-table $FI8TABLE (default: the commit's
# python/fluxserve/backend/layers/attention/tables/fp8_attention_rtx_pro_6000.json), per forward the faster of FA4 and
# fi8 by rows and keys (Gemma's sliding layers: fi8); tag _fi8a. FI8=1 stays fi8 everywhere. ov12 is left as FK1 runs it.
# inside_ov12.sh's header follows.
# inside_ov12.sh (2026-11-02) = inside_ov11.sh + the adapted SM120 FP8 FMHA (dp-scheduler dev_note 50; repo commit with
# --fp8-attention-kernel, fi_sm120_overlay 49144b4 or later):
#   FI8=1     --fp8-attention-kernel fi8: LLaDA's and Nemotron's attention, and Diffusion-Gemma's sliding layers, on
#             FlashInfer's SM120 FP8 FMHA adapted (fi_sm120_overlay first on PYTHONPATH); needs KVFP8=1, not with GFA4;
#             tag _fi8.
#   GFULL8=1  --gemma-full-attention-fp8: Diffusion-Gemma's full layers on attn512's E4M3 products in every forward;
#             needs MODEL=gemma and KVFP8=1, not with GKV; tag _gf8.
# ov11 is left as it is (no job of it is queued now; later main-experiment jobs may take it). ov11's header follows.
# inside_ov11.sh (2026-11-02) = inside_ov10.sh + GFA4=auto (dp-scheduler dev_note 49): --gemma-sliding-attention auto with
# the commit's measured table (GTABLE overrides it), tag _gfa4a; GFA4=1 stays fa4. ov10 is left as queued jobs use it.
# inside_ov10.sh (2026-11-01) = inside_ov9.sh + the new Diffusion-Gemma engine's lane variables (dp-scheduler dev_note 44;
# repo commit c0d6447 and later; each needs MODEL=gemma):
#   GKV=1          --gemma-full-k-from-v: the full layers keep RoPE(V) on the rotated pairs (K reads a quarter), attn512 in
#                  every forward with split-KV (dev_note 44.2); tag _gkv.
#   GWIN=1         --gemma-window-kv: the sliding layers keep only their window, in a pool of their own held by request;
#                  the scheduler's pages hold the full layers (dev_note 44.3); needs GPAGED=1; tag _gw.
#   GWINPAGES=<n>  --gemma-window-pages n (default: every slot's window and canvas and a step's chunks); tag _gwp<n>.
#   GWINHOST=<n>   --gemma-window-host-pages n (default with KVHOST: as many as the window pool's); tag _gwh<n>.
#   KVBUDGET=<n>   --gemma-kv-budget-pages n: the scheduler's pages sized to the memory of n pages of the plain one-pool
#                  layout, after the window pool (instead of NUMPAGES; 1,088 = the served engine's memory); tag _kb<n>.
#   HEADMASK=1     also for MODEL=nemotron (with PLANFW): --decode-head-masked, the plan's step applies the vocabulary head
#                  where it reads it (dp-scheduler dev_note 47); tag _hm.
#   EGTP=1         with TRACE=1 LAYERS=1: FLUX_TRACE_EGTP=1, block 0's layer means also weighted by each position's
#                  predictive entropy (softmax H, EGTP) and confidence (softmax -H) (dev_note 48); no tag (the trace's).
# inside_ov9.sh's header follows.
# inside_ov9.sh (2026-11-01, the repo's commit 1c18bb7 and later; code from code/<commit>/FluxServe) = inside_ov8.sh +
#   GFA4=1     Diffusion-Gemma's sliding-window layers on our SM120 FA4 with the E4M3 cache (--gemma-sliding-attention fa4;
#              needs KVFP8=1, which puts the FP8 overlay fa4_overlay/sm120_fp8 first on PYTHONPATH); tag _gfa4
#              (dp-scheduler dev_note 42; checked by GF1, m8/gfa4/submit_gf1.sh). Its FA4 is fa4_overlay/sm120_fp8_w
#              (sm120_fp8 + a local window's KV loop from the window's first block, flash-attention PR #2954;
#              dev_note 42.6), first on PYTHONPATH.
# inside_ov8.sh (2026-11-01, src_q89) = inside_ov7.sh + the mix's memory path for Nemotron (m8/mixgn/survey.md Section 6,
# step 1; develop_doc/experiment.md Section 8):
#   KVHOST, RETRACTPRIO, KVADM, NUMPAGES  now reach Nemotron as they reach the LLaDA models (--kv-host-pages,
#                  --retract-by-priority, --kv-admission, --scheduler-num-device-pages; tags _kh<n>, _rp, _k<m|p>, _np<n>);
#                  before, ov5-ov7 dropped all four for Nemotron. KVHOST also reaches Diffusion-Gemma, whose launch refuses it
#                  until its runner copies pages (survey Section 3).
#   KVADM          for Diffusion-Gemma: --kv-admission-eps only with KVADM=predictive, tag _k<m|p> (ov7 tagged _ka0.05 and
#                  passed the eps for memory too).
#   ROWCAP=1       Nemotron without the default MAXTOK=4096: each request keeps its own cap (the mix's rows carry theirs;
#                  ov7 overrode them); tag _rcap.
#   SPLITKV        unchanged (--fa4-split-kv-min-len, with KVFP8); src_q89's Nemotron runner splits the KV in its decode
#                  graphs, and its launch refuses the flag for runners that would ignore it (Diffusion-Gemma, I-DLM).
# Everything else as ov7 (the running jobs use ov6 and ov7; never edited). Tree: SRCQ=src_q89.
# inside_ov7.sh (2026-10-31) = inside_ov6.sh + the agent workload on the current LLaDA engine (user: "所有模型都得跑在目前这个最新的
# 引擎上，并且用最新的scheduler ... 甚至agent也能按照目前的scheduler排session顺序"; "agent 用 R = 1,024 + 按显存准入"), the parts
# of m7/inside_agentic6.sh (AG5's, tree src_q62) that ov6 lacks:
#   PCACHE=1       --enable-prefix-cache (LLaDA2.x); tag _pc.
#   AGENTIC=<trace.json>  the capacity and the schedules replay that agentic trace (online_client.py --agentic: SGLang's
#                  multi-turn replay, the served reply fed back); schedules are rows (start, session index); CAP_SESSIONS
#                  (default 64) sessions start at t = 0 for the capacity, whose throughput is rounds / s; TOKENIZER
#                  (default inclusionAI/LLaDA2.2-mini) the chat template.
#   SESSION=<fcfs|plas|srpt|oracle>  --policy-session (with POLICY=fcfs; fcfs = Continuum's program order, plas =
#                  Autellix's least attained service); SESSION_PROFILE, SESSION_ROUNDS, SESSION_ROUND_MS as in
#                  inside_agentic6.sh; tag _ses<order>.
#   $OUT/ABORT     written by a gate entry (m8/agent/ja1/ja1_step.sh gate) when a smoke run fails: every later run of
#                  the job exits at once instead of starting a server.
# Everything else as ov6 (the JB jobs run ov6; never edited).
# inside_ov6.sh (2026-10-31) = inside_ov5.sh + the baselines' flags (user: "对照组是 DWS + SPF + MLFQ"): PRIORTABLE=<json>
#   --policy-prior-table (DWS re-implemented: m8/dws/<name>/prior_table_finetuned_MiniLM.json; needs POLICY=srpt and
#   PROFILE_NPZ), tag _pt; AGING=0.1/30 --policy-aging (DWS's x0.9 per 30 s), tag _ag; MLFQQ=<forwards> --policy-mlfq-quantum
#   (POLICY=mlfq; default 64 when unset), tag _mq<q>. Everything else as ov5 (J1 runs ov5; never edited).
# inside_ov5.sh (2026-10-31, GB3) = inside_ov4.sh with CAPBS written with commas in a lane entry (a lane entry splits on
# spaces): CAPBS=1,2,4,8,16,24,32,40,48,56,64 -> --cuda-graph-capture-bs 1 2 4 ... (tag _cb<n> = the number of sizes).
# inside_ov4.sh (2026-10-30, FV4) = inside_ov3.sh + SCTOPK and SCTAIL (tree src_q80's --gemma-sc-topk and
# --gemma-sc-tail, dp-scheduler dev_note 39.7). inside_ov3.sh's header follows.
# inside_ov3.sh (2026-10-30, FV1) = m8/ovh/inside_ov2.sh + FUSEDOPS and MOEBACKEND (tree src_q74's --fused-ops and
# --moe-fp4-backend, dp-scheduler dev_note 39). The rest unchanged:
# m8/ovh/inside_ov2.sh (2026-10-29; dp-scheduler dev_guide 10.191) = m8/ovh/inside_ov1.sh + three options of tree src_q69, the
# estimator's host overhead off the plans' critical path:
#   DEFER=1        --policy-defer-updates: a plan's policy updates run while the next plan waits on the device; tag _df.
#   VECTHREAD=1    --policy-vector-thread: the admission vector in a worker thread before submit; tag _vt.
#   SWITCHUS=<us>  --host-switch-interval-us <us>; tag _sw<us>.
# inside_ov1.sh's header follows.
# m8/ovh/inside_ov1.sh (2026-10-29; dp-scheduler dev_guide 10.190; user: "先做这个吧：先剖析并去掉开销：一个短 job 定位开销具体在哪")
# = m8/mix/inside_mx3.sh + four options for OV1, the profile of the estimator's overhead (tree src_q68):
#   OVHT=1          FLUX_OVERHEAD_TIMING=1: each plan timing record gets "parts" (metrics/overhead.py): the worker thread's
#                   CPU and wall segments, the device time of the prefill and of each decode forward (CUDA events), the main
#                   thread's CPU time during the plan, the adapter's post-plan and next_plan parts, the arrivals' parts.
#   GILSWITCH=<us>  FLUX_GIL_SWITCH_US: sys.setswitchinterval at the engine's start (default 5000 us); tag _gil<us>.
#   FORCEMASK=<n>   FLUX_FORCE_MASK_VECTOR_LAYER: the runner taps layer n and reports the first-forward mask vectors
#                   whatever the policy (with STATS=1, --collect-block-stats: FS's engine features under SPF); tag _fm<n>.
#   NOPOLICYLOG=1   no FLUX_POLICY_LOG (the policy's JSON lines: admissions with their vector, mask vectors, blocks);
#                   tag _nolog.
# The rest is inside_mx3.sh's header:
# inside_mx3.sh (2026-10-28, by 15:58; dp-scheduler dev_guide 10.176; user, 2026-10-28: "那就按照这个来：优先级改成 prefill 代价 +
# w × 剩余解码量，w 取最近一段时间里行满的 plan 所占的比例") = inside_mx2.sh + ROWCONT=theta,tau[,floor]
# (--policy-row-contention, tree src_q67; tag _rc): the decode work priced by the share of recent plans with full rows.
# The rest is inside_mx2.sh's header:
# inside_mx2.sh (2026-10-27, by 17:58; dp-scheduler dev_guide 10.161) = inside_mx1.sh + the policy's estimate and admission
# prior: ESTIMATE=gittins|cvar (--policy-estimate, tree src_q65; tag _eg / _ec), EBETA (--policy-estimate-beta),
# PRIOR=grow (--policy-prior grow: finished requests join the admission prior's base; tag _grow). The rest is
# inside_mx1.sh's header:
# m8/mix/inside_mx1.sh (2026-10-27, by 00:51; dev_guide 10.157; the mixed workload on the LLaDA engines, user: "A吧", the
# host tier with retraction at R = 1024) = m7/bsweep/inside_fv1.sh + five options for LLaDA2.0 / 2.1 / 2.2 (tree src_q63):
#   KVHOST=<pages>     --kv-host-pages (the KV cache's host tier, as the agents'); tag _kh<pages>.
#   RETRACTPRIO=1      --retract-by-priority (with KVHOST and a request policy: srpt, oracle, spf); tag _rp.
#   KVADM=memory       --kv-admission memory (a new request waits in the adapter until the free pages cover its prefill,
#                      its first block and one page per resident's next block, and no retracted request waits); tag _km.
#   PREFILLCOST=a,b    --policy-prefill-cost (srpt / oracle); PREFILLCOST_FILE=<f> read at the run's start; tag _pf.
#   CTXCOST=<B>        --policy-context-cost (srpt / oracle); CTXCOST_FILE=<f> read at the run's start; tag _cc.
#   NUMPAGES=<n>       also for the LLaDA models: --scheduler-num-device-pages n (a small pool, to make the host tier work);
#                      tag _np<n>.
#   CAP_TIMEOUT=<s>, SCEN_TIMEOUT=<s>  the capacity client and each schedule's client end after s seconds (timeout; 0 or
#                      unset: never), so that a stalled server cannot hold a lane to the job's limit; the run is then
#                      incomplete, which its reader reports.
# POLICY=spf (shortest prompt first) needs no profile. EVAL_DATA (the clients' --data) and an unset MAXTOK (each row's own
# max_tokens) carry the mix (data/mix/mix_eval.jsonl). inside_fv1.sh's header follows.
# inside_fv1.sh (2026-10-26; dev_guide 10.145) = m7/bsweep/inside_sk1.sh + FUSEDVOCAB=1: --decode-fused-vocab, the editing decoders' graph step (LLaDA2.1 joint threshold, LLaDA2.2 Levenshtein joint) from one read of the logits (tree src_q61; tag _fv). The rest is inside_sk1.sh's header:
# inside_sk1.sh (2026-10-25; dev_guide 10.143) = m7/bsweep/inside_bs1.sh + SPLITKV=<n>: FA4 SplitKV in the LLaDA decode
# graphs (--fa4-split-kv-min-len n, tree src_q60) on the FP8 overlay fa4_overlay/sm120_fp8 (PR #2980's SplitKV; needs KVFP8); tag _sk<n>.
# m7/bsweep/inside_bs1.sh (2026-10-25; BS1, m7/bsweep/submit_bs1.sh) = m7/kernels/inside_rw1.sh (GS0's, unchanged while
# it ran) + two things for the forward-batch sweep:
#   SCHEDTOK=<n>  --max-scheduled-tokens <n> (default 4096 as before) for LLaDA2.x, Diffusion-Gemma and Nemotron: a
#                 decode row takes a block of the step's token budget (LLaDA 64, Gemma 256, Nemotron 32), so B_f = 128
#                 on LLaDA and B_f = 32 on Gemma need 8192; tag _st<n>.
#   the decode graphs are also captured at 128 rows when FWD (or MAXSEQ) is 128 or more.
# inside_rw1.sh's header follows.
# m7/kernels/inside_rw1.sh (2026-10-25; RW1, m7/kernels/submit_rw1.sh) = m7/kernels/inside_kt2.sh (KT3's, unchanged while
# KT3 waits) + NOGRAPH=1 for LLaDA2.0-mini (no decode graphs, tag _eager): the eager layer calibration (TRACE=1 LAYERS=1)
# that rebuilds the profiles on a changed engine. inside_kt2.sh's header follows.
# m7/kernels/inside_kt2.sh (2026-10-24; FluxServe-research `attention` branch, dev_note 31-32; user: "那就把1和2做了再说吧")
# = m7/kernels/inside_fp4.sh (QF1's, unchanged while QF1 waits) + two options of tree src_q52, for LLaDA2.0-mini:
#   KVFP8=1    --kv-cache-dtype fp8_e4m3: the paged KV cache in E4M3 (scale 1, clamped at 448) and FA4 PR #2980's FP8
#              attention reading the FP8 pages itself (overlay fa4_overlay/sm120_fp8 first on PYTHONPATH); tag _kv8.
#              Not with FA4PAGED (that overlay's FA4 takes BF16 pages only).
#   DEVLOOP=1  --decode-device-loop: each plan of PLANFW forwards as one CUDA graph per bucket with a device-side WHILE
#              node (execution/csrc/plan_graph.cu, built at the server's start by PyTorch's JIT loader into
#              TORCH_EXTENSIONS_DIR, default $FS/torch_ext); needs FUSED and not HEADMASK; tag _dl.
# inside_fp4.sh's header follows.
# m7/kernels/inside_fp4.sh (2026-10-24; FluxServe-research `attention` branch, dev_note 29.10; user: "可以做，做完检查准确率就是了")
# = m6/inside_gemma1b.sh + two things for QF1, the NVFP4 experts' accuracy check:
#   MOEFP4=w4a16|w4a4  --moe-fp4 <mode> (tree src_q51: the experts quantized at load and run by FlashInfer's b12x
#                  fused MoE); tag _fp4<mode>.
#   FP4_GATE_LOG=<file>  KT1's m7/kernels/moe_fp4.log: an FP4 arm exits at once if b12x failed (u1) on its model's shape.
#   MODEL=llada20  LLaDA2.0-mini with J1's final engine flags of m7/inside_online_v12.sh (threshold 0.95, FA4, paged
#                  native scheduler; MAXSEQ (default 1024), FWD, DWP, PLANFW, LOOKAHEAD, FUSED, HEADMASK, MOETUNED,
#                  FA4PAGED as there); the clients keep the data's max_tokens, as v12's.
# m6/inside_gemma1b.sh follows.
# M5 (2026-10-18; user: "另外还有nemotron和I-DLM的也要测 ... 除开单卡跑不了的flash都可以测"); M4 (user: "在pro6000上跑一下
# llada2.2mini，diffusion gemma的结果，跟fcfs对比"): one server of a second
# model inside the SIF on one GPU, then the client steps of m3/inside_online_v10.sh (warmup; SEQ requests one at a
# time; CONC at concurrency 32; capacity at t = 0 unless NOCAP; SCENS / LOADS).
#   MODEL=llada22  LLaDA2.2-mini, FA4 paged, levenshtein_joint with the serving doc's parameters
#                  (docs/serving/llada2.X/llada2.2.md), paged native scheduler (MAXSEQ, FWD, DWP, POLICY as in v10).
#   MODEL=gemma    Diffusion-Gemma 26B-A4B-it, FlashInfer paged KV, block = canvas = page = 256, decode graphs.
#                  SCHED=default (FluxServe's static request batches of MAXSEQ, the only path today) or paged.
#   TRACE=1        decode trace (FLUX_DECODE_TRACE) into <outdir>/trace_<tag>/, the layout of tools/sched/analyze_calib.py;
#   CALIB=<jsonl>  after the warmup, send that file at concurrency CALIB_CONC (default 32) -> <tag>_results.jsonl.
#   SEEDREQ=1      every client sends a fixed seed per request (--request-seeds; Diffusion-Gemma's sampler).
#   BOOST=<C>      the guard (--policy-boost C, srpt / oracle), BOOSTMS its --policy-boost-step-ms (ms of the whole
#                  server per row-forward at saturation); tag _bst<C> for both models.
#   MODEL=llada21  LLaDA2.1-mini, as llada22 with joint_threshold and the serving doc's quality preset
#                  (docs/serving/llada2.X/llada2.1.md: threshold 0.7, editing threshold 0.5, max post steps 16).
#   MODEL=nemotron Nemotron-Labs-Diffusion-14B, threshold decoding (docs/serving/nemotron: threshold 0.9, block = page
#                  = 32), FA4 paged, paged native scheduler, decode graphs up to FWD (default MAXSEQ = 16).
#   MODEL=idlm8 / idlm32   I-DLM-8B / -32B, ISD with N = 4 (docs/serving/i-dlm), max scheduled tokens 2048;
#                  default MAXSEQ 16 / 8, memory 0.85 / 0.9.
#   MAXTOK=<n>     output cap of every request (clients' --max-tokens) except the warmup's; default 4096 for the three
#                  models above, whose chat templates think by default (user, 2026-10-18: thinking on, a higher cap).
#   ORACLE=<json>  the oracle policy's step table (tools/sched/build_oracle.py), with POLICY=oracle.
#   MASK_PROFILE=<npz>  the request policy's mask vector (--policy-mask-profile; a build_profile.py --emb mask
#                  --emb-layer L file); tag _mask after the policy. Nemotron needs tree src_q21 (dev_guide 10.50).
#   MASKLOG=1      FLUX_MASK_VECTOR_LOG=<outdir>/<tag>_maskvec.jsonl: every mask vector the policy receives.
#   LAYERS=1       FLUX_TRACE_LAYERS=1 (with TRACE=1): per-layer means of block 0's first step for the layer sweep;
#                  needs eager decode, i.e. NOGRAPH=1.
#   NOGRAPH=1      Nemotron without decode graphs.
#   STEPPROF=1     FLUX_STEP_PROFILE=<outdir>/<tag>_stepprof: the decode loop's time per part and plan (tree src_q22,
#                  dev_guide 10.51); its synchronizations slow the run, which serves only that measurement.
#   BLEND=1        --policy-blend (tree src_q24, dev_guide 10.54): the estimate after b blocks weighs the prior less the
#                  forwards spent and the retrieved estimate by 1 - w_b and w_b; tag _blend after the policy (and _mask).
#   NOGRAPH=1      also LLaDA2.1 / 2.2 without decode graphs (tag _eager): the layer calibration (LAYERS=1, TRACE=1) needs
#                  eager forwards, and the decode trace refuses plans (plan_decode.run_decode_plan), so it runs without PLANFW.
#   GFUSED=1       Diffusion-Gemma's fused sampler (--gemma-fused-sampler, tree src_q26, dev_guide 10.58); tag _gf.
#   MOETUNED=1     also for Diffusion-Gemma (--moe-tuned-configs; tag _mt); MOEDIR=<dir> sets SGLANG_MOE_CONFIG_DIR for the
#                  server (a tuner's output, tools/moe/tune_moe.py), e.g. Gemma's table before it is in a tree.
#   SEEDS=<s>      the client's request-order seed for the schedules (default 0); tag _s<s> when it is not 0.
#   BOOSTMS_FILE=<f>  BOOSTMS read from a file at the run's start (a job's earlier step measured it).
#   PLANFW / LOOKAHEAD also for Nemotron and Diffusion-Gemma (--decode-plan-forwards / --decode-plan-lookahead; tree
#                  src_q27, dev_guide 10.60); tag _q<T>l<L> as LLaDA's.
#   FA4PAGED=1     Nemotron: FA4 reads the KV pages on sm_120 (--fa4-sm120-paged-kv, the overlay of dev_note 8.4 first on
#                  PYTHONPATH); tag _pk.
# m6/inside_gemma1b.sh (2026-10-22) = m6/inside_gemma1.sh + DISCARD=1 (--preempt-discard-canvas, the ablation of
# vLLM's Diffusion-Gemma: a preempted request loses its open canvas too; tag _dc). m6/inside_gemma1.sh:
# m5/inside_model13.sh + Diffusion-Gemma's page pool (dp-scheduler dev_note 20):
#   GPAGED=1         --gemma-paged-kv (the KV a pool of scheduler pages by length); tag _gp.
#   NUMPAGES=<n>     --scheduler-num-device-pages n (the pool; without it profiled from the memory); tag _np<n>.
#   PREEMPT=1        --preempt-recompute (a dropped request comes back with its canvas kept); tag _pr.
#   RETRACTPRIO=1    --retract-by-priority (the victim of a full pool: the worst priority); tag _rp.
#   KVADM=predictive --kv-admission predictive, KVEPS its eps (default 0.05); tag _ka<eps>.
#   MAXLEN=<n>       also tagged for Gemma (_ml<n>).
#   SITE_ALT=<dir>   a native build first on PYTHONPATH (pyenv/site_q35: flux_scheduler with retract_by_priority).
# Usage: m5/inside_model13.sh <port> <outdir>   (inside_model12.sh + PLANFW / LOOKAHEAD for Nemotron and Gemma, FA4PAGED for
# Nemotron; M5, 2026-10-19)
set -uo pipefail
source ${FLUX_EXP_ROOT:?FLUX_EXP_ROOT}/m0/env.sh
if [ -n "${SRC_ALT:-}" ]; then export SRC=$SRC_ALT; export PYTHONPATH=$SRC/python:$SRC/flux-kernel/python:$SITE; fi
if [ -n "${SITE_ALT:-}" ]; then export PYTHONPATH=$SRC/python:$SRC/flux-kernel/python:$SITE_ALT:$SITE; fi   # a native build first
if [ -n "${FA4PAGED:-}" ]; then export PYTHONPATH=$FS/fa4_overlay/sm120_paged_kv:$PYTHONPATH; fi   # FA4 with paged KV on SM120
if [ -n "${KVFP8:-}" ]; then
  [ -n "${FA4PAGED:-}" ] && { echo "KVFP8 and FA4PAGED exclude each other"; exit 2; }
  # FA4 PR #2980 (FP8 attention, FP8 paged KV): the commit's vendored flux-kernel/python/flash_attn (ov14)
fi
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$FS/torch_ext}               # the plan graph's JIT build (DEVLOOP)
SCENS=${SCENS:-}; SCENS=${SCENS//,/ }
PORT=$1; OUT=$2; MODEL=${MODEL:?MODEL=llada20|llada21|llada22|gemma|nemotron|idlm8|idlm32}
# ov7: a gate entry (m8/agent/ja1/ja1_step.sh gate) writes $OUT/ABORT when a smoke run fails; every later run skips
if [ -e "$OUT/ABORT" ]; then echo "=== skipped: $OUT/ABORT: $(head -c 300 $OUT/ABORT)"; exit 0; fi
[ -n "${CAPBS:-}" ] && { CAPBS=${CAPBS//,/ }; CBTAG=_cb$(echo $CAPBS | wc -w); }
# FP4_GATE_LOG=<KT1's moe_fp4.log>: an FP4 arm stops at once if KT1's microbenchmark found b12x failing on its shape (u1)
if [ -n "${MOEFP4:-}" ] && [ -n "${FP4_GATE_LOG:-}" ] && [ -f "$FP4_GATE_LOG" ]; then
  GM=$([ "$MODEL" = gemma ] && echo gemma || echo llada)
  if grep -q "^$GM: (u1) FAILS" "$FP4_GATE_LOG"; then echo "=== MOEFP4=$MOEFP4 on $MODEL skipped: KT1 found b12x failing ($FP4_GATE_LOG)"; exit 0; fi
fi
SEEDTAG=""; [ "${SEEDS:-0}" != "0" ] && SEEDTAG=_s${SEEDS}
[ -n "${BOOSTMS_FILE:-}" ] && BOOSTMS=$(cat $BOOSTMS_FILE)
[ -n "${PREFILLCOST_FILE:-}" ] && PREFILLCOST=$(cat $PREFILLCOST_FILE)
[ -n "${CTXCOST_FILE:-}" ] && CTXCOST=$(cat $CTXCOST_FILE)
# 2026-11-09 (commits after 0dbc865): the launch refuses these combinations; fail here, before the server starts
if [ -n "${PREFILLCOST:-}${CTXCOST:-}" ] || { [ -n "${BOOST:-}" ] && [ -z "${SESSION:-}" ]; }; then
  [ -n "${BOOSTMS:-}" ] || { echo "PREFILLCOST / CTXCOST / BOOST need BOOSTMS (delta; BOOSTMS_FILE=${BOOSTMS_FILE:-unset})"; exit 2; }
fi
if [ -n "${KVHOST:-}" ] && [ "${KVADM:-}" != memory ]; then echo "KVHOST needs KVADM=memory"; exit 2; fi
POLICY_ARGS=""; [ -n "${POLICY:-}" ] && POLICY_ARGS="--request-policy $POLICY ${PROFILE_NPZ:+--policy-profile $PROFILE_NPZ} ${MASK_PROFILE:+--policy-mask-profile $MASK_PROFILE} ${BLEND:+--policy-blend} ${BLENDW:+--policy-blend-weights $BLENDW} ${BOOST:+--policy-boost $BOOST} ${BOOSTMS:+--policy-boost-step-ms $BOOSTMS} ${FIRST:+--policy-first-block} ${ORACLE:+--policy-oracle $ORACLE} ${PREFILLCOST:+--policy-prefill-cost $PREFILLCOST} ${CTXCOST:+--policy-context-cost $CTXCOST} ${ESTIMATE:+--policy-estimate $ESTIMATE} ${EBETA:+--policy-estimate-beta $EBETA} ${PRIOR:+--policy-prior $PRIOR} ${ROWCONT:+--policy-row-contention $ROWCONT} ${PRIORTABLE:+--policy-prior-table $PRIORTABLE} ${AGING:+--policy-aging $AGING} ${MLFQQ:+--policy-mlfq-quantum $MLFQQ}"
POLICY_ARGS="$POLICY_ARGS ${DEFER:+--policy-defer-updates} ${VECTHREAD:+--policy-vector-thread} ${SWITCHUS:+--host-switch-interval-us $SWITCHUS}"   # OV2
POLICY_ARGS="$POLICY_ARGS ${SESSION:+--policy-session $SESSION} ${SESSION_PROFILE:+--policy-session-profile $SESSION_PROFILE} ${SESSION_ROUNDS:+--policy-session-rounds $SESSION_ROUNDS} ${SESSION_ROUND_MS:+--policy-session-round-ms $SESSION_ROUND_MS}"   # ov7: agent session orders
LGRAPH="--use-decode-cuda-graph --cuda-graph-decode-mode padded"; [ -n "${NOGRAPH:-}" ] && LGRAPH=""   # LLaDA2.1 / 2.2
case $MODEL in
  llada20)
    SCHED=paged
    TAG=llada20_b${LBLOCK:-32}_r${MAXSEQ:-1024}${FWD:+_f$FWD}_${POLICY:-native}${DWP:+_dwp}${PLANFW:+_q$PLANFW}${LOOKAHEAD:+l$LOOKAHEAD}${FUSED:+_fk}${HEADMASK:+_hm}${MOETUNED:+_mt}${FA4PAGED:+_pk}${MOEFP4:+_fp4$MOEFP4}${NOGRAPH:+_eager}${SEEDTAG}${TAGSUF:-}
    MODEL_ARGS="--model inclusionAI/LLaDA2.0-mini --gpu-memory-utilization ${GPU_UTIL:-0.55} \
      --max-num-seqs ${MAXSEQ:-1024} ${FWD:+--max-forward-batch $FWD} --max-model-len ${MAXLEN:-2560} --max-scheduled-tokens ${SCHEDTOK:-4096} \
      --block-length ${LBLOCK:-32} --parallel-decoding threshold --threshold 0.95 \
      --attention-backend fa4 --kv-cache-layout paged --scheduler-policy paged ${DWP:+--scheduler-decode-with-prefill} \
      ${PLANFW:+--decode-plan-forwards $PLANFW} ${LOOKAHEAD:+--decode-plan-lookahead $LOOKAHEAD} ${FUSED:+--decode-fused-step} \
      ${HEADMASK:+--decode-head-masked} ${MOETUNED:+--moe-tuned-configs} ${FA4PAGED:+--fa4-sm120-paged-kv} \
      $LGRAPH" ;;
  llada21)
    SCHED=paged
    TAG=llada21_b${LBLOCK:-32}_r${MAXSEQ:-64}${FWD:+_f$FWD}_${POLICY:-native}${MASK_PROFILE:+_mask}${BLEND:+_blend}${BOOST:+_bst${BOOST//=/}}${FIRST:+_fbf}${DWP:+_dwp}${PLANFW:+_q$PLANFW}${LOOKAHEAD:+l$LOOKAHEAD}${MOETUNED:+_mt}${STATS:+_stats}${NOGRAPH:+_eager}${SEEDTAG}${TAGSUF:-}
    MODEL_ARGS="--model inclusionAI/LLaDA2.1-mini --gpu-memory-utilization ${GPU_UTIL:-0.55} \
      --max-num-seqs ${MAXSEQ:-64} ${FWD:+--max-forward-batch $FWD} --max-model-len ${MAXLEN:-2560} --max-scheduled-tokens ${SCHEDTOK:-4096} \
      --block-length ${LBLOCK:-32} --parallel-decoding joint_threshold --threshold ${L21TH:-0.5} --editing-threshold ${L21ETH:-0.0} \
      --max-post-steps 16 \
      --attention-backend fa4 --kv-cache-layout paged --scheduler-policy paged ${DWP:+--scheduler-decode-with-prefill} \
      ${PLANFW:+--decode-plan-forwards $PLANFW} ${LOOKAHEAD:+--decode-plan-lookahead $LOOKAHEAD} ${MOETUNED:+--moe-tuned-configs} \
      $LGRAPH" ;;
  llada22)
    SCHED=paged
    LBLOCK=${LBLOCK:-32}                       # ov17: the checkpoint's block (pages follow the block)
    TAG=llada22_b${LBLOCK}_r${MAXSEQ:-64}${FWD:+_f$FWD}_${POLICY:-native}${MASK_PROFILE:+_mask}${BLEND:+_blend}${BOOST:+_bst${BOOST//=/}}${FIRST:+_fbf}${DWP:+_dwp}${PLANFW:+_q$PLANFW}${LOOKAHEAD:+l$LOOKAHEAD}${MOETUNED:+_mt}${STATS:+_stats}${NOGRAPH:+_eager}${SEEDTAG}${TAGSUF:-}
    MODEL_ARGS="--model inclusionAI/LLaDA2.2-mini --gpu-memory-utilization ${GPU_UTIL:-0.55} \
      --max-num-seqs ${MAXSEQ:-64} ${FWD:+--max-forward-batch $FWD} --max-model-len ${MAXLEN:-2560} --max-scheduled-tokens ${SCHEDTOK:-4096} \
      --block-length $LBLOCK --parallel-decoding levenshtein_joint --threshold 0.5 --editing-threshold 0.0 --steps 32 \
      --max-post-steps 16 --max-steps-per-block 1000 \
      --attention-backend fa4 --kv-cache-layout paged --scheduler-policy paged ${DWP:+--scheduler-decode-with-prefill} \
      ${PLANFW:+--decode-plan-forwards $PLANFW} ${LOOKAHEAD:+--decode-plan-lookahead $LOOKAHEAD} ${MOETUNED:+--moe-tuned-configs} \
      $LGRAPH" ;;
  gemma)
    SCHED=${SCHED:-default}
    MAXSEQ=${MAXSEQ:-4}
    CAPBS=${CAPBS:-$(python -c "import sys; n=int(sys.argv[1]); print(' '.join(str(b) for b in (1,2,4,8,16,32,64,128) if b<=n))" ${FWD:-$MAXSEQ})}
    TAG=gemma_b256_r${MAXSEQ}${FWD:+_f$FWD}_${SCHED}_${POLICY:-native}${MASK_PROFILE:+_mask}${BLEND:+_blend}${BOOST:+_bst${BOOST//=/}}${FIRST:+_fbf}${DWP:+_dwp}${PLANFW:+_q$PLANFW}${LOOKAHEAD:+l$LOOKAHEAD}${GFUSED:+_gf}${MOETUNED:+_mt}${MAXLEN:+_ml$MAXLEN}${GPAGED:+_gp}${NUMPAGES:+_np$NUMPAGES}${PREEMPT:+_pr}${DISCARD:+_dc}${RETRACTPRIO:+_rp}${KVADM:+_k${KVADM:0:1}}${KVHOST:+_kh$KVHOST}${STATS:+_stats}${SEEDTAG}${TAGSUF:-}
    MODEL_ARGS="--model google/diffusiongemma-26B-A4B-it --gpu-memory-utilization ${GPU_UTIL:-0.8} \
      --max-num-seqs $MAXSEQ ${FWD:+--max-forward-batch $FWD} --max-model-len ${MAXLEN:-4096} --max-scheduled-tokens ${SCHEDTOK:-4096} \
      --block-length 256 --canvas-length 256 --page-size 256 \
      --attention-backend flashinfer --kv-cache-layout paged --scheduler-policy $SCHED ${DWP:+--scheduler-decode-with-prefill} \
      --use-decode-cuda-graph --cuda-graph-decode-mode padded --cuda-graph-capture-bs $CAPBS ${GFUSED:+--gemma-fused-sampler} \
      ${MOETUNED:+--moe-tuned-configs} ${PLANFW:+--decode-plan-forwards $PLANFW} ${LOOKAHEAD:+--decode-plan-lookahead $LOOKAHEAD} \
      ${GPAGED:+--gemma-paged-kv} ${NUMPAGES:+--scheduler-num-device-pages $NUMPAGES} ${PREEMPT:+--preempt-recompute} ${DISCARD:+--preempt-discard-canvas} \
      ${RETRACTPRIO:+--retract-by-priority} ${KVADM:+--kv-admission $KVADM} ${KVHOST:+--kv-host-pages $KVHOST}"
    [ "${KVADM:-}" = predictive ] && MODEL_ARGS="$MODEL_ARGS --kv-admission-eps ${KVEPS:-0.05}" ;;
  nemotron)
    SCHED=paged
    MAXSEQ=${MAXSEQ:-16}; MAXTOK=${MAXTOK:-4096}
    [ -n "${ROWCAP:-}" ] && MAXTOK=""          # ov8: each request's own cap (the mix)
    NEMOHF=${NEMOHF:-nvidia/Nemotron-Labs-Diffusion-8B}; NSZ=$(sed -E 's/.*-([0-9]+)B$/\1/' <<< "$NEMOHF")   # ov17
    REFS=${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${NEMOHF//\//--}/refs/main
    if [ -f "$REFS" ]; then
      [[ "$(cat $REFS)" == ${NEMOREV:-16c67f05}* ]] || { echo "NEMOHF $NEMOHF: refs/main $(cat $REFS) is not ${NEMOREV:-16c67f05}"; exit 2; }
    else echo "NEMOHF $NEMOHF: no $REFS to check its revision against ${NEMOREV:-16c67f05}"; fi
    if [ -z "${CAPBS:-}" ]; then               # ov17: a decode graph at every row count up to B_f
      CAPBS=$(seq -s ' ' 1 ${FWD:-$MAXSEQ}); CBTAG=_cb$(echo $CAPBS | wc -w)
    fi
    GRAPH_ARGS="--use-decode-cuda-graph --cuda-graph-decode-mode padded --cuda-graph-capture-bs $CAPBS"
    [ -n "${NOGRAPH:-}" ] && GRAPH_ARGS=""
    TAG=nemo${NSZ}_b32_r${MAXSEQ}${FWD:+_f$FWD}_${POLICY:-native}${MASK_PROFILE:+_mask}${BLEND:+_blend}${BOOST:+_bst${BOOST//=/}}${FIRST:+_fbf}${DWP:+_dwp}${PLANFW:+_q$PLANFW}${LOOKAHEAD:+l$LOOKAHEAD}${FA4PAGED:+_pk}${ROWCAP:+_rcap}${STATS:+_stats}${NOGRAPH:+_eager}${SEEDTAG}${TAGSUF:-}
    MODEL_ARGS="--model $NEMOHF --gpu-memory-utilization ${GPU_UTIL:-0.85} \
      --max-num-seqs $MAXSEQ ${FWD:+--max-forward-batch $FWD} --max-model-len ${MAXLEN:-8192} --max-scheduled-tokens ${SCHEDTOK:-4096} \
      --block-length 32 --page-size 32 --parallel-decoding threshold --threshold 0.9 \
      --attention-backend fa4 --kv-cache-layout paged --scheduler-policy paged ${DWP:+--scheduler-decode-with-prefill} \
      $GRAPH_ARGS --trust-remote-code ${PLANFW:+--decode-plan-forwards $PLANFW} ${LOOKAHEAD:+--decode-plan-lookahead $LOOKAHEAD} \
      ${FA4PAGED:+--fa4-sm120-paged-kv}" ;;
  idlm8|idlm32)
    SCHED=paged
    if [ "$MODEL" = idlm8 ]; then HFM=yifanyu/I-DLM-8B; MAXSEQ=${MAXSEQ:-16}; UTIL=${GPU_UTIL:-0.85}
    else HFM=yifanyu/I-DLM-32B; MAXSEQ=${MAXSEQ:-8}; UTIL=${GPU_UTIL:-0.9}; fi
    MAXTOK=${MAXTOK:-4096}
    CAPBS=${CAPBS:-$(python -c "import sys; n=int(sys.argv[1]); print(' '.join(str(b) for b in (1,2,4,8,16,32,64,128) if b<=n))" ${FWD:-$MAXSEQ})}
    TAG=${MODEL}_b32_r${MAXSEQ}${FWD:+_f$FWD}_${POLICY:-native}${BOOST:+_bst${BOOST//=/}}${FIRST:+_fbf}${DWP:+_dwp}${STATS:+_stats}${TAGSUF:-}
    MODEL_ARGS="--model $HFM --gpu-memory-utilization $UTIL \
      --max-num-seqs $MAXSEQ ${FWD:+--max-forward-batch $FWD} --max-model-len ${MAXLEN:-8192} --max-scheduled-tokens 2048 \
      --block-length 32 --page-size 32 --parallel-decoding isd --idlm-gen-block-size 4 \
      --attention-backend fa4 --kv-cache-layout paged --scheduler-policy paged ${DWP:+--scheduler-decode-with-prefill} \
      --use-decode-cuda-graph --cuda-graph-decode-mode padded --cuda-graph-capture-bs $CAPBS --trust-remote-code" ;;
  *) echo "unknown MODEL=$MODEL"; exit 2 ;;
esac
if [ -n "${MOEFP4:-}" ]; then MODEL_ARGS="$MODEL_ARGS --moe-fp4 $MOEFP4"; [[ "$TAG" == *_fp4* ]] || TAG=${TAG}_fp4$MOEFP4; fi
if [ -n "${KVFP8:-}" ]; then MODEL_ARGS="$MODEL_ARGS --kv-cache-dtype fp8_e4m3"; TAG=${TAG}_kv8; fi
if [ -n "${DEVLOOP:-}" ]; then echo "DEVLOOP: --decode-device-loop was removed with the device plan loop (commits after 0dbc865)"; exit 2; fi
if [ -n "${SPLITKV:-}" ]; then                                                 # FA4 SplitKV (dev_guide 10.143), LLaDA models
  [ -n "${KVFP8:-}" ] || { echo "SPLITKV needs KVFP8 (the FP8 overlay with PR #2980's SplitKV)"; exit 2; }
  MODEL_ARGS="$MODEL_ARGS --fa4-split-kv-min-len $SPLITKV"; TAG=${TAG}_sk$SPLITKV
fi
if [ -n "${FUSEDVOCAB:-}" ]; then MODEL_ARGS="$MODEL_ARGS --decode-fused-vocab"; TAG=${TAG}_fv; fi   # dev_guide 10.145
# FV1 (dp-scheduler dev_note 39, tree src_q74): FUSEDOPS=<list> -> --fused-ops (qkv, norms, gelu, rows, all), tag _fo<names>;
# MOEBACKEND=cutlass -> --moe-fp4-backend cutlass (FlashInfer's CUTLASS NVFP4 MoE with --moe-fp4 w4a4), tag _mbc
if [ -n "${FUSEDOPS:-}" ]; then MODEL_ARGS="$MODEL_ARGS --fused-ops $FUSEDOPS"; TAG=${TAG}_fo${FUSEDOPS//,/}; fi
if [ -n "${MOEBACKEND:-}" ]; then MODEL_ARGS="$MODEL_ARGS --moe-fp4-backend $MOEBACKEND"; TAG=${TAG}_mb${MOEBACKEND:0:1}; fi
# FV4 (dev_note 39.7, tree src_q80): SCTOPK=<k> -> --gemma-sc-topk k (self-conditioning from the k most likely tokens),
# tag _tk<k>; SCTAIL=mean -> --gemma-sc-tail mean, tag _tm
if [ -n "${SCTOPK:-}" ]; then MODEL_ARGS="$MODEL_ARGS --gemma-sc-topk $SCTOPK"; TAG=${TAG}_tk${SCTOPK}; fi
if [ -n "${SCTAIL:-}" ]; then MODEL_ARGS="$MODEL_ARGS --gemma-sc-tail $SCTAIL"; TAG=${TAG}_t${SCTAIL:0:1}; fi
if [ -n "${GFA4:-}" ]; then                                                   # dev_note 42 (ov9), 49 (ov11)
  [ "$MODEL" = gemma ] && [ -n "${KVFP8:-}" ] || { echo "GFA4 needs MODEL=gemma and KVFP8=1"; exit 2; }
  # windows from their first block: the vendored tree is sm120_fp8_w's (ov14)
  case "$GFA4" in
    1|fa4) MODEL_ARGS="$MODEL_ARGS --gemma-sliding-attention fa4"; TAG=${TAG}_gfa4 ;;
    auto)  GTABLE=${GTABLE:-$SRC/python/fluxserve/backend/layers/attention/tables/gemma_sliding_rtx_pro_6000.json}
           [ -s "$GTABLE" ] || { echo "GFA4=auto: no table $GTABLE"; exit 2; }
           MODEL_ARGS="$MODEL_ARGS --gemma-sliding-attention auto --gemma-sliding-table $GTABLE"; TAG=${TAG}_gfa4a ;;
    *)     echo "GFA4=$GFA4: 1 (fa4) or auto"; exit 2 ;;
  esac
fi
if [ -n "${FI8:-}" ]; then                                                    # dev_note 50 (ov12)
  [ -n "${KVFP8:-}" ] || { echo "FI8 needs KVFP8=1"; exit 2; }
  [ -n "${GFA4:-}" ] && { echo "FI8 and GFA4 exclude each other (FI8 puts Gemma's sliding layers on fi8)"; exit 2; }
  # the adapted SM120 FP8 FMHA: the commit's flux_kernel.attention.sm120_fp8 (ov14)
  case "$FI8" in
    1|fi8) MODEL_ARGS="$MODEL_ARGS --fp8-attention-kernel fi8"; TAG=${TAG}_fi8 ;;
    auto)  FI8TABLE=${FI8TABLE:-$SRC/python/fluxserve/backend/layers/attention/tables/fp8_attention_rtx_pro_6000.json}
           [ -s "$FI8TABLE" ] || { echo "FI8=auto: no table $FI8TABLE"; exit 2; }
           if [ "$MODEL" = gemma ]; then MODEL_ARGS="$MODEL_ARGS --fp8-attention-kernel auto"
           else MODEL_ARGS="$MODEL_ARGS --fp8-attention-kernel auto --fp8-attention-table $FI8TABLE"; fi
           TAG=${TAG}_fi8a ;;
    *)     echo "FI8=$FI8: 1 (fi8) or auto"; exit 2 ;;
  esac
fi
if [ -n "${GFULL8:-}" ]; then                                                 # dev_note 50 (ov12)
  [ "$MODEL" = gemma ] && [ -n "${KVFP8:-}" ] || { echo "GFULL8 needs MODEL=gemma and KVFP8=1"; exit 2; }
  [ -n "${GKV:-}" ] && { echo "GFULL8 and GKV exclude each other"; exit 2; }
  MODEL_ARGS="$MODEL_ARGS --gemma-full-attention-fp8"; TAG=${TAG}_gf8
fi
if [ -n "${GKV:-}${GWIN:-}${GWINPAGES:-}${GWINHOST:-}${KVBUDGET:-}" ]; then          # dev_note 44 (ov10)
  [ "$MODEL" = gemma ] || { echo "GKV, GWIN, GWINPAGES, GWINHOST, KVBUDGET need MODEL=gemma"; exit 2; }
  [ -n "${GWIN:-}${KVBUDGET:-}" ] && [ -z "${GPAGED:-}" ] && { echo "GWIN and KVBUDGET need GPAGED=1"; exit 2; }
  [ -n "${GWINPAGES:-}${GWINHOST:-}" ] && [ -z "${GWIN:-}" ] && { echo "GWINPAGES and GWINHOST need GWIN=1"; exit 2; }
  [ -n "${KVBUDGET:-}" ] && [ -n "${NUMPAGES:-}" ] && { echo "KVBUDGET sizes the scheduler's pages: not with NUMPAGES"; exit 2; }
  MODEL_ARGS="$MODEL_ARGS ${GKV:+--gemma-full-k-from-v} ${GWIN:+--gemma-window-kv} ${GWINPAGES:+--gemma-window-pages $GWINPAGES} \
    ${GWINHOST:+--gemma-window-host-pages $GWINHOST} ${KVBUDGET:+--gemma-kv-budget-pages $KVBUDGET}"
  TAG=${TAG}${GKV:+_gkv}${GWIN:+_gw}${GWINPAGES:+_gwp$GWINPAGES}${GWINHOST:+_gwh$GWINHOST}${KVBUDGET:+_kb$KVBUDGET}
fi
if [ -n "${HEADMASK:-}" ] && [ "$MODEL" = nemotron ]; then                    # dev_note 47 (ov10)
  [ -n "${PLANFW:-}" ] || { echo "HEADMASK with Nemotron needs PLANFW"; exit 2; }
  MODEL_ARGS="$MODEL_ARGS --decode-head-masked"; TAG=${TAG}_hm
fi
if [ -n "${KVHOST:-}${RETRACTPRIO:-}${KVADM:-}${NUMPAGES:-}" ] && [[ "$MODEL" == llada2* || "$MODEL" == nemotron ]]; then   # the mix's memory path (ov8: Nemotron too)
  MODEL_ARGS="$MODEL_ARGS ${KVHOST:+--kv-host-pages $KVHOST} ${RETRACTPRIO:+--retract-by-priority} ${KVADM:+--kv-admission $KVADM} ${NUMPAGES:+--scheduler-num-device-pages $NUMPAGES}"
  TAG=${TAG}${KVHOST:+_kh$KVHOST}${RETRACTPRIO:+_rp}${KVADM:+_k${KVADM:0:1}}${NUMPAGES:+_np$NUMPAGES}   # (dev_guide 10.157)
fi
if [ -n "${BBROWS:-}" ]; then                                                 # ov17: rows change at block ends only
  [ -n "${PLANFW:-}" ] && [ -n "${POLICY:-}" ] || { echo "BBROWS needs PLANFW and a POLICY"; exit 2; }
  POLICY_ARGS="$POLICY_ARGS --block-boundary-rows"; TAG=${TAG}_bb
fi
if [ -n "${FUSECOMMIT:-}" ]; then                                             # ov17: the commit fused with the next block's step
  [ -n "${PLANFW:-}" ] || { echo "FUSECOMMIT needs PLANFW"; exit 2; }
  MODEL_ARGS="$MODEL_ARGS --decode-fuse-commit ${FUSEROWS:+--decode-fuse-rows $FUSEROWS}"; TAG=${TAG}_fc${FUSEROWS:-}
elif [ -n "${FUSEROWS:-}" ]; then echo "FUSEROWS needs FUSECOMMIT"; exit 2; fi
if [ -n "${PROBE:-}" ]; then        # ov17: numerics_probe.py in the server process (the wrap is set at the launch)
  case "$PROBE" in
    fc)  [ -z "${MOEFP4:-}" ] || { echo "PROBE=fc needs BF16 experts (no MOEFP4)"; exit 2; } ;;
    qkv) [ -n "${KVFP8:-}" ] || { echo "PROBE=qkv needs KVFP8"; exit 2; }
         case ",${FUSEDOPS:-}," in *,qkv,*|*,all,*) echo "PROBE=qkv needs the unfused cast (FUSEDOPS without qkv or all)"; exit 2 ;; esac ;;
    *)   echo "PROBE must be fc or qkv"; exit 2 ;;
  esac
  TAG=${TAG}_pr$PROBE
fi
if [ -n "${KVHOSTKEEP:-}" ]; then                                             # ov17: the inclusive two-tier cache
  [ -n "${KVHOST:-}" ] || { echo "KVHOSTKEEP needs KVHOST"; exit 2; }
  MODEL_ARGS="$MODEL_ARGS --kv-host-keep-device"; TAG=${TAG}_kk
fi
if [ -n "${SESSION_TTL:-}" ]; then                                            # ov17: Continuum's time-to-live
  [ "${SESSION:-}" = fcfs ] && [ -n "${PCACHE:-}" ] || { echo "SESSION_TTL needs SESSION=fcfs and PCACHE"; exit 2; }
  POLICY_ARGS="$POLICY_ARGS --policy-session-ttl $SESSION_TTL"; TAG=${TAG}_ttl$SESSION_TTL
fi
if [ -n "${PCACHE:-}" ]; then                                                 # ov7: the prefix cache (agents)
  [[ "$MODEL" == llada2* ]] || { echo "PCACHE: LLaDA2.x only in ov7"; exit 2; }
  MODEL_ARGS="$MODEL_ARGS --enable-prefix-cache"; TAG=${TAG}_pc
fi
TAG=${TAG}${SESSION:+_ses$SESSION}${TOOLTIMES:+_tt}${SESSIONFIELDS:+_sf}
TAG=${TAG}${PREFILLCOST:+_pf}${CTXCOST:+_cc}${ESTIMATE:+_e${ESTIMATE:0:1}}${PRIOR:+_$PRIOR}${ROWCONT:+_rc}${PRIORTABLE:+_pt}${AGING:+_ag}${BLENDW:+_bw$BLENDW}${MLFQQ:+_mq$MLFQQ}
[ -n "${SCHEDTOK:-}" ] && TAG=${TAG}_st$SCHEDTOK                                     # BS1: the token budget of a step
TAG=${TAG}${GILSWITCH:+_gil$GILSWITCH}${FORCEMASK:+_fm$FORCEMASK}${NOPOLICYLOG:+_nolog}       # OV1's ablations
TAG=${TAG}${DEFER:+_df}${VECTHREAD:+_vt}${SWITCHUS:+_sw$SWITCHUS}                               # OV2's fixes
[[ -n "${TAGSUF:-}" && "$TAG" == *"$TAGSUF"_* ]] && TAG=${TAG/$TAGSUF/}$TAGSUF            # the suffix stays last
TAG=${TAG}${CBTAG:-}
[[ -n "${TAGSUF:-}" && "$TAG" == *"$TAGSUF"_* ]] && TAG=${TAG/$TAGSUF/}$TAGSUF
LOG=$OUT/${TAG}_server.log
TRACE_ENV=""; [ -n "${TRACE:-}" ] && { mkdir -p $OUT/trace_${TAG}; TRACE_ENV="FLUX_DECODE_TRACE=$OUT/trace_${TAG}/trace"; }
[ -n "${LAYERS:-}" ] && TRACE_ENV="$TRACE_ENV FLUX_TRACE_LAYERS=1"
[ -n "${EGTP:-}" ] && TRACE_ENV="$TRACE_ENV FLUX_TRACE_EGTP=1"     # ov10: entropy-weighted means too (dev_note 48)
[ -n "${MASKLOG:-}" ] && TRACE_ENV="$TRACE_ENV FLUX_MASK_VECTOR_LOG=$OUT/${TAG}_maskvec.jsonl"
[ -n "${STEPPROF:-}" ] && TRACE_ENV="$TRACE_ENV FLUX_STEP_PROFILE=$OUT/${TAG}_stepprof"
# PROFNAME=<name>: torch.profiler window (metrics/torch_profile.py) written to $OUT/<name>* (a lane entry cannot carry
# $OUT itself: lanes4 passes it unexpanded); FLUX_TORCH_PROFILE_SKIP / _PLANS / _MIN_STATES pass through as they are
[ -n "${PROFNAME:-}" ] && TRACE_ENV="$TRACE_ENV FLUX_TORCH_PROFILE=$OUT/$PROFNAME"
# OV1 (dev_guide 10.190): the overhead's timers and its ablations
[ -n "${OVHT:-}" ] && TRACE_ENV="$TRACE_ENV FLUX_OVERHEAD_TIMING=1"
[ -n "${GILSWITCH:-}" ] && TRACE_ENV="$TRACE_ENV FLUX_GIL_SWITCH_US=$GILSWITCH"
[ -n "${FORCEMASK:-}" ] && TRACE_ENV="$TRACE_ENV FLUX_FORCE_MASK_VECTOR_LAYER=$FORCEMASK"
PLOG=""; [ -n "${POLICY:-}" ] && [ -z "${NOPOLICYLOG:-}" ] && PLOG=$OUT/${TAG}_policy.jsonl   # NOPOLICYLOG: none
SEEDARG=${SEEDREQ:+--request-seeds}
TOKARG=${MAXTOK:+--max-tokens $MAXTOK}
CLIENT="python $SRC/tools/sched/online_client.py --port $PORT --data ${EVAL_DATA:-$FS/data/eval_all.jsonl} $SEEDARG $TOKARG"
CAPLIM=${CAP_N:-1000}
if [ -n "${AGENTIC:-}" ]; then      # ov7: the agent workload, sessions of an agentic trace, rounds back to back
  CLIENT="python $SRC/tools/sched/online_client.py --port $PORT --agentic $AGENTIC --tokenizer ${TOKENIZER:-inclusionAI/LLaDA2.2-mini} $TOKARG ${TOOLTIMES:+--tool-times $TOOLTIMES} ${SESSIONFIELDS:+--session-fields} ${TOOLNAMES:+--tool-names $TOOLNAMES}"
  CAPLIM=${CAP_SESSIONS:-64}
fi
PROBE_PY=""
if [ -n "${PROBE:-}" ]; then
  TRACE_ENV="$TRACE_ENV FLUX_PROBE_OUT=$OUT/${TAG}_probe.json FLUX_PROBE_PERIOD_S=5 PYTHONPATH=$FS/m8/gate:${PYTHONPATH:-}"
  PROBE_PY="import numerics_probe; numerics_probe.install('$PROBE'); "
fi
env $TRACE_ENV ${MOEDIR:+SGLANG_MOE_CONFIG_DIR=$MOEDIR} OPENBLAS_NUM_THREADS=1 FLUX_PLAN_TIMING=${PROFILE:+$OUT/${TAG}_timing.jsonl} FLUX_POLICY_LOG=$PLOG setsid python -c "${PROBE_PY}import sys; from fluxserve.cli.app import main; sys.argv[0]='fluxserve'; main()" launch \
  $MODEL_ARGS --host 127.0.0.1 --port $PORT --tp-size 1 --dp-size 1 --ep-size 1 $POLICY_ARGS ${STATS:+--collect-block-stats} > $LOG 2>&1 &
PID=$!; T0=$SECONDS; READY=0
while (( SECONDS - T0 < 2700 )); do
  curl -sf -o /dev/null http://127.0.0.1:$PORT/health && { READY=1; break; }
  kill -0 $PID 2>/dev/null || break; sleep 5
done
echo "=== $TAG ready=$READY after $((SECONDS - T0))s"
[ -n "${PROBE:-}" ] && (( READY )) && { touch $OUT/${TAG}_probe.json.reset; sleep 7; }   # the warm-up forwards do not count
if (( READY )); then
  python $SRC/tools/sched/calib_client.py $SEEDARG --data $FS/data/warmup.jsonl --port $PORT --concurrency 32 --out $OUT/${TAG}_warmup.jsonl | tail -n 1
  [ -n "${CALIB:-}" ] && { echo "=== calibration $CALIB $(date +%T)"; python $SRC/tools/sched/calib_client.py $SEEDARG $TOKARG --data $CALIB --port $PORT --concurrency ${CALIB_CONC:-32} ${LIMIT:+--limit $LIMIT} --out $OUT/${TAG}_results.jsonl | tail -n 1; curl -s http://127.0.0.1:$PORT/metrics > $OUT/${TAG}_metrics.json; }
  for i in $(seq 1 ${SEQ_REPEAT:-1}); do   # requests one at a time: deterministic decoding, outputs can be compared
    [ -n "${SEQ:-}" ] && { echo "=== sequential $i $(date +%T)"; python $SRC/tools/sched/calib_client.py $SEEDARG $TOKARG --data $FS/data/qtest_mix.jsonl --port $PORT --concurrency 1 --limit $SEQ --out $OUT/${TAG}_seq$i.jsonl | tail -n 1; }
  done
  [ -n "${CONC:-}" ] && { echo "=== concurrency 32 $(date +%T)"; python $SRC/tools/sched/calib_client.py $SEEDARG $TOKARG --data $FS/data/qtest_conc.jsonl --port $PORT --concurrency 32 --limit $CONC --out $OUT/${TAG}_conc.jsonl | tail -n 1; curl -s http://127.0.0.1:$PORT/metrics > $OUT/${TAG}_conc_metrics.json; }
  if [ -z "${NOCAP:-}" ]; then
    echo "=== capacity $(date +%T)"
    timeout ${CAP_TIMEOUT:-0} $CLIENT --rate inf --limit $CAPLIM --seed 1 --out $OUT/${TAG}_cap.jsonl | tail -n 1 | tee $OUT/${TAG}_cap.summary
    MEASURED=$(python -c "import json,sys; print(json.loads(open(sys.argv[1]).read().split('ONLINE SUMMARY ',1)[1])['throughput_rps'])" $OUT/${TAG}_cap.summary)
    echo "=== capacity $MEASURED req/s"
  fi
  for S in ${SCENS:-}; do              # arrival schedules $ARRDIR/<S>.npy
    echo "=== scenario $S $(date +%T)"
    timeout ${SCEN_TIMEOUT:-0} $CLIENT --arrivals ${ARRDIR:-$FS/m4/arrivals/$MODEL}/$S.npy --seed ${SEEDS:-0} --out $OUT/${TAG}_$S.jsonl | tail -n 1 | tee $OUT/${TAG}_$S.summary
    curl -s http://127.0.0.1:$PORT/metrics > $OUT/${TAG}_${S}_metrics.json
  done
else
  tail -n 60 $LOG
fi
curl -s http://127.0.0.1:$PORT/metrics > $OUT/${TAG}_final_metrics.json
kill -TERM -$PID 2>/dev/null; wait $PID 2>/dev/null
grep -iE "Traceback|RuntimeError|out of memory|ReqPoolAllocator" $LOG | tail -n 5
[ -n "${TRACE:-}" ] && echo "=== $TAG trace lines: $(cat $OUT/trace_${TAG}/*.jsonl 2>/dev/null | wc -l)"
echo "=== $TAG done $(date +%T)"
