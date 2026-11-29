# Dev Guide findings 10.200–10.244 (2026-10-29 to 2026-10-31) and the old open-questions table

Moved out of `dev_guide.md` on 2026-11-01 when the documents were tidied (user: "我觉得你真的该清理并整理各个doc了"). Numbers unchanged; cite them as before.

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


## The open-questions table as it stood on 2026-11-01 (superseded: open items are in `status.md` §0.3)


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
