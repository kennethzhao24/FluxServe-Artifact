# Diffusion-Gemma's main experiments on one RTX PRO 6000

The compared algorithms of the main experiments on Diffusion-Gemma 26B-A4B (`google/diffusiongemma-26B-A4B-it`), one
RTX PRO 6000 (SM120) a server, on the chat, reasoning and mixed workloads, run on HiPerGator from this checkout; and
(Section 5) the same algorithms on two and four B200s as a data-parallel deployment, and (Section 6) on
Nemotron-Labs-Diffusion-14B on one and two B200s. The LLaDA models' counterpart is `experiments/llada/README.md`.

## 1. Files

| file | what it is |
|---|---|
| `experiments/vllm/configs/flux_gemma.sh` | one Diffusion-Gemma server: the main experiments' engine and one algorithm (`ARM`); `DRY=1` prints the command line |
| `experiments/gemma/arm.sbatch` | one algorithm on one workload: one server that serves the cell's schedules in sequence |
| `experiments/gemma/schedules.py` | a cell's schedules from its C (the main experiments' files, byte for byte at their C) |
| `experiments/gemma/calib_trace.sbatch`, `build_c854.py` | FS's profiles of the 854 calibration prompts: the traces, then the join of the 240 new ones to the 614's |
| `experiments/gemma/build_lo_table.py` | the Length-Oracle's table, from the FCFS arms' outputs |
| `experiments/gemma/read_cell.py` | the reader: latency, SLO attainment and ratios per schedule and arm |
| `experiments/gemma/sglang/sglang_gemma.sh` | the SGLang baseline's server |
| `experiments/vllm/capacity.sbatch` `CAP=gemmartx` | C, δ and the two costs of this engine on one workload |

## 2. The engine

Every algorithm runs FS's engine (`flux_gemma.sh`): FP8 KV (`--kv-cache-dtype fp8_e4m3`), the full layers on E4M3
products (`--gemma-full-attention-fp8`), the fp8 attention kernel chosen per forward (`--fp8-attention-kernel auto`),
NVFP4 W4A4 experts on FlashInfer's CUTLASS MoE, `--fused-ops all`, the fused sampler and top-64 self-conditioning,
B_f = 32 rows, canvases (blocks, pages) of 256, a pool of 1,088 pages with recompute preemption, a window of 32,768,
a plan's 8,192 tokens, decode graphs at 1, 2, 4, 8, 16 and 32 rows, `--gpu-memory-utilization 0.8`. Requests carry
their own seed, a cap of 2,048 output tokens, and do not think. The fused commit is off.

| `ARM` | algorithm | R | plan | request policy |
|---|---|---|---|---|
| `fs` | FS (ours) | 128 | 2 forwards, decode with prefill | srpt with the 854's profiles (`profile_gemma_c2k_fi8_c854[_mask].npz`), `--policy-blend`, δ, the prefill and context costs, row contention 0.9,5, retraction by priority |
| `oracle` | the Oracle (FS's upper bound, not a baseline) | 128 | FS's | `--request-policy oracle` with the true forwards a block (`experiments/m5/oracle/oracle_gemma_w3.json`) and FS's costs |
| `cap` | the capacity reference and the light run | 128 | FS's | none (FCFS) |
| `fcfs` | FCFS | 32 | 1 forward, prefill first | none |
| `dws` | DWS, as published | 32 | block-synchronous: a plan runs every row's block to its end | ranked once at admission by its trained predictor (`experiments/m8/dws/gemma_c2k_fi8_w3s`, the 614's profile), aging 0.1 / 30 s |
| `lo` | the Length-Oracle | 32 | 1 forward, prefill first | ranked once by the true output length (`experiments/m8/lo/gemma_w3`), with the 854's profile |
| `mlfq` | MLFQ | 128 | 1 forward, prefill first | queue levels by attained service, rows change at block boundaries only |
| `sglang` | SGLang (external engine) | — | its own | SGLang 0.5.22 + PR #48943, BF16, at most 16 running requests |

No baseline has FS's two ideas: the load-aware estimate refreshed inside a request, and preemption inside a block.

## 3. The steps

1. **Capacity per workload** (C, δ, a,b, B on this engine): `CAP=gemmartx CAP_WORKLOAD=<w> CAP_DATA=experiments/data/<w>/<w>_eval.jsonl CAP_SEED=1 sbatch --partition=hpg-rtx6000 --gres=gpu:1 experiments/vllm/capacity.sbatch`.
2. **Schedules**: `python experiments/gemma/schedules.py --capacity <C> --out experiments/gemma/inputs/<w>` (`--light` on mixed for the SLO's light run).
3. **FS's profiles of the 854**: `sbatch experiments/gemma/calib_trace.sbatch`, then `python experiments/gemma/build_c854.py --run <its output> --model <snapshot>`.
4. **Arms**: `ARM=<arm> WORKLOAD=<w> SCHED=experiments/gemma/inputs/<w> [BOOSTMS=… PREFILLCOST=… CTXCOST=…] sbatch experiments/gemma/arm.sbatch`, one job an arm, each on its own GPU.
5. **The Length-Oracle** after the FCFS arms: `python experiments/gemma/build_lo_table.py --fcfs <the three FCFS dirs>`, then `ARM=lo`.
6. **Read**: `python experiments/gemma/read_cell.py <w> <arm dirs>`.

Submit every job from a frozen copy of the tree (`experiments/vllm/ReadMe.md` §2.3). On HiPerGator the venv's
`flash_attn.cute` is the B200 fork, so `FLUX_KERNEL_PATH` (default `~/osdi_sys/FluxServe-research/flux-kernel/python`)
puts the SM120 build of flux-kernel and its vendored FA4 first (`experiments/gemma/common.sh`).

## 4. The runs (HiPerGator, 2026-11-20)

| arm | jobs (`experiments/gemma/outputs/<w>_<arm>_<job>` in the frozen copy) |
|---|---|
| sglang, fcfs, mlfq, fs, oracle, the light run | `fluxserve_snapshots/gemma_rtx_arms_20261120` (52097643–61; mixed's FS is 52097926) |
| lo | `fluxserve_snapshots/gemma_rtx_lo_20261120` (52101478, 52103214, 52104934) |
| dws (block-synchronous) | `fluxserve_snapshots/gemma_rtx_dwsbs_20261120` (52122147–49, submitted as `ARM=dwsbs`; `read_cell.py` reads them as `dws`) |

The DWS runs of `gemma_rtx_arms_20261120` (52097649–51) had one forward a plan, not DWS as published, and are not
read. The SLO's reference is the light run's median latency a block, 0.2418 s (`--slo-ref 0.241825`).

## 5. Data-parallel B200s (2026-11-21)

The compared algorithms on G = 2 and 4 B200s, one server a GPU, behind one front (user, 2026-11-21: "可以，开始做吧，记得
算法我们是854，然后dws是block level": FS and the Length-Oracle read the 854's profiles, DWS is block-synchronous).
Results: `develop_doc/dev_note.md` §62.5 (the first configuration) and §62.10 (the final one, below).

| file | what it is |
|---|---|
| `experiments/vllm/configs/flux_gemma_b200.sh` | one Diffusion-Gemma server on a B200 with one algorithm (`ARM`, the arms of Section 2 on the B200 engine: W4A4 experts on the CUTLASS MoE, BF16 KV, FA4 sliding and FA4 MLA full layers, mixed graphs, the fused commit except for DWS) |
| `experiments/vllm/dp_router.py` | the front: each request to the server with the fewest in flight; with `--migrate` it moves requests between servers by their token state (free rows first, then, with `--move-preempt`, a waiting request into a full server whose worst row-holder it outranks by `--preempt-margin`, 20%) |
| `experiments/gemma/dp_arm.sbatch` | one algorithm on one workload and one deployment: G servers and the front, the cell's schedules in sequence; `fs` and `oracle` move requests, `fsnm` is FS without moves, `sglang` is SGLang's DP servers behind `dp_proxy.py`; `ARM=cap` with `SCENS=burst_mixed,light,burst_chat,burst_reasoning` measures the deployment's own C and SLO reference |
| `experiments/gemma/b200_inputs.py` | the cells' inputs from the capacity runs: each server's δ and costs from one B200, each deployment's C and SLO reference, and the schedules (`inputs_b200/dp<G>/<w>`, 1,200 G requests, at most 4,000) |
| `experiments/gemma/submit_dp_arms.sh` | one job an arm, workload and deployment (`DRY=1`, `ONLY=`, `ARMS=`, `LOTABLE_DIR=` for `lo`) |
| `experiments/gemma/read_cell.py` `--light <light.jsonl>` `--full-block <s>` | the reader, with the deployment's light run as the SLO reference, the paper's SLO (`slo_fb`: latency per block within 5 x the time of a block at a full batch) and the front's moves per schedule |

Steps, each from a frozen copy of the tree:
1. **One B200's inputs per workload**: `CAP=gemmab200 CAP_WORKLOAD=<w> CAP_DATA=experiments/data/<w>/<w>_eval.jsonl CAP_SEED=1 sbatch --gres=gpu:b200:1 experiments/vllm/capacity.sbatch`.
2. **Each deployment's C and light run**: `ARM=cap WORKLOAD=mixed SCENS=burst_mixed,light,burst_chat,burst_reasoning sbatch --gres=gpu:b200:<G> experiments/gemma/dp_arm.sbatch`.
3. **Inputs and schedules**: `python experiments/gemma/b200_inputs.py --cap1 chat=<dir> reasoning=<dir> mixed=<dir> --capdp 2=<dir> 4=<dir>`.
4. **Arms**: `bash experiments/gemma/submit_dp_arms.sh` (FCFS first), then the Length-Oracle's tables from the FCFS arms, `python experiments/gemma/build_lo_table.py --fcfs <dp2 and dp4 FCFS dirs of w> --out experiments/m8/lo/gemma_b200/prior_table_length_<w>.json`, and `ARMS=lo LOTABLE_DIR=experiments/m8/lo/gemma_b200 bash experiments/gemma/submit_dp_arms.sh`.
5. **Read**: `python experiments/gemma/read_cell.py <w> experiments/gemma/outputs/dp<G>_<w>_* --light <the deployment's light.jsonl>` (name the job dirs: a smoke run's dir matches the glob too).

The runs: inputs in `fluxserve_snapshots/b200dp_inputs2_20261121` (capacity 52167804-06; deployments 52169430 DP 2 and 52169431 DP 4), arms in `fluxserve_snapshots/b200dp_arms_20261121` (`jobs.txt`: 52171634-75, SGLang 52173272-77, LO 52179060-65). C: DP 2 17.652 / 32.565 / 22.043 req/s, DP 4 34.156 / 64.282 / 43.081 (chat / reasoning / mixed); SLO reference 0.115 s a block on both.

**The final configuration** (`develop_doc/dev_note.md` §62.8-62.10; user, 2026-11-21: "SLO 达成率，Poisson 1.5 C（每块延迟不超过 5 倍满 batch 的每块时间）……我的想法就是除了fs，其他的graph都用2的幂次").
- **Graphs.** FCFS, DWS, LO and MLFQ capture decode graphs at 1, 2, 4, 8, 16 and 32 rows: the engine's default, as their published systems run. FS, its Oracle and `cap` capture them at every row count up to 32, which is FS's engine optimization. `flux_gemma_b200.sh` sets the graphs per arm, and `GRAPHBS=` overrides them.
- **FS.** R = 256, with batched prefills (`--prefill-batch 16 --prefill-batch-wait-ms 1000`) and the B200 profiles (`flux-scheduler/profiles/profile_gemma_b200_c854[_mask].npz`). The row contention w stays.
- **The Oracle.** The same as FS, with the B200 table (`experiments/m5/oracle/oracle_gemma_b200.json`).
- **MLFQ.** At FS's R, so 256.
- **FCFS, DWS and LO.** At R = B_f = 32. DWS keeps the RTX PRO 6000's 614 table and LO the 854 profile; the LO tables are in `experiments/m8/lo/gemma_b200`.
- **Inputs.** `experiments/gemma/inputs_b200` holds the inputs and schedules.

From a frozen copy of the tree:

```bash
ARMS="fcfs dws" bash experiments/gemma/submit_dp_arms.sh
ARMS=lo LOTABLE_DIR=experiments/m8/lo/gemma_b200 bash experiments/gemma/submit_dp_arms.sh
R=256 ARMS=mlfq bash experiments/gemma/submit_dp_arms.sh
P=$PWD/flux-scheduler/profiles
PROFILE=$P/profile_gemma_b200_c854.npz MASKPROFILE=$P/profile_gemma_b200_c854_mask.npz \
  ORACLEPROFILE=$P/profile_gemma_b200_c854.npz ORACLETABLE=$PWD/experiments/m5/oracle/oracle_gemma_b200.json \
  R=256 PBATCH=16 PBATCHMS=1000 PLANFW=4 PLANPREFILL=8 PLANPREFILLMAX=8 LOOKAHEAD=4 MIGRATE=0 ARMS="fs oracle" \
  bash experiments/gemma/submit_dp_arms.sh
python experiments/gemma/read_cell.py <w> <the cell's job dirs> --light <the deployment's light.jsonl> --full-block 1.188
```

- **Setting `PROFILE`.** Set it on the FS and Oracle line only: `lo` reads it too.
- **FS's plans, the fused rule** (2026-11-24; user: "那就用这个融合规则吧"). Plans of 4 forwards, and of 8 when the plan admits fewer than 8 requests (`PLANFW=4 PLANPREFILL=8 PLANPREFILLMAX=8 LOOKAHEAD=4`, `--decode-plan-prefill-max`). A small admission means admissions are piecemeal, whether because the resident places are full (the queued rule's case) or because arrivals are sparse; a large one is already a batch. On B200s the rule without the limit (the next item) ran like T 8 and lost 3-5% at 1.5 C on Diffusion-Gemma (jobs 52625067, 52625070, 52625075), while the queued rule matched T 4 there; the paired test of the fused rule is `DT=f48`.
- **FS's plans, from 2026-11-24** (user: "FS 的正式设置也弄成这个，TP/EP/DP的重跑也用这个"). FS and its Oracle run plans of 4 forwards, and of 8 when the plan admits requests, that is, when its operation holds prefill rows (`PLANFW=4 PLANPREFILL=8 LOOKAHEAD=4`, `--decode-plan-forwards-prefill`), without moves (`MIGRATE=0`). The rule reads the plan's own operation, so it is the same on every rank under tensor parallelism. It replaces the rule of 2026-11-23 below (8 while requests wait for a resident place, `PLANQUEUED=8`), with which the FS and Oracle runs of `dev_note.md` §68.3 were made; the paired test of the two is `DT=p48` (`experiments/gemma/submit_pairs.sh`, jobs 52625067, 52625070 and 52625075).
- **FS's plans, from 2026-11-23** (`develop_doc/dev_note.md` §67.5, §68; user: "FS 的 plan 长度……改成"T=4，有请求排队时 8"……关掉迁移"). FS and its Oracle run plans of 4 forwards, and 8 while more requests are live than R (`PLANFW=4 PLANQUEUED=8 LOOKAHEAD=4`), without moves (`MIGRATE=0`). The runs of 2026-11-21 above used plans of 2 with the moves on.
- **The SLO.** 1.188 s is the time of a block at a full batch on the B200 engine (13.33 forwards a block × 89.1 ms a 32-row forward), so the SLO allows 5.94 s a block.
- **Check the servers' balance first.** Before reading a cell, check that its servers served about as many requests each: the front's `served` counts in `dp_stats.jsonl`. A slow GPU or host gets fewer requests and slows the whole cell. On 2026-11-21, node c0900a-s25 got 18-28% fewer, while every other run stayed within 5.2%.
- **Excluding a node.** Use `sbatch -x <node>`, or `scontrol update JobId=<id> ExcNodeList=<node>` while the job is pending. HiPerGator's sbatch ignores `SBATCH_EXCLUDE`.

**The final runs.** Snapshot `fluxserve_snapshots/b200base_20261121`; in its `jobs.txt`, the last job of each name counts.
- fcfs, dws and lo: 52253516-51.
- mlfq: 52255325-30.
- fs and oracle: 52255485-96.
- Five DP 2 runs again off c0900a-s25: 52273328-32.
- SGLang: from `b200dp_arms_20261121` (52173272-77).

## 6. Nemotron-Labs-Diffusion-14B on one and two B200s (2026-11-21/22)

The same comparison on Nemotron-Labs-Diffusion-14B (`nvidia/Nemotron-Labs-Diffusion-14B`), on one B200 and on two as a data-parallel deployment (DP 2). The user chose this setup on 2026-11-21: "然后把nemotron的也跑了", then "14B（B200 默认）" and "1 卡 + DP2". Results: `develop_doc/dev_note.md` §64 and `develop_doc/result.md` (Nemotron-Labs-Diffusion-14B, "B200 on HiPerGator: the compared algorithms on one and two GPUs").

| file | what it is |
|---|---|
| `experiments/vllm/configs/flux_nemotron_b200.sh` | one Nemotron-14B server on a B200 with one algorithm (`ARM`: cap, fcfs, dws, lo, mlfq, fs, oracle). The engine is the B200 default: diffusion mode, threshold 0.9, blocks of 32, FP8 KV on FA4, B_f 64. Decode graphs are captured at every row count for fs, oracle and cap, and at powers of two for the baselines |
| `experiments/gemma/trace_b200.sbatch` `MODEL=nemotron` | the traces of the 854 calibration prompts (eager, for the mask vectors) and of the chat and reasoning evaluation pools (for the Oracle's table) |
| `experiments/gemma/build_nemotron_b200.py` | builds, from the traces: FS's profiles (`profile_nemotron14_b200_c854[_mask].npz`), the 614 as `profile_nemotron14_b200[_mask].npz`, and the Oracle's table (`oracle_nemotron14_b200.json`). A CPU job |
| `experiments/vllm/capacity.sbatch` `CAP=nemob200` | C, δ and the two costs on one B200 |
| `experiments/gemma/b200_inputs.py` `--model nemotron --dp1` | the inputs and schedules (`inputs_b200_nemotron/dp1` and `dp2`) |
| `experiments/gemma/dp_arm.sbatch`, `submit_dp_arms.sh` (both with `MODEL=nemotron`) | the arms, as in Section 5: deployments 1 and 2, jobs named `n<G>-<w>-<arm>` |
| `experiments/gemma/sglang_b200/sglang_gemma_b200.sh` `MODEL=nemotron` | SGLang's server (`NemotronFastDiffuser`, FlashInfer) |
| `experiments/gemma/slo_by_length.py` | the SLO misses and mean latency per range of output blocks, per arm of one schedule (`--full-block 0.859 --block-tokens 32`) |

Steps, each from a frozen copy of the tree:
1. **Traces**, one B200 each:
   - `MODEL=nemotron MODE=calib sbatch experiments/gemma/trace_b200.sbatch`;
   - the same with `MODE=eval WORKLOAD=chat`, and with `MODE=eval WORKLOAD=reasoning`.
2. **One B200's inputs per workload**: `CAP=nemob200 CAP_WORKLOAD=<w> CAP_DATA=experiments/data/<w>/<w>_eval.jsonl CAP_SEED=1 sbatch --gres=gpu:b200:1 experiments/vllm/capacity.sbatch`.
3. **DP 2's C and light run**: `MODEL=nemotron ARM=cap WORKLOAD=mixed SCENS=burst_mixed,light,burst_chat,burst_reasoning sbatch --gres=gpu:b200:2 experiments/gemma/dp_arm.sbatch`.
4. **Profiles and the Oracle's table**, on a CPU node: `python experiments/gemma/build_nemotron_b200.py --calib <trace_b200_nemotron_calib_<job>> --eval chat=<trace_b200_nemotron_eval_chat_<job>> reasoning=<trace_b200_nemotron_eval_reasoning_<job>>`.
   - Set `REPO_ROOT` and source `experiments/vllm/flux_env.sh` first.
   - The mask layer is `layer_sweep.py`'s best (19 on 2026-11-21) unless `--layer` is given.
5. **Inputs and schedules**: `python experiments/gemma/b200_inputs.py --model nemotron --dp1 --cap1 chat=<dir> reasoning=<dir> mixed=<dir> --capdp 2=<dir> --out experiments/gemma/inputs_b200_nemotron`.
6. **Arms, then read**:

```bash
export MODEL=nemotron SCEN_TIMEOUT=3600              # BurstGPT W2 on one GPU spans 2,515 s
DP_LIST=1 LIMIT=04:00:00 SGLIMIT=06:00:00 ARMS="fcfs sglang mlfq" bash experiments/gemma/submit_dp_arms.sh
DP_LIST=2 LIMIT=03:00:00 SGLIMIT=05:00:00 ARMS="fcfs sglang mlfq" bash experiments/gemma/submit_dp_arms.sh
FSPLAN="PLANFW=4 PLANPREFILL=8 PLANPREFILLMAX=8 LOOKAHEAD=4"   # FS's plans from 2026-11-24 (Section 5); the runs below used plans of 2
env $FSPLAN PBATCH=16 PBATCHMS=1000 DP_LIST=1 LIMIT=04:00:00 ARMS="fs oracle" bash experiments/gemma/submit_dp_arms.sh
env $FSPLAN PBATCH=16 PBATCHMS=1000 DP_LIST=2 LIMIT=03:00:00 ARMS="fs oracle" bash experiments/gemma/submit_dp_arms.sh
# after the FCFS runs: one LO table a workload, from that workload's dp1 and dp2 FCFS dirs
python experiments/gemma/build_lo_table.py --fcfs <dp1 and dp2 FCFS dirs of w> \
  --oracle experiments/m5/oracle/oracle_nemotron14_b200.json \
  --profile flux-scheduler/profiles/profile_nemotron14_b200_c854.npz --block-tokens 32 --name nemotron14_b200 \
  --out experiments/m8/lo/nemotron14_b200/prior_table_length_<w>.json
DP_LIST=1 LIMIT=04:00:00 ARMS=lo LOTABLE_DIR=experiments/m8/lo/nemotron14_b200 bash experiments/gemma/submit_dp_arms.sh
DP_LIST=2 LIMIT=03:00:00 ARMS=lo LOTABLE_DIR=experiments/m8/lo/nemotron14_b200 bash experiments/gemma/submit_dp_arms.sh
# after DWS's table (below); block-synchronous, its jobs took 1:06-2:42 on 2026-11-22
DP_LIST="1 2" LIMIT=05:00:00 ARMS=dws bash experiments/gemma/submit_dp_arms.sh
python experiments/gemma/read_cell.py <w> <the cell's job dirs> --light <DP 2 cap run's light.jsonl> \
  --full-block 0.859 --block-tokens 32
```

- **R.** The config's defaults: 1,024 for fs, oracle, mlfq and cap, and B_f = 64 for fcfs, lo and dws. Leave `R` unset.
- **The SLO.** 0.859 s is the time of a block at a full batch: 18.64 forwards a block on the mixed pool × 46.08 ms, the median 64-row decode forward. So the SLO allows 4.29 s a 32-token block. `--block-tokens 32` makes the reader count blocks of 32.
- **No moves.** Nemotron's servers refuse cross-GPU moves, which need Diffusion-Gemma's runner (the 2026-11-22 runs got HTTP 409 for every one). So dp_arm.sbatch leaves `MIGRATE` off for MODEL=nemotron, and `fsnm` is the same as `fs` here.
- **DWS.** `ARM=dws` reads `experiments/m8/dws/nemotron14_b200_w3s/prior_table_dws_surface.json`, built by `experiments/m8/dws2/dws_surface.py nemotron14_b200` (DWS's surface predictor as its paper describes it, from the private branch `dws_training`, commit 1055de2, with the entry `nemotron14_b200` added: the 614 of `profile_nemotron14_b200.npz`, a cap of 2,048 tokens). It runs on the CPU from a root holding Stampede3's layout (`FLUX_EXP_ROOT`):
  - `m8/dws2/minilm_l12`: the encoder `sentence-transformers/all-MiniLM-L12-v2`;
  - `m5/profiles/profile_nemotron14_b200.npz` and `m5/oracle/oracle_nemotron14_b200.json` (the latter for its report only);
  - `data/chat/chat_eval.jsonl`, `data/reasoning/reasoning_eval.jsonl`, and `data/calib_all.jsonl` = `data/chat/chat_calib.jsonl` + `data/reasoning/reasoning_calib.jsonl` (the 854);
  - `m8/w4/in/<workload>_nemotron14_b200/`: the costs FS's B200 runs use (`SOURCE.txt` there).

  It trains three times (all 614, then each half for the other half's calibration entries, which the launch requires): about 2 minutes an encoder epoch on 32 cores, 1 h 51 min in all (job 52356165, 32 CPUs, a 10 h limit; a first try with 16 CPUs and 4 h, 52355282, was stopped as too slow).
  ```bash
  R=<root>; FLUX_EXP_ROOT=$R python $R/m8/dws2/dws_surface.py nemotron14_b200 --threads 32   # --dry: the inputs only
  cp -r $R/m8/dws/nemotron14_b200_w3s experiments/m8/dws/
  ```
- **Check the servers' balance** as in Section 5, and keep the jobs off node c0900a-s25.

**The runs.** Snapshot `fluxserve_snapshots/b200nemo_dp_20261121`; in its `jobs.txt`, the last job of each name counts. DWS ran from `fluxserve_snapshots/b200nemo_dws_20261122`.

| what | jobs |
|---|---|
| traces | 52288360-62 |
| capacity | 52288363-65 |
| DP 2 cap | 52288366 |
| profiles | 52291788 |
| FCFS and SGLang | 52291830-41 |
| FS and the Oracle | 52291855-66 |
| MLFQ | 52291867-72 |
| LO | 52307359-64 |
| DWS's table (CPU) | 52356165 |
| DWS | 52369762-67 |

The resulting C, one B200 and DP 2:

| C (req/s) | chat | reasoning | mixed |
|---|---|---|---|
| one B200 | 3.078 | 5.68 | 3.811 |
| DP 2 | 6.109 | 11.26 | 7.762 |

## 7. Where the time goes, the plan length T, and FS's estimates offline (2026-11-22)

`develop_doc/dev_note.md` Sections 65 and 66 hold the results.

| file | what it does |
|---|---|
| `experiments/gemma/diag_seq.sbatch` | several configurations one after another on one B200, through `dp_arm.sbatch` with one server and no moves, so that their differences are not the nodes'. `RUNS="name|VAR=v ...;name|..."`; `NOPLOG=1` turns the policy log off; `TIMING=1` writes `FLUX_PLAN_TIMING` with `FLUX_OVERHEAD_TIMING` per run to `diag_seq_<job>/timing_<name>.jsonl` |
| `experiments/gemma/dp_arm.sbatch` | the scenario `seq_<n>`: n requests of the pool one at a time (the first n of the schedules' permutation). Every schedule's start and end go to `<OUT>/scen_marks.jsonl` on the node's monotonic clock, the clock of the plan timing's `t` |
| `experiments/vllm/configs/flux_{gemma,nemotron}_b200.sh` | `PLANFW`: FS's, the Oracle's and cap's forwards a plan (T, default 2); `LOOKAHEAD` (default max(2, T)). The baselines keep theirs |
| `experiments/gemma/perf_read.py` | the reader of a `TIMING=1` job. For each run and scenario, the clients' latency and SLO attainment, and the wall time per forward and per plan split into the model's forward on the GPU, the rest of the plan, and the time between plans (next_plan, the native scheduler's update, the engine loop). It lists apart the work overlapped with the GPU (the policy's deferred updates, arrivals). For `seq_<n>`, it gives the same per request |
| `experiments/gemma/fs_estimate_check.py` | FS's three estimation stages replayed out of fold on its profiles (CPU). It reports the estimates against the truth by output length and the order errors against fresh requests. `--out` keeps every state for `sched_sim.py` |
| `experiments/gemma/sched_sim.py` | a plan-level simulator of the B200 engine, on the replay's population and estimates. Its keys are FS, SRPT-Bounce, Gittins, the Oracle, earliest deadline, least slack and feasible first, on FS's estimates or the true lengths. Its numbers are estimates |

```bash
# the perf breakdown and the T sweep, Nemotron-14B on one B200 (chat): T = 2, 1, 4, 2 on one GPU
S=<snapshot>; cd $S
env MODEL=nemotron WORKLOAD=chat SCHED=experiments/gemma/inputs_b200_nemotron/dp1/chat TIMING=1 NOPLOG=1 \
    ARM=fs BOOSTMS=0.766 PREFILLCOST=0.020503,0.000636 CTXCOST=0.03114 PBATCH=16 PBATCHMS=1000 \
    RUNS="t2a|PLANFW=2 SCENS=seq_50,pois_L0.9cW,pois_L1.5cW;t1|PLANFW=1 SCENS=seq_50,pois_L0.9cW,pois_L1.5cW;t4|PLANFW=4 SCENS=seq_50,pois_L0.9cW,pois_L1.5cW;t2b|PLANFW=2 SCENS=seq_50,pois_L0.9cW,pois_L1.5cW" \
    sbatch --job-name=perf-nemo-T --time=02:15:00 experiments/gemma/diag_seq.sbatch
python experiments/gemma/perf_read.py experiments/gemma/outputs/diag_seq_<job> --full-block 0.859 --block-tokens 32
# Diffusion-Gemma: MODEL=gemma, SCHED=experiments/gemma/inputs_b200/dp1/chat, ARM=fs R=256 PBATCH=16 PBATCHMS=1000
# PROFILE/MASKPROFILE=profile_gemma_b200_c854[_mask].npz BOOSTMS=2.774 PREFILLCOST=0.008026,0.000105 CTXCOST=0.04959;
# read with --full-block 1.188 --block-tokens 256

# FS's estimates offline, and other keys in the simulator (CPU)
python experiments/gemma/fs_estimate_check.py --profile flux-scheduler/profiles/profile_nemotron14_b200_c854.npz \
    --mask-profile flux-scheduler/profiles/profile_nemotron14_b200_c854_mask.npz --block-tokens 32 \
    --context-cost 0.03114 --step-ms 0.766 --out fs_est.json                  # 7 minutes on 4 cores
echo '{"fwd_a": 4.88, "fwd_b": 0.679, "plan_ms": 0.49, "prefill_a0": 7.4, "prefill_a": 0.0374, "prefill_b": 0}' > engine.json
python experiments/gemma/sched_sim.py --replay fs_est.json --profile flux-scheduler/profiles/profile_nemotron14_b200_c854.npz \
    --engine engine.json --loads 0.9 1.1 1.25 1.5 1.75 2.0 --seeds 5          # 1.5 minutes
```

The engine costs in `engine.json` are fitted from the plan timing of the Nemotron T = 2 run (job 52354022): wall time per forward against rows on its decode-only plans, the time between plans, and the extra time of plans with a prefill against their tokens.

## 8. Paired tests on the same servers: cross-GPU moves, and the plan length that follows the load (2026-11-22)

The design, the reading rules written before the jobs, and the results are in `develop_doc/dev_note.md` §67. The submit script is `experiments/gemma/submit_pairs.sh`, run from the root of a frozen copy of the tree; its header holds the rules.

**Cross-GPU moves, on and off on the same servers.**
- The front takes `POST /internal/moves {"migrate": 0|1, "move_preempt": 0|1, "dry": 0|1}` between two schedules.
- A schedule's suffix in `SCENS` sets it for one run, with the servers kept:
  - `<schedule>@m0<tag>`: moves off;
  - `@m1<tag>`: moves on;
  - `@m2<tag>`: moves planned and counted, but none made (the snapshots' cost alone).
  - A tag ending in `w` is a warm-up.

```bash
# one cell: FS of Section 62.10 on DP 2 chat, Poisson 1.5 C: a warm-up, then on off off on off on on off
SCENS=$(printf 'pois_L1.5cW@%s,' m1w m1a m0a m0b m1b m0c m1c m1d m0d); SCENS=${SCENS%,}
env MODEL=gemma ARM=fs WORKLOAD=chat SCHED=experiments/gemma/inputs_b200/dp2/chat R=256 PBATCH=16 PBATCHMS=1000 \
    PROFILE=$PWD/flux-scheduler/profiles/profile_gemma_b200_c854.npz \
    MASKPROFILE=$PWD/flux-scheduler/profiles/profile_gemma_b200_c854_mask.npz \
    BOOSTMS=2.774 PREFILLCOST=0.008026,0.000105 CTXCOST=0.04959 MIGRATE=1 SCENS="$SCENS" \
    sbatch --gres=gpu:b200:2 --cpus-per-task=16 --mem=56gb --time=02:30:00 --exclude=c0900a-s25 \
    experiments/gemma/dp_arm.sbatch
python experiments/gemma/pair_read.py experiments/gemma/outputs/dp2_chat_fs_<job> --full-block 1.188
python experiments/gemma/move_split.py experiments/gemma/outputs/dp2_chat_fs_<job> \
    experiments/gemma/outputs/<job name>-<job>.out     # the cost on the moved requests against everyone else's
```

**The plan length that follows the load** (FS's engine only, as its graphs are):
- `PLANIDLE=4`: four forwards a plan while its decode rows leave forward rows free (`--decode-plan-forwards-idle`).
- `PLANBUSY=1`: one forward while every row is taken and at least `PLANBUSYQ` requests wait outside the plan (default B_f; `--decode-plan-forwards-busy`, `--decode-plan-busy-queue`). Use it with `--tp-size 1`, as every server of a data-parallel deployment runs.
- `PLANQUEUED=8`: eight forwards a plan while more requests are live than R (`--max-num-seqs`), so that some wait for a resident place (`--decode-plan-forwards-queued`, before the two steps above; `--tp-size 1`). Each plan boundary then admits the few requests whose places freed, each admission an eager prefill; a longer plan admits them in fewer, larger prefills.
- `PLANFW` stays the length in between.
  - The three steps of 2026-11-22 are `PLANFW=2 PLANIDLE=4 PLANBUSY=1`.
  - The two steps "one with every row taken, four with free rows" are `PLANFW=1 PLANIDLE=4`.
  - Four forwards, and eight while requests wait for a place, are `PLANFW=4 PLANQUEUED=8` (`DT=q48`, 2026-11-23).
- `PLANPREFILL=8`: eight forwards in a plan that admits requests (`--decode-plan-forwards-prefill`; it needs decode with prefill and a value above `PLANFW`; after `PLANQUEUED`, before the two steps above). FS's setting from 2026-11-24 is `PLANFW=4 PLANPREFILL=8` (`DT=p48`).

```bash
DT=124 ONLY="dt124-gemma-a dt124-nemo" bash experiments/gemma/submit_pairs.sh   # t2 d124 d14 t4 t4 d14 d124 t2 on one B200
python experiments/gemma/perf_read.py experiments/gemma/outputs/diag_seq_<job> --full-block 1.188   # Nemotron: 0.859 --block-tokens 32
```

`perf_read.py` prints, for each run and scenario, the plans longer than T and the plans by their forwards.
