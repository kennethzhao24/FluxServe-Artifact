# LLaDA2.x-mini: the engine, the compared algorithms, the scheduler, and a B200

What LLaDA runs with in the main experiments, and how to run the same on another GPU. The repository's `README.md`
runs it step by step (Steps 1–9: the environment, a server, its check, the capacity run, the schedules, the compared
algorithms, their latency table); this file is the reference behind those steps. The plan it serves:

| model | workloads | GPU |
|---|---|---|
| LLaDA2.1-mini | chat, reasoning, mixed | RTX PRO 6000 (run), then a B200 |
| LLaDA2.2-mini | chat, reasoning, mixed, agent | RTX PRO 6000 (run, but for the agent workload), then a B200 |

LLaDA2.0-mini has the same support (`MODEL=llada20`) and ran on the RTX PRO 6000 too.

**What is measured and what is not.** Every number below is of one RTX PRO 6000 (SM120) at commit `472db54`. On a
B200 (SM100), LLaDA2.0-mini's `ARM=cap` engine has run (2026-11-25, `dfa1905`, in the SM100 image): GSM8K 0.9045
(BF16 0.9105), the same texts one request at a time, and the chat capacity C = 21.834 req/s, with the setup and every
number in `docs/guides/docker_sm100.md`; and `ARM=fs` on the chat workload at 0.9 and 1.5 C with FS's B200 plans
(Section 2). The other arms, LLaDA2.1 / 2.2 and the agent workload have not run on a B200; Section 5 starts with the checks a first B200 server needs. The agent workload has not run on `472db54` or later
(Section 6).

## 1. Files

| file | what it is |
|---|---|
| `configs/llada2.0-mini.yaml`, `llada2.1-mini.yaml`, `llada2.2-mini.yaml` | the engine every compared algorithm runs on, one file a model for both GPUs (`fluxserve launch --config`; Section 2) |
| `experiments/vllm/configs/flux_llada.sh` | one LLaDA server: the model's config file and one algorithm's plans and policy. `MODEL`, `ARM` (the algorithm), `WORKLOAD`, `AGENT`, `INPUTS`; `DRY=1` prints the command line |
| `experiments/vllm/measure_capacity.py`, `capacity.sbatch` | C, δ and the two costs of a model on a GPU, from one server (README Step 6; `experiments/vllm/ReadMe.md`, Section 5.4) |
| `experiments/llada/poisson_schedules.py` | a cell's Poisson schedules from its C (README Step 7) |
| `experiments/llada/run_arms.sh` | the compared algorithms on a cell's schedules, a server each (README Step 8) |
| `experiments/llada/read_arms.py` | their latencies, a table a schedule (README Step 9) |
| `experiments/data/{chat,reasoning,mixed}/` | the prompt pools (`experiments/data/README.md`) |
| `flux-scheduler/profiles/profile_<name>_c854[_mask].npz` | FS's profiles (854 calibration prompts) |
| `flux-scheduler/profiles/profile_<name>[_mask].npz` | the profiles of 614 of them: DWS's, the Length-Oracle's and the Oracle's `--policy-profile`, and FS's in the ablation |
| `experiments/m8/dws/<name>_w3s/prior_table_dws_surface.json` | DWS's table (its predictor's output per request) |
| `experiments/m8/lo/<name>/prior_table_length.json` | the Length-Oracle's table (the true output length per request) |
| `experiments/m5/oracle/oracle_<name>.json` | the Oracle's table (the true forwards per request) |
| `experiments/llada/sglang/sglang_llada.sh` | the SGLang baseline: one SGLang server for a LLaDA model, with its decoder's settings (`llada2x.yaml`) and the LLaDA2.0 / 2.1 chat template |
| `experiments/llada/compare_outputs.sh` | two checkouts' LLaDA servers against the same prompts: identical texts for a change that must not change outputs (Section 7) |
| `tools/sched/online_client.py` | the load client |

`<name>` is `llada21_b32s` (LLaDA2.1), `llada22_b32` (LLaDA2.2) or `llada20_b32` (LLaDA2.0).

## 2. The engine

Every compared algorithm runs on this engine, written down in `configs/<model>.yaml` (a `fluxserve launch` flag a
line, with a comment). `flux_llada.sh` starts `fluxserve launch --config configs/<model>.yaml` and adds one
algorithm's plans and request policy (Section 3); a flag given after the file replaces its value.
`MODEL=<model> ARM=<arm> DRY=1 FLUX_GPU=rtx6000 bash experiments/vllm/configs/flux_llada.sh` prints the command.

| | LLaDA2.0-mini | LLaDA2.1-mini | LLaDA2.2-mini |
|---|---|---|---|
| checkpoint | `inclusionAI/LLaDA2.0-mini` | `inclusionAI/LLaDA2.1-mini` | `inclusionAI/LLaDA2.2-mini` |
| decoding | `--parallel-decoding threshold --threshold 0.95` | its card's speed mode: `joint_threshold --threshold 0.5 --editing-threshold 0.0 --max-post-steps 16` | `levenshtein_joint --threshold 0.5 --editing-threshold 0.0 --steps 32 --max-post-steps 16 --max-steps-per-block 1000` |
| chat template | FluxServe's LLaDA renderer | the same | the checkpoint's own |
| fused decode step | `--decode-fused-step --decode-head-masked` | `--decode-fused-vocab` | `--decode-fused-vocab` |

| setting | flag | value |
|---|---|---|
| block | `--block-length` | 32 tokens |
| residents R | `--max-num-seqs` | 1,024 |
| forward rows B_f | `--max-forward-batch` | 256 |
| a plan's token budget | `--max-scheduled-tokens` | 8,192 |
| window | `--max-model-len` | 32,768 |
| output cap | the client's `--max-tokens` | 2,048 |
| memory | `--gpu-memory-utilization` | 0.55 |
| attention, KV | `--attention-backend fa4 --kv-cache-dtype fp8_e4m3` (the KV cache is paged by default) | FA4 over a paged KV cache in E4M3 |
| scheduler | `--scheduler-policy paged`; FS's and cap's plans `--scheduler-decode-with-prefill --decode-plan-forwards 2` (look-ahead 2, the default) come from `flux_llada.sh` | rows chosen again every plan of 2 forwards; a plan carries prefill beside its decode rows |
| experts | `--moe-fp4 w4a4 --moe-tuned-configs` | NVFP4 weights and activations |
| decode graphs | `--use-decode-cuda-graph` (padded, the default mode) | |
| thinking | none | no request thinks |

By the GPU: the file is the same on both, and the server picks the kernels.

| | RTX PRO 6000 (SM120) | B200 (SM100) |
|---|---|---|
| attention kernel (`--fp8-attention-kernel auto`) | FlashInfer's FP8 kernel, adapted, or FA4, chosen per forward by the table measured on this GPU, which the server finds itself (`python/fluxserve/backend/layers/attention/tables/fp8_attention_rtx_pro_6000.json`; `FI8TABLE=<json>` gives another) | FA4 in every call: the flash-attn-dllm fork's E4M3 forward (the adapted FlashInfer kernel is SM120's) |
| experts' kernel (`--moe-fp4-backend auto`, the default) | FlashInfer's b12x | FlashInfer's CUTLASS NVFP4 MoE (b12x is SM120's) |
| FS's and the Oracle's plans | plans of 2 forwards, two blocks ahead (the table above) | FS's setting of 56f5bf2: 4 forwards, 8 in a plan that admits fewer than 8 requests, four blocks ahead (`--decode-plan-forwards 4 --decode-plan-forwards-prefill 8 --decode-plan-prefill-max 8 --decode-plan-lookahead 4`), and prefill batching (`--prefill-batch 16 --prefill-batch-wait-ms 1000`, not with `AGENT=1`). cap and the baselines keep the table's plans |

`KVFP8=0` gives a BF16 KV cache and attention (`--kv-cache-dtype auto --fp8-attention-kernel fa4`), `MOEFP4=0` BF16
experts on the Triton kernel (`--moe-fp4 none`). Either changes speed and outputs, so it needs its own inputs
(Section 4).

**FS's plans on a B200** (2026-11-25; LLaDA2.0-mini, chat, FS with this engine's δ and costs, each configuration on
the same Poisson schedule and seed, the first 10% of arrivals left out, one run each). Prefill batching holds new
requests only while every resident place is taken, so it acts in overload alone; its gain is within the 4% a rerun
moves.

| E2E, s | 1.5 C: mean / P90 / P99 | 0.9 C: mean / P90 / P99 | GSM8K (1,319) |
|---|---|---|---|
| plans of 2 | 30.68 / 110.8 / 183.8 | 13.07 / 33.2 / 65.9 | 0.901 |
| FS's setting | 24.01 / 82.1 / 159.9 (-21.8% mean) | 9.75 / 24.1 / 46.4 (-25.4%) | 0.901 |
| FS's setting and prefill batching | 23.03 / 76.9 / 157.3 (-24.9%) | 9.83 / 24.4 / 46.8 (-24.8%) | 0.903 |

Every request of the six runs was answered and no server logged an error; the texts of 24 prompts one at a time are
the same under the three and under cap (plans of 2, no policy). The plans reach LLaDA through
`runners/llada/paged.py` (`_plan_length`, as Nemotron's and Diffusion-Gemma's plans call `plan_loop.plan_forwards`).

## 3. The compared algorithms

No baseline has FS's two ideas: the load-aware estimate refreshed inside a request, and preemption inside a block.
`ARM` selects one; each differs from FS's command as follows.

| `ARM` | algorithm | R | plan | request policy | what it reads |
|---|---|---|---|---|---|
| `fs` | FS | 1,024 | 2 forwards, decode with prefill | `--request-policy srpt --policy-profile … --policy-mask-profile … --policy-blend` and the four cost flags | the two `_c854` profiles |
| `cap` | the capacity reference | 1,024 | FS's | none | nothing: FS's engine under FCFS, for C |
| `fcfs` | FCFS | 256 (= B_f) | 1 forward, prefill first | none | nothing |
| `dws` | DWS, as published | 256 | block-synchronous: a plan runs every row's block to its end | `--request-policy srpt --policy-profile … --policy-prior-table … --policy-aging 0.1/30 --policy-blend --policy-blend-weights 0`: ranked once at admission by its trained predictor, never refreshed | the 614's profile and DWS's table |
| `lo` | the Length-Oracle | 256 | 1 forward, prefill first | `dws`'s policy flags without the aging: ranked once by the true output length | the 614's profile and the length table |
| `mlfq` | MLFQ | 1,024 | 1 forward, prefill first | `--request-policy mlfq --block-boundary-rows`: rows change at block boundaries only | nothing |
| `oracle` | the Oracle (an upper bound, not a baseline) | 1,024 | FS's | `--request-policy oracle --policy-oracle … --policy-profile …` and the four cost flags | the 614's profile and the Oracle's table |

- On an RTX PRO 6000 the command lines of the main experiments' LLaDA2.1 and LLaDA2.2 arms (the six above, on the
  three workloads) were this script's, flag for flag (this script called DWS `dwsbs` before 2026-11-20). Since the
  engine moved into `configs/` (2026-11-25) the lines are shorter and parse to the same configuration: checked for
  every model, arm and workload on both GPUs, with `AGENT=1`, `KVFP8=0`, `MOEFP4=0` and the plan variables, against
  the flag-for-flag script. DWS is only the block-synchronous form (user, 2026-11-20): the runs with one forward a plan
  are not read.
- **The tables serve the pools' prompts only.** DWS's, the Length-Oracle's and the Oracle's tables list the request
  ids of `experiments/data`'s pools. FS needs no request id.
- **The tables' values are the RTX PRO 6000 engine's.** The Oracle's forwards and the Length-Oracle's lengths were
  read from that engine's runs. On a B200 another attention and expert kernel run, so outputs differ and these two
  are then close to the truth, not the truth. Their builders are not in this repository yet.
- **SGLang** is the external engine baseline on every workload: SGLang 0.5.22's own server, scheduler and kernels
  (BF16 weights and KV, FCFS, at most 256 running requests), with the same decoding, client, pools and schedules
  (Section 5.4).

The agent workload adds three (Section 6): `spf`, `continuum` and `plas`.

## 4. The scheduler's settings

```
--request-policy srpt
--policy-profile      flux-scheduler/profiles/profile_<name>_c854.npz
--policy-mask-profile flux-scheduler/profiles/profile_<name>_c854_mask.npz
--policy-blend
--policy-boost-step-ms <delta>
--policy-prefill-cost  <a>,<b>
--policy-context-cost  <B>
--policy-row-contention 0.9,5
```

`experiments/vllm/ReadMe.md`, Section 5.2, explains each flag. The guard against starvation (`--policy-boost`) is off.

**The profiles.** FS reads the profiles of the 854 calibration prompts (about a tenth of each dataset of the
workloads). They are built without any training: the calibration prompts are traced once on the model, and a new
dataset's prompts are added by tracing them and joining the files. DWS's predictor is trained on 614 of the 854
(Alpaca, LMSYS, GSM8K test and BigCodeBench) and keeps them; FS with the 614's profiles (`PROFILE=…/profile_<name>.npz
MASKPROFILE=…/profile_<name>_mask.npz`) is the ablation with DWS's calibration set. A profile counts forwards and
blocks, not time, so it carries over to another GPU as long as the decoding (Section 2) is the same.

**The values on an RTX PRO 6000** (`flux-scheduler/profiles/costs.json`; the script's defaults there):

| | LLaDA2.0-mini | LLaDA2.1-mini | LLaDA2.2-mini |
|---|---|---|---|
| C, req/s: chat / reasoning / mixed | 14.815 / 22.876 / 17.255 | 21.034 / 42.891 / 27.628 | 17.201 / 38.876 / 22.988 |
| δ, ms: chat / reasoning / mixed | 0.202 / 0.206 / 0.204 | 0.234 / 0.244 / 0.238 | 0.243 / 0.253 / 0.245 |
| prefill cost a,b | 0.006415, 0.000189 | 0.006316, 0.000194 | 0.006394, 0.000199 |
| context cost B | 0.00606 | 0.00622 | 0.00637 |
| R, B_f | 1,024, 256 | 1,024, 256 | 1,024, 256 |

**Another GPU needs its own C, δ, a,b and B** (README Step 6). C is not a flag: it sets the loads (Step 7). On a GPU
that is not an RTX PRO 6000 the script refuses `ARM=fs` and `ARM=oracle` until `INPUTS=<the capacity run's
inputs.json>` (or `BOOSTMS`, `PREFILLCOST` and `CTXCOST` one by one) gives δ and the costs.

## 5. Running on another GPU (a B200)

The repository's `README.md` runs every step on a B200 as on an RTX PRO 6000: the SM100 image and the checkout
installed into it (Steps 1–3; `docs/guides/docker_sm100.md` explains the image, and `FLUX_VENV=<the venv to create>
bash scripts/install_sm100.sh` builds a venv outside it), the server (Step 4), its check (Step 5), the capacity runs
(Step 6), the schedules (Step 7), the compared algorithms (Step 8) and their table (Step 9). The checkpoints of the
other models are `inclusionAI/LLaDA2.1-mini` and `inclusionAI/LLaDA2.2-mini`. The steps start servers directly; under
Slurm, wrap them in a job script of your cluster (`experiments/vllm/capacity.sbatch` is one: give your account and
partition on the `sbatch` command line). What differs from an RTX PRO 6000, and what to check, is below.

### 5.1 The first server: what to check

LLaDA2.0-mini's engine has run on a B200 (Section 2; `docs/guides/docker_sm100.md`). Check the engine of another model
before measuring anything:

```bash
MODEL=llada22 PORT=8001 bash experiments/vllm/configs/flux_llada.sh > runs/server.log 2>&1 &
server=$!
until curl -sf http://127.0.0.1:8001/health > /dev/null; do kill -0 $server || break; sleep 5; done
python tools/sched/online_client.py --port 8001 --data experiments/data/warmup.jsonl --rate inf --out runs/warmup.jsonl
python tools/sched/online_client.py --port 8001 --data experiments/data/reasoning/reasoning_eval.jsonl \
    --rate inf --limit 64 --seed 1 --max-tokens 2048 --out runs/first64.jsonl
kill $server
```

1. **The server starts.** A kernel the GPU or the installed packages cannot run is refused at start-up with a
   message that names it. If the fork has no E4M3 forward for SM100, run `KVFP8=0`; if the CUTLASS experts are
   refused, run `MOEFP4=0`. Either is then the engine of every arm, and its inputs are measured on it.
2. **The answers are sane.** Every row of `first64.jsonl` has `"ok": true` and a text that answers its prompt; the
   output lengths should resemble the RTX PRO 6000's (GSM8K answers of a few blocks, not the cap). GSM8K's accuracy
   (README Step 5) should be the RTX PRO 6000's within a few points.
3. **The branch's GPU tests** for SM100: `experiments/vllm/b200_fa4_check.sbatch`.

### 5.2 The inputs: C, δ and the costs

README Step 6 runs `capacity.sbatch` once per workload (`CAP=llada20`, `llada21` or `llada22`): 1,000 requests of the
pool at t = 0 on FS's engine under FCFS, then prompts of graded lengths for the two costs. It calls
`experiments/vllm/measure_capacity.py --config flux_llada --model inclusionAI/LLaDA2.x-mini --bf 256 --block 32
--data <pool> --burst-seed 1 --ladder "1000 2000 4000 8000 12000 16000 24000 30000" --context "500 1000 2000 3000"`.

- `--burst-seed 1` (`CAP_SEED=1`) sends the 1,000 requests the RTX PRO 6000's capacity runs sent.
- Each run writes `inputs.json`: `capacity_rps` is the workload's C and `delta_ms` its δ (`--policy-boost-step-ms`);
  `prefill_cost` and `context_cost` are the two costs, which do not depend on the workload. `INPUTS=<inputs.json>`
  hands them to FS and the Oracle (Section 4).
- The context phase sends B_f prompts of one length at once. Its lengths are chosen so that 256 rows fit in the KV
  pool; on a B200 they ran for LLaDA2.0-mini's chat pool (`docs/guides/docker_sm100.md`, Section 6).

### 5.3 The schedules and the compared algorithms

`poisson_schedules.py` (README Step 7) writes seven Poisson schedules, `pois_L<load>cW.npy` at 0.9 to 2.0 × C, of
4,000 requests each: one draw of gaps scaled by the load, as the main experiments' (with an RTX PRO 6000's C it
writes their files byte for byte). The two trace-driven schedules of the main experiments (BurstGPT windows scaled to
C) need the trace's arrival-time file, which is not in this repository.

`run_arms.sh` (README Step 8) starts a server per arm and schedule; every arm of a cell gets the same schedule and
`--seed 0`, so they serve the same requests in the same order. The client prints one `ONLINE SUMMARY` line
(throughput, mean and percentile latency, time to the first chunk) and writes a line per request. As in the main
experiments, a schedule's client is stopped 1,800 s after its start (`SCHED_TIMEOUT`), and the requests still open
then count as not served. On a B200, fs and the Oracle take FS's B200 plans (Section 2) unless `PLANFW` and the other
plan variables are set.

### 5.4 SGLang

SGLang 0.5.22 serves LLaDA2.x with its own diffusion-LM support; it needs an environment of its own
(`pip install sglang==0.5.22` in a separate venv).

```bash
SGLANG_PY=<that venv>/bin/python MODEL=llada22 PORT=8001 bash experiments/llada/sglang/sglang_llada.sh > runs/sglang.log 2>&1 &
```

The client, the pools and the schedules are FluxServe's (Section 5.3). The 1,000-request burst of Section 5.2 gives
its capacity, which the comparison reports but does not scale its loads by: SGLang gets the schedules made from
FluxServe's C. Most of these loads overload it, so in the main experiments its client was stopped a fixed time after
a schedule's last arrival and the server started again before the next schedule, so that no request of a stopped
schedule was still queued. On an RTX PRO 6000 these command lines are the experiments' SGLang servers', flag for flag.

## 6. The agent workload (LLaDA2.2-mini)

Multi-round coding-agent sessions replayed against the server: each round's prompt is the session's recorded history
with the served model's own earlier replies, so later rounds extend earlier ones and the prefix cache matters.

**The engine** (`AGENT=1`): B_f 128, a window of 65,536, `--gpu-memory-utilization 0.65`, the prefix cache
(`--enable-prefix-cache`), the host tier (`--kv-host-pages 16384`), `--kv-admission memory` and
`--fa4-split-kv-min-len 4096`, on top of Section 2.

**The algorithms** (`AGENT=1 ARM=…`):

| `ARM` | algorithm | request policy |
|---|---|---|
| `cap` | call-level FCFS | none |
| `spf` | shortest prompt first | `--request-policy spf` |
| `continuum` | Continuum: program-level FCFS; with `SESSION_TTL=<s>` a session's KV stays on the device for that long during its tool call | `--request-policy fcfs --policy-session fcfs --retract-by-priority [--policy-session-ttl <s>]` |
| `plas` | Autellix: program-level least attained service | `--request-policy fcfs --policy-session plas --retract-by-priority` |
| `fs` | FS | FS's flags and `--retract-by-priority`; `PROFILE`, `MASKPROFILE`, `BOOSTMS`, `PREFILLCOST` and `CTXCOST` are required |

**The sessions.** OpenHands trajectories on SWE-rebench (`nebius/SWE-rebench-openhands-trajectories`, CC BY 4.0,
revision `35455389`), 300 evaluation and 100 calibration sessions of about 60 rounds, split by repository:

```bash
python tools/sched/swe_agentic_trace.py --parquet <the dataset's trajectories.parquet> --revision 35455389 \
    --out-eval swe_oh_eval.json --out-calib swe_oh_calib.json
python tools/sched/online_client.py --port 8001 --agentic swe_oh_eval.json --tokenizer inclusionAI/LLaDA2.2-mini \
    --tool-times experiments/m8/agent/tooltime/tooltime_eval.json --rate inf --limit 64 --out agent_b64.jsonl
```

`--rate` is in sessions per second and `--limit` in sessions; `--rate inf --limit 64` starts 64 sessions at once.
`--tool-times` waits each round's tool-call time before the next round (sampled per tool type from measured
latencies of coding agents, `experiments/m8/agent/tooltime/STATS.md`); `--session-fields` sends the job and
tool-call fields Continuum reads. The metric is a session's completion time, its last round's end less its first
round's arrival.

**What is not ready.**
- Nothing of this workload has run on `472db54` or later. Its one run is of an earlier commit on an RTX PRO 6000,
  where a server's `spf`, `continuum`, `plas` and `fs` lines were the ones this script prints.
- **FS's profiles of agent sessions** must be traced with LLaDA2.2's own template (the earlier ones used LLaDA2.0's
  format): the 100 calibration sessions served once with the trace on, then `flux-scheduler/tools/build_profile.py`.
- **δ and the costs** of the agent engine (B_f 128, long contexts) are their own; measure them on it.
- **Session-start schedules** from a real agent trace, and their builder, are not in this repository.

## 7. Checking that a change leaves the outputs as they were

For a change that must not change any output (a refactor of the engine's Python), two checkouts serve LLaDA with the
same command line and answer the same prompts:

```bash
BASE=<checkout before> REF=<checkout after> MODEL=llada22 bash experiments/llada/compare_outputs.sh   # ARM=fs: FS
```

The first 24 prompts of the mixed pool, one at a time, must give identical texts in both (one row a forward, greedy
decoding), and a burst of 256 must be answered in full; the script exits 1 otherwise. It runs in the environment the
servers run in, and the two checkouts must not differ in flux-kernel or flux-scheduler (their builds are the
environment's). Both must have `fluxserve launch --config` (2026-11-25 on), since the command line reads the engine
from `configs/`.

## 8. What has run where

| | RTX PRO 6000, `472db54` | B200 |
|---|---|---|
| LLaDA2.1 and 2.2 on chat and reasoning: FCFS, DWS, MLFQ, FS, the Oracle | run; FS with the 854's profiles and the Length-Oracle in progress | not run |
| LLaDA2.1 and 2.2 on mixed | in progress | not run |
| LLaDA2.2 on agent | not run on this commit | not run |
| `configs/flux_llada.sh` | its command lines parse to the experiments' configuration (Section 3) | LLaDA2.0-mini `ARM=cap`, W4A4 and BF16: served GSM8K and the chat capacity run in the SM100 image (`docs/guides/docker_sm100.md`); `ARM=fs` with FS's B200 plans: chat at 0.9 and 1.5 C and GSM8K (Section 2); the other arms and models have not started. These ran with the flag-for-flag lines, before the engine moved into `configs/`; the shorter lines parse to the same configuration (Section 3) |
| `run_arms.sh`, `read_arms.py`, `fluxserve launch --config` | not run on a GPU (CPU tests; `run_arms.sh` against a stand-in server) | not run |
| SGLang (`sglang/sglang_llada.sh`) | chat and reasoning in progress (LLaDA2.0 / 2.1 / 2.2), mixed not run; its command lines equal the experiments' | not run |
