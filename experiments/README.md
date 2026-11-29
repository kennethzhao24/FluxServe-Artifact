# The main experiments

The scripts and inputs of the main comparison: FS against FCFS, DWS, MLFQ and the Oracle on the chat and reasoning
workloads, five models, one RTX PRO 6000 (sm_120) each, under Slurm with Apptainer. A job is one node with two GPUs;
each GPU runs a lane of servers one after another, and each server runs its schedules in sequence (two BurstGPT traces,
then seven Poisson loads from 0.9 to 2.0 times the capacity C).

The directory names (`m0`, `m4`, `m5`, `m7`, `m8`) are the campaign's own. The scripts refer to each other through one
root, `FLUX_EXP_ROOT`, which defaults to this directory, so they run from a clone as they are.

## Layout

| path | what |
|---|---|
| `setup_env.sh` | the machine's paths, sourced first |
| `prepare.sh`, `build_site.sbatch`, `build_login_site.sh` | a commit's checkout and its native scheduler |
| `m8/main/submit_main.sh` | builds a job's lanes, checks them, submits |
| `m8/rerun/rr_common.sh` | every arm's lane variables: the engine per model, and what each baseline changes |
| `m8/rerun/actual_cfg.py`, `m8/gate/g1_check_launch.py`, `m8/gate/stub/` | the checks a job passes before it is queued |
| `m7/lanes5.sbatch` | the batch script: two lanes, one a GPU |
| `m8/fused/inside_ov17.sh` | the lane script: lane variables to one server launch, then the load client per schedule |
| `m0/env.sh` | the environment inside the image |
| `m8/main/sweep_read.py`, `main_read.py`, `fastserve_metric.py` | the readers (the last: FastServe's metric, LLaDA2.0's runs) |
| `m8/w4/read_w3.py`, `m8/sched/sched_read.py`, `m8/short/`, `m4/report_sched.py`, `m8/reason/grade_reason.py` | what the readers import |
| `m8/main/sweep_arrivals.py`, `w1_arrivals.py`, `sweep_estimate.py` | the schedules' builders and the jobs' time estimate |
| `m8/w4/in/<workload>_<name>/` | a cell's inputs: `capacity.txt` (C), `delta.txt`, `prefill_cost.txt`, `ctxcost.txt`, the schedules `arr_sweep/*.npy`, and `SOURCE.txt` |
| `m5/profiles` | a link to `flux-scheduler/profiles` (FS's profiles) |
| `m5/oracle/`, `m8/dws/<name>_w3s/` | the Oracle's and DWS's tables |
| `m5/l20final/run_3614242/moe_gemma/` | Diffusion-Gemma's MoE kernel table |
| `m8/main/slo_ref_main.json`, `slo_light_e2e.json`, `m8/sched/slo_ref.json` | the SLO references read so far |
| `data/chat/`, `data/reasoning/`, `data/mixed/`, `data/warmup.jsonl` | the three workloads' prompt pools and calibration splits, the grading references, the warm-up requests (`data/README.md`) |
| `m8/reason/build_reason.py`, `m8/load/make_sharegpt.py` | how the pools were built (`data/README.md`, "Rebuilding") |

Git ignores what a machine adds here: `code/`, `pyenv/`, `cache/`, `logs/`, `m7/<job>/`, and in `data/` everything
but the pools.

## Setting up

1. **The image and the checkpoints.**
   `apptainer pull fluxserve_v0.1-cu130-sm120.sif docker://flxoss/fluxserve:v0.1-cu130-sm120`, and the five checkpoints
   in the Hugging Face cache: `inclusionAI/LLaDA2.0-mini`, `LLaDA2.1-mini`, `LLaDA2.2-mini`,
   `google/diffusiongemma-26B-A4B-it`, `nvidia/Nemotron-Labs-Diffusion-8B`.
2. **The environment.** Set `HF_HOME`, `FLUX_SIF`, `FLUX_PY` and `SBATCH_ACCOUNT`, then `source experiments/setup_env.sh`
   (its header describes every variable).
3. **The prompt pools** are in `data/` (`data/README.md`: the files, their checksums, and a workload's capacity).
4. **The commit that runs.** The results in `develop_doc/result.md` ran commit `472db54`.
   ```bash
   bash experiments/prepare.sh 472db54                       # the checkout experiments/code/472db54/FluxServe
   NB_SHA=472db54 sbatch -t 00:30:00 $FLUX_SBATCH_ARGS experiments/build_site.sbatch   # a CPU node is enough
   bash experiments/build_login_site.sh experiments/code/472db54/FluxServe/flux-scheduler           # for the login-node checks
   ```
   `build_site.sbatch` writes `pyenv/site_472db54`; give it to the jobs as `RR_SITE`.

## Running

```bash
export RR_COMMIT=472db54 RR_SITE=$FLUX_EXP_ROOT/pyenv/site_472db54
DRY=1 bash experiments/m8/main/submit_main.sh l2     # checks everything and prints the lanes; submits nothing
bash experiments/m8/main/submit_main.sh l2
```

| job | GPU 0 | GPU 1 | measured on our node |
|---|---|---|---|
| `p1b` | LLaDA2.0 chat | LLaDA2.0 reasoning | 4 h 24 min |
| `l2` | LLaDA2.2 chat | LLaDA2.1 chat, LLaDA2.1's light run | 3 h 50 min |
| `l3` | LLaDA2.1 and LLaDA2.2 reasoning, LLaDA2.2's light run | Diffusion-Gemma chat, the traces | 3 h 36 min |
| `g1` | Diffusion-Gemma chat, the loads | Diffusion-Gemma reasoning, its light run | 3 h 28 min |
| `n1` | Nemotron-8B chat, the loads | Nemotron-8B chat, the traces | |
| `n2` | Nemotron-8B reasoning, the traces | Nemotron-8B reasoning, the loads, its light run | |

`p1` and `p1d` are the pilot (the baselines on our runtime: plans of 2 forwards with decode with prefill) and its DWS
arm; `p1` also holds LLaDA2.0's light run. Each job's time limit is written in the script; `MAIN_LIMIT=<hh:mm:ss>`
replaces it. The script's header states the arms, the reading rules and the decision, all written before the jobs ran.

A dry run refuses a job whose lanes break a rule of the comparison: a baseline with plans of 2 or with rows that
change inside a block, an FS entry without its formula, a missing input, a checkout with local changes, a native
scheduler built from another commit, or a launch the server itself would refuse.

## Reading

```bash
R=experiments/m7
$FLUX_PY experiments/m8/main/main_read.py slo $R/l2/run_<id>            # a model's SLO reference from its light run
$FLUX_PY experiments/m8/main/sweep_read.py cell chat 22 $R/l2/run_<id> --boot 300
$FLUX_PY experiments/m8/main/sweep_read.py cell reasoning g $R/g1/run_<id> --boot 300 --out g.json
```

`sweep_read.py cell <workload> <model> <run dirs>` prints, per load and arm, the SLO attainment, the mean, P50, P90 and
P99 latency, the throughput, and each arm's ratio to FS with a paired-bootstrap interval; with several run
directories the last one that has an arm wins. Read a schedule only when its `.summary` file is not empty: the reader
also takes the rows of a schedule that is still running. A model's light run must be read by `main_read.py slo` before
its cells.

## The inputs, and where they came from

Every cell's C, δ and costs were measured at commit `472db54` on our RTX PRO 6000 nodes by two capacity jobs
(`SOURCE.txt` in each cell names the run). The Poisson schedules follow from C alone:
`sweep_arrivals.py` rebuilds all 90 of them byte for byte. The two BurstGPT schedules (`bgpt_w2`, `bgpt_w1`) are
shipped as files; `w1_arrivals.py` and `flux-scheduler/tools/rebase_scenarios.py` rebuild them from the BurstGPT
arrival times (`traces/BurstGPT_1_t.npy`, not shipped).

On the same GPU model the shipped inputs apply. The reader compares each job's own capacity reference with the C its
schedules were built from, and names a cell that is more than 3% away. On another GPU, measure C first and rebuild the
schedules; δ and the costs need the capacity run's plan timing. The scripts of that step (the capacity jobs, the fits,
DWS's predictor and the Oracle's table builder) are not in the repository yet.

## What was checked in this layout

On 2026-11-12, from this directory tree and against the campaign's own scripts and files: `DRY=1` of all eight jobs
prints the same lanes; `sweep_read.py` and `main_read.py slo` give the same output on finished runs;
`sweep_arrivals.py` and `build_reason.py` reproduce the schedules and the pools. From a fresh clone, `prepare.sh`,
`build_login_site.sh` and `build_site.sbatch` (a CPU node, 4 minutes, 112 native tests) made a runnable commit, and the
dry runs passed on it. The batch script and the lane script have not run a GPU job from this tree.
