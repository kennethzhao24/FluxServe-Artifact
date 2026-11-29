# Block scheduling: running the request scheduler

This guide starts a server with the request scheduler of this repository (FS in the code and the result tables) and
with the algorithms it is compared against. The numbers and file names are those of the main experiments
(`experiments/README.md`), measured on one RTX PRO 6000 (sm_120, 96 GB).

## What the scheduler is

The paged scheduler decides, at every plan, which requests hold the decode rows of the next forwards. Two mechanisms
carry the result:

- **Preemption inside a block.** A plan is two forwards long (`--decode-plan-forwards 2`), and the server keeps more
  resident requests than a forward has rows (`--max-num-seqs` R above `--max-forward-batch` B_f). Rows are chosen again
  at every plan, so a request can be paused in the middle of a block and another can take its row.
- **A progressive estimate of the remaining work**, with no trained model. A request is ranked by its estimated
  remaining forwards, and the estimate is refreshed three times: at admission from the prompt's mean input embedding
  (`--policy-profile`), after its first denoising forward from a hidden state over the mask positions
  (`--policy-mask-profile`), and at each block boundary from the blocks it has finished (`--policy-blend`). Each stage
  is a nearest-neighbour lookup over the serving model's calibration requests (854 for the LLaDA models).

The priority of a waiting request is its prefill cost plus w times its remaining decode work. The weight w follows the
load: it is the share of recent plans whose rows were full (`--policy-row-contention`). With free rows the shortest
prefill goes first; with full rows the remaining work decides.

## Environment

The image is `docker://flxoss/fluxserve:v0.1-cu130-sm120` (torch 2.11, CUDA 13.0). With Docker, follow
[getting started](getting_started.md) and clone this repository instead of the upstream one. With Apptainer:

```bash
apptainer pull fluxserve_v0.1-cu130-sm120.sif docker://flxoss/fluxserve:v0.1-cu130-sm120
git clone <this repository> FluxServe && cd FluxServe
REPO=$PWD; SITE=$PWD/experiments/pyenv/site_manual
apptainer exec --nv -B $REPO,$HF_HOME fluxserve_v0.1-cu130-sm120.sif bash
# inside the image: the native scheduler (C++), built once per commit
python -m pip install --no-build-isolation --no-deps --target $SITE $REPO/flux-scheduler
export PYTHONPATH=$REPO/python:$REPO/flux-kernel/python:$SITE
python -c "import flux_scheduler, fluxserve; print(flux_scheduler.__file__)"
```

flux-kernel's CUDA ops (activation, MoE, RoPE) compile on the first server start of a checkout, which takes a few
minutes. The server is started as `python -c "import sys; from fluxserve.cli.app import main; sys.argv[0]='fluxserve'; main()" launch ...`
(written `fluxserve launch` below; with `pip install -e .` the `fluxserve` command exists).

## Starting FS

The profiles are in `flux-scheduler/profiles/` (`P` below), and each model's costs in
`flux-scheduler/profiles/costs.json`. LLaDA2.0-mini on the chat workload:

```bash
P=$REPO/flux-scheduler/profiles
fluxserve launch --config $REPO/configs/llada2.0-mini.yaml --host 127.0.0.1 --port 8000 \
  --scheduler-decode-with-prefill --decode-plan-forwards 2 \
  --request-policy srpt --policy-profile $P/profile_llada20_b32_c854.npz \
  --policy-mask-profile $P/profile_llada20_b32_c854_mask.npz --policy-blend \
  --policy-boost-step-ms 0.202 --policy-prefill-cost 0.006415,0.000189 --policy-context-cost 0.00606 \
  --policy-row-contention 0.9,5
```

`configs/llada2.0-mini.yaml` is the engine every compared algorithm shares (its decoding, sizes, kernels and the FP8
KV cache, a flag a line; a flag on the command line replaces the file's value). The second line is FS's plans and the
last four lines the request policy. `experiments/vllm/configs/flux_llada.sh` writes these lines for every model and
compared algorithm (`ARM=fs`, `DRY=1` to print them).

| flag | meaning |
|---|---|
| `--request-policy srpt` | rank requests by estimated remaining work |
| `--policy-profile` | the calibration profile: the estimate at admission, and the block statistics of the later stages |
| `--policy-mask-profile` | the second profile: the estimate after a request's first denoising forward |
| `--policy-blend` | refresh the estimate at every block boundary |
| `--policy-boost-step-ms` | δ, the time of one forward of a full batch divided by its rows, in ms; it converts forwards into time |
| `--policy-prefill-cost a,b` | a waiting request's prefill, `a·n + b·n·(p + n/2)/1000` ms for n new prompt tokens after p cached ones |
| `--policy-context-cost B` | ms per row-forward per 1,000 tokens of context |
| `--policy-row-contention 0.9,5` | the load-dependent weight w: the share of recent plans with at least 0.9 B_f rows, over a 5 s time constant |

`fluxserve launch --help` documents every flag. The guard against starvation (`--policy-boost`, γ-Boost) is off in the
main experiments.

### The other models

The engine lines differ per model; the scheduler lines keep their form with the model's profiles and costs. These are
the main experiments' FS servers on the chat workload (δ differs a little per workload, see `costs.json`).

```bash
# LLaDA2.1-mini, in its card's speed mode (the decoding is in its config file)
fluxserve launch --config $REPO/configs/llada2.1-mini.yaml --host 127.0.0.1 --port 8000 \
  --scheduler-decode-with-prefill --decode-plan-forwards 2 \
  --request-policy srpt --policy-profile $P/profile_llada21_b32s_c854.npz \
  --policy-mask-profile $P/profile_llada21_b32s_c854_mask.npz --policy-blend \
  --policy-boost-step-ms 0.234 --policy-prefill-cost 0.006316,0.000194 --policy-context-cost 0.00622 \
  --policy-row-contention 0.9,5

# LLaDA2.2-mini
fluxserve launch --config $REPO/configs/llada2.2-mini.yaml --host 127.0.0.1 --port 8000 \
  --scheduler-decode-with-prefill --decode-plan-forwards 2 \
  --request-policy srpt --policy-profile $P/profile_llada22_b32_c854.npz \
  --policy-mask-profile $P/profile_llada22_b32_c854_mask.npz --policy-blend \
  --policy-boost-step-ms 0.243 --policy-prefill-cost 0.006394,0.000199 --policy-context-cost 0.00637 \
  --policy-row-contention 0.9,5

# the RTX PRO 6000's per-forward FP8 attention table, which Nemotron's line below names (without
# --fp8-attention-table, --fp8-attention-kernel auto takes this one on that GPU by itself)
TABLE=$REPO/python/fluxserve/backend/layers/attention/tables/fp8_attention_rtx_pro_6000.json

# Diffusion-Gemma 26B-A4B (set SGLANG_MOE_CONFIG_DIR=$REPO/experiments/m5/l20final/run_3614242/moe_gemma, the MoE
# kernel table the experiments used)
fluxserve launch --model google/diffusiongemma-26B-A4B-it --gpu-memory-utilization 0.8 \
  --max-num-seqs 128 --max-forward-batch 32 --max-model-len 32768 --max-scheduled-tokens 8192 \
  --block-length 256 --canvas-length 256 --page-size 256 \
  --attention-backend flashinfer --kv-cache-layout paged --scheduler-policy paged --scheduler-decode-with-prefill \
  --use-decode-cuda-graph --cuda-graph-decode-mode padded --cuda-graph-capture-bs 1 2 4 8 16 32 \
  --gemma-fused-sampler --moe-tuned-configs --decode-plan-forwards 2 --decode-plan-lookahead 2 \
  --gemma-paged-kv --scheduler-num-device-pages 1088 --preempt-recompute --retract-by-priority \
  --moe-fp4 w4a4 --kv-cache-dtype fp8_e4m3 --fused-ops all --moe-fp4-backend cutlass --gemma-sc-topk 64 \
  --fp8-attention-kernel auto --gemma-full-attention-fp8 \
  --host 127.0.0.1 --port 8000 --tp-size 1 --dp-size 1 --ep-size 1 \
  --request-policy srpt --policy-profile $P/profile_gemma_c2k_fi8.npz \
  --policy-mask-profile $P/profile_gemma_c2k_fi8_mask.npz --policy-blend \
  --policy-boost-step-ms 5.523 --policy-prefill-cost 0.017254,0.000504 --policy-context-cost 0.12901 \
  --policy-row-contention 0.9,5

# Nemotron-Labs-Diffusion-8B, diffusion mode
fluxserve launch --model nvidia/Nemotron-Labs-Diffusion-8B --gpu-memory-utilization 0.85 \
  --max-num-seqs 1024 --max-forward-batch 32 --max-model-len 8192 --max-scheduled-tokens 4096 \
  --block-length 32 --page-size 32 --parallel-decoding threshold --threshold 0.9 \
  --attention-backend fa4 --kv-cache-layout paged --scheduler-policy paged --scheduler-decode-with-prefill \
  --use-decode-cuda-graph --cuda-graph-decode-mode padded --cuda-graph-capture-bs $(seq -s' ' 1 32) \
  --trust-remote-code --decode-plan-forwards 2 --decode-plan-lookahead 2 --kv-cache-dtype fp8_e4m3 \
  --fused-ops qkv,norms --fp8-attention-kernel auto --fp8-attention-table $TABLE --decode-head-masked \
  --host 127.0.0.1 --port 8000 --tp-size 1 --dp-size 1 --ep-size 1 \
  --request-policy srpt --policy-profile $P/profile_nemotron8.npz \
  --policy-mask-profile $P/profile_nemotron8_mask.npz --policy-blend \
  --policy-boost-step-ms 1.545 --policy-prefill-cost 0.041981,0.000805 --policy-context-cost 0.02575 \
  --policy-row-contention 0.9,5
```

## The compared algorithms

No baseline has the load-aware progressive estimate or the preemption inside a block. In the main tables the baselines
run one forward a plan with prefill-first batches, SGLang's execution on this engine's kernels. Starting from the FS
command:

| algorithm | changes to the FS command |
|---|---|
| FCFS | no `--request-policy` and no `--policy-*`; `--max-num-seqs` = B_f (256 for LLaDA: nothing waits for a row); `--decode-plan-forwards 1`; no `--scheduler-decode-with-prefill` |
| DWS | as FCFS, plus `--request-policy srpt --policy-profile <profile> --policy-prior-table <table> --policy-aging 0.1/30 --policy-blend --policy-blend-weights 0`: ranked once at admission by its trained predictor's table, never refreshed |
| MLFQ | `--request-policy mlfq --block-boundary-rows`, R as FS's, `--decode-plan-forwards 1`, no `--scheduler-decode-with-prefill`; no profile |
| Oracle | FS's engine; `--request-policy oracle --policy-oracle <table>` with `--policy-profile` and FS's four cost flags, without `--policy-mask-profile` and `--policy-blend`. It ranks by the true remaining forwards: an upper bound, not a baseline |

DWS's tables are `experiments/m8/dws/<profile name>_w3s/prior_table_dws_surface.json` and the Oracle's
`experiments/m5/oracle/oracle_<name>.json`. Both list the request ids of the experiments' prompt pools, so they serve
those prompts only.

## Sending load

```bash
python tools/sched/online_client.py --port 8000 --data <prompts.jsonl> --rate 10 --limit 500 --out run.jsonl
python tools/sched/online_client.py --port 8000 --data <prompts.jsonl> --arrivals <schedule.npy> --seed 0 --out run.jsonl
```

A prompt file holds one request a line: `{"messages": [...], "max_tokens": ..., "metadata": {"task_id": ...}}`.
`--rate inf` sends everything at t = 0, which measures the capacity C. The client prints one `ONLINE SUMMARY` line and
writes a line per request to `--out`. FS serves any prompt: its stages estimate from the prompt's embedding, the hidden
state and the finished blocks, and need no request id.

## Another model, GPU or engine setting

Four inputs belong to a model on an engine, and a change of GPU or of a flag that changes speed needs them again:

1. **C**, the capacity: `online_client.py --rate inf` on 1,000 prompts under FCFS on FS's engine; the loads are
   multiples of it.
2. **δ and the two costs**, fitted from the plan timing of that run (`FLUX_PLAN_TIMING=<file>` in the server's
   environment).
3. **The two profiles**, from 614 calibration requests traced once on the model:
   `flux-scheduler/tools/build_profile.py` (its docstring gives both invocations; the profiles count forwards and
   blocks, so they carry over to a faster engine with the same decoding).
4. **The baselines' tables**, where DWS or the Oracle is compared.

The scripts that derived the shipped values from their capacity runs are not part of this repository yet;
`experiments/README.md` lists what is.
