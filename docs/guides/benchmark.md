# Benchmarking

## Offline Benchmark
FluxServe supports offline throughput benchmarking with JSONL input files. Complete the [Docker installation](getting_started.md) first and run the examples from the FluxServe repository directory.
```bash
fluxserve bench_offline \
  --model inclusionAI/LLaDA2.0-mini \
  --dataset ./data/humaneval.jsonl \
  --tp-size 1 \
  --dp-size 1 \
  --ep-size 1 \
  --batch-size 4 \
  --gen-len 512 \
  --block-length 64 \
  --use-decode-cuda-graph
```

## Online Benchmark

1. Launch FluxServe engine

```bash
fluxserve launch \
  --model inclusionAI/LLaDA2.0-mini \
  --host 127.0.0.1 \
  --port 8000 \
  --tp-size 1 \
  --dp-size 1 \
  --ep-size 1 \
  --max-num-seqs 4 \
  --max-model-len 4096 \
  --block-length 64 \
  --threshold 0.95 \
  --parallel-decoding threshold \
  --attention-backend flashinfer \
  --kv-cache-layout paged \
  --scheduler-policy paged \
  --use-decode-cuda-graph \
  --cuda-graph-decode-mode padded \
  --cuda-graph-capture-bs 1 2 4 
```

2. Check server health
```bash
curl -fsS http://127.0.0.1:8000/health
```

3. In another shell, run the benchmark client against the running server.
```bash
fluxserve bench serve \
  --model inclusionAI/LLaDA2.0-mini \
  --dataset ./data/humaneval.jsonl \
  --dataset-output-len 512 \
  --request-rate 1 \
  --max-concurrency 32 \
  --metric-percentiles 50,90,99
```

## Published performance figure

The following figure is reproduced from the FluxServe repository at the source revision linked on this page. It compares decode throughput for LLaDA2.0 Mini and Flash on GSM8K and BigCodeBench across request rates.

![Decode throughput versus request rate for FluxServe and SGLang on LLaDA2.0 Mini and Flash](../../assets/figures/result.png)

These are project-reported results, not measurements from building this website. The figure alone does not specify the complete hardware, software, and decoding configuration needed to reproduce it. Use the commands above to measure your own environment; do not infer a universal speedup from these curves.

## Synthetic-Trace Benchmark (LLaDA2.0, random weights)

`fluxserve bench_synthetic` measures a LLaDA2.0 server on synthetic requests whose block-level work is given: each request carries its prompt length and its **block plan** (`block_steps`, the forward passes of each block, the converged pass included). The server executes every plan exactly (`runners/llada/forced_plan.py`), so the model's weights only set the cost of each forward pass and may be random. This lets a model such as LLaDA2.0-flash be served without downloading its weights, with the block statistics of a real model.

The server writes one JSON line per finished request (`--request-stats-file`): `prompt_tokens`, `completion_tokens`, `blocks`, `block_steps` (executed), `planned_block_steps`, `plan_followed`, `block_end_s` (each block's end after the request arrived), `first_plan_s`, `end_s`, `finish_reason`. The client merges these with its own timing (`send_s`, `latency_s`, `ok`).

By default the client draws whole requests (prompt length and block plan together) from LLaDA2.0-mini's traced runs on FluxServe (threshold 0.95). A plan counts forwards per block, so it belongs to the block length it was traced at, and the client reads the source for its `--block-length` (default 32):

| `--source` | `--block-length 32` (the model card's block; FluxServe's default on FA4) | `--block-length 64` |
|---|---|---|
| `short` | `data/synthetic/llada20_mini_short_b32.json`: 614 requests, on average 12.6 blocks and 248 forwards a request | `data/synthetic/llada20_mini_short.json`: 5,845 requests |
| `mix` (short chats, long contexts, long outputs) | not traced yet: the client stops and says so | `data/synthetic/llada20_mini_mix.json`: 6,000 requests |

Blocks of 32 serve 1.7× the burst throughput of blocks of 64 on LLaDA2.0-mini at the same accuracy (RTX PRO 6000, FA4, B_f 256 against 128), so the SM120 command below uses them. The FlashInfer runner replays its decode CUDA graphs for blocks of 64 only, so the command for other GPUs keeps 64 and its sources. LLaDA2.0-flash uses the same tokenizer, so the prompt lengths carry over; the block plans are mini's.

1. A model directory without weights (config, tokenizer, safetensors index, and a manifest of the weights' names and shapes from the hub's metadata):

```bash
fluxserve bench_synthetic --prepare-model inclusionAI/LLaDA2.0-flash --model-dir ./LLaDA2.0-flash-noweights
```

2. Launch the server with random weights, plans of forward passes and the statistics file. Block plans need `--decode-plan-forwards >= 1` and the threshold decoder (`--parallel-decoding threshold`, LLaDA2.0's); `--decode-device-loop` is not supported.

On RTX PRO 6000 (SM120), the engine of the paper's LLaDA2.0-mini runs:

```bash
fluxserve launch \
  --model ./LLaDA2.0-flash-noweights --random-weights \
  --random-weights-manifest ./LLaDA2.0-flash-noweights/weights_manifest.json \
  --request-stats-file ./server_stats.jsonl \
  --host 127.0.0.1 --port 8000 --tp-size 1 --dp-size 1 --ep-size 1 \
  --gpu-memory-utilization 0.85 --max-num-seqs 1024 --max-forward-batch 256 \
  --max-model-len 32768 --max-scheduled-tokens 8192 \
  --block-length 32 --parallel-decoding threshold --threshold 0.95 \
  --attention-backend fa4 --kv-cache-layout paged --scheduler-policy paged --scheduler-decode-with-prefill \
  --decode-plan-forwards 2 --decode-plan-lookahead 2 --decode-fused-step --decode-head-masked \
  --use-decode-cuda-graph --cuda-graph-decode-mode padded --moe-tuned-configs \
  --moe-fp4 w4a4 --kv-cache-dtype fp8_e4m3 --fa4-split-kv-min-len 4096 \
  --fp8-attention-kernel auto --fp8-attention-table python/fluxserve/backend/layers/attention/tables/fp8_attention_rtx_pro_6000.json \
  --kv-host-pages 16384 --kv-admission memory
```

The command above is the paper's LLaDA2.0-mini engine with the model swapped. LLaDA2.0-flash holds 102.9 B parameters, 206 GB in BF16, and `--moe-fp4` converts the experts only after the whole model is loaded in BF16, so flash does not fit one GPU: serve it over several GPUs with `--tp-size N --ep-size N` (each rank draws only its own experts) and raise `--gpu-memory-utilization` as the weights allow (the mini runs used 0.55).

On other GPUs (B200 = SM100, H100 = SM90) the SM120 paths are not available (FA4's SM120 kernels, `--fp8-attention-kernel`, `--fa4-split-kv-min-len`, the b12x NVFP4 experts and their tuning tables): serve with FlashInfer attention and BF16 experts and KV. On a B200 the experts can run on FlashInfer's CUTLASS MoE, the kernel vLLM picks there: `--moe-bf16-backend cutlass` for the BF16 experts, or `--moe-fp4 w4a4 --moe-fp4-backend cutlass` for NVFP4 (changes the outputs), with `--moe-autotune-cache <file>` to keep the tuned tactics across starts. Diffusion-Gemma's attention has FA4 kernels on a B200 too, from FLX-OSS's flash-attn-dllm fork (branch `gemma-hd256-local`, installed as `flash_attn.cute`) with the BF16 cache and pages of a multiple of 128 tokens: `--gemma-sliding-attention fa4` for the sliding-window layers and `--gemma-full-k-from-v --gemma-full-mla` for the full-attention layers (FA4 MLA). `experiments/vllm/configs/flux_fcfs_gemma_b200.sh` is Diffusion-Gemma's configuration (`SLIDING=fa4`, `KFROMV=1 FULLMLA=1`). Nemotron's FA4 attention (`--attention-backend fa4`) runs on a B200 through the same fork, over a BF16 or an E4M3 cache (`--kv-cache-dtype fp8_e4m3`; `--fp8-attention-kernel` stays SM120's): `experiments/vllm/configs/flux_fcfs_nemotron.sh` is Nemotron-Labs-Diffusion-14B's configuration (FP8 KV; `KVFP8=0` for BF16), run through `evalscope_fluxserve.sh` with `MODEL_REPO=nvidia/Nemotron-Labs-Diffusion-14B PERF_EXTRA='{}'` (its template thinks only when asked) or `b200_variant.sbatch` with `VARIANT=nemo[:bf128][:kv16]`. Nemotron's linear layers can run as W8A8 FP8 GEMMs on either Blackwell GPU with `--linear-fp8 w8a8` (`LINFP8=1`, variant letter `w8`): the weights are quantized to E4M3 at load and the activations at every call (vLLM's online `fp8_per_tensor` scheme); it changes the outputs, so check accuracy and output lengths. `--linear-fp8-layers mlp` (`LINFP8LAYERS=mlp`, letter `w8mlp`) quantizes the MLPs' projections only, which keeps the 14B's outputs near their BF16 lengths (with all four projections they grow about 10%, on a B200 and an RTX PRO 6000 alike; the 8B's do not). A fresh clone builds flux-kernel's CUDA ops for the GPU it finds (`FLUX_KERNEL_CUDA_ARCH=100` or `90` sets it); do not share a checkout whose ops were built for SM120. LLaDA2.0-flash on 4 GPUs (BF16: about 52 GB of experts a rank):

```bash
fluxserve launch \
  --model ./LLaDA2.0-flash-noweights --random-weights \
  --random-weights-manifest ./LLaDA2.0-flash-noweights/weights_manifest.json \
  --request-stats-file ./server_stats.jsonl \
  --host 127.0.0.1 --port 8000 --tp-size 4 --ep-size 4 --dp-size 1 \
  --gpu-memory-utilization 0.85 --max-num-seqs 1024 --max-forward-batch 128 \
  --max-model-len 32768 --max-scheduled-tokens 8192 \
  --block-length 64 --parallel-decoding threshold --threshold 0.95 \
  --attention-backend flashinfer --kv-cache-layout paged --scheduler-policy paged --scheduler-decode-with-prefill \
  --decode-plan-forwards 2 --decode-plan-lookahead 2 --decode-fused-step --decode-head-masked \
  --use-decode-cuda-graph --cuda-graph-decode-mode padded \
  --kv-host-pages 16384 --kv-admission memory
```

The block plans and the statistics are tested on the FlashInfer runner as on the FA4 one (CPU tests); no GPU has run them yet, so check the first run's summary line (`plan_followed` must be `n / n`).

3. Send a trace and collect the results:

```bash
# the client's --block-length must be the server's: 32 with the SM120 command above (the default), 64 with the FlashInfer one
# 500 requests of the mixed workload (traced at blocks of 64), Poisson arrivals at 1 request per second
fluxserve bench_synthetic --source mix --block-length 64 --num-requests 500 --arrival poisson --rate 1.0 --seed 0 \
  --port 8000 --server-stats ./server_stats.jsonl --out ./results.jsonl --write-trace ./trace.jsonl
# all at once (a burst), or arrival times from a file (.npy or a JSON list, seconds)
fluxserve bench_synthetic --source short --block-length 32 --num-requests 1000 --arrival burst --port 8000 --server-stats ./server_stats.jsonl --out ./burst.jsonl
fluxserve bench_synthetic --trace ./trace.jsonl --port 8000 --server-stats ./server_stats.jsonl --out ./again.jsonl
```

A trace file has one request per line: `{"rid", "arrival_s", "prompt_tokens", "block_steps": [...]}`. Prompts are random token ids (`--token-range`). The summary line reports `plan_followed` as `k / n`: every request must follow its plan. `--max-model-len` (default 32768) leaves out source requests that do not fit.

Schedulers: FCFS needs nothing. The request policies that estimate work from the served model's own vectors (`--request-policy srpt` with `--policy-profile`) need profiles of that model, which random weights cannot give. `--write-oracle oracle.json` writes the trace's plans as `{rid: block_steps}` for `--request-policy oracle --policy-oracle oracle.json`, a scheduler that knows each request's true work (with the formula's cost terms, `--policy-prefill-cost`, `--policy-context-cost`, `--policy-row-contention`, as for FS).
