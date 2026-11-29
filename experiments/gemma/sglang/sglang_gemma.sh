#!/usr/bin/env bash
set -euo pipefail

# SGLang serving Diffusion-Gemma 26B-A4B (google/diffusiongemma-26B-A4B-it): the external engine baseline, with
# SGLang's own dLLM scheduler (FDFO on, its default), its kernels, BF16 weights and KV, FCFS order, and SG1b's settings
# (experiment.md §6: 16 running requests, memory fraction 0.7; the decoding of gemma.yaml, which is
# test/benchmark/sglang/configs/gemma_config.yaml). The build is SGLang 0.5.22 + PR #48943 (6dda4e7d2 cherry-picked
# onto v0.5.22); its Gemma path is 0.5.22's.
#   MAXRUN=16              --max-running-requests (at 32 the server runs out of memory at its first burst: SG1b)
#   MEMFRAC=0.7            --mem-fraction-static
#   CTX=8192               --context-length: the pools' longest prompt (1,371 tokens) plus the output cap of 2,048 fit
#   CONFIG=gemma_ckpt.yaml the Gemma4Renoise config next to this script: the checkpoint's generation_config.json, the
#                          decoding FluxServe runs (experiment.md §6, item 8); gemma.yaml: SG1b's test config
#   SGLANG_PY=python       the interpreter that has SGLang (on HiPerGator: /blue/juwang.ucf/yo493393.ucf/venv/sglang_gemma/bin/python)
#   PORT=8001, DRY=1       the port; print the command line and stop
# The weights are read from the HF cache only: HF_HOME defaults to /blue/juwang.ucf/yo493393.ucf/huggingface and
# HF_HUB_OFFLINE to 1. Gemma4Renoise runs on the Triton attention backend (it overrides FlashInfer, which
# tp1_ep1_gemma.sh names, to Triton), with the radix cache, chunked prefill and prefill CUDA graphs off (the algorithm
# forces them) and full decode CUDA graphs. It refuses request-level sampling seeds with HTTP 400, so the client runs
# without --request-seeds; every request uses the config's one seed. Clients read token counts with --usage.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-gemma_ckpt.yaml}"   # the checkpoint's generation config, as FluxServe decodes (experiment.md §6, item 8)
[[ "$CONFIG" == /* ]] || CONFIG="$HERE/$CONFIG"
[[ -f "$CONFIG" ]] || { echo "no Gemma4Renoise config '$CONFIG'" >&2; exit 1; }
export HF_HOME="${HF_HOME:-/blue/juwang.ucf/yo493393.ucf/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
CMD=("${SGLANG_PY:-python}" -m sglang.launch_server --model-path google/diffusiongemma-26B-A4B-it
     --host 127.0.0.1 --port "${PORT:-8001}" --tensor-parallel-size 1 --data-parallel-size 1
     --max-running-requests "${MAXRUN:-16}" --dtype bfloat16 --mem-fraction-static "${MEMFRAC:-0.7}"
     --context-length "${CTX:-8192}" --schedule-policy fcfs --disable-radix-cache
     --dllm-algorithm Gemma4Renoise --dllm-algorithm-config "$CONFIG"
     --attention-backend triton --cuda-graph-backend-decode full)
if [[ -n "${DRY:-}" ]]; then
    printf '%s\n' "${CMD[*]}"
    exit 0
fi
exec "${CMD[@]}"
