#!/usr/bin/env bash
set -euo pipefail

# SGLang serving LLaDA2.x-mini or LLaDA2.0-flash: the external engine baseline, with SGLang's own dLLM scheduler and
# kernels, BF16 weights and KV, its default FCFS order, and the decoding of experiments/vllm/configs/flux_llada.sh
# (blocks of 32, the same thresholds; the per-model files next to this script).
#   MODEL=llada22          llada21 (JointThreshold), llada22 (JointThresholdInDel), llada20 (LowConfidence) or
#                          llada20-flash (LLaDA2.0-flash, decoded as llada20, over TP x EP GPUs)
#   TP, EP                 --tensor-parallel-size and --expert-parallel-size (default 1; llada20-flash: 4 and 4, as
#                          experiments/vllm/configs/flux_llada_flash.sh); the first TP GPUs of CUDA_VISIBLE_DEVICES
#   MAXRUN=256             --max-running-requests: FluxServe's forward rows B_f
#   MEMFRAC=0.55           --mem-fraction-static: FluxServe's --gpu-memory-utilization (llada20-flash: 0.8)
#   CTX=4096               --context-length: the pools' longest prompt (1,153 tokens) plus the output cap of 2,048 fit
#   SGLANG_PY=python       the interpreter that has SGLang (0.5.22 in the experiments: pip install sglang==0.5.22)
#   PORT=8001, DRY=1       the port; print the command line and stop
# LLaDA2.0 (mini and flash) and 2.1 take llada2_fluxserve_chat_template.jinja, which renders a chat as FluxServe's
# server renders it for them (HUMAN / ASSISTANT roles, no default system prompt); LLaDA2.2 takes the checkpoint's
# template, as FluxServe does.
# Chunked prefill takes FluxServe's plan budget (8,192 tokens); prefill CUDA graphs and the radix cache are off.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-llada22}"
CFG="$MODEL"                                        # the decoding: <CFG>.yaml next to this script
TEMPLATE=()
case "$MODEL" in
    llada20) HF=inclusionAI/LLaDA2.0-mini; ALGO=LowConfidence
             TEMPLATE=(--chat-template "$HERE/llada2_fluxserve_chat_template.jinja") ;;
    llada21) HF=inclusionAI/LLaDA2.1-mini; ALGO=JointThreshold
             TEMPLATE=(--chat-template "$HERE/llada2_fluxserve_chat_template.jinja") ;;
    llada22) HF=inclusionAI/LLaDA2.2-mini; ALGO=JointThresholdInDel ;;
    llada20-flash)
             HF=inclusionAI/LLaDA2.0-flash; ALGO=LowConfidence; CFG=llada20
             : "${TP:=4}" "${EP:=4}" "${MEMFRAC:=0.8}"
             TEMPLATE=(--chat-template "$HERE/llada2_fluxserve_chat_template.jinja") ;;
    *) echo "MODEL must be llada20, llada21, llada22 or llada20-flash, got '$MODEL'" >&2; exit 1 ;;
esac
CMD=("${SGLANG_PY:-python}" -m sglang.launch_server --model-path "$HF" --trust-remote-code
     --host 127.0.0.1 --port "${PORT:-8001}" --tensor-parallel-size "${TP:-1}" --expert-parallel-size "${EP:-1}"
     --data-parallel-size 1
     --max-running-requests "${MAXRUN:-256}" --dtype bfloat16 --mem-fraction-static "${MEMFRAC:-0.55}"
     --context-length "${CTX:-4096}" --chunked-prefill-size 8192 --schedule-policy fcfs
     --disable-radix-cache --disable-prefill-cuda-graph
     --dllm-algorithm "$ALGO" --dllm-algorithm-config "$HERE/$CFG.yaml"
     --attention-backend flashinfer "${TEMPLATE[@]}")
if [[ -n "${DRY:-}" ]]; then
    printf '%s\n' "${CMD[*]}"
    exit 0
fi
exec "${CMD[@]}"
